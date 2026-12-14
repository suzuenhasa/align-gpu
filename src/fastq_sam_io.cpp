#include "fastq_sam_io.hpp"
#include "common.hpp"

#include <zlib.h>

#ifdef ALIGN_GPU_HAS_BGZF_GPU
#include "deflate_gpu.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace alg {

#ifdef ALIGN_GPU_HAS_BGZF_GPU
static std::mutex g_bgzf_gpu_mtx;

struct GpuBgzfFastqStream {
    FILE* fp = nullptr;
    std::vector<uint8_t> comp_buf;
    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> dec_tmp;
    size_t raw_pos = 0;
    bool eof_reached = false;
    static constexpr int CHUNK_BLOCKS = 1024; // ~64 MB uncompressed / ~15 MB compressed per chunk (0 disk temp!)

    void open(const std::string& path) {
        close();
        fp = std::fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("Cannot open BGZF FASTQ: " + path);
        setvbuf(fp, nullptr, _IOFBF, 1 << 20);
        comp_buf.reserve(24 << 20);
        raw_buf.clear();
        raw_pos = 0;
        eof_reached = false;
    }

    void close() {
        if (fp) { std::fclose(fp); fp = nullptr; }
        comp_buf.clear();
        raw_buf.clear();
        dec_tmp.clear();
        raw_pos = 0;
        eof_reached = true;
    }

    ~GpuBgzfFastqStream() { close(); }

    bool refill_chunk() {
        if (eof_reached || !fp) return false;

        // Preserve any unread tail bytes (< 1 line) across chunk boundaries
        size_t tail_len = (raw_pos < raw_buf.size()) ? (raw_buf.size() - raw_pos) : 0;
        if (tail_len > 0 && raw_pos > 0) {
            std::memmove(raw_buf.data(), raw_buf.data() + raw_pos, tail_len);
        }
        raw_buf.resize(tail_len);
        raw_pos = 0;

        while (true) {
            comp_buf.clear();
            int n_blk = 0;
            uint8_t hdr[18];
            while (n_blk < CHUNK_BLOCKS) {
                size_t got = std::fread(hdr, 1, 18, fp);
                if (got == 0) {
                    eof_reached = true;
                    break;
                }
                if (got != 18) {
                    throw std::runtime_error("Truncated BGZF block header while streaming FASTQ");
                }
                if (hdr[0] != 0x1Fu || hdr[1] != 0x8Bu || hdr[2] != 0x08u || (hdr[3] & 0x04u) == 0u) {
                    throw std::runtime_error("Non-BGZF block encountered while streaming BGZF FASTQ");
                }
                uint16_t xlen = static_cast<uint16_t>(hdr[10] | (hdr[11] << 8));
                uint32_t bsize = 0;
                if (xlen == 6u && hdr[12] == 66u && hdr[13] == 67u && hdr[14] == 2u && hdr[15] == 0u) {
                    bsize = static_cast<uint32_t>(hdr[16] | (hdr[17] << 8)) + 1u;
                    size_t off0 = comp_buf.size();
                    comp_buf.resize(off0 + bsize);
                    std::memcpy(comp_buf.data() + off0, hdr, 18);
                    if (bsize > 18u) {
                        if (std::fread(comp_buf.data() + off0 + 18, 1, bsize - 18u, fp) != bsize - 18u) {
                            throw std::runtime_error("Truncated BGZF block payload while streaming FASTQ");
                        }
                    }
                } else {
                    // General BGZF header with extra subfields beyond BC
                    size_t hdr_total = 12u + xlen;
                    size_t off0 = comp_buf.size();
                    comp_buf.resize(off0 + hdr_total);
                    std::memcpy(comp_buf.data() + off0, hdr, 18);
                    if (hdr_total > 18u) {
                        if (std::fread(comp_buf.data() + off0 + 18, 1, hdr_total - 18u, fp) != hdr_total - 18u) {
                            throw std::runtime_error("Truncated extended BGZF header");
                        }
                    }
                    bool found_bc = false;
                    size_t p = 12u;
                    while (p + 4u <= hdr_total) {
                        uint8_t si1 = comp_buf[off0 + p];
                        uint8_t si2 = comp_buf[off0 + p + 1];
                        uint16_t slen = static_cast<uint16_t>(comp_buf[off0 + p + 2] | (comp_buf[off0 + p + 3] << 8));
                        if (si1 == 66u && si2 == 67u && slen == 2u && p + 6u <= hdr_total) {
                            bsize = static_cast<uint32_t>(comp_buf[off0 + p + 4] | (comp_buf[off0 + p + 5] << 8)) + 1u;
                            found_bc = true;
                            break;
                        }
                        p += 4u + slen;
                    }
                    if (!found_bc || bsize < hdr_total + 8u) {
                        throw std::runtime_error("Invalid BGZF BC subfield while streaming FASTQ");
                    }
                    comp_buf.resize(off0 + bsize);
                    if (bsize > hdr_total) {
                        if (std::fread(comp_buf.data() + off0 + hdr_total, 1, bsize - hdr_total, fp) != bsize - hdr_total) {
                            throw std::runtime_error("Truncated BGZF payload");
                        }
                    }
                }
                ++n_blk;
            }

            if (comp_buf.empty()) return false;

            bgzf::DecompressStats st;
            {
                std::lock_guard<std::mutex> lk(g_bgzf_gpu_mtx);
                st = bgzf::gpu_decompress_bgzf_buffer(comp_buf.data(), comp_buf.size(), dec_tmp, true, CHUNK_BLOCKS);
            }
            if (st.n_crc_errors > 0) {
                throw std::runtime_error("bgzf-gpu detected CRC32 error while decompressing FASTQ!");
            }
            if (!dec_tmp.empty()) {
                size_t old_sz = raw_buf.size();
                raw_buf.resize(old_sz + dec_tmp.size());
                std::memcpy(raw_buf.data() + old_sz, dec_tmp.data(), dec_tmp.size());
                return true;
            }
            // Chunk contained only empty 28-byte EOF marker blocks -> keep reading if not at EOF
            if (eof_reached) return false;
        }
    }

    // Zero-syscall pointer-scanning FASTQ line reader over GPU-inflated chunk buffer!
    bool next_line(std::string& out_tmp, const char*& ptr_out, size_t& len_out) {
        while (true) {
            if (raw_pos < raw_buf.size()) {
                const uint8_t* start = raw_buf.data() + raw_pos;
                size_t rem = raw_buf.size() - raw_pos;
                const void* nl = std::memchr(start, '\n', rem);
                if (nl) {
                    size_t n = static_cast<size_t>(static_cast<const uint8_t*>(nl) - start);
                    raw_pos += n + 1;
                    if (n > 0 && start[n - 1] == '\r') --n;
                    ptr_out = reinterpret_cast<const char*>(start);
                    len_out = n;
                    return true;
                }
            }
            if (!refill_chunk()) {
                if (raw_pos < raw_buf.size()) {
                    const uint8_t* start = raw_buf.data() + raw_pos;
                    size_t n = raw_buf.size() - raw_pos;
                    raw_pos = raw_buf.size();
                    if (n > 0 && start[n - 1] == '\r') --n;
                    out_tmp.assign(reinterpret_cast<const char*>(start), n);
                    ptr_out = out_tmp.data();
                    len_out = n;
                    return true;
                }
                ptr_out = nullptr;
                len_out = 0;
                return false;
            }
        }
    }

    bool read_records(std::vector<std::string>& names,
                      std::vector<uint8_t>& seq_flat,
                      std::vector<uint8_t>& qual_flat,
                      std::vector<uint32_t>& offs,
                      std::vector<uint16_t>& lens,
                      int max_reads) {
        names.clear(); seq_flat.clear(); qual_flat.clear(); offs.clear(); lens.clear();
        names.reserve(max_reads); offs.reserve(max_reads); lens.reserve(max_reads);
        seq_flat.reserve(static_cast<size_t>(max_reads) * 160);
        qual_flat.reserve(static_cast<size_t>(max_reads) * 160);

        std::string tmp_s;
        const char* p = nullptr;
        size_t n = 0;
        for (int i = 0; i < max_reads; ++i) {
            if (!next_line(tmp_s, p, n)) break;
            size_t beg = (n > 0 && p[0] == '@') ? 1 : 0;
            size_t end = beg;
            while (end < n && p[end] > ' ') ++end;
            if (end >= beg + 2 && p[end - 2] == '/' && (p[end - 1] == '1' || p[end - 1] == '2')) end -= 2;
            names.emplace_back(p + beg, end - beg);

            if (!next_line(tmp_s, p, n)) { names.pop_back(); break; }
            uint16_t len = static_cast<uint16_t>(std::min<size_t>(n, 512));
            offs.push_back(static_cast<uint32_t>(seq_flat.size()));
            lens.push_back(len);
            size_t base0 = seq_flat.size();
            seq_flat.resize(base0 + len);
            for (uint16_t k = 0; k < len; ++k) seq_flat[base0 + k] = base_to_2bit(p[k]);

            if (!next_line(tmp_s, p, n)) { names.pop_back(); offs.pop_back(); lens.pop_back(); seq_flat.resize(base0); break; }
            if (!next_line(tmp_s, p, n)) { names.pop_back(); offs.pop_back(); lens.pop_back(); seq_flat.resize(base0); break; }
            qual_flat.resize(base0 + len);
            size_t copy_q = std::min<size_t>(len, n);
            if (copy_q) std::memcpy(qual_flat.data() + base0, p, copy_q);
            for (size_t k = copy_q; k < len; ++k) qual_flat[base0 + k] = static_cast<uint8_t>('I');
        }
        return !lens.empty();
    }
};
#else
struct GpuBgzfFastqStream {};
#endif

namespace {

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

#ifdef ALIGN_GPU_HAS_BGZF_GPU
static bool is_bgzf_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[256];
    size_t got = std::fread(hdr, 1, sizeof(hdr), f);
    std::fclose(f);
    if (got < 18) return false;
    if (hdr[0] != 0x1Fu || hdr[1] != 0x8Bu || hdr[2] != 0x08u || (hdr[3] & 0x04u) == 0u) return false;
    uint16_t xlen = static_cast<uint16_t>(hdr[10] | (hdr[11] << 8));
    if (xlen < 6u || 12u + xlen > got) return false;
    size_t p = 12u;
    while (p + 4u <= 12u + xlen) {
        uint8_t si1 = hdr[p];
        uint8_t si2 = hdr[p + 1];
        uint16_t slen = static_cast<uint16_t>(hdr[p + 2] | (hdr[p + 3] << 8));
        if (si1 == 66u && si2 == 67u && slen == 2u && p + 6u <= 12u + xlen) return true;
        p += 4u + slen;
    }
    return false;
}
#endif

static inline char code_to_char(uint8_t b, bool rev_comp) {
    static const char FWD[5] = {'A', 'C', 'G', 'T', 'N'};
    static const char REV[5] = {'T', 'G', 'C', 'A', 'N'};
    return rev_comp ? REV[b < 5 ? b : 4] : FWD[b < 5 ? b : 4];
}

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t& x) {
    return static_cast<double>(splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

static bool read_one_stream_chunk(gzFile gz, FILE* pf, bool is_pipe,
                                  std::vector<std::string>& names,
                                  std::vector<uint8_t>& seq_flat,
                                  std::vector<uint8_t>& qual_flat,
                                  std::vector<uint32_t>& offs,
                                  std::vector<uint16_t>& lens,
                                  int max_reads,
                                  std::vector<char>& buf) {
    names.clear(); seq_flat.clear(); qual_flat.clear(); offs.clear(); lens.clear();
    names.reserve(max_reads); offs.reserve(max_reads); lens.reserve(max_reads);
    seq_flat.reserve(static_cast<size_t>(max_reads) * 160);
    qual_flat.reserve(static_cast<size_t>(max_reads) * 160);

    auto get_raw_line = [&](size_t& out_len) -> const char* {
        char* r = is_pipe ? std::fgets(buf.data(), static_cast<int>(buf.size()), pf)
                          : gzgets(gz, buf.data(), static_cast<int>(buf.size()));
        if (!r) { out_len = 0; return nullptr; }
        size_t n = std::strlen(r);
        while (n > 0 && (r[n - 1] == '\n' || r[n - 1] == '\r')) --n;
        out_len = n;
        return r;
    };

    for (int i = 0; i < max_reads; ++i) {
        size_t hlen = 0, slen = 0, plen = 0, qlen = 0;
        const char* h = get_raw_line(hlen);
        if (!h) break;
        size_t beg = (hlen > 0 && h[0] == '@') ? 1 : 0;
        size_t end = beg;
        while (end < hlen && h[end] > ' ') ++end;
        if (end >= beg + 2 && h[end - 2] == '/' && (h[end - 1] == '1' || h[end - 1] == '2')) end -= 2;
        names.emplace_back(h + beg, end - beg);

        const char* s = get_raw_line(slen);
        if (!s) { names.pop_back(); break; }
        uint16_t len = static_cast<uint16_t>(std::min<size_t>(slen, 512));
        offs.push_back(static_cast<uint32_t>(seq_flat.size()));
        lens.push_back(len);
        size_t base0 = seq_flat.size();
        seq_flat.resize(base0 + len);
        for (uint16_t k = 0; k < len; ++k) seq_flat[base0 + k] = base_to_2bit(s[k]);

        if (!get_raw_line(plen)) { names.pop_back(); offs.pop_back(); lens.pop_back(); seq_flat.resize(base0); break; }
        const char* q = get_raw_line(qlen);
        if (!q) { names.pop_back(); offs.pop_back(); lens.pop_back(); seq_flat.resize(base0); break; }
        qual_flat.resize(base0 + len);
        size_t copy_q = std::min<size_t>(len, qlen);
        if (copy_q) std::memcpy(qual_flat.data() + base0, q, copy_q);
        for (size_t k = copy_q; k < len; ++k) qual_flat[base0 + k] = static_cast<uint8_t>('I');
    }
    return !lens.empty();
}

} // namespace

void PairedFastqReader::open(const std::string& r1_path, const std::string& r2_path, bool enable_gpu_bgzf) {
    close();

#ifdef ALIGN_GPU_HAS_BGZF_GPU
    if (enable_gpu_bgzf && is_bgzf_file(r1_path) && is_bgzf_file(r2_path)) {
        bg1 = new GpuBgzfFastqStream();
        bg2 = new GpuBgzfFastqStream();
        try {
            bg1->open(r1_path);
            bg2->open(r2_path);
        } catch (...) {
            delete bg1; bg1 = nullptr;
            delete bg2; bg2 = nullptr;
            throw;
        }
        use_gpu_bgzf = true;
        std::printf("[reader] GPU BGZF FASTQ acceleration active (bgzf-gpu streaming ~64 MB/chunk, 0 disk temp)\n");
        return;
    }
#else
    (void)enable_gpu_bgzf;
#endif

    // Use pigz -dc when reading .gz/.bgz files on CPU
    bool is_gz = (ends_with(r1_path, ".gz") || ends_with(r1_path, ".bgz")) &&
                 (ends_with(r2_path, ".gz") || ends_with(r2_path, ".bgz"));
    if (is_gz && std::system("which pigz >/dev/null 2>&1") == 0) {
        std::string cmd1 = "pigz -dc -p 3 '" + r1_path + "'";
        std::string cmd2 = "pigz -dc -p 3 '" + r2_path + "'";
        p1 = popen(cmd1.c_str(), "r");
        p2 = popen(cmd2.c_str(), "r");
        if (p1 && p2) {
            setvbuf(p1, nullptr, _IOFBF, 1 << 20);
            setvbuf(p2, nullptr, _IOFBF, 1 << 20);
            use_pigz = true;
            return;
        }
        if (p1) { pclose(p1); p1 = nullptr; }
        if (p2) { pclose(p2); p2 = nullptr; }
    }
    gzFile f1 = gzopen(r1_path.c_str(), "rb");
    gzFile f2 = gzopen(r2_path.c_str(), "rb");
    if (!f1) throw std::runtime_error("Cannot open R1 FASTQ: " + r1_path);
    if (!f2) { gzclose(f1); throw std::runtime_error("Cannot open R2 FASTQ: " + r2_path); }
    gzbuffer(f1, 1 << 22);
    gzbuffer(f2, 1 << 22);
    gz1 = f1;
    gz2 = f2;
    use_pigz = false;
}

void PairedFastqReader::close() {
    if (use_gpu_bgzf) {
        delete bg1; bg1 = nullptr;
        delete bg2; bg2 = nullptr;
        use_gpu_bgzf = false;
    } else if (use_pigz) {
        if (p1) { pclose(p1); p1 = nullptr; }
        if (p2) { pclose(p2); p2 = nullptr; }
        use_pigz = false;
    } else {
        if (gz1) { gzclose(static_cast<gzFile>(gz1)); gz1 = nullptr; }
        if (gz2) { gzclose(static_cast<gzFile>(gz2)); gz2 = nullptr; }
    }
}

bool PairedFastqReader::read_batch(ReadBatch& batch, int max_pairs) {
    std::vector<std::string> n1, n2;
    std::vector<uint8_t> s1, q1, s2, q2;
    std::vector<uint32_t> o1, o2;
    std::vector<uint16_t> l1, l2;
    bool ok1 = false, ok2 = false;

#ifdef ALIGN_GPU_HAS_BGZF_GPU
    if (use_gpu_bgzf) {
        std::thread th2([&]() {
            ok2 = bg2->read_records(n2, s2, q2, o2, l2, max_pairs);
        });
        ok1 = bg1->read_records(n1, s1, q1, o1, l1, max_pairs);
        th2.join();
    } else
#endif
    {
        std::vector<char> buf1(1 << 16), buf2(1 << 16);
        std::thread th2([&]() {
            ok2 = read_one_stream_chunk(static_cast<gzFile>(gz2), p2, use_pigz, n2, s2, q2, o2, l2, max_pairs, buf2);
        });
        ok1 = read_one_stream_chunk(static_cast<gzFile>(gz1), p1, use_pigz, n1, s1, q1, o1, l1, max_pairs, buf1);
        th2.join();
    }

    if (!ok1 || !ok2) {
        batch.n_pairs = 0;
        return false;
    }
    const int np = static_cast<int>(std::min(l1.size(), l2.size()));
    batch.n_pairs = np;
    batch.names = std::move(n1);
    batch.names.resize(np);
    batch.read_off.resize(static_cast<size_t>(2 * np));
    batch.read_len.resize(static_cast<size_t>(2 * np));

    size_t tot_bases = 0;
    for (int i = 0; i < np; ++i) tot_bases += l1[i] + l2[i];
    batch.seq_2bit.resize(tot_bases);
    batch.qual_ascii.resize(tot_bases);

    uint32_t cur = 0;
    for (int i = 0; i < np; ++i) {
        // R1
        batch.read_off[2 * i] = cur;
        batch.read_len[2 * i] = l1[i];
        std::memcpy(batch.seq_2bit.data() + cur, s1.data() + o1[i], l1[i]);
        std::memcpy(batch.qual_ascii.data() + cur, q1.data() + o1[i], l1[i]);
        cur += l1[i];
        // R2
        batch.read_off[2 * i + 1] = cur;
        batch.read_len[2 * i + 1] = l2[i];
        std::memcpy(batch.seq_2bit.data() + cur, s2.data() + o2[i], l2[i]);
        std::memcpy(batch.qual_ascii.data() + cur, q2.data() + o2[i], l2[i]);
        cur += l2[i];
    }
    return np > 0;
}

void SamBamWriter::set_region(const GenomeIndex& idx, const std::string& region) {
    filter_chrom = -1;
    filter_beg = 0;
    filter_end = 0;
    kept_pairs = 0;
    if (region.empty()) return;
    auto colon = region.find(':');
    auto dash = region.find('-', colon == std::string::npos ? 0 : colon + 1);
    std::string cname = (colon == std::string::npos) ? region : region.substr(0, colon);
    for (size_t c = 0; c < idx.chroms.size(); ++c) {
        if (idx.chroms[c].name == cname) {
            filter_chrom = static_cast<int>(c);
            break;
        }
    }
    if (filter_chrom < 0) throw std::runtime_error("Region chromosome not found in index: " + cname);
    if (colon != std::string::npos && dash != std::string::npos) {
        uint64_t b = std::stoull(region.substr(colon + 1, dash - colon - 1));
        uint64_t e = std::stoull(region.substr(dash + 1));
        filter_beg = (b > 0) ? static_cast<uint32_t>(b - 1) : 0u;
        filter_end = static_cast<uint32_t>(e);
    } else {
        filter_beg = 0u;
        filter_end = idx.chroms[filter_chrom].length;
    }
    std::printf("[writer] Output region filter active: %s:%u-%u (all reads still aligned on GPU!)\n",
                cname.c_str(), filter_beg + 1u, filter_end);
}

void SamBamWriter::open(const GenomeIndex& idx, const std::string& path, int sort_threads) {
    close();
    out_path = path;
    if (path.empty() || path == "/dev/null") {
        fp = nullptr;
        return;
    }
    if (path == "-") {
        fp = stdout;
        is_pipe = false;
    } else if (ends_with(path, ".bam")) {
        std::string cmd = "samtools sort -@ " + std::to_string(std::max(1, sort_threads)) +
                          " -O bam -o '" + path + "' -";
        fp = popen(cmd.c_str(), "w");
        if (!fp) throw std::runtime_error("Failed to open samtools sort pipe for: " + path);
        is_pipe = true;
    } else {
        fp = std::fopen(path.c_str(), "wb");
        if (!fp) throw std::runtime_error("Cannot open SAM output: " + path);
        is_pipe = false;
    }
    setvbuf(fp, nullptr, _IOFBF, 1 << 22);
    out_buf.reserve(4 << 20);

    // Emit spec-compliant SAM header (@HD, @SQ, @PG)
    std::fprintf(fp, "@HD\tVN:1.6\tSO:unsorted\n");
    for (const auto& c : idx.chroms) {
        std::fprintf(fp, "@SQ\tSN:%s\tLN:%u\n", c.name.c_str(), c.length);
    }
    std::fprintf(fp, "@PG\tID:align-gpu\tPN:align-gpu\tVN:1.0\n");
}

void SamBamWriter::write_batch(const GenomeIndex& idx,
                               const ReadBatch& batch,
                               const std::vector<AlnRecord>& recs,
                               const std::vector<uint32_t>& cigar_ops) {
    if (!fp) return;
    static const char CIGAR_CHAR[8] = {'M', 'I', 'D', 'N', 'S', 'H', 'P', '='};
    out_buf.clear();
    char num_buf[64];

    auto append_str = [&](const char* s, size_t n) {
        out_buf.insert(out_buf.end(), s, s + n);
    };
    auto append_cstr = [&](const char* s) {
        append_str(s, std::strlen(s));
    };

    for (int p = 0; p < batch.n_pairs; ++p) {
        const auto& r1 = recs[2 * p];
        const auto& r2 = recs[2 * p + 1];
        uint32_t loc1 = 0, loc2 = 0;
        int chr1 = (r1.global_pos != 0xFFFFFFFFu) ? idx.locate_pos(r1.global_pos, loc1) : -1;
        int chr2 = (r2.global_pos != 0xFFFFFFFFu) ? idx.locate_pos(r2.global_pos, loc2) : -1;
        bool m1 = (chr1 >= 0);
        bool m2 = (chr2 >= 0);
        if (filter_chrom >= 0) {
            bool in1 = m1 && chr1 == filter_chrom && loc1 + 250u >= filter_beg && loc1 <= filter_end;
            bool in2 = m2 && chr2 == filter_chrom && loc2 + 250u >= filter_beg && loc2 <= filter_end;
            if (!in1 && !in2) continue;
        }
        ++kept_pairs;

        for (int mate = 0; mate < 2; ++mate) {
            const auto& cur = (mate == 0) ? r1 : r2;
            const auto& otr = (mate == 0) ? r2 : r1;
            const bool mapped = (mate == 0) ? m1 : m2;
            const bool mate_mapped = (mate == 0) ? m2 : m1;
            const int c_cur = (mate == 0) ? chr1 : chr2;
            const int c_otr = (mate == 0) ? chr2 : chr1;
            const uint32_t l_cur = (mate == 0) ? loc1 : loc2;
            const uint32_t l_otr = (mate == 0) ? loc2 : loc1;

            uint16_t flag = 0x1u; // paired
            flag |= (mate == 0) ? 0x40u : 0x80u;
            if (!mapped) flag |= 0x4u;
            if (!mate_mapped) flag |= 0x8u;
            if (mapped && cur.is_rev) flag |= 0x10u;
            if (mate_mapped && otr.is_rev) flag |= 0x20u;
            if (mapped && mate_mapped && cur.is_proper) flag |= 0x2u;

            int32_t tlen = 0;
            if (mapped && mate_mapped && c_cur == c_otr) {
                int len_c = static_cast<int>(batch.read_len[2 * p + mate]);
                int len_o = static_cast<int>(batch.read_len[2 * p + (1 - mate)]);
                if (l_cur <= l_otr) tlen = static_cast<int32_t>((l_otr + len_o) - l_cur);
                else tlen = -static_cast<int32_t>((l_cur + len_c) - l_otr);
            }

            // QNAME + FLAG + RNAME + POS + MAPQ
            append_str(batch.names[p].data(), batch.names[p].size());
            const char* rname = mapped ? idx.chroms[c_cur].name.c_str() : "*";
            int n = std::snprintf(num_buf, sizeof(num_buf), "\t%u\t%s\t%u\t%u\t",
                                  flag, rname, mapped ? (l_cur + 1u) : 0u, mapped ? cur.mapq : 0u);
            append_str(num_buf, static_cast<size_t>(n));

            // CIGAR
            if (!mapped || cur.n_cigar == 0) {
                out_buf.push_back('*');
            } else {
                const uint32_t* cops = cigar_ops.data() + static_cast<size_t>(2 * p + mate) * MAX_CIGAR_OPS;
                for (int k = 0; k < cur.n_cigar; ++k) {
                    uint32_t op = cops[k] & 0xFu;
                    uint32_t clen = cops[k] >> 4;
                    int cn = std::snprintf(num_buf, sizeof(num_buf), "%u%c", clen, CIGAR_CHAR[op & 7u]);
                    append_str(num_buf, static_cast<size_t>(cn));
                }
            }

            // RNEXT + PNEXT + TLEN
            const char* rnext = "*";
            uint32_t pnext = 0;
            if (mate_mapped) {
                rnext = (mapped && c_cur == c_otr) ? "=" : idx.chroms[c_otr].name.c_str();
                pnext = l_otr + 1u;
            }
            n = std::snprintf(num_buf, sizeof(num_buf), "\t%s\t%u\t%d\t", rnext, pnext, tlen);
            append_str(num_buf, static_cast<size_t>(n));

            // SEQ + QUAL (reverse-complemented if mapped on reverse strand!)
            const uint32_t roff = batch.read_off[2 * p + mate];
            const uint16_t rlen = batch.read_len[2 * p + mate];
            const bool rev = mapped && (cur.is_rev != 0);
            if (!rev) {
                for (uint16_t k = 0; k < rlen; ++k) out_buf.push_back(code_to_char(batch.seq_2bit[roff + k], false));
                out_buf.push_back('\t');
                for (uint16_t k = 0; k < rlen; ++k) out_buf.push_back(static_cast<char>(batch.qual_ascii[roff + k]));
            } else {
                for (int k = rlen - 1; k >= 0; --k) out_buf.push_back(code_to_char(batch.seq_2bit[roff + k], true));
                out_buf.push_back('\t');
                for (int k = rlen - 1; k >= 0; --k) out_buf.push_back(static_cast<char>(batch.qual_ascii[roff + k]));
            }

            // Optional tags (NM, AS, XS)
            if (mapped) {
                n = std::snprintf(num_buf, sizeof(num_buf), "\tNM:i:%u\tAS:i:%d\tXS:i:%d\n",
                                  cur.nm, cur.score, cur.sub_score);
                append_str(num_buf, static_cast<size_t>(n));
            } else {
                append_cstr("\n");
            }
        }

        if (out_buf.size() >= (3 << 20)) {
            if (std::fwrite(out_buf.data(), 1, out_buf.size(), fp) != out_buf.size())
                throw std::runtime_error("SAM/BAM write error");
            out_buf.clear();
        }
    }
    if (!out_buf.empty()) {
        if (std::fwrite(out_buf.data(), 1, out_buf.size(), fp) != out_buf.size())
            throw std::runtime_error("SAM/BAM write error");
        out_buf.clear();
    }
}

void SamBamWriter::close() {
    if (!fp) return;
    if (is_pipe) {
        int rc = pclose(fp);
        fp = nullptr;
        is_pipe = false;
        if (rc != 0) throw std::runtime_error("samtools sort pipe exited with error");
        if (ends_with(out_path, ".bam")) {
            std::string icmd = "samtools index -@ 4 '" + out_path + "'";
            int irc = std::system(icmd.c_str());
            if (irc != 0) std::fprintf(stderr, "[warn] samtools index returned %d\n", irc);
        }
    } else if (fp != stdout) {
        std::fclose(fp);
        fp = nullptr;
    } else {
        std::fflush(fp);
        fp = nullptr;
    }
}

void simulate_wgs_reads_with_truth(const GenomeIndex& idx,
                                   int n_pairs,
                                   int read_len,
                                   double snp_rate,
                                   double indel_rate,
                                   double err_rate,
                                   const std::string& r1_out,
                                   const std::string& r2_out,
                                   std::vector<TruthReadPos>& truth_out,
                                   uint64_t seed) {
    Timer t0;
    gzFile f1 = gzopen(r1_out.c_str(), "wb1");
    gzFile f2 = gzopen(r2_out.c_str(), "wb1");
    if (!f1 || !f2) throw std::runtime_error("Cannot open simulated FASTQ output");
    gzbuffer(f1, 1 << 20);
    gzbuffer(f2, 1 << 20);

    truth_out.clear();
    truth_out.reserve(n_pairs);
    uint64_t rng = seed;
    std::string qual(read_len, 'I'); // Phred Q40
    static const char BMAP[4] = {'A', 'C', 'G', 'T'};

    // Sample only from valid non-N regions of chromosomes (avoiding zero-padded centromere N blocks!)
    const int n_chr = static_cast<int>(idx.chroms.size());
    std::vector<double> chr_cdf(n_chr, 0.0);
    double sum_l = 0.0;
    for (int c = 0; c < n_chr; ++c) { sum_l += idx.chroms[c].length; chr_cdf[c] = sum_l; }

    auto extract_read = [&](uint32_t gpos, bool is_rev, bool& had_indel) -> std::string {
        std::string s;
        s.reserve(read_len + 10);
        // Optional single 1-4 bp indel in middle of read with probability indel_rate
        int indel_pos = -1, indel_len = 0; // >0 = insertion in read, <0 = deletion in read
        if (rand_u01(rng) < indel_rate) {
            indel_pos = 35 + static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(std::max(1, read_len - 70)));
            indel_len = 1 + static_cast<int>(splitmix64(rng) % 4u);
            if (splitmix64(rng) & 1u) indel_len = -indel_len;
            had_indel = true;
        }
        uint32_t ref_i = 0;
        while (static_cast<int>(s.size()) < read_len) {
            if (indel_pos >= 0 && static_cast<int>(s.size()) == indel_pos) {
                if (indel_len > 0) {
                    for (int k = 0; k < indel_len && static_cast<int>(s.size()) < read_len; ++k) {
                        s.push_back(BMAP[splitmix64(rng) & 3u]);
                    }
                } else {
                    ref_i += static_cast<uint32_t>(-indel_len);
                }
                indel_pos = -1;
                continue;
            }
            uint8_t b = get_ref_base_2bit(idx.ref_2bit.data(), gpos + ref_i);
            ++ref_i;
            if (rand_u01(rng) < snp_rate + err_rate) {
                b = static_cast<uint8_t>((b + 1u + (splitmix64(rng) % 3u)) & 3u);
            }
            s.push_back(BMAP[b]);
        }
        if (is_rev) {
            std::reverse(s.begin(), s.end());
            for (char& c : s) {
                c = (c == 'A') ? 'T' : ((c == 'T') ? 'A' : ((c == 'C') ? 'G' : 'C'));
            }
        }
        return s;
    };

    int generated = 0;
    while (generated < n_pairs) {
        double u = rand_u01(rng) * sum_l;
        int c = static_cast<int>(std::lower_bound(chr_cdf.begin(), chr_cdf.end(), u) - chr_cdf.begin());
        if (c >= n_chr) c = n_chr - 1;
        const auto& ci = idx.chroms[c];
        if (ci.length < 1500) continue;

        double u1 = std::max(1e-12, rand_u01(rng));
        double u2 = rand_u01(rng);
        double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530718 * u2);
        int ins = std::max(read_len + 20, std::min(750, static_cast<int>(std::round(400.0 + 45.0 * z))));
        uint32_t loc = static_cast<uint32_t>(splitmix64(rng) % static_cast<uint64_t>(ci.length - ins - 20));
        uint32_t gstart = ci.offset + loc;

        // Skip centromere/telomere all-'A' (masked N) blocks quickly!
        int a_cnt = 0;
        for (int k = 0; k < 64; ++k) {
            if (get_ref_base_2bit(idx.ref_2bit.data(), gstart + k * 4) == 0u) ++a_cnt;
        }
        if (a_cnt > 52) continue;

        bool flip = (splitmix64(rng) & 1u) != 0;
        uint32_t p1 = flip ? (gstart + ins - read_len) : gstart;
        uint32_t p2 = flip ? gstart : (gstart + ins - read_len);
        bool rev1 = flip;
        bool rev2 = !flip;
        bool hi = false;
        std::string s1 = extract_read(p1, rev1, hi);
        std::string s2 = extract_read(p2, rev2, hi);

        gzprintf(f1, "@sim_%d\n%s\n+\n%s\n", generated, s1.c_str(), qual.c_str());
        gzprintf(f2, "@sim_%d\n%s\n+\n%s\n", generated, s2.c_str(), qual.c_str());
        truth_out.push_back({p1, p2, static_cast<uint8_t>(rev1), static_cast<uint8_t>(rev2), static_cast<uint8_t>(hi)});
        ++generated;
    }

    gzclose(f1);
    gzclose(f2);
    std::printf("[sim] Generated %d paired-end %d bp reads (SNP=%.2f%%, indel=%.2f%%, err=%.2f%%) in %.1f ms\n",
                n_pairs, read_len, 100.0 * snp_rate, 100.0 * indel_rate, 100.0 * err_rate, t0.ms());
}

} // namespace alg
