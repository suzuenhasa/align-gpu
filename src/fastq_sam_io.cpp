#include "fastq_sam_io.hpp"
#include "common.hpp"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace alg {

namespace {

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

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
                                  std::vector<std::string>& seqs,
                                  std::vector<std::string>& quals,
                                  int max_reads,
                                  std::vector<char>& buf) {
    names.clear(); seqs.clear(); quals.clear();
    names.reserve(max_reads); seqs.reserve(max_reads); quals.reserve(max_reads);

    auto get_line = [&](std::string& dst) -> bool {
        char* r = is_pipe ? std::fgets(buf.data(), static_cast<int>(buf.size()), pf)
                          : gzgets(gz, buf.data(), static_cast<int>(buf.size()));
        if (!r) return false;
        size_t n = std::strlen(buf.data());
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) --n;
        dst.assign(buf.data(), n);
        return true;
    };

    std::string h, s, p, q;
    for (int i = 0; i < max_reads; ++i) {
        if (!get_line(h)) break;
        if (!get_line(s)) break;
        if (!get_line(p)) break;
        if (!get_line(q)) break;
        // Strip leading '@' and trailing whitespace or /1 /2 from QNAME
        size_t beg = (!h.empty() && h[0] == '@') ? 1 : 0;
        size_t end = beg;
        while (end < h.size() && h[end] > ' ') ++end;
        if (end >= beg + 2 && h[end - 2] == '/' && (h[end - 1] == '1' || h[end - 1] == '2')) end -= 2;
        names.emplace_back(h.data() + beg, end - beg);
        seqs.push_back(std::move(s));
        quals.push_back(std::move(q));
    }
    return !seqs.empty();
}

} // namespace

void PairedFastqReader::open(const std::string& r1_path, const std::string& r2_path) {
    close();
    // Use pigz -dc when reading .gz files for 3-4x faster multi-core decompression!
    if (ends_with(r1_path, ".gz") && ends_with(r2_path, ".gz") && std::system("which pigz >/dev/null 2>&1") == 0) {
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
    if (use_pigz) {
        if (p1) { pclose(p1); p1 = nullptr; }
        if (p2) { pclose(p2); p2 = nullptr; }
        use_pigz = false;
    } else {
        if (gz1) { gzclose(static_cast<gzFile>(gz1)); gz1 = nullptr; }
        if (gz2) { gzclose(static_cast<gzFile>(gz2)); gz2 = nullptr; }
    }
}

bool PairedFastqReader::read_batch(ReadBatch& batch, int max_pairs) {
    std::vector<std::string> n1, s1, q1, n2, s2, q2;
    std::vector<char> buf1(1 << 16), buf2(1 << 16);
    bool ok1 = false, ok2 = false;

    std::thread th2([&]() {
        ok2 = read_one_stream_chunk(static_cast<gzFile>(gz2), p2, use_pigz, n2, s2, q2, max_pairs, buf2);
    });
    ok1 = read_one_stream_chunk(static_cast<gzFile>(gz1), p1, use_pigz, n1, s1, q1, max_pairs, buf1);
    th2.join();

    if (!ok1 || !ok2) {
        batch.n_pairs = 0;
        return false;
    }
    const int np = static_cast<int>(std::min(s1.size(), s2.size()));
    batch.n_pairs = np;
    batch.names = std::move(n1);
    batch.names.resize(np);
    batch.read_off.resize(static_cast<size_t>(2 * np));
    batch.read_len.resize(static_cast<size_t>(2 * np));

    size_t tot_bases = 0;
    for (int i = 0; i < np; ++i) {
        tot_bases += std::min<size_t>(s1[i].size(), 512) + std::min<size_t>(s2[i].size(), 512);
    }
    batch.seq_2bit.resize(tot_bases);
    batch.qual_ascii.resize(tot_bases);

    uint32_t cur = 0;
    for (int i = 0; i < np; ++i) {
        for (int mate = 0; mate < 2; ++mate) {
            const std::string& sq = (mate == 0) ? s1[i] : s2[i];
            const std::string& ql = (mate == 0) ? q1[i] : q2[i];
            uint16_t len = static_cast<uint16_t>(std::min<size_t>(sq.size(), 512));
            int r = 2 * i + mate;
            batch.read_off[r] = cur;
            batch.read_len[r] = len;
            for (uint16_t k = 0; k < len; ++k) {
                batch.seq_2bit[cur + k] = base_to_2bit(sq[k]);
                batch.qual_ascii[cur + k] = (k < ql.size()) ? static_cast<uint8_t>(ql[k]) : static_cast<uint8_t>('I');
            }
            cur += len;
        }
    }
    return np > 0;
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
