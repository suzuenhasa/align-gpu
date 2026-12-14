#include "genome_index.hpp"
#include "common.hpp"

#include <zlib.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace alg {

namespace {

template <typename T>
static void write_pod(FILE* fp, const T& v) {
    if (std::fwrite(&v, sizeof(T), 1, fp) != 1) throw std::runtime_error("Write error (.agidx)");
}

template <typename T>
static void read_pod(FILE* fp, T& v) {
    if (std::fread(&v, sizeof(T), 1, fp) != 1) throw std::runtime_error("Read error (.agidx)");
}

static void write_str(FILE* fp, const std::string& s) {
    uint32_t n = static_cast<uint32_t>(s.size());
    write_pod(fp, n);
    if (n && std::fwrite(s.data(), 1, n, fp) != n) throw std::runtime_error("Write str error");
}

static std::string read_str(FILE* fp) {
    uint32_t n = 0;
    read_pod(fp, n);
    std::string s(n, '\0');
    if (n && std::fread(&s[0], 1, n, fp) != n) throw std::runtime_error("Read str error");
    return s;
}

static bool is_primary_chrom(const std::string& name) {
    // Keep standard primary chromosomes (chr1..chr22, chrX, chrY, chrM, or 1..22, X, Y, MT)
    // Skip alt/fix/random/chrUn decoys so GRCh38 primary assembly stays cleanly at ~3.09 Gbp!
    if (name.find('_') != std::string::npos) return false;
    if (name.rfind("chrUn", 0) == 0) return false;
    return true;
}

struct MinPair {
    uint64_t hash;
    uint32_t pos;
};

} // namespace

int GenomeIndex::locate_pos(uint32_t pos, uint32_t& local_pos) const {
    int lo = 0, hi = static_cast<int>(chroms.size()) - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        const auto& c = chroms[mid];
        if (pos < c.offset) {
            hi = mid - 1;
        } else if (pos >= c.offset + c.length) {
            lo = mid + 1;
        } else {
            local_pos = pos - c.offset;
            return mid;
        }
    }
    return -1;
}

void GenomeIndex::build_from_fasta(const std::string& fasta_path,
                                   int w,
                                   int max_occ_limit,
                                   bool primary_only) {
    Timer t_all;
    kmer_k = 21;
    win_w = w;
    max_occ = max_occ_limit;
    chroms.clear();
    ref_2bit.clear();

    // 1. Stream FASTA / FASTA.gz into 2-bit packed ref_2bit + record N-mask intervals via 1-bit valid?
    //    Even cleaner: extract minimizers on-the-fly while streaming each chromosome into ref_2bit!
    //    Partition minimizers directly into 64 top-6-bit radix shards -> tiny RAM, 8-thread parallel sort!
    gzFile gz = gzopen(fasta_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open reference FASTA: " + fasta_path);
    gzbuffer(gz, 1 << 22);

    constexpr int N_SHARDS = 64;
    std::vector<std::vector<MinPair>> shards(N_SHARDS);

    // Monotonic deque ring buffer for O(L) exact (w, k=21) minimizer extraction!
    struct WinElem { uint64_t h; uint32_t pos; };
    std::vector<WinElem> dq(win_w + 4);
    int dq_head = 0, dq_tail = 0;

    std::vector<char> line_buf(1 << 16);
    bool active_chrom = false;
    uint32_t cur_global_pos = 0;
    uint64_t fwd = 0, rev = 0;
    int valid_run = 0;
    uint32_t last_emitted_pos = 0xFFFFFFFFu;
    const uint64_t KMASK = (1ULL << 42) - 1ULL;

    auto finish_chrom = [&]() {
        if (!active_chrom) return;
        // Pad 64 bp guard (aligned to 16 bp word boundary) between chromosomes!
        uint32_t pad_end = ((cur_global_pos + 64u + 15u) & ~15u);
        size_t need_words = (pad_end + 15u) >> 4;
        if (ref_2bit.size() < need_words) ref_2bit.resize(need_words, 0u);
        cur_global_pos = pad_end;
        active_chrom = false;
    };

    while (gzgets(gz, line_buf.data(), static_cast<int>(line_buf.size()))) {
        char* p = line_buf.data();
        if (p[0] == '>') {
            finish_chrom();
            // Parse contig name (up to first whitespace)
            char* s = p + 1;
            char* e = s;
            while (*e && *e > ' ') ++e;
            std::string cname(s, static_cast<size_t>(e - s));
            if (primary_only && !is_primary_chrom(cname)) {
                active_chrom = false;
                continue;
            }
            if (static_cast<uint64_t>(cur_global_pos) > 4100000000ULL) {
                throw std::runtime_error("Reference exceeds 4.1 Gbp 32-bit coordinate limit");
            }
            ChromInfo ci;
            ci.name = cname;
            ci.offset = cur_global_pos;
            ci.length = 0;
            chroms.push_back(std::move(ci));
            active_chrom = true;
            fwd = 0; rev = 0; valid_run = 0;
            dq_head = 0; dq_tail = 0;
            last_emitted_pos = 0xFFFFFFFFu;
            continue;
        }
        if (!active_chrom) continue;

        auto& ci = chroms.back();
        size_t llen = std::strlen(p);
        while (llen > 0 && (p[llen - 1] == '\n' || p[llen - 1] == '\r')) --llen;

        uint32_t new_end = cur_global_pos + static_cast<uint32_t>(llen);
        size_t need_words = (new_end + 15u) >> 4;
        if (ref_2bit.size() < need_words) {
            if (ref_2bit.capacity() < need_words) {
                ref_2bit.reserve(std::max(need_words, ref_2bit.capacity() * 2));
            }
            ref_2bit.resize(need_words, 0u);
        }

        for (size_t i = 0; i < llen; ++i) {
            uint8_t b = base_to_2bit(p[i]);
            uint32_t gpos = cur_global_pos++;
            ci.length++;
            if (b < 4u) {
                ref_2bit[gpos >> 4] |= (static_cast<uint32_t>(b) << ((gpos & 15u) << 1));
                fwd = ((fwd << 2) | static_cast<uint64_t>(b)) & KMASK;
                rev = (rev >> 2) | (static_cast<uint64_t>(3u - b) << 40);
                ++valid_run;
                if (valid_run >= 21) {
                    uint32_t kpos = gpos - 20u;
                    uint64_t canon = (fwd < rev) ? fwd : rev;
                    uint64_t h = hash64_kmer(canon);

                    // Push (h, kpos) into monotonic deque for O(1) amortized window min
                    while (dq_tail > dq_head && dq[(dq_tail - 1) % (win_w + 4)].h >= h) --dq_tail;
                    dq[dq_tail % (win_w + 4)] = {h, kpos};
                    ++dq_tail;
                    while (dq_head < dq_tail && dq[dq_head % (win_w + 4)].pos + static_cast<uint32_t>(win_w) <= kpos) {
                        ++dq_head;
                    }
                    if (valid_run >= 21 + win_w - 1) {
                        const auto& mn = dq[dq_head % (win_w + 4)];
                        if (mn.pos != last_emitted_pos) {
                            last_emitted_pos = mn.pos;
                            shards[mn.h >> 58].push_back({mn.h, mn.pos});
                        }
                    }
                }
            } else {
                // 'N' resets rolling k-mer & minimizer window cleanly
                fwd = 0; rev = 0; valid_run = 0;
                dq_head = 0; dq_tail = 0;
            }
        }
    }
    finish_chrom();
    gzclose(gz);
    total_len = cur_global_pos;

    uint64_t raw_mins = 0;
    for (const auto& s : shards) raw_mins += s.size();
    std::printf("[index] Streamed %zu contigs (%.2f Mbp) -> %llu raw (w=%d, k=21) minimizers in %.1f ms\n",
                chroms.size(), static_cast<double>(total_len) * 1e-6,
                static_cast<unsigned long long>(raw_mins), win_w, t_all.ms());

    // 2. Sort all 64 shards in parallel & collapse unique non-repeat keys (occ <= max_occ)
    Timer t_sort;
    const int nt = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));

    struct ShardResult {
        std::vector<uint64_t> uniq_h;
        std::vector<uint32_t> cnts;
        std::vector<uint32_t> pos;
        uint64_t n_dropped_rep = 0;
    };
    std::vector<ShardResult> sres(N_SHARDS);

    auto sort_worker = [&](int tid) {
        for (int sid = tid; sid < N_SHARDS; sid += nt) {
            auto& vec = shards[sid];
            std::sort(vec.begin(), vec.end(), [](const MinPair& a, const MinPair& b) {
                return (a.hash != b.hash) ? (a.hash < b.hash) : (a.pos < b.pos);
            });
            auto& sr = sres[sid];
            sr.uniq_h.reserve(vec.size() / 2 + 16);
            sr.cnts.reserve(vec.size() / 2 + 16);
            sr.pos.reserve(vec.size());
            for (size_t i = 0; i < vec.size(); ) {
                size_t j = i + 1;
                while (j < vec.size() && vec[j].hash == vec[i].hash) ++j;
                size_t cnt = j - i;
                if (static_cast<int>(cnt) <= max_occ) {
                    sr.uniq_h.push_back(vec[i].hash);
                    sr.cnts.push_back(static_cast<uint32_t>(cnt));
                    for (size_t k = i; k < j; ++k) sr.pos.push_back(vec[k].pos);
                } else {
                    sr.n_dropped_rep += cnt;
                }
                i = j;
            }
            vec.clear();
            vec.shrink_to_fit();
        }
    };
    {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(sort_worker, t);
        for (auto& th : ths) th.join();
    }

    uint64_t total_keys = 0, total_post = 0, total_rep = 0;
    for (const auto& sr : sres) {
        total_keys += sr.uniq_h.size();
        total_post += sr.pos.size();
        total_rep += sr.n_dropped_rep;
    }

    // Choose optimal prefix bucket bits B (target ~3 keys/bucket, clamped [16, 26])
    int B = 16;
    while (B < 26 && (1ULL << B) * 3ULL < total_keys) ++B;
    bucket_bits = B;
    const size_t n_buckets = 1ULL << B;
    const int shift = 64 - B;

    bucket_off.assign(n_buckets + 1, 0u);
    key_fp.resize(total_keys);
    key_off.resize(total_keys + 1);
    postings.resize(total_post);

    // Since shards are ordered by top 6 bits and sorted by full 64-bit hash inside each shard,
    // concatenating shards produces keys in STRICTLY INCREASING bucket order!
    uint32_t k_cur = 0;
    uint32_t p_cur = 0;
    for (int sid = 0; sid < N_SHARDS; ++sid) {
        auto& sr = sres[sid];
        size_t sp = 0;
        for (size_t i = 0; i < sr.uniq_h.size(); ++i) {
            uint64_t h = sr.uniq_h[i];
            uint32_t b = static_cast<uint32_t>(h >> shift);
            bucket_off[b + 1]++;
            key_fp[k_cur] = static_cast<uint32_t>(h & 0xFFFFFFFFULL);
            key_off[k_cur] = p_cur;
            uint32_t cnt = sr.cnts[i];
            std::memcpy(postings.data() + p_cur, sr.pos.data() + sp, cnt * sizeof(uint32_t));
            p_cur += cnt;
            sp += cnt;
            ++k_cur;
        }
        sr.uniq_h.clear(); sr.uniq_h.shrink_to_fit();
        sr.cnts.clear();   sr.cnts.shrink_to_fit();
        sr.pos.clear();    sr.pos.shrink_to_fit();
    }
    key_off[k_cur] = p_cur;
    for (size_t b = 1; b <= n_buckets; ++b) bucket_off[b] += bucket_off[b - 1];

    std::printf("[index] Built 2-level GPU index (B=%d, %llu keys, %llu postings, %llu repeat-masked) -> %.2f MB VRAM in %.1f ms (total %.1f s)\n",
                bucket_bits,
                static_cast<unsigned long long>(total_keys),
                static_cast<unsigned long long>(total_post),
                static_cast<unsigned long long>(total_rep),
                static_cast<double>(gpu_bytes()) / (1024.0 * 1024.0),
                t_sort.ms(), t_all.ms() * 1e-3);
}

void GenomeIndex::save_bin(const std::string& path) const {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot create .agidx: " + path);
    const uint32_t magic = 0x41474931u; // "AGI1"
    write_pod(fp, magic);
    write_pod(fp, kmer_k);
    write_pod(fp, win_w);
    write_pod(fp, max_occ);
    write_pod(fp, bucket_bits);
    write_pod(fp, total_len);

    uint32_t nc = static_cast<uint32_t>(chroms.size());
    write_pod(fp, nc);
    for (const auto& c : chroms) {
        write_str(fp, c.name);
        write_pod(fp, c.offset);
        write_pod(fp, c.length);
    }

    auto write_vec = [&](const std::vector<uint32_t>& v) {
        uint64_t n = v.size();
        write_pod(fp, n);
        if (n && std::fwrite(v.data(), sizeof(uint32_t), n, fp) != n)
            throw std::runtime_error("Write vec error (.agidx)");
    };
    write_vec(ref_2bit);
    write_vec(bucket_off);
    write_vec(key_fp);
    write_vec(key_off);
    write_vec(postings);
    std::fclose(fp);
}

void GenomeIndex::load_bin(const std::string& path) {
    Timer t0;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .agidx: " + path);
    uint32_t magic = 0;
    read_pod(fp, magic);
    if (magic != 0x41474931u) {
        std::fclose(fp);
        throw std::runtime_error("Invalid .agidx magic in " + path);
    }
    read_pod(fp, kmer_k);
    read_pod(fp, win_w);
    read_pod(fp, max_occ);
    read_pod(fp, bucket_bits);
    read_pod(fp, total_len);

    uint32_t nc = 0;
    read_pod(fp, nc);
    chroms.resize(nc);
    for (uint32_t i = 0; i < nc; ++i) {
        chroms[i].name = read_str(fp);
        read_pod(fp, chroms[i].offset);
        read_pod(fp, chroms[i].length);
    }

    auto read_vec = [&](std::vector<uint32_t>& v) {
        uint64_t n = 0;
        read_pod(fp, n);
        v.resize(n);
        if (n && std::fread(v.data(), sizeof(uint32_t), n, fp) != n)
            throw std::runtime_error("Read vec error (.agidx)");
    };
    read_vec(ref_2bit);
    read_vec(bucket_off);
    read_vec(key_fp);
    read_vec(key_off);
    read_vec(postings);
    std::fclose(fp);

    std::printf("[index] Loaded .agidx (%zu contigs, %.2f Mbp, %.2f MB VRAM) in %.1f ms\n",
                chroms.size(), static_cast<double>(total_len) * 1e-6,
                static_cast<double>(gpu_bytes()) / (1024.0 * 1024.0), t0.ms());
}

} // namespace alg
