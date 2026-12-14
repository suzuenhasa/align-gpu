#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace alg {

struct ChromInfo {
    std::string name;
    uint32_t offset = 0; // global start coordinate in ref_2bit
    uint32_t length = 0; // chromosome length in bp
};

// Ultra-compact GPU-resident 2-level prefix-bucket minimizer index!
// Fits the ENTIRE 3.1 Gbp human genome (GRCh38) in ~3.5 GB VRAM on an 8 GB consumer GPU:
//   - ref_2bit:   2-bit packed DNA (16 bp / uint32_t -> 775 MB for GRCh38)
//   - bucket_off: [2^B + 1] CSR start into key_fp / key_off (268 MB for B=26)
//   - key_fp:     [n_keys] lower 32-bit hash fingerprint (~720 MB for GRCh38)
//   - key_off:    [n_keys + 1] CSR start into postings (~720 MB for GRCh38)
//   - postings:   [n_post] 32-bit global reference positions (~1.04 GB for GRCh38)
// Strand is resolved on-the-fly in 1 word read from ref_2bit (since k=21 is odd -> never palindromic!).
struct GenomeIndex {
    int kmer_k = 21;
    int win_w = 15;
    int max_occ = 200;
    int bucket_bits = 22;
    uint32_t total_len = 0;

    std::vector<ChromInfo> chroms;
    std::vector<uint32_t> ref_2bit;   // [(total_len + 15) / 16]
    std::vector<uint32_t> bucket_off; // [(1ULL << bucket_bits) + 1]
    std::vector<uint32_t> key_fp;     // [n_keys]
    std::vector<uint32_t> key_off;    // [n_keys + 1]
    std::vector<uint32_t> postings;   // [n_postings]

    // Build directly from FASTA or FASTA.gz (optional primary_only filters out alt/random/unplaced contigs!)
    void build_from_fasta(const std::string& fasta_path,
                          int w = 15,
                          int max_occ_limit = 200,
                          bool primary_only = true);

    void save_bin(const std::string& path) const;
    void load_bin(const std::string& path);

    size_t gpu_bytes() const {
        return ref_2bit.size() * 4ULL +
               bucket_off.size() * 4ULL +
               key_fp.size() * 4ULL +
               key_off.size() * 4ULL +
               postings.size() * 4ULL;
    }

    // Map global pos -> (chrom_id, 0-based local pos); returns -1 if in guard padding
    int locate_pos(uint32_t pos, uint32_t& local_pos) const;
};

} // namespace alg
