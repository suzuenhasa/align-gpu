#pragma once

#include "genome_index.hpp"
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace alg {

// Fixed-batch paired-end read container for high-throughput async CPU->GPU streaming!
// Stores R1 and R2 packed flat: read index r = 2*p + mate (mate in {0, 1})
struct ReadBatch {
    int n_pairs = 0;
    std::vector<std::string> names;   // [n_pairs] read pair QNAMEs (without leading '@' or '/1')
    std::vector<uint8_t> seq_2bit;    // [total_bases] 0=A,1=C,2=G,3=T,4=N
    std::vector<uint8_t> qual_ascii;  // [total_bases] raw ASCII Phred qualities
    std::vector<uint32_t> read_off;   // [2 * n_pairs]
    std::vector<uint16_t> read_len;   // [2 * n_pairs]
};

// Compact CIGAR operation: (len << 4) | op, where op: 0=M, 1=I, 2=D, 4=S (matches BAM spec!)
struct AlnRecord {
    uint32_t global_pos = 0xFFFFFFFFu; // 0xFFFFFFFF = unmapped
    int32_t score = 0;                 // alignment score AS (BWA-MEM: +1 match, -4 mis, -6 open, -1 ext)
    int32_t sub_score = 0;             // second-best alignment score XS
    uint16_t nm = 0;                   // edit distance NM
    uint8_t mapq = 0;                  // Phred-scaled MAPQ [0..60]
    uint8_t is_rev = 0;                // 1 = reverse strand
    uint8_t is_proper = 0;             // 1 = concordant proper pair
    uint8_t n_cigar = 0;               // number of CIGAR ops in cigar_ops[r * MAX_CIGAR ..]
};

static constexpr int MAX_CIGAR_OPS = 32;

struct GpuBgzfFastqStream;

struct PairedFastqReader {
    void* gz1 = nullptr;
    void* gz2 = nullptr;
    bool use_pigz = false;
    bool use_gpu_bgzf = false;
    FILE* p1 = nullptr;
    FILE* p2 = nullptr;
    GpuBgzfFastqStream* bg1 = nullptr;
    GpuBgzfFastqStream* bg2 = nullptr;

    void open(const std::string& r1_path, const std::string& r2_path, bool enable_gpu_bgzf = true);
    void close();
    bool read_batch(ReadBatch& batch, int max_pairs = 65536);
    ~PairedFastqReader() { close(); }
};

struct SamBamWriter {
    FILE* fp = nullptr;
    bool is_pipe = false;
    std::string out_path;
    std::vector<char> out_buf;
    int filter_chrom = -1;
    uint32_t filter_beg = 0;
    uint32_t filter_end = 0;
    uint64_t kept_pairs = 0;

    // Optional region filter "chr:start-end" (1-based inclusive): aligns all reads on GPU, writes only matching pairs!
    void set_region(const GenomeIndex& idx, const std::string& region);
    // If out_path ends with ".bam", pipes directly into `samtools sort -@ 6 -O bam -o out_path -`!
    // If out_path is "-", writes SAM to stdout; otherwise writes SAM file.
    void open(const GenomeIndex& idx, const std::string& path, int sort_threads = 6);
    void write_batch(const GenomeIndex& idx,
                     const ReadBatch& batch,
                     const std::vector<AlnRecord>& recs,
                     const std::vector<uint32_t>& cigar_ops);
    void close();
    ~SamBamWriter() { close(); }
};

// Generate realistic paired-end Illumina reads (150 bp, 400 +/- 45 bp insert, SNPs + 1-6 bp indels + 0.3% error)
// from known ground-truth coordinates on a real human genome reference!
struct TruthReadPos {
    uint32_t pos1 = 0;
    uint32_t pos2 = 0;
    uint8_t rev1 = 0;
    uint8_t rev2 = 0;
    uint8_t has_indel = 0;
};

void simulate_wgs_reads_with_truth(const GenomeIndex& idx,
                                   int n_pairs,
                                   int read_len,
                                   double snp_rate,
                                   double indel_rate,
                                   double err_rate,
                                   const std::string& r1_out,
                                   const std::string& r2_out,
                                   std::vector<TruthReadPos>& truth_out,
                                   uint64_t seed = 42);

} // namespace alg
