#pragma once

#include "fastq_sam_io.hpp"
#include "genome_index.hpp"
#include <cstdint>
#include <vector>

namespace alg {

struct AlignParams {
    int match_score = 1;
    int mismatch_pen = 4;
    int gap_open = 6;
    int gap_ext = 1;
    int max_insert = 1200;
    int unpaired_pen = 17; // BWA-MEM default -U 17
    int batch_pairs = 65536;
    bool gpu_bgzf = true;  // Auto-accelerate BGZF-framed FASTQ via bgzf-gpu when available
};

struct AlignStats {
    uint64_t total_pairs = 0;
    uint64_t mapped_reads = 0;
    uint64_t proper_pairs = 0;
    uint64_t mapq_ge20 = 0;
    uint64_t indels_called = 0;
    double ms_io_read = 0.0;
    double ms_h2d = 0.0;
    double ms_gpu_seed = 0.0;
    double ms_gpu_sw = 0.0;
    double ms_d2h = 0.0;
    double ms_io_write = 0.0;
    double ms_total = 0.0;
};

// Persistent GPU-resident genome index + double-buffered batch execution context!
struct GpuAligner {
    uint32_t* d_ref_2bit = nullptr;
    uint32_t* d_bucket_off = nullptr;
    uint32_t* d_key_fp = nullptr;
    uint32_t* d_key_off = nullptr;
    uint32_t* d_postings = nullptr;

    int win_w = 15;
    int bucket_bits = 22;
    uint32_t total_len = 0;
    size_t vram_index_bytes = 0;

    // Reusable per-batch GPU buffers (allocated once for batch_pairs!)
    int alloc_pairs = 0;
    size_t alloc_bases = 0;
    uint8_t* d_seq = nullptr;
    uint32_t* d_roff = nullptr;
    uint16_t* d_rlen = nullptr;
    uint32_t* d_cand_pos = nullptr;   // [2 * batch_pairs * MAX_CAND]
    uint8_t* d_cand_rev = nullptr;    // [2 * batch_pairs * MAX_CAND]
    uint16_t* d_cand_votes = nullptr; // [2 * batch_pairs * MAX_CAND]
    AlnRecord* d_recs = nullptr;      // [2 * batch_pairs]
    uint32_t* d_cigars = nullptr;     // [2 * batch_pairs * MAX_CIGAR_OPS]

    void upload_index(const GenomeIndex& idx);
    void ensure_batch_buffers(int n_pairs, size_t n_bases);
    void align_device_batch(int n_pairs,
                            const AlignParams& params,
                            std::vector<AlnRecord>& recs_out,
                            std::vector<uint32_t>& cigars_out,
                            AlignStats& stats);
    void align_batch(const ReadBatch& batch,
                     const AlignParams& params,
                     std::vector<AlnRecord>& recs_out,
                     std::vector<uint32_t>& cigars_out,
                     AlignStats& stats);
    void free_all();
    ~GpuAligner() { free_all(); }
};

// End-to-end pipelined FASTQ -> GPU Alignment -> SAM / Sorted Indexed BAM!
AlignStats align_paired_fastq_gpu(const GenomeIndex& idx,
                                  const std::string& r1_path,
                                  const std::string& r2_path,
                                  const std::string& out_sam_bam,
                                  const AlignParams& params,
                                  int sort_threads = 6,
                                  const std::string& region = "");

} // namespace alg
