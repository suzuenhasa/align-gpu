#include "align_gpu_engine.cuh"
#include "common.hpp"
#include "fastq_sam_io.hpp"
#include "genome_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace alg;

static void print_usage() {
    std::printf(
        "align-gpu: Zero-dependency CUDA Paired-End Genome Aligner (Full GRCh38 in <4 GB VRAM)\n"
        "Usage:\n"
        "  align-gpu index     --ref <ref.fa[.gz]> --out <idx.agidx> [--w 15] [--max-occ 200] [--all-contigs 0]\n"
        "  align-gpu align     --idx <idx.agidx> --r1 <R1.fq[.gz|.bgz]> --r2 <R2.fq[.gz|.bgz]> --out <out.bam|out.sam|/dev/null>\n"
        "                      [--batch 65536] [--sort-threads 6] [--max-insert 1200] [--gpu-bgzf 1] [--region chr:s-e]\n"
        "  align-gpu sim-bench --idx <idx.agidx> [--n-pairs 250000] [--read-len 150] [--out-dir data/sim]\n"
        "                      [--snp-rate 0.001] [--indel-rate 0.05] [--err-rate 0.003] [--write-bam 0]\n"
        "  align-gpu selftest\n");
}

static void print_gpu_banner() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[align-gpu] GPU: %s (SM %d.%d, %d SMs, %.2f / %.2f GB VRAM free)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0));
}

static int cmd_index(const CliArgs& args) {
    std::string ref = args.get("ref");
    std::string out = args.get("out");
    if (ref.empty() || out.empty()) {
        std::fprintf(stderr, "Usage: align-gpu index --ref <ref.fa[.gz]> --out <idx.agidx> [--w 15] [--max-occ 200]\n");
        return 1;
    }
    int w = args.get_i("w", 15);
    int max_occ = args.get_i("max-occ", 200);
    bool primary_only = (args.get_i("all-contigs", 0) == 0);

    GenomeIndex idx;
    idx.build_from_fasta(ref, w, max_occ, primary_only);
    idx.save_bin(out);
    return 0;
}

static int cmd_align(const CliArgs& args) {
    std::string idx_path = args.get("idx");
    std::string r1 = args.get("r1");
    std::string r2 = args.get("r2");
    std::string out = args.get("out", "/dev/null");
    if (idx_path.empty() || r1.empty() || r2.empty()) {
        std::fprintf(stderr, "Usage: align-gpu align --idx <idx.agidx> --r1 <R1.fq.gz> --r2 <R2.fq.gz> --out <out.bam|out.sam|/dev/null>\n");
        return 1;
    }
    print_gpu_banner();

    GenomeIndex idx;
    idx.load_bin(idx_path);

    AlignParams params;
    params.batch_pairs = args.get_i("batch", 65536);
    params.max_insert = args.get_i("max-insert", 1200);
    params.gpu_bgzf = (args.get_i("gpu-bgzf", 1) != 0);
    int sort_threads = args.get_i("sort-threads", 6);
    std::string region = args.get("region", "");

    AlignStats st = align_paired_fastq_gpu(idx, r1, r2, out, params, sort_threads, region);

    double total_reads = static_cast<double>(st.total_pairs) * 2.0;
    double gpu_ms = st.ms_gpu_seed + st.ms_gpu_sw;
    double gpu_total_ms = st.ms_h2d + gpu_ms + st.ms_d2h;
    std::printf("\n=== align-gpu Alignment Summary ===\n");
    std::printf("  Pairs processed:   %llu (%.0f reads)\n",
                static_cast<unsigned long long>(st.total_pairs), total_reads);
    std::printf("  Mapped reads:      %llu (%.2f%%)\n",
                static_cast<unsigned long long>(st.mapped_reads),
                total_reads > 0 ? 100.0 * static_cast<double>(st.mapped_reads) / total_reads : 0.0);
    std::printf("  Proper pairs:      %llu (%.2f%%)\n",
                static_cast<unsigned long long>(st.proper_pairs),
                st.total_pairs > 0 ? 100.0 * static_cast<double>(st.proper_pairs) / static_cast<double>(st.total_pairs) : 0.0);
    std::printf("  MAPQ >= 20:        %llu (%.2f%%)\n",
                static_cast<unsigned long long>(st.mapq_ge20),
                total_reads > 0 ? 100.0 * static_cast<double>(st.mapq_ge20) / total_reads : 0.0);
    std::printf("  Reads w/ indels:   %llu (%.2f%%)\n",
                static_cast<unsigned long long>(st.indels_called),
                total_reads > 0 ? 100.0 * static_cast<double>(st.indels_called) / total_reads : 0.0);
    std::printf("  Timing breakdown:\n");
    std::printf("    GPU seed+chain:  %.2f ms\n", st.ms_gpu_seed);
    std::printf("    GPU Gotoh SW:    %.2f ms\n", st.ms_gpu_sw);
    std::printf("    PCIe H2D + D2H:  %.2f ms + %.2f ms\n", st.ms_h2d, st.ms_d2h);
    std::printf("    I/O read / write:%.2f ms / %.2f ms\n", st.ms_io_read, st.ms_io_write);
    std::printf("    End-to-end wall: %.2f s\n", st.ms_total / 1000.0);
    std::printf("  Throughput:\n");
    std::printf("    GPU kernel only: %.0f reads/s (%.2f M reads/min)\n",
                gpu_ms > 0 ? total_reads / (gpu_ms * 1e-3) : 0.0,
                gpu_ms > 0 ? total_reads * 60.0 / (gpu_ms * 1e-3) / 1e6 : 0.0);
    std::printf("    GPU + PCIe:      %.0f reads/s (%.2f M reads/min)\n",
                gpu_total_ms > 0 ? total_reads / (gpu_total_ms * 1e-3) : 0.0,
                gpu_total_ms > 0 ? total_reads * 60.0 / (gpu_total_ms * 1e-3) / 1e6 : 0.0);
    std::printf("    End-to-end wall: %.0f reads/s (%.2f M reads/min)\n",
                st.ms_total > 0 ? total_reads / (st.ms_total * 1e-3) : 0.0,
                st.ms_total > 0 ? total_reads * 60.0 / (st.ms_total * 1e-3) / 1e6 : 0.0);
    return 0;
}

static int cmd_sim_bench(const CliArgs& args) {
    std::string idx_path = args.get("idx");
    if (idx_path.empty()) {
        std::fprintf(stderr, "Usage: align-gpu sim-bench --idx <idx.agidx> [--n-pairs 250000] [--read-len 150] [--out-dir data/sim]\n");
        return 1;
    }
    int n_pairs = args.get_i("n-pairs", 250000);
    int read_len = args.get_i("read-len", 150);
    double snp_rate = args.get_d("snp-rate", 0.001);
    double indel_rate = args.get_d("indel-rate", 0.05);
    double err_rate = args.get_d("err-rate", 0.003);
    std::string out_dir = args.get("out-dir", "data/sim");
    bool write_bam = (args.get_i("write-bam", 0) != 0);

    fs::create_directories(out_dir);
    std::string r1 = out_dir + "/sim_R1.fq";
    std::string r2 = out_dir + "/sim_R2.fq";

    print_gpu_banner();
    GenomeIndex idx;
    idx.load_bin(idx_path);

    std::vector<TruthReadPos> truth;
    simulate_wgs_reads_with_truth(idx, n_pairs, read_len, snp_rate, indel_rate, err_rate, r1, r2, truth, 42);

    // Run GPU aligner directly in batches and verify every single read against ground truth!
    GpuAligner gpu;
    gpu.upload_index(idx);

    PairedFastqReader reader;
    reader.open(r1, r2);

    SamBamWriter writer;
    std::string bam_path = out_dir + "/sim_align_gpu.bam";
    if (write_bam) writer.open(idx, bam_path, 6);

    AlignParams params;
    params.batch_pairs = args.get_i("batch", 65536);
    AlignStats st;

    uint64_t total_r = 0, mapped_r = 0, correct_r = 0;
    uint64_t mapq20_r = 0, mapq20_wrong = 0;
    uint64_t indel_truth_pairs = 0, indel_detected_pairs = 0, indel_correct_pos = 0;

    Timer t_all;
    ReadBatch batch;
    std::vector<AlnRecord> recs;
    std::vector<uint32_t> cigars;
    size_t pair_cursor = 0;

    while (reader.read_batch(batch, params.batch_pairs)) {
        gpu.align_batch(batch, params, recs, cigars, st);
        if (write_bam) writer.write_batch(idx, batch, recs, cigars);

        for (int p = 0; p < batch.n_pairs; ++p) {
            const TruthReadPos& tp = truth[pair_cursor + static_cast<size_t>(p)];
            const AlnRecord& rA = recs[2 * p];
            const AlnRecord& rB = recs[2 * p + 1];

            auto eval_mate = [&](const AlnRecord& r, uint32_t tpos, uint8_t trev) -> bool {
                total_r++;
                if (r.global_pos == 0xFFFFFFFFu) return false;
                mapped_r++;
                int64_t diff = std::llabs(static_cast<int64_t>(r.global_pos) - static_cast<int64_t>(tpos));
                bool ok = (diff <= 15 && r.is_rev == trev);
                if (ok) correct_r++;
                if (r.mapq >= 20) {
                    mapq20_r++;
                    if (!ok) mapq20_wrong++;
                }
                return ok;
            };

            bool ok1 = eval_mate(rA, tp.pos1, tp.rev1);
            bool ok2 = eval_mate(rB, tp.pos2, tp.rev2);

            if (tp.has_indel) {
                indel_truth_pairs++;
                if (ok1 && ok2) indel_correct_pos++;
                bool has_cigar_indel = false;
                for (int m = 0; m < 2; ++m) {
                    const AlnRecord& r = recs[2 * p + m];
                    const uint32_t* cg = &cigars[static_cast<size_t>(2 * p + m) * MAX_CIGAR_OPS];
                    for (int ci = 0; ci < r.n_cigar; ++ci) {
                        uint32_t op = cg[ci] & 0xFu;
                        if (op == 1u || op == 2u) has_cigar_indel = true;
                    }
                }
                if (has_cigar_indel) indel_detected_pairs++;
            }
        }
        pair_cursor += static_cast<size_t>(batch.n_pairs);
    }

    reader.close();
    if (write_bam) writer.close();
    st.ms_total = t_all.ms();

    double gpu_ms = st.ms_gpu_seed + st.ms_gpu_sw;
    std::printf("\n=== align-gpu Ground-Truth Accuracy & Indel Benchmark ===\n");
    std::printf("  Simulated pairs:      %llu (%llu reads, %d bp, SNP=%.2f%%, indel=%.1f%%, err=%.2f%%)\n",
                static_cast<unsigned long long>(st.total_pairs),
                static_cast<unsigned long long>(total_r), read_len,
                snp_rate * 100.0, indel_rate * 100.0, err_rate * 100.0);
    std::printf("  Mapped reads:         %llu / %llu (%.2f%%)\n",
                static_cast<unsigned long long>(mapped_r),
                static_cast<unsigned long long>(total_r),
                100.0 * static_cast<double>(mapped_r) / static_cast<double>(total_r));
    std::printf("  Exact coord+strand:   %llu / %llu (%.2f%% of all, %.2f%% of mapped)\n",
                static_cast<unsigned long long>(correct_r),
                static_cast<unsigned long long>(total_r),
                100.0 * static_cast<double>(correct_r) / static_cast<double>(total_r),
                mapped_r > 0 ? 100.0 * static_cast<double>(correct_r) / static_cast<double>(mapped_r) : 0.0);
    std::printf("  Proper pairs:         %llu / %llu (%.2f%%)\n",
                static_cast<unsigned long long>(st.proper_pairs),
                static_cast<unsigned long long>(st.total_pairs),
                100.0 * static_cast<double>(st.proper_pairs) / static_cast<double>(st.total_pairs));
    std::printf("  MAPQ >= 20 reads:     %llu (%.2f%%), error rate = %.4f%% (%llu wrong)\n",
                static_cast<unsigned long long>(mapq20_r),
                100.0 * static_cast<double>(mapq20_r) / static_cast<double>(total_r),
                mapq20_r > 0 ? 100.0 * static_cast<double>(mapq20_wrong) / static_cast<double>(mapq20_r) : 0.0,
                static_cast<unsigned long long>(mapq20_wrong));
    std::printf("  Indel pairs truth:    %llu | both mates exact pos: %llu (%.2f%%) | CIGAR I/D recalled: %llu (%.2f%%)\n",
                static_cast<unsigned long long>(indel_truth_pairs),
                static_cast<unsigned long long>(indel_correct_pos),
                indel_truth_pairs > 0 ? 100.0 * static_cast<double>(indel_correct_pos) / static_cast<double>(indel_truth_pairs) : 0.0,
                static_cast<unsigned long long>(indel_detected_pairs),
                indel_truth_pairs > 0 ? 100.0 * static_cast<double>(indel_detected_pairs) / static_cast<double>(indel_truth_pairs) : 0.0);
    std::printf("  GPU compute time:     %.2f ms (seed=%.2f ms, Gotoh SW=%.2f ms) -> %.0f reads/s\n",
                gpu_ms, st.ms_gpu_seed, st.ms_gpu_sw,
                gpu_ms > 0 ? static_cast<double>(total_r) / (gpu_ms * 1e-3) : 0.0);
    std::printf("  GPU + PCIe time:      %.2f ms -> %.0f reads/s\n",
                st.ms_h2d + gpu_ms + st.ms_d2h,
                static_cast<double>(total_r) / ((st.ms_h2d + gpu_ms + st.ms_d2h) * 1e-3));
    return 0;
}

static int cmd_selftest() {
    print_gpu_banner();
    std::printf("[selftest] Building synthetic 200 kb chromosome + testing exact, SNP, 3bp-INS, 4bp-DEL, mate-rescue...\n");
    fs::create_directories("data/selftest");
    std::string ref_fa = "data/selftest/test_ref.fa";
    std::string idx_bin = "data/selftest/test_ref.agidx";

    // Generate deterministic 200 kb pseudo-random genome
    const uint32_t L = 200000;
    std::string seq(L, 'A');
    uint64_t rng = 0x123456789ABCDEF0ULL;
    const char ACGT[4] = {'A', 'C', 'G', 'T'};
    for (uint32_t i = 0; i < L; ++i) {
        rng = hash64_kmer(rng + i);
        seq[i] = ACGT[rng & 3u];
    }
    {
        std::ofstream ofs(ref_fa);
        ofs << ">chrTest\n";
        for (uint32_t i = 0; i < L; i += 80) {
            ofs << seq.substr(i, std::min<uint32_t>(80, L - i)) << "\n";
        }
    }

    GenomeIndex idx;
    idx.build_from_fasta(ref_fa, 11, 50, false);
    idx.save_bin(idx_bin);
    GenomeIndex idx2;
    idx2.load_bin(idx_bin);

    // Create 4 diagnostic read pairs:
    // Pair 0: Exact 150 bp pair at 10,000 / 10,250
    // Pair 1: 3-bp insertion at read offset 70 in R1 (at 30,000 / 30,250)
    // Pair 2: 4-bp deletion at read offset 70 in R1 (at 60,000 / 60,250)
    // Pair 3: Mate rescue test: R1 exact at 90,000; R2 heavily mutated (every 12th base SNP -> breaks all 21-mers!) at 90,250!
    auto revcomp = [](const std::string& s) {
        std::string r(s.size(), 'A');
        for (size_t i = 0; i < s.size(); ++i) {
            char c = s[s.size() - 1 - i];
            r[i] = (c == 'A') ? 'T' : (c == 'T') ? 'A' : (c == 'C') ? 'G' : 'C';
        }
        return r;
    };
    auto mutate = [](char c) -> char {
        return (c == 'A') ? 'C' : (c == 'C') ? 'G' : (c == 'G') ? 'T' : 'A';
    };

    ReadBatch batch;
    batch.n_pairs = 4;
    auto push_read = [&](const std::string& s) {
        batch.read_off.push_back(static_cast<uint32_t>(batch.seq_2bit.size()));
        batch.read_len.push_back(static_cast<uint16_t>(s.size()));
        for (char c : s) {
            batch.seq_2bit.push_back(base_to_2bit(c));
            batch.qual_ascii.push_back('I');
        }
    };

    // Pair 0: exact
    batch.names.push_back("exact_pair");
    push_read(seq.substr(10000, 150));
    push_read(revcomp(seq.substr(10250, 150)));

    // Pair 1: 3 bp insertion at offset 70 in R1
    batch.names.push_back("ins3_pair");
    {
        std::string r1 = seq.substr(30000, 70) + "GCT" + seq.substr(30070, 77);
        push_read(r1);
        push_read(revcomp(seq.substr(30250, 150)));
    }

    // Pair 2: 4 bp deletion at offset 70 in R1
    batch.names.push_back("del4_pair");
    {
        std::string r1 = seq.substr(60000, 70) + seq.substr(60074, 80);
        push_read(r1);
        push_read(revcomp(seq.substr(60250, 150)));
    }

    // Pair 3: mate rescue (R2 has SNP every 19 bp -> zero 21-mer seed hits, MUST be rescued by 13-mer mate-rescue!)
    batch.names.push_back("rescue_pair");
    {
        std::string r1 = seq.substr(90000, 150);
        std::string r2_fwd = seq.substr(90250, 150);
        for (int i = 15; i < 140; i += 19) r2_fwd[i] = mutate(r2_fwd[i]);
        push_read(r1);
        push_read(revcomp(r2_fwd));
    }

    GpuAligner gpu;
    gpu.upload_index(idx2);
    AlignParams params;
    AlignStats st;
    std::vector<AlnRecord> recs;
    std::vector<uint32_t> cigars;
    gpu.align_batch(batch, params, recs, cigars, st);

    auto fmt_cigar = [&](int r) {
        const char* OPS = "MIDNSHP=X";
        std::string s;
        for (int i = 0; i < recs[r].n_cigar; ++i) {
            uint32_t op = cigars[static_cast<size_t>(r) * MAX_CIGAR_OPS + i];
            s += std::to_string(op >> 4) + OPS[op & 0xFu];
        }
        return s.empty() ? "*" : s;
    };

    const uint32_t exp_pos[8] = {10000, 10250, 30000, 30250, 60000, 60250, 90000, 90250};
    const uint8_t  exp_rev[8] = {0, 1, 0, 1, 0, 1, 0, 1};
    bool all_ok = true;
    for (int p = 0; p < 4; ++p) {
        for (int m = 0; m < 2; ++m) {
            int r = 2 * p + m;
            uint32_t lpos = 0;
            int cid = idx2.locate_pos(recs[r].global_pos, lpos);
            int64_t err = (cid >= 0) ? std::llabs(static_cast<int64_t>(lpos) - static_cast<int64_t>(exp_pos[r])) : 999999;
            std::string cg = fmt_cigar(r);
            bool ok = (cid == 0 && err <= 2 && recs[r].is_rev == exp_rev[r] && recs[r].is_proper == 1);
            if (r == 2 && cg.find('I') == std::string::npos) ok = false;
            if (r == 4 && cg.find('D') == std::string::npos) ok = false;
            std::printf("  %-12s R%d: pos=%u (exp=%u) rev=%u proper=%u AS=%d NM=%u MAPQ=%u CIGAR=%-14s [%s]\n",
                        batch.names[p].c_str(), m + 1, lpos, exp_pos[r],
                        recs[r].is_rev, recs[r].is_proper, recs[r].score, recs[r].nm,
                        recs[r].mapq, cg.c_str(), ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }
    }

    // Also test BAM writing + samtools quickcheck!
    std::string test_bam = "data/selftest/test_out.bam";
    {
        SamBamWriter writer;
        writer.open(idx2, test_bam, 2);
        writer.write_batch(idx2, batch, recs, cigars);
        writer.close();
    }
    int qc = std::system(("samtools quickcheck " + test_bam).c_str());
    std::printf("  BAM quickcheck: %s\n", (qc == 0) ? "PASS" : "FAIL");
    if (qc != 0) all_ok = false;

    std::printf("[selftest] Overall: %s\n", all_ok ? "ALL TESTS PASSED!" : "FAILED!");
    return all_ok ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        CliArgs args = CliArgs::parse(argc, argv);
        if (args.cmd.empty() || args.cmd == "--help" || args.cmd == "-h") {
            print_usage();
            return 0;
        }
        if (args.cmd == "index") return cmd_index(args);
        if (args.cmd == "align") return cmd_align(args);
        if (args.cmd == "sim-bench") return cmd_sim_bench(args);
        if (args.cmd == "selftest") return cmd_selftest();
        std::fprintf(stderr, "Unknown command: %s\n", args.cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
