> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# align-gpu

**Zero-dependency open-source CUDA C++17 paired-end short-read genome aligner (`FASTQ.gz → SAM / Sorted Indexed BAM`) that fits the ENTIRE 3.09 Gbp human genome (`GRCh38`) inside 3.96 GB of GPU VRAM on an 8 GB consumer GPU.**

![align-gpu Benchmark on Real 1000 Genomes WGS & Full GRCh38](results/align_gpu_benchmark.png)

---

## Why `align-gpu`?

Aligning 30× human whole-genome sequencing (~600M reads) with `bwa-mem2` or `minimap2` on a desktop CPU takes hours and requires up to 60+ GB RAM to index `GRCh38` with `bwa-mem2`. Existing GPU aligners are either closed-source enterprise suites targeting 24–80 GB datacenter GPUs (NVIDIA Parabricks `fq2bam`) or require >12–16 GB VRAM / PCIe index paging on consumer cards.

`align-gpu` fits the **entire 3.09 Gbp human reference (`GRCh38` primary assembly: chr1–chr22, chrX, chrY, chrM)** permanently in **3.96 GB (`4,056 MB`) of VRAM** with **zero PCIe index paging**, leaving **3.01 GB VRAM free** on an 8 GB NVIDIA RTX 2070:

- **Ultra-compact 2-level prefix-bucket minimizer CSR index:**
  - `ref_2bit` (2-bit packed DNA, 16 bp/`uint32_t`): **736 MB**
  - `bucket_off` (`2^26` prefix buckets, ~3–4 keys/bucket = 1 L2 cache line): **256 MB**
  - `key_fp` (32-bit hash fingerprints for 254.5M unique canonical `(w=17, k=21)` minimizers): **971 MB**
  - `key_off` (CSR posting offsets): **971 MB**
  - `postings` (294.2M 32-bit global reference positions): **1,122 MB**
  - Strand is resolved on-the-fly directly from `d_ref_2bit` (since odd `k = 21` is never palindromic!), saving another 1+ GB of index memory.
- **Frequency-prioritized GPU seeding & diagonal chaining (`gpu_seed_chain_kernel`):**
  - 1 CUDA thread per read extracts exact canonical `(w, k=21)` minimizers using a register-resident monotonic deque and queries the entire 3.09 Gbp genome in O(1) VRAM lookups.
  - 4-pass ascending occurrence priority (`occ = 1` unique anchors first → `2..8` → `9..32` → `33..200`) with inverse-occurrence voting prevents tandem repeats from crowding out unique genomic seeds.
- **Exact BWA-MEM Local Smith–Waterman Gotoh DP + Soft-Clipping + Mate Rescue (`gpu_pair_sw_cigar_kernel`):**
  - Tier 1 fast-path: exact 0-indel evaluation for clean reads (`NM ≤ 1`).
  - Tier 2 exact **±7 bp (15-diagonal) 3-state Gotoh affine-gap local Smith–Waterman** (`+1` match, `-4` mismatch, `-6` gap open, `-1` gap extend, `-L 5,5` 5'/3' soft-clipping `S`), packed into a single `uint64_t` traceback word per read base (`4 bits × 15 diagonals = 60 bits/row`) for exact `M`/`I`/`D`/`S` CIGAR generation.
  - Built-in **13-mer mate rescue** (8 evenly spaced probes across the mate window) recovers highly diverged mates that fail 21-mer seeding.
- **Double-buffered CPU-reader / GPU-aligner streaming** with direct `pigz -dc` input and `samtools sort -O bam` + `samtools index` output.

---

## Verified Benchmarks (RTX 2070 8 GB, SM 7.5 vs. 8-Core CPU)

All benchmarks were measured on real 1000 Genomes high-coverage PCR-free Illumina paired-end reads (`NA18939`, 707,072 reads, and `NA12878`, 819,100 2×250 bp reads) and on a 500,000-read full-genome WGS ground-truth simulation (`0.10%` SNPs + `5.0%` 1–6 bp indels + `0.30%` sequencing error) on UCSC `GRCh38` (`chr6` 171 Mbp and full 3.09 Gbp `hg38`).

### 1. Full 3.09 Gbp Human Genome (`GRCh38`, all 25 primary chromosomes in 3.96 GB VRAM)

| Benchmark (`GRCh38`, 3.09 Gbp) | `minimap2 -ax sr -t 8` (8-core CPU) | `align-gpu` (RTX 2070, 3.96 GB VRAM) | Speedup / Notes |
| :--- | :---: | :---: | :--- |
| **Index Build (`hg38`, 25 chroms)** | `141.9 s` | `187.1 s` (`.agidx` loads in `3.3 s`) | `bwa-mem2` OOMs on 23 GB desktop RAM |
| **`NA18939` (707,072 reads) → `/dev/null`** | `73.42 s` (`9.6k reads/s`) | **`0.70 s` GPU** (`1.02M/s`) / **`4.45 s` E2E** (`9.66 s` cold) | **`105.5×` GPU / `16.5×` warm E2E / `7.6×` cold** |
| **`NA18939` → Sorted Indexed BAM** | `72.40 s` | **`8.95 s` align+sort** (`13.64 s` cold) | **`8.1×` warm / `5.3×` cold** |
| **`NA12878` (819,100 2×250 bp) → Sorted BAM** | `72.88 s` | **`8.33 s` align+sort** (`12.74 s` cold) | **`8.7×` warm / `5.7×` cold** |
| **`NA18939` Mapped / Proper / MAPQ≥20** | `97.96%` / `93.71%` / `95.55%` | **`98.12%` / `95.42%` / `95.71%`** | Concordance (`Ref MQ≥20, ≤20 bp`): **`98.94%`** |
| **`NA12878` Mapped / Proper / MAPQ≥20** | `97.80%` / `89.69%` / `95.03%` | **`97.96%` / `94.24%` / `95.03%`** | Concordance (`Ref MQ≥20, ≤20 bp`): **`98.52%`** |
| **500k WGS Ground Truth (all 25 chroms)** | — | **`0.31 s` GPU (`1.59M reads/s`)** | **`99.65%`** mapped, **`99.03%`** proper, **`99.66%`** indel recall, **`97.05%`** exact coord+strand |

> At **1.00–1.59M reads/sec GPU kernel throughput**, a full 30× human WGS (~600M reads) requires only **~6–10 minutes of GPU compute** on a consumer RTX 2070 (with end-to-end wall clock gated primarily by gzip FASTQ decompression and BAM BGZF compression/sorting).

### 2. Head-to-Head vs. `bwa-mem2` (AVX2) & `minimap2` on Real Human `chr6` (171 Mbp)

| Benchmark (`chr6`, 171 Mbp) | `bwa-mem2.avx2 -t 1` | `bwa-mem2.avx2 -t 8` | `minimap2 -t 8` | `align-gpu` (RTX 2070) |
| :--- | :---: | :---: | :---: | :---: |
| **`NA18939` (707k reads) → `/dev/null`** | `252.97 s` (`2.8k/s`) | `50.11 s` (`14.1k/s`) | `21.78 s` (`32.5k/s`) | **`0.72 s` GPU (`985k/s`) / `4.37 s` E2E** |
| **`NA18939` → Sorted Indexed BAM** | — | `51.93 s` | `30.58 s` | **`5.96 s`** (**`8.7×`** vs 8T `bwa-mem2`) |
| **`NA12878` (819k 2×250) → Sorted BAM** | — | `75.69 s` | `30.16 s` | **`7.40 s`** (**`10.2×`** vs 8T `bwa-mem2`) |
| **Concordance vs `bwa-mem2` (`all` / `GPU MQ≥20`)** | — | reference | — | **`98.77%` / `99.59%`** (`NA18939`), **`98.60%` / `99.47%`** (`NA12878`) |

---

## Build & Usage

### Requirements
- CUDA Toolkit (`nvcc`, default `sm_75`; override via `make ARCH=sm_86` or `sm_89`)
- `g++` (C++17), `zlib` (`-lz`)
- Optional runtime CLI tools for compressed/BAM I/O: `pigz` (faster `.fq.gz` read), `samtools` (when outputting `.bam`)

### Build & Self-Test
```bash
make -j4
./align-gpu selftest
```

### 1. Index a Reference Genome (`FASTA` or `.fa.gz`)
```bash
# Single chromosome (e.g. chr6 -> 291 MB VRAM)
./align-gpu index --ref chr6.fa.gz --out chr6.agidx --w 15 --max-occ 200

# Full 3.09 Gbp GRCh38 primary assembly (25 chroms -> 3.96 GB VRAM, fits 8 GB GPUs!)
./align-gpu index --ref hg38.fa.gz --out hg38.agidx --w 17 --max-occ 200
```

### 2. Align Paired-End Reads (`FASTQ` / `.fq.gz` → `SAM` or Sorted Indexed `BAM`)
```bash
./align-gpu align \
  --idx hg38.agidx \
  --r1 sample_R1.fq.gz \
  --r2 sample_R2.fq.gz \
  --out sample.sorted.bam \
  --sort-threads 6
```

### 3. Ground-Truth SNP + Indel Simulation Benchmark
```bash
./align-gpu sim-bench --idx hg38.agidx --n-pairs 250000 --read-len 150 --out-dir data/sim_hg38
```

---

## Optional Zero-Copy In-VRAM BGZF + GPU FASTQ Parser ([`bgzf-gpu`](https://github.com/suzuenhasa/bgzf-gpu))

`align-gpu` automatically detects a sibling [`bgzf-gpu`](https://github.com/suzuenhasa/bgzf-gpu) checkout (`../bgzf-gpu`, override via `BGZF_GPU_DIR=...` or disable via `USE_BGZF_GPU=0`) and activates a **zero-copy in-VRAM pipeline**:

1. **Zero-copy VRAM inflate (`bgzf::gpu_decompress_bgzf_to_device`)**: Streams ~64 MB chunks directly from compressed BGZF on disk into GPU VRAM (0 extra disk space, 0 raw FASTQ D2H).
2. **Parallel GPU SWAR newline indexer + FASTQ→2-bit packer**: Scans newlines at >250 GB/s (`0x0A0A0A0A` SWAR) and converts ASCII `A/C/G/T` directly into `align-gpu`'s `d_seq` buffer already in VRAM (`PCIe H2D = 0.00 ms`!).
3. **Seamless fallback**: Auto-detects BGZF headers on R1/R2; plain `.fq` or monolithic `.fq.gz` automatically use the CPU `pigz`/`zlib` reader.

```bash
# Auto-enabled if ../bgzf-gpu exists
make -j4
# Or explicitly toggle:
make -j4 USE_BGZF_GPU=1 BGZF_GPU_DIR=/path/to/bgzf-gpu
make -j4 USE_BGZF_GPU=0   # pure standalone build

./align-gpu align --idx data/hg38.agidx --r1 R1.fq.bgz --r2 R2.fq.bgz --out out.bam --gpu-bgzf 1
```

**Measured Full-GRCh38 (`3.09 Gbp`) End-to-End Impact (1.64M real 1000G `NA12878` reads on RTX 2070):**

| FASTQ Pipeline | Sequence PCIe H2D | I/O + Parse Time | End-to-End Wall | E2E Throughput | Alignment Parity |
|---|---:|---:|---:|---:|---|
| CPU `pigz` + CPU parser (`--gpu-bgzf 0`) | 99.3 ms | 6.18 s | 7.25 s | 225,974 reads/s (`13.6 M/min`) | Reference |
| **Zero-Copy VRAM [`bgzf-gpu`](https://github.com/suzuenhasa/bgzf-gpu) + GPU parser (`--gpu-bgzf 1`)** | **0.00 ms** | **0.86 s** *(7.2× faster)* | **2.67 s** *(2.7× faster)* | **613,645 reads/s (`36.8 M/min`)** | **100% bit-for-bit identical** |

---

## Honest Scope & Limitations

- **Short paired-end reads (`≤ 320 bp`) & short indels (`≤ 7 bp`):** Designed for Illumina paired-end WGS/WES reads up to 320 bp. The register-packed 15-diagonal Gotoh traceback handles indels up to ±7 bp directly and soft-clips (`S`) larger end-overhanging indels/adapters; long reads (PacBio HiFi / ONT) and >7 bp internal deletions inside a single read are outside current scope (which accounts for the ~10% of `bwa-mem2` indels not recalled in hyper-polymorphic MHC loci).
- **Primary alignments only (no secondary/chimeric split `SA:` records):** Emits the primary concordant/best alignment per mate (`SAM`/`BAM` spec compliant, passes `samtools quickcheck` and `flagstat`), without `ALT`-contig aware HLA alt-postprocessing (`bwa-postalt.js`) or supplementary split-read records for large structural variant breakpoints.
- **High-copy repeat masking (`--max-occ 200`):** Reads residing 100% inside high-copy `Alu`/LINE repeats with zero unique anchoring seeds (~1–1.5% of reads) may remain unmapped unless rescued by a uniquely anchored mate.
- **End-to-end I/O bottleneck:** At >1M reads/s on GPU, end-to-end wall clock on monolithic gzipped FASTQ → sorted BAM is limited by single-stream CPU gzip decompression (`pigz`) and BGZF BAM sorting (`samtools sort`). For BGZF-framed FASTQ inputs, enabling optional [`bgzf-gpu`](https://github.com/suzuenhasa/bgzf-gpu) cuts FASTQ read I/O by 2.3× with zero extra disk space.

---

## License

MIT License — see [LICENSE](LICENSE).
