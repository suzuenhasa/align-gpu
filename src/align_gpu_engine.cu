#include "align_gpu_engine.cuh"
#include "common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace alg {

namespace {

constexpr int MAX_CAND = 12;
constexpr int MAX_READ_MINS = 64;
constexpr int SW_BAND = 7;              // +/- 7 bp affine-gap band (15 diagonals -> 60 bits/row in uint64_t!)
constexpr int SW_W = 2 * SW_BAND + 1;   // 15
constexpr int MAX_TRACE_LEN = 320;      // supports up to 320 bp Illumina paired-end reads
constexpr int CLIP_PEN = 5;             // BWA-MEM default -L 5,5 soft-clipping penalty

// Query GPU-resident 2-level prefix-bucket minimizer index
__device__ __forceinline__ bool gpu_lookup_minimizer(
    uint64_t h,
    int bucket_bits,
    const uint32_t* __restrict__ d_bucket_off,
    const uint32_t* __restrict__ d_key_fp,
    const uint32_t* __restrict__ d_key_off,
    uint32_t& out_pbeg,
    uint32_t& out_pend) {
    uint32_t b = static_cast<uint32_t>(h >> (64 - bucket_bits));
    uint32_t fp = static_cast<uint32_t>(h & 0xFFFFFFFFULL);
    uint32_t kb = d_bucket_off[b];
    uint32_t ke = d_bucket_off[b + 1];
    // Average bucket has 2-4 keys (single L2 cache line!) -> linear scan beats binary search!
    for (uint32_t k = kb; k < ke; ++k) {
        if (d_key_fp[k] == fp) {
            out_pbeg = d_key_off[k];
            out_pend = d_key_off[k + 1];
            return true;
        }
    }
    return false;
}

// Read 21-mer forward code at reference coordinate pos directly from 2-bit packed d_ref_2bit
__device__ __forceinline__ uint64_t read_ref_21mer_fwd(const uint32_t* __restrict__ d_ref_2bit, uint32_t pos) {
    uint32_t widx = pos >> 4;
    uint32_t bit = (pos & 15u) << 1;
    uint64_t lo = static_cast<uint64_t>(d_ref_2bit[widx]);
    uint64_t hi = static_cast<uint64_t>(d_ref_2bit[widx + 1]);
    uint64_t bits = (lo >> bit) | ((bit == 0u) ? (hi << 32) : (hi << (32u - bit)));
    if (bit > 22u) {
        uint64_t hi2 = static_cast<uint64_t>(d_ref_2bit[widx + 2]);
        bits |= (hi2 << (64u - bit));
    }
    // Extract 21 bases in MSB-first k-mer order matching rolling fwd!
    uint64_t fwd = 0;
#pragma unroll
    for (int i = 0; i < 21; ++i) {
        fwd = (fwd << 2) | ((bits >> (2 * i)) & 3ULL);
    }
    return fwd;
}

// ---------------------------------------------------------------------------
// KERNEL 1: GPU Minimizer Seeding & Register-Resident Diagonal Chaining!
// 1 thread per read (131,072 threads per batch!)
// Zero PCIe paging — queries the ENTIRE 3.1 Gbp human genome directly in VRAM!
// ---------------------------------------------------------------------------
__global__ void gpu_seed_chain_kernel(
    const uint32_t* __restrict__ d_ref_2bit,
    const uint32_t* __restrict__ d_bucket_off,
    const uint32_t* __restrict__ d_key_fp,
    const uint32_t* __restrict__ d_key_off,
    const uint32_t* __restrict__ d_postings,
    const uint8_t* __restrict__ d_seq,
    const uint32_t* __restrict__ d_roff,
    const uint16_t* __restrict__ d_rlen,
    uint32_t* __restrict__ d_cand_pos,
    uint8_t* __restrict__ d_cand_rev,
    uint16_t* __restrict__ d_cand_votes,
    int n_reads,
    int win_w,
    int bucket_bits,
    uint32_t total_len) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;

    const uint32_t roff = d_roff[r];
    const int rlen = static_cast<int>(d_rlen[r]);
    const uint8_t* rseq = d_seq + roff;

    // 1. Extract exact (win_w, k=21) canonical minimizers from read r
    uint64_t min_h[MAX_READ_MINS];
    uint64_t min_fwd[MAX_READ_MINS];
    uint16_t min_rpos[MAX_READ_MINS];
    uint32_t min_pbeg[MAX_READ_MINS];
    uint32_t min_pend[MAX_READ_MINS];
    int n_mins = 0;

    // Small circular window buffer (supports win_w <= 24)
    uint64_t dq_h[28];
    uint64_t dq_f[28];
    uint16_t dq_p[28];
    int head = 0, tail = 0;
    uint64_t fwd = 0, rev = 0;
    const uint64_t KMASK = (1ULL << 42) - 1ULL;
    int valid_run = 0;
    int last_emit = -1;

    for (int i = 0; i < rlen; ++i) {
        uint8_t b = rseq[i];
        if (b < 4u) {
            fwd = ((fwd << 2) | static_cast<uint64_t>(b)) & KMASK;
            rev = (rev >> 2) | (static_cast<uint64_t>(3u - b) << 40);
            ++valid_run;
            if (valid_run >= 21) {
                int kpos = i - 20;
                uint64_t canon = (fwd < rev) ? fwd : rev;
                uint64_t h = hash64_kmer(canon);

                while (tail > head && dq_h[(tail - 1) % 28] >= h) --tail;
                dq_h[tail % 28] = h;
                dq_f[tail % 28] = fwd;
                dq_p[tail % 28] = static_cast<uint16_t>(kpos);
                ++tail;
                while (head < tail && static_cast<int>(dq_p[head % 28]) + win_w <= kpos) ++head;

                if (valid_run >= 21 + win_w - 1) {
                    int mp = static_cast<int>(dq_p[head % 28]);
                    if (mp != last_emit && n_mins < MAX_READ_MINS) {
                        last_emit = mp;
                        min_h[n_mins] = dq_h[head % 28];
                        min_fwd[n_mins] = dq_f[head % 28];
                        min_rpos[n_mins] = static_cast<uint16_t>(mp);
                        ++n_mins;
                    }
                }
            }
        } else {
            fwd = 0; rev = 0; valid_run = 0; head = 0; tail = 0;
        }
    }

    // 2. Lookup posting ranges for all read minimizers (count low-occ seeds first!)
    int n_low_occ = 0;
    for (int m = 0; m < n_mins; ++m) {
        uint32_t pb = 0, pe = 0;
        if (gpu_lookup_minimizer(min_h[m], bucket_bits, d_bucket_off, d_key_fp, d_key_off, pb, pe)) {
            min_pbeg[m] = pb;
            min_pend[m] = pe;
            if (pe - pb <= 24u) ++n_low_occ;
        } else {
            min_pbeg[m] = 0u;
            min_pend[m] = 0u;
        }
    }

    // 3. Register-resident diagonal clustering (top MAX_CAND = 12 distinct loci, +/- 16 bp indel tolerance!)
    uint32_t c_pos[MAX_CAND];
    uint8_t  c_rev[MAX_CAND];
    uint16_t c_vot[MAX_CAND];
#pragma unroll
    for (int k = 0; k < MAX_CAND; ++k) {
        c_pos[k] = 0xFFFFFFFFu;
        c_rev[k] = 0u;
        c_vot[k] = 0u;
    }

    // 4-pass ascending occurrence priority: UNIQUE seeds (occ==1) FIRST so repeats can NEVER crowd them out!
    const uint32_t pass_lo[4] = {1u, 2u, 9u, 33u};
    const uint32_t pass_hi[4] = {1u, 8u, 32u, 200u};
    const uint16_t pass_wt[4] = {4u, 2u, 1u, 1u};
    for (int pass = 0; pass < 4; ++pass) {
        // Skip expensive high-occurrence passes if unique/low-occ seeds already gave strong support!
        if (pass == 3 && n_low_occ >= 4) break;
        uint32_t lo_occ = pass_lo[pass];
        uint32_t hi_occ = pass_hi[pass];
        uint16_t wt = pass_wt[pass];

        for (int m = 0; m < n_mins; ++m) {
            uint32_t pb = min_pbeg[m];
            uint32_t pe = min_pend[m];
            uint32_t occ = pe - pb;
            if (occ < lo_occ || occ > hi_occ) continue;

            uint64_t rfwd = min_fwd[m];
            int rp = static_cast<int>(min_rpos[m]);
            for (uint32_t idx = pb; idx < pe; ++idx) {
                uint32_t rpos = d_postings[idx];
                if (rpos + 21u >= total_len) continue;
                uint64_t ref_f = read_ref_21mer_fwd(d_ref_2bit, rpos);
                uint8_t is_rev = (ref_f == rfwd) ? 0u : 1u;
                int64_t diag = is_rev
                                   ? (static_cast<int64_t>(rpos) - static_cast<int64_t>(rlen - 21 - rp))
                                   : (static_cast<int64_t>(rpos) - static_cast<int64_t>(rp));
                if (diag < 0 || diag + rlen > static_cast<int64_t>(total_len)) continue;
                uint32_t dpos = static_cast<uint32_t>(diag);

                // Merge into existing diagonal cluster within +/- 16 bp on same strand
                int match_k = -1;
                int min_k = 0;
                uint16_t min_v = c_vot[0];
#pragma unroll
                for (int k = 0; k < MAX_CAND; ++k) {
                    if (c_vot[k] > 0u && c_rev[k] == is_rev) {
                        uint32_t diff = (dpos > c_pos[k]) ? (dpos - c_pos[k]) : (c_pos[k] - dpos);
                        if (diff <= 16u) {
                            match_k = k;
                            break;
                        }
                    }
                    if (c_vot[k] < min_v) {
                        min_v = c_vot[k];
                        min_k = k;
                    }
                }
                if (match_k >= 0) {
                    c_vot[match_k] = static_cast<uint16_t>(c_vot[match_k] + wt);
                } else if (min_v == 0u || min_v < wt || (pass <= 1 && min_v <= 2u)) {
                    c_pos[min_k] = dpos;
                    c_rev[min_k] = is_rev;
                    c_vot[min_k] = wt;
                }
            }
        }
    }

    // Sort top candidates by vote count descending (tiny 6-element insertion sort in registers)
    for (int i = 1; i < MAX_CAND; ++i) {
        uint32_t tp = c_pos[i]; uint8_t tr = c_rev[i]; uint16_t tv = c_vot[i];
        int j = i - 1;
        while (j >= 0 && c_vot[j] < tv) {
            c_pos[j + 1] = c_pos[j]; c_rev[j + 1] = c_rev[j]; c_vot[j + 1] = c_vot[j];
            --j;
        }
        c_pos[j + 1] = tp; c_rev[j + 1] = tr; c_vot[j + 1] = tv;
    }

    size_t base = static_cast<size_t>(r) * MAX_CAND;
#pragma unroll
    for (int k = 0; k < MAX_CAND; ++k) {
        d_cand_pos[base + k] = c_pos[k];
        d_cand_rev[base + k] = c_rev[k];
        d_cand_votes[base + k] = c_vot[k];
    }
}

// ---------------------------------------------------------------------------
// Fast 2-Tier Exact BWA-MEM Banded Gotoh Affine-Gap Smith-Waterman + CIGAR!
//   Tier 1: Exact 0-indel fast path (mm <= 2 -> instant score & single M op!)
//   Tier 2: Exact +/- 6 bp (13-diagonal) Gotoh affine-gap semi-global DP + 2-bit packed traceback!
// Scoring: match = +1, mismatch = -4, gap_open = -6, gap_ext = -1 (BWA-MEM defaults!)
// ---------------------------------------------------------------------------
__device__ static int score_candidate_fast_or_sw(
    const uint32_t* __restrict__ d_ref_2bit,
    uint32_t total_len,
    const uint8_t* __restrict__ rseq,
    int rlen,
    uint32_t pos,
    uint8_t is_rev,
    uint16_t& out_nm,
    uint32_t& out_pos_adj) {
    out_pos_adj = pos;
    if (pos == 0xFFFFFFFFu || pos + static_cast<uint32_t>(rlen) > total_len) {
        out_nm = static_cast<uint16_t>(rlen);
        return -10000;
    }

    // Tier 1: Exact 0-indel check on seed diagonal
    int mm = 0;
    int score0 = 0;
    for (int i = 0; i < rlen; ++i) {
        uint8_t rb = is_rev ? rseq[rlen - 1 - i] : rseq[i];
        if (is_rev && rb < 4u) rb = 3u - rb;
        uint8_t ab = get_ref_base_2bit(d_ref_2bit, pos + static_cast<uint32_t>(i));
        if (rb >= 4u) {
            score0 -= 1;
            ++mm;
        } else if (rb == ab) {
            score0 += 1;
        } else {
            score0 -= 4;
            ++mm;
        }
    }
    if (mm <= 1) {
        out_nm = static_cast<uint16_t>(mm);
        return score0;
    }

    // Tier 2: Exact 15-diagonal (+/- 7 bp) BWA-MEM Local Gotoh SW with -L 5,5 soft-clipping!
    // Trick: init H_prev = +CLIP_PEN (no-5'-clip bonus), floor H >= 0 (5'-clip loses bonus),
    // add +CLIP_PEN at i == rlen-1 (no-3'-clip bonus), subtract 2*CLIP_PEN at end!
    const int NEG = -100000;
    int H_prev[SW_W], E_prev[SW_W], H_cur[SW_W], E_cur[SW_W];
    for (int d = 0; d < SW_W; ++d) {
        H_prev[d] = CLIP_PEN;
        E_prev[d] = NEG;
    }

    int best_eff = score0 + 2 * CLIP_PEN;
    for (int i = 0; i < rlen; ++i) {
        uint8_t rb = is_rev ? rseq[rlen - 1 - i] : rseq[i];
        if (is_rev && rb < 4u) rb = 3u - rb;
        int F_val = NEG;
        int end_bonus = (i == rlen - 1) ? CLIP_PEN : 0;
        for (int d = 0; d < SW_W; ++d) {
            int64_t j = static_cast<int64_t>(pos) + i + (d - SW_BAND);
            int sub = NEG;
            if (j >= 0 && j < static_cast<int64_t>(total_len)) {
                uint8_t ab = get_ref_base_2bit(d_ref_2bit, static_cast<uint32_t>(j));
                int sc = (rb >= 4u) ? -1 : ((rb == ab) ? 1 : -4);
                sub = H_prev[d] + sc;
            }
            int e_v = NEG;
            if (d + 1 < SW_W) {
                int open_i = H_prev[d + 1] - 7;
                int ext_i = E_prev[d + 1] - 1;
                e_v = (open_i > ext_i) ? open_i : ext_i;
            }
            E_cur[d] = e_v;
            int f_v = NEG;
            if (d > 0) {
                int open_d = H_cur[d - 1] - 7;
                int ext_d = F_val - 1;
                f_v = (open_d > ext_d) ? open_d : ext_d;
            }
            F_val = f_v;
            int hv = sub;
            if (e_v > hv) hv = e_v;
            if (f_v > hv) hv = f_v;
            if (hv < 0) hv = 0; // 5' soft-clip floor (BWA-MEM -L 5)
            H_cur[d] = hv;
            int eff = hv + end_bonus;
            if (eff > best_eff) best_eff = eff;
        }
        for (int d = 0; d < SW_W; ++d) {
            H_prev[d] = H_cur[d];
            E_prev[d] = E_cur[d];
        }
    }
    int best_score = best_eff - 2 * CLIP_PEN;
    int approx_nm = (rlen - best_score) / 5;
    out_nm = static_cast<uint16_t>(approx_nm > 0 ? approx_nm : 0);
    return best_score;
}

// Compute exact CIGAR + exact NM + exact adjusted start pos for the WINNING alignment!
// Uses compact 2-bit packed traceback (1 uint32_t per read base = 1.2 KB local array!)
__device__ static void compute_winning_cigar(
    const uint32_t* __restrict__ d_ref_2bit,
    uint32_t total_len,
    const uint8_t* __restrict__ rseq,
    int rlen,
    uint32_t pos,
    uint8_t is_rev,
    AlnRecord& rec,
    uint32_t* __restrict__ cigar_dst) {
    // Fast path: check 0-indel score first!
    int mm = 0, score0 = 0;
    for (int i = 0; i < rlen; ++i) {
        uint8_t rb = is_rev ? rseq[rlen - 1 - i] : rseq[i];
        if (is_rev && rb < 4u) rb = 3u - rb;
        uint8_t ab = get_ref_base_2bit(d_ref_2bit, pos + static_cast<uint32_t>(i));
        if (rb >= 4u) { score0 -= 1; ++mm; }
        else if (rb == ab) { score0 += 1; }
        else { score0 -= 4; ++mm; }
    }
    if (score0 >= rec.score || rlen > MAX_TRACE_LEN) {
        rec.global_pos = pos;
        rec.score = score0;
        rec.nm = static_cast<uint16_t>(mm);
        rec.n_cigar = 1;
        cigar_dst[0] = (static_cast<uint32_t>(rlen) << 4) | 0u; // <rlen>M
        return;
    }

    // Exact +/- 7 bp Banded 3-State Local Gotoh Traceback with 5' & 3' soft-clipping (-L 5,5)!
    const int NEG = -100000;
    int H_prev[SW_W], E_prev[SW_W], H_cur[SW_W], E_cur[SW_W];
    // 4 bits per diagonal d in [0..14] (60 bits/row fits in uint64_t!):
    //   bits 0..1: H source (0=M, 1=E/ins, 2=F/del, 3=ZERO/5'-clip!)
    //   bit  2:    1 if E came from E_prev (extend I), 0 if opened from H_prev
    //   bit  3:    1 if F came from F_prev (extend D), 0 if opened from H_cur
    uint64_t tb[MAX_TRACE_LEN];

    for (int d = 0; d < SW_W; ++d) {
        H_prev[d] = CLIP_PEN;
        E_prev[d] = NEG;
    }

    int best_eff = score0 + 2 * CLIP_PEN;
    int best_i = rlen - 1;
    int best_d = SW_BAND;

    for (int i = 0; i < rlen; ++i) {
        uint8_t rb = is_rev ? rseq[rlen - 1 - i] : rseq[i];
        if (is_rev && rb < 4u) rb = 3u - rb;
        int F_val = NEG;
        int end_bonus = (i == rlen - 1) ? CLIP_PEN : 0;
        uint64_t row_tb = 0ULL;
        for (int d = 0; d < SW_W; ++d) {
            int64_t j = static_cast<int64_t>(pos) + i + (d - SW_BAND);
            int sub = NEG;
            if (j >= 0 && j < static_cast<int64_t>(total_len)) {
                uint8_t ab = get_ref_base_2bit(d_ref_2bit, static_cast<uint32_t>(j));
                int sc = (rb >= 4u) ? -1 : ((rb == ab) ? 1 : -4);
                sub = H_prev[d] + sc;
            }
            int e_v = NEG;
            uint64_t e_ext_bit = 0ULL;
            if (d + 1 < SW_W) {
                int open_i = H_prev[d + 1] - 7;
                int ext_i = E_prev[d + 1] - 1;
                if (ext_i >= open_i) {
                    e_v = ext_i;
                    e_ext_bit = 4ULL;
                } else {
                    e_v = open_i;
                }
            }
            E_cur[d] = e_v;
            int f_v = NEG;
            uint64_t f_ext_bit = 0ULL;
            if (d > 0) {
                int open_d = H_cur[d - 1] - 7;
                int ext_d = F_val - 1;
                if (ext_d >= open_d) {
                    f_v = ext_d;
                    f_ext_bit = 8ULL;
                } else {
                    f_v = open_d;
                }
            }
            F_val = f_v;

            uint64_t dir = 0ULL;
            int hv = sub;
            if (e_v > hv) { hv = e_v; dir = 1ULL; }
            if (f_v > hv) { hv = f_v; dir = 2ULL; }
            if (hv <= 0)  { hv = 0;   dir = 3ULL; }
            H_cur[d] = hv;
            row_tb |= ((dir | e_ext_bit | f_ext_bit) << (4 * d));

            int eff = hv + end_bonus;
            if (eff > best_eff) {
                best_eff = eff;
                best_i = i;
                best_d = d;
            }
        }
        tb[i] = row_tb;
        for (int d = 0; d < SW_W; ++d) {
            H_prev[d] = H_cur[d];
            E_prev[d] = E_cur[d];
        }
    }

    int best_s = best_eff - 2 * CLIP_PEN;

    // Exact 3-state Local Gotoh backtrack (state: 0=H, 1=E/I, 2=F/D) with 5' & 3' S-clipping!
    uint32_t rev_ops[MAX_CIGAR_OPS] = {};
    int n_ops = 0;
    int cur_i = best_i;
    int cur_d = best_d;
    int state = 0;
    int exact_nm = 0;
    int64_t ref_start = -1;

    auto push_op_n = [&](uint32_t op, uint32_t cnt) {
        if (cnt == 0u) return;
        if (n_ops > 0 && (rev_ops[n_ops - 1] & 0xFu) == op) {
            rev_ops[n_ops - 1] += (cnt << 4);
        } else if (n_ops < MAX_CIGAR_OPS) {
            rev_ops[n_ops++] = (cnt << 4) | op;
        }
    };

    // 3' soft-clip if optimal local alignment ended before rlen - 1
    if (best_i < rlen - 1) {
        push_op_n(4u, static_cast<uint32_t>(rlen - 1 - best_i)); // S
    }

    int guard = 0;
    while (cur_i >= 0 && guard < MAX_TRACE_LEN + 32) {
        ++guard;
        uint32_t bits = static_cast<uint32_t>((tb[cur_i] >> (4 * cur_d)) & 0xFULL);
        if (state == 0) {
            uint32_t dir = bits & 3u;
            if (dir == 3u) {
                // Hit local SW zero floor -> 5' soft-clip remaining (cur_i + 1) bases!
                push_op_n(4u, static_cast<uint32_t>(cur_i + 1)); // S
                cur_i = -1;
                break;
            } else if (dir == 2u && cur_d > 0) {
                state = 2;
            } else if (dir == 1u && cur_d + 1 < SW_W) {
                state = 1;
            } else {
                // Match / mismatch (consumes 1 read base, 1 ref base)
                int64_t j = static_cast<int64_t>(pos) + cur_i + (cur_d - SW_BAND);
                uint8_t rb = is_rev ? rseq[rlen - 1 - cur_i] : rseq[cur_i];
                if (is_rev && rb < 4u) rb = 3u - rb;
                if (j >= 0 && j < static_cast<int64_t>(total_len)) {
                    uint8_t ab = get_ref_base_2bit(d_ref_2bit, static_cast<uint32_t>(j));
                    if (rb >= 4u || rb != ab) ++exact_nm;
                    ref_start = j;
                } else {
                    ++exact_nm;
                }
                push_op_n(0u, 1u); // M
                --cur_i;
            }
        } else if (state == 1) {
            // In E (insertion in read: consumes 1 read base, 0 ref bases)
            push_op_n(1u, 1u); // I
            ++exact_nm;
            bool ext = ((bits & 4u) != 0u);
            --cur_i;
            ++cur_d;
            if (!ext || cur_d >= SW_W) state = 0;
        } else {
            // In F (deletion in read: consumes 1 ref base, 0 read bases)
            push_op_n(2u, 1u); // D
            ++exact_nm;
            bool ext = ((bits & 8u) != 0u);
            --cur_d;
            if (!ext || cur_d < 0) state = 0;
        }
    }

    // Verify CIGAR consumes exact rlen query bases; fallback cleanly to <rlen>M if truncated
    int q_sum = 0;
    for (int k = 0; k < n_ops; ++k) {
        uint32_t op = rev_ops[k] & 0xFu;
        if (op == 0u || op == 1u || op == 4u) q_sum += static_cast<int>(rev_ops[k] >> 4);
    }
    if (q_sum != rlen || ref_start < 0) {
        rec.global_pos = pos;
        rec.score = score0;
        rec.nm = static_cast<uint16_t>(mm);
        rec.n_cigar = 1;
        cigar_dst[0] = (static_cast<uint32_t>(rlen) << 4) | 0u;
        return;
    }

    rec.global_pos = static_cast<uint32_t>(ref_start);
    rec.score = best_s;
    rec.nm = static_cast<uint16_t>(exact_nm);
    rec.n_cigar = static_cast<uint8_t>(n_ops);
    for (int k = 0; k < n_ops; ++k) {
        cigar_dst[k] = rev_ops[n_ops - 1 - k];
    }
}

// Fast 13-mer mate-rescue anchor search inside [win_beg, win_end) directly on 2-bit packed d_ref_2bit!
__device__ static uint32_t gpu_rescue_mate_pos(
    const uint32_t* __restrict__ d_ref_2bit,
    uint32_t total_len,
    const uint8_t* __restrict__ rseq,
    int rlen,
    uint8_t target_rev,
    uint32_t win_beg,
    uint32_t win_end) {
    if (win_end <= win_beg + static_cast<uint32_t>(rlen) || win_end >= total_len) return 0xFFFFFFFFu;
    // Pick up to 8 evenly-spaced 13-mers across the mate read to survive dense SNPs/indels!
    constexpr int MAX_PROBES = 8;
    uint32_t p_km[MAX_PROBES];
    int p_off[MAX_PROBES];
    int n_p = 0;
    int step = (rlen > 26) ? ((rlen - 20) / MAX_PROBES) : 13;
    if (step < 13) step = 13;
    for (int t = 0; t < MAX_PROBES; ++t) {
        int po = 4 + t * step;
        if (po + 13 > rlen) break;
        uint32_t km = 0u;
        bool ok = true;
        for (int k = 0; k < 13; ++k) {
            uint8_t b = target_rev ? rseq[rlen - 1 - (po + k)] : rseq[po + k];
            if (b >= 4u) { ok = false; break; }
            if (target_rev) b = 3u - b;
            km = (km << 2) | static_cast<uint32_t>(b);
        }
        if (ok) {
            p_km[n_p] = km;
            p_off[n_p] = po;
            ++n_p;
        }
    }
    if (n_p == 0) return 0xFFFFFFFFu;

    // Scan rolling 13-mer across the ~900 bp rescue window (~200 ns!)
    uint32_t rkm = 0u;
    const uint32_t M13 = (1u << 26) - 1u;
    uint32_t best_pos = 0xFFFFFFFFu;
    for (uint32_t p = win_beg; p < win_end; ++p) {
        uint8_t b = get_ref_base_2bit(d_ref_2bit, p);
        rkm = ((rkm << 2) | static_cast<uint32_t>(b)) & M13;
        if (p - win_beg >= 12u) {
            uint32_t kp = p - 12u;
            for (int t = 0; t < n_p; ++t) {
                if (rkm == p_km[t] && kp >= static_cast<uint32_t>(p_off[t])) {
                    uint32_t cand = kp - static_cast<uint32_t>(p_off[t]);
                    if (cand + static_cast<uint32_t>(rlen) < total_len) {
                        best_pos = cand;
                        return best_pos;
                    }
                }
            }
        }
    }
    return best_pos;
}

// ---------------------------------------------------------------------------
// KERNEL 2: Paired-End Scoring, Concordant Pair Selection, Mate Rescue & CIGAR!
// 1 thread per paired-end read pair (65,536 threads per batch!)
// ---------------------------------------------------------------------------
__global__ void gpu_pair_sw_cigar_kernel(
    const uint32_t* __restrict__ d_ref_2bit,
    const uint8_t* __restrict__ d_seq,
    const uint32_t* __restrict__ d_roff,
    const uint16_t* __restrict__ d_rlen,
    const uint32_t* __restrict__ d_cand_pos,
    const uint8_t* __restrict__ d_cand_rev,
    const uint16_t* __restrict__ d_cand_votes,
    AlnRecord* __restrict__ d_recs,
    uint32_t* __restrict__ d_cigars,
    int n_pairs,
    uint32_t total_len,
    int max_insert,
    int unpaired_pen) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;

    const int r1 = 2 * p;
    const int r2 = 2 * p + 1;
    const uint8_t* s1 = d_seq + d_roff[r1];
    const uint8_t* s2 = d_seq + d_roff[r2];
    const int l1 = static_cast<int>(d_rlen[r1]);
    const int l2 = static_cast<int>(d_rlen[r2]);

    uint32_t pos1[MAX_CAND], pos2[MAX_CAND];
    uint8_t  rev1[MAX_CAND], rev2[MAX_CAND];
    int      sc1[MAX_CAND],  sc2[MAX_CAND];
    uint16_t nm1[MAX_CAND],  nm2[MAX_CAND];

    size_t b1 = static_cast<size_t>(r1) * MAX_CAND;
    size_t b2 = static_cast<size_t>(r2) * MAX_CAND;
    int n1 = 0, n2 = 0;

    for (int k = 0; k < MAX_CAND; ++k) {
        if (d_cand_votes[b1 + k] > 0u) {
            pos1[n1] = d_cand_pos[b1 + k];
            rev1[n1] = d_cand_rev[b1 + k];
            uint32_t adj = pos1[n1];
            sc1[n1] = score_candidate_fast_or_sw(d_ref_2bit, total_len, s1, l1, pos1[n1], rev1[n1], nm1[n1], adj);
            ++n1;
        }
        if (d_cand_votes[b2 + k] > 0u) {
            pos2[n2] = d_cand_pos[b2 + k];
            rev2[n2] = d_cand_rev[b2 + k];
            uint32_t adj = pos2[n2];
            sc2[n2] = score_candidate_fast_or_sw(d_ref_2bit, total_len, s2, l2, pos2[n2], rev2[n2], nm2[n2], adj);
            ++n2;
        }
    }

    // Track best independent single-end alignment & second-best score per mate
    int best_i = -1, best_s1 = 29, sub_s1 = 0;
    for (int i = 0; i < n1; ++i) {
        if (sc1[i] > best_s1) {
            if (best_i >= 0) sub_s1 = best_s1;
            best_s1 = sc1[i];
            best_i = i;
        } else if (sc1[i] > sub_s1 && (best_i < 0 || abs(static_cast<int>(pos1[i]) - static_cast<int>(pos1[best_i])) > 40)) {
            sub_s1 = sc1[i];
        }
    }
    int best_j = -1, best_s2 = 29, sub_s2 = 0;
    for (int j = 0; j < n2; ++j) {
        if (sc2[j] > best_s2) {
            if (best_j >= 0) sub_s2 = best_s2;
            best_s2 = sc2[j];
            best_j = j;
        } else if (sc2[j] > sub_s2 && (best_j < 0 || abs(static_cast<int>(pos2[j]) - static_cast<int>(pos2[best_j])) > 40)) {
            sub_s2 = sc2[j];
        }
    }

    // Evaluate concordant paired-end combinations (FR orientation, allows short-fragment overlap down to -100 bp)
    auto is_concordant = [&](uint32_t p1, uint8_t v1, uint32_t p2, uint8_t v2) -> bool {
        if (v1 == v2) return false;
        if (v1 == 0u) {
            int64_t diff = static_cast<int64_t>(p2) - static_cast<int64_t>(p1);
            return (diff >= -100 && diff + l2 <= max_insert);
        } else {
            int64_t diff = static_cast<int64_t>(p1) - static_cast<int64_t>(p2);
            return (diff >= -100 && diff + l1 <= max_insert);
        }
    };

    int pair_best_i = -1, pair_best_j = -1;
    int pair_best_sc = -100000, pair_sub_sc = -100000;
    for (int i = 0; i < n1; ++i) {
        if (sc1[i] < 30) continue;
        for (int j = 0; j < n2; ++j) {
            if (sc2[j] < 30) continue;
            if (!is_concordant(pos1[i], rev1[i], pos2[j], rev2[j])) continue;
            int tot = sc1[i] + sc2[j];
            if (tot > pair_best_sc) {
                if (pair_best_i >= 0) pair_sub_sc = pair_best_sc;
                pair_best_sc = tot;
                pair_best_i = i;
                pair_best_j = j;
            } else if (tot > pair_sub_sc) {
                pair_sub_sc = tot;
            }
        }
    }

    // Mate rescue: if no concordant pair found, rescue the weaker/unmapped mate near the anchored mate!
    uint32_t win_p1 = 0xFFFFFFFFu, win_p2 = 0xFFFFFFFFu;
    uint8_t win_r1 = 0u, win_r2 = 0u;
    int win_s1 = 0, win_s2 = 0;
    int win_sub1 = sub_s1, win_sub2 = sub_s2;
    uint8_t proper = 0u;

    int unpaired_tot = (best_i >= 0 ? best_s1 : 0) + (best_j >= 0 ? best_s2 : 0) - unpaired_pen;
    if (pair_best_i >= 0 && pair_best_sc >= unpaired_tot) {
        win_p1 = pos1[pair_best_i]; win_r1 = rev1[pair_best_i]; win_s1 = sc1[pair_best_i];
        win_p2 = pos2[pair_best_j]; win_r2 = rev2[pair_best_j]; win_s2 = sc2[pair_best_j];
        proper = 1u;
        if (pair_sub_sc > -50000) {
            int p_diff = pair_best_sc - pair_sub_sc;
            win_sub1 = max(win_sub1, win_s1 - p_diff);
            win_sub2 = max(win_sub2, win_s2 - p_diff);
        }
    } else {
        // Attempt mate rescue from best anchored mate
        bool rescued = false;
        if (best_i >= 0 && best_s1 >= l1 / 2) {
            uint8_t tr = 1u - rev1[best_i];
            uint32_t wb = (rev1[best_i] == 0u) ? pos1[best_i]
                                               : ((pos1[best_i] > 900u) ? (pos1[best_i] - 900u) : 0u);
            uint32_t we = (rev1[best_i] == 0u) ? (pos1[best_i] + 950u) : (pos1[best_i] + static_cast<uint32_t>(l1));
            uint32_t rp = gpu_rescue_mate_pos(d_ref_2bit, total_len, s2, l2, tr, wb, we);
            if (rp != 0xFFFFFFFFu) {
                uint16_t rnm = 0; uint32_t radj = rp;
                int rsc = score_candidate_fast_or_sw(d_ref_2bit, total_len, s2, l2, rp, tr, rnm, radj);
                if (rsc >= 30 && best_s1 + rsc >= unpaired_tot) {
                    win_p1 = pos1[best_i]; win_r1 = rev1[best_i]; win_s1 = best_s1;
                    win_p2 = rp; win_r2 = tr; win_s2 = rsc;
                    proper = 1u;
                    rescued = true;
                }
            }
        }
        if (!rescued && best_j >= 0 && best_s2 >= l2 / 2) {
            uint8_t tr = 1u - rev2[best_j];
            uint32_t wb = (rev2[best_j] == 0u) ? pos2[best_j]
                                               : ((pos2[best_j] > 900u) ? (pos2[best_j] - 900u) : 0u);
            uint32_t we = (rev2[best_j] == 0u) ? (pos2[best_j] + 950u) : (pos2[best_j] + static_cast<uint32_t>(l2));
            uint32_t rp = gpu_rescue_mate_pos(d_ref_2bit, total_len, s1, l1, tr, wb, we);
            if (rp != 0xFFFFFFFFu) {
                uint16_t rnm = 0; uint32_t radj = rp;
                int rsc = score_candidate_fast_or_sw(d_ref_2bit, total_len, s1, l1, rp, tr, rnm, radj);
                if (rsc >= 30 && best_s2 + rsc >= unpaired_tot) {
                    win_p1 = rp; win_r1 = tr; win_s1 = rsc;
                    win_p2 = pos2[best_j]; win_r2 = rev2[best_j]; win_s2 = best_s2;
                    proper = 1u;
                    rescued = true;
                }
            }
        }
        if (!rescued) {
            if (best_i >= 0) { win_p1 = pos1[best_i]; win_r1 = rev1[best_i]; win_s1 = best_s1; }
            if (best_j >= 0) { win_p2 = pos2[best_j]; win_r2 = rev2[best_j]; win_s2 = best_s2; }
        }
    }

    // Finalize AlnRecord & exact CIGAR for R1 and R2
    auto calc_mapq = [](int as, int xs, bool prop) -> uint8_t {
        if (as < 30) return 0u;
        int eff_xs = (xs > 29) ? xs : 29;
        int diff = as - eff_xs;
        if (diff <= 0) return 0u;
        int q = static_cast<int>(1.505f * static_cast<float>(diff));
        if (prop && q > 0) q += 6;
        return static_cast<uint8_t>(q > 60 ? 60 : q);
    };

    AlnRecord rec1{}, rec2{};
    rec1.global_pos = win_p1; rec1.score = win_s1; rec1.sub_score = win_sub1;
    rec1.is_rev = win_r1; rec1.is_proper = proper;
    rec1.mapq = (win_p1 != 0xFFFFFFFFu) ? calc_mapq(win_s1, win_sub1, proper != 0) : 0u;

    rec2.global_pos = win_p2; rec2.score = win_s2; rec2.sub_score = win_sub2;
    rec2.is_rev = win_r2; rec2.is_proper = proper;
    rec2.mapq = (win_p2 != 0xFFFFFFFFu) ? calc_mapq(win_s2, win_sub2, proper != 0) : 0u;

    if (win_p1 != 0xFFFFFFFFu) {
        compute_winning_cigar(d_ref_2bit, total_len, s1, l1, win_p1, win_r1, rec1,
                              d_cigars + static_cast<size_t>(r1) * MAX_CIGAR_OPS);
    }
    if (win_p2 != 0xFFFFFFFFu) {
        compute_winning_cigar(d_ref_2bit, total_len, s2, l2, win_p2, win_r2, rec2,
                              d_cigars + static_cast<size_t>(r2) * MAX_CIGAR_OPS);
    }

    d_recs[r1] = rec1;
    d_recs[r2] = rec2;
}

} // namespace

void GpuAligner::upload_index(const GenomeIndex& idx) {
    free_all();
    Timer t0;
    win_w = idx.win_w;
    bucket_bits = idx.bucket_bits;
    total_len = idx.total_len;
    vram_index_bytes = idx.gpu_bytes();

    CUDA_CHECK(cudaMalloc(&d_ref_2bit, idx.ref_2bit.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bucket_off, idx.bucket_off.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_key_fp, idx.key_fp.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_key_off, idx.key_off.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_postings, idx.postings.size() * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_ref_2bit, idx.ref_2bit.data(), idx.ref_2bit.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bucket_off, idx.bucket_off.data(), idx.bucket_off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_key_fp, idx.key_fp.data(), idx.key_fp.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_key_off, idx.key_off.data(), idx.key_off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_postings, idx.postings.data(), idx.postings.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    std::printf("[gpu-idx] Uploaded %.2f MB genome index to VRAM in %.1f ms (%.2f GB / %.2f GB VRAM free)\n",
                static_cast<double>(vram_index_bytes) / (1024.0 * 1024.0), t0.ms(),
                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(tot_b) / (1024.0 * 1024.0 * 1024.0));
}

void GpuAligner::ensure_batch_buffers(int n_pairs, size_t n_bases) {
    if (n_pairs > alloc_pairs) {
        if (d_roff) CUDA_CHECK(cudaFree(d_roff));
        if (d_rlen) CUDA_CHECK(cudaFree(d_rlen));
        if (d_cand_pos) CUDA_CHECK(cudaFree(d_cand_pos));
        if (d_cand_rev) CUDA_CHECK(cudaFree(d_cand_rev));
        if (d_cand_votes) CUDA_CHECK(cudaFree(d_cand_votes));
        if (d_recs) CUDA_CHECK(cudaFree(d_recs));
        if (d_cigars) CUDA_CHECK(cudaFree(d_cigars));

        alloc_pairs = n_pairs;
        size_t nr = static_cast<size_t>(2 * alloc_pairs);
        CUDA_CHECK(cudaMalloc(&d_roff, nr * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_rlen, nr * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_pos, nr * MAX_CAND * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_rev, nr * MAX_CAND * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_votes, nr * MAX_CAND * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_recs, nr * sizeof(AlnRecord)));
        CUDA_CHECK(cudaMalloc(&d_cigars, nr * MAX_CIGAR_OPS * sizeof(uint32_t)));
    }
    if (n_bases > alloc_bases) {
        if (d_seq) CUDA_CHECK(cudaFree(d_seq));
        alloc_bases = n_bases + (4 << 20);
        CUDA_CHECK(cudaMalloc(&d_seq, alloc_bases));
    }
}

void GpuAligner::align_batch(const ReadBatch& batch,
                             const AlignParams& params,
                             std::vector<AlnRecord>& recs_out,
                             std::vector<uint32_t>& cigars_out,
                             AlignStats& stats) {
    const int np = batch.n_pairs;
    const int nr = 2 * np;
    if (np <= 0) return;

    ensure_batch_buffers(np, batch.seq_2bit.size());

    Timer t_h2d;
    CUDA_CHECK(cudaMemcpy(d_seq, batch.seq_2bit.data(), batch.seq_2bit.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roff, batch.read_off.data(), nr * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rlen, batch.read_len.data(), nr * sizeof(uint16_t), cudaMemcpyHostToDevice));
    stats.ms_h2d += t_h2d.ms();

    Timer t_seed;
    int g_seed = (nr + 255) / 256;
    gpu_seed_chain_kernel<<<g_seed, 256>>>(
        d_ref_2bit, d_bucket_off, d_key_fp, d_key_off, d_postings,
        d_seq, d_roff, d_rlen, d_cand_pos, d_cand_rev, d_cand_votes,
        nr, win_w, bucket_bits, total_len);
    CUDA_CHECK(cudaStreamSynchronize(0));
    stats.ms_gpu_seed += t_seed.ms();

    Timer t_sw;
    int g_sw = (np + 255) / 256;
    gpu_pair_sw_cigar_kernel<<<g_sw, 256>>>(
        d_ref_2bit, d_seq, d_roff, d_rlen, d_cand_pos, d_cand_rev, d_cand_votes,
        d_recs, d_cigars, np, total_len, params.max_insert, params.unpaired_pen);
    CUDA_CHECK(cudaStreamSynchronize(0));
    stats.ms_gpu_sw += t_sw.ms();

    Timer t_d2h;
    recs_out.resize(nr);
    cigars_out.resize(static_cast<size_t>(nr) * MAX_CIGAR_OPS);
    CUDA_CHECK(cudaMemcpy(recs_out.data(), d_recs, nr * sizeof(AlnRecord), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cigars_out.data(), d_cigars, static_cast<size_t>(nr) * MAX_CIGAR_OPS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    stats.ms_d2h += t_d2h.ms();

    stats.total_pairs += static_cast<uint64_t>(np);
    for (int r = 0; r < nr; ++r) {
        if (recs_out[r].global_pos != 0xFFFFFFFFu) {
            ++stats.mapped_reads;
            if (recs_out[r].mapq >= 20u) ++stats.mapq_ge20;
            if (recs_out[r].n_cigar > 1u) {
                const uint32_t* cg = &cigars_out[static_cast<size_t>(r) * MAX_CIGAR_OPS];
                for (uint8_t ci = 0; ci < recs_out[r].n_cigar; ++ci) {
                    uint32_t op = cg[ci] & 0xFu;
                    if (op == 1u || op == 2u) { ++stats.indels_called; break; }
                }
            }
        }
    }
    for (int p = 0; p < np; ++p) {
        if (recs_out[2 * p].is_proper) ++stats.proper_pairs;
    }
}

void GpuAligner::free_all() {
    auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
    cf(d_ref_2bit); cf(d_bucket_off); cf(d_key_fp); cf(d_key_off); cf(d_postings);
    cf(d_seq); cf(d_roff); cf(d_rlen);
    cf(d_cand_pos); cf(d_cand_rev); cf(d_cand_votes);
    cf(d_recs); cf(d_cigars);
    alloc_pairs = 0;
    alloc_bases = 0;
}

AlignStats align_paired_fastq_gpu(const GenomeIndex& idx,
                                  const std::string& r1_path,
                                  const std::string& r2_path,
                                  const std::string& out_sam_bam,
                                  const AlignParams& params,
                                  int sort_threads,
                                  const std::string& region) {
    Timer t_all;
    AlignStats stats;

    GpuAligner gpu;
    gpu.upload_index(idx);

    PairedFastqReader reader;
    reader.open(r1_path, r2_path, params.gpu_bgzf);

    SamBamWriter writer;
    writer.open(idx, out_sam_bam, sort_threads);
    writer.set_region(idx, region);

    // Double-buffered CPU-reader + GPU-aligner pipeline!
    // While the GPU aligns batch `cur`, a background CPU thread decodes the NEXT FASTQ batch `nxt`!
    ReadBatch batches[2];
    std::vector<AlnRecord> recs;
    std::vector<uint32_t> cigars;

    Timer t_r0;
    bool has_cur = reader.read_batch(batches[0], params.batch_pairs);
    stats.ms_io_read += t_r0.ms();

    int cur = 0;
    uint64_t next_report_pairs = 5000000ULL;
    while (has_cur) {
        int nxt = 1 - cur;
        bool has_nxt = false;
        double ms_next_read = 0.0;

        // Overlap next FASTQ decompression with current GPU alignment!
        std::thread rd_th([&]() {
            Timer tr;
            has_nxt = reader.read_batch(batches[nxt], params.batch_pairs);
            ms_next_read = tr.ms();
        });

        gpu.align_batch(batches[cur], params, recs, cigars, stats);

        Timer t_wr;
        writer.write_batch(idx, batches[cur], recs, cigars);
        stats.ms_io_write += t_wr.ms();

        rd_th.join();
        stats.ms_io_read += ms_next_read;
        has_cur = has_nxt;
        cur = nxt;

        if (stats.total_pairs >= next_report_pairs) {
            double el_s = t_all.ms() * 1e-3;
            double rps = (2.0 * static_cast<double>(stats.total_pairs)) / std::max(0.001, el_s);
            double map_pct = 100.0 * static_cast<double>(stats.mapped_reads) / std::max(1.0, 2.0 * static_cast<double>(stats.total_pairs));
            std::printf("[progress] %6.2fM pairs (%7.2fM reads) | %6.1f s | %7.0f reads/s | mapped=%.2f%% | kept=%llu pairs\n",
                        static_cast<double>(stats.total_pairs) * 1e-6,
                        2.0 * static_cast<double>(stats.total_pairs) * 1e-6,
                        el_s, rps, map_pct,
                        static_cast<unsigned long long>(writer.kept_pairs));
            std::fflush(stdout);
            next_report_pairs += 5000000ULL;
        }
    }

    Timer t_cl;
    writer.close();
    stats.ms_io_write += t_cl.ms();
    reader.close();
    stats.ms_total = t_all.ms();
    return stats;
}

} // namespace alg
