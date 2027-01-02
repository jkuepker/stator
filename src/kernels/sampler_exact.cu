// src/kernels/sampler_exact.cu — family-agnostic `st_*` sampler kernels (greedy argmax + Mode B exact speculative
// rejection sampling), IEEE-strict (`--ftz=false --prec-div=true --prec-sqrt=true`; only `expf` / `logf` / `tanhf`
// and IEEE `/`; every separately rounded product / sum uses `__fmul_rn` / `__fadd_rn` / `__fsub_rn`).
//
// Public entry points live in kernel_dispatch.cpp (validation); this TU defines the kernels and the internal host
// launchers `stator::detail::st_launch_sample_greedy` / `st_launch_sample_mode_b` (no allocation, no sync: CUDA-graph
// capturable; launch errors -> ErrorCode::BackendError via cudaGetLastError()).
//
// ---- Common contract ----------------------------------------------------------------------------------------------
//  * Inputs: logits F32 [R, vocab_stride]; only ids i < vocab_real are ever candidates (padding is never read).
//  * softcap(x) = cap > 0 ? __fmul_rn(cap, tanhf(x / cap)) : x, applied before everything (also before greedy argmax).
//  * Comparator better(va, ia, vb, ib): NaN loses to any non-NaN; both NaN -> lower id; larger value wins; equal values
//    (+0 == -0) -> lower id. Start state (NaN, 0xFFFFFFFF); an all-NaN row yields id 0.
//  * Reductions are deterministic: per-thread ascending-id strided scans (1024 threads), `__shfl_xor_sync` 16/8/4/2/1
//    butterflies, then a fixed-order combine of the 32 per-warp partials. Only integer atomics (shared-memory
//    histograms) are used. Identical (seed, offset, inputs) give bit-identical outputs.
//
// ---- st_dispatch_sample_greedy -------------------------------------------------------------------------------------
//  Grid R x 1024 (one block per row, so row r is bitwise independent of R): out[r] = argmax_{i<vocab_real}
//  softcap(l[r, i]) under the comparator. Optional feedback slot is written by a 1-thread kernel launched afterwards.
//
// ---- st_dispatch_sample_mode_b (one sequence; one 1024-thread block; rows processed sequentially) -----------------
//  Drafts are carried IN/OUT in out_tokens: on entry out[t] (t = 0..R-2) is the draft d_t for target row t; all R-1
//  drafts are copied to shared memory before any output is written. Output: out[0..n-1] = emitted tokens (accepted
//  drafts then one corrected / bonus token), out[n..R-1] = -1, 1 <= n <= R.
//  T == 0: greedy verify — accept d_t iff d_t == greedy(row t) (same device routine as the greedy kernel); the first
//          mismatch emits greedy(row t) and stops; if all accepted, emit greedy(row R-1).
//  T  > 0: per row t, the target distribution p_t is:
//    1. z_i = softcap(l_i) / T (IEEE div), i < vocab_real; NaN logits are excluded (p = 0).
//    2. m = max z_i; e_i = (z_i == m) ? 1 : expf(__fsub_rn(z_i, m)) (e_max == 1 exactly; m = +inf gives e in {0, 1}).
//       Degenerate row (no non-NaN logit, or m == -inf): p_t := point mass at the greedy id g of row t.
//    3. top_k (0 < k < #non-NaN): keep exactly k tokens by (z desc, id asc). Monotone key(z) = sign ? ~bits :
//       bits | 0x80000000 with -0 canonicalised to +0 (so key ties == value ties). Exact 8-bit radix select on the key
//       (4 shared-histogram passes) gives the threshold key T_k; ties at T_k keep the lowest ids (8-bit radix select
//       on the id among the tie set gives the id cutoff). K1 = {key > T_k} u {key == T_k, id <= cut}.
//    4. top_p (< 1): Z1 = sum_{K1} e (fixed order); target = __fmul_rn(top_p, Z1); T_p = LARGEST key with
//       S(T_p) = sum_{i in K1, key_i >= T_p} e_i >= target (32-step bit descent from the MSB, one full pass + fixed-order
//       block sum per step; S is monotone because the reduction tree is fixed). K2 = {i in K1 : key_i >= T_p}: all ties
//       at T_p are kept and the argmax is always kept.
//    5. min_p (> 0): K3 = {i in K2 : e_i >= min_p} (== p_i >= min_p * p_max since e_max == 1).
//    6. Z = sum_{K3} e (fixed order); p_t(i) = e_i / Z for i in K3, else 0.
//    Philox4x32-10 (Random123), key = (uint32(seed), uint32(seed >> 32)), counter = (c0 = token id or 0,
//    c1 = philox_offset, c2 = row t, c3 = tag), tags ACCEPT 0x41434350 'ACCP', RESIDUAL 0x52455344 'RESD',
//    BONUS 0x424F4E53 'BONS'; only the `.x` output word is used.
//    u01(x) = __fadd_rn(__fmul_rn(float(x >> 9), 2^-23), 2^-24): 23-bit lattice (2k+1) * 2^-24, exactly representable,
//    strictly inside (0, 1) (u01(0) = 2^-24, u01(0xFFFFFFFF) = 1 - 2^-24). NOTE: the 24-bit form
//    (x >> 8) * 2^-24 + 2^-25 rounds to 1.0f at the top of the lattice (ties-to-even), which would make the Gumbel
//    noise +inf; it is deliberately NOT used. gumbel(x) = -logf(-logf(u01(x))).
//    For t = 0..R-2: pd = p_t(d) (0 if d outside [0, vocab_real)); qd = q_t(d) = draft_probs[t * vocab_stride + d],
//      NaN / negative -> 0; u = u01(philox((0, off, t, ACCP)).x); accept iff pd > 0 && (pd >= qd || __fmul_rn(u, qd)
//      < pd). Accept -> emit d, continue. Reject -> r_i = max(0, __fsub_rn(p_t(i), q_t(i))); emit argmax over
//      {r_i > 0} of __fadd_rn(logf(r_i), gumbel(philox((i, off, t, RESD)).x)); if that set is empty, argmax over
//      {p_t(i) > 0} of __fadd_rn(logf(p_t(i)), same noise); stop.
//    All accepted (or R == 1): bonus = argmax over i in K3 of __fadd_rn(w_i, gumbel(philox((i, off, R-1, BONS)).x)),
//      w_i = z_i (if m == +inf: w_i = 0 for z_i == +inf, else -inf); degenerate row -> g.
//    Gumbel-max over z restricted to K3 samples exactly from p; rejection + residual gives the exact marginal p_t
//    (zero bias) and q == p accepts with probability 1.
//
// ---- Feedback slot (optional, TokenFeedbackSlot, written by one thread after all rows) -----------------------------
//  token_ids[0..n-1] = emitted tokens, token_ids[n..7] = -1, num_emitted = n (greedy: n = R), seq_id / step_index
//  untouched, gpu_timestamp_ns = %globaltimer, then __threadfence_system(), then flags = 0x2 (ready; EOS bit 0 is
//  cleared — EOS detection is family-specific host work).

#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"
#include "stator/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace stator::detail {

inline constexpr unsigned kStFullMask   = 0xffffffffu;
inline constexpr uint32_t kStThreads    = 1024u;
inline constexpr uint32_t kStWarps      = 32u;
inline constexpr uint32_t kStNoId       = 0xFFFFFFFFu;
inline constexpr uint32_t kStTagAccept  = 0x41434350u; // 'ACCP'
inline constexpr uint32_t kStTagResid   = 0x52455344u; // 'RESD'
inline constexpr uint32_t kStTagBonus   = 0x424F4E53u; // 'BONS'
inline constexpr uint32_t kStFlagReady  = 0x2u;
// Below kStMinTemperature decoding is greedy; above kStMaxTemperature z = logit / T loses its FP32 resolution.
inline constexpr float    kStMinTemperature = 1e-5f;
inline constexpr float    kStMaxTemperature = 1e6f;

// Kernel argument block (raw pointers; passed by value).
struct StSamplerArgs {
    const float*       logits;
    const float*       draft_probs;
    int32_t*           tokens;
    TokenFeedbackSlot* feedback;
    uint32_t           rows;
    uint32_t           vocab_real;
    uint32_t           vocab_stride;
    float              temperature;
    float              top_p;
    int32_t            top_k;
    float              min_p;
    float              softcap;
    uint32_t           seed_lo;
    uint32_t           seed_hi;
    uint32_t           offset;
};

// Block-shared reduction scratch (one instance per block).
struct StBlockScratch {
    float    fv[kStWarps];
    uint32_t ui[kStWarps];
    uint32_t hist[256];
    uint32_t bc[4];
};

// Per-row filter state of the T > 0 target distribution (block-uniform).
struct StRowFilter {
    float    m;          // max z over non-NaN candidates
    float    z_norm;     // Z = sum_{K3} e (1 when not computed)
    float    min_p;      // K3: e >= min_p (0 disables: e >= 0 always)
    uint32_t g;          // greedy id (comparator argmax over z)
    uint32_t degenerate; // 1 -> p = point mass at g
    uint32_t k_key;      // K1: key > k_key || (key == k_key && id <= k_cut)
    uint32_t k_cut;
    uint32_t p_key;      // K2: K1 && key >= p_key
};

// ---- Float helpers --------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool  st_isnan(float f) { return (__float_as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u; }
__device__ __forceinline__ float st_pos_inf() { return __uint_as_float(0x7F800000u); }
__device__ __forceinline__ float st_neg_inf() { return __uint_as_float(0xFF800000u); }
__device__ __forceinline__ float st_qnan() { return __uint_as_float(0x7FC00000u); }

__device__ __forceinline__ bool st_better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = st_isnan(va);
    const bool nb = st_isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

__device__ __forceinline__ float st_softcap(float x, float cap) {
    return cap > 0.0f ? __fmul_rn(cap, tanhf(x / cap)) : x;
}

// Monotone FP32 -> uint key (larger value => larger key); NaN -> key(-inf); -0 -> key(+0).
__device__ __forceinline__ uint32_t st_order_key(float f) {
    uint32_t u = st_isnan(f) ? 0xFF800000u : __float_as_uint(f);
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

// ---- Philox4x32-10 (Random123) --------------------------------------------------------------------------------------
__device__ __forceinline__ uint4 st_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(kM0, ctr.x);
        const uint32_t lo0 = kM0 * ctr.x;
        const uint32_t hi1 = __umulhi(kM1, ctr.z);
        const uint32_t lo1 = kM1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

// Uniform strictly inside (0, 1): (x >> 9) * 2^-23 + 2^-24 (exact; see header).
__device__ __forceinline__ float st_u01(uint32_t x) {
    return __fadd_rn(__fmul_rn(static_cast<float>(x >> 9), 1.1920928955078125e-7f), 5.9604644775390625e-8f);
}

__device__ __forceinline__ float st_gumbel(uint32_t x) { return -logf(-logf(st_u01(x))); }

__device__ __forceinline__ float st_noise(uint32_t i, uint32_t off, uint32_t t, uint32_t tag, uint2 key) {
    return st_gumbel(st_philox4x32_10(make_uint4(i, off, t, tag), key).x);
}

// ---- Deterministic block reductions (blockDim == 1024; every thread must call) -------------------------------------
__device__ __forceinline__ void st_block_argmax(float& bv, uint32_t& bi, StBlockScratch& sm, uint32_t lane,
                                                uint32_t warp) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __shfl_xor_sync(kStFullMask, bv, off);
        const uint32_t oi = __shfl_xor_sync(kStFullMask, bi, off);
        if (st_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        sm.fv[warp] = bv;
        sm.ui[warp] = bi;
    }
    __syncthreads();
    float    wv = sm.fv[0];
    uint32_t wi = sm.ui[0];
#pragma unroll
    for (uint32_t w = 1u; w < kStWarps; ++w) {
        if (st_better(sm.fv[w], sm.ui[w], wv, wi)) {
            wv = sm.fv[w];
            wi = sm.ui[w];
        }
    }
    __syncthreads();
    bv = wv;
    bi = wi;
}

__device__ __forceinline__ float st_block_sum(float v, StBlockScratch& sm, uint32_t lane, uint32_t warp) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(kStFullMask, v, off));
    }
    if (lane == 0u) {
        sm.fv[warp] = v;
    }
    __syncthreads();
    float s = sm.fv[0];
#pragma unroll
    for (uint32_t w = 1u; w < kStWarps; ++w) {
        s = __fadd_rn(s, sm.fv[w]);
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ uint32_t st_block_count(uint32_t v, StBlockScratch& sm, uint32_t lane, uint32_t warp) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kStFullMask, v, off);
    }
    if (lane == 0u) {
        sm.ui[warp] = v;
    }
    __syncthreads();
    uint32_t s = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < kStWarps; ++w) {
        s += sm.ui[w];
    }
    __syncthreads();
    return s;
}

// ---- Row primitives ---------------------------------------------------------------------------------------------------
// Greedy id of one row (shared by the greedy kernel and the Mode B T == 0 path: bitwise identical results).
__device__ __forceinline__ uint32_t st_row_greedy(const float* row, uint32_t vocab, float cap, StBlockScratch& sm,
                                                  uint32_t tid, uint32_t lane, uint32_t warp) {
    float    bv = st_qnan();
    uint32_t bi = kStNoId;
    for (uint32_t i = tid; i < vocab; i += kStThreads) {
        const float v = st_softcap(row[i], cap);
        if (st_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    st_block_argmax(bv, bi, sm, lane, warp);
    return bi == kStNoId ? 0u : bi;
}

__device__ __forceinline__ float st_z(const float* row, uint32_t i, float cap, float temp) {
    return st_softcap(row[i], cap) / temp;
}

__device__ __forceinline__ float st_e(float z, float m) { return (z == m) ? 1.0f : expf(__fsub_rn(z, m)); }

__device__ __forceinline__ bool st_in_k1(const StRowFilter& f, uint32_t key, uint32_t i) {
    return key > f.k_key || (key == f.k_key && i <= f.k_cut);
}

__device__ __forceinline__ bool st_in_k3(const StRowFilter& f, uint32_t key, uint32_t i, float e) {
    return st_in_k1(f, key, i) && key >= f.p_key && e >= f.min_p;
}

// Sanitised draft probability: NaN / negative -> 0.
__device__ __forceinline__ float st_q(float q) { return q > 0.0f ? q : 0.0f; }

// p_t(i) for i < vocab_real.
__device__ __forceinline__ float st_prob_at(const StSamplerArgs& a, const StRowFilter& f, const float* row,
                                            uint32_t i) {
    if (f.degenerate != 0u) {
        return i == f.g ? 1.0f : 0.0f;
    }
    const float z = st_z(row, i, a.softcap, a.temperature);
    if (st_isnan(z)) {
        return 0.0f;
    }
    const float e = st_e(z, f.m);
    return st_in_k3(f, st_order_key(z), i, e) ? e / f.z_norm : 0.0f;
}

// Thread 0: walk the 256-bin histogram from the top (descending) or bottom (ascending) and select the bin holding the
// kk-th element. bc[0] = bin, bc[1] = elements strictly before the bin, bc[2] = elements in the bin.
__device__ __forceinline__ void st_select_bin(StBlockScratch& sm, uint32_t kk, bool descending) {
    uint32_t cum  = 0u;
    uint32_t sel  = 0u;
    uint32_t selc = 0u;
    for (uint32_t j = 0u; j < 256u; ++j) {
        const uint32_t b = descending ? 255u - j : j;
        const uint32_t h = sm.hist[b];
        if (cum + h >= kk) {
            sel  = b;
            selc = h;
            break;
        }
        cum += h;
    }
    sm.bc[0] = sel;
    sm.bc[1] = cum;
    sm.bc[2] = selc;
}

// Filter state of row `row` (block-uniform result). need_z: also compute Z = sum_{K3} e.
__device__ inline StRowFilter st_row_filter(const StSamplerArgs& a, const float* row, bool need_z, StBlockScratch& sm,
                                            uint32_t tid, uint32_t lane, uint32_t warp) {
    StRowFilter f;
    f.m          = st_neg_inf();
    f.z_norm     = 1.0f;
    f.min_p      = a.min_p;
    f.g          = 0u;
    f.degenerate = 0u;
    f.k_key      = 0u;
    f.k_cut      = kStNoId;
    f.p_key      = 0u;

    const uint32_t vocab = a.vocab_real;
    const float    cap   = a.softcap;
    const float    temp  = a.temperature;

    // Pass 1: comparator argmax over z (NaN loses) + number of non-NaN candidates.
    float    bv  = st_qnan();
    uint32_t bi  = kStNoId;
    uint32_t cnt = 0u;
    for (uint32_t i = tid; i < vocab; i += kStThreads) {
        const float z = st_z(row, i, cap, temp);
        if (!st_isnan(z)) {
            ++cnt;
            if (st_better(z, i, bv, bi)) {
                bv = z;
                bi = i;
            }
        }
    }
    st_block_argmax(bv, bi, sm, lane, warp);
    cnt = st_block_count(cnt, sm, lane, warp);
    f.g = bi == kStNoId ? 0u : bi;
    if (cnt == 0u || st_isnan(bv) || bv == st_neg_inf()) {
        f.degenerate = 1u;
        return f; // block-uniform
    }
    f.m = bv;
    const float m = bv;

    // top_k: exact radix select of the k-th largest key, then the id cutoff among the ties.
    if (a.top_k > 0 && static_cast<uint32_t>(a.top_k) < cnt) {
        uint32_t kk     = static_cast<uint32_t>(a.top_k);
        uint32_t prefix = 0u;
        uint32_t mask   = 0u;
        uint32_t eq     = 0u;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256u) {
                sm.hist[tid] = 0u;
            }
            __syncthreads();
            for (uint32_t i = tid; i < vocab; i += kStThreads) {
                const float z = st_z(row, i, cap, temp);
                if (!st_isnan(z)) {
                    const uint32_t key = st_order_key(z);
                    if ((key & mask) == prefix) {
                        atomicAdd(&sm.hist[(key >> shift) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) {
                st_select_bin(sm, kk, true);
            }
            __syncthreads();
            prefix |= sm.bc[0] << shift;
            mask |= 0xFFu << shift;
            kk -= sm.bc[1];
            eq = sm.bc[2];
            __syncthreads();
        }
        f.k_key = prefix; // kk = ties at T_k still to keep (>= 1); eq = ties at T_k
        if (eq > kk) {
            const uint32_t tkey   = prefix;
            const uint32_t max_id = vocab - 1u;
            int            top    = 0;
            while (top < 24 && (max_id >> (top + 8)) != 0u) {
                top += 8;
            }
            uint32_t id_prefix = 0u;
            uint32_t id_mask   = 0u;
            for (int shift = top; shift >= 0; shift -= 8) {
                if (tid < 256u) {
                    sm.hist[tid] = 0u;
                }
                __syncthreads();
                for (uint32_t i = tid; i < vocab; i += kStThreads) {
                    if ((i & id_mask) == id_prefix) {
                        const float z = st_z(row, i, cap, temp);
                        if (!st_isnan(z) && st_order_key(z) == tkey) {
                            atomicAdd(&sm.hist[(i >> shift) & 0xFFu], 1u);
                        }
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    st_select_bin(sm, kk, false);
                }
                __syncthreads();
                id_prefix |= sm.bc[0] << shift;
                id_mask |= 0xFFu << shift;
                kk -= sm.bc[1];
                __syncthreads();
            }
            f.k_cut = id_prefix;
        }
    }

    // top_p: largest key threshold whose kept mass reaches top_p * Z1.
    if (a.top_p < 1.0f) {
        float z1 = 0.0f;
        for (uint32_t i = tid; i < vocab; i += kStThreads) {
            const float z = st_z(row, i, cap, temp);
            if (!st_isnan(z) && st_in_k1(f, st_order_key(z), i)) {
                z1 = __fadd_rn(z1, st_e(z, m));
            }
        }
        z1 = st_block_sum(z1, sm, lane, warp);
        const float target = __fmul_rn(a.top_p, z1);
        uint32_t    thr    = 0u;
        for (int b = 31; b >= 0; --b) {
            const uint32_t cand = thr | (1u << b);
            float          s    = 0.0f;
            for (uint32_t i = tid; i < vocab; i += kStThreads) {
                const float z = st_z(row, i, cap, temp);
                if (!st_isnan(z)) {
                    const uint32_t key = st_order_key(z);
                    if (key >= cand && st_in_k1(f, key, i)) {
                        s = __fadd_rn(s, st_e(z, m));
                    }
                }
            }
            s = st_block_sum(s, sm, lane, warp);
            if (s >= target) {
                thr = cand;
            }
        }
        f.p_key = thr;
    }

    if (need_z) {
        float zs = 0.0f;
        for (uint32_t i = tid; i < vocab; i += kStThreads) {
            const float z = st_z(row, i, cap, temp);
            if (!st_isnan(z)) {
                const float e = st_e(z, m);
                if (st_in_k3(f, st_order_key(z), i, e)) {
                    zs = __fadd_rn(zs, e);
                }
            }
        }
        f.z_norm = st_block_sum(zs, sm, lane, warp);
    }
    return f;
}

// Rejected draft at row t: sample from norm(max(0, p_t - q_t)) by Gumbel-max (fallback: from p_t).
__device__ inline uint32_t st_residual_sample(const StSamplerArgs& a, const StRowFilter& f, const float* row,
                                              const float* qrow, uint32_t t, uint2 key, StBlockScratch& sm,
                                              uint32_t tid, uint32_t lane, uint32_t warp) {
    float    rv = st_qnan();
    uint32_t ri = kStNoId;
    float    pv = st_qnan();
    uint32_t pi = kStNoId;
    for (uint32_t i = tid; i < a.vocab_real; i += kStThreads) {
        const float p = st_prob_at(a, f, row, i);
        if (p > 0.0f) {
            const float n = st_noise(i, a.offset, t, kStTagResid, key);
            const float r = __fsub_rn(p, st_q(qrow[i]));
            if (r > 0.0f) {
                const float v = __fadd_rn(logf(r), n);
                if (st_better(v, i, rv, ri)) {
                    rv = v;
                    ri = i;
                }
            }
            const float v2 = __fadd_rn(logf(p), n);
            if (st_better(v2, i, pv, pi)) {
                pv = v2;
                pi = i;
            }
        }
    }
    st_block_argmax(rv, ri, sm, lane, warp);
    st_block_argmax(pv, pi, sm, lane, warp);
    if (ri != kStNoId) {
        return ri;
    }
    return pi != kStNoId ? pi : f.g;
}

// Bonus token of row t: Gumbel-max over K3 of w_i = z_i.
__device__ inline uint32_t st_bonus_sample(const StSamplerArgs& a, const StRowFilter& f, const float* row, uint32_t t,
                                           uint2 key, StBlockScratch& sm, uint32_t tid, uint32_t lane,
                                           uint32_t warp) {
    if (f.degenerate != 0u) {
        return f.g; // block-uniform
    }
    const bool m_inf = f.m == st_pos_inf();
    float      bv    = st_qnan();
    uint32_t   bi    = kStNoId;
    for (uint32_t i = tid; i < a.vocab_real; i += kStThreads) {
        const float z = st_z(row, i, a.softcap, a.temperature);
        if (!st_isnan(z)) {
            const float e = st_e(z, f.m);
            if (st_in_k3(f, st_order_key(z), i, e)) {
                const float w = m_inf ? (z == f.m ? 0.0f : st_neg_inf()) : z;
                const float v = __fadd_rn(w, st_noise(i, a.offset, t, kStTagBonus, key));
                if (st_better(v, i, bv, bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
    }
    st_block_argmax(bv, bi, sm, lane, warp);
    return bi == kStNoId ? f.g : bi;
}

// Single-thread feedback publish (payload, timestamp, system fence, then the ready flag).
__device__ __forceinline__ void st_write_feedback(TokenFeedbackSlot* slot, const int32_t* toks, uint32_t n) {
    volatile TokenFeedbackSlot* vs = slot;
#pragma unroll
    for (uint32_t j = 0u; j < kMaxTokensPerStep; ++j) {
        vs->token_ids[j] = j < n ? toks[j] : -1;
    }
    vs->num_emitted = n;
    unsigned long long ts = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts));
    vs->gpu_timestamp_ns = static_cast<uint64_t>(ts);
    __threadfence_system();
    vs->flags = kStFlagReady;
}

// ---- Kernels ------------------------------------------------------------------------------------------------------------
// Greedy argmax: grid R x 1024, one block per row.
__launch_bounds__(1024)
__global__ void st_sample_greedy_rows(StSamplerArgs a) {
    __shared__ StBlockScratch sm;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t r    = blockIdx.x;
    const float*   row  = a.logits + static_cast<size_t>(r) * a.vocab_stride;
    const uint32_t g    = st_row_greedy(row, a.vocab_real, a.softcap, sm, tid, lane, warp);
    if (tid == 0u) {
        a.tokens[r] = static_cast<int32_t>(g);
    }
}

// Greedy feedback publish: 1 thread, launched after st_sample_greedy_rows in stream order (n = R).
__global__ void st_sample_greedy_feedback(const int32_t* tokens, TokenFeedbackSlot* slot, uint32_t rows) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        int32_t toks[kMaxTokensPerStep];
#pragma unroll
        for (uint32_t j = 0u; j < kMaxTokensPerStep; ++j) {
            toks[j] = j < rows ? tokens[j] : -1;
        }
        st_write_feedback(slot, toks, rows);
    }
}

// Mode B verify of one sequence: one 1024-thread block, rows processed sequentially. All control flow below depends
// only on block-uniform values (broadcast reduction results / shared drafts), so every barrier is reached by all.
__launch_bounds__(1024)
__global__ void st_sample_mode_b(StSamplerArgs a) {
    __shared__ StBlockScratch sm;
    __shared__ int32_t        s_draft[kMaxTokensPerStep];
    __shared__ int32_t        s_emit[kMaxTokensPerStep];
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t warp   = tid >> 5;
    const uint32_t rows   = a.rows;
    const bool     greedy = !(a.temperature >= kStMinTemperature);
    const uint2    key    = make_uint2(a.seed_lo, a.seed_hi);

    if (tid + 1u < rows) {
        s_draft[tid] = a.tokens[tid]; // drafts are read before any output is written
    }
    __syncthreads();

    uint32_t n       = 0u;
    bool     stopped = false;
    for (uint32_t t = 0u; t + 1u < rows; ++t) {
        const float*  row    = a.logits + static_cast<size_t>(t) * a.vocab_stride;
        const int32_t d      = s_draft[t];
        int32_t       emit   = 0;
        bool          accept = false;
        if (greedy) {
            const uint32_t g = st_row_greedy(row, a.vocab_real, a.softcap, sm, tid, lane, warp);
            accept           = d >= 0 && static_cast<uint32_t>(d) == g;
            emit             = static_cast<int32_t>(g);
        } else {
            const StRowFilter f    = st_row_filter(a, row, true, sm, tid, lane, warp);
            const float*      qrow = a.draft_probs + static_cast<size_t>(t) * a.vocab_stride;
            float             pd   = 0.0f;
            float             qd   = 0.0f;
            if (d >= 0 && static_cast<uint32_t>(d) < a.vocab_real) {
                pd = st_prob_at(a, f, row, static_cast<uint32_t>(d));
                qd = st_q(qrow[d]);
            }
            const float u = st_u01(st_philox4x32_10(make_uint4(0u, a.offset, t, kStTagAccept), key).x);
            accept        = pd > 0.0f && (pd >= qd || __fmul_rn(u, qd) < pd);
            if (accept) {
                emit = d;
            } else {
                emit = static_cast<int32_t>(st_residual_sample(a, f, row, qrow, t, key, sm, tid, lane, warp));
            }
        }
        if (tid == 0u) {
            s_emit[n] = emit;
        }
        ++n;
        if (!accept) {
            stopped = true;
            break;
        }
    }
    if (!stopped) {
        const uint32_t t   = rows - 1u;
        const float*   row = a.logits + static_cast<size_t>(t) * a.vocab_stride;
        uint32_t       b   = 0u;
        if (greedy) {
            b = st_row_greedy(row, a.vocab_real, a.softcap, sm, tid, lane, warp);
        } else {
            const StRowFilter f = st_row_filter(a, row, false, sm, tid, lane, warp);
            b                   = st_bonus_sample(a, f, row, t, key, sm, tid, lane, warp);
        }
        if (tid == 0u) {
            s_emit[n] = static_cast<int32_t>(b);
        }
        ++n;
    }
    if (tid == 0u) {
        for (uint32_t j = 0u; j < rows; ++j) {
            a.tokens[j] = j < n ? s_emit[j] : -1;
        }
        if (a.feedback != nullptr) {
            st_write_feedback(a.feedback, s_emit, n);
        }
    }
}

// ---- Internal host launchers (arguments already validated by kernel_dispatch.cpp) ------------------------------------
namespace {

StSamplerArgs st_make_args(const SamplerDispatchParams& p) {
    StSamplerArgs a{};
    a.logits       = p.logits_f32.dev_ptr<const float>();
    a.draft_probs  = p.draft_probs_f32.valid() ? p.draft_probs_f32.dev_ptr<const float>() : nullptr;
    a.tokens       = p.out_tokens_i32.dev_ptr<int32_t>();
    a.feedback     = p.out_feedback.valid() ? p.out_feedback.dev_ptr<TokenFeedbackSlot>() : nullptr;
    a.rows         = p.rows;
    a.vocab_real   = p.vocab_real;
    a.vocab_stride = p.vocab_stride;
    a.temperature  = (p.temperature >= kStMinTemperature) ? std::min(p.temperature, kStMaxTemperature) : 0.0f;
    a.top_p        = p.top_p;
    a.top_k        = p.top_k;
    a.min_p        = p.min_p;
    a.softcap      = p.logit_softcap;
    a.seed_lo      = static_cast<uint32_t>(p.philox_seed & 0xFFFFFFFFull);
    a.seed_hi      = static_cast<uint32_t>(p.philox_seed >> 32);
    a.offset       = p.philox_offset;
    return a;
}

Status st_launch_status(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError,
                           std::string(what) + ": " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")");
    }
    return Status::Ok();
}

} // namespace

Status st_launch_sample_greedy(void* raw_stream, const SamplerDispatchParams& p) {
    const cudaStream_t  s = static_cast<cudaStream_t>(raw_stream);
    const StSamplerArgs a = st_make_args(p);
    st_sample_greedy_rows<<<a.rows, kStThreads, 0, s>>>(a);
    Status st = st_launch_status("st_sample_greedy_rows launch");
    if (!st.ok()) {
        return st;
    }
    if (a.feedback != nullptr) {
        st_sample_greedy_feedback<<<1, 1, 0, s>>>(a.tokens, a.feedback, a.rows);
        st = st_launch_status("st_sample_greedy_feedback launch");
    }
    return st;
}

Status st_launch_sample_mode_b(void* raw_stream, const SamplerDispatchParams& p) {
    const cudaStream_t  s = static_cast<cudaStream_t>(raw_stream);
    const StSamplerArgs a = st_make_args(p);
    st_sample_mode_b<<<1, kStThreads, 0, s>>>(a);
    return st_launch_status("st_sample_mode_b launch");
}

} // namespace stator::detail
