#pragma once

// src/models/qwen4/kernels/qw4_dflash_kernels.hpp — Qwen4 DFlash2 block-diffusion drafter kernels (sm_121a).
//
// PURE C++20 (ZERO <cuda_runtime.h>, ZERO CUDA vector / bf16 types). Implemented by
//   * qw4_dflash_exact.cu  (IEEE-strict: capture_tap, NVFP4 weight quantiser, BF16 linear, SwiGLU, RMSNorm, dynamic
//                           conv, fused dynamic conv + residual + RMSNorm, q/k-norm + RoPE + ring write, GQA block
//                           attention, BF16 / FP8_PerRow / NVFP4_G16 lm_head top-16, merge, selector)
//   * qw4_dflash_mma.cu    (fast-math TU: NVFP4 / BF16 W16A16 warp MMA linear + fused gate|up SwiGLU; the SM121
//                           `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` path is guarded by
//                           `__CUDA_ARCH__ >= 1200`, with a CUDA-core fallback below that)
//
// Math reference: magneto `core/kernels/dflash_ops.hip` (k_dflash_*) + `models/qwen4/src/qwen4_dflash.cpp`
// (Qwen4DFlashDrafter). Geometry (Qwen4-35B-A3B-DFlash2): 5 layers, H = 2048, 16 q heads / 2 kv heads (GQA-8),
// head_dim 128, I = 6144, NeoX RoPE theta 1e7, grouped dynamic conv (kernel 2, group size 16 => 128 groups),
// block_size 8, KV ring 2112 = 2048 + 64 slots, sliding window 2048, candidate selector rank 256 / top-16.
//
// Conventions (every function):
//   * BF16 tensors are raw uint16 bit patterns, row-major; outputs are IEEE RNE-rounded (NaN quietened).
//   * Every launcher is CUDA-Graph capture safe: no host heap allocation (on success), no cudaMalloc, no
//     synchronisation, no host read of device memory. Arguments are validated on the host BEFORE any launch; a
//     rejected call returns InvalidArgument / Unsupported and enqueues nothing. rows == 0 is a no-op (Ok).
//   * `d_params` is a DEVICE pointer to a fixed-address DFlashStepParamsDev (refreshed by one tiny async H2D before
//     a graph replay). It is never dereferenced on the host; nullptr => the explicit host arguments are used. With
//     the same values, `d_params != nullptr` and `d_params == nullptr` produce BITWISE identical results.
//
// d_params field usage per kernel (fields not listed are not read):
//   kernel                               | anchor_pos | kv_len_before | anchor_tok | split_kv | block_len
//   -------------------------------------+------------+---------------+------------+----------+-----------
//   qw4_df_dyn_conv_exact                |            |               |            |          |  seq_len (*)
//   qw4_df_dyn_conv_rmsnorm_exact        |            |               |            |          |  seq_len (*)
//   qw4_df_qk_norm_rope_ring_write_exact | if use_anchor_offset | else  |            |          |
//   qw4_df_gqa_attn_exact                |     x      |               |            |    x     |
//   qw4_df_candidate_selector_exact      |            |               |     x      |          |
//   (*) block_len > 0 restarts the causal conv every block_len rows (magneto `seq_len`); 0 => one sequence.
//   `causal_start` and `reserved` are not read by any kernel (magneto has no equivalent; the causal / non-causal
//   block mask is the per-call `is_causal`, the context lower bound is magneto's valid_pos_lo = 0).

#include "../qwen4_weights.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace stator::qwen4::dflash {

// ---------------------------------------------------------------------------------------------------------------------
// Qwen4 DFlash2 geometry defaults (the kernels themselves take every dimension as an argument)
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDfHiddenSize  = 2048;
inline constexpr uint32_t kDfNumQHeads   = 16;
inline constexpr uint32_t kDfNumKvHeads  = 2;
inline constexpr uint32_t kDfHeadDim     = 128;
inline constexpr uint32_t kDfInterDim    = 6144;
inline constexpr uint32_t kDfNumTaps     = 5;
inline constexpr uint32_t kDfBlockSize   = 8;
inline constexpr uint32_t kDfConvK       = 2;
inline constexpr uint32_t kDfConvGroup   = 16;      // channels per group (G = H / 16 = 128 groups)
inline constexpr uint32_t kDfRingCap     = 2112;    // 2048 + 64 slack slots (speculative block rows)
inline constexpr uint32_t kDfWindow      = 2048;
inline constexpr uint32_t kDfSelRank     = 256;
inline constexpr float    kDfRopeTheta   = 1.0e7f;
inline constexpr float    kDfRmsEps      = 1.0e-6f;

// ---------------------------------------------------------------------------------------------------------------------
// Kernel limits
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDfTopK           = 16;    // top-k of the lm_head / merge / selector candidate rows
inline constexpr uint32_t kDfMaxHeadRows    = 16;    // rows of one lm_head_top16 / merge call
inline constexpr uint32_t kDfMaxDraft       = 16;    // k_draft limit of the selector (== magneto kMaxDraftTokens)
inline constexpr uint32_t kDfMaxSelRank     = 256;   // selector rank limit (multiple of 4)
inline constexpr uint32_t kDfMaxHeadDim     = 256;   // attention / RoPE head_dim limit (multiple of 32)
inline constexpr uint32_t kDfMaxAttnRows    = 16;    // block_rows limit of the block attention
inline constexpr uint32_t kDfMaxSplits      = 16;    // split-KV limit of the block attention
inline constexpr uint32_t kDfMaxNormDim     = 8192;  // RMSNorm dim limit (row staged in shared memory)
inline constexpr uint32_t kDfLmHeadChunk    = 256;   // vocab rows per lm_head stage-1 tile
inline constexpr uint32_t kDfLmHeadMaxChunk = 1024;  // stage-1 blocks (device scratch: 16 x 1024 x 16 pairs)
// v25 fast lm_head stage 1 (rollback: STATOR_NO_V25_DFLASH_FAST_LMHEAD=1): h staged once per block in shared memory
// ([8 rows x H <= 2048] BF16 = 32 KiB), row tiles of 8 on blockIdx.y, <= 288 vocab chunks (fewer h fills, fewer
// stage-2 candidates). The global top-16 under qw4_df_better is independent of the chunking => bitwise == baseline.
inline constexpr uint32_t kDfLmHeadFastMaxChunk = 288;
inline constexpr uint32_t kDfLmHeadFastRows     = 8;
inline constexpr uint32_t kDfLmHeadFastMaxH     = 2048;
static_assert(kDfLmHeadFastMaxChunk >= 1u && kDfLmHeadFastMaxChunk <= kDfLmHeadMaxChunk,
              "fast lm_head chunks must fit the stage-1 scratch");
static_assert(kDfMaxHeadRows % kDfLmHeadFastRows == 0u, "fast lm_head row tiles must tile kDfMaxHeadRows");

// Packed selector output (int32 words) == magneto `d_out_pack_`: [nk | ids[16] | probs[16] (float bits)].
inline constexpr uint32_t kDfPackNkOff    = 0;
inline constexpr uint32_t kDfPackIdsOff   = 1;
inline constexpr uint32_t kDfPackProbsOff = 1 + kDfMaxDraft;
inline constexpr uint32_t kDfPackInts     = 1 + 2 * kDfMaxDraft;  // 33 words = 132 bytes
inline constexpr float    kDfMergeFloor   = -3.0e38f;             // non-finite merged logits (magneto host merge)

// ---------------------------------------------------------------------------------------------------------------------
// Device step parameters (fixed device address, one async H2D per step => graph replay == eager)
// ---------------------------------------------------------------------------------------------------------------------
struct DFlashStepParamsDev {
    int32_t  anchor_pos;     // absolute position of block row 0 (the anchor token)
    int32_t  causal_start;   // reserved for the runtime (not read by any kernel)
    int32_t  block_len;      // rows of one draft block (dyn_conv causal restart); 0 => whole call is one block
    int32_t  anchor_tok;     // anchor token id (selector chain start)
    int32_t  kv_len_before;  // context positions already ingested (ring write base when !use_anchor_offset)
    uint32_t split_kv;       // block-attention KV splits (0 => qw4_df_choose_attn_splits)
    uint32_t reserved[2];
};
static_assert(sizeof(DFlashStepParamsDev) == 32u, "DFlashStepParamsDev is 32 bytes");
static_assert(offsetof(DFlashStepParamsDev, anchor_pos) == 0u && offsetof(DFlashStepParamsDev, causal_start) == 4u &&
                  offsetof(DFlashStepParamsDev, block_len) == 8u && offsetof(DFlashStepParamsDev, anchor_tok) == 12u &&
                  offsetof(DFlashStepParamsDev, kv_len_before) == 16u && offsetof(DFlashStepParamsDev, split_kv) == 20u,
              "DFlashStepParamsDev layout is pinned");
static_assert(std::is_trivially_copyable_v<DFlashStepParamsDev> && std::is_standard_layout_v<DFlashStepParamsDev>,
              "DFlashStepParamsDev must be a POD");

// One top-16 row (AoS view of the SoA [rows, 16] id / value buffers the kernels use).
struct DFlashTopKRow {
    int32_t id[kDfTopK];
    float   val[kDfTopK];
};
static_assert(sizeof(DFlashTopKRow) == 128u, "DFlashTopKRow is 128 bytes");

// ---------------------------------------------------------------------------------------------------------------------
// Pure helpers (constexpr: shared by the host launchers, the device kernels via --expt-relaxed-constexpr, and tests)
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t qw4_df_ring_slot(uint32_t pos, uint32_t ring_cap) noexcept { return ring_cap == 0u ? 0u : pos % ring_cap; }

// Lowest context position visible to block row 0 (magneto win_lo; valid_pos_lo = 0).
constexpr uint32_t qw4_df_attn_ctx_lo(uint32_t pos0, uint32_t window) noexcept {
    return (window == 0u) ? pos0 : (pos0 > window - 1u ? pos0 - (window - 1u) : 0u);
}
// Keys scanned by the block attention: positions [ctx_lo, pos0 + T).
constexpr uint32_t qw4_df_attn_tot_keys(uint32_t pos0, uint32_t T, uint32_t window) noexcept {
    return pos0 + T - qw4_df_attn_ctx_lo(pos0, window);
}
// magneto k_dflash_block_attn_s1 visibility of key position kp for block row r (query position pos0 + r).
constexpr bool qw4_df_attn_visible(uint32_t kp, uint32_t pos0, uint32_t r, uint32_t window, bool is_causal) noexcept {
    const uint32_t q_pos = pos0 + r;
    return is_causal ? (kp <= q_pos && kp + window > q_pos) : (kp >= pos0 || kp + window > q_pos);
}
// magneto dflash_choose_attn_splits: <= 256 keys -> 8, <= 1024 -> 12, else 16, minus wave-stall buckets.
constexpr uint32_t qw4_df_choose_attn_splits(uint32_t tot_k, uint32_t T, uint32_t num_kv_heads) noexcept {
    if (T == 0u || num_kv_heads == 0u) return 1u;
    uint32_t       s       = (tot_k <= 256u) ? 8u : ((tot_k <= 1024u) ? 12u : 16u);
    const uint32_t r_tiles = (T + 7u) / 8u;
    while (s > 1u) {
        const uint32_t waves = num_kv_heads * s * r_tiles * 8u;
        const uint32_t rem   = waves & 2047u;
        const bool     stall = waves >= 1984u && (rem <= 64u || rem >= 1984u);
        if (!stall) break;
        --s;
    }
    return s;
}
// Splits actually used: requested (0 => heuristic), clamped to [1, max_splits] and to the keys (>= 1 key per split).
constexpr uint32_t qw4_df_effective_splits(uint32_t requested, uint32_t tot_k, uint32_t T, uint32_t num_kv_heads,
                                           uint32_t max_splits) noexcept {
    uint32_t s = requested != 0u ? requested : qw4_df_choose_attn_splits(tot_k, T, num_kv_heads);
    if (s > max_splits) s = max_splits;
    if (s > tot_k) s = tot_k;
    return s == 0u ? 1u : s;
}
// partial_f32 floats for `splits` KV splits: [q_heads][splits][T] (m, l) pairs, then [q_heads][splits][T][head_dim].
constexpr uint64_t qw4_df_attn_partial_floats(uint32_t q_heads, uint32_t head_dim, uint32_t T, uint32_t splits) noexcept {
    return uint64_t(q_heads) * splits * T * (2ull + head_dim);
}
constexpr uint64_t qw4_df_attn_partial_bytes(uint32_t q_heads, uint32_t head_dim, uint32_t T, uint32_t splits) noexcept {
    return 4ull * qw4_df_attn_partial_floats(q_heads, head_dim, T, splits);
}
// Ring-write base position of qw4_df_qk_norm_rope_ring_write_exact (`p` = HOST copy of the step params or nullptr).
constexpr int32_t qw4_df_rope_base_pos(int32_t pos0, const DFlashStepParamsDev* p, bool use_anchor_offset) noexcept {
    return p == nullptr ? pos0 : (use_anchor_offset ? p->anchor_pos : p->kv_len_before);
}
// Stage-1 blocks of the lm_head top-16 for a vocab shard of V rows: <= kDfLmHeadMaxChunk chunks of
// ceil(V / chunks) rows, recomputed so that no trailing chunk is empty.
constexpr uint32_t qw4_df_lm_head_chunks(uint32_t V) noexcept {
    if (V == 0u) return 1u;
    uint32_t c = (V + kDfLmHeadChunk - 1u) / kDfLmHeadChunk;
    if (c > kDfLmHeadMaxChunk) c = kDfLmHeadMaxChunk;
    const uint32_t sz = (V + c - 1u) / c;
    return (V + sz - 1u) / sz;
}
// Stage-1 blocks of the v25 fast lm_head path: same recipe capped at kDfLmHeadFastMaxChunk (<= the baseline count).
constexpr uint32_t qw4_df_lm_head_fast_chunks(uint32_t V) noexcept {
    if (V == 0u) return 1u;
    uint32_t c = (V + kDfLmHeadChunk - 1u) / kDfLmHeadChunk;
    if (c > kDfLmHeadFastMaxChunk) c = kDfLmHeadFastMaxChunk;
    const uint32_t sz = (V + c - 1u) / c;
    return (V + sz - 1u) / sz;
}
// Strict total order of (logit, token id) candidates: larger logit first, exact ties -> smaller id first.
constexpr bool qw4_df_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    return va > vb || (va == vb && ia < ib);
}
// E2M1 code of x / scale (magnitude clamped to 6, ties to the even magnitude index), == the stator NVFP4 quantiser.
constexpr uint32_t qw4_df_e2m1_code(float x) noexcept {
    const float a   = x < 0.0f ? -x : x;
    uint32_t    idx = 7u;
    if (!(a > 0.25f)) idx = 0u;          // [0, 0.25]       -> 0    (0.25 tie -> 0)
    else if (a < 0.75f) idx = 1u;        // (0.25, 0.75)    -> 0.5
    else if (!(a > 1.25f)) idx = 2u;     // [0.75, 1.25]    -> 1    (0.75 tie -> 1, 1.25 tie -> 1)
    else if (a < 1.75f) idx = 3u;        // (1.25, 1.75)    -> 1.5
    else if (!(a > 2.5f)) idx = 4u;      // [1.75, 2.5]     -> 2
    else if (a < 3.5f) idx = 5u;         // (2.5, 3.5)      -> 3
    else if (!(a > 5.0f)) idx = 6u;      // [3.5, 5]        -> 4
    return (x < 0.0f && idx != 0u) ? (idx | 8u) : idx;  // NaN -> 0 (fails `a > 0.25`)
}

// Register-only IEEE-754 single-precision (sin, cos) pair (STACK:0 LOCAL:0 on sm_121a).
// CUDA libdevice's sinf / cosf / sincosf embed a dynamically indexed local array inside their large-argument
// Payne-Hanek slow path (__internal_trig_reduction_slowpathf), forcing a 32-byte stack frame (`STACK:32`) on
// qw4_df_qk_rope_ring_kernel even when register pressure is tiny. This pure-register implementation uses:
//   * |x| < 2^-12     : exact small-angle identity sin(x) = x (preserving +-0.0f), cos(x) = 1.0f (< 0.5 ULP);
//   * |x| < 65536     : 3-part 105-bit FP64 Cody-Waite reduction (|q| <= 41722 => q * P1 and q * P2 are exact in FP64);
//   * |x| >= 65536    : branchless scalar-selected 192-bit Payne-Hanek reduction over 2/pi (zero local arrays);
//   * [-pi/4, pi/4]   : FP64 Taylor/Horner evaluation rounded once to IEEE FP32 (<= 1 ULP across all finite floats).
// Shared by host tests and device kernels via --expt-relaxed-constexpr (caller passes float_bits = bit_cast<uint32_t>).
constexpr void qw4_df_sincosf_bits_exact(float x, uint32_t u, float* out_sin, float* out_cos) noexcept {
    const bool     neg = (u >> 31) != 0u;
    const uint32_t ua  = u & 0x7FFFFFFFu;
    if (ua >= 0x7F800000u) {  // +-Inf or NaN -> quiet NaN
        *out_sin = x - x;
        *out_cos = x - x;
        return;
    }
    if (ua < 0x39800000u) {  // |x| < 2^-12 (incl. +-0 and subnormals)
        *out_sin = x;
        *out_cos = 1.0f;
        return;
    }
    const double ax = neg ? -double(x) : double(x);
    double       r  = 0.0;
    uint32_t     qm = 0u;
    if (ua < 0x47800000u) {  // |x| < 65536.0f: |q| <= 41722 (16 bits), P1 (27 bits) & P2 (25 bits) => q*P1, q*P2 exact
        const int64_t q  = static_cast<int64_t>(ax * 0.63661977236758134308 + 0.5);
        const double  qd = static_cast<double>(q);
        constexpr double kPio2_1 = 0x1.921fb54p+0;              // exact 27 bits: 1.57079632580280303955078125
        constexpr double kPio2_2 = 0x1.10b461p-30;              // exact 25 bits: 9.9209357395935170352458953857421875e-10
        constexpr double kPio2_3 = 0x1.a62633145c06ep-58;       // remaining 53 bits: |pi/2 - (P1 + P2 + P3)| = 4.3e-35
        r  = ((ax - qd * kPio2_1) - qd * kPio2_2) - qd * kPio2_3;
        qm = static_cast<uint32_t>(q) & 3u;
    } else {
        // |x| >= 65536.0f (unbiased exponent e in [16, 127]): kp = (e - 23) + 32 = (ua >> 23) - 118 in [25, 136].
        // 2/pi = sum_{i >= 0} kTwoOverPi[i] * 2^(-32 * (i + 1)); ext = [0, kTwoOverPi[0..7]] selected in registers.
        constexpr uint32_t kW0 = 0x00000000u, kW1 = 0xA2F9836Eu, kW2 = 0x4E441529u, kW3 = 0xFC2757D1u;
        constexpr uint32_t kW4 = 0xF534DDC0u, kW5 = 0xDB629599u, kW6 = 0x3C439041u, kW7 = 0xFE5163ABu;
        constexpr uint32_t kW8 = 0xDEBBC561u;
        const uint32_t     kp  = (ua >> 23) - 118u;
        const uint64_t     m   = uint64_t(ua & 0x007FFFFFu) | 0x00800000ULL;
        const uint32_t     idx = kp >> 5;   // 0..4
        const uint32_t     sh  = kp & 31u;  // 0..31
        const uint32_t wp    = (idx == 0u) ? 0u : (idx == 1u ? kW0 : (idx == 2u ? kW1 : (idx == 3u ? kW2 : kW3)));
        const uint32_t w0    = (idx == 0u) ? kW0 : (idx == 1u ? kW1 : (idx == 2u ? kW2 : (idx == 3u ? kW3 : kW4)));
        const uint32_t w1    = (idx == 0u) ? kW1 : (idx == 1u ? kW2 : (idx == 2u ? kW3 : (idx == 3u ? kW4 : kW5)));
        const uint32_t w2    = (idx == 0u) ? kW2 : (idx == 1u ? kW3 : (idx == 2u ? kW4 : (idx == 3u ? kW5 : kW6)));
        const uint32_t w3    = (idx == 0u) ? kW3 : (idx == 1u ? kW4 : (idx == 2u ? kW5 : (idx == 3u ? kW6 : kW7)));
        const uint32_t w4    = (idx == 0u) ? kW4 : (idx == 1u ? kW5 : (idx == 2u ? kW6 : (idx == 3u ? kW7 : kW8)));
        const uint64_t p4    = m * uint64_t(w4);
        const uint64_t p3    = m * uint64_t(w3) + (p4 >> 32);
        const uint64_t p2    = m * uint64_t(w2) + (p3 >> 32);
        const uint64_t p1    = m * uint64_t(w1) + (p2 >> 32);
        const uint64_t p0    = m * uint64_t(w0) + (p1 >> 32);
        const uint64_t pp    = (m * uint64_t(wp) + (p0 >> 32)) & 0xFFFFFFFFULL;
        const uint64_t top64 = (pp << 32) | (p0 & 0xFFFFFFFFULL);
        const uint64_t mid64 = ((p1 & 0xFFFFFFFFULL) << 32) | (p2 & 0xFFFFFFFFULL);
        const uint32_t b     = 32u - sh;  // in [1, 32] (64 - b in [32, 63]: all 64-bit shifts strictly < 64)
        const uint64_t mask  = (uint64_t(1) << b) - 1ULL;
        uint64_t       q_raw = top64 >> b;
        const uint64_t frac  = ((top64 & mask) << (64u - b)) | (mid64 >> b);
        int64_t        sfrac = 0;
        if (frac >= 0x8000000000000000ULL) {
            ++q_raw;
            sfrac = static_cast<int64_t>(frac);  // two's-complement wrap == frac - 2^64
        } else {
            sfrac = static_cast<int64_t>(frac);
        }
        qm = static_cast<uint32_t>(q_raw) & 3u;
        r  = static_cast<double>(sfrac) * 8.51530395021638647334e-20;  // (pi / 2) * 2^-64
    }
    const double r2 = r * r;
    const double sp = r * (1.0 + r2 * (-1.66666666666666657415e-01 +
                                       r2 * (8.33333333333333321769e-03 +
                                             r2 * (-1.98412698412698412525e-04 +
                                                   r2 * (2.75573192239858925156e-06 - r2 * 2.50521083854417202246e-08)))));
    const double cp = 1.0 + r2 * (-0.5 + r2 * (4.16666666666666643537e-02 +
                                               r2 * (-1.38888888888888894195e-03 +
                                                     r2 * (2.48015873015873015664e-05 - r2 * 2.75573192239858882763e-07))));
    double sv = 0.0, cv = 0.0;
    if (qm == 0u) {
        sv = sp;
        cv = cp;
    } else if (qm == 1u) {
        sv = cp;
        cv = -sp;
    } else if (qm == 2u) {
        sv = -sp;
        cv = -cp;
    } else {
        sv = -cp;
        cv = sp;
    }
    *out_sin = static_cast<float>(neg ? -sv : sv);
    *out_cos = static_cast<float>(cv);
}

// ---------------------------------------------------------------------------------------------------------------------
// Rollback toggles (read on EVERY call, never cached, == qw4_graph_ctrl.cuh discipline): a flag is "set" when the
// variable exists, is non-empty and is not exactly "0".
// ---------------------------------------------------------------------------------------------------------------------
inline bool qw4_df_env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}
// v25 fast lm_head stage 1 (SMEM-staged h, row tiles, <= 288 chunks, skip of no-op top-16 merges).
inline bool qw4_df_fast_lmhead_enabled() noexcept { return !qw4_df_env_flag_set("STATOR_NO_V25_DFLASH_FAST_LMHEAD"); }
// v25 fused dyn_conv(side) + residual + RMSNorm (qw4_df_dyn_conv_rmsnorm_exact runs the unfused pair when disabled).
inline bool qw4_df_fuse_enabled() noexcept { return !qw4_df_env_flag_set("STATOR_NO_V25_DFLASH_FUSE"); }

// ---------------------------------------------------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------------------------------------------------

// taps_bf16[r, tap_idx * H + c] = x_bf16[r, c]  (taps row stride num_taps * H; == magneto concat_taps column order).
Status qw4_df_capture_tap_exact(const CudaStream& s, BufferView x_bf16, BufferView taps_bf16, uint32_t rows,
                                uint32_t hidden_size, uint32_t tap_idx, uint32_t num_taps);

// BF16 [n_rows, k_cols] -> stator NVFP4_G16 (k_cols % 16 == 0):
//   s_tensor = amax / 2688 (1 when amax == 0 or underflows), s_block[n, b] = smallest E4M3 >= bmax / (6 s_tensor),
//   q = nearest E2M1 of w / (s_tensor * e4m3(s_block)) (ties to even magnitude index; all-zero block => code 0),
//   w_u8[n, k / 2]: low nibble = even k, high nibble = odd k. Dequant W = s_tensor * e4m3(s_block) * e2m1(q).
// NaN weights are ignored by amax and quantised to code 0. Fill a DenseWeight{w, s_block, s_tensor, n, k, NVFP4_G16}.
Status qw4_df_quantize_nvfp4_weight_exact(const CudaStream& s, BufferView w_bf16, BufferView w_u8, BufferView s_block_u8,
                                          BufferView s_tensor_f32, uint32_t n_rows, uint32_t k_cols);

// out[r, n] = bf16(sum_k x[r, k] * w[n, k])  (FP32 accumulate, rows-exact). x [rows, k_cols], w [n_rows, k_cols].
Status qw4_df_linear_bf16_exact(const CudaStream& s, BufferView x_bf16, BufferView w_bf16, BufferView out_bf16,
                                uint32_t rows, uint32_t n_rows, uint32_t k_cols);

// out[r, n] = bf16(s_tensor * sum_k x[r, k] * W[n, k]) for an NVFP4_G16 (or BF16) DenseWeight [n_rows, k_cols]
// (k_cols % 16 == 0). Warp MMA with exact BF16 dequantised weights + FP32 accumulation. `ws` is not used (may be {}).
Status qw4_df_linear_nvfp4_mma(const CudaStream& s, BufferView x_bf16, const DenseWeight& w, BufferView out_bf16,
                               BufferView ws, uint32_t rows);

// out[r, i] = bf16(silu(g) * u), g = s_g * x . Wg[i], u = s_u * x . Wu[i] (FP32, never rounded; magneto
// k_dflash_swiglu_*). Separate (w_gate, w_up) [I, H] each, or ONE fused w_gate [2 I, H] (gate rows [0, I), up rows
// [I, 2 I)) when !w_up.w.valid(). NVFP4_G16 or BF16 weights. Zero workspace.
Status qw4_df_swiglu_nvfp4_mma(const CudaStream& s, BufferView x_bf16, const DenseWeight& w_gate, const DenseWeight& w_up,
                               BufferView out_bf16, uint32_t rows);

// Elementwise out = bf16((g * sigmoid(g)) * u) on BF16 gate / up [rows, inter_dim] (sigmoid = 1 / (1 + expf(-g))).
Status qw4_df_swiglu_bf16_exact(const CudaStream& s, BufferView gate_bf16, BufferView up_bf16, BufferView out_bf16,
                                uint32_t rows, uint32_t inter_dim);

// Plain-weight RMSNorm (DFlash2 norms are `w`, NOT the trunk's `1 + w`): out = bf16(h * rsqrt(mean(h^2) + eps) * w).
//   add_residual == false: h = x.
//   add_residual == true : h = x + res (FP32), res_inout <- bf16(h), and the norm uses the FP32 h (magneto
//                          dyn_conv_res_norm). out may alias x or res_inout. dim <= kDfMaxNormDim.
Status qw4_df_rmsnorm_exact(const CudaStream& s, BufferView x_bf16, BufferView norm_bf16, BufferView out_bf16,
                            uint32_t rows, uint32_t dim, float eps, bool add_residual = false,
                            BufferView res_inout_bf16 = {});

// Grouped dynamic causal conv (magneto k_dflash_dyn_conv), G = hidden_size / conv_g groups of conv_g channels:
//   out[t, c] = (base[side, 0, c] + kp[t, side, 0, c / conv_g]) * x[t, c]
//             + (base[side, 1, c] + kp[t, side, 1, c / conv_g]) * x[t - 1, c]      (t_local > 0 only; conv_k == 2)
//   kp_out [rows, 2 * conv_k * G] ([side, tap, group] order), base_kernel [2, conv_k, H] ([side, tap, channel]),
//   t_local = t % block_len (d_params && block_len > 0) else t. side 0 = pre-conv, 1 = post-conv. conv_k in {1, 2}.
Status qw4_df_dyn_conv_exact(const CudaStream& s, BufferView x_bf16, BufferView kp_out_bf16, BufferView base_kernel_bf16,
                             BufferView out_bf16, uint32_t rows, uint32_t hidden_size, uint32_t conv_k, uint32_t conv_g,
                             uint32_t side, const DFlashStepParamsDev* d_params = nullptr);

// Fused qw4_df_dyn_conv_exact(x -> y) + qw4_df_rmsnorm_exact(y, norm, out, add_residual, res_inout) (magneto
// dyn_conv_res_norm), BITWISE identical to the unfused pair: per row t, y = bf16(conv(t)) (the same RNE rounding the
// unfused intermediate takes), h = y (+ res[t] when add_residual), res_inout[t] <- bf16(h), out[t] = bf16(h * rsqrt(
// mean(h^2) + eps) * norm), with the identical per-thread fmaf chain + qw4_block_sum256 order. No intermediate buffer.
//   out and res_inout must not overlap x (other rows read x[t - 1]); out MAY alias res_inout. hidden_size <=
//   kDfMaxNormDim, rows <= 65535, conv_k in {1, 2}, side in {0, 1}; d_params as qw4_df_dyn_conv_exact (block_len).
//   STATOR_NO_V25_DFLASH_FUSE=1 => the two unfused launches, with y = scratch_y_bf16 when valid (must not overlap x,
//   out or res_inout), else y = out when out does not overlap res_inout; else (out aliases res_inout, no scratch) the
//   fused kernel still runs (bitwise identical). Validation never depends on the toggle.
Status qw4_df_dyn_conv_rmsnorm_exact(const CudaStream& s, BufferView x_bf16, BufferView kp_out_bf16,
                                     BufferView base_kernel_bf16, BufferView norm_bf16, BufferView out_bf16,
                                     uint32_t rows, uint32_t hidden_size, uint32_t conv_k, uint32_t conv_g, uint32_t side,
                                     float eps, bool add_residual, BufferView res_inout_bf16,
                                     const DFlashStepParamsDev* d_params = nullptr, BufferView scratch_y_bf16 = {});

// Per-head q / k RMSNorm (shared [head_dim] weights) + NeoX half-split RoPE + KV ring write (magneto
// k_dflash_qk_rope_write_ring):
//   qkv_bf16 row layout [q heads | k heads | v heads], row stride (q_heads + 2 kv_heads) * head_dim. Callers holding
//   a k|v-only buffer pass q_heads = 0 (and write_q = false); with write_q == false a buffer too small for the full
//   stride but large enough for [rows, 2 kv_heads * head_dim] is read as k|v-only (magneto ingest layout).
//   base = qw4_df_rope_base_pos(pos0, d_params, use_anchor_offset) (read on device); row r has position base + r.
//   xn = x * rsqrt(mean(x^2) + eps) * w (FP32), inv_freq_i = expf(-logf(theta) * 2i / hd), angle = float(pos) * inv_freq,
//   y_d = xn_d cos - xn_{d+hd/2} sin (d < hd/2), y_d = xn_d cos + xn_{d-hd/2} sin (d >= hd/2).
//   write_q: q_out [rows, q_heads * hd] = bf16(y). K: k_ring[(base + r) % ring_cap, kvh * hd + d] = bf16(y).
//   V: v_ring[...] = raw BF16 copy. rows <= ring_cap. base must be >= 0.
Status qw4_df_qk_norm_rope_ring_write_exact(const CudaStream& s, BufferView qkv_bf16, BufferView q_norm_bf16,
                                            BufferView k_norm_bf16, BufferView q_out_bf16, BufferView k_ring_bf16,
                                            BufferView v_ring_bf16, uint32_t q_heads, uint32_t kv_heads,
                                            uint32_t head_dim, uint32_t ring_cap, float rms_eps, float rope_theta,
                                            uint32_t rows, int32_t pos0, const DFlashStepParamsDev* d_params,
                                            bool write_q, bool use_anchor_offset);

// GQA split-KV block attention over the KV ring (magneto k_dflash_block_attn_s1 + comb, valid_pos_lo = 0):
//   pos0 = d_params ? anchor_pos : anchor_pos arg; block row r (query position pos0 + r) attends to key positions kp
//   in [ctx_lo, pos0 + block_rows) with qw4_df_attn_visible(kp, pos0, r, window, is_causal), read from ring slot
//   kp % ring_cap (the block's own K / V must already be written). softmax(q . k / sqrt(hd)) v in FP32 (exp2 domain),
//   out [block_rows, q_heads * hd] = bf16(o / l). Requires window + block_rows - 1 <= ring_cap.
//   Splits: qw4_df_effective_splits(d_params ? split_kv : 0, ...) clamped to what partial_f32 holds
//   (qw4_df_attn_partial_bytes(..., splits)); partial_f32 == {} => 1 split, direct epilogue (same bits as combine).
Status qw4_df_gqa_attn_exact(const CudaStream& s, BufferView q_bf16, BufferView k_ring_bf16, BufferView v_ring_bf16,
                             BufferView out_bf16, BufferView partial_f32, uint32_t q_heads, uint32_t kv_heads,
                             uint32_t head_dim, uint32_t ring_cap, uint32_t window_size, uint32_t block_rows,
                             int32_t anchor_pos, const DFlashStepParamsDev* d_params, bool is_causal);

// logits[r, v] = scale_v * (h[r, :] . W[v, :]) (FP32 lane-strided fmaf chains + qw4_warp_sum); per row the top-16 by
// qw4_df_better (NaN -> -inf), descending: out_ids [rows, 16] = v + vocab_offset, out_vals [rows, 16] = logit.
// lm_head shard [V_shard, H] formats (selected by lm_head_shard.quant, NOT DenseWeight::is_fp8_row()):
//   * QuantKind::None       : w BF16 [V, H]; row_scale must be absent (else Unsupported); scale 1 (no multiply).
//   * QuantKind::FP8_PerRow : w E4M3 U8 [V, H] + row_scale F32 [V] (required, >= 4 V bytes, 4-byte aligned);
//                             scale_v = row_scale[v] (== HeadScreenState w_fp8 / row_scale).
//   * QuantKind::NVFP4_G16  : w U8 [V, H / 2] (element k at nibble k: low nibble = even k), s_block E4M3 U8
//                             [V, H / 16], H % 16 == 0; optional row_scale F32 [V] (e.g. HeadScreenState draft_s_row)
//                             and optional s_tensor F32 [1] (each validated when present). scale_v = row_scale[v] *
//                             s_tensor (one FP32 multiply when both), row_scale[v], s_tensor, or 1.
//   Other QuantKinds => Unsupported. Weights dequantise exactly (e2m1 * e4m3 / e4m3) before the FP32 fmaf.
// rows <= 16. Every row is rows-exact, and the accumulation order depends only on (format, H, h / w alignment), so
// the v25 fast stage 1 (default) and STATOR_NO_V25_DFLASH_FAST_LMHEAD=1 (baseline) are BITWISE identical.
// Uses a file-scope __device__ scratch: NOT reentrant across concurrent streams on the SAME device.
Status qw4_df_lm_head_top16_exact(const CudaStream& s, BufferView h_bf16, const DenseWeight& lm_head_shard,
                                  uint32_t vocab_offset, uint32_t rows, BufferView out_ids_i32, BufferView out_vals_f32);

// Merge two [rows, 16] candidate lists (global ids) into the top-16 of their union: non-finite -> kDfMergeFloor, order
// logit desc, id asc, then list / slot (magneto k_dflash_p2p_merge_top16 / host merge). rows <= 16.
Status qw4_df_merge_top16_exact(const CudaStream& s, BufferView ids0_i32, BufferView vals0_f32, BufferView ids1_i32,
                                BufferView vals1_f32, uint32_t rows, BufferView merged_ids_i32,
                                BufferView merged_vals_f32);

// Pairwise CandidateSelector (magneto k_dflash_cand_select, greedy T == 0, no softcap / early stop):
//   hp[s, :] = final_h[s, :] @ sel_proj^T (FP32, [k_draft, sel_rank]); prev_0 = d_params ? anchor_tok : anchor_tok arg.
//   For s = 0 .. k_draft - 1: ph = pred_cb[prev_s] * hp[s] (zero when prev_s is not a valid id),
//     l_j = sanitize(cand_vals[s, j] * output_mul) + succ_cb[cand_ids[s, j]] . ph   (j < top_k; invalid id => skipped),
//     pick = argmax_j l_j (ties -> smaller id), prob = expf(l_pick - max) / sum_j expf(l_j - max), prev_{s+1} = pick.
//   cand_ids / cand_vals rows have stride 16 (kDfTopK). out_packed_i32 [kDfPackInts]: [0] = k_draft,
//   [1 + s] = id_s, [17 + s] = float bits of prob_s; slots s >= k_draft are written 0. (magneto's greedy selector
//   writes prob 1.0; the softmax confidence exported here is the quantity its step_tau / cum_cut stop rules use.)
//   k_draft <= 16, top_k <= 16, sel_rank <= 256 and % 4 == 0, codebooks [>= vocab_size, sel_rank].
Status qw4_df_candidate_selector_exact(const CudaStream& s, BufferView final_h_bf16, BufferView sel_proj_bf16,
                                       BufferView pred_cb_bf16, BufferView succ_cb_bf16, BufferView cand_ids_i32,
                                       BufferView cand_vals_f32, uint32_t anchor_tok,
                                       const DFlashStepParamsDev* d_params, uint32_t k_draft, uint32_t vocab_size,
                                       uint32_t hidden_size, uint32_t sel_rank, uint32_t top_k, float output_mul,
                                       BufferView out_packed_i32);

// Test-only resource audit: inspects cudaFuncGetAttributes across EVERY instantiated qw4_df_* kernel in
// qw4_dflash_exact.cu and qw4_dflash_mma.cu, writing the maximum localSizeBytes (must be 0 => LOCAL:0 / spill-free),
// maximum numRegs, and number of kernels inspected.
Status qw4_df_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

} // namespace stator::qwen4::dflash
