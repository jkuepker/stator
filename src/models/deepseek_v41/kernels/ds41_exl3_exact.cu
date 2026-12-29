// src/models/deepseek_v41/kernels/ds41_exl3_exact.cu — DeepSeek-V4.1-Flash-1214 EXL3 v3 `mul1` linear & fused MoE
// (contract docs/plans/2026-12-16-deepseek-v41-math-contracts.md §1, §4.2). IEEE-strict TU (AGENTS.md §1.4:
// `--ftz=false --prec-div=true --prec-sqrt=true`, never fast-math intrinsics; explicit __fmul_rn / __fadd_rn / fmaf so
// `--fmad=true` contraction can never change a rounding point).
//
// Owns: argument validation, exact/MMA dispatch, block-128 Sylvester rotations, the rows-exact EXL3 GEMV, the exact
// trellis unpacker, asymmetric SwiGLU, deterministic expert grouping / bucketing and the fixed-order slot reduction.
// ds41_exl3_mma.cu only provides the sm_121a `mma.sync.m16n8k16` prefill GEMM (f16 A @ Wq -> f32), so rotations,
// SwiGLU and the reduction are bit-identical between the exact and the MMA paths; only the GEMM accumulation differs.
//
// ---- Trellis decode (contract §1.2–§1.4; verified bit-exact against tools/eval/dsv41_reference.py) ----------------
//   Lane l of a warp owns stream positions p = 8 l + j (j = 0..7) of a 16x16 tile. Its eight 16-bit states are all
//   inside the bit window [S, S + 16 + rel_7) with S = (E(8 l) - 16) mod R_bits and rel_j = E(8 l + j) - E(8 l), a
//   lane-INDEPENDENT compile-time constant (also for the K2 = 5 half-bit E(p)). The window spans <= 64 bits:
//     K2 = 5 / 6  : 2 words (i0, i0 + 1), S & 31 + 16 + rel_7 <= 64 for every lane (w2 := 0)
//     K2 = 10 / 12: 3 words (i0, i0 + 1, i0 + 2) (circular mod 4 K2)
//   win = funnel(w1, w0, S & 31) : funnel(w2, w1, S & 31) (MSB = stream bit S); state_j = (win >> (48 - rel_j)) & 0xFFFF.
//   mul1: h = __dp4a(s * 0x83DCD12D, 0x01010101, 0x6400) is the exact FP16 bit pattern of 1024 + byte_sum, and
//   __hfma2(h, 0x1EEE, 0xC931) is one RNE rounding == the reference FP64 table for all 65,536 states. NOTE: the
//   contract's decimal for 0x1EEE ("0.00579071044921875") is a typo; 0x1EEE = 1774 * 2^-18 = 0.0067672729..., and
//   only the bit patterns are used here.
//   Fragment mapping (§1.3): j = 0..3 -> n = l / 4, k = 2 (l % 4) + {0, 1, 8, 9}; j = 4..7 -> n = l / 4 + 8 (same k).
//   Pairs (j, j + 1) form one half2 == one mma.m16n8k16 B register.
//
// ---- Rotations ---------------------------------------------------------------------------------------------------
//   One warp per 128-element block, lane l owns elements 4 l .. 4 l + 3: Sylvester stages 1, 2 in registers, stages
//   4 .. 64 via __shfl_xor_sync(.., 1 .. 16) (separable H_128 = H_2^(x)7; lo' = lo + hi, hi' = lo - hi). FP32 math.
//     prerot : out_f16 = f16_rn( FWHT(x * suh) * fp32(1/sqrt(128)) )
//     postrot: out     = (FWHT(y~) * fp32(1/sqrt(128))) * svh          (+ old out when accum)
//
// ---- Rows-exact GEMV (rows <= 8 || strict_exact) ------------------------------------------------------------------
//   THE per-column reduction (identical in every variant below, so all of them are bitwise interchangeable):
//     warp w of an 8-warp CTA owns k-tiles [w kt/8, (w + 1) kt/8); per lane and per row, the two FP32 accumulators of
//     columns l/4 and l/4 + 8 of a 16-column tile advance with an fmaf chain in ascending k (4 fmaf per k-tile in the
//     order (2q, 2q+1, 2q+8, 2q+9)); then xor(1), xor(2) lane reduction and a fixed warp 0..7 __fadd_rn SMEM sum.
//   v1 tile-block GEMV (wave 1): a CTA covers `ntpc` consecutive nt tiles (1, 2, 4 or 8 = 16..128 columns; the 8 tiles
//   of one k-tile row are contiguous: 640 / 768 / 1280 / 1536 B = whole 128 B lines). Per k-tile a warp loads each
//   active row's activations ONCE into registers and reuses them across the pass's NT tiles (NT = 8 / 8 / 4 / 2 for
//   MaxRows MR = 1 / 2 / 4 / 8, i.e. <= 32 FP32 accumulators per lane), with the next k-tile's words prefetched.
//     * ntpc == 8 (one full Hadamard block): optional FUSED postrot epilogue (FWHT_128 * svh straight to y / z~, no
//       scratch_f32 round trip, no postrot launch) and the fused MoE gate/up kernel (w1 -> SMEM, w3 -> SMEM,
//       postrot(svh1/svh3) + asymmetric SwiGLU + prerot(suh2) -> F16 a~, no gt / ut traffic, no swiglu launch).
//     * small N (N / 128 < 24 blocks for dense; < 24 CTAs estimated for MoE): ntpc = 1..8 chosen so the grid keeps
//       >= 48 CTAs on GB10's 48 SMs, raw F32 partial columns + the shared postrot / swiglu kernels.
//   Wave 7: MoE decode with MaxRows <= 4 runs both fused kernels on gemv_block_opt (uint4 line loads + SMEM stage, two
//   k-tile rows in flight), bitwise identical; rollback STATOR_NO_DSV41_W7_EXL3_OPT=1 (read on every call).
//   Path choice depends only on (K, N, K2, top_k, expert count, flags) and never changes a bit; MaxRows comes from the
//   row count, and each row keeps its own accumulator chain, so row t of an R-row call is BITWISE identical to a
//   1-row call (G0). Rollback: STATOR_NO_DS41_EXL3_FUSED_GEMV=1 (read on every call) forces the raw + postrot path
//   everywhere — bitwise identical by construction (tested).
//
// ---- MoE (contract §4.2; header semantics) -----------------------------------------------------------------------
//   per (row r, slot s), e = ids[r, s]:  x1~ = prerot(x_r, suh1[e]), x3~ = prerot(x_r, suh3[e])
//     g = min(postrot(x1~ @ Wq1[e], svh1[e]), L), u = clamp(postrot(x3~ @ Wq3[e], svh3[e]), -L, L)
//     a = silu(g) * u = g / (1 + expf(-g)) * u;   a~ = prerot(a, suh2[e]);   z = postrot(a~ @ Wq2[e], svh2[e])
//   y[r] = (accum ? y[r] : 0) + wt[r,0] z_0 + wt[r,1] z_1 + ...   (fixed slot order, separate __fmul_rn / __fadd_rn)
//   Expert ids outside [0, E) contribute nothing. Exact path: per-expert groups of <= cap pairs (cap = MaxRows =
//   1 / 2 / 4 / 8 for rows = 1 / 2 / 3..4 / >= 5; each expert's weights streamed once per group). MMA path:
//   deterministic stable counting sort of pairs by expert into BM = 64-row tiles (ds41_exl3_mma.cu; FP8 E4M3
//   m16n8k32 by default, in-place per-row activation quantisation; STATOR_NO_DS41_FP8_MMA=1 -> FP16 m16n8k16).
//   Shared expert: identical pipeline with E = 1, weight 1.0, scratch = exl3_moe_scratch_bytes(rows, K, N, 1).
//   Wave 2A prefill scratch diet (MMA path only; decode / verify untouched):
//     * FP8 for w1 / w3 decided by K, FP8 for w2 decided by N (quantiser and GEMM always agree).
//     * xa / xb: one fused prerot(suh1, suh3) + per-row E4M3 kernel (x read once per pair, no F16 round trip).
//     * BF16 scratch (default; STATOR_NO_DS41_EXL3_BF16_MOE_SCRATCH=1 -> wave-1 F32 raw scratch): w1 / w3 epilogues
//       post-rotate to BF16 g / u; one kernel does SwiGLU + prerot(suh2) (+ E4M3) -> a~; w2 post-rotates to BF16
//       z~ (routed, combine reads BF16) or straight into F32 y (shared expert, no z~ / combine at all).
//   All within the existing exl3_moe_scratch_bytes layout (BF16 tensors use the first half of their F32 slots).

#include "dsv41_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::deepseek_v41::kernels {

namespace detail::exl3 {

// ---------------------------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kFullMask    = 0xffffffffu;
inline constexpr uint32_t kHad         = 128u;
inline constexpr float    kInvSqrt128  = 0.08838834764831845f;
inline constexpr uint32_t kMul1Mult    = 0x83DCD12Du;
inline constexpr uint32_t kMul1Scale2  = 0x1EEE1EEEu;  // half2(0x1EEE, 0x1EEE) = 1774 * 2^-18
inline constexpr uint32_t kMul1Bias2   = 0xC931C931u;  // half2(0xC931, 0xC931) = -10.3828125
inline constexpr uint32_t kGemvWarps     = 8u;
inline constexpr uint32_t kGemvThreads   = kGemvWarps * 32u;
inline constexpr uint32_t kMR            = 8u;            // max rows (pairs) per GEMV group
inline constexpr uint32_t kGroupInts     = 2u + kMR;      // [expert, count, buf0..buf7]
inline constexpr uint32_t kGroupHdr      = 4u;            // groups[0] = n_groups
inline constexpr uint32_t kMaxExperts    = 4096u;         // SMEM tables in the grouping / bucketing kernels
inline constexpr uint32_t kRotWarps      = 8u;
inline constexpr uint32_t kRotThreads    = kRotWarps * 32u;
inline constexpr uint32_t kMaxGridY      = 65535u;
inline constexpr uint32_t kMaxGridX      = 1u << 20;      // grid-stride kernels
inline constexpr uint32_t kTilesPerBlock = kHad / 16u;    // 8 nt tiles = one 128-column Hadamard block
inline constexpr uint32_t kFusedMinCtas  = 24u;           // 128-column fused CTAs needed before fusing
inline constexpr uint32_t kTargetCtas    = 48u;           // GB10 SM count: unfused tile width keeps >= 48 CTAs

// MMA prefill GEMM (ds41_exl3_mma.cu): C[m, :] = A[m, :] @ Wq[expert] (FP32 accumulate), m in BM = 64-row tiles.
//   A row r lives at a + r * 2k bytes: F16 [k] (fp8 == 0), or [f32 scale | ... | e4m3 [k] at byte offset k]
//   (fp8 == 1, written by launch_fp8_rows; 16-element k-tiles stored in the m16n8k32 permuted order).
//   tiles == nullptr: dense mode, expert 0, rows [0, m_rows). tiles != nullptr: tiles[0] = count, then
//   (expert, start, count <= BM) records (max_tiles = grid bound).
//   svh == nullptr: raw F32 C[m, n]; else fused postrot: C = FWHT_128(acc) / sqrt(128) * svh[expert] -> BF16 / F32
//   (c_f32), added to the existing C when c_accum.
cudaError_t launch_mma_gemm(cudaStream_t s, uint32_t k2, uint32_t fp8, const uint32_t* trellis,
                            uint64_t expert_stride_words, uint32_t k, uint32_t n, const void* a, uint32_t m_rows,
                            const int32_t* tiles, uint32_t max_tiles, const __half* svh, void* c, uint32_t c_f32,
                            uint32_t c_accum);
// In-place per-row E4M3 quantisation of `rows` rows (row stride 2k bytes). x_bf16 == nullptr: source = the F16 row
// itself; else the row is first pre-rotated from x_bf16 [rows, k] with suh (fused prerot). Requires k <= max_k.
cudaError_t launch_fp8_rows(cudaStream_t s, void* buf, uint32_t rows, uint32_t k, const uint16_t* x_bf16,
                            const __half* suh);
// Wave 2A fused MoE operand prep: buffer q (pair pair_of_buf[q] or q; row = pair / top_k, e = ids[pair] or 0) gets
// FP8 rows prerot(x[row], suh1[e]) -> xa[q] and prerot(x[row], suh3[e]) -> xb[q] (same bytes as prerot +
// launch_fp8_rows). Buffers without a valid pair / expert are left untouched. Requires k <= max_k.
cudaError_t launch_moe_prerot_fp8(cudaStream_t s, const uint16_t* x_bf16, const int32_t* ids,
                                  const int32_t* pair_of_buf, uint32_t nbuf, uint32_t top_k, uint32_t num_experts,
                                  uint32_t k, const __half* suh1, const __half* suh3, void* xa, void* xb);
// Per-group weight pointers for exl3_grouped_linear, passed BY VALUE in kernel arguments (no device pointer table,
// CUDA-graph safe). Defined identically in ds41_exl3_mma.cu.
struct Exl3GroupPtrs {
    const uint32_t* trellis[8];
    const __half*   suh[8];
    const __half*   svh[8];
};
// Wave 2C grouped prefill (ds41_exl3_mma.cu): see the definitions for the operand / output layouts.
cudaError_t launch_mma_gemm_grouped(cudaStream_t s, uint32_t k2, uint32_t fp8, const Exl3GroupPtrs& ptrs,
                                    uint32_t num_groups, uint32_t k, uint32_t n, const void* a, uint32_t rows,
                                    void* y_bf16);
cudaError_t launch_grouped_prerot_fp8(cudaStream_t s, const uint16_t* x_bf16, const Exl3GroupPtrs& ptrs,
                                      uint32_t num_groups, uint32_t rows, uint32_t k, void* buf);
bool     mma_fp8_available() noexcept;
uint32_t mma_fp8_max_k() noexcept;
uint32_t mma_tile_rows() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Trellis geometry & decode
// ---------------------------------------------------------------------------------------------------------------
// Exclusive stream end bit E(p) (contract §1.2).
__host__ __device__ constexpr uint32_t exl3_end(uint32_t p, uint32_t k2) {
    return (k2 & 1u) != 0u ? ((p + 1u) * k2 - ((p + 1u) & 1u)) / 2u : (p + 1u) * (k2 / 2u);
}

template <uint32_t K2>
struct TileGeom {
    static constexpr uint32_t kWords     = 4u * K2;      // uint32 words per 16x16 tile
    static constexpr uint32_t kRing      = 32u * kWords; // bits per tile (circular)
    static constexpr uint32_t kLaneWords = K2 <= 6u ? 2u : 3u;
};

struct LaneCoord {
    uint32_t i0;
    uint32_t i1;
    uint32_t i2;
    uint32_t off;
};

template <uint32_t K2>
__device__ __forceinline__ LaneCoord exl3_lane_coord(uint32_t lane) {
    constexpr uint32_t kW = TileGeom<K2>::kWords;
    constexpr uint32_t kR = TileGeom<K2>::kRing;
    const uint32_t first  = (exl3_end(8u * lane, K2) + kR - 16u) % kR;
    LaneCoord      c;
    c.i0  = first >> 5;
    c.off = first & 31u;
    c.i1  = (c.i0 + 1u) % kW;
    c.i2  = (c.i0 + 2u) % kW;
    return c;
}

template <uint32_t K2>
__device__ __forceinline__ void exl3_load_lane(const uint32_t* tile, const LaneCoord& c, uint32_t& w0, uint32_t& w1,
                                               uint32_t& w2) {
    w0 = __ldg(tile + c.i0);
    w1 = __ldg(tile + c.i1);
    if constexpr (TileGeom<K2>::kLaneWords == 3u) {
        w2 = __ldg(tile + c.i2);
    } else {
        w2 = 0u;
    }
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ uint32_t h2_as_u32(__half2 h) {
    uint32_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

// FP16 bit pattern of (1024 + byte_sum(s * 0x83DCD12D)) in the low 16 bits.
__device__ __forceinline__ uint32_t mul1_hbits(uint32_t s) {
    const uint32_t x = s * kMul1Mult;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(x, 0x01010101u, 0x6400u);
#else
    return 0x6400u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
#endif
}

// Decode the lane's 8 values into 4 half2 registers: h[0] = (j0, j1), h[1] = (j2, j3), h[2] = (j4, j5), h[3] = (j6, j7)
// (low half = even j) == mma B registers {b0, b1} of n-columns 0..7 and {b0, b1} of n-columns 8..15.
template <uint32_t K2>
__device__ __forceinline__ void exl3_decode8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t off, uint32_t (&h)[4]) {
    const uint32_t hi    = __funnelshift_l(w1, w0, off);
    const uint32_t lo    = __funnelshift_l(w2, w1, off);
    const uint64_t win   = (uint64_t(hi) << 32) | uint64_t(lo);
    const __half2  scale = u32_as_h2(kMul1Scale2);
    const __half2  bias  = u32_as_h2(kMul1Bias2);
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        const uint32_t r0     = exl3_end(2u * m, K2) - exl3_end(0u, K2);
        const uint32_t r1     = exl3_end(2u * m + 1u, K2) - exl3_end(0u, K2);
        const uint32_t s0     = uint32_t(win >> (48u - r0)) & 0xFFFFu;
        const uint32_t s1     = uint32_t(win >> (48u - r1)) & 0xFFFFu;
        const uint32_t packed = mul1_hbits(s0) | (mul1_hbits(s1) << 16);
        h[m]                  = h2_as_u32(__hfma2(u32_as_h2(packed), scale, bias));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Element helpers
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint16_t f2bf_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// 4 consecutive activations (BF16 or F32) at element index idx (idx % 4 == 0).
__device__ __forceinline__ void load4_act(const void* in, uint32_t in_f32, uint64_t idx, float (&x)[4]) {
    if (in_f32 != 0u) {
        const float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(in) + idx);
        x[0]           = v.x;
        x[1]           = v.y;
        x[2]           = v.z;
        x[3]           = v.w;
    } else {
        const uint2 v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(in) + idx);
        x[0]          = __uint_as_float(v.x << 16);
        x[1]          = __uint_as_float(v.x & 0xFFFF0000u);
        x[2]          = __uint_as_float(v.y << 16);
        x[3]          = __uint_as_float(v.y & 0xFFFF0000u);
    }
}

__device__ __forceinline__ void load4_f32(const float* p, float (&x)[4]) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    x[0]           = v.x;
    x[1]           = v.y;
    x[2]           = v.z;
    x[3]           = v.w;
}

__device__ __forceinline__ void load4_h(const __half* p, float (&x)[4]) {
    const uint2  v   = *reinterpret_cast<const uint2*>(p);
    const float2 f01 = __half22float2(u32_as_h2(v.x));
    const float2 f23 = __half22float2(u32_as_h2(v.y));
    x[0]             = f01.x;
    x[1]             = f01.y;
    x[2]             = f23.x;
    x[3]             = f23.y;
}

// In-place unnormalised Sylvester FWHT over the warp's 128-element block (lane owns elements 4 lane .. 4 lane + 3).
// MUST be called by all 32 lanes.
__device__ __forceinline__ void fwht128_warp(float (&v)[4], uint32_t lane) {
    const float a0 = __fadd_rn(v[0], v[1]);
    const float a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]);
    const float a3 = __fsub_rn(v[2], v[3]);
    v[0]           = __fadd_rn(a0, a2);
    v[1]           = __fadd_rn(a1, a3);
    v[2]           = __fsub_rn(a0, a2);
    v[3]           = __fsub_rn(a1, a3);
#pragma unroll
    for (uint32_t m = 1u; m < 32u; m <<= 1) {
        const bool upper = (lane & m) != 0u;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const float o = __shfl_xor_sync(kFullMask, v[e], m);
            v[e]          = upper ? __fsub_rn(o, v[e]) : __fadd_rn(v[e], o);
        }
    }
}

// out[0..3] (f16) = f16_rn(FWHT(x * suh) / sqrt(128)) for the warp's block.
__device__ __forceinline__ void prerot_store(const float (&x)[4], const __half* suh, __half* out, uint32_t lane) {
    float s[4];
    load4_h(suh, s);
    float v[4];
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        v[e] = __fmul_rn(x[e], s[e]);
    }
    fwht128_warp(v, lane);
    const __half2 o01 = __floats2half2_rn(__fmul_rn(v[0], kInvSqrt128), __fmul_rn(v[1], kInvSqrt128));
    const __half2 o23 = __floats2half2_rn(__fmul_rn(v[2], kInvSqrt128), __fmul_rn(v[3], kInvSqrt128));
    *reinterpret_cast<uint2*>(out) = make_uint2(h2_as_u32(o01), h2_as_u32(o23));
}

// v[0..3] <- (FWHT(v) / sqrt(128)) * svh for the warp's block.
__device__ __forceinline__ void postrot_vals(float (&v)[4], const __half* svh, uint32_t lane) {
    float s[4];
    load4_h(svh, s);
    fwht128_warp(v, lane);
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        v[e] = __fmul_rn(__fmul_rn(v[e], kInvSqrt128), s[e]);
    }
}

// Asymmetric SwiGLU (contract §4.2): gate clamped ABOVE only, up clamped to [-L, L]; NaN propagates.
__device__ __forceinline__ float swiglu_asym(float g, float u, float lim) {
    g                = (g > lim) ? lim : g;
    u                = (u > lim) ? lim : ((u < -lim) ? -lim : u);
    const float silu = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    return __fmul_rn(silu, u);
}

// Postrot epilogue shared by ds41_exl3_postrot_kernel and the fused GEMV (bitwise identical by construction):
// out[idx .. idx + 3] = (accum ? out : 0) + FWHT(v) / sqrt(128) * svh, as F32 or BF16 (RNE). No add when !accum.
__device__ __forceinline__ void postrot_store(float (&v)[4], const __half* svh, void* out, uint64_t idx,
                                              uint32_t out_f32, uint32_t accum, uint32_t lane) {
    postrot_vals(v, svh, lane);
    if (out_f32 != 0u) {
        float* o = static_cast<float*>(out) + idx;
        if (accum != 0u) {
            float old[4];
            load4_f32(o, old);
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                v[e] = __fadd_rn(old[e], v[e]);
            }
        }
        *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        uint16_t* o = static_cast<uint16_t*>(out) + idx;
        if (accum != 0u) {
            float old[4];
            load4_act(o, 0u, 0u, old);
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                v[e] = __fadd_rn(old[e], v[e]);
            }
        }
        const uint32_t lo = uint32_t(f2bf_rn(v[0])) | (uint32_t(f2bf_rn(v[1])) << 16);
        const uint32_t hi = uint32_t(f2bf_rn(v[2])) | (uint32_t(f2bf_rn(v[3])) << 16);
        *reinterpret_cast<uint2*>(o) = make_uint2(lo, hi);
    }
}

// Gate/up epilogue shared by ds41_exl3_swiglu_rot_kernel and the fused gate/up GEMV: g = postrot(g~, svh1),
// u = postrot(u~, svh3), a = swiglu(g, u), out = prerot(a, suh2) as F16. Called by all 32 lanes of a warp.
__device__ __forceinline__ void swiglu_block(float (&g)[4], float (&u)[4], const __half* svh1, const __half* svh3,
                                             const __half* suh2, float limit, __half* out, uint32_t lane) {
    postrot_vals(g, svh1, lane);
    postrot_vals(u, svh3, lane);
    float act[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        act[i] = swiglu_asym(g[i], u[i], limit);
    }
    prerot_store(act, suh2, out, lane);
}

// ---------------------------------------------------------------------------------------------------------------
// v1 tile-block GEMV engine
// ---------------------------------------------------------------------------------------------------------------
// MR = max rows per group; NT = nt tiles per register pass (MR * NT * 2 <= 32 FP32 accumulators per lane).
template <uint32_t MR>
struct GemvShape {
    static constexpr uint32_t kNT  = MR <= 2u ? 8u : (MR == 4u ? 4u : 2u);
    static constexpr uint32_t kRed = MR * kNT * 16u;  // reduced partials per warp per pass (<= 256 == threads)
};
static_assert(GemvShape<1>::kRed <= 256u && GemvShape<2>::kRed <= 256u && GemvShape<4>::kRed <= 256u &&
                  GemvShape<8>::kRed <= 256u,
              "one reduction thread per partial");

struct GemvCtx {
    uint64_t kt_step;   // words between consecutive k-tiles of one nt column
    uint32_t kt_begin;  // this warp's k-tile range (fixed 8-way split of K: THE reduction order)
    uint32_t kt_end;
    uint32_t k;
    uint32_t lane;
    uint32_t warp;
};

__device__ __forceinline__ GemvCtx gemv_ctx(uint32_t k, uint32_t n, uint32_t tile_words) {
    GemvCtx        c;
    const uint32_t kt_total = k >> 4;
    c.lane                  = threadIdx.x & 31u;
    c.warp                  = threadIdx.x >> 5;
    c.kt_step               = uint64_t(n >> 4) * tile_words;
    c.kt_begin              = uint32_t((uint64_t(kt_total) * c.warp) / kGemvWarps);
    c.kt_end                = uint32_t((uint64_t(kt_total) * (c.warp + 1u)) / kGemvWarps);
    c.k                     = k;
    return c;
}

// Loads group g: returns its row count; expert and buffer ids (unused slots point at a valid buffer).
template <uint32_t MR>
__device__ __forceinline__ uint32_t gemv_group(const int32_t* groups, uint32_t dense_rows, uint32_t g,
                                               uint32_t& expert, uint32_t (&buf)[MR]) {
    uint32_t cnt;
    if (groups != nullptr) {
        const int32_t* rec = groups + kGroupHdr + uint64_t(g) * kGroupInts;
        expert             = uint32_t(rec[0]);
        cnt                = uint32_t(rec[1]);
        cnt                = cnt < MR ? cnt : MR;
#pragma unroll
        for (uint32_t i = 0u; i < MR; ++i) {
            buf[i] = uint32_t(rec[2u + i]);
        }
    } else {
        const uint32_t r0 = g * MR;
        expert            = 0u;
        cnt               = (dense_rows - r0) < MR ? (dense_rows - r0) : MR;
#pragma unroll
        for (uint32_t i = 0u; i < MR; ++i) {
            buf[i] = r0 + (i < cnt ? i : 0u);
        }
    }
    return cnt;
}

template <uint32_t MR>
__device__ __forceinline__ uint32_t pick_buf(const uint32_t (&buf)[MR], uint32_t i) {
    uint32_t b = buf[0];
#pragma unroll
    for (uint32_t j = 1u; j < MR; ++j) {
        b = (j == i) ? buf[j] : b;
    }
    return b;
}

template <uint32_t K2, uint32_t NT>
__device__ __forceinline__ void load_tiles(const uint32_t* tile0, uint32_t nts, const LaneCoord& lc,
                                           uint32_t (&w)[NT][3]) {
#pragma unroll
    for (uint32_t s = 0u; s < NT; ++s) {
        if (s < nts) {
            exl3_load_lane<K2>(tile0 + uint64_t(s) * TileGeom<K2>::kWords, lc, w[s][0], w[s][1], w[s][2]);
        } else {
            w[s][0] = 0u;
            w[s][1] = 0u;
            w[s][2] = 0u;
        }
    }
}

// Columns [nt0 * 16, (nt0 + ntpc) * 16) of act[buf[i], :] @ Wq for i < cnt (tb = tile (kt 0, nt0) of the expert).
// dst != nullptr: dst[i * 128 + c - nt0 * 16] (SMEM, ntpc <= 8); else raw[buf_i * n + c] (global F32).
// MUST be called by all 256 threads (contains __syncthreads()).
template <uint32_t K2, uint32_t MR>
__device__ __forceinline__ void gemv_columns(const uint32_t* tb, uint32_t ntpc, const GemvCtx& cx,
                                             const LaneCoord& lc, const __half* act, const uint32_t (&buf)[MR],
                                             uint32_t cnt, float* red, float* dst, float* raw, uint64_t raw_col0,
                                             uint32_t n) {
    constexpr uint32_t NT   = GemvShape<MR>::kNT;
    constexpr uint32_t kRed = GemvShape<MR>::kRed;
    constexpr uint32_t kTW  = TileGeom<K2>::kWords;
    const uint32_t     q    = cx.lane & 3u;
    const uint32_t     cg   = cx.lane >> 2;
    for (uint32_t p0 = 0u; p0 < ntpc; p0 += NT) {
        const uint32_t  nts = (ntpc - p0) < NT ? (ntpc - p0) : NT;
        const uint32_t* tp  = tb + uint64_t(p0) * kTW;
        float           acc[MR][NT][2];
#pragma unroll
        for (uint32_t i = 0u; i < MR; ++i) {
#pragma unroll
            for (uint32_t s = 0u; s < NT; ++s) {
                acc[i][s][0] = 0.0f;
                acc[i][s][1] = 0.0f;
            }
        }
        if (cx.kt_begin < cx.kt_end) {
            uint32_t w[NT][3];
            load_tiles<K2, NT>(tp + uint64_t(cx.kt_begin) * cx.kt_step, nts, lc, w);
            for (uint32_t kt = cx.kt_begin; kt < cx.kt_end; ++kt) {
                uint32_t nw[NT][3];
                if (kt + 1u < cx.kt_end) {
                    load_tiles<K2, NT>(tp + uint64_t(kt + 1u) * cx.kt_step, nts, lc, nw);
                } else {
#pragma unroll
                    for (uint32_t s = 0u; s < NT; ++s) {
                        nw[s][0] = 0u;
                        nw[s][1] = 0u;
                        nw[s][2] = 0u;
                    }
                }
                // Activations of this k-tile: loaded once per row, reused by all NT tiles of the pass.
                float2         xa[MR];
                float2         xc[MR];
                const uint64_t kb = uint64_t(kt) * 16u + 2u * q;
#pragma unroll
                for (uint32_t i = 0u; i < MR; ++i) {
                    if (i < cnt) {
                        const __half* xr = act + uint64_t(buf[i]) * cx.k + kb;
                        xa[i]            = __half22float2(*reinterpret_cast<const __half2*>(xr));
                        xc[i]            = __half22float2(*reinterpret_cast<const __half2*>(xr + 8));
                    } else {
                        xa[i] = make_float2(0.0f, 0.0f);
                        xc[i] = make_float2(0.0f, 0.0f);
                    }
                }
#pragma unroll
                for (uint32_t s = 0u; s < NT; ++s) {
                    if (s < nts) {
                        uint32_t h[4];
                        exl3_decode8<K2>(w[s][0], w[s][1], w[s][2], lc.off, h);
                        const float2 f01 = __half22float2(u32_as_h2(h[0]));  // (k 2q, 2q+1) x col cg
                        const float2 f23 = __half22float2(u32_as_h2(h[1]));  // (k 2q+8, 2q+9) x col cg
                        const float2 f45 = __half22float2(u32_as_h2(h[2]));  // (k 2q, 2q+1) x col cg+8
                        const float2 f67 = __half22float2(u32_as_h2(h[3]));  // (k 2q+8, 2q+9) x col cg+8
#pragma unroll
                        for (uint32_t i = 0u; i < MR; ++i) {
                            if (i < cnt) {
                                acc[i][s][0] = fmaf(xa[i].x, f01.x, acc[i][s][0]);
                                acc[i][s][0] = fmaf(xa[i].y, f01.y, acc[i][s][0]);
                                acc[i][s][0] = fmaf(xc[i].x, f23.x, acc[i][s][0]);
                                acc[i][s][0] = fmaf(xc[i].y, f23.y, acc[i][s][0]);
                                acc[i][s][1] = fmaf(xa[i].x, f45.x, acc[i][s][1]);
                                acc[i][s][1] = fmaf(xa[i].y, f45.y, acc[i][s][1]);
                                acc[i][s][1] = fmaf(xc[i].x, f67.x, acc[i][s][1]);
                                acc[i][s][1] = fmaf(xc[i].y, f67.y, acc[i][s][1]);
                            }
                        }
                    }
                }
#pragma unroll
                for (uint32_t s = 0u; s < NT; ++s) {
                    w[s][0] = nw[s][0];
                    w[s][1] = nw[s][1];
                    w[s][2] = nw[s][2];
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < MR; ++i) {
#pragma unroll
            for (uint32_t s = 0u; s < NT; ++s) {
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    acc[i][s][j] = __fadd_rn(acc[i][s][j], __shfl_xor_sync(kFullMask, acc[i][s][j], 1));
                    acc[i][s][j] = __fadd_rn(acc[i][s][j], __shfl_xor_sync(kFullMask, acc[i][s][j], 2));
                }
            }
        }
        if (q == 0u) {
#pragma unroll
            for (uint32_t i = 0u; i < MR; ++i) {
#pragma unroll
                for (uint32_t s = 0u; s < NT; ++s) {
                    red[cx.warp * kRed + (i * NT + s) * 16u + cg]      = acc[i][s][0];
                    red[cx.warp * kRed + (i * NT + s) * 16u + cg + 8u] = acc[i][s][1];
                }
            }
        }
        __syncthreads();
        const uint32_t tid = threadIdx.x;
        if (tid < kRed) {
            const uint32_t i = tid / (NT * 16u);
            const uint32_t s = (tid % (NT * 16u)) >> 4;
            const uint32_t c = tid & 15u;
            if (i < cnt && s < nts) {
                float v = red[tid];
#pragma unroll
                for (uint32_t wv = 1u; wv < kGemvWarps; ++wv) {
                    v = __fadd_rn(v, red[wv * kRed + tid]);
                }
                const uint32_t col = (p0 + s) * 16u + c;
                if (dst != nullptr) {
                    dst[i * kHad + col] = v;
                } else {
                    raw[uint64_t(pick_buf<MR>(buf, i)) * n + raw_col0 + col] = v;
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Wave 7 full-block GEMV engine (128 columns, MR <= 4; MoE decode). Same reduction as gemv_columns, bit for bit:
// identical (warp, lane) -> (k, column) ownership, fmaf order, shuffle order and warp 0..7 sum. Only the weight
// path differs:
//   * the pass's tiles of one k-tile row (NT * 16 K2 contiguous bytes) are read ONCE as uint4 (<= 3 per lane) and
//     staged in a per-warp SMEM line buffer, instead of 2-3 scattered 4-byte loads per lane and tile;
//   * a staged row costs 4-12 registers per lane instead of 16-24, so TWO k-tile rows stay in flight per warp and two
//     CTAs fit per SM (__launch_bounds__(256, 2));
//   * activations are prefetched one k-tile ahead;
//   * trellis states come from 32-bit shifts of the two window words (no 64-bit shifts).
// Requires a 16-byte aligned trellis (tiles are 16 K2 bytes, so every k-tile row then is too).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t K2, uint32_t MR>
struct OptShape {
    static_assert(MR <= 4u, "MaxRows 8 keeps gemv_columns");
    static constexpr uint32_t kNT      = GemvShape<MR>::kNT;
    static constexpr uint32_t kVecs    = kNT * K2;                  // uint4 per pass and k-tile row
    static constexpr uint32_t kPerLane = (kVecs + 31u) / 32u;
    static constexpr uint32_t kWords   = kVecs * 4u;                // stage words per warp
};

// State j of the lane window hi:lo == uint32_t((uint64_t(hi) << 32 | lo) >> (48 - rel_j)) & 0xFFFF.
template <uint32_t K2, uint32_t J>
__device__ __forceinline__ uint32_t exl3_state32(uint32_t hi, uint32_t lo) {
    constexpr uint32_t sh = 48u - (exl3_end(J, K2) - exl3_end(0u, K2));
    if constexpr (sh >= 32u) {
        return (hi >> (sh - 32u)) & 0xFFFFu;
    } else if constexpr (sh <= 16u) {
        return (lo >> sh) & 0xFFFFu;
    } else {
        return ((lo >> sh) | (hi << (32u - sh))) & 0xFFFFu;
    }
}

// Values (2 M, 2 M + 1) of the lane as FP32 (== exl3_decode8's h[M]).
template <uint32_t K2, uint32_t M>
__device__ __forceinline__ float2 exl3_pair32(uint32_t hi, uint32_t lo) {
    const uint32_t packed = mul1_hbits(exl3_state32<K2, 2u * M>(hi, lo)) |
                            (mul1_hbits(exl3_state32<K2, 2u * M + 1u>(hi, lo)) << 16);
    return __half22float2(__hfma2(u32_as_h2(packed), u32_as_h2(kMul1Scale2), u32_as_h2(kMul1Bias2)));
}

template <uint32_t VECS, uint32_t PER_LANE>
__device__ __forceinline__ void load_line(const uint32_t* row, uint32_t lane, uint4 (&v)[PER_LANE]) {
    const uint4* p = reinterpret_cast<const uint4*>(row);
#pragma unroll
    for (uint32_t j = 0u; j < PER_LANE; ++j) {
        const uint32_t i = lane + 32u * j;
        v[j]             = i < VECS ? __ldg(p + i) : make_uint4(0u, 0u, 0u, 0u);
    }
}

// act[buf[i], 16 kt + (2q, 2q + 1 | 2q + 8, 2q + 9)] as raw F16 pairs.
template <uint32_t MR>
__device__ __forceinline__ void load_act_raw(const __half* act, const uint32_t (&buf)[MR], uint32_t k, uint32_t kt,
                                             uint32_t q, uint32_t (&xa)[MR], uint32_t (&xc)[MR]) {
#pragma unroll
    for (uint32_t i = 0u; i < MR; ++i) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(act + uint64_t(buf[i]) * k + uint64_t(kt) * 16u) + q;
        xa[i]             = __ldg(p);
        xc[i]             = __ldg(p + 4);
    }
}

// dst[i * 128 + c] = act[buf[i], :] @ Wq[:, c] for i < cnt, c < 128 (tb = tile (kt 0, first nt) of the block).
// buf[] entries >= cnt must name valid buffers (gemv_group guarantees it). MUST be called by all 256 threads.
template <uint32_t K2, uint32_t MR>
__device__ __forceinline__ void gemv_block_opt(const uint32_t* tb, const GemvCtx& cx, const LaneCoord& lc,
                                               const __half* act, const uint32_t (&buf)[MR], uint32_t cnt,
                                               float* red, uint32_t* stage, float* dst) {
    using S                 = OptShape<K2, MR>;
    constexpr uint32_t NT   = S::kNT;
    constexpr uint32_t PL   = S::kPerLane;
    constexpr uint32_t kRed = GemvShape<MR>::kRed;
    constexpr uint32_t kTW  = TileGeom<K2>::kWords;
    const uint32_t     q    = cx.lane & 3u;
    const uint32_t     cg   = cx.lane >> 2;
    uint32_t*          ws   = stage + cx.warp * S::kWords;
#pragma unroll 1
    for (uint32_t p0 = 0u; p0 < kTilesPerBlock; p0 += NT) {
        const uint32_t* tp = tb + uint64_t(p0) * kTW;
        float           acc[MR][NT][2];
#pragma unroll
        for (uint32_t i = 0u; i < MR; ++i) {
#pragma unroll
            for (uint32_t s = 0u; s < NT; ++s) {
                acc[i][s][0] = 0.0f;
                acc[i][s][1] = 0.0f;
            }
        }
        if (cx.kt_begin < cx.kt_end) {
            uint4    v1[PL];  // weights of k-tile kt
            uint4    v2[PL];  // weights of k-tile kt + 1
            uint32_t xa[MR];  // activations of k-tile kt
            uint32_t xc[MR];
            load_line<S::kVecs, PL>(tp + uint64_t(cx.kt_begin) * cx.kt_step, cx.lane, v1);
            // Clamped look-ahead: past the end it re-reads the last row, whose data is then never used.
            const uint32_t kt_last = cx.kt_end - 1u;
            load_line<S::kVecs, PL>(
                tp + uint64_t(cx.kt_begin < kt_last ? cx.kt_begin + 1u : kt_last) * cx.kt_step, cx.lane, v2);
            load_act_raw<MR>(act, buf, cx.k, cx.kt_begin, q, xa, xc);
#pragma unroll 1
            for (uint32_t kt = cx.kt_begin; kt < cx.kt_end; ++kt) {
                __syncwarp();  // every lane has read the previous row
#pragma unroll
                for (uint32_t j = 0u; j < PL; ++j) {
                    const uint32_t i = cx.lane + 32u * j;
                    if (i < S::kVecs) {
                        reinterpret_cast<uint4*>(ws)[i] = v1[j];
                    }
                }
                __syncwarp();  // the staged row is visible to the whole warp
                float2 fa[MR];
                float2 fc[MR];
#pragma unroll
                for (uint32_t i = 0u; i < MR; ++i) {
                    fa[i] = __half22float2(u32_as_h2(xa[i]));
                    fc[i] = __half22float2(u32_as_h2(xc[i]));
                }
#pragma unroll
                for (uint32_t j = 0u; j < PL; ++j) {
                    v1[j] = v2[j];
                }
                if (kt + 2u < cx.kt_end) {
                    load_line<S::kVecs, PL>(tp + uint64_t(kt + 2u) * cx.kt_step, cx.lane, v2);
                }
                if (kt + 1u < cx.kt_end) {
                    load_act_raw<MR>(act, buf, cx.k, kt + 1u, q, xa, xc);
                }
#pragma unroll
                for (uint32_t s = 0u; s < NT; ++s) {
                    const uint32_t* tw = ws + s * kTW;
                    const uint32_t  w0 = tw[lc.i0];
                    const uint32_t  w1 = tw[lc.i1];
                    uint32_t        w2 = 0u;
                    if constexpr (TileGeom<K2>::kLaneWords == 3u) {
                        w2 = tw[lc.i2];
                    }
                    const uint32_t hi  = __funnelshift_l(w1, w0, lc.off);
                    const uint32_t lo  = __funnelshift_l(w2, w1, lc.off);
                    const float2   f01 = exl3_pair32<K2, 0u>(hi, lo);
                    const float2   f23 = exl3_pair32<K2, 1u>(hi, lo);
                    const float2   f45 = exl3_pair32<K2, 2u>(hi, lo);
                    const float2   f67 = exl3_pair32<K2, 3u>(hi, lo);
#pragma unroll
                    for (uint32_t i = 0u; i < MR; ++i) {  // rows >= cnt are computed but never stored
                        acc[i][s][0] = fmaf(fa[i].x, f01.x, acc[i][s][0]);
                        acc[i][s][0] = fmaf(fa[i].y, f01.y, acc[i][s][0]);
                        acc[i][s][0] = fmaf(fc[i].x, f23.x, acc[i][s][0]);
                        acc[i][s][0] = fmaf(fc[i].y, f23.y, acc[i][s][0]);
                        acc[i][s][1] = fmaf(fa[i].x, f45.x, acc[i][s][1]);
                        acc[i][s][1] = fmaf(fa[i].y, f45.y, acc[i][s][1]);
                        acc[i][s][1] = fmaf(fc[i].x, f67.x, acc[i][s][1]);
                        acc[i][s][1] = fmaf(fc[i].y, f67.y, acc[i][s][1]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < MR; ++i) {
#pragma unroll
            for (uint32_t s = 0u; s < NT; ++s) {
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    float a = acc[i][s][j];
                    a       = __fadd_rn(a, __shfl_xor_sync(kFullMask, a, 1));
                    a       = __fadd_rn(a, __shfl_xor_sync(kFullMask, a, 2));
                    if (q == 0u) {
                        red[cx.warp * kRed + (i * NT + s) * 16u + cg + 8u * j] = a;
                    }
                }
            }
        }
        __syncthreads();
        const uint32_t tid = threadIdx.x;
        if (tid < kRed) {
            const uint32_t i = tid / (NT * 16u);
            if (i < cnt) {
                float v = red[tid];
#pragma unroll
                for (uint32_t wv = 1u; wv < kGemvWarps; ++wv) {
                    v = __fadd_rn(v, red[wv * kRed + tid]);
                }
                dst[i * kHad + p0 * 16u + (tid % (NT * 16u))] = v;
            }
        }
        __syncthreads();
    }
}

// Buffer q -> (source row, expert). false => skip (unused bucket slot or expert id outside [0, E)).
__device__ __forceinline__ bool resolve_pair(const int32_t* ids, const int32_t* pair_of_buf, uint32_t q,
                                             uint32_t top_k, uint32_t num_experts, uint32_t& row, uint32_t& e) {
    int32_t p = int32_t(q);
    if (pair_of_buf != nullptr) {
        p = pair_of_buf[q];
        if (p < 0) {
            return false;
        }
    }
    if (ids == nullptr) {
        row = uint32_t(p);
        e   = 0u;
        return true;
    }
    const int32_t ev = ids[p];
    if (ev < 0 || uint32_t(ev) >= num_experts) {
        return false;
    }
    row = uint32_t(p) / top_k;
    e   = uint32_t(ev);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel argument blocks
// ---------------------------------------------------------------------------------------------------------------
struct PrerotArgs {
    const void*    in;           // BF16 / F32 [rows, k]
    const __half*  suh_a;        // F16 [E, k]
    const __half*  suh_b;        // optional second rotation (MoE w3)
    __half*        out_a;        // F16 [nbuf, k]
    __half*        out_b;
    const int32_t* ids;          // optional [pairs] expert ids (nullptr: expert 0, row = buffer)
    const int32_t* pair_of_buf;  // optional buffer -> pair map (nullptr: identity)
    uint32_t       k;
    uint32_t       nbuf;
    uint32_t       top_k;
    uint32_t       num_experts;
    uint32_t       in_f32;
};

struct PostrotArgs {
    const float*  in;   // F32 [rows, n]
    const __half* svh;  // F16 [n]
    void*         out;  // BF16 / F32 [rows, n]
    uint32_t      n;
    uint32_t      rows;
    uint32_t      out_f32;
    uint32_t      accum;
};

struct GemvArgs {
    const uint32_t* trellis;              // words, [E][kt][nt][4 K2]
    uint64_t        expert_stride_words;
    const __half*   act;                  // F16 [*, k]
    float*          out;                  // raw F32 [*, n] (svh == nullptr)
    const __half*   svh;                  // fused postrot (ntpc == 8): svh + expert * n; nullptr => raw `out`
    void*           y;                    // fused output BF16 / F32 [*, n] (row = buffer index)
    const int32_t*  groups;               // optional group table (nullptr: dense rows)
    uint32_t        k;
    uint32_t        n;
    uint32_t        dense_rows;
    uint32_t        ntpc;                 // nt tiles per CTA (1, 2, 4, 8)
    uint32_t        y_f32;
    uint32_t        accum;
};

struct GateUpArgs {
    const uint32_t* w1;                   // words [E][kt][nt][4 K2] (w1 and w3 share K2)
    const uint32_t* w3;
    uint64_t        expert_stride_words;
    const __half*   xa;                   // F16 [nbuf, k] prerot(x, suh1)
    const __half*   xb;                   // F16 [nbuf, k] prerot(x, suh3)
    const __half*   svh1;                 // F16 [E, n]
    const __half*   svh3;
    const __half*   suh2;
    __half*         at;                   // F16 [nbuf, n]
    const int32_t*  groups;               // optional (nullptr: dense rows)
    uint32_t        k;
    uint32_t        n;
    uint32_t        dense_rows;
    float           limit;
};

struct SwigluArgs {
    const float*   gt;    // F32 [nbuf, n] rotated-domain w1 output
    const float*   ut;    // F32 [nbuf, n] rotated-domain w3 output
    const __half*  svh1;  // F16 [E, n]
    const __half*  svh3;  // F16 [E, n]
    const __half*  suh2;  // F16 [E, n]
    __half*        at;    // F16 [nbuf, n]
    const int32_t* ids;
    const int32_t* pair_of_buf;
    uint32_t       n;
    uint32_t       nbuf;
    uint32_t       top_k;
    uint32_t       num_experts;
    float          limit;
};

struct CombineArgs {
    const float*   zt;           // F32 [nbuf, k] rotated-domain w2 output
    const __half*  svh2;         // F16 [E, k]
    const int32_t* ids;          // optional (nullptr: shared expert, weight 1.0, buffer = row)
    const float*   wts;
    const int32_t* buf_of_pair;  // optional pair -> buffer map (nullptr: identity)
    float*         y;            // F32 [rows, k]
    uint32_t       k;
    uint32_t       rows;
    uint32_t       top_k;
    uint32_t       num_experts;
    uint32_t       accum;
    uint32_t       rotated;      // 0: raw F32 z~; 1: post-rotated F32 (fused w2 epilogue); 2: post-rotated BF16
};

// Wave 2A prefill gate/up epilogue input: g / u already post-rotated (svh1 / svh3) BF16 [nbuf, n] from the w1 / w3
// MMA epilogues. Output a~ = prerot(swiglu(g, u), suh2) as F16 rows (row stride 2n B), or (FP8) per-row E4M3 rows
// [f32 scale | .. | q[n] at byte n] in the m16n8k32 permuted order (== launch_fp8_rows on the F16 row, bitwise).
struct SwigluBf16Args {
    const uint16_t* gt;
    const uint16_t* ut;
    const __half*   suh2;         // F16 [E, n]
    uint8_t*        at;
    const int32_t*  ids;
    const int32_t*  pair_of_buf;
    uint32_t        n;
    uint32_t        nbuf;
    uint32_t        top_k;
    uint32_t        num_experts;
    float           limit;
};

// ---------------------------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void ds41_exl3_prerot_kernel(PrerotArgs a) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t nblk   = a.k / kHad;
    const uint64_t items  = uint64_t(a.nbuf) * nblk;
    const uint64_t stride = uint64_t(gridDim.x) * kRotWarps;
    for (uint64_t it = uint64_t(blockIdx.x) * kRotWarps + (threadIdx.x >> 5); it < items; it += stride) {
        const uint32_t q = uint32_t(it / nblk);
        const uint32_t b = uint32_t(it % nblk);
        uint32_t       row;
        uint32_t       e;
        if (!resolve_pair(a.ids, a.pair_of_buf, q, a.top_k, a.num_experts, row, e)) {
            continue;  // warp-uniform
        }
        const uint64_t col = uint64_t(b) * kHad + 4u * lane;
        float          x[4];
        load4_act(a.in, a.in_f32, uint64_t(row) * a.k + col, x);
        prerot_store(x, a.suh_a + uint64_t(e) * a.k + col, a.out_a + uint64_t(q) * a.k + col, lane);
        if (a.out_b != nullptr) {
            prerot_store(x, a.suh_b + uint64_t(e) * a.k + col, a.out_b + uint64_t(q) * a.k + col, lane);
        }
    }
}

__launch_bounds__(256)
__global__ void ds41_exl3_postrot_kernel(PostrotArgs a) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t nblk   = a.n / kHad;
    const uint64_t items  = uint64_t(a.rows) * nblk;
    const uint64_t stride = uint64_t(gridDim.x) * kRotWarps;
    for (uint64_t it = uint64_t(blockIdx.x) * kRotWarps + (threadIdx.x >> 5); it < items; it += stride) {
        const uint32_t r   = uint32_t(it / nblk);
        const uint32_t b   = uint32_t(it % nblk);
        const uint64_t col = uint64_t(b) * kHad + 4u * lane;
        const uint64_t idx = uint64_t(r) * a.n + col;
        float          v[4];
        load4_f32(a.in + idx, v);
        postrot_store(v, a.svh + col, a.out, idx, a.out_f32, a.accum, lane);
    }
}

// Rows-exact grouped tile-block GEMV. CTA (x, y) = nt tiles [x ntpc, (x + 1) ntpc) of group y (grid-stride over
// groups). Raw mode: out[buf, cols] = act[buf, :] @ Wq[expert][:, cols]. Fused mode (svh != nullptr, ntpc == 8):
// y[buf, 128-col block] = postrot(...) with svh[expert]. grid = (nt_total / ntpc, min(max_groups, 65535)), 256 thr.
template <uint32_t K2, uint32_t MR>
__launch_bounds__(256)
__global__ void ds41_exl3_gemv_exact_kernel(GemvArgs a) {
    __shared__ float                 red[kGemvWarps * GemvShape<MR>::kRed];
    __shared__ __align__(16) float   s_out[MR * kHad];

    const GemvCtx   cx       = gemv_ctx(a.k, a.n, TileGeom<K2>::kWords);
    const LaneCoord lc       = exl3_lane_coord<K2>(cx.lane);
    const uint32_t  nt0      = blockIdx.x * a.ntpc;
    const bool      fused    = a.svh != nullptr;
    const uint32_t  n_groups = a.groups != nullptr ? uint32_t(a.groups[0]) : (a.dense_rows + MR - 1u) / MR;

    for (uint32_t g = blockIdx.y; g < n_groups; g += gridDim.y) {
        uint32_t       expert = 0u;
        uint32_t       buf[MR];
        const uint32_t cnt = gemv_group<MR>(a.groups, a.dense_rows, g, expert, buf);
        const uint32_t* tb = a.trellis + uint64_t(expert) * a.expert_stride_words +
                             uint64_t(nt0) * TileGeom<K2>::kWords;
        gemv_columns<K2, MR>(tb, a.ntpc, cx, lc, a.act, buf, cnt, red, fused ? s_out : nullptr, a.out,
                             uint64_t(nt0) * 16u, a.n);
        if (fused) {
            if (cx.warp < cnt) {  // warp i finishes row i of the group (warp-uniform)
                const uint32_t bi  = pick_buf<MR>(buf, cx.warp);
                const uint64_t col = uint64_t(nt0) * 16u + 4u * cx.lane;
                float          v[4];
                load4_f32(s_out + cx.warp * kHad + 4u * cx.lane, v);
                postrot_store(v, a.svh + uint64_t(expert) * a.n + col, a.y, uint64_t(bi) * a.n + col, a.y_f32,
                              a.accum, cx.lane);
            }
            __syncthreads();
        }
    }
}

// Fused MoE gate/up (ntpc == 8): w1 columns -> SMEM, w3 columns -> SMEM (same K split / order as the raw GEMV),
// then warp i: a~[buf_i, 128-col block] = swiglu_block(...) == ds41_exl3_swiglu_rot_kernel on the raw outputs.
// grid = (n / 128, min(max_groups, 65535)), 256 threads.
template <uint32_t K2, uint32_t MR>
__launch_bounds__(256)
__global__ void ds41_exl3_gate_up_kernel(GateUpArgs a) {
    __shared__ float               red[kGemvWarps * GemvShape<MR>::kRed];
    __shared__ __align__(16) float s_g[MR * kHad];
    __shared__ __align__(16) float s_u[MR * kHad];

    const GemvCtx   cx       = gemv_ctx(a.k, a.n, TileGeom<K2>::kWords);
    const LaneCoord lc       = exl3_lane_coord<K2>(cx.lane);
    const uint32_t  nt0      = blockIdx.x * kTilesPerBlock;
    const uint32_t  n_groups = a.groups != nullptr ? uint32_t(a.groups[0]) : (a.dense_rows + MR - 1u) / MR;

    for (uint32_t g = blockIdx.y; g < n_groups; g += gridDim.y) {
        uint32_t       expert = 0u;
        uint32_t       buf[MR];
        const uint32_t cnt = gemv_group<MR>(a.groups, a.dense_rows, g, expert, buf);
        const uint64_t off = uint64_t(expert) * a.expert_stride_words + uint64_t(nt0) * TileGeom<K2>::kWords;
        gemv_columns<K2, MR>(a.w1 + off, kTilesPerBlock, cx, lc, a.xa, buf, cnt, red, s_g, nullptr, 0u, a.n);
        gemv_columns<K2, MR>(a.w3 + off, kTilesPerBlock, cx, lc, a.xb, buf, cnt, red, s_u, nullptr, 0u, a.n);
        if (cx.warp < cnt) {
            const uint32_t bi   = pick_buf<MR>(buf, cx.warp);
            const uint64_t col  = uint64_t(nt0) * 16u + 4u * cx.lane;
            const uint64_t eidx = uint64_t(expert) * a.n + col;
            float          gv[4];
            float          uv[4];
            load4_f32(s_g + cx.warp * kHad + 4u * cx.lane, gv);
            load4_f32(s_u + cx.warp * kHad + 4u * cx.lane, uv);
            swiglu_block(gv, uv, a.svh1 + eidx, a.svh3 + eidx, a.suh2 + eidx, a.limit, a.at + uint64_t(bi) * a.n + col,
                         cx.lane);
        }
        __syncthreads();
    }
}

// Wave 7 fused GEMV: ds41_exl3_gemv_exact_kernel's svh != nullptr mode on gemv_block_opt (bitwise identical).
template <uint32_t K2, uint32_t MR>
__launch_bounds__(256, 2)
__global__ void ds41_exl3_gemv_opt_kernel(GemvArgs a) {
    __shared__ float                  red[kGemvWarps * GemvShape<MR>::kRed];
    __shared__ __align__(16) uint32_t stage[kGemvWarps * OptShape<K2, MR>::kWords];
    __shared__ __align__(16) float    s_out[MR * kHad];

    const GemvCtx   cx       = gemv_ctx(a.k, a.n, TileGeom<K2>::kWords);
    const LaneCoord lc       = exl3_lane_coord<K2>(cx.lane);
    const uint32_t  nt0      = blockIdx.x * kTilesPerBlock;
    const uint32_t  n_groups = a.groups != nullptr ? uint32_t(a.groups[0]) : (a.dense_rows + MR - 1u) / MR;

    for (uint32_t g = blockIdx.y; g < n_groups; g += gridDim.y) {
        uint32_t        expert = 0u;
        uint32_t        buf[MR];
        const uint32_t  cnt = gemv_group<MR>(a.groups, a.dense_rows, g, expert, buf);
        const uint32_t* tb  = a.trellis + uint64_t(expert) * a.expert_stride_words +
                             uint64_t(nt0) * TileGeom<K2>::kWords;
        gemv_block_opt<K2, MR>(tb, cx, lc, a.act, buf, cnt, red, stage, s_out);
        if (cx.warp < cnt) {
            const uint32_t bi  = pick_buf<MR>(buf, cx.warp);
            const uint64_t col = uint64_t(nt0) * 16u + 4u * cx.lane;
            float          v[4];
            load4_f32(s_out + cx.warp * kHad + 4u * cx.lane, v);
            postrot_store(v, a.svh + uint64_t(expert) * a.n + col, a.y, uint64_t(bi) * a.n + col, a.y_f32, a.accum,
                          cx.lane);
        }
        __syncthreads();
    }
}

// Wave 7 fused gate/up: ds41_exl3_gate_up_kernel on gemv_block_opt (bitwise identical).
template <uint32_t K2, uint32_t MR>
__launch_bounds__(256, 2)
__global__ void ds41_exl3_gate_up_opt_kernel(GateUpArgs a) {
    __shared__ float                  red[kGemvWarps * GemvShape<MR>::kRed];
    __shared__ __align__(16) uint32_t stage[kGemvWarps * OptShape<K2, MR>::kWords];
    __shared__ __align__(16) float    s_g[MR * kHad];
    __shared__ __align__(16) float    s_u[MR * kHad];

    const GemvCtx   cx       = gemv_ctx(a.k, a.n, TileGeom<K2>::kWords);
    const LaneCoord lc       = exl3_lane_coord<K2>(cx.lane);
    const uint32_t  nt0      = blockIdx.x * kTilesPerBlock;
    const uint32_t  n_groups = a.groups != nullptr ? uint32_t(a.groups[0]) : (a.dense_rows + MR - 1u) / MR;

    for (uint32_t g = blockIdx.y; g < n_groups; g += gridDim.y) {
        uint32_t       expert = 0u;
        uint32_t       buf[MR];
        const uint32_t cnt = gemv_group<MR>(a.groups, a.dense_rows, g, expert, buf);
        const uint64_t off = uint64_t(expert) * a.expert_stride_words + uint64_t(nt0) * TileGeom<K2>::kWords;
        gemv_block_opt<K2, MR>(a.w1 + off, cx, lc, a.xa, buf, cnt, red, stage, s_g);
        gemv_block_opt<K2, MR>(a.w3 + off, cx, lc, a.xb, buf, cnt, red, stage, s_u);
        if (cx.warp < cnt) {
            const uint32_t bi   = pick_buf<MR>(buf, cx.warp);
            const uint64_t col  = uint64_t(nt0) * 16u + 4u * cx.lane;
            const uint64_t eidx = uint64_t(expert) * a.n + col;
            float          gv[4];
            float          uv[4];
            load4_f32(s_g + cx.warp * kHad + 4u * cx.lane, gv);
            load4_f32(s_u + cx.warp * kHad + 4u * cx.lane, uv);
            swiglu_block(gv, uv, a.svh1 + eidx, a.svh3 + eidx, a.suh2 + eidx, a.limit, a.at + uint64_t(bi) * a.n + col,
                         cx.lane);
        }
        __syncthreads();
    }
}

// Exact unpack of Wq (F16 [k, n]); one warp per tile. k, n multiples of 16.
template <uint32_t K2>
__launch_bounds__(256)
__global__ void ds41_exl3_unpack_kernel(const uint32_t* trellis, uint16_t* out, uint32_t k, uint32_t n) {
    constexpr uint32_t kTileWords = TileGeom<K2>::kWords;
    const uint32_t     lane       = threadIdx.x & 31u;
    const uint32_t     q          = lane & 3u;
    const uint32_t     cg         = lane >> 2;
    const uint32_t     nt_total   = n >> 4;
    const uint64_t     tiles      = uint64_t(k >> 4) * nt_total;
    const uint64_t     stride     = uint64_t(gridDim.x) * (blockDim.x >> 5);
    const LaneCoord    lc         = exl3_lane_coord<K2>(lane);
    for (uint64_t t = uint64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5); t < tiles; t += stride) {
        const uint64_t kt = t / nt_total;
        const uint64_t nt = t % nt_total;
        uint32_t       w0;
        uint32_t       w1;
        uint32_t       w2;
        exl3_load_lane<K2>(trellis + t * kTileWords, lc, w0, w1, w2);
        uint32_t h[4];
        exl3_decode8<K2>(w0, w1, w2, lc.off, h);
        const uint64_t r0 = kt * 16u + 2u * q;
        const uint64_t c0 = nt * 16u + cg;
        const uint64_t c1 = c0 + 8u;
        out[r0 * n + c0]         = uint16_t(h[0] & 0xFFFFu);
        out[(r0 + 1u) * n + c0]  = uint16_t(h[0] >> 16);
        out[(r0 + 8u) * n + c0]  = uint16_t(h[1] & 0xFFFFu);
        out[(r0 + 9u) * n + c0]  = uint16_t(h[1] >> 16);
        out[r0 * n + c1]         = uint16_t(h[2] & 0xFFFFu);
        out[(r0 + 1u) * n + c1]  = uint16_t(h[2] >> 16);
        out[(r0 + 8u) * n + c1]  = uint16_t(h[3] & 0xFFFFu);
        out[(r0 + 9u) * n + c1]  = uint16_t(h[3] >> 16);
    }
}

// Exact-path expert grouping: pairs (row, slot) in ascending pair order are appended to the open group of their
// expert (<= cap <= kMR pairs per group; cap = the GEMV's MaxRows). Deterministic; groups[0] = n_groups. 256 threads.
__launch_bounds__(256)
__global__ void ds41_exl3_moe_groups_kernel(const int32_t* ids, uint32_t pairs, uint32_t num_experts, uint32_t cap,
                                            int32_t* groups) {
    __shared__ int32_t open_g[kMaxExperts];
    __shared__ int32_t open_c[kMaxExperts];
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        open_g[e] = -1;
        open_c[e] = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        int32_t ng = 0;
        for (uint32_t p = 0u; p < pairs; ++p) {
            const int32_t e = ids[p];
            if (e < 0 || uint32_t(e) >= num_experts) {
                continue;
            }
            int32_t g = open_g[e];
            if (g < 0 || open_c[e] >= int32_t(cap)) {
                g         = ng++;
                open_g[e] = g;
                open_c[e] = 0;
                int32_t* rec = groups + kGroupHdr + uint64_t(g) * kGroupInts;
                rec[0]       = e;
                for (uint32_t i = 0u; i < kMR; ++i) {
                    rec[2u + i] = int32_t(p);  // unused slots point at a valid buffer
                }
            }
            int32_t* rec          = groups + kGroupHdr + uint64_t(g) * kGroupInts;
            rec[2 + open_c[e]]    = int32_t(p);
            open_c[e]            += 1;
            rec[1]                = open_c[e];
        }
        groups[0] = ng;
    }
}

// MMA-path bucketing: stable counting sort of valid pairs by expert (ascending expert, then ascending pair),
// BM-row tile list, pair <-> buffer maps. One block of 1024 threads. Deterministic.
__launch_bounds__(1024)
__global__ void ds41_exl3_moe_bucket_kernel(const int32_t* ids, uint32_t pairs, uint32_t num_experts, uint32_t bm,
                                            uint32_t max_tiles, int32_t* pair_of_buf, int32_t* buf_of_pair,
                                            int32_t* tiles) {
    __shared__ uint32_t cnt[kMaxExperts];
    __shared__ uint32_t cur[kMaxExperts];
    __shared__ uint32_t s_valid;
    const uint32_t      tid = threadIdx.x;
    for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
        cnt[e] = 0u;
    }
    __syncthreads();
    for (uint32_t p = tid; p < pairs; p += blockDim.x) {
        const int32_t e = ids[p];
        if (e >= 0 && uint32_t(e) < num_experts) {
            atomicAdd(&cnt[e], 1u);  // integer counts: order-independent
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t nt  = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            cur[e]           = off;
            const uint32_t c = cnt[e];
            for (uint32_t s = 0u; s < c; s += bm) {
                if (nt < max_tiles) {
                    int32_t* rec = tiles + 1u + 3u * uint64_t(nt);
                    rec[0]       = int32_t(e);
                    rec[1]       = int32_t(off + s);
                    rec[2]       = int32_t((c - s) < bm ? (c - s) : bm);
                }
                ++nt;
            }
            off += c;
        }
        tiles[0] = int32_t(nt < max_tiles ? nt : max_tiles);
        s_valid  = off;
    }
    __syncthreads();
    if (tid < 32u) {
        const uint32_t lane = tid;
        for (uint32_t base = 0u; base < pairs; base += 32u) {
            const uint32_t p     = base + lane;
            const int32_t  e     = p < pairs ? ids[p] : -1;
            const bool     valid = e >= 0 && uint32_t(e) < num_experts;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const uint32_t key   = valid ? uint32_t(e) : 0xFFFFFFFFu;
            const uint32_t peers = __match_any_sync(kFullMask, key);
            const uint32_t rank  = __popc(peers & ((1u << lane) - 1u));
            const uint32_t start = valid ? cur[e] : 0u;
            __syncwarp();
            if (valid && rank == 0u) {
                cur[e] = start + uint32_t(__popc(peers));
            }
            __syncwarp();
            if (p < pairs) {
                if (valid) {
                    const uint32_t qb = start + rank;
                    pair_of_buf[qb]   = int32_t(p);
                    buf_of_pair[p]    = int32_t(qb);
                } else {
                    buf_of_pair[p] = -1;
                }
            }
#else
            (void)valid;
            if (lane == 0u) {
                for (uint32_t l = 0u; l < 32u && base + l < pairs; ++l) {
                    const uint32_t pp = base + l;
                    const int32_t  ee = ids[pp];
                    if (ee >= 0 && uint32_t(ee) < num_experts) {
                        const uint32_t qb = cur[ee]++;
                        pair_of_buf[qb]   = int32_t(pp);
                        buf_of_pair[pp]   = int32_t(qb);
                    } else {
                        buf_of_pair[pp] = -1;
                    }
                }
            }
            __syncwarp();
#endif
        }
    }
    __syncthreads();
    for (uint32_t qb = s_valid + tid; qb < pairs; qb += blockDim.x) {
        pair_of_buf[qb] = -1;
    }
}

// Fused: g = postrot(g~, svh1), u = postrot(u~, svh3), a = swiglu(g, u), a~ = prerot(a, suh2) -> F16.
__launch_bounds__(256)
__global__ void ds41_exl3_swiglu_rot_kernel(SwigluArgs a) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t nblk   = a.n / kHad;
    const uint64_t items  = uint64_t(a.nbuf) * nblk;
    const uint64_t stride = uint64_t(gridDim.x) * kRotWarps;
    for (uint64_t it = uint64_t(blockIdx.x) * kRotWarps + (threadIdx.x >> 5); it < items; it += stride) {
        const uint32_t q = uint32_t(it / nblk);
        const uint32_t b = uint32_t(it % nblk);
        uint32_t       row;
        uint32_t       e;
        if (!resolve_pair(a.ids, a.pair_of_buf, q, a.top_k, a.num_experts, row, e)) {
            continue;  // warp-uniform
        }
        (void)row;  // the a~ buffer is indexed by q; the source row is not needed here
        const uint64_t col  = uint64_t(b) * kHad + 4u * lane;
        const uint64_t bidx = uint64_t(q) * a.n + col;
        const uint64_t eidx = uint64_t(e) * a.n + col;
        float          g[4];
        float          u[4];
        load4_f32(a.gt + bidx, g);
        load4_f32(a.ut + bidx, u);
        swiglu_block(g, u, a.svh1 + eidx, a.svh3 + eidx, a.suh2 + eidx, a.limit, a.at + bidx, lane);
    }
}

// y[r] = (accum ? y[r] : 0) + sum_{s = 0..top_k-1} wt[r, s] * postrot(z~[buf(r, s)], svh2[e]) in fixed slot order.
__launch_bounds__(256)
__global__ void ds41_exl3_moe_combine_kernel(CombineArgs a) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t nblk   = a.k / kHad;
    const uint64_t items  = uint64_t(a.rows) * nblk;
    const uint64_t stride = uint64_t(gridDim.x) * kRotWarps;
    for (uint64_t it = uint64_t(blockIdx.x) * kRotWarps + (threadIdx.x >> 5); it < items; it += stride) {
        const uint32_t r   = uint32_t(it / nblk);
        const uint32_t b   = uint32_t(it % nblk);
        const uint64_t col = uint64_t(b) * kHad + 4u * lane;
        float*         yp  = a.y + uint64_t(r) * a.k + col;
        float          acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (a.accum != 0u) {
            load4_f32(yp, acc);
        }
        for (uint32_t s = 0u; s < a.top_k; ++s) {
            const uint32_t p  = r * a.top_k + s;
            uint32_t       e  = 0u;
            float          wt = 1.0f;
            int32_t        qb = int32_t(r);
            if (a.ids != nullptr) {
                const int32_t ev = a.ids[p];
                if (ev < 0 || uint32_t(ev) >= a.num_experts) {
                    continue;  // warp-uniform
                }
                e  = uint32_t(ev);
                wt = a.wts[p];
                qb = a.buf_of_pair != nullptr ? a.buf_of_pair[p] : int32_t(p);
                if (qb < 0) {
                    continue;
                }
            }
            float          z[4];
            const uint64_t zidx = uint64_t(qb) * a.k + col;
            if (a.rotated == 2u) {
                load4_act(a.zt, 0u, zidx, z);  // BF16 [nbuf, k], already post-rotated (prefill MMA epilogue)
            } else {
                load4_f32(a.zt + zidx, z);
                if (a.rotated == 0u) {
                    postrot_vals(z, a.svh2 + uint64_t(e) * a.k + col, lane);
                }
            }
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                acc[i] = __fadd_rn(acc[i], __fmul_rn(wt, z[i]));
            }
        }
        *reinterpret_cast<float4*>(yp) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
}

inline constexpr uint32_t kFp8RowMax = 16384u;  // == mma_fp8_max_k() (32 KiB F16 SMEM row)
inline constexpr float    kE4m3Max   = 448.0f;

// One CTA (256 threads) per buffer q (grid-stride). kFp8: the F16 a~ row is staged in SMEM, then quantised with the
// exact ds41_exl3_fp8_rows_kernel arithmetic (block amax of the f16 values, scale = amax / 448, q = e4m3_satfinite(
// f16 * (448 / amax)), permuted k-tiles). Requires n <= kFp8RowMax when kFp8.
template <bool kFp8>
__launch_bounds__(256)
__global__ void ds41_exl3_moe_swiglu_bf16_kernel(SwigluBf16Args a) {
    __shared__ __align__(16) __half s_x[kFp8 ? kFp8RowMax : 8u];
    __shared__ float                s_red[kRotWarps];
    (void)s_x;  // both only used by the FP8 instantiation
    (void)s_red;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    for (uint32_t q = blockIdx.x; q < a.nbuf; q += gridDim.x) {
        uint32_t row;
        uint32_t e;
        if (!resolve_pair(a.ids, a.pair_of_buf, q, a.top_k, a.num_experts, row, e)) {
            continue;  // block-uniform
        }
        (void)row;
        float amax = 0.0f;
        for (uint32_t b = warp; b < a.n / kHad; b += kRotWarps) {
            const uint32_t col  = b * kHad + 4u * lane;
            const uint64_t bidx = uint64_t(q) * a.n + col;
            float          g[4];
            float          u[4];
            load4_act(a.gt, 0u, bidx, g);
            load4_act(a.ut, 0u, bidx, u);
            float act[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                act[i] = swiglu_asym(g[i], u[i], a.limit);
            }
            const __half* suh = a.suh2 + uint64_t(e) * a.n + col;
            if constexpr (kFp8) {
                prerot_store(act, suh, s_x + col, lane);
                const uint2  hv  = *reinterpret_cast<const uint2*>(s_x + col);  // own lanes' values: no barrier
                const float2 f01 = __half22float2(u32_as_h2(hv.x));
                const float2 f23 = __half22float2(u32_as_h2(hv.y));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
            } else {
                prerot_store(act, suh, reinterpret_cast<__half*>(a.at) + bidx, lane);
            }
        }
        (void)amax;  // only read by the FP8 instantiation
        if constexpr (kFp8) {
            uint8_t* orow = a.at + uint64_t(q) * 2u * a.n;
#pragma unroll
            for (uint32_t m = 16u; m > 0u; m >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, m));
            }
            if (lane == 0u) {
                s_red[warp] = amax;
            }
            __syncthreads();
            float bmax = s_red[0];
#pragma unroll
            for (uint32_t w = 1u; w < kRotWarps; ++w) {
                bmax = fmaxf(bmax, s_red[w]);
            }
            const bool  live  = bmax > 0.0f && bmax <= 65504.0f;  // finite, non-zero row
            const float scale = live ? __fdiv_rn(bmax, kE4m3Max) : 0.0f;
            const float inv   = live ? __fdiv_rn(kE4m3Max, bmax) : 0.0f;
            if (tid == 0u) {
                *reinterpret_cast<float*>(orow) = scale;
            }
            for (uint32_t kt = tid; kt < a.n / 16u; kt += kRotThreads) {
                const __half* xs = s_x + kt * 16u;
                uint32_t      pk[8];
#pragma unroll
                for (uint32_t pi = 0u; pi < 8u; ++pi) {
                    const uint32_t k0 = 2u * (pi >> 1) + 8u * (pi & 1u);  // 0, 8, 2, 10, 4, 12, 6, 14
                    const float2   f  = __half22float2(*reinterpret_cast<const __half2*>(xs + k0));
                    const float2   sv = make_float2(__fmul_rn(f.x, inv), __fmul_rn(f.y, inv));
                    pk[pi]            = uint32_t(__nv_cvt_float2_to_fp8x2(sv, __NV_SATFINITE, __NV_E4M3));
                }
                *reinterpret_cast<uint4*>(orow + a.n + kt * 16u) = make_uint4(
                    pk[0] | (pk[1] << 16), pk[2] | (pk[3] << 16), pk[4] | (pk[5] << 16), pk[6] | (pk[7] << 16));
            }
            __syncthreads();  // s_x / s_red reuse by the next buffer
        }
    }
}

// =================================================================================================================
// Wave 2C grouped linear (exl3_grouped_linear): G <= 8 independent EXL3 matrices on interleaved row-major
// x[r, g, K] -> y[r, g, N] (BF16). Every per-(row, group) value goes through the SAME helpers / reduction as
// exl3_linear on the de-interleaved slice (prerot_store, gemv_columns, postrot_store), so the result is bitwise
// identical to G separate exl3_linear calls.
// =================================================================================================================
template <typename T>
__device__ __forceinline__ T grp_pick(const T (&arr)[8], uint32_t g) {
    T v = arr[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        v = (i == g) ? arr[i] : v;
    }
    return v;
}

// xt[g, r, :] = f16(FWHT(x[r, g, :] * suh_g) / sqrt(128)). One warp per (g, r, 128-block), grid-stride.
__launch_bounds__(256)
__global__ void ds41_exl3_grouped_prerot_kernel(const uint16_t* x, Exl3GroupPtrs ptrs, uint32_t num_groups,
                                                uint32_t rows, uint32_t k, __half* xt) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t nblk   = k / kHad;
    const uint64_t items  = uint64_t(num_groups) * rows * nblk;
    const uint64_t stride = uint64_t(gridDim.x) * kRotWarps;
    for (uint64_t it = uint64_t(blockIdx.x) * kRotWarps + (threadIdx.x >> 5); it < items; it += stride) {
        const uint64_t gr  = it / nblk;  // = g * rows + r
        const uint32_t b   = uint32_t(it % nblk);
        const uint32_t g   = uint32_t(gr / rows);
        const uint32_t r   = uint32_t(gr % rows);
        const uint64_t col = uint64_t(b) * kHad + 4u * lane;
        float          v[4];
        load4_act(x, 0u, (uint64_t(r) * num_groups + g) * k + col, v);
        prerot_store(v, grp_pick(ptrs.suh, g) + col, xt + gr * k + col, lane);
    }
}

struct GroupedGemvArgs {
    Exl3GroupPtrs ptrs;
    const __half* xt;          // F16 [G, rows_total, k] (group-major pre-rotated activations)
    float*        raw;         // unfused: F32 [G, nrows, n] raw columns of this row slice
    uint16_t*     y;           // fused: BF16 [rows_total, G, n]
    uint32_t      k;
    uint32_t      n;
    uint32_t      num_groups;
    uint32_t      rows_total;
    uint32_t      row0;        // row slice [row0, row0 + nrows)
    uint32_t      nrows;
    uint32_t      ntpc;        // nt tiles per CTA (8 when fused)
    uint32_t      fused;
};

// CTA (x, y): nt tiles [x ntpc, (x + 1) ntpc) of item y = g * row_tiles + tile (grid-stride over items), rows of
// the tile = MR consecutive rows of the slice. Same gemv_columns call as ds41_exl3_gemv_exact_kernel.
template <uint32_t K2, uint32_t MR>
__launch_bounds__(256)
__global__ void ds41_exl3_grouped_gemv_kernel(GroupedGemvArgs a) {
    __shared__ float               red[kGemvWarps * GemvShape<MR>::kRed];
    __shared__ __align__(16) float s_out[MR * kHad];

    const GemvCtx   cx        = gemv_ctx(a.k, a.n, TileGeom<K2>::kWords);
    const LaneCoord lc        = exl3_lane_coord<K2>(cx.lane);
    const uint32_t  nt0       = blockIdx.x * a.ntpc;
    const uint32_t  row_tiles = (a.nrows + MR - 1u) / MR;
    const uint64_t  items     = uint64_t(a.num_groups) * row_tiles;
    for (uint64_t it = blockIdx.y; it < items; it += gridDim.y) {
        const uint32_t g    = uint32_t(it / row_tiles);
        const uint32_t tile = uint32_t(it % row_tiles);
        uint32_t       expert;
        uint32_t       buf[MR];
        const uint32_t cnt = gemv_group<MR>(nullptr, a.nrows, tile, expert, buf);  // buf = slice-local rows
        (void)expert;
        const uint32_t* tb  = grp_pick(a.ptrs.trellis, g) + uint64_t(nt0) * TileGeom<K2>::kWords;
        const __half*   act = a.xt + (uint64_t(g) * a.rows_total + a.row0) * a.k;
        float*          raw = a.fused != 0u ? nullptr : a.raw + uint64_t(g) * a.nrows * a.n;
        gemv_columns<K2, MR>(tb, a.ntpc, cx, lc, act, buf, cnt, red, a.fused != 0u ? s_out : nullptr, raw,
                             uint64_t(nt0) * 16u, a.n);
        if (a.fused != 0u) {
            if (cx.warp < cnt) {  // warp i finishes row i of the tile (warp-uniform)
                const uint32_t r   = a.row0 + pick_buf<MR>(buf, cx.warp);
                const uint64_t col = uint64_t(nt0) * 16u + 4u * cx.lane;
                float          v[4];
                load4_f32(s_out + cx.warp * kHad + 4u * cx.lane, v);
                postrot_store(v, grp_pick(a.ptrs.svh, g) + col, a.y, (uint64_t(r) * a.num_groups + g) * a.n + col,
                              0u, 0u, cx.lane);
            }
            __syncthreads();
        }
    }
}

// Unfused epilogue: y[row0 + i, g, :] = BF16(postrot(raw[g, i, :], svh_g)). One warp per (g, i, 128-block).
__launch_bounds__(256)
__global__ void ds41_exl3_grouped_postrot_kernel(const float* raw, Exl3GroupPtrs ptrs, uint32_t num_groups,
                                                 uint32_t row0, uint32_t nrows, uint32_t n, uint16_t* y) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t nblk   = n / kHad;
    const uint64_t items  = uint64_t(num_groups) * nrows * nblk;
    const uint64_t stride = uint64_t(gridDim.x) * kRotWarps;
    for (uint64_t it = uint64_t(blockIdx.x) * kRotWarps + (threadIdx.x >> 5); it < items; it += stride) {
        const uint64_t gi  = it / nblk;  // = g * nrows + i
        const uint32_t b   = uint32_t(it % nblk);
        const uint32_t g   = uint32_t(gi / nrows);
        const uint32_t i   = uint32_t(gi % nrows);
        const uint64_t col = uint64_t(b) * kHad + 4u * lane;
        float          v[4];
        load4_f32(raw + gi * n + col, v);
        postrot_store(v, grp_pick(ptrs.svh, g) + col, y, (uint64_t(row0 + i) * num_groups + g) * n + col, 0u, 0u,
                      lane);
    }
}

} // namespace detail::exl3

// =================================================================================================================
// Host side
// =================================================================================================================
namespace {

namespace ex = detail::exl3;

cudaStream_t cu_stream(CudaStream& s) {
    return static_cast<cudaStream_t>(s.raw_stream());
}

Status bad_arg(const char* fn, const std::string& msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

Status cuda_fail(const char* fn, cudaError_t e) {
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
}

#define DS41_EXL3_CUDA_TRY(fn, expr)                \
    do {                                            \
        const cudaError_t ds41_err_ = (expr);       \
        if (ds41_err_ != cudaSuccess) {             \
            return cuda_fail((fn), ds41_err_);      \
        }                                           \
    } while (0)

#define DS41_EXL3_TRY(expr)                         \
    do {                                            \
        Status ds41_st_ = (expr);                   \
        if (!ds41_st_.ok()) {                       \
            return ds41_st_;                        \
        }                                           \
    } while (0)

bool k2_supported(uint32_t k2) noexcept {
    return k2 == 5u || k2 == 6u || k2 == 10u || k2 == 12u;
}

uint64_t align256(uint64_t v) noexcept {
    return (v + 255u) & ~uint64_t(255u);
}

uint64_t matrix_words(uint32_t k, uint32_t n, uint32_t k2) noexcept {
    return uint64_t(k / 16u) * uint64_t(n / 16u) * 4u * k2;
}

uint32_t grid_items(uint64_t items, uint32_t per_block) noexcept {
    uint64_t b = (items + per_block - 1u) / per_block;
    if (b == 0u) {
        b = 1u;
    }
    return uint32_t(b < ex::kMaxGridX ? b : ex::kMaxGridX);
}

Status need_buf(const char* fn, const char* name, const BufferView& v, uint64_t bytes, uint64_t align) {
    if (!v.valid()) {
        return bad_arg(fn, std::string(name) + " is not a valid device buffer");
    }
    if (v.size < bytes) {
        return bad_arg(fn, std::string(name) + " too small (" + std::to_string(v.size) + " < " +
                               std::to_string(bytes) + " bytes)");
    }
    if ((v.dev_addr % align) != 0u) {
        return bad_arg(fn, std::string(name) + " must be " + std::to_string(align) + "-byte aligned");
    }
    return Status::Ok();
}

// Shape / codebook / buffer checks for one EXL3 matrix or an E-expert bank.
Status check_exl3(const char* fn, const char* name, const BufferView& trellis, const BufferView& suh,
                  const BufferView& svh, uint32_t k, uint32_t n, uint32_t k2, uint32_t mul1, uint32_t experts,
                  uint32_t dim_align, bool need_scales) {
    if (k == 0u || n == 0u || (k % dim_align) != 0u || (n % dim_align) != 0u) {
        return bad_arg(fn, std::string(name) + ": k=" + std::to_string(k) + ", n=" + std::to_string(n) +
                               " must be positive multiples of " + std::to_string(dim_align));
    }
    if (!k2_supported(k2)) {
        return bad_arg(fn, std::string(name) + ": unsupported k2=" + std::to_string(k2) +
                               " (expected 5, 6, 10 or 12)");
    }
    if (mul1 != kExl3Mul1Const) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string(fn) + ": " + name + ": only the EXL3 `mul1` codebook (0x83DCD12D) is supported");
    }
    if (experts == 0u) {
        return bad_arg(fn, std::string(name) + ": num_experts must be > 0");
    }
    DS41_EXL3_TRY(need_buf(fn, name, trellis, uint64_t(experts) * matrix_words(k, n, k2) * 4u, 4u));
    if (need_scales) {
        DS41_EXL3_TRY(need_buf(fn, "suh", suh, uint64_t(experts) * k * 2u, 8u));
        DS41_EXL3_TRY(need_buf(fn, "svh", svh, uint64_t(experts) * n * 2u, 8u));
    }
    return Status::Ok();
}

cudaError_t launch_prerot(cudaStream_t s, const ex::PrerotArgs& a) {
    const uint64_t items = uint64_t(a.nbuf) * (a.k / ex::kHad);
    ex::ds41_exl3_prerot_kernel<<<grid_items(items, ex::kRotWarps), ex::kRotThreads, 0, s>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_postrot(cudaStream_t s, const ex::PostrotArgs& a) {
    const uint64_t items = uint64_t(a.rows) * (a.n / ex::kHad);
    ex::ds41_exl3_postrot_kernel<<<grid_items(items, ex::kRotWarps), ex::kRotThreads, 0, s>>>(a);
    return cudaGetLastError();
}

// Rollback flags: set and not "0" disables. Read on every call (host getenv, ~30 ns; CUDA-graph safe).
bool env_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

bool fused_gemv_enabled() noexcept {
    return !env_on("STATOR_NO_DS41_EXL3_FUSED_GEMV");
}

// Wave 7 MoE decode engine (gemv_block_opt): needs 16-byte aligned trellis words.
bool opt_gemv_enabled(const uint32_t* t1, const uint32_t* t3, const uint32_t* t2) noexcept {
    const uintptr_t bits = reinterpret_cast<uintptr_t>(t1) | reinterpret_cast<uintptr_t>(t3) |
                           reinterpret_cast<uintptr_t>(t2);
    return (bits & 15u) == 0u && !env_on("STATOR_NO_DSV41_W7_EXL3_OPT");
}

// MaxRows of the rows-exact GEMV / exact-path MoE group capacity, from the row count only.
uint32_t rows_cap(uint32_t rows) noexcept {
    return rows <= 1u ? 1u : (rows == 2u ? 2u : (rows <= 4u ? 4u : 8u));
}

uint32_t clamp_grid_y(uint64_t v) noexcept {
    return v == 0u ? 1u : uint32_t(v < ex::kMaxGridY ? v : ex::kMaxGridY);
}

// Unfused tile width: widest of 8 / 4 / 2 / 1 nt tiles that still yields >= kTargetCtas CTAs.
uint32_t pick_ntpc(uint32_t nt_total, uint64_t est_groups) noexcept {
    uint32_t t = ex::kTilesPerBlock;
    while (t > 1u && uint64_t(nt_total / t) * est_groups < ex::kTargetCtas) {
        t >>= 1;
    }
    return t;
}

template <uint32_t K2>
cudaError_t launch_gemv_k2(cudaStream_t s, uint32_t mr, dim3 grid, const ex::GemvArgs& a, bool opt) {
    if (opt) {
        switch (mr) {
        case 1u:
            ex::ds41_exl3_gemv_opt_kernel<K2, 1u><<<grid, ex::kGemvThreads, 0, s>>>(a);
            return cudaGetLastError();
        case 2u:
            ex::ds41_exl3_gemv_opt_kernel<K2, 2u><<<grid, ex::kGemvThreads, 0, s>>>(a);
            return cudaGetLastError();
        case 4u:
            ex::ds41_exl3_gemv_opt_kernel<K2, 4u><<<grid, ex::kGemvThreads, 0, s>>>(a);
            return cudaGetLastError();
        default:
            break;  // MaxRows 8: original engine
        }
    }
    switch (mr) {
    case 1u:
        ex::ds41_exl3_gemv_exact_kernel<K2, 1u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 2u:
        ex::ds41_exl3_gemv_exact_kernel<K2, 2u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 4u:
        ex::ds41_exl3_gemv_exact_kernel<K2, 4u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    default:
        ex::ds41_exl3_gemv_exact_kernel<K2, 8u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    }
    return cudaGetLastError();
}

// opt: Wave 7 engine (fused mode only; the caller guarantees a 16-byte aligned trellis).
cudaError_t launch_gemv(cudaStream_t s, uint32_t k2, uint32_t mr, const ex::GemvArgs& a, uint64_t max_groups,
                        bool opt) {
    if (a.ntpc == 0u || ((a.n / 16u) % a.ntpc) != 0u || (a.svh != nullptr && a.ntpc != ex::kTilesPerBlock)) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((a.n / 16u) / a.ntpc, clamp_grid_y(max_groups));
    switch (k2) {
    case 5u:
        return launch_gemv_k2<5u>(s, mr, grid, a, opt && a.svh != nullptr);
    case 6u:
        return launch_gemv_k2<6u>(s, mr, grid, a, opt && a.svh != nullptr);
    case 10u:
        return launch_gemv_k2<10u>(s, mr, grid, a, opt && a.svh != nullptr);
    case 12u:
        return launch_gemv_k2<12u>(s, mr, grid, a, opt && a.svh != nullptr);
    default:
        return cudaErrorInvalidValue;
    }
}

template <uint32_t K2>
cudaError_t launch_gate_up_k2(cudaStream_t s, uint32_t mr, dim3 grid, const ex::GateUpArgs& a, bool opt) {
    if (opt) {
        switch (mr) {
        case 1u:
            ex::ds41_exl3_gate_up_opt_kernel<K2, 1u><<<grid, ex::kGemvThreads, 0, s>>>(a);
            return cudaGetLastError();
        case 2u:
            ex::ds41_exl3_gate_up_opt_kernel<K2, 2u><<<grid, ex::kGemvThreads, 0, s>>>(a);
            return cudaGetLastError();
        case 4u:
            ex::ds41_exl3_gate_up_opt_kernel<K2, 4u><<<grid, ex::kGemvThreads, 0, s>>>(a);
            return cudaGetLastError();
        default:
            break;  // MaxRows 8: original engine
        }
    }
    switch (mr) {
    case 1u:
        ex::ds41_exl3_gate_up_kernel<K2, 1u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 2u:
        ex::ds41_exl3_gate_up_kernel<K2, 2u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 4u:
        ex::ds41_exl3_gate_up_kernel<K2, 4u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    default:
        ex::ds41_exl3_gate_up_kernel<K2, 8u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    }
    return cudaGetLastError();
}

cudaError_t launch_gate_up(cudaStream_t s, uint32_t k2, uint32_t mr, const ex::GateUpArgs& a, uint64_t max_groups,
                           bool opt) {
    const dim3 grid(a.n / ex::kHad, clamp_grid_y(max_groups));
    switch (k2) {
    case 5u:
        return launch_gate_up_k2<5u>(s, mr, grid, a, opt);
    case 6u:
        return launch_gate_up_k2<6u>(s, mr, grid, a, opt);
    case 10u:
        return launch_gate_up_k2<10u>(s, mr, grid, a, opt);
    case 12u:
        return launch_gate_up_k2<12u>(s, mr, grid, a, opt);
    default:
        return cudaErrorInvalidValue;
    }
}

// ---- Wave 2C grouped linear launchers ------------------------------------------------------------------------------
template <uint32_t K2>
cudaError_t launch_grouped_gemv_k2(cudaStream_t s, uint32_t mr, dim3 grid, const ex::GroupedGemvArgs& a) {
    switch (mr) {
    case 1u:
        ex::ds41_exl3_grouped_gemv_kernel<K2, 1u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 2u:
        ex::ds41_exl3_grouped_gemv_kernel<K2, 2u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 4u:
        ex::ds41_exl3_grouped_gemv_kernel<K2, 4u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    default:
        ex::ds41_exl3_grouped_gemv_kernel<K2, 8u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    }
    return cudaGetLastError();
}

cudaError_t launch_grouped_gemv(cudaStream_t s, uint32_t k2, uint32_t mr, const ex::GroupedGemvArgs& a) {
    if (a.ntpc == 0u || ((a.n / 16u) % a.ntpc) != 0u || (a.fused != 0u && a.ntpc != ex::kTilesPerBlock)) {
        return cudaErrorInvalidValue;
    }
    const uint64_t items = uint64_t(a.num_groups) * ((a.nrows + mr - 1u) / mr);
    const dim3     grid((a.n / 16u) / a.ntpc, clamp_grid_y(items));
    switch (k2) {
    case 5u:
        return launch_grouped_gemv_k2<5u>(s, mr, grid, a);
    case 6u:
        return launch_grouped_gemv_k2<6u>(s, mr, grid, a);
    case 10u:
        return launch_grouped_gemv_k2<10u>(s, mr, grid, a);
    case 12u:
        return launch_grouped_gemv_k2<12u>(s, mr, grid, a);
    default:
        return cudaErrorInvalidValue;
    }
}

cudaError_t launch_grouped_prerot(cudaStream_t s, const uint16_t* x, const ex::Exl3GroupPtrs& ptrs,
                                  uint32_t num_groups, uint32_t rows, uint32_t k, __half* xt) {
    const uint64_t items = uint64_t(num_groups) * rows * (k / ex::kHad);
    ex::ds41_exl3_grouped_prerot_kernel<<<grid_items(items, ex::kRotWarps), ex::kRotThreads, 0, s>>>(
        x, ptrs, num_groups, rows, k, xt);
    return cudaGetLastError();
}

cudaError_t launch_grouped_postrot(cudaStream_t s, const float* raw, const ex::Exl3GroupPtrs& ptrs,
                                   uint32_t num_groups, uint32_t row0, uint32_t nrows, uint32_t n, uint16_t* y) {
    const uint64_t items = uint64_t(num_groups) * nrows * (n / ex::kHad);
    ex::ds41_exl3_grouped_postrot_kernel<<<grid_items(items, ex::kRotWarps), ex::kRotThreads, 0, s>>>(
        raw, ptrs, num_groups, row0, nrows, n, y);
    return cudaGetLastError();
}

cudaError_t launch_unpack(cudaStream_t s, uint32_t k2, const uint32_t* trellis, uint16_t* out, uint32_t k,
                          uint32_t n) {
    const uint64_t tiles = uint64_t(k / 16u) * (n / 16u);
    const uint32_t grid  = grid_items(tiles, 8u);
    switch (k2) {
    case 5u:
        ex::ds41_exl3_unpack_kernel<5u><<<grid, 256, 0, s>>>(trellis, out, k, n);
        break;
    case 6u:
        ex::ds41_exl3_unpack_kernel<6u><<<grid, 256, 0, s>>>(trellis, out, k, n);
        break;
    case 10u:
        ex::ds41_exl3_unpack_kernel<10u><<<grid, 256, 0, s>>>(trellis, out, k, n);
        break;
    case 12u:
        ex::ds41_exl3_unpack_kernel<12u><<<grid, 256, 0, s>>>(trellis, out, k, n);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// ---- MoE scratch layout (shared by exl3_moe_scratch_bytes and the dispatchers) ------------------------------------
struct MoeLayout {
    uint64_t pairs     = 0;
    uint64_t max_tiles = 0;
    uint64_t xz        = 0;  // F16 x1~ [P, K] | F16 x3~ [P, K]; later aliased by F32 z~ [P, K]
    uint64_t gt        = 0;  // F32 [P, N]
    uint64_t ut        = 0;  // F32 [P, N]
    uint64_t at        = 0;  // F16 [P, N]
    uint64_t groups    = 0;  // I32 [4 + P * kGroupInts]
    uint64_t pob       = 0;  // I32 [P] buffer -> pair
    uint64_t bop       = 0;  // I32 [P] pair -> buffer
    uint64_t tiles     = 0;  // I32 [4 + 3 * max_tiles]
    uint64_t total     = 0;
};

MoeLayout moe_layout(uint32_t rows, uint32_t k, uint32_t n, uint32_t top_k) noexcept {
    MoeLayout      L;
    const uint64_t bm = ex::mma_tile_rows();
    L.pairs           = uint64_t(rows) * top_k;
    L.max_tiles       = L.pairs + (L.pairs + bm - 1u) / bm;
    uint64_t off      = 0;
    auto     take     = [&off](uint64_t bytes) {
        const uint64_t o = off;
        off += align256(bytes);
        return o;
    };
    L.xz     = take(L.pairs * k * 4u);
    L.gt     = take(L.pairs * n * 4u);
    L.ut     = take(L.pairs * n * 4u);
    L.at     = take(L.pairs * n * 2u);
    L.groups = take((ex::kGroupHdr + L.pairs * ex::kGroupInts) * 4u);
    L.pob    = take(L.pairs * 4u);
    L.bop    = take(L.pairs * 4u);
    L.tiles  = take((4u + 3u * L.max_tiles) * 4u);
    L.total  = off;
    return L;
}

struct MoeMat {
    const uint32_t* trellis      = nullptr;
    const __half*   suh          = nullptr;
    const __half*   svh          = nullptr;
    uint64_t        stride_words = 0;
    uint32_t        k            = 0;
    uint32_t        n            = 0;
    uint32_t        k2           = 0;
};

struct MoeRun {
    const uint16_t* x           = nullptr;
    const int32_t*  ids         = nullptr;  // nullptr => shared expert
    const float*    wts         = nullptr;
    float*          y           = nullptr;
    uint8_t*        scratch     = nullptr;
    uint32_t        rows        = 0;
    uint32_t        top_k       = 1;
    uint32_t        num_experts = 1;
    float           limit       = kSwigluLimit;
    bool            accum       = false;
    bool            mma         = false;
};

MoeMat bank_mat(const Exl3ExpertBankView& b) {
    MoeMat m;
    m.trellis      = b.trellis.dev_ptr<const uint32_t>();
    m.suh          = b.suh.dev_ptr<const __half>();
    m.svh          = b.svh.dev_ptr<const __half>();
    m.stride_words = matrix_words(b.k, b.n, b.k2);
    m.k            = b.k;
    m.n            = b.n;
    m.k2           = b.k2;
    return m;
}

MoeMat single_mat(const Exl3MatrixView& w) {
    MoeMat m;
    m.trellis      = w.trellis.dev_ptr<const uint32_t>();
    m.suh          = w.suh.dev_ptr<const __half>();
    m.svh          = w.svh.dev_ptr<const __half>();
    m.stride_words = matrix_words(w.k, w.n, w.k2);
    m.k            = w.k;
    m.n            = w.n;
    m.k2           = w.k2;
    return m;
}

// ---- exact (rows-exact) GEMV dispatch ----------------------------------------------------------------------------
struct GemvJob {
    const MoeMat*  w          = nullptr;
    const __half*  act        = nullptr;
    const int32_t* groups     = nullptr;  // nullptr: dense rows [0, dense_rows)
    uint32_t       dense_rows = 0;
    uint32_t       mr         = 8;
    uint64_t       est_groups = 1;        // occupancy estimate (never affects bits)
    uint64_t       max_groups = 1;        // grid.y bound
    bool           opt        = false;    // Wave 7 engine for the fused mode (never affects bits)
};

// Raw columns -> out F32 [*, n] with the widest tile width that keeps >= 48 CTAs.
cudaError_t exact_gemv_raw(cudaStream_t s, const GemvJob& j, float* out) {
    ex::GemvArgs g{};
    g.trellis             = j.w->trellis;
    g.expert_stride_words = j.w->stride_words;
    g.act                 = j.act;
    g.out                 = out;
    g.svh                 = nullptr;
    g.y                   = nullptr;
    g.groups              = j.groups;
    g.k                   = j.w->k;
    g.n                   = j.w->n;
    g.dense_rows          = j.dense_rows;
    g.ntpc                = pick_ntpc(j.w->n / 16u, j.est_groups);
    g.y_f32               = 1u;
    g.accum               = 0u;
    return launch_gemv(s, j.w->k2, j.mr, g, j.max_groups, j.opt);
}

// Fused 128-column GEMV + postrot(svh[expert]) -> y (BF16 / F32, accum).
cudaError_t exact_gemv_fused(cudaStream_t s, const GemvJob& j, void* y, bool y_f32, bool accum) {
    ex::GemvArgs g{};
    g.trellis             = j.w->trellis;
    g.expert_stride_words = j.w->stride_words;
    g.act                 = j.act;
    g.out                 = nullptr;
    g.svh                 = j.w->svh;
    g.y                   = y;
    g.groups              = j.groups;
    g.k                   = j.w->k;
    g.n                   = j.w->n;
    g.dense_rows          = j.dense_rows;
    g.ntpc                = ex::kTilesPerBlock;
    g.y_f32               = y_f32 ? 1u : 0u;
    g.accum               = accum ? 1u : 0u;
    return launch_gemv(s, j.w->k2, j.mr, g, j.max_groups, j.opt);
}

// FP8 E4M3 prefill operands: runtime flag, device support (sm_89+) and the in-SMEM row quantiser's K bound.
bool fp8_mma_ok(uint32_t k_max) noexcept {
    return !env_on("STATOR_NO_DS41_FP8_MMA") && k_max <= ex::mma_fp8_max_k() && k_max <= ex::kFp8RowMax &&
           ex::mma_fp8_available();
}

Status run_moe(const char* fn, cudaStream_t s, const MoeRun& r, const MoeMat& w1, const MoeMat& w3,
               const MoeMat& w2) {
    const uint32_t  K = w1.k;
    const uint32_t  N = w1.n;
    const MoeLayout L = moe_layout(r.rows, K, N, r.top_k);
    const uint32_t  P = uint32_t(L.pairs);

    __half*  xa     = reinterpret_cast<__half*>(r.scratch + L.xz);
    __half*  xb     = xa + uint64_t(P) * K;
    float*   zt     = reinterpret_cast<float*>(r.scratch + L.xz);  // aliases xa|xb after the w1/w3 GEMMs
    float*   gt     = reinterpret_cast<float*>(r.scratch + L.gt);
    float*   ut     = reinterpret_cast<float*>(r.scratch + L.ut);
    __half*  at     = reinterpret_cast<__half*>(r.scratch + L.at);
    int32_t* groups = reinterpret_cast<int32_t*>(r.scratch + L.groups);
    int32_t* pob    = reinterpret_cast<int32_t*>(r.scratch + L.pob);
    int32_t* bop    = reinterpret_cast<int32_t*>(r.scratch + L.bop);
    int32_t* tiles  = reinterpret_cast<int32_t*>(r.scratch + L.tiles);

    const int32_t* grp_arg   = nullptr;
    const int32_t* tiles_arg = nullptr;
    const int32_t* pob_arg   = nullptr;
    const int32_t* bop_arg   = nullptr;
    uint32_t       max_tiles = (P + ex::mma_tile_rows() - 1u) / ex::mma_tile_rows();
    const uint32_t cap       = rows_cap(r.rows);

    if (r.ids != nullptr) {
        if (r.mma) {
            ex::ds41_exl3_moe_bucket_kernel<<<1, 1024, 0, s>>>(r.ids, P, r.num_experts, ex::mma_tile_rows(),
                                                              uint32_t(L.max_tiles), pob, bop, tiles);
            DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());
            tiles_arg = tiles;
            pob_arg   = pob;
            bop_arg   = bop;
            max_tiles = uint32_t(L.max_tiles);
        } else {
            ex::ds41_exl3_moe_groups_kernel<<<1, 256, 0, s>>>(r.ids, P, r.num_experts, cap, groups);
            DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());
            grp_arg = groups;
        }
    }

    ex::PrerotArgs pa{};
    pa.in          = r.x;
    pa.suh_a       = w1.suh;
    pa.suh_b       = w3.suh;
    pa.out_a       = xa;
    pa.out_b       = xb;
    pa.ids         = r.ids;
    pa.pair_of_buf = pob_arg;
    pa.k           = K;
    pa.nbuf        = P;
    pa.top_k       = r.top_k;
    pa.num_experts = r.num_experts;
    pa.in_f32      = 0u;
    // Prefill FP8 operands: w1 / w3 consume K-wide rows (xa / xb), w2 consumes N-wide rows (a~) — decided
    // independently so the quantised layout and the GEMM kernel always agree, even when only one of K, N exceeds
    // the quantiser's 16384 bound.
    const bool fp8_w13 = r.mma && fp8_mma_ok(K);
    const bool fp8_w2  = r.mma && fp8_mma_ok(N);
    if (fp8_w13) {
        // Wave 2A: fused prerot(suh1 / suh3) + per-row E4M3 quantisation, x read once per pair, no F16 round trip.
        DS41_EXL3_CUDA_TRY(fn, ex::launch_moe_prerot_fp8(s, r.x, r.ids, pob_arg, P, r.top_k, r.num_experts, K, w1.suh,
                                                         w3.suh, xa, xb));
    } else {
        DS41_EXL3_CUDA_TRY(fn, launch_prerot(s, pa));
    }

    ex::SwigluArgs sa{};
    sa.gt          = gt;
    sa.ut          = ut;
    sa.svh1        = w1.svh;
    sa.svh3        = w3.svh;
    sa.suh2        = w2.suh;
    sa.at          = at;
    sa.ids         = r.ids;
    sa.pair_of_buf = pob_arg;
    sa.n           = N;
    sa.nbuf        = P;
    sa.top_k       = r.top_k;
    sa.num_experts = r.num_experts;
    sa.limit       = r.limit;
    const uint32_t swiglu_grid = grid_items(uint64_t(P) * (N / ex::kHad), ex::kRotWarps);

    uint32_t rotated = 0u;  // combine input: 0 raw F32, 1 post-rotated F32, 2 post-rotated BF16
    if (r.mma) {
        // ---- prefill: grouped tensor-core GEMMs (FP8 E4M3 m16n8k32 by default, FP16 m16n8k16 fallback) ----
        const uint32_t f13 = fp8_w13 ? 1u : 0u;
        const uint32_t f2  = fp8_w2 ? 1u : 0u;
        // Wave 2A BF16 scratch (STATOR_NO_DS41_EXL3_BF16_MOE_SCRATCH=1 -> F32 raw scratch): w1 / w3 epilogues apply
        // postrot(svh1 / svh3) and store BF16 into the first half of gt / ut; one kernel does SwiGLU + prerot(suh2)
        // (+ E4M3 quantisation) -> a~; w2's epilogue post-rotates into BF16 z~ (routed) or straight into y (shared).
        const bool bf16s = !env_on("STATOR_NO_DS41_EXL3_BF16_MOE_SCRATCH");
        if (bf16s) {
            DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w1.k2, f13, w1.trellis, w1.stride_words, K, N, xa, P,
                                                       tiles_arg, max_tiles, w1.svh, gt, 0u, 0u));
            DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w3.k2, f13, w3.trellis, w3.stride_words, K, N, xb, P,
                                                       tiles_arg, max_tiles, w3.svh, ut, 0u, 0u));
            ex::SwigluBf16Args sb{};
            sb.gt          = reinterpret_cast<const uint16_t*>(gt);
            sb.ut          = reinterpret_cast<const uint16_t*>(ut);
            sb.suh2        = w2.suh;
            sb.at          = reinterpret_cast<uint8_t*>(at);
            sb.ids         = r.ids;
            sb.pair_of_buf = pob_arg;
            sb.n           = N;
            sb.nbuf        = P;
            sb.top_k       = r.top_k;
            sb.num_experts = r.num_experts;
            sb.limit       = r.limit;
            const uint32_t grid = P < 65535u ? P : 65535u;
            if (fp8_w2) {
                ex::ds41_exl3_moe_swiglu_bf16_kernel<true><<<grid, ex::kRotThreads, 0, s>>>(sb);
            } else {
                ex::ds41_exl3_moe_swiglu_bf16_kernel<false><<<grid, ex::kRotThreads, 0, s>>>(sb);
            }
            DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());
            if (r.ids == nullptr) {
                // Shared expert (one expert, weight 1.0, buffer == row): w2 epilogue writes / accumulates y directly
                // in F32 (y = (accum ? y : 0) + z, the same single __fadd_rn as the combine kernel); no z~ round trip.
                DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w2.k2, f2, w2.trellis, w2.stride_words, N, K, at, P,
                                                           nullptr, max_tiles, w2.svh, r.y, 1u, r.accum ? 1u : 0u));
                return Status::Ok();
            }
            DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w2.k2, f2, w2.trellis, w2.stride_words, N, K, at, P,
                                                       tiles_arg, max_tiles, w2.svh, zt, 0u, 0u));
            rotated = 2u;
        } else {
            DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w1.k2, f13, w1.trellis, w1.stride_words, K, N, xa, P,
                                                       tiles_arg, max_tiles, nullptr, gt, 1u, 0u));
            DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w3.k2, f13, w3.trellis, w3.stride_words, K, N, xb, P,
                                                       tiles_arg, max_tiles, nullptr, ut, 1u, 0u));
            ex::ds41_exl3_swiglu_rot_kernel<<<swiglu_grid, ex::kRotThreads, 0, s>>>(sa);
            DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());
            if (fp8_w2) {
                DS41_EXL3_CUDA_TRY(fn, ex::launch_fp8_rows(s, at, P, N, nullptr, nullptr));
            }
            DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w2.k2, f2, w2.trellis, w2.stride_words, N, K, at, P,
                                                       tiles_arg, max_tiles, w2.svh, zt, 1u, 0u));
            rotated = 1u;
        }
    } else {
        // ---- decode / verify: rows-exact tile-block GEMVs (bitwise identical fused / unfused) ----
        const bool routed = r.ids != nullptr;
        GemvJob    j;
        j.groups     = grp_arg;
        j.dense_rows = r.rows;
        j.mr         = cap;
        j.max_groups = routed ? uint64_t(P) : (uint64_t(r.rows) + cap - 1u) / cap;
        j.est_groups = routed ? (P < r.num_experts ? uint64_t(P) : uint64_t(r.num_experts)) : j.max_groups;
        j.opt             = opt_gemv_enabled(w1.trellis, w3.trellis, w2.trellis);
        const bool fused  = fused_gemv_enabled();
        const bool fus_gu = fused && w1.k2 == w3.k2 && uint64_t(N / ex::kHad) * j.est_groups >= ex::kFusedMinCtas;
        const bool fus_w2 = fused && uint64_t(K / ex::kHad) * j.est_groups >= ex::kFusedMinCtas;
        if (fus_gu) {
            ex::GateUpArgs ga{};
            ga.w1                  = w1.trellis;
            ga.w3                  = w3.trellis;
            ga.expert_stride_words = w1.stride_words;
            ga.xa                  = xa;
            ga.xb                  = xb;
            ga.svh1                = w1.svh;
            ga.svh3                = w3.svh;
            ga.suh2                = w2.suh;
            ga.at                  = at;
            ga.groups              = grp_arg;
            ga.k                   = K;
            ga.n                   = N;
            ga.dense_rows          = r.rows;
            ga.limit               = r.limit;
            DS41_EXL3_CUDA_TRY(fn, launch_gate_up(s, w1.k2, cap, ga, j.max_groups, j.opt));
        } else {
            j.w   = &w1;
            j.act = xa;
            DS41_EXL3_CUDA_TRY(fn, exact_gemv_raw(s, j, gt));
            j.w   = &w3;
            j.act = xb;
            DS41_EXL3_CUDA_TRY(fn, exact_gemv_raw(s, j, ut));
            ex::ds41_exl3_swiglu_rot_kernel<<<swiglu_grid, ex::kRotThreads, 0, s>>>(sa);
            DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());
        }
        j.w   = &w2;
        j.act = at;
        if (fus_w2) {
            DS41_EXL3_CUDA_TRY(fn, exact_gemv_fused(s, j, zt, true, false));
            rotated = 1u;
        } else {
            DS41_EXL3_CUDA_TRY(fn, exact_gemv_raw(s, j, zt));
        }
    }

    ex::CombineArgs ca{};
    ca.zt          = zt;
    ca.svh2        = w2.svh;
    ca.ids         = r.ids;
    ca.wts         = r.wts;
    ca.buf_of_pair = bop_arg;
    ca.y           = r.y;
    ca.k           = K;
    ca.rows        = r.rows;
    ca.top_k       = r.top_k;
    ca.num_experts = r.num_experts;
    ca.accum       = r.accum ? 1u : 0u;
    ca.rotated     = rotated;
    ex::ds41_exl3_moe_combine_kernel<<<grid_items(uint64_t(r.rows) * (K / ex::kHad), ex::kRotWarps),
                                       ex::kRotThreads, 0, s>>>(ca);
    DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());
    return Status::Ok();
}

// Scalar MoE arguments: validated BEFORE the rows == 0 early return (review-exl3), so a bad limit / size never
// passes silently on an empty batch.
Status check_moe_scalars(const char* fn, uint32_t rows, uint32_t top_k, float swiglu_limit) {
    if (!(swiglu_limit > 0.0f) || !std::isfinite(swiglu_limit)) {
        return bad_arg(fn, "swiglu_limit must be finite and > 0");
    }
    if (uint64_t(rows) * top_k > 0x3FFFFFFFull) {
        return bad_arg(fn, "rows * top_k too large");
    }
    return Status::Ok();
}

Status check_moe_common(const char* fn, const BufferView& x_bf16, const BufferView& y_f32, const BufferView& scratch,
                        uint32_t rows, uint32_t K, uint32_t N, uint32_t top_k, float swiglu_limit) {
    DS41_EXL3_TRY(check_moe_scalars(fn, rows, top_k, swiglu_limit));
    DS41_EXL3_TRY(need_buf(fn, "x_bf16", x_bf16, uint64_t(rows) * K * 2u, 16u));
    DS41_EXL3_TRY(need_buf(fn, "y_f32", y_f32, uint64_t(rows) * K * 4u, 16u));
    DS41_EXL3_TRY(need_buf(fn, "scratch", scratch, moe_layout(rows, K, N, top_k).total, 16u));
    return Status::Ok();
}

} // namespace

// =================================================================================================================
// Public API (dsv41_kernels.hpp §1)
// =================================================================================================================
Status exl3_prerotate(CudaStream& stream, const BufferView& in, const BufferView& suh_f16, const BufferView& out_f16,
                      uint32_t rows, uint32_t k, bool in_is_f32) {
    constexpr const char* fn = "exl3_prerotate";
    if (k == 0u || (k % ex::kHad) != 0u) {
        return bad_arg(fn, "k must be a positive multiple of 128");
    }
    if (rows == 0u) {
        return Status::Ok();
    }
    DS41_EXL3_TRY(need_buf(fn, "in", in, uint64_t(rows) * k * (in_is_f32 ? 4u : 2u), 16u));
    DS41_EXL3_TRY(need_buf(fn, "suh_f16", suh_f16, uint64_t(k) * 2u, 8u));
    DS41_EXL3_TRY(need_buf(fn, "out_f16", out_f16, uint64_t(rows) * k * 2u, 16u));
    ex::PrerotArgs a{};
    a.in          = in.dev_ptr<const void>();
    a.suh_a       = suh_f16.dev_ptr<const __half>();
    a.suh_b       = nullptr;
    a.out_a       = out_f16.dev_ptr<__half>();
    a.out_b       = nullptr;
    a.ids         = nullptr;
    a.pair_of_buf = nullptr;
    a.k           = k;
    a.nbuf        = rows;
    a.top_k       = 1u;
    a.num_experts = 1u;
    a.in_f32      = in_is_f32 ? 1u : 0u;
    DS41_EXL3_CUDA_TRY(fn, launch_prerot(cu_stream(stream), a));
    return Status::Ok();
}

Status exl3_postrotate(CudaStream& stream, const BufferView& in_f32, const BufferView& svh_f16, const BufferView& out,
                       uint32_t rows, uint32_t n, bool out_is_f32, bool accum) {
    constexpr const char* fn = "exl3_postrotate";
    if (n == 0u || (n % ex::kHad) != 0u) {
        return bad_arg(fn, "n must be a positive multiple of 128");
    }
    if (rows == 0u) {
        return Status::Ok();
    }
    DS41_EXL3_TRY(need_buf(fn, "in_f32", in_f32, uint64_t(rows) * n * 4u, 16u));
    DS41_EXL3_TRY(need_buf(fn, "svh_f16", svh_f16, uint64_t(n) * 2u, 8u));
    DS41_EXL3_TRY(need_buf(fn, "out", out, uint64_t(rows) * n * (out_is_f32 ? 4u : 2u), 16u));
    ex::PostrotArgs a{};
    a.in      = in_f32.dev_ptr<const float>();
    a.svh     = svh_f16.dev_ptr<const __half>();
    a.out     = out.dev_ptr<void>();
    a.n       = n;
    a.rows    = rows;
    a.out_f32 = out_is_f32 ? 1u : 0u;
    a.accum   = accum ? 1u : 0u;
    DS41_EXL3_CUDA_TRY(fn, launch_postrot(cu_stream(stream), a));
    return Status::Ok();
}

Status exl3_linear(CudaStream& stream, const BufferView& x_bf16, const Exl3MatrixView& w, const BufferView& y_out,
                   const BufferView& scratch_f16, const BufferView& scratch_f32, uint32_t rows, bool out_is_f32,
                   bool accum, bool strict_exact) {
    constexpr const char* fn = "exl3_linear";
    DS41_EXL3_TRY(check_exl3(fn, "w", w.trellis, w.suh, w.svh, w.k, w.n, w.k2, w.mul1, 1u, ex::kHad, true));
    if (rows == 0u) {
        return Status::Ok();
    }
    DS41_EXL3_TRY(need_buf(fn, "x_bf16", x_bf16, uint64_t(rows) * w.k * 2u, 16u));
    DS41_EXL3_TRY(need_buf(fn, "y_out", y_out, uint64_t(rows) * w.n * (out_is_f32 ? 4u : 2u), 16u));
    DS41_EXL3_TRY(need_buf(fn, "scratch_f16", scratch_f16, uint64_t(rows) * w.k * 2u, 16u));

    const cudaStream_t s     = cu_stream(stream);
    __half*            xt    = scratch_f16.dev_ptr<__half>();
    const MoeMat       m     = single_mat(w);
    const bool         exact = rows <= kMaxTokensPerStep || strict_exact;
    // Exact path: fused 128-column postrot epilogue when N / 128 >= 24 blocks (a function of N only); otherwise raw
    // columns in scratch_f32 + postrot. MMA path: postrot always fused into the GEMM epilogue.
    const bool fused = exact && fused_gemv_enabled() && (w.n / ex::kHad) >= ex::kFusedMinCtas;
    if (exact && !fused) {
        DS41_EXL3_TRY(need_buf(fn, "scratch_f32", scratch_f32, uint64_t(rows) * w.n * 4u, 16u));
    }

    if (!exact) {
        const bool fp8 = fp8_mma_ok(w.k);
        if (fp8) {
            // Fused prerot + per-row E4M3 quantisation straight from x (row r: [scale | .. | q] in scratch_f16).
            DS41_EXL3_CUDA_TRY(fn, ex::launch_fp8_rows(s, xt, rows, w.k, x_bf16.dev_ptr<const uint16_t>(),
                                                      w.suh.dev_ptr<const __half>()));
        } else {
            ex::PrerotArgs pa{};
            pa.in          = x_bf16.dev_ptr<const void>();
            pa.suh_a       = w.suh.dev_ptr<const __half>();
            pa.suh_b       = nullptr;
            pa.out_a       = xt;
            pa.out_b       = nullptr;
            pa.ids         = nullptr;
            pa.pair_of_buf = nullptr;
            pa.k           = w.k;
            pa.nbuf        = rows;
            pa.top_k       = 1u;
            pa.num_experts = 1u;
            pa.in_f32      = 0u;
            DS41_EXL3_CUDA_TRY(fn, launch_prerot(s, pa));
        }
        DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm(s, w.k2, fp8 ? 1u : 0u, m.trellis, m.stride_words, w.k, w.n, xt,
                                                   rows, nullptr,
                                                   (rows + ex::mma_tile_rows() - 1u) / ex::mma_tile_rows(),
                                                   m.svh, y_out.dev_ptr<void>(), out_is_f32 ? 1u : 0u,
                                                   accum ? 1u : 0u));
        return Status::Ok();
    }

    ex::PrerotArgs pa{};
    pa.in          = x_bf16.dev_ptr<const void>();
    pa.suh_a       = w.suh.dev_ptr<const __half>();
    pa.suh_b       = nullptr;
    pa.out_a       = xt;
    pa.out_b       = nullptr;
    pa.ids         = nullptr;
    pa.pair_of_buf = nullptr;
    pa.k           = w.k;
    pa.nbuf        = rows;
    pa.top_k       = 1u;
    pa.num_experts = 1u;
    pa.in_f32      = 0u;
    DS41_EXL3_CUDA_TRY(fn, launch_prerot(s, pa));

    GemvJob j;
    j.w          = &m;
    j.act        = xt;
    j.groups     = nullptr;
    j.dense_rows = rows;
    j.mr         = rows_cap(rows);
    j.max_groups = (uint64_t(rows) + j.mr - 1u) / j.mr;
    j.est_groups = 1u;  // tile width from N only
    if (fused) {
        DS41_EXL3_CUDA_TRY(fn, exact_gemv_fused(s, j, y_out.dev_ptr<void>(), out_is_f32, accum));
        return Status::Ok();
    }
    float* yt = scratch_f32.dev_ptr<float>();
    DS41_EXL3_CUDA_TRY(fn, exact_gemv_raw(s, j, yt));

    ex::PostrotArgs qa{};
    qa.in      = yt;
    qa.svh     = w.svh.dev_ptr<const __half>();
    qa.out     = y_out.dev_ptr<void>();
    qa.n       = w.n;
    qa.rows    = rows;
    qa.out_f32 = out_is_f32 ? 1u : 0u;
    qa.accum   = accum ? 1u : 0u;
    DS41_EXL3_CUDA_TRY(fn, launch_postrot(s, qa));
    return Status::Ok();
}

Status exl3_unpack_wq_exact(CudaStream& stream, const Exl3MatrixView& w, const BufferView& wq_f16_out) {
    constexpr const char* fn = "exl3_unpack_wq_exact";
    DS41_EXL3_TRY(check_exl3(fn, "w", w.trellis, w.suh, w.svh, w.k, w.n, w.k2, w.mul1, 1u, 16u, false));
    DS41_EXL3_TRY(need_buf(fn, "wq_f16_out", wq_f16_out, uint64_t(w.k) * w.n * 2u, 2u));
    DS41_EXL3_CUDA_TRY(fn, launch_unpack(cu_stream(stream), w.k2, w.trellis.dev_ptr<const uint32_t>(),
                                         wq_f16_out.dev_ptr<uint16_t>(), w.k, w.n));
    return Status::Ok();
}

uint64_t exl3_moe_scratch_bytes(uint32_t rows, uint32_t k, uint32_t n_local, uint32_t top_k) noexcept {
    return moe_layout(rows, k, n_local, top_k).total;
}

Status exl3_moe_routed(CudaStream& stream, const BufferView& x_bf16, const BufferView& expert_ids_i32,
                       const BufferView& expert_wts_f32, const Exl3ExpertBankView& w1, const Exl3ExpertBankView& w3,
                       const Exl3ExpertBankView& w2, const BufferView& y_f32, const BufferView& scratch,
                       uint32_t rows, uint32_t top_k, float swiglu_limit, bool accum_y, bool strict_exact) {
    constexpr const char* fn = "exl3_moe_routed";
    const uint32_t        E  = w1.num_experts;
    const uint32_t        K  = w1.k;
    const uint32_t        N  = w1.n;
    if (top_k == 0u) {
        return bad_arg(fn, "top_k must be > 0");
    }
    if (E == 0u || E > ex::kMaxExperts || w3.num_experts != E || w2.num_experts != E) {
        return bad_arg(fn, "w1/w3/w2 must share num_experts in [1, 4096]");
    }
    if (w3.k != K || w3.n != N || w2.k != N || w2.n != K) {
        return bad_arg(fn, "shape mismatch: need w1/w3 [K, N] and w2 [N, K]");
    }
    DS41_EXL3_TRY(check_exl3(fn, "w1", w1.trellis, w1.suh, w1.svh, w1.k, w1.n, w1.k2, w1.mul1, E, ex::kHad, true));
    DS41_EXL3_TRY(check_exl3(fn, "w3", w3.trellis, w3.suh, w3.svh, w3.k, w3.n, w3.k2, w3.mul1, E, ex::kHad, true));
    DS41_EXL3_TRY(check_exl3(fn, "w2", w2.trellis, w2.suh, w2.svh, w2.k, w2.n, w2.k2, w2.mul1, E, ex::kHad, true));
    DS41_EXL3_TRY(check_moe_scalars(fn, rows, top_k, swiglu_limit));
    if (rows == 0u) {
        return Status::Ok();
    }
    DS41_EXL3_TRY(check_moe_common(fn, x_bf16, y_f32, scratch, rows, K, N, top_k, swiglu_limit));
    DS41_EXL3_TRY(need_buf(fn, "expert_ids_i32", expert_ids_i32, uint64_t(rows) * top_k * 4u, 4u));
    DS41_EXL3_TRY(need_buf(fn, "expert_wts_f32", expert_wts_f32, uint64_t(rows) * top_k * 4u, 4u));

    MoeRun r;
    r.x           = x_bf16.dev_ptr<const uint16_t>();
    r.ids         = expert_ids_i32.dev_ptr<const int32_t>();
    r.wts         = expert_wts_f32.dev_ptr<const float>();
    r.y           = y_f32.dev_ptr<float>();
    r.scratch     = scratch.dev_ptr<uint8_t>();
    r.rows        = rows;
    r.top_k       = top_k;
    r.num_experts = E;
    r.limit       = swiglu_limit;
    r.accum       = accum_y;
    r.mma         = rows > kMaxTokensPerStep && !strict_exact;
    return run_moe(fn, cu_stream(stream), r, bank_mat(w1), bank_mat(w3), bank_mat(w2));
}

Status exl3_moe_shared(CudaStream& stream, const BufferView& x_bf16, const Exl3MatrixView& w1,
                       const Exl3MatrixView& w3, const Exl3MatrixView& w2, const BufferView& y_f32,
                       const BufferView& scratch, uint32_t rows, float swiglu_limit, bool accum_y,
                       bool strict_exact) {
    constexpr const char* fn = "exl3_moe_shared";
    const uint32_t        K  = w1.k;
    const uint32_t        N  = w1.n;
    if (w3.k != K || w3.n != N || w2.k != N || w2.n != K) {
        return bad_arg(fn, "shape mismatch: need w1/w3 [K, N] and w2 [N, K]");
    }
    DS41_EXL3_TRY(check_exl3(fn, "w1", w1.trellis, w1.suh, w1.svh, w1.k, w1.n, w1.k2, w1.mul1, 1u, ex::kHad, true));
    DS41_EXL3_TRY(check_exl3(fn, "w3", w3.trellis, w3.suh, w3.svh, w3.k, w3.n, w3.k2, w3.mul1, 1u, ex::kHad, true));
    DS41_EXL3_TRY(check_exl3(fn, "w2", w2.trellis, w2.suh, w2.svh, w2.k, w2.n, w2.k2, w2.mul1, 1u, ex::kHad, true));
    DS41_EXL3_TRY(check_moe_scalars(fn, rows, 1u, swiglu_limit));
    if (rows == 0u) {
        return Status::Ok();
    }
    DS41_EXL3_TRY(check_moe_common(fn, x_bf16, y_f32, scratch, rows, K, N, 1u, swiglu_limit));

    MoeRun r;
    r.x           = x_bf16.dev_ptr<const uint16_t>();
    r.ids         = nullptr;
    r.wts         = nullptr;
    r.y           = y_f32.dev_ptr<float>();
    r.scratch     = scratch.dev_ptr<uint8_t>();
    r.rows        = rows;
    r.top_k       = 1u;
    r.num_experts = 1u;
    r.limit       = swiglu_limit;
    r.accum       = accum_y;
    r.mma         = rows > kMaxTokensPerStep && !strict_exact;
    return run_moe(fn, cu_stream(stream), r, single_mat(w1), single_mat(w3), single_mat(w2));
}

// Wave 2C. Bitwise identical to G separate exl3_linear(x[:, g, :], ws[g]) -> y[:, g, :] (BF16 out, no accum) on
// every path: exact (rows <= 8 || strict_exact: grouped prerot + grouped tile-block GEMV with fused or unfused
// postrot, the same per-column reduction / helpers), and prefill (grouped FP8 / FP16 operand prep + one grouped
// 64 x 128 MMA launch with fused postrot straight into the row-major y).
// Buffers: scratch_f16 >= rows * G * K * 2 (group-major operands); scratch_f32 only on the unfused exact path
// (STATOR_NO_DS41_EXL3_FUSED_GEMV=1 or G * N / 128 < 24 with a large enough buffer), and then only
// min(rows, 8) * G * N * 4 bytes are required (larger buffers just mean fewer row slices).
Status exl3_grouped_linear(CudaStream& stream, const BufferView& x_bf16, const Exl3MatrixView* ws,
                           uint32_t num_groups, const BufferView& y_bf16, const BufferView& scratch_f16,
                           const BufferView& scratch_f32, uint32_t rows, bool strict_exact) {
    constexpr const char* fn = "exl3_grouped_linear";
    if (ws == nullptr) {
        return bad_arg(fn, "ws is null");
    }
    if (num_groups == 0u || num_groups > 8u) {
        return bad_arg(fn, "num_groups must be in [1, 8] (got " + std::to_string(num_groups) + ")");
    }
    const Exl3MatrixView& w0 = ws[0];
    DS41_EXL3_TRY(check_exl3(fn, "ws[0]", w0.trellis, w0.suh, w0.svh, w0.k, w0.n, w0.k2, w0.mul1, 1u, ex::kHad, true));
    for (uint32_t g = 1u; g < num_groups; ++g) {
        const Exl3MatrixView& w = ws[g];
        DS41_EXL3_TRY(check_exl3(fn, "ws[g]", w.trellis, w.suh, w.svh, w.k, w.n, w.k2, w.mul1, 1u, ex::kHad, true));
        if (w.k != w0.k || w.n != w0.n || w.k2 != w0.k2 || w.mul1 != w0.mul1) {
            return bad_arg(fn, "ws[" + std::to_string(g) + "] (k, n, k2, mul1) differs from ws[0]");
        }
    }
    if (num_groups == 1u) {
        return exl3_linear(stream, x_bf16, w0, y_bf16, scratch_f16, scratch_f32, rows, false, false, strict_exact);
    }
    if (rows == 0u) {
        return Status::Ok();
    }
    const uint32_t G = num_groups;
    const uint32_t K = w0.k;
    const uint32_t N = w0.n;
    DS41_EXL3_TRY(need_buf(fn, "x_bf16", x_bf16, uint64_t(rows) * G * K * 2u, 16u));
    DS41_EXL3_TRY(need_buf(fn, "y_bf16", y_bf16, uint64_t(rows) * G * N * 2u, 16u));
    DS41_EXL3_TRY(need_buf(fn, "scratch_f16", scratch_f16, uint64_t(rows) * G * K * 2u, 16u));

    ex::Exl3GroupPtrs ptrs{};
    for (uint32_t g = 0u; g < 8u; ++g) {
        const Exl3MatrixView& w = ws[g < G ? g : 0u];  // unused slots alias group 0 (never selected)
        ptrs.trellis[g]         = w.trellis.dev_ptr<const uint32_t>();
        ptrs.suh[g]             = w.suh.dev_ptr<const __half>();
        ptrs.svh[g]             = w.svh.dev_ptr<const __half>();
    }
    const cudaStream_t s  = cu_stream(stream);
    const uint16_t*    x  = x_bf16.dev_ptr<const uint16_t>();
    uint16_t*          y  = y_bf16.dev_ptr<uint16_t>();
    __half*            xt = scratch_f16.dev_ptr<__half>();

    if (rows > kMaxTokensPerStep && !strict_exact) {
        // Prefill: group g's operand rows at scratch_f16 + g * rows * 2K bytes (FP8 rows [scale | .. | e4m3] use the
        // same 2K-byte row stride as F16 rows, so G * rows * 2K == the scratch_f16 requirement exactly).
        const bool fp8 = fp8_mma_ok(K);
        if (fp8) {
            DS41_EXL3_CUDA_TRY(fn, ex::launch_grouped_prerot_fp8(s, x, ptrs, G, rows, K, xt));
        } else {
            DS41_EXL3_CUDA_TRY(fn, launch_grouped_prerot(s, x, ptrs, G, rows, K, xt));
        }
        DS41_EXL3_CUDA_TRY(fn, ex::launch_mma_gemm_grouped(s, w0.k2, fp8 ? 1u : 0u, ptrs, G, K, N, xt, rows, y));
        return Status::Ok();
    }

    // ---- exact (rows-exact, G0) ----
    const uint64_t per_row   = uint64_t(G) * N * 4u;  // raw F32 bytes per row (all groups)
    const bool     s32_ok    = scratch_f32.valid() && (scratch_f32.dev_addr % 16u) == 0u;
    const uint64_t avail     = s32_ok ? scratch_f32.size / per_row : 0u;
    const uint32_t min_slice = rows < 8u ? rows : 8u;
    const bool     fused     = fused_gemv_enabled() &&
                           (uint64_t(G) * (N / ex::kHad) >= ex::kFusedMinCtas || avail < min_slice);
    if (!fused) {
        DS41_EXL3_TRY(need_buf(fn, "scratch_f32", scratch_f32, uint64_t(min_slice) * per_row, 16u));
    }
    DS41_EXL3_CUDA_TRY(fn, launch_grouped_prerot(s, x, ptrs, G, rows, K, xt));
    ex::GroupedGemvArgs ga{};
    ga.ptrs       = ptrs;
    ga.xt         = xt;
    ga.k          = K;
    ga.n          = N;
    ga.num_groups = G;
    ga.rows_total = rows;
    if (fused) {
        ga.raw   = nullptr;
        ga.y     = y;
        ga.row0  = 0u;
        ga.nrows = rows;
        ga.ntpc  = ex::kTilesPerBlock;
        ga.fused = 1u;
        DS41_EXL3_CUDA_TRY(fn, launch_grouped_gemv(s, w0.k2, rows_cap(rows), ga));
        return Status::Ok();
    }
    const uint32_t slice = avail >= rows ? rows : uint32_t((avail / 8u) * 8u);  // >= 8 when rows > 8
    ga.raw   = scratch_f32.dev_ptr<float>();
    ga.y     = nullptr;
    ga.ntpc  = pick_ntpc(N / 16u, G);
    ga.fused = 0u;
    for (uint32_t r0 = 0u; r0 < rows; r0 += slice) {
        const uint32_t nr = (rows - r0) < slice ? (rows - r0) : slice;
        ga.row0           = r0;
        ga.nrows          = nr;
        DS41_EXL3_CUDA_TRY(fn, launch_grouped_gemv(s, w0.k2, rows_cap(nr), ga));
        DS41_EXL3_CUDA_TRY(fn, launch_grouped_postrot(s, ga.raw, ptrs, G, r0, nr, N, y));
    }
    return Status::Ok();
}

#undef DS41_EXL3_TRY
#undef DS41_EXL3_CUDA_TRY

} // namespace stator::deepseek_v41::kernels
