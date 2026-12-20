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
//   Block = 8 warps on one 16-column tile `nt`; warp w owns k-tiles [w kt/8, (w + 1) kt/8). Per lane and per row, two
//   FP32 accumulators (columns l/4 and l/4 + 8) advance with an fmaf chain in ascending k; then xor(1), xor(2) lane
//   reduction and a fixed warp 0..7 SMEM sum. A block serves a "group" of <= 8 rows that share the same matrix
//   (dense rows or all (row, slot) pairs routed to the same expert); every row has its own accumulators and the same
//   instruction sequence, so row t of an R-row call is BITWISE identical to a 1-row call (G0), independently of which
//   experts other rows select. Configuration depends only on (K, N, K2), never on R.
//
// ---- MoE (contract §4.2; header semantics) -----------------------------------------------------------------------
//   per (row r, slot s), e = ids[r, s]:  x1~ = prerot(x_r, suh1[e]), x3~ = prerot(x_r, suh3[e])
//     g = min(postrot(x1~ @ Wq1[e], svh1[e]), L), u = clamp(postrot(x3~ @ Wq3[e], svh3[e]), -L, L)
//     a = silu(g) * u = g / (1 + expf(-g)) * u;   a~ = prerot(a, suh2[e]);   z = postrot(a~ @ Wq2[e], svh2[e])
//   y[r] = (accum ? y[r] : 0) + wt[r,0] z_0 + wt[r,1] z_1 + ...   (fixed slot order, separate __fmul_rn / __fadd_rn)
//   Expert ids outside [0, E) contribute nothing. Exact path: per-expert groups of <= 8 pairs (each expert's weights
//   streamed once per group). MMA path: deterministic stable counting sort of pairs by expert into BM = 64-row tiles.
//   Shared expert: identical pipeline with E = 1, weight 1.0, scratch = exl3_moe_scratch_bytes(rows, K, N, 1).

#include "dsv41_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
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
inline constexpr uint32_t kGemvWarps   = 8u;
inline constexpr uint32_t kGemvThreads = kGemvWarps * 32u;
inline constexpr uint32_t kMR          = 8u;            // rows (pairs) per GEMV group
inline constexpr uint32_t kGroupInts   = 2u + kMR;      // [expert, count, buf0..buf7]
inline constexpr uint32_t kGroupHdr    = 4u;            // groups[0] = n_groups
inline constexpr uint32_t kMaxExperts  = 4096u;         // SMEM tables in the grouping / bucketing kernels
inline constexpr uint32_t kRotWarps    = 8u;
inline constexpr uint32_t kRotThreads  = kRotWarps * 32u;
inline constexpr uint32_t kMaxGridY    = 65535u;
inline constexpr uint32_t kMaxGridX    = 1u << 20;      // grid-stride kernels

// MMA prefill GEMM (ds41_exl3_mma.cu): c[m, :] = a[m, :] @ Wq[expert] (f16 x f16 -> f32), m in tiles.
//   tiles == nullptr: dense mode, expert 0, rows [0, m_rows) in BM-row tiles.
//   tiles != nullptr: tiles[0] = count, then (expert, start, count <= BM) records (max_tiles = grid bound).
cudaError_t launch_mma_gemm(cudaStream_t s, uint32_t k2, const uint32_t* trellis, uint64_t expert_stride_words,
                            uint32_t k, uint32_t n, const __half* a, float* c, uint32_t m_rows, const int32_t* tiles,
                            uint32_t max_tiles);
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
    float*          out;                  // F32 [*, n]
    const int32_t*  groups;               // optional group table (nullptr: dense rows)
    uint32_t        k;
    uint32_t        n;
    uint32_t        dense_rows;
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
        postrot_vals(v, a.svh + col, lane);
        if (a.out_f32 != 0u) {
            float* o = static_cast<float*>(a.out) + idx;
            if (a.accum != 0u) {
                float old[4];
                load4_f32(o, old);
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    v[e] = __fadd_rn(old[e], v[e]);
                }
            }
            *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            uint16_t* o = static_cast<uint16_t*>(a.out) + idx;
            if (a.accum != 0u) {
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
}

// Rows-exact grouped GEMV: out[buf, nt*16 .. +16] = act[buf, :] @ Wq[expert][:, nt*16 .. +16] for every buffer of a
// group. grid = (nt_total, min(max_groups, 65535)), block = 256.
template <uint32_t K2>
__launch_bounds__(256)
__global__ void ds41_exl3_gemv_exact_kernel(GemvArgs a) {
    constexpr uint32_t kTileWords = TileGeom<K2>::kWords;
    __shared__ float   red[kGemvWarps][kMR][16];

    const uint32_t  lane     = threadIdx.x & 31u;
    const uint32_t  warp     = threadIdx.x >> 5;
    const uint32_t  q        = lane & 3u;
    const uint32_t  cg       = lane >> 2;
    const uint32_t  kt_total = a.k >> 4;
    const uint32_t  nt_total = a.n >> 4;
    const uint32_t  nt       = blockIdx.x;
    const uint32_t  kt_begin = uint32_t((uint64_t(kt_total) * warp) / kGemvWarps);
    const uint32_t  kt_end   = uint32_t((uint64_t(kt_total) * (warp + 1u)) / kGemvWarps);
    const uint64_t  kt_step  = uint64_t(nt_total) * kTileWords;
    const LaneCoord lc       = exl3_lane_coord<K2>(lane);
    const uint32_t  n_groups =
        a.groups != nullptr ? uint32_t(a.groups[0]) : (a.dense_rows + kMR - 1u) / kMR;

    for (uint32_t g = blockIdx.y; g < n_groups; g += gridDim.y) {
        uint32_t expert = 0u;
        uint32_t cnt    = 0u;
        uint32_t buf[kMR];
        if (a.groups != nullptr) {
            const int32_t* rec = a.groups + kGroupHdr + uint64_t(g) * kGroupInts;
            expert             = uint32_t(rec[0]);
            cnt                = uint32_t(rec[1]);
#pragma unroll
            for (uint32_t i = 0u; i < kMR; ++i) {
                buf[i] = uint32_t(rec[2u + i]);
            }
        } else {
            const uint32_t r0 = g * kMR;
            cnt               = (a.dense_rows - r0) < kMR ? (a.dense_rows - r0) : kMR;
#pragma unroll
            for (uint32_t i = 0u; i < kMR; ++i) {
                buf[i] = r0 + (i < cnt ? i : 0u);
            }
        }

        float acc0[kMR];
        float acc1[kMR];
#pragma unroll
        for (uint32_t i = 0u; i < kMR; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }

        const uint32_t* tb = a.trellis + uint64_t(expert) * a.expert_stride_words + uint64_t(nt) * kTileWords;
        if (kt_begin < kt_end) {
            uint32_t w0;
            uint32_t w1;
            uint32_t w2;
            exl3_load_lane<K2>(tb + uint64_t(kt_begin) * kt_step, lc, w0, w1, w2);
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t n0 = 0u;
                uint32_t n1 = 0u;
                uint32_t n2 = 0u;
                if (kt + 1u < kt_end) {
                    exl3_load_lane<K2>(tb + uint64_t(kt + 1u) * kt_step, lc, n0, n1, n2);
                }
                uint32_t h[4];
                exl3_decode8<K2>(w0, w1, w2, lc.off, h);
                const float2   f01 = __half22float2(u32_as_h2(h[0]));  // (k 2q, 2q+1) x col cg
                const float2   f23 = __half22float2(u32_as_h2(h[1]));  // (k 2q+8, 2q+9) x col cg
                const float2   f45 = __half22float2(u32_as_h2(h[2]));  // (k 2q, 2q+1) x col cg+8
                const float2   f67 = __half22float2(u32_as_h2(h[3]));  // (k 2q+8, 2q+9) x col cg+8
                const uint64_t kb  = uint64_t(kt) * 16u + 2u * q;
#pragma unroll
                for (uint32_t i = 0u; i < kMR; ++i) {
                    if (i < cnt) {
                        const __half* xr = a.act + uint64_t(buf[i]) * a.k + kb;
                        const float2  xa = __half22float2(*reinterpret_cast<const __half2*>(xr));
                        const float2  xc = __half22float2(*reinterpret_cast<const __half2*>(xr + 8));
                        acc0[i]          = fmaf(xa.x, f01.x, acc0[i]);
                        acc0[i]          = fmaf(xa.y, f01.y, acc0[i]);
                        acc0[i]          = fmaf(xc.x, f23.x, acc0[i]);
                        acc0[i]          = fmaf(xc.y, f23.y, acc0[i]);
                        acc1[i]          = fmaf(xa.x, f45.x, acc1[i]);
                        acc1[i]          = fmaf(xa.y, f45.y, acc1[i]);
                        acc1[i]          = fmaf(xc.x, f67.x, acc1[i]);
                        acc1[i]          = fmaf(xc.y, f67.y, acc1[i]);
                    }
                }
                w0 = n0;
                w1 = n1;
                w2 = n2;
            }
        }

#pragma unroll
        for (uint32_t i = 0u; i < kMR; ++i) {
            acc0[i] = __fadd_rn(acc0[i], __shfl_xor_sync(kFullMask, acc0[i], 1));
            acc0[i] = __fadd_rn(acc0[i], __shfl_xor_sync(kFullMask, acc0[i], 2));
            acc1[i] = __fadd_rn(acc1[i], __shfl_xor_sync(kFullMask, acc1[i], 1));
            acc1[i] = __fadd_rn(acc1[i], __shfl_xor_sync(kFullMask, acc1[i], 2));
        }
        if (q == 0u) {
#pragma unroll
            for (uint32_t i = 0u; i < kMR; ++i) {
                red[warp][i][cg]      = acc0[i];
                red[warp][i][cg + 8u] = acc1[i];
            }
        }
        __syncthreads();
        if (threadIdx.x < kMR * 16u) {
            const uint32_t i = threadIdx.x >> 4;
            const uint32_t c = threadIdx.x & 15u;
            if (i < cnt) {
                uint32_t bi = buf[0];
#pragma unroll
                for (uint32_t j = 1u; j < kMR; ++j) {
                    bi = (j == i) ? buf[j] : bi;
                }
                float s = red[0][i][c];
#pragma unroll
                for (uint32_t w = 1u; w < kGemvWarps; ++w) {
                    s = __fadd_rn(s, red[w][i][c]);
                }
                a.out[uint64_t(bi) * a.n + uint64_t(nt) * 16u + c] = s;
            }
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
// expert (<= kMR pairs per group). Deterministic; groups[0] = n_groups. One block of 256 threads.
__launch_bounds__(256)
__global__ void ds41_exl3_moe_groups_kernel(const int32_t* ids, uint32_t pairs, uint32_t num_experts,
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
            if (g < 0 || open_c[e] >= int32_t(kMR)) {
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
        postrot_vals(g, a.svh1 + eidx, lane);
        postrot_vals(u, a.svh3 + eidx, lane);
        float act[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            act[i] = swiglu_asym(g[i], u[i], a.limit);
        }
        prerot_store(act, a.suh2 + eidx, a.at + bidx, lane);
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
            float z[4];
            load4_f32(a.zt + uint64_t(qb) * a.k + col, z);
            postrot_vals(z, a.svh2 + uint64_t(e) * a.k + col, lane);
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                acc[i] = __fadd_rn(acc[i], __fmul_rn(wt, z[i]));
            }
        }
        *reinterpret_cast<float4*>(yp) = make_float4(acc[0], acc[1], acc[2], acc[3]);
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

cudaError_t launch_gemv(cudaStream_t s, uint32_t k2, const ex::GemvArgs& a, uint32_t max_groups) {
    const uint32_t gy = max_groups == 0u ? 1u : (max_groups < ex::kMaxGridY ? max_groups : ex::kMaxGridY);
    const dim3     grid(a.n / 16u, gy);
    switch (k2) {
    case 5u:
        ex::ds41_exl3_gemv_exact_kernel<5u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 6u:
        ex::ds41_exl3_gemv_exact_kernel<6u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 10u:
        ex::ds41_exl3_gemv_exact_kernel<10u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    case 12u:
        ex::ds41_exl3_gemv_exact_kernel<12u><<<grid, ex::kGemvThreads, 0, s>>>(a);
        break;
    default:
        return cudaErrorInvalidValue;
    }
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

cudaError_t run_gemm(cudaStream_t s, bool mma, const MoeMat& w, const __half* act, float* out, const int32_t* groups,
                     const int32_t* tiles, uint32_t nbuf, uint32_t max_tiles) {
    if (mma) {
        return ex::launch_mma_gemm(s, w.k2, w.trellis, w.stride_words, w.k, w.n, act, out, nbuf, tiles, max_tiles);
    }
    ex::GemvArgs g{};
    g.trellis             = w.trellis;
    g.expert_stride_words = w.stride_words;
    g.act                 = act;
    g.out                 = out;
    g.groups              = groups;
    g.k                   = w.k;
    g.n                   = w.n;
    g.dense_rows          = nbuf;
    const uint32_t max_groups = groups != nullptr ? nbuf : (nbuf + ex::kMR - 1u) / ex::kMR;
    return launch_gemv(s, w.k2, g, max_groups);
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
            ex::ds41_exl3_moe_groups_kernel<<<1, 256, 0, s>>>(r.ids, P, r.num_experts, groups);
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
    DS41_EXL3_CUDA_TRY(fn, launch_prerot(s, pa));

    DS41_EXL3_CUDA_TRY(fn, run_gemm(s, r.mma, w1, xa, gt, grp_arg, tiles_arg, P, max_tiles));
    DS41_EXL3_CUDA_TRY(fn, run_gemm(s, r.mma, w3, xb, ut, grp_arg, tiles_arg, P, max_tiles));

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
    ex::ds41_exl3_swiglu_rot_kernel<<<grid_items(uint64_t(P) * (N / ex::kHad), ex::kRotWarps), ex::kRotThreads, 0,
                                      s>>>(sa);
    DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());

    DS41_EXL3_CUDA_TRY(fn, run_gemm(s, r.mma, w2, at, zt, grp_arg, tiles_arg, P, max_tiles));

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
    ex::ds41_exl3_moe_combine_kernel<<<grid_items(uint64_t(r.rows) * (K / ex::kHad), ex::kRotWarps),
                                       ex::kRotThreads, 0, s>>>(ca);
    DS41_EXL3_CUDA_TRY(fn, cudaGetLastError());
    return Status::Ok();
}

Status check_moe_common(const char* fn, const BufferView& x_bf16, const BufferView& y_f32, const BufferView& scratch,
                        uint32_t rows, uint32_t K, uint32_t N, uint32_t top_k, float swiglu_limit) {
    if (!(swiglu_limit > 0.0f)) {
        return bad_arg(fn, "swiglu_limit must be > 0");
    }
    if (uint64_t(rows) * top_k > 0x3FFFFFFFull) {
        return bad_arg(fn, "rows * top_k too large");
    }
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
    DS41_EXL3_TRY(need_buf(fn, "scratch_f32", scratch_f32, uint64_t(rows) * w.n * 4u, 16u));

    const cudaStream_t s  = cu_stream(stream);
    __half*            xt = scratch_f16.dev_ptr<__half>();
    float*             yt = scratch_f32.dev_ptr<float>();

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

    const MoeMat m    = single_mat(w);
    const bool   fast = rows > kMaxTokensPerStep && !strict_exact;
    DS41_EXL3_CUDA_TRY(fn, run_gemm(s, fast, m, xt, yt, nullptr, nullptr, rows,
                                    (rows + ex::mma_tile_rows() - 1u) / ex::mma_tile_rows()));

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

#undef DS41_EXL3_TRY
#undef DS41_EXL3_CUDA_TRY

} // namespace stator::deepseek_v41::kernels
