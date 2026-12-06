// src/models/qwen4/kernels/qw4_nvfp4_mma.cu — Qwen4 v0.4.x SM121 (`sm_121a`) NVFP4_G16 routed-expert GEMMs for
// prefill / batched passes (rows >= 8): expert grouping (count / scan / scatter) + W4A16 expert-grouped GEMMs on
// warp-level `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (FP32 accumulate).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: --use_fast_math). Every multiply that defines a contract value uses
// non-ftz inline PTX (`mul.rn.f32`, `mul.rn.f16x2`, `cvt.rn.*`), so the compile flags cannot change the weight
// dequantisation or the s_tensor scaling. No sm_100a-only tensor-memory instructions (sm_121a has none): only
// `mma.sync` (warp-level) + shared memory.
//
// W4A16 (activations are never quantised): each B tile element is dequantised in registers as
//     bf16(e4m3(sb[e, n, k / 16]) * e2m1(q[e, n, k]))
// which is LOSSLESS — the product has <= 6 significant bits (15 * 3 = 45) and magnitude in [2^-10, 2688], so it is a
// normal FP16 / FP32 whose low 16 FP32 bits are zero (truncating to BF16 is exact; never subnormal, so ftz is
// irrelevant). On SM120+ (`__CUDA_ARCH__ >= 1200`), we scrub `-0` E2M1 nibbles (`0x8` -> `0x0`) in integer SWAR and
// use hardware PTX `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `mul.rn.f16x2` + `cvt.rn.bf16x2.f32`.
//
// Tile geometry: BN = 64, BK = 64 (LDS = 72 uint16 = 144 B/row, 16B-aligned, bank-conflict free), adaptive
// BM = 16 (rows <= 64, 128 threads, 1x4 warps), BM = 32 (64 < rows <= 1024, 128 threads, 1x4 warps), and
// BM = 64 (rows > 1024, 256 threads, 2x4 warps), launched once per projection with zero double-launch overhead.
// B loader uses coalesced 16B `uint4` packed-weight loads (32 nibbles) + `uint16_t` block-scale pair loads (2 E4M3).

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace stator::qwen4::detail {

// ===============================================================================================================
// Non-ftz IEEE RN primitives (inline PTX is immune to --use_fast_math / --ftz=true).
// ===============================================================================================================
__device__ __forceinline__ float qw4nm_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// E2M1 code -> exact FP32 (== qw4n_e2m1_to_f32 in qw4_nvfp4_exact.cu; pure bit construction, flag independent).
__device__ __forceinline__ float qw4nm_e2m1_to_f32(uint32_t c) {
    const uint32_t m    = c & 7u;
    const uint32_t mag  = (m < 2u) ? (m == 1u ? 0x3F000000u : 0u) : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    const uint32_t sign = (m != 0u) ? ((c & 8u) << 28) : 0u;
    return __uint_as_float(mag | sign);
}

// One nibble times the decoded block scale -> BF16 bits (exact: <= 6 significant bits, never subnormal).
__device__ __forceinline__ uint32_t qw4nm_nib_bf16(uint32_t nib, float s) {
    return __float_as_uint(qw4nm_mul_rn(qw4nm_e2m1_to_f32(nib & 0xFu), s)) >> 16;
}

// Portable scalar dequant: 8 packed E2M1 x one E4M3 scale -> 8 BF16 in a uint4.
__device__ __forceinline__ uint4 qw4nm_dequant8(uint32_t packed, uint32_t sbyte) {
    const float s = qw4_e4m3_to_f32(sbyte & 0xFFu);
    uint4       o;
    o.x = qw4nm_nib_bf16(packed, s) | (qw4nm_nib_bf16(packed >> 4, s) << 16);
    o.y = qw4nm_nib_bf16(packed >> 8, s) | (qw4nm_nib_bf16(packed >> 12, s) << 16);
    o.z = qw4nm_nib_bf16(packed >> 16, s) | (qw4nm_nib_bf16(packed >> 20, s) << 16);
    o.w = qw4nm_nib_bf16(packed >> 24, s) | (qw4nm_nib_bf16(packed >> 28, s) << 16);
    return o;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// SM120+/SM121 hardware PTX dequant:
// Convert 2 packed E4M3FN bytes (sb_pair: low = s0, high = s1) -> broadcast FP16x2 pairs s0_2 = (s0, s0), s1_2 = (s1, s1).
__device__ __forceinline__ void qw4nm_e4m3x2_to_h2(uint16_t sb_pair, uint32_t& s0_2, uint32_t& s1_2) {
    uint32_t s_f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s_f16x2) : "h"(sb_pair));
    __half2 s01;
    std::memcpy(&s01, &s_f16x2, sizeof(s01));
    const __half2 h0 = __low2half2(s01);
    const __half2 h1 = __high2half2(s01);
    std::memcpy(&s0_2, &h0, sizeof(s0_2));
    std::memcpy(&s1_2, &h1, sizeof(s1_2));
}

// Dequant 8 packed E2M1 nibbles (uint32_t wpack) x broadcast FP16x2 scale `s2_raw` -> 8 BF16 in uint4.
__device__ __forceinline__ uint4 qw4nm_dequant8_h2(uint32_t wpack, uint32_t s2_raw) {
    // Scrub -0 nibbles (0x8) -> +0 (0x0) in integer SWAR so e2m1(-0) decodes to +0 identically to scalar reference.
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz);
    uint32_t       h01, h23, h45, h67;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
        : "r"(clean));

    auto scale_pack = [&](uint32_t hraw) -> uint32_t {
        uint32_t prod;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(hraw), "r"(s2_raw));
        __half2 p;
        std::memcpy(&p, &prod, sizeof(p));
        const float2        f2 = __half22float2(p);
        const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
        uint32_t            out;
        std::memcpy(&out, &b2, sizeof(out));
        return out;
    };

    uint4 o;
    o.x = scale_pack(h01);
    o.y = scale_pack(h23);
    o.z = scale_pack(h45);
    o.w = scale_pack(h67);
    return o;
}
#endif

// Dequant 32 packed E2M1 nibbles (uint4: two 16-element blocks) x 2 E4M3 scales (uint16_t) -> 4 uint4 (32 BF16).
__device__ __forceinline__ void qw4nm_dequant32(uint4 wpack, uint16_t sb_pair, uint4& o0, uint4& o1, uint4& o2,
                                                uint4& o3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t s0_2, s1_2;
    qw4nm_e4m3x2_to_h2(sb_pair, s0_2, s1_2);
    o0 = qw4nm_dequant8_h2(wpack.x, s0_2);
    o1 = qw4nm_dequant8_h2(wpack.y, s0_2);
    o2 = qw4nm_dequant8_h2(wpack.z, s1_2);
    o3 = qw4nm_dequant8_h2(wpack.w, s1_2);
#else
    const uint32_t s0 = sb_pair & 0xFFu;
    const uint32_t s1 = sb_pair >> 8;
    o0                = qw4nm_dequant8(wpack.x, s0);
    o1                = qw4nm_dequant8(wpack.y, s0);
    o2                = qw4nm_dequant8(wpack.z, s1);
    o3                = qw4nm_dequant8(wpack.w, s1);
#endif
}

__device__ __forceinline__ uint32_t qw4nm_ld32(const uint16_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void qw4nm_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Probe kernel for testing hardware PTX dequant vs scalar dequant across all (e2m1, e4m3) pairs.
__global__ void qw4_nvfp4_dequant_probe(const uint4* wpacks, const uint16_t* sb_pairs, uint32_t n_pairs,
                                        uint4* out_bf16, uint4* out_scalar_bf16) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) {
        return;
    }
    const uint4    wp = wpacks[i];
    const uint16_t sb = sb_pairs[i];
    uint4          o0, o1, o2, o3;
    qw4nm_dequant32(wp, sb, o0, o1, o2, o3);
    out_bf16[i * 4u + 0u] = o0;
    out_bf16[i * 4u + 1u] = o1;
    out_bf16[i * 4u + 2u] = o2;
    out_bf16[i * 4u + 3u] = o3;
    if (out_scalar_bf16 != nullptr) {
        const uint32_t s0                  = sb & 0xFFu;
        const uint32_t s1                  = sb >> 8;
        out_scalar_bf16[i * 4u + 0u]       = qw4nm_dequant8(wp.x, s0);
        out_scalar_bf16[i * 4u + 1u]       = qw4nm_dequant8(wp.y, s0);
        out_scalar_bf16[i * 4u + 2u]       = qw4nm_dequant8(wp.z, s1);
        out_scalar_bf16[i * 4u + 3u]       = qw4nm_dequant8(wp.w, s1);
    }
}

// ===============================================================================================================
// Routed-expert grouping: count -> scan (offsets + tile list) -> scatter (pairs grouped by expert).
// ===============================================================================================================
__global__ void qw4_nvfp4_moe_count(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, uint32_t* counts,
                                    uint16_t* y, uint32_t d_model) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        atomicAdd(&counts[uint32_t(e)], 1u);
    } else {
        // Invalid expert id: this pair contributes exactly 0 to the combine (deterministic, never garbage).
        uint16_t* yr = y + uint64_t(pi) * d_model;
        for (uint32_t d = 0u; d < d_model; ++d) {
            yr[d] = 0u;
        }
    }
}

// Single thread (E <= 1024): exclusive prefix + tile list in ascending expert order for the host-selected `tile_m`.
// `nvfp4_ws_layout` guarantees `t <= L.max_tiles` for every valid routing.
__global__ void qw4_nvfp4_moe_scan(const uint32_t* counts, uint32_t n_experts, uint32_t tile_m, uint32_t* offsets,
                                   uint32_t* n_tiles, uint32_t* tile_e, uint32_t* tile_m0) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) {
        return;
    }
    uint32_t off = 0u;
    uint32_t t   = 0u;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        const uint32_t c = counts[e];
        offsets[e]       = off;
        for (uint32_t m0 = 0u; m0 < c; m0 += tile_m) {
            tile_e[t]  = e;
            tile_m0[t] = m0;
            ++t;
        }
        off += c;
    }
    offsets[n_experts] = off;
    n_tiles[0]         = t;
}

__global__ void qw4_nvfp4_moe_scatter(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, const uint32_t* offsets,
                                      uint32_t* cursor, uint32_t* perm) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        const uint32_t slot                = atomicAdd(&cursor[uint32_t(e)], 1u);
        perm[offsets[uint32_t(e)] + slot] = pi;
    }
}

// ===============================================================================================================
// qw4_nvfp4_moe_mma<kGateUp, kBM>: expert-grouped NVFP4 W4A16 GEMM tile on mma.sync m16n8k16 BF16.
//   A rows are gathered per pair (gate_up: x[pair / top_k], down: h[pair]); B = packed E2M1 rows of expert e
//   dequantised losslessly with their block-16 E4M3 scale; accumulators hold the UNSCALED W . a, multiplied by
//   s_tensor[e] in the epilogue.
// ===============================================================================================================
struct Qw4Nvfp4MmaParams {
    uint32_t top_k;
    uint32_t k_dim;    // reduction dim: D (gate_up) | I (down)
    uint32_t n_dim;    // output dim:    I (gate_up) | D (down)
    uint32_t a_stride; // elements between gathered A rows: D (x) | I (h)
};

inline constexpr uint32_t kQw4NvBM     = ::stator::qwen4::nvfp4::kNvfp4MoeTileM;
inline constexpr uint32_t kQw4NvBN     = ::stator::qwen4::nvfp4::kNvfp4MoeTileN;
inline constexpr uint32_t kQw4NvBK     = ::stator::qwen4::nvfp4::kNvfp4MoeTileK;
inline constexpr uint32_t kQw4NvLDS    = kQw4NvBK + 8u; // 72 uint16 (144 B/row): 16B-aligned, bank-conflict free
inline constexpr uint32_t kQw4NvNoPair = 0xFFFFFFFFu;

static_assert(kQw4NvBM == 64u && kQw4NvBN == 64u && kQw4NvBK == 64u, "loader mapping assumes 64 x 64 x 64 max tiles");

template <bool kGateUp, uint32_t kBM>
__device__ __forceinline__ void qw4_nvfp4_moe_mma_impl(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                                       const float* st0, const uint8_t* w1, const uint8_t* sb1,
                                                       const float* st1, const uint32_t* offsets,
                                                       const uint32_t* n_tiles, const uint32_t* tile_e,
                                                       const uint32_t* tile_m0, const uint32_t* perm,
                                                       const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    static_assert(kBM == 16u || kBM == 32u || kBM == 64u, "BM must be 16, 32, or 64");
    constexpr uint32_t BM             = kBM;
    constexpr uint32_t BN             = kQw4NvBN;
    constexpr uint32_t BK             = kQw4NvBK;
    constexpr uint32_t LDS            = kQw4NvLDS;
    constexpr uint32_t NB             = kGateUp ? 2u : 1u;
    constexpr uint32_t kThreads       = (kBM == 64u) ? 256u : 128u;
    constexpr uint32_t kMT            = (kBM == 16u) ? 1u : 2u;
    constexpr uint32_t kAChunks       = (kBM == 16u) ? 1u : 2u;
    constexpr uint32_t kARowsPerChunk = kThreads >> 3;

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ __align__(16) uint16_t sa[BM * LDS];
    __shared__ __align__(16) uint16_t sb[NB][BN * LDS];
    __shared__ uint32_t spair[BM];

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = (kBM == 64u) ? (warp & 1u) : 0u;
    const uint32_t wn   = (kBM == 64u) ? (warp >> 1u) : warp;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
    }
    __syncthreads();

    // A loader: 8 threads/row x (kThreads/8) rows/chunk => 1 uint4 (8 BF16) per chunk; kAChunks = 1 (BM=16) or 2.
    const uint32_t  arow_l = tid >> 3;
    const uint32_t  ach_l  = tid & 7u;
    bool            a_ok[kAChunks];
    const uint16_t* arow[kAChunks];
#pragma unroll
    for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
        const uint32_t lp       = spair[arow_l + ac * kARowsPerChunk];
        a_ok[ac]                = (lp != kQw4NvNoPair);
        const uint64_t arow_idx = a_ok[ac] ? (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) : 0ull;
        arow[ac]                = asrc + arow_idx * p.a_stride + ach_l * 8u;
    }

    // B loader: BK = 64 -> 64 rows x 32 B = 128 coalesced uint4s + 128 uint16_t scale pairs per operand.
    //   * BM = 16 / 32 (128 threads): each thread loads 1 uint4 + 1 uint16_t per operand b in [0, NB).
    //   * BM = 64 (256 threads): for gate_up (NB=2), tid 0..127 load b=0 and tid 128..255 load b=1;
    //     for down (NB=1), tid 0..127 load b=0.
    const uint32_t b_slot   = (kBM == 64u && kGateUp) ? (tid >> 7) : 0u;
    const bool     b_active = (kBM == 64u && !kGateUp) ? (tid < 128u) : true;
    const uint32_t b_tid    = tid & 127u;
    const uint32_t brow_l   = b_tid >> 1;
    const uint32_t bhalf_l  = b_tid & 1u;
    const uint64_t brow_idx = uint64_t(e) * p.n_dim + n0 + brow_l;
    const uint64_t woff0    = brow_idx * uint64_t(p.k_dim >> 1) + bhalf_l * 16u;
    const uint64_t sboff0   = brow_idx * uint64_t(p.k_dim >> 4) + bhalf_l * 2u;

    const uint8_t* const brow0 = (b_slot == 0u ? w0 : w1) + woff0;
    const uint8_t* const bscl0 = (b_slot == 0u ? sb0 : sb1) + sboff0;
    const uint8_t* const brow1 = (kGateUp ? w1 : w0) + woff0;
    const uint8_t* const bscl1 = (kGateUp ? sb1 : sb0) + sboff0;

    float acc[NB][kMT][2][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    // Register prefetch of k-tile 0.
    uint4 ra[kAChunks];
#pragma unroll
    for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
        ra[ac] = a_ok[ac] ? __ldg(reinterpret_cast<const uint4*>(arow[ac])) : make_uint4(0u, 0u, 0u, 0u);
    }
    constexpr uint32_t kBRegs = (kBM == 64u) ? 1u : NB;
    uint4              rw[kBRegs];
    uint16_t           rs[kBRegs];
    if (b_active) {
        rw[0] = __ldg(reinterpret_cast<const uint4*>(brow0));
        rs[0] = __ldg(reinterpret_cast<const uint16_t*>(bscl0));
        if constexpr (kBRegs == 2u) {
            rw[1] = __ldg(reinterpret_cast<const uint4*>(brow1));
            rs[1] = __ldg(reinterpret_cast<const uint16_t*>(bscl1));
        }
    }

    const uint32_t nk = p.k_dim / BK;
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        // Stage prefetched A and dequantised B tiles into shared memory.
#pragma unroll
        for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
            *reinterpret_cast<uint4*>(&sa[(arow_l + ac * kARowsPerChunk) * LDS + ach_l * 8u]) = ra[ac];
        }
        if (b_active) {
            uint4 o0, o1, o2, o3;
            qw4nm_dequant32(rw[0], rs[0], o0, o1, o2, o3);
            uint16_t* const sbp0 = &sb[b_slot][brow_l * LDS + bhalf_l * 32u];
            *reinterpret_cast<uint4*>(sbp0 + 0u)  = o0;
            *reinterpret_cast<uint4*>(sbp0 + 8u)  = o1;
            *reinterpret_cast<uint4*>(sbp0 + 16u) = o2;
            *reinterpret_cast<uint4*>(sbp0 + 24u) = o3;
            if constexpr (kBRegs == 2u) {
                qw4nm_dequant32(rw[1], rs[1], o0, o1, o2, o3);
                uint16_t* const sbp1 = &sb[1u][brow_l * LDS + bhalf_l * 32u];
                *reinterpret_cast<uint4*>(sbp1 + 0u)  = o0;
                *reinterpret_cast<uint4*>(sbp1 + 8u)  = o1;
                *reinterpret_cast<uint4*>(sbp1 + 16u) = o2;
                *reinterpret_cast<uint4*>(sbp1 + 24u) = o3;
            }
        }
        __syncthreads();

        // Prefetch the next k-tile while this one is consumed.
        if (kt + 1u < nk) {
            const uint32_t k1 = (kt + 1u) * BK;
#pragma unroll
            for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
                ra[ac] = a_ok[ac] ? __ldg(reinterpret_cast<const uint4*>(arow[ac] + k1)) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (b_active) {
                const uint64_t kw = k1 >> 1;
                const uint64_t ks = k1 >> 4;
                rw[0]             = __ldg(reinterpret_cast<const uint4*>(brow0 + kw));
                rs[0]             = __ldg(reinterpret_cast<const uint16_t*>(bscl0 + ks));
                if constexpr (kBRegs == 2u) {
                    rw[1] = __ldg(reinterpret_cast<const uint4*>(brow1 + kw));
                    rs[1] = __ldg(reinterpret_cast<const uint16_t*>(bscl1 + ks));
                }
            }
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < BK / 16u; ++ks) {
            const uint32_t kc = ks * 16u + tig * 2u;
            uint32_t       af[kMT][4];
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * 32u + mt * 16u + gid;
                af[mt][0] = qw4nm_ld32(&sa[r * LDS + kc]);
                af[mt][1] = qw4nm_ld32(&sa[(r + 8u) * LDS + kc]);
                af[mt][2] = qw4nm_ld32(&sa[r * LDS + kc + 8u]);
                af[mt][3] = qw4nm_ld32(&sa[(r + 8u) * LDS + kc + 8u]);
            }
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
                    const uint32_t c  = wn * 16u + nt_i * 8u + gid;
                    const uint32_t b0 = qw4nm_ld32(&sb[b][c * LDS + kc]);
                    const uint32_t b1 = qw4nm_ld32(&sb[b][c * LDS + kc + 8u]);
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        qw4nm_mma_bf16_16816(acc[b][mt][nt_i], af[mt], b0, b1);
                    }
                }
            }
        }
        if (kt + 1u < nk) {
            __syncthreads(); // smem stage is overwritten next iteration
        }
    }

    // Epilogue: accumulator (half hf) covers local row gid + 8 hf, columns 2 tig, 2 tig + 1.
    const float                  sv0    = __ldg(&st0[e]);
    [[maybe_unused]] const float sv1    = kGateUp ? __ldg(&st1[e]) : sv0; // st1 is never read by the down GEMM
    const uint32_t               n_base = n0 + wn * 16u + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * 32u + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            uint16_t* const              out_row = out + uint64_t(pair) * p.n_dim + n_base;
            [[maybe_unused]] const float wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
                uint32_t packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        const float u = qw4_rA(qw4nm_mul_rn(acc[NB - 1u][mt][nt_i][hf * 2u + j], sv1));
                        hb[j] = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    uint32_t yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float d = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        yb[j] = qw4_f2bf(qw4nm_mul_rn(d, wk));
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out_row + nt_i * 8u) = packed;
            }
        }
    }
}

template <bool kGateUp>
__launch_bounds__(128)
__global__ void qw4_nvfp4_moe_mma_bm16(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0,
                                       const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                       const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
                                       const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 16u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

template <bool kGateUp>
__launch_bounds__(128)
__global__ void qw4_nvfp4_moe_mma_bm32(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0,
                                       const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                       const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
                                       const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 32u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_mma_bm64(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0,
                                       const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                       const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
                                       const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 64u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

} // namespace stator::qwen4::detail

// ===============================================================================================================
// Host launchers (declared in qw4_nvfp4_dispatch.hpp; arguments validated by qw4_nvfp4_dispatch.cpp)
// ===============================================================================================================
namespace stator::qwen4::nvfp4::detail {

namespace q4 = ::stator::qwen4::detail;

namespace {

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

Status cuda_status(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_status(e, what);
}

template <bool kGateUp>
Status launch_mma_for_bm(cudaStream_t st, uint32_t bm, uint32_t grid_x, uint32_t grid_tiles, const uint16_t* asrc,
                         const uint8_t* w0, const uint8_t* sb0, const float* st0, const uint8_t* w1,
                         const uint8_t* sb1, const float* st1, const uint32_t* offsets, const uint32_t* n_tiles,
                         const uint32_t* tile_e, const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                         uint16_t* out, const q4::Qw4Nvfp4MmaParams& p) {
    const dim3 grid(grid_x, grid_tiles);
    if (bm == kNvfp4MoeTileM16) {
        q4::qw4_nvfp4_moe_mma_bm16<kGateUp><<<grid, dim3(128), 0, st>>>(
            asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
        return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_bm16<gate_up>" : "qw4_nvfp4_moe_mma_bm16<down>");
    }
    if (bm == kNvfp4MoeTileM32) {
        q4::qw4_nvfp4_moe_mma_bm32<kGateUp><<<grid, dim3(128), 0, st>>>(
            asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
        return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_bm32<gate_up>" : "qw4_nvfp4_moe_mma_bm32<down>");
    }
    q4::qw4_nvfp4_moe_mma_bm64<kGateUp><<<grid, dim3(256), 0, st>>>(
        asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
    return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_bm64<gate_up>" : "qw4_nvfp4_moe_mma_bm64<down>");
}

} // namespace

Status launch_nvfp4_moe_experts_mma(void* stream, const Nvfp4GroupLaunch& m) {
    const cudaStream_t st  = as_stream(stream);
    const Nvfp4WsLayout L  = nvfp4_ws_layout(m.rows, m.top_k, m.n_experts);
    const uint64_t     P64 = uint64_t(m.rows) * m.top_k;
    const uint32_t     P   = m.rows * m.top_k;
    uint32_t*          wsw = static_cast<uint32_t*>(m.ws);

    // counts + cursor are contiguous (words [0, 2E)): one memset (graph-capturable memset node).
    {
        const cudaError_t ce = cudaMemsetAsync(wsw + L.counts, 0, uint64_t(2u) * m.n_experts * 4u, st);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "nvfp4_moe_mma: cudaMemsetAsync(counts)");
        }
    }
    const uint32_t pb = q4::qw4_ceil_div(P, 256u);
    q4::qw4_nvfp4_moe_count<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.counts, m.y, m.d_model);
    {
        const Status s = last_launch("qw4_nvfp4_moe_count");
        if (!s.ok()) {
            return s;
        }
    }
    const uint32_t bm         = nvfp4_moe_tile_m(m.rows);
    const uint32_t grid_tiles = static_cast<uint32_t>(nvfp4_tile_bound(P64, m.n_experts, bm));
    q4::qw4_nvfp4_moe_scan<<<dim3(1), dim3(32), 0, st>>>(wsw + L.counts, m.n_experts, bm, wsw + L.offsets,
                                                         wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scan");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_nvfp4_moe_scatter<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.offsets, wsw + L.cursor,
                                                              wsw + L.perm);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scatter");
        if (!s.ok()) {
            return s;
        }
    }

    q4::Qw4Nvfp4MmaParams gp{};
    gp.top_k    = m.top_k;
    gp.k_dim    = m.d_model;
    gp.n_dim    = m.d_ff;
    gp.a_stride = m.d_model;
    {
        const Status s = launch_mma_for_bm<true>(st, bm, m.d_ff / kNvfp4MoeTileN, grid_tiles, m.x, m.w.w_gate,
                                                m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up,
                                                wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
                                                wsw + L.perm, m.weights, m.h, gp);
        if (!s.ok()) {
            return s;
        }
    }

    q4::Qw4Nvfp4MmaParams dp{};
    dp.top_k    = m.top_k;
    dp.k_dim    = m.d_ff;
    dp.n_dim    = m.d_model;
    dp.a_stride = m.d_ff;
    return launch_mma_for_bm<false>(st, bm, m.d_model / kNvfp4MoeTileN, grid_tiles, m.h, m.w.w_down, m.w.sb_down,
                                      m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets, wsw + L.n_tiles,
                                      wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp);
}

Status launch_nvfp4_dequant_probe(void* stream, const void* wpacks, const uint16_t* sb_pairs, uint32_t n_pairs,
                                  uint16_t* out_bf16, uint16_t* out_scalar_bf16) {
    if (n_pairs == 0u) {
        return Status::Ok();
    }
    const cudaStream_t st = as_stream(stream);
    const uint32_t     nb = q4::qw4_ceil_div(n_pairs, 128u);
    q4::qw4_nvfp4_dequant_probe<<<dim3(nb), dim3(128), 0, st>>>(
        static_cast<const uint4*>(wpacks), sb_pairs, n_pairs, reinterpret_cast<uint4*>(out_bf16),
        reinterpret_cast<uint4*>(out_scalar_bf16));
    return last_launch("qw4_nvfp4_dequant_probe");
}

} // namespace stator::qwen4::nvfp4::detail
