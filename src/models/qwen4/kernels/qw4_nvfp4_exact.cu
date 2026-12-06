// src/models/qwen4/kernels/qw4_nvfp4_exact.cu — Qwen4 v0.3.0 NVFP4_G16 GEMV + routed experts (decode & verify,
// R = 1..8), IEEE-strict (sm_121a; `--ftz=false --prec-div=true --prec-sqrt=true`, never fast-math intrinsics).
//
// Weights (qw4_nvfp4_dispatch.hpp): packed E2M1 [N, K/2] (low nibble = even k), E4M3 block-16 scales [N, K/16],
// per-expert F32 tensor scale s_t:
//   W[n, k] = s_t * (e4m3(sb[n, k/16]) * e2m1(q[n, k]))
// e4m3 * e2m1 has <= 6 significant bits and |.| in [2^-10, 2688] (never subnormal): the product `w` is EXACT in FP32,
// so the only roundings are the FP32 accumulation and one final multiply by s_t:
//   y = s_t * sum_k w[n, k] * x[k]           (FP32 fmaf chain per lane, fixed xor tree, then __fmul_rn by s_t)
//
// Lane assignment (K % 64 == 0): K step kb covers columns [64 kb, 64 kb + 64); lane l owns columns 64 kb + 2 l and
// 64 kb + 2 l + 1 = the two nibbles of packed byte 32 kb + l, block scale byte 4 kb + l / 8 (8 lanes per 16-group),
// activations = one uint32 (2 BF16) per row. Per lane: acc = fmaf(w0, x0, acc); acc = fmaf(w1, x1, acc) for every kb
// in ascending order; then qw4_warp_sum. The sequence depends only on (lane, K), never on R / mask / other rows, so
// every row is bit-identical to a 1-row call (rows-exact).
//
// Experts (same rounding points as qw4_fp8b128_moe_exact.cu, contract §7):
//   g = rA(s_g * Wg . x), u = rA(s_u * Wu . x), h = rA(rA(silu(g)) * u), y_e = rA(rA(s_d * Wd . h) * w_k).

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace stator::qwen4::detail {

using Qw4NvxPtrs   = ::stator::qwen4::nvfp4::detail::Nvfp4ExpertPtrs;
using Qw4NvxGemvP  = ::stator::qwen4::nvfp4::detail::Qw4Nvfp4GemvParams;
using Qw4NvxExpert = ::stator::qwen4::nvfp4::detail::Qw4Nvfp4ExpertParams;

// m >= 2: value = (1 + (m & 1) / 2) * 2^((m >> 1) - 1), built from bits (no table, no local memory).
__device__ __forceinline__ float qw4n_e2m1_to_f32(uint32_t c) {
    const uint32_t m    = c & 7u;
    const uint32_t mag  = (m < 2u) ? (m == 1u ? 0x3F000000u : 0u) : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    const uint32_t sign = (m != 0u) ? ((c & 8u) << 28) : 0u;
    return __uint_as_float(mag | sign);
}

// Dequantize 8 packed E2M1 nibbles (wpack) * 1 E4M3FN block scale byte (sb_byte) -> 8 exact FP32 weights.
// On SM120+ (sm_121a), uses hardware PTX cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 + __hmul2 -> __half22float2
// after SWAR-scrubbing E2M1 -0 (0x8 -> 0x0), bit-identical to __fmul_rn(e2m1, e4m3) across all 4,096 pairs.
// On < SM120, uses a warp-register LUT via __shfl_sync (no __constant__ bank serialization).
__device__ __forceinline__ void qw4n_dequant8(uint32_t wpack, uint8_t sb_byte, float* wf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz);

    uint32_t             h_sb_u;
    const unsigned short sb2 = static_cast<unsigned short>(uint32_t(sb_byte) | (uint32_t(sb_byte) << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_sb_u) : "h"(sb2));
    __half2 h_sb;
    std::memcpy(&h_sb, &h_sb_u, sizeof(h_sb));

    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(clean));

    __half2 w0, w1, w2, w3;
    std::memcpy(&w0, &h0, sizeof(w0));
    std::memcpy(&w1, &h1, sizeof(w1));
    std::memcpy(&w2, &h2, sizeof(w2));
    std::memcpy(&w3, &h3, sizeof(w3));
    const float2 f0 = __half22float2(__hmul2(w0, h_sb));
    const float2 f1 = __half22float2(__hmul2(w1, h_sb));
    const float2 f2 = __half22float2(__hmul2(w2, h_sb));
    const float2 f3 = __half22float2(__hmul2(w3, h_sb));
    wf[0] = f0.x;
    wf[1] = f0.y;
    wf[2] = f1.x;
    wf[3] = f1.y;
    wf[4] = f2.x;
    wf[5] = f2.y;
    wf[6] = f3.x;
    wf[7] = f3.y;
#else
    const uint32_t lane    = threadIdx.x & 31u;
    const float    lut_val = qw4n_e2m1_to_f32(lane & 15u);
    const float    sb      = qw4_e4m3_to_f32(sb_byte);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float e = __shfl_sync(kQw4FullMask, lut_val, (wpack >> (4u * j)) & 0xFu);
        wf[j]         = __fmul_rn(e, sb);
    }
#endif
}

__device__ __forceinline__ uint4 qw4n_load_x8(const uint16_t* xr, bool x16, uint32_t lane) {
    if (x16) {
        return __ldg(reinterpret_cast<const uint4*>(xr) + lane);
    }
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr) + uint64_t(lane) * 4u;
    return make_uint4(__ldg(&x32[0]), __ldg(&x32[1]), __ldg(&x32[2]), __ldg(&x32[3]));
}

__device__ __forceinline__ bool qw4n_can_vec(const uint8_t* wrow, uint32_t K) {
    return ((K & 255u) == 0u) && ((reinterpret_cast<uintptr_t>(wrow) & 3u) == 0u);
}

// Fast coalesced path when K % 256 == 0 and wrow is 4B aligned (row-independent, preserving G0 R=1..8 parity
// across arbitrary even x_stride): each step kb covers 256 columns (32 lanes x 8 cols): 1 uint32_t packed E2M1
// (128 B/warp), 1 E4M3 scale byte (lane >> 1), and 8 BF16 activations (uint4 __ldg when row is 16B aligned,
// 4x uint32_t __ldg when only 4B aligned). Fixed ascending kb + 0..7 + qw4_warp_sum.
__device__ __forceinline__ void qw4n_dot_rows_vec(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                                  const uint64_t* xoff, uint32_t K, uint32_t mask, uint32_t lane,
                                                  float* acc) {
    const uint32_t  nkb = K >> 8;
    const uint32_t  gl  = lane >> 1;
    const uint32_t* w4  = reinterpret_cast<const uint32_t*>(wrow);
    uint32_t        x16_mask = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (((mask >> r) & 1u) != 0u && ((reinterpret_cast<uintptr_t>(x + xoff[r]) & 15u) == 0u)) {
            x16_mask |= (1u << r);
        }
    }
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t wpack   = __ldg(&w4[uint64_t(kb) * 32u + lane]);
        const uint8_t  sb_byte = __ldg(&sbrow[uint64_t(kb) * 16u + gl]);
        float wf[8];
        qw4n_dequant8(wpack, sb_byte, wf);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if ((mask >> r) & 1u) { // warp-uniform
                const uint4 xq = qw4n_load_x8(x + xoff[r] + uint64_t(kb) * 256u, ((x16_mask >> r) & 1u) != 0u, lane);
                float xf[8];
                qw4_unpack8(xq, xf);
                float a = acc[r];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if ((mask >> r) & 1u) { // warp-uniform: all 32 lanes join the butterfly
            acc[r] = qw4_warp_sum(acc[r]);
        }
    }
}

// Scalar R == 1 vectorized dot product (2-way kb unroll, optional SMEM activation cache, exact kb + j=0..7 order).
__device__ __forceinline__ float qw4n_dot_r1_vec(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                                 const uint4* sx, bool use_smem, bool x16, uint32_t K, uint32_t lane) {
    const uint32_t  nkb = K >> 8;
    const uint32_t  gl  = lane >> 1;
    const uint32_t* w4  = reinterpret_cast<const uint32_t*>(wrow);
    float           acc = 0.0f;
    uint32_t        kb  = 0u;
    for (; kb + 1u < nkb; kb += 2u) {
        const uint32_t wpack0 = __ldg(&w4[uint64_t(kb) * 32u + lane]);
        const uint8_t  sb0    = __ldg(&sbrow[uint64_t(kb) * 16u + gl]);
        const uint32_t wpack1 = __ldg(&w4[uint64_t(kb + 1u) * 32u + lane]);
        const uint8_t  sb1    = __ldg(&sbrow[uint64_t(kb + 1u) * 16u + gl]);
        const uint4    xq0    = use_smem ? sx[kb * 32u + lane] : qw4n_load_x8(x + uint64_t(kb) * 256u, x16, lane);
        const uint4    xq1    = use_smem ? sx[(kb + 1u) * 32u + lane]
                                         : qw4n_load_x8(x + uint64_t(kb + 1u) * 256u, x16, lane);
        float wf0[8], xf0[8], wf1[8], xf1[8];
        qw4n_dequant8(wpack0, sb0, wf0);
        qw4_unpack8(xq0, xf0);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc = fmaf(wf0[j], xf0[j], acc);
        }
        qw4n_dequant8(wpack1, sb1, wf1);
        qw4_unpack8(xq1, xf1);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc = fmaf(wf1[j], xf1[j], acc);
        }
    }
    if (kb < nkb) {
        const uint32_t wpack = __ldg(&w4[uint64_t(kb) * 32u + lane]);
        const uint8_t  sb    = __ldg(&sbrow[uint64_t(kb) * 16u + gl]);
        const uint4    xq    = use_smem ? sx[kb * 32u + lane] : qw4n_load_x8(x + uint64_t(kb) * 256u, x16, lane);
        float wf[8], xf[8];
        qw4n_dequant8(wpack, sb, wf);
        qw4_unpack8(xq, xf);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc = fmaf(wf[j], xf[j], acc);
        }
    }
    return qw4_warp_sum(acc);
}

// Scalar R == 1 64-col dot product fallback (when K % 256 != 0 or wrow is not 4B aligned).
__device__ __forceinline__ float qw4n_dot_r1(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x, uint32_t K,
                                             uint32_t lane) {
    const uint32_t nkb = K >> 6;
    const uint32_t gl  = lane >> 3;
    float          acc = 0.0f;
#pragma unroll 2
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t b  = __ldg(&wrow[uint64_t(kb) * 32u + lane]);
        const float    sb = qw4_e4m3_to_f32(__ldg(&sbrow[uint64_t(kb) * 4u + gl]));
        const float    w0 = __fmul_rn(qw4n_e2m1_to_f32(b & 0xFu), sb);
        const float    w1 = __fmul_rn(qw4n_e2m1_to_f32(b >> 4), sb);
        const uint32_t xq = __ldg(reinterpret_cast<const uint32_t*>(x + uint64_t(kb) * 64u + lane * 2u));
        acc = fmaf(w0, __uint_as_float(xq << 16), acc);
        acc = fmaf(w1, __uint_as_float(xq & 0xFFFF0000u), acc);
    }
    return qw4_warp_sum(acc);
}

// One warp: NVFP4 dot products of weight row `wrow` (K / 2 packed bytes, block scales `sbrow`) against up to 8 BF16
// rows (row r iff bit r of the warp-uniform `mask`; rows at x + xoff[r]). On return acc[r] (masked rows) holds the
// warp-reduced UNSCALED sum (identical in every lane). Alignment (validated by the dispatcher): x rows 4 B.
__device__ __forceinline__ void qw4n_dot_rows(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                              const uint64_t* xoff, uint32_t K, uint32_t mask, uint32_t lane,
                                              float* acc) {
    const uint32_t nkb = K >> 6;
    const uint32_t gl  = lane >> 3;
#pragma unroll 2
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t b  = wrow[uint64_t(kb) * 32u + lane];
        const float    sb = qw4_e4m3_to_f32(sbrow[uint64_t(kb) * 4u + gl]);
        const float    w0 = __fmul_rn(qw4n_e2m1_to_f32(b & 0xFu), sb); // exact
        const float    w1 = __fmul_rn(qw4n_e2m1_to_f32(b >> 4), sb);   // exact
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if ((mask >> r) & 1u) { // warp-uniform
                const uint32_t xq = *reinterpret_cast<const uint32_t*>(x + xoff[r] + uint64_t(kb) * 64u + lane * 2u);
                acc[r] = fmaf(w0, __uint_as_float(xq << 16), acc[r]);
                acc[r] = fmaf(w1, __uint_as_float(xq & 0xFFFF0000u), acc[r]);
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if ((mask >> r) & 1u) { // warp-uniform: all 32 lanes join the butterfly
            acc[r] = qw4_warp_sum(acc[r]);
        }
    }
}

// Rows of the step that selected expert `e` (bit r) and their slot index (== qw4_fp8b128_moe_exact.cu).
__device__ __forceinline__ uint32_t qw4n_rows_for_expert(const int32_t* ids, uint32_t R, uint32_t K, int32_t e,
                                                         uint32_t* slot) {
    uint32_t mask = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        slot[r] = 0u;
        if (r < R) {
            for (uint32_t s = 0u; s < K; ++s) {
                if (ids[r * K + s] == e) {
                    mask |= 1u << r;
                    slot[r] = s;
                }
            }
        }
    }
    return mask;
}

__device__ __forceinline__ void qw4n_store_gemv_row(uint32_t n, uint32_t r, float v, void* y, uint16_t* hc_x,
                                                 const uint16_t* hc_inj, const Qw4NvxGemvP& p) {
    if (p.out_f32 != 0u) {
        reinterpret_cast<float*>(y)[uint64_t(r) * p.y_stride + n] = v;
    } else {
        const uint16_t yb = qw4_f2bf(v);
        reinterpret_cast<uint16_t*>(y)[uint64_t(r) * p.y_stride + n] = yb;
        if (p.hc_fuse != 0u) {
            const float yv = qw4_bf2f(yb);
            for (uint32_t s = 0u; s < p.hc_count; ++s) {
                const uint64_t xi  = uint64_t(r) * p.hc_row_stride + uint64_t(s) * p.n + n;
                const float    inj = qw4_bf2f(hc_inj[uint64_t(r) * p.inj_stride + s]);
                hc_x[xi] = qw4_hc_write_elem(hc_x[xi], yv, inj);
            }
        }
    }
}

__device__ __forceinline__ bool qw4n_slot_for_r1(const int32_t* ids, uint32_t K, int32_t e, uint32_t* slot_out) {
    bool     found = false;
    uint32_t slot  = 0u;
    for (uint32_t s = 0u; s < K; ++s) {
        if (ids[s] == e) {
            found = true;
            slot  = s;
        }
    }
    *slot_out = slot;
    return found;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_gemv: y[r, n] = rA(s_t * W[n, :] . x[r, :]) (or FP32), optional fused HcWrite.
// Grid: ceil(N / 4) x 128 threads (4 warps/block, one warp per output feature), rows <= 8 per launch.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_nvfp4_gemv(const uint16_t* x, const uint8_t* w, const uint8_t* sbk, const float* st, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxGemvP p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    uint64_t xoff[QW4_MAX_ROWS];
    float    acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = uint64_t(r) * p.x_stride;
        acc[r]  = 0.0f;
    }
    const uint32_t mask  = (1u << R) - 1u;
    const uint8_t* wrow  = w + uint64_t(n) * (p.k >> 1);
    const uint8_t* sbrow = sbk + uint64_t(n) * (p.k >> 4);
    if (qw4n_can_vec(wrow, p.k)) {
        qw4n_dot_rows_vec(wrow, sbrow, x, xoff, p.k, mask, lane, acc);
    } else {
        qw4n_dot_rows(wrow, sbrow, x, xoff, p.k, mask, lane, acc);
    }
    const float ts = (p.has_tensor_ptr != 0u) ? st[0] : p.tensor_scale;
    if (lane == 0u) {
#pragma unroll 1
        for (uint32_t r = 0u; r < R; ++r) {
            qw4n_store_gemv_row(n, r, __fmul_rn(acc[r], ts), y, hc_x, hc_inj, p);
        }
    }
}

// Specialized R == 1 GEMV: 8 warps/block (256 threads), cooperative SMEM x cache for K <= 4096 (16B aligned).
__global__ void qw4_nvfp4_gemv_r1(const uint16_t* x, const uint8_t* w, const uint8_t* sbk, const float* st, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxGemvP p) {
    __shared__ uint4 sx[512]; // 8 KiB: covers K <= 4096 (kv <= 512)
    const uint32_t   kv       = p.k >> 3;
    const bool       x16      = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
    const bool       use_smem = x16 && (kv <= 512u);
    if (use_smem) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
            sx[i] = __ldg(&x4[i]);
        }
        __syncthreads();
    }
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    const uint8_t* wrow  = w + uint64_t(n) * (p.k >> 1);
    const uint8_t* sbrow = sbk + uint64_t(n) * (p.k >> 4);
    const float    acc   = qw4n_can_vec(wrow, p.k)
                               ? qw4n_dot_r1_vec(wrow, sbrow, x, sx, use_smem, x16, p.k, lane)
                               : qw4n_dot_r1(wrow, sbrow, x, p.k, lane);
    if (lane == 0u) {
        const float ts = (p.has_tensor_ptr != 0u) ? st[0] : p.tensor_scale;
        qw4n_store_gemv_row(n, 0u, __fmul_rn(acc, ts), y, hc_x, hc_inj, p);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_gate_up: h[r, s, n] = rA(rA(silu(g)) * u) for every row r selecting union expert e.
// Grid: (ceil(I / 4), R * k) x 128 threads; blocks beyond union_count exit.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_nvfp4_moe_gate_up(const uint16_t* x, const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* h, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t  e    = union_ids[blockIdx.y];
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (e < 0 || uint32_t(e) >= p.n_experts || n >= p.d_ff) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t K = qw4_minu(p.top_k, 16u);
    uint32_t       slot[QW4_MAX_ROWS];
    const uint32_t mask = qw4n_rows_for_expert(ids, R, K, e, slot);

    uint64_t xoff[QW4_MAX_ROWS];
    float    ag[QW4_MAX_ROWS];
    float    au[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = uint64_t(r) * p.x_stride;
        ag[r]   = 0.0f;
        au[r]   = 0.0f;
    }
    const uint64_t row      = uint64_t(e) * p.d_ff + n;
    const uint8_t* wgate_r  = w.w_gate + row * (p.d_model >> 1);
    const uint8_t* sbgate_r = w.sb_gate + row * (p.d_model >> 4);
    const uint8_t* wup_r    = w.w_up + row * (p.d_model >> 1);
    const uint8_t* sbup_r   = w.sb_up + row * (p.d_model >> 4);
    if (qw4n_can_vec(wgate_r, p.d_model)) {
        qw4n_dot_rows_vec(wgate_r, sbgate_r, x, xoff, p.d_model, mask, lane, ag);
    } else {
        qw4n_dot_rows(wgate_r, sbgate_r, x, xoff, p.d_model, mask, lane, ag);
    }
    if (qw4n_can_vec(wup_r, p.d_model)) {
        qw4n_dot_rows_vec(wup_r, sbup_r, x, xoff, p.d_model, mask, lane, au);
    } else {
        qw4n_dot_rows(wup_r, sbup_r, x, xoff, p.d_model, mask, lane, au);
    }
    if (lane == 0u) {
        const float stg = w.st_gate[e];
        const float stu = w.st_up[e];
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R && ((mask >> r) & 1u)) {
                const float g  = qw4_rA(__fmul_rn(ag[r], stg));
                const float u  = qw4_rA(__fmul_rn(au[r], stu));
                const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
                h[(uint64_t(r) * K + slot[r]) * p.d_ff + n] = qw4_f2bf(hv);
            }
        }
    }
}

// Specialized R == 1 routed gate+up: 8 warps/block (256 threads), cooperative SMEM x cache (d_model <= 4096),
// single-pass fused gate+up dot product (loads x once for both w_gate and w_up, 2-way kb unroll).
__global__ void qw4_nvfp4_moe_gate_up_r1(const uint16_t* x, const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* h, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t e = union_ids[blockIdx.y];
    if (e < 0 || uint32_t(e) >= p.n_experts) {
        return; // block-uniform
    }
    uint32_t slot = 0u;
    if (!qw4n_slot_for_r1(ids, qw4_minu(p.top_k, 16u), e, &slot)) {
        return; // block-uniform
    }

    __shared__ uint4 sx[512]; // 8 KiB: covers d_model <= 4096
    const uint32_t   kv       = p.d_model >> 3;
    const bool       x16      = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
    const bool       use_smem = x16 && (kv <= 512u);
    if (use_smem) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
            sx[i] = __ldg(&x4[i]);
        }
        __syncthreads();
    }

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.d_ff) {
        return; // warp-uniform
    }

    const uint64_t row      = uint64_t(e) * p.d_ff + n;
    const uint8_t* wgate_r  = w.w_gate + row * (p.d_model >> 1);
    const uint8_t* sbgate_r = w.sb_gate + row * (p.d_model >> 4);
    const uint8_t* wup_r    = w.w_up + row * (p.d_model >> 1);
    const uint8_t* sbup_r   = w.sb_up + row * (p.d_model >> 4);

    float ag = 0.0f;
    float au = 0.0f;
    if (qw4n_can_vec(wgate_r, p.d_model) && qw4n_can_vec(wup_r, p.d_model)) {
        const uint32_t  nkb = p.d_model >> 8;
        const uint32_t  gl  = lane >> 1;
        const uint32_t* wg4 = reinterpret_cast<const uint32_t*>(wgate_r);
        const uint32_t* wu4 = reinterpret_cast<const uint32_t*>(wup_r);
        uint32_t        kb  = 0u;
        for (; kb + 1u < nkb; kb += 2u) {
            const uint4 xq0 = use_smem ? sx[kb * 32u + lane] : qw4n_load_x8(x + uint64_t(kb) * 256u, x16, lane);
            const uint4 xq1 = use_smem ? sx[(kb + 1u) * 32u + lane]
                                       : qw4n_load_x8(x + uint64_t(kb + 1u) * 256u, x16, lane);
            const uint32_t wg0 = __ldg(&wg4[uint64_t(kb) * 32u + lane]);
            const uint8_t  sg0 = __ldg(&sbgate_r[uint64_t(kb) * 16u + gl]);
            const uint32_t wg1 = __ldg(&wg4[uint64_t(kb + 1u) * 32u + lane]);
            const uint8_t  sg1 = __ldg(&sbgate_r[uint64_t(kb + 1u) * 16u + gl]);
            const uint32_t wu0 = __ldg(&wu4[uint64_t(kb) * 32u + lane]);
            const uint8_t  su0 = __ldg(&sbup_r[uint64_t(kb) * 16u + gl]);
            const uint32_t wu1 = __ldg(&wu4[uint64_t(kb + 1u) * 32u + lane]);
            const uint8_t  su1 = __ldg(&sbup_r[uint64_t(kb + 1u) * 16u + gl]);

            float xf0[8], xf1[8], wf[8];
            qw4_unpack8(xq0, xf0);
            qw4_unpack8(xq1, xf1);

            qw4n_dequant8(wg0, sg0, wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                ag = fmaf(wf[j], xf0[j], ag);
            }
            qw4n_dequant8(wg1, sg1, wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                ag = fmaf(wf[j], xf1[j], ag);
            }

            qw4n_dequant8(wu0, su0, wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                au = fmaf(wf[j], xf0[j], au);
            }
            qw4n_dequant8(wu1, su1, wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                au = fmaf(wf[j], xf1[j], au);
            }
        }
        if (kb < nkb) {
            const uint4 xq = use_smem ? sx[kb * 32u + lane] : qw4n_load_x8(x + uint64_t(kb) * 256u, x16, lane);
            const uint32_t wg  = __ldg(&wg4[uint64_t(kb) * 32u + lane]);
            const uint8_t  sbg = __ldg(&sbgate_r[uint64_t(kb) * 16u + gl]);
            const uint32_t wu  = __ldg(&wu4[uint64_t(kb) * 32u + lane]);
            const uint8_t  sbu = __ldg(&sbup_r[uint64_t(kb) * 16u + gl]);
            float xf[8], wf[8];
            qw4_unpack8(xq, xf);
            qw4n_dequant8(wg, sbg, wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                ag = fmaf(wf[j], xf[j], ag);
            }
            qw4n_dequant8(wu, sbu, wf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                au = fmaf(wf[j], xf[j], au);
            }
        }
        ag = qw4_warp_sum(ag);
        au = qw4_warp_sum(au);
    } else {
        ag = qw4n_can_vec(wgate_r, p.d_model)
                 ? qw4n_dot_r1_vec(wgate_r, sbgate_r, x, sx, use_smem, x16, p.d_model, lane)
                 : qw4n_dot_r1(wgate_r, sbgate_r, x, p.d_model, lane);
        au = qw4n_can_vec(wup_r, p.d_model)
                 ? qw4n_dot_r1_vec(wup_r, sbup_r, x, sx, use_smem, x16, p.d_model, lane)
                 : qw4n_dot_r1(wup_r, sbup_r, x, p.d_model, lane);
    }

    if (lane == 0u) {
        const float g  = qw4_rA(__fmul_rn(ag, w.st_gate[e]));
        const float u  = qw4_rA(__fmul_rn(au, w.st_up[e]));
        const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
        h[uint64_t(slot) * p.d_ff + n] = qw4_f2bf(hv);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_down: y[r, s, n] = rA(rA(s_d * Wd_e . h[r, s]) * w[r, s]) for every row r selecting e.
// Grid: (ceil(D / 4), R * k) x 128 threads.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_nvfp4_moe_down(const uint16_t* hsrc, const int32_t* ids, const uint16_t* wts, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* y, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t  e    = union_ids[blockIdx.y];
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (e < 0 || uint32_t(e) >= p.n_experts || n >= p.d_model) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t K = qw4_minu(p.top_k, 16u);
    uint32_t       slot[QW4_MAX_ROWS];
    const uint32_t mask = qw4n_rows_for_expert(ids, R, K, e, slot);

    uint64_t xoff[QW4_MAX_ROWS];
    float    acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = (uint64_t(r) * K + slot[r]) * p.d_ff;
        acc[r]  = 0.0f;
    }
    const uint64_t row      = uint64_t(e) * p.d_model + n;
    const uint8_t* wdown_r  = w.w_down + row * (p.d_ff >> 1);
    const uint8_t* sbdown_r = w.sb_down + row * (p.d_ff >> 4);
    if (qw4n_can_vec(wdown_r, p.d_ff)) {
        qw4n_dot_rows_vec(wdown_r, sbdown_r, hsrc, xoff, p.d_ff, mask, lane, acc);
    } else {
        qw4n_dot_rows(wdown_r, sbdown_r, hsrc, xoff, p.d_ff, mask, lane, acc);
    }
    if (lane == 0u) {
        const float sdn = w.st_down[e];
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R && ((mask >> r) & 1u)) {
                const float wk = qw4_bf2f(wts[uint64_t(r) * K + slot[r]]);
                const float d  = qw4_rA(__fmul_rn(acc[r], sdn));
                y[(uint64_t(r) * K + slot[r]) * p.d_model + n] = qw4_f2bf(__fmul_rn(d, wk));
            }
        }
    }
}

// Specialized R == 1 routed down: 8 warps/block (256 threads), cooperative SMEM h cache (d_ff <= 4096), 2-way kb.
__global__ void qw4_nvfp4_moe_down_r1(const uint16_t* hsrc, const int32_t* ids, const uint16_t* wts, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* y, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t e = union_ids[blockIdx.y];
    if (e < 0 || uint32_t(e) >= p.n_experts) {
        return; // block-uniform
    }
    uint32_t slot = 0u;
    if (!qw4n_slot_for_r1(ids, qw4_minu(p.top_k, 16u), e, &slot)) {
        return; // block-uniform
    }

    const uint16_t* h_slot   = hsrc + uint64_t(slot) * p.d_ff;
    __shared__ uint4 sx[512]; // 8 KiB: covers d_ff <= 4096
    const uint32_t   kv       = p.d_ff >> 3;
    const bool       h16      = (reinterpret_cast<uintptr_t>(h_slot) & 15u) == 0u;
    const bool       use_smem = h16 && (kv <= 512u);
    if (use_smem) {
        const uint4* h4 = reinterpret_cast<const uint4*>(h_slot);
        for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
            sx[i] = __ldg(&h4[i]);
        }
        __syncthreads();
    }

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.d_model) {
        return; // warp-uniform
    }

    const uint64_t row      = uint64_t(e) * p.d_model + n;
    const uint8_t* wdown_r  = w.w_down + row * (p.d_ff >> 1);
    const uint8_t* sbdown_r = w.sb_down + row * (p.d_ff >> 4);
    const float    acc      = qw4n_can_vec(wdown_r, p.d_ff)
                                  ? qw4n_dot_r1_vec(wdown_r, sbdown_r, h_slot, sx, use_smem, h16, p.d_ff, lane)
                                  : qw4n_dot_r1(wdown_r, sbdown_r, h_slot, p.d_ff, lane);
    if (lane == 0u) {
        const float wk = qw4_bf2f(wts[slot]);
        const float d  = qw4_rA(__fmul_rn(acc, w.st_down[e]));
        y[uint64_t(slot) * p.d_model + n] = qw4_f2bf(__fmul_rn(d, wk));
    }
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

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) {
        return Status::Ok();
    }
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

} // namespace

Status launch_nvfp4_gemv(void* stream, const Qw4Nvfp4GemvParams& p, const uint16_t* x, const uint8_t* w,
                         const uint8_t* s_block, const float* s_tensor, void* y, uint16_t* hc_x,
                         const uint16_t* hc_inj) {
    if (p.rows == 1u) {
        q4::qw4_nvfp4_gemv_r1<<<dim3(q4::qw4_ceil_div(p.n, 8u)), dim3(256), 0, as_stream(stream)>>>(
            x, w, s_block, s_tensor, y, hc_x, hc_inj, p);
        return last_launch("qw4_nvfp4_gemv_r1");
    }
    q4::qw4_nvfp4_gemv<<<dim3(q4::qw4_ceil_div(p.n, 4u)), dim3(128), 0, as_stream(stream)>>>(x, w, s_block, s_tensor, y,
                                                                                           hc_x, hc_inj, p);
    return last_launch("qw4_nvfp4_gemv");
}

Status launch_nvfp4_moe_gate_up(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* x,
                                const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                                const Nvfp4ExpertPtrs& w, uint16_t* h) {
    if (p.rows == 1u) {
        q4::qw4_nvfp4_moe_gate_up_r1<<<dim3(q4::qw4_ceil_div(p.d_ff, 8u), grid_y), dim3(256), 0, as_stream(stream)>>>(
            x, ids, union_ids, union_count, w, h, p);
        return last_launch("qw4_nvfp4_moe_gate_up_r1");
    }
    q4::qw4_nvfp4_moe_gate_up<<<dim3(q4::qw4_ceil_div(p.d_ff, 4u), grid_y), dim3(128), 0, as_stream(stream)>>>(
        x, ids, union_ids, union_count, w, h, p);
    return last_launch("qw4_nvfp4_moe_gate_up");
}

Status launch_nvfp4_moe_down(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* h,
                             const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                             const uint32_t* union_count, const Nvfp4ExpertPtrs& w, uint16_t* y) {
    if (p.rows == 1u) {
        q4::qw4_nvfp4_moe_down_r1<<<dim3(q4::qw4_ceil_div(p.d_model, 8u), grid_y), dim3(256), 0, as_stream(stream)>>>(
            h, ids, weights, union_ids, union_count, w, y, p);
        return last_launch("qw4_nvfp4_moe_down_r1");
    }
    q4::qw4_nvfp4_moe_down<<<dim3(q4::qw4_ceil_div(p.d_model, 4u), grid_y), dim3(128), 0, as_stream(stream)>>>(
        h, ids, weights, union_ids, union_count, w, y, p);
    return last_launch("qw4_nvfp4_moe_down");
}

} // namespace stator::qwen4::nvfp4::detail
