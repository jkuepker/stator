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
// every row is bit-identical to a 1-row call (rows-exact). v0.8.0: qw4_nvfp4_gemv<16> serves 9..16-row slices of the
// GEMV with the identical per-row sequence (rows-exact against R = 1 for every K).
//
// Experts (same rounding points as qw4_fp8b128_moe_exact.cu, contract §7):
//   g = rA(s_g * Wg . x), u = rA(s_u * Wu . x), h = rA(rA(silu(g)) * u), y_e = rA(rA(s_d * Wd . h) * w_k).

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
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

inline constexpr uint32_t kQw4Nvfp4SmemMaxVec = 2048u; // 32 KiB (<= 48 KiB default dynamic SMEM limit)

__host__ __device__ __forceinline__ uint32_t qw4n_smem_cap_vecs(uint32_t rows, uint32_t K) {
    const uint32_t kv = K >> 3;
    if (kv == 0u || kv > kQw4Nvfp4SmemMaxVec) {
        return 0u;
    }
    const uint32_t total = rows * kv;
    return total < kQw4Nvfp4SmemMaxVec ? total : kQw4Nvfp4SmemMaxVec;
}

// v0.8.0 16-row GEMV slice (rows > 8). Its activation cache needs up to 16 * K * 2 bytes (64 KiB at K = 2048), so the
// host requests 64 KiB opt-in dynamic SMEM once per device and passes either the full R * K * 2 bytes or 0. The
// device side never assumes a cap: it compares the need against the launch's actual `%dynamic_smem_size`, so a
// refused opt-in (or K > 2048) cleanly selects the `__ldg` path. Both paths feed the same values to the same
// ascending-kb fmaf chain, so the choice never changes a bit (rows-exact for every K).
inline constexpr uint32_t kQw4Nvfp4Gemv16Rows = 16u;

__device__ __forceinline__ uint32_t qw4n_dynamic_smem_bytes() {
    uint32_t v;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(v));
    return v;
}

template <uint32_t MAX_R>
__device__ __forceinline__ bool qw4n_gemv_use_smem(uint32_t R, uint32_t K) {
    if (MAX_R > QW4_MAX_ROWS) { // compile-time constant per instantiation
        const uint64_t need = uint64_t(R) * uint64_t(K >> 3) * uint64_t(sizeof(uint4));
        return need > 0u && need <= uint64_t(qw4n_dynamic_smem_bytes());
    }
    const uint32_t smem_cap = qw4n_smem_cap_vecs(R, K); // unchanged R <= 8 behaviour (32 KiB cap)
    return (smem_cap > 0u) && (R * (K >> 3) <= smem_cap);
}

__device__ __forceinline__ void qw4n_smem_load_row(uint4* dst, const uint16_t* xr, uint32_t kv) {
    if ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
            dst[i] = __ldg(&x4[i]);
        }
    } else {
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr);
        for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
            const uint64_t o = uint64_t(i) * 4u;
            dst[i] = make_uint4(__ldg(&x32[o]), __ldg(&x32[o + 1u]), __ldg(&x32[o + 2u]), __ldg(&x32[o + 3u]));
        }
    }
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

// Scalar R == 1 64-col dot product fallback (when K % 256 != 0 or wrow is not 4B aligned), optional SMEM x cache.
__device__ __forceinline__ float qw4n_dot_r1(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                             const uint4* sx, bool use_smem, uint32_t K, uint32_t lane) {
    const uint32_t  nkb = K >> 6;
    const uint32_t  gl  = lane >> 3;
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sx);
    float           acc = 0.0f;
#pragma unroll 2
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t b  = __ldg(&wrow[uint64_t(kb) * 32u + lane]);
        const float    sb = qw4_e4m3_to_f32(__ldg(&sbrow[uint64_t(kb) * 4u + gl]));
        const float    w0 = __fmul_rn(qw4n_e2m1_to_f32(b & 0xFu), sb);
        const float    w1 = __fmul_rn(qw4n_e2m1_to_f32(b >> 4), sb);
        const uint32_t xq = use_smem ? s32[uint64_t(kb) * 32u + lane]
                                     : __ldg(reinterpret_cast<const uint32_t*>(x + uint64_t(kb) * 64u + lane * 2u));
        acc = fmaf(w0, __uint_as_float(xq << 16), acc);
        acc = fmaf(w1, __uint_as_float(xq & 0xFFFF0000u), acc);
    }
    return qw4_warp_sum(acc);
}

// Fast coalesced compact-row vectorized dot product (n_act in 1..MAX_R) with cooperative SMEM activation caching
// and SM121 HW FP4/FP8 PTX dequant. Identical ascending kb + j = 0..7 + qw4_warp_sum order => 0-bit G0 parity.
template <uint32_t MAX_R>
__device__ __forceinline__ void qw4n_dot_compact_vec(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                                     const uint64_t* xoff, const uint4* sx, bool use_smem, uint32_t K,
                                                     uint32_t n_act, uint32_t lane, float* acc) {
    if (n_act == 1u) {
        const uint16_t* x0  = x + xoff[0];
        const bool      x16 = (reinterpret_cast<uintptr_t>(x0) & 15u) == 0u;
        acc[0]              = qw4n_dot_r1_vec(wrow, sbrow, x0, sx, use_smem, x16, K, lane);
        return;
    }
    const uint32_t  kv  = K >> 3;
    const uint32_t  nkb = K >> 8;
    const uint32_t  gl  = lane >> 1;
    const uint32_t* w4  = reinterpret_cast<const uint32_t*>(wrow);
    if (use_smem) {
        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const uint32_t wpack   = __ldg(&w4[uint64_t(kb) * 32u + lane]);
            const uint8_t  sb_byte = __ldg(&sbrow[uint64_t(kb) * 16u + gl]);
            float          wf[8];
            qw4n_dequant8(wpack, sb_byte, wf);
            const uint32_t sc = kb * 32u + lane;
#pragma unroll
            for (uint32_t a = 0u; a < MAX_R; ++a) {
                if (a < n_act) { // block-uniform
                    float xf[8];
                    qw4_unpack8(sx[uint64_t(a) * kv + sc], xf);
                    float v = acc[a];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        v = fmaf(wf[j], xf[j], v);
                    }
                    acc[a] = v;
                }
            }
        }
    } else {
        uint32_t x16_mask = 0u;
#pragma unroll
        for (uint32_t a = 0u; a < MAX_R; ++a) {
            if (a < n_act && ((reinterpret_cast<uintptr_t>(x + xoff[a]) & 15u) == 0u)) {
                x16_mask |= (1u << a);
            }
        }
        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const uint32_t wpack   = __ldg(&w4[uint64_t(kb) * 32u + lane]);
            const uint8_t  sb_byte = __ldg(&sbrow[uint64_t(kb) * 16u + gl]);
            float          wf[8];
            qw4n_dequant8(wpack, sb_byte, wf);
#pragma unroll
            for (uint32_t a = 0u; a < MAX_R; ++a) {
                if (a < n_act) { // block-uniform
                    const uint4 xq =
                        qw4n_load_x8(x + xoff[a] + uint64_t(kb) * 256u, ((x16_mask >> a) & 1u) != 0u, lane);
                    float xf[8];
                    qw4_unpack8(xq, xf);
                    float v = acc[a];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        v = fmaf(wf[j], xf[j], v);
                    }
                    acc[a] = v;
                }
            }
        }
    }
#pragma unroll
    for (uint32_t a = 0u; a < MAX_R; ++a) {
        if (a < n_act) { // block-uniform: all 32 lanes join the butterfly
            acc[a] = qw4_warp_sum(acc[a]);
        }
    }
}

// Compact-row 64-col fallback dot product (when K % 256 != 0 or wrow is not 4B aligned), optional SMEM x cache.
template <uint32_t MAX_R>
__device__ __forceinline__ void qw4n_dot_compact_scalar(const uint8_t* wrow, const uint8_t* sbrow, const uint16_t* x,
                                                        const uint64_t* xoff, const uint4* sx, bool use_smem,
                                                        uint32_t K, uint32_t n_act, uint32_t lane, float* acc) {
    if (n_act == 1u) {
        acc[0] = qw4n_dot_r1(wrow, sbrow, x + xoff[0], sx, use_smem, K, lane);
        return;
    }
    const uint32_t kv  = K >> 3;
    const uint32_t nkb = K >> 6;
    const uint32_t gl  = lane >> 3;
#pragma unroll 2
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t b  = __ldg(&wrow[uint64_t(kb) * 32u + lane]);
        const float    sb = qw4_e4m3_to_f32(__ldg(&sbrow[uint64_t(kb) * 4u + gl]));
        const float    w0 = __fmul_rn(qw4n_e2m1_to_f32(b & 0xFu), sb); // exact
        const float    w1 = __fmul_rn(qw4n_e2m1_to_f32(b >> 4), sb);   // exact
#pragma unroll
        for (uint32_t a = 0u; a < MAX_R; ++a) {
            if (a < n_act) { // block-uniform
                const uint32_t xq =
                    use_smem ? reinterpret_cast<const uint32_t*>(sx + uint64_t(a) * kv)[uint64_t(kb) * 32u + lane]
                             : __ldg(reinterpret_cast<const uint32_t*>(x + xoff[a] + uint64_t(kb) * 64u + lane * 2u));
                acc[a] = fmaf(w0, __uint_as_float(xq << 16), acc[a]);
                acc[a] = fmaf(w1, __uint_as_float(xq & 0xFFFF0000u), acc[a]);
            }
        }
    }
#pragma unroll
    for (uint32_t a = 0u; a < MAX_R; ++a) {
        if (a < n_act) { // block-uniform: all 32 lanes join the butterfly
            acc[a] = qw4_warp_sum(acc[a]);
        }
    }
}

// Single-row fused gate+up vectorized dot product (2-way kb unroll, optional SMEM x cache, exact kb + j=0..7 order).
__device__ __forceinline__ void qw4n_dot_gate_up_r1_vec(const uint8_t* wgate_r, const uint8_t* sbgate_r,
                                                        const uint8_t* wup_r, const uint8_t* sbup_r, const uint16_t* x,
                                                        const uint4* sx, bool use_smem, bool x16, uint32_t d_model,
                                                        uint32_t lane, float& ag_out, float& au_out) {
    const uint32_t  nkb = d_model >> 8;
    const uint32_t  gl  = lane >> 1;
    const uint32_t* wg4 = reinterpret_cast<const uint32_t*>(wgate_r);
    const uint32_t* wu4 = reinterpret_cast<const uint32_t*>(wup_r);
    float           ag  = 0.0f;
    float           au  = 0.0f;
    uint32_t        kb  = 0u;
    for (; kb + 1u < nkb; kb += 2u) {
        const uint4 xq0 = use_smem ? sx[kb * 32u + lane] : qw4n_load_x8(x + uint64_t(kb) * 256u, x16, lane);
        const uint4 xq1 =
            use_smem ? sx[(kb + 1u) * 32u + lane] : qw4n_load_x8(x + uint64_t(kb + 1u) * 256u, x16, lane);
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
        const uint4    xq  = use_smem ? sx[kb * 32u + lane] : qw4n_load_x8(x + uint64_t(kb) * 256u, x16, lane);
        const uint32_t wg  = __ldg(&wg4[uint64_t(kb) * 32u + lane]);
        const uint8_t  sbg = __ldg(&sbgate_r[uint64_t(kb) * 16u + gl]);
        const uint32_t wu  = __ldg(&wu4[uint64_t(kb) * 32u + lane]);
        const uint8_t  sbu = __ldg(&sbup_r[uint64_t(kb) * 16u + gl]);
        float          xf[8], wf[8];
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
    ag_out = qw4_warp_sum(ag);
    au_out = qw4_warp_sum(au);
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
// Grid: ceil(N / 8) x 256 threads (8 warps/block, cooperative dynamic SMEM x cache up to 32 KiB), rows = 2..8;
// MAX_R = 16 (rows 9..16): SMEM x cache when the launch's dynamic SMEM holds R * K * 2 bytes (opt-in 64 KiB).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t MAX_R>
__global__ void qw4_nvfp4_gemv(const uint16_t* x, const uint8_t* w, const uint8_t* sbk, const float* st, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxGemvP p) {
    extern __shared__ uint4 sx[];

    const uint32_t R        = qw4_minu(p.rows, MAX_R);
    const uint32_t kv       = p.k >> 3;
    const bool     use_smem = qw4n_gemv_use_smem<MAX_R>(R, p.k);
    if (use_smem) {
        for (uint32_t r = 0u; r < R; ++r) {
            qw4n_smem_load_row(sx + uint64_t(r) * kv, x + uint64_t(r) * p.x_stride, kv);
        }
        __syncthreads();
    }

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    uint64_t xoff[MAX_R];
    float    acc[MAX_R];
#pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        xoff[r] = uint64_t(r) * p.x_stride;
        acc[r]  = 0.0f;
    }
    const uint8_t* wrow  = w + uint64_t(n) * (p.k >> 1);
    const uint8_t* sbrow = sbk + uint64_t(n) * (p.k >> 4);
    if (qw4n_can_vec(wrow, p.k)) {
        qw4n_dot_compact_vec<MAX_R>(wrow, sbrow, x, xoff, sx, use_smem, p.k, R, lane, acc);
    } else {
        qw4n_dot_compact_scalar<MAX_R>(wrow, sbrow, x, xoff, sx, use_smem, p.k, R, lane, acc);
    }
    const float ts = (p.has_tensor_ptr != 0u) ? st[0] : p.tensor_scale;
    __shared__ float ep_acc[8][MAX_R];
    if (lane == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < MAX_R; ++r) {
            if (r < R) {
                ep_acc[sg][r] = acc[r];
            }
        }
#pragma unroll 1
        for (uint32_t r = 0u; r < R; ++r) {
            qw4n_store_gemv_row(n, r, __fmul_rn(ep_acc[sg][r], ts), y, hc_x, hc_inj, p);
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
                               : qw4n_dot_r1(wrow, sbrow, x, sx, use_smem, p.k, lane);
    if (lane == 0u) {
        const float ts = (p.has_tensor_ptr != 0u) ? st[0] : p.tensor_scale;
        qw4n_store_gemv_row(n, 0u, __fmul_rn(acc, ts), y, hc_x, hc_inj, p);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_gate_up: h[r, s, n] = rA(rA(silu(g)) * u) for every row r selecting union expert e (R = 2..8).
// Grid: (ceil(I / 8), R * k) x 256 threads; cooperative dynamic SMEM x cache for active rows + fused gate/up pass.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t MAX_R>
__global__ void qw4_nvfp4_moe_gate_up(const uint16_t* x, const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* h, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t e = union_ids[blockIdx.y];
    if (e < 0 || uint32_t(e) >= p.n_experts) {
        return; // block-uniform
    }
    const uint32_t R = qw4_minu(p.rows, MAX_R);
    const uint32_t K = qw4_minu(p.top_k, 16u);

    __shared__ struct {
        uint64_t xoff[MAX_R];
        uint32_t act_r[MAX_R];
        uint32_t act_slot[MAX_R];
        uint32_t n_act;
    } meta;
    if (threadIdx.x == 0u) {
        uint32_t slot[QW4_MAX_ROWS];
        const uint32_t mask = qw4n_rows_for_expert(ids, R, K, e, slot);
        uint32_t       cnt  = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (((mask >> r) & 1u) != 0u) {
                meta.act_r[cnt]    = r;
                meta.act_slot[cnt] = slot[r];
                meta.xoff[cnt]     = uint64_t(r) * p.x_stride;
                ++cnt;
            }
        }
        meta.n_act = cnt;
    }
    __syncthreads();

    const uint32_t n_act = meta.n_act;
    if (n_act == 0u) {
        return; // block-uniform
    }

    extern __shared__ uint4 sx[];
    const uint32_t kv       = p.d_model >> 3;
    const uint32_t smem_cap = qw4n_smem_cap_vecs(R, p.d_model);
    const bool     use_smem = (smem_cap > 0u) && (n_act * kv <= smem_cap);
    if (use_smem) {
        for (uint32_t a = 0u; a < n_act; ++a) {
            qw4n_smem_load_row(sx + uint64_t(a) * kv, x + meta.xoff[a], kv);
        }
        __syncthreads();
    }

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.d_ff) {
        return; // warp-uniform
    }

    float ag[MAX_R];
    float au[MAX_R];
#pragma unroll
    for (uint32_t a = 0u; a < MAX_R; ++a) {
        ag[a] = 0.0f;
        au[a] = 0.0f;
    }

    const uint64_t row      = uint64_t(e) * p.d_ff + n;
    const uint8_t* wgate_r  = w.w_gate + row * (p.d_model >> 1);
    const uint8_t* sbgate_r = w.sb_gate + row * (p.d_model >> 4);
    const uint8_t* wup_r    = w.w_up + row * (p.d_model >> 1);
    const uint8_t* sbup_r   = w.sb_up + row * (p.d_model >> 4);

    if (qw4n_can_vec(wgate_r, p.d_model) && qw4n_can_vec(wup_r, p.d_model)) {
        if (n_act == 1u) {
            const uint16_t* x0  = x + meta.xoff[0];
            const bool      x16 = (reinterpret_cast<uintptr_t>(x0) & 15u) == 0u;
            qw4n_dot_gate_up_r1_vec(wgate_r, sbgate_r, wup_r, sbup_r, x0, sx, use_smem, x16, p.d_model, lane, ag[0],
                                    au[0]);
        } else {
            const uint32_t  nkb = p.d_model >> 8;
            const uint32_t  gl  = lane >> 1;
            const uint32_t* wg4 = reinterpret_cast<const uint32_t*>(wgate_r);
            const uint32_t* wu4 = reinterpret_cast<const uint32_t*>(wup_r);
            uint32_t        x16_mask = 0u;
            if (!use_smem) {
#pragma unroll
                for (uint32_t a = 0u; a < MAX_R; ++a) {
                    if (a < n_act && ((reinterpret_cast<uintptr_t>(x + meta.xoff[a]) & 15u) == 0u)) {
                        x16_mask |= (1u << a);
                    }
                }
            }
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                const uint32_t wg  = __ldg(&wg4[uint64_t(kb) * 32u + lane]);
                const uint8_t  sbg = __ldg(&sbgate_r[uint64_t(kb) * 16u + gl]);
                const uint32_t wu  = __ldg(&wu4[uint64_t(kb) * 32u + lane]);
                const uint8_t  sbu = __ldg(&sbup_r[uint64_t(kb) * 16u + gl]);
                float          wfg[8];
                float          wfu[8];
                qw4n_dequant8(wg, sbg, wfg);
                qw4n_dequant8(wu, sbu, wfu);
                const uint32_t sc = kb * 32u + lane;
#pragma unroll
                for (uint32_t a = 0u; a < MAX_R; ++a) {
                    if (a < n_act) { // block-uniform
                        const uint4 xq = use_smem
                                             ? sx[uint64_t(a) * kv + sc]
                                             : qw4n_load_x8(x + meta.xoff[a] + uint64_t(kb) * 256u,
                                                            ((x16_mask >> a) & 1u) != 0u, lane);
                        float xf[8];
                        qw4_unpack8(xq, xf);
                        float vg = ag[a];
                        float vu = au[a];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            vg = fmaf(wfg[j], xf[j], vg);
                            vu = fmaf(wfu[j], xf[j], vu);
                        }
                        ag[a] = vg;
                        au[a] = vu;
                    }
                }
            }
#pragma unroll
            for (uint32_t a = 0u; a < MAX_R; ++a) {
                if (a < n_act) { // block-uniform
                    ag[a] = qw4_warp_sum(ag[a]);
                    au[a] = qw4_warp_sum(au[a]);
                }
            }
        }
    } else {
        if (qw4n_can_vec(wgate_r, p.d_model)) {
            qw4n_dot_compact_vec<MAX_R>(wgate_r, sbgate_r, x, meta.xoff, sx, use_smem, p.d_model, n_act, lane, ag);
        } else {
            qw4n_dot_compact_scalar<MAX_R>(wgate_r, sbgate_r, x, meta.xoff, sx, use_smem, p.d_model, n_act, lane, ag);
        }
        if (qw4n_can_vec(wup_r, p.d_model)) {
            qw4n_dot_compact_vec<MAX_R>(wup_r, sbup_r, x, meta.xoff, sx, use_smem, p.d_model, n_act, lane, au);
        } else {
            qw4n_dot_compact_scalar<MAX_R>(wup_r, sbup_r, x, meta.xoff, sx, use_smem, p.d_model, n_act, lane, au);
        }
    }

    if (lane == 0u) {
        const float stg = w.st_gate[e];
        const float stu = w.st_up[e];
#pragma unroll
        for (uint32_t a = 0u; a < MAX_R; ++a) {
            if (a < n_act) {
                const float g  = qw4_rA(__fmul_rn(ag[a], stg));
                const float u  = qw4_rA(__fmul_rn(au[a], stu));
                const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
                h[(uint64_t(meta.act_r[a]) * K + meta.act_slot[a]) * p.d_ff + n] = qw4_f2bf(hv);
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
        qw4n_dot_gate_up_r1_vec(wgate_r, sbgate_r, wup_r, sbup_r, x, sx, use_smem, x16, p.d_model, lane, ag, au);
    } else {
        ag = qw4n_can_vec(wgate_r, p.d_model)
                 ? qw4n_dot_r1_vec(wgate_r, sbgate_r, x, sx, use_smem, x16, p.d_model, lane)
                 : qw4n_dot_r1(wgate_r, sbgate_r, x, sx, use_smem, p.d_model, lane);
        au = qw4n_can_vec(wup_r, p.d_model)
                 ? qw4n_dot_r1_vec(wup_r, sbup_r, x, sx, use_smem, x16, p.d_model, lane)
                 : qw4n_dot_r1(wup_r, sbup_r, x, sx, use_smem, p.d_model, lane);
    }

    if (lane == 0u) {
        const float g  = qw4_rA(__fmul_rn(ag, w.st_gate[e]));
        const float u  = qw4_rA(__fmul_rn(au, w.st_up[e]));
        const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
        h[uint64_t(slot) * p.d_ff + n] = qw4_f2bf(hv);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_down: y[r, s, n] = rA(rA(s_d * Wd_e . h[r, s]) * w[r, s]) for every row r selecting e (R = 2..8).
// Grid: (ceil(D / 8), R * k) x 256 threads; cooperative dynamic SMEM h cache for active rows.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t MAX_R>
__global__ void qw4_nvfp4_moe_down(const uint16_t* hsrc, const int32_t* ids, const uint16_t* wts, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* y, Qw4NvxExpert p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t e = union_ids[blockIdx.y];
    if (e < 0 || uint32_t(e) >= p.n_experts) {
        return; // block-uniform
    }
    const uint32_t R = qw4_minu(p.rows, MAX_R);
    const uint32_t K = qw4_minu(p.top_k, 16u);

    __shared__ struct {
        uint64_t xoff[MAX_R];
        uint32_t act_r[MAX_R];
        uint32_t act_slot[MAX_R];
        uint32_t n_act;
    } meta;
    if (threadIdx.x == 0u) {
        uint32_t       slot[QW4_MAX_ROWS];
        const uint32_t mask = qw4n_rows_for_expert(ids, R, K, e, slot);
        uint32_t       cnt  = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (((mask >> r) & 1u) != 0u) {
                meta.act_r[cnt]    = r;
                meta.act_slot[cnt] = slot[r];
                meta.xoff[cnt]     = (uint64_t(r) * K + slot[r]) * p.d_ff;
                ++cnt;
            }
        }
        meta.n_act = cnt;
    }
    __syncthreads();

    const uint32_t n_act = meta.n_act;
    if (n_act == 0u) {
        return; // block-uniform
    }

    extern __shared__ uint4 sx[];
    const uint32_t kv       = p.d_ff >> 3;
    const uint32_t smem_cap = qw4n_smem_cap_vecs(R, p.d_ff);
    const bool     use_smem = (smem_cap > 0u) && (n_act * kv <= smem_cap);
    if (use_smem) {
        for (uint32_t a = 0u; a < n_act; ++a) {
            qw4n_smem_load_row(sx + uint64_t(a) * kv, hsrc + meta.xoff[a], kv);
        }
        __syncthreads();
    }

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.d_model) {
        return; // warp-uniform
    }

    float acc[MAX_R];
#pragma unroll
    for (uint32_t a = 0u; a < MAX_R; ++a) {
        acc[a] = 0.0f;
    }
    const uint64_t row      = uint64_t(e) * p.d_model + n;
    const uint8_t* wdown_r  = w.w_down + row * (p.d_ff >> 1);
    const uint8_t* sbdown_r = w.sb_down + row * (p.d_ff >> 4);
    if (qw4n_can_vec(wdown_r, p.d_ff)) {
        qw4n_dot_compact_vec<MAX_R>(wdown_r, sbdown_r, hsrc, meta.xoff, sx, use_smem, p.d_ff, n_act, lane, acc);
    } else {
        qw4n_dot_compact_scalar<MAX_R>(wdown_r, sbdown_r, hsrc, meta.xoff, sx, use_smem, p.d_ff, n_act, lane, acc);
    }
    if (lane == 0u) {
        const float sdn = w.st_down[e];
#pragma unroll
        for (uint32_t a = 0u; a < MAX_R; ++a) {
            if (a < n_act) {
                const uint64_t p_idx = uint64_t(meta.act_r[a]) * K + meta.act_slot[a];
                const float    wk    = qw4_bf2f(wts[p_idx]);
                const float    d     = qw4_rA(__fmul_rn(acc[a], sdn));
                y[p_idx * p.d_model + n] = qw4_f2bf(__fmul_rn(d, wk));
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
                                  : qw4n_dot_r1(wdown_r, sbdown_r, h_slot, sx, use_smem, p.d_ff, lane);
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

static_assert(q4::kQw4Nvfp4Gemv16Rows == kNvfp4GemvMaxRows, "16-row GEMV slice must match the dispatch slice");

// Effective dynamic-SMEM cap (bytes) of qw4_nvfp4_gemv<16> on the current device. The 64 KiB opt-in is requested once
// per device (idempotent, thread-safe: racing first calls perform the same attribute set); the cap is then re-read via
// cudaFuncGetAttributes so a refused opt-in yields the default limit minus the kernel's static SMEM, and a launch is
// never sized beyond what the driver accepts. 0 => always the `__ldg` path.
//
// CUDA Graph safety: once armed, the cap is a lock-free atomic load after cudaGetDevice (both capture-safe). The
// attribute calls themselves are NOT legal while `stream` is capturing (they would invalidate the capture with
// cudaErrorStreamCaptureUnsupported), so a cold call on a capturing stream returns 0 (bit-identical `__ldg` path)
// WITHOUT caching, and a later uncaptured call (any nvfp4_gemv_exact launch, nvfp4_moe_mma, nvfp4_dense_gemm_w4a8 or
// prewarm_gemv16_smem) arms it.
constexpr uint32_t kGemv16SmemOptIn = 65536u; // 16 rows * 2048 cols * 2 B
constexpr int      kMaxCachedDevs   = 16;

std::atomic<uint32_t> g_gemv16_cap_plus_one[kMaxCachedDevs]{}; // 0 = not armed, else cap + 1

uint32_t gemv16_dyn_smem_cap(cudaStream_t stream) noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return 0u;
    }
    if (dev < kMaxCachedDevs) {
        const uint32_t cached = g_gemv16_cap_plus_one[dev].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached - 1u;
        }
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t       ce     = cudaStreamIsCapturing(stream, &cap_st);
    if (ce != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
        }
        return 0u; // cold + capturing (or unknown): no attribute calls, no caching
    }
    if (cudaFuncSetAttribute(q4::qw4_nvfp4_gemv<q4::kQw4Nvfp4Gemv16Rows>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kGemv16SmemOptIn)) != cudaSuccess) {
        (void)cudaGetLastError(); // refused (e.g. < 64 KiB opt-in SMEM): keep the default limit
    }
    cudaFuncAttributes fa{};
    uint32_t           cap = 0u;
    if (cudaFuncGetAttributes(&fa, q4::qw4_nvfp4_gemv<q4::kQw4Nvfp4Gemv16Rows>) == cudaSuccess) {
        cap = fa.maxDynamicSharedSizeBytes > 0 ? static_cast<uint32_t>(fa.maxDynamicSharedSizeBytes) : 0u;
    } else {
        (void)cudaGetLastError();
    }
    cap = cap < kGemv16SmemOptIn ? cap : kGemv16SmemOptIn;
    if (dev < kMaxCachedDevs) {
        g_gemv16_cap_plus_one[dev].store(cap + 1u, std::memory_order_release);
    }
    return cap;
}

} // namespace

void prewarm_gemv16_smem(void* stream) noexcept {
    (void)gemv16_dyn_smem_cap(as_stream(stream));
}

void reset_gemv16_smem_cache_for_test() noexcept {
    for (auto& c : g_gemv16_cap_plus_one) {
        c.store(0u, std::memory_order_release);
    }
}

bool gemv16_smem_cap_cached(uint32_t* cap) noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxCachedDevs) {
        (void)cudaGetLastError();
        return false;
    }
    const uint32_t c = g_gemv16_cap_plus_one[dev].load(std::memory_order_acquire);
    if (c != 0u && cap != nullptr) {
        *cap = c - 1u;
    }
    return c != 0u;
}

Status launch_nvfp4_gemv(void* stream, const Qw4Nvfp4GemvParams& p, const uint16_t* x, const uint8_t* w,
                         const uint8_t* s_block, const float* s_tensor, void* y, uint16_t* hc_x,
                         const uint16_t* hc_inj) {
    const uint32_t R = q4::qw4_minu(p.rows, kNvfp4GemvMaxRows);
    const dim3     grid(q4::qw4_ceil_div(p.n, 8u));
    // Arm (or read) the 16-row SMEM cap on every launch: uncaptured decode / prefill calls arm it before any 16-row
    // slice gets captured into a CUDA Graph; when armed this is cudaGetDevice + one atomic load.
    const uint32_t smem16_cap = gemv16_dyn_smem_cap(as_stream(stream));
    if (R == 1u) {
        q4::qw4_nvfp4_gemv_r1<<<grid, dim3(256), 0, as_stream(stream)>>>(x, w, s_block, s_tensor, y, hc_x, hc_inj, p);
        return last_launch("qw4_nvfp4_gemv_r1");
    }
    const uint64_t total_vecs = uint64_t(R) * uint64_t(p.k >> 3);
    if (R > QW4_MAX_ROWS) {
        // rows 9..16: one 16-row slice. SMEM x cache iff R * K * 2 bytes fit the opt-in cap, else `__ldg` (same bits).
        const uint64_t need = total_vecs * uint64_t(sizeof(uint4));
        const size_t   smem = (need > 0u && need <= uint64_t(smem16_cap)) ? size_t(need) : 0u;
        q4::qw4_nvfp4_gemv<q4::kQw4Nvfp4Gemv16Rows><<<grid, dim3(256), smem, as_stream(stream)>>>(
            x, w, s_block, s_tensor, y, hc_x, hc_inj, p);
        return last_launch("qw4_nvfp4_gemv<16>");
    }
    const size_t   smem_bytes =
        (total_vecs > 0u && total_vecs <= q4::kQw4Nvfp4SmemMaxVec) ? size_t(total_vecs) * sizeof(uint4) : 0u;
    if (R <= 2u) {
        q4::qw4_nvfp4_gemv<2u><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(x, w, s_block, s_tensor, y, hc_x,
                                                                                   hc_inj, p);
    } else if (R <= 4u) {
        q4::qw4_nvfp4_gemv<4u><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(x, w, s_block, s_tensor, y, hc_x,
                                                                                   hc_inj, p);
    } else {
        q4::qw4_nvfp4_gemv<QW4_MAX_ROWS><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(
            x, w, s_block, s_tensor, y, hc_x, hc_inj, p);
    }
    return last_launch("qw4_nvfp4_gemv");
}

Status launch_nvfp4_moe_gate_up(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* x,
                                const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                                const Nvfp4ExpertPtrs& w, uint16_t* h) {
    const uint32_t R = q4::qw4_minu(p.rows, QW4_MAX_ROWS);
    const dim3     grid(q4::qw4_ceil_div(p.d_ff, 8u), grid_y);
    if (R == 1u) {
        q4::qw4_nvfp4_moe_gate_up_r1<<<grid, dim3(256), 0, as_stream(stream)>>>(x, ids, union_ids, union_count, w, h,
                                                                                p);
        return last_launch("qw4_nvfp4_moe_gate_up_r1");
    }
    const size_t smem_bytes = size_t(q4::qw4n_smem_cap_vecs(R, p.d_model)) * sizeof(uint4);
    if (R <= 2u) {
        q4::qw4_nvfp4_moe_gate_up<2u><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(
            x, ids, union_ids, union_count, w, h, p);
    } else if (R <= 4u) {
        q4::qw4_nvfp4_moe_gate_up<4u><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(
            x, ids, union_ids, union_count, w, h, p);
    } else {
        q4::qw4_nvfp4_moe_gate_up<QW4_MAX_ROWS><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(
            x, ids, union_ids, union_count, w, h, p);
    }
    return last_launch("qw4_nvfp4_moe_gate_up");
}

Status launch_nvfp4_moe_down(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* h,
                             const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                             const uint32_t* union_count, const Nvfp4ExpertPtrs& w, uint16_t* y) {
    const uint32_t R = q4::qw4_minu(p.rows, QW4_MAX_ROWS);
    const dim3     grid(q4::qw4_ceil_div(p.d_model, 8u), grid_y);
    if (R == 1u) {
        q4::qw4_nvfp4_moe_down_r1<<<grid, dim3(256), 0, as_stream(stream)>>>(h, ids, weights, union_ids, union_count, w,
                                                                             y, p);
        return last_launch("qw4_nvfp4_moe_down_r1");
    }
    const size_t smem_bytes = size_t(q4::qw4n_smem_cap_vecs(R, p.d_ff)) * sizeof(uint4);
    if (R <= 2u) {
        q4::qw4_nvfp4_moe_down<2u><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(
            h, ids, weights, union_ids, union_count, w, y, p);
    } else if (R <= 4u) {
        q4::qw4_nvfp4_moe_down<4u><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(
            h, ids, weights, union_ids, union_count, w, y, p);
    } else {
        q4::qw4_nvfp4_moe_down<QW4_MAX_ROWS><<<grid, dim3(256), smem_bytes, as_stream(stream)>>>(
            h, ids, weights, union_ids, union_count, w, y, p);
    }
    return last_launch("qw4_nvfp4_moe_down");
}

} // namespace stator::qwen4::nvfp4::detail
