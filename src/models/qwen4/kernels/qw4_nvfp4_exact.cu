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
//
// v0.9.0 vec16 (STATOR_NO_V09_NVFP4_VEC16 rollback; selected in qw4_nvfp4_dispatch.cpp): qw4_nvfp4_gemv_v16
// (standalone + 1..4-partition multi-GEMV), qw4_nvfp4_swiglu_v16 (fused shared gate + up + SwiGLU),
// qw4_nvfp4_moe_{gate_up,down}_v16, all built on one engine (qw4n_v16_body / qw4n_v16_reduce): 32-element chunks
// (`__ldcs` uint4 E2M1 + uint16_t E4M3 pair, one cvt.rn.f16x2.e4m3x2), two accumulators (chunk elements 0..15 /
// 16..31), L = nvfp4_v16_lanes(n, k) lanes per output row, FP32 / BF16 SMEM or `__ldg` activations. Row t of every
// R-row launch is BITWISE identical to a 1-row launch (the sequence depends only on (n, k, lane)).
//
// v0.11.0: (a) 9..16-row GEMV / fused SwiGLU launches run as <= 8-row `<8, true>` passes (32 KiB staging at K = 2048,
// 16 / 32 FP32 accumulators, no per-row predicates; STATOR_NO_V11_B16_GEMV=1 -> one `<16, false>` launch, same bits);
// SMEM-mode row offsets are 32-bit `a * rs` (no 64-bit per-row offset registers). (b) rows == 1 routed experts without
// moe_union (union_count == nullptr: block y = slot y) and L = 8 lanes for the 16-chunk routed down projection at
// d_model >= 1024 (STATOR_NO_V11_R1_MOE_TUNING=1 -> v0.10.0).
//
// v0.12.0: (a) 9..16-row GEMV / fused SwiGLU read every weight chunk ONCE (qw4_nvfp4_gemv_v16_b16 /
// qw4_nvfp4_swiglu_v16_b16: chunk-tiled <= 32 KiB BF16 staging, L <= 64; STATOR_NO_V12_B16_SINGLE_READ=1 -> v0.11.0
// passes, same bits). (b) routed gate_up at I = 512 / D = 2048 uses 32 lanes instead of 64 (two chunks per lane, no
// cross-warp reduction; STATOR_NO_V12_MOE_GU_L32=1 -> 64 lanes). Rows-exact either way.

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

// ===============================================================================================================
// v0.9.0 vec16 exact engine (shared by qw4_nvfp4_gemv_v16 [standalone + multi], qw4_nvfp4_swiglu_v16 and
// qw4_nvfp4_moe_{gate_up,down}_v16, so every caller runs the identical per-row sequence).
//
// Chunk c of a row = elements [32 c, 32 c + 32): w16[c] (uint4, little-endian: q.x nibbles 0..7 = elements 0..7, low
// nibble = even k, ..., q.w = elements 24..31) and sb2[c] (uint16_t: low byte = scale of elements 0..15 = s_block
// byte 2 c, high byte = elements 16..31 = byte 2 c + 1). Lane li of an L-lane row group owns chunks c = li, li + L, ...
// (ascending; the last pass may be partial: lanes past K / 32 own nothing). Per chunk and row:
//   acc0 = fmaf(w[j], x[j], acc0), j = 0..15;  acc1 = fmaf(w[j], x[j], acc1), j = 16..31
// then v = __fadd_rn(acc0, acc1), the L-lane xor tree (offsets L/2..1; L > 32: qw4_warp_sum + ascending per-warp
// SMEM sum). Nothing in that sequence depends on R, on the activation source or on the partition / block layout.
// ===============================================================================================================
inline constexpr uint32_t kQw4V16XF32       = 0u;      // activations staged in SMEM as FP32 (swizzled float4)
inline constexpr uint32_t kQw4V16XBF16      = 1u;      // activations staged in SMEM as BF16 (swizzled uint4)
inline constexpr uint32_t kQw4V16XGlb       = 2u;      // activations read from global memory (`__ldg`)
inline constexpr uint32_t kQw4V16Threads    = 256u;    // == nvfp4::detail::kNvfp4V16Threads
inline constexpr uint32_t kQw4V16Warps      = kQw4V16Threads / 32u;
inline constexpr uint32_t kQw4V16NoOptInMax = 32768u;  // staging bytes that never need the opt-in attribute

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// 8 packed E2M1 nibbles x broadcast FP16x2 scale (s2 = (s, s)) -> 8 exact FP32 weights (== qw4n_dequant8).
__device__ __forceinline__ void qw4n_v16_dq8_h2(uint32_t wpack, uint32_t s2, float* wf) {
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz); // E2M1 -0 -> +0
    uint32_t       h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(clean));
    uint32_t p0, p1, p2, p3; // e2m1 * e4m3 has <= 6 significant bits, |.| in [2^-10, 2688]: exact in FP16
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p0) : "r"(h0), "r"(s2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p1) : "r"(h1), "r"(s2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p2) : "r"(h2), "r"(s2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p3) : "r"(h3), "r"(s2));
    __half2 q0, q1, q2, q3;
    std::memcpy(&q0, &p0, sizeof(q0));
    std::memcpy(&q1, &p1, sizeof(q1));
    std::memcpy(&q2, &p2, sizeof(q2));
    std::memcpy(&q3, &p3, sizeof(q3));
    const float2 f0 = __half22float2(q0);
    const float2 f1 = __half22float2(q1);
    const float2 f2 = __half22float2(q2);
    const float2 f3 = __half22float2(q3);
    wf[0] = f0.x;
    wf[1] = f0.y;
    wf[2] = f1.x;
    wf[3] = f1.y;
    wf[4] = f2.x;
    wf[5] = f2.y;
    wf[6] = f3.x;
    wf[7] = f3.y;
}
#else
// Scalar reference (bit-identical to the SM120+ hardware path, P6): __fmul_rn(e2m1, e4m3), no warp shuffles.
__device__ __forceinline__ void qw4n_v16_dq8_scalar(uint32_t wpack, float sb, float* wf) {
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        wf[j] = __fmul_rn(qw4n_e2m1_to_f32((wpack >> (4u * j)) & 0xFu), sb);
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Activation sources & vec16 dot-product body (R = 1..16 rows-exact)

// One weight matrix row as seen by a lane: chunk c = w[c] (16 B) + sb[c] (2 scale bytes).
struct Qw4nV16Mat {
    const uint4*    w;
    const uint16_t* sb;
};

// Activation source of a block. Row a of the staged copy starts at float4 a * K / 4 (FP32) / uint4 a * K / 8 (BF16);
// the global row a starts at xg + xoff[a]. x16 bit a: global row a is 16-byte aligned (load width only).
struct Qw4nV16X {
    const float4*   sf;
    const uint4*    su;
    const uint16_t* xg;
    const uint64_t* xoff;
    uint32_t        k;
    uint32_t        x16;
};

// Swizzled staging slots (conflict-free 16-byte SMEM reads for 8 consecutive chunks):
//   FP32: float4 j (elements 4 j..4 j + 3) of chunk c at c * 8 + (j ^ (c & 7))
//   BF16: uint4  j (elements 8 j..8 j + 7) of chunk c at c * 4 + (j ^ ((c >> 1) & 3))
__device__ __forceinline__ uint32_t qw4n_v16_f32_slot(uint32_t c, uint32_t j) {
    return c * 8u + (j ^ (c & 7u));
}

__device__ __forceinline__ uint32_t qw4n_v16_bf16_slot(uint32_t c, uint32_t j) {
    return c * 4u + (j ^ ((c >> 1) & 3u));
}

// 8 activations (quarter q = elements 8 q..8 q + 7 of chunk c) of one row. SMEM modes: the row starts at 32-bit
// vector index `so` (a * K / 4 float4 | a * K / 8 uint4); global mode: at element offset `go` (64-bit).
template <uint32_t MODE>
__device__ __forceinline__ void qw4n_v16_x8(const Qw4nV16X& xc, uint64_t go, uint32_t so, uint32_t x16, uint32_t c,
                                            uint32_t q, float* xf) {
    if constexpr (MODE == kQw4V16XF32) {
        const float4* r  = xc.sf + so;
        const float4  lo = r[qw4n_v16_f32_slot(c, 2u * q)];
        const float4  hi = r[qw4n_v16_f32_slot(c, 2u * q + 1u)];
        xf[0]            = lo.x;
        xf[1]            = lo.y;
        xf[2]            = lo.z;
        xf[3]            = lo.w;
        xf[4]            = hi.x;
        xf[5]            = hi.y;
        xf[6]            = hi.z;
        xf[7]            = hi.w;
    } else if constexpr (MODE == kQw4V16XBF16) {
        qw4_unpack8(xc.su[so + qw4n_v16_bf16_slot(c, q)], xf);
    } else {
        const uint16_t* xr = xc.xg + go + uint64_t(c) * 32u + q * 8u;
        uint4           xq;
        if (x16 != 0u) {
            xq = __ldg(reinterpret_cast<const uint4*>(xr));
        } else {
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr); // rows are 4-byte aligned
            xq = make_uint4(__ldg(&x32[0]), __ldg(&x32[1]), __ldg(&x32[2]), __ldg(&x32[3]));
        }
        qw4_unpack8(xq, xf);
    }
}

// Per-lane partial sums of NM weight rows against the active rows (NR exact, or the first n_act of NR) over this
// lane's chunks; v[m][a] = acc0 + acc1. Zero-branch inner loop when EXACT (the `a < n_act` test is compile-time).
template <uint32_t NM, uint32_t NR, bool EXACT, uint32_t MODE>
__device__ __forceinline__ void qw4n_v16_body(const Qw4nV16Mat (&mats)[NM], const Qw4nV16X& xc, uint32_t n_act,
                                              uint32_t li, uint32_t L, float (&v)[NM][NR]) {
    const uint32_t nchunks = xc.k >> 5;
    // v0.11.0: SMEM row a starts at the 32-bit vector index a * rs (folded per use: no 64-bit per-row offsets, which
    // pinned 2 * NR registers); `go` (64-bit element offsets, arbitrary MoE rows) is only live in the global mode and
    // is the constant 0 (dead) in the SMEM modes.
    const uint32_t rs = (MODE == kQw4V16XF32) ? (xc.k >> 2) : (xc.k >> 3);
    uint64_t       go[NR];
    float          a0[NM][NR];
    float          a1[NM][NR];
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        go[a] = (MODE == kQw4V16XGlb && (EXACT || a < n_act)) ? xc.xoff[a] : 0ull;
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            a0[m][a] = 0.0f;
            a1[m][a] = 0.0f;
        }
    }
    // One chunk of every matrix in flight while the previous one is consumed.
    uint4    qn[NM];
    uint16_t sn[NM];
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
        qn[m] = make_uint4(0u, 0u, 0u, 0u);
        sn[m] = 0u;
        if (li < nchunks) {
            qn[m] = __ldcs(mats[m].w + li);
            sn[m] = __ldcs(mats[m].sb + li);
        }
    }
    for (uint32_t c = li; c < nchunks; c += L) {
        uint4    qc[NM];
        uint16_t sc[NM];
        const uint32_t cn = c + L;
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            qc[m] = qn[m];
            sc[m] = sn[m];
            if (cn < nchunks) {
                qn[m] = __ldcs(mats[m].w + cn);
                sn[m] = __ldcs(mats[m].sb + cn);
            }
        }
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            uint32_t hs;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(sc[m]));
            const uint32_t sb[2] = {(hs & 0x0000FFFFu) | (hs << 16), (hs >> 16) | (hs & 0xFFFF0000u)};
#else
            const float sb[2] = {qw4_e4m3_to_f32(uint32_t(sc[m]) & 0xFFu), qw4_e4m3_to_f32(uint32_t(sc[m]) >> 8)};
#endif
            const uint32_t qp[4] = {qc[m].x, qc[m].y, qc[m].z, qc[m].w};
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                float wf[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                qw4n_v16_dq8_h2(qp[q], sb[q >> 1], wf);
#else
                qw4n_v16_dq8_scalar(qp[q], sb[q >> 1], wf);
#endif
#pragma unroll
                for (uint32_t a = 0u; a < NR; ++a) {
                    if (EXACT || a < n_act) { // block-uniform
                        const uint32_t x16 = (xc.x16 >> a) & 1u;
                        float          xf[8];
                        qw4n_v16_x8<MODE>(xc, go[a], a * rs, x16, c, q, xf);
                        float s = (q < 2u) ? a0[m][a] : a1[m][a];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            s = fmaf(wf[j], xf[j], s);
                        }
                        if (q < 2u) {
                            a0[m][a] = s;
                        } else {
                            a1[m][a] = s;
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            v[m][a] = __fadd_rn(a0[m][a], a1[m][a]);
        }
    }
}

// Row-group reduction of v (L lanes per row; L block-uniform). Every lane of the group ends with the row total
// (L <= 32: xor tree offsets L/2..1; L > 32: qw4_warp_sum, then every thread sums its row's W = L / 32 warp partials
// in ascending warp order). `red` = __shared__ float[kQw4V16Warps * NM * NR]. MUST be called by every thread.
template <uint32_t NM, uint32_t NR, bool EXACT>
__device__ __forceinline__ void qw4n_v16_reduce(float (&v)[NM][NR], uint32_t n_act, uint32_t L, float* red) {
    if (L <= 32u) {
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                if (EXACT || a < n_act) { // block-uniform: all 32 lanes join every shuffle
                    float s = v[m][a];
                    for (uint32_t off = L >> 1; off != 0u; off >>= 1) {
                        s = __fadd_rn(s, __shfl_xor_sync(kQw4FullMask, s, off));
                    }
                    v[m][a] = s;
                }
            }
        }
        return;
    }
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            if (EXACT || a < n_act) {
                const float s = qw4_warp_sum(v[m][a]);
                if (lane == 0u) {
                    red[(warp * NM + m) * NR + a] = s;
                }
            }
        }
    }
    __syncthreads();
    const uint32_t W  = L >> 5;
    const uint32_t w0 = (threadIdx.x / L) * W;
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            if (EXACT || a < n_act) {
                float s = red[(w0 * NM + m) * NR + a];
                for (uint32_t w = 1u; w < W; ++w) {
                    s = __fadd_rn(s, red[((w0 + w) * NM + m) * NR + a]);
                }
                v[m][a] = s;
            }
        }
    }
}

// Per-lane body for the block's activation mode + row-group reduction.
template <uint32_t NM, uint32_t NR, bool EXACT>
__device__ __forceinline__ void qw4n_v16_dot(const Qw4nV16Mat (&mats)[NM], const Qw4nV16X& xc, uint32_t mode,
                                             uint32_t n_act, uint32_t li, uint32_t L, float (&v)[NM][NR],
                                             float* red) {
    if (mode == kQw4V16XF32) {
        qw4n_v16_body<NM, NR, EXACT, kQw4V16XF32>(mats, xc, n_act, li, L, v);
    } else if (mode == kQw4V16XBF16) {
        qw4n_v16_body<NM, NR, EXACT, kQw4V16XBF16>(mats, xc, n_act, li, L, v);
    } else {
        qw4n_v16_body<NM, NR, EXACT, kQw4V16XGlb>(mats, xc, n_act, li, L, v);
    }
    qw4n_v16_reduce<NM, NR, EXACT>(v, n_act, L, red);
}

// Stages n_rows activation rows (x + xoff[a], 4-byte aligned, k elements) into dynamic SMEM: FP32 (pre-converted,
// zero unpack ALU in the inner loop) when n_rows * k * 4 fits the launch's %dynamic_smem_size, else BF16 when
// n_rows * k * 2 fits, else nothing (global). `allow` and the result are block-uniform; staging ends with
// __syncthreads. xoff must already be visible to every thread. Returns the activation mode.
__device__ __forceinline__ uint32_t qw4n_v16_stage(uint4* smem, const uint16_t* x, const uint64_t* xoff,
                                                   uint32_t n_rows, uint32_t k, bool allow) {
    const uint64_t dyn  = qw4n_dynamic_smem_bytes();
    const uint64_t need = uint64_t(n_rows) * k * 2u; // BF16 bytes
    if (!allow || need > dyn) {
        return kQw4V16XGlb;
    }
    if (2u * need <= dyn) {
        float4*        d4  = reinterpret_cast<float4*>(smem);
        const uint32_t nf4 = k >> 2; // float4 per row
        for (uint32_t a = 0u; a < n_rows; ++a) {
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x + xoff[a]);
            float4*         dr  = d4 + a * nf4;
            for (uint32_t i = threadIdx.x; i < nf4; i += blockDim.x) {
                const uint32_t lo = __ldg(&x32[2u * i]);
                const uint32_t hi = __ldg(&x32[2u * i + 1u]);
                dr[qw4n_v16_f32_slot(i >> 3, i & 7u)] =
                    make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u),
                                __uint_as_float(hi << 16), __uint_as_float(hi & 0xFFFF0000u));
            }
        }
        __syncthreads();
        return kQw4V16XF32;
    }
    const uint32_t nu4 = k >> 3; // uint4 per row
    for (uint32_t a = 0u; a < n_rows; ++a) {
        const uint16_t* xr  = x + xoff[a];
        uint4*          dr  = smem + a * nu4;
        const bool      x16 = (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u;
        for (uint32_t i = threadIdx.x; i < nu4; i += blockDim.x) {
            uint4 xq;
            if (x16) {
                xq = __ldg(reinterpret_cast<const uint4*>(xr) + i);
            } else {
                const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr) + uint64_t(i) * 4u;
                xq = make_uint4(__ldg(&x32[0]), __ldg(&x32[1]), __ldg(&x32[2]), __ldg(&x32[3]));
            }
            dr[qw4n_v16_bf16_slot(i >> 2, i & 3u)] = xq;
        }
    }
    __syncthreads();
    return kQw4V16XBF16;
}

// Activation source + 16-byte alignment mask of the first n_rows rows.
template <uint32_t NR>
__device__ __forceinline__ Qw4nV16X qw4n_v16_xsrc(const uint4* smem, const uint16_t* x, const uint64_t* xoff,
                                                  uint32_t n_rows, uint32_t k) {
    Qw4nV16X xc;
    xc.sf   = reinterpret_cast<const float4*>(smem);
    xc.su   = smem;
    xc.xg   = x;
    xc.xoff = xoff;
    xc.k    = k;
    xc.x16  = 0u;
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        if (a < n_rows && ((reinterpret_cast<uintptr_t>(x + xoff[a]) & 15u) == 0u)) {
            xc.x16 |= 1u << a;
        }
    }
    return xc;
}

// Row of a vec16 row group: lanes L (power of two, 2..256), li = lane within the row, row index within the block.
__device__ __forceinline__ Qw4nV16Mat qw4n_v16_mat(const uint8_t* w, const uint8_t* sb, uint64_t row, uint32_t k) {
    Qw4nV16Mat m;
    m.w  = reinterpret_cast<const uint4*>(w + row * (k >> 1));      // 16-byte aligned (k % 64 == 0, w 16B aligned)
    m.sb = reinterpret_cast<const uint16_t*>(sb + row * (k >> 4)); // 2-byte aligned
    return m;
}

using Qw4NvxV16P    = ::stator::qwen4::nvfp4::detail::Qw4Nvfp4V16GemvParams;
using Qw4NvxV16Proj = ::stator::qwen4::nvfp4::detail::Qw4Nvfp4V16Proj;
using Qw4NvxV16S    = ::stator::qwen4::nvfp4::detail::Qw4Nvfp4V16SwigluParams;

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_gemv_v16: y_i[r, n] = rA(s_t,i * W_i[n, :] . x[r, :]) for 1..4 partitions sharing x (rows 1..16).
// Grid: sum_i ceil(n_i / (256 / L_i)) blocks x 256 threads; block b belongs to the partition whose blk_end range holds
// it and computes 256 / L_i output rows with L_i lanes each. NR rows exactly (EXACT) or 1..NR (general).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t NR, bool EXACT>
__global__ void qw4_nvfp4_gemv_v16(const uint16_t* x, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxV16P p) {
    extern __shared__ uint4 sx[];
    __shared__ uint64_t s_xoff[NR];
    __shared__ float    s_red[kQw4V16Warps * NR];

    Qw4NvxV16Proj pr   = p.proj[0];
    uint32_t      blk0 = 0u;
#pragma unroll
    for (uint32_t i = 1u; i < ::stator::qwen4::nvfp4::kNvfp4MultiMaxProj; ++i) {
        if (i < p.n_proj && blockIdx.x >= p.proj[i - 1u].blk_end) { // block-uniform
            blk0 = p.proj[i - 1u].blk_end;
            pr   = p.proj[i];
        }
    }
    const uint32_t R = EXACT ? NR : qw4_minu(p.rows, NR);
    if (threadIdx.x < NR) {
        s_xoff[threadIdx.x] = uint64_t(threadIdx.x) * p.x_stride;
    }
    __syncthreads();

    const uint32_t L    = pr.lanes;
    const uint32_t li   = threadIdx.x & (L - 1u);
    const uint32_t n    = (blockIdx.x - blk0) * (kQw4V16Threads / L) + threadIdx.x / L;
    const uint32_t nc   = qw4_minu(n, pr.n - 1u); // tail groups recompute the last row (never stored)
    const uint32_t mode = qw4n_v16_stage(sx, x, s_xoff, R, p.k, L <= 128u);
    const Qw4nV16X xc   = qw4n_v16_xsrc<NR>(sx, x, s_xoff, R, p.k);
    const Qw4nV16Mat mats[1] = {qw4n_v16_mat(pr.w, pr.s_block, nc, p.k)};
    float            v[1][NR];
    qw4n_v16_dot<1u, NR, EXACT>(mats, xc, mode, R, li, L, v, s_red);
    if (li == 0u && n < pr.n) {
        const float ts = (pr.s_tensor != nullptr) ? pr.s_tensor[0] : pr.tensor_scale;
        if (p.out_f32 != 0u) {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                if (EXACT || a < R) {
                    reinterpret_cast<float*>(pr.y)[uint64_t(a) * pr.y_stride + n] = __fmul_rn(v[0][a], ts);
                }
            }
        } else {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                if (EXACT || a < R) {
                    reinterpret_cast<uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n] =
                        qw4_f2bf(__fmul_rn(v[0][a], ts));
                }
            }
            if (p.hc_fuse != 0u) {
                // Work around ptxas 13.0.88 sm_121a uniform-ULEA bug: unrolled power-of-2 row offsets on
                // `hc_inj` emit `UMOV UR_hi, URZ; ULEA UR_lo, ...` without `ULEA.HI.X`, zeroing high 32 bits.
                const uint16_t* inj_row = hc_inj;
#pragma unroll 1
                for (uint32_t a = 0u; a < R; ++a) {
                    const float yv = qw4_bf2f(reinterpret_cast<const uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n]);
#pragma unroll 1
                    for (uint32_t s = 0u; s < p.hc_count; ++s) {
                        const uint64_t xi  = uint64_t(a) * p.hc_row_stride + uint64_t(s) * pr.n + n;
                        const float    inj = qw4_bf2f(inj_row[s]);
                        hc_x[xi]           = qw4_hc_write_elem(hc_x[xi], yv, inj);
                    }
                    inj_row += p.inj_stride;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_swiglu_v16: g = rA(st_g * Wg . x), u = rA(st_u * Wu . x), h = rA(rA(silu(g)) * u) (rows 1..16), each dot
// with the standalone qw4_nvfp4_gemv_v16 geometry / sequence of (n, k). Grid: ceil(n / (256 / L)) x 256 threads.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t NR, bool EXACT>
__global__ void qw4_nvfp4_swiglu_v16(const uint16_t* x, Qw4NvxV16S p) {
    extern __shared__ uint4 sx[];
    __shared__ uint64_t s_xoff[NR];
    __shared__ float    s_red[kQw4V16Warps * 2u * NR];

    const uint32_t R = EXACT ? NR : qw4_minu(p.rows, NR);
    if (threadIdx.x < NR) {
        s_xoff[threadIdx.x] = uint64_t(threadIdx.x) * p.x_stride;
    }
    __syncthreads();

    const uint32_t L    = p.lanes;
    const uint32_t li   = threadIdx.x & (L - 1u);
    const uint32_t n    = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L;
    const uint32_t nc   = qw4_minu(n, p.n - 1u);
    const uint32_t mode = qw4n_v16_stage(sx, x, s_xoff, R, p.k, L <= 128u);
    const Qw4nV16X xc   = qw4n_v16_xsrc<NR>(sx, x, s_xoff, R, p.k);
    const Qw4nV16Mat mats[2] = {qw4n_v16_mat(p.w_gate, p.sb_gate, nc, p.k), qw4n_v16_mat(p.w_up, p.sb_up, nc, p.k)};
    float            v[2][NR];
    qw4n_v16_dot<2u, NR, EXACT>(mats, xc, mode, R, li, L, v, s_red);
    if (li == 0u && n < p.n) {
        const float tsg = (p.st_gate != nullptr) ? p.st_gate[0] : p.ts_gate;
        const float tsu = (p.st_up != nullptr) ? p.st_up[0] : p.ts_up;
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            if (EXACT || a < R) {
                const uint16_t gb = qw4_f2bf(__fmul_rn(v[0][a], tsg)); // == nvfp4_gemv_exact(gate)
                const uint16_t ub = qw4_f2bf(__fmul_rn(v[1][a], tsu)); // == nvfp4_gemv_exact(up)
                const float    g  = qw4_bf2f(gb);
                const float    u  = qw4_bf2f(ub);
                p.g[uint64_t(a) * p.g_stride + n] = gb;
                p.u[uint64_t(a) * p.u_stride + n] = ub;
                p.h[uint64_t(a) * p.h_stride + n] = qw4_f2bf(__fmul_rn(qw4_rA(qw4_silu(g)), u)); // == qw4_swiglu
            }
        }
    }
}

// ===============================================================================================================
// v0.12.0 single-weight-read 9..16-row vec16 engine (qw4_nvfp4_gemv_v16_b16 / qw4_nvfp4_swiglu_v16_b16;
// STATOR_NO_V12_B16_SINGLE_READ=1 rollback -> the v0.11.0 two `<8, true>` passes, which stream every weight twice).
//
// Every lane reads each of its weight chunks c = li, li + L, ... (ascending) exactly ONCE and applies it to all R
// (9..16) rows; the activations are staged chunk-tiled as swizzled BF16 (qw4n_v16_bf16_slot), never more than 32 KiB:
//   * L <= 32: tiles of kQw4B16TileChunks = 32 chunks x R rows (R * 2 KiB); lane li consumes chunks c0 + li + j L.
//   * L == 64: blocks of 64 chunks (one per lane); the lane's weight chunk stays in registers while rows 0..7 and then
//     rows 8..R-1 are staged (8 rows x 64 chunks = 32 KiB each).
// Per chunk and row the sequence is exactly qw4n_v16_body's (q = 0..3: dequant 8, then fmaf j = 0..7 into a0 (q < 2) /
// a1 (q >= 2)), every row sees its chunks in ascending order, and the reduction is qw4n_v16_reduce: row t is BITWISE
// identical to a 1-row qw4_nvfp4_gemv_v16 launch (and to the v0.11.0 slices). SMEM indexing is 32-bit only, the row
// loops are fully unrolled over compile-time rows (no dynamic register indexing), and the HcWrite epilogue keeps the
// v0.11.0 `#pragma unroll 1` ULEA workaround.
// ===============================================================================================================
inline constexpr uint32_t kQw4B16TileChunks = 32u; // L <= 32: chunks per staged tile (all R rows)
inline constexpr uint32_t kQw4B16HalfRows   = 8u;  // L == 64: rows per staged half (64 chunks)
static_assert(kQw4B16HalfRows == QW4_MAX_ROWS, "b16 halves are 8-row slices");
static_assert(kQw4Nvfp4Gemv16Rows * kQw4B16TileChunks * 64u <= kQw4V16NoOptInMax &&
                  kQw4B16HalfRows * 64u * 64u <= kQw4V16NoOptInMax,
              "b16 staging must never need the dynamic-SMEM opt-in");

// Stages rows [r0, r0 + nr) x chunks [c0, c0 + tc) of x (row a at x + a * xs, 4-byte aligned) as swizzled BF16:
// tile row i (= row r0 + i) starts at uint4 i * rv, rv = 4 * chunks per tile (128 | 256, a power of two). Thread t owns
// the uint4 (cc, q) = ((t & (rv - 1)) >> 2, t & 3) of tile rows t / rv + j * (256 / rv). Ends with __syncthreads.
__device__ __forceinline__ void qw4n_b16_stage(uint4* tile, const uint16_t* x, uint32_t xs, uint32_t r0, uint32_t nr,
                                               uint32_t c0, uint32_t tc, uint32_t rv) {
    const uint32_t r  = threadIdx.x & (rv - 1u);
    const uint32_t cc = r >> 2;
    const uint32_t q  = r & 3u;
    if (cc < tc) {
        const uint32_t  step  = kQw4V16Threads / rv; // 2 (rv = 128) | 1 (rv = 256)
        uint32_t        a     = threadIdx.x / rv;
        const uint16_t* xp    = x + uint64_t(r0 + a) * xs + ((c0 + cc) * 32u + q * 8u);
        const uint64_t  xstep = uint64_t(step) * xs;
        uint32_t        so    = a * rv + qw4n_v16_bf16_slot(cc, q);
#pragma unroll 4
        for (; a < nr; a += step) {
            uint4 xq;
            if ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) {
                xq = __ldg(reinterpret_cast<const uint4*>(xp));
            } else {
                const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xp); // rows are 4-byte aligned
                xq = make_uint4(__ldg(&x32[0]), __ldg(&x32[1]), __ldg(&x32[2]), __ldg(&x32[3]));
            }
            tile[so] = xq;
            xp += xstep;
            so += step * rv;
        }
    }
    __syncthreads();
}

// One weight chunk (wq, ws) applied to rows [A0, A1) staged at tile position cc (row a at uint4 (a - A0) * rv):
// q = 0..3, rows ascending, fmaf j = 0..7 -- exactly qw4n_v16_body's per-row sequence. The launcher guarantees
// R >= 9, so rows 0..8 carry no predicate; rows a >= R are skipped (EXACT: none).
template <uint32_t A0, uint32_t A1, uint32_t NR, bool EXACT>
__device__ __forceinline__ void qw4n_b16_chunk(const uint4* tile, uint32_t rv, uint32_t cc, uint4 wq, uint16_t ws,
                                               uint32_t R, float (&a0)[NR], float (&a1)[NR]) {
    static_assert(A0 < A1 && A1 <= NR, "b16 row range");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t hs;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(ws));
    const uint32_t sb[2] = {(hs & 0x0000FFFFu) | (hs << 16), (hs >> 16) | (hs & 0xFFFF0000u)};
#else
    const float sb[2] = {qw4_e4m3_to_f32(uint32_t(ws) & 0xFFu), qw4_e4m3_to_f32(uint32_t(ws) >> 8)};
#endif
    const uint32_t qp[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        float wf[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        qw4n_v16_dq8_h2(qp[q], sb[q >> 1], wf);
#else
        qw4n_v16_dq8_scalar(qp[q], sb[q >> 1], wf);
#endif
        const uint32_t slot = qw4n_v16_bf16_slot(cc, q);
#pragma unroll
        for (uint32_t a = A0; a < A1; ++a) {
            if (EXACT || a <= QW4_MAX_ROWS || a < R) { // block-uniform
                float xf[8];
                qw4_unpack8(tile[(a - A0) * rv + slot], xf);
                float s = (q < 2u) ? a0[a] : a1[a];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    s = fmaf(wf[j], xf[j], s);
                }
                if (q < 2u) {
                    a0[a] = s;
                } else {
                    a1[a] = s;
                }
            }
        }
    }
}

// Single-read dot of one weight row against R (9..16) activation rows, then the L-lane reduction (every lane of the
// row group ends with the row totals in v[0][a]). MUST be called by every thread (staging / reduction barriers);
// `tile` = >= 32 KiB dynamic SMEM, `red` = __shared__ float[kQw4V16Warps * NR]. Ends after a barrier that follows the
// last tile read, so the caller may restage `tile` immediately.
template <uint32_t NR, bool EXACT>
__device__ __forceinline__ void qw4n_b16_dot(const Qw4nV16Mat& mat, const uint16_t* x, uint32_t xs, uint32_t k,
                                             uint32_t R, uint32_t li, uint32_t L, uint4* tile, float (&v)[1][NR],
                                             float* red) {
    const uint32_t nchunks = k >> 5;
    float          a0[NR];
    float          a1[NR];
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        a0[a] = 0.0f;
        a1[a] = 0.0f;
    }
    // The lane's first chunk is in flight while the first tile is staged.
    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sn = 0u;
    if (li < nchunks) {
        qn = __ldcs(mat.w + li);
        sn = __ldcs(mat.sb + li);
    }
    if (L <= 32u) { // block-uniform
        constexpr uint32_t rv = 4u * kQw4B16TileChunks;
        for (uint32_t c0 = 0u; c0 < nchunks; c0 += kQw4B16TileChunks) {
            const uint32_t ce = c0 + qw4_minu(kQw4B16TileChunks, nchunks - c0);
            qw4n_b16_stage(tile, x, xs, 0u, R, c0, ce - c0, rv);
            for (uint32_t c = c0 + li; c < ce; c += L) {
                const uint4    qc = qn;
                const uint16_t sc = sn;
                const uint32_t cn = c + L; // next chunk of this lane (possibly in the next tile)
                if (cn < nchunks) {
                    qn = __ldcs(mat.w + cn);
                    sn = __ldcs(mat.sb + cn);
                }
                qw4n_b16_chunk<0u, NR, NR, EXACT>(tile, rv, c - c0, qc, sc, R, a0, a1);
            }
            __syncthreads(); // every tile read done before the next stage overwrites it
        }
    } else { // L == 64 (launcher-guaranteed): one chunk per lane per 64-chunk block, rows in two 8-row halves
        constexpr uint32_t kL  = 64u;
        constexpr uint32_t rv  = 4u * kL;
        const uint32_t     nr1 = R > kQw4B16HalfRows ? R - kQw4B16HalfRows : 0u; // rows of the second half
        for (uint32_t c0 = 0u; c0 < nchunks; c0 += kL) {
            const uint32_t tc  = qw4_minu(kL, nchunks - c0);
            const bool     has = li < tc;
            const uint4    qc  = qn;
            const uint16_t sc  = sn;
            const uint32_t cn  = c0 + li + kL;
            if (cn < nchunks) {
                qn = __ldcs(mat.w + cn);
                sn = __ldcs(mat.sb + cn);
            }
            qw4n_b16_stage(tile, x, xs, 0u, kQw4B16HalfRows, c0, tc, rv);
            if (has) {
                qw4n_b16_chunk<0u, kQw4B16HalfRows, NR, EXACT>(tile, rv, li, qc, sc, R, a0, a1);
            }
            __syncthreads();
            qw4n_b16_stage(tile, x, xs, kQw4B16HalfRows, nr1, c0, tc, rv);
            if (has) {
                qw4n_b16_chunk<kQw4B16HalfRows, NR, NR, EXACT>(tile, rv, li, qc, sc, R, a0, a1);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        v[0][a] = __fadd_rn(a0[a], a1[a]);
    }
    qw4n_v16_reduce<1u, NR, EXACT>(v, R, L, red);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_gemv_v16_b16<16, EXACT>: qw4_nvfp4_gemv_v16 for rows 9..16 (EXACT: 16) with every weight read once.
// Same grid / partitions / epilogue as qw4_nvfp4_gemv_v16 (projections with L <= 64 only; the launcher splits the
// others off), kNvfp4B16SmemBytes (32 KiB) dynamic SMEM, no opt-in.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t NR, bool EXACT>
__global__ void qw4_nvfp4_gemv_v16_b16(const uint16_t* x, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxV16P p) {
    extern __shared__ uint4 sx[];
    __shared__ float        s_red[kQw4V16Warps * NR];

    Qw4NvxV16Proj pr   = p.proj[0];
    uint32_t      blk0 = 0u;
#pragma unroll
    for (uint32_t i = 1u; i < ::stator::qwen4::nvfp4::kNvfp4MultiMaxProj; ++i) {
        if (i < p.n_proj && blockIdx.x >= p.proj[i - 1u].blk_end) { // block-uniform
            blk0 = p.proj[i - 1u].blk_end;
            pr   = p.proj[i];
        }
    }
    const uint32_t   R   = EXACT ? NR : qw4_minu(p.rows, NR);
    const uint32_t   L   = pr.lanes;
    const uint32_t   li  = threadIdx.x & (L - 1u);
    const uint32_t   n   = (blockIdx.x - blk0) * (kQw4V16Threads / L) + threadIdx.x / L;
    const uint32_t   nc  = qw4_minu(n, pr.n - 1u); // tail groups recompute the last row (never stored)
    const Qw4nV16Mat mat = qw4n_v16_mat(pr.w, pr.s_block, nc, p.k);
    float            v[1][NR];
    qw4n_b16_dot<NR, EXACT>(mat, x, p.x_stride, p.k, R, li, L, sx, v, s_red);
    if (li == 0u && n < pr.n) {
        const float ts = (pr.s_tensor != nullptr) ? pr.s_tensor[0] : pr.tensor_scale;
        if (p.out_f32 != 0u) {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                if (EXACT || a < R) {
                    reinterpret_cast<float*>(pr.y)[uint64_t(a) * pr.y_stride + n] = __fmul_rn(v[0][a], ts);
                }
            }
        } else {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                if (EXACT || a < R) {
                    reinterpret_cast<uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n] =
                        qw4_f2bf(__fmul_rn(v[0][a], ts));
                }
            }
            if (p.hc_fuse != 0u) {
                // ptxas 13.0.88 sm_121a uniform-ULEA workaround (see qw4_nvfp4_gemv_v16): rolled row loop, y read back.
                const uint16_t* inj_row = hc_inj;
#pragma unroll 1
                for (uint32_t a = 0u; a < R; ++a) {
                    const float yv = qw4_bf2f(reinterpret_cast<const uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n]);
#pragma unroll 1
                    for (uint32_t s = 0u; s < p.hc_count; ++s) {
                        const uint64_t xi  = uint64_t(a) * p.hc_row_stride + uint64_t(s) * pr.n + n;
                        const float    inj = qw4_bf2f(inj_row[s]);
                        hc_x[xi]           = qw4_hc_write_elem(hc_x[xi], yv, inj);
                    }
                    inj_row += p.inj_stride;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_swiglu_v16_b16<16, EXACT>: qw4_nvfp4_swiglu_v16 for rows 9..16 with every weight read once. The gate and
// up dots run one after the other (32 live accumulators instead of 64); the gate's BF16 results are kept packed two
// per register. g / u / h are BITWISE those of qw4_nvfp4_swiglu_v16 (same per-row sequences, same epilogue).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t NR, bool EXACT>
__global__ void qw4_nvfp4_swiglu_v16_b16(const uint16_t* x, Qw4NvxV16S p) {
    static_assert((NR & 1u) == 0u, "gate results are packed two per word");
    extern __shared__ uint4 sx[];
    __shared__ float        s_red[kQw4V16Warps * NR];

    const uint32_t R     = EXACT ? NR : qw4_minu(p.rows, NR);
    const uint32_t L     = p.lanes;
    const uint32_t li    = threadIdx.x & (L - 1u);
    const uint32_t n     = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L;
    const uint32_t nc    = qw4_minu(n, p.n - 1u);
    const bool     store = li == 0u && n < p.n;
    uint32_t       gpk[NR / 2u];
    {
        float v[1][NR];
        qw4n_b16_dot<NR, EXACT>(qw4n_v16_mat(p.w_gate, p.sb_gate, nc, p.k), x, p.x_stride, p.k, R, li, L, sx, v,
                                s_red);
        const float tsg = store ? ((p.st_gate != nullptr) ? p.st_gate[0] : p.ts_gate) : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < NR / 2u; ++i) {
            const uint32_t lo = qw4_f2bf(__fmul_rn(v[0][2u * i], tsg));      // == nvfp4_gemv_exact(gate)
            const uint32_t hi = qw4_f2bf(__fmul_rn(v[0][2u * i + 1u], tsg)); // == nvfp4_gemv_exact(gate)
            gpk[i]            = lo | (hi << 16);
        }
    }
    float v[1][NR];
    qw4n_b16_dot<NR, EXACT>(qw4n_v16_mat(p.w_up, p.sb_up, nc, p.k), x, p.x_stride, p.k, R, li, L, sx, v, s_red);
    if (store) {
        const float tsu = (p.st_up != nullptr) ? p.st_up[0] : p.ts_up;
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            if (EXACT || a < R) {
                const uint16_t gb = static_cast<uint16_t>(gpk[a >> 1] >> (16u * (a & 1u)));
                const uint16_t ub = qw4_f2bf(__fmul_rn(v[0][a], tsu)); // == nvfp4_gemv_exact(up)
                const float    g  = qw4_bf2f(gb);
                const float    u  = qw4_bf2f(ub);
                p.g[uint64_t(a) * p.g_stride + n] = gb;
                p.u[uint64_t(a) * p.u_stride + n] = ub;
                p.h[uint64_t(a) * p.h_stride + n] = qw4_f2bf(__fmul_rn(qw4_rA(qw4_silu(g)), u)); // == qw4_swiglu
            }
        }
    }
}

// Elementwise h = rA(rA(silu(g)) * u) (== qw4_swiglu). Grid: (ceil(n / 256), min(rows, 65535)) x 256, row-strided.
__global__ void qw4_nvfp4_swiglu_ew(const uint16_t* g, const uint16_t* u, uint16_t* h, uint32_t rows, uint32_t n, uint32_t gs, uint32_t us, uint32_t hs) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float gv = qw4_bf2f(g[uint64_t(r) * gs + i]);
        const float uv = qw4_bf2f(u[uint64_t(r) * us + i]);
        h[uint64_t(r) * hs + i] = qw4_f2bf(__fmul_rn(qw4_rA(qw4_silu(gv)), uv));
    }
}

// Routed-expert meta (rows selecting expert e, their slots and activation offsets), shared by the vec16 MoE kernels.
struct Qw4nV16Meta {
    uint64_t xoff[QW4_MAX_ROWS];
    uint32_t act_r[QW4_MAX_ROWS];
    uint32_t act_slot[QW4_MAX_ROWS];
    uint32_t n_act;
};

// Thread 0 builds the meta (gate_up: xoff = r * x_stride; down: xoff = (r * K + slot) * d_ff), then __syncthreads.
__device__ __forceinline__ void qw4n_v16_meta(Qw4nV16Meta& meta, const int32_t* ids, int32_t e, uint32_t R,
                                              uint32_t K, bool down, uint32_t stride) {
    if (threadIdx.x == 0u) {
        uint32_t       slot[QW4_MAX_ROWS];
        const uint32_t mask = qw4n_rows_for_expert(ids, R, K, e, slot);
        uint32_t       cnt  = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (((mask >> r) & 1u) != 0u) {
                meta.act_r[cnt]    = r;
                meta.act_slot[cnt] = slot[r];
                meta.xoff[cnt]     = down ? (uint64_t(r) * K + slot[r]) * stride : uint64_t(r) * stride;
                ++cnt;
            }
        }
        meta.n_act = cnt;
    }
    __syncthreads();
}

// v0.11.0 rows == 1 without moe_union (union_count == nullptr): block y serves slot y of row 0 (expert ids[y]).
// Identical meta to qw4n_v16_meta for that (row, slot) when the row's top_k ids are distinct (moe_route), and
// duplicate-safe otherwise (every slot is served by its own block). Thread 0 writes, then __syncthreads.
__device__ __forceinline__ void qw4n_v16_meta_slot(Qw4nV16Meta& meta, uint32_t slot, bool down, uint32_t stride) {
    if (threadIdx.x == 0u) {
        meta.act_r[0]    = 0u;
        meta.act_slot[0] = slot;
        meta.xoff[0]     = down ? uint64_t(slot) * stride : 0ull; // down: (0 * K + slot) * d_ff; gate_up: 0 * x_stride
        meta.n_act       = 1u;
    }
    __syncthreads();
}

// Routed-expert block prologue shared by both vec16 MoE kernels: expert of block y (union or, for MAX_R == 1 with
// union_count == nullptr, slot y directly) + meta. Returns false (block-uniform) when the block has no work.
template <uint32_t MAX_R>
__device__ __forceinline__ bool qw4n_v16_expert(Qw4nV16Meta& meta, const int32_t* ids, const int32_t* union_ids,
                                                const uint32_t* union_count, const Qw4NvxExpert& p, bool down,
                                                uint32_t stride, int32_t* e_out) {
    const uint32_t K      = qw4_minu(p.top_k, 16u);
    const bool     direct = (MAX_R == 1u) && (union_count == nullptr); // compile-time false for MAX_R > 1
    if (direct ? (blockIdx.y >= K) : (blockIdx.y >= union_count[0])) {
        return false; // block-uniform
    }
    const int32_t e = direct ? ids[blockIdx.y] : union_ids[blockIdx.y];
    if (e < 0 || uint32_t(e) >= p.n_experts) {
        return false; // block-uniform
    }
    if (direct) {
        qw4n_v16_meta_slot(meta, blockIdx.y, down, stride);
    } else {
        const uint32_t R = (MAX_R == 1u) ? 1u : qw4_minu(p.rows, MAX_R);
        qw4n_v16_meta(meta, ids, e, R, K, down, stride);
    }
    *e_out = e;
    return meta.n_act != 0u; // block-uniform (meta visible after the __syncthreads above)
}

template <uint32_t NR, bool EXACT>
__device__ __forceinline__ void qw4n_v16_gate_up_rows(const Qw4nV16Mat (&mats)[2], const Qw4nV16X& xc, uint32_t mode,
                                                      uint32_t n_act, uint32_t li, uint32_t L, float* red, bool store,
                                                      uint32_t n, const Qw4nV16Meta& meta, float stg, float stu,
                                                      uint32_t K, uint32_t d_ff, uint16_t* h) {
    float v[2][NR];
    qw4n_v16_dot<2u, NR, EXACT>(mats, xc, mode, n_act, li, L, v, red);
    if (store) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            if (EXACT || a < n_act) {
                const float g  = qw4_rA(__fmul_rn(v[0][a], stg));
                const float u  = qw4_rA(__fmul_rn(v[1][a], stu));
                const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
                h[(uint64_t(meta.act_r[a]) * K + meta.act_slot[a]) * d_ff + n] = qw4_f2bf(hv);
            }
        }
    }
}

template <uint32_t NR, bool EXACT>
__device__ __forceinline__ void qw4n_v16_down_rows(const Qw4nV16Mat (&mats)[1], const Qw4nV16X& xc, uint32_t mode,
                                                   uint32_t n_act, uint32_t li, uint32_t L, float* red, bool store,
                                                   uint32_t n, const Qw4nV16Meta& meta, float sdn, uint32_t K,
                                                   uint32_t d_model, const uint16_t* wts, uint16_t* y) {
    float v[1][NR];
    qw4n_v16_dot<1u, NR, EXACT>(mats, xc, mode, n_act, li, L, v, red);
    if (store) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            if (EXACT || a < n_act) {
                const uint64_t p_idx = uint64_t(meta.act_r[a]) * K + meta.act_slot[a];
                const float    wk    = qw4_bf2f(wts[p_idx]);
                const float    d     = qw4_rA(__fmul_rn(v[0][a], sdn));
                y[p_idx * d_model + n] = qw4_f2bf(__fmul_rn(d, wk));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_gate_up_v16<MAX_R> (R = 1..8): h[r, s, n] = rA(rA(silu(g)) * u) for every row r selecting union
// expert e. Templated on MAX_R (1, 2, 3, 4, 8) so R = 1..4 never pay the register footprint of MAX_R = 8.
// Grid: (ceil(I / (256 / L)), R * k) x 256 threads, L = nvfp4_v16_lanes(I, D).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t MAX_R>
__global__ void qw4_nvfp4_moe_gate_up_v16(const uint16_t* x, const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* h, Qw4NvxExpert p, uint32_t lanes) {
    const uint32_t         K = qw4_minu(p.top_k, 16u);
    __shared__ Qw4nV16Meta meta;
    __shared__ float       s_red[kQw4V16Warps * 2u * MAX_R];
    int32_t                e = -1;
    if (!qw4n_v16_expert<MAX_R>(meta, ids, union_ids, union_count, p, false, p.x_stride, &e)) {
        return; // block-uniform
    }
    const uint32_t n_act = meta.n_act;
    extern __shared__ uint4 sx[];
    const uint32_t   L     = lanes;
    const uint32_t   li    = threadIdx.x & (L - 1u);
    const uint32_t   n     = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L;
    const uint32_t   nc    = qw4_minu(n, p.d_ff - 1u);
    const uint32_t   mode  = qw4n_v16_stage(sx, x, meta.xoff, n_act, p.d_model, L <= 128u);
    const Qw4nV16X   xc    = qw4n_v16_xsrc<MAX_R>(sx, x, meta.xoff, n_act, p.d_model);
    const uint64_t   row   = uint64_t(e) * p.d_ff + nc;
    const Qw4nV16Mat mats[2] = {qw4n_v16_mat(w.w_gate, w.sb_gate, row, p.d_model),
                                qw4n_v16_mat(w.w_up, w.sb_up, row, p.d_model)};
    const bool       store = li == 0u && n < p.d_ff;
    const float      stg   = store ? w.st_gate[e] : 0.0f;
    const float      stu   = store ? w.st_up[e] : 0.0f;
    if constexpr (MAX_R == 1u) {
        qw4n_v16_gate_up_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
    } else if constexpr (MAX_R == 2u) {
        if (n_act == 1u) {
            qw4n_v16_gate_up_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
        } else {
            qw4n_v16_gate_up_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
        }
    } else if constexpr (MAX_R == 3u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v16_gate_up_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            case 2u:
                qw4n_v16_gate_up_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            default:
                qw4n_v16_gate_up_rows<3u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
        }
    } else if constexpr (MAX_R == 4u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v16_gate_up_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            case 2u:
                qw4n_v16_gate_up_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            case 3u:
                qw4n_v16_gate_up_rows<3u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            default:
                qw4n_v16_gate_up_rows<4u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
        }
    } else {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v16_gate_up_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            case 2u:
                qw4n_v16_gate_up_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            case 3u:
                qw4n_v16_gate_up_rows<3u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            case 4u:
                qw4n_v16_gate_up_rows<4u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
            default:
                qw4n_v16_gate_up_rows<MAX_R, false>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, stg, stu, K, p.d_ff, h);
                break;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_down_v16<MAX_R> (R = 1..8): y[r, s, n] = rA(rA(s_d * Wd_e . h[r, s]) * w[r, s]) for every row
// selecting e. Templated on MAX_R (1, 2, 3, 4, 8) to keep per-row register pressure minimal.
// Grid: (ceil(D / (256 / L)), R * k) x 256 threads, L = nvfp4_v16_lanes(D, I) (I = 512 -> 16-lane sub-warps).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t MAX_R>
__global__ void qw4_nvfp4_moe_down_v16(const uint16_t* hsrc, const int32_t* ids, const uint16_t* wts, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* y, Qw4NvxExpert p, uint32_t lanes) {
    const uint32_t         K = qw4_minu(p.top_k, 16u);
    __shared__ Qw4nV16Meta meta;
    __shared__ float       s_red[kQw4V16Warps * MAX_R];
    int32_t                e = -1;
    if (!qw4n_v16_expert<MAX_R>(meta, ids, union_ids, union_count, p, true, p.d_ff, &e)) {
        return; // block-uniform
    }
    const uint32_t n_act = meta.n_act;
    extern __shared__ uint4 sx[];
    const uint32_t   L     = lanes;
    const uint32_t   li    = threadIdx.x & (L - 1u);
    const uint32_t   n     = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L;
    const uint32_t   nc    = qw4_minu(n, p.d_model - 1u);
    const uint32_t   mode  = qw4n_v16_stage(sx, hsrc, meta.xoff, n_act, p.d_ff, L <= 128u);
    const Qw4nV16X   xc    = qw4n_v16_xsrc<MAX_R>(sx, hsrc, meta.xoff, n_act, p.d_ff);
    const Qw4nV16Mat mats[1] = {qw4n_v16_mat(w.w_down, w.sb_down, uint64_t(e) * p.d_model + nc, p.d_ff)};
    const bool       store = li == 0u && n < p.d_model;
    const float      sdn   = store ? w.st_down[e] : 0.0f;
    if constexpr (MAX_R == 1u) {
        qw4n_v16_down_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
    } else if constexpr (MAX_R == 2u) {
        if (n_act == 1u) {
            qw4n_v16_down_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
        } else {
            qw4n_v16_down_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
        }
    } else if constexpr (MAX_R == 3u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v16_down_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            case 2u:
                qw4n_v16_down_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            default:
                qw4n_v16_down_rows<3u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
        }
    } else if constexpr (MAX_R == 4u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v16_down_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            case 2u:
                qw4n_v16_down_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            case 3u:
                qw4n_v16_down_rows<3u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            default:
                qw4n_v16_down_rows<4u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
        }
    } else {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v16_down_rows<1u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            case 2u:
                qw4n_v16_down_rows<2u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            case 3u:
                qw4n_v16_down_rows<3u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            case 4u:
                qw4n_v16_down_rows<4u, true>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
            default:
                qw4n_v16_down_rows<MAX_R, false>(mats, xc, mode, n_act, li, L, s_red, store, n, meta, sdn, K, p.d_model, wts, y);
                break;
        }
    }
}

// ===============================================================================================================
// v0.18.0 vec16 V2 exact engine (qw4_nvfp4_gemv_v18<R>, qw4_nvfp4_moe_{gate_up,down}_v18<R>, R = 1..4, L <= 32;
// STATOR_NO_V18_NVFP4_GEMV_V2 / STATOR_NO_V18_MOE_EXACT_V2 rollback -> the v0.9.0 kernels above, BITWISE identical).
// v0.19.0 extends it to R = 5, 6 (STATOR_NO_V19_R56_V18_EXACT), v0.20 to R = 7, 8 (STATOR_NO_V20_R78_V18_EXACT): both
// reuse the N = 1 x-outer GEMV body and the v0.19.0 half-quarter routed-expert engine below unchanged.
//
// Per-row arithmetic == qw4n_v16_body + qw4n_v16_reduce (L <= 32) exactly: lane slot li of an L-lane group owns chunks
// c = li + p L (pass p ascending); acc0 = fmaf(w[j], x[j], acc0) over chunk elements 0..15, acc1 over 16..31;
// v = __fadd_rn(acc0, acc1); L-lane tree with partner offsets L/2..1. Weights are the identical exact FP16 products
// (same cvt.rn.f16x2.{e2m1x2,e4m3x2} + mul.rn.f16x2 on the same bytes), activations the identical exact BF16 -> FP32
// widenings (any staging mode). No intermediate value is ever rounded to BF16 before the contract's epilogue.
// What changes (load schedule / work split only):
//   (a) N output rows per lane group (rows n0 + j G, G = 256 / L, j < N): every activation quarter is loaded once per
//       lane and applied to all NM * N (matrix, row) pairs.
//   (b) Qw4nV18Pipe: the pass-0 weight chunk and superpass-0 scale word of every (matrix, row) are issued BEFORE the
//       routing-meta / staging barriers; afterwards one chunk (next pass) and one scale word (next superpass) per
//       (matrix, row) stay in flight.
//   (c) block scales: scale word i (4 bytes, `__ldcs`) = E4M3 pairs of chunks 2 i (low half) and 2 i + 1 (high half).
//       Superpass sp = passes 2 sp, 2 sp + 1; lane li loads word sp L + li; pass p reads its pair from group lane
//       ((p & 1) L + li) / 2, halfword li & 1 (width-L `__shfl_sync`). The pass loop runs ceil(K / 32 / L) times for
//       EVERY lane (group- and warp-uniform: L is block-uniform) and `c < nchunks` only predicates the FMAs, so every
//       shuffle is converged. Needs a 4-byte aligned s_block (host-checked; k % 64 == 0 keeps every row aligned).
//   (d) reduction: `__shfl_down_sync` partner li + off. For li < off, li ^ off == li + off, so by induction over
//       off = L/2..1 the value at group lane li == 0 is BITWISE the v0.9.0 xor-butterfly total (same operands, same
//       operand order). Other lanes hold partial sums: ONLY li == 0 may read the result (it is the only storing lane).
//   (e) GEMV: row offsets a * x_stride in registers (no `s_xoff` table / barrier), no `s_red` array.
// ===============================================================================================================

// One weight row as seen by a V2 lane: chunk c = w[c] (16 B); scale word i = s_block bytes 4 i..4 i + 3.
struct Qw4nV18Mat {
    const uint4*    w;
    const uint32_t* sb;
};

__device__ __forceinline__ Qw4nV18Mat qw4n_v18_mat(const uint8_t* w, const uint8_t* sb, uint64_t row, uint32_t k) {
    Qw4nV18Mat m;
    m.w  = reinterpret_cast<const uint4*>(w + row * (k >> 1));      // 16-byte aligned (k % 64 == 0, w 16B aligned)
    m.sb = reinterpret_cast<const uint32_t*>(sb + row * (k >> 4)); // 4-byte aligned (k / 16 % 4 == 0, host-checked base)
    return m;
}

// In-flight loads of every (matrix m, row j): the next pass's weight chunk and the next superpass's scale word.
template <uint32_t NM, uint32_t N>
struct Qw4nV18Pipe {
    uint4    q[NM][N];
    uint32_t s[NM][N];
};

// Issues pass 0 (chunk li) and superpass 0 (scale word li) of every (matrix, row). Called before any barrier.
template <uint32_t NM, uint32_t N>
__device__ __forceinline__ void qw4n_v18_prefetch(const Qw4nV18Mat (&mats)[NM][N], uint32_t li, uint32_t nchunks,
                                                  Qw4nV18Pipe<NM, N>& pf) {
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t j = 0u; j < N; ++j) {
            pf.q[m][j] = (li < nchunks) ? __ldcs(mats[m][j].w + li) : make_uint4(0u, 0u, 0u, 0u);
            pf.s[m][j] = (2u * li < nchunks) ? __ldcs(mats[m][j].sb + li) : 0u;
        }
    }
}

// V2 activation row offsets (elements from x), evaluated at each use instead of held in NR 64-bit registers across
// the pass loop (only the __ldg activation mode reads them inside the loop):
//   GEMV: a * x_stride (one 32-bit register); routed experts: the block's __shared__ Qw4nV16Meta::xoff[a] (SMEM load).
struct Qw4nV18XoffStride {
    uint32_t                                    stride;
    __device__ __forceinline__ uint64_t operator()(uint32_t a) const { return uint64_t(a) * stride; }
};

struct Qw4nV18XoffSmem {
    const uint64_t*                             xoff; // == &meta.xoff[0] (__shared__, written before the meta barrier)
    __device__ __forceinline__ uint64_t operator()(uint32_t a) const { return xoff[a]; }
};

// qw4n_v16_stage for exactly NR rows at offsets xof(a) (GEMV: a * x_stride): same mode selection (from the launch's
// %dynamic_smem_size), same staged values / swizzle, unrolled rows.
template <uint32_t NR, typename XOF>
__device__ __forceinline__ uint32_t qw4n_v18_stage(uint4* smem, const uint16_t* x, const XOF& xof, uint32_t k) {
    const uint64_t dyn  = qw4n_dynamic_smem_bytes();
    const uint64_t need = uint64_t(NR) * k * 2u; // BF16 bytes
    if (need > dyn) {
        return kQw4V16XGlb;
    }
    if (2u * need <= dyn) {
        float4*        d4  = reinterpret_cast<float4*>(smem);
        const uint32_t nf4 = k >> 2; // float4 per row
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x + xof(a));
            float4*         dr  = d4 + a * nf4;
            for (uint32_t i = threadIdx.x; i < nf4; i += blockDim.x) {
                const uint32_t lo = __ldg(&x32[2u * i]);
                const uint32_t hi = __ldg(&x32[2u * i + 1u]);
                dr[qw4n_v16_f32_slot(i >> 3, i & 7u)] =
                    make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u),
                                __uint_as_float(hi << 16), __uint_as_float(hi & 0xFFFF0000u));
            }
        }
        __syncthreads();
        return kQw4V16XF32;
    }
    const uint32_t nu4 = k >> 3; // uint4 per row
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        const uint16_t* xr  = x + xof(a);
        uint4*          dr  = smem + a * nu4;
        const bool      x16 = (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u;
        for (uint32_t i = threadIdx.x; i < nu4; i += blockDim.x) {
            uint4 xq;
            if (x16) {
                xq = __ldg(reinterpret_cast<const uint4*>(xr) + i);
            } else {
                const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr) + uint64_t(i) * 4u;
                xq = make_uint4(__ldg(&x32[0]), __ldg(&x32[1]), __ldg(&x32[2]), __ldg(&x32[3]));
            }
            dr[qw4n_v16_bf16_slot(i >> 2, i & 3u)] = xq;
        }
    }
    __syncthreads();
    return kQw4V16XBF16;
}

// Activation source of NR rows at offsets xof(a) (the body evaluates xof itself; xc.xoff is unused).
template <uint32_t NR, typename XOF>
__device__ __forceinline__ Qw4nV16X qw4n_v18_xsrc(const uint4* smem, const uint16_t* x, const XOF& xof, uint32_t k) {
    Qw4nV16X xc;
    xc.sf   = reinterpret_cast<const float4*>(smem);
    xc.su   = smem;
    xc.xg   = x;
    xc.xoff = nullptr;
    xc.k    = k;
    xc.x16  = 0u;
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        if ((reinterpret_cast<uintptr_t>(x + xof(a)) & 15u) == 0u) {
            xc.x16 |= 1u << a;
        }
    }
    return xc;
}

// Packed E2M1 word q (elements 8 q .. 8 q + 7) of a 16-byte weight chunk (q is a compile-time constant after unroll).
__device__ __forceinline__ uint32_t qw4n_v18_word(const uint4& w, uint32_t q) {
    return (q == 0u) ? w.x : (q == 1u) ? w.y : (q == 2u) ? w.z : w.w;
}

// Per-lane partial sums v[m][j][a] = acc0 + acc1 of NM matrices x N rows against NR activation rows (see (a)-(c)).
// XO selects the loop order inside a quarter (register pressure only, identical per-chain fmaf sequence): false =
// weight-outer (NR activation octets live, the v0.18.0 default), true = activation-outer (NM * N weight octets live;
// used by the routed-expert kernels when NM * N < NR, which kept gate_up_v18<3> / down_v18<3 | 4> off the stack).
// Activation row offsets: xof(a) is evaluated at each __ldg activation load (kQw4V16XGlb only); the SMEM-staged modes
// address row a at a * rs inside the staging buffer and never read xof (no 64-bit offsets live across the loop).
template <uint32_t NM, uint32_t N, uint32_t NR, uint32_t MODE, bool XO, typename XOF>
__device__ __forceinline__ void qw4n_v18_body(const Qw4nV18Mat (&mats)[NM][N], const Qw4nV16X& xc, const XOF& xof,
                                              uint32_t li, uint32_t L, Qw4nV18Pipe<NM, N>& pf,
                                              float (&v)[NM][N][NR]) {
    const uint32_t nchunks = xc.k >> 5;
    const uint32_t npass   = (nchunks + L - 1u) / L; // identical for every lane of the warp
    const uint32_t rs      = (MODE == kQw4V16XF32) ? (xc.k >> 2) : (xc.k >> 3);
    const uint32_t hw_sh   = (li & 1u) << 4;         // halfword of the scale word holding this lane's pair (c & 1)
    float          a0[NM][N][NR];
    float          a1[NM][N][NR];
    uint32_t       sw[NM][N];
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
            for (uint32_t j = 0u; j < N; ++j) {
                a0[m][j][a] = 0.0f;
                a1[m][j][a] = 0.0f;
            }
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t j = 0u; j < N; ++j) {
            sw[m][j] = 0u;
        }
    }
    for (uint32_t p = 0u; p < npass; ++p) {
        const uint32_t c    = p * L + li;
        const uint32_t cn   = c + L;
        const bool     even = (p & 1u) == 0u;
        const uint32_t si   = ((p >> 1) + 1u) * L + li; // this lane's scale word of the NEXT superpass
        uint4          qc[NM][N];
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
            for (uint32_t j = 0u; j < N; ++j) {
                if (even) { // superpass start: consume the prefetched word, prefetch the next superpass's
                    sw[m][j]   = pf.s[m][j];
                    pf.s[m][j] = (2u * si < nchunks) ? __ldcs(mats[m][j].sb + si) : 0u;
                }
                qc[m][j] = pf.q[m][j];
                if (cn < nchunks) {
                    pf.q[m][j] = __ldcs(mats[m][j].w + cn);
                }
            }
        }
        // E4M3 pair of chunk c (low byte: elements 0..15, high byte: 16..31) -> the two dequant scale operands
        // (== qw4n_v16_body). Executed by every lane (converged shuffles), also past the row end.
        const int src = int((p & 1u) * (L >> 1) + (li >> 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t sbv[NM][N][2];
#else
        float sbv[NM][N][2];
#endif
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
            for (uint32_t j = 0u; j < N; ++j) {
                const uint32_t word = __shfl_sync(kQw4FullMask, sw[m][j], src, int(L));
                const uint16_t s16  = static_cast<uint16_t>(word >> hw_sh);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                uint32_t hs;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(s16));
                sbv[m][j][0] = (hs & 0x0000FFFFu) | (hs << 16);
                sbv[m][j][1] = (hs >> 16) | (hs & 0xFFFF0000u);
#else
                sbv[m][j][0] = qw4_e4m3_to_f32(uint32_t(s16) & 0xFFu);
                sbv[m][j][1] = qw4_e4m3_to_f32(uint32_t(s16) >> 8);
#endif
            }
        }
        if (c < nchunks) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                if constexpr (XO) {
                    // x-outer: all NM * N dequantized weight octets live (NM * N * 8 floats), ONE activation octet at
                    // a time (8 floats) instead of NR octets. Every (m, j, a) chain still receives exactly elements
                    // e = 0..7 of quarter q in ascending order: same fmaf sequence, BITWISE == the w-outer order.
                    float wf[NM][N][8];
#pragma unroll
                    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
                        for (uint32_t j = 0u; j < N; ++j) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                            qw4n_v16_dq8_h2(qw4n_v18_word(qc[m][j], q), sbv[m][j][q >> 1], wf[m][j]);
#else
                            qw4n_v16_dq8_scalar(qw4n_v18_word(qc[m][j], q), sbv[m][j][q >> 1], wf[m][j]);
#endif
                        }
                    }
#pragma unroll
                    for (uint32_t a = 0u; a < NR; ++a) {
                        float xf[8];
                        qw4n_v16_x8<MODE>(xc, (MODE == kQw4V16XGlb) ? xof(a) : 0ull, a * rs, (xc.x16 >> a) & 1u, c,
                                          q, xf);
#pragma unroll
                        for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
                            for (uint32_t j = 0u; j < N; ++j) {
                                float s = (q < 2u) ? a0[m][j][a] : a1[m][j][a];
#pragma unroll
                                for (uint32_t e = 0u; e < 8u; ++e) {
                                    s = fmaf(wf[m][j][e], xf[e], s);
                                }
                                if (q < 2u) {
                                    a0[m][j][a] = s;
                                } else {
                                    a1[m][j][a] = s;
                                }
                            }
                        }
                    }
                } else {
                    float xf[NR][8];
#pragma unroll
                    for (uint32_t a = 0u; a < NR; ++a) { // one activation load per (quarter, row) for all NM * N rows
                        qw4n_v16_x8<MODE>(xc, (MODE == kQw4V16XGlb) ? xof(a) : 0ull, a * rs, (xc.x16 >> a) & 1u, c,
                                          q, xf[a]);
                    }
#pragma unroll
                    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
                        for (uint32_t j = 0u; j < N; ++j) {
                            float wf[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                            qw4n_v16_dq8_h2(qw4n_v18_word(qc[m][j], q), sbv[m][j][q >> 1], wf);
#else
                            qw4n_v16_dq8_scalar(qw4n_v18_word(qc[m][j], q), sbv[m][j][q >> 1], wf);
#endif
#pragma unroll
                            for (uint32_t a = 0u; a < NR; ++a) {
                                float s = (q < 2u) ? a0[m][j][a] : a1[m][j][a];
#pragma unroll
                                for (uint32_t e = 0u; e < 8u; ++e) {
                                    s = fmaf(wf[e], xf[a][e], s);
                                }
                                if (q < 2u) {
                                    a0[m][j][a] = s;
                                } else {
                                    a1[m][j][a] = s;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t j = 0u; j < N; ++j) {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                v[m][j][a] = __fadd_rn(a0[m][j][a], a1[m][j][a]);
            }
        }
    }
}

// L-lane tree (L <= 32, block-uniform), partner offsets L/2..1 via __shfl_down_sync, executed by all 32 lanes. The
// result is valid (and BITWISE == qw4n_v16_reduce) at group lane li == 0 ONLY; other lanes hold partial sums.
template <uint32_t NM, uint32_t N, uint32_t NR>
__device__ __forceinline__ void qw4n_v18_reduce(float (&v)[NM][N][NR], uint32_t L) {
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t j = 0u; j < N; ++j) {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                float s = v[m][j][a];
                for (uint32_t off = L >> 1; off != 0u; off >>= 1) {
                    s = __fadd_rn(s, __shfl_down_sync(kQw4FullMask, s, off));
                }
                v[m][j][a] = s;
            }
        }
    }
}

// Body for the block's activation mode + reduction.
template <uint32_t NM, uint32_t N, uint32_t NR, bool XO, typename XOF>
__device__ __forceinline__ void qw4n_v18_dot(const Qw4nV18Mat (&mats)[NM][N], const Qw4nV16X& xc, const XOF& xof,
                                             uint32_t mode, uint32_t li, uint32_t L, Qw4nV18Pipe<NM, N>& pf,
                                             float (&v)[NM][N][NR]) {
    if (mode == kQw4V16XF32) {
        qw4n_v18_body<NM, N, NR, kQw4V16XF32, XO>(mats, xc, xof, li, L, pf, v);
    } else if (mode == kQw4V16XBF16) {
        qw4n_v18_body<NM, N, NR, kQw4V16XBF16, XO>(mats, xc, xof, li, L, pf, v);
    } else {
        qw4n_v18_body<NM, N, NR, kQw4V16XGlb, XO>(mats, xc, xof, li, L, pf, v);
    }
    qw4n_v18_reduce<NM, N, NR>(v, L);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_gemv_v18<NR> (rows == NR, 1..4): y_i[r, n] = rA(s_t,i * W_i[n, :] . x[r, :]) for 1..4 partitions sharing x
// (every partition V2-eligible, launcher-checked). Block b of partition i: rows n0 + j G (j < kNvfp4V18GemvN),
// n0 = (b - blk0) * N * G + threadIdx.x / L. Epilogue (incl. the fused HcWrite) == qw4_nvfp4_gemv_v16.
// ---------------------------------------------------------------------------------------------------------------
// v0.19.0 rows 5..6 (STATOR_NO_V19_R56_V18_EXACT rollback): N = kNvfp4V19GemvNLarge (1) and the activation-outer loop
// order (8 dequantized weights + one 8-element activation octet live instead of R octets: no spill at R = 6), BITWISE
// == the weight-outer order (see qw4n_v18_body). Rows 1..4 keep N = kNvfp4V18GemvN, weight-outer (v0.18.0 codegen).
// v0.20 rows 7..8 (STATOR_NO_V20_R78_V18_EXACT rollback): qw4n_v20_gemv_rows (below): the v0.19.0 half-quarter body
// (N = 1, 4 + 4 dequant / activation floats, weight bases + epilogue values in __shared__, nothing of the selected
// partition held across the pass loop) => STACK:0 / LOCAL:0. BITWISE == the rows-5..6 x-outer path.
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v20_gemv_rows(uint4* sx, const uint16_t* x, uint16_t* hc_x,
                                                   const uint16_t* hc_inj, const Qw4NvxV16P& p);

template <uint32_t NR>
__launch_bounds__(kQw4V16Threads, 2)
__global__ void qw4_nvfp4_gemv_v18(const uint16_t* x, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxV16P p) {
    static_assert(NR >= 1u && NR <= ::stator::qwen4::nvfp4::detail::kNvfp4V20MaxRows, "V2 GEMV serves rows 1..8");
    extern __shared__ uint4 sx[];
    if constexpr (NR > ::stator::qwen4::nvfp4::detail::kNvfp4V19MaxRows) {
        qw4n_v20_gemv_rows<NR>(sx, x, hc_x, hc_inj, p); // rows 7..8
    } else { // rows 1..6 (v0.18.0 / v0.19.0 codegen, unchanged)
        constexpr bool     kR56 = NR > ::stator::qwen4::nvfp4::detail::kNvfp4V18MaxRows;
        // == nvfp4_v18_gemv_n(NR) (host function: the device code reads only the constants).
        constexpr uint32_t N    = kR56 ? ::stator::qwen4::nvfp4::detail::kNvfp4V19GemvNLarge
                                       : ::stator::qwen4::nvfp4::detail::kNvfp4V18GemvN;
        Qw4NvxV16Proj      pr   = p.proj[0];
        uint32_t           blk0 = 0u;
#pragma unroll
        for (uint32_t i = 1u; i < ::stator::qwen4::nvfp4::kNvfp4MultiMaxProj; ++i) {
            if (i < p.n_proj && blockIdx.x >= p.proj[i - 1u].blk_end) { // block-uniform
                blk0 = p.proj[i - 1u].blk_end;
                pr   = p.proj[i];
            }
        }
        const uint32_t L  = pr.lanes; // 2..32
        const uint32_t G  = kQw4V16Threads / L;
        const uint32_t li = threadIdx.x & (L - 1u);
        const uint32_t n0 = (blockIdx.x - blk0) * (N * G) + threadIdx.x / L;
        Qw4nV18Mat     mats[1][N];
#pragma unroll
        for (uint32_t j = 0u; j < N; ++j) {
            // tail rows recompute the last row (never stored)
            mats[0][j] = qw4n_v18_mat(pr.w, pr.s_block, qw4_minu(n0 + j * G, pr.n - 1u), p.k);
        }
        Qw4nV18Pipe<1u, N> pf;
        qw4n_v18_prefetch<1u, N>(mats, li, p.k >> 5, pf); // in flight across the staging barrier
        const Qw4nV18XoffStride xof{p.x_stride}; // row a at a * x_stride (recomputed per use, no NR-entry array)
        const uint32_t          mode = qw4n_v18_stage<NR>(sx, x, xof, p.k);
        const Qw4nV16X          xc   = qw4n_v18_xsrc<NR>(sx, x, xof, p.k);
        float                   v[1][N][NR];
        qw4n_v18_dot<1u, N, NR, kR56>(mats, xc, xof, mode, li, L, pf, v); // x-outer only for rows 5..6
        if (li != 0u) {
            return; // only group lane 0 holds the row totals
        }
        const float ts = (pr.s_tensor != nullptr) ? pr.s_tensor[0] : pr.tensor_scale;
#pragma unroll
        for (uint32_t j = 0u; j < N; ++j) {
            const uint32_t n = n0 + j * G;
            if (n >= pr.n) {
                continue;
            }
            if (p.out_f32 != 0u) {
#pragma unroll
                for (uint32_t a = 0u; a < NR; ++a) {
                    reinterpret_cast<float*>(pr.y)[uint64_t(a) * pr.y_stride + n] = __fmul_rn(v[0][j][a], ts);
                }
            } else {
#pragma unroll
                for (uint32_t a = 0u; a < NR; ++a) {
                    reinterpret_cast<uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n] =
                        qw4_f2bf(__fmul_rn(v[0][j][a], ts));
                }
                if (p.hc_fuse != 0u) {
                    // Same ptxas 13.0.88 sm_121a uniform-ULEA workaround as qw4_nvfp4_gemv_v16 (rolled row loop,
                    // walked hc_inj row pointer): unrolled power-of-2 row offsets on `hc_inj` lose the high 32 bits.
                    const uint16_t* inj_row = hc_inj;
#pragma unroll 1
                    for (uint32_t a = 0u; a < NR; ++a) {
                        const float yv =
                            qw4_bf2f(reinterpret_cast<const uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n]);
#pragma unroll 1
                        for (uint32_t s = 0u; s < p.hc_count; ++s) {
                            const uint64_t xi  = uint64_t(a) * p.hc_row_stride + uint64_t(s) * pr.n + n;
                            const float    inj = qw4_bf2f(inj_row[s]);
                            hc_x[xi]           = qw4_hc_write_elem(hc_x[xi], yv, inj);
                        }
                        inj_row += p.inj_stride;
                    }
                }
            }
        }
    }
}

// V2 routed-expert prologue, part 1: expert of block y (union or, for MAX_R == 1 with union_count == nullptr, slot y
// directly) -- the same predicate / values as qw4n_v16_expert, WITHOUT the meta barrier (the caller issues its weight
// prefetch first). Returns false (block-uniform) when the block has no work.
template <uint32_t MAX_R>
__device__ __forceinline__ bool qw4n_v18_expert(const int32_t* ids, const int32_t* union_ids,
                                                const uint32_t* union_count, const Qw4NvxExpert& p, uint32_t K,
                                                int32_t* e_out) {
    const bool direct = (MAX_R == 1u) && (union_count == nullptr); // compile-time false for MAX_R > 1
    if (direct ? (blockIdx.y >= K) : (blockIdx.y >= union_count[0])) {
        return false; // block-uniform
    }
    const int32_t e = direct ? ids[blockIdx.y] : union_ids[blockIdx.y];
    if (e < 0 || uint32_t(e) >= p.n_experts) {
        return false; // block-uniform
    }
    *e_out = e;
    return true;
}

// Part 2: the meta of qw4n_v16_expert (thread 0 writes, then __syncthreads).
template <uint32_t MAX_R>
__device__ __forceinline__ void qw4n_v18_meta(Qw4nV16Meta& meta, const int32_t* ids, int32_t e,
                                              const uint32_t* union_count, const Qw4NvxExpert& p, uint32_t K, bool down,
                                              uint32_t stride) {
    if ((MAX_R == 1u) && (union_count == nullptr)) {
        qw4n_v16_meta_slot(meta, blockIdx.y, down, stride);
    } else {
        const uint32_t R = (MAX_R == 1u) ? 1u : qw4_minu(p.rows, MAX_R);
        qw4n_v16_meta(meta, ids, e, R, K, down, stride);
    }
}

// Exactly NR active rows: activation offsets read from the block's __shared__ meta.xoff[a] at each use (never held in
// registers across the pass loop), V2 dot, gate_up epilogue (== qw4n_v16_gate_up_rows). The epilogue-only values
// (tensor scales from the block's __shared__ s_st, output row n0 / stride G) are materialized AFTER the dot, by the
// storing lanes only, so they hold no registers across the pass loop.
template <uint32_t N, uint32_t NR>
__device__ __forceinline__ void qw4n_v18_gate_up_rows(const Qw4nV18Mat (&mats)[2][N], const uint4* sx,
                                                      const uint16_t* x, const Qw4nV16Meta& meta, uint32_t mode,
                                                      uint32_t k, uint32_t li, uint32_t L, Qw4nV18Pipe<2u, N>& pf,
                                                      const float (&s_st)[2], uint32_t K, uint32_t d_ff, uint16_t* h) {
    const Qw4nV18XoffSmem xof{meta.xoff};
    const Qw4nV16X        xc = qw4n_v18_xsrc<NR>(sx, x, xof, k);
    float                 v[2][N][NR];
    qw4n_v18_dot<2u, N, NR, (2u * N < NR)>(mats, xc, xof, mode, li, L, pf, v); // x-outer when N == 1, NR >= 3
    if (li != 0u) {
        return; // only group lane 0 holds the row totals
    }
    const float    stg = s_st[0];
    const float    stu = s_st[1];
    const uint32_t G   = kQw4V16Threads / L;
    const uint32_t n0  = blockIdx.x * (N * G) + threadIdx.x / L; // == the kernel's n0 (same expression)
#pragma unroll
    for (uint32_t j = 0u; j < N; ++j) {
        const uint32_t n = n0 + j * G;
        if (n >= d_ff) {
            continue;
        }
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            const float g  = qw4_rA(__fmul_rn(v[0][j][a], stg));
            const float u  = qw4_rA(__fmul_rn(v[1][j][a], stu));
            const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
            h[(uint64_t(meta.act_r[a]) * K + meta.act_slot[a]) * d_ff + n] = qw4_f2bf(hv);
        }
    }
}

// Down projection analogue (== qw4n_v16_down_rows epilogue).
template <uint32_t N, uint32_t NR>
__device__ __forceinline__ void qw4n_v18_down_rows(const Qw4nV18Mat (&mats)[1][N], const uint4* sx,
                                                   const uint16_t* hsrc, const Qw4nV16Meta& meta, uint32_t mode,
                                                   uint32_t k, uint32_t li, uint32_t L, Qw4nV18Pipe<1u, N>& pf,
                                                   uint32_t n0, uint32_t G, float sdn, uint32_t K, uint32_t d_model,
                                                   const uint16_t* wts, uint16_t* y) {
    const Qw4nV18XoffSmem xof{meta.xoff}; // __shared__ meta.xoff, read at each use
    const Qw4nV16X        xc = qw4n_v18_xsrc<NR>(sx, hsrc, xof, k);
    float                 v[1][N][NR];
    qw4n_v18_dot<1u, N, NR, (N < NR)>(mats, xc, xof, mode, li, L, pf, v); // x-outer when N == 1, NR >= 2
    if (li != 0u) {
        return; // only group lane 0 holds the row totals
    }
#pragma unroll
    for (uint32_t j = 0u; j < N; ++j) {
        const uint32_t n = n0 + j * G;
        if (n >= d_model) {
            continue;
        }
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            const uint64_t p_idx = uint64_t(meta.act_r[a]) * K + meta.act_slot[a];
            const float    wk    = qw4_bf2f(wts[p_idx]);
            const float    d     = qw4_rA(__fmul_rn(v[0][j][a], sdn));
            y[p_idx * d_model + n] = qw4_f2bf(__fmul_rn(d, wk));
        }
    }
}

// ===============================================================================================================
// v0.19.0 rows 5..6 routed-expert engine (qw4_nvfp4_moe_{gate_up,down}_v18<5..8>, and since v0.20 also
// qw4_nvfp4_gemv_v18<7 | 8>; the MAX_R <= 4 kernels and gemv_v18<1..6> never reach this code). Same lanes / pass
// schedule / prefetch pipe / scale shuffles /
// reduction as qw4n_v18_body + qw4n_v18_reduce with N = 1; register-pressure changes only (STACK:0 / LOCAL:0 under
// __launch_bounds__(256, 2), i.e. <= 128 registers):
//   (a) weight row pointers are NOT held across the pass loop: thread 0 publishes the expert's per-matrix byte bases
//       {w, s_block} in __shared__ qw4n_v19_mbase (before the meta barrier); every pass re-reads them with VOLATILE
//       shared loads (never hoisted) and adds the lane's 32-bit expert-local row * row bytes => the SAME addresses as
//       qw4n_v18_mat(base, row = e * rows + local, k). Live across the loop: one 32-bit row instead of NM 2x64-bit.
//   (b) matrix-outer, half-quarter inner order: for quarter q, matrix m, half h (elements 8 q + 4 h .. + 3): dequantize
//       4 weights, then for every row a load 4 activations and run 4 fmaf. Live: 4 + 4 floats instead of NM * 8 + 8.
//       Every (m, a) chain still receives elements e = 0..7 of quarter q in ascending order (h = 0 then h = 1), the
//       quarters ascending, acc0 for q < 2 and acc1 for q >= 2: the identical fmaf sequence => BITWISE == v0.18.0 x-outer
//       == w-outer == qw4n_v16_body. Weights / activations are the identical exact values (same cvt / mul bytes, same
//       BF16 -> FP32 widenings); activations are re-read per (m, h) from the staged copy (or L1 in __ldg mode).
//   (c) the down epilogue scale st_down[e] lives in __shared__ qw4n_v19_sdn (read after the dot, storing lanes only),
//       n0 / G are recomputed after the dot (== the kernel's expressions for N = 1).
// ===============================================================================================================

// Byte bases of the block's expert rows: [2 m] = weights, [2 m + 1] = block scales of matrix m (gate_up: 0 = gate,
// 1 = up; down: 0 = down). Written by thread 0 before the meta barrier, read-only afterwards (uniform per block).
__shared__ uint64_t qw4n_v19_mbase[4];
__shared__ uint64_t qw4n_v19_h_ptr;   // gate_up: h pointer (read in epilogue only)
__shared__ uint32_t qw4n_v19_kdff[2]; // gate_up: {K, d_ff} (read in epilogue only)
__shared__ float    qw4n_v19_sdn;     // down: st_down[e] (thread 0, before the meta barrier)

// Volatile: re-read each pass (an LDS) instead of being hoisted into registers across the pass loop.
__device__ __forceinline__ const uint8_t* qw4n_v19_base(uint32_t i) {
    const volatile uint64_t* b = qw4n_v19_mbase;
    return reinterpret_cast<const uint8_t*>(b[i]);
}

// == qw4n_v18_mat(w_m, sb_m, e * rows + row, k).w / .sb (the expert offset is folded into the published base).
__device__ __forceinline__ const uint4* qw4n_v19_w(uint32_t m, uint32_t row, uint32_t k) {
    return reinterpret_cast<const uint4*>(qw4n_v19_base(2u * m) + uint64_t(row) * (k >> 1));
}

__device__ __forceinline__ const uint32_t* qw4n_v19_sb(uint32_t m, uint32_t row, uint32_t k) {
    return reinterpret_cast<const uint32_t*>(qw4n_v19_base(2u * m + 1u) + uint64_t(row) * (k >> 4));
}

// Half h of qw4n_v16_dq8_{h2,scalar}: weights 4 h .. 4 h + 3 of the packed E2M1 word (bytes 2 h, 2 h + 1 / nibbles
// 4 h .. 4 h + 3), identical values. SM120+: `clean` is the full word after the -0 scrub of qw4n_v16_dq8_h2.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ uint32_t qw4n_v19_scrub(uint32_t wpack) {
    const uint32_t nz = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    return (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz); // E2M1 -0 -> +0
}

__device__ __forceinline__ void qw4n_v19_dq4_h2(uint32_t clean, uint32_t h, uint32_t s2, float* wf) {
    const uint32_t part = clean >> (16u * h); // bytes 2 h, 2 h + 1 -> b0, b1
    uint32_t       h0, h1;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1; }\n"
        : "=r"(h0), "=r"(h1)
        : "r"(part));
    uint32_t p0, p1;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p0) : "r"(h0), "r"(s2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p1) : "r"(h1), "r"(s2));
    __half2 q0, q1;
    std::memcpy(&q0, &p0, sizeof(q0));
    std::memcpy(&q1, &p1, sizeof(q1));
    const float2 f0 = __half22float2(q0);
    const float2 f1 = __half22float2(q1);
    wf[0]           = f0.x;
    wf[1]           = f0.y;
    wf[2]           = f1.x;
    wf[3]           = f1.y;
}
#else
__device__ __forceinline__ void qw4n_v19_dq4_scalar(uint32_t wpack, uint32_t h, float sb, float* wf) {
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        wf[j] = __fmul_rn(qw4n_e2m1_to_f32((wpack >> (4u * (4u * h + j))) & 0xFu), sb);
    }
}
#endif

// Half h of qw4n_v16_x8 (elements 8 q + 4 h .. 8 q + 4 h + 3 of chunk c of one row), identical values.
template <uint32_t MODE>
__device__ __forceinline__ void qw4n_v19_x4(const Qw4nV16X& xc, uint64_t go, uint32_t so, uint32_t x16, uint32_t c,
                                            uint32_t q, uint32_t h, float* xf) {
    if constexpr (MODE == kQw4V16XF32) {
        const float4 v = (xc.sf + so)[qw4n_v16_f32_slot(c, 2u * q + h)]; // lo (h = 0) | hi (h = 1) of qw4n_v16_x8
        xf[0]          = v.x;
        xf[1]          = v.y;
        xf[2]          = v.z;
        xf[3]          = v.w;
    } else if constexpr (MODE == kQw4V16XBF16) {
        // .x/.y (h = 0) | .z/.w (h = 1) of the staged uint4 (8-byte aligned half)
        qw4_unpack4(reinterpret_cast<const uint2*>(xc.su + so + qw4n_v16_bf16_slot(c, q))[h], xf);
    } else {
        const uint16_t* xr = xc.xg + go + uint64_t(c) * 32u + q * 8u + h * 4u;
        uint2           xq;
        if (x16 != 0u) { // 16-byte aligned row => 8-byte aligned half
            xq = __ldg(reinterpret_cast<const uint2*>(xr));
        } else {
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr); // rows are 4-byte aligned
            xq = make_uint2(__ldg(&x32[0]), __ldg(&x32[1]));
        }
        qw4_unpack4(xq, xf);
    }
}

// qw4n_v18_body<NM, 1, NR, MODE, *> with (a) + (b): v[m][0][a] = acc0 + acc1 (BITWISE identical per lane).
// v0.20: M0 = first published matrix (body matrix m reads qw4n_v19_mbase[2 (M0 + m) ..]; the rows-7..8 gate_up runs
// gate (M0 = 0) then up (M0 = 1) as two NM = 1 bodies), xof = activation row offsets (== qw4n_v18_body's XOF: routed
// experts Qw4nV18XoffSmem == meta.xoff[a], GEMV Qw4nV18XoffStride == a * x_stride), read in kQw4V16XGlb mode only.
template <uint32_t NM, uint32_t NR, uint32_t MODE, uint32_t M0 = 0u, typename XOF>
__device__ __forceinline__ void qw4n_v19_body(uint32_t row, const Qw4nV16X& xc, const XOF& xof, uint32_t li,
                                              uint32_t L, Qw4nV18Pipe<NM, 1u>& pf, float (&v)[NM][1][NR]) {
    const uint32_t k       = xc.k;
    const uint32_t nchunks = k >> 5;
    const uint32_t npass   = (nchunks + L - 1u) / L; // identical for every lane of the warp
    const uint32_t rs      = (MODE == kQw4V16XF32) ? (k >> 2) : (k >> 3);
    const uint32_t hw_sh   = (li & 1u) << 4;         // halfword of the scale word holding this lane's pair (c & 1)
    float          a0[NM][NR];
    float          a1[NM][NR];
    uint32_t       sw[NM];
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            a0[m][a] = 0.0f;
            a1[m][a] = 0.0f;
        }
        sw[m] = 0u;
    }
    for (uint32_t p = 0u; p < npass; ++p) {
        const uint32_t c    = p * L + li;
        const uint32_t cn   = c + L;
        const bool     even = (p & 1u) == 0u;
        const uint32_t si   = ((p >> 1) + 1u) * L + li; // this lane's scale word of the NEXT superpass
        uint4          qc[NM];
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            if (even) { // superpass start: consume the prefetched word, prefetch the next superpass's
                sw[m]      = pf.s[m][0];
                pf.s[m][0] = (2u * si < nchunks) ? __ldcs(qw4n_v19_sb(M0 + m, row, k) + si) : 0u;
            }
            qc[m] = pf.q[m][0];
            if (cn < nchunks) {
                pf.q[m][0] = __ldcs(qw4n_v19_w(M0 + m, row, k) + cn);
            }
        }
        // == qw4n_v18_body: executed by every lane (converged shuffles), also past the row end.
        const int src = int((p & 1u) * (L >> 1) + (li >> 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t hs_arr[NM];
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            const uint32_t word = __shfl_sync(kQw4FullMask, sw[m], src, int(L));
            const uint16_t s16  = static_cast<uint16_t>(word >> hw_sh);
            uint32_t       hs;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(s16));
            hs_arr[m] = hs;
        }
#else
        uint16_t s16_arr[NM];
#pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            const uint32_t word = __shfl_sync(kQw4FullMask, sw[m], src, int(L));
            s16_arr[m]          = static_cast<uint16_t>(word >> hw_sh);
        }
#endif
        if (c < nchunks) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
#pragma unroll
                for (uint32_t m = 0u; m < NM; ++m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    const uint32_t hs_m = hs_arr[m];
                    const uint32_t sb_q =
                        (q < 2u) ? ((hs_m & 0x0000FFFFu) | (hs_m << 16)) : ((hs_m >> 16) | (hs_m & 0xFFFF0000u));
                    const uint32_t wq = qw4n_v19_scrub(qw4n_v18_word(qc[m], q));
#else
                    const float    sb_q = qw4_e4m3_to_f32((q < 2u) ? (uint32_t(s16_arr[m]) & 0xFFu)
                                                                   : (uint32_t(s16_arr[m]) >> 8));
                    const uint32_t wq   = qw4n_v18_word(qc[m], q);
#endif
#pragma unroll
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        float wf[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                        qw4n_v19_dq4_h2(wq, h, sb_q, wf);
#else
                        qw4n_v19_dq4_scalar(wq, h, sb_q, wf);
#endif
#pragma unroll
                        for (uint32_t a = 0u; a < NR; ++a) {
                            float xf[4];
                            qw4n_v19_x4<MODE>(xc, (MODE == kQw4V16XGlb) ? xof(a) : 0ull, a * rs, (xc.x16 >> a) & 1u,
                                              c, q, h, xf);
                            float s = (q < 2u) ? a0[m][a] : a1[m][a];
#pragma unroll
                            for (uint32_t e = 0u; e < 4u; ++e) {
                                s = fmaf(wf[e], xf[e], s);
                            }
                            if (q < 2u) {
                                a0[m][a] = s;
                            } else {
                                a1[m][a] = s;
                            }
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            v[m][0][a] = __fadd_rn(a0[m][a], a1[m][a]);
        }
    }
}

// Body for the block's activation mode + the v0.18.0 reduction (== qw4n_v18_dot with N = 1).
template <uint32_t NM, uint32_t NR, uint32_t M0 = 0u, typename XOF>
__device__ __forceinline__ void qw4n_v19_dot(uint32_t row, const Qw4nV16X& xc, const XOF& xof, uint32_t mode,
                                             uint32_t li, uint32_t L, Qw4nV18Pipe<NM, 1u>& pf,
                                             float (&v)[NM][1][NR]) {
    if (mode == kQw4V16XF32) {
        qw4n_v19_body<NM, NR, kQw4V16XF32, M0>(row, xc, xof, li, L, pf, v);
    } else if (mode == kQw4V16XBF16) {
        qw4n_v19_body<NM, NR, kQw4V16XBF16, M0>(row, xc, xof, li, L, pf, v);
    } else {
        qw4n_v19_body<NM, NR, kQw4V16XGlb, M0>(row, xc, xof, li, L, pf, v);
    }
    qw4n_v18_reduce<NM, 1u, NR>(v, L);
}

// == qw4n_v18_gate_up_rows<1, NR> (same epilogue), weights via qw4n_v19_mbase + row.
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v19_gate_up_rows(uint32_t row, const uint4* sx, const uint16_t* x,
                                                      const Qw4nV16Meta& meta, uint32_t mode, uint32_t k, uint32_t li,
                                                      uint32_t L, Qw4nV18Pipe<2u, 1u>& pf, const float (&s_st)[2],
                                                      uint32_t K, uint32_t d_ff, uint16_t* h) {
    const Qw4nV18XoffSmem xof{meta.xoff};
    const Qw4nV16X        xc = qw4n_v18_xsrc<NR>(sx, x, xof, k);
    float                 v[2][1][NR];
    qw4n_v19_dot<2u, NR>(row, xc, xof, mode, li, L, pf, v);
    if (li != 0u) {
        return; // only group lane 0 holds the row totals
    }
    const uint32_t n = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L; // == the kernel's n0 (N = 1)
    const uint32_t K_ep    = static_cast<const volatile uint32_t*>(qw4n_v19_kdff)[0];
    const uint32_t dff_ep  = static_cast<const volatile uint32_t*>(qw4n_v19_kdff)[1];
    if (n >= dff_ep) {
        return;
    }
    uint16_t* const       h_ep = reinterpret_cast<uint16_t*>(static_cast<const volatile uint64_t*>(&qw4n_v19_h_ptr)[0]);
    const volatile float* ss   = s_st;
    const float           stg  = ss[0];
    const float           stu  = ss[1];
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        const float g  = qw4_rA(__fmul_rn(v[0][0][a], stg));
        const float u  = qw4_rA(__fmul_rn(v[1][0][a], stu));
        const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
        h_ep[(uint64_t(meta.act_r[a]) * K_ep + meta.act_slot[a]) * dff_ep + n] = qw4_f2bf(hv);
    }
}

// == qw4n_v18_down_rows<1, NR> (same epilogue; sdn == st_down[e] from qw4n_v19_sdn, n0 / G recomputed).
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v19_down_rows(uint32_t row, const uint4* sx, const uint16_t* hsrc,
                                                   const Qw4nV16Meta& meta, uint32_t mode, uint32_t k, uint32_t li,
                                                   uint32_t L, Qw4nV18Pipe<1u, 1u>& pf, uint32_t K, uint32_t d_model,
                                                   const uint16_t* wts, uint16_t* y) {
    const Qw4nV18XoffSmem xof{meta.xoff};
    const Qw4nV16X        xc = qw4n_v18_xsrc<NR>(sx, hsrc, xof, k);
    float                 v[1][1][NR];
    qw4n_v19_dot<1u, NR>(row, xc, xof, mode, li, L, pf, v);
    if (li != 0u) {
        return; // only group lane 0 holds the row totals
    }
    const uint32_t n = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L; // == the kernel's n0 (N = 1)
    if (n >= d_model) {
        return;
    }
    const float sdn = qw4n_v19_sdn;
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        const uint64_t p_idx = uint64_t(meta.act_r[a]) * K + meta.act_slot[a];
        const float    wk    = qw4_bf2f(wts[p_idx]);
        const float    d     = qw4_rA(__fmul_rn(v[0][0][a], sdn));
        y[p_idx * d_model + n] = qw4_f2bf(__fmul_rn(d, wk));
    }
}

// Block-uniform n_act (1..MAX_R) -> exactly-NR-row body, as an if-chain over compile-time NR (the v0.18.0 MAX_R <= 4
// kernels keep their explicit switches).
template <uint32_t NR, uint32_t MAX_R>
__device__ __forceinline__ void qw4n_v19_gate_up_any(uint32_t n_act, uint32_t row, const uint4* sx, const uint16_t* x,
                                                     const Qw4nV16Meta& meta, uint32_t mode, uint32_t k, uint32_t li,
                                                     uint32_t L, Qw4nV18Pipe<2u, 1u>& pf, const float (&s_st)[2],
                                                     uint32_t K, uint32_t d_ff, uint16_t* h) {
    if constexpr (NR >= MAX_R) {
        qw4n_v19_gate_up_rows<MAX_R>(row, sx, x, meta, mode, k, li, L, pf, s_st, K, d_ff, h);
    } else {
        if (n_act == NR) { // block-uniform
            qw4n_v19_gate_up_rows<NR>(row, sx, x, meta, mode, k, li, L, pf, s_st, K, d_ff, h);
        } else {
            qw4n_v19_gate_up_any<NR + 1u, MAX_R>(n_act, row, sx, x, meta, mode, k, li, L, pf, s_st, K, d_ff, h);
        }
    }
}

template <uint32_t NR, uint32_t MAX_R>
__device__ __forceinline__ void qw4n_v19_down_any(uint32_t n_act, uint32_t row, const uint4* sx, const uint16_t* hsrc,
                                                  const Qw4nV16Meta& meta, uint32_t mode, uint32_t k, uint32_t li,
                                                  uint32_t L, Qw4nV18Pipe<1u, 1u>& pf, uint32_t K, uint32_t d_model,
                                                  const uint16_t* wts, uint16_t* y) {
    if constexpr (NR >= MAX_R) {
        qw4n_v19_down_rows<MAX_R>(row, sx, hsrc, meta, mode, k, li, L, pf, K, d_model, wts, y);
    } else {
        if (n_act == NR) { // block-uniform
            qw4n_v19_down_rows<NR>(row, sx, hsrc, meta, mode, k, li, L, pf, K, d_model, wts, y);
        } else {
            qw4n_v19_down_any<NR + 1u, MAX_R>(n_act, row, sx, hsrc, meta, mode, k, li, L, pf, K, d_model, wts, y);
        }
    }
}

// ===============================================================================================================
// v0.20 rows 7..8 routed gate_up (qw4_nvfp4_moe_gate_up_v18<7 | 8> ONLY; MAX_R <= 6 kernels never reach this code).
// gate and up run as two SEQUENTIAL NM = 1 half-quarter dots (the down_v18<7 | 8> body, M0 = 0 then M0 = 1) instead
// of one NM = 2 dot: live across each pass loop 2 NR accumulators + the 1-matrix pipe (pf / qc / sw / hs) instead
// of 4 NR + the 2-matrix pipe (NR = 8: 27 fewer live registers => STACK:0 / LOCAL:0 at <= 128). Every (matrix, row)
// chain keeps its fmaf sequence and its L-lane reduction (the matrix interleave was schedule only) => BITWISE ==
// qw4n_v19_gate_up_rows. Same activation reads, same weight / scale loads (up's pass 0 issued after the gate dot
// with the qw4n_v18_prefetch predicates), no extra barrier.
// The gate value is NOT held in registers across the up dot: rA(silu(rA(g * st_gate))) is a BF16 value by definition
// (qw4_rA == qw4_bf2f o qw4_f2bf), so the storing lane writes b = qw4_f2bf(silu(rA(g * st_gate))) into its own h
// element and re-reads it after the up dot (volatile: never forwarded into a register across the loop); qw4_bf2f(b)
// is BITWISE the in-register qw4_rA(qw4_silu(g)) (incl. NaN / inf / -0). Each h element has exactly one writer
// (the expert's row owner), read back by the same thread (program order).
// ===============================================================================================================
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v20_gate_up_rows(uint32_t row, const uint4* sx, const uint16_t* x,
                                                      const Qw4nV16Meta& meta, uint32_t mode, uint32_t k, uint32_t li,
                                                      uint32_t L, Qw4nV18Pipe<1u, 1u>& pf, const float (&s_st)[2]) {
    const Qw4nV18XoffSmem xof{meta.xoff};
    const Qw4nV16X        xc = qw4n_v18_xsrc<NR>(sx, x, xof, k);
    {
        float vg[1][1][NR];
        qw4n_v19_dot<1u, NR, 0u>(row, xc, xof, mode, li, L, pf, vg); // gate (pass 0 prefetched by the kernel)
        if (li == 0u) { // only group lane 0 holds the row totals
            const uint32_t n      = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L; // == the kernel's n0 (N = 1)
            const uint32_t K_ep   = static_cast<const volatile uint32_t*>(qw4n_v19_kdff)[0];
            const uint32_t dff_ep = static_cast<const volatile uint32_t*>(qw4n_v19_kdff)[1];
            if (n < dff_ep) {
                uint16_t* const h_ep =
                    reinterpret_cast<uint16_t*>(static_cast<const volatile uint64_t*>(&qw4n_v19_h_ptr)[0]);
                const volatile float* ss  = s_st;
                const float           stg = ss[0];
#pragma unroll
                for (uint32_t a = 0u; a < NR; ++a) {
                    const float g = qw4_rA(__fmul_rn(vg[0][0][a], stg));
                    h_ep[(uint64_t(meta.act_r[a]) * K_ep + meta.act_slot[a]) * dff_ep + n] = qw4_f2bf(qw4_silu(g));
                }
            }
        }
    }
    // up: pass-0 chunk li / superpass-0 scale word li (== qw4n_v18_prefetch for matrix 1).
    const uint32_t nchunks = k >> 5;
    pf.q[0][0] = (li < nchunks) ? __ldcs(qw4n_v19_w(1u, row, k) + li) : make_uint4(0u, 0u, 0u, 0u);
    pf.s[0][0] = (2u * li < nchunks) ? __ldcs(qw4n_v19_sb(1u, row, k) + li) : 0u;
    float vu[1][1][NR];
    qw4n_v19_dot<1u, NR, 1u>(row, xc, xof, mode, li, L, pf, vu);
    if (li != 0u) {
        return; // only group lane 0 holds the row totals
    }
    const uint32_t n      = blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L; // == the kernel's n0 (N = 1)
    const uint32_t K_ep   = static_cast<const volatile uint32_t*>(qw4n_v19_kdff)[0];
    const uint32_t dff_ep = static_cast<const volatile uint32_t*>(qw4n_v19_kdff)[1];
    if (n >= dff_ep) {
        return;
    }
    uint16_t* const          h_ep = reinterpret_cast<uint16_t*>(static_cast<const volatile uint64_t*>(&qw4n_v19_h_ptr)[0]);
    const volatile uint16_t* h_rd = h_ep;
    const volatile float*    ss   = s_st;
    const float              stu  = ss[1];
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        const uint64_t i  = (uint64_t(meta.act_r[a]) * K_ep + meta.act_slot[a]) * dff_ep + n;
        const float    gs = qw4_bf2f(static_cast<uint16_t>(h_rd[i])); // == qw4_rA(qw4_silu(g)) BITWISE
        const float    u  = qw4_rA(__fmul_rn(vu[0][0][a], stu));
        h_ep[i]           = qw4_f2bf(__fmul_rn(gs, u));
    }
}

template <uint32_t NR, uint32_t MAX_R>
__device__ __forceinline__ void qw4n_v20_gate_up_any(uint32_t n_act, uint32_t row, const uint4* sx, const uint16_t* x,
                                                     const Qw4nV16Meta& meta, uint32_t mode, uint32_t k, uint32_t li,
                                                     uint32_t L, Qw4nV18Pipe<1u, 1u>& pf, const float (&s_st)[2]) {
    if constexpr (NR >= MAX_R) {
        qw4n_v20_gate_up_rows<MAX_R>(row, sx, x, meta, mode, k, li, L, pf, s_st);
    } else {
        if (n_act == NR) { // block-uniform
            qw4n_v20_gate_up_rows<NR>(row, sx, x, meta, mode, k, li, L, pf, s_st);
        } else {
            qw4n_v20_gate_up_any<NR + 1u, MAX_R>(n_act, row, sx, x, meta, mode, k, li, L, pf, s_st);
        }
    }
}

// ===============================================================================================================
// v0.20 rows 7..8 GEMV (qw4_nvfp4_gemv_v18<7 | 8> ONLY): the v0.19.0 half-quarter body (NM = 1, M0 = 0) instead of
// qw4n_v18_body<1, 1, NR, *, x-outer>: 4 + 4 dequant / activation floats instead of 8 + 8, no 64-bit row pointers
// (selected partition's {w, s_block} in __shared__ qw4n_v19_mbase, row = min(n0, n - 1) => the SAME addresses as
// qw4n_v18_mat), and no field of the selected partition live across the pass loop: thread 0 publishes {y, n,
// y_stride, blk0, ts} (ts == s_tensor ? s_tensor[0] : tensor_scale, the same value the storing lanes read) before
// staging; the storing lanes re-read them (volatile) after the dot. Published by the staging barrier (SMEM modes) or
// one block-uniform barrier (kQw4V16XGlb: qw4n_v18_stage returns without one). Activation offsets a * x_stride
// (Qw4nV18XoffStride, kQw4V16XGlb only). Per lane / reduction / epilogue BITWISE == the rows 5..6 x-outer path.
// ===============================================================================================================
__shared__ uint64_t qw4n_v20_gemv_y;     // selected partition's y
__shared__ uint32_t qw4n_v20_gemv_ep[4]; // {n, y_stride, blk0, float bits of ts}

// kQw4V16XGlb row bases x + a * x_stride (a < NR), published by thread 0 before staging (fenced by the staging /
// kQw4V16XGlb barrier) and re-read (volatile LDS) per access: x_stride is loop-invariant and a a constant, so the
// in-register form let ptxas hoist NR 64-bit row pointers (2 NR registers) across the pass loop (the routed kernels
// read xoff[a] from __shared__ and never could). kQw4V16XGlb only (R * k * 2 > dynamic SMEM), off the hot path.
__shared__ uint64_t qw4n_v20_gemv_xrow[::stator::qwen4::nvfp4::detail::kNvfp4V20MaxRows];

// == qw4n_v19_x4<MODE>(xc, MODE == kQw4V16XGlb ? xof(a) : 0, a * rs, (xc.x16 >> a) & 1u, c, q, h, xf) (same loads,
// same values): each mode derives only its own operands at the use site (SMEM modes: a * rs from xc.k, never x16 /
// xof; kQw4V16XGlb: row base qw4n_v20_gemv_xrow[a] == xc.xg + xof(a) and its 16-byte alignment == bit a of xc.x16
// (qw4n_v18_xsrc's test on the same address), never rs / xof / x16) => the same addresses, load widths and values.
template <uint32_t MODE>
__device__ __forceinline__ void qw4n_v20_x4(const Qw4nV16X& xc, const Qw4nV18XoffStride& xof, uint32_t a, uint32_t c,
                                            uint32_t q, uint32_t h, float* xf) {
    if constexpr (MODE == kQw4V16XF32) {
        qw4n_v19_x4<MODE>(xc, 0ull, a * (xc.k >> 2), 0u, c, q, h, xf);
    } else if constexpr (MODE == kQw4V16XBF16) {
        qw4n_v19_x4<MODE>(xc, 0ull, a * (xc.k >> 3), 0u, c, q, h, xf);
    } else {
        const uint64_t  base = static_cast<const volatile uint64_t*>(qw4n_v20_gemv_xrow)[a];
        const uint16_t* xr   = reinterpret_cast<const uint16_t*>(base) + uint64_t(c) * 32u + q * 8u + h * 4u;
        uint2           xq;
        if ((base & 15u) == 0u) { // 16-byte aligned row => 8-byte aligned half
            xq = __ldg(reinterpret_cast<const uint2*>(xr));
        } else {
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr); // rows are 4-byte aligned
            xq = make_uint2(__ldg(&x32[0]), __ldg(&x32[1]));
        }
        qw4_unpack4(xq, xf);
    }
}

// qw4n_v19_body<1, NR, MODE, 0, Qw4nV18XoffStride> for the rows-7..8 GEMV ONLY (the routed v0.19 / v0.20 kernels keep
// qw4n_v19_body): same loads, same shuffles, same per-(row, q, h) fmaf chains into a0 (q < 2) / a1 (q >= 2), same
// final __fadd_rn => BITWISE == qw4n_v19_body. Loop-invariant shift scalars (k >> 5, the mode's row stride, the
// scale-halfword shift) are formed at their use sites instead of as named locals held across the pass loop.
template <uint32_t NR, uint32_t MODE>
__device__ __forceinline__ void qw4n_v20_gemv_body(uint32_t row, const Qw4nV16X& xc, const Qw4nV18XoffStride& xof,
                                                   uint32_t li, uint32_t L, Qw4nV18Pipe<1u, 1u>& pf,
                                                   float (&v)[1][1][NR]) {
    const uint32_t k     = xc.k;
    const uint32_t npass = ((k >> 5) + L - 1u) / L; // identical for every lane of the warp
    float          a0[NR];
    float          a1[NR];
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        a0[a] = 0.0f;
        a1[a] = 0.0f;
    }
    uint32_t sw = 0u;
    for (uint32_t p = 0u; p < npass; ++p) {
        const uint32_t c = p * L + li;
        uint4          qc;
        {
            const uint32_t si = ((p >> 1) + 1u) * L + li; // this lane's scale word of the NEXT superpass
            if ((p & 1u) == 0u) { // superpass start: consume the prefetched word, prefetch the next superpass's
                sw         = pf.s[0][0];
                pf.s[0][0] = (2u * si < (k >> 5)) ? __ldcs(qw4n_v19_sb(0u, row, k) + si) : 0u;
            }
            qc = pf.q[0][0];
            if (c + L < (k >> 5)) {
                pf.q[0][0] = __ldcs(qw4n_v19_w(0u, row, k) + (c + L));
            }
        }
        // == qw4n_v19_body: executed by every lane (converged shuffles), also past the row end.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t hs;
        {
            const uint32_t word = __shfl_sync(kQw4FullMask, sw, int((p & 1u) * (L >> 1) + (li >> 1)), int(L));
            const uint16_t s16  = static_cast<uint16_t>(word >> ((li & 1u) << 4));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(s16));
        }
#else
        const uint16_t s16 = static_cast<uint16_t>(
            __shfl_sync(kQw4FullMask, sw, int((p & 1u) * (L >> 1) + (li >> 1)), int(L)) >> ((li & 1u) << 4));
#endif
        if (c < (k >> 5)) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                const uint32_t sb_q = (q < 2u) ? ((hs & 0x0000FFFFu) | (hs << 16)) : ((hs >> 16) | (hs & 0xFFFF0000u));
                const uint32_t wq   = qw4n_v19_scrub(qw4n_v18_word(qc, q));
#else
                const float    sb_q =
                    qw4_e4m3_to_f32((q < 2u) ? (uint32_t(s16) & 0xFFu) : (uint32_t(s16) >> 8));
                const uint32_t wq = qw4n_v18_word(qc, q);
#endif
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    float wf[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    qw4n_v19_dq4_h2(wq, h, sb_q, wf);
#else
                    qw4n_v19_dq4_scalar(wq, h, sb_q, wf);
#endif
#pragma unroll
                    for (uint32_t a = 0u; a < NR; ++a) {
                        float xf[4];
                        qw4n_v20_x4<MODE>(xc, xof, a, c, q, h, xf);
                        float s = (q < 2u) ? a0[a] : a1[a];
#pragma unroll
                        for (uint32_t e = 0u; e < 4u; ++e) {
                            s = fmaf(wf[e], xf[e], s);
                        }
                        if (q < 2u) {
                            a0[a] = s;
                        } else {
                            a1[a] = s;
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        v[0][0][a] = __fadd_rn(a0[a], a1[a]);
    }
}

// == qw4n_v19_dot<1, NR, 0> with qw4n_v20_gemv_body (same mode dispatch, same qw4n_v18_reduce).
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v20_gemv_dot(uint32_t row, const Qw4nV16X& xc, const Qw4nV18XoffStride& xof,
                                                  uint32_t mode, uint32_t li, uint32_t L, Qw4nV18Pipe<1u, 1u>& pf,
                                                  float (&v)[1][1][NR]) {
    if (mode == kQw4V16XF32) {
        qw4n_v20_gemv_body<NR, kQw4V16XF32>(row, xc, xof, li, L, pf, v);
    } else if (mode == kQw4V16XBF16) {
        qw4n_v20_gemv_body<NR, kQw4V16XBF16>(row, xc, xof, li, L, pf, v);
    } else {
        qw4n_v20_gemv_body<NR, kQw4V16XGlb>(row, xc, xof, li, L, pf, v);
    }
    qw4n_v18_reduce<1u, 1u, NR>(v, L);
}

template <uint32_t NR>
__device__ __forceinline__ void qw4n_v20_gemv_rows(uint4* sx, const uint16_t* x, uint16_t* hc_x,
                                                   const uint16_t* hc_inj, const Qw4NvxV16P& p) {
    static_assert(::stator::qwen4::nvfp4::detail::kNvfp4V19GemvNLarge == 1u, "rows 7..8 GEMV: N == 1 (host grid)");
    Qw4NvxV16Proj pr   = p.proj[0];
    uint32_t      blk0 = 0u;
#pragma unroll
    for (uint32_t i = 1u; i < ::stator::qwen4::nvfp4::kNvfp4MultiMaxProj; ++i) {
        if (i < p.n_proj && blockIdx.x >= p.proj[i - 1u].blk_end) { // block-uniform
            blk0 = p.proj[i - 1u].blk_end;
            pr   = p.proj[i];
        }
    }
    const uint32_t L   = pr.lanes; // 2..32
    const uint32_t li  = threadIdx.x & (L - 1u);
    // N = 1: n0 == (blockIdx.x - blk0) * G + threadIdx.x / L; tail rows recompute the last row (never stored).
    const uint32_t row = qw4_minu((blockIdx.x - blk0) * (kQw4V16Threads / L) + threadIdx.x / L, pr.n - 1u);
    Qw4nV18Pipe<1u, 1u> pf;
    {
        const Qw4nV18Mat mats[1][1] = {{qw4n_v18_mat(pr.w, pr.s_block, row, p.k)}};
        qw4n_v18_prefetch<1u, 1u>(mats, li, p.k >> 5, pf); // in flight across the staging barrier
    }
    if (threadIdx.x == 0u) {
        qw4n_v19_mbase[0]    = reinterpret_cast<uint64_t>(pr.w);
        qw4n_v19_mbase[1]    = reinterpret_cast<uint64_t>(pr.s_block);
        qw4n_v20_gemv_y      = reinterpret_cast<uint64_t>(pr.y);
        qw4n_v20_gemv_ep[0]  = pr.n;
        qw4n_v20_gemv_ep[1]  = pr.y_stride;
        qw4n_v20_gemv_ep[2]  = blk0;
        qw4n_v20_gemv_ep[3]  = __float_as_uint((pr.s_tensor != nullptr) ? pr.s_tensor[0] : pr.tensor_scale);
        if constexpr (NR == 7u) { // qw4n_v20_gemv_dot only (see below)
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) { // == xc.xg + xof(a) (kQw4V16XGlb row bases)
                qw4n_v20_gemv_xrow[a] = reinterpret_cast<uint64_t>(x + uint64_t(a) * p.x_stride);
            }
        }
    }
    const Qw4nV18XoffStride xof{p.x_stride}; // row a at a * x_stride (kQw4V16XGlb only)
    const uint32_t          mode = qw4n_v18_stage<NR>(sx, x, xof, p.k);
    if (mode == kQw4V16XGlb) { // block-uniform; the SMEM modes are published by the staging barrier
        __syncthreads();
    }
    const Qw4nV16X xc = qw4n_v18_xsrc<NR>(sx, x, xof, p.k);
    float          v[1][1][NR];
    // Per-NR engine (spark2 cuobjdump, both BITWISE == the rows-5..6 x-outer path): NR = 7 is STACK:0 only with
    // qw4n_v20_gemv_dot (+ qw4n_v20_gemv_xrow); NR = 8 is STACK:0 only with qw4n_v19_dot (6a9ebfd codegen, no
    // qw4n_v20_gemv_xrow reference: the v20 engine tips it to STACK:16).
    if constexpr (NR == 7u) {
        qw4n_v20_gemv_dot<NR>(row, xc, xof, mode, li, L, pf, v);
    } else {
        qw4n_v19_dot<1u, NR>(row, xc, xof, mode, li, L, pf, v);
    }
    if (li != 0u) {
        return; // only group lane 0 holds the row totals
    }
    const volatile uint32_t* ep  = qw4n_v20_gemv_ep;
    const uint32_t           pn  = ep[0];
    const uint32_t           b0  = ep[2];
    const uint32_t           n   = (blockIdx.x - b0) * (kQw4V16Threads / L) + threadIdx.x / L;
    if (n >= pn) {
        return;
    }
    const uint64_t ys = ep[1];
    const float    ts = __uint_as_float(ep[3]);
    void* const    y  = reinterpret_cast<void*>(static_cast<const volatile uint64_t*>(&qw4n_v20_gemv_y)[0]);
    if (p.out_f32 != 0u) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            reinterpret_cast<float*>(y)[uint64_t(a) * ys + n] = __fmul_rn(v[0][0][a], ts);
        }
    } else {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            reinterpret_cast<uint16_t*>(y)[uint64_t(a) * ys + n] = qw4_f2bf(__fmul_rn(v[0][0][a], ts));
        }
        if (p.hc_fuse != 0u) {
            // Same ptxas 13.0.88 sm_121a uniform-ULEA workaround as qw4_nvfp4_gemv_v16 (rolled row loop, walked
            // hc_inj row pointer): unrolled power-of-2 row offsets on `hc_inj` lose the high 32 address bits.
            const uint16_t* inj_row = hc_inj;
#pragma unroll 1
            for (uint32_t a = 0u; a < NR; ++a) {
                const float yv = qw4_bf2f(reinterpret_cast<const uint16_t*>(y)[uint64_t(a) * ys + n]);
#pragma unroll 1
                for (uint32_t s = 0u; s < p.hc_count; ++s) {
                    const uint64_t xi  = uint64_t(a) * p.hc_row_stride + uint64_t(s) * pn + n;
                    const float    inj = qw4_bf2f(inj_row[s]);
                    hc_x[xi]           = qw4_hc_write_elem(hc_x[xi], yv, inj);
                }
                inj_row += p.inj_stride;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_gate_up_v18<MAX_R> (R = 1..4, L = lanes <= 32): == qw4_nvfp4_moe_gate_up_v16<MAX_R> BITWISE.
// v0.19.0: also MAX_R = 5, 6 (N = 1, x-outer; == qw4_nvfp4_moe_gate_up_v16<8> restricted to R rows, BITWISE).
// v0.20: also MAX_R = 7, 8 (same v0.19.0 half-quarter engine, gate then up as two sequential NM = 1 dots
// (qw4n_v20_gate_up_rows: 2 NR accumulators + a 1-matrix pipe live, == down_v18<7 | 8>), weight bases in __shared__
// qw4n_v19_mbase, epilogue metadata in __shared__, gate value stashed exactly in h => STACK:0 / LOCAL:0).
// Grid: (ceil(I / ((256 / L) * N)), R * k | k) x 256 threads, N = nvfp4_v18_gate_up_n(MAX_R) (2 for R = 1, else 1).
// Order: expert id -> weight / scale prefetch (2 matrices x N rows) -> tensor scales -> meta barrier -> staging.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t MAX_R>
__launch_bounds__(kQw4V16Threads, 2)
__global__ void qw4_nvfp4_moe_gate_up_v18(const uint16_t* x, const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* h, Qw4NvxExpert p, uint32_t lanes) {
    static_assert(MAX_R >= 1u && MAX_R <= ::stator::qwen4::nvfp4::detail::kNvfp4V20MaxRows, "V2 MoE: rows 1..8");
    // == nvfp4_v18_gate_up_n(MAX_R) (host function: the device code reads only the constants).
    constexpr uint32_t N = (MAX_R <= 1u) ? ::stator::qwen4::nvfp4::detail::kNvfp4V18GateUpNSmall
                                         : ::stator::qwen4::nvfp4::detail::kNvfp4V18GateUpNLarge;
    __shared__ Qw4nV16Meta  meta;
    __shared__ float        s_st[2]; // st_gate[e], st_up[e] (read by the storing lanes in the epilogue only)
    extern __shared__ uint4 sx[];
    const uint32_t          K = qw4_minu(p.top_k, 16u);
    int32_t                 e = -1;
    if (!qw4n_v18_expert<MAX_R>(ids, union_ids, union_count, p, K, &e)) {
        return; // block-uniform
    }
    // v0.20 rows 7..8: gate / up as two sequential NM = 1 dots (qw4n_v20_gate_up_rows) => only the gate matrix's
    // pass 0 is prefetched across the barriers (up's is issued after the gate dot).
    constexpr bool     kSplit = MAX_R > ::stator::qwen4::nvfp4::detail::kNvfp4V19MaxRows;
    constexpr uint32_t NPF    = kSplit ? 1u : 2u;
    const uint32_t     L      = lanes; // 2..32
    const uint32_t     li     = threadIdx.x & (L - 1u);
    Qw4nV18Mat         mats[NPF][N];
    {
        const uint32_t G  = kQw4V16Threads / L;
        const uint32_t n0 = blockIdx.x * (N * G) + threadIdx.x / L; // recomputed by the epilogue (not kept live)
#pragma unroll
        for (uint32_t j = 0u; j < N; ++j) {
            const uint64_t row = uint64_t(e) * p.d_ff + qw4_minu(n0 + j * G, p.d_ff - 1u);
            mats[0][j]         = qw4n_v18_mat(w.w_gate, w.sb_gate, row, p.d_model);
            if constexpr (!kSplit) {
                mats[NPF - 1u][j] = qw4n_v18_mat(w.w_up, w.sb_up, row, p.d_model);
            }
        }
    }
    Qw4nV18Pipe<NPF, N> pf;
    qw4n_v18_prefetch<NPF, N>(mats, li, p.d_model >> 5, pf); // in flight across the meta + staging barriers
    if (threadIdx.x == 0u) {
        // Published by the __syncthreads() inside qw4n_v18_meta below (no extra barrier).
        s_st[0] = w.st_gate[e];
        s_st[1] = w.st_up[e];
        if constexpr (MAX_R > ::stator::qwen4::nvfp4::detail::kNvfp4V18MaxRows) {
            // v0.19.0 rows 5..6: expert e's row-0 byte bases (== qw4n_v18_mat(.., e * d_ff + local, d_model) - local).
            const uint64_t er = uint64_t(e) * p.d_ff;
            qw4n_v19_mbase[0] = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(w.w_gate) +
                                                           er * (p.d_model >> 1));
            qw4n_v19_mbase[1] = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(w.sb_gate) +
                                                           er * (p.d_model >> 4));
            qw4n_v19_mbase[2] = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(w.w_up) +
                                                           er * (p.d_model >> 1));
            qw4n_v19_mbase[3] = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(w.sb_up) +
                                                           er * (p.d_model >> 4));
            qw4n_v19_h_ptr   = reinterpret_cast<uint64_t>(h);
            qw4n_v19_kdff[0] = K;
            qw4n_v19_kdff[1] = p.d_ff;
        }
    }
    qw4n_v18_meta<MAX_R>(meta, ids, e, union_count, p, K, false, p.x_stride);
    const uint32_t n_act = meta.n_act;
    if (n_act == 0u) {
        return; // block-uniform (meta visible after the barrier)
    }
    const uint32_t mode = qw4n_v16_stage(sx, x, meta.xoff, n_act, p.d_model, true);
    if constexpr (MAX_R == 1u) {
        qw4n_v18_gate_up_rows<N, 1u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
    } else if constexpr (MAX_R == 2u) {
        if (n_act == 1u) {
            qw4n_v18_gate_up_rows<N, 1u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
        } else {
            qw4n_v18_gate_up_rows<N, 2u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
        }
    } else if constexpr (MAX_R == 3u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v18_gate_up_rows<N, 1u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
                break;
            case 2u:
                qw4n_v18_gate_up_rows<N, 2u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
                break;
            default:
                qw4n_v18_gate_up_rows<N, 3u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
                break;
        }
    } else if constexpr (MAX_R == 4u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v18_gate_up_rows<N, 1u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
                break;
            case 2u:
                qw4n_v18_gate_up_rows<N, 2u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
                break;
            case 3u:
                qw4n_v18_gate_up_rows<N, 3u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
                break;
            default:
                qw4n_v18_gate_up_rows<N, 4u>(mats, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
                break;
        }
    } else { // v0.19.0 MAX_R = 5, 6 / v0.20 MAX_R = 7, 8 (n_act in 1..MAX_R: meta counts rows < min(p.rows, MAX_R))
        static_assert(N == 1u, "v0.19.0 / v0.20 rows 5..8: N == 1");
        // Expert-local row of mats[*][0] (the 64-bit `mats` die after the prefetch; the loop uses qw4n_v19_mbase).
        const uint32_t row = qw4_minu(blockIdx.x * (kQw4V16Threads / L) + threadIdx.x / L, p.d_ff - 1u);
        if constexpr (kSplit) { // v0.20 rows 7..8: K / d_ff / h read from qw4n_v19_kdff / qw4n_v19_h_ptr
            qw4n_v20_gate_up_any<1u, MAX_R>(n_act, row, sx, x, meta, mode, p.d_model, li, L, pf, s_st);
        } else {
            qw4n_v19_gate_up_any<1u, MAX_R>(n_act, row, sx, x, meta, mode, p.d_model, li, L, pf, s_st, K, p.d_ff, h);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_nvfp4_moe_down_v18<MAX_R> (R = 1..4, L = lanes <= 32): == qw4_nvfp4_moe_down_v16<MAX_R> BITWISE.
// v0.19.0 / v0.20: also MAX_R = 5..8 (v0.19.0 half-quarter engine, N = 1; == qw4_nvfp4_moe_down_v16<8> on R rows).
// Grid: (ceil(D / ((256 / L) * N)), R * k | k) x 256 threads, N = nvfp4_v18_down_n(MAX_R) (2 for R <= 2, else 1;
// Qwen4 D = 2048, L = 8: 64 | 32 rows / block).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t MAX_R>
__launch_bounds__(kQw4V16Threads, 2)
__global__ void qw4_nvfp4_moe_down_v18(const uint16_t* hsrc, const int32_t* ids, const uint16_t* wts, const int32_t* union_ids, const uint32_t* union_count, Qw4NvxPtrs w, uint16_t* y, Qw4NvxExpert p, uint32_t lanes) {
    static_assert(MAX_R >= 1u && MAX_R <= ::stator::qwen4::nvfp4::detail::kNvfp4V20MaxRows, "V2 MoE: rows 1..8");
    // == nvfp4_v18_down_n(MAX_R) (host function: the device code reads only the constants).
    constexpr uint32_t N = (MAX_R <= 2u) ? ::stator::qwen4::nvfp4::detail::kNvfp4V18DownNSmall
                                         : ::stator::qwen4::nvfp4::detail::kNvfp4V18DownNLarge;
    __shared__ Qw4nV16Meta  meta;
    extern __shared__ uint4 sx[];
    const uint32_t          K = qw4_minu(p.top_k, 16u);
    int32_t                 e = -1;
    if (!qw4n_v18_expert<MAX_R>(ids, union_ids, union_count, p, K, &e)) {
        return; // block-uniform
    }
    const uint32_t L  = lanes; // 2..32
    const uint32_t G  = kQw4V16Threads / L;
    const uint32_t li = threadIdx.x & (L - 1u);
    const uint32_t n0 = blockIdx.x * (N * G) + threadIdx.x / L;
    Qw4nV18Mat     mats[1][N];
#pragma unroll
    for (uint32_t j = 0u; j < N; ++j) {
        const uint64_t row = uint64_t(e) * p.d_model + qw4_minu(n0 + j * G, p.d_model - 1u);
        mats[0][j]         = qw4n_v18_mat(w.w_down, w.sb_down, row, p.d_ff);
    }
    Qw4nV18Pipe<1u, N> pf;
    qw4n_v18_prefetch<1u, N>(mats, li, p.d_ff >> 5, pf); // in flight across the meta + staging barriers
    const float sdn = (li == 0u) ? w.st_down[e] : 0.0f;
    if constexpr (MAX_R > ::stator::qwen4::nvfp4::detail::kNvfp4V18MaxRows) {
        if (threadIdx.x == 0u) {
            // v0.19.0 rows 5..6: published by the __syncthreads() inside qw4n_v18_meta below (no extra barrier).
            const uint64_t er = uint64_t(e) * p.d_model; // == qw4n_v18_mat(.., e * d_model + local, d_ff) - local
            qw4n_v19_mbase[0] = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(w.w_down) +
                                                           er * (p.d_ff >> 1));
            qw4n_v19_mbase[1] = reinterpret_cast<uint64_t>(reinterpret_cast<const uint8_t*>(w.sb_down) +
                                                           er * (p.d_ff >> 4));
            qw4n_v19_sdn      = w.st_down[e];
        }
    }
    qw4n_v18_meta<MAX_R>(meta, ids, e, union_count, p, K, true, p.d_ff);
    const uint32_t n_act = meta.n_act;
    if (n_act == 0u) {
        return; // block-uniform (meta visible after the barrier)
    }
    const uint32_t mode = qw4n_v16_stage(sx, hsrc, meta.xoff, n_act, p.d_ff, true);
    if constexpr (MAX_R == 1u) {
        qw4n_v18_down_rows<N, 1u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
    } else if constexpr (MAX_R == 2u) {
        if (n_act == 1u) {
            qw4n_v18_down_rows<N, 1u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
        } else {
            qw4n_v18_down_rows<N, 2u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
        }
    } else if constexpr (MAX_R == 3u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v18_down_rows<N, 1u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
                break;
            case 2u:
                qw4n_v18_down_rows<N, 2u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
                break;
            default:
                qw4n_v18_down_rows<N, 3u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
                break;
        }
    } else if constexpr (MAX_R == 4u) {
        switch (n_act) { // block-uniform
            case 1u:
                qw4n_v18_down_rows<N, 1u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
                break;
            case 2u:
                qw4n_v18_down_rows<N, 2u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
                break;
            case 3u:
                qw4n_v18_down_rows<N, 3u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
                break;
            default:
                qw4n_v18_down_rows<N, 4u>(mats, sx, hsrc, meta, mode, p.d_ff, li, L, pf, n0, G, sdn, K, p.d_model, wts, y);
                break;
        }
    } else { // v0.19.0 MAX_R = 5, 6 / v0.20 MAX_R = 7, 8 (n_act in 1..MAX_R), N == 1
        static_assert(N == 1u, "v0.19.0 / v0.20 rows 5..8: N == 1");
        (void)sdn; // epilogue reads qw4n_v19_sdn (the register copy is dead => its load is eliminated)
        // Expert-local row of mats[0][0] (the 64-bit `mats` die after the prefetch; the loop uses qw4n_v19_mbase).
        const uint32_t row = qw4_minu(n0, p.d_model - 1u);
        qw4n_v19_down_any<1u, MAX_R>(n_act, row, sx, hsrc, meta, mode, p.d_ff, li, L, pf, K, p.d_model, wts, y);
    }
}

// ===============================================================================================================
// v0.21 Wave 2 MULTI_V18 (STATOR_NO_V20_GEMV_MULTI_V18 rollback => the v0.18.0 - v0.20 split: qw4_nvfp4_gemv_v18<R> for
// the L <= 32 partitions + a second, staging qw4_nvfp4_gemv_v16<R, true> launch for the wide L = 64..256 partitions).
//
// qw4_nvfp4_gemv_multi_v18<NR> (rows == NR, 1..8, partitions sharing x; block -> partition via blk_end exactly like
// qw4_nvfp4_gemv_v16 / _v18). Per block (block-uniform branch on the partition's L):
//   * L <= 32 (rows 1..kNvfp4MultiV18FusedMaxRows = 4 only; the launcher never passes such a partition for rows 5..8):
//     qw4n_v21_gemv_v18_rows<NR> == the qw4_nvfp4_gemv_v18<NR> (NR <= 4) body verbatim (N = nvfp4_v18_gemv_n(NR) rows
//     per lane group, prefetch across the staging barrier, same staging mode selection from %dynamic_smem_size, same
//     epilogue) => BITWISE == qw4_nvfp4_gemv_v18<NR> == qw4_nvfp4_gemv_v16<NR, true>.
//   * L = 64..256: qw4n_v21_gemv_glb_rows<NR> == qw4_nvfp4_gemv_v16<NR, true> in its kQw4V16XGlb mode: the same lane
//     -> chunk mapping, weights, activations and per-chain fmaf sequence as qw4n_v16_body<1, NR, true, kQw4V16XGlb>
//     in the v0.19.0 half-quarter order (qw4n_v21_glb_body), then the SAME qw4n_v16_reduce<1, NR, true> (L > 32:
//     qw4_warp_sum, ascending per-warp SMEM sum) and the same epilogue (incl. F32 output and the fused HcWrite with
//     the ptxas ULEA workaround). The v0.9.0 launch staged R * k activations per block for only 256 / L output rows (a
//     block of 4 L = 64 rows staged 24 KiB at R = 3, k = 2048 before its single weight chunk per lane); the __ldg
//     mode reads the identical BF16 words (exact BF16 -> FP32 widening), so the per-row sequence and every output bit
//     are unchanged.
// __launch_bounds__(256, 2) => <= 128 registers; every register array is indexed by unrolled compile-time constants.
// Static SMEM: s_red[8 NR] + qw4n_v20_gemv_{y, ep, xrow} (<= 344 B); dynamic SMEM (V2 staging) <= kNvfp4V20DynSmemMax.
// ===============================================================================================================

// == qw4_nvfp4_gemv_v18<NR> for NR <= kNvfp4MultiV18FusedMaxRows (rows 1..4), copied verbatim so the v0.18.0 kernel
// itself stays untouched. Must be called with a partition of L <= 32 lanes (block-uniform).
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v21_gemv_v18_rows(uint4* sx, const uint16_t* x, uint16_t* hc_x,
                                                       const uint16_t* hc_inj, const Qw4NvxV16P& p) {
    static_assert(NR >= 1u && NR <= ::stator::qwen4::nvfp4::detail::kNvfp4MultiV18FusedMaxRows &&
                      ::stator::qwen4::nvfp4::detail::kNvfp4MultiV18FusedMaxRows <=
                          ::stator::qwen4::nvfp4::detail::kNvfp4V18MaxRows,
                  "V2 copy serves rows 1..4 (the v0.18.0 N = 2, weight-outer qw4_nvfp4_gemv_v18 body)");
    constexpr bool     kR56 = NR > ::stator::qwen4::nvfp4::detail::kNvfp4V18MaxRows; // false (static_assert above)
    // == nvfp4_v18_gemv_n(NR) (host function: the device code reads only the constants).
    constexpr uint32_t N    = kR56 ? ::stator::qwen4::nvfp4::detail::kNvfp4V19GemvNLarge
                                   : ::stator::qwen4::nvfp4::detail::kNvfp4V18GemvN;
    Qw4NvxV16Proj      pr   = p.proj[0];
    uint32_t           blk0 = 0u;
#pragma unroll
    for (uint32_t i = 1u; i < ::stator::qwen4::nvfp4::kNvfp4MultiMaxProj; ++i) {
        if (i < p.n_proj && blockIdx.x >= p.proj[i - 1u].blk_end) { // block-uniform
            blk0 = p.proj[i - 1u].blk_end;
            pr   = p.proj[i];
        }
    }
    const uint32_t L  = pr.lanes; // 2..32
    const uint32_t G  = kQw4V16Threads / L;
    const uint32_t li = threadIdx.x & (L - 1u);
    const uint32_t n0 = (blockIdx.x - blk0) * (N * G) + threadIdx.x / L;
    Qw4nV18Mat     mats[1][N];
#pragma unroll
    for (uint32_t j = 0u; j < N; ++j) {
        // tail rows recompute the last row (never stored)
        mats[0][j] = qw4n_v18_mat(pr.w, pr.s_block, qw4_minu(n0 + j * G, pr.n - 1u), p.k);
    }
    Qw4nV18Pipe<1u, N> pf;
    qw4n_v18_prefetch<1u, N>(mats, li, p.k >> 5, pf); // in flight across the staging barrier
    const Qw4nV18XoffStride xof{p.x_stride}; // row a at a * x_stride (recomputed per use, no NR-entry array)
    const uint32_t          mode = qw4n_v18_stage<NR>(sx, x, xof, p.k);
    const Qw4nV16X          xc   = qw4n_v18_xsrc<NR>(sx, x, xof, p.k);
    float                   v[1][N][NR];
    qw4n_v18_dot<1u, N, NR, kR56>(mats, xc, xof, mode, li, L, pf, v); // x-outer only for rows 5..6
    if (li != 0u) {
        return; // only group lane 0 holds the row totals
    }
    const float ts = (pr.s_tensor != nullptr) ? pr.s_tensor[0] : pr.tensor_scale;
#pragma unroll
    for (uint32_t j = 0u; j < N; ++j) {
        const uint32_t n = n0 + j * G;
        if (n >= pr.n) {
            continue;
        }
        if (p.out_f32 != 0u) {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                reinterpret_cast<float*>(pr.y)[uint64_t(a) * pr.y_stride + n] = __fmul_rn(v[0][j][a], ts);
            }
        } else {
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) {
                reinterpret_cast<uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n] = qw4_f2bf(__fmul_rn(v[0][j][a], ts));
            }
            if (p.hc_fuse != 0u) {
                // Same ptxas 13.0.88 sm_121a uniform-ULEA workaround as qw4_nvfp4_gemv_v16 (rolled row loop, walked
                // hc_inj row pointer): unrolled power-of-2 row offsets on `hc_inj` lose the high 32 address bits.
                const uint16_t* inj_row = hc_inj;
#pragma unroll 1
                for (uint32_t a = 0u; a < NR; ++a) {
                    const float yv = qw4_bf2f(reinterpret_cast<const uint16_t*>(pr.y)[uint64_t(a) * pr.y_stride + n]);
#pragma unroll 1
                    for (uint32_t s = 0u; s < p.hc_count; ++s) {
                        const uint64_t xi  = uint64_t(a) * p.hc_row_stride + uint64_t(s) * pr.n + n;
                        const float    inj = qw4_bf2f(inj_row[s]);
                        hc_x[xi]           = qw4_hc_write_elem(hc_x[xi], yv, inj);
                    }
                    inj_row += p.inj_stride;
                }
            }
        }
    }
}

// Half h of the 8 activations of quarter q of chunk c of row a (elements 8 q + 4 h .. + 3), read via __ldg from the row
// base qw4n_v20_gemv_xrow[a] (== x + a * x_stride, published by thread 0 before the block barrier; VOLATILE shared load
// at each use, so no 64-bit row offset is held in registers across the chunk loop). == qw4n_v20_x4<kQw4V16XGlb>: the
// identical BF16 words as qw4n_v16_x8<kQw4V16XGlb> (16-byte aligned row => 8-byte aligned half: one uint2 load; else
// the row is 4-byte aligned: two uint32 loads), so the identical exact BF16 -> FP32 widenings.
__device__ __forceinline__ void qw4n_v21_glb_x4(uint32_t a, uint32_t c, uint32_t q, uint32_t h, float* xf) {
    const uint64_t  base = static_cast<const volatile uint64_t*>(qw4n_v20_gemv_xrow)[a];
    const uint16_t* xr   = reinterpret_cast<const uint16_t*>(base) + uint64_t(c) * 32u + q * 8u + h * 4u;
    uint2           xq;
    if ((base & 15u) == 0u) {
        xq = __ldg(reinterpret_cast<const uint2*>(xr));
    } else {
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xr);
        xq                  = make_uint2(__ldg(&x32[0]), __ldg(&x32[1]));
    }
    qw4_unpack4(xq, xf);
}

// Per-lane partial sums v[0][a] = __fadd_rn(acc0[a], acc1[a]) of ONE weight row (w / sb at row granularity, == the
// qw4n_v16_mat pointers) against NR activation rows, BITWISE == qw4n_v16_body<1, NR, true, kQw4V16XGlb>:
//   * same chunk walk c = li, li + L, ... (< k / 32) with the same one-chunk prefetch (qn / sn: chunk li issued by the
//     caller BEFORE the block barrier, chunk c + L at the top of each iteration);
//   * same weights: cvt.rn.f16x2.e4m3x2 of the chunk's scale pair, the same per-quarter broadcast scale operand, the
//     same E2M1 -0 -> +0 scrub on the full packed word (qw4n_v19_scrub == the scrub of qw4n_v16_dq8_h2) and the same
//     cvt.rn.f16x2.e2m1x2 + mul.rn.f16x2 per byte (qw4n_v19_dq4_h2 == half h of qw4n_v16_dq8_h2);
//   * same per-chain fmaf sequence: for quarter q, half h = 0 then h = 1, elements e = 0..3 => every (row a) chain
//     receives elements 8 q + 0..7 in ascending order into acc0 (q < 2) / acc1 (q >= 2), exactly like the v16 order
//     j = 0..7 (the half split only changes which other chains are interleaved, never a chain's own sequence).
// Live across the loop: 2 NR accumulators + the 5-register prefetch + w / sb (4) + scalars; per step 4 + 4 floats.
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v21_glb_body(const uint4* w, const uint16_t* sb, uint32_t k, uint32_t li,
                                                  uint32_t L, uint4 qn, uint16_t sn, float (&v)[1][NR]) {
    const uint32_t nchunks = k >> 5;
    float          a0[NR];
    float          a1[NR];
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        a0[a] = 0.0f;
        a1[a] = 0.0f;
    }
    for (uint32_t c = li; c < nchunks; c += L) {
        const uint4    qc = qn;
        const uint16_t sc = sn;
        const uint32_t cn = c + L;
        if (cn < nchunks) {
            qn = __ldcs(w + cn);
            sn = __ldcs(sb + cn);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t hs;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(sc));
#endif
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            // == qw4n_v16_body's sb[q >> 1]: low half (elements 0..15) / high half (16..31) broadcast to both lanes.
            const uint32_t sb_q = (q < 2u) ? ((hs & 0x0000FFFFu) | (hs << 16)) : ((hs >> 16) | (hs & 0xFFFF0000u));
            const uint32_t wq   = qw4n_v19_scrub(qw4n_v18_word(qc, q));
#else
            const float    sb_q = qw4_e4m3_to_f32((q < 2u) ? (uint32_t(sc) & 0xFFu) : (uint32_t(sc) >> 8));
            const uint32_t wq   = qw4n_v18_word(qc, q);
#endif
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                float wf[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                qw4n_v19_dq4_h2(wq, h, sb_q, wf);
#else
                qw4n_v19_dq4_scalar(wq, h, sb_q, wf);
#endif
#pragma unroll
                for (uint32_t a = 0u; a < NR; ++a) {
                    float xf[4];
                    qw4n_v21_glb_x4(a, c, q, h, xf);
                    float s = (q < 2u) ? a0[a] : a1[a];
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        s = fmaf(wf[e], xf[e], s);
                    }
                    if (q < 2u) {
                        a0[a] = s;
                    } else {
                        a1[a] = s;
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t a = 0u; a < NR; ++a) {
        v[0][a] = __fadd_rn(a0[a], a1[a]);
    }
}

// == qw4_nvfp4_gemv_v16<NR, true> with activations read from global memory (kQw4V16XGlb, no staging): the same
// partition selection, row mapping (256 / L rows per block, tail groups recompute the last row), per-lane values
// (qw4n_v21_glb_body), reduction (qw4n_v16_reduce<1, NR, true>) and epilogue. Valid for ANY L = 2..256 (BITWISE == v16
// for every L); the launcher uses it for the wide L = 64..256 partitions only. MUST be reached by every thread of the
// block (one publish barrier; qw4n_v16_reduce barriers for L > 32).
// Register discipline (spark2 #350: the v16-body version spilled 8..48 B at NR = 5..8 under (256, 2)): the selected
// partition is only live until the row pointers / prefetch are formed; thread 0 publishes {y, n, y_stride, blk0, ts}
// (qw4n_v20_gemv_y / qw4n_v20_gemv_ep) and the NR activation row bases (qw4n_v20_gemv_xrow) before the barrier, the
// body re-reads the row bases from __shared__ per use, and the storing lanes re-read the epilogue values after the dot.
template <uint32_t NR>
__device__ __forceinline__ void qw4n_v21_gemv_glb_rows(const uint16_t* x, uint16_t* hc_x, const uint16_t* hc_inj,
                                                       const Qw4NvxV16P& p, float* s_red) {
    static_assert(NR >= 1u && NR <= ::stator::qwen4::nvfp4::detail::kNvfp4V20MaxRows, "row bases: 1..8 rows");
    uint32_t        L    = 32u;
    uint32_t        li   = 0u;
    const uint4*    wrow = nullptr;
    const uint16_t* srow = nullptr;
    uint4           qn   = make_uint4(0u, 0u, 0u, 0u);
    uint16_t        sn = 0u;
    {
        Qw4NvxV16Proj pr   = p.proj[0];
        uint32_t      blk0 = 0u;
#pragma unroll
        for (uint32_t i = 1u; i < ::stator::qwen4::nvfp4::kNvfp4MultiMaxProj; ++i) {
            if (i < p.n_proj && blockIdx.x >= p.proj[i - 1u].blk_end) { // block-uniform
                blk0 = p.proj[i - 1u].blk_end;
                pr   = p.proj[i];
            }
        }
        L  = pr.lanes;
        li = threadIdx.x & (L - 1u);
        // tail groups recompute the last row (never stored); == qw4n_v16_mat(pr.w, pr.s_block, nc, k)
        const uint32_t nc = qw4_minu((blockIdx.x - blk0) * (kQw4V16Threads / L) + threadIdx.x / L, pr.n - 1u);
        wrow              = reinterpret_cast<const uint4*>(pr.w + uint64_t(nc) * (p.k >> 1));
        srow              = reinterpret_cast<const uint16_t*>(pr.s_block + uint64_t(nc) * (p.k >> 4));
        if (li < (p.k >> 5)) { // chunk li: in flight across the publish barrier (== qw4n_v16_body's first prefetch)
            qn = __ldcs(wrow + li);
            sn = __ldcs(srow + li);
        }
        if (threadIdx.x == 0u) {
            qw4n_v20_gemv_y     = reinterpret_cast<uint64_t>(pr.y);
            qw4n_v20_gemv_ep[0] = pr.n;
            qw4n_v20_gemv_ep[1] = pr.y_stride;
            qw4n_v20_gemv_ep[2] = blk0;
            qw4n_v20_gemv_ep[3] = __float_as_uint((pr.s_tensor != nullptr) ? pr.s_tensor[0] : pr.tensor_scale);
#pragma unroll
            for (uint32_t a = 0u; a < NR; ++a) { // == x + xoff[a] of qw4_nvfp4_gemv_v16 (xoff[a] = a * x_stride)
                qw4n_v20_gemv_xrow[a] = reinterpret_cast<uint64_t>(x + uint64_t(a) * p.x_stride);
            }
        }
    }
    __syncthreads();
    float v[1][NR];
    qw4n_v21_glb_body<NR>(wrow, srow, p.k, li, L, qn, sn, v);
    qw4n_v16_reduce<1u, NR, true>(v, NR, L, s_red);
    if (li != 0u) {
        return; // only group lane 0 stores (== v16's `li == 0u && n < pr.n`)
    }
    const volatile uint32_t* ep = qw4n_v20_gemv_ep;
    const uint32_t           pn = ep[0];
    const uint32_t           b0 = ep[2];
    const uint32_t           n  = (blockIdx.x - b0) * (kQw4V16Threads / L) + threadIdx.x / L;
    if (n >= pn) {
        return;
    }
    const uint64_t ys = ep[1];
    const float    ts = __uint_as_float(ep[3]);
    void* const    y  = reinterpret_cast<void*>(static_cast<const volatile uint64_t*>(&qw4n_v20_gemv_y)[0]);
    if (p.out_f32 != 0u) {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            reinterpret_cast<float*>(y)[uint64_t(a) * ys + n] = __fmul_rn(v[0][a], ts);
        }
    } else {
#pragma unroll
        for (uint32_t a = 0u; a < NR; ++a) {
            reinterpret_cast<uint16_t*>(y)[uint64_t(a) * ys + n] = qw4_f2bf(__fmul_rn(v[0][a], ts));
        }
        if (p.hc_fuse != 0u) {
            // Same ptxas 13.0.88 sm_121a uniform-ULEA workaround as qw4_nvfp4_gemv_v16 (rolled row loop, walked
            // hc_inj row pointer): unrolled power-of-2 row offsets on `hc_inj` lose the high 32 address bits.
            const uint16_t* inj_row = hc_inj;
#pragma unroll 1
            for (uint32_t a = 0u; a < NR; ++a) {
                const float yv = qw4_bf2f(reinterpret_cast<const uint16_t*>(y)[uint64_t(a) * ys + n]);
#pragma unroll 1
                for (uint32_t s = 0u; s < p.hc_count; ++s) {
                    const uint64_t xi  = uint64_t(a) * p.hc_row_stride + uint64_t(s) * pn + n;
                    const float    inj = qw4_bf2f(inj_row[s]);
                    hc_x[xi]           = qw4_hc_write_elem(hc_x[xi], yv, inj);
                }
                inj_row += p.inj_stride;
            }
        }
    }
}

template <uint32_t NR>
__launch_bounds__(kQw4V16Threads, 2)
__global__ void qw4_nvfp4_gemv_multi_v18(const uint16_t* x, uint16_t* hc_x, const uint16_t* hc_inj, Qw4NvxV16P p) {
    static_assert(NR >= 1u && NR <= ::stator::qwen4::nvfp4::detail::kNvfp4V20MaxRows, "multi_v18 serves rows 1..8");
    static_assert(::stator::qwen4::nvfp4::detail::kNvfp4MultiV18FusedMaxRows <=
                      ::stator::qwen4::nvfp4::detail::kNvfp4V18MaxRows,
                  "the fused V2 branch is the rows 1..4 qw4_nvfp4_gemv_v18 body");
    extern __shared__ uint4 sx[];
    __shared__ float        s_red[kQw4V16Warps * NR];
    if constexpr (NR <= ::stator::qwen4::nvfp4::detail::kNvfp4MultiV18FusedMaxRows) {
        uint32_t L = p.proj[0].lanes;
#pragma unroll
        for (uint32_t i = 1u; i < ::stator::qwen4::nvfp4::kNvfp4MultiMaxProj; ++i) {
            if (i < p.n_proj && blockIdx.x >= p.proj[i - 1u].blk_end) { // block-uniform
                L = p.proj[i].lanes;
            }
        }
        if (L <= ::stator::qwen4::nvfp4::detail::kNvfp4V18MaxLanes) { // block-uniform
            qw4n_v21_gemv_v18_rows<NR>(sx, x, hc_x, hc_inj, p);
            return;
        }
    } else {
        (void)sx; // rows 5..8: wide partitions only (no activation staging)
    }
    qw4n_v21_gemv_glb_rows<NR>(x, hc_x, hc_inj, p, s_red);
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

// Requests the 64 KiB opt-in for one kernel and returns min(cap, its accepted dynamic-SMEM limit). Never called while
// the stream is capturing (see gemv16_dyn_smem_cap).
template <typename F> uint32_t arm_opt_in(F* fn, uint32_t cap) noexcept {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kGemv16SmemOptIn)) !=
        cudaSuccess) {
        (void)cudaGetLastError(); // refused (e.g. < 64 KiB opt-in SMEM): keep the default limit
    }
    cudaFuncAttributes fa{};
    uint32_t           c = 0u;
    if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
        c = fa.maxDynamicSharedSizeBytes > 0 ? static_cast<uint32_t>(fa.maxDynamicSharedSizeBytes) : 0u;
    } else {
        (void)cudaGetLastError();
    }
    return c < cap ? c : cap;
}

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
    // v0.9.0: one armed cap for the legacy 16-row GEMV AND every vec16 kernel (minimum accepted limit), so a single
    // uncaptured call (or prewarm_gemv16_smem) arms all of them and a capture never needs an attribute call.
    uint32_t cap = kGemv16SmemOptIn;
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv<q4::kQw4Nvfp4Gemv16Rows>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<1u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<2u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<3u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<4u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, true>, cap); // v0.11.0 8-row slices
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<q4::kQw4Nvfp4Gemv16Rows, false>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<1u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<2u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<3u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<4u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, true>, cap); // v0.11.0 8-row slices
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<q4::kQw4Nvfp4Gemv16Rows, false>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v16<1u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v16<2u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v16<3u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v16<4u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v16<QW4_MAX_ROWS>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v16<1u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v16<2u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v16<3u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v16<4u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v16<QW4_MAX_ROWS>, cap);
    // v0.18.0 V2 kernels (same staging sizes as the v0.9.0 kernels they replace for rows 1..4).
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v18<1u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v18<2u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v18<3u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v18<4u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v18<1u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v18<2u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v18<3u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v18<4u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v18<1u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v18<2u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v18<3u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v18<4u>, cap);
    // v0.19.0 rows 5..6 (V2 + zero-predicate vec16). Mandatory, not cosmetic: e.g. R = 6, k = 4096 BF16 staging is
    // 48 KiB of dynamic SMEM (+ static meta) => only launchable after the opt-in on THESE kernels.
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v18<5u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v18<6u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v18<5u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_gate_up_v18<6u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v18<5u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_moe_down_v18<6u>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<5u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<6u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<5u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<6u, true>, cap);
    // v0.20 rows 7..8 zero-predicate vec16 (<8, true> is armed above). The V2 qw4_nvfp4_*_v18<7 | 8> kernels need no
    // opt-in: their launchers clamp dynamic staging to kNvfp4V20DynSmemMax (static + dynamic <= 48 KiB).
    cap          = arm_opt_in(q4::qw4_nvfp4_gemv_v16<7u, true>, cap);
    cap          = arm_opt_in(q4::qw4_nvfp4_swiglu_v16<7u, true>, cap);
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

// =================================================================================================================
// v0.9.0 vec16 launchers
// =================================================================================================================
namespace {

static_assert(q4::kQw4V16Threads == kNvfp4V16Threads, "vec16 block size must match the dispatch geometry");
static_assert(q4::kQw4V16Warps * 32u == kNvfp4V16Threads, "vec16 warps per block");

// Dynamic SMEM bytes of a vec16 launch staging `rows` activation rows of k elements: FP32 when rows * k * 4 <= 32 KiB
// (never needs the opt-in), else BF16 when rows * k * 2 <= 32 KiB or <= the armed opt-in cap (0 while cold and
// capturing), else 0 (`__ldg`). Groups of > 128 lanes (one row per block) never stage (no reuse). The device side
// picks its mode from %dynamic_smem_size, and every mode feeds the same values to the same sequence.
size_t v16_smem_bytes(uint32_t rows, uint32_t k, uint32_t min_lanes, uint32_t cap) noexcept {
    if (min_lanes > 128u) {
        return 0u;
    }
    const uint64_t f32b = uint64_t(rows) * k * 4u;
    const uint64_t b16b = f32b / 2u;
    if (f32b <= q4::kQw4V16NoOptInMax) {
        return size_t(f32b);
    }
    if (b16b <= q4::kQw4V16NoOptInMax || b16b <= uint64_t(cap)) {
        return size_t(b16b);
    }
    return 0u;
}

// v0.18.0 V2 block-scale words are 4-byte loads: the s_block base must be 4-byte aligned (every row offset n * k / 16
// is a multiple of 4 because k % 64 == 0). Else the v0.9.0 kernel (2-byte scale-pair loads) serves the launch.
inline bool v18_scales_ok(const void* s_block) noexcept {
    return (reinterpret_cast<uintptr_t>(s_block) & 3u) == 0u;
}

// Rows served by the V2 kernels for the live v0.19.0 / v0.20 flags (re-read on every launch): 1..4 always, 5..6 unless
// STATOR_NO_V19_R56_V18_EXACT, 7..8 unless STATOR_NO_V20_R78_V18_EXACT; never rows > 8.
inline bool v2_rows_live(uint32_t rows) noexcept {
    return nvfp4_v2_rows_ok(rows, r56_v18_exact_enabled(), r78_v18_exact_enabled());
}

static_assert(kNvfp4V18MaxRows <= QW4_MAX_ROWS && kNvfp4V18MaxLanes == 32u, "V2 geometry");
// Grid sizing (host functions) == the kernels' constexpr N selection (MAX_R <= 1 / MAX_R <= 2 on the constants).
static_assert(nvfp4_v18_gate_up_n(1u) == kNvfp4V18GateUpNSmall && nvfp4_v18_gate_up_n(2u) == kNvfp4V18GateUpNLarge &&
                  nvfp4_v18_gate_up_n(4u) == kNvfp4V18GateUpNLarge && nvfp4_v18_down_n(2u) == kNvfp4V18DownNSmall &&
                  nvfp4_v18_down_n(3u) == kNvfp4V18DownNLarge && nvfp4_v18_down_n(4u) == kNvfp4V18DownNLarge,
              "V2 host grid N == kernel N");
// v0.19.0 rows 5..6: the kernels' MAX_R <= 1 / MAX_R <= 2 predicates give N = 1 for MAX_R = 5, 6.
static_assert(kNvfp4V19MaxRows <= QW4_MAX_ROWS && nvfp4_v18_gate_up_n(5u) == kNvfp4V18GateUpNLarge &&
                  nvfp4_v18_gate_up_n(6u) == kNvfp4V18GateUpNLarge && nvfp4_v18_down_n(5u) == kNvfp4V18DownNLarge &&
                  nvfp4_v18_down_n(6u) == kNvfp4V18DownNLarge && kNvfp4V18GateUpNLarge == 1u &&
                  kNvfp4V18DownNLarge == 1u,
              "v0.19.0 V2 rows 5..6: host grid N == kernel N == 1");
// v0.20 rows 7..8: same predicates => N = 1.
static_assert(kNvfp4V20MaxRows == QW4_MAX_ROWS && nvfp4_v18_gate_up_n(7u) == kNvfp4V18GateUpNLarge &&
                  nvfp4_v18_gate_up_n(8u) == kNvfp4V18GateUpNLarge && nvfp4_v18_down_n(7u) == kNvfp4V18DownNLarge &&
                  nvfp4_v18_down_n(8u) == kNvfp4V18DownNLarge,
              "v0.20 V2 rows 7..8: host grid N == kernel N == 1");

} // namespace

// v0.11.0 rows 9..16 => <= 8-row passes (kNvfp4V16SliceRows): slice r0 covers rows [r0, r0 + rr) of x / every y /
// hc_x / hc_inj (each advanced by r0 * its row stride). Full slices run the zero-predicate `<8, true>` instantiation
// (16 FP32 accumulators, 8 * K * 2 B staging = 32 KiB at K = 2048 => 2+ blocks / SM instead of 1); the 1..7-row
// remainder takes the R <= 8 mapping. The per-row sequence never depends on the slice => BITWISE == one 16-row launch.
static_assert(kNvfp4V16SliceRows == QW4_MAX_ROWS, "vec16 slice must be the 8-row exact instantiation");

namespace {

// Sets lanes = nvfp4_v16_lanes(n_i, k) and the cumulative blk_end of the first p.n_proj partitions; returns the grid
// size (*min_lanes = the smallest L).
uint32_t v16_assign_blocks(Qw4Nvfp4V16GemvParams& p, uint32_t* min_lanes) noexcept {
    uint32_t blocks = 0u, ml = kNvfp4V16Threads;
    for (uint32_t i = 0u; i < p.n_proj; ++i) {
        const uint32_t lanes = nvfp4_v16_lanes(p.proj[i].n, p.k);
        p.proj[i].lanes      = lanes;
        blocks += q4::qw4_ceil_div(p.proj[i].n, kNvfp4V16Threads / lanes);
        p.proj[i].blk_end = blocks;
        ml                = lanes < ml ? lanes : ml;
    }
    *min_lanes = ml;
    return blocks;
}

// v0.11.0 vec16 GEMV launch of p (rows / n_proj already clamped): 8-row `<8, true>` slices for rows 9..16 unless
// STATOR_NO_V11_B16_GEMV (one `<16, false>` launch), else one R-row launch.
Status launch_gemv_v16_v11(cudaStream_t st, Qw4Nvfp4V16GemvParams p, const uint16_t* x, uint16_t* hc_x,
                           const uint16_t* hc_inj, uint32_t cap) {
    const uint32_t R         = p.rows;
    uint32_t       min_lanes = kNvfp4V16Threads;
    const uint32_t blocks    = v16_assign_blocks(p, &min_lanes);
    const dim3     grid(blocks), block(kNvfp4V16Threads);
    const bool     r56       = r56_v18_exact_enabled(); // v0.19.0: rows 5..6 => zero-predicate <R, true>
    const bool     r78       = r78_v18_exact_enabled(); // v0.20: rows 7..8 => zero-predicate <R, true>
    if (R > QW4_MAX_ROWS && b16_gemv_enabled()) {
        const uint32_t yb = (p.out_f32 != 0u) ? 4u : 2u;
        for (uint32_t r0 = 0u; r0 < R; r0 += kNvfp4V16SliceRows) {
            const uint32_t        rr = q4::qw4_minu(kNvfp4V16SliceRows, R - r0);
            Qw4Nvfp4V16GemvParams ps = p;
            ps.rows                  = rr;
            for (uint32_t i = 0u; i < ps.n_proj; ++i) {
                ps.proj[i].y = static_cast<void*>(static_cast<char*>(p.proj[i].y) +
                                                  uint64_t(r0) * p.proj[i].y_stride * yb);
            }
            const uint16_t* xs  = x + uint64_t(r0) * p.x_stride;
            uint16_t*       hxs = (hc_x != nullptr) ? hc_x + uint64_t(r0) * p.hc_row_stride : nullptr;
            const uint16_t* his = (hc_inj != nullptr) ? hc_inj + uint64_t(r0) * p.inj_stride : nullptr;
            const size_t    sm  = v16_smem_bytes(rr, p.k, min_lanes, cap);
            switch (rr) {
                case 1u: q4::qw4_nvfp4_gemv_v16<1u, true><<<grid, block, sm, st>>>(xs, hxs, his, ps); break;
                case 2u: q4::qw4_nvfp4_gemv_v16<2u, true><<<grid, block, sm, st>>>(xs, hxs, his, ps); break;
                case 3u: q4::qw4_nvfp4_gemv_v16<3u, true><<<grid, block, sm, st>>>(xs, hxs, his, ps); break;
                case 4u: q4::qw4_nvfp4_gemv_v16<4u, true><<<grid, block, sm, st>>>(xs, hxs, his, ps); break;
                case 5u:
                    if (r56) {
                        q4::qw4_nvfp4_gemv_v16<5u, true><<<grid, block, sm, st>>>(xs, hxs, his, ps);
                    } else {
                        q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, sm, st>>>(xs, hxs, his, ps);
                    }
                    break;
                case 6u:
                    if (r56) {
                        q4::qw4_nvfp4_gemv_v16<6u, true><<<grid, block, sm, st>>>(xs, hxs, his, ps);
                    } else {
                        q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, sm, st>>>(xs, hxs, his, ps);
                    }
                    break;
                case 8u: q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, true><<<grid, block, sm, st>>>(xs, hxs, his, ps); break;
                default: q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, sm, st>>>(xs, hxs, his, ps); break;
            }
            const Status s = last_launch("qw4_nvfp4_gemv_v16<8-row slice>");
            if (!s.ok()) {
                return s;
            }
        }
        return Status::Ok();
    }
    const size_t smem = v16_smem_bytes(R, p.k, min_lanes, cap);
    switch (R) {
        case 1u: q4::qw4_nvfp4_gemv_v16<1u, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 2u: q4::qw4_nvfp4_gemv_v16<2u, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 3u: q4::qw4_nvfp4_gemv_v16<3u, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 4u: q4::qw4_nvfp4_gemv_v16<4u, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 5u:
            if (r56) {
                q4::qw4_nvfp4_gemv_v16<5u, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            } else {
                q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            }
            break;
        case 6u:
            if (r56) {
                q4::qw4_nvfp4_gemv_v16<6u, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            } else {
                q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            }
            break;
        case 7u: // v0.20: zero-predicate <7, true> unless STATOR_NO_V20_R78_V18_EXACT (== <8, false> on 7 rows)
            if (r78) {
                q4::qw4_nvfp4_gemv_v16<7u, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            } else {
                q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            }
            break;
        case 8u: // v0.20: zero-predicate <8, true> (the v0.11.0 slice kernel) unless STATOR_NO_V20_R78_V18_EXACT
            if (r78) {
                q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, true><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            } else {
                q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            }
            break;
        default:
            if (R <= QW4_MAX_ROWS) {
                q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            } else {
                q4::qw4_nvfp4_gemv_v16<q4::kQw4Nvfp4Gemv16Rows, false><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p);
            }
            break;
    }
    return last_launch("qw4_nvfp4_gemv_v16");
}

// v0.18.0 V2 GEMV launch of p (rows 1..4, every partition nvfp4_v18_lanes_ok + v18_scales_ok): partition i covers
// ceil(n_i / ((256 / L_i) * nvfp4_v18_gemv_n(R))) blocks. Same dynamic SMEM sizing (=> same staging mode) as v0.9.0.
// v0.19.0: rows 5..6 too (caller-checked STATOR_NO_V19_R56_V18_EXACT), N = 1.
static_assert(nvfp4_v18_gemv_n(1u) == kNvfp4V18GemvN && nvfp4_v18_gemv_n(kNvfp4V18MaxRows) == kNvfp4V18GemvN &&
                  nvfp4_v18_gemv_n(5u) == kNvfp4V19GemvNLarge && nvfp4_v18_gemv_n(kNvfp4V19MaxRows) == kNvfp4V19GemvNLarge,
              "V2 GEMV host grid N == kernel N (NR > kNvfp4V18MaxRows => kNvfp4V19GemvNLarge)");
// v0.20: rows 7..8 too (caller-checked STATOR_NO_V20_R78_V18_EXACT), N = 1 (the kernel's kR56 predicate is NR > 4).
static_assert(nvfp4_v18_gemv_n(7u) == kNvfp4V19GemvNLarge && nvfp4_v18_gemv_n(kNvfp4V20MaxRows) == kNvfp4V19GemvNLarge &&
                  kNvfp4V20MaxRows == QW4_MAX_ROWS,
              "v0.20 V2 GEMV rows 7..8: host grid N == kernel N == 1");
Status launch_gemv_v18(cudaStream_t st, Qw4Nvfp4V16GemvParams p, const uint16_t* x, uint16_t* hc_x,
                       const uint16_t* hc_inj, uint32_t cap) {
    uint32_t       blocks = 0u, min_lanes = kNvfp4V16Threads;
    const uint32_t gn     = nvfp4_v18_gemv_n(p.rows);
    for (uint32_t i = 0u; i < p.n_proj; ++i) {
        const uint32_t lanes = nvfp4_v16_lanes(p.proj[i].n, p.k);
        p.proj[i].lanes      = lanes;
        blocks += q4::qw4_ceil_div(p.proj[i].n, nvfp4_v18_rows_per_block(lanes, gn));
        p.proj[i].blk_end = blocks;
        min_lanes         = lanes < min_lanes ? lanes : min_lanes;
    }
    const size_t smem = v16_smem_bytes(p.rows, p.k, min_lanes, cap);
    const dim3   grid(blocks), block(kNvfp4V16Threads);
    switch (p.rows) {
        case 1u: q4::qw4_nvfp4_gemv_v18<1u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 2u: q4::qw4_nvfp4_gemv_v18<2u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 3u: q4::qw4_nvfp4_gemv_v18<3u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 4u: q4::qw4_nvfp4_gemv_v18<4u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 5u: q4::qw4_nvfp4_gemv_v18<5u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 6u: q4::qw4_nvfp4_gemv_v18<6u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 7u: q4::qw4_nvfp4_gemv_v18<7u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        default: q4::qw4_nvfp4_gemv_v18<8u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
    }
    return last_launch("qw4_nvfp4_gemv_v18");
}

// ---- v0.21 Wave 2 MULTI_V18 -------------------------------------------------------------------------------------
static_assert(kNvfp4MultiV18FusedMaxRows <= kNvfp4V18MaxRows && kNvfp4V20MaxRows == QW4_MAX_ROWS,
              "multi_v18: fused V2 branch == qw4_nvfp4_gemv_v18<1..4> body, rows 1..8");
// static: s_red[8 NR] floats + qw4n_v20_gemv_y (8 B) + qw4n_v20_gemv_ep (16 B) + qw4n_v20_gemv_xrow[8] (64 B).
static_assert(kNvfp4V20DynSmemMax + uint32_t(q4::kQw4V16Warps * sizeof(float)) * QW4_MAX_ROWS +
                      uint32_t(sizeof(uint64_t) * (1u + 2u + QW4_MAX_ROWS)) <=
                  49152u,
              "multi_v18: dynamic staging + static s_red / epilogue / row-base SMEM within 48 KiB (no opt-in)");

// Partition classes of a rows-1..8 V2-live launch: V2 (L <= 32, 4-byte aligned scales), wide (L = 64..256) and the
// misaligned rest (L <= 32 with 2-byte aligned scales: v0.9.0 kernel). Order within each class is preserved.
struct MultiV18Plan {
    Qw4Nvfp4V16GemvParams pv{};    // V2 partitions
    Qw4Nvfp4V16GemvParams pw{};    // wide partitions
    Qw4Nvfp4V16GemvParams pn{};    // misaligned V2-lane partitions
    uint32_t              route = kNvfp4MultiV18RouteLegacy;
};

// `p`: rows / n_proj already clamped by launch_nvfp4_gemv_v16. Reads STATOR_NO_V20_GEMV_MULTI_V18 (live).
MultiV18Plan multi_v18_plan(const Qw4Nvfp4V16GemvParams& p) noexcept {
    MultiV18Plan mp;
    mp.pv        = p;
    mp.pw        = p;
    mp.pn        = p;
    mp.pv.n_proj = 0u;
    mp.pw.n_proj = 0u;
    mp.pn.n_proj = 0u;
    for (uint32_t i = 0u; i < p.n_proj; ++i) {
        const uint32_t         lanes = nvfp4_v16_lanes(p.proj[i].n, p.k);
        Qw4Nvfp4V16GemvParams& d     = nvfp4_multi_v18_wide_lanes(lanes) ? mp.pw
                                       : (nvfp4_v18_lanes_ok(lanes) && v18_scales_ok(p.proj[i].s_block)) ? mp.pv
                                                                                                         : mp.pn;
        d.proj[d.n_proj++] = p.proj[i];
    }
    mp.route = nvfp4_multi_v18_route(p.rows, mp.pw.n_proj, mp.pn.n_proj, gemv_multi_v18_enabled());
    return mp;
}

// Grid of qw4_nvfp4_gemv_multi_v18 over p's partitions (sets lanes / blk_end) and its dynamic SMEM: the V2 partitions
// stage exactly like launch_gemv_v18 (v16_smem_bytes over their smallest L) but never above kNvfp4V20DynSmemMax (no
// opt-in: a larger R * k * 2 reads activations via __ldg, the same values); wide-only launches stage nothing.
uint32_t multi_v18_assign(Qw4Nvfp4V16GemvParams& p, uint32_t cap, size_t* smem) noexcept {
    uint32_t blocks = 0u, min_v2 = kNvfp4V16Threads;
    for (uint32_t i = 0u; i < p.n_proj; ++i) {
        const uint32_t lanes = nvfp4_v16_lanes(p.proj[i].n, p.k);
        p.proj[i].lanes      = lanes;
        blocks += q4::qw4_ceil_div(p.proj[i].n, nvfp4_multi_v18_rows_per_block(lanes, p.rows));
        p.proj[i].blk_end = blocks;
        if (nvfp4_v18_lanes_ok(lanes) && lanes < min_v2) {
            min_v2 = lanes;
        }
    }
    const uint32_t cap48 = cap < kNvfp4V20DynSmemMax ? cap : kNvfp4V20DynSmemMax;
    *smem = nvfp4_v18_lanes_ok(min_v2) ? v16_smem_bytes(p.rows, p.k, min_v2, cap48) : size_t(0);
    if (*smem > size_t(kNvfp4V20DynSmemMax)) { // v16_smem_bytes' no-opt-in FP32 / BF16 tiers are <= 32 KiB
        *smem = 0u;
    }
    return blocks;
}

Status launch_gemv_multi_v18(cudaStream_t st, Qw4Nvfp4V16GemvParams p, const uint16_t* x, uint16_t* hc_x,
                             const uint16_t* hc_inj, uint32_t cap) {
    size_t         smem   = 0u;
    const uint32_t blocks = multi_v18_assign(p, cap, &smem);
    const dim3     grid(blocks), block(kNvfp4V16Threads);
    switch (p.rows) {
        case 1u: q4::qw4_nvfp4_gemv_multi_v18<1u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 2u: q4::qw4_nvfp4_gemv_multi_v18<2u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 3u: q4::qw4_nvfp4_gemv_multi_v18<3u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 4u: q4::qw4_nvfp4_gemv_multi_v18<4u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 5u: q4::qw4_nvfp4_gemv_multi_v18<5u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 6u: q4::qw4_nvfp4_gemv_multi_v18<6u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        case 7u: q4::qw4_nvfp4_gemv_multi_v18<7u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
        default: q4::qw4_nvfp4_gemv_multi_v18<8u><<<grid, block, smem, st>>>(x, hc_x, hc_inj, p); break;
    }
    return last_launch("qw4_nvfp4_gemv_multi_v18");
}

// Runs a non-legacy plan: Fused => ONE launch over every partition of `p` (original order); Split => the unchanged
// qw4_nvfp4_gemv_v18 launch (V2 partitions) + qw4_nvfp4_gemv_multi_v18 (wide) + the v0.9.0 launch (misaligned).
Status launch_multi_v18_plan(cudaStream_t st, const Qw4Nvfp4V16GemvParams& p, const MultiV18Plan& mp,
                             const uint16_t* x, uint16_t* hc_x, const uint16_t* hc_inj, uint32_t cap) {
    if (mp.route == kNvfp4MultiV18RouteFused) {
        return launch_gemv_multi_v18(st, p, x, hc_x, hc_inj, cap);
    }
    if (mp.pv.n_proj != 0u) {
        const Status s = launch_gemv_v18(st, mp.pv, x, hc_x, hc_inj, nvfp4_v2_smem_cap(p.rows, cap));
        if (!s.ok()) {
            return s;
        }
    }
    const Status s = launch_gemv_multi_v18(st, mp.pw, x, hc_x, hc_inj, cap);
    if (!s.ok() || mp.pn.n_proj == 0u) {
        return s;
    }
    return launch_gemv_v16_v11(st, mp.pn, x, hc_x, hc_inj, cap);
}

static_assert(kNvfp4B16SmemBytes == q4::kQw4V16NoOptInMax, "b16 staging is the no-opt-in 32 KiB");

} // namespace

// v0.12.0 (STATOR_NO_V12_B16_SINGLE_READ rollback): rows 9..16 => projections with L <= 64 run ONE single-weight-read
// qw4_nvfp4_gemv_v16_b16 launch (32 KiB dynamic SMEM, never an opt-in / attribute call: CUDA Graph capture safe); the
// remaining (L >= 128) projections keep the v0.11.0 launch. Per-row sequences are unchanged => BITWISE either way.
Status launch_nvfp4_gemv_v16(void* stream, const Qw4Nvfp4V16GemvParams& p_in, const uint16_t* x, uint16_t* hc_x,
                             const uint16_t* hc_inj) {
    Qw4Nvfp4V16GemvParams p = p_in;
    const uint32_t        R = q4::qw4_minu(p.rows, kNvfp4GemvMaxRows);
    p.rows                  = R;
    p.n_proj                = q4::qw4_minu(p.n_proj, kNvfp4MultiMaxProj);
    // Arm (or read) the shared opt-in cap on every launch (capture-safe: cold + capturing => 0, no attribute call).
    const uint32_t cap = gemv16_dyn_smem_cap(as_stream(stream));
    cudaStream_t   st  = as_stream(stream);
    // v0.19.0 / v0.20: rows 5..6 / 7..8 join the V2 launch unless STATOR_NO_V19_R56_V18_EXACT /
    // STATOR_NO_V20_R78_V18_EXACT (each re-read on every launch, each owning its rows only).
    if (v2_rows_live(R) && nvfp4_gemv_v2_enabled()) {
        // v0.21 Wave 2 MULTI_V18 (STATOR_NO_V20_GEMV_MULTI_V18 rollback, re-read on every launch): launches with a
        // wide (L = 64..256) partition run qw4_nvfp4_gemv_multi_v18 (fused rows 1..4 / split rows 5..8); BITWISE ==
        // the v0.20 sequence below, which stays the path for the flag set or no wide partition.
        {
            const MultiV18Plan mp = multi_v18_plan(p);
            if (mp.route != kNvfp4MultiV18RouteLegacy) {
                return launch_multi_v18_plan(st, p, mp, x, hc_x, hc_inj, cap);
            }
        }
        // v0.18.0 (STATOR_NO_V18_NVFP4_GEMV_V2 rollback, re-read on every launch): V2-eligible partitions (L <= 32,
        // 4-byte aligned block scales) in ONE qw4_nvfp4_gemv_v18 launch, the rest (e.g. L = 64 k / v projections) in
        // the v0.9.0 launch. Per-partition sequences are unchanged => BITWISE either way (and hc_fuse has n_proj == 1).
        Qw4Nvfp4V16GemvParams pv = p; // V2 partitions
        Qw4Nvfp4V16GemvParams pr = p; // the rest
        pv.n_proj                = 0u;
        pr.n_proj                = 0u;
        for (uint32_t i = 0u; i < p.n_proj; ++i) {
            const bool v2 =
                nvfp4_v18_lanes_ok(nvfp4_v16_lanes(p.proj[i].n, p.k)) && v18_scales_ok(p.proj[i].s_block);
            Qw4Nvfp4V16GemvParams& d = v2 ? pv : pr;
            d.proj[d.n_proj++]       = p.proj[i];
        }
        if (pv.n_proj != 0u) {
            // v0.20: rows 7..8 stage at most kNvfp4V20DynSmemMax (else global activations, same bits).
            const Status s = launch_gemv_v18(st, pv, x, hc_x, hc_inj, nvfp4_v2_smem_cap(R, cap));
            if (!s.ok() || pr.n_proj == 0u) {
                return s;
            }
        }
        return launch_gemv_v16_v11(st, pr, x, hc_x, hc_inj, cap);
    }
    if (R > QW4_MAX_ROWS && b16_single_read_enabled()) {
        Qw4Nvfp4V16GemvParams ps = p; // single-read partitions (L <= 64)
        Qw4Nvfp4V16GemvParams pr = p; // the rest (v0.11.0)
        ps.n_proj = 0u;
        pr.n_proj = 0u;
        for (uint32_t i = 0u; i < p.n_proj; ++i) {
            Qw4Nvfp4V16GemvParams& d = nvfp4_b16_single_read_lanes_ok(nvfp4_v16_lanes(p.proj[i].n, p.k)) ? ps : pr;
            d.proj[d.n_proj++]       = p.proj[i];
        }
        if (ps.n_proj != 0u) {
            uint32_t       min_lanes = kNvfp4V16Threads;
            const uint32_t blocks    = v16_assign_blocks(ps, &min_lanes);
            const dim3     grid(blocks), block(kNvfp4V16Threads);
            const size_t   sm = kNvfp4B16SmemBytes;
            if (R == q4::kQw4Nvfp4Gemv16Rows) {
                q4::qw4_nvfp4_gemv_v16_b16<q4::kQw4Nvfp4Gemv16Rows, true><<<grid, block, sm, st>>>(x, hc_x, hc_inj, ps);
            } else {
                q4::qw4_nvfp4_gemv_v16_b16<q4::kQw4Nvfp4Gemv16Rows, false><<<grid, block, sm, st>>>(x, hc_x, hc_inj, ps);
            }
            const Status s = last_launch("qw4_nvfp4_gemv_v16_b16");
            if (!s.ok() || pr.n_proj == 0u) {
                return s;
            }
        }
        return launch_gemv_v16_v11(st, pr, x, hc_x, hc_inj, cap);
    }
    return launch_gemv_v16_v11(st, p, x, hc_x, hc_inj, cap);
}

Status launch_nvfp4_swiglu_v16(void* stream, const Qw4Nvfp4V16SwigluParams& p_in, const uint16_t* x) {
    Qw4Nvfp4V16SwigluParams p = p_in;
    const uint32_t          R = q4::qw4_minu(p.rows, kNvfp4GemvMaxRows);
    p.rows                    = R;
    p.lanes                   = nvfp4_v16_lanes(p.n, p.k);
    const uint32_t cap        = gemv16_dyn_smem_cap(as_stream(stream));
    const dim3     grid(q4::qw4_ceil_div(p.n, kNvfp4V16Threads / p.lanes)), block(kNvfp4V16Threads);
    cudaStream_t   st = as_stream(stream);
    const bool     r56 = r56_v18_exact_enabled(); // v0.19.0: rows 5..6 => zero-predicate <R, true>
    if (R > QW4_MAX_ROWS && b16_single_read_enabled() && nvfp4_b16_single_read_lanes_ok(p.lanes)) {
        // v0.12.0 (STATOR_NO_V12_B16_SINGLE_READ rollback): ONE single-weight-read launch (32 KiB, no opt-in).
        const size_t sm = kNvfp4B16SmemBytes;
        if (R == q4::kQw4Nvfp4Gemv16Rows) {
            q4::qw4_nvfp4_swiglu_v16_b16<q4::kQw4Nvfp4Gemv16Rows, true><<<grid, block, sm, st>>>(x, p);
        } else {
            q4::qw4_nvfp4_swiglu_v16_b16<q4::kQw4Nvfp4Gemv16Rows, false><<<grid, block, sm, st>>>(x, p);
        }
        return last_launch("qw4_nvfp4_swiglu_v16_b16");
    }
    if (R > QW4_MAX_ROWS && b16_gemv_enabled()) {
        // v0.11.0: same <= 8-row slicing as launch_nvfp4_gemv_v16 (x / g / u / h advanced by r0 * their strides).
        for (uint32_t r0 = 0u; r0 < R; r0 += kNvfp4V16SliceRows) {
            const uint32_t          rr = q4::qw4_minu(kNvfp4V16SliceRows, R - r0);
            Qw4Nvfp4V16SwigluParams ps = p;
            ps.rows                    = rr;
            ps.g                       = p.g + uint64_t(r0) * p.g_stride;
            ps.u                       = p.u + uint64_t(r0) * p.u_stride;
            ps.h                       = p.h + uint64_t(r0) * p.h_stride;
            const uint16_t* xs         = x + uint64_t(r0) * p.x_stride;
            const size_t    sm         = v16_smem_bytes(rr, p.k, p.lanes, cap);
            switch (rr) {
                case 1u: q4::qw4_nvfp4_swiglu_v16<1u, true><<<grid, block, sm, st>>>(xs, ps); break;
                case 2u: q4::qw4_nvfp4_swiglu_v16<2u, true><<<grid, block, sm, st>>>(xs, ps); break;
                case 3u: q4::qw4_nvfp4_swiglu_v16<3u, true><<<grid, block, sm, st>>>(xs, ps); break;
                case 4u: q4::qw4_nvfp4_swiglu_v16<4u, true><<<grid, block, sm, st>>>(xs, ps); break;
                case 5u:
                    if (r56) {
                        q4::qw4_nvfp4_swiglu_v16<5u, true><<<grid, block, sm, st>>>(xs, ps);
                    } else {
                        q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, sm, st>>>(xs, ps);
                    }
                    break;
                case 6u:
                    if (r56) {
                        q4::qw4_nvfp4_swiglu_v16<6u, true><<<grid, block, sm, st>>>(xs, ps);
                    } else {
                        q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, sm, st>>>(xs, ps);
                    }
                    break;
                case 8u: q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, true><<<grid, block, sm, st>>>(xs, ps); break;
                default: q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, sm, st>>>(xs, ps); break;
            }
            const Status s = last_launch("qw4_nvfp4_swiglu_v16<8-row slice>");
            if (!s.ok()) {
                return s;
            }
        }
        return Status::Ok();
    }
    const size_t smem = v16_smem_bytes(R, p.k, p.lanes, cap);
    switch (R) {
        case 1u: q4::qw4_nvfp4_swiglu_v16<1u, true><<<grid, block, smem, st>>>(x, p); break;
        case 2u: q4::qw4_nvfp4_swiglu_v16<2u, true><<<grid, block, smem, st>>>(x, p); break;
        case 3u: q4::qw4_nvfp4_swiglu_v16<3u, true><<<grid, block, smem, st>>>(x, p); break;
        case 4u: q4::qw4_nvfp4_swiglu_v16<4u, true><<<grid, block, smem, st>>>(x, p); break;
        case 5u:
            if (r56) {
                q4::qw4_nvfp4_swiglu_v16<5u, true><<<grid, block, smem, st>>>(x, p);
            } else {
                q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, p);
            }
            break;
        case 6u:
            if (r56) {
                q4::qw4_nvfp4_swiglu_v16<6u, true><<<grid, block, smem, st>>>(x, p);
            } else {
                q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, p);
            }
            break;
        case 7u: // v0.20: zero-predicate <7, true> unless STATOR_NO_V20_R78_V18_EXACT (== <8, false> on 7 rows)
            if (r78_v18_exact_enabled()) {
                q4::qw4_nvfp4_swiglu_v16<7u, true><<<grid, block, smem, st>>>(x, p);
            } else {
                q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, p);
            }
            break;
        case 8u: // v0.20: zero-predicate <8, true> (the v0.11.0 slice kernel) unless STATOR_NO_V20_R78_V18_EXACT
            if (r78_v18_exact_enabled()) {
                q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, true><<<grid, block, smem, st>>>(x, p);
            } else {
                q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, p);
            }
            break;
        default:
            if (R <= QW4_MAX_ROWS) {
                q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false><<<grid, block, smem, st>>>(x, p);
            } else {
                q4::qw4_nvfp4_swiglu_v16<q4::kQw4Nvfp4Gemv16Rows, false><<<grid, block, smem, st>>>(x, p);
            }
            break;
    }
    return last_launch("qw4_nvfp4_swiglu_v16");
}

Status launch_nvfp4_swiglu_ew(void* stream, const uint16_t* g, const uint16_t* u, uint16_t* h, uint32_t rows,
                              uint32_t n, uint32_t g_stride, uint32_t u_stride, uint32_t h_stride) {
    const dim3 grid(q4::qw4_ceil_div(n, 256u), q4::qw4_minu(rows, 65535u));
    q4::qw4_nvfp4_swiglu_ew<<<grid, dim3(256), 0, as_stream(stream)>>>(g, u, h, rows, n, g_stride, u_stride,
                                                                       h_stride);
    return last_launch("qw4_nvfp4_swiglu_ew");
}

Status launch_nvfp4_moe_gate_up_v16(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* x,
                                    const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                                    const Nvfp4ExpertPtrs& w, uint16_t* h) {
    // v0.12.0 (STATOR_NO_V12_MOE_GU_L32 rollback): 32 lanes at the Qwen4 I = 512 / D = 2048 shape (two chunks per lane,
    // warp-shuffle-only reduction), chosen per launch from (d_ff, d_model, flag) only => R-row == 1-row BITWISE.
    const uint32_t lanes = nvfp4_v16_moe_gate_up_lanes(p.d_ff, p.d_model, moe_gu_l32_enabled());
    const uint32_t R     = q4::qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t cap   = gemv16_dyn_smem_cap(as_stream(stream));
    const size_t   smem  = v16_smem_bytes(R, p.d_model, lanes, cap);
    cudaStream_t   st = as_stream(stream);
    // v0.19.0 / v0.20: rows 5..6 / 7..8 join the V2 kernel unless STATOR_NO_V19_R56_V18_EXACT /
    // STATOR_NO_V20_R78_V18_EXACT (re-read on every launch).
    if (v2_rows_live(R) && moe_exact_v2_enabled() && nvfp4_v18_lanes_ok(lanes) && v18_scales_ok(w.sb_gate) &&
        v18_scales_ok(w.sb_up)) {
        // v0.18.0 (STATOR_NO_V18_MOE_EXACT_V2 rollback, re-read on every launch): V2 kernel, same lanes / staging /
        // per-row sequence => BITWISE == the v0.9.0 kernel below for every R (and the rows == 1 direct-slot mode).
        const dim3 g2(q4::qw4_ceil_div(p.d_ff, nvfp4_v18_rows_per_block(lanes, nvfp4_v18_gate_up_n(R))), grid_y);
        const dim3 b2(kNvfp4V16Threads);
        // v0.20: rows 7..8 stage at most kNvfp4V20DynSmemMax (else global activations, same bits); rows 1..6 == smem.
        const size_t smem_v2 = v16_smem_bytes(R, p.d_model, lanes, nvfp4_v2_smem_cap(R, cap));
        switch (R) {
            case 1u:
                q4::qw4_nvfp4_moe_gate_up_v18<1u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
            case 2u:
                q4::qw4_nvfp4_moe_gate_up_v18<2u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
            case 3u:
                q4::qw4_nvfp4_moe_gate_up_v18<3u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
            case 4u:
                q4::qw4_nvfp4_moe_gate_up_v18<4u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
            case 5u:
                q4::qw4_nvfp4_moe_gate_up_v18<5u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
            case 6u:
                q4::qw4_nvfp4_moe_gate_up_v18<6u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
            case 7u:
                q4::qw4_nvfp4_moe_gate_up_v18<7u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
            default:
                q4::qw4_nvfp4_moe_gate_up_v18<8u><<<g2, b2, smem_v2, st>>>(x, ids, union_ids, union_count, w, h, p, lanes);
                break;
        }
        return last_launch("qw4_nvfp4_moe_gate_up_v18");
    }
    const dim3     grid(q4::qw4_ceil_div(p.d_ff, kNvfp4V16Threads / lanes), grid_y);
    switch (R) {
        case 1u:
            q4::qw4_nvfp4_moe_gate_up_v16<1u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(x, ids, union_ids,
                                                                                           union_count, w, h, p, lanes);
            break;
        case 2u:
            q4::qw4_nvfp4_moe_gate_up_v16<2u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(x, ids, union_ids,
                                                                                           union_count, w, h, p, lanes);
            break;
        case 3u:
            q4::qw4_nvfp4_moe_gate_up_v16<3u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(x, ids, union_ids,
                                                                                           union_count, w, h, p, lanes);
            break;
        case 4u:
            q4::qw4_nvfp4_moe_gate_up_v16<4u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(x, ids, union_ids,
                                                                                           union_count, w, h, p, lanes);
            break;
        default:
            q4::qw4_nvfp4_moe_gate_up_v16<QW4_MAX_ROWS><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(
                x, ids, union_ids, union_count, w, h, p, lanes);
            break;
    }
    return last_launch("qw4_nvfp4_moe_gate_up_v16");
}

Status launch_nvfp4_moe_down_v16(void* stream, const Qw4Nvfp4ExpertParams& p, uint32_t grid_y, const uint16_t* h,
                                 const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                                 const uint32_t* union_count, const Nvfp4ExpertPtrs& w, uint16_t* y) {
    // v0.11.0 (STATOR_NO_V11_R1_MOE_TUNING rollback): 8 lanes for 16-chunk rows with d_model >= 1024 (Qwen4 I = 512),
    // chosen per launch from (d_model, d_ff, flag) only, never from rows => R-row == 1-row BITWISE still holds.
    const uint32_t lanes = nvfp4_v16_moe_down_lanes(p.d_model, p.d_ff, r1_moe_tuning_enabled());
    const uint32_t R     = q4::qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t cap   = gemv16_dyn_smem_cap(as_stream(stream));
    const size_t   smem  = v16_smem_bytes(R, p.d_ff, lanes, cap);
    cudaStream_t   st    = as_stream(stream);
    // v0.19.0 / v0.20: rows 5..6 / 7..8 join the V2 kernel unless STATOR_NO_V19_R56_V18_EXACT /
    // STATOR_NO_V20_R78_V18_EXACT (re-read on every launch).
    if (v2_rows_live(R) && moe_exact_v2_enabled() && nvfp4_v18_lanes_ok(lanes) && v18_scales_ok(w.sb_down)) {
        // v0.18.0 (STATOR_NO_V18_MOE_EXACT_V2 rollback, re-read on every launch): V2 kernel, same lanes / staging /
        // per-row sequence => BITWISE == the v0.9.0 kernel below for every R (and the rows == 1 direct-slot mode).
        const dim3 g2(q4::qw4_ceil_div(p.d_model, nvfp4_v18_rows_per_block(lanes, nvfp4_v18_down_n(R))), grid_y);
        const dim3 b2(kNvfp4V16Threads);
        // v0.20: rows 7..8 stage at most kNvfp4V20DynSmemMax (else global activations, same bits); rows 1..6 == smem.
        const size_t smem_v2 = v16_smem_bytes(R, p.d_ff, lanes, nvfp4_v2_smem_cap(R, cap));
        switch (R) {
            case 1u:
                q4::qw4_nvfp4_moe_down_v18<1u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
            case 2u:
                q4::qw4_nvfp4_moe_down_v18<2u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
            case 3u:
                q4::qw4_nvfp4_moe_down_v18<3u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
            case 4u:
                q4::qw4_nvfp4_moe_down_v18<4u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
            case 5u:
                q4::qw4_nvfp4_moe_down_v18<5u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
            case 6u:
                q4::qw4_nvfp4_moe_down_v18<6u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
            case 7u:
                q4::qw4_nvfp4_moe_down_v18<7u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
            default:
                q4::qw4_nvfp4_moe_down_v18<8u><<<g2, b2, smem_v2, st>>>(h, ids, weights, union_ids, union_count, w, y, p,
                                                                     lanes);
                break;
        }
        return last_launch("qw4_nvfp4_moe_down_v18");
    }
    const dim3 grid(q4::qw4_ceil_div(p.d_model, kNvfp4V16Threads / lanes), grid_y);
    switch (R) {
        case 1u:
            q4::qw4_nvfp4_moe_down_v16<1u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(
                h, ids, weights, union_ids, union_count, w, y, p, lanes);
            break;
        case 2u:
            q4::qw4_nvfp4_moe_down_v16<2u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(
                h, ids, weights, union_ids, union_count, w, y, p, lanes);
            break;
        case 3u:
            q4::qw4_nvfp4_moe_down_v16<3u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(
                h, ids, weights, union_ids, union_count, w, y, p, lanes);
            break;
        case 4u:
            q4::qw4_nvfp4_moe_down_v16<4u><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(
                h, ids, weights, union_ids, union_count, w, y, p, lanes);
            break;
        default:
            q4::qw4_nvfp4_moe_down_v16<QW4_MAX_ROWS><<<grid, dim3(kNvfp4V16Threads), smem, st>>>(
                h, ids, weights, union_ids, union_count, w, y, p, lanes);
            break;
    }
    return last_launch("qw4_nvfp4_moe_down_v16");
}

namespace {

// localSizeBytes of one kernel (max-accumulated into *mx); the first failure is kept in *st.
template <typename F> void probe_local(F* fn, const char* name, uint32_t* mx, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = Status::Err(ErrorCode::CudaError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    *mx               = lb > *mx ? lb : *mx;
    ++*n;
}

} // namespace

Status nvfp4_exact_v11_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    // Every vec16 instantiation (the v0.11.0 ones first: 8-row slices + the rows == 1 direct-slot MoE kernels).
    probe_local(q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, true>, "qw4_nvfp4_gemv_v16<8, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, true>, "qw4_nvfp4_swiglu_v16<8, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_moe_gate_up_v16<1u>, "qw4_nvfp4_moe_gate_up_v16<1>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_moe_down_v16<1u>, "qw4_nvfp4_moe_down_v16<1>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_gemv_v16<1u, true>, "qw4_nvfp4_gemv_v16<1, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_gemv_v16<2u, true>, "qw4_nvfp4_gemv_v16<2, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_gemv_v16<3u, true>, "qw4_nvfp4_gemv_v16<3, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_gemv_v16<4u, true>, "qw4_nvfp4_gemv_v16<4, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_gemv_v16<QW4_MAX_ROWS, false>, "qw4_nvfp4_gemv_v16<8, false>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_gemv_v16<q4::kQw4Nvfp4Gemv16Rows, false>, "qw4_nvfp4_gemv_v16<16, false>", &mx, &n,
                &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16<1u, true>, "qw4_nvfp4_swiglu_v16<1, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16<QW4_MAX_ROWS, false>, "qw4_nvfp4_swiglu_v16<8, false>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16<q4::kQw4Nvfp4Gemv16Rows, false>, "qw4_nvfp4_swiglu_v16<16, false>", &mx, &n,
                &st);
    probe_local(q4::qw4_nvfp4_moe_gate_up_v16<QW4_MAX_ROWS>, "qw4_nvfp4_moe_gate_up_v16<8>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_moe_down_v16<QW4_MAX_ROWS>, "qw4_nvfp4_moe_down_v16<8>", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status nvfp4_exact_v12_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local(q4::qw4_nvfp4_gemv_v16_b16<q4::kQw4Nvfp4Gemv16Rows, true>, "qw4_nvfp4_gemv_v16_b16<16, true>", &mx, &n,
                &st);
    probe_local(q4::qw4_nvfp4_gemv_v16_b16<q4::kQw4Nvfp4Gemv16Rows, false>, "qw4_nvfp4_gemv_v16_b16<16, false>", &mx,
                &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16_b16<q4::kQw4Nvfp4Gemv16Rows, true>, "qw4_nvfp4_swiglu_v16_b16<16, true>", &mx,
                &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16_b16<q4::kQw4Nvfp4Gemv16Rows, false>, "qw4_nvfp4_swiglu_v16_b16<16, false>",
                &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

namespace {

// probe_local + the kernel's numRegs (max-accumulated into *mr).
template <typename F> void probe_local_regs(F* fn, const char* name, uint32_t* mx, uint32_t* mr, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = Status::Err(ErrorCode::CudaError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    const uint32_t rg = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
    *mx               = lb > *mx ? lb : *mx;
    *mr               = rg > *mr ? rg : *mr;
    ++*n;
}

} // namespace

Status nvfp4_exact_v18_local_bytes_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* n_kernels) {
    uint32_t mx = 0u, mr = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<1u>, "qw4_nvfp4_gemv_v18<1>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<2u>, "qw4_nvfp4_gemv_v18<2>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<3u>, "qw4_nvfp4_gemv_v18<3>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<4u>, "qw4_nvfp4_gemv_v18<4>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<1u>, "qw4_nvfp4_moe_gate_up_v18<1>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<2u>, "qw4_nvfp4_moe_gate_up_v18<2>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<3u>, "qw4_nvfp4_moe_gate_up_v18<3>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<4u>, "qw4_nvfp4_moe_gate_up_v18<4>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<1u>, "qw4_nvfp4_moe_down_v18<1>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<2u>, "qw4_nvfp4_moe_down_v18<2>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<3u>, "qw4_nvfp4_moe_down_v18<3>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<4u>, "qw4_nvfp4_moe_down_v18<4>", &mx, &mr, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (max_regs != nullptr) {
        *max_regs = mr;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status nvfp4_exact_v19_local_bytes_for_test(uint32_t* max_local, uint32_t* max_regs_v2, uint32_t* n_kernels) {
    uint32_t mx = 0u, mr = 0u, n = 0u;
    Status   st = Status::Ok();
    // V2 (__launch_bounds__(256, 2)): LOCAL and numRegs.
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<5u>, "qw4_nvfp4_gemv_v18<5>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<6u>, "qw4_nvfp4_gemv_v18<6>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<5u>, "qw4_nvfp4_moe_gate_up_v18<5>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<6u>, "qw4_nvfp4_moe_gate_up_v18<6>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<5u>, "qw4_nvfp4_moe_down_v18<5>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<6u>, "qw4_nvfp4_moe_down_v18<6>", &mx, &mr, &n, &st);
    // Zero-predicate vec16 (no launch bounds): LOCAL only.
    probe_local(q4::qw4_nvfp4_gemv_v16<5u, true>, "qw4_nvfp4_gemv_v16<5, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_gemv_v16<6u, true>, "qw4_nvfp4_gemv_v16<6, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16<5u, true>, "qw4_nvfp4_swiglu_v16<5, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16<6u, true>, "qw4_nvfp4_swiglu_v16<6, true>", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (max_regs_v2 != nullptr) {
        *max_regs_v2 = mr;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status nvfp4_exact_v20_local_bytes_for_test(uint32_t* max_local, uint32_t* max_regs_v2, uint32_t* n_kernels) {
    uint32_t mx = 0u, mr = 0u, n = 0u;
    Status   st = Status::Ok();
    // V2 (__launch_bounds__(256, 2)): LOCAL and numRegs.
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<7u>, "qw4_nvfp4_gemv_v18<7>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_gemv_v18<8u>, "qw4_nvfp4_gemv_v18<8>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<7u>, "qw4_nvfp4_moe_gate_up_v18<7>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_gate_up_v18<8u>, "qw4_nvfp4_moe_gate_up_v18<8>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<7u>, "qw4_nvfp4_moe_down_v18<7>", &mx, &mr, &n, &st);
    probe_local_regs(q4::qw4_nvfp4_moe_down_v18<8u>, "qw4_nvfp4_moe_down_v18<8>", &mx, &mr, &n, &st);
    // Zero-predicate vec16 (no launch bounds): LOCAL only (<8, true> is covered by the v0.11.0 probe).
    probe_local(q4::qw4_nvfp4_gemv_v16<7u, true>, "qw4_nvfp4_gemv_v16<7, true>", &mx, &n, &st);
    probe_local(q4::qw4_nvfp4_swiglu_v16<7u, true>, "qw4_nvfp4_swiglu_v16<7, true>", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (max_regs_v2 != nullptr) {
        *max_regs_v2 = mr;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

namespace {

// probe_local_regs + the kernel's static sharedSizeBytes (max-accumulated into *ms).
template <typename F>
void probe_local_regs_smem(F* fn, const char* name, uint32_t* mx, uint32_t* mr, uint32_t* ms, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = Status::Err(ErrorCode::CudaError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    const uint32_t rg = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
    const uint32_t sm = fa.sharedSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.sharedSizeBytes);
    *mx               = lb > *mx ? lb : *mx;
    *mr               = rg > *mr ? rg : *mr;
    *ms               = sm > *ms ? sm : *ms;
    ++*n;
}

} // namespace

Status nvfp4_exact_multi_v18_attrs_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                            uint32_t* n_kernels) {
    uint32_t mx = 0u, mr = 0u, ms = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<1u>, "qw4_nvfp4_gemv_multi_v18<1>", &mx, &mr, &ms, &n, &st);
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<2u>, "qw4_nvfp4_gemv_multi_v18<2>", &mx, &mr, &ms, &n, &st);
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<3u>, "qw4_nvfp4_gemv_multi_v18<3>", &mx, &mr, &ms, &n, &st);
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<4u>, "qw4_nvfp4_gemv_multi_v18<4>", &mx, &mr, &ms, &n, &st);
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<5u>, "qw4_nvfp4_gemv_multi_v18<5>", &mx, &mr, &ms, &n, &st);
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<6u>, "qw4_nvfp4_gemv_multi_v18<6>", &mx, &mr, &ms, &n, &st);
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<7u>, "qw4_nvfp4_gemv_multi_v18<7>", &mx, &mr, &ms, &n, &st);
    probe_local_regs_smem(q4::qw4_nvfp4_gemv_multi_v18<8u>, "qw4_nvfp4_gemv_multi_v18<8>", &mx, &mr, &ms, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (max_regs != nullptr) {
        *max_regs = mr;
    }
    if (max_static_smem != nullptr) {
        *max_static_smem = ms;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status nvfp4_gemv_multi_v18_route_for_test(const Qw4Nvfp4V16GemvParams& p_in, uint32_t* route, uint32_t* multi_smem) {
    if (route == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "nvfp4_gemv_multi_v18_route_for_test: null route");
    }
    // Same clamps / flag reads / predicates as launch_nvfp4_gemv_v16 (no CUDA call: the dynamic SMEM uses the armed
    // opt-in cap only through min(cap, kNvfp4V20DynSmemMax), and every Qwen4 shape stages within the no-opt-in 32 KiB).
    Qw4Nvfp4V16GemvParams p = p_in;
    p.rows                  = q4::qw4_minu(p.rows, kNvfp4GemvMaxRows);
    p.n_proj                = q4::qw4_minu(p.n_proj, kNvfp4MultiMaxProj);
    *route                  = kNvfp4MultiV18RouteLegacy;
    uint32_t smem32         = 0u;
    if (v2_rows_live(p.rows) && nvfp4_gemv_v2_enabled()) {
        const MultiV18Plan mp = multi_v18_plan(p);
        *route                = mp.route;
        if (mp.route != kNvfp4MultiV18RouteLegacy) {
            Qw4Nvfp4V16GemvParams pl = mp.route == kNvfp4MultiV18RouteFused ? p : mp.pw;
            size_t                sm = 0u;
            (void)multi_v18_assign(pl, kNvfp4V20DynSmemMax, &sm);
            smem32 = static_cast<uint32_t>(sm);
        }
    }
    if (multi_smem != nullptr) {
        *multi_smem = smem32;
    }
    return Status::Ok();
}

} // namespace stator::qwen4::nvfp4::detail
