// src/models/qwen4/kernels/qw4_dflash_exact.cu — Qwen4 DFlash2 drafter kernels, IEEE-strict TU (sm_121a).
//
// Compiled WITHOUT fast math (CudaBlackwell.cmake: --ftz=false --prec-div=true --prec-sqrt=true). Transcendentals use
// the accurate CUDA math library (expf, logf, exp2f, rsqrtf) plus register-only IEEE-exact qw4_df_sincosf_bits_exact
// (avoiding libdevice sinf/cosf local-array Payne-Hanek stack frames), never the approximate fast-math intrinsics.
// Products that magneto writes as separately rounded terms use __fmul_rn / __fadd_rn (never contracted);
// accumulations use explicit fmaf chains and the fixed-order qw4_warp_sum butterfly, so every row's result depends
// only on its own inputs (rows-exact) and is identical for eager launches and CUDA-graph replays. CUDA cores only
// (no datacenter-Blackwell tensor-memory instructions); on SM120+ the lm_head FP8 / NVFP4 weight decode uses the
// exact cvt.rn.f16x2.{e4m3x2,e2m1x2} PTX (guarded by __CUDA_ARCH__ >= 1200, software decode below that).
//
// Math reference: magneto core/kernels/dflash_ops.hip (k_dflash_*), models/qwen4/src/qwen4_dflash.cpp. See
// qw4_dflash_kernels.hpp for the per-kernel contracts and the d_params field table.

#include "qw4_dflash_kernels.hpp"

#include "qw4_common.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace stator::qwen4::dflash {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// SM120 / SM121 hardware FP8 / FP4 decode (named namespace, non-static: defined and used only under this guard).
// Both are EXACT: every finite E4M3 is an FP16 normal / subnormal-free value, and an E2M1 x E4M3 product has <= 6
// significant bits within [2^-10, 2688] (FP16 normal range), so cvt + mul.rn.f16x2 + cvt.f32.f16 == the software
// decode for every finite code; NaN codes (0x7F / 0xFF) decode to NaN either way (=> the logit maps to -inf).
namespace df_arch {

// 4 E4M3 bytes (byte i -> out[i]) == qw4_head_screen.cu hs_decode4.
__device__ __forceinline__ void df_e4m3x4(uint32_t word, float* out) {
    asm("{\n\t"
        ".reg .b16 b01, b23, h0, h1, h2, h3;\n\t"
        ".reg .b32 p01, p23;\n\t"
        "mov.b32 {b01, b23}, %4;\n\t"
        "cvt.rn.f16x2.e4m3x2 p01, b01;\n\t"
        "cvt.rn.f16x2.e4m3x2 p23, b23;\n\t"
        "mov.b32 {h0, h1}, p01;\n\t"
        "mov.b32 {h2, h3}, p23;\n\t"
        "cvt.f32.f16 %0, h0;\n\t"
        "cvt.f32.f16 %1, h1;\n\t"
        "cvt.f32.f16 %2, h2;\n\t"
        "cvt.f32.f16 %3, h3;\n\t"
        "}\n"
        : "=f"(out[0]), "=f"(out[1]), "=f"(out[2]), "=f"(out[3])
        : "r"(word));
}

// 8 packed E2M1 nibbles (element e at nibble e) x one E4M3 block-scale byte -> 8 exact FP32 weights
// (== qw4_head_screen.cu hs_nvfp4_dequant8: the "-0" nibble 0x8 is scrubbed to +0 first, like df_e2m1).
__device__ __forceinline__ void df_nvfp4x8(uint32_t wpack, uint32_t sb_byte, float* wf) {
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz);

    uint32_t             h_sb;
    const unsigned short sb2 = static_cast<unsigned short>((sb_byte & 0xFFu) | ((sb_byte & 0xFFu) << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_sb) : "h"(sb2));

    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(clean));

    const uint32_t hh[4] = {h0, h1, h2, h3};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t prod;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(hh[i]), "r"(h_sb));
        asm("{\n"
            "  .reg .b16 lo, hi;\n"
            "  mov.b32 {lo, hi}, %2;\n"
            "  cvt.f32.f16 %0, lo;\n"
            "  cvt.f32.f16 %1, hi;\n"
            "}\n"
            : "=f"(wf[2u * i]), "=f"(wf[2u * i + 1u])
            : "r"(prod));
    }
}

} // namespace df_arch
#endif

namespace {

using namespace stator::qwen4::detail;

constexpr uint32_t kRowTile = 16;  // activation rows per dot tile (== kDfMaxHeadRows)

// ---------------------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------------------
Status bad_arg(const char* m) { return Status::Err(ErrorCode::InvalidArgument, m); }
Status unsupported(const char* m) { return Status::Err(ErrorCode::Unsupported, m); }

Status launch_status(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

cudaStream_t raw(const CudaStream& s) { return static_cast<cudaStream_t>(s.raw_stream()); }
bool         span_ok(const BufferView& b, uint64_t bytes) { return b.valid() && b.size >= bytes; }
bool         aligned(const BufferView& b, uint64_t a) { return (b.dev_addr & (a - 1u)) == 0u; }
bool         overlaps(const BufferView& a, uint64_t abytes, const BufferView& b, uint64_t bbytes) {
    return a.dev_addr < b.dev_addr + bbytes && b.dev_addr < a.dev_addr + abytes;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------------------------------------------------
// E2M1 code -> value: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign, code 8 ("-0") decodes to +0.
__device__ __forceinline__ float df_e2m1(uint32_t c) {
    const uint32_t m   = c & 7u;
    const float    mag = (m < 4u) ? 0.5f * float(m) : (m == 4u ? 2.0f : (m == 5u ? 3.0f : (m == 6u ? 4.0f : 6.0f)));
    return ((c & 8u) != 0u && m != 0u) ? -mag : mag;
}

__device__ __forceinline__ float df_nan_to_ninf(float v) { return qw4_isnan(v) ? -qw4_inf() : v; }

__device__ __forceinline__ bool df_finite(float v) { return (__float_as_uint(v) & 0x7F800000u) != 0x7F800000u; }

// Strict total order (logit desc, id asc) == qw4_df_better.
__device__ __forceinline__ bool df_better(float va, int32_t ia, float vb, int32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

// ---- Weight loads (kStream: evict-first `ld.global.cs` for the lm_head weight stream; the bits are identical) ----
template <bool kStream>
__device__ __forceinline__ uint4 df_ld16(const void* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4        v;
    if constexpr (kStream) {
        v = __ldcs(q);
    } else {
        v = *q;
    }
    return v;
}

template <bool kStream>
__device__ __forceinline__ uint2 df_ld8(const void* p) {
    const uint2* q = reinterpret_cast<const uint2*>(p);
    uint2        v;
    if constexpr (kStream) {
        v = __ldcs(q);
    } else {
        v = *q;
    }
    return v;
}

// 16 E4M3 bytes (byte i of the 16-byte vector -> wf[i]), exact.
__device__ __forceinline__ void df_e4m3x16(uint4 q, float (&wf)[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    df_arch::df_e4m3x4(q.x, &wf[0]);
    df_arch::df_e4m3x4(q.y, &wf[4]);
    df_arch::df_e4m3x4(q.z, &wf[8]);
    df_arch::df_e4m3x4(q.w, &wf[12]);
#else
    const uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
#pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) wf[4u * i + b] = qw4_e4m3_to_f32((wd[i] >> (8u * b)) & 0xFFu);
    }
#endif
}

// One NVFP4_G16 block: 16 E2M1 nibbles (element e at nibble e of the 8-byte vector) x E4M3 scale -> exact FP32.
__device__ __forceinline__ void df_nvfp4x16(uint2 wq, uint32_t sb_byte, float (&wf)[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    df_arch::df_nvfp4x8(wq.x, sb_byte, &wf[0]);
    df_arch::df_nvfp4x8(wq.y, sb_byte, &wf[8]);
#else
    const float sc = qw4_e4m3_to_f32(sb_byte & 0xFFu);
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        wf[j]      = __fmul_rn(df_e2m1((wq.x >> (4u * j)) & 0xFu), sc);
        wf[8u + j] = __fmul_rn(df_e2m1((wq.y >> (4u * j)) & 0xFu), sc);
    }
#endif
}

// The dot helpers below accumulate acc[r] += x[r, :] . w[:] for r < nr (nr <= kRT), x row r at x + r * xs (global
// or shared memory: the FP32 operation sequence is identical). Each lane walks its lane-strided chunks in ascending
// order and, per chunk, every row's fmaf chain in ascending element order; the caller reduces with df_reduce_rows.
// `vec` selects chunked (16-byte weight vectors) vs element-strided order and is a pure function of the host's
// (format, K, x / w base alignment) => any two kernels calling a helper with the same vec produce identical bits.

// BF16 weights: lane-strided 8-element chunks (vec: K % 8 == 0, 16-byte aligned x and w) or elements.
template <bool kStream = false, uint32_t kRT>
__device__ __forceinline__ void df_dots_bf16(const uint16_t* __restrict__ x, uint32_t xs, uint32_t nr, uint32_t K,
                                             const uint16_t* __restrict__ w, bool vec, uint32_t lane,
                                             float (&acc)[kRT]) {
    if (vec) {
        const uint32_t n8 = K >> 3;
        for (uint32_t c = lane; c < n8; c += 32u) {
            float wf[8];
            qw4_unpack8(df_ld16<kStream>(w + uint64_t(c) * 8u), wf);
#pragma unroll
            for (uint32_t r = 0; r < kRT; ++r) {
                if (r < nr) {
                    float xf[8];
                    qw4_unpack8(*reinterpret_cast<const uint4*>(x + uint64_t(r) * xs + uint64_t(c) * 8u), xf);
#pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            const float wv = qw4_bf2f(w[k]);
#pragma unroll
            for (uint32_t r = 0; r < kRT; ++r) {
                if (r < nr) acc[r] = fmaf(qw4_bf2f(x[uint64_t(r) * xs + k]), wv, acc[r]);
            }
        }
    }
}

// FP8 E4M3 weights (the row scale is applied by the caller): lane-strided 16-element chunks (vec: K % 16 == 0,
// 16-byte aligned x and w; == qw4_head_screen_pass1's lane mapping) or elements.
template <bool kStream, uint32_t kRT>
__device__ __forceinline__ void df_dots_fp8(const uint16_t* __restrict__ x, uint32_t xs, uint32_t nr, uint32_t K,
                                            const uint8_t* __restrict__ w, bool vec, uint32_t lane, float (&acc)[kRT]) {
    if (vec) {
        const uint32_t n16 = K >> 4;
        for (uint32_t b = lane; b < n16; b += 32u) {
            float wf[16];
            df_e4m3x16(df_ld16<kStream>(w + uint64_t(b) * 16u), wf);
#pragma unroll
            for (uint32_t r = 0; r < kRT; ++r) {
                if (r < nr) {
                    const uint16_t* xr = x + uint64_t(r) * xs + uint64_t(b) * 16u;
                    float           xf[8];
                    qw4_unpack8(*reinterpret_cast<const uint4*>(xr), xf);
#pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
                    qw4_unpack8(*reinterpret_cast<const uint4*>(xr + 8), xf);
#pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) acc[r] = fmaf(xf[j], wf[8u + j], acc[r]);
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            const float wv = qw4_e4m3_to_f32(w[k]);
#pragma unroll
            for (uint32_t r = 0; r < kRT; ++r) {
                if (r < nr) acc[r] = fmaf(qw4_bf2f(x[uint64_t(r) * xs + k]), wv, acc[r]);
            }
        }
    }
}

// NVFP4_G16 weights: e4m3(sb[k / 16]) * e2m1(q[k]) (exact in FP32; the row / tensor scales are applied by the
// caller). vec: lane-strided 16-element blocks (8 weight bytes + 1 scale byte; 8-byte aligned q, 16-byte aligned x).
template <bool kStream, uint32_t kRT>
__device__ __forceinline__ void df_dots_fp4(const uint16_t* __restrict__ x, uint32_t xs, uint32_t nr, uint32_t K,
                                            const uint8_t* __restrict__ q, const uint8_t* __restrict__ sb, bool vec,
                                            uint32_t lane, float (&acc)[kRT]) {
    if (vec) {
        const uint32_t nb = K >> 4;
        for (uint32_t b = lane; b < nb; b += 32u) {
            float wf[16];
            df_nvfp4x16(df_ld8<kStream>(q + uint64_t(b) * 8u), sb[b], wf);
#pragma unroll
            for (uint32_t r = 0; r < kRT; ++r) {
                if (r < nr) {
                    const uint16_t* xr = x + uint64_t(r) * xs + uint64_t(b) * 16u;
                    float           xf[8];
                    qw4_unpack8(*reinterpret_cast<const uint4*>(xr), xf);
#pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
                    qw4_unpack8(*reinterpret_cast<const uint4*>(xr + 8), xf);
#pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) acc[r] = fmaf(xf[j], wf[8u + j], acc[r]);
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            const uint32_t byte = q[k >> 1];
            const uint32_t nib  = (k & 1u) != 0u ? (byte >> 4) : (byte & 0xFu);
            const float    wv   = __fmul_rn(df_e2m1(nib), qw4_e4m3_to_f32(sb[k >> 4]));
#pragma unroll
            for (uint32_t r = 0; r < kRT; ++r) {
                if (r < nr) acc[r] = fmaf(qw4_bf2f(x[uint64_t(r) * xs + k]), wv, acc[r]);
            }
        }
    }
}

// Warp-uniform reduction of acc[r] for r < nr (every lane ends with the same bits).
template <uint32_t kRT>
__device__ __forceinline__ void df_reduce_rows(uint32_t nr, float (&acc)[kRT]) {
#pragma unroll
    for (uint32_t r = 0; r < kRT; ++r) {
        if (r < nr) acc[r] = qw4_warp_sum(acc[r]);
    }
}

// Warp argbest under df_better (all lanes converge to the same winner; `ok` = some lane had a candidate).
__device__ __forceinline__ void df_warp_best(float& v, int32_t& id, bool& ok) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov  = __shfl_xor_sync(kQw4FullMask, v, off);
        const int32_t oi  = __shfl_xor_sync(kQw4FullMask, id, off);
        const int     ook = __shfl_xor_sync(kQw4FullMask, ok ? 1 : 0, off);
        if (ook != 0 && (!ok || df_better(ov, oi, v, id))) {
            v  = ov;
            id = oi;
            ok = true;
        }
    }
}

// =====================================================================================================================
// 1. capture_tap
// =====================================================================================================================
__global__ void qw4_df_capture_tap_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ taps, uint32_t H,
                                          uint32_t tap_idx, uint32_t num_taps) {
    const uint32_t r = blockIdx.y;
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < H; c += gridDim.x * blockDim.x) {
        taps[(uint64_t(r) * num_taps + tap_idx) * H + c] = x[uint64_t(r) * H + c];
    }
}

// =====================================================================================================================
// 2. NVFP4_G16 weight quantiser (amax -> tensor scale -> per-block E4M3 scale + E2M1 codes)
// =====================================================================================================================
__global__ void qw4_df_nvfp4_amax_kernel(const uint16_t* __restrict__ w, uint64_t n, uint32_t* __restrict__ amax_bits) {
    float m = 0.0f;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const float a = fabsf(qw4_bf2f(w[i]));
        if (a > m) m = a;  // NaN never compares greater: ignored
    }
    m = qw4_warp_max(m);
    if ((threadIdx.x & 31u) == 0u && m > 0.0f) atomicMax(amax_bits, __float_as_uint(m));  // non-negative: bits order
}

__global__ void qw4_df_nvfp4_tensor_scale_kernel(float* __restrict__ st) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const float amax = __uint_as_float(*reinterpret_cast<const uint32_t*>(st));
        float       t    = amax > 0.0f ? __fdiv_rn(amax, 2688.0f) : 1.0f;
        if (!(t > 0.0f)) t = 1.0f;  // FP32 underflow
        *st = t;
    }
}

// Smallest E4M3 code (0..126) whose value is >= v; 126 (= 448) when v >= 448; 0 when !(v > 0).
__device__ __forceinline__ uint32_t df_e4m3_ceil(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 126u;
    uint32_t lo = 1u, hi = 126u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (qw4_e4m3_to_f32(mid) >= v) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

__global__ void qw4_df_nvfp4_quant_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ q,
                                          uint8_t* __restrict__ sb, const float* __restrict__ st_ptr, uint64_t n_blocks) {
    const float st    = *st_ptr;
    const float denom = __fmul_rn(st, 6.0f);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_blocks;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint16_t* blk = w + i * 16u;  // row-major [n, k], k % 16 == 0: block i starts at element 16 i
        float           v[16];
        float           bmax = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j]          = qw4_bf2f(blk[j]);
            const float a = fabsf(v[j]);
            if (a > bmax) bmax = a;
        }
        const uint32_t code = df_e4m3_ceil(__fdiv_rn(bmax, denom));
        sb[i]               = uint8_t(code);
        const float sbv     = qw4_e4m3_to_f32(code);
        const float scale   = __fmul_rn(st, sbv);
        uint8_t*    qo      = q + i * 8u;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t lo = sbv > 0.0f ? qw4_df_e2m1_code(__fdiv_rn(v[2u * j], scale)) : 0u;
            const uint32_t hi = sbv > 0.0f ? qw4_df_e2m1_code(__fdiv_rn(v[2u * j + 1u], scale)) : 0u;
            qo[j]             = uint8_t(lo | (hi << 4));
        }
    }
}

// =====================================================================================================================
// 3. BF16 linear (warp per output column, 16-row tiles)
// =====================================================================================================================
__global__ void qw4_df_linear_bf16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                          uint16_t* __restrict__ out, uint32_t rows, uint32_t N, uint32_t K, int vec) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + warp;
    const uint32_t r0   = blockIdx.y * kRowTile;
    if (n >= N || r0 >= rows) return;  // warp-uniform
    const uint32_t nr = min(kRowTile, rows - r0);
    float          acc[kRowTile];
#pragma unroll
    for (uint32_t r = 0; r < kRowTile; ++r) acc[r] = 0.0f;
    df_dots_bf16(x + uint64_t(r0) * K, K, nr, K, w + uint64_t(n) * K, vec != 0, lane, acc);
    df_reduce_rows(nr, acc);
    if (lane == 0u) {
#pragma unroll
        for (uint32_t r = 0; r < kRowTile; ++r) {
            if (r < nr) out[uint64_t(r0 + r) * N + n] = qw4_f2bf(acc[r]);
        }
    }
}

// =====================================================================================================================
// 4. Elementwise SwiGLU: out = bf16((g * sigmoid(g)) * u)   (magneto k_dflash_swiglu_*: sig = 1 / (1 + expf(-g)))
// =====================================================================================================================
__global__ void qw4_df_swiglu_bf16_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                          uint16_t* __restrict__ out, uint64_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const float gv  = qw4_bf2f(g[i]);
        const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gv)));
        out[i]          = qw4_f2bf(__fmul_rn(__fmul_rn(gv, sig), qw4_bf2f(u[i])));
    }
}

// =====================================================================================================================
// 5. RMSNorm (plain weight), optional fused residual add (row staged in shared memory => out may alias x / res)
// =====================================================================================================================
__global__ void qw4_df_rmsnorm_kernel(const uint16_t* x, const uint16_t* __restrict__ w, uint16_t* out, uint16_t* res,
                                      uint32_t dim, float eps, int add_residual) {
    __shared__ float s_h[kDfMaxNormDim];
    __shared__ float s_red[8];
    const uint32_t   row  = blockIdx.x;
    const uint32_t   tid  = threadIdx.x;
    const uint64_t   base = uint64_t(row) * dim;
    float            ss   = 0.0f;
    for (uint32_t c = tid; c < dim; c += 256u) {
        float h = qw4_bf2f(x[base + c]);
        if (add_residual != 0) h = __fadd_rn(h, qw4_bf2f(res[base + c]));
        s_h[c] = h;
        ss     = fmaf(h, h, ss);
    }
    const float tot = qw4_block_sum256(ss, s_red, tid >> 5, tid & 31u);  // barriers order the s_h writes
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(dim)), eps));
    for (uint32_t c = tid; c < dim; c += 256u) {
        const float h = s_h[c];
        if (add_residual != 0) res[base + c] = qw4_f2bf(h);
        out[base + c] = qw4_f2bf(__fmul_rn(__fmul_rn(h, inv), qw4_bf2f(w[c])));
    }
}

// =====================================================================================================================
// 6. Grouped dynamic causal conv (magneto k_dflash_dyn_conv, branch = side)
// =====================================================================================================================
__global__ void qw4_df_dyn_conv_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ kp,
                                       const uint16_t* __restrict__ base_k, uint16_t* __restrict__ out, uint32_t H,
                                       uint32_t conv_k, uint32_t conv_g, uint32_t side,
                                       const DFlashStepParamsDev* __restrict__ d_params) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= H) return;
    const uint32_t G         = H / conv_g;
    const uint32_t g         = c / conv_g;
    const uint64_t kp_stride = 2ull * conv_k * G;
    const uint64_t base_off  = uint64_t(side) * conv_k * H;
    const uint64_t dyn_off   = uint64_t(t) * kp_stride + uint64_t(side) * conv_k * G;

    const float v0  = qw4_bf2f(x[uint64_t(t) * H + c]);
    const float bk0 = qw4_bf2f(base_k[base_off + c]);
    const float dk0 = qw4_bf2f(kp[dyn_off + g]);
    float       acc = __fadd_rn(__fmul_rn(bk0, v0), __fmul_rn(dk0, v0));

    uint32_t seq = 0u;
    if (d_params != nullptr && d_params->block_len > 0) seq = uint32_t(d_params->block_len);
    const uint32_t t_local = seq > 0u ? t % seq : t;
    if (conv_k >= 2u && t_local > 0u) {
        const float v1  = qw4_bf2f(x[uint64_t(t - 1u) * H + c]);
        const float bk1 = qw4_bf2f(base_k[base_off + H + c]);
        const float dk1 = qw4_bf2f(kp[dyn_off + G + g]);
        acc             = __fadd_rn(acc, __fadd_rn(__fmul_rn(bk1, v1), __fmul_rn(dk1, v1)));
    }
    out[uint64_t(t) * H + c] = qw4_f2bf(acc);
}

// =====================================================================================================================
// 6b. Fused dynamic conv + residual + RMSNorm (magneto dyn_conv_res_norm). Grid rows, block 256 (one row per block).
//     Per element the conv is qw4_df_dyn_conv_kernel's operation sequence, rounded through BF16 exactly like the
//     unfused intermediate (qw4_rA), then qw4_df_rmsnorm_kernel's body with the same thread -> channel mapping
//     (c = tid + 256 i) => fmaf chains and qw4_block_sum256 order identical => BITWISE == the unfused pair.
//     out / res never overlap x (host-checked); out may alias res (each thread writes res[c] before out[c]).
// =====================================================================================================================
__launch_bounds__(256)
__global__ void qw4_df_dyn_conv_rmsnorm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ kp,
                                               const uint16_t* __restrict__ base_k, const uint16_t* __restrict__ norm_w,
                                               uint16_t* out, uint16_t* res, uint32_t H, uint32_t conv_k,
                                               uint32_t conv_g, uint32_t side,
                                               const DFlashStepParamsDev* __restrict__ d_params, float eps,
                                               int add_residual) {
    __shared__ float s_h[kDfMaxNormDim];
    __shared__ float s_red[8];
    const uint32_t   t         = blockIdx.x;
    const uint32_t   tid       = threadIdx.x;
    const uint32_t   G         = H / conv_g;
    const uint64_t   kp_stride = 2ull * conv_k * G;
    const uint64_t   base_off  = uint64_t(side) * conv_k * H;
    const uint64_t   dyn_off   = uint64_t(t) * kp_stride + uint64_t(side) * conv_k * G;
    const uint64_t   row       = uint64_t(t) * H;

    uint32_t seq = 0u;
    if (d_params != nullptr && d_params->block_len > 0) seq = uint32_t(d_params->block_len);
    const uint32_t t_local  = seq > 0u ? t % seq : t;
    const bool     has_prev = conv_k >= 2u && t_local > 0u;  // block-uniform

    float ss = 0.0f;
    for (uint32_t c = tid; c < H; c += 256u) {
        const uint32_t g   = c / conv_g;
        const float    v0  = qw4_bf2f(x[row + c]);
        const float    bk0 = qw4_bf2f(base_k[base_off + c]);
        const float    dk0 = qw4_bf2f(kp[dyn_off + g]);
        float          acc = __fadd_rn(__fmul_rn(bk0, v0), __fmul_rn(dk0, v0));
        if (has_prev) {
            const float v1  = qw4_bf2f(x[uint64_t(t - 1u) * H + c]);
            const float bk1 = qw4_bf2f(base_k[base_off + H + c]);
            const float dk1 = qw4_bf2f(kp[dyn_off + G + g]);
            acc             = __fadd_rn(acc, __fadd_rn(__fmul_rn(bk1, v1), __fmul_rn(dk1, v1)));
        }
        float h = qw4_rA(acc);  // == the unfused y = bf16(acc) read back by the RMSNorm
        if (add_residual != 0) h = __fadd_rn(h, qw4_bf2f(res[row + c]));
        s_h[c] = h;
        ss     = fmaf(h, h, ss);
    }
    const float tot = qw4_block_sum256(ss, s_red, tid >> 5, tid & 31u);  // barriers order the s_h writes
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(H)), eps));
    for (uint32_t c = tid; c < H; c += 256u) {
        const float h = s_h[c];
        if (add_residual != 0) res[row + c] = qw4_f2bf(h);
        out[row + c] = qw4_f2bf(__fmul_rn(__fmul_rn(h, inv), qw4_bf2f(norm_w[c])));
    }
}

// =====================================================================================================================
// 7. q / k RMSNorm + NeoX RoPE + ring write (magneto k_dflash_qk_rope_write_ring); grid (heads, rows), block head_dim
//
// Resource notes (v25, STACK:0 LOCAL:0):
//   * blockDim == head_dim <= kDfMaxHeadDim => __launch_bounds__(kDfMaxHeadDim);
//   * fixed 8-step unrolled sum over s_ss (no dynamic shared-array loop), and x dies before the final RoPE barrier
//     (xn / partner are re-read from s_vec after __syncthreads());
//   * sin / cos use the register-only IEEE-754 single-precision qw4_df_sincosf_bits_exact (3-part 105-bit FP64
//     Cody-Waite for |angle| < 65536, scalar-selected 192-bit Payne-Hanek for |angle| >= 65536, <= 1 ULP across all
//     finite floats) instead of libdevice sinf / cosf, whose large-argument Payne-Hanek slow path keeps a dynamically
//     indexed local array on the stack (causing ptxas STACK:32 on sm_121a).
// =====================================================================================================================
__launch_bounds__(kDfMaxHeadDim)
__global__ void qw4_df_qk_rope_ring_kernel(const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ q_norm,
                                           const uint16_t* __restrict__ k_norm, uint16_t* __restrict__ q_out,
                                           uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                                           uint32_t q_heads, uint32_t nq_eff, uint32_t kv_heads, uint32_t k_head_off,
                                           uint32_t in_stride, uint32_t hd, uint32_t ring_cap, float eps,
                                           float rope_theta, int32_t pos0, const DFlashStepParamsDev* __restrict__ d,
                                           int use_anchor_offset) {
    __shared__ float s_ss[8];
    __shared__ float s_inv;
    __shared__ float s_vec[kDfMaxHeadDim];

    const uint32_t hs   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5, lane = tid & 31u;

    int32_t base_i = pos0;
    if (d != nullptr) base_i = use_anchor_offset != 0 ? d->anchor_pos : d->kv_len_before;
    const uint32_t pos  = uint32_t(base_i > 0 ? base_i : 0) + m;
    const uint32_t slot = pos % ring_cap;
    const uint32_t kvd  = kv_heads * hd;
    const uint64_t row  = uint64_t(m) * in_stride;

    if (hs >= nq_eff + kv_heads) {  // V head: raw copy
        const uint32_t hv = hs - (nq_eff + kv_heads);
        v_ring[uint64_t(slot) * kvd + uint64_t(hv) * hd + tid] = qkv[row + uint64_t(k_head_off + kv_heads + hv) * hd + tid];
        return;
    }
    const bool      is_q   = hs < nq_eff;
    const uint32_t  col_h  = is_q ? hs : (k_head_off + (hs - nq_eff));
    const uint16_t* norm_w = is_q ? q_norm : k_norm;
    const float     x      = qw4_bf2f(qkv[row + uint64_t(col_h) * hd + tid]);
    const float     ss     = qw4_warp_sum(__fmul_rn(x, x));
    if (lane == 0u) s_ss[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        const uint32_t nw  = hd >> 5;
        float          tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kDfMaxHeadDim / 32u; ++w) {
            if (w < nw) tot = __fadd_rn(tot, s_ss[w]);  // same ascending order as the runtime-bounded loop
        }
        s_inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(hd)), eps));
    }
    __syncthreads();
    s_vec[tid] = __fmul_rn(__fmul_rn(x, s_inv), qw4_bf2f(norm_w[tid]));
    __syncthreads();

    const uint32_t half     = hd >> 1;
    const uint32_t pair     = tid % half;
    const uint32_t partner  = tid < half ? tid + half : tid - half;
    const float    sign     = tid < half ? -1.0f : 1.0f;
    const float    inv_freq = expf(__fdiv_rn(__fmul_rn(-logf(rope_theta), float(2u * pair)), float(hd)));
    const float    angle    = __fmul_rn(float(pos), inv_freq);
    float          sn = 0.0f, cs = 0.0f;
    qw4_df_sincosf_bits_exact(angle, __float_as_uint(angle), &sn, &cs);
    const float xn      = s_vec[tid];
    const float rotated = __fadd_rn(__fmul_rn(xn, cs), __fmul_rn(__fmul_rn(sign, s_vec[partner]), sn));
    if (is_q) {
        q_out[uint64_t(m) * (uint64_t(q_heads) * hd) + uint64_t(hs) * hd + tid] = qw4_f2bf(rotated);
    } else {
        k_ring[uint64_t(slot) * kvd + uint64_t(hs - nq_eff) * hd + tid] = qw4_f2bf(rotated);
    }
}

// =====================================================================================================================
// 8. GQA split-KV block attention (magneto k_dflash_block_attn_s1 + comb). s1 grid (q_heads, splits, T), 4 warps.
// =====================================================================================================================
constexpr uint32_t kAttnWarps = 4;
constexpr uint32_t kAttnDpl   = kDfMaxHeadDim / 32u;  // dims per lane (max)

struct AttnGeom {
    uint32_t pos0;
    uint32_t splits;
};

__device__ __forceinline__ AttnGeom df_attn_geom(const DFlashStepParamsDev* d, int32_t anchor_pos, uint32_t host_splits,
                                                 uint32_t max_splits, uint32_t T, uint32_t window, uint32_t kv_heads) {
    AttnGeom g{};
    if (d == nullptr) {
        g.pos0   = uint32_t(anchor_pos > 0 ? anchor_pos : 0);
        g.splits = host_splits;
    } else {
        g.pos0   = uint32_t(d->anchor_pos > 0 ? d->anchor_pos : 0);
        g.splits = qw4_df_effective_splits(d->split_kv, qw4_df_attn_tot_keys(g.pos0, T, window), T, kv_heads, max_splits);
    }
    return g;
}

// (m, l, o) merge of one partial into the running state (magneto k_dflash_block_attn_comb arithmetic).
__device__ __forceinline__ void df_attn_merge(float& M, float& L, float (&O)[kAttnDpl], uint32_t dpl, float m, float l,
                                              const float* o, uint32_t o_stride) {
    if (!df_finite(m) || !(l > 0.0f)) return;
    const float m_new = fmaxf(M, m);
    const float a     = df_finite(M) ? exp2f(__fadd_rn(M, -m_new)) : 0.0f;
    const float b     = exp2f(__fadd_rn(m, -m_new));
#pragma unroll
    for (uint32_t i = 0; i < kAttnDpl; ++i) {
        if (i < dpl) O[i] = __fadd_rn(__fmul_rn(O[i], a), __fmul_rn(o[i * o_stride], b));
    }
    L = __fadd_rn(__fmul_rn(L, a), __fmul_rn(l, b));
    M = m_new;
}

__global__ void qw4_df_attn_s1_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_ring,
                                      const uint16_t* __restrict__ v_ring, uint16_t* __restrict__ out,
                                      float* __restrict__ partial, uint32_t q_heads, uint32_t kv_heads, uint32_t hd,
                                      uint32_t ring_cap, uint32_t window, uint32_t T, int32_t anchor_pos,
                                      uint32_t host_splits, uint32_t max_splits, float scale_log2,
                                      const DFlashStepParamsDev* __restrict__ d, int is_causal) {
    __shared__ float s_m[kAttnWarps];
    __shared__ float s_l[kAttnWarps];
    __shared__ float s_o[kAttnWarps][kDfMaxHeadDim];

    const uint32_t hq = blockIdx.x, sp = blockIdx.y, r = blockIdx.z;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const AttnGeom g    = df_attn_geom(d, anchor_pos, host_splits, max_splits, T, window, kv_heads);
    if (sp >= g.splits) return;  // block-uniform

    const uint32_t dpl     = hd >> 5;
    const uint32_t ctx_lo  = qw4_df_attn_ctx_lo(g.pos0, window);
    const uint32_t tot_k   = g.pos0 + T - ctx_lo;
    const uint32_t k_split = (tot_k + g.splits - 1u) / g.splits;
    const uint32_t k_lo    = ctx_lo + sp * k_split;
    const uint32_t k_end   = g.pos0 + T;
    const uint32_t k_hi    = min(k_lo + k_split, k_end);
    const uint32_t hk      = hq / (q_heads / kv_heads);
    const uint32_t kvd     = kv_heads * hd;
    const uint64_t q_dim   = uint64_t(q_heads) * hd;

    float qv[kAttnDpl];
    float o[kAttnDpl];
#pragma unroll
    for (uint32_t i = 0; i < kAttnDpl; ++i) {
        qv[i] = i < dpl ? __fmul_rn(qw4_bf2f(q[uint64_t(r) * q_dim + uint64_t(hq) * hd + lane + 32u * i]), scale_log2)
                        : 0.0f;
        o[i]  = 0.0f;
    }
    float m_acc = -qw4_inf();
    float l_acc = 0.0f;

    for (uint32_t kp = k_lo + warp; kp < k_hi; kp += kAttnWarps) {
        if (!qw4_df_attn_visible(kp, g.pos0, r, window, is_causal != 0)) continue;  // warp-uniform
        const uint64_t  off = uint64_t(kp % ring_cap) * kvd + uint64_t(hk) * hd + lane;
        const uint16_t* kr  = k_ring + off;
        const uint16_t* vr  = v_ring + off;
        float           dot = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kAttnDpl; ++i) {
            if (i < dpl) dot = fmaf(qv[i], qw4_bf2f(kr[32u * i]), dot);
        }
        const float qk = qw4_warp_sum(dot);
        if (qk > m_acc) {  // magneto df_online_softmax_update
            const float alpha = df_finite(m_acc) ? exp2f(__fadd_rn(m_acc, -qk)) : 0.0f;
            l_acc             = __fadd_rn(__fmul_rn(l_acc, alpha), 1.0f);
#pragma unroll
            for (uint32_t i = 0; i < kAttnDpl; ++i) {
                if (i < dpl) o[i] = fmaf(alpha, o[i], qw4_bf2f(vr[32u * i]));
            }
            m_acc = qk;
        } else {
            const float p = exp2f(__fadd_rn(qk, -m_acc));
            l_acc         = __fadd_rn(l_acc, p);
#pragma unroll
            for (uint32_t i = 0; i < kAttnDpl; ++i) {
                if (i < dpl) o[i] = fmaf(p, qw4_bf2f(vr[32u * i]), o[i]);
            }
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_acc;
        s_l[warp] = l_acc;
    }
#pragma unroll
    for (uint32_t i = 0; i < kAttnDpl; ++i) {
        if (i < dpl) s_o[warp][lane + 32u * i] = o[i];
    }
    __syncthreads();
    if (warp != 0u) return;

    float M = -qw4_inf(), L = 0.0f;
    float O[kAttnDpl];
#pragma unroll
    for (uint32_t i = 0; i < kAttnDpl; ++i) O[i] = 0.0f;
    for (uint32_t w = 0; w < kAttnWarps; ++w) df_attn_merge(M, L, O, dpl, s_m[w], s_l[w], &s_o[w][lane], 32u);

    if (partial == nullptr) {  // single split, direct epilogue (same final formula as the combine)
#pragma unroll
        for (uint32_t i = 0; i < kAttnDpl; ++i) {
            if (i < dpl) {
                out[uint64_t(r) * q_dim + uint64_t(hq) * hd + lane + 32u * i] =
                    qw4_f2bf(L > 0.0f ? __fdiv_rn(O[i], L) : 0.0f);
            }
        }
        return;
    }
    const uint64_t idx    = (uint64_t(hq) * max_splits + sp) * T + r;
    const uint64_t ml_tot = uint64_t(q_heads) * max_splits * T * 2u;
    if (lane == 0u) {
        partial[idx * 2u]      = M;
        partial[idx * 2u + 1u] = L;
    }
#pragma unroll
    for (uint32_t i = 0; i < kAttnDpl; ++i) {
        if (i < dpl) partial[ml_tot + idx * hd + lane + 32u * i] = O[i];
    }
}

// grid (q_heads, T), block 32 lanes x dpl dims.
__global__ void qw4_df_attn_comb_kernel(const float* __restrict__ partial, uint16_t* __restrict__ out, uint32_t q_heads,
                                        uint32_t kv_heads, uint32_t hd, uint32_t window, uint32_t T,
                                        int32_t anchor_pos, uint32_t host_splits, uint32_t max_splits,
                                        const DFlashStepParamsDev* __restrict__ d) {
    const uint32_t hq = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const AttnGeom g   = df_attn_geom(d, anchor_pos, host_splits, max_splits, T, window, kv_heads);
    const uint32_t dpl = hd >> 5;
    const uint64_t ml_tot = uint64_t(q_heads) * max_splits * T * 2u;
    float          M = -qw4_inf(), L = 0.0f;
    float          O[kAttnDpl];
#pragma unroll
    for (uint32_t i = 0; i < kAttnDpl; ++i) O[i] = 0.0f;
    for (uint32_t sp = 0; sp < g.splits; ++sp) {
        const uint64_t idx = (uint64_t(hq) * max_splits + sp) * T + r;
        df_attn_merge(M, L, O, dpl, partial[idx * 2u], partial[idx * 2u + 1u], partial + ml_tot + idx * hd + lane, 32u);
    }
    const uint64_t q_dim = uint64_t(q_heads) * hd;
#pragma unroll
    for (uint32_t i = 0; i < kAttnDpl; ++i) {
        if (i < dpl) {
            out[uint64_t(r) * q_dim + uint64_t(hq) * hd + lane + 32u * i] = qw4_f2bf(L > 0.0f ? __fdiv_rn(O[i], L) : 0.0f);
        }
    }
}

// =====================================================================================================================
// 9. lm_head + top-16 (stage 1: per-chunk running top-16 in shared memory; stage 2: per-row merge of all chunks)
// =====================================================================================================================
__device__ float   g_qw4_df_lm_vals[kDfMaxHeadRows * kDfLmHeadMaxChunk * kDfTopK];
__device__ int32_t g_qw4_df_lm_ids[kDfMaxHeadRows * kDfLmHeadMaxChunk * kDfTopK];

// lm_head weight formats (template argument of the stage-1 kernels).
constexpr int kLmBf16 = 0;  // QuantKind::None
constexpr int kLmFp8  = 1;  // QuantKind::FP8_PerRow
constexpr int kLmFp4  = 2;  // QuantKind::NVFP4_G16

// acc[r] = h[r, :] . W[v, :] (unscaled) for r < nr, x rows at stride xs. ONE helper for both stage-1 kernels.
template <int kFmt, bool kStream, uint32_t kRT>
__device__ __forceinline__ void df_lm_dots(const uint16_t* __restrict__ x, uint32_t xs, uint32_t nr, uint32_t H,
                                           const void* __restrict__ w, const uint8_t* __restrict__ sb, uint32_t v,
                                           bool vec, uint32_t lane, float (&acc)[kRT]) {
    if constexpr (kFmt == kLmFp4) {
        df_dots_fp4<kStream>(x, xs, nr, H, static_cast<const uint8_t*>(w) + uint64_t(v) * (H >> 1),
                             sb + uint64_t(v) * (H >> 4), vec, lane, acc);
    } else if constexpr (kFmt == kLmFp8) {
        df_dots_fp8<kStream>(x, xs, nr, H, static_cast<const uint8_t*>(w) + uint64_t(v) * H, vec, lane, acc);
    } else {
        df_dots_bf16<kStream>(x, xs, nr, H, static_cast<const uint16_t*>(w) + uint64_t(v) * H, vec, lane, acc);
    }
}

// Logit epilogue shared by both stage-1 kernels (NaN -> -inf):
//   BF16 : acc (no multiply).
//   FP8  : row_scale[v] * acc.
//   FP4  : sc * acc, sc = row_scale ? row_scale[v] * st : st (st = s_tensor, or 1 when absent; x * 1 == x exactly,
//          so row_scale-only == one multiply by row_scale[v] and s_tensor-only == the pre-v25 st * acc).
template <int kFmt>
__device__ __forceinline__ float df_lm_logit(float acc, const float* __restrict__ row_scale, float st, uint32_t v) {
    float l = acc;
    if constexpr (kFmt == kLmFp8) {
        l = __fmul_rn(row_scale[v], acc);
    } else if constexpr (kFmt == kLmFp4) {
        const float sc = row_scale != nullptr ? __fmul_rn(row_scale[v], st) : st;
        l              = __fmul_rn(sc, acc);
    }
    return df_nan_to_ninf(l);
}

// Running top-16 merge of one row (one warp): (s_run_v / s_run_i [n_run]) U (tile logits [tile_n], ids t0 + c) ->
// sorted top-min(16, n_run + tile_n) in s_run_v / s_run_i. 16 rounds of warp argbest (pre-v25 baseline merge).
__device__ __forceinline__ void df_lm_merge_row(float* s_run_v, int32_t* s_run_i, const float* s_tile_r, uint32_t n_run,
                                                uint32_t tile_n, uint32_t t0, uint32_t lane) {
    const uint32_t n_tot = n_run + tile_n;
    const uint32_t n_sel = min(kDfTopK, n_tot);
    float          prev_v = 0.0f, my_v = -qw4_inf();
    int32_t        prev_i = 0, my_i = -1;
    bool           has_prev = false;
    for (uint32_t j = 0; j < n_sel; ++j) {
        float   bv = 0.0f;
        int32_t bi = 0;
        bool    ok = false;
        for (uint32_t c = lane; c < n_tot; c += 32u) {
            const float   cv = c < n_run ? s_run_v[c] : s_tile_r[c - n_run];
            const int32_t ci = c < n_run ? s_run_i[c] : int32_t(t0 + (c - n_run));
            if ((!has_prev || df_better(prev_v, prev_i, cv, ci)) && (!ok || df_better(cv, ci, bv, bi))) {
                bv = cv;
                bi = ci;
                ok = true;
            }
        }
        df_warp_best(bv, bi, ok);
        if (lane == j) {
            my_v = bv;
            my_i = bi;
        }
        prev_v   = bv;
        prev_i   = bi;
        has_prev = true;
    }
    __syncwarp();
    if (lane < n_sel) {
        s_run_v[lane] = my_v;
        s_run_i[lane] = my_i;
    }
    __syncwarp();
}

// Baseline stage 1 (STATOR_NO_V25_DFLASH_FAST_LMHEAD=1, or H > kDfLmHeadFastMaxH): one block per chunk, h read
// from global memory per vocab row, 16-round merge after every tile.
template <int kFmt>
__launch_bounds__(256, 4)
__global__ void qw4_df_lm_head_s1_kernel(const uint16_t* __restrict__ h, const void* __restrict__ w,
                                         const uint8_t* __restrict__ sb, const float* __restrict__ row_scale,
                                         const float* __restrict__ st_ptr, uint32_t rows, uint32_t V, uint32_t H,
                                         uint32_t nchunks, int vec) {
    __shared__ float   s_tile[kRowTile][kDfLmHeadChunk];
    __shared__ float   s_run_v[kRowTile][kDfTopK];
    __shared__ int32_t s_run_i[kRowTile][kDfTopK];

    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t blk      = blockIdx.x;
    const uint32_t chunk_sz = (V + nchunks - 1u) / nchunks;
    const uint32_t lo       = blk * chunk_sz;
    const uint32_t hi       = min(lo + chunk_sz, V);
    const float    st       = st_ptr != nullptr ? *st_ptr : 1.0f;  // st_ptr is non-null only for NVFP4_G16
    uint32_t       n_run    = 0u;  // block-uniform

    for (uint32_t t0 = lo; t0 < hi; t0 += kDfLmHeadChunk) {
        const uint32_t tile_n = min(kDfLmHeadChunk, hi - t0);
        __syncthreads();  // previous tile fully consumed
        for (uint32_t vi = warp; vi < tile_n; vi += 8u) {
            const uint32_t v = t0 + vi;
            float          acc[kRowTile];
#pragma unroll
            for (uint32_t r = 0; r < kRowTile; ++r) acc[r] = 0.0f;
            df_lm_dots<kFmt, false>(h, H, rows, H, w, sb, v, vec != 0, lane, acc);
            df_reduce_rows(rows, acc);
            if (lane == 0u) {
#pragma unroll
                for (uint32_t r = 0; r < kRowTile; ++r) {
                    if (r < rows) s_tile[r][vi] = df_lm_logit<kFmt>(acc[r], row_scale, st, v);
                }
            }
        }
        __syncthreads();
        // Running top-16 of row r (warp r % 8) over (running list, this tile).
        for (uint32_t r = warp; r < rows; r += 8u) {
            df_lm_merge_row(s_run_v[r], s_run_i[r], s_tile[r], n_run, tile_n, t0, lane);
        }
        n_run = min(kDfTopK, n_run + tile_n);
    }
    __syncthreads();
    if (threadIdx.x < rows * kDfTopK) {
        const uint32_t r = threadIdx.x / kDfTopK, j = threadIdx.x % kDfTopK;
        const uint64_t o = (uint64_t(r) * kDfLmHeadMaxChunk + blk) * kDfTopK + j;
        g_qw4_df_lm_vals[o] = j < n_run ? s_run_v[r][j] : -qw4_inf();
        g_qw4_df_lm_ids[o]  = j < n_run ? s_run_i[r][j] : int32_t(0x7FFFFFFF);  // padding (never < a real id)
    }
}

// v25 fast stage 1. Grid (qw4_df_lm_head_fast_chunks(V), ceil(rows / 8)), block 256 (8 warps):
//   * rows [r0, r0 + nr) (r0 = 8 blockIdx.y, nr <= 8) of h are staged ONCE into shared memory (H <= 2048: 32 KiB),
//     instead of being re-read from global memory for every vocab row;
//   * the weight stream uses evict-first loads (the 0.14 - 1 GB head never fits L2);
//   * per vocab row the SAME df_lm_dots (same `vec`) + df_reduce_rows + df_lm_logit as the baseline => identical
//     logit bits; each warp owns one row's running top-16 (nr <= 8 warps);
//   * a tile merge is skipped when the running list is full and no tile candidate beats its 16th entry under the
//     strict total order df_better (the merge would return the list unchanged) - after the first tile almost every
//     merge is skipped;
//   * <= 288 chunks: the global top-16 under a strict total order on distinct ids is independent of the chunking
//     (a global top-16 member is in its own chunk's top-16), so stage 2 emits the same ids and value bits.
template <int kFmt>
__launch_bounds__(256)
__global__ void qw4_df_lm_head_s1_fast_kernel(const uint16_t* __restrict__ h, const void* __restrict__ w,
                                              const uint8_t* __restrict__ sb, const float* __restrict__ row_scale,
                                              const float* __restrict__ st_ptr, uint32_t rows, uint32_t V, uint32_t H,
                                              uint32_t nchunks, int vec) {
    __shared__ __align__(16) uint16_t s_h[kDfLmHeadFastRows * kDfLmHeadFastMaxH];  // 32 KiB
    __shared__ float                  s_tile[kDfLmHeadFastRows][kDfLmHeadChunk];   //  8 KiB
    __shared__ float                  s_run_v[kDfLmHeadFastRows][kDfTopK];
    __shared__ int32_t                s_run_i[kDfLmHeadFastRows][kDfTopK];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t blk      = blockIdx.x;
    const uint32_t r0       = blockIdx.y * kDfLmHeadFastRows;
    const uint32_t nr       = min(kDfLmHeadFastRows, rows - r0);  // gridDim.y = ceil(rows / 8) => r0 < rows
    const uint32_t chunk_sz = (V + nchunks - 1u) / nchunks;
    const uint32_t lo       = blk * chunk_sz;
    const uint32_t hi       = min(lo + chunk_sz, V);
    const float    st       = st_ptr != nullptr ? *st_ptr : 1.0f;  // st_ptr is non-null only for NVFP4_G16

    // Stage h rows [r0, r0 + nr) (row stride H). vec => H % 8 == 0 and a 16-byte aligned base: copy 16-byte vectors.
    const uint16_t* hs   = h + uint64_t(r0) * H;
    const uint32_t  n_el = nr * H;  // <= 8 * 2048
    if (vec != 0) {
        const uint4* src = reinterpret_cast<const uint4*>(hs);
        uint4*       dst = reinterpret_cast<uint4*>(s_h);
        for (uint32_t i = tid; i < (n_el >> 3); i += 256u) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < n_el; i += 256u) s_h[i] = hs[i];
    }

    uint32_t n_run = 0u;  // block-uniform
    for (uint32_t t0 = lo; t0 < hi; t0 += kDfLmHeadChunk) {
        const uint32_t tile_n = min(kDfLmHeadChunk, hi - t0);
        __syncthreads();  // h staged (first tile) / previous tile fully consumed
        for (uint32_t vi = warp; vi < tile_n; vi += 8u) {
            const uint32_t v = t0 + vi;
            float          acc[kDfLmHeadFastRows];
#pragma unroll
            for (uint32_t r = 0; r < kDfLmHeadFastRows; ++r) acc[r] = 0.0f;
            df_lm_dots<kFmt, true>(s_h, H, nr, H, w, sb, v, vec != 0, lane, acc);
            df_reduce_rows(nr, acc);
            if (lane == 0u) {
#pragma unroll
                for (uint32_t r = 0; r < kDfLmHeadFastRows; ++r) {
                    if (r < nr) s_tile[r][vi] = df_lm_logit<kFmt>(acc[r], row_scale, st, v);
                }
            }
        }
        __syncthreads();
        if (warp < nr) {  // warp-uniform: warp r owns row r
            bool merge = true;
            if (n_run == kDfTopK) {
                const float   cut_v = s_run_v[warp][kDfTopK - 1u];
                const int32_t cut_i = s_run_i[warp][kDfTopK - 1u];
                bool          hit   = false;
                for (uint32_t c = lane; c < tile_n; c += 32u) {
                    hit = hit || df_better(s_tile[warp][c], int32_t(t0 + c), cut_v, cut_i);
                }
                merge = __any_sync(kQw4FullMask, hit) != 0;
            }
            if (merge) df_lm_merge_row(s_run_v[warp], s_run_i[warp], s_tile[warp], n_run, tile_n, t0, lane);
        }
        n_run = min(kDfTopK, n_run + tile_n);
    }
    __syncthreads();
    if (tid < nr * kDfTopK) {
        const uint32_t r = tid / kDfTopK, j = tid % kDfTopK;
        const uint64_t o = (uint64_t(r0 + r) * kDfLmHeadMaxChunk + blk) * kDfTopK + j;
        g_qw4_df_lm_vals[o] = j < n_run ? s_run_v[r][j] : -qw4_inf();
        g_qw4_df_lm_ids[o]  = j < n_run ? s_run_i[r][j] : int32_t(0x7FFFFFFF);  // padding (never < a real id)
    }
}

// grid (rows), block 256: 16 rounds of block argbest over nchunks x 16 stage-1 candidates.
__global__ void qw4_df_lm_head_s2_kernel(uint32_t nchunks, uint32_t vocab_offset, int32_t* __restrict__ out_ids,
                                         float* __restrict__ out_vals) {
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int     s_wok[8];
    __shared__ float   s_bv;
    __shared__ int32_t s_bi;
    __shared__ int     s_bok;

    const uint32_t r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t n      = nchunks * kDfTopK;
    const uint64_t base   = uint64_t(r) * kDfLmHeadMaxChunk * kDfTopK;
    float          prev_v = 0.0f;
    int32_t        prev_i = 0;
    bool           has_prev = false;
    for (uint32_t j = 0; j < kDfTopK; ++j) {
        float   bv = 0.0f;
        int32_t bi = 0;
        bool    ok = false;
        for (uint32_t c = tid; c < n; c += 256u) {
            const float   cv = g_qw4_df_lm_vals[base + c];
            const int32_t ci = g_qw4_df_lm_ids[base + c];
            if (ci == int32_t(0x7FFFFFFF)) continue;  // padding
            if ((!has_prev || df_better(prev_v, prev_i, cv, ci)) && (!ok || df_better(cv, ci, bv, bi))) {
                bv = cv;
                bi = ci;
                ok = true;
            }
        }
        df_warp_best(bv, bi, ok);
        if (lane == 0u) {
            s_wv[warp]  = bv;
            s_wi[warp]  = bi;
            s_wok[warp] = ok ? 1 : 0;
        }
        __syncthreads();
        if (tid == 0u) {
            float   tv = 0.0f;
            int32_t ti = 0;
            bool    tok = false;
            for (uint32_t w = 0; w < 8u; ++w) {
                if (s_wok[w] != 0 && (!tok || df_better(s_wv[w], s_wi[w], tv, ti))) {
                    tv  = s_wv[w];
                    ti  = s_wi[w];
                    tok = true;
                }
            }
            s_bv  = tv;
            s_bi  = ti;
            s_bok = tok ? 1 : 0;
            out_ids[uint64_t(r) * kDfTopK + j]  = tok ? int32_t(uint32_t(ti) + vocab_offset) : -1;
            out_vals[uint64_t(r) * kDfTopK + j] = tok ? tv : -qw4_inf();
        }
        __syncthreads();
        prev_v   = s_bv;
        prev_i   = s_bi;
        has_prev = s_bok != 0;
        if (!has_prev) {  // fewer than 16 candidates (V < 16): remaining slots get the "none" marker
            if (tid > j && tid < kDfTopK) {
                out_ids[uint64_t(r) * kDfTopK + tid]  = -1;
                out_vals[uint64_t(r) * kDfTopK + tid] = -qw4_inf();
            }
            return;  // block-uniform (shared flag)
        }
    }
}

// =====================================================================================================================
// 10. Merge of two top-16 lists (magneto k_dflash_p2p_merge_top16): one warp per row, rank counting
// =====================================================================================================================
__device__ __forceinline__ bool df_merge_before(float va, int32_t ia, uint32_t sa, float vb, int32_t ib, uint32_t sb) {
    if (va > vb) return true;
    if (vb > va) return false;
    if (ia != ib) return ia < ib;
    return sa < sb;
}

__global__ void qw4_df_merge_top16_kernel(const int32_t* __restrict__ ids0, const float* __restrict__ vals0,
                                          const int32_t* __restrict__ ids1, const float* __restrict__ vals1,
                                          int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const uint32_t row  = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const bool     rem  = lane >= kDfTopK;
    const uint64_t o    = uint64_t(row) * kDfTopK + (lane & (kDfTopK - 1u));
    float          v    = rem ? vals1[o] : vals0[o];
    if (!df_finite(v)) v = kDfMergeFloor;
    const int32_t id   = rem ? ids1[o] : ids0[o];
    uint32_t      rank = 0u;
#pragma unroll
    for (uint32_t s = 0; s < 32u; ++s) {
        const float   vs = __shfl_sync(kQw4FullMask, v, int(s));
        const int32_t is = __shfl_sync(kQw4FullMask, id, int(s));
        if (s != lane && df_merge_before(vs, is, s, v, id, lane)) ++rank;
    }
    if (rank < kDfTopK) {
        out_ids[uint64_t(row) * kDfTopK + rank]  = id;
        out_vals[uint64_t(row) * kDfTopK + rank] = v;
    }
}

// =====================================================================================================================
// 11. Pairwise CandidateSelector (magneto k_dflash_cand_select, greedy), one block of 512 threads (16 warps)
// =====================================================================================================================
constexpr uint32_t kSelThreads = 512;

__global__ void qw4_df_cand_select_kernel(const uint16_t* __restrict__ final_h, const uint16_t* __restrict__ sel_proj,
                                          const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                                          const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_vals,
                                          uint32_t anchor_tok, const DFlashStepParamsDev* __restrict__ d,
                                          uint32_t k_draft, uint32_t vocab, uint32_t H, uint32_t rank, uint32_t top_k,
                                          float output_mul, int vec, int32_t* __restrict__ out) {
    __shared__ float   s_hp[kDfMaxDraft][kDfMaxSelRank];
    __shared__ float   s_ph[kDfMaxSelRank];
    __shared__ float   s_l[kDfTopK];
    __shared__ int32_t s_id[kDfTopK];
    __shared__ int32_t s_prev;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    // hp[s, rk] = final_h[s, :] . sel_proj[rk, :]  (FP32, warp per selector-rank row)
    for (uint32_t rk = warp; rk < rank; rk += kSelThreads / 32u) {
        float acc[kRowTile];
#pragma unroll
        for (uint32_t r = 0; r < kRowTile; ++r) acc[r] = 0.0f;
        df_dots_bf16(final_h, H, k_draft, H, sel_proj + uint64_t(rk) * H, vec != 0, lane, acc);
        df_reduce_rows(k_draft, acc);
        if (lane == 0u) {
#pragma unroll
            for (uint32_t r = 0; r < kRowTile; ++r) {
                if (r < k_draft) s_hp[r][rk] = acc[r];
            }
        }
    }
    if (tid == 0u) {
        s_prev = d != nullptr ? d->anchor_tok : int32_t(anchor_tok);
        out[kDfPackNkOff] = int32_t(k_draft);
    }
    if (tid >= k_draft && tid < kDfMaxDraft) {  // unused slots: deterministic zeros
        out[kDfPackIdsOff + tid]   = 0;
        out[kDfPackProbsOff + tid] = 0;
    }
    __syncthreads();

    for (uint32_t s = 0; s < k_draft; ++s) {
        const int32_t prev    = s_prev;
        const bool    prev_ok = prev >= 0 && uint32_t(prev) < vocab;
        for (uint32_t i = tid; i < rank; i += kSelThreads) {
            const float pv = prev_ok ? qw4_bf2f(pred_cb[uint64_t(prev) * rank + i]) : 0.0f;
            s_ph[i]        = __fmul_rn(pv, s_hp[s][i]);
        }
        __syncthreads();
        if (warp < top_k) {
            const int32_t vid = cand_ids[uint64_t(s) * kDfTopK + warp];
            const bool    ok  = vid >= 0 && uint32_t(vid) < vocab;
            float         dt  = 0.0f;
            if (ok) {
                const uint16_t* srow = succ_cb + uint64_t(vid) * rank;
                for (uint32_t i = lane; i < rank; i += 32u) dt = fmaf(qw4_bf2f(srow[i]), s_ph[i], dt);
            }
            dt = qw4_warp_sum(dt);  // warp-uniform (`ok` is per warp)
            if (lane == 0u) {
                float base = __fmul_rn(cand_vals[uint64_t(s) * kDfTopK + warp], output_mul);
                if (!df_finite(base)) base = kDfMergeFloor;
                const float l = __fadd_rn(base, dt);
                s_l[warp]     = (ok && df_finite(l)) ? l : -qw4_inf();
                s_id[warp]    = ok ? vid : -1;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            float    best_l = 0.0f, max_l = -qw4_inf();
            int32_t  best_v = 0;
            bool     any    = false;
            for (uint32_t j = 0; j < top_k; ++j) {
                if (s_id[j] < 0 || !df_finite(s_l[j])) continue;
                max_l = fmaxf(max_l, s_l[j]);
                if (!any || df_better(s_l[j], s_id[j], best_l, best_v)) {
                    best_l = s_l[j];
                    best_v = s_id[j];
                    any    = true;
                }
            }
            float prob = 0.0f;
            if (any) {
                float sum_e = 0.0f;
                for (uint32_t j = 0; j < top_k; ++j) {
                    if (s_id[j] >= 0 && df_finite(s_l[j])) sum_e = __fadd_rn(sum_e, expf(__fadd_rn(s_l[j], -max_l)));
                }
                prob = sum_e > 0.0f ? __fdiv_rn(expf(__fadd_rn(best_l, -max_l)), sum_e) : 0.0f;
            }
            out[kDfPackIdsOff + s]   = best_v;
            out[kDfPackProbsOff + s] = __float_as_int(prob);
            s_prev                   = best_v;
        }
        __syncthreads();
    }
}

// Stage-1 launch of one lm_head format (arguments validated by the caller). fast: grid (nchunks, row tiles of 8).
template <int kFmt>
void launch_lm_s1(cudaStream_t st, bool fast, uint32_t nchunks, const uint16_t* h, const void* w, const uint8_t* sb,
                  const float* rs, const float* stp, uint32_t rows, uint32_t V, uint32_t H, int vec) {
    if (fast) {
        const dim3 grid(nchunks, (rows + kDfLmHeadFastRows - 1u) / kDfLmHeadFastRows);
        qw4_df_lm_head_s1_fast_kernel<kFmt><<<grid, 256, 0, st>>>(h, w, sb, rs, stp, rows, V, H, nchunks, vec);
    } else {
        qw4_df_lm_head_s1_kernel<kFmt><<<nchunks, 256, 0, st>>>(h, w, sb, rs, stp, rows, V, H, nchunks, vec);
    }
}

} // namespace

// =====================================================================================================================
// Host launchers
// =====================================================================================================================
Status qw4_df_capture_tap_exact(const CudaStream& s, BufferView x_bf16, BufferView taps_bf16, uint32_t rows,
                                uint32_t hidden_size, uint32_t tap_idx, uint32_t num_taps) {
    if (rows == 0u) return Status::Ok();
    if (hidden_size == 0u || num_taps == 0u || tap_idx >= num_taps) return bad_arg("capture_tap: bad geometry");
    if (rows > 65535u) return bad_arg("capture_tap: rows > 65535");
    const uint64_t H = hidden_size;
    if (!span_ok(x_bf16, uint64_t(rows) * H * 2u)) return bad_arg("capture_tap: x too small");
    if (!span_ok(taps_bf16, uint64_t(rows) * num_taps * H * 2u)) return bad_arg("capture_tap: taps too small");
    if (!aligned(x_bf16, 2u) || !aligned(taps_bf16, 2u)) return bad_arg("capture_tap: misaligned");
    const uint32_t gx = std::min((hidden_size + 255u) / 256u, 64u);
    qw4_df_capture_tap_kernel<<<dim3(gx, rows), 256, 0, raw(s)>>>(x_bf16.dev_ptr<const uint16_t>(),
                                                                taps_bf16.dev_ptr<uint16_t>(), hidden_size, tap_idx,
                                                                num_taps);
    return launch_status("qw4_df_capture_tap_exact");
}

Status qw4_df_quantize_nvfp4_weight_exact(const CudaStream& s, BufferView w_bf16, BufferView w_u8, BufferView s_block_u8,
                                          BufferView s_tensor_f32, uint32_t n_rows, uint32_t k_cols) {
    if (n_rows == 0u || k_cols == 0u || (k_cols % 16u) != 0u) return bad_arg("quantize_nvfp4: k_cols % 16 != 0");
    const uint64_t n = uint64_t(n_rows) * k_cols;
    if (!span_ok(w_bf16, n * 2u)) return bad_arg("quantize_nvfp4: w_bf16 too small");
    if (!span_ok(w_u8, n / 2u)) return bad_arg("quantize_nvfp4: w_u8 too small");
    if (!span_ok(s_block_u8, n / 16u)) return bad_arg("quantize_nvfp4: s_block too small");
    if (!span_ok(s_tensor_f32, 4u) || !aligned(s_tensor_f32, 4u)) return bad_arg("quantize_nvfp4: s_tensor invalid");
    if (!aligned(w_bf16, 2u)) return bad_arg("quantize_nvfp4: w_bf16 misaligned");
    const cudaStream_t st = raw(s);
    const cudaError_t  e  = cudaMemsetAsync(s_tensor_f32.dev_ptr(), 0, 4u, st);
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("quantize_nvfp4 memset: ") + cudaGetErrorString(e));
    }
    const uint32_t g1 = uint32_t(std::min<uint64_t>((n + 255u) / 256u, 1024u));
    qw4_df_nvfp4_amax_kernel<<<g1, 256, 0, st>>>(w_bf16.dev_ptr<const uint16_t>(), n, s_tensor_f32.dev_ptr<uint32_t>());
    qw4_df_nvfp4_tensor_scale_kernel<<<1, 32, 0, st>>>(s_tensor_f32.dev_ptr<float>());
    const uint64_t nb = n / 16u;
    const uint32_t g3 = uint32_t(std::min<uint64_t>((nb + 255u) / 256u, 4096u));
    qw4_df_nvfp4_quant_kernel<<<g3, 256, 0, st>>>(w_bf16.dev_ptr<const uint16_t>(), w_u8.dev_ptr<uint8_t>(),
                                                  s_block_u8.dev_ptr<uint8_t>(), s_tensor_f32.dev_ptr<const float>(), nb);
    return launch_status("qw4_df_quantize_nvfp4_weight_exact");
}

Status qw4_df_linear_bf16_exact(const CudaStream& s, BufferView x_bf16, BufferView w_bf16, BufferView out_bf16,
                                uint32_t rows, uint32_t n_rows, uint32_t k_cols) {
    if (rows == 0u) return Status::Ok();
    if (n_rows == 0u || k_cols == 0u) return bad_arg("linear_bf16: empty weight");
    if (rows > 65535u * kRowTile) return bad_arg("linear_bf16: too many rows");
    if (!span_ok(x_bf16, uint64_t(rows) * k_cols * 2u)) return bad_arg("linear_bf16: x too small");
    if (!span_ok(w_bf16, uint64_t(n_rows) * k_cols * 2u)) return bad_arg("linear_bf16: w too small");
    if (!span_ok(out_bf16, uint64_t(rows) * n_rows * 2u)) return bad_arg("linear_bf16: out too small");
    if (!aligned(x_bf16, 2u) || !aligned(w_bf16, 2u) || !aligned(out_bf16, 2u)) return bad_arg("linear_bf16: misaligned");
    if (overlaps(out_bf16, uint64_t(rows) * n_rows * 2u, x_bf16, uint64_t(rows) * k_cols * 2u)) {
        return bad_arg("linear_bf16: out aliases x");
    }
    const int vec = ((k_cols % 8u) == 0u && aligned(x_bf16, 16u) && aligned(w_bf16, 16u)) ? 1 : 0;
    const dim3 grid((n_rows + 7u) / 8u, (rows + kRowTile - 1u) / kRowTile);
    qw4_df_linear_bf16_kernel<<<grid, 256, 0, raw(s)>>>(x_bf16.dev_ptr<const uint16_t>(), w_bf16.dev_ptr<const uint16_t>(),
                                                        out_bf16.dev_ptr<uint16_t>(), rows, n_rows, k_cols, vec);
    return launch_status("qw4_df_linear_bf16_exact");
}

Status qw4_df_swiglu_bf16_exact(const CudaStream& s, BufferView gate_bf16, BufferView up_bf16, BufferView out_bf16,
                                uint32_t rows, uint32_t inter_dim) {
    if (rows == 0u || inter_dim == 0u) return Status::Ok();
    const uint64_t n = uint64_t(rows) * inter_dim;
    if (!span_ok(gate_bf16, n * 2u) || !span_ok(up_bf16, n * 2u) || !span_ok(out_bf16, n * 2u)) {
        return bad_arg("swiglu_bf16: buffer too small");
    }
    if (!aligned(gate_bf16, 2u) || !aligned(up_bf16, 2u) || !aligned(out_bf16, 2u)) return bad_arg("swiglu_bf16: misaligned");
    const uint32_t g = uint32_t(std::min<uint64_t>((n + 255u) / 256u, 4096u));
    qw4_df_swiglu_bf16_kernel<<<g, 256, 0, raw(s)>>>(gate_bf16.dev_ptr<const uint16_t>(), up_bf16.dev_ptr<const uint16_t>(),
                                                     out_bf16.dev_ptr<uint16_t>(), n);
    return launch_status("qw4_df_swiglu_bf16_exact");
}

Status qw4_df_rmsnorm_exact(const CudaStream& s, BufferView x_bf16, BufferView norm_bf16, BufferView out_bf16,
                            uint32_t rows, uint32_t dim, float eps, bool add_residual, BufferView res_inout_bf16) {
    if (rows == 0u) return Status::Ok();
    if (dim == 0u || dim > kDfMaxNormDim) return bad_arg("rmsnorm: dim must be in 1..8192");
    const uint64_t bytes = uint64_t(rows) * dim * 2u;
    if (!span_ok(x_bf16, bytes) || !span_ok(out_bf16, bytes)) return bad_arg("rmsnorm: x / out too small");
    if (!span_ok(norm_bf16, uint64_t(dim) * 2u)) return bad_arg("rmsnorm: norm weight too small");
    if (add_residual && !span_ok(res_inout_bf16, bytes)) return bad_arg("rmsnorm: residual too small");
    if (!aligned(x_bf16, 2u) || !aligned(out_bf16, 2u) || !aligned(norm_bf16, 2u) ||
        (add_residual && !aligned(res_inout_bf16, 2u))) {
        return bad_arg("rmsnorm: misaligned");
    }
    if (rows > 0x7FFFFFFFu) return bad_arg("rmsnorm: too many rows");
    qw4_df_rmsnorm_kernel<<<rows, 256, 0, raw(s)>>>(x_bf16.dev_ptr<const uint16_t>(), norm_bf16.dev_ptr<const uint16_t>(),
                                                   out_bf16.dev_ptr<uint16_t>(),
                                                   add_residual ? res_inout_bf16.dev_ptr<uint16_t>() : nullptr, dim, eps,
                                                   add_residual ? 1 : 0);
    return launch_status("qw4_df_rmsnorm_exact");
}

Status qw4_df_dyn_conv_exact(const CudaStream& s, BufferView x_bf16, BufferView kp_out_bf16, BufferView base_kernel_bf16,
                             BufferView out_bf16, uint32_t rows, uint32_t hidden_size, uint32_t conv_k, uint32_t conv_g,
                             uint32_t side, const DFlashStepParamsDev* d_params) {
    if (rows == 0u) return Status::Ok();
    if (hidden_size == 0u || conv_g == 0u || (hidden_size % conv_g) != 0u) return bad_arg("dyn_conv: H % conv_g != 0");
    if (conv_k != 1u && conv_k != 2u) return unsupported("dyn_conv: conv_k must be 1 or 2");
    if (side > 1u) return bad_arg("dyn_conv: side must be 0 or 1");
    if (rows > 65535u) return bad_arg("dyn_conv: rows > 65535");
    const uint64_t H     = hidden_size;
    const uint64_t G     = H / conv_g;
    const uint64_t bytes = uint64_t(rows) * H * 2u;
    if (!span_ok(x_bf16, bytes) || !span_ok(out_bf16, bytes)) return bad_arg("dyn_conv: x / out too small");
    if (!span_ok(kp_out_bf16, uint64_t(rows) * 2u * conv_k * G * 2u)) return bad_arg("dyn_conv: kp_out too small");
    if (!span_ok(base_kernel_bf16, 2u * conv_k * H * 2u)) return bad_arg("dyn_conv: base_kernel too small");
    if (!aligned(x_bf16, 2u) || !aligned(out_bf16, 2u) || !aligned(kp_out_bf16, 2u) || !aligned(base_kernel_bf16, 2u)) {
        return bad_arg("dyn_conv: misaligned");
    }
    if (overlaps(out_bf16, bytes, x_bf16, bytes)) return bad_arg("dyn_conv: out aliases x (reads row t - 1)");
    const dim3 grid((hidden_size + 255u) / 256u, rows);
    qw4_df_dyn_conv_kernel<<<grid, 256, 0, raw(s)>>>(x_bf16.dev_ptr<const uint16_t>(), kp_out_bf16.dev_ptr<const uint16_t>(),
                                                     base_kernel_bf16.dev_ptr<const uint16_t>(), out_bf16.dev_ptr<uint16_t>(),
                                                     hidden_size, conv_k, conv_g, side, d_params);
    return launch_status("qw4_df_dyn_conv_exact");
}

Status qw4_df_dyn_conv_rmsnorm_exact(const CudaStream& s, BufferView x_bf16, BufferView kp_out_bf16,
                                     BufferView base_kernel_bf16, BufferView norm_bf16, BufferView out_bf16,
                                     uint32_t rows, uint32_t hidden_size, uint32_t conv_k, uint32_t conv_g, uint32_t side,
                                     float eps, bool add_residual, BufferView res_inout_bf16,
                                     const DFlashStepParamsDev* d_params, BufferView scratch_y_bf16) {
    if (rows == 0u) return Status::Ok();
    // Union of the qw4_df_dyn_conv_exact and qw4_df_rmsnorm_exact contracts (independent of the fuse toggle).
    if (hidden_size == 0u || hidden_size > kDfMaxNormDim) return bad_arg("dyn_conv_rmsnorm: H must be in 1..8192");
    if (conv_g == 0u || (hidden_size % conv_g) != 0u) return bad_arg("dyn_conv_rmsnorm: H % conv_g != 0");
    if (conv_k != 1u && conv_k != 2u) return unsupported("dyn_conv_rmsnorm: conv_k must be 1 or 2");
    if (side > 1u) return bad_arg("dyn_conv_rmsnorm: side must be 0 or 1");
    if (rows > 65535u) return bad_arg("dyn_conv_rmsnorm: rows > 65535");
    const uint64_t H     = hidden_size;
    const uint64_t G     = H / conv_g;
    const uint64_t bytes = uint64_t(rows) * H * 2u;
    if (!span_ok(x_bf16, bytes) || !span_ok(out_bf16, bytes)) return bad_arg("dyn_conv_rmsnorm: x / out too small");
    if (!span_ok(kp_out_bf16, uint64_t(rows) * 2u * conv_k * G * 2u)) return bad_arg("dyn_conv_rmsnorm: kp_out too small");
    if (!span_ok(base_kernel_bf16, 2u * conv_k * H * 2u)) return bad_arg("dyn_conv_rmsnorm: base_kernel too small");
    if (!span_ok(norm_bf16, H * 2u)) return bad_arg("dyn_conv_rmsnorm: norm weight too small");
    if (add_residual && !span_ok(res_inout_bf16, bytes)) return bad_arg("dyn_conv_rmsnorm: residual too small");
    if (!aligned(x_bf16, 2u) || !aligned(out_bf16, 2u) || !aligned(kp_out_bf16, 2u) || !aligned(base_kernel_bf16, 2u) ||
        !aligned(norm_bf16, 2u) || (add_residual && !aligned(res_inout_bf16, 2u))) {
        return bad_arg("dyn_conv_rmsnorm: misaligned");
    }
    if (overlaps(out_bf16, bytes, x_bf16, bytes)) return bad_arg("dyn_conv_rmsnorm: out aliases x (reads row t - 1)");
    if (add_residual && overlaps(res_inout_bf16, bytes, x_bf16, bytes)) {
        return bad_arg("dyn_conv_rmsnorm: res_inout aliases x (reads row t - 1)");
    }
    if (scratch_y_bf16.valid()) {
        if (!span_ok(scratch_y_bf16, bytes) || !aligned(scratch_y_bf16, 2u)) {
            return bad_arg("dyn_conv_rmsnorm: scratch_y too small / misaligned");
        }
        if (overlaps(scratch_y_bf16, bytes, x_bf16, bytes) || overlaps(scratch_y_bf16, bytes, out_bf16, bytes) ||
            (add_residual && overlaps(scratch_y_bf16, bytes, res_inout_bf16, bytes))) {
            return bad_arg("dyn_conv_rmsnorm: scratch_y aliases x / out / res_inout");
        }
    }

    if (!qw4_df_fuse_enabled()) {  // STATOR_NO_V25_DFLASH_FUSE=1: the unfused pair (live env read, never cached)
        BufferView y{};
        if (scratch_y_bf16.valid()) {
            y = scratch_y_bf16;
        } else if (!add_residual || !overlaps(out_bf16, bytes, res_inout_bf16, bytes)) {
            y = out_bf16;  // conv into out, then RMSNorm in place (out never overlaps x)
        }
        if (y.valid()) {
            const Status sc = qw4_df_dyn_conv_exact(s, x_bf16, kp_out_bf16, base_kernel_bf16, y, rows, hidden_size, conv_k,
                                                    conv_g, side, d_params);
            if (!sc.ok()) return sc;
            return qw4_df_rmsnorm_exact(s, y, norm_bf16, out_bf16, rows, hidden_size, eps, add_residual, res_inout_bf16);
        }
        // out aliases res_inout and no scratch: fall through to the fused kernel (bitwise identical).
    }
    qw4_df_dyn_conv_rmsnorm_kernel<<<rows, 256, 0, raw(s)>>>(
        x_bf16.dev_ptr<const uint16_t>(), kp_out_bf16.dev_ptr<const uint16_t>(), base_kernel_bf16.dev_ptr<const uint16_t>(),
        norm_bf16.dev_ptr<const uint16_t>(), out_bf16.dev_ptr<uint16_t>(),
        add_residual ? res_inout_bf16.dev_ptr<uint16_t>() : nullptr, hidden_size, conv_k, conv_g, side, d_params, eps,
        add_residual ? 1 : 0);
    return launch_status("qw4_df_dyn_conv_rmsnorm_exact");
}

Status qw4_df_qk_norm_rope_ring_write_exact(const CudaStream& s, BufferView qkv_bf16, BufferView q_norm_bf16,
                                            BufferView k_norm_bf16, BufferView q_out_bf16, BufferView k_ring_bf16,
                                            BufferView v_ring_bf16, uint32_t q_heads, uint32_t kv_heads,
                                            uint32_t head_dim, uint32_t ring_cap, float rms_eps, float rope_theta,
                                            uint32_t rows, int32_t pos0, const DFlashStepParamsDev* d_params,
                                            bool write_q, bool use_anchor_offset) {
    if (rows == 0u) return Status::Ok();
    if (kv_heads == 0u || (write_q && q_heads == 0u)) return bad_arg("qk_rope: no heads");
    if (head_dim == 0u || head_dim > kDfMaxHeadDim || (head_dim % 32u) != 0u) {
        return unsupported("qk_rope: head_dim must be a multiple of 32 in 32..256");
    }
    if (ring_cap == 0u || rows > ring_cap) return bad_arg("qk_rope: rows must be in 1..ring_cap");
    if (rows > 65535u) return bad_arg("qk_rope: rows > 65535");
    if (d_params == nullptr && pos0 < 0) return bad_arg("qk_rope: pos0 < 0");
    if (!(rope_theta > 0.0f)) return bad_arg("qk_rope: rope_theta must be > 0");
    const uint64_t hd   = head_dim;
    const uint64_t full = uint64_t(rows) * (uint64_t(q_heads) + 2u * kv_heads) * hd * 2u;
    const uint64_t kvo  = uint64_t(rows) * 2u * kv_heads * hd * 2u;
    uint32_t       k_head_off = q_heads;
    uint32_t       in_stride  = (q_heads + 2u * kv_heads) * head_dim;
    if (!span_ok(qkv_bf16, full)) {
        if (write_q || !span_ok(qkv_bf16, kvo)) return bad_arg("qk_rope: qkv too small");
        k_head_off = 0u;  // magneto ingest layout: k | v only
        in_stride  = 2u * kv_heads * head_dim;
    }
    if (!span_ok(k_norm_bf16, hd * 2u)) return bad_arg("qk_rope: k_norm too small");
    if (write_q && !span_ok(q_norm_bf16, hd * 2u)) return bad_arg("qk_rope: q_norm too small");
    if (write_q && !span_ok(q_out_bf16, uint64_t(rows) * q_heads * hd * 2u)) return bad_arg("qk_rope: q_out too small");
    const uint64_t ring_bytes = uint64_t(ring_cap) * kv_heads * hd * 2u;
    if (!span_ok(k_ring_bf16, ring_bytes) || !span_ok(v_ring_bf16, ring_bytes)) return bad_arg("qk_rope: ring too small");
    if (!aligned(qkv_bf16, 2u) || !aligned(k_ring_bf16, 2u) || !aligned(v_ring_bf16, 2u) || !aligned(k_norm_bf16, 2u) ||
        (write_q && (!aligned(q_out_bf16, 2u) || !aligned(q_norm_bf16, 2u)))) {
        return bad_arg("qk_rope: misaligned");
    }
    const uint32_t nq_eff = write_q ? q_heads : 0u;
    const dim3     grid(nq_eff + 2u * kv_heads, rows);
    qw4_df_qk_rope_ring_kernel<<<grid, head_dim, 0, raw(s)>>>(
        qkv_bf16.dev_ptr<const uint16_t>(), write_q ? q_norm_bf16.dev_ptr<const uint16_t>() : nullptr,
        k_norm_bf16.dev_ptr<const uint16_t>(), write_q ? q_out_bf16.dev_ptr<uint16_t>() : nullptr,
        k_ring_bf16.dev_ptr<uint16_t>(), v_ring_bf16.dev_ptr<uint16_t>(), q_heads, nq_eff, kv_heads, k_head_off,
        in_stride, head_dim, ring_cap, rms_eps, rope_theta, pos0, d_params, use_anchor_offset ? 1 : 0);
    return launch_status("qw4_df_qk_norm_rope_ring_write_exact");
}

Status qw4_df_gqa_attn_exact(const CudaStream& s, BufferView q_bf16, BufferView k_ring_bf16, BufferView v_ring_bf16,
                             BufferView out_bf16, BufferView partial_f32, uint32_t q_heads, uint32_t kv_heads,
                             uint32_t head_dim, uint32_t ring_cap, uint32_t window_size, uint32_t block_rows,
                             int32_t anchor_pos, const DFlashStepParamsDev* d_params, bool is_causal) {
    if (block_rows == 0u) return Status::Ok();
    if (block_rows > kDfMaxAttnRows) return bad_arg("gqa_attn: block_rows > 16");
    if (kv_heads == 0u || q_heads == 0u || (q_heads % kv_heads) != 0u) return bad_arg("gqa_attn: q_heads % kv_heads != 0");
    if (head_dim == 0u || head_dim > kDfMaxHeadDim || (head_dim % 32u) != 0u) {
        return unsupported("gqa_attn: head_dim must be a multiple of 32 in 32..256");
    }
    if (window_size == 0u || ring_cap == 0u || uint64_t(window_size) + block_rows - 1u > ring_cap) {
        return bad_arg("gqa_attn: window + block_rows - 1 must be <= ring_cap");
    }
    if (d_params == nullptr && anchor_pos < 0) return bad_arg("gqa_attn: anchor_pos < 0");
    const uint64_t hd    = head_dim;
    const uint64_t qkb   = uint64_t(block_rows) * q_heads * hd * 2u;
    const uint64_t ringb = uint64_t(ring_cap) * kv_heads * hd * 2u;
    if (!span_ok(q_bf16, qkb) || !span_ok(out_bf16, qkb)) return bad_arg("gqa_attn: q / out too small");
    if (!span_ok(k_ring_bf16, ringb) || !span_ok(v_ring_bf16, ringb)) return bad_arg("gqa_attn: ring too small");
    if (!aligned(q_bf16, 2u) || !aligned(out_bf16, 2u) || !aligned(k_ring_bf16, 2u) || !aligned(v_ring_bf16, 2u)) {
        return bad_arg("gqa_attn: misaligned");
    }
    if (overlaps(out_bf16, qkb, q_bf16, qkb)) return bad_arg("gqa_attn: out aliases q");

    uint32_t max_splits = 0u;
    if (partial_f32.valid() && aligned(partial_f32, 8u)) {
        const uint64_t per = qw4_df_attn_partial_bytes(q_heads, head_dim, block_rows, 1u);
        max_splits         = uint32_t(std::min<uint64_t>(partial_f32.size / per, kDfMaxSplits));
    }
    const bool  use_partial = max_splits > 0u;
    if (!use_partial) max_splits = 1u;
    const float scale_log2 = (1.0f / std::sqrt(float(head_dim))) * 1.4426950408889634f;

    uint32_t host_splits = 1u, grid_splits = max_splits;
    if (d_params == nullptr) {
        const uint32_t pos0 = uint32_t(anchor_pos);
        host_splits = qw4_df_effective_splits(0u, qw4_df_attn_tot_keys(pos0, block_rows, window_size), block_rows,
                                              kv_heads, max_splits);
        grid_splits = host_splits;
    }
    float* const       part = use_partial ? partial_f32.dev_ptr<float>() : nullptr;
    const cudaStream_t st   = raw(s);
    qw4_df_attn_s1_kernel<<<dim3(q_heads, grid_splits, block_rows), kAttnWarps * 32u, 0, st>>>(
        q_bf16.dev_ptr<const uint16_t>(), k_ring_bf16.dev_ptr<const uint16_t>(), v_ring_bf16.dev_ptr<const uint16_t>(),
        out_bf16.dev_ptr<uint16_t>(), part, q_heads, kv_heads, head_dim, ring_cap, window_size, block_rows, anchor_pos,
        host_splits, max_splits, scale_log2, d_params, is_causal ? 1 : 0);
    if (use_partial) {
        qw4_df_attn_comb_kernel<<<dim3(q_heads, block_rows), 32, 0, st>>>(
            part, out_bf16.dev_ptr<uint16_t>(), q_heads, kv_heads, head_dim, window_size, block_rows, anchor_pos,
            host_splits, max_splits, d_params);
    }
    return launch_status("qw4_df_gqa_attn_exact");
}

Status qw4_df_lm_head_top16_exact(const CudaStream& s, BufferView h_bf16, const DenseWeight& lm_head_shard,
                                  uint32_t vocab_offset, uint32_t rows, BufferView out_ids_i32, BufferView out_vals_f32) {
    if (rows == 0u) return Status::Ok();
    if (rows > kDfMaxHeadRows) return bad_arg("lm_head_top16: rows > 16");
    const uint32_t V = lm_head_shard.n_rows, H = lm_head_shard.k_cols;
    if (V < kDfTopK || H == 0u) return bad_arg("lm_head_top16: shard needs >= 16 rows");
    // Format by `quant` (DenseWeight::is_fp8_row() is also true for an NVFP4_G16 weight carrying a row_scale).
    int fmt = kLmBf16;
    if (lm_head_shard.quant == QuantKind::NVFP4_G16) {
        fmt = kLmFp4;
    } else if (lm_head_shard.quant == QuantKind::FP8_PerRow) {
        fmt = kLmFp8;
    } else if (lm_head_shard.quant != QuantKind::None || lm_head_shard.row_scale.valid()) {
        return unsupported("lm_head_top16: only BF16 / FP8_PerRow / NVFP4_G16 heads");
    }
    if (!span_ok(h_bf16, uint64_t(rows) * H * 2u) || !aligned(h_bf16, 2u)) return bad_arg("lm_head_top16: h invalid");
    if (!span_ok(out_ids_i32, uint64_t(rows) * kDfTopK * 4u) || !span_ok(out_vals_f32, uint64_t(rows) * kDfTopK * 4u) ||
        !aligned(out_ids_i32, 4u) || !aligned(out_vals_f32, 4u)) {
        return bad_arg("lm_head_top16: outputs invalid");
    }
    const DenseWeight& dw  = lm_head_shard;
    const float*       rs  = nullptr;  // row scale (FP8: required; NVFP4: optional)
    const float*       stp = nullptr;  // NVFP4 s_tensor (optional)
    const uint8_t*     sbp = nullptr;  // NVFP4 s_block
    int                vec = 0;
    if (fmt == kLmFp4) {
        if ((H % 16u) != 0u) return bad_arg("lm_head_top16: NVFP4 H % 16 != 0");
        if (!span_ok(dw.w, uint64_t(V) * H / 2u) || !span_ok(dw.s_block, uint64_t(V) * H / 16u)) {
            return bad_arg("lm_head_top16: NVFP4 weight too small");
        }
        if (dw.s_tensor.valid() && (!span_ok(dw.s_tensor, 4u) || !aligned(dw.s_tensor, 4u))) {
            return bad_arg("lm_head_top16: s_tensor must be >= 4 bytes and 4-byte aligned");
        }
        if (dw.row_scale.valid() && (!span_ok(dw.row_scale, uint64_t(V) * 4u) || !aligned(dw.row_scale, 4u))) {
            return bad_arg("lm_head_top16: NVFP4 row_scale must be >= 4 V bytes and 4-byte aligned");
        }
        stp = dw.s_tensor.valid() ? dw.s_tensor.dev_ptr<const float>() : nullptr;
        rs  = dw.row_scale.valid() ? dw.row_scale.dev_ptr<const float>() : nullptr;
        sbp = dw.s_block.dev_ptr<const uint8_t>();
        vec = (aligned(h_bf16, 16u) && aligned(dw.w, 8u)) ? 1 : 0;
    } else if (fmt == kLmFp8) {
        if (!span_ok(dw.w, uint64_t(V) * H)) return bad_arg("lm_head_top16: FP8 weight too small");
        if (!span_ok(dw.row_scale, uint64_t(V) * 4u) || !aligned(dw.row_scale, 4u)) {
            return bad_arg("lm_head_top16: FP8_PerRow row_scale must be >= 4 V bytes and 4-byte aligned");
        }
        rs  = dw.row_scale.dev_ptr<const float>();
        vec = ((H % 16u) == 0u && aligned(h_bf16, 16u) && aligned(dw.w, 16u)) ? 1 : 0;
    } else {
        if (!span_ok(dw.w, uint64_t(V) * H * 2u) || !aligned(dw.w, 2u)) return bad_arg("lm_head_top16: BF16 weight invalid");
        vec = ((H % 8u) == 0u && aligned(h_bf16, 16u) && aligned(dw.w, 16u)) ? 1 : 0;
    }

    // Validation above never depends on the rollback toggle (live env read, never cached).
    const bool         fast    = qw4_df_fast_lmhead_enabled() && H <= kDfLmHeadFastMaxH;
    const uint32_t     nchunks = fast ? qw4_df_lm_head_fast_chunks(V) : qw4_df_lm_head_chunks(V);
    const cudaStream_t st      = raw(s);
    const uint16_t*    hp      = h_bf16.dev_ptr<const uint16_t>();
    const void*        wp      = dw.w.dev_ptr<const void>();
    if (fmt == kLmFp4) {
        launch_lm_s1<kLmFp4>(st, fast, nchunks, hp, wp, sbp, rs, stp, rows, V, H, vec);
    } else if (fmt == kLmFp8) {
        launch_lm_s1<kLmFp8>(st, fast, nchunks, hp, wp, sbp, rs, stp, rows, V, H, vec);
    } else {
        launch_lm_s1<kLmBf16>(st, fast, nchunks, hp, wp, sbp, rs, stp, rows, V, H, vec);
    }
    qw4_df_lm_head_s2_kernel<<<rows, 256, 0, st>>>(nchunks, vocab_offset, out_ids_i32.dev_ptr<int32_t>(),
                                                   out_vals_f32.dev_ptr<float>());
    return launch_status("qw4_df_lm_head_top16_exact");
}

Status qw4_df_merge_top16_exact(const CudaStream& s, BufferView ids0_i32, BufferView vals0_f32, BufferView ids1_i32,
                                BufferView vals1_f32, uint32_t rows, BufferView merged_ids_i32,
                                BufferView merged_vals_f32) {
    if (rows == 0u) return Status::Ok();
    if (rows > kDfMaxHeadRows) return bad_arg("merge_top16: rows > 16");
    const uint64_t b = uint64_t(rows) * kDfTopK * 4u;
    const BufferView* all[6] = {&ids0_i32, &vals0_f32, &ids1_i32, &vals1_f32, &merged_ids_i32, &merged_vals_f32};
    for (const BufferView* v : all) {
        if (!span_ok(*v, b) || !aligned(*v, 4u)) return bad_arg("merge_top16: buffer invalid");
    }
    if (overlaps(merged_ids_i32, b, ids0_i32, b) || overlaps(merged_ids_i32, b, ids1_i32, b) ||
        overlaps(merged_vals_f32, b, vals0_f32, b) || overlaps(merged_vals_f32, b, vals1_f32, b)) {
        return bad_arg("merge_top16: output aliases an input");
    }
    qw4_df_merge_top16_kernel<<<rows, 32, 0, raw(s)>>>(ids0_i32.dev_ptr<const int32_t>(), vals0_f32.dev_ptr<const float>(),
                                                       ids1_i32.dev_ptr<const int32_t>(), vals1_f32.dev_ptr<const float>(),
                                                       merged_ids_i32.dev_ptr<int32_t>(), merged_vals_f32.dev_ptr<float>());
    return launch_status("qw4_df_merge_top16_exact");
}

Status qw4_df_candidate_selector_exact(const CudaStream& s, BufferView final_h_bf16, BufferView sel_proj_bf16,
                                       BufferView pred_cb_bf16, BufferView succ_cb_bf16, BufferView cand_ids_i32,
                                       BufferView cand_vals_f32, uint32_t anchor_tok,
                                       const DFlashStepParamsDev* d_params, uint32_t k_draft, uint32_t vocab_size,
                                       uint32_t hidden_size, uint32_t sel_rank, uint32_t top_k, float output_mul,
                                       BufferView out_packed_i32) {
    if (k_draft > kDfMaxDraft) return bad_arg("selector: k_draft > 16");
    if (top_k == 0u || top_k > kDfTopK) return bad_arg("selector: top_k must be in 1..16");
    if (sel_rank == 0u || sel_rank > kDfMaxSelRank || (sel_rank % 4u) != 0u) {
        return unsupported("selector: sel_rank must be a multiple of 4 in 4..256");
    }
    if (vocab_size == 0u || hidden_size == 0u) return bad_arg("selector: empty vocab / hidden");
    if (!span_ok(out_packed_i32, uint64_t(kDfPackInts) * 4u) || !aligned(out_packed_i32, 4u)) {
        return bad_arg("selector: out_packed needs 33 int32");
    }
    const uint64_t H = hidden_size;
    if (k_draft > 0u) {
        if (!span_ok(final_h_bf16, uint64_t(k_draft) * H * 2u) || !aligned(final_h_bf16, 2u)) {
            return bad_arg("selector: final_h invalid");
        }
        if (!span_ok(cand_ids_i32, uint64_t(k_draft) * kDfTopK * 4u) ||
            !span_ok(cand_vals_f32, uint64_t(k_draft) * kDfTopK * 4u) || !aligned(cand_ids_i32, 4u) ||
            !aligned(cand_vals_f32, 4u)) {
            return bad_arg("selector: candidates invalid");
        }
    }
    if (!span_ok(sel_proj_bf16, uint64_t(sel_rank) * H * 2u) || !aligned(sel_proj_bf16, 2u)) {
        return bad_arg("selector: sel_proj invalid");
    }
    const uint64_t cb = uint64_t(vocab_size) * sel_rank * 2u;
    if (!span_ok(pred_cb_bf16, cb) || !span_ok(succ_cb_bf16, cb) || !aligned(pred_cb_bf16, 2u) ||
        !aligned(succ_cb_bf16, 2u)) {
        return bad_arg("selector: codebooks invalid");
    }
    const int vec = ((hidden_size % 8u) == 0u && aligned(final_h_bf16, 16u) && aligned(sel_proj_bf16, 16u)) ? 1 : 0;
    qw4_df_cand_select_kernel<<<1, kSelThreads, 0, raw(s)>>>(
        k_draft > 0u ? final_h_bf16.dev_ptr<const uint16_t>() : nullptr, sel_proj_bf16.dev_ptr<const uint16_t>(),
        pred_cb_bf16.dev_ptr<const uint16_t>(), succ_cb_bf16.dev_ptr<const uint16_t>(),
        k_draft > 0u ? cand_ids_i32.dev_ptr<const int32_t>() : nullptr,
        k_draft > 0u ? cand_vals_f32.dev_ptr<const float>() : nullptr, anchor_tok, d_params, k_draft, vocab_size,
        hidden_size, sel_rank, top_k, output_mul, vec, out_packed_i32.dev_ptr<int32_t>());
    return launch_status("qw4_df_candidate_selector_exact");
}

// Defined in qw4_dflash_mma.cu (internal linkage bridge across the two DFlash2 kernel TUs).
Status qw4_dfm_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

Status qw4_df_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr) {
        return bad_arg("kernel_attrs: null output");
    }
    const void* const fns[] = {
        reinterpret_cast<const void*>(qw4_df_capture_tap_kernel),
        reinterpret_cast<const void*>(qw4_df_nvfp4_amax_kernel),
        reinterpret_cast<const void*>(qw4_df_nvfp4_tensor_scale_kernel),
        reinterpret_cast<const void*>(qw4_df_nvfp4_quant_kernel),
        reinterpret_cast<const void*>(qw4_df_linear_bf16_kernel),
        reinterpret_cast<const void*>(qw4_df_swiglu_bf16_kernel),
        reinterpret_cast<const void*>(qw4_df_rmsnorm_kernel),
        reinterpret_cast<const void*>(qw4_df_dyn_conv_kernel),
        reinterpret_cast<const void*>(qw4_df_dyn_conv_rmsnorm_kernel),
        reinterpret_cast<const void*>(qw4_df_qk_rope_ring_kernel),
        reinterpret_cast<const void*>(qw4_df_attn_s1_kernel),
        reinterpret_cast<const void*>(qw4_df_attn_comb_kernel),
        reinterpret_cast<const void*>(qw4_df_lm_head_s1_kernel<kLmBf16>),
        reinterpret_cast<const void*>(qw4_df_lm_head_s1_kernel<kLmFp8>),
        reinterpret_cast<const void*>(qw4_df_lm_head_s1_kernel<kLmFp4>),
        reinterpret_cast<const void*>(qw4_df_lm_head_s1_fast_kernel<kLmBf16>),
        reinterpret_cast<const void*>(qw4_df_lm_head_s1_fast_kernel<kLmFp8>),
        reinterpret_cast<const void*>(qw4_df_lm_head_s1_fast_kernel<kLmFp4>),
        reinterpret_cast<const void*>(qw4_df_lm_head_s2_kernel),
        reinterpret_cast<const void*>(qw4_df_merge_top16_kernel),
        reinterpret_cast<const void*>(qw4_df_cand_select_kernel),
    };
    uint32_t mx_lb   = 0u;
    uint32_t mx_regs = 0u;
    uint32_t count   = 0u;
    for (const void* fn : fns) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string("qw4_df_kernel_attrs_for_test: ") + cudaGetErrorString(e));
        }
        const uint32_t lb   = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        const uint32_t regs = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
        mx_lb               = std::max(mx_lb, lb);
        mx_regs             = std::max(mx_regs, regs);
        ++count;
    }
    uint32_t mma_lb = 0u, mma_regs = 0u, mma_n = 0u;
    const Status st = qw4_dfm_kernel_attrs_for_test(&mma_lb, &mma_regs, &mma_n);
    if (!st.ok()) return st;
    *max_local_bytes = std::max(mx_lb, mma_lb);
    *max_regs        = std::max(mx_regs, mma_regs);
    *num_kernels     = count + mma_n;
    return Status::Ok();
}

} // namespace stator::qwen4::dflash
