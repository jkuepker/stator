// src/models/deepseek_v41/kernels/ds41_engram_exact.cu — DeepSeek-V4.1-Flash-1214 IEEE-strict
// Engram 264 B FP8+UE8M0 record dequantization (vectorized uint2 + hardware cvt.rn.f16x2.e4m3x2)
// and vectorized uint4/float4 gated 4-stream residual fusion (layers 1, 14).
// Authoritative contract: docs/plans/2026-12-16-deepseek-v41-math-contracts.md §5.3 & §5.4.

#include "dsv41_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace stator::deepseek_v41::kernels {

namespace {

inline constexpr unsigned kFullMask = 0xffffffffu;
inline constexpr float kEngramGateClamp = 1e-6f;

inline Status cuda_err(cudaError_t e, const char* what) {
    const ErrorCode code = (e == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float ds41_bf2f(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t ds41_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t(0x7FC0u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ void ds41_unpack8_bf16(uint4 q, float out[8]) {
    out[0] = __uint_as_float(q.x << 16);
    out[1] = __uint_as_float(q.x & 0xFFFF0000u);
    out[2] = __uint_as_float(q.y << 16);
    out[3] = __uint_as_float(q.y & 0xFFFF0000u);
    out[4] = __uint_as_float(q.z << 16);
    out[5] = __uint_as_float(q.z & 0xFFFF0000u);
    out[6] = __uint_as_float(q.w << 16);
    out[7] = __uint_as_float(q.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 ds41_pack8_bf16(const uint16_t b[8]) {
    uint4 q;
    q.x = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16);
    q.y = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16);
    q.z = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16);
    q.w = static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16);
    return q;
}

__device__ __forceinline__ bool ds41_is_16b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float ds41_e4m3fn_to_f32_sw(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xFu;
    const uint32_t m = v & 7u;
    float mag;
    if (e == 15u && m == 7u) {
        mag = __uint_as_float(0x7FC00000u);
    } else if (e == 0u) {
        mag = __fmul_rn(static_cast<float>(m), 0.001953125f);
    } else {
        mag = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return (s != 0u) ? -mag : mag;
}
#endif

// Hardware PTX E4M3FN x 4 -> FP32 x 4 (sm_89+ / sm_121a; bit-exact across all 256 byte values).
__device__ __forceinline__ void ds41_e4m3x4_to_f32x4(uint32_t w, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h01, h23;
    const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(w >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    out[0] = f01.x;
    out[1] = f01.y;
    out[2] = f23.x;
    out[3] = f23.y;
#else
    out[0] = ds41_e4m3fn_to_f32_sw(w & 0xFFu);
    out[1] = ds41_e4m3fn_to_f32_sw((w >> 8) & 0xFFu);
    out[2] = ds41_e4m3fn_to_f32_sw((w >> 16) & 0xFFu);
    out[3] = ds41_e4m3fn_to_f32_sw((w >> 24) & 0xFFu);
#endif
}

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ float ds41_block_sum256_f32(float v, float* red, uint32_t sg, uint32_t lane) {
    v = ds41_warp_sum_f32(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        s = __fadd_rn(s, red[i]);
    }
    __syncthreads();
    return s;
}

} // namespace

// ============================================================================
// 1. Engram 264 B FP8_E4M3FN + 8 UE8M0 Record Dequantization (§5.3)
//    raw_u8 [rows, 24, 264] (per-row cols 0..11 from rank 0 followed by cols 12..23 from rank 1
//    after TP=2 AllGather) -> out_bf16 [rows, 6144].
//    Grid = (24, rows), Block = (32) (1 warp/col: each lane loads uint2 = 8 FP8 -> hardware cvt -> uint4 store).
//    264 = 33 * 8 -> every record is guaranteed 8-byte aligned when raw_u8 is 8-byte aligned.
// ============================================================================
__launch_bounds__(32)
__global__ void ds41_engram_dequant_rows(const uint8_t* __restrict__ raw_u8,
                                         uint16_t* __restrict__ out_bf16) {
    const uint32_t c = blockIdx.x;   // 0..23
    const uint32_t r = blockIdx.y;
    const uint32_t lane = threadIdx.x; // 0..31 (8 elems/lane = 256 elems/col)

    const uint8_t* rec = raw_u8 + (uint64_t(r) * kEngramTotalCols + c) * kEngramRowBytes;
    uint16_t* dst = out_bf16 + uint64_t(r) * kEngramEmbedDim + uint64_t(c) * kEngramHeadDim + lane * 8u;

    const uint32_t s_byte = static_cast<uint32_t>(__ldg(rec + kEngramHeadDim + (lane >> 2)));
    const float scale = __uint_as_float(s_byte << 23); // 0.0f if s_byte == 0, else 2^(s_byte - 127)

    float f0[4];
    float f1[4];
    if ((reinterpret_cast<uintptr_t>(rec) & 7u) == 0u) {
        const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(rec + lane * 8u));
        ds41_e4m3x4_to_f32x4(q2.x, f0);
        ds41_e4m3x4_to_f32x4(q2.y, f1);
    } else {
        const uint8_t* p = rec + lane * 8u;
        const uint32_t w0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                            (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        const uint32_t w1 = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
                            (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
        ds41_e4m3x4_to_f32x4(w0, f0);
        ds41_e4m3x4_to_f32x4(w1, f1);
    }

    uint16_t ob[8];
    ob[0] = ds41_f2bf(__fmul_rn(f0[0], scale));
    ob[1] = ds41_f2bf(__fmul_rn(f0[1], scale));
    ob[2] = ds41_f2bf(__fmul_rn(f0[2], scale));
    ob[3] = ds41_f2bf(__fmul_rn(f0[3], scale));
    ob[4] = ds41_f2bf(__fmul_rn(f1[0], scale));
    ob[5] = ds41_f2bf(__fmul_rn(f1[1], scale));
    ob[6] = ds41_f2bf(__fmul_rn(f1[2], scale));
    ob[7] = ds41_f2bf(__fmul_rn(f1[3], scale));

    if (ds41_is_16b_aligned(dst)) {
        *reinterpret_cast<uint4*>(dst) = ds41_pack8_bf16(ob);
    } else {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            dst[e] = ob[e];
        }
    }
}

// ============================================================================
// 2. Engram Gated 4-Stream Residual Fusion in-place (§5.4, vectorized uint4/float4)
//    Grid = (4, rows), Block = (256). Each block owns one (stream h, row r).
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_engram_gated_fuse(uint16_t* __restrict__ streams_bf16,
                                       const uint16_t* __restrict__ kv_bf16,
                                       const float* __restrict__ qk_f32,
                                       const uint8_t* __restrict__ keep_mask_u8,
                                       uint32_t d_model) {
    __shared__ float red_dp[8];
    __shared__ float red_sx[8];
    __shared__ float red_sk[8];

    const uint32_t h = blockIdx.x; // 0..3
    const uint32_t r = blockIdx.y;
    if (keep_mask_u8 != nullptr && keep_mask_u8[r] == 0u) {
        return; // non-text/masked token: gate == 0, leave stream bit-identical
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint16_t* x_h = streams_bf16 + uint64_t(r) * (kHcStreams * d_model) + uint64_t(h) * d_model;
    const uint16_t* key_h = kv_bf16 + uint64_t(r) * (5u * d_model) + uint64_t(h) * d_model;
    const uint16_t* val_r = kv_bf16 + uint64_t(r) * (5u * d_model) + uint64_t(4u) * d_model;
    const float* qk_h = qk_f32 + uint64_t(h) * d_model;

    const bool vec_ok = (d_model <= 8192u) && ((d_model & 7u) == 0u) &&
                        ds41_is_16b_aligned(x_h) && ds41_is_16b_aligned(key_h) &&
                        ds41_is_16b_aligned(val_r) && ds41_is_16b_aligned(qk_h);
    if (vec_ok) {
        const uint32_t n_vec = d_model >> 3; // <= 1024 -> <= 4 uint4 chunks/thread
        const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_h);
        const uint4* kv_ptr = reinterpret_cast<const uint4*>(key_h);
        const uint4* vv_ptr = reinterpret_cast<const uint4*>(val_r);
        const float4* qk4 = reinterpret_cast<const float4*>(qk_h);

        float xv[4][8];
        float dp = 0.0f;
        float ssx = 0.0f;
        float ssk = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t v = tid + i * 256u;
            if (v < n_vec) {
                float kf[8];
                ds41_unpack8_bf16(xv_ptr[v], xv[i]);
                ds41_unpack8_bf16(__ldg(kv_ptr + v), kf);
                const float4 qa = __ldg(qk4 + (v << 1));
                const float4 qb = __ldg(qk4 + (v << 1) + 1u);
                const float qf[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float x = xv[i][e];
                    const float k = kf[e];
                    dp = fmaf(__fmul_rn(x, qf[e]), k, dp);
                    ssx = fmaf(x, x, ssx);
                    ssk = fmaf(k, k, ssk);
                }
            }
        }

        const float tot_dp = ds41_block_sum256_f32(dp, red_dp, sg, lane);
        const float tot_sx = ds41_block_sum256_f32(ssx, red_sx, sg, lane);
        const float tot_sk = ds41_block_sum256_f32(ssk, red_sk, sg, lane);

        const float df = static_cast<float>(d_model);
        const float rx = rsqrtf(__fadd_rn(__fdiv_rn(tot_sx, df), kRmsNormEps));
        const float rk = rsqrtf(__fadd_rn(__fdiv_rn(tot_sk, df), kRmsNormEps));
        const float dot = __fdiv_rn(__fmul_rn(__fmul_rn(tot_dp, rx), rk), sqrtf(df));
        const float g = sqrtf(fmaxf(fabsf(dot), kEngramGateClamp));
        const float signed_g = (dot < 0.0f) ? -g : g;
        const float gate = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-signed_g)));

        uint4* x_out = reinterpret_cast<uint4*>(x_h);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t v = tid + i * 256u;
            if (v < n_vec) {
                float vf[8];
                ds41_unpack8_bf16(__ldg(vv_ptr + v), vf);
                uint16_t ob[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    ob[e] = ds41_f2bf(__fadd_rn(xv[i][e], __fmul_rn(gate, vf[e])));
                }
                x_out[v] = ds41_pack8_bf16(ob);
            }
        }
        return;
    }

    if (d_model <= 8192u) {
        float xv[4][8];
        float dp = 0.0f;
        float ssx = 0.0f;
        float ssk = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t d0 = (tid + i * 256u) << 3;
            if (d0 < d_model) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t d = d0 + e;
                    if (d < d_model) {
                        const float x = ds41_bf2f(x_h[d]);
                        const float k = ds41_bf2f(__ldg(key_h + d));
                        const float qk = __ldg(qk_h + d);
                        xv[i][e] = x;
                        dp = fmaf(__fmul_rn(x, qk), k, dp);
                        ssx = fmaf(x, x, ssx);
                        ssk = fmaf(k, k, ssk);
                    }
                }
            }
        }

        const float tot_dp = ds41_block_sum256_f32(dp, red_dp, sg, lane);
        const float tot_sx = ds41_block_sum256_f32(ssx, red_sx, sg, lane);
        const float tot_sk = ds41_block_sum256_f32(ssk, red_sk, sg, lane);

        const float df = static_cast<float>(d_model);
        const float rx = rsqrtf(__fadd_rn(__fdiv_rn(tot_sx, df), kRmsNormEps));
        const float rk = rsqrtf(__fadd_rn(__fdiv_rn(tot_sk, df), kRmsNormEps));
        const float dot = __fdiv_rn(__fmul_rn(__fmul_rn(tot_dp, rx), rk), sqrtf(df));
        const float g = sqrtf(fmaxf(fabsf(dot), kEngramGateClamp));
        const float signed_g = (dot < 0.0f) ? -g : g;
        const float gate = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-signed_g)));

#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t d0 = (tid + i * 256u) << 3;
            if (d0 < d_model) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t d = d0 + e;
                    if (d < d_model) {
                        const float v = ds41_bf2f(__ldg(val_r + d));
                        x_h[d] = ds41_f2bf(__fadd_rn(xv[i][e], __fmul_rn(gate, v)));
                    }
                }
            }
        }
        return;
    }

    // General fallback for d_model > 8192
    float dp = 0.0f;
    float ssx = 0.0f;
    float ssk = 0.0f;
    for (uint32_t v = tid; (v << 3) < d_model; v += 256u) {
        const uint32_t d0 = v << 3;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t d = d0 + e;
            if (d < d_model) {
                const float x = ds41_bf2f(x_h[d]);
                const float k = ds41_bf2f(__ldg(key_h + d));
                const float qk = __ldg(qk_h + d);
                dp = fmaf(__fmul_rn(x, qk), k, dp);
                ssx = fmaf(x, x, ssx);
                ssk = fmaf(k, k, ssk);
            }
        }
    }
    const float tot_dp = ds41_block_sum256_f32(dp, red_dp, sg, lane);
    const float tot_sx = ds41_block_sum256_f32(ssx, red_sx, sg, lane);
    const float tot_sk = ds41_block_sum256_f32(ssk, red_sk, sg, lane);

    const float df = static_cast<float>(d_model);
    const float rx = rsqrtf(__fadd_rn(__fdiv_rn(tot_sx, df), kRmsNormEps));
    const float rk = rsqrtf(__fadd_rn(__fdiv_rn(tot_sk, df), kRmsNormEps));
    const float dot = __fdiv_rn(__fmul_rn(__fmul_rn(tot_dp, rx), rk), sqrtf(df));
    const float g = sqrtf(fmaxf(fabsf(dot), kEngramGateClamp));
    const float signed_g = (dot < 0.0f) ? -g : g;
    const float gate = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-signed_g)));

    for (uint32_t v = tid; (v << 3) < d_model; v += 256u) {
        const uint32_t d0 = v << 3;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t d = d0 + e;
            if (d < d_model) {
                const float x = ds41_bf2f(x_h[d]);
                const float v_val = ds41_bf2f(__ldg(val_r + d));
                x_h[d] = ds41_f2bf(__fadd_rn(x, __fmul_rn(gate, v_val)));
            }
        }
    }
}

// ============================================================================
// Public Launchers
// ============================================================================

Status engram_dequant_rows(CudaStream& stream,
                           const BufferView& raw_u8,
                           const BufferView& out_bf16,
                           uint32_t rows) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (!raw_u8.valid() || !out_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "engram_dequant_rows: invalid argument");
    }
    if (raw_u8.size < uint64_t(rows) * kEngramTotalCols * kEngramRowBytes ||
        out_bf16.size < uint64_t(rows) * kEngramEmbedDim * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "engram_dequant_rows: buffer too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_engram_dequant_rows<<<dim3(kEngramTotalCols, rows), dim3(32u), 0, s>>>(
        raw_u8.dev_ptr<uint8_t>(), out_bf16.dev_ptr<uint16_t>());
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "engram_dequant_rows");
}

Status engram_gated_fuse(CudaStream& stream,
                         const BufferView& streams_bf16,
                         const BufferView& kv_bf16,
                         const BufferView& qk_f32,
                         const BufferView& keep_mask_u8,
                         uint32_t rows) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (!streams_bf16.valid() || !kv_bf16.valid() || !qk_f32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "engram_gated_fuse: invalid argument");
    }
    const uint64_t qk_denom = uint64_t(kHcStreams) * sizeof(float);
    if ((qk_f32.size % qk_denom) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "engram_gated_fuse: qk_f32 size not divisible by 4*4");
    }
    const uint32_t d_model = static_cast<uint32_t>(qk_f32.size / qk_denom);
    if (d_model == 0u ||
        streams_bf16.size < uint64_t(rows) * kHcStreams * d_model * sizeof(uint16_t) ||
        kv_bf16.size < uint64_t(rows) * 5u * d_model * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "engram_gated_fuse: buffer too small");
    }
    if (keep_mask_u8.valid() && keep_mask_u8.size < uint64_t(rows)) {
        return Status::Err(ErrorCode::InvalidArgument, "engram_gated_fuse: keep_mask_u8 too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_engram_gated_fuse<<<dim3(kHcStreams, rows), dim3(256u), 0, s>>>(
        streams_bf16.dev_ptr<uint16_t>(),
        kv_bf16.dev_ptr<uint16_t>(),
        qk_f32.dev_ptr<float>(),
        keep_mask_u8.valid() ? keep_mask_u8.dev_ptr<uint8_t>() : nullptr,
        d_model);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "engram_gated_fuse");
}

} // namespace stator::deepseek_v41::kernels
