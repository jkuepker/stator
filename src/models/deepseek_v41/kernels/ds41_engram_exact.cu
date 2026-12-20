// src/models/deepseek_v41/kernels/ds41_engram_exact.cu — DeepSeek-V4.1-Flash-1214 IEEE-strict
// Engram 264 B FP8+UE8M0 record dequantization and gated 4-stream residual fusion (layers 1, 14).
// Authoritative contract: docs/plans/2026-12-16-deepseek-v41-math-contracts.md §5.3 & §5.4.

#include "dsv41_kernels.hpp"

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

__device__ __forceinline__ float ds41_e4m3fn_to_f32(uint32_t v) {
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
//    after TP=2 AllGather) -> out_bf16 [rows, 6144]. Grid = (24, rows), Block = (256).
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_engram_dequant_rows(const uint8_t* __restrict__ raw_u8,
                                         uint16_t* __restrict__ out_bf16) {
    const uint32_t c = blockIdx.x;  // 0..23
    const uint32_t r = blockIdx.y;
    const uint32_t i = threadIdx.x; // 0..255

    const uint8_t* rec = raw_u8 + (uint64_t(r) * kEngramTotalCols + c) * kEngramRowBytes;
    const float q = ds41_e4m3fn_to_f32(__ldg(rec + i));
    const uint32_t s_byte = static_cast<uint32_t>(__ldg(rec + kEngramHeadDim + (i >> 5)));
    const float scale = __uint_as_float(s_byte << 23); // 0.0f if s_byte == 0, else 2^(s_byte - 127)
    out_bf16[uint64_t(r) * kEngramEmbedDim + uint64_t(c) * kEngramHeadDim + i] = ds41_f2bf(__fmul_rn(q, scale));
}

// ============================================================================
// 2. Engram Gated 4-Stream Residual Fusion in-place (§5.4)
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

    if (d_model <= 8192u) {
        float xv[32];
        float dp = 0.0f;
        float ssx = 0.0f;
        float ssk = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t d = tid + i * 256u;
            if (d < d_model) {
                const float x = ds41_bf2f(x_h[d]);
                const float k = ds41_bf2f(__ldg(key_h + d));
                const float qk = __ldg(qk_h + d);
                xv[i] = x;
                dp = fmaf(__fmul_rn(x, qk), k, dp);
                ssx = fmaf(x, x, ssx);
                ssk = fmaf(k, k, ssk);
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
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t d = tid + i * 256u;
            if (d < d_model) {
                const float v = ds41_bf2f(__ldg(val_r + d));
                x_h[d] = ds41_f2bf(__fadd_rn(xv[i], __fmul_rn(gate, v)));
            }
        }
        return;
    }

    // General fallback for d_model > 8192
    float dp = 0.0f;
    float ssx = 0.0f;
    float ssk = 0.0f;
    for (uint32_t d = tid; d < d_model; d += 256u) {
        const float x = ds41_bf2f(x_h[d]);
        const float k = ds41_bf2f(__ldg(key_h + d));
        const float qk = __ldg(qk_h + d);
        dp = fmaf(__fmul_rn(x, qk), k, dp);
        ssx = fmaf(x, x, ssx);
        ssk = fmaf(k, k, ssk);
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

    for (uint32_t d = tid; d < d_model; d += 256u) {
        const float x = ds41_bf2f(x_h[d]);
        const float v = ds41_bf2f(__ldg(val_r + d));
        x_h[d] = ds41_f2bf(__fadd_rn(x, __fmul_rn(gate, v)));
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
    ds41_engram_dequant_rows<<<dim3(kEngramTotalCols, rows), dim3(kEngramHeadDim), 0, s>>>(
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
