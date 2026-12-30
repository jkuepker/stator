#pragma once

// src/models/nemochonk/kernels/nc_gemm_lt.hpp — Cached-plan cuBLASLt BF16 GEMM wrapper for NemoChonk prefill.
// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T (+ beta * C) with FP32 compute, BF16 or F32 output.
// Pure C++20 header (zero CUDA / cuBLASLt headers).

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::nemochonk {

struct NcGemmLtArgs {
    BufferView a_bf16;       // [M, K] row-major BF16
    BufferView b_bf16;       // [N, K] row-major BF16
    BufferView c_out;        // [M, ldc] row-major BF16 (or F32 when out_f32 == true)
    BufferView workspace;    // optional device workspace (e.g. 32 MiB)
    uint32_t   m        = 0;
    uint32_t   n        = 0;
    uint32_t   k        = 0;
    uint32_t   ldc      = 0;  // 0 => n
    bool       out_f32  = false;
    bool       beta_one = false;  // accumulate into C (beta = 1.0f) instead of overwriting (beta = 0.0f)
};

Status nc_bf16_gemm_lt(CudaDevice& dev, CudaStream& stream, const NcGemmLtArgs& a);

// Wave 10: Cached-heuristic cuBLASLt FP8 (OCP E4M3FN x E4M3FN) GEMM with per-row FP32 scales
// (`CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F` on CUDA >= 12.9 / sm_121a):
//   C[M, N] = (diag(a_scale) * a_fp8) @ (diag(b_scale) * b_fp8)^T (+ beta * C).
// Returns ErrorCode::Unsupported when alignment (< 16 B), shape (N % 16 != 0 or K % 16 != 0), or cuBLASLt
// OUTER_VEC_32F heuristic rejects the shape, so callers can fall back cleanly to BF16 GEMM.
struct NcFp8GemmLtArgs {
    BufferView a_fp8;        // [M, K] row-major OCP E4M3FN U8 (16 B aligned)
    BufferView a_scale_f32;  // [M] F32 per-row activation scales (4 B aligned)
    BufferView b_fp8;        // [N, K] row-major OCP E4M3FN U8 (16 B aligned)
    BufferView b_scale_f32;  // [N] F32 per-row weight scales (4 B aligned)
    BufferView c_out;        // [M, ldc] row-major BF16 (or F32 when out_f32 == true; 16 B aligned)
    BufferView workspace;    // optional device workspace (e.g. 32 MiB)
    uint32_t   m        = 0;
    uint32_t   n        = 0;
    uint32_t   k        = 0;
    uint32_t   ldc      = 0; // 0 => n
    bool       out_f32  = false;
    bool       beta_one = false;
};

Status nc_fp8_gemm_lt(CudaDevice& dev, CudaStream& stream, const NcFp8GemmLtArgs& a);

// Wave 10 opt-in cuBLASLt FP8 trunk prefill knob (`STATOR_NC_W10_CUBLAS_FP8_TRUNK=1` enables;
// `STATOR_NO_NC_W10_CUBLAS_FP8_TRUNK=1` forces off; test override: -1 = env, 0 = off, 1 = on).
bool nc_cublas_fp8_trunk_enabled() noexcept;
void nc_set_cublas_fp8_trunk_override_for_test(int mode) noexcept;

} // namespace stator::nemochonk
