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

} // namespace stator::nemochonk
