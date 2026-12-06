#pragma once

// src/models/qwen4/kernels/qw4_fp8row_dispatch.hpp — Qwen4 dense FP8_Row (`U8 E4M3 [n, k]` + `F32 row_scale [n]`)
// GEMV & tensor-core GEMM entrypoints (`namespace stator::qwen4::fp8row`).
// Pure C++20 header (no <cuda_runtime.h>): safe to include from host-only translation units such as qwen4_graph.cpp.
//
// Kernels:
//   * qw4_fp8row_exact.cu (IEEE-strict: --ftz=false --prec-div=true --prec-sqrt=true):
//     qw4_fp8row_gemv{_smalln}{,_r1} — rows-exact R = 1..8 (and chunked for any rows >= 1), 0-bit diff between
//     R = 1 and R = 2..8, SM121 `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` decode (SMEM LUT fallback on < sm_120).
//   * qw4_fp8row_mma.cu (fast-math TU):
//     qw4_bf16_to_fp8_row -> cuBLASLt FP8 TN GEMM (`CUBLAS_COMPUTE_32F` -> F32) -> qw4_fp8row_epilogue
//     (per-row x_scale * per-output row_scale + optional non-ftz `qw4_hc_write_elem` HcWrite).
//
// Rollback flag: STATOR_NO_V06_FP8_DENSE_TC = 1 | true | TRUE | True | yes | YES | Yes | on | ON | On disables the
// MMA fast path (re-read on every call).

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::qwen4::fp8row {

inline constexpr uint32_t    kMmaMinRows   = 16;                           // MMA fast path minimum rows
inline constexpr const char* kTcDisableEnv = "STATOR_NO_V06_FP8_DENSE_TC"; // rollback flag

// True iff `v` is one of the accepted "disable" spellings.
bool env_value_disables(const char* v) noexcept;

// Fast MMA path enabled? Re-reads STATOR_NO_V06_FP8_DENSE_TC on every call (never cached).
bool tc_fp8_enabled() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Dense FP8_Row projection arguments:
//   y[r, n] = rA(row_scale[n] * sum_k e4m3(w[n, k]) * float(x[r, k]))  (or raw FP32 when out_f32)
//   Optional fused HcWrite (when !out_f32): X_s <- rA(X_s + rA(y * hc_inj_s)).
// Scratch views (`x_fp8`, `x_scale`, `raw_f32`) are used only by `fp8row_gemm_mma`.
// ---------------------------------------------------------------------------------------------------------------
struct Fp8RowGemvArgs {
    BufferView x;                  // BF16 [rows, x_stride]
    BufferView w;                  // U8 E4M3 [n, k]
    BufferView row_scale;          // F32 [n]
    BufferView y;                  // BF16 | F32 [rows, y_stride]
    BufferView hc_x;               // BF16 [rows, hc_row_stride] (hc_fuse only)
    BufferView hc_inj;             // BF16 [rows, inj_stride]    (hc_fuse only)
    BufferView x_fp8;              // U8 [rows, k]   scratch for MMA
    BufferView x_scale;            // F32 [rows]     scratch for MMA
    BufferView raw_f32;            // F32 [rows, n]  scratch for MMA
    uint32_t   rows          = 1;
    uint32_t   n             = 0;
    uint32_t   k             = 0;
    uint32_t   x_stride      = 0;  // 0 => k
    uint32_t   y_stride      = 0;  // 0 => n
    bool       out_f32       = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0;  // 0 => hc_count * n
    uint32_t   inj_stride    = 0;  // 0 => hc_count
};

// IEEE-strict rows-exact FP8_Row GEMV (chunked into <= 8-row launches for any rows >= 1; k % 16 == 0, x_stride % 8 == 0,
// 16B aligned x / w, 4B aligned row_scale). CUDA-Graph capturable.
Status fp8row_gemv_exact(CudaStream& s, const Fp8RowGemvArgs& a);

// Explicit alias for callers emphasising arbitrary rows >= 1 chunking.
Status fp8row_gemv_exact_chunked(CudaStream& s, const Fp8RowGemvArgs& a);

// Fast-math cuBLASLt FP8 TN GEMM -> F32 -> scaled epilogue (+ optional fused HcWrite).
// Returns false with `err` OK when disabled by env, rows < 16, unsupported shape/alignment, missing scratch, or no
// cuBLASLt FP8 algorithm (leaving caller-visible `y` / `hc_x` untouched).
bool fp8row_gemm_mma(CudaStream& s, const Fp8RowGemvArgs& a, Status* err = nullptr);

// Pre-allocates the per-stream cuBLASLt workspace + caches the FP8 heuristic algorithm BEFORE CUDA Graph capture.
// Enqueues nothing on `s` and touches no caller tensors; returns true when a cuBLASLt plan was cached.
bool prewarm_fp8row_gemm(CudaStream& s, uint32_t rows, uint32_t n, uint32_t k, Status* err = nullptr);

// Frees cached cuBLASLt handles / workspaces (call at engine shutdown before the CUDA context dies).
void release_resources() noexcept;

} // namespace stator::qwen4::fp8row
