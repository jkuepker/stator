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
// Rollback flags (re-read on every call):
//   STATOR_NO_V06_FP8_DENSE_TC = 1 | true | TRUE | True | yes | YES | Yes | on | ON | On disables the MMA fast path.
//   STATOR_NO_V07_FP8_OUTERVEC = (same spellings) disables the zero-raw_f32 cuBLASLt OUTER_VEC_32F BF16-direct GEMM
//   (v0.7) and restores the v0.6 raw_f32 -> qw4_fp8row_epilogue path.

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::qwen4::fp8row {

inline constexpr uint32_t    kMmaMinRows          = 16;                           // MMA fast path minimum rows
inline constexpr uint32_t    kFp8AutotuneMinRows  = 128;                          // v0.11 autotune min rows (< 128 stays on cand 0)
inline constexpr float       kFp8AutotuneMargin   = 0.995f;                       // 0.5% tie-break margin favoring lower cand idx
inline constexpr const char* kTcDisableEnv        = "STATOR_NO_V06_FP8_DENSE_TC"; // rollback flag
inline constexpr const char* kOuterVecDisableEnv  = "STATOR_NO_V07_FP8_OUTERVEC"; // v0.7 rollback flag
inline constexpr const char* kFp8AutotuneDisableEnv = "STATOR_NO_V11_FP8_AUTOTUNE"; // v0.11 rollback flag
inline constexpr const char* kHcFuseDisableEnv      = "STATOR_NO_V16_HC_FUSE";      // v0.16 hc_read dual fusion rollback

// True iff `v` is one of the accepted "disable" spellings.
bool env_value_disables(const char* v) noexcept;

// Fast MMA path enabled? Re-reads STATOR_NO_V06_FP8_DENSE_TC on every call (never cached).
bool tc_fp8_enabled() noexcept;

// cuBLASLt OUTER_VEC_32F BF16-direct GEMM enabled? Re-reads STATOR_NO_V07_FP8_OUTERVEC on every call (never cached).
bool outervec_fp8_enabled() noexcept;

// cuBLASLt multi-candidate timing autotuner enabled? Re-reads STATOR_NO_V11_FP8_AUTOTUNE on every call (never cached).
bool fp8_autotune_enabled() noexcept;

// v0.16 hc_read dual fusion (norm+quant+inject and hw.up+hc_mix) enabled? Re-reads STATOR_NO_V16_HC_FUSE live.
bool hc_fuse_enabled() noexcept;

// True iff live timing autotuning is enabled for `rows` (only >= kFp8AutotuneMinRows so small prompts stay deterministic).
inline bool fp8_autotune_for_rows(uint32_t rows) noexcept {
    return rows >= kFp8AutotuneMinRows && fp8_autotune_enabled();
}

// Deterministic heuristic-index selector: a higher-index candidate replaces the current best iff its time is strictly
// better than best_ms * kFp8AutotuneMargin (keeping noise ties on the lowest valid heuristic index).
inline int fp8_autotune_select_best(const float* cand_ms, const bool* cand_valid, int n_cands) noexcept {
    int   best_idx = -1;
    float best_ms  = 0.0f;
    for (int i = 0; i < n_cands; ++i) {
        if (cand_valid != nullptr && !cand_valid[i]) {
            continue;
        }
        const float ms = cand_ms[i];
        if (best_idx < 0 || ms < best_ms * kFp8AutotuneMargin) {
            best_ms  = ms;
            best_idx = i;
        }
    }
    return best_idx;
}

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
    BufferView raw_f32;            // F32 [rows, n]  scratch for MMA (optional on the BF16 OUTER_VEC path)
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
    // true => `x_fp8` / `x_scale` already hold quantize_bf16_to_fp8_row(x) (dense [rows, k] / [rows]); fp8row_gemm_mma
    // skips re-quantizing and does not read `x` (which stays the BF16 source for the exact fallback).
    bool       prequantized_x = false;
    // v0.16 fused hw.up + hc_mix epilogue (when !out_f32 && !hc_fuse): reads raw_bf16 from scratch `raw_f32` and
    // mixes with `hc_mix_normed` straight into `hc_mix_out`, leaving `y` untouched.
    bool       hc_mix_fuse    = false;
    BufferView hc_mix_normed;
    BufferView hc_mix_out;
    uint32_t   hc_mix_d_model = 0;
    uint32_t   hc_mix_count   = 0;
};

// v0.16 fused HC norm + FP8 quantization + inject GEMV (HC=4, D=2048, W=8192, rows >= 32):
struct HcNormQuantInjArgs {
    BufferView x;         // BF16 [rows, W] (input stream)
    BufferView w_norm;    // BF16 [W]       (1 + w applied in-kernel)
    BufferView w_inj;     // BF16 [HC, W]   (when has_inj)
    BufferView normed;    // BF16 [rows, W] (out)
    BufferView x_fp8;     // U8   [rows, W] (out)
    BufferView x_scale;   // F32  [rows]    (out)
    BufferView inj_raw;   // BF16 [rows, HC] (out when has_inj)
    uint32_t   rows     = 0;
    uint32_t   d_model  = 0;
    uint32_t   hc_count = 0;
    float      eps      = 1e-6f;
    bool       has_inj  = true;
};

bool hc_norm_quant_inj(CudaStream& s, const HcNormQuantInjArgs& a, Status* err = nullptr);

// IEEE-strict rows-exact FP8_Row GEMV (chunked into <= 8-row launches for any rows >= 1; k % 16 == 0, x_stride % 8 == 0,
// 16B aligned x / w, 4B aligned row_scale). CUDA-Graph capturable.
Status fp8row_gemv_exact(CudaStream& s, const Fp8RowGemvArgs& a);

// Explicit alias for callers emphasising arbitrary rows >= 1 chunking.
Status fp8row_gemv_exact_chunked(CudaStream& s, const Fp8RowGemvArgs& a);

// Fast-math cuBLASLt FP8 TN GEMM. BF16 output: OUTER_VEC_32F (A = row_scale, B = x_scale) straight into `y` (zero
// raw_f32; + optional vectorised non-ftz HcWrite from BF16 y). F32 output / OUTER_VEC unsupported or disabled: raw F32
// -> scaled epilogue (needs `raw_f32`).
// Returns false with `err` OK when disabled by env, rows < 16, unsupported shape/alignment, missing scratch, or no
// cuBLASLt FP8 algorithm (leaving caller-visible `y` / `hc_x` untouched).
bool fp8row_gemm_mma(CudaStream& s, const Fp8RowGemvArgs& a, Status* err = nullptr);

// Per-row dynamic BF16 -> FP8 E4M3 activation quantizer used by fp8row_gemm_mma: x_scale[r] = max(amax_r / 448, 1e-30),
// x_fp8[r, :] = e4m3_satfinite(x[r, :] * (1 / x_scale[r])). x_fp8 is dense [rows, k], x_scale F32 [rows]; x_stride 0 => k.
// Any k >= 1 is accepted (x 2B-aligned, x_scale 4B-aligned); k <= 8192 reads x from DRAM once (SMEM row cache).
// Enqueues one kernel on `s`; CUDA-Graph capturable.
Status quantize_bf16_to_fp8_row(CudaStream& s, const BufferView& x, const BufferView& x_fp8, const BufferView& x_scale,
                                uint32_t rows, uint32_t k, uint32_t x_stride = 0);

// Pre-allocates the per-stream cuBLASLt workspace + caches the FP8 heuristic algorithm BEFORE CUDA Graph capture.
// Enqueues nothing on `s` and touches no caller tensors; prewarms BOTH the BF16 OUTER_VEC and the F32 raw plans and
// returns true when at least one cuBLASLt plan is usable.
bool prewarm_fp8row_gemm(CudaStream& s, uint32_t rows, uint32_t n, uint32_t k, Status* err = nullptr);

// Frees cached cuBLASLt handles / workspaces (call at engine shutdown before the CUDA context dies).
void release_resources() noexcept;

} // namespace stator::qwen4::fp8row
