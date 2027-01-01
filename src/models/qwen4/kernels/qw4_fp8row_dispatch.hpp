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
//   STATOR_NO_V17_FP8_COLD_TUNE restores the v0.11 L2-hot autotune (req_count 1 when not autotuning, untimed `tuned`
//   lock while capturing, summed back-to-back reps). STATOR_NO_V17_HC_DROP_NORMED keeps writing the BF16 HC normed.
//   STATOR_NO_V20_HC_EPI_V2 (set, non-empty and not starting with '0' disables; re-read live) restores the v0.19
//   prefill kernels: qw4_bf16_to_fp8_row_reg, qw4_hc_norm_quant_inj, qw4_fp8row_epilogue_bf16_vec8_v2 (+ y store).
//   STATOR_NO_V21_GDN_REC_NORM (same spelling; re-read live) disables fused qw4_gdn_recurrent_norm_v21.
//   STATOR_NO_V21_GDN_NORM_QUANT (same spelling; re-read live) disables fused prefill qw4_gdn_rmsnorm_gated_fp8_v21.
//   STATOR_NO_V22_FP8_FUSED_MMA (same spelling; re-read live) disables the fused FP8 GEMM + epilogue kernel
//   qw4_fp8row_mma_fused_v22 (fp8row_gemm_mma then always runs cuBLASLt + the v0.20 epilogues).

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
inline constexpr const char* kFp8ColdTuneDisableEnv = "STATOR_NO_V17_FP8_COLD_TUNE"; // v0.17 cold-L2 autotune rollback
inline constexpr const char* kHcDropNormedDisableEnv = "STATOR_NO_V17_HC_DROP_NORMED"; // v0.17 drop sc.normed rollback
inline constexpr const char* kFp8TuneLogEnv         = "STATOR_FP8_TUNE_LOG";         // 1 => one stderr line per tuned plan
inline constexpr const char* kHcEpiV2DisableEnv      = "STATOR_NO_V20_HC_EPI_V2";      // v0.20 prefill HC / epilogue V2 rollback
inline constexpr const char* kGdnRecNormDisableEnv   = "STATOR_NO_V21_GDN_REC_NORM";   // v0.21 GDN rec+norm fusion rollback
inline constexpr const char* kGdnNormQuantDisableEnv = "STATOR_NO_V21_GDN_NORM_QUANT"; // v0.21 GDN prefill norm+FP8 quant rollback
inline constexpr const char* kFp8FusedMmaV22DisableEnv = "STATOR_NO_V22_FP8_FUSED_MMA"; // v0.22 fused FP8 MMA rollback
inline constexpr const char* kFp8FusedMmaV22ForceEnv   = "STATOR_V22_FP8_FUSED_FORCE";  // v0.22 test-only force (unset in prod)
inline constexpr uint32_t    kFp8FusedMmaV22AutoMinRows = 512;  // v0.22 autotune min rows (< 512 stays on cuBLASLt, 0-bit legacy)
inline constexpr uint64_t    kFp8ColdScrubBytes     = 32ull << 20; // v0.17 L2 scrub between timed reps (> GB10 L2)
inline constexpr uint64_t    kFp8PrewarmTuneMaxBytes = 512ull << 20; // v0.17 temp-buffer cap for real-buffer prewarm tune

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

// v0.17 cold-L2 autotune (16 heuristic candidates, 32 MiB L2 scrub between timed reps, no untimed `tuned` lock during
// CUDA Graph capture, real-buffer prewarm tune). Re-reads STATOR_NO_V17_FP8_COLD_TUNE live.
bool fp8_cold_tune_enabled() noexcept;

// v0.17 HC_DROP_NORMED (hc_norm_quant_inj writes per-(row, stream) rs instead of the BF16 normed tensor; the hc_mix
// epilogue recomputes normed bitwise). Re-reads STATOR_NO_V17_HC_DROP_NORMED live.
bool hc_drop_normed_enabled() noexcept;

// v0.17 STATOR_FP8_TUNE_LOG (re-read live): unset / "0" / "false" / any non-truthy spelling => off; "1" / "true" /
// "yes" / "on" (same spellings as env_value_disables) => one stderr line per autotuned plan.
bool fp8_tune_log_enabled() noexcept;

// v0.17 LOCAL: 0 probe over the HC_DROP_NORMED kernels (qw4_fp8row_epilogue_hc_mix_vec8<true>,
// qw4_hc_norm_quant_inj<{true,false}, true>, qw4_hc_normed_from_rs). Test-only.
Status fp8row_v17_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);

// v0.20 HC_EPI_V2 enabled? STATOR_NO_V20_HC_EPI_V2 set && v[0] != '\0' && v[0] != '0' disables. Re-read live on every
// call (never cached); each dispatcher entry reads it ONCE so every kernel of one call takes the same branch.
// Bitwise neutral: x_fp8 / x_scale / normed / rs / inj_raw / y / hc_x are identical either way (y only when stored).
bool hc_epi_v2_enabled() noexcept;

// v0.20 cudaFuncGetAttributes probe over every v0.20 kernel, in this order: [0] qw4_fp8row_epilogue_bf16_v20
// (launch bounds (128, 6) => <= 80 regs), [1..4] qw4_hc_norm_quant_inj_v20 <inj,drop> <inj> <drop> <> ((256, 3) =>
// <= 80), [5..7] qw4_bf16_to_fp8_row_v20<1, 2, 4> ((256, 5) => <= 48), [8..9] qw4_fp8row_epilogue_hc_mix_v20
// <from_rs> <normed> ((128, 6) => <= 80) = 10 kernels. Writes up to `cap` per-kernel localSizeBytes / numRegs
// (either array may be null) and the kernel count into *n. Test-only.
Status fp8row_v20_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n);

// v0.20 host launch counters (successful enqueues; test-only path-selection probe): BF16 epilogue v20, norm-quant-inj
// v20, activation quantizer v20, hw.up + hc_mix epilogue v20. Any pointer may be null.
void fp8row_v20_launch_counts_for_test(uint64_t* epi, uint64_t* hnq, uint64_t* quant, uint64_t* mix);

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
    // v0.17 HC_DROP_NORMED (hc_mix_fuse only): normed is NOT read; the epilogue recomputes it bitwise as
    // f2bf(mul_rn(mul_rn(x, rs[r, s]), add_rn(1, w_norm))) from hc_mix_x BF16 [rows, n] (dense, 16B aligned),
    // hc_mix_rs F32 [rows, hc_mix_count] and hc_mix_w_norm BF16 [n] (16B aligned). `hc_mix_normed` is ignored.
    bool       hc_mix_from_rs = false;
    BufferView hc_mix_x;
    BufferView hc_mix_rs;
    BufferView hc_mix_w_norm;
    // v0.20 HC_EPI_V2 (hc_fuse && hc_count == 4 && !out_f32 only; honoured only while hc_epi_v2_enabled()): true =>
    // the caller never reads `y` after this call (Prompt sc.y), so the raw-BF16 HcWrite epilogue skips the dead BF16
    // y store. `y` must still be a valid [rows, y_stride] view (it may receive the in-place cuBLASLt raw D) and its
    // contents afterwards are UNSPECIFIED; hc_x is bitwise identical either way. Ignored by fp8row_gemv_exact.
    bool       y_discard      = false;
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
    // v0.17 HC_DROP_NORMED: true => `normed` is neither required nor written; rs F32 [rows, HC] (4B aligned) receives
    // the per-(row, stream) rsqrt factor instead (x_fp8 / x_scale / inj_raw stay bitwise identical).
    bool       drop_normed = false;
    BufferView rs;        // F32 [rows, HC] (out when drop_normed)
};

bool hc_norm_quant_inj(CudaStream& s, const HcNormQuantInjArgs& a, Status* err = nullptr);

// v0.17 HC_DROP_NORMED fallback: materialises normed[r, c] = f2bf(mul_rn(mul_rn(x[r, c], rs[r, c / D]), add_rn(1,
// w_norm[c]))) bitwise identical to what hc_norm_quant_inj(drop_normed = false) writes. x / w_norm / normed 16B aligned
// and dense ([rows, HC * D]); D % 8 == 0, 1 <= HC <= 8. One kernel on `s`; CUDA-Graph capturable.
struct HcNormedFromRsArgs {
    BufferView x;        // BF16 [rows, W]
    BufferView w_norm;   // BF16 [W]
    BufferView rs;       // F32  [rows, HC]
    BufferView normed;   // BF16 [rows, W] (out)
    uint32_t   rows     = 0;
    uint32_t   d_model  = 0;
    uint32_t   hc_count = 0;
};

Status hc_normed_from_rs(CudaStream& s, const HcNormedFromRsArgs& a);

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
// v0.20 (rows >= kMmaMinRows, 16B rows, k % 8 == 0, k <= 4096): register-cached warp-group-per-row kernel (bitwise
// identical). Enqueues one kernel on `s`; CUDA-Graph capturable.
Status quantize_bf16_to_fp8_row(CudaStream& s, const BufferView& x, const BufferView& x_fp8, const BufferView& x_scale,
                                uint32_t rows, uint32_t k, uint32_t x_stride = 0);

// Pre-allocates the per-stream cuBLASLt workspace + caches the FP8 heuristic algorithm BEFORE CUDA Graph capture.
// Touches no caller tensors; prewarms BOTH the BF16 OUTER_VEC and the F32 raw plans and returns true when at least one
// cuBLASLt plan is usable. v0.17 (cold tune on, rows >= kFp8AutotuneMinRows, autotune on, `s` not capturing, temp
// footprint <= kFp8PrewarmTuneMaxBytes): additionally cold-L2 autotunes every plan of the shape on temporary device
// buffers (enqueued on `s`, synchronised and freed before returning) so the first real pass never tunes. Otherwise
// enqueues nothing on `s`.
bool prewarm_fp8row_gemm(CudaStream& s, uint32_t rows, uint32_t n, uint32_t k, Status* err = nullptr);

// Frees cached cuBLASLt handles / workspaces and the v0.22 fused-vs-cuBLASLt decisions (call at engine shutdown before
// the CUDA context dies).
void release_resources() noexcept;

// ===============================================================================================================
// v0.22.0 FP8_FUSED_MMA (fast-math TU: qw4_fp8row_mma.cu). qw4_fp8row_mma_fused_v22 = warp-level
// mma.sync.m16n8k32 E4M3 GEMM (cp.async 2/3-stage ring, swizzled ldmatrix) + the scaled epilogue in registers, so the
// unscaled [rows, n] raw intermediate never round-trips DRAM. Modes: plain BF16 y, hc_fuse HcWrite (hc_count == 4, y
// stored or y_discard), hc_mix_fuse hw.up + hc_mix (hc_mix_count == 4, normed or from_rs). Numerics: y =
// f2bf(mul.rn(acc_f32, mul.rn(x_scale, row_scale))) from the FP32 accumulator (no BF16 rounding of the raw sum),
// HcWrite / hc_mix element sequences identical to the v0.20 epilogues; agrees with cuBLASLt within <= 2 BF16 ULP.
//
// Dispatch inside fp8row_gemm_mma (v22 only ever REPLACES the default path, never adds coverage): considered while
// STATOR_NO_V22_FP8_FUSED_MMA, STATOR_NO_V07_FP8_OUTERVEC and STATOR_NO_V14_FP8_RAW_BF16 are all unset / "0" and the
// existing path would handle the call. Selected when STATOR_V22_FP8_FUSED_FORCE is truthy (test-only), or when
// rows >= kFp8FusedMmaV22AutoMinRows (512; smaller calls keep the bit-exact cuBLASLt path), fp8_autotune_for_rows(rows)
// and a one-time per-(device, rows, n, k, epilogue mode) cold-L2 head-to-head (same metric
// as the cuBLASLt autotune) found v22 strictly faster (best * kFp8AutotuneMargin). Each mode is timed as itself:
// HcWrite (y kept or y_discard) runs the real HcWrite epilogue on both sides, but on disjoint zeroed dummy y / hc_x /
// hc_inj (+ raw) buffers (a <= kFp8ColdScrubBytes temp at the exact rows, else carved out of `raw_f32`, else a
// kFp8AutotuneMinRows-row temp), so the caller's hc_x is updated exactly once and, with y_discard, its y is never
// written by the tune; plain y / hc_mix_out are write-only and timed in place. Plain and fused calls of one shape may
// therefore take different GEMMs (agreement <= 2 BF16 ULP, not bitwise). Capturing streams never tune. Live flags are
// re-checked before the cache on every call.
// ===============================================================================================================

// v0.22 fused FP8 MMA enabled? STATOR_NO_V22_FP8_FUSED_MMA set && v[0] != '\0' && v[0] != '0' disables. Re-read live
// on every call (never cached).
bool fp8_fused_mma_v22_enabled() noexcept;

// Direct fused launcher (no autotune, no cuBLASLt): quantizes x into x_fp8 / x_scale unless prequantized_x, then runs
// qw4_fp8row_mma_fused_v22. raw_f32 is never needed nor touched. Returns false with `err` OK (nothing written) when
// disabled (STATOR_NO_V22_FP8_FUSED_MMA / STATOR_NO_V06_FP8_DENSE_TC), out_f32, rows < kMmaMinRows or > 65535,
// n % 16 / k % 16 != 0, hc_count / hc_mix_count != 4, x_fp8 / w not 16B aligned, BF16 views not 2B (hc_mix: 4B)
// aligned, a view too small, or any output overlapping an input / another output. CUDA-Graph capturable.
bool fp8row_gemm_fused_v22(CudaStream& s, const Fp8RowGemvArgs& a, Status* err = nullptr);

// v0.22 cudaFuncGetAttributes probe over every qw4_fp8row_mma_fused_v22 instantiation, in this order: modes plain,
// hc_keep_y, hc_drop_y, hc_mix_normed, hc_mix_rs, each with kWM = 1 (BM 32, (128, 4)) then kWM = 2 (BM 64, (256, 2))
// = 10 kernels, all launch-bounded to <= 128 regs. Writes up to `cap` localSizeBytes / numRegs. Test-only.
Status fp8row_v22_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n);

// v0.22 host launch counters (successful final enqueues; autotune timing reps excluded): plain, HcWrite (y kept or
// discarded), hc_mix (normed or from_rs). Any pointer may be null. Test-only.
void fp8row_v22_launch_counts_for_test(uint64_t* plain, uint64_t* hc_write, uint64_t* hc_mix);

// ===============================================================================================================
// v0.21.0 GDN recurrent/norm & prefill norm/FP8-quant fusions (IEEE-strict TU: qw4_gdn_exact.cu). All rollback
// flags are re-read live via std::getenv (never cached): set, non-empty, and not starting with '0' disables.
// ===============================================================================================================

// v0.21 GDN recurrent + RMSNormGated fusion enabled? Re-reads STATOR_NO_V21_GDN_REC_NORM live (0-bit identical to
// 8-warp Qwen4Kernels::gdn_recurrent + Qwen4Kernels::rmsnorm_gated).
bool gdn_rec_norm_v21_enabled() noexcept;

// v0.21 prefill GDN RMSNormGated + FP8 E4M3 row quant enabled? Re-reads STATOR_NO_V21_GDN_NORM_QUANT live.
bool gdn_norm_quant_v21_enabled() noexcept;

// v0.21 fused GDN recurrent (8-warp) + RMSNormGated (plain w, sigmoid gate, 3 BF16 roundings, dim == 128) for c = 1
// decode / verify: eliminates sc.gout DRAM round-trip and 30 qw4_rmsnorm_gated launches/step.
// Returns false with err OK (nothing written) when disabled by STATOR_NO_V21_GDN_REC_NORM or STATOR_NO_V11_GDN_FAST.
// CUDA-Graph capturable.
struct GdnRecurrentNormArgs {
    BufferView qkv;            // BF16 [rows, qkv_stride] post-conv (q | k | v)
    BufferView beta;           // F32  [rows, hv]
    BufferView g;              // F32  [rows, hv]
    BufferView state_in;       // F32  [hv, 128, 128]
    BufferView state_out;      // F32  [hv, 128, 128] (may equal state_in; partial overlap rejected)
    BufferView z;              // BF16 [rows, z_row_stride] gate input for RMSNormGated
    BufferView norm_w;         // BF16 [128]                weight for RMSNormGated (plain w)
    BufferView norm_out;       // BF16 [rows, y_row_stride] RMSNormGated output (sc.gnorm)
    BufferView raw_out;        // BF16 [rows, hv, 128]      optional raw recurrent output (only when write_raw_out)
    BufferView tape;           // U8   [rows - 1, tape_row_bytes] (only when write_tape && rows > 1)
    uint32_t   rows           = 1;
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   qkv_stride     = 0;     // 0 => 2*hk*128 + hv*128
    uint32_t   z_row_stride   = 0;     // 0 => hv * 128
    uint32_t   y_row_stride   = 0;     // 0 => hv * 128
    float      norm_eps       = 1e-6f;
    bool       write_raw_out  = false; // false => skip sc.gout DRAM write completely
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;     // 0 => gdn_tape_row_bytes(hk, hv)
    // Round 2 cursor-free capture: when cursor_flags != nullptr (device uint32, e.g. &Qw4StepCtrl::flags) the kernel
    // swaps state_in <-> state_out iff (*cursor_flags & cursor_mask) != 0, so one captured graph serves both halves.
    const uint32_t* cursor_flags = nullptr;
    uint32_t        cursor_mask  = 0;
};

bool gdn_recurrent_norm_v21(CudaStream& s, const GdnRecurrentNormArgs& a, Status* err = nullptr);

// v0.21 fused prefill (rows >= 16) GDN RMSNormGated (dim == 128) + per-row FP8 E4M3 activation quantizer:
// computes 0-bit exact qw4_gdn_rmsnorm_gated_v20 (`y`, when !y_discard, is 0-bit identical to Qwen4Kernels::rmsnorm_gated)
// and immediately emits dense x_fp8 [rows, heads * 128] + x_scale [rows] = max(div.rn(amax, 448.0f), 1e-30f) using
// IEEE-strict division (strictly more accurate than --use_fast_math qw4_bf16_to_fp8_row, within <= 2 FP32 ULP on
// x_scale and <= 1 E4M3 code on boundary ties) so G.out can pass prequantized_x = true.
// When y_discard == true, `y` is neither required nor written (saves ~15.4 GiB DRAM across 30 layers at 32K).
// Returns false with err OK (nothing written) when disabled by STATOR_NO_V21_GDN_NORM_QUANT (checked first),
// rows < kMmaMinRows, dim != 128, heads > 64, or unaligned x / z / w / y (when !y_discard). CUDA-Graph capturable.
struct GdnNormQuantArgs {
    BufferView x;             // BF16 [rows, x_row_stride] (16B aligned, x_row_stride % 8 == 0)
    BufferView z;             // BF16 [rows, z_row_stride] (16B aligned, z_row_stride % 8 == 0)
    BufferView w;             // BF16 [128]                (16B aligned)
    BufferView y;             // BF16 [rows, y_row_stride] (ignored when y_discard; else 16B aligned, stride % 8 == 0)
    BufferView x_fp8;         // U8   [rows, heads * 128]  (dense output, any alignment)
    BufferView x_scale;       // F32  [rows]               (4B aligned)
    uint32_t   rows         = 0;
    uint32_t   heads        = 32;
    uint32_t   dim          = 128;
    uint32_t   x_row_stride = 0; // 0 => heads * dim
    uint32_t   z_row_stride = 0; // 0 => heads * dim
    uint32_t   y_row_stride = 0; // 0 => heads * dim
    float      eps          = 1e-6f;
    bool       y_discard    = false;
};

bool gdn_rmsnorm_gated_fp8_v21(CudaStream& s, const GdnNormQuantArgs& a, Status* err = nullptr);

// v0.21 test-only cudaFuncGetAttributes & launch-counter probes (defined in qw4_gdn_exact.cu):
//   * gdn_v21_func_attrs_for_test: 6 kernels (qw4_gdn_recurrent_norm_v21<{false,true}>,
//     qw4_gdn_rmsnorm_gated_fp8_v21<{4,8}, {false,true}>).
Status gdn_v21_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n);
void   gdn_v21_launch_counts_for_test(uint64_t* rec_norm, uint64_t* norm_quant);

} // namespace stator::qwen4::fp8row
