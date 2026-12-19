#pragma once

// src/models/muse_glimmer/kernels/mg_dflash_screen.hpp — Muse-Glimmer DFlash-2 drafter 2-stage SVD lm_head screen
// (sm_121a, Wave D lane D3a). Implemented in mg_dflash_screen.cu (`*_screen.cu` => fast-math TU by the CMake filename
// rule; every value that reaches an OUTPUT is computed with explicit non-ftz PTX — fma.rn / add.rn / mul.rn .f32 — and
// every ordering uses integer keys, so the outputs do not depend on --use_fast_math). NO tcgen05 / TMEM, register /
// shared memory only (STACK:0 LOCAL:0, audited by mg_df_screen_kernel_attrs_for_test). Every __global__ kernel carries
// the `mg_df_` prefix (scripts/check_kernel_prefixes.sh).
//
// PURE C++20 header (ZERO <cuda_runtime.h> / <cublasLt.h>): the cuBLASLt handle is passed as an opaque void*
// (cublasLtHandle_t, e.g. CudaDevice::cublaslt_handle()), exactly like mg_nvfp4_prefill_cublaslt_cached.
//
// -------------------------------------------------------------------------------------------------------------------
// Idea
// -------------------------------------------------------------------------------------------------------------------
// The drafter's lm_head shard W [Vl, D] (NVFP4, Vl = 101024 per TP = 2 rank, D = 6656) is ~378 MB per call. The screen
// keeps a rank-S orthonormal basis P [S, D] of W's dominant right singular subspace and the projected head
// W_proj = W P^T [Vl, S] in FP8 E4M3 with one FP32 scale per row (~26 MB at S = 256). Per propose step:
//   1. h_proj [rows, S] = h [rows, D] @ P^T                                           (tiny, FP32)
//   2. screen  s~[r, v] = scale[v] * (fp8(W_proj[v]) . h_proj[r])  streamed ONCE for all rows; per row the best
//      kMgDfScreenCtas x kMgDfScreenPerCta candidates (disjoint vocab slices, no [rows, Vl] buffer) are kept and the
//      top shortlist_M by s~ form the shortlist
//   3. EXACT rescore of the shortlist: y[r, v] = mg_nvfp4_gemv_exact's F32 logit bits (same lane-strided 32-element
//      chunk order, decode, fma.rn chain, xor 16 .. 1 add.rn butterfly, mul.rn by scalar_scale), then the exact
//      descending top-16 under mg_df_better (NaN -> -inf, exact ties -> smaller id).
// => every returned (id, value) pair is EXACT (value == the full GEMV logit, bitwise); only RECALL is approximate (a
// true top-16 id is missed iff its screen score is not in the per-row top shortlist_M, or more than kMgDfScreenPerCta
// shortlist ids fall into one vocab slice). When vocab_local <= shortlist_M and every slice holds <= kMgDfScreenPerCta
// rows (vocab_local <= kMgDfScreenCtas * kMgDfScreenPerCta), the result is EXACTLY mg_df_top16_exact over the full
// logits.
//
// -------------------------------------------------------------------------------------------------------------------
// Build (ONCE at drafter load, per rank; NOT graph-capturable: allocates, synchronizes, runs host math)
// -------------------------------------------------------------------------------------------------------------------
//   Omega [S, D]: deterministic seeded Rademacher (+-1, BF16-exact), host-generated.
//   Pass 1 (tiles of tile_n <= 4096 weight rows, tile_n * D * 2 <= 32 MB and tile_n * S * 4 <= 4 MB): W_blk = exact
//     NVFP4 -> BF16 dequant (e2m1 * e4m3; scalar_scale omitted — a positive constant does not change the subspace),
//     Y = W_blk Omega^T (cuBLASLt, BF16 out), Z += W_blk^T Y (cuBLASLt, FP32) => Z = W^T W Omega^T [D, S].
//   Host: two-pass modified Gram-Schmidt in FP64 over the S columns of Z (rank-deficient columns replaced by seeded
//     Gaussian vectors) => orthonormal P (max |P P^T - I| recorded in ortho_err, < 1e-6), uploaded as BF16.
//   Pass 2: W_proj_blk = W_blk P_bf16^T (cuBLASLt, FP32; uses the UPLOADED BF16 P, the same matrix step 1 applies at
//     runtime), per row amax -> scale = amax / 448 (amax == 0 => 1), W_proj_fp8 = satfinite e4m3(W_proj / scale).
//   Temporary device memory <= 64 MB (W_blk <= 32 MB, Z <= 13.6 MB, Omega <= 6.8 MB, Y / W_proj tile <= 4 MB, cuBLASLt
//   workspace 4 MB), freed before return (also on every error path).
//
// -------------------------------------------------------------------------------------------------------------------
// Rollback / tuning (read ONCE at drafter init by the caller; launchers never call getenv)
// -------------------------------------------------------------------------------------------------------------------
//   STATOR_MG_DF_HEAD_SCREEN=1        => opt-in: mg_df_head_screen_enabled() == true. DEFAULT OFF since Wave E-A: the
//                                       real Muse-Glimmer-1.5 lm_head is full-rank, S = 256 dropped TP = 2 acceptance
//                                       4.92 -> 1.97 tok/step. Off => mg_df_lm_head_top16_mma (full shard).
//   STATOR_NO_MG_DF_HEAD_SCREEN=1     => kill switch: false even with the opt-in set (backwards-safe)
//   STATOR_MG_DF_SCREEN_RANK=128|256|512 (default 256; anything else => default)
//   STATOR_MG_DF_SCREEN_M=64..1024       (default 256; anything else => default)

#include "mg_dflash_kernels.hpp"

#include <cstdint>

namespace stator::muse_glimmer::kernels {

inline constexpr const char* kMgDfHeadScreenEnv   = "STATOR_MG_DF_HEAD_SCREEN";  // opt-in (default OFF)
inline constexpr const char* kMgNoDfHeadScreenEnv = "STATOR_NO_MG_DF_HEAD_SCREEN";
inline constexpr const char* kMgDfScreenRankEnv   = "STATOR_MG_DF_SCREEN_RANK";
inline constexpr const char* kMgDfScreenMEnv      = "STATOR_MG_DF_SCREEN_M";

inline constexpr uint32_t kMgDfScreenDefaultRank = 256;
inline constexpr uint32_t kMgDfScreenDefaultM    = 256;
inline constexpr uint32_t kMgDfScreenMinM        = 16;    // launcher limits of shortlist_M
inline constexpr uint32_t kMgDfScreenMaxM        = 1024;
inline constexpr uint32_t kMgDfScreenEnvMinM     = 64;    // env-accepted range of STATOR_MG_DF_SCREEN_M
inline constexpr uint32_t kMgDfScreenMaxRank     = 512;
inline constexpr uint32_t kMgDfScreenCtas        = 128;   // vocab slices of the screen pass (fixed grid)
inline constexpr uint32_t kMgDfScreenPerCta      = 32;    // candidates kept per (slice, row)
inline constexpr uint32_t kMgDfScreenPool        = kMgDfScreenCtas * kMgDfScreenPerCta;  // 4096 per row
inline constexpr uint64_t kMgDfScreenBuildTempMax = 64ull << 20;  // build temporary device memory bound
static_assert(kMgDfScreenPool >= kMgDfScreenMaxM, "candidate pool must cover the largest shortlist");

// True iff STATOR_MG_DF_HEAD_SCREEN is set to a value other than "" / "0" AND STATOR_NO_MG_DF_HEAD_SCREEN is not
// (unset / "" / "0"). Default OFF. Call ONCE at init.
bool mg_df_head_screen_enabled() noexcept;
// STATOR_MG_DF_SCREEN_RANK in {128, 256, 512}, else kMgDfScreenDefaultRank. Call ONCE at init.
uint32_t mg_df_screen_rank_from_env() noexcept;
// STATOR_MG_DF_SCREEN_M in [64, 1024], else kMgDfScreenDefaultM. Call ONCE at init.
uint32_t mg_df_screen_m_from_env() noexcept;

// Rank accepted by the build.
constexpr bool mg_df_screen_rank_ok(uint32_t s) noexcept { return s == 128u || s == 256u || s == 512u; }

// Device-resident screen of one lm_head shard (owns its buffers; move-only; destructor / free() release them).
struct MgDfHeadScreen {
    uint16_t* P_bf16      = nullptr;  // [S, D] orthonormal basis rows (BF16)
    uint8_t*  W_proj_fp8  = nullptr;  // [Vl, S] E4M3 projected head rows
    float*    W_scale_f32 = nullptr;  // [Vl] per-row dequant scale (amax / 448, 1 for all-zero rows)
    uint32_t  vocab_local = 0;        // Vl (== lm_w.n)
    uint32_t  d_model     = 0;        // D  (== lm_w.k)
    uint32_t  rank_S      = 0;        // S
    double    ortho_err   = 0.0;      // host diagnostic: max |P P^T - I| of the FP64 basis (before BF16 rounding)

    MgDfHeadScreen() = default;
    ~MgDfHeadScreen();
    MgDfHeadScreen(const MgDfHeadScreen&)            = delete;
    MgDfHeadScreen& operator=(const MgDfHeadScreen&) = delete;
    MgDfHeadScreen(MgDfHeadScreen&& o) noexcept;
    MgDfHeadScreen& operator=(MgDfHeadScreen&& o) noexcept;

    void free() noexcept;  // cudaFree every buffer (device-synchronous), reset to empty
    bool valid() const noexcept {
        return P_bf16 != nullptr && W_proj_fp8 != nullptr && W_scale_f32 != nullptr && vocab_local != 0u &&
               d_model != 0u && mg_df_screen_rank_ok(rank_S);
    }
};

// Builds *out for lm_w (any previous content of *out is freed first). lt_handle: cublasLtHandle_t (nullptr => a
// temporary handle is created and destroyed inside the call). Work is enqueued on `stream` and the call synchronizes it.
//   InvalidArgument: out == nullptr, null weight pointers, lm_w.n == 0, lm_w.k == 0 or % 16 != 0, rank not 128 / 256 / 512
//                    or rank > lm_w.k.
//   Unsupported    : D so large that a 16-row tile exceeds the 32 MB tile bound, cuBLASLt finds no algorithm.
//   CudaError      : allocation / launch / copy failures (nothing leaked; *out left empty).
Status mg_df_head_screen_build(cudaStream_t stream, void* lt_handle, const MgNvfp4Weight& lm_w, uint32_t rank_S,
                               MgDfHeadScreen* out);

// Fixed-size scratch of mg_df_head_screen_top16 for (rows, S, shortlist_M) (allocate once for the largest call, e.g.
// rows = 16, the init-time S and M, and reuse it; graph-stable).
uint64_t mg_df_head_screen_scratch_bytes(uint32_t rows, uint32_t rank_S, uint32_t shortlist_M) noexcept;

// Per-row exact top-16 of the lm_head shard over the screened shortlist (see "Idea"). CUDA-graph capturable (no
// allocation, no host sync, no getenv): 5 kernel launches.
//   h_bf16 [rows, D] (16-byte aligned, row stride D), rows 1..16; lm_w must be the weight the screen was built from
//   (n == vocab_local, k == d_model); shortlist_M in [16, 1024] (clamped to vocab_local internally); scratch >=
//   mg_df_head_screen_scratch_bytes(rows, S, shortlist_M) bytes, 16-byte aligned, exclusively owned until the work
//   completes on `stream`.
//   out_ids_i32 [rows, 16] = vocab_offset + local id, out_vals_f32 [rows, 16] = the exact logit (NaN -> -inf),
//   descending by mg_df_better; missing slots (fewer than 16 candidates): id -1, value -inf (== mg_df_top16_exact).
//   InvalidArgument: rows / M out of range, screen invalid or built for another shape, null / misaligned pointers,
//                    small scratch, vocab_offset < 0 or vocab_offset + vocab_local > INT32_MAX.
//   Unsupported    : lm_w.k % 32 != 0 or lm_w.w not 16-byte aligned (the exact rescore replicates
//                    mg_nvfp4_gemv_exact's vectorized path only).
Status mg_df_head_screen_top16(cudaStream_t stream, const uint16_t* h_bf16, const MgDfHeadScreen& screen,
                               const MgNvfp4Weight& lm_w, uint32_t rows, int32_t vocab_offset, uint32_t shortlist_M,
                               void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32, float* out_vals_f32);

// Test-only resource audit over every kernel of mg_dflash_screen.cu (cudaFuncGetAttributes): max localSizeBytes (must
// be 0), max numRegs, number of kernels inspected (kMgDfScreenNumKernels).
inline constexpr uint32_t kMgDfScreenNumKernels = 7;
Status mg_df_screen_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

} // namespace stator::muse_glimmer::kernels
