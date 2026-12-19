#pragma once

// src/models/muse_glimmer/kernels/mg_dflash_fused_exact.hpp — Muse-Glimmer DFlash-2 drafter fused conv / norm kernels
// (sm_121a, Wave D lane D3b). Implemented in mg_dflash_fused_exact.cu: IEEE-strict TU (CMake filename rule => --ftz=false
// --prec-div=true --prec-sqrt=true, NO fast math), explicit __f*_rn intrinsics, NO tcgen05 / TMEM, register / shared
// memory only (STACK:0 LOCAL:0, audited by mg_df_fused_kernel_attrs_for_test). Every __global__ kernel carries the
// `mg_df_` prefix (scripts/check_kernel_prefixes.sh).
//
// PURE C++20 header (ZERO CUDA headers); conventions exactly those of mg_dflash_kernels.hpp (device pointers, BF16 raw
// uint16, host validation before launch => a rejected call enqueues nothing, rows == 0 => Ok no-op, CUDA-graph capture
// safe: no allocation / sync / getenv in the launchers).
//
// -------------------------------------------------------------------------------------------------------------------
// Bit contract (0-bit diff vs the unfused launch pairs of mg_dflash.cpp's drafter layer loop)
// -------------------------------------------------------------------------------------------------------------------
// (1) mg_df_dyn_conv_side1_rmsnorm_exact(x, x_dtype, kp, base, res, norm_w, norm_out, ...) ==
//       mg_df_dyn_conv_exact(x, x_dtype, kp, base, nullptr, res, rows, hidden, conv_k, conv_g, side = 1)
//       followed by mg_rmsnorm_exact(res, norm_w, norm_out, rows, hidden, eps)               (res AND norm_out bitwise)
//     ONE launch: rows CTAs x 256 threads; thread t owns elements i = t, t + 256, ... of its row for the conv (same
//     per-element formula as mg_df_dyn_conv_kernel), the new BF16 residual is staged in shared memory and the RMSNorm
//     runs in mg_exact.cu's order (fma.rn sum of squares per thread, warp xor 16 .. 1 add.rn, 8 warp partials summed
//     0..7, inv = div.rn(1, sqrt.rn(add.rn(div.rn(ss, hidden), eps))), y = bf16(mul.rn(mul.rn(x, inv), w))).
//     hidden <= kMgMaxNormDim (8192), conv_k in {1, 2}, hidden % conv_g == 0, rows <= kMgMaxPrefillRows.
//     x must not alias res_inout / norm_out; norm_out must not alias res_inout / kp.
//
// (2) mg_df_kp_dyn_conv_side0_exact(nrm, kp_w, base, kp_out, conv_out, ...) ==
//       mg_df_linear_bf16_exact(nrm, kp_w, kp_out, BF16, rows, kp_n, hidden, 0)
//       followed by mg_df_dyn_conv_exact(nrm, BF16, kp_out, base, conv_out, nullptr, rows, hidden, conv_k, conv_g, 0)
//     (kp_out AND conv_out bitwise). kp_out is ALWAYS fully written ([rows, kp_n], all 2 * conv_k taps: the side-1
//     columns are consumed later by (1)). ONE launch: a CTA owns a block of conv groups across ALL rows; warp w
//     computes ONE kp column for every row in mg_df_linear_bf16_kernel's exact order (lane l: 8-element chunks l,
//     l + 32, ... ascending, fma.rn per element, warp xor 16 .. 1 add.rn, bf16 RNE), the BF16 kp values are shared
//     through shared memory and the CTA then applies the side-0 conv to its groups (mg_df_dyn_conv_kernel formula).
//     The kp weight streams once (each column is read by exactly one warp).
//     Requires kp_n == 2 * conv_k * (hidden / conv_g) (else Unsupported), rows 1..16, hidden % 8 == 0,
//     nrm / kp_w 16-byte aligned, conv_k in {1, 2}, hidden % conv_g == 0. nrm must not alias kp_out / conv_out;
//     kp_out and conv_out must not overlap.
//
// NOTE: bitwise against the EXACT CUDA-core linear (mg_df_linear_bf16_exact, i.e. STATOR_NO_MG_DFLASH_MMA=1). The drafter's
// default kernel projection is mg_dfm_linear_bf16_mma (warp MMA, different summation order): wiring (2) in place of
// the MMA projection changes the drafter's kp bits (deterministically). (1) is bit-transparent on every path.

#include "mg_dflash_kernels.hpp"

#include <cstdint>

namespace stator::muse_glimmer::kernels {

// Rollback flag for the engine wiring (read ONCE at init by the caller, never in a launcher): any value but "" / "0"
// selects the unfused launch pairs.
inline constexpr const char* kMgNoDfFusedConvEnv = "STATOR_NO_MG_DF_FUSED_CONV";

// Shape predicate of (2) (host; no device access).
constexpr bool mg_df_kp_conv_fusable(uint32_t rows, uint32_t hidden, uint32_t kp_n, uint32_t conv_k,
                                     uint32_t conv_g) noexcept {
    return rows >= 1u && rows <= kMgDfMaxBlock && hidden != 0u && hidden % 8u == 0u && conv_g != 0u &&
           hidden % conv_g == 0u && (conv_k == 1u || conv_k == 2u) && kp_n == 2u * conv_k * (hidden / conv_g);
}

// (1) Fused side-1 dynamic conv (+ residual) + standard RMSNorm. x: BF16 or F32 (x_dtype; F32 rounded to BF16 first,
// == mg_df_dyn_conv_exact). kp_bf16 [rows, 2 * conv_k * G], base_bf16 [2, conv_k, hidden], res_inout_bf16 [rows,
// hidden] (updated in place), norm_w_bf16 [hidden], norm_out_bf16 [rows, hidden].
Status mg_df_dyn_conv_side1_rmsnorm_exact(cudaStream_t stream, const void* x_in, DType x_dtype, const uint16_t* kp_bf16,
                                          const uint16_t* base_bf16, uint16_t* res_inout_bf16,
                                          const uint16_t* norm_w_bf16, uint16_t* norm_out_bf16, uint32_t rows,
                                          uint32_t hidden, uint32_t conv_k, uint32_t conv_g, float eps = kMgRmsEps);

// (2) Fused kernel projection (BF16 linear) + side-0 dynamic conv. nrm_bf16 [rows, hidden], kp_w_bf16 [kp_n, hidden],
// base_bf16 [2, conv_k, hidden], kp_out_bf16 [rows, kp_n], conv_out_bf16 [rows, hidden].
Status mg_df_kp_dyn_conv_side0_exact(cudaStream_t stream, const uint16_t* nrm_bf16, const uint16_t* kp_w_bf16,
                                     const uint16_t* base_bf16, uint16_t* kp_out_bf16, uint16_t* conv_out_bf16,
                                     uint32_t rows, uint32_t hidden, uint32_t kp_n, uint32_t conv_k, uint32_t conv_g);

// Test-only resource audit over every kernel of mg_dflash_fused_exact.cu (cudaFuncGetAttributes): max localSizeBytes
// (must be 0), max numRegs, number of kernels inspected (kMgDfFusedNumKernels).
inline constexpr uint32_t kMgDfFusedNumKernels = 2;
Status mg_df_fused_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

} // namespace stator::muse_glimmer::kernels
