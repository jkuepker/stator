#pragma once
// sm_121a FP8 trunk prefill projection: out[M, N] = x[M, K] @ W[N, K]^T on mma.sync.m16n8k32 e4m3 with per-row
// dynamic E4M3 activation quantization and no BF16 weight expansion. W is either FP8 per-row (E4M3 + F32 scale[N]) or
// INT4-g32 (packed [N, K/2] + meta [N, K/32]), register-unpacked to E4M3 losslessly with the group scale applied per
// k-step.
//
// NOT numerically equivalent to the BF16 GEMM path: single-pass activation quantization costs a few percent rel-L2 per
// projection. Both paths are therefore OPT-IN until a KL21 + GSM8K gate passes:
//   STATOR_NC_W7_FP8_TRUNK_MMA=1 enables FP8-weight projections; STATOR_NO_NC_W7_FP8_TRUNK_MMA=1 forces them off.
//   STATOR_NC_W7_INT4_FP8_MMA=1 enables INT4-weight projections; STATOR_NO_NC_W7_INT4_FP8_MMA=1 forces them off.
// Pure C++20 header (no CUDA headers).

#include "stator/cuda_ctx.hpp"

#include <cstdint>

namespace stator::nemochonk {

bool nc_fp8_trunk_mma_enabled() noexcept;
bool nc_int4_fp8_mma_enabled() noexcept;
void nc_set_fp8_trunk_mma_override_for_test(int mode) noexcept; // -1 = env, 0 = off, 1 = on
void nc_set_int4_fp8_mma_override_for_test(int mode) noexcept;

// K % 32 == 0 and N even (all trunk projections satisfy this). Tile is 128 (M) x 64 (N).
constexpr bool nc_fp8_trunk_mma_shape_ok(uint32_t M, uint32_t N, uint32_t K) noexcept {
    return M != 0u && N != 0u && N % 2u == 0u && K != 0u && K % 32u == 0u && M <= 65535u * 128u && N <= 65535u * 64u;
}

// Scratch: E4M3 activations [M, K] (rounded to 16 B) followed by the F32 row scales [M].
constexpr uint64_t nc_fp8_trunk_scratch_bytes(uint32_t M, uint32_t K) noexcept {
    return ((uint64_t(M) * K + 15u) & ~uint64_t(15u)) + uint64_t(M) * 4u;
}

// x_bf16 [M, K] (16 B aligned); w_q + w_aux = (FP8 codes, F32 scale[N]) or, with int4, (packed INT4, U32 meta).
// out is [M, ldc] BF16 (or F32 with out_f32). When `reuse_quant` is true and `scratch` holds at least
// `nc_fp8_trunk_scratch_bytes(M, K)`, skips re-quantizing `x_bf16` and reuses `(codes, xs)` already in `scratch`.
// CUDA-Graph capturable (one or two kernel launches, no host synchronization).
Status nc_fp8_trunk_mma(CudaStream& stream, BufferView x_bf16, BufferView w_q, BufferView w_aux, BufferView scratch,
                        BufferView out, uint32_t M, uint32_t N, uint32_t K, uint32_t ldc, bool out_f32, bool int4,
                        bool reuse_quant = false);

// Device micro-probe for the branchless 4-constant `__byte_perm` INT4 -> OCP E4M3FN converter (`nc_tm_int4x8`).
// Evaluates all 256 `(nib, zp)` pairs (`nib in [0..15]`, `zp in [0..15]`, covering all 31 signed deltas `[-15..+15]`
// across all 8 nibble positions of a 32-bit word) and writes `256 * 2` U32 words (`2048` B) to `out_u32`:
// for `idx = zp * 16 + nib`, `out_u32[2 * idx + {0, 1}]` holds `(lo, hi)` of `nc_tm_int4x8(rep8(nib), zp)`.
Status nc_int4_e4m3_lut_probe(CudaStream& stream, BufferView out_u32);

} // namespace stator::nemochonk
