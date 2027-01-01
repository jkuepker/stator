#pragma once

// src/models/qwen4/kernels/qw4_common.cuh — Qwen4 (`qw4_*`) CUDA sm_121a shared IEEE-strict numerics helpers and
// internal launcher declarations. CUDA-only (included by the `qw4_*_exact.cu` / `qwen4_kernels.cu` TUs and tests).
//
// Port of the Metal `shaders/qwen4/qw4_common.h` helpers (contract §0–§7):
//   * BF16 is carried as raw uint16_t bit patterns; `qw4_f2bf` is IEEE round-to-nearest-even (`rA`), NaN quietened.
//   * All accumulation is FP32 with explicit `fmaf` chains and fixed `__shfl_xor_sync(0xffffffff, .., 16/8/4/2/1)`
//     butterflies (a CUDA warp == a Metal simdgroup: 32 lanes), so every per-row result is independent of R.
//   * Transcendentals use the IEEE-accurate CUDA math library (`expf`, `logf`, `log1pf`, `tanhf`, `sinf`, `cosf`,
//     `exp2f`, `rsqrtf`, `sqrtf`) — NEVER the `__expf` / `__logf` / `__fdividef` intrinsics. The TUs compile with
//     `--ftz=false --prec-div=true --prec-sqrt=true`.
//   * `--fmad=true` (nvcc default) may contract `a * b + c`. Wherever the reference writes a separately rounded
//     product feeding an add, the code uses `__fmul_rn` / `__fadd_rn` (IEEE RN, never contracted); wherever the
//     reference fuses, it uses `fmaf` explicitly. Shared helpers (recurrent == replay, fused == unfused HcWrite)
//     therefore produce identical instruction sequences in every kernel that calls them.
//
// CUDA_SEPARABLE_COMPILATION is OFF: everything here is `__device__ __forceinline__` (non-static, so unused helpers
// never warn), and each `__global__` kernel is launched by a host launcher in the SAME .cu that defines it.

#include "qwen4_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace stator::qwen4::detail {

inline constexpr unsigned kQw4FullMask = 0xffffffffu;

// ---------------------------------------------------------------------------------------------------------------
// Integer helpers (typed, no mixed-sign overload ambiguity in device code)
// ---------------------------------------------------------------------------------------------------------------
__host__ __device__ __forceinline__ uint32_t qw4_minu(uint32_t a, uint32_t b) { return a < b ? a : b; }
__host__ __device__ __forceinline__ uint32_t qw4_maxu(uint32_t a, uint32_t b) { return a > b ? a : b; }
__host__ __device__ __forceinline__ uint32_t qw4_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// ---------------------------------------------------------------------------------------------------------------
// Float bit helpers
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float qw4_inf() { return __uint_as_float(0x7F800000u); }
__device__ __forceinline__ float qw4_qnan() { return __uint_as_float(0x7FC00000u); }
__device__ __forceinline__ bool  qw4_isnan(float f) { return (__float_as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u; }

// ---- BF16 (raw uint16_t) ---------------------------------------------------------------------------------------
__device__ __forceinline__ float qw4_bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }

__device__ __forceinline__ float qw4_bf2f(__nv_bfloat16 b) { return qw4_bf2f(__bfloat16_as_ushort(b)); }

// IEEE round-to-nearest-even FP32 -> BF16 (NaN stays NaN, quietened). Identical to Metal `qw4_f2bf`.
__device__ __forceinline__ uint16_t qw4_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ __nv_bfloat16 qw4_f2nvbf(float f) { return __ushort_as_bfloat16(qw4_f2bf(f)); }

// rA(x): BF16 rounding point of the HF reference (contract §0.1).
__device__ __forceinline__ float qw4_rA(float f) { return qw4_bf2f(qw4_f2bf(f)); }

// 8 BF16 packed in a uint4 (element 2i = low half of word i).
__device__ __forceinline__ void qw4_unpack8(uint4 q, float* f) {
    f[0] = __uint_as_float(q.x << 16); f[1] = __uint_as_float(q.x & 0xFFFF0000u);
    f[2] = __uint_as_float(q.y << 16); f[3] = __uint_as_float(q.y & 0xFFFF0000u);
    f[4] = __uint_as_float(q.z << 16); f[5] = __uint_as_float(q.z & 0xFFFF0000u);
    f[6] = __uint_as_float(q.w << 16); f[7] = __uint_as_float(q.w & 0xFFFF0000u);
}

// Cursor-free ping-pong selection (Round 2 BatchMtp V2): `in` / `out` arrive as halves 0 / 1 and are swapped when the
// per-slot cursor bit is set in the device control word. cur_flags == nullptr => the launcher's pointers verbatim.
template <typename T>
__device__ __forceinline__ void qw4_cursor_select(const uint32_t* cur_flags, uint32_t cur_mask, const T*& in, T*& out) {
    if (cur_flags != nullptr && (*cur_flags & cur_mask) != 0u) {
        const T* half0 = in;
        in             = out;
        out            = const_cast<T*>(half0);
    }
}

// 4 BF16 packed in a uint2.
__device__ __forceinline__ void qw4_unpack4(uint2 q, float* f) {
    f[0] = __uint_as_float(q.x << 16); f[1] = __uint_as_float(q.x & 0xFFFF0000u);
    f[2] = __uint_as_float(q.y << 16); f[3] = __uint_as_float(q.y & 0xFFFF0000u);
}

// ---- FP8 E4M3 (float8_e4m3fn) exact decode ---------------------------------------------------------------------
// bias 7, no infinities, 0x7F / 0xFF = NaN, subnormals m * 2^-9, max normal 448. Result is exact in FP32.
__device__ __forceinline__ float qw4_e4m3_to_f32(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xFu;
    const uint32_t m = v & 7u;
    float mag;
    if (e == 15u && m == 7u) {
        mag = __uint_as_float(0x7FC00000u);
    } else if (e == 0u) {
        mag = __fmul_rn(float(m), 0.001953125f); // m * 2^-9 (exact)
    } else {
        mag = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return s != 0u ? -mag : mag;
}

// ---- IEEE-strict activations -----------------------------------------------------------------------------------
__device__ __forceinline__ float qw4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// torch silu: x / (1 + exp(-x))
__device__ __forceinline__ float qw4_silu(float x) { return x / (1.0f + expf(-x)); }

// torch softplus (beta = 1, threshold = 20)
__device__ __forceinline__ float qw4_softplus(float u) { return (u > 20.0f) ? u : log1pf(expf(u)); }

// ---------------------------------------------------------------------------------------------------------------
// Fixed-order reductions. Butterfly xor tree (16, 8, 4, 2, 1): every lane ends with the same bits, and the order
// depends only on the lane assignment, never on R / pos0. MUST be called by all 32 lanes (warp-uniform control).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float qw4_warp_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, 1));
    return v;
}

// fmaxf == Metal `max` (NaN-dropping).
__device__ __forceinline__ float qw4_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(kQw4FullMask, v, 16));
    v = fmaxf(v, __shfl_xor_sync(kQw4FullMask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(kQw4FullMask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(kQw4FullMask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kQw4FullMask, v, 1));
    return v;
}

// Exclusive prefix sum of an unsigned value over the warp (integer: order-independent, exact).
__device__ __forceinline__ uint32_t qw4_warp_excl_scan(uint32_t v, uint32_t lane) {
    uint32_t inc = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t o = __shfl_up_sync(kQw4FullMask, inc, off);
        if (lane >= uint32_t(off)) {
            inc += o;
        }
    }
    return inc - v;
}

// Fixed-order block sums. `red` holds one float per warp. Two barriers (safe to call repeatedly). Must be called
// by every thread of a 128-thread (4 warps) / 256-thread (8 warps) block.
__device__ __forceinline__ float qw4_block_sum128(float v, float* red, uint32_t sg, uint32_t lane) {
    v = qw4_warp_sum(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    __syncthreads();
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
    __syncthreads();
    return s;
}

__device__ __forceinline__ float qw4_block_sum256(float v, float* red, uint32_t sg, uint32_t lane) {
    v = qw4_warp_sum(v);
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

// RoPE pair (contract §6.2): theta = float(p) * inv_freq (single FP32 multiply), cos/sin rounded to BF16,
// HF rounding rA(rA(x1 c) + rA(-x2 s)), rA(rA(x2 c) + rA(x1 s)). Returns BF16 bits.
__device__ __forceinline__ void qw4_rope_pair(float x1, float x2, float theta, uint16_t& y1, uint16_t& y2) {
    const float c = qw4_rA(cosf(theta));
    const float s = qw4_rA(sinf(theta));
    y1 = qw4_f2bf(__fadd_rn(qw4_rA(__fmul_rn(x1, c)), qw4_rA(__fmul_rn(-x2, s))));
    y2 = qw4_f2bf(__fadd_rn(qw4_rA(__fmul_rn(x2, c)), qw4_rA(__fmul_rn(x1, s))));
}

// HcWrite element update: X_s <- rA(X_s + rA(y * inj_s)) (contract §3.2). Shared by every fused epilogue.
__device__ __forceinline__ uint16_t qw4_hc_write_elem(uint16_t x_bits, float y, float inj) {
    const float t = qw4_rA(__fmul_rn(y, inj));
    return qw4_f2bf(__fadd_rn(qw4_bf2f(x_bits), t));
}

// ---- Philox4x32-10 (Random123) ---------------------------------------------------------------------------------
__host__ __device__ __forceinline__ uint32_t qw4_mulhi(uint32_t a, uint32_t b) {
    return uint32_t((uint64_t(a) * uint64_t(b)) >> 32);
}

__host__ __device__ __forceinline__ uint4 qw4_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = qw4_mulhi(kM0, ctr.x);
        const uint32_t lo0 = kM0 * ctr.x;
        const uint32_t hi1 = qw4_mulhi(kM1, ctr.z);
        const uint32_t lo1 = kM1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

// Uniform strictly inside (0, 1): 23-bit lattice (x >> 9) * 2^-23 + 2^-24 = (2k + 1) * 2^-24, every value exactly
// representable, range [2^-24, 1 - 2^-24].
// DELIBERATE deviation from Metal `qw4_common.h` (`(x >> 8) * 2^-24 + 2^-25`): at x >> 8 == 0xFFFFFF that sum is
// 1 - 2^-25, a tie that rounds to even = 1.0f, so u == 1 and gumbel(x) = -log(-log(1)) = +inf. At vocab 248k that hits
// ~1.5% of sampled rows (an arbitrary finite-logit token wins). No G0 oracle reproduces the u01 bits on CPU.
__host__ __device__ __forceinline__ float qw4_u01(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(__fmul_rn(float(x >> 9), 1.1920928955078125e-7f), 5.9604644775390625e-8f);
#else
    return float(x >> 9) * 1.1920928955078125e-7f + 5.9604644775390625e-8f; // both ops exact on the lattice
#endif
}

// Gumbel(0, 1) noise from a strictly interior uniform.
__device__ __forceinline__ float qw4_gumbel(uint32_t x) { return -logf(-logf(qw4_u01(x))); }

// Monotone FP32 -> uint key (larger float => larger key); NaN maps to the -inf key.
__device__ __forceinline__ uint32_t qw4_order_key(float f) {
    if (qw4_isnan(f)) {
        f = -qw4_inf();
    }
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

// ===============================================================================================================
// Internal host launchers (defined in the .cu that defines the kernel; called by qwen4_kernels.cu dispatchers).
// Arguments are already validated; each returns cudaGetLastError() after the launch. Grid sizes are > 0.
// ===============================================================================================================

// qw4_bf16_gemv_exact.cu
cudaError_t launch_bf16_gemv(cudaStream_t s, const Qw4GemvParams& p, const uint16_t* x, const uint16_t* w, void* y,
                             uint16_t* hc_x, const uint16_t* hc_inj);

// qw4_fp8b128_moe_exact.cu
cudaError_t launch_fp8b128_gemv(cudaStream_t s, const Qw4GemvParams& p, const uint16_t* x, const uint8_t* wq,
                                const float* scale, void* y);
cudaError_t launch_moe_route(cudaStream_t s, const Qw4RouteParams& p, const uint16_t* logits, int32_t* ids,
                             uint16_t* weights, float* probs);
cudaError_t launch_moe_union(cudaStream_t s, const Qw4MoeUnionParams& p, const int32_t* ids, int32_t* union_ids,
                             uint32_t* union_count);
cudaError_t launch_moe_gate_up(cudaStream_t s, const Qw4MoeExpertParams& p, uint32_t grid_y, const uint16_t* x,
                               const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                               const uint8_t* wg, const float* sg, const uint8_t* wu, const float* su, uint16_t* h);
cudaError_t launch_moe_down(cudaStream_t s, const Qw4MoeExpertParams& p, uint32_t grid_y, const uint16_t* h,
                            const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                            const uint32_t* union_count, const uint8_t* wd, const float* sd, uint16_t* y);
cudaError_t launch_swiglu(cudaStream_t s, const Qw4SwigluParams& p, const uint16_t* g, const uint16_t* u,
                          uint16_t* h);
cudaError_t launch_moe_combine(cudaStream_t s, const Qw4MoeCombineParams& p, const uint16_t* y, const int32_t* ids,
                               const uint16_t* sh, const uint16_t* gate, uint16_t* out, uint16_t* hc_x,
                               const uint16_t* hc_inj);

// qw4_norm_hc_exact.cu
cudaError_t launch_rmsnorm(cudaStream_t s, const Qw4RmsNormParams& p, const uint16_t* x, const uint16_t* w,
                           uint16_t* y);
cudaError_t launch_rmsnorm_gated(cudaStream_t s, const Qw4GatedNormParams& p, const uint16_t* x, const uint16_t* z,
                                 const uint16_t* w, uint16_t* y);
cudaError_t launch_hc_lowrank_act(cudaStream_t s, const Qw4HcActParams& p, const uint16_t* d, uint16_t* a,
                                  const uint16_t* inj_raw, uint16_t* inj);
cudaError_t launch_hc_mix(cudaStream_t s, const Qw4HcMixParams& p, const uint16_t* nrm, const uint16_t* u,
                          uint16_t* out);
cudaError_t launch_hc_write(cudaStream_t s, const Qw4HcWriteParams& p, uint16_t* x, const uint16_t* y,
                            const uint16_t* inj);
cudaError_t launch_embed_hc_init(cudaStream_t s, const Qw4EmbedParams& p, const int32_t* ids, const uint16_t* embed,
                                 uint16_t* x);
cudaError_t launch_rope64(cudaStream_t s, const Qw4RopeParams& p, const uint16_t* x, const int32_t* pos,
                          const float* inv_freq, uint16_t* y);

// qw4_gdn_exact.cu
cudaError_t launch_gdn_conv(cudaStream_t s, const Qw4GdnConvParams& p, const uint16_t* mixed,
                            const uint16_t* state_in, const uint16_t* w, uint16_t* y, uint16_t* state_out,
                            uint8_t* tape, const uint32_t* cur_flags = nullptr, uint32_t cur_mask = 0u);
cudaError_t launch_ring_commit(cudaStream_t s, const Qw4RingCommitParams& p, const uint16_t* old_state,
                               const uint8_t* rows, uint16_t* new_state);
cudaError_t launch_gdn_gates(cudaStream_t s, const Qw4GdnGatesParams& p, const uint16_t* a, const uint16_t* b,
                             const uint16_t* a_log, const uint16_t* dt_bias, float* beta, float* g);
cudaError_t launch_gdn_recurrent(cudaStream_t s, const Qw4GdnParams& p, const uint16_t* qkv, const float* beta,
                                 const float* g, const float* state_in, float* state_out, uint16_t* out,
                                 uint8_t* tape, const uint32_t* cur_flags = nullptr, uint32_t cur_mask = 0u);
cudaError_t launch_gdn_replay(cudaStream_t s, const Qw4GdnParams& p, const uint8_t* tape, const float* state_in,
                              float* state_out);
cudaError_t launch_gdn_chunk(cudaStream_t s, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                             const float* g, float* work, const float* state_in, float* state_out, uint16_t* out);

// qw4_qsa_attn_exact.cu
cudaError_t launch_qsa_compress(cudaStream_t s, const Qw4QsaCompressParams& p, uint32_t n_groups,
                                const uint16_t* k_rows, const uint16_t* tail, const uint16_t* w,
                                const float* inv_freq, uint16_t* pool);
cudaError_t launch_qsa_tail_commit(cudaStream_t s, const Qw4QsaTailParams& p, const uint16_t* k_rows,
                                   uint16_t* tail);
cudaError_t launch_qsa_score(cudaStream_t s, const Qw4QsaScoreParams& p, const uint16_t* q, const uint16_t* pool,
                             float* scores);
cudaError_t launch_qsa_topk(cudaStream_t s, const Qw4QsaTopkParams& p, const float* scores, int32_t* sel,
                            uint32_t* sel_count);
cudaError_t launch_kv_append(cudaStream_t s, const Qw4KvAppendParams& p, const uint16_t* k, const uint16_t* v,
                             const int32_t* page_table, uint16_t* k_pool, uint16_t* v_pool);
cudaError_t launch_attn(cudaStream_t s, const Qw4AttnParams& p, bool reference, const uint16_t* q,
                        const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool,
                        const int32_t* page_table, const int32_t* sel, const uint32_t* sel_count, uint16_t* out);

// qw4_ple_exact.cu
cudaError_t launch_ple_ngram_ids(cudaStream_t s, const Qw4PleIdsParams& p, const int32_t* ids,
                                 const Qw4PleHashConsts* hc, uint32_t* row_ids);
cudaError_t launch_ple_gather(cudaStream_t s, const Qw4PleGatherParams& p, const uint8_t* table,
                              const uint32_t* row_ids, uint16_t* e);
cudaError_t launch_ple_gate(cudaStream_t s, const Qw4PleGateParams& p, const uint16_t* kn, const uint16_t* qn,
                            const uint16_t* v, uint16_t* g);
cudaError_t launch_ple_conv(cudaStream_t s, const Qw4PleConvParams& p, const uint16_t* gn, const uint16_t* ring_in,
                            const uint16_t* w, const uint16_t* gv, uint16_t* x, uint16_t* ple_out,
                            uint16_t* ring_out, const uint32_t* cur_flags = nullptr, uint32_t cur_mask = 0u);

} // namespace stator::qwen4::detail
