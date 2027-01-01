// src/models/qwen4/kernels/qw4_gdn_exact.cu — Qwen4 Gated DeltaNet (30 linear-attention layers), IEEE-strict
// (sm_121a). 1:1 port of Metal `shaders/qwen4/qw4_gdn.metal`.
//
// Contract §4:
//   conv (K = 4, tap 3 = current):  c = rA(sum_j w[ch, j] * mixed[t - 3 + j]);  y = rA(silu(c))
//   gates:  beta = rA(sigmoid(b));  g = -exp(float(A_log)) * softplus(float(a) + float(dt_bias))  (FP32)
//   norms:  qhat = l2norm(q) * 128^-0.5;  khat = l2norm(k);  l2norm(x) = x * rsqrt(sum x^2 + 1e-6)
//   recurrent (decode & every verify row):
//       S <- e^g S;  kv = S^T khat;  delta = (v - kv) * beta;  S <- S + khat (x) delta;  o = rA(S^T qhat)
//   v head j uses q/k head j / (Hv / Hk) (repeat_interleave).
//   commit-by-replay (§4.4.1): verify records (k, v, g, beta, mixed_qkv) for rows r <= R - 2 in a tape;
//       qw4_gdn_replay re-runs the SAME `qw4_gdn_update` / `qw4_gdn_load_k` device code on rows 0..j from the
//       committed state, so S^{(j)} is bit-identical to j + 1 sequential R = 1 decode steps (G1).
//   chunked WY/UT prefill (§4.5, C = 64 absolute grid): qw4_gdn_chunk_prep (per chunk, parallel) +
//       qw4_gdn_chunk_scan (sequential over chunks per (v head, 32-column slice)). The state is carried in FP32
//       only, so resuming at any multiple of 64 from a saved state is bitwise identical to a cold run.
//
// Recurrent thread mapping: one block of 128 threads (4 warps) per (v head j, 64-column d_v slice); thread
// (sgi, lane) owns 2 adjacent V columns S[sgi*32 .. sgi*32+31][slice*64 + lane*2 + {0, 1}] in registers
// (fully unrolled => no local memory; 256 B coalesced float2 streaming __ldcs / __stcs state IO when 8B-aligned,
// scalar __ldcs / __stcs fallback otherwise).
// Reductions over k are a per-thread fmaf chain over its 32 rows + a fixed 4-way sum over warps => identical for
// every R (rows-exact, 0-bit diff vs 1-column scalar reference). Multi-row verify iterates rows r = 0..R-1
// sequentially inside the kernel.
// state_in may alias state_out (each thread reads its own entries first and writes them last): no __restrict__.
//
// Tape row layout (bytes; Hk = 16, Hv = 32 gives 28,928 B/row/layer):
//   k BF16 [Hk*128] @ 0 | v BF16 [Hv*128] @ Hk*256 | g F32 [Hv] | beta F32 [Hv] | mixed_qkv BF16 [conv_dim]

#include "qw4_common.cuh"
#include "qw4_fp8row_dispatch.hpp"
#include "qw4_prefill_dispatch.hpp"

#include <cuda_fp8.h>

#include <atomic>
#include <cstdlib>
#include <string>

namespace stator::qwen4::detail {

inline constexpr float    kQw4L2Eps           = 1e-6f;
inline constexpr float    kQw4QScale          = 0.08838834764831845f; // 128^-0.5
inline constexpr uint32_t kQw4ConvTileRows    = 64u;
inline constexpr uint32_t kQw4ConvFastMinRows = 16u;

// Rollback toggle (re-read per host launcher call, never cached): STATOR_NO_V11_GDN_FAST=1 reverts v0.11.0 GDN opts.
inline bool qw4_gdn_fast_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V11_GDN_FAST");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// v0.18 rollback (re-read per launcher call, never cached): STATOR_NO_V18_GDN_REC_V2 set, non-empty and != "0" runs the
// untouched qw4_gdn_recurrent<8> (separate khat / qhat reductions).
inline bool qw4_gdn_rec_v2_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V18_GDN_REC_V2");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// v0.21 rollbacks (re-read per call, never cached): set, non-empty and not starting with '0' disables.
inline bool qw4_gdn_rec_norm_v21_disabled() noexcept {
    const char* v = std::getenv(fp8row::kGdnRecNormDisableEnv);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool qw4_gdn_norm_quant_v21_disabled() noexcept {
    const char* v = std::getenv(fp8row::kGdnNormQuantDisableEnv);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

std::atomic<uint64_t> g_v21_gdn_rec_norm_launches{0u};
std::atomic<uint64_t> g_v21_gdn_norm_quant_launches{0u};

__device__ __forceinline__ uint32_t qw4_tape_v_off(uint32_t hk) { return hk * QW4_GDN_DK * 2u; }
__device__ __forceinline__ uint32_t qw4_tape_g_off(uint32_t hk, uint32_t hv) {
    return qw4_tape_v_off(hk) + hv * QW4_GDN_DV * 2u;
}
__device__ __forceinline__ uint32_t qw4_tape_b_off(uint32_t hk, uint32_t hv) { return qw4_tape_g_off(hk, hv) + hv * 4u; }

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_conv. state_out must not alias state_in. Grid (ceil(C / 256), R) x 256. Any R (prefill uses it too).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_gdn_conv(const uint16_t* mixed, const uint16_t* state_in, const uint16_t* w, uint16_t* y, uint16_t* state_out, uint8_t* tape, Qw4GdnConvParams p,
                             const uint32_t* cur_flags, uint32_t cur_mask) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r  = blockIdx.y;
    const uint32_t C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    qw4_cursor_select(cur_flags, cur_mask, state_in, state_out);
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const int32_t src = int32_t(r) - 3 + int32_t(j);
        const float   v   = (src >= 0) ? qw4_bf2f(mixed[uint64_t(src) * p.x_stride + ch])
                                       : qw4_bf2f(state_in[uint64_t(3 + src) * C + ch]);
        acc = fmaf(qw4_bf2f(w[uint64_t(ch) * 4u + j]), v, acc);
    }
    y[uint64_t(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));

    if (r == 0u) {
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t idx = p.rows + i; // index into (state_in[0..3) ++ mixed[0..R))
            state_out[uint64_t(i) * C + ch] = (idx < 3u) ? state_in[uint64_t(idx) * C + ch]
                                                         : mixed[uint64_t(idx - 3u) * p.x_stride + ch];
        }
    }
    if (p.write_tape != 0u && r + 1u < p.rows) {
        uint16_t* t = reinterpret_cast<uint16_t*>(tape + uint64_t(r) * p.tape_row_bytes + p.tape_mixed_off);
        t[ch] = mixed[uint64_t(r) * p.x_stride + ch];
    }
}

// Row-tiled shift-register conv for rows >= 16: loads w[0..3] once per channel and slides a 3-element window.
// Grid (ceil(C / 256), ceil(rows / 64)) x 256. 0-bit identical to qw4_gdn_conv.
__global__ void qw4_gdn_conv_tiled(const uint16_t* mixed, const uint16_t* state_in, const uint16_t* w,
                                   uint16_t* y, uint16_t* state_out, uint8_t* tape, Qw4GdnConvParams p,
                                   const uint32_t* cur_flags, uint32_t cur_mask) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t C  = p.channels;
    if (ch >= C) {
        return;
    }
    const uint32_t r0 = blockIdx.y * kQw4ConvTileRows;
    if (r0 >= p.rows) {
        return;
    }
    const uint32_t r1 = qw4_minu(r0 + kQw4ConvTileRows, p.rows);
    qw4_cursor_select(cur_flags, cur_mask, state_in, state_out);

    float w0;
    float w1;
    float w2;
    float w3;
    if ((reinterpret_cast<uintptr_t>(w) & 7u) == 0u) {
        float wf[4];
        qw4_unpack4(*reinterpret_cast<const uint2*>(w + uint64_t(ch) * 4u), wf);
        w0 = wf[0];
        w1 = wf[1];
        w2 = wf[2];
        w3 = wf[3];
    } else {
        w0 = qw4_bf2f(w[uint64_t(ch) * 4u + 0u]);
        w1 = qw4_bf2f(w[uint64_t(ch) * 4u + 1u]);
        w2 = qw4_bf2f(w[uint64_t(ch) * 4u + 2u]);
        w3 = qw4_bf2f(w[uint64_t(ch) * 4u + 3u]);
    }

    auto load_prev = [&](int32_t src) -> uint16_t {
        return (src >= 0) ? mixed[uint64_t(src) * p.x_stride + ch]
                          : state_in[uint64_t(3 + src) * C + ch];
    };
    uint16_t b3 = load_prev(int32_t(r0) - 3);
    uint16_t b2 = load_prev(int32_t(r0) - 2);
    uint16_t b1 = load_prev(int32_t(r0) - 1);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t cur = mixed[uint64_t(r) * p.x_stride + ch];
        float          acc = fmaf(w0, qw4_bf2f(b3), 0.0f);
        acc                = fmaf(w1, qw4_bf2f(b2), acc);
        acc                = fmaf(w2, qw4_bf2f(b1), acc);
        acc                = fmaf(w3, qw4_bf2f(cur), acc);
        y[uint64_t(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));

        if (p.write_tape != 0u && r + 1u < p.rows) {
            uint16_t* t = reinterpret_cast<uint16_t*>(tape + uint64_t(r) * p.tape_row_bytes + p.tape_mixed_off);
            t[ch] = cur;
        }
        b3 = b2;
        b2 = b1;
        b1 = cur;
    }
    if (r1 == p.rows) {
        // p.rows >= 16 >= 3: last 3 pre-conv rows are mixed[rows-3 .. rows-1].
        state_out[uint64_t(0u) * C + ch] = b3;
        state_out[uint64_t(1u) * C + ch] = b2;
        state_out[uint64_t(2u) * C + ch] = b1;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.20.0 GDN prefill V2 (rollback STATOR_NO_V20_GDN_PREFILL_V2=1; IEEE-strict like the rest of this TU).
// (qw4_gdn_conv_tiled_v20 pruned back to V1 qw4_gdn_conv_tiled after -11% measured 32K regression.)
// ---------------------------------------------------------------------------------------------------------------

// qw4_gdn_rmsnorm_gated_v20: RMSNormGated (plain w, sigmoid gate, 3 BF16 roundings) for dim == 128, 8 (row, head)
// warps per 256-thread block (v0.2 qw4_rmsnorm_gated: one 32-thread block per (row, head) and 2 B strided loads).
// Each warp loads its x and z rows with ONE 16 B load per lane (lanes 0-15: x, 16-31: z) into SMEM, then every lane
// re-reads exactly its baseline elements c = lane + 32 k (k = 0..3), so the fmaf chain, xor-tree warp_sum, IEEE
// division by dim, rsqrtf and the per-element expression are the baseline's verbatim => 0-bit identical output. y is
// staged in SMEM and written with 16 B stores. Requires (checked by prefill_rmsnorm_gated): x / z / y / w 16 B aligned,
// row strides multiples of 8. Grid (ceil(heads / 8), rows) x 256.
__launch_bounds__(256)
__global__ void qw4_gdn_rmsnorm_gated_v20(const uint16_t* x, const uint16_t* z, const uint16_t* w, uint16_t* y,
                                          Qw4GatedNormParams p) {
    __shared__ __align__(16) uint16_t s_w[128];
    __shared__ __align__(16) uint16_t s_xz[8][2][128]; // [warp][x | z][c] (x half is reused for y)

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t half   = lane >> 4;
    const uint32_t l16    = lane & 15u;
    const uint32_t h      = blockIdx.x * 8u + warp;
    const uint32_t r      = blockIdx.y;
    const bool     active = h < p.heads;

    if (tid < 16u) {
        *reinterpret_cast<uint4*>(&s_w[tid * 8u]) = __ldg(reinterpret_cast<const uint4*>(w) + tid);
    }
    if (active) {
        const uint16_t* src = (half == 0u) ? x + uint64_t(r) * p.x_row_stride : z + uint64_t(r) * p.z_row_stride;
        *reinterpret_cast<uint4*>(&s_xz[warp][half][l16 * 8u]) =
            *reinterpret_cast<const uint4*>(src + uint64_t(h) * 128u + l16 * 8u);
    }
    __syncthreads();
    if (!active) {
        return; // warp-uniform; no barrier follows
    }

    float xv[4];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        xv[k] = qw4_bf2f(s_xz[warp][0][lane + 32u * k]);
        ss    = fmaf(xv[k], xv[k], ss);
    }
    ss             = qw4_warp_sum(ss);
    const float rs = rsqrtf(__fadd_rn(ss / float(p.dim), p.eps));
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t c = lane + 32u * k;
        const float    n = qw4_rA(__fmul_rn(xv[k], rs));
        const float    m = qw4_rA(__fmul_rn(qw4_bf2f(s_w[c]), n));
        s_xz[warp][0][c] = qw4_f2bf(__fmul_rn(m, qw4_sigmoid(qw4_bf2f(s_xz[warp][1][c])))); // own element only
    }
    __syncwarp();
    if (half == 0u) {
        *reinterpret_cast<uint4*>(y + uint64_t(r) * p.y_row_stride + uint64_t(h) * 128u + l16 * 8u) =
            *reinterpret_cast<const uint4*>(&s_xz[warp][0][l16 * 8u]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.21 qw4_gdn_rmsnorm_gated_fp8_v21 (rollback STATOR_NO_V21_GDN_NORM_QUANT=1; IEEE-strict).
// Single 256-thread (8-warp) CTA per row: each warp processes heads h = warp + 8 * iter (iter < kMaxIter),
// computing the EXACT qw4_gdn_rmsnorm_gated_v20 output (0-bit identical `y`), optionally writing `y` (elided when
// kYDiscard == true), caching 4 contiguous BF16 outputs per lane in registers (`uint2 y_reg[kMaxIter]`), reducing
// the full-row absmax across all 8 warps in SMEM (only 2 __syncthreads() per CTA), and emitting coalesced E4M3
// `x_fp8` + IEEE-strict `x_scale[r] = max(div.rn(bmax, 448.0f), 1e-30f)` (within <= 2 FP32 ULP on scale and
// <= 1 E4M3 code on boundary ties vs fast-math qw4_bf16_to_fp8_row). Static SMEM = 4,384 B; LOCAL: 0; REG <= 128.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t qw4_gdn_quant4_e4m3(const float* v, float inv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const float f0 = __fmul_rn(v[0], inv);
    const float f1 = __fmul_rn(v[1], inv);
    const float f2 = __fmul_rn(v[2], inv);
    const float f3 = __fmul_rn(v[3], inv);
    uint16_t    lo = 0u;
    uint16_t    hi = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(f2), "f"(f3));
    return uint32_t(lo) | (uint32_t(hi) << 16);
#else
    uint32_t o = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        o |= (static_cast<uint32_t>(__nv_cvt_float_to_fp8(__fmul_rn(v[j], inv), __NV_SATFINITE, __NV_E4M3)) & 0xFFu)
             << (8u * j);
    }
    return o;
#endif
}

template <uint32_t kMaxIter, bool kYDiscard>
__launch_bounds__(256, kMaxIter == 4u ? 4 : 3)
__global__ void qw4_gdn_rmsnorm_gated_fp8_v21(const uint16_t* x, const uint16_t* z, const uint16_t* w, uint16_t* y,
                                              uint8_t* x_fp8, float* x_scale, Qw4GatedNormParams p) {
    static_assert(kMaxIter == 4u || kMaxIter == 8u, "qw4_gdn_rmsnorm_gated_fp8_v21: kMaxIter must be 4 or 8");
    __shared__ __align__(16) uint16_t s_w[128];
    __shared__ __align__(16) uint16_t s_xz[8][2][128];
    __shared__ float                  s_amax[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4;
    const uint32_t l16  = lane & 15u;
    const uint32_t r    = blockIdx.x;

    if (tid < 16u) {
        *reinterpret_cast<uint4*>(&s_w[tid * 8u]) = __ldg(reinterpret_cast<const uint4*>(w) + tid);
    }
    __syncthreads();

    const uint16_t* x_row = x + uint64_t(r) * p.x_row_stride;
    const uint16_t* z_row = z + uint64_t(r) * p.z_row_stride;
    [[maybe_unused]] uint16_t* y_row = nullptr;
    if constexpr (!kYDiscard) {
        y_row = y + uint64_t(r) * p.y_row_stride;
    } else {
        (void)y;
    }

    uint2 y_reg[kMaxIter];
    float amax = 0.0f;

#pragma unroll
    for (uint32_t iter = 0u; iter < kMaxIter; ++iter) {
        y_reg[iter]      = make_uint2(0u, 0u);
        const uint32_t h = warp + 8u * iter;
        if (h < p.heads) { // warp-uniform
            const uint16_t* src = (half == 0u) ? x_row : z_row;
            *reinterpret_cast<uint4*>(&s_xz[warp][half][l16 * 8u]) =
                __ldcs(reinterpret_cast<const uint4*>(src + uint64_t(h) * 128u + l16 * 8u));
            __syncwarp();

            float xv[4];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                xv[k] = qw4_bf2f(s_xz[warp][0][lane + 32u * k]);
                ss    = fmaf(xv[k], xv[k], ss);
            }
            ss             = qw4_warp_sum(ss);
            const float rs = rsqrtf(__fadd_rn(ss / float(p.dim), p.eps));
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t c  = lane + 32u * k;
                const float    n  = qw4_rA(__fmul_rn(xv[k], rs));
                const float    m  = qw4_rA(__fmul_rn(qw4_bf2f(s_w[c]), n));
                const uint16_t yb = qw4_f2bf(__fmul_rn(m, qw4_sigmoid(qw4_bf2f(s_xz[warp][1][c]))));
                s_xz[warp][0][c]  = yb;
                amax              = fmaxf(amax, fabsf(qw4_bf2f(yb)));
            }
            __syncwarp();
            if constexpr (!kYDiscard) {
                if (half == 0u) {
                    __stcs(reinterpret_cast<uint4*>(y_row + uint64_t(h) * 128u + l16 * 8u),
                           *reinterpret_cast<const uint4*>(&s_xz[warp][0][l16 * 8u]));
                }
            }
            y_reg[iter] = *reinterpret_cast<const uint2*>(&s_xz[warp][0][lane * 4u]);
            __syncwarp(); // ensure y_reg load & optional y store complete before next iter writes s_xz[warp][0]
        }
    }

    amax = qw4_warp_max(amax);
    if (lane == 0u) {
        s_amax[warp] = amax;
    }
    __syncthreads();

    float bmax = s_amax[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        bmax = fmaxf(bmax, s_amax[i]);
    }
    const float scale = fmaxf(bmax / 448.0f, 1.0e-30f);
    if (tid == 0u) {
        x_scale[r] = scale;
    }
    const float inv     = __frcp_rn(scale);
    uint8_t*    dst_row = x_fp8 + uint64_t(r) * uint64_t(p.heads) * 128u;
    const bool  al4     = (reinterpret_cast<uintptr_t>(dst_row) & 3u) == 0u;

#pragma unroll
    for (uint32_t iter = 0u; iter < kMaxIter; ++iter) {
        const uint32_t h = warp + 8u * iter;
        if (h < p.heads) {
            float vf[4];
            qw4_unpack4(y_reg[iter], vf);
            const uint32_t q4 = qw4_gdn_quant4_e4m3(vf, inv);
            uint8_t*       dh = dst_row + uint64_t(h) * 128u + lane * 4u;
            if (al4) {
                __stcs(reinterpret_cast<uint32_t*>(dh), q4);
            } else {
                dh[0] = static_cast<uint8_t>(q4 & 0xFFu);
                dh[1] = static_cast<uint8_t>((q4 >> 8) & 0xFFu);
                dh[2] = static_cast<uint8_t>((q4 >> 16) & 0xFFu);
                dh[3] = static_cast<uint8_t>((q4 >> 24) & 0xFFu);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_ring_commit (GDN conv L = 3, PLE conv L = 9): new[i] = (old ++ rows[0..a))[a + i]
// new must not alias old. Grid (ceil(C / 256), L) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_ring_commit(const uint16_t* old_state, const uint8_t* rows, uint16_t* new_state, Qw4RingCommitParams p) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i  = blockIdx.y;
    if (ch >= p.channels || i >= p.lags) {
        return;
    }
    const uint32_t idx = p.accepted + i;
    uint16_t       v;
    if (idx < p.lags) {
        v = old_state[uint64_t(idx) * p.channels + ch];
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(rows + uint64_t(idx - p.lags) * p.src_row_bytes +
                                                                p.src_off_bytes);
        v = src[ch];
    }
    new_state[uint64_t(i) * p.channels + ch] = v;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_gates. Grid (ceil(Hv / 32), R) x 32.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_gdn_gates(const uint16_t* a, const uint16_t* b, const uint16_t* a_log, const uint16_t* dt_bias, float* beta, float* g, Qw4GdnGatesParams p) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (j >= p.hv || r >= p.rows) {
        return;
    }
    const float bv = qw4_bf2f(b[uint64_t(r) * p.b_stride + j]);
    beta[uint64_t(r) * p.hv + j] = qw4_rA(qw4_sigmoid(bv));
    const float av = qw4_bf2f(a[uint64_t(r) * p.a_stride + j]);
    const float u  = __fadd_rn(av, qw4_bf2f(dt_bias[j]));
    g[uint64_t(r) * p.hv + j] = __fmul_rn(-expf(qw4_bf2f(a_log[j])), qw4_softplus(u));
}

// Shared 2-column state update (decode, verify and replay run exactly this code):
//   S <- e^g S;  kv = sum_k S[k] khat[k];  delta = (v - kv) * beta;  S <- fmaf(khat, delta, S)
// Per-column arithmetic order is bit-identical across eager, replay, and batched decode for a given kWarps.
// Contains 2 block barriers: must be called by all kWarps * 32 threads.
template <uint32_t kWarps>
__device__ __forceinline__ void qw4_gdn_update2(float* S0, float* S1, const float* khat, uint32_t kb,
                                                float v0_val, float v1_val, float beta, float decay,
                                                float (*part)[64], uint32_t sgi, uint32_t lane) {
    constexpr uint32_t kK   = QW4_GDN_DK / kWarps;
    float              acc0 = 0.0f;
    float              acc1 = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kK; ++i) {
        const float kh = khat[kb + i];
        S0[i] = __fmul_rn(S0[i], decay);
        S1[i] = __fmul_rn(S1[i], decay);
        acc0  = fmaf(S0[i], kh, acc0);
        acc1  = fmaf(S1[i], kh, acc1);
    }
    part[sgi][lane]       = acc0;
    part[sgi][32u + lane] = acc1;
    __syncthreads();
    float kv0;
    float kv1;
    if constexpr (kWarps == 4u) {
        kv0 = __fadd_rn(__fadd_rn(__fadd_rn(part[0][lane], part[1][lane]), part[2][lane]), part[3][lane]);
        kv1 = __fadd_rn(__fadd_rn(__fadd_rn(part[0][32u + lane], part[1][32u + lane]), part[2][32u + lane]),
                        part[3][32u + lane]);
    } else {
        const float p01_0 = __fadd_rn(part[0][lane], part[1][lane]);
        const float p23_0 = __fadd_rn(part[2][lane], part[3][lane]);
        const float p45_0 = __fadd_rn(part[4][lane], part[5][lane]);
        const float p67_0 = __fadd_rn(part[6][lane], part[7][lane]);
        kv0               = __fadd_rn(__fadd_rn(p01_0, p23_0), __fadd_rn(p45_0, p67_0));
        const float p01_1 = __fadd_rn(part[0][32u + lane], part[1][32u + lane]);
        const float p23_1 = __fadd_rn(part[2][32u + lane], part[3][32u + lane]);
        const float p45_1 = __fadd_rn(part[4][32u + lane], part[5][32u + lane]);
        const float p67_1 = __fadd_rn(part[6][32u + lane], part[7][32u + lane]);
        kv1               = __fadd_rn(__fadd_rn(p01_1, p23_1), __fadd_rn(p45_1, p67_1));
    }
    __syncthreads();
    const float delta0 = __fmul_rn(__fsub_rn(v0_val, kv0), beta);
    const float delta1 = __fmul_rn(__fsub_rn(v1_val, kv1), beta);
#pragma unroll
    for (uint32_t i = 0u; i < kK; ++i) {
        const float kh = khat[kb + i];
        S0[i] = fmaf(kh, delta0, S0[i]);
        S1[i] = fmaf(kh, delta1, S1[i]);
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4_gdn_load_state2(const float* state_in, uint64_t sbase, uint32_t kb, uint32_t v0,
                                                    float* S0, float* S1) {
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    if ((reinterpret_cast<uintptr_t>(state_in) & 7u) == 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float2 sv =
                __ldcs(reinterpret_cast<const float2*>(state_in + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0));
            S0[i] = sv.x;
            S1[i] = sv.y;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            S0[i] = __ldcs(&state_in[off]);
            S1[i] = __ldcs(&state_in[off + 1u]);
        }
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4_gdn_store_state2(float* state_out, uint64_t sbase, uint32_t kb, uint32_t v0,
                                                     const float* S0, const float* S1) {
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    if ((reinterpret_cast<uintptr_t>(state_out) & 7u) == 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            __stcs(reinterpret_cast<float2*>(state_out + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0),
                   make_float2(S0[i], S1[i]));
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            __stcs(&state_out[off], S0[i]);
            __stcs(&state_out[off + 1u], S1[i]);
        }
    }
}

__device__ __forceinline__ void qw4_gdn_load_bf16_pair(const uint16_t* ptr, uint16_t& b0, uint16_t& b1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const uint32_t vp = *reinterpret_cast<const uint32_t*>(ptr);
        b0 = uint16_t(vp & 0xFFFFu);
        b1 = uint16_t(vp >> 16);
    } else {
        b0 = ptr[0];
        b1 = ptr[1];
    }
}

__device__ __forceinline__ void qw4_gdn_store_bf16_pair(uint16_t* ptr, uint16_t b0, uint16_t b1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<uint32_t*>(ptr) = uint32_t(b0) | (uint32_t(b1) << 16);
    } else {
        ptr[0] = b0;
        ptr[1] = b1;
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ float qw4_gdn_sum128(float sq, float* red, uint32_t sgi, uint32_t lane) {
    if constexpr (kWarps == 4u) {
        return qw4_block_sum128(sq, red, sgi, lane);
    } else {
        const float v = qw4_warp_sum(sq);
        if (lane == 0u && sgi < 4u) {
            red[sgi] = v;
        }
        __syncthreads();
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
        __syncthreads();
        return s;
    }
}

// khat (and qhat) for one row into shared memory. First 128 threads hold elements 0..127 (same reduction order for
// both kWarps=4 and kWarps=8). 2 block barriers.
template <uint32_t kWarps>
__device__ __forceinline__ void qw4_gdn_load_k(float kraw, float* khat, float* red, uint32_t tid, uint32_t sgi,
                                               uint32_t lane) {
    const float sq = (kWarps == 4u || tid < QW4_GDN_DK) ? __fmul_rn(kraw, kraw) : 0.0f;
    const float ss = qw4_gdn_sum128<kWarps>(sq, red, sgi, lane);
    if (kWarps == 4u || tid < QW4_GDN_DK) {
        khat[tid] = __fmul_rn(kraw, rsqrtf(__fadd_rn(ss, kQw4L2Eps)));
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4_gdn_load_q(float qraw, float* qhat, float* red, uint32_t tid, uint32_t sgi,
                                               uint32_t lane) {
    const float sq = (kWarps == 4u || tid < QW4_GDN_DK) ? __fmul_rn(qraw, qraw) : 0.0f;
    const float ss = qw4_gdn_sum128<kWarps>(sq, red, sgi, lane);
    if (kWarps == 4u || tid < QW4_GDN_DK) {
        qhat[tid] = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ss, kQw4L2Eps))), kQw4QScale);
    }
}

// v0.18 fused khat / qhat (kFused = true of qw4_gdn_recurrent<8>, rollback STATOR_NO_V18_GDN_REC_V2=1): the baseline
// qw4_gdn_load_k + qw4_gdn_load_q run two independent 128-element L2 reductions, each costing 2 block barriers (4 per
// row). Here warps 0..3 (the only ones holding elements; warps 4..7 skip the dead warp_sum work, warp-uniform) form BOTH
// per-warp qw4_warp_sum partials, publish them in red[0..3] (k) / red[4..7] (q), and ONE barrier later every element
// thread forms ss_k = ((r0 + r1) + r2) + r3, ss_q = ((r4 + r5) + r6) + r7 (the exact baseline add order) and writes
// khat / qhat with the exact baseline expressions. red is rewritten only after the >= 3 barriers of qw4_gdn_update2 /
// the row tail, so the baseline's trailing "red reuse" barrier is not needed. Saves 3 barriers per row, bit-identical.
__device__ __forceinline__ void qw4_gdn_load_kq_fused8(float kraw, float qraw, float* khat, float* qhat, float* red,
                                                       uint32_t tid, uint32_t sgi, uint32_t lane) {
    if (sgi < 4u) {
        const float sk = qw4_warp_sum(__fmul_rn(kraw, kraw));
        const float sq = qw4_warp_sum(__fmul_rn(qraw, qraw));
        if (lane == 0u) {
            red[sgi]       = sk;
            red[4u + sgi]  = sq;
        }
    }
    __syncthreads();
    if (tid < QW4_GDN_DK) {
        const float ssk = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
        const float ssq = __fadd_rn(__fadd_rn(__fadd_rn(red[4], red[5]), red[6]), red[7]);
        khat[tid]       = __fmul_rn(kraw, rsqrtf(__fadd_rn(ssk, kQw4L2Eps)));
        qhat[tid]       = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ssq, kQw4L2Eps))), kQw4QScale);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_recurrent. Grid (2, Hv) x (kWarps * 32). Each thread owns 2 adjacent V columns (v0, v0 + 1) across
// 128/kWarps K rows (64 V-cols per warp = 256-byte coalesced float2 streaming __ldcs / __stcs transactions).
// kFused (kWarps == 8 only): v0.18 fused khat / qhat normalisation (see qw4_gdn_load_kq_fused8); state / output / tape
// are bitwise identical to kFused = false.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kWarps, bool kFused = false>
__launch_bounds__(kWarps * 32u, kWarps == 8u ? 4 : 1)
__global__ void qw4_gdn_recurrent(const uint16_t* qkv, const float* beta, const float* g, const float* state_in, float* state_out, uint16_t* out, uint8_t* tape, Qw4GdnParams p,
                                  const uint32_t* cur_flags, uint32_t cur_mask) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_gdn_recurrent assumes DK == DV == 128");
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    static_assert(!kFused || kWarps == 8u, "kFused is only defined for kWarps == 8");
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    qw4_cursor_select(cur_flags, cur_mask, state_in, state_out);
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_q[QW4_GDN_DK];
    __shared__ float tg_red[kFused ? 8 : 4];
    __shared__ float tg_part[kWarps][64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t v0    = slice * 64u + lane * 2u;
    const uint32_t kb    = sgi * kK;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S0[kK];
    float S1[kK];
    qw4_gdn_load_state2<kWarps>(state_in, sbase, kb, v0, S0, S1);

    const uint32_t R = p.rows;
    for (uint32_t r = 0u; r < R; ++r) {
        const uint16_t* row   = qkv + uint64_t(r) * p.qkv_stride;
        const uint16_t  kbits = (kWarps == 4u || tid < QW4_GDN_DK) ? row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid] : 0u;
        const uint16_t  qbits = (kWarps == 4u || tid < QW4_GDN_DK) ? row[hk * QW4_GDN_DK + tid] : 0u;
        uint16_t        vbits0;
        uint16_t        vbits1;
        qw4_gdn_load_bf16_pair(row + 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v0, vbits0, vbits1);
        if constexpr (kFused) {
            qw4_gdn_load_kq_fused8(qw4_bf2f(kbits), qw4_bf2f(qbits), tg_k, tg_q, tg_red, tid, sgi, lane);
        } else {
            qw4_gdn_load_k<kWarps>(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
            qw4_gdn_load_q<kWarps>(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
        }
        __syncthreads();

        const float bt = beta[uint64_t(r) * p.hv + j];
        const float gt = g[uint64_t(r) * p.hv + j];
        qw4_gdn_update2<kWarps>(S0, S1, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, expf(gt), tg_part, sgi,
                                lane);

        if (p.write_out != 0u) { // block-uniform
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < kK; ++i) {
                const float qh = tg_q[kb + i];
                acc0 = fmaf(S0[i], qh, acc0);
                acc1 = fmaf(S1[i], qh, acc1);
            }
            tg_part[sgi][lane]       = acc0;
            tg_part[sgi][32u + lane] = acc1;
            __syncthreads();
            if (sgi == 0u) {
                float o0;
                float o1;
                if constexpr (kWarps == 4u) {
                    o0 = __fadd_rn(__fadd_rn(__fadd_rn(tg_part[0][lane], tg_part[1][lane]), tg_part[2][lane]),
                                   tg_part[3][lane]);
                    o1 = __fadd_rn(
                        __fadd_rn(__fadd_rn(tg_part[0][32u + lane], tg_part[1][32u + lane]), tg_part[2][32u + lane]),
                        tg_part[3][32u + lane]);
                } else {
                    const float p01_0 = __fadd_rn(tg_part[0][lane], tg_part[1][lane]);
                    const float p23_0 = __fadd_rn(tg_part[2][lane], tg_part[3][lane]);
                    const float p45_0 = __fadd_rn(tg_part[4][lane], tg_part[5][lane]);
                    const float p67_0 = __fadd_rn(tg_part[6][lane], tg_part[7][lane]);
                    o0                = __fadd_rn(__fadd_rn(p01_0, p23_0), __fadd_rn(p45_0, p67_0));
                    const float p01_1 = __fadd_rn(tg_part[0][32u + lane], tg_part[1][32u + lane]);
                    const float p23_1 = __fadd_rn(tg_part[2][32u + lane], tg_part[3][32u + lane]);
                    const float p45_1 = __fadd_rn(tg_part[4][32u + lane], tg_part[5][32u + lane]);
                    const float p67_1 = __fadd_rn(tg_part[6][32u + lane], tg_part[7][32u + lane]);
                    o1                = __fadd_rn(__fadd_rn(p01_1, p23_1), __fadd_rn(p45_1, p67_1));
                }
                uint16_t* dst = out + (uint64_t(r) * p.hv + j) * QW4_GDN_DV + v0;
                qw4_gdn_store_bf16_pair(dst, qw4_f2bf(o0), qw4_f2bf(o1));
            }
        }
        if (p.write_tape != 0u && r + 1u < R) {
            uint8_t* trow = tape + uint64_t(r) * p.tape_row_bytes;
            if (sgi == 0u) {
                uint16_t* tv = reinterpret_cast<uint16_t*>(trow + qw4_tape_v_off(p.hk)) + j * QW4_GDN_DV + v0;
                qw4_gdn_store_bf16_pair(tv, vbits0, vbits1);
                if ((j % grp) == 0u) {
                    uint16_t k0;
                    uint16_t k1;
                    qw4_gdn_load_bf16_pair(row + p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + v0, k0, k1);
                    uint16_t* tk = reinterpret_cast<uint16_t*>(trow) + hk * QW4_GDN_DK + v0;
                    qw4_gdn_store_bf16_pair(tk, k0, k1);
                }
            }
            if (slice == 0u && tid == 0u) {
                reinterpret_cast<float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j] = gt;
                reinterpret_cast<float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j] = bt;
            }
        }
        if (r + 1u < R) {
            __syncthreads();
        }
    }
    qw4_gdn_store_state2<kWarps>(state_out, sbase, kb, v0, S0, S1);
}

// ---------------------------------------------------------------------------------------------------------------
// v0.21 qw4_gdn_recurrent_norm_v21 (rollback STATOR_NO_V21_GDN_REC_NORM=1; IEEE-strict).
// Grid (1, Hv) x 512 (16 warps = both 64-col V slices of head j in one CTA). Eliminates the sc.gout DRAM round-trip
// and the standalone qw4_rmsnorm_gated launch across all 30 GDN layers while preserving 0-bit identity to
// qw4_gdn_recurrent<8, true> + qw4_rmsnorm_gated (state_out, tape, norm_out, and optional raw_out):
//   * Each slice (warps 0..7 and 8..15) keeps the EXACT S0[16], S1[16] ownership, fmaf chain, and 8-way pairwise
//     reduction order of qw4_gdn_recurrent<8, true> (and qw4_gdn_replay<8>), so G1 T=0 replay parity stays 0-bit.
//   * khat / qhat are computed ONCE per head (shared by both slices); z is double-buffered in SMEM (`tg_z[2][128]`)
//     and overlapped with the state update; warp 0 runs the exact qw4_rmsnorm_gated sequence on `tg_out[0..127]`.
//   * Static SMEM = 10,272 B; __launch_bounds__(512, 1) => LOCAL: 0, REG <= 128.
// ---------------------------------------------------------------------------------------------------------------
struct Qw4GdnRecNormV21Params {
    uint32_t rows;
    uint32_t hv;
    uint32_t hk;
    uint32_t qkv_stride;
    uint32_t z_row_stride;
    uint32_t y_row_stride;
    uint32_t write_tape;
    uint32_t tape_row_bytes;
    float    norm_eps;
    uint32_t _pad0;
};

template <bool kWriteRawOut>
__launch_bounds__(512, 1)
__global__ void qw4_gdn_recurrent_norm_v21(const uint16_t* qkv, const float* beta, const float* g,
                                           const float* state_in, float* state_out, const uint16_t* z,
                                           const uint16_t* norm_w, uint16_t* norm_out, uint16_t* raw_out, uint8_t* tape,
                                           Qw4GdnRecNormV21Params p, const uint32_t* cur_flags, uint32_t cur_mask) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_gdn_recurrent_norm_v21 assumes DK == DV == 128");
    constexpr uint32_t kK = QW4_GDN_DK / 8u; // 16
    qw4_cursor_select(cur_flags, cur_mask, state_in, state_out);

    __shared__ float                  tg_k[QW4_GDN_DK];
    __shared__ float                  tg_q[QW4_GDN_DK];
    __shared__ float                  tg_red[8];
    __shared__ float                  tg_part[2][8][64];
    __shared__ float                  tg_part_o[2][8][64];
    __shared__ __align__(16) uint16_t tg_w[QW4_GDN_DV];
    __shared__ __align__(16) uint16_t tg_out[QW4_GDN_DV];
    __shared__ __align__(16) uint16_t tg_z[2][QW4_GDN_DV];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;           // 0..15
    const uint32_t lane  = tid & 31u;          // 0..31
    const uint32_t slice = sgi >> 3;           // 0..1
    const uint32_t ws    = sgi & 7u;           // 0..7 within slice
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t v0    = slice * 64u + lane * 2u;
    const uint32_t kb    = ws * kK;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    // Preload norm_w[0..127] once (visible to warp 0 after row 0's Barrier A..E).
    if ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) {
        if (tid < 16u) {
            *reinterpret_cast<uint4*>(&tg_w[tid * 8u]) = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
        }
    } else {
        if (tid < QW4_GDN_DV) {
            tg_w[tid] = __ldg(norm_w + tid);
        }
    }

    float S0[kK];
    float S1[kK];
    qw4_gdn_load_state2<8u>(state_in, sbase, kb, v0, S0, S1);

    const bool     z_vec16 = ((reinterpret_cast<uintptr_t>(z) & 15u) == 0u) && ((p.z_row_stride & 7u) == 0u);
    const bool     y_vec16 = ((reinterpret_cast<uintptr_t>(norm_out) & 15u) == 0u) && ((p.y_row_stride & 7u) == 0u);
    const uint32_t R       = p.rows;

    if constexpr (!kWriteRawOut) {
        (void)raw_out;
    }

    for (uint32_t r = 0u; r < R; ++r) {
        const uint16_t* row = qkv + uint64_t(r) * p.qkv_stride;

        // Step 1: warps 0..3 form khat/qhat L2 partials; warp 4 (or warps 4..7) stage z[r, j, :] into tg_z[r & 1].
        float kraw = 0.0f;
        float qraw = 0.0f;
        if (sgi < 4u) {
            kraw = qw4_bf2f(row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid]);
            qraw = qw4_bf2f(row[hk * QW4_GDN_DK + tid]);
            const float sk = qw4_warp_sum(__fmul_rn(kraw, kraw));
            const float sq = qw4_warp_sum(__fmul_rn(qraw, qraw));
            if (lane == 0u) {
                tg_red[sgi]      = sk;
                tg_red[4u + sgi] = sq;
            }
        } else {
            const uint16_t* zr_g = z + uint64_t(r) * p.z_row_stride + uint64_t(j) * QW4_GDN_DV;
            if (z_vec16) {
                if (sgi == 4u && lane < 16u) {
                    *reinterpret_cast<uint4*>(&tg_z[r & 1u][lane * 8u]) =
                        *reinterpret_cast<const uint4*>(zr_g + lane * 8u);
                }
            } else if (sgi < 8u) {
                tg_z[r & 1u][tid - 128u] = zr_g[tid - 128u];
            }
        }
        uint16_t vbits0;
        uint16_t vbits1;
        qw4_gdn_load_bf16_pair(row + 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v0, vbits0, vbits1);
        __syncthreads(); // Barrier A: tg_red ready

        if (tid < QW4_GDN_DK) {
            const float ssk = __fadd_rn(__fadd_rn(__fadd_rn(tg_red[0], tg_red[1]), tg_red[2]), tg_red[3]);
            const float ssq = __fadd_rn(__fadd_rn(__fadd_rn(tg_red[4], tg_red[5]), tg_red[6]), tg_red[7]);
            tg_k[tid]       = __fmul_rn(kraw, rsqrtf(__fadd_rn(ssk, kQw4L2Eps)));
            tg_q[tid]       = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ssq, kQw4L2Eps))), kQw4QScale);
        }
        __syncthreads(); // Barrier B: tg_k, tg_q, tg_z[r & 1] ready

        // Step 2: S <- e^g S; kv = S^T khat (exact 8-warp pairwise tree of qw4_gdn_update2<8>).
        const float bt    = beta[uint64_t(r) * p.hv + j];
        const float gt    = g[uint64_t(r) * p.hv + j];
        const float decay = expf(gt);
        float       acc0  = 0.0f;
        float       acc1  = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float kh = tg_k[kb + i];
            S0[i]          = __fmul_rn(S0[i], decay);
            S1[i]          = __fmul_rn(S1[i], decay);
            acc0           = fmaf(S0[i], kh, acc0);
            acc1           = fmaf(S1[i], kh, acc1);
        }
        tg_part[slice][ws][lane]       = acc0;
        tg_part[slice][ws][32u + lane] = acc1;
        __syncthreads(); // Barrier C: tg_part ready

        const float p01_0 = __fadd_rn(tg_part[slice][0][lane], tg_part[slice][1][lane]);
        const float p23_0 = __fadd_rn(tg_part[slice][2][lane], tg_part[slice][3][lane]);
        const float p45_0 = __fadd_rn(tg_part[slice][4][lane], tg_part[slice][5][lane]);
        const float p67_0 = __fadd_rn(tg_part[slice][6][lane], tg_part[slice][7][lane]);
        const float kv0   = __fadd_rn(__fadd_rn(p01_0, p23_0), __fadd_rn(p45_0, p67_0));
        const float p01_1 = __fadd_rn(tg_part[slice][0][32u + lane], tg_part[slice][1][32u + lane]);
        const float p23_1 = __fadd_rn(tg_part[slice][2][32u + lane], tg_part[slice][3][32u + lane]);
        const float p45_1 = __fadd_rn(tg_part[slice][4][32u + lane], tg_part[slice][5][32u + lane]);
        const float p67_1 = __fadd_rn(tg_part[slice][6][32u + lane], tg_part[slice][7][32u + lane]);
        const float kv1   = __fadd_rn(__fadd_rn(p01_1, p23_1), __fadd_rn(p45_1, p67_1));

        // Step 3: S <- S + khat (x) delta, fused with o = S^T qhat accumulation into tg_part_o.
        const float delta0 = __fmul_rn(__fsub_rn(qw4_bf2f(vbits0), kv0), bt);
        const float delta1 = __fmul_rn(__fsub_rn(qw4_bf2f(vbits1), kv1), bt);
        float       o_acc0 = 0.0f;
        float       o_acc1 = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float kh = tg_k[kb + i];
            const float qh = tg_q[kb + i];
            S0[i]          = fmaf(kh, delta0, S0[i]);
            S1[i]          = fmaf(kh, delta1, S1[i]);
            o_acc0         = fmaf(S0[i], qh, o_acc0);
            o_acc1         = fmaf(S1[i], qh, o_acc1);
        }
        tg_part_o[slice][ws][lane]       = o_acc0;
        tg_part_o[slice][ws][32u + lane] = o_acc1;
        __syncthreads(); // Barrier D: tg_part_o ready (tg_k, tg_q, tg_part dead for row r)

        // Step 4: warps 0 & 8 reduce o into tg_out[0..127] (+ optional raw_out & tape).
        if (ws == 0u) {
            const float o01_0 = __fadd_rn(tg_part_o[slice][0][lane], tg_part_o[slice][1][lane]);
            const float o23_0 = __fadd_rn(tg_part_o[slice][2][lane], tg_part_o[slice][3][lane]);
            const float o45_0 = __fadd_rn(tg_part_o[slice][4][lane], tg_part_o[slice][5][lane]);
            const float o67_0 = __fadd_rn(tg_part_o[slice][6][lane], tg_part_o[slice][7][lane]);
            const float o0    = __fadd_rn(__fadd_rn(o01_0, o23_0), __fadd_rn(o45_0, o67_0));
            const float o01_1 = __fadd_rn(tg_part_o[slice][0][32u + lane], tg_part_o[slice][1][32u + lane]);
            const float o23_1 = __fadd_rn(tg_part_o[slice][2][32u + lane], tg_part_o[slice][3][32u + lane]);
            const float o45_1 = __fadd_rn(tg_part_o[slice][4][32u + lane], tg_part_o[slice][5][32u + lane]);
            const float o67_1 = __fadd_rn(tg_part_o[slice][6][32u + lane], tg_part_o[slice][7][32u + lane]);
            const float o1    = __fadd_rn(__fadd_rn(o01_1, o23_1), __fadd_rn(o45_1, o67_1));

            const uint16_t ob0 = qw4_f2bf(o0);
            const uint16_t ob1 = qw4_f2bf(o1);
            tg_out[v0]         = ob0;
            tg_out[v0 + 1u]    = ob1;
            if constexpr (kWriteRawOut) {
                uint16_t* dst = raw_out + (uint64_t(r) * p.hv + j) * QW4_GDN_DV + v0;
                qw4_gdn_store_bf16_pair(dst, ob0, ob1);
            }
            if (p.write_tape != 0u && r + 1u < R) {
                uint8_t*  trow = tape + uint64_t(r) * p.tape_row_bytes;
                uint16_t* tv   = reinterpret_cast<uint16_t*>(trow + qw4_tape_v_off(p.hk)) + j * QW4_GDN_DV + v0;
                qw4_gdn_store_bf16_pair(tv, vbits0, vbits1);
                if ((j % grp) == 0u) {
                    uint16_t k0;
                    uint16_t k1;
                    qw4_gdn_load_bf16_pair(row + p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + v0, k0, k1);
                    uint16_t* tk = reinterpret_cast<uint16_t*>(trow) + hk * QW4_GDN_DK + v0;
                    qw4_gdn_store_bf16_pair(tk, k0, k1);
                }
            }
        }
        if (p.write_tape != 0u && r + 1u < R && tid == 0u) {
            uint8_t* trow = tape + uint64_t(r) * p.tape_row_bytes;
            reinterpret_cast<float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j] = gt;
            reinterpret_cast<float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j] = bt;
        }
        __syncthreads(); // Barrier E: tg_out[0..127] ready (tg_part_o dead for row r)

        // Step 5: warp 0 runs exact qw4_rmsnorm_gated on tg_out[0..127] using tg_w & tg_z[r & 1].
        // On R == 1 (or final row), warps 1..15 immediately overlap state_out DRAM stores while warp 0 finishes norm.
        if (sgi == 0u) {
            float xv[4];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                xv[k] = qw4_bf2f(tg_out[lane + 32u * k]);
                ss    = fmaf(xv[k], xv[k], ss);
            }
            ss                   = qw4_warp_sum(ss);
            const float     rs   = rsqrtf(__fadd_rn(ss / float(QW4_GDN_DV), p.norm_eps));
            const uint16_t* zr_s = tg_z[r & 1u];
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t c = lane + 32u * k;
                const float    n = qw4_rA(__fmul_rn(xv[k], rs));
                const float    m = qw4_rA(__fmul_rn(qw4_bf2f(tg_w[c]), n));
                tg_out[c]        = qw4_f2bf(__fmul_rn(m, qw4_sigmoid(qw4_bf2f(zr_s[c]))));
            }
            __syncwarp();
            uint16_t* yr = norm_out + uint64_t(r) * p.y_row_stride + uint64_t(j) * QW4_GDN_DV;
            if (y_vec16) {
                if (lane < 16u) {
                    *reinterpret_cast<uint4*>(yr + lane * 8u) = *reinterpret_cast<const uint4*>(&tg_out[lane * 8u]);
                }
            } else {
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t c = lane + 32u * k;
                    yr[c]            = tg_out[c];
                }
            }
        }
    }
    qw4_gdn_store_state2<8u>(state_out, sbase, kb, v0, S0, S1);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_replay: S^{(j)} from the committed state by replaying tape rows 0..rows-1 (no outputs).
// Grid (2, Hv) x (kWarps * 32).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kWarps>
__launch_bounds__(kWarps * 32u, kWarps == 8u ? 3 : 1)
__global__ void qw4_gdn_replay(const uint8_t* tape, const float* state_in, float* state_out, Qw4GdnParams p) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_gdn_replay assumes DK == DV == 128");
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_red[4];
    __shared__ float tg_part[kWarps][64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t hk    = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t v0    = slice * 64u + lane * 2u;
    const uint32_t kb    = sgi * kK;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S0[kK];
    float S1[kK];
    qw4_gdn_load_state2<kWarps>(state_in, sbase, kb, v0, S0, S1);

    for (uint32_t r = 0u; r < p.rows; ++r) {
        const uint8_t* trow  = tape + uint64_t(r) * p.tape_row_bytes;
        const uint16_t kbits = (kWarps == 4u || tid < QW4_GDN_DK) ? reinterpret_cast<const uint16_t*>(trow)[hk * QW4_GDN_DK + tid] : 0u;
        uint16_t       vbits0;
        uint16_t       vbits1;
        qw4_gdn_load_bf16_pair(reinterpret_cast<const uint16_t*>(trow + qw4_tape_v_off(p.hk)) + j * QW4_GDN_DV + v0,
                               vbits0, vbits1);
        const float gt = reinterpret_cast<const float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j];
        const float bt = reinterpret_cast<const float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j];
        qw4_gdn_load_k<kWarps>(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        __syncthreads();
        qw4_gdn_update2<kWarps>(S0, S1, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, expf(gt), tg_part, sgi,
                                lane);
        if (r + 1u < p.rows) {
            __syncthreads();
        }
    }
    qw4_gdn_store_state2<kWarps>(state_out, sbase, kb, v0, S0, S1);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_chunk_prep: per (chunk c, v head j) WY/UT quantities into `work` (QW4_GDN_WORK_* layout).
// Grid (n_chunks, Hv) x 128. Padded rows (t >= tokens) use q = k = v = 0, g = beta = 0.
// ---------------------------------------------------------------------------------------------------------------
template <bool kFast>
__global__ void qw4_gdn_chunk_prep(const uint16_t* qkv, const float* beta, const float* g, float* work, Qw4GdnChunkParams p) {
    __shared__ float tg_L[QW4_GDN_CHUNK][QW4_GDN_CHUNK];
    __shared__ union {
        struct {
            float khat[32][QW4_GDN_CHUNK + 1u];
            float qhat[32][QW4_GDN_CHUNK + 1u];
        } kq;
        float L_old[QW4_GDN_CHUNK][QW4_GDN_CHUNK];
        struct {
            float vb[QW4_GDN_CHUNK][33];
            float kbv[QW4_GDN_CHUNK][33];
        } uw;
    } tg_smem;
    __shared__ float tg_gamma[QW4_GDN_CHUNK];
    __shared__ float tg_beta[QW4_GDN_CHUNK];
    __shared__ float tg_beta_exp_gamma[QW4_GDN_CHUNK];

    const uint32_t tid            = threadIdx.x;
    const uint32_t sgi            = tid >> 5;
    const uint32_t lane           = tid & 31u;
    const uint32_t c              = blockIdx.x;
    const uint32_t j              = blockIdx.y;
    const uint32_t hk             = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t C              = QW4_GDN_CHUNK;
    float*         wk             = work + (uint64_t(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
    float*         khat           = wk + QW4_GDN_WORK_KHAT;
    float*         qhat           = wk + QW4_GDN_WORK_QHAT;
    float*         U              = wk + QW4_GDN_WORK_U;
    float*         W              = wk + QW4_GDN_WORK_W;
    float*         Aqk            = wk + QW4_GDN_WORK_AQK;
    float*         gam            = wk + QW4_GDN_WORK_GAMMA;
    const uint32_t kofs           = p.hk * QW4_GDN_DK + hk * QW4_GDN_DK;
    const uint32_t qofs           = hk * QW4_GDN_DK;
    const uint32_t vofs           = 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;
    const bool     qkv_aligned8   = ((reinterpret_cast<uintptr_t>(qkv) & 7u) == 0u) && ((p.qkv_stride & 3u) == 0u);
    const bool     work_aligned16 = (reinterpret_cast<uintptr_t>(work) & 15u) == 0u;

    // 1. Load beta / g, compute cumulative gamma and precompute beta * exp(gamma) once per chunk.
    if (tid < C) {
        const uint32_t t = c * C + tid;
        tg_beta[tid]     = (t < p.tokens) ? beta[uint64_t(t) * p.hv + j] : 0.0f;
        tg_gamma[tid]    = (t < p.tokens) ? g[uint64_t(t) * p.hv + j] : 0.0f;
    }
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < C; ++i) {
            acc         = __fadd_rn(acc, tg_gamma[i]);
            tg_gamma[i] = acc;
            gam[i]      = acc;
        }
    }
    __syncthreads();
    if (tid < C) {
        tg_beta_exp_gamma[tid] = __fmul_rn(tg_beta[tid], expf(tg_gamma[tid]));
    }

    // 2. Coalesced k/q L2 norm + khat / qhat stores (4 warps x 32 lanes, 4 dims per lane).
    for (uint32_t i = sgi; i < C; i += 4u) {
        const uint32_t t = c * C + i;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (t < p.tokens) {
            const uint16_t* rowp = qkv + uint64_t(t) * p.qkv_stride;
            float           kf[4];
            float           qf[4];
            if (qkv_aligned8) {
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + kofs + lane * 4u), kf);
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + qofs + lane * 4u), qf);
            } else {
                for (uint32_t z = 0u; z < 4u; ++z) {
                    kf[z] = qw4_bf2f(rowp[kofs + lane * 4u + z]);
                    qf[z] = qw4_bf2f(rowp[qofs + lane * 4u + z]);
                }
            }
            const float ssk = qw4_warp_sum(
                fmaf(kf[3], kf[3], fmaf(kf[2], kf[2], fmaf(kf[1], kf[1], fmaf(kf[0], kf[0], 0.0f)))));
            const float ssq = qw4_warp_sum(
                fmaf(qf[3], qf[3], fmaf(qf[2], qf[2], fmaf(qf[1], qf[1], fmaf(qf[0], qf[0], 0.0f)))));
            const float rsk = rsqrtf(__fadd_rn(ssk, kQw4L2Eps));
            const float rsq = rsqrtf(__fadd_rn(ssq, kQw4L2Eps));
            k0 = __fmul_rn(kf[0], rsk);
            k1 = __fmul_rn(kf[1], rsk);
            k2 = __fmul_rn(kf[2], rsk);
            k3 = __fmul_rn(kf[3], rsk);
            q0 = __fmul_rn(__fmul_rn(qf[0], rsq), kQw4QScale);
            q1 = __fmul_rn(__fmul_rn(qf[1], rsq), kQw4QScale);
            q2 = __fmul_rn(__fmul_rn(qf[2], rsq), kQw4QScale);
            q3 = __fmul_rn(__fmul_rn(qf[3], rsq), kQw4QScale);
        }
        if (work_aligned16) {
            *reinterpret_cast<float4*>(&khat[i * QW4_GDN_DK + lane * 4u]) = make_float4(k0, k1, k2, k3);
            *reinterpret_cast<float4*>(&qhat[i * QW4_GDN_DK + lane * 4u]) = make_float4(q0, q1, q2, q3);
        } else {
            khat[i * QW4_GDN_DK + lane * 4u + 0u] = k0;
            khat[i * QW4_GDN_DK + lane * 4u + 1u] = k1;
            khat[i * QW4_GDN_DK + lane * 4u + 2u] = k2;
            khat[i * QW4_GDN_DK + lane * 4u + 3u] = k3;
            qhat[i * QW4_GDN_DK + lane * 4u + 0u] = q0;
            qhat[i * QW4_GDN_DK + lane * 4u + 1u] = q1;
            qhat[i * QW4_GDN_DK + lane * 4u + 2u] = q2;
            qhat[i * QW4_GDN_DK + lane * 4u + 3u] = q3;
        }
    }
    __syncthreads(); // makes tg_exp_gamma/tg_beta_exp_gamma and global khat/qhat writes visible block-wide

    // 3. L = -strictlower((beta_i khat_i . khat_j) * exp(gamma_i - gamma_j)); Aqk = (qhat_i . khat_j) Gamma_ij.
    // Tile d in 32-col slices into shared memory so khat / qhat are each read once from global memory.
    float dk0[16], dq0[16];
    float dk1[8], dq1[8];
#pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        dk0[r] = 0.0f;
        dq0[r] = 0.0f;
    }
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        dk1[r] = 0.0f;
        dq1[r] = 0.0f;
    }

    for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 32u) {
        for (uint32_t p4 = 0u; p4 < 4u; ++p4) {
            const uint32_t e    = tid + p4 * 128u;
            const uint32_t row  = e >> 3;
            const uint32_t col4 = e & 7u;
            const uint32_t d    = d0 + col4 * 4u;
            float4         kv, qv;
            if (work_aligned16) {
                kv = *reinterpret_cast<const float4*>(&khat[row * QW4_GDN_DK + d]);
                qv = *reinterpret_cast<const float4*>(&qhat[row * QW4_GDN_DK + d]);
            } else {
                kv = make_float4(khat[row * QW4_GDN_DK + d + 0u], khat[row * QW4_GDN_DK + d + 1u],
                                 khat[row * QW4_GDN_DK + d + 2u], khat[row * QW4_GDN_DK + d + 3u]);
                qv = make_float4(qhat[row * QW4_GDN_DK + d + 0u], qhat[row * QW4_GDN_DK + d + 1u],
                                 qhat[row * QW4_GDN_DK + d + 2u], qhat[row * QW4_GDN_DK + d + 3u]);
            }
            tg_smem.kq.khat[col4 * 4u + 0u][row] = kv.x;
            tg_smem.kq.khat[col4 * 4u + 1u][row] = kv.y;
            tg_smem.kq.khat[col4 * 4u + 2u][row] = kv.z;
            tg_smem.kq.khat[col4 * 4u + 3u][row] = kv.w;
            tg_smem.kq.qhat[col4 * 4u + 0u][row] = qv.x;
            tg_smem.kq.qhat[col4 * 4u + 1u][row] = qv.y;
            tg_smem.kq.qhat[col4 * 4u + 2u][row] = qv.z;
            tg_smem.kq.qhat[col4 * 4u + 3u][row] = qv.w;
        }
        __syncthreads();

        for (uint32_t dd = 0u; dd < 32u; ++dd) {
            const float kj0 = tg_smem.kq.khat[dd][lane];
            const float kj1 = tg_smem.kq.khat[dd][lane + 32u];
#pragma unroll
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t i  = sgi + r * 4u;
                const float    ki = tg_smem.kq.khat[dd][i];
                const float    qi = tg_smem.kq.qhat[dd][i];
                dk0[r] = fmaf(ki, kj0, dk0[r]);
                dq0[r] = fmaf(qi, kj0, dq0[r]);
                if (r >= 8u) {
                    dk1[r - 8u] = fmaf(ki, kj1, dk1[r - 8u]);
                    dq1[r - 8u] = fmaf(qi, kj1, dq1[r - 8u]);
                }
            }
        }
        __syncthreads();
    }

    const float g_j0 = tg_gamma[lane];
    const float g_j1 = tg_gamma[lane + 32u];
#pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t i   = sgi + r * 4u;
        const float    gi  = tg_gamma[i];
        const float    bi  = tg_beta[i];
        float          lv0 = 0.0f;
        float          av0 = 0.0f;
        if (lane <= i) {
            const float dec = expf(__fsub_rn(gi, g_j0));
            av0             = __fmul_rn(dq0[r], dec);
            if (lane < i) {
                lv0 = -__fmul_rn(__fmul_rn(dk0[r], bi), dec);
            }
        }
        float lv1 = 0.0f;
        float av1 = 0.0f;
        if (r >= 8u && (lane + 32u) <= i) {
            const float dec = expf(__fsub_rn(gi, g_j1));
            av1             = __fmul_rn(dq1[r - 8u], dec);
            if ((lane + 32u) < i) {
                lv1 = -__fmul_rn(__fmul_rn(dk1[r - 8u], bi), dec);
            }
        }
        if constexpr (kFast) {
            tg_smem.L_old[i][lane]       = lv0;
            tg_smem.L_old[i][lane + 32u] = lv1;
        } else {
            tg_L[i][lane]       = lv0;
            tg_L[i][lane + 32u] = lv1;
        }
        Aqk[i * C + lane]       = av0;
        Aqk[i * C + lane + 32u] = av1;
    }
    __syncthreads();

    // 4. Forward substitution: row i += row_i(old) . L[:i, :i]  (rows < i are final).
    if constexpr (kFast) {
        // L_old is read-only; tg_L writes only row i per step, so i = 1..31 runs lockstep in warp 0 (__syncwarp)
        // and i = 32..63 needs only 1 __syncthreads() per step (33 block barriers vs 126).
        if (sgi == 0u) {
            for (uint32_t i = 1u; i < 32u; ++i) {
                if (lane < i) {
                    float nv = tg_smem.L_old[i][lane];
#pragma unroll 4
                    for (uint32_t m = lane + 1u; m < i; ++m) {
                        nv = fmaf(tg_smem.L_old[i][m], tg_L[m][lane], nv);
                    }
                    tg_L[i][lane] = nv;
                }
                __syncwarp();
            }
        }
        __syncthreads();
        for (uint32_t i = 32u; i < C; ++i) {
            if (tid < i) {
                float nv = tg_smem.L_old[i][tid];
#pragma unroll 4
                for (uint32_t m = tid + 1u; m < i; ++m) {
                    nv = fmaf(tg_smem.L_old[i][m], tg_L[m][tid], nv);
                }
                tg_L[i][tid] = nv;
            }
            __syncthreads();
        }
    } else {
        for (uint32_t i = 1u; i < C; ++i) {
            float nv = 0.0f;
            if (tid < i) {
                nv = tg_L[i][tid];
                for (uint32_t m = tid + 1u; m < i; ++m) {
                    nv = fmaf(tg_L[i][m], tg_L[m][tid], nv);
                }
            }
            __syncthreads();
            if (tid < i) {
                tg_L[i][tid] = nv;
            }
            __syncthreads();
        }
    }

    // 5. U = T (beta V), W = T (beta e^gamma khat), T = L + I (4 warps x 32-col slice in SMEM).
    if constexpr (kFast) {
        const bool qkv_v_aligned8 = qkv_aligned8 && ((vofs & 3u) == 0u);
        for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 32u) {
            for (uint32_t p4 = 0u; p4 < 4u; ++p4) {
                const uint32_t e    = tid + p4 * 128u;
                const uint32_t row  = e >> 3;
                const uint32_t col4 = e & 7u;
                const uint32_t d    = d0 + col4 * 4u;
                const uint32_t t    = c * C + row;
                const float    beg  = tg_beta_exp_gamma[row];
                if (t < p.tokens) {
                    const float     bt = tg_beta[row];
                    const uint16_t* vp = qkv + uint64_t(t) * p.qkv_stride + vofs + d;
                    float           vf[4];
                    if (qkv_v_aligned8) {
                        qw4_unpack4(*reinterpret_cast<const uint2*>(vp), vf);
                    } else {
                        vf[0] = qw4_bf2f(vp[0]);
                        vf[1] = qw4_bf2f(vp[1]);
                        vf[2] = qw4_bf2f(vp[2]);
                        vf[3] = qw4_bf2f(vp[3]);
                    }
                    tg_smem.uw.vb[row][col4 * 4u + 0u] = __fmul_rn(vf[0], bt);
                    tg_smem.uw.vb[row][col4 * 4u + 1u] = __fmul_rn(vf[1], bt);
                    tg_smem.uw.vb[row][col4 * 4u + 2u] = __fmul_rn(vf[2], bt);
                    tg_smem.uw.vb[row][col4 * 4u + 3u] = __fmul_rn(vf[3], bt);
                } else {
                    tg_smem.uw.vb[row][col4 * 4u + 0u] = 0.0f;
                    tg_smem.uw.vb[row][col4 * 4u + 1u] = 0.0f;
                    tg_smem.uw.vb[row][col4 * 4u + 2u] = 0.0f;
                    tg_smem.uw.vb[row][col4 * 4u + 3u] = 0.0f;
                }
                float4 kv;
                if (work_aligned16) {
                    kv = *reinterpret_cast<const float4*>(&khat[row * QW4_GDN_DK + d]);
                } else {
                    kv = make_float4(khat[row * QW4_GDN_DK + d + 0u], khat[row * QW4_GDN_DK + d + 1u],
                                     khat[row * QW4_GDN_DK + d + 2u], khat[row * QW4_GDN_DK + d + 3u]);
                }
                tg_smem.uw.kbv[row][col4 * 4u + 0u] = __fmul_rn(kv.x, beg);
                tg_smem.uw.kbv[row][col4 * 4u + 1u] = __fmul_rn(kv.y, beg);
                tg_smem.uw.kbv[row][col4 * 4u + 2u] = __fmul_rn(kv.z, beg);
                tg_smem.uw.kbv[row][col4 * 4u + 3u] = __fmul_rn(kv.w, beg);
            }
            __syncthreads();

            for (uint32_t i0 = sgi; i0 < C; i0 += 8u) {
                const uint32_t i1  = i0 + 4u;
                float          u0  = 0.0f;
                float          wv0 = 0.0f;
                float          u1  = 0.0f;
                float          wv1 = 0.0f;
#pragma unroll 4
                for (uint32_t jj = 0u; jj < i0; ++jj) {
                    const float vb_j  = tg_smem.uw.vb[jj][lane];
                    const float kbv_j = tg_smem.uw.kbv[jj][lane];
                    const float t0    = tg_L[i0][jj];
                    const float t1    = tg_L[i1][jj];
                    u0                = fmaf(t0, vb_j, u0);
                    wv0               = fmaf(t0, kbv_j, wv0);
                    u1                = fmaf(t1, vb_j, u1);
                    wv1               = fmaf(t1, kbv_j, wv1);
                }
                u0  = fmaf(1.0f, tg_smem.uw.vb[i0][lane], u0);
                wv0 = fmaf(1.0f, tg_smem.uw.kbv[i0][lane], wv0);
                for (uint32_t jj = i0; jj < i1; ++jj) {
                    const float t1 = tg_L[i1][jj];
                    u1             = fmaf(t1, tg_smem.uw.vb[jj][lane], u1);
                    wv1            = fmaf(t1, tg_smem.uw.kbv[jj][lane], wv1);
                }
                u1  = fmaf(1.0f, tg_smem.uw.vb[i1][lane], u1);
                wv1 = fmaf(1.0f, tg_smem.uw.kbv[i1][lane], wv1);
                U[i0 * QW4_GDN_DV + d0 + lane] = u0;
                W[i0 * QW4_GDN_DK + d0 + lane] = wv0;
                U[i1 * QW4_GDN_DV + d0 + lane] = u1;
                W[i1 * QW4_GDN_DK + d0 + lane] = wv1;
            }
            __syncthreads();
        }
    } else {
        for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 32u) {
            for (uint32_t row = sgi; row < C; row += 4u) {
                const uint32_t t  = c * C + row;
                const uint32_t d  = d0 + lane;
                const float    vb = (t < p.tokens)
                                        ? __fmul_rn(qw4_bf2f(qkv[uint64_t(t) * p.qkv_stride + vofs + d]), tg_beta[row])
                                        : 0.0f;
                const float kbv               = __fmul_rn(khat[row * QW4_GDN_DK + d], tg_beta_exp_gamma[row]);
                tg_smem.uw.vb[row][lane]      = vb;
                tg_smem.uw.kbv[row][lane]     = kbv;
            }
            __syncthreads();

            for (uint32_t i = sgi; i < C; i += 4u) {
                float u  = 0.0f;
                float wv = 0.0f;
                for (uint32_t jj = 0u; jj < i; ++jj) {
                    const float tij = tg_L[i][jj];
                    u  = fmaf(tij, tg_smem.uw.vb[jj][lane], u);
                    wv = fmaf(tij, tg_smem.uw.kbv[jj][lane], wv);
                }
                u  = fmaf(1.0f, tg_smem.uw.vb[i][lane], u);
                wv = fmaf(1.0f, tg_smem.uw.kbv[i][lane], wv);
                U[i * QW4_GDN_DV + d0 + lane] = u;
                W[i * QW4_GDN_DK + d0 + lane] = wv;
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void qw4_gdn_load_tile8(const float* src, uint32_t stride, const float* scale,
                                                   uint32_t i0, uint32_t kb, uint32_t lane, bool aligned16,
                                                   float (*dst)[36]) {
    if (aligned16) {
        const uint32_t r0   = lane >> 3;
        const uint32_t col4 = lane & 7u;
        const float4   v0   = *reinterpret_cast<const float4*>(src + (i0 + r0) * stride + kb + col4 * 4u);
        const float4   v1   = *reinterpret_cast<const float4*>(src + (i0 + r0 + 4u) * stride + kb + col4 * 4u);
        if (scale != nullptr) {
            const float sc0 = scale[i0 + r0];
            const float sc1 = scale[i0 + r0 + 4u];
            *reinterpret_cast<float4*>(&dst[r0][col4 * 4u]) = make_float4(
                __fmul_rn(v0.x, sc0), __fmul_rn(v0.y, sc0), __fmul_rn(v0.z, sc0), __fmul_rn(v0.w, sc0));
            *reinterpret_cast<float4*>(&dst[r0 + 4u][col4 * 4u]) = make_float4(
                __fmul_rn(v1.x, sc1), __fmul_rn(v1.y, sc1), __fmul_rn(v1.z, sc1), __fmul_rn(v1.w, sc1));
        } else {
            *reinterpret_cast<float4*>(&dst[r0][col4 * 4u])      = v0;
            *reinterpret_cast<float4*>(&dst[r0 + 4u][col4 * 4u]) = v1;
        }
    } else {
#pragma unroll
        for (uint32_t ii = 0u; ii < 8u; ++ii) {
            const float v = src[(i0 + ii) * stride + kb + lane];
            dst[ii][lane] = (scale != nullptr) ? __fmul_rn(v, scale[i0 + ii]) : v;
        }
    }
    __syncwarp();
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_chunk_scan: sequential chunk recurrence for (v head j, 32-column slice). state_out may alias state_in.
// Grid (4, Hv) x 128.
// ---------------------------------------------------------------------------------------------------------------
template <bool kFast>
__global__ void qw4_gdn_chunk_scan(const float* work, const float* state_in, float* state_out, uint16_t* out, Qw4GdnChunkParams p) {
    __shared__ float              tg_vnew[QW4_GDN_CHUNK][32];
    __shared__ float              tg_part[4][8][32];
    __shared__ __align__(16) float tg_tile[4][8][36];
    __shared__ __align__(16) float tg_aqk[kFast ? 8u : 1u][QW4_GDN_CHUNK];
    __shared__ float              tg_qdec[QW4_GDN_CHUNK];
    __shared__ float              tg_kdec[QW4_GDN_CHUNK];

    const uint32_t tid            = threadIdx.x;
    const uint32_t sgi            = tid >> 5;
    const uint32_t lane           = tid & 31u;
    const uint32_t slice          = blockIdx.x;
    const uint32_t j              = blockIdx.y;
    const uint32_t v              = slice * 32u + lane;
    const uint32_t kb             = sgi * 32u;
    const uint32_t C              = QW4_GDN_CHUNK;
    const uint64_t sbase          = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;
    const bool     work_aligned16 = (reinterpret_cast<uintptr_t>(work) & 15u) == 0u;

    float S[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + uint64_t(kb + i) * QW4_GDN_DV + v];
    }

    for (uint32_t c = 0u; c < p.n_chunks; ++c) {
        const float* wk    = work + (uint64_t(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
        const float* khat  = wk + QW4_GDN_WORK_KHAT;
        const float* qhat  = wk + QW4_GDN_WORK_QHAT;
        const float* U     = wk + QW4_GDN_WORK_U;
        const float* W     = wk + QW4_GDN_WORK_W;
        const float* Aqk   = wk + QW4_GDN_WORK_AQK;
        const float* gam   = wk + QW4_GDN_WORK_GAMMA;
        const float  glast = gam[C - 1u];
        if (tid < C) {
            tg_qdec[tid] = expf(gam[tid]);
            tg_kdec[tid] = expf(__fsub_rn(glast, gam[tid]));
        }

        // V_new = U - W S   (8-row batches, coalesced float4 W loads, 4-warp parallel reduction)
        for (uint32_t i0 = 0u; i0 < C; i0 += 8u) {
            qw4_gdn_load_tile8(W, QW4_GDN_DK, nullptr, i0, kb, lane, work_aligned16, tg_tile[sgi]);
#pragma unroll
            for (uint32_t ii = 0u; ii < 8u; ++ii) {
                float acc = 0.0f;
#pragma unroll
                for (uint32_t kk = 0u; kk < 32u; ++kk) {
                    acc = fmaf(tg_tile[sgi][ii][kk], S[kk], acc);
                }
                tg_part[sgi][ii][lane] = acc;
            }
            __syncthreads();
            for (uint32_t ii = sgi; ii < 8u; ii += 4u) {
                const float ws = __fadd_rn(
                    __fadd_rn(__fadd_rn(tg_part[0][ii][lane], tg_part[1][ii][lane]), tg_part[2][ii][lane]),
                    tg_part[3][ii][lane]);
                tg_vnew[i0 + ii][lane] = __fsub_rn(U[(i0 + ii) * QW4_GDN_DV + v], ws);
            }
            __syncthreads();
        }

        // O = (qhat e^gamma) S + Aqk V_new
        for (uint32_t i0 = 0u; i0 < C; i0 += 8u) {
            if constexpr (kFast) {
                // Stage Aqk[i0..i0+7][0..63] into SMEM before the existing __syncthreads() (0 extra barriers).
                const uint32_t ar = tid >> 4;
                const uint32_t ac = (tid & 15u) * 4u;
                if (work_aligned16) {
                    *reinterpret_cast<float4*>(&tg_aqk[ar][ac]) =
                        *reinterpret_cast<const float4*>(&Aqk[(i0 + ar) * C + ac]);
                } else {
                    tg_aqk[ar][ac + 0u] = Aqk[(i0 + ar) * C + ac + 0u];
                    tg_aqk[ar][ac + 1u] = Aqk[(i0 + ar) * C + ac + 1u];
                    tg_aqk[ar][ac + 2u] = Aqk[(i0 + ar) * C + ac + 2u];
                    tg_aqk[ar][ac + 3u] = Aqk[(i0 + ar) * C + ac + 3u];
                }
            }
            qw4_gdn_load_tile8(qhat, QW4_GDN_DK, tg_qdec, i0, kb, lane, work_aligned16, tg_tile[sgi]);
#pragma unroll
            for (uint32_t ii = 0u; ii < 8u; ++ii) {
                float acc = 0.0f;
#pragma unroll
                for (uint32_t kk = 0u; kk < 32u; ++kk) {
                    acc = fmaf(tg_tile[sgi][ii][kk], S[kk], acc);
                }
                tg_part[sgi][ii][lane] = acc;
            }
            __syncthreads();
            for (uint32_t ii = sgi; ii < 8u; ii += 4u) {
                const uint32_t i     = i0 + ii;
                const uint32_t t     = c * C + i;
                const float    inter = __fadd_rn(
                    __fadd_rn(__fadd_rn(tg_part[0][ii][lane], tg_part[1][ii][lane]), tg_part[2][ii][lane]),
                    tg_part[3][ii][lane]);
                float intra = 0.0f;
                if constexpr (kFast) {
#pragma unroll 4
                    for (uint32_t jj = 0u; jj <= i; ++jj) {
                        intra = fmaf(tg_aqk[ii][jj], tg_vnew[jj][lane], intra);
                    }
                } else {
                    for (uint32_t jj = 0u; jj <= i; ++jj) {
                        intra = fmaf(Aqk[i * C + jj], tg_vnew[jj][lane], intra);
                    }
                }
                if (t < p.tokens) {
                    out[(uint64_t(t) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(__fadd_rn(inter, intra));
                }
            }
            __syncthreads();
        }

        // S <- e^{gamma_63} S + K'^T V_new,  K'_i = khat_i e^{gamma_63 - gamma_i}
        const float sdec = expf(glast);
        float       acc[32];
#pragma unroll
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            acc[kk] = 0.0f;
        }
        for (uint32_t i0 = 0u; i0 < C; i0 += 8u) {
            qw4_gdn_load_tile8(khat, QW4_GDN_DK, tg_kdec, i0, kb, lane, work_aligned16, tg_tile[sgi]);
#pragma unroll
            for (uint32_t ii = 0u; ii < 8u; ++ii) {
                const float vn = tg_vnew[i0 + ii][lane];
#pragma unroll
                for (uint32_t kk = 0u; kk < 32u; ++kk) {
                    acc[kk] = fmaf(tg_tile[sgi][ii][kk], vn, acc[kk]);
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            S[kk] = __fadd_rn(__fmul_rn(S[kk], sdec), acc[kk]);
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        state_out[sbase + uint64_t(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// ===============================================================================================================
// Host launchers
// ===============================================================================================================
cudaError_t launch_gdn_conv(cudaStream_t s, const Qw4GdnConvParams& p, const uint16_t* mixed,
                            const uint16_t* state_in, const uint16_t* w, uint16_t* y, uint16_t* state_out,
                            uint8_t* tape, const uint32_t* cur_flags, uint32_t cur_mask) {
    if (p.rows >= kQw4ConvFastMinRows && !qw4_gdn_fast_disabled()) {
        qw4_gdn_conv_tiled<<<dim3(qw4_ceil_div(p.channels, 256u), qw4_ceil_div(p.rows, kQw4ConvTileRows)),
                             dim3(256), 0, s>>>(mixed, state_in, w, y, state_out, tape, p, cur_flags,
                                                cur_mask);
    } else {
        qw4_gdn_conv<<<dim3(qw4_ceil_div(p.channels, 256u), p.rows), dim3(256), 0, s>>>(mixed, state_in, w, y,
                                                                                         state_out, tape, p, cur_flags, cur_mask);
    }
    return cudaGetLastError();
}

cudaError_t launch_ring_commit(cudaStream_t s, const Qw4RingCommitParams& p, const uint16_t* old_state,
                               const uint8_t* rows, uint16_t* new_state) {
    qw4_ring_commit<<<dim3(qw4_ceil_div(p.channels, 256u), p.lags), dim3(256), 0, s>>>(old_state, rows, new_state, p);
    return cudaGetLastError();
}

cudaError_t launch_gdn_gates(cudaStream_t s, const Qw4GdnGatesParams& p, const uint16_t* a, const uint16_t* b,
                             const uint16_t* a_log, const uint16_t* dt_bias, float* beta, float* g) {
    qw4_gdn_gates<<<dim3(qw4_ceil_div(p.hv, 32u), p.rows), dim3(32), 0, s>>>(a, b, a_log, dt_bias, beta, g, p);
    return cudaGetLastError();
}

// The single predicate that picks the fused qw4_gdn_recurrent<8, true> (exported so the test can assert the live
// toggle): the v0.11 fast path (kWarps == 8) is active and STATOR_NO_V18_GDN_REC_V2 is clear.
bool qw4_v18_gdn_rec_v2_selected() { return !qw4_gdn_fast_disabled() && !qw4_gdn_rec_v2_disabled(); }

cudaError_t launch_gdn_recurrent(cudaStream_t s, const Qw4GdnParams& p, const uint16_t* qkv, const float* beta,
                                 const float* g, const float* state_in, float* state_out, uint16_t* out,
                                 uint8_t* tape, const uint32_t* cur_flags, uint32_t cur_mask) {
    if (qw4_v18_gdn_rec_v2_selected()) {
        qw4_gdn_recurrent<8u, true><<<dim3(2, p.hv), dim3(256), 0, s>>>(qkv, beta, g, state_in, state_out, out, tape, p,
                                                                   cur_flags, cur_mask);
    } else if (qw4_gdn_fast_disabled()) {
        qw4_gdn_recurrent<4u><<<dim3(2, p.hv), dim3(128), 0, s>>>(qkv, beta, g, state_in, state_out, out, tape, p,
                                                                   cur_flags, cur_mask);
    } else {
        qw4_gdn_recurrent<8u><<<dim3(2, p.hv), dim3(256), 0, s>>>(qkv, beta, g, state_in, state_out, out, tape, p,
                                                                   cur_flags, cur_mask);
    }
    return cudaGetLastError();
}

// Test hook (no -rdc: only this TU can name the kernel symbol): localSizeBytes of the v0.18 fused recurrent kernel.
cudaError_t qw4_v18_gdn_recurrent_local_bytes(uint32_t* local_bytes) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, qw4_gdn_recurrent<8u, true>);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return e;
    }
    *local_bytes = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    return cudaSuccess;
}

cudaError_t launch_gdn_replay(cudaStream_t s, const Qw4GdnParams& p, const uint8_t* tape, const float* state_in,
                              float* state_out) {
    if (qw4_gdn_fast_disabled()) {
        qw4_gdn_replay<4u><<<dim3(2, p.hv), dim3(128), 0, s>>>(tape, state_in, state_out, p);
    } else {
        qw4_gdn_replay<8u><<<dim3(2, p.hv), dim3(256), 0, s>>>(tape, state_in, state_out, p);
    }
    return cudaGetLastError();
}

cudaError_t launch_gdn_chunk(cudaStream_t s, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                             const float* g, float* work, const float* state_in, float* state_out, uint16_t* out) {
    const bool fast = !qw4_gdn_fast_disabled();
    if (fast) {
        qw4_gdn_chunk_prep<true><<<dim3(p.n_chunks, p.hv), dim3(128), 0, s>>>(qkv, beta, g, work, p);
    } else {
        qw4_gdn_chunk_prep<false><<<dim3(p.n_chunks, p.hv), dim3(128), 0, s>>>(qkv, beta, g, work, p);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return e;
    }
    if (fast) {
        qw4_gdn_chunk_scan<true><<<dim3(4, p.hv), dim3(128), 0, s>>>(work, state_in, state_out, out, p);
    } else {
        qw4_gdn_chunk_scan<false><<<dim3(4, p.hv), dim3(128), 0, s>>>(work, state_in, state_out, out, p);
    }
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail

namespace stator::qwen4::prefill::detail {

Status launch_gdn_rmsnorm_gated_v20(void* stream, const Qw4GatedNormParams& p, const uint16_t* x, const uint16_t* z,
                                    const uint16_t* w, uint16_t* y) {
    namespace q4 = ::stator::qwen4::detail;
    q4::qw4_gdn_rmsnorm_gated_v20<<<dim3(q4::qw4_ceil_div(p.heads, 8u), p.rows), dim3(256), 0,
                                    static_cast<cudaStream_t>(stream)>>>(x, z, w, y, p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_gdn_rmsnorm_gated_v20: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

Status gdn_exact_v20_attrs_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* n_kernels) {
    namespace q4 = ::stator::qwen4::detail;
    uint32_t mx = 0u, mr = 0u, n = 0u;
    auto     probe = [&](auto* fn, const char* name) -> Status {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        const uint32_t rg = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
        mx                = lb > mx ? lb : mx;
        mr                = rg > mr ? rg : mr;
        ++n;
        return Status::Ok();
    };
    Status st = probe(q4::qw4_gdn_rmsnorm_gated_v20, "qw4_gdn_rmsnorm_gated_v20");
    if (max_local != nullptr) *max_local = mx;
    if (max_regs != nullptr) *max_regs = mr;
    if (n_kernels != nullptr) *n_kernels = n;
    return st;
}

} // namespace stator::qwen4::prefill::detail

// ===============================================================================================================
// v0.21 GDN fused dispatchers & test hooks (declared in qw4_fp8row_dispatch.hpp)
// ===============================================================================================================
namespace stator::qwen4::fp8row {

namespace {

namespace q4d = ::stator::qwen4::detail;

inline bool v21_fail(Status* err, Status st) {
    if (err != nullptr) {
        *err = std::move(st);
    }
    return false;
}

inline void v21_reset(Status* err) {
    if (err != nullptr) {
        *err = Status::Ok();
    }
}

inline bool v21_has(const BufferView& v, uint64_t bytes) noexcept { return v.valid() && v.size >= bytes; }

inline bool v21_aligned(const BufferView& v, uint64_t a) noexcept { return (v.dev_addr % a) == 0u; }

inline uint32_t v21_or_default(uint32_t v, uint32_t d) noexcept { return v != 0u ? v : d; }

inline uint64_t v21_span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * stride + width) * elem;
}

inline bool v21_overlaps(const BufferView& a, const BufferView& b) noexcept {
    if (!a.valid() || !b.valid() || a.size == 0u || b.size == 0u) {
        return false;
    }
    return a.dev_addr < b.dev_addr + b.size && b.dev_addr < a.dev_addr + a.size;
}

} // namespace

bool gdn_rec_norm_v21_enabled() noexcept { return !q4d::qw4_gdn_rec_norm_v21_disabled(); }

bool gdn_norm_quant_v21_enabled() noexcept { return !q4d::qw4_gdn_norm_quant_v21_disabled(); }

bool gdn_recurrent_norm_v21(CudaStream& s, const GdnRecurrentNormArgs& a, Status* err) {
    v21_reset(err);
    // Rollback (live) or 4-warp GDN fast rollback (keeps replay 0-bit identical when STATOR_NO_V11_GDN_FAST=1).
    if (!gdn_rec_norm_v21_enabled() || q4d::qw4_gdn_fast_disabled()) {
        return false;
    }
    if (a.hv == 0u || a.hk == 0u || a.hv < a.hk || (a.hv % a.hk) != 0u || a.hv > 65535u) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: invalid hv / hk"));
    }
    if (a.rows == 0u) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: rows must be > 0"));
    }
    const uint32_t qkv_w  = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t out_w  = a.hv * QW4_GDN_DV;
    const uint32_t qs     = v21_or_default(a.qkv_stride, qkv_w);
    const uint32_t zs     = v21_or_default(a.z_row_stride, out_w);
    const uint32_t ys     = v21_or_default(a.y_row_stride, out_w);
    const uint32_t trb    = v21_or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    if (qs < qkv_w || zs < out_w || ys < out_w) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: stride smaller than width"));
    }
    if (!v21_has(a.qkv, v21_span(a.rows, qs, qkv_w, 2u)) || !v21_aligned(a.qkv, 2u)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: qkv view invalid"));
    }
    if (!v21_has(a.beta, uint64_t(a.rows) * a.hv * 4u) || !v21_aligned(a.beta, 4u) ||
        !v21_has(a.g, uint64_t(a.rows) * a.hv * 4u) || !v21_aligned(a.g, 4u)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: beta/g view invalid"));
    }
    if (!v21_has(a.state_in, sbytes) || !v21_aligned(a.state_in, 4u) || !v21_has(a.state_out, sbytes) ||
        !v21_aligned(a.state_out, 4u)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: state view invalid"));
    }
    if (a.state_in.dev_addr != a.state_out.dev_addr && v21_overlaps(a.state_in, a.state_out)) {
        return v21_fail(
            err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: state_out partially overlaps state_in"));
    }
    if (!v21_has(a.z, v21_span(a.rows, zs, out_w, 2u)) || !v21_aligned(a.z, 2u) ||
        !v21_has(a.norm_w, uint64_t(QW4_GDN_DV) * 2u) || !v21_aligned(a.norm_w, 2u) ||
        !v21_has(a.norm_out, v21_span(a.rows, ys, out_w, 2u)) || !v21_aligned(a.norm_out, 2u)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: z/norm_w/norm_out invalid"));
    }
    if (v21_overlaps(a.norm_out, a.qkv) || v21_overlaps(a.norm_out, a.z) || v21_overlaps(a.norm_out, a.norm_w) ||
        v21_overlaps(a.norm_out, a.beta) || v21_overlaps(a.norm_out, a.g) || v21_overlaps(a.norm_out, a.state_in) ||
        v21_overlaps(a.norm_out, a.state_out)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: norm_out aliases input/state"));
    }
    if (v21_overlaps(a.state_out, a.qkv) || v21_overlaps(a.state_out, a.z) || v21_overlaps(a.state_out, a.norm_w) ||
        v21_overlaps(a.state_out, a.beta) || v21_overlaps(a.state_out, a.g)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: state_out aliases input"));
    }
    if (a.write_raw_out) {
        if (!v21_has(a.raw_out, uint64_t(a.rows) * out_w * 2u) || !v21_aligned(a.raw_out, 2u)) {
            return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: raw_out view invalid"));
        }
        if (v21_overlaps(a.raw_out, a.norm_out) || v21_overlaps(a.raw_out, a.qkv) || v21_overlaps(a.raw_out, a.z) ||
            v21_overlaps(a.raw_out, a.norm_w) || v21_overlaps(a.raw_out, a.beta) || v21_overlaps(a.raw_out, a.g) ||
            v21_overlaps(a.raw_out, a.state_in) || v21_overlaps(a.raw_out, a.state_out)) {
            return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: raw_out aliases buffer"));
        }
    }
    const bool tape_on = a.write_tape && a.rows > 1u;
    if (a.write_tape) {
        if (a.rows > QW4_MAX_ROWS) {
            return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: tape requires rows <= 8"));
        }
        if (trb < gdn_tape_mixed_off(a.hk, a.hv) || (trb % 4u) != 0u || !v21_aligned(a.tape, 4u)) {
            return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: tape alignment/row invalid"));
        }
        if (tape_on && !v21_has(a.tape, uint64_t(a.rows - 1u) * trb)) {
            return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: tape view too small"));
        }
        if (tape_on && (v21_overlaps(a.tape, a.norm_out) || v21_overlaps(a.tape, a.state_in) ||
                        v21_overlaps(a.tape, a.state_out) || v21_overlaps(a.tape, a.qkv) ||
                        v21_overlaps(a.tape, a.z) || v21_overlaps(a.tape, a.norm_w) || v21_overlaps(a.tape, a.beta) ||
                        v21_overlaps(a.tape, a.g) || (a.write_raw_out && v21_overlaps(a.tape, a.raw_out)))) {
            return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_recurrent_norm_v21: tape aliases buffer"));
        }
    }
    const q4d::Qw4GdnRecNormV21Params p{a.rows, a.hv, a.hk, qs, zs, ys, tape_on ? 1u : 0u, trb, a.norm_eps, 0u};
    cudaStream_t                      st = static_cast<cudaStream_t>(s.raw_stream());
    if (a.write_raw_out) {
        q4d::qw4_gdn_recurrent_norm_v21<true><<<dim3(1, a.hv), dim3(512), 0, st>>>(
            a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.state_in.dev_ptr<const float>(), a.state_out.dev_ptr<float>(), a.z.dev_ptr<const uint16_t>(),
            a.norm_w.dev_ptr<const uint16_t>(), a.norm_out.dev_ptr<uint16_t>(), a.raw_out.dev_ptr<uint16_t>(),
            tape_on ? a.tape.dev_ptr<uint8_t>() : nullptr, p, a.cursor_flags, a.cursor_mask);
    } else {
        q4d::qw4_gdn_recurrent_norm_v21<false><<<dim3(1, a.hv), dim3(512), 0, st>>>(
            a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.state_in.dev_ptr<const float>(), a.state_out.dev_ptr<float>(), a.z.dev_ptr<const uint16_t>(),
            a.norm_w.dev_ptr<const uint16_t>(), a.norm_out.dev_ptr<uint16_t>(), nullptr,
            tape_on ? a.tape.dev_ptr<uint8_t>() : nullptr, p, a.cursor_flags, a.cursor_mask);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return v21_fail(err,
                        Status::Err(ErrorCode::BackendError,
                                    std::string("qw4_gdn_recurrent_norm_v21: ") + cudaGetErrorString(e)));
    }
    q4d::g_v21_gdn_rec_norm_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool gdn_rmsnorm_gated_fp8_v21(CudaStream& s, const GdnNormQuantArgs& a, Status* err) {
    v21_reset(err);
    if (!gdn_norm_quant_v21_enabled()) {
        return false;
    }
    if (a.rows == 0u || a.heads == 0u || a.dim == 0u) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_rmsnorm_gated_fp8_v21: empty shape"));
    }
    if (a.rows < kMmaMinRows || a.dim != QW4_GDN_DV || a.heads > 64u) {
        return false;
    }
    const uint32_t width = a.heads * a.dim;
    const uint32_t xs    = v21_or_default(a.x_row_stride, width);
    const uint32_t zs    = v21_or_default(a.z_row_stride, width);
    const uint32_t ys    = v21_or_default(a.y_row_stride, width);
    if (xs < width || zs < width || (!a.y_discard && ys < width)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_rmsnorm_gated_fp8_v21: stride smaller than width"));
    }
    if (!v21_aligned(a.x, 16u) || !v21_aligned(a.z, 16u) || !v21_aligned(a.w, 16u) || (xs & 7u) != 0u ||
        (zs & 7u) != 0u || (!a.y_discard && (!v21_aligned(a.y, 16u) || (ys & 7u) != 0u))) {
        return false; // unaligned -> caller falls back cleanly
    }
    if (!v21_has(a.x, v21_span(a.rows, xs, width, 2u)) || !v21_has(a.z, v21_span(a.rows, zs, width, 2u)) ||
        !v21_has(a.w, uint64_t(a.dim) * 2u)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_rmsnorm_gated_fp8_v21: x/z/w view too small"));
    }
    if (!a.y_discard && !v21_has(a.y, v21_span(a.rows, ys, width, 2u))) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_rmsnorm_gated_fp8_v21: y view too small"));
    }
    if (!v21_has(a.x_fp8, uint64_t(a.rows) * width) || !v21_has(a.x_scale, uint64_t(a.rows) * 4u) ||
        !v21_aligned(a.x_scale, 4u)) {
        return v21_fail(err,
                        Status::Err(ErrorCode::InvalidArgument, "gdn_rmsnorm_gated_fp8_v21: x_fp8/x_scale invalid"));
    }
    if (v21_overlaps(a.x_fp8, a.x) || v21_overlaps(a.x_fp8, a.z) || v21_overlaps(a.x_fp8, a.w) ||
        v21_overlaps(a.x_scale, a.x) || v21_overlaps(a.x_scale, a.z) || v21_overlaps(a.x_scale, a.w) ||
        v21_overlaps(a.x_fp8, a.x_scale)) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_rmsnorm_gated_fp8_v21: output aliases input"));
    }
    if (!a.y_discard && (v21_overlaps(a.y, a.x) || v21_overlaps(a.y, a.z) || v21_overlaps(a.y, a.w) ||
                         v21_overlaps(a.y, a.x_fp8) || v21_overlaps(a.y, a.x_scale))) {
        return v21_fail(err, Status::Err(ErrorCode::InvalidArgument, "gdn_rmsnorm_gated_fp8_v21: y aliases buffer"));
    }

    const Qw4GatedNormParams p{a.rows, a.heads, a.dim, xs, zs, ys, a.eps, 0u};
    cudaStream_t             st = static_cast<cudaStream_t>(s.raw_stream());
    const uint16_t*          xp = a.x.dev_ptr<const uint16_t>();
    const uint16_t*          zp = a.z.dev_ptr<const uint16_t>();
    const uint16_t*          wp = a.w.dev_ptr<const uint16_t>();
    uint16_t*                yp = a.y_discard ? nullptr : a.y.dev_ptr<uint16_t>();
    uint8_t*                 qp = a.x_fp8.dev_ptr<uint8_t>();
    float*                   sp = a.x_scale.dev_ptr<float>();
    if (a.heads <= 32u) {
        if (a.y_discard) {
            q4d::qw4_gdn_rmsnorm_gated_fp8_v21<4u, true><<<dim3(a.rows), dim3(256), 0, st>>>(xp, zp, wp, nullptr, qp,
                                                                                              sp, p);
        } else {
            q4d::qw4_gdn_rmsnorm_gated_fp8_v21<4u, false><<<dim3(a.rows), dim3(256), 0, st>>>(xp, zp, wp, yp, qp, sp,
                                                                                               p);
        }
    } else {
        if (a.y_discard) {
            q4d::qw4_gdn_rmsnorm_gated_fp8_v21<8u, true><<<dim3(a.rows), dim3(256), 0, st>>>(xp, zp, wp, nullptr, qp,
                                                                                              sp, p);
        } else {
            q4d::qw4_gdn_rmsnorm_gated_fp8_v21<8u, false><<<dim3(a.rows), dim3(256), 0, st>>>(xp, zp, wp, yp, qp, sp,
                                                                                               p);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return v21_fail(err,
                        Status::Err(ErrorCode::BackendError,
                                    std::string("qw4_gdn_rmsnorm_gated_fp8_v21: ") + cudaGetErrorString(e)));
    }
    q4d::g_v21_gdn_norm_quant_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

Status gdn_v21_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n) {
    uint32_t idx   = 0u;
    auto     probe = [&](auto* fn, const char* name) -> Status {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        }
        if (idx < cap) {
            if (local_bytes != nullptr) {
                local_bytes[idx] =
                    fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
            }
            if (num_regs != nullptr) {
                num_regs[idx] = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
            }
        }
        ++idx;
        return Status::Ok();
    };
    Status st = probe(q4d::qw4_gdn_recurrent_norm_v21<false>, "qw4_gdn_recurrent_norm_v21<false>");
    if (st.ok()) st = probe(q4d::qw4_gdn_recurrent_norm_v21<true>, "qw4_gdn_recurrent_norm_v21<true>");
    if (st.ok()) st = probe(q4d::qw4_gdn_rmsnorm_gated_fp8_v21<4u, false>, "qw4_gdn_rmsnorm_gated_fp8_v21<4,false>");
    if (st.ok()) st = probe(q4d::qw4_gdn_rmsnorm_gated_fp8_v21<4u, true>, "qw4_gdn_rmsnorm_gated_fp8_v21<4,true>");
    if (st.ok()) st = probe(q4d::qw4_gdn_rmsnorm_gated_fp8_v21<8u, false>, "qw4_gdn_rmsnorm_gated_fp8_v21<8,false>");
    if (st.ok()) st = probe(q4d::qw4_gdn_rmsnorm_gated_fp8_v21<8u, true>, "qw4_gdn_rmsnorm_gated_fp8_v21<8,true>");
    if (n != nullptr) {
        *n = idx;
    }
    return st;
}

void gdn_v21_launch_counts_for_test(uint64_t* rec_norm, uint64_t* norm_quant) {
    if (rec_norm != nullptr) {
        *rec_norm = q4d::g_v21_gdn_rec_norm_launches.load(std::memory_order_relaxed);
    }
    if (norm_quant != nullptr) {
        *norm_quant = q4d::g_v21_gdn_norm_quant_launches.load(std::memory_order_relaxed);
    }
}

} // namespace stator::qwen4::fp8row
