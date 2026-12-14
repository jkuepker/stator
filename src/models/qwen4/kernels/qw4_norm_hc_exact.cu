// src/models/qwen4/kernels/qw4_norm_hc_exact.cu — Qwen4 norms, 4-stream Hyper-Connections, embedding init and
// partial interleaved mRoPE-64, IEEE-strict (sm_121a). 1:1 port of Metal `shaders/qwen4/qw4_norm_hc.metal`.
//
// Contract §2.1 Qwen4MoeTextRMSNorm (zero-centred, optionally grouped):
//     r = rsqrt(mean(xf^2) + eps);  y = rA( (xf * r) * (1.0f + float(w)) )      (1 + w formed in FP32)
// Contract §2.2 RMSNormGated (GDN `linear_attn.norm`, plain w, SIGMOID gate, 3 roundings):
//     n = rA(xf * rsqrt(mean(xf^2) + eps));  m = rA(float(w) * n);  y = rA(m * sigmoid(float(z)))
// Contract §3.2 HcRead (composed by the host wrapper in qwen4_kernels.cu):
//     N = hc_norm(X) [qw4_rmsnorm, grouped 2048] -> d = rA(W_dn . N), raw = rA(W_inj . N) [qw4_bf16_gemv]
//     -> a = rA(silu(rA(d / 4))), inj_s = 2 * rA(sigmoid(rA(raw_s / 4))) [qw4_hc_lowrank_act]
//     -> u = rA(W_up . a) [qw4_bf16_gemv] -> M = rA(sigmoid(u)), P_s = rA(M_s * N_s),
//        x_in = rA((P_0 + P_1 + P_2 + P_3) / 4) (FP32, ascending s) [qw4_hc_mix]
//   HcWrite: X_s <- rA(X_s + rA(y * inj_s)) [qw4_hc_write, or fused in GEMV / MoE combine epilogues]
// Contract §6.2 mRoPE-64: theta_i = float(p_axis(i)) * inv_freq[i] (single FP32 multiply), cos/sin rounded to
//     BF16, NeoX pairs (d, d + 32) on dims 0..63:  y_d = rA(rA(x_d c) + rA(-x_{d+32} s)),
//     y_{d+32} = rA(rA(x_{d+32} c) + rA(x_d s)); dims 64.. pass through. Slot i takes axis H iff
//     i % 3 == 1 && i < 3 * sec_h, W iff i % 3 == 2 && i < 3 * sec_w, else T ([11, 11, 10] interleaved).
//
// All reductions: per-thread fmaf chains over a fixed stride + fixed xor tree + fixed warp order.

#include "qw4_common.cuh"
#include "qw4_fp8row_dispatch.hpp"

#include "models/qwen4/qwen4_mtp_opt.hpp" // v0.17 hc_up_mix_v2 dispatcher declaration

#include <cuda_fp16.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::qwen4::detail {

namespace {

inline bool norm_hc_vec_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V12_NORM_HC_VEC");
    if (v == nullptr) {
        return false;
    }
    static constexpr const char* kDisable[] = {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On"};
    for (const char* s : kDisable) {
        if (std::strcmp(v, s) == 0) {
            return true;
        }
    }
    return false;
}

// v0.18 rollback (re-read on every launcher call, never cached): STATOR_NO_V18_HC_UP_V3 set, non-empty and != "0".
inline bool hc_up_v3_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V18_HC_UP_V3");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// v0.21 rollback (re-read on every launcher call, never cached): STATOR_NO_V21_C1_HC_FUSE set, non-empty and not
// starting with '0'.
inline bool c1_hc_fuse_v21_disabled() noexcept {
    const char* v = std::getenv(fp8row::kC1HcFuseDisableEnv);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

std::atomic<uint64_t> g_v21_hc_up_mix_launches{0u};

} // namespace

__device__ __forceinline__ uint4 qw4_pack8(const uint16_t* b) {
    return make_uint4(uint32_t(b[0]) | (uint32_t(b[1]) << 16),
                      uint32_t(b[2]) | (uint32_t(b[3]) << 16),
                      uint32_t(b[4]) | (uint32_t(b[5]) << 16),
                      uint32_t(b[6]) | (uint32_t(b[7]) << 16));
}

__device__ __forceinline__ uint4 qw4_norm_pack8(uint4 xv4, uint4 wv4, float rs, uint32_t add_one) {
    float xf[8];
    float wf[8];
    qw4_unpack8(xv4, xf);
    qw4_unpack8(wv4, wf);
    uint16_t ob[8];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float g = (add_one != 0u) ? __fadd_rn(1.0f, wf[e]) : wf[e];
        ob[e]         = qw4_f2bf(__fmul_rn(__fmul_rn(xf[e], rs), g));
    }
    return qw4_pack8(ob);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_rmsnorm. Grid (n_seg, rows) x 256.
// Single-read register-cached paths for L <= 256 and L <= 4096 preserve exact c = tid, tid + 256, ... fmaf order
// with 0 second DRAM reads of x.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_rmsnorm(const uint16_t* x, const uint16_t* w, uint16_t* y, Qw4RmsNormParams p) {
    __shared__ float red[8];
    const uint32_t  j    = blockIdx.x;
    const uint32_t  r    = blockIdx.y;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  sg   = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  L    = p.seg_len;
    const uint16_t* xin  = x + uint64_t(r) * p.x_row_stride + uint64_t(j) * p.x_seg_stride;
    uint16_t*       yout = y + uint64_t(r) * p.y_row_stride + uint64_t(j) * p.y_seg_stride;
    const uint32_t  wsegs = qw4_maxu(p.w_len / L, 1u);
    const uint16_t* wseg  = w + uint64_t(j % wsegs) * L;

    float ss = 0.0f;
    if (L <= 256u) {
        float v = 0.0f;
        if (tid < L) {
            v  = qw4_bf2f(xin[tid]);
            ss = fmaf(v, v, ss);
        }
        const float total = qw4_block_sum256(ss, red, sg, lane);
        const float rs    = rsqrtf(__fadd_rn(total / float(L), p.eps));
        if (tid < L) {
            const float wv = qw4_bf2f(__ldg(wseg + tid));
            const float g  = (p.add_one != 0u) ? __fadd_rn(1.0f, wv) : wv;
            yout[tid]      = qw4_f2bf(__fmul_rn(__fmul_rn(v, rs), g));
        }
        return;
    }
    if (L <= 4096u) {
        float xv[16];
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t c = tid + i * 256u;
            if (c < L) {
                const float v = qw4_bf2f(xin[c]);
                xv[i]         = v;
                ss            = fmaf(v, v, ss);
            }
        }
        const float total = qw4_block_sum256(ss, red, sg, lane);
        const float rs    = rsqrtf(__fadd_rn(total / float(L), p.eps));
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t c = tid + i * 256u;
            if (c < L) {
                const float wv = qw4_bf2f(__ldg(wseg + c));
                const float g  = (p.add_one != 0u) ? __fadd_rn(1.0f, wv) : wv;
                yout[c]        = qw4_f2bf(__fmul_rn(__fmul_rn(xv[i], rs), g));
            }
        }
        return;
    }

    for (uint32_t c = tid; c < L; c += 256u) {
        const float v = qw4_bf2f(xin[c]);
        ss = fmaf(v, v, ss);
    }
    const float total = qw4_block_sum256(ss, red, sg, lane);
    const float mean  = total / float(L);
    const float rs    = rsqrtf(__fadd_rn(mean, p.eps));
    for (uint32_t c = tid; c < L; c += 256u) {
        const float v  = qw4_bf2f(xin[c]);
        const float wv = qw4_bf2f(__ldg(wseg + c));
        const float g  = (p.add_one != 0u) ? __fadd_rn(1.0f, wv) : wv;
        yout[c] = qw4_f2bf(__fmul_rn(__fmul_rn(v, rs), g));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_rmsnorm_vec2048. Grid (n_seg, rows) x 256. Vectorized uint4 (16B) single-read path for 16B-aligned
// L = 2048 * kChunks (L in {2048, 4096, 8192}): stages the whole segment in shared memory so the sum-of-squares
// reduction visits c = tid, tid + 256, ... in exact bit-identical order while pass 2 reuses register-cached uint4.
// SMEM bank analysis (v0.11): the staging store is one contiguous 16 B per lane (512 B per warp = the minimum 4
// wavefronts) and the reduction read sx[tid + 256 i] has lanes 32 w .. 32 w + 31 on 16 consecutive 32-bit words
// (16 distinct banks, lane pairs share a word = broadcast), so neither access has a bank conflict; the 512 B stride is
// across the ITERATIONS of one thread, not across lanes. v0.11 stages all kChunks chunks first (every global load in
// flight before ONE barrier, instead of 2 * kChunks - 1 barriers); the per-thread fmaf order is unchanged.
// ---------------------------------------------------------------------------------------------------------------
// v0.12: kStream=true (rows >= 32 && !STATOR_NO_V12_NORM_HC_VEC) uses streaming __ldcs/__stcs so large prefill
// activations do not thrash L2 while keeping the exact smem_x stride-256 reduction (100% 0-bit identical to scalar).
template <uint32_t kChunks, bool kStream>
__global__ void qw4_rmsnorm_vec2048(const uint16_t* x, const uint16_t* w, uint16_t* y, Qw4RmsNormParams p) {
    __shared__ float red[8];
    __shared__ uint4 smem_x[kChunks * 256u];
    const uint32_t  j    = blockIdx.x;
    const uint32_t  r    = blockIdx.y;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  sg   = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  L    = kChunks * 2048u;
    const uint4*    xin4 =
        reinterpret_cast<const uint4*>(x + uint64_t(r) * p.x_row_stride + uint64_t(j) * p.x_seg_stride);
    uint4* yot4 = reinterpret_cast<uint4*>(y + uint64_t(r) * p.y_row_stride + uint64_t(j) * p.y_seg_stride);

    uint4 xv4[kChunks];
#pragma unroll
    for (uint32_t ch = 0u; ch < kChunks; ++ch) {
        if constexpr (kStream) {
            xv4[ch] = __ldcs(xin4 + ch * 256u + tid);
        } else {
            xv4[ch] = xin4[ch * 256u + tid];
        }
    }
#pragma unroll
    for (uint32_t ch = 0u; ch < kChunks; ++ch) {
        smem_x[ch * 256u + tid] = xv4[ch];
    }
    __syncthreads();
    // Halfword tid + 256 i of the staged segment == element c = tid + 256 i (i ascending == the scalar kernel's order).
    const uint16_t* sx = reinterpret_cast<const uint16_t*>(smem_x);
    float           ss = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u * kChunks; ++i) {
        const float v = qw4_bf2f(sx[tid + i * 256u]);
        ss = fmaf(v, v, ss);
    }
    const float    total = qw4_block_sum256(ss, red, sg, lane);
    const float    mean  = total / float(L);
    const float    rs    = rsqrtf(__fadd_rn(mean, p.eps));
    const uint32_t wsegs = qw4_maxu(p.w_len / L, 1u);
    const uint4*   wseg4 = reinterpret_cast<const uint4*>(w + uint64_t(j % wsegs) * L);

#pragma unroll
    for (uint32_t ch = 0u; ch < kChunks; ++ch) {
        const uint4 wv4  = __ldg(wseg4 + ch * 256u + tid);
        const uint4 out4 = qw4_norm_pack8(xv4[ch], wv4, rs, p.add_one);
        if constexpr (kStream) {
            __stcs(yot4 + ch * 256u + tid, out4);
        } else {
            yot4[ch * 256u + tid] = out4;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_rmsnorm_gated. Grid (heads, rows) x 32 (one warp per (row, head)).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_rmsnorm_gated(const uint16_t* x, const uint16_t* z, const uint16_t* w, uint16_t* y, Qw4GatedNormParams p) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t D    = p.dim;
    const uint16_t* xr = x + uint64_t(r) * p.x_row_stride + uint64_t(h) * D;
    const uint16_t* zr = z + uint64_t(r) * p.z_row_stride + uint64_t(h) * D;
    uint16_t*       yr = y + uint64_t(r) * p.y_row_stride + uint64_t(h) * D;
    float ss = 0.0f;
    for (uint32_t c = lane; c < D; c += 32u) {
        const float v = qw4_bf2f(xr[c]);
        ss = fmaf(v, v, ss);
    }
    ss = qw4_warp_sum(ss);
    const float rs = rsqrtf(__fadd_rn(ss / float(D), p.eps));
    for (uint32_t c = lane; c < D; c += 32u) {
        const float n = qw4_rA(__fmul_rn(qw4_bf2f(xr[c]), rs));
        const float m = qw4_rA(__fmul_rn(qw4_bf2f(w[c]), n));
        yr[c] = qw4_f2bf(__fmul_rn(m, qw4_sigmoid(qw4_bf2f(zr[c]))));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_hc_lowrank_act. Grid (ceil(max(rank, hc) / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_hc_lowrank_act(const uint16_t* d, uint16_t* a, const uint16_t* inj_raw, uint16_t* inj, Qw4HcActParams p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= p.rows) {
        return;
    }
    const float hc = float(p.hc_count);
    if (i < p.rank) {
        const float dv = qw4_bf2f(d[uint64_t(r) * p.d_stride + i]);
        const float dq = qw4_rA(dv / hc);
        a[uint64_t(r) * p.a_stride + i] = qw4_f2bf(qw4_silu(dq));
    }
    if (p.has_inj != 0u && i < p.hc_count) {
        const float raw = qw4_bf2f(inj_raw[uint64_t(r) * p.inj_in_stride + i]);
        const float q   = qw4_rA(raw / hc);
        inj[uint64_t(r) * p.inj_out_stride + i] = qw4_f2bf(__fmul_rn(2.0f, qw4_rA(qw4_sigmoid(q))));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_hc_mix. Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_hc_mix(const uint16_t* nrm, const uint16_t* u, uint16_t* out, Qw4HcMixParams p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    float acc = 0.0f;
    for (uint32_t s = 0u; s < p.hc_count; ++s) {
        const uint64_t o  = uint64_t(s) * p.d_model + c;
        const float    m  = qw4_rA(qw4_sigmoid(qw4_bf2f(u[uint64_t(r) * p.u_row_stride + o])));
        const float    pv = qw4_rA(__fmul_rn(m, qw4_bf2f(nrm[uint64_t(r) * p.n_row_stride + o])));
        acc = __fadd_rn(acc, pv);
    }
    out[uint64_t(r) * p.out_stride + c] = qw4_f2bf(acc / float(p.hc_count));
}

// ---------------------------------------------------------------------------------------------------------------
// v0.12 qw4_hc_mix_vec8 (rollback: STATOR_NO_V12_NORM_HC_VEC=1). Grid (ceil((D / 8) / 256), rows) x 256.
// 16B vectorised loads/stores over 8 contiguous columns per stream; 0-bit identical to qw4_hc_mix.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_hc_mix_vec8(const uint16_t* nrm, const uint16_t* u, uint16_t* out, Qw4HcMixParams p) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (t >= (p.d_model >> 3) || r >= p.rows) {
        return;
    }
    const uint32_t c8     = t * 8u;
    float          acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < p.hc_count; ++s) {
        const uint64_t o  = uint64_t(s) * p.d_model + c8;
        const uint4    u4 = *reinterpret_cast<const uint4*>(u + uint64_t(r) * p.u_row_stride + o);
        const uint4    n4 = *reinterpret_cast<const uint4*>(nrm + uint64_t(r) * p.n_row_stride + o);
        float          uf[8];
        float          nf[8];
        qw4_unpack8(u4, uf);
        qw4_unpack8(n4, nf);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float m  = qw4_rA(qw4_sigmoid(uf[j]));
            const float pv = qw4_rA(__fmul_rn(m, nf[j]));
            acc[j]         = __fadd_rn(acc[j], pv);
        }
    }
    const float hc_f = float(p.hc_count);
    uint16_t    ob[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ob[j] = qw4_f2bf(acc[j] / hc_f);
    }
    *reinterpret_cast<uint4*>(out + uint64_t(r) * p.out_stride + c8) = qw4_pack8(ob);
}

// ---------------------------------------------------------------------------------------------------------------
// v0.11 qw4_hc_up_mix_nvfp4 (rollback: STATOR_NO_V11_HC_FUSE=1, gated by the caller). Fused NVFP4_G16 `up` GEMV +
// qw4_hc_mix: for column c of x_in, the L = rank / 32 lanes of one group compute u[s * D + c] for every stream s with
// EXACTLY the qw4_nvfp4_gemv_v16 per-row sequence of nvfp4_gemv_exact(up) (qw4_nvfp4_exact.cu, n = hc * D,
// k = rank in {64, 128, 256, 512} => nvfp4_v16_lanes(n, k) == k / 32, one 32-element chunk c = li per lane):
//   acc0 = fmaf chain over chunk elements 0..15, acc1 over 16..31 (both from 0.0f, element order 0..7 | 8..15 per
//   quarter), v = __fadd_rn(acc0, acc1), L-lane xor tree (offsets L/2 .. 1), u = rA(__fmul_rn(v, s_t)),
// same E2M1 / E4M3 dequant (sm_120+: cvt.rn.f16x2.e2m1x2 with -0 scrub + cvt.rn.f16x2.e4m3x2 + mul.rn.f16x2, exact;
// else scalar __fmul_rn(e2m1, e4m3)). It then applies the qw4_hc_mix element math verbatim (same TU, same helpers):
//   M_s = rA(sigmoid(u_s)), P_s = rA(M_s * N_s), acc = 0 + P_0 + .. + P_{hc-1} (__fadd_rn, ascending s),
//   x_in = rA(acc / float(hc)).
// The 4 [rank]-wide weight chunks of a lane stay packed in registers (5 words / stream) and are decoded per row; the
// row slice of `a` (<= 4 rows) is staged once per block as FP32 in swizzled float4 slots (conflict-free for the
// <= 8 distinct chunks a warp reads). Grid (ceil(D / (64 / L)), ceil(rows / 4)) x 64, dynamic SMEM nr * rank * 4 B.
// kHc: compile-time stream bound (4 => hc_count == 4, 8 => any hc_count <= 8, guarded block-uniformly).
// ---------------------------------------------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// 8 packed E2M1 nibbles x broadcast FP16x2 scale (s2 = (s, s)) -> 8 exact FP32 weights. Instruction-for-instruction
// copy of qw4n_v16_dq8_h2 (qw4_nvfp4_exact.cu): e2m1 * e4m3 has <= 6 significant bits, |.| in [2^-10, 2688] => exact.
__device__ __forceinline__ void qw4h_dq8_h2(uint32_t wpack, uint32_t s2, float* wf) {
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz); // E2M1 -0 -> +0
    uint32_t       h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(clean));
    uint32_t p0, p1, p2, p3;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p0) : "r"(h0), "r"(s2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p1) : "r"(h1), "r"(s2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p2) : "r"(h2), "r"(s2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p3) : "r"(h3), "r"(s2));
    __half2 q0, q1, q2, q3;
    std::memcpy(&q0, &p0, sizeof(q0));
    std::memcpy(&q1, &p1, sizeof(q1));
    std::memcpy(&q2, &p2, sizeof(q2));
    std::memcpy(&q3, &p3, sizeof(q3));
    const float2 f0 = __half22float2(q0);
    const float2 f1 = __half22float2(q1);
    const float2 f2 = __half22float2(q2);
    const float2 f3 = __half22float2(q3);
    wf[0] = f0.x;
    wf[1] = f0.y;
    wf[2] = f1.x;
    wf[3] = f1.y;
    wf[4] = f2.x;
    wf[5] = f2.y;
    wf[6] = f3.x;
    wf[7] = f3.y;
}
#else
// m >= 2: value = (1 + (m & 1) / 2) * 2^((m >> 1) - 1) (copy of qw4n_e2m1_to_f32).
__device__ __forceinline__ float qw4h_e2m1_to_f32(uint32_t c) {
    const uint32_t m    = c & 7u;
    const uint32_t mag  = (m < 2u) ? (m == 1u ? 0x3F000000u : 0u) : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    const uint32_t sign = (m != 0u) ? ((c & 8u) << 28) : 0u;
    return __uint_as_float(mag | sign);
}

// Scalar reference (bit-identical to the SM120+ hardware path; copy of qw4n_v16_dq8_scalar).
__device__ __forceinline__ void qw4h_dq8_scalar(uint32_t wpack, float sb, float* wf) {
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        wf[j] = __fmul_rn(qw4h_e2m1_to_f32((wpack >> (4u * j)) & 0xFu), sb);
    }
}
#endif

// float4 j (elements 4 j .. 4 j + 3) of chunk c at c * 8 + (j ^ (c & 7)) (== qw4n_v16_f32_slot).
__device__ __forceinline__ uint32_t qw4h_f32_slot(uint32_t c, uint32_t j) {
    return c * 8u + (j ^ (c & 7u));
}

template <uint32_t kHc>
__global__ void qw4_hc_up_mix_nvfp4(const uint16_t* a, const uint8_t* w, const uint8_t* sb, const float* s_tensor,
                                    const uint16_t* nrm, uint16_t* out, Qw4HcUpMixParams p) {
    extern __shared__ float4 qw4h_sa[]; // [nr][rank / 4] FP32, swizzled float4 slots
    const uint32_t tid = threadIdx.x;
    const uint32_t K   = p.rank;
    const uint32_t nf4 = K >> 2;
    const uint32_t r0  = blockIdx.y * kHcUpMixRowsPerBlock;
    const uint32_t nr  = qw4_minu(kHcUpMixRowsPerBlock, p.rows - r0); // block-uniform, >= 1

    const uint32_t L    = K >> 5;                     // lanes per column (== nvfp4_v16_lanes(hc * D, K))
    const uint32_t li   = tid & (L - 1u);             // chunk owned by this lane
    const uint32_t col  = blockIdx.x * (kHcUpMixThreads / L) + tid / L;
    const uint32_t c    = qw4_minu(col, p.d_model - 1u); // tail groups recompute the last column (never stored)
    const uint32_t hc   = p.hc_count;
    const bool     lead = li == 0u && col < p.d_model;
    const float    ts   = (s_tensor != nullptr) ? s_tensor[0] : p.tensor_scale;

    // Weight chunks first (in flight across the staging barrier). `__ldg` (not evict-first `__ldcs`): the grid.y row
    // slices re-read the same chunks from L2. The load path never changes the loaded bits.
    uint4 wq[kHc];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t sbv[kHc][2] = {};
#else
    float sbv[kHc][2] = {};
#endif
#pragma unroll
    for (uint32_t s = 0u; s < kHc; ++s) {
        wq[s] = make_uint4(0u, 0u, 0u, 0u);
        if (s < hc) { // block-uniform
            const uint64_t n  = uint64_t(s) * p.d_model + c;
            wq[s]             = __ldg(reinterpret_cast<const uint4*>(w + n * (K >> 1)) + li);
            const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sb + n * (K >> 4)) + li);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            uint32_t hs;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(s2));
            sbv[s][0] = (hs & 0x0000FFFFu) | (hs << 16);
            sbv[s][1] = (hs >> 16) | (hs & 0xFFFF0000u);
#else
            sbv[s][0] = qw4_e4m3_to_f32(uint32_t(s2) & 0xFFu);
            sbv[s][1] = qw4_e4m3_to_f32(uint32_t(s2) >> 8);
#endif
        }
    }

    for (uint32_t i = tid; i < nr * nf4; i += kHcUpMixThreads) {
        const uint32_t  r   = i / nf4;
        const uint32_t  f   = i - r * nf4;
        const uint32_t* a32 = reinterpret_cast<const uint32_t*>(a + uint64_t(r0 + r) * p.a_row_stride) + 2u * f;
        const uint32_t  lo  = __ldg(a32);
        const uint32_t  hi  = __ldg(a32 + 1u);
        qw4h_sa[r * nf4 + qw4h_f32_slot(f >> 3, f & 7u)] =
            make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u), __uint_as_float(hi << 16),
                        __uint_as_float(hi & 0xFFFF0000u));
    }
    __syncthreads();

#pragma unroll 1
    for (uint32_t r = 0u; r < nr; ++r) {
        const float4* xr  = qw4h_sa + r * nf4;
        float         acc = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < kHc; ++s) {
            if (s < hc) { // block-uniform: every lane joins the shuffles below
                const uint32_t qp[4] = {wq[s].x, wq[s].y, wq[s].z, wq[s].w};
                float          a0    = 0.0f;
                float          a1    = 0.0f;
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    float wf[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    qw4h_dq8_h2(qp[q], sbv[s][q >> 1], wf);
#else
                    qw4h_dq8_scalar(qp[q], sbv[s][q >> 1], wf);
#endif
                    const float4 lo    = xr[qw4h_f32_slot(li, 2u * q)];
                    const float4 hi    = xr[qw4h_f32_slot(li, 2u * q + 1u)];
                    const float  xf[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    float        t     = (q < 2u) ? a0 : a1;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        t = fmaf(wf[j], xf[j], t);
                    }
                    if (q < 2u) {
                        a0 = t;
                    } else {
                        a1 = t;
                    }
                }
                float v = __fadd_rn(a0, a1);
                for (uint32_t off = L >> 1; off != 0u; off >>= 1) {
                    v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, off));
                }
                const uint16_t u = qw4_f2bf(__fmul_rn(v, ts));
                if (lead) {
                    const uint64_t o  = uint64_t(s) * p.d_model + c;
                    const float    m  = qw4_rA(qw4_sigmoid(qw4_bf2f(u)));
                    const float    pv = qw4_rA(__fmul_rn(m, qw4_bf2f(nrm[uint64_t(r0 + r) * p.n_row_stride + o])));
                    acc = __fadd_rn(acc, pv);
                }
            }
        }
        if (lead) {
            out[uint64_t(r0 + r) * p.out_stride + c] = qw4_f2bf(acc / float(hc));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.17 qw4_hc_up_mix_v2 (rollback: STATOR_NO_V17_HC_UP_V2=1, gated by the caller). c = 1 decode / verify HcRead tail:
//   (1) qw4_hc_lowrank_act folded in: the block stages a_e = rA(silu(rA(d_e / hc))) (exact qw4_hc_lowrank_act element
//       math, BF16-rounded, then widened to FP32 exactly as v1 widens the BF16 `a` it reads) straight from `d`; the
//       x == 0 block of every grid.y slice mirrors those BF16 `a` rows to `a_out` (optional) and, iff has_inj, writes
//       inj_s = 2 * rA(sigmoid(rA(raw_s / hc))) for its rows (has_inj == 0 never touches `inj`).
//   (2) (column, stream) parallel: one L = rank / 32 lane group per (column c, stream s) instead of per column, so the
//       grid has hc x more lane groups (one stream's packed weights per lane instead of kHc). Each group runs the v1
//       per-stream sequence verbatim (same chunk, same dequant, same fmaf order, same L-lane xor tree, same u rounding,
//       M_s = rA(sigmoid(u_s)), P_s = rA(M_s * N_s)); P_s lands in SMEM and ONE thread per (row, column) forms
//       acc = 0 + P_0 + .. + P_{hc-1} (__fadd_rn, ascending s), x_in = rA(acc / float(hc)) => BITWISE == v1.
//   (3) N_s for every row of the slice is loaded into registers BEFORE the staging barrier (latency hidden behind the
//       activation staging); every per-row register array is indexed by compile-time constants (rows loop unrolled
//       x kHcUpMixRowsPerBlock with block-uniform guards) => LOCAL: 0.
// Block: kHcUpMixV2Threads threads = G = 128 / L lane groups = (G / kHc) columns x kHc stream slots (slots >= hc are
// dummies that still join every shuffle and never store). Grid (ceil(D / (G / kHc)), ceil(rows / 4)).
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kHcUpMixV2Threads   = 128u;
inline constexpr uint32_t kHcUpMixV2MaxGroups = kHcUpMixV2Threads / 2u; // L >= 2 (rank >= 64)

// v0.18 (kVec = true, rollback STATOR_NO_V18_HC_UP_V3=1 -> kVec = false, the untouched v0.17 staging): the activation
// staging loop runs one 16-byte `d` load per 8 BF16 (power-of-two rank => shift / mask instead of an integer divide),
// computes the identical per-element math (qw4_rA(d / hc) -> qw4_silu -> qw4_f2bf, same IEEE division / expf) with 8
// independent chains in flight, stores the widened FP32 as two swizzled float4 slots and mirrors `a_out` with one
// 16-byte store. Only the staging memory-op shape changes; the FMA chain, xor tree and stream sum are shared => BITWISE ==
// kVec = false. Host guard: rank % 8 == 0, d 16-byte aligned with d_stride % 8 == 0, a_out (if any) 16-byte aligned with
// a_stride % 8 == 0.
template <uint32_t kHc, bool kVec = false>
__launch_bounds__(kHcUpMixV2Threads)
__global__ void qw4_hc_up_mix_v2(const uint16_t* d, const uint16_t* inj_raw, uint16_t* inj, uint16_t* a_out, const uint8_t* w,
                     const uint8_t* sb, const float* s_tensor, const uint16_t* nrm, uint16_t* out, Qw4HcUpMixParams p,
                     Qw4HcActParams ap) {
    extern __shared__ float4 qw4h_sa[]; // [nr][rank / 4] FP32, swizzled float4 slots (same layout as v1)
    __shared__ float qw4h_sp[kHcUpMixRowsPerBlock * kHcUpMixV2MaxGroups]; // P_s per (row, lane group)
    const uint32_t tid = threadIdx.x;
    const uint32_t K   = p.rank;
    const uint32_t nf4 = K >> 2;
    const uint32_t r0  = blockIdx.y * kHcUpMixRowsPerBlock;
    const uint32_t nr  = qw4_minu(kHcUpMixRowsPerBlock, p.rows - r0); // block-uniform, >= 1
    const uint32_t hc  = p.hc_count;

    const uint32_t L    = K >> 5;                  // lanes per (column, stream) group
    const uint32_t G    = kHcUpMixV2Threads / L;   // lane groups per block
    const uint32_t cpb  = G / kHc;                 // columns per block (>= 1: L <= 16, kHc <= 8)
    const uint32_t li   = tid & (L - 1u);
    const uint32_t g    = tid / L;
    const uint32_t slot = g / cpb;                 // stream slot 0..kHc-1
    const uint32_t ci   = g - slot * cpb;
    const uint32_t col  = blockIdx.x * cpb + ci;
    const uint32_t c    = qw4_minu(col, p.d_model - 1u); // tail groups recompute the last column (never stored)
    const uint32_t s    = qw4_minu(slot, hc - 1u);       // dummy slots recompute the last stream (never stored)
    const bool     lead = li == 0u && slot < hc && col < p.d_model;
    const float    ts   = (s_tensor != nullptr) ? s_tensor[0] : p.tensor_scale;

    // Weight chunk + block scales of (s, c) first (in flight across the staging barrier); same loads as v1.
    const uint64_t n  = uint64_t(s) * p.d_model + c;
    const uint4    wq = __ldg(reinterpret_cast<const uint4*>(w + n * (K >> 1)) + li);
    const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sb + n * (K >> 4)) + li);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t hs;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(s2));
    const uint32_t sbv0 = (hs & 0x0000FFFFu) | (hs << 16);
    const uint32_t sbv1 = (hs >> 16) | (hs & 0xFFFF0000u);
#else
    const float sbv0 = qw4_e4m3_to_f32(uint32_t(s2) & 0xFFu);
    const float sbv1 = qw4_e4m3_to_f32(uint32_t(s2) >> 8);
#endif

    // N_s rows of this slice into registers before the barrier (lead lanes only; constant indices).
    float nv[kHcUpMixRowsPerBlock];
#pragma unroll
    for (uint32_t r = 0u; r < kHcUpMixRowsPerBlock; ++r) {
        nv[r] = 0.0f;
        if (lead && r < nr) {
            nv[r] = qw4_bf2f(nrm[uint64_t(r0 + r) * p.n_row_stride + uint64_t(s) * p.d_model + c]);
        }
    }

    // qw4_hc_lowrank_act (a part) staged as FP32 of the BF16-rounded activation.
    const float hcf    = float(ap.hc_count);
    const bool  mirror = blockIdx.x == 0u && a_out != nullptr;
    if constexpr (kVec) {
        const uint32_t n8  = K >> 3;                       // power of two (rank 64 | 128 | 256 | 512)
        const uint32_t n8s = uint32_t(__ffs(int(n8))) - 1u; // log2(n8)
        for (uint32_t i = tid; i < nr * n8; i += kHcUpMixV2Threads) {
            const uint32_t r   = i >> n8s;
            const uint32_t e8  = i & (n8 - 1u);
            const uint4    dq4 = __ldg(reinterpret_cast<const uint4*>(d + uint64_t(r0 + r) * ap.d_stride) + e8);
            float          df[8];
            qw4_unpack8(dq4, df);
            uint16_t ab[8];
            float    af[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float dq = qw4_rA(df[j] / hcf);
                ab[j]          = qw4_f2bf(qw4_silu(dq));
                af[j]          = qw4_bf2f(ab[j]);
            }
            const uint32_t f0 = e8 * 2u; // float4 index of elements 8 * e8 .. 8 * e8 + 3; f0 + 1 holds the upper four
            qw4h_sa[r * nf4 + qw4h_f32_slot(f0 >> 3, f0 & 7u)]                = make_float4(af[0], af[1], af[2], af[3]);
            qw4h_sa[r * nf4 + qw4h_f32_slot((f0 + 1u) >> 3, (f0 + 1u) & 7u)] = make_float4(af[4], af[5], af[6], af[7]);
            if (mirror) {
                *(reinterpret_cast<uint4*>(a_out + uint64_t(r0 + r) * ap.a_stride) + e8) = qw4_pack8(ab);
            }
        }
    } else {
        float* sa1 = reinterpret_cast<float*>(qw4h_sa);
        for (uint32_t i = tid; i < nr * K; i += kHcUpMixV2Threads) {
            const uint32_t r  = i / K;
            const uint32_t e  = i - r * K;
            const float    dv = qw4_bf2f(__ldg(d + uint64_t(r0 + r) * ap.d_stride + e));
            const float    dq = qw4_rA(dv / hcf);
            const uint16_t ab = qw4_f2bf(qw4_silu(dq));
            const uint32_t f  = e >> 2;
            sa1[(r * nf4 + qw4h_f32_slot(f >> 3, f & 7u)) * 4u + (e & 3u)] = qw4_bf2f(ab);
            if (mirror) {
                a_out[uint64_t(r0 + r) * ap.a_stride + e] = ab;
            }
        }
    }
    // qw4_hc_lowrank_act (inj part), x == 0 block of each row slice.
    if (blockIdx.x == 0u && ap.has_inj != 0u && inj != nullptr) {
        for (uint32_t i = tid; i < nr * ap.hc_count; i += kHcUpMixV2Threads) {
            const uint32_t r   = i / ap.hc_count;
            const uint32_t j   = i - r * ap.hc_count;
            const float    raw = qw4_bf2f(inj_raw[uint64_t(r0 + r) * ap.inj_in_stride + j]);
            const float    q   = qw4_rA(raw / hcf);
            inj[uint64_t(r0 + r) * ap.inj_out_stride + j] = qw4_f2bf(__fmul_rn(2.0f, qw4_rA(qw4_sigmoid(q))));
        }
    }
    __syncthreads();

    const uint32_t qp[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
    for (uint32_t r = 0u; r < kHcUpMixRowsPerBlock; ++r) {
        if (r < nr) { // block-uniform: every lane joins the shuffles below
            const float4* xr = qw4h_sa + r * nf4;
            float         a0 = 0.0f;
            float         a1 = 0.0f;
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                float wf[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                qw4h_dq8_h2(qp[q], (q >> 1) == 0u ? sbv0 : sbv1, wf);
#else
                qw4h_dq8_scalar(qp[q], (q >> 1) == 0u ? sbv0 : sbv1, wf);
#endif
                const float4 lo    = xr[qw4h_f32_slot(li, 2u * q)];
                const float4 hi    = xr[qw4h_f32_slot(li, 2u * q + 1u)];
                const float  xf[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                float        t     = (q < 2u) ? a0 : a1;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    t = fmaf(wf[j], xf[j], t);
                }
                if (q < 2u) {
                    a0 = t;
                } else {
                    a1 = t;
                }
            }
            float v = __fadd_rn(a0, a1);
            for (uint32_t off = L >> 1; off != 0u; off >>= 1) {
                v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, off));
            }
            const uint16_t u = qw4_f2bf(__fmul_rn(v, ts));
            if (lead) {
                const float m = qw4_rA(qw4_sigmoid(qw4_bf2f(u)));
                qw4h_sp[r * kHcUpMixV2MaxGroups + g] = qw4_rA(__fmul_rn(m, nv[r]));
            }
        }
    }
    __syncthreads();

    // Ascending-s combine, one thread per (row, column) of the block.
    for (uint32_t i = tid; i < nr * cpb; i += kHcUpMixV2Threads) {
        const uint32_t r  = i / cpb;
        const uint32_t cc = i - r * cpb;
        const uint32_t oc = blockIdx.x * cpb + cc;
        if (oc < p.d_model) {
            float acc = 0.0f;
            for (uint32_t ss = 0u; ss < hc; ++ss) {
                acc = __fadd_rn(acc, qw4h_sp[r * kHcUpMixV2MaxGroups + ss * cpb + cc]);
            }
            out[uint64_t(r0 + r) * p.out_stride + oc] = qw4_f2bf(acc / float(hc));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.21 qw4_hc_up_mix_v21 (rollback: STATOR_NO_V21_C1_HC_FUSE=1 -> qw4_hc_up_mix_v2). IEEE-strict, 0-bit identical
// to qw4_hc_up_mix_v2 / qw4_hc_up_mix_nvfp4 + qw4_hc_lowrank_act:
//   (1) 256 threads x kHcUpMixV21Tiles (2) tiles per CTA => 4x fewer CTAs (128 vs 512 at D = 2048, K = 256, HC = 4),
//       eliminating 4x redundant silu(d / hc) work and saturating all 256 threads during activation staging (1 silu
//       per thread per row at K = 256 instead of 8 serial silus on 32 threads with 96 idle).
//   (2) Coalesced 16-byte uint4 staging of `nrm` into dynamic SMEM (with bounds-safe scalar fallback for unaligned or
//       tail blocks), removing the scattered 2-byte lead-lane global loads and per-row register pressure.
//   (3) Inverted (quarter q outer, row r inner) weight-decode reuse: each 8-element E2M1 quarter is decoded ONCE per
//       weight tile and reused across all nr rows (kMaxR in {1, 4, 8} => rows <= 8 read W_up once in a single grid.y
//       slice), while keeping the exact per-row fmaf chain, L-lane xor butterfly, u rounding, M_s, P_s, and ascending-s
//       sum order => 0-bit identical.
//   (4) Exact power-of-two hc_count division replaced with IEEE-identical __fmul_rn(., 1/hc) (2^-k exact in IEEE 754;
//       non-power-of-two hc_count keeps IEEE FP32 division).
// Dynamic SMEM <= 17,920 B across all valid shapes (K <= 512, kMaxR <= 8, HC <= 8): CUDA-Graph capture safe.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kHcUpMixV21Threads = 256u;
inline constexpr uint32_t kHcUpMixV21Tiles   = 2u;

template <uint32_t kHc, uint32_t kMaxR, bool kFuseAct = true>
__launch_bounds__(kHcUpMixV21Threads, kMaxR <= 4u ? 3 : 2)
__global__ void qw4_hc_up_mix_v21(const uint16_t* d, const uint16_t* inj_raw, uint16_t* inj, uint16_t* a_out,
                                  const uint8_t* w, const uint8_t* sb, const float* s_tensor, const uint16_t* nrm,
                                  uint16_t* out, Qw4HcUpMixParams p, Qw4HcActParams ap) {
    static_assert(kHc == 4u || kHc == 8u, "qw4_hc_up_mix_v21: kHc must be 4 or 8");
    static_assert(kMaxR == 1u || kMaxR == 4u || kMaxR == 8u, "qw4_hc_up_mix_v21: kMaxR must be 1, 4 or 8");
    extern __shared__ uint8_t qw4h_v21_smem[];

    const uint32_t tid      = threadIdx.x;
    const uint32_t K        = p.rank;
    const uint32_t nf4      = K >> 2;
    const uint32_t r0       = blockIdx.y * kMaxR;
    const uint32_t nr       = qw4_minu(kMaxR, p.rows - r0); // block-uniform, 1..kMaxR
    const uint32_t hc       = p.hc_count;
    const uint32_t L        = K >> 5;                       // 2 | 4 | 8 | 16 (power of 2)
    const uint32_t lshift   = uint32_t(__ffs(int(L))) - 1u;
    const uint32_t G        = kHcUpMixV21Threads >> lshift; // 128 | 64 | 32 | 16 (power of 2)
    const uint32_t cpb_step = G / kHc;                      // >= 2 (power of 2)
    const uint32_t cshift   = uint32_t(__ffs(int(cpb_step))) - 1u;
    const uint32_t cpb      = kHcUpMixV21Tiles * cpb_step;  // power of 2
    const uint32_t cpbshift = cshift + 1u;
    const uint32_t li       = tid & (L - 1u);
    const uint32_t g        = tid >> lshift;
    const uint32_t slot     = g >> cshift;                  // 0 .. kHc - 1
    const uint32_t ci       = g & (cpb_step - 1u);
    const uint32_t col0     = blockIdx.x * cpb;
    const uint32_t s        = qw4_minu(slot, hc - 1u);
    const float    ts       = (s_tensor != nullptr) ? s_tensor[0] : p.tensor_scale;

    // Dynamic SMEM slices (all >= 128B aligned because K >= 64 and G >= 16).
    const size_t sa_bytes = size_t(nr) * K * sizeof(float);
    const size_t sp_bytes = size_t(nr) * (kHcUpMixV21Tiles * G) * sizeof(float);
    float4*      sa       = reinterpret_cast<float4*>(qw4h_v21_smem);
    float*       sp       = reinterpret_cast<float*>(qw4h_v21_smem + sa_bytes);
    uint16_t*    s_nrm    = reinterpret_cast<uint16_t*>(qw4h_v21_smem + sa_bytes + sp_bytes);

    // Issue both weight tiles up front so DRAM weight loads overlap with nrm + silu staging.
    uint4 wq[kHcUpMixV21Tiles];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t sbv[kHcUpMixV21Tiles][2];
#else
    float sbv[kHcUpMixV21Tiles][2];
#endif
#pragma unroll
    for (uint32_t t = 0u; t < kHcUpMixV21Tiles; ++t) {
        const uint32_t col_t = col0 + t * cpb_step + ci;
        const uint32_t c_t   = qw4_minu(col_t, p.d_model - 1u);
        const uint64_t n_t   = uint64_t(s) * p.d_model + c_t;
        wq[t]                = __ldg(reinterpret_cast<const uint4*>(w + n_t * (K >> 1)) + li);
        const uint16_t s2    = __ldg(reinterpret_cast<const uint16_t*>(sb + n_t * (K >> 4)) + li);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t hs;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs) : "h"(s2));
        sbv[t][0] = (hs & 0x0000FFFFu) | (hs << 16);
        sbv[t][1] = (hs >> 16) | (hs & 0xFFFF0000u);
#else
        sbv[t][0] = qw4_e4m3_to_f32(uint32_t(s2) & 0xFFu);
        sbv[t][1] = qw4_e4m3_to_f32(uint32_t(s2) >> 8);
#endif
    }

    // Coalesced 16B uint4 staging of nrm[r0..r0+nr-1, 0..hc-1, col0..col0+cpb-1] into SMEM (scalar fallback for
    // unaligned / partial tail blocks).
    const bool nrm_vec16 = ((reinterpret_cast<uintptr_t>(nrm) & 15u) == 0u) && ((p.n_row_stride & 7u) == 0u) &&
                           ((p.d_model & 7u) == 0u) && ((cpb & 7u) == 0u) && (col0 + cpb <= p.d_model);
    if (nrm_vec16) {
        const uint32_t cpb8      = cpb >> 3;
        const uint32_t cpb8shift = cpbshift - 3u;
        const uint32_t tot8      = nr * hc * cpb8;
        for (uint32_t i = tid; i < tot8; i += kHcUpMixV21Threads) {
            const uint32_t q    = i >> cpb8shift;
            const uint32_t v8   = i & (cpb8 - 1u);
            const uint32_t r    = (kHc == 4u) ? (q >> 2) : (q / hc);
            const uint32_t ss   = (kHc == 4u) ? (q & 3u) : (q - r * hc);
            const uint64_t goff = uint64_t(r0 + r) * p.n_row_stride + uint64_t(ss) * p.d_model + col0 + v8 * 8u;
            *reinterpret_cast<uint4*>(&s_nrm[(r * hc + ss) * cpb + v8 * 8u]) =
                __ldg(reinterpret_cast<const uint4*>(nrm + goff));
        }
    } else {
        const uint32_t tot = nr * hc * cpb;
        for (uint32_t i = tid; i < tot; i += kHcUpMixV21Threads) {
            const uint32_t q  = i >> cpbshift;
            const uint32_t cc = i & (cpb - 1u);
            const uint32_t r  = (kHc == 4u) ? (q >> 2) : (q / hc);
            const uint32_t ss = (kHc == 4u) ? (q & 3u) : (q - r * hc);
            const uint32_t oc = col0 + cc;
            s_nrm[(r * hc + ss) * cpb + cc] =
                (oc < p.d_model) ? __ldg(nrm + uint64_t(r0 + r) * p.n_row_stride + uint64_t(ss) * p.d_model + oc)
                                 : uint16_t(0u);
        }
    }

    // Activation staging: kFuseAct == true computes qw4_hc_lowrank_act from `d` (+ optional a_out mirror & inj);
    // kFuseAct == false loads pre-computed BF16 `a` (passed via `d`) into the identical swizzled float4 slots.
    const float    hcf     = float(hc);
    const bool     hc_pow2 = (hc & (hc - 1u)) == 0u;
    const float    inv_hc  = 1.0f / hcf; // exact 2^-k when hc_pow2 (hc_count in {1, 2, 4, 8})
    const uint32_t kshift  = uint32_t(__ffs(int(K))) - 1u;
    if constexpr (kFuseAct) {
        const bool mirror = blockIdx.x == 0u && a_out != nullptr;
        float*     sa1    = reinterpret_cast<float*>(sa);
        for (uint32_t i = tid; i < nr * K; i += kHcUpMixV21Threads) {
            const uint32_t r  = i >> kshift;
            const uint32_t e  = i & (K - 1u);
            const float    dv = qw4_bf2f(__ldg(d + uint64_t(r0 + r) * ap.d_stride + e));
            const float    dq = hc_pow2 ? qw4_rA(__fmul_rn(dv, inv_hc)) : qw4_rA(dv / hcf);
            const uint16_t ab = qw4_f2bf(qw4_silu(dq));
            const uint32_t f  = e >> 2;
            sa1[(r * nf4 + qw4h_f32_slot(f >> 3, f & 7u)) * 4u + (e & 3u)] = qw4_bf2f(ab);
            if (mirror) {
                a_out[uint64_t(r0 + r) * ap.a_stride + e] = ab;
            }
        }
        // qw4_hc_lowrank_act (inj part), x == 0 block of each row slice.
        if (blockIdx.x == 0u && ap.has_inj != 0u && inj != nullptr) {
            for (uint32_t i = tid; i < nr * ap.hc_count; i += kHcUpMixV21Threads) {
                const uint32_t r   = (kHc == 4u) ? (i >> 2) : (i / ap.hc_count);
                const uint32_t j   = (kHc == 4u) ? (i & 3u) : (i - r * ap.hc_count);
                const float    raw = qw4_bf2f(inj_raw[uint64_t(r0 + r) * ap.inj_in_stride + j]);
                const float    q   = hc_pow2 ? qw4_rA(__fmul_rn(raw, inv_hc)) : qw4_rA(raw / hcf);
                inj[uint64_t(r0 + r) * ap.inj_out_stride + j] = qw4_f2bf(__fmul_rn(2.0f, qw4_rA(qw4_sigmoid(q))));
            }
        }
    } else {
        (void)inj_raw;
        (void)inj;
        (void)a_out;
        (void)ap;
        const uint32_t nf4shift = kshift - 2u;
        for (uint32_t i = tid; i < nr * nf4; i += kHcUpMixV21Threads) {
            const uint32_t  r   = i >> nf4shift;
            const uint32_t  f   = i & (nf4 - 1u);
            const uint32_t* a32 = reinterpret_cast<const uint32_t*>(d + uint64_t(r0 + r) * p.a_row_stride) + 2u * f;
            const uint32_t  lo  = __ldg(a32);
            const uint32_t  hi  = __ldg(a32 + 1u);
            sa[r * nf4 + qw4h_f32_slot(f >> 3, f & 7u)] =
                make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u), __uint_as_float(hi << 16),
                            __uint_as_float(hi & 0xFFFF0000u));
        }
    }
    __syncthreads();

    // Weight-decode-reused GEMV + sigmoid + P_s into SMEM across both tiles (exact per-row fmaf & xor order).
#pragma unroll
    for (uint32_t t = 0u; t < kHcUpMixV21Tiles; ++t) {
        const uint32_t qp[4] = {wq[t].x, wq[t].y, wq[t].z, wq[t].w};
        float          a0[kMaxR];
        float          a1[kMaxR];
#pragma unroll
        for (uint32_t r = 0u; r < kMaxR; ++r) {
            a0[r] = 0.0f;
            a1[r] = 0.0f;
        }
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            float wf[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            qw4h_dq8_h2(qp[q], (q >> 1) == 0u ? sbv[t][0] : sbv[t][1], wf);
#else
            qw4h_dq8_scalar(qp[q], (q >> 1) == 0u ? sbv[t][0] : sbv[t][1], wf);
#endif
            const uint32_t s_lo = qw4h_f32_slot(li, 2u * q);
            const uint32_t s_hi = qw4h_f32_slot(li, 2u * q + 1u);
#pragma unroll
            for (uint32_t r = 0u; r < kMaxR; ++r) {
                if (r < nr) { // block-uniform
                    const float4 lo  = sa[r * nf4 + s_lo];
                    const float4 hi  = sa[r * nf4 + s_hi];
                    float        acc = (q < 2u) ? a0[r] : a1[r];
                    acc              = fmaf(wf[0], lo.x, acc);
                    acc              = fmaf(wf[1], lo.y, acc);
                    acc              = fmaf(wf[2], lo.z, acc);
                    acc              = fmaf(wf[3], lo.w, acc);
                    acc              = fmaf(wf[4], hi.x, acc);
                    acc              = fmaf(wf[5], hi.y, acc);
                    acc              = fmaf(wf[6], hi.z, acc);
                    acc              = fmaf(wf[7], hi.w, acc);
                    if (q < 2u) {
                        a0[r] = acc;
                    } else {
                        a1[r] = acc;
                    }
                }
            }
        }
        const uint32_t cc_t   = t * cpb_step + ci;
        const uint32_t col_t  = col0 + cc_t;
        const bool     lead_t = (li == 0u) && (slot < hc) && (col_t < p.d_model);
#pragma unroll
        for (uint32_t r = 0u; r < kMaxR; ++r) {
            if (r < nr) { // block-uniform: every lane joins the shuffles below
                float v = __fadd_rn(a0[r], a1[r]);
                for (uint32_t off = L >> 1; off != 0u; off >>= 1) {
                    v = __fadd_rn(v, __shfl_xor_sync(kQw4FullMask, v, off));
                }
                const uint16_t u = qw4_f2bf(__fmul_rn(v, ts));
                if (lead_t) {
                    const float m  = qw4_rA(qw4_sigmoid(qw4_bf2f(u)));
                    const float nv = qw4_bf2f(s_nrm[(r * hc + s) * cpb + cc_t]);
                    sp[r * (kHcUpMixV21Tiles * G) + t * G + g] = qw4_rA(__fmul_rn(m, nv));
                }
            }
        }
    }
    __syncthreads();

    // Ascending-s combine, one thread per (row, column) of the block (coalesced stores).
    for (uint32_t i = tid; i < nr * cpb; i += kHcUpMixV21Threads) {
        const uint32_t r  = i >> cpbshift;
        const uint32_t cc = i & (cpb - 1u);
        const uint32_t oc = col0 + cc;
        if (oc < p.d_model) {
            const uint32_t t_idx = cc >> cshift;
            const uint32_t ci_l  = cc & (cpb_step - 1u);
            const float*   sp_rt = sp + r * (kHcUpMixV21Tiles * G) + t_idx * G;
            float          acc   = 0.0f;
            for (uint32_t ss = 0u; ss < hc; ++ss) {
                acc = __fadd_rn(acc, sp_rt[ss * cpb_step + ci_l]);
            }
            const float avg = hc_pow2 ? __fmul_rn(acc, inv_hc) : (acc / float(hc));
            out[uint64_t(r0 + r) * p.out_stride + oc] = qw4_f2bf(avg);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_hc_write. Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_hc_write(uint16_t* hx, const uint16_t* y, const uint16_t* inj, Qw4HcWriteParams p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    const float yv = qw4_bf2f(y[uint64_t(r) * p.y_stride + c]);
    for (uint32_t s = 0u; s < p.hc_count; ++s) {
        const uint64_t xi = uint64_t(r) * p.x_row_stride + uint64_t(s) * p.d_model + c;
        hx[xi] = qw4_hc_write_elem(hx[xi], yv, qw4_bf2f(inj[uint64_t(r) * p.inj_stride + s]));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_embed_hc_init. Out-of-range ids produce zeros. Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_embed_hc_init(const int32_t* ids, const uint16_t* embed, uint16_t* hx, Qw4EmbedParams p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    const int32_t  id = ids[r];
    const uint16_t v  = (id >= 0 && uint32_t(id) < p.vocab) ? embed[uint64_t(id) * p.d_model + c] : uint16_t(0);
    for (uint32_t s = 0u; s < p.hc_count; ++s) {
        hx[uint64_t(r) * p.x_row_stride + uint64_t(s) * p.d_model + c] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_rope64. In-place (x == y) is allowed: each thread reads then writes only its own elements (no __restrict__).
// Grid (heads, rows) x 64.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_rope64(const uint16_t* x, const int32_t* pos, const float* inv_freq, uint16_t* y, Qw4RopeParams p) {
    const uint32_t h   = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint16_t* xr = x + uint64_t(r) * p.x_row_stride + uint64_t(h) * p.x_head_stride;
    uint16_t*       yr = y + uint64_t(r) * p.y_row_stride + uint64_t(h) * p.y_head_stride;
    if (tid < QW4_ROT_PAIRS) {
        const uint32_t i    = tid;
        uint32_t       axis = 0u;
        if ((i % 3u) == 1u && i < 3u * p.sec_h) {
            axis = 1u;
        } else if ((i % 3u) == 2u && i < 3u * p.sec_w) {
            axis = 2u;
        }
        const float theta = __fmul_rn(float(pos[uint64_t(axis) * p.pos_stride + r]), inv_freq[i]);
        const float x1    = qw4_bf2f(xr[i]);
        const float x2    = qw4_bf2f(xr[i + QW4_ROT_PAIRS]);
        uint16_t    y1;
        uint16_t    y2;
        qw4_rope_pair(x1, x2, theta, y1, y2);
        yr[i]                 = y1;
        yr[i + QW4_ROT_PAIRS] = y2;
    }
    for (uint32_t d = QW4_ROT_DIM + tid; d < p.head_dim; d += 64u) {
        yr[d] = xr[d];
    }
}

// ===============================================================================================================
// Host launchers
// ===============================================================================================================
cudaError_t launch_rmsnorm(cudaStream_t s, const Qw4RmsNormParams& p, const uint16_t* x, const uint16_t* w,
                           uint16_t* y) {
    const bool vec16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) &&
                       (((p.x_row_stride | p.x_seg_stride | p.y_row_stride | p.y_seg_stride) & 7u) == 0u);
    const bool stream = vec16 && (p.rows >= 32u) && !norm_hc_vec_disabled();
    if (stream && p.seg_len == 2048u) {
        qw4_rmsnorm_vec2048<1u, true><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (stream && p.seg_len == 4096u) {
        qw4_rmsnorm_vec2048<2u, true><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (stream && p.seg_len == 8192u) {
        qw4_rmsnorm_vec2048<4u, true><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (vec16 && p.seg_len == 2048u) {
        qw4_rmsnorm_vec2048<1u, false><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (vec16 && p.seg_len == 4096u) {
        qw4_rmsnorm_vec2048<2u, false><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (vec16 && p.seg_len == 8192u) {
        qw4_rmsnorm_vec2048<4u, false><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else {
        qw4_rmsnorm<<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    }
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_gated(cudaStream_t s, const Qw4GatedNormParams& p, const uint16_t* x, const uint16_t* z,
                                 const uint16_t* w, uint16_t* y) {
    qw4_rmsnorm_gated<<<dim3(p.heads, p.rows), dim3(32), 0, s>>>(x, z, w, y, p);
    return cudaGetLastError();
}

cudaError_t launch_hc_lowrank_act(cudaStream_t s, const Qw4HcActParams& p, const uint16_t* d, uint16_t* a,
                                  const uint16_t* inj_raw, uint16_t* inj) {
    const uint32_t gx = qw4_ceil_div(qw4_maxu(p.rank, p.hc_count), 256u);
    qw4_hc_lowrank_act<<<dim3(gx, p.rows), dim3(256), 0, s>>>(d, a, inj_raw, inj, p);
    return cudaGetLastError();
}

cudaError_t launch_hc_mix(cudaStream_t s, const Qw4HcMixParams& p, const uint16_t* nrm, const uint16_t* u,
                          uint16_t* out) {
    const bool use_vec8 = !norm_hc_vec_disabled() && (p.d_model % 8u == 0u) && (p.n_row_stride % 8u == 0u) &&
                          (p.u_row_stride % 8u == 0u) && (p.out_stride % 8u == 0u) &&
                          ((reinterpret_cast<uintptr_t>(nrm) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(u) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (use_vec8) {
        qw4_hc_mix_vec8<<<dim3(qw4_ceil_div(p.d_model / 8u, 256u), p.rows), dim3(256), 0, s>>>(nrm, u, out, p);
        return cudaGetLastError();
    }
    qw4_hc_mix<<<dim3(qw4_ceil_div(p.d_model, 256u), p.rows), dim3(256), 0, s>>>(nrm, u, out, p);
    return cudaGetLastError();
}

// Preconditions (validated by Qwen4Kernels::hc_up_mix_nvfp4): hc_up_mix_nvfp4_shape_ok, a 4-byte aligned with an even
// row stride, w 16-byte aligned, sb 2-byte aligned. Dynamic SMEM <= 18 KiB (no opt-in attribute, so the launch is
// CUDA-Graph-capture safe). v0.21 (rollback STATOR_NO_V21_C1_HC_FUSE=1): dispatches qw4_hc_up_mix_v21<kHc, kMaxR, false>
// so R = 5..8 (`c=1 --spec mtp` at 4K) read W_up ONCE (grid.y = 1) with weight-decode reuse & coalesced uint4 nrm.
cudaError_t launch_hc_up_mix_nvfp4(cudaStream_t s, const Qw4HcUpMixParams& p, const uint16_t* a, const uint8_t* w,
                                   const uint8_t* sb, const float* s_tensor, const uint16_t* nrm, uint16_t* out) {
    const uint32_t L   = p.rank >> 5;
    const uint32_t kHc = (p.hc_count == 4u) ? 4u : 8u;
    if (!c1_hc_fuse_v21_disabled()) {
        const uint32_t       G        = kHcUpMixV21Threads / L;
        const uint32_t       cpb_step = G / kHc;
        const uint32_t       cpb      = kHcUpMixV21Tiles * cpb_step;
        const uint32_t       max_r    = (p.rows == 1u) ? 1u : (p.rows <= 4u ? 4u : 8u);
        const uint32_t       nr_max   = qw4_minu(p.rows, max_r);
        const dim3           grid(qw4_ceil_div(p.d_model, cpb), qw4_ceil_div(p.rows, max_r));
        const size_t         smem = size_t(nr_max) * p.rank * sizeof(float) +
                            size_t(nr_max) * (kHcUpMixV21Tiles * G) * sizeof(float) +
                            size_t(nr_max) * p.hc_count * cpb * sizeof(uint16_t);
        const Qw4HcActParams ap{};
        if (kHc == 4u) {
            if (max_r == 1u) {
                qw4_hc_up_mix_v21<4u, 1u, false><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    a, nullptr, nullptr, nullptr, w, sb, s_tensor, nrm, out, p, ap);
            } else if (max_r == 4u) {
                qw4_hc_up_mix_v21<4u, 4u, false><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    a, nullptr, nullptr, nullptr, w, sb, s_tensor, nrm, out, p, ap);
            } else {
                qw4_hc_up_mix_v21<4u, 8u, false><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    a, nullptr, nullptr, nullptr, w, sb, s_tensor, nrm, out, p, ap);
            }
        } else {
            if (max_r == 1u) {
                qw4_hc_up_mix_v21<8u, 1u, false><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    a, nullptr, nullptr, nullptr, w, sb, s_tensor, nrm, out, p, ap);
            } else if (max_r == 4u) {
                qw4_hc_up_mix_v21<8u, 4u, false><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    a, nullptr, nullptr, nullptr, w, sb, s_tensor, nrm, out, p, ap);
            } else {
                qw4_hc_up_mix_v21<8u, 8u, false><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    a, nullptr, nullptr, nullptr, w, sb, s_tensor, nrm, out, p, ap);
            }
        }
        const cudaError_t err = cudaGetLastError();
        if (err == cudaSuccess) {
            g_v21_hc_up_mix_launches.fetch_add(1u, std::memory_order_relaxed);
        }
        return err;
    }
    const dim3   grid(qw4_ceil_div(p.d_model, kHcUpMixThreads / L), qw4_ceil_div(p.rows, kHcUpMixRowsPerBlock));
    const size_t smem = size_t(qw4_minu(p.rows, kHcUpMixRowsPerBlock)) * p.rank * sizeof(float);
    if (p.hc_count == 4u) {
        qw4_hc_up_mix_nvfp4<4u><<<grid, dim3(kHcUpMixThreads), smem, s>>>(a, w, sb, s_tensor, nrm, out, p);
    } else {
        qw4_hc_up_mix_nvfp4<8u><<<grid, dim3(kHcUpMixThreads), smem, s>>>(a, w, sb, s_tensor, nrm, out, p);
    }
    return cudaGetLastError();
}

// The single predicate that picks the vectorised staging (exported so the test can assert the guard itself): live
// rollback flag clear, rank % 8 == 0, d 16-byte aligned with d_stride % 8 == 0, a_out (if any) 16-byte aligned with
// a_stride % 8 == 0.
bool qw4_v18_hc_up_vec_selected(uint32_t rank, uint32_t d_stride, uint32_t a_stride, const void* d, const void* a_out) {
    // rank >= 8 and a power of two: the kernel indexes with n8 = rank / 8 via shift / mask.
    return !hc_up_v3_disabled() && (rank >= 8u) && ((rank & (rank - 1u)) == 0u) && ((d_stride & 7u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(d) & 15u) == 0u) &&
           (a_out == nullptr || (((a_stride & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(a_out) & 15u) == 0u)));
}

// v0.17 / v0.21. Preconditions (validated by stator::qwen4::hc_up_mix_v2): hc_up_mix_nvfp4_shape_ok, w 16-byte aligned,
// sb 2-byte aligned, ap.{rows, rank, hc_count} == p.{rows, rank, hc_count}. Dynamic SMEM <= 18 KiB (no opt-in
// attribute: CUDA-Graph-capture safe).
cudaError_t launch_hc_up_mix_v2(cudaStream_t s, const Qw4HcUpMixParams& p, const Qw4HcActParams& ap,
                                const uint16_t* d, const uint16_t* inj_raw, uint16_t* inj, uint16_t* a_out,
                                const uint8_t* w, const uint8_t* sb, const float* s_tensor, const uint16_t* nrm,
                                uint16_t* out) {
    const uint32_t L   = p.rank >> 5;
    const uint32_t kHc = (p.hc_count == 4u) ? 4u : 8u;
    if (!c1_hc_fuse_v21_disabled()) {
        const uint32_t G        = kHcUpMixV21Threads / L;
        const uint32_t cpb_step = G / kHc;
        const uint32_t cpb      = kHcUpMixV21Tiles * cpb_step;
        const uint32_t max_r    = (p.rows == 1u) ? 1u : (p.rows <= 4u ? 4u : 8u);
        const uint32_t nr_max   = qw4_minu(p.rows, max_r);
        const dim3     grid(qw4_ceil_div(p.d_model, cpb), qw4_ceil_div(p.rows, max_r));
        const size_t   smem = size_t(nr_max) * p.rank * sizeof(float) +
                            size_t(nr_max) * (kHcUpMixV21Tiles * G) * sizeof(float) +
                            size_t(nr_max) * p.hc_count * cpb * sizeof(uint16_t);
        if (kHc == 4u) {
            if (max_r == 1u) {
                qw4_hc_up_mix_v21<4u, 1u><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    d, inj_raw, inj, a_out, w, sb, s_tensor, nrm, out, p, ap);
            } else if (max_r == 4u) {
                qw4_hc_up_mix_v21<4u, 4u><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    d, inj_raw, inj, a_out, w, sb, s_tensor, nrm, out, p, ap);
            } else {
                qw4_hc_up_mix_v21<4u, 8u><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    d, inj_raw, inj, a_out, w, sb, s_tensor, nrm, out, p, ap);
            }
        } else {
            if (max_r == 1u) {
                qw4_hc_up_mix_v21<8u, 1u><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    d, inj_raw, inj, a_out, w, sb, s_tensor, nrm, out, p, ap);
            } else if (max_r == 4u) {
                qw4_hc_up_mix_v21<8u, 4u><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    d, inj_raw, inj, a_out, w, sb, s_tensor, nrm, out, p, ap);
            } else {
                qw4_hc_up_mix_v21<8u, 8u><<<grid, dim3(kHcUpMixV21Threads), smem, s>>>(
                    d, inj_raw, inj, a_out, w, sb, s_tensor, nrm, out, p, ap);
            }
        }
        const cudaError_t err = cudaGetLastError();
        if (err == cudaSuccess) {
            g_v21_hc_up_mix_launches.fetch_add(1u, std::memory_order_relaxed);
        }
        return err;
    }
    const uint32_t G    = kHcUpMixV2Threads / L;
    const uint32_t cpb  = G / kHc;
    const dim3     grid(qw4_ceil_div(p.d_model, cpb), qw4_ceil_div(p.rows, kHcUpMixRowsPerBlock));
    const size_t   smem = size_t(qw4_minu(p.rows, kHcUpMixRowsPerBlock)) * p.rank * sizeof(float);
    // v0.18 vectorised staging (rollback STATOR_NO_V18_HC_UP_V3=1; 0-bit identical, falls back when unaligned).
    const bool vec = qw4_v18_hc_up_vec_selected(p.rank, ap.d_stride, ap.a_stride, d, a_out);
    if (vec) {
        if (kHc == 4u) {
            qw4_hc_up_mix_v2<4u, true><<<grid, dim3(kHcUpMixV2Threads), smem, s>>>(d, inj_raw, inj, a_out, w, sb,
                                                                                   s_tensor, nrm, out, p, ap);
        } else {
            qw4_hc_up_mix_v2<8u, true><<<grid, dim3(kHcUpMixV2Threads), smem, s>>>(d, inj_raw, inj, a_out, w, sb,
                                                                                   s_tensor, nrm, out, p, ap);
        }
    } else if (kHc == 4u) {
        qw4_hc_up_mix_v2<4u><<<grid, dim3(kHcUpMixV2Threads), smem, s>>>(d, inj_raw, inj, a_out, w, sb, s_tensor, nrm,
                                                                         out, p, ap);
    } else {
        qw4_hc_up_mix_v2<8u><<<grid, dim3(kHcUpMixV2Threads), smem, s>>>(d, inj_raw, inj, a_out, w, sb, s_tensor, nrm,
                                                                         out, p, ap);
    }
    return cudaGetLastError();
}

cudaError_t launch_hc_write(cudaStream_t s, const Qw4HcWriteParams& p, uint16_t* x, const uint16_t* y,
                            const uint16_t* inj) {
    qw4_hc_write<<<dim3(qw4_ceil_div(p.d_model, 256u), p.rows), dim3(256), 0, s>>>(x, y, inj, p);
    return cudaGetLastError();
}

cudaError_t launch_embed_hc_init(cudaStream_t s, const Qw4EmbedParams& p, const int32_t* ids, const uint16_t* embed,
                                 uint16_t* x) {
    qw4_embed_hc_init<<<dim3(qw4_ceil_div(p.d_model, 256u), p.rows), dim3(256), 0, s>>>(ids, embed, x, p);
    return cudaGetLastError();
}

cudaError_t launch_rope64(cudaStream_t s, const Qw4RopeParams& p, const uint16_t* x, const int32_t* pos,
                          const float* inv_freq, uint16_t* y) {
    qw4_rope64<<<dim3(p.heads, p.rows), dim3(64), 0, s>>>(x, pos, inv_freq, y, p);
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail

// ===============================================================================================================
// v0.17 Status dispatchers (declared in qwen4_mtp_opt.hpp)
// ===============================================================================================================
namespace stator::qwen4 {

namespace {

Status hcv2_bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, std::string("hc_up_mix_v2: ") + msg); }

bool hcv2_has(const BufferView& v, uint64_t bytes) noexcept { return v.valid() && v.size >= bytes; }

bool hcv2_aligned(const BufferView& v, uint64_t a) noexcept { return (v.dev_addr % a) == 0u; }

bool hcv2_overlaps(const BufferView& a, const BufferView& b) noexcept {
    return a.dev_addr < b.dev_addr + b.size && b.dev_addr < a.dev_addr + a.size;
}

} // namespace

Status hc_up_mix_v2(CudaStream& s, const HcReadArgs& act, const HcUpMixNvfp4Args& up) {
    if (!hc_up_mix_nvfp4_shape_ok(up.rows, up.d_model, up.hc_count, up.rank)) {
        return hcv2_bad("bad shape (rank 64 | 128 | 256 | 512, hc_count 1..8, rows >= 1)");
    }
    if (act.rows != up.rows || act.rank != up.rank || act.hc_count != up.hc_count) {
        return hcv2_bad("act / up rows, rank or hc_count differ");
    }
    const uint32_t W = up.hc_count * up.d_model;
    if (!hcv2_has(act.d, uint64_t(up.rows) * up.rank * 2u)) {
        return hcv2_bad("d view too small");
    }
    if (act.a.valid() && (!hcv2_has(act.a, uint64_t(up.rows) * up.rank * 2u) || hcv2_overlaps(act.a, act.d))) {
        return hcv2_bad("a mirror view too small or aliases d");
    }
    if (act.has_inj && (!hcv2_has(act.inj_raw, uint64_t(up.rows) * up.hc_count * 2u) ||
                        !hcv2_has(act.inj, uint64_t(up.rows) * up.hc_count * 2u))) {
        return hcv2_bad("inj_raw / inj view too small");
    }
    if (!hcv2_has(up.w_up, uint64_t(W) * (up.rank / 2u)) || !hcv2_aligned(up.w_up, 16u)) {
        return hcv2_bad("w_up view too small or not 16-byte aligned");
    }
    if (!hcv2_has(up.s_block, uint64_t(W) * (up.rank / 16u)) || !hcv2_aligned(up.s_block, 2u)) {
        return hcv2_bad("s_block view too small or not 2-byte aligned");
    }
    if (up.s_tensor.valid() && (up.s_tensor.size < 4u || !hcv2_aligned(up.s_tensor, 4u))) {
        return hcv2_bad("s_tensor must be F32 [1]");
    }
    if (!hcv2_has(up.normed, uint64_t(up.rows) * W * 2u) || !hcv2_has(up.x_in, uint64_t(up.rows) * up.d_model * 2u)) {
        return hcv2_bad("normed / x_in view too small");
    }
    if (hcv2_overlaps(up.x_in, act.d) || hcv2_overlaps(up.x_in, up.normed)) {
        return hcv2_bad("x_in aliases d / normed");
    }
    // Exactly the params Qwen4Kernels::hc_lowrank_act / hc_up_mix_nvfp4 build.
    const Qw4HcActParams   ap{up.rows, up.rank, up.hc_count, up.rank, up.rank, up.hc_count, up.hc_count,
                            act.has_inj ? 1u : 0u};
    const Qw4HcUpMixParams p{up.rows, up.d_model, up.hc_count, up.rank, up.rank, W, up.d_model, up.tensor_scale};
    const cudaError_t      e = detail::launch_hc_up_mix_v2(
        static_cast<cudaStream_t>(s.raw_stream()), p, ap, act.d.dev_ptr<const uint16_t>(),
        act.has_inj ? act.inj_raw.dev_ptr<const uint16_t>() : nullptr, act.has_inj ? act.inj.dev_ptr<uint16_t>() : nullptr,
        act.a.valid() ? act.a.dev_ptr<uint16_t>() : nullptr, up.w_up.dev_ptr<const uint8_t>(),
        up.s_block.dev_ptr<const uint8_t>(), up.s_tensor.valid() ? up.s_tensor.dev_ptr<const float>() : nullptr,
        up.normed.dev_ptr<const uint16_t>(), up.x_in.dev_ptr<uint16_t>());
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::CudaError, std::string("hc_up_mix_v2: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

Status hc_up_mix_v2_max_local_bytes(uint32_t* out) {
    if (out == nullptr) {
        return hcv2_bad("null out");
    }
    uint32_t           mx = 0;
    cudaFuncAttributes fa{};
    for (int i = 0; i < 4; ++i) { // v0.17 scalar staging <4>/<8>, v0.18 vector staging <4,true>/<8,true>
        const cudaError_t e = (i == 0)   ? cudaFuncGetAttributes(&fa, detail::qw4_hc_up_mix_v2<4u>)
                              : (i == 1) ? cudaFuncGetAttributes(&fa, detail::qw4_hc_up_mix_v2<8u>)
                              : (i == 2) ? cudaFuncGetAttributes(&fa, detail::qw4_hc_up_mix_v2<4u, true>)
                                         : cudaFuncGetAttributes(&fa, detail::qw4_hc_up_mix_v2<8u, true>);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::CudaError, std::string("hc_up_mix_v2 attrs: ") + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        mx                = lb > mx ? lb : mx;
    }
    *out = mx;
    return Status::Ok();
}

namespace fp8row {

bool c1_hc_fuse_v21_enabled() noexcept { return !detail::c1_hc_fuse_v21_disabled(); }

uint64_t c1_hc_fuse_v21_launches_for_test() noexcept {
    return detail::g_v21_hc_up_mix_launches.load(std::memory_order_relaxed);
}

Status c1_hc_fuse_v21_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n) {
    uint32_t idx   = 0u;
    auto     probe = [&](auto* fn, const char* name) -> Status {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::CudaError, std::string(name) + ": " + cudaGetErrorString(e));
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
    Status st = probe(detail::qw4_hc_up_mix_v21<4u, 1u, true>, "qw4_hc_up_mix_v21<4,1,act>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<4u, 4u, true>, "qw4_hc_up_mix_v21<4,4,act>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<4u, 8u, true>, "qw4_hc_up_mix_v21<4,8,act>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<8u, 1u, true>, "qw4_hc_up_mix_v21<8,1,act>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<8u, 4u, true>, "qw4_hc_up_mix_v21<8,4,act>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<8u, 8u, true>, "qw4_hc_up_mix_v21<8,8,act>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<4u, 1u, false>, "qw4_hc_up_mix_v21<4,1,a>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<4u, 4u, false>, "qw4_hc_up_mix_v21<4,4,a>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<4u, 8u, false>, "qw4_hc_up_mix_v21<4,8,a>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<8u, 1u, false>, "qw4_hc_up_mix_v21<8,1,a>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<8u, 4u, false>, "qw4_hc_up_mix_v21<8,4,a>");
    if (st.ok()) st = probe(detail::qw4_hc_up_mix_v21<8u, 8u, false>, "qw4_hc_up_mix_v21<8,8,a>");
    if (n != nullptr) {
        *n = idx;
    }
    return st;
}

} // namespace fp8row

} // namespace stator::qwen4
