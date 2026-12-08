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

#include <cuda_fp16.h>

#include <cstdlib>
#include <cstring>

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

} // namespace

__device__ __forceinline__ uint4 qw4_pack8(const uint16_t* b) {
    return make_uint4(uint32_t(b[0]) | (uint32_t(b[1]) << 16),
                      uint32_t(b[2]) | (uint32_t(b[3]) << 16),
                      uint32_t(b[4]) | (uint32_t(b[5]) << 16),
                      uint32_t(b[6]) | (uint32_t(b[7]) << 16));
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
template <uint32_t kChunks>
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
        xv4[ch] = xin4[ch * 256u + tid];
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

#pragma unroll
    for (uint32_t ch = 0u; ch < kChunks; ++ch) {
        const uint4 wv4       = __ldg(wseg4 + ch * 256u + tid);
        yot4[ch * 256u + tid] = qw4_norm_pack8(xv4[ch], wv4, rs, p.add_one);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.12 qw4_rmsnorm_vec2048_fast (rollback: STATOR_NO_V12_NORM_HC_VEC=1). Grid (n_seg, rows) x 256.
// SMEM-free single-read streaming path for prefill (rows >= 32): uint4 __ldcs into xv4[kChunks], per-thread
// IEEE-strict fmaf over xv4, qw4_block_sum256, rsqrtf(__fadd_rn(mean, p.eps)), and uint4 __stcs output.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kChunks>
__global__ void qw4_rmsnorm_vec2048_fast(const uint16_t* x, const uint16_t* w, uint16_t* y, Qw4RmsNormParams p) {
    __shared__ float red[8];
    const uint32_t   j    = blockIdx.x;
    const uint32_t   r    = blockIdx.y;
    const uint32_t   tid  = threadIdx.x;
    const uint32_t   sg   = tid >> 5;
    const uint32_t   lane = tid & 31u;
    const uint32_t   L    = kChunks * 2048u;
    const uint4*     xin4 =
        reinterpret_cast<const uint4*>(x + uint64_t(r) * p.x_row_stride + uint64_t(j) * p.x_seg_stride);
    uint4* yot4 = reinterpret_cast<uint4*>(y + uint64_t(r) * p.y_row_stride + uint64_t(j) * p.y_seg_stride);

    uint4 xv4[kChunks];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t ch = 0u; ch < kChunks; ++ch) {
        const uint4 v4 = __ldcs(xin4 + ch * 256u + tid);
        xv4[ch]        = v4;
        float xf[8];
        qw4_unpack8(v4, xf);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            ss = fmaf(xf[e], xf[e], ss);
        }
    }
    const float    total = qw4_block_sum256(ss, red, sg, lane);
    const float    mean  = total / float(L);
    const float    rs    = rsqrtf(__fadd_rn(mean, p.eps));
    const uint32_t wsegs = qw4_maxu(p.w_len / L, 1u);
    const uint4*   wseg4 = reinterpret_cast<const uint4*>(w + uint64_t(j % wsegs) * L);

#pragma unroll
    for (uint32_t ch = 0u; ch < kChunks; ++ch) {
        const uint4 wv4 = __ldg(wseg4 + ch * 256u + tid);
        __stcs(yot4 + ch * 256u + tid, qw4_norm_pack8(xv4[ch], wv4, rs, p.add_one));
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
    const bool fast = vec16 && (p.rows >= 32u) && !norm_hc_vec_disabled();
    if (fast && p.seg_len == 2048u) {
        qw4_rmsnorm_vec2048_fast<1u><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (fast && p.seg_len == 4096u) {
        qw4_rmsnorm_vec2048_fast<2u><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (fast && p.seg_len == 8192u) {
        qw4_rmsnorm_vec2048_fast<4u><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (vec16 && p.seg_len == 2048u) {
        qw4_rmsnorm_vec2048<1u><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (vec16 && p.seg_len == 4096u) {
        qw4_rmsnorm_vec2048<2u><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
    } else if (vec16 && p.seg_len == 8192u) {
        qw4_rmsnorm_vec2048<4u><<<dim3(p.n_seg, p.rows), dim3(256), 0, s>>>(x, w, y, p);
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
// row stride, w 16-byte aligned, sb 2-byte aligned. Dynamic SMEM <= 4 * 512 * 4 B = 8 KiB (no opt-in attribute, so
// the launch is CUDA-Graph-capture safe).
cudaError_t launch_hc_up_mix_nvfp4(cudaStream_t s, const Qw4HcUpMixParams& p, const uint16_t* a, const uint8_t* w,
                                   const uint8_t* sb, const float* s_tensor, const uint16_t* nrm, uint16_t* out) {
    const uint32_t L    = p.rank >> 5;
    const dim3     grid(qw4_ceil_div(p.d_model, kHcUpMixThreads / L), qw4_ceil_div(p.rows, kHcUpMixRowsPerBlock));
    const size_t   smem = size_t(qw4_minu(p.rows, kHcUpMixRowsPerBlock)) * p.rank * sizeof(float);
    if (p.hc_count == 4u) {
        qw4_hc_up_mix_nvfp4<4u><<<grid, dim3(kHcUpMixThreads), smem, s>>>(a, w, sb, s_tensor, nrm, out, p);
    } else {
        qw4_hc_up_mix_nvfp4<8u><<<grid, dim3(kHcUpMixThreads), smem, s>>>(a, w, sb, s_tensor, nrm, out, p);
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
