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

namespace stator::qwen4::detail {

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
// L = 2048 * kChunks (L in {2048, 4096, 8192}): stages each 4 KiB chunk in shared memory so the sum-of-squares
// reduction visits c = tid, tid + 256, ... in exact bit-identical order while pass 2 reuses register-cached uint4.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kChunks>
__global__ void qw4_rmsnorm_vec2048(const uint16_t* x, const uint16_t* w, uint16_t* y, Qw4RmsNormParams p) {
    __shared__ float red[8];
    __shared__ uint4 smem_x[256];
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
    float ss = 0.0f;
#pragma unroll
    for (uint32_t ch = 0u; ch < kChunks; ++ch) {
        const uint4 v4 = xin4[ch * 256u + tid];
        xv4[ch]        = v4;
        smem_x[tid]    = v4;
        __syncthreads();
        const uint16_t* sx = reinterpret_cast<const uint16_t*>(smem_x);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float v = qw4_bf2f(sx[tid + i * 256u]);
            ss = fmaf(v, v, ss);
        }
        if (ch + 1u < kChunks) {
            __syncthreads();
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
        float       xf[8];
        float       wf[8];
        qw4_unpack8(xv4[ch], xf);
        qw4_unpack8(wv4, wf);
        uint16_t ob[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float g = (p.add_one != 0u) ? __fadd_rn(1.0f, wf[e]) : wf[e];
            ob[e]         = qw4_f2bf(__fmul_rn(__fmul_rn(xf[e], rs), g));
        }
        yot4[ch * 256u + tid] = qw4_pack8(ob);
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
    if (vec16 && p.seg_len == 2048u) {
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
    qw4_hc_mix<<<dim3(qw4_ceil_div(p.d_model, 256u), p.rows), dim3(256), 0, s>>>(nrm, u, out, p);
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
