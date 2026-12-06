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
// Recurrent thread mapping: one block of 128 threads (4 warps) per (v head j, 32-column d_v slice); thread
// (sgi, lane) owns S[sgi*32 .. sgi*32+31][slice*32 + lane] in registers (fully unrolled => no local memory).
// Reductions over k are a per-thread fmaf chain over its 32 rows + a fixed 4-way sum over warps => identical for
// every R (rows-exact). Multi-row verify iterates rows r = 0..R-1 sequentially inside the kernel.
// state_in may alias state_out (each thread reads its own entries first and writes them last): no __restrict__.
//
// Tape row layout (bytes; Hk = 16, Hv = 32 gives 28,928 B/row/layer):
//   k BF16 [Hk*128] @ 0 | v BF16 [Hv*128] @ Hk*256 | g F32 [Hv] | beta F32 [Hv] | mixed_qkv BF16 [conv_dim]

#include "qw4_common.cuh"

namespace stator::qwen4::detail {

inline constexpr float kQw4L2Eps  = 1e-6f;
inline constexpr float kQw4QScale = 0.08838834764831845f; // 128^-0.5

__device__ __forceinline__ uint32_t qw4_tape_v_off(uint32_t hk) { return hk * QW4_GDN_DK * 2u; }
__device__ __forceinline__ uint32_t qw4_tape_g_off(uint32_t hk, uint32_t hv) {
    return qw4_tape_v_off(hk) + hv * QW4_GDN_DV * 2u;
}
__device__ __forceinline__ uint32_t qw4_tape_b_off(uint32_t hk, uint32_t hv) { return qw4_tape_g_off(hk, hv) + hv * 4u; }

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_conv. state_out must not alias state_in. Grid (ceil(C / 256), R) x 256. Any R (prefill uses it too).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_gdn_conv(const uint16_t* mixed, const uint16_t* state_in, const uint16_t* w, uint16_t* y, uint16_t* state_out, uint8_t* tape, Qw4GdnConvParams p) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r  = blockIdx.y;
    const uint32_t C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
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

// Shared state update (decode, verify and replay run exactly this code):
//   S <- e^g S;  kv = sum_k S[k] khat[k];  delta = (v - kv) * beta;  S <- fmaf(khat, delta, S)
// Contains 2 block barriers: must be called by all 128 threads.
__device__ __forceinline__ void qw4_gdn_update(float* S, const float* khat, uint32_t kb, float v, float beta,
                                               float decay, float (*part)[32], uint32_t sgi, uint32_t lane) {
    float acc = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        S[i] = __fmul_rn(S[i], decay);
        acc  = fmaf(S[i], khat[kb + i], acc);
    }
    part[sgi][lane] = acc;
    __syncthreads();
    const float kv = __fadd_rn(__fadd_rn(__fadd_rn(part[0][lane], part[1][lane]), part[2][lane]), part[3][lane]);
    __syncthreads();
    const float delta = __fmul_rn(__fsub_rn(v, kv), beta);
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        S[i] = fmaf(khat[kb + i], delta, S[i]);
    }
}

// khat (and qhat) for one row into shared memory. 128 threads, one element each. 2 block barriers.
__device__ __forceinline__ void qw4_gdn_load_k(float kraw, float* khat, float* red, uint32_t tid, uint32_t sgi,
                                               uint32_t lane) {
    const float ss = qw4_block_sum128(__fmul_rn(kraw, kraw), red, sgi, lane);
    khat[tid] = __fmul_rn(kraw, rsqrtf(__fadd_rn(ss, kQw4L2Eps)));
}

__device__ __forceinline__ void qw4_gdn_load_q(float qraw, float* qhat, float* red, uint32_t tid, uint32_t sgi,
                                               uint32_t lane) {
    const float ss = qw4_block_sum128(__fmul_rn(qraw, qraw), red, sgi, lane);
    qhat[tid] = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ss, kQw4L2Eps))), kQw4QScale);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_recurrent. Grid (4, Hv) x 128.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_gdn_recurrent(const uint16_t* qkv, const float* beta, const float* g, const float* state_in, float* state_out, uint16_t* out, uint8_t* tape, Qw4GdnParams p) {
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_q[QW4_GDN_DK];
    __shared__ float tg_red[4];
    __shared__ float tg_part[4][32];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t v     = slice * 32u + lane;
    const uint32_t kb    = sgi * 32u;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + uint64_t(kb + i) * QW4_GDN_DV + v];
    }

    const uint32_t R = p.rows;
    for (uint32_t r = 0u; r < R; ++r) {
        const uint16_t* row   = qkv + uint64_t(r) * p.qkv_stride;
        const uint16_t  kbits = row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid];
        const uint16_t  qbits = row[hk * QW4_GDN_DK + tid];
        const uint16_t  vbits = row[2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        qw4_gdn_load_q(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
        __syncthreads();

        const float bt = beta[uint64_t(r) * p.hv + j];
        const float gt = g[uint64_t(r) * p.hv + j];
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, expf(gt), tg_part, sgi, lane);

        if (p.write_out != 0u) { // block-uniform
            float acc = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                acc = fmaf(S[i], tg_q[kb + i], acc);
            }
            tg_part[sgi][lane] = acc;
            __syncthreads();
            if (sgi == 0u) {
                const float o = __fadd_rn(
                    __fadd_rn(__fadd_rn(tg_part[0][lane], tg_part[1][lane]), tg_part[2][lane]), tg_part[3][lane]);
                out[(uint64_t(r) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(o);
            }
        }
        if (p.write_tape != 0u && r + 1u < R) {
            uint8_t* trow = tape + uint64_t(r) * p.tape_row_bytes;
            if (sgi == 0u) {
                reinterpret_cast<uint16_t*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v] = vbits;
                if ((j % grp) == 0u) {
                    reinterpret_cast<uint16_t*>(trow)[hk * QW4_GDN_DK + v] =
                        row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + v];
                }
            }
            if (slice == 0u && tid == 0u) {
                reinterpret_cast<float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j] = gt;
                reinterpret_cast<float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j] = bt;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        state_out[sbase + uint64_t(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_replay: S^{(j)} from the committed state by replaying tape rows 0..rows-1 (no outputs).
// Grid (4, Hv) x 128.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_gdn_replay(const uint8_t* tape, const float* state_in, float* state_out, Qw4GdnParams p) {
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_red[4];
    __shared__ float tg_part[4][32];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t hk    = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t v     = slice * 32u + lane;
    const uint32_t kb    = sgi * 32u;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + uint64_t(kb + i) * QW4_GDN_DV + v];
    }
    for (uint32_t r = 0u; r < p.rows; ++r) {
        const uint8_t* trow  = tape + uint64_t(r) * p.tape_row_bytes;
        const uint16_t kbits = reinterpret_cast<const uint16_t*>(trow)[hk * QW4_GDN_DK + tid];
        const uint16_t vbits = reinterpret_cast<const uint16_t*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v];
        const float    gt    = reinterpret_cast<const float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j];
        const float    bt    = reinterpret_cast<const float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        __syncthreads();
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, expf(gt), tg_part, sgi, lane);
        __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        state_out[sbase + uint64_t(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_chunk_prep: per (chunk c, v head j) WY/UT quantities into `work` (QW4_GDN_WORK_* layout).
// Grid (n_chunks, Hv) x 128. Padded rows (t >= tokens) use q = k = v = 0, g = beta = 0.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_gdn_chunk_prep(const uint16_t* qkv, const float* beta, const float* g, float* work, Qw4GdnChunkParams p) {
    __shared__ float tg_L[QW4_GDN_CHUNK][QW4_GDN_CHUNK];
    __shared__ float tg_gamma[QW4_GDN_CHUNK];
    __shared__ float tg_beta[QW4_GDN_CHUNK];
    __shared__ float tg_rs[2][QW4_GDN_CHUNK];

    const uint32_t tid = threadIdx.x;
    const uint32_t c   = blockIdx.x;
    const uint32_t j   = blockIdx.y;
    const uint32_t hk  = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t C   = QW4_GDN_CHUNK;
    float* wk   = work + (uint64_t(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
    float* khat = wk + QW4_GDN_WORK_KHAT;
    float* qhat = wk + QW4_GDN_WORK_QHAT;
    float* U    = wk + QW4_GDN_WORK_U;
    float* W    = wk + QW4_GDN_WORK_W;
    float* Aqk  = wk + QW4_GDN_WORK_AQK;
    float* gam  = wk + QW4_GDN_WORK_GAMMA;
    const uint32_t kofs = p.hk * QW4_GDN_DK + hk * QW4_GDN_DK;
    const uint32_t qofs = hk * QW4_GDN_DK;
    const uint32_t vofs = 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;

    // 1. Row norms: threads 0..63 -> k rows, 64..127 -> q rows (sequential fma over 128 dims).
    {
        const uint32_t i   = tid & 63u;
        const uint32_t t   = c * C + i;
        const bool     isq = tid >= 64u;
        float ss = 0.0f;
        if (t < p.tokens) {
            const uint16_t* src = qkv + uint64_t(t) * p.qkv_stride + (isq ? qofs : kofs);
            for (uint32_t d = 0u; d < QW4_GDN_DK; ++d) {
                const float xv = qw4_bf2f(src[d]);
                ss = fmaf(xv, xv, ss);
            }
        }
        tg_rs[isq ? 1u : 0u][i] = rsqrtf(__fadd_rn(ss, kQw4L2Eps));
        if (tid < C) {
            tg_beta[i] = (t < p.tokens) ? beta[uint64_t(t) * p.hv + j] : 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < C; ++i) {
            const uint32_t t = c * C + i;
            acc = __fadd_rn(acc, (t < p.tokens) ? g[uint64_t(t) * p.hv + j] : 0.0f);
            tg_gamma[i] = acc;
            gam[i]      = acc;
        }
    }
    // 2. khat / qhat rows (thread = dim).
    {
        const uint32_t d = tid;
        for (uint32_t i = 0u; i < C; ++i) {
            const uint32_t t  = c * C + i;
            float          kv = 0.0f;
            float          qv = 0.0f;
            if (t < p.tokens) {
                const uint16_t* rowp = qkv + uint64_t(t) * p.qkv_stride;
                kv = __fmul_rn(qw4_bf2f(rowp[kofs + d]), tg_rs[0][i]);
                qv = __fmul_rn(__fmul_rn(qw4_bf2f(rowp[qofs + d]), tg_rs[1][i]), kQw4QScale);
            }
            khat[i * QW4_GDN_DK + d] = kv;
            qhat[i * QW4_GDN_DK + d] = qv;
        }
    }
    __syncthreads(); // also makes the global khat / qhat writes visible block-wide

    // 3. L = -strictlower((beta_i khat_i . khat_j) * exp(gamma_i - gamma_j)); Aqk = (qhat_i . khat_j) Gamma_ij.
    for (uint32_t e = tid; e < C * C; e += 128u) {
        const uint32_t i  = e / C;
        const uint32_t jj = e % C;
        float lv = 0.0f;
        float av = 0.0f;
        if (jj <= i) {
            float dk = 0.0f;
            float dq = 0.0f;
            for (uint32_t d = 0u; d < QW4_GDN_DK; ++d) {
                const float kj = khat[jj * QW4_GDN_DK + d];
                dk = fmaf(khat[i * QW4_GDN_DK + d], kj, dk);
                dq = fmaf(qhat[i * QW4_GDN_DK + d], kj, dq);
            }
            const float dec = expf(__fsub_rn(tg_gamma[i], tg_gamma[jj]));
            av = __fmul_rn(dq, dec);
            if (jj < i) {
                lv = -__fmul_rn(__fmul_rn(dk, tg_beta[i]), dec);
            }
        }
        tg_L[i][jj]  = lv;
        Aqk[i * C + jj] = av;
    }
    __syncthreads();

    // 4. Forward substitution: row i += row_i(old) . L[:i, :i]  (rows < i are final).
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

    // 5. U = T (beta V), W = T (beta e^gamma khat), T = L + I (thread = dim).
    {
        const uint32_t d = tid;
        for (uint32_t i = 0u; i < C; ++i) {
            float u  = 0.0f;
            float wv = 0.0f;
            for (uint32_t jj = 0u; jj <= i; ++jj) {
                const uint32_t t   = c * C + jj;
                const float    tij = (jj == i) ? 1.0f : tg_L[i][jj];
                const float    vb  = (t < p.tokens)
                                         ? __fmul_rn(qw4_bf2f(qkv[uint64_t(t) * p.qkv_stride + vofs + d]), tg_beta[jj])
                                         : 0.0f;
                const float    kbv = __fmul_rn(__fmul_rn(khat[jj * QW4_GDN_DK + d], tg_beta[jj]), expf(tg_gamma[jj]));
                u  = fmaf(tij, vb, u);
                wv = fmaf(tij, kbv, wv);
            }
            U[i * QW4_GDN_DV + d] = u;
            W[i * QW4_GDN_DK + d] = wv;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_chunk_scan: sequential chunk recurrence for (v head j, 32-column slice). state_out may alias state_in.
// Grid (4, Hv) x 128.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_gdn_chunk_scan(const float* work, const float* state_in, float* state_out, uint16_t* out, Qw4GdnChunkParams p) {
    __shared__ float tg_vnew[QW4_GDN_CHUNK][32];
    __shared__ float tg_part[4][8][32];
    __shared__ float tg_qdec[QW4_GDN_CHUNK];
    __shared__ float tg_kdec[QW4_GDN_CHUNK];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t v     = slice * 32u + lane;
    const uint32_t kb    = sgi * 32u;
    const uint32_t C     = QW4_GDN_CHUNK;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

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

        // V_new = U - W S   (8-row batches)
        for (uint32_t i0 = 0u; i0 < C; i0 += 8u) {
#pragma unroll
            for (uint32_t ii = 0u; ii < 8u; ++ii) {
                const uint32_t i   = i0 + ii;
                float          acc = 0.0f;
#pragma unroll
                for (uint32_t kk = 0u; kk < 32u; ++kk) {
                    acc = fmaf(W[i * QW4_GDN_DK + kb + kk], S[kk], acc);
                }
                tg_part[sgi][ii][lane] = acc;
            }
            __syncthreads();
            if (sgi == 0u) {
                for (uint32_t ii = 0u; ii < 8u; ++ii) {
                    const float ws = __fadd_rn(
                        __fadd_rn(__fadd_rn(tg_part[0][ii][lane], tg_part[1][ii][lane]), tg_part[2][ii][lane]),
                        tg_part[3][ii][lane]);
                    tg_vnew[i0 + ii][lane] = __fsub_rn(U[(i0 + ii) * QW4_GDN_DV + v], ws);
                }
            }
            __syncthreads();
        }

        // O = (qhat e^gamma) S + Aqk V_new
        for (uint32_t i0 = 0u; i0 < C; i0 += 8u) {
#pragma unroll
            for (uint32_t ii = 0u; ii < 8u; ++ii) {
                const uint32_t i   = i0 + ii;
                const float    qd  = tg_qdec[i];
                float          acc = 0.0f;
#pragma unroll
                for (uint32_t kk = 0u; kk < 32u; ++kk) {
                    acc = fmaf(__fmul_rn(qhat[i * QW4_GDN_DK + kb + kk], qd), S[kk], acc);
                }
                tg_part[sgi][ii][lane] = acc;
            }
            __syncthreads();
            if (sgi == 0u) {
                for (uint32_t ii = 0u; ii < 8u; ++ii) {
                    const uint32_t i     = i0 + ii;
                    const uint32_t t     = c * C + i;
                    const float    inter = __fadd_rn(
                        __fadd_rn(__fadd_rn(tg_part[0][ii][lane], tg_part[1][ii][lane]), tg_part[2][ii][lane]),
                        tg_part[3][ii][lane]);
                    float intra = 0.0f;
                    for (uint32_t jj = 0u; jj <= i; ++jj) {
                        intra = fmaf(Aqk[i * C + jj], tg_vnew[jj][lane], intra);
                    }
                    if (t < p.tokens) {
                        out[(uint64_t(t) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(__fadd_rn(inter, intra));
                    }
                }
            }
            __syncthreads();
        }

        // S <- e^{gamma_63} S + K'^T V_new,  K'_i = khat_i e^{gamma_63 - gamma_i}
        const float sdec = expf(glast);
#pragma unroll
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            float acc = 0.0f;
            for (uint32_t i = 0u; i < C; ++i) {
                acc = fmaf(__fmul_rn(khat[i * QW4_GDN_DK + kb + kk], tg_kdec[i]), tg_vnew[i][lane], acc);
            }
            S[kk] = __fadd_rn(__fmul_rn(S[kk], sdec), acc);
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
                            uint8_t* tape) {
    qw4_gdn_conv<<<dim3(qw4_ceil_div(p.channels, 256u), p.rows), dim3(256), 0, s>>>(mixed, state_in, w, y, state_out,
                                                                                  tape, p);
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

cudaError_t launch_gdn_recurrent(cudaStream_t s, const Qw4GdnParams& p, const uint16_t* qkv, const float* beta,
                                 const float* g, const float* state_in, float* state_out, uint16_t* out,
                                 uint8_t* tape) {
    qw4_gdn_recurrent<<<dim3(4, p.hv), dim3(128), 0, s>>>(qkv, beta, g, state_in, state_out, out, tape, p);
    return cudaGetLastError();
}

cudaError_t launch_gdn_replay(cudaStream_t s, const Qw4GdnParams& p, const uint8_t* tape, const float* state_in,
                              float* state_out) {
    qw4_gdn_replay<<<dim3(4, p.hv), dim3(128), 0, s>>>(tape, state_in, state_out, p);
    return cudaGetLastError();
}

cudaError_t launch_gdn_chunk(cudaStream_t s, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                             const float* g, float* work, const float* state_in, float* state_out, uint16_t* out) {
    qw4_gdn_chunk_prep<<<dim3(p.n_chunks, p.hv), dim3(128), 0, s>>>(qkv, beta, g, work, p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return e;
    }
    qw4_gdn_chunk_scan<<<dim3(4, p.hv), dim3(128), 0, s>>>(work, state_in, state_out, out, p);
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail
