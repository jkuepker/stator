// src/models/qwen4/kernels/qw4_ple_exact.cu — Qwen4 layer-1 N-gram Per-Layer Embedding (PLE), IEEE-strict
// (sm_121a). 1:1 port of Metal `shaders/qwen4/qw4_ple.metal`.
//
// Contract §5.2–§5.3 row ids (exact 64-bit integer math):
//   history h = [ctx0, ctx1, ids...] (ctx initialised [EOS, EOS]); for token t:
//     s0 = h[t]; s1 = h[t-1]; s2 = (h[t-1] == EOS) ? EOS : h[t-2]      (EOS segmentation, §5.2 closed form:
//       shifted_s[t] = h[t-s] iff no EOS in h[t-s+1 .. t-1]; an EOS at t itself never cuts t's own shifts)
//     mixed_2 = s0*mult0 ^ s1*mult1;  mixed_3 = mixed_2 ^ s2*mult2      (products < 2^63, no wrap)
//     row_h = (mixed_{2 + h/8} mod P_h) + off_h, h = 0..15 (0..7 bigrams, 8..15 trigrams)
// Contract §5.4 FP8_Embedding: E[t, 128h + d] = rA(float(e4m3(table[row_h, d])) * scalar_scale)
//   (FP32 product exact; 64-bit row addressing: the table is 160,003,584 x 128 B = 19.07 GiB).
// Contract §5.5 layer math (dense GEMVs / grouped norms composed by the host wrapper in qwen4_kernels.cu):
//   Kp = rA(W_key E) [8192]; K = norm_key(Kp); v = rA(W_val E) [2048]; Q = norm_query(X)  (grouped (1 + w))
//   g_s = rA( rA(sum_c rA(K_s[c] Q_s[c])) / sqrt(2048) );  ghat = sign(g) sqrt(max(|g|, 1e-6))
//   G_s = rA(sigmoid(ghat_s) * v)                                       [qw4_ple_gate]
//   Gn = norm_conv(G) (grouped (1 + w))                                  [qw4_rmsnorm]
//   C[t, ch] = rA(silu(sum_j w[ch, j] Gn[t - 3 (3 - j), ch]))  (dilation 3: lags 9, 6, 3, 0)
//   PLE = rA(G + C);  X <- rA(X + PLE)                                   [qw4_ple_conv]
//   Conv state = last 9 rows of Gn (zeros before the sequence start); commit via qw4_ring_commit (L = 9).

#include "qw4_common.cuh"

namespace stator::qwen4::detail {

// ---------------------------------------------------------------------------------------------------------------
// qw4_ple_ngram_ids. Grid ceil(R / 64) x 64.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int32_t qw4_ple_hist(const int32_t* ids, const Qw4PleIdsParams& p, int32_t t) {
    return (t == 0) ? p.ctx0 : (t == 1) ? p.ctx1 : ids[t - 2];
}

__global__ void qw4_ple_ngram_ids(const int32_t* ids, const Qw4PleHashConsts* hc, uint32_t* rowids, Qw4PleIdsParams p) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.rows) {
        return;
    }
    const int32_t  t  = int32_t(r) + 2;
    const int32_t  s0 = qw4_ple_hist(ids, p, t);
    const int32_t  s1 = qw4_ple_hist(ids, p, t - 1);
    const int32_t  s2 = (s1 == p.eos) ? p.eos : qw4_ple_hist(ids, p, t - 2);
    const uint64_t m2 = (uint64_t(uint32_t(s0)) * hc->mult[0]) ^ (uint64_t(uint32_t(s1)) * hc->mult[1]);
    const uint64_t m3 = m2 ^ (uint64_t(uint32_t(s2)) * hc->mult[2]);
    for (uint32_t h = 0u; h < QW4_PLE_HEADS; ++h) {
        const uint64_t mixed = (h < 8u) ? m2 : m3;
        rowids[uint64_t(r) * QW4_PLE_HEADS + h] = uint32_t(mixed % uint64_t(hc->prime[h])) + hc->off[h];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_ple_gather. Grid (ceil(n_heads * head_dim / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_ple_gather(const uint8_t* table, const uint32_t* rowids, uint16_t* e, Qw4PleGatherParams p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (i >= p.n_heads * p.head_dim || r >= p.rows) {
        return;
    }
    const uint32_t h    = i / p.head_dim;
    const uint32_t d    = i % p.head_dim;
    const uint64_t row  = uint64_t(rowids[uint64_t(r) * p.n_heads + h]);
    const uint32_t code = table[row * uint64_t(p.head_dim) + d];
    e[uint64_t(r) * p.out_stride + i] = qw4_f2bf(__fmul_rn(qw4_e4m3_to_f32(code), p.scale));
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_ple_gate. Grid (hc, R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_ple_gate(const uint16_t* kn, const uint16_t* qn, const uint16_t* v, uint16_t* gout, Qw4PleGateParams p) {
    __shared__ float red[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t s    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t D    = p.d_model;
    const uint16_t* ks = kn + uint64_t(r) * p.k_stride + uint64_t(s) * D;
    const uint16_t* qs = qn + uint64_t(r) * p.q_stride + uint64_t(s) * D;
    float acc = 0.0f;
    for (uint32_t c = tid; c < D; c += 256u) {
        acc = __fadd_rn(acc, qw4_rA(__fmul_rn(qw4_bf2f(ks[c]), qw4_bf2f(qs[c]))));
    }
    const float sum = qw4_block_sum256(acc, red, sg, lane);
    const float g   = qw4_rA(qw4_rA(sum) / p.sqrt_d);
    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float gh  = (g > 0.0f) ? mag : ((g < 0.0f) ? -mag : 0.0f);
    const float sig = qw4_sigmoid(gh);
    const uint16_t* vr = v + uint64_t(r) * p.v_stride;
    uint16_t*       go = gout + uint64_t(r) * p.g_stride + uint64_t(s) * D;
    for (uint32_t c = tid; c < D; c += 256u) {
        go[c] = qw4_f2bf(__fmul_rn(sig, qw4_bf2f(vr[c])));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_ple_conv. X is updated in place (each thread owns its own element). ring_out must not alias ring_in.
// Grid (ceil(C / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_ple_conv(const uint16_t* gn, const uint16_t* ring_in, const uint16_t* w, const uint16_t* gv, uint16_t* hx, uint16_t* ple_out, uint16_t* ring_out, Qw4PleConvParams p,
                             const uint32_t* cur_flags, uint32_t cur_mask) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r  = blockIdx.y;
    const uint32_t C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    qw4_cursor_select(cur_flags, cur_mask, ring_in, ring_out);
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const int32_t src = int32_t(r) - int32_t(QW4_PLE_DILATION * (3u - j));
        const float   xv  = (src >= 0) ? qw4_bf2f(gn[uint64_t(src) * p.gn_stride + ch])
                                       : qw4_bf2f(ring_in[uint64_t(int32_t(QW4_PLE_CONV_LAGS) + src) * C + ch]);
        acc = fmaf(qw4_bf2f(w[uint64_t(ch) * 4u + j]), xv, acc);
    }
    const float    cv  = qw4_rA(qw4_silu(acc));
    const float    ple = qw4_rA(__fadd_rn(qw4_bf2f(gv[uint64_t(r) * p.g_stride + ch]), cv));
    const uint64_t xi  = uint64_t(r) * p.x_stride + ch;
    hx[xi] = qw4_f2bf(__fadd_rn(qw4_bf2f(hx[xi]), ple));
    if (p.write_ple != 0u) {
        ple_out[uint64_t(r) * p.ple_stride + ch] = qw4_f2bf(ple);
    }
    if (r == 0u) {
        for (uint32_t i = 0u; i < QW4_PLE_CONV_LAGS; ++i) {
            const uint32_t idx = p.rows + i;
            ring_out[uint64_t(i) * C + ch] = (idx < QW4_PLE_CONV_LAGS)
                                                 ? ring_in[uint64_t(idx) * C + ch]
                                                 : gn[uint64_t(idx - QW4_PLE_CONV_LAGS) * p.gn_stride + ch];
        }
    }
}

// ===============================================================================================================
// Host launchers
// ===============================================================================================================
cudaError_t launch_ple_ngram_ids(cudaStream_t s, const Qw4PleIdsParams& p, const int32_t* ids,
                                 const Qw4PleHashConsts* hc, uint32_t* row_ids) {
    qw4_ple_ngram_ids<<<dim3(qw4_ceil_div(p.rows, 64u)), dim3(64), 0, s>>>(ids, hc, row_ids, p);
    return cudaGetLastError();
}

cudaError_t launch_ple_gather(cudaStream_t s, const Qw4PleGatherParams& p, const uint8_t* table,
                              const uint32_t* row_ids, uint16_t* e) {
    qw4_ple_gather<<<dim3(qw4_ceil_div(p.n_heads * p.head_dim, 256u), p.rows), dim3(256), 0, s>>>(table, row_ids, e,
                                                                                                p);
    return cudaGetLastError();
}

cudaError_t launch_ple_gate(cudaStream_t s, const Qw4PleGateParams& p, const uint16_t* kn, const uint16_t* qn,
                            const uint16_t* v, uint16_t* g) {
    qw4_ple_gate<<<dim3(p.hc_count, p.rows), dim3(256), 0, s>>>(kn, qn, v, g, p);
    return cudaGetLastError();
}

cudaError_t launch_ple_conv(cudaStream_t s, const Qw4PleConvParams& p, const uint16_t* gn, const uint16_t* ring_in,
                            const uint16_t* w, const uint16_t* gv, uint16_t* x, uint16_t* ple_out,
                            uint16_t* ring_out, const uint32_t* cur_flags, uint32_t cur_mask) {
    qw4_ple_conv<<<dim3(qw4_ceil_div(p.channels, 256u), p.rows), dim3(256), 0, s>>>(gn, ring_in, w, gv, x, ple_out,
                                                                                  ring_out, p, cur_flags, cur_mask);
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail
