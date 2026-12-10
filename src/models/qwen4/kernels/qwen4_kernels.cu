// src/models/qwen4/kernels/qwen4_kernels.cu — Qwen4 `stator::qwen4::Qwen4Kernels` monomorphic CUDA dispatchers
// (port of the Dynamo `qwen4_kernels.mm`) + the Qwen4 sampler kernels (port of Metal `qw4_sampler.metal`:
// greedy argmax, Philox4x32-10 Gumbel-max sampling, Mode B zero-bias speculative verify, Philox fill).
// IEEE-strict (sm_121a): this file name matches no fast-math pattern.
//
// Every dispatcher validates its arguments (cheap integer checks, no allocation on success), then enqueues on
// `static_cast<cudaStream_t>(s.raw_stream())`. No synchronisation, no blocking copies, no host allocation:
// every method (including the composites hc_read / moe_layer / ple_layer / gdn_chunk) is CUDA-Graph capturable.
// Stream order replaces the Metal stage barriers between dependent dispatches.

#include "qw4_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::qwen4 {

namespace detail {

cudaError_t launch_bf16_gemv_pair(cudaStream_t s, const Qw4GemvPairParams& p, const uint16_t* x, const uint16_t* w0,
                                  const uint16_t* w1, uint16_t* y0, uint16_t* y1);

// qw4_norm_hc_exact.cu (v0.11 fused NVFP4 HC up + mix; declared here because qw4_common.cuh is not this lane's file).
cudaError_t launch_hc_up_mix_nvfp4(cudaStream_t s, const Qw4HcUpMixParams& p, const uint16_t* a, const uint8_t* w,
                                   const uint8_t* sb, const float* s_tensor, const uint16_t* nrm, uint16_t* out);

// =================================================================================================================
// Sampler kernels (contract §9.6 / roadmap §9.10 / AGENTS.md §5)
//   * Greedy: argmax with the LOWEST token id on exact ties; NaN never wins (+0 == -0 -> lower id).
//   * No final logit softcap for Qwen4: `softcap = 0` disables it (`cap * tanh(x / cap)` before temperature).
//   * Sampling: z_i = softcap(l_i) * inv_temp; categorical draws use Gumbel-max with Philox4x32-10 noise
//     (key = seed, counter = (token, position, sequence, stream tag)); uniforms strictly inside (0, 1).
//   * Mode B (T > 0 spec verify): for r = 0..K-1 accept draft d_r iff p_r(d) > 0 and (p_r(d) >= q_r(d) or
//     u * q_r(d) < p_r(d)) (q = max(q, 0), NaN -> 0); on the first rejection emit a sample from
//     norm(max(0, p_r - q_r)) and stop; if every draft is accepted emit a bonus sample from p_K.
//     Bit-faithful to the Metal reference except two deliberate fixes: the p > 0 accept guard (Metal accepts a
//     p = 0 draft when q = 0) and the exact 23-bit qw4_u01 lattice (see qw4_common.cuh).
// =================================================================================================================
inline constexpr uint32_t kQw4TagSample   = 0x53414D50u; // 'SAMP'
inline constexpr uint32_t kQw4TagAccept   = 0x41434350u; // 'ACCP'
inline constexpr uint32_t kQw4TagResidual = 0x52455344u; // 'RESD'
inline constexpr uint32_t kQw4TagBonus    = 0x424F4E53u; // 'BONS'

__device__ __forceinline__ bool qw4_better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = qw4_isnan(va);
    const bool nb = qw4_isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib; // both NaN: total order by id
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// Deterministic argmax over a 1024-thread block (32 warps). Result broadcast to all threads. 3 barriers.
__device__ __forceinline__ void qw4_block_argmax(float& bv, uint32_t& bi, float* tv, uint32_t* ti, uint32_t tid,
                                                 uint32_t sg) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __shfl_xor_sync(kQw4FullMask, bv, off);
        const uint32_t oi = __shfl_xor_sync(kQw4FullMask, bi, off);
        if (qw4_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if ((tid & 31u) == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float    wv = tv[0];
        uint32_t wi = ti[0];
        for (uint32_t i = 1u; i < 32u; ++i) {
            if (qw4_better(tv[i], ti[i], wv, wi)) {
                wv = tv[i];
                wi = ti[i];
            }
        }
        tv[32] = wv;
        ti[32] = wi;
    }
    __syncthreads();
    bv = tv[32];
    bi = ti[32];
    __syncthreads();
}

__device__ __forceinline__ float qw4_softcap(float x, float cap) {
    return (cap > 0.0f) ? __fmul_rn(cap, tanhf(x / cap)) : x;
}

// z = softcap(l) * inv_temp (separately rounded product, never contracted into a following add).
__device__ __forceinline__ float qw4_scaled_logit(float l, float cap, float inv_temp) {
    return __fmul_rn(qw4_softcap(l, cap), inv_temp);
}

// qw4_argmax. Grid R x 1024.
__launch_bounds__(1024)
__global__ void qw4_argmax(const float* logits, int32_t* ids, float* vals, Qw4ArgmaxParams p) {
    __shared__ float    tv[33];
    __shared__ uint32_t ti[33];
    const uint32_t r   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float*   row = logits + uint64_t(r) * p.stride;
    float    bv = qw4_qnan();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < p.vocab; i += 1024u) {
        const float v = row[i];
        if (qw4_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4_block_argmax(bv, bi, tv, ti, tid, tid >> 5);
    if (tid == 0u) {
        ids[r]  = int32_t(bi);
        vals[r] = bv;
    }
}

// qw4_sample: categorical sample of softmax(softcap(l) * inv_temp) via Gumbel-max. Grid R x 1024.
__launch_bounds__(1024)
__global__ void qw4_sample(const float* logits, int32_t* ids, Qw4SampleParams p) {
    __shared__ float    tv[33];
    __shared__ uint32_t ti[33];
    const uint32_t r   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint2    key = make_uint2(p.seed_lo, p.seed_hi);
    const float*   row = logits + uint64_t(r) * p.stride;
    float    bv = -qw4_inf();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        if (qw4_isnan(l) || l == -qw4_inf()) {
            continue;
        }
        const uint32_t x = qw4_philox4x32_10(make_uint4(i, p.pos0 + r, 0u, kQw4TagSample), key).x;
        const float    v = __fadd_rn(qw4_scaled_logit(l, p.softcap, p.inv_temp), qw4_gumbel(x));
        if (qw4_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4_block_argmax(bv, bi, tv, ti, tid, tid >> 5);
    if (tid == 0u) {
        ids[r] = int32_t(bi);
    }
}

// Row softmax statistics of z = softcap(l) * inv_temp (max + fixed-order sum of exp(z - max)). 4 barriers.
__device__ __forceinline__ float2 qw4_row_stats(const float* row, const Qw4ModeBParams& p, float* red, uint32_t tid,
                                                uint32_t sg, uint32_t lane) {
    float m = -qw4_inf();
    for (uint32_t i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        if (!qw4_isnan(l)) {
            m = fmaxf(m, qw4_scaled_logit(l, p.softcap, p.inv_temp));
        }
    }
    m = qw4_warp_max(m);
    if (lane == 0u) {
        red[sg] = m;
    }
    __syncthreads();
    float gm = red[0];
    for (uint32_t i = 1u; i < 32u; ++i) {
        gm = fmaxf(gm, red[i]);
    }
    __syncthreads();
    float s = 0.0f;
    for (uint32_t i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        if (!qw4_isnan(l)) {
            s = __fadd_rn(s, expf(__fsub_rn(qw4_scaled_logit(l, p.softcap, p.inv_temp), gm)));
        }
    }
    s = qw4_warp_sum(s);
    if (lane == 0u) {
        red[sg] = s;
    }
    __syncthreads();
    float gs = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        gs = __fadd_rn(gs, red[i]);
    }
    __syncthreads();
    return make_float2(gm, gs);
}

__device__ __forceinline__ float qw4_prob(float l, float2 st, const Qw4ModeBParams& p) {
    if (qw4_isnan(l)) {
        return 0.0f;
    }
    return expf(__fsub_rn(qw4_scaled_logit(l, p.softcap, p.inv_temp), st.x)) / st.y;
}

// qw4_spec_verify_mode_b. Grid n_seq x 1024. tokens[count..R-1] = -1.
__launch_bounds__(1024)
__global__ void qw4_spec_verify_mode_b(const float* logits, const float* qprobs, const int32_t* drafts, int32_t* tokens, uint32_t* count, Qw4ModeBParams p) {
    __shared__ float    red[32];
    __shared__ float    tv[33];
    __shared__ uint32_t ti[33];
    const uint32_t b    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint2    key  = make_uint2(p.seed_lo, p.seed_hi);
    const uint32_t R    = qw4_maxu(p.rows, 1u);
    const uint32_t K    = R - 1u;
    const float*   lseq = logits + uint64_t(b) * R * p.logit_stride;
    int32_t*       tout = tokens + uint64_t(b) * R;

    for (uint32_t r = 0u; r < K; ++r) {
        const float*  lrow = lseq + uint64_t(r) * p.logit_stride;
        const float*  qrow = qprobs + (uint64_t(b) * K + r) * p.q_stride;
        const float2  st   = qw4_row_stats(lrow, p, red, tid, sg, lane);
        const int32_t d    = drafts[uint64_t(b) * K + r];
        bool accept = false; // block-uniform: every thread evaluates identical inputs
        if (d >= 0 && uint32_t(d) < p.vocab) {
            const float pd = qw4_prob(lrow[d], st, p);
            const float qd = fmaxf(qrow[d], 0.0f); // NaN / negative draft prob -> 0 (fmaxf returns the non-NaN)
            const float u  = qw4_u01(qw4_philox4x32_10(make_uint4(p.pos0 + r, b, 0u, kQw4TagAccept), key).x);
            // pd > 0 guard (deviation from Metal, matches st_sample_mode_b): without it a p = 0 draft (-inf / NaN
            // logit) with q = 0 satisfies 0 >= 0 and a zero-probability token would be emitted.
            accept = (pd > 0.0f) && ((pd >= qd) || (__fmul_rn(u, qd) < pd));
        }
        if (accept) {
            if (tid == 0u) {
                tout[r] = d;
            }
            continue;
        }
        // Residual resample from norm(max(0, p - q)) (Gumbel-max over log residual; p fallback if empty).
        float    bv = -qw4_inf();
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < p.vocab; i += 1024u) {
            const float res = __fsub_rn(qw4_prob(lrow[i], st, p), fmaxf(qrow[i], 0.0f));
            if (res > 0.0f) {
                const uint32_t x = qw4_philox4x32_10(make_uint4(i, p.pos0 + r, b, kQw4TagResidual), key).x;
                const float    v = __fadd_rn(logf(res), qw4_gumbel(x));
                if (qw4_better(v, i, bv, bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
        qw4_block_argmax(bv, bi, tv, ti, tid, sg);
        if (bi == 0xFFFFFFFFu) { // block-uniform (broadcast result)
            for (uint32_t i = tid; i < p.vocab; i += 1024u) {
                const float pv = qw4_prob(lrow[i], st, p);
                if (pv > 0.0f) {
                    const uint32_t x = qw4_philox4x32_10(make_uint4(i, p.pos0 + r, b, kQw4TagResidual), key).x;
                    const float    v = __fadd_rn(logf(pv), qw4_gumbel(x));
                    if (qw4_better(v, i, bv, bi)) {
                        bv = v;
                        bi = i;
                    }
                }
            }
            qw4_block_argmax(bv, bi, tv, ti, tid, sg);
        }
        if (tid == 0u) {
            tout[r] = int32_t(bi);
            for (uint32_t j = r + 1u; j < R; ++j) {
                tout[j] = -1; // slots past `count` are defined (-1), never stale
            }
            count[b] = r + 1u;
        }
        return; // block-uniform
    }

    // All drafts accepted: bonus token from p_K.
    const float* lrow = lseq + uint64_t(K) * p.logit_stride;
    float    bv = -qw4_inf();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < p.vocab; i += 1024u) {
        const float l = lrow[i];
        if (qw4_isnan(l) || l == -qw4_inf()) {
            continue;
        }
        const uint32_t x = qw4_philox4x32_10(make_uint4(i, p.pos0 + K, b, kQw4TagBonus), key).x;
        const float    v = __fadd_rn(qw4_scaled_logit(l, p.softcap, p.inv_temp), qw4_gumbel(x));
        if (qw4_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4_block_argmax(bv, bi, tv, ti, tid, sg);
    if (tid == 0u) {
        tout[K]  = int32_t(bi);
        count[b] = K + 1u;
    }
}

// qw4_philox_fill: out[i] = Philox4x32-10((ctr_x0 + i, ctr_y, ctr_z, ctr_w), (key_lo, key_hi)).
// Grid ceil(count / 256) x 256.
__global__ void qw4_philox_fill(uint4* out, Qw4PhiloxParams p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) {
        return;
    }
    out[i] = qw4_philox4x32_10(make_uint4(p.ctr_x0 + i, p.ctr_y, p.ctr_z, p.ctr_w), make_uint2(p.key_lo, p.key_hi));
}

// =================================================================================================================
// v0.18 qw4_moe_combine_dec8 (rollback: STATOR_NO_V18_MOE_COMBINE_DECODE=1 -> detail::launch_moe_combine unchanged).
// Decode / verify combine for rows R = 1..8 and top_k <= 8 (the v0.12 vec8 kernel only engages for rows >= 8, so R = 1..7
// ran the unvectorised scalar kernel). Grid (ceil((D / 8) / 256), R) x 256. One thread owns 8 contiguous columns:
// every routed-expert 16-byte slice (<= 8) and the shared-expert slice are issued up front (compile-time-unrolled i < 8
// with a block-uniform i < K guard => register arrays only, LOCAL: 0), then accumulated in exactly the original order:
//   acc = 0; for i in ascending expert-id slots: acc = fadd_rn(acc, y_i) [hf_bitwise: acc = rA(fadd_rn(acc, y_i))]
//   shv = rA(fmul_rn(sigma_s, sh));  out = rA(fadd_rn(acc, shv));  hc_fuse: X_s <- qw4_hc_write_elem(X_s, out, inj_s)
// followed by ONE 16-byte coalesced store of `out` (and one 16-byte read-modify-write per HC stream). Bitwise ==
// qw4_moe_combine (qw4_fp8b128_moe_exact.cu): same slot order (ascending expert id, insertion sort by id), same FP32
// add order, same BF16 rounding. The setup below is a verbatim copy of qw4m_combine_setup (that TU's helper is
// file-local).
// =================================================================================================================
inline constexpr uint32_t kQw4CombineDecMaxK = 8u;

__device__ __forceinline__ void qw4_combine_dec_setup(const int32_t* ids, const uint16_t* gate, uint32_t r, uint32_t K,
                                                      const Qw4MoeCombineParams& p, uint32_t* s_ord, int32_t* s_key,
                                                      float* s_sig) {
    if (threadIdx.x == 0u) {
        for (uint32_t s = 0u; s < K; ++s) {
            const int32_t e = ids[uint64_t(r) * K + s];
            uint32_t      j = s;
            while (j > 0u && s_key[j - 1u] > e) {
                s_key[j] = s_key[j - 1u];
                s_ord[j] = s_ord[j - 1u];
                --j;
            }
            s_key[j] = e;
            s_ord[j] = s;
        }
        *s_sig = (p.has_shared != 0u) ? qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.gate_stride]))) : 0.0f;
    }
    __syncthreads();
}

__global__ void qw4_moe_combine_dec8(const uint16_t* y, const int32_t* ids, const uint16_t* sh, const uint16_t* gate,
                                     uint16_t* out, uint16_t* hc_x, const uint16_t* hc_inj, Qw4MoeCombineParams p) {
    const uint32_t r = blockIdx.y;
    if (r >= p.rows) {
        return; // block-uniform
    }
    const uint32_t K = qw4_minu(p.top_k, kQw4CombineDecMaxK); // launcher guarantees top_k <= 8

    __shared__ uint32_t s_ord[16];
    __shared__ int32_t  s_key[16];
    __shared__ float    s_sig;
    qw4_combine_dec_setup(ids, gate, r, K, p, s_ord, s_key, &s_sig);

    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (p.d_model >> 3)) {
        return;
    }
    const uint32_t d8 = t * 8u;

    uint4 y4[kQw4CombineDecMaxK];
#pragma unroll
    for (uint32_t i = 0u; i < kQw4CombineDecMaxK; ++i) {
        y4[i] = make_uint4(0u, 0u, 0u, 0u);
        if (i < K) {
            y4[i] = *reinterpret_cast<const uint4*>(y + (uint64_t(r) * K + s_ord[i]) * p.d_model + d8);
        }
    }
    uint4 sh4 = make_uint4(0u, 0u, 0u, 0u);
    if (p.has_shared != 0u) {
        sh4 = *reinterpret_cast<const uint4*>(sh + uint64_t(r) * p.shared_stride + d8);
    }

    float shv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (p.has_shared != 0u) {
        float shf[8];
        qw4_unpack8(sh4, shf);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            shv[j] = qw4_rA(__fmul_rn(s_sig, shf[j]));
        }
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (p.hf_bitwise != 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < kQw4CombineDecMaxK; ++i) {
            if (i < K) {
                float yf[8];
                qw4_unpack8(y4[i], yf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] = qw4_rA(__fadd_rn(acc[j], yf[j]));
                }
            }
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kQw4CombineDecMaxK; ++i) {
            if (i < K) {
                float yf[8];
                qw4_unpack8(y4[i], yf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] = __fadd_rn(acc[j], yf[j]);
                }
            }
        }
    }

    uint16_t ob[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ob[j] = qw4_f2bf(__fadd_rn(acc[j], shv[j]));
    }
    const uint4 out4 = make_uint4(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16), uint32_t(ob[2]) | (uint32_t(ob[3]) << 16),
                                  uint32_t(ob[4]) | (uint32_t(ob[5]) << 16), uint32_t(ob[6]) | (uint32_t(ob[7]) << 16));
    *reinterpret_cast<uint4*>(out + uint64_t(r) * p.out_stride + d8) = out4;

    if (p.hc_fuse != 0u) {
        float ov[8];
        qw4_unpack8(out4, ov);
#pragma unroll 1
        for (uint32_t st = 0u; st < p.hc_count; ++st) {
            const float inj = qw4_bf2f(hc_inj[uint64_t(r) * p.inj_stride + st]);
            uint4* const hp =
                reinterpret_cast<uint4*>(hc_x + uint64_t(r) * p.hc_row_stride + uint64_t(st) * p.d_model + d8);
            const uint4 hq   = *hp;
            uint32_t    w[4] = {hq.x, hq.y, hq.z, hq.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t lo = qw4_hc_write_elem(static_cast<uint16_t>(w[j] & 0xFFFFu), ov[2u * j], inj);
                const uint32_t hi = qw4_hc_write_elem(static_cast<uint16_t>(w[j] >> 16), ov[2u * j + 1u], inj);
                w[j]              = lo | (hi << 16);
            }
            *hp = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
}

namespace {

// v0.18 rollback toggles: re-read on every call (never cached); set, non-empty and != "0" disables.
inline bool v18_flag_disabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace

// The single predicate that picks qw4_moe_combine_dec8 (exported so the test can assert the guard itself, not only
// that two launches agree): live rollback flag, rows 1..8, top_k 1..8, D / strides % 8 == 0, 16-byte aligned y / out /
// (sh) / (hc_x) pointers.
bool qw4_v18_moe_combine_dec8_selected(uint32_t rows, uint32_t top_k, uint32_t d_model, uint32_t out_stride,
                                       uint32_t shared_stride, bool has_shared, bool hc_fuse, uint32_t hc_row_stride,
                                       const void* y, const void* sh, const void* out, const void* hc_x) {
    return !v18_flag_disabled("STATOR_NO_V18_MOE_COMBINE_DECODE") && (rows >= 1u) && (rows <= 8u) && (top_k >= 1u) &&
           (top_k <= kQw4CombineDecMaxK) && (d_model % 8u == 0u) && (out_stride % 8u == 0u) &&
           (shared_stride % 8u == 0u) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) &&
           (!has_shared || ((reinterpret_cast<uintptr_t>(sh) & 15u) == 0u)) &&
           ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
           (!hc_fuse || ((hc_row_stride % 8u == 0u) && ((reinterpret_cast<uintptr_t>(hc_x) & 15u) == 0u)));
}

// Dispatch used by Qwen4Kernels::moe_combine: the decode kernel when every precondition holds, else the unchanged
// detail::launch_moe_combine (scalar / v0.12 vec8).
cudaError_t launch_moe_combine_v18(cudaStream_t s, const Qw4MoeCombineParams& p, const uint16_t* y, const int32_t* ids,
                                   const uint16_t* sh, const uint16_t* gate, uint16_t* out, uint16_t* hc_x,
                                   const uint16_t* hc_inj) {
    const bool use_dec8 = qw4_v18_moe_combine_dec8_selected(p.rows, p.top_k, p.d_model, p.out_stride, p.shared_stride,
                                                            p.has_shared != 0u, p.hc_fuse != 0u, p.hc_row_stride, y,
                                                            sh, out, hc_x);
    if (use_dec8) {
        qw4_moe_combine_dec8<<<dim3(qw4_ceil_div(p.d_model / 8u, 256u), p.rows), dim3(256), 0, s>>>(y, ids, sh, gate, out,
                                                                                                    hc_x, hc_inj, p);
        return cudaGetLastError();
    }
    return launch_moe_combine(s, p, y, ids, sh, gate, out, hc_x, hc_inj);
}

// Test hook (src/models/qwen4/kernels is the only TU that can name the kernel symbol without -rdc).
cudaError_t qw4_v18_moe_combine_dec8_local_bytes(uint32_t* out) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, qw4_moe_combine_dec8);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return e;
    }
    *out = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    return cudaSuccess;
}

} // namespace detail

namespace {

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline Status cuda_err(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

// [a, a + na) and [b, b + nb) overlap in device VA space.
inline bool overlaps(const BufferView& a, const BufferView& b) noexcept {
    return a.dev_addr < b.dev_addr + b.size && b.dev_addr < a.dev_addr + a.size;
}

inline bool aligned(const BufferView& v, uint64_t align) noexcept {
    return (v.dev_addr % align) == 0u;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

// Bytes needed by a strided row-major tensor: (rows - 1) * stride + width elements.
inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0 ? 0 : (uint64_t(rows - 1) * stride + width) * elem;
}

inline cudaStream_t raw(CudaStream& s) noexcept {
    return static_cast<cudaStream_t>(s.raw_stream());
}

#define QW4_REQUIRE(cond, msg) \
    do {                       \
        if (!(cond)) {         \
            return bad(msg);   \
        }                      \
    } while (0)

#define QW4_TRY(expr)              \
    do {                           \
        const Status _st = (expr); \
        if (!_st.ok()) {           \
            return _st;            \
        }                          \
    } while (0)

#define QW4_CUDA(expr, what)                  \
    do {                                      \
        const cudaError_t _ce = (expr);       \
        if (_ce != cudaSuccess) {             \
            return cuda_err(_ce, (what));     \
        }                                     \
    } while (0)

} // namespace

// =================================================================================================================
// Host helpers
// =================================================================================================================
void rope_inv_freq_fp32(float theta, float* out32) {
    for (uint32_t i = 0; i < QW4_ROT_PAIRS; ++i) {
        const float e = static_cast<float>(2u * i) / static_cast<float>(QW4_ROT_DIM);
        out32[i] = 1.0f / std::pow(theta, e);
    }
}

void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const Qw4PleHashConsts& hc, uint32_t* out) {
    auto hist = [&](int64_t t) -> int32_t { return t == 0 ? ctx[0] : (t == 1 ? ctx[1] : ids[t - 2]); };
    for (uint32_t r = 0; r < rows; ++r) {
        const int64_t  t  = int64_t(r) + 2;
        const int32_t  s0 = hist(t);
        const int32_t  s1 = hist(t - 1);
        const int32_t  s2 = (s1 == eos) ? eos : hist(t - 2);
        const uint64_t m2 = (uint64_t(uint32_t(s0)) * hc.mult[0]) ^ (uint64_t(uint32_t(s1)) * hc.mult[1]);
        const uint64_t m3 = m2 ^ (uint64_t(uint32_t(s2)) * hc.mult[2]);
        for (uint32_t h = 0; h < QW4_PLE_HEADS; ++h) {
            const uint64_t mixed = h < 8 ? m2 : m3;
            out[size_t(r) * QW4_PLE_HEADS + h] = uint32_t(mixed % hc.prime[h]) + hc.off[h];
        }
    }
}

Status Qwen4Kernels::init(CudaDevice& dev) {
    ready_ = false;
    const DeviceCapabilities& caps = dev.caps();
    if (caps.sm_major != 0 && caps.sm_major < 8) {
        return Status::Err(ErrorCode::Unsupported, "Qwen4Kernels::init: compute capability >= 8.0 required");
    }
    ready_ = true;
    return Status::Ok();
}

// =================================================================================================================
// Dense BF16 GEMV / FP8_Block128 GEMV
// =================================================================================================================
Status Qwen4Kernels::bf16_gemv(CudaStream& s, const Bf16GemvArgs& a) const {
    QW4_REQUIRE(ready_, "bf16_gemv: kernels not initialised");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.n > 0 && a.k > 0, "bf16_gemv: empty shape");
    QW4_REQUIRE((a.k % 8u) == 0 && (xs % 8u) == 0, "bf16_gemv: k and x_stride must be multiples of 8");
    QW4_REQUIRE(xs >= a.k && ys >= a.n, "bf16_gemv: stride smaller than row");
    QW4_REQUIRE(!(a.hc_fuse && a.out_f32), "bf16_gemv: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4_REQUIRE(has(a.w, uint64_t(a.n) * a.k * 2u), "bf16_gemv: weight view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2)), "bf16_gemv: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "bf16_gemv: y view too small");
    QW4_REQUIRE(aligned(a.x, 16) && aligned(a.w, 16), "bf16_gemv: x / w must be 16-byte aligned");
    if (a.hc_fuse) {
        QW4_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "bf16_gemv: hc_count out of range");
        QW4_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2)), "bf16_gemv: hc_x view too small");
        QW4_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2)), "bf16_gemv: hc_inj view too small");
    }
    const cudaStream_t st = raw(s);
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - r0);
        Qw4GemvParams p{};
        p.n             = a.n;
        p.k             = a.k;
        p.rows          = rr;
        p.x_stride      = xs;
        p.y_stride      = ys;
        p.out_f32       = a.out_f32 ? 1u : 0u;
        p.hc_fuse       = a.hc_fuse ? 1u : 0u;
        p.hc_count      = a.hc_count;
        p.hc_row_stride = hs;
        p.inj_stride    = is;
        const BufferView xv = a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2));
        const BufferView yv = a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb));
        uint16_t*        hx = a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.hc_count * a.n, 2))
                                              .dev_ptr<uint16_t>()
                                        : nullptr;
        const uint16_t*  hi = a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, span(rr, is, a.hc_count, 2))
                                              .dev_ptr<const uint16_t>()
                                        : nullptr;
        QW4_CUDA(detail::launch_bf16_gemv(st, p, xv.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint16_t>(),
                                          yv.dev_ptr<void>(), hx, hi),
                 "bf16_gemv");
    }
    return Status::Ok();
}

Status Qwen4Kernels::bf16_gemv_pair(CudaStream& s, const Bf16GemvPairArgs& a) const {
    QW4_REQUIRE(ready_, "bf16_gemv_pair: kernels not initialised");
    const uint32_t xs  = or_default(a.x_stride, a.k);
    const uint32_t y0s = or_default(a.y0_stride, a.n0);
    const uint32_t y1s = or_default(a.y1_stride, a.n1);
    QW4_REQUIRE(a.rows > 0u && a.rows <= QW4_MAX_ROWS, "bf16_gemv_pair: rows must be 1..8");
    QW4_REQUIRE(a.n0 >= 1u && a.n0 <= 512u && a.n1 >= 1u && a.n1 <= 512u, "bf16_gemv_pair: n0 and n1 must be in [1, 512]");
    QW4_REQUIRE(a.k >= 1024u && (a.k % 8u) == 0u && (xs % 8u) == 0u, "bf16_gemv_pair: k >= 1024 and k / x_stride multiples of 8 required");
    QW4_REQUIRE(xs >= a.k && y0s >= a.n0 && y1s >= a.n1, "bf16_gemv_pair: stride smaller than row");
    QW4_REQUIRE(has(a.w0, uint64_t(a.n0) * a.k * 2u) && has(a.w1, uint64_t(a.n1) * a.k * 2u), "bf16_gemv_pair: weight view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2u)), "bf16_gemv_pair: x view too small");
    QW4_REQUIRE(has(a.y0, span(a.rows, y0s, a.n0, 2u)) && has(a.y1, span(a.rows, y1s, a.n1, 2u)), "bf16_gemv_pair: y view too small");
    QW4_REQUIRE(aligned(a.x, 16) && aligned(a.w0, 16) && aligned(a.w1, 16), "bf16_gemv_pair: x / w0 / w1 must be 16-byte aligned");
    Qw4GemvPairParams p{};
    p.n0        = a.n0;
    p.n1        = a.n1;
    p.k         = a.k;
    p.rows      = a.rows;
    p.x_stride  = xs;
    p.y0_stride = y0s;
    p.y1_stride = y1s;
    QW4_CUDA(detail::launch_bf16_gemv_pair(raw(s), p, a.x.dev_ptr<const uint16_t>(), a.w0.dev_ptr<const uint16_t>(),
                                           a.w1.dev_ptr<const uint16_t>(), a.y0.dev_ptr<uint16_t>(),
                                           a.y1.dev_ptr<uint16_t>()),
             "bf16_gemv_pair");
    return Status::Ok();
}

Status Qwen4Kernels::fp8b128_gemv(CudaStream& s, const Fp8GemvArgs& a) const {
    QW4_REQUIRE(ready_, "fp8b128_gemv: kernels not initialised");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    QW4_REQUIRE(a.rows > 0 && a.n > 0 && a.k > 0, "fp8b128_gemv: empty shape");
    QW4_REQUIRE((a.n % 128u) == 0 && (a.k % 128u) == 0, "fp8b128_gemv: n and k must be multiples of 128");
    QW4_REQUIRE((xs % 4u) == 0 && xs >= a.k && ys >= a.n, "fp8b128_gemv: bad strides");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4_REQUIRE(has(a.w, uint64_t(a.n) * a.k), "fp8b128_gemv: weight view too small");
    QW4_REQUIRE(has(a.scale, uint64_t(a.n / 128u) * (a.k / 128u) * 4u), "fp8b128_gemv: scale view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2)), "fp8b128_gemv: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "fp8b128_gemv: y view too small");
    QW4_REQUIRE(aligned(a.x, 8) && aligned(a.w, 4) && aligned(a.scale, 4),
                "fp8b128_gemv: x must be 8-byte and w / scale 4-byte aligned");
    const cudaStream_t st = raw(s);
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - r0);
        Qw4GemvParams p{};
        p.n        = a.n;
        p.k        = a.k;
        p.rows     = rr;
        p.x_stride = xs;
        p.y_stride = ys;
        p.out_f32  = a.out_f32 ? 1u : 0u;
        const BufferView xv = a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2));
        const BufferView yv = a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb));
        QW4_CUDA(detail::launch_fp8b128_gemv(st, p, xv.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint8_t>(),
                                             a.scale.dev_ptr<const float>(), yv.dev_ptr<void>()),
                 "fp8b128_gemv");
    }
    return Status::Ok();
}

// =================================================================================================================
// MoE
// =================================================================================================================
Status Qwen4Kernels::moe_route(CudaStream& s, const MoeRouteArgs& a) const {
    QW4_REQUIRE(ready_, "moe_route: kernels not initialised");
    const uint32_t ls = or_default(a.logit_stride, a.n_experts);
    QW4_REQUIRE(a.rows > 0 && a.n_experts > 0 && a.n_experts <= 1024, "moe_route: n_experts must be 1..1024");
    QW4_REQUIRE(a.top_k > 0 && a.top_k <= 16 && a.top_k <= a.n_experts, "moe_route: top_k must be 1..16");
    QW4_REQUIRE(has(a.logits, span(a.rows, ls, a.n_experts, 2)), "moe_route: logits view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_route: ids view too small");
    QW4_REQUIRE(has(a.weights, uint64_t(a.rows) * a.top_k * 2u), "moe_route: weights view too small");
    QW4_REQUIRE(has(a.probs, uint64_t(a.rows) * a.n_experts * 4u), "moe_route: probs view too small");
    const Qw4RouteParams p{a.rows, a.n_experts, a.top_k, ls};
    QW4_CUDA(detail::launch_moe_route(raw(s), p, a.logits.dev_ptr<const uint16_t>(), a.ids.dev_ptr<int32_t>(),
                                      a.weights.dev_ptr<uint16_t>(), a.probs.dev_ptr<float>()),
             "moe_route");
    return Status::Ok();
}

Status Qwen4Kernels::moe_union(CudaStream& s, const MoeUnionArgs& a) const {
    QW4_REQUIRE(ready_, "moe_union: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "moe_union: rows must be 1..8");
    QW4_REQUIRE(a.top_k > 0 && a.top_k <= 16 && a.n_experts <= 1024, "moe_union: bad top_k / n_experts");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_union: ids view too small");
    QW4_REQUIRE(has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u), "moe_union: union_ids view too small");
    QW4_REQUIRE(has(a.union_count, 4u), "moe_union: union_count view too small");
    const Qw4MoeUnionParams p{a.rows, a.top_k, a.n_experts, 0u};
    QW4_CUDA(detail::launch_moe_union(raw(s), p, a.ids.dev_ptr<const int32_t>(), a.union_ids.dev_ptr<int32_t>(),
                                      a.union_count.dev_ptr<uint32_t>()),
             "moe_union");
    return Status::Ok();
}

namespace {

Status check_experts(const MoeExpertWeights& ew) {
    QW4_REQUIRE(ew.n_experts > 0 && ew.d_model > 0 && ew.d_ff > 0, "moe: empty expert shape");
    QW4_REQUIRE((ew.d_model % 128u) == 0 && (ew.d_ff % 128u) == 0, "moe: d_model / d_ff must be multiples of 128");
    const uint64_t wb = uint64_t(ew.n_experts) * ew.d_ff * ew.d_model;
    const uint64_t sb = uint64_t(ew.n_experts) * (ew.d_ff / 128u) * (ew.d_model / 128u) * 4u;
    QW4_REQUIRE(has(ew.w_gate, wb) && has(ew.w_up, wb) && has(ew.w_down, wb), "moe: expert weight view too small");
    QW4_REQUIRE(has(ew.s_gate, sb) && has(ew.s_up, sb) && has(ew.s_down, sb), "moe: expert scale view too small");
    QW4_REQUIRE(aligned(ew.w_gate, 4) && aligned(ew.w_up, 4) && aligned(ew.w_down, 4) && aligned(ew.s_gate, 4) &&
                    aligned(ew.s_up, 4) && aligned(ew.s_down, 4),
                "moe: expert weights / scales must be 4-byte aligned");
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::moe_gate_up(CudaStream& s, const MoeGateUpArgs& a) const {
    QW4_REQUIRE(ready_, "moe_gate_up: kernels not initialised");
    QW4_TRY(check_experts(a.ew));
    const uint32_t xs = or_default(a.x_stride, a.ew.d_model);
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS && a.top_k > 0 && a.top_k <= 16, "moe_gate_up: bad rows/top_k");
    QW4_REQUIRE((xs % 4u) == 0, "moe_gate_up: x_stride must be a multiple of 4");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.ew.d_model, 2)), "moe_gate_up: x view too small");
    QW4_REQUIRE(aligned(a.x, 8), "moe_gate_up: x must be 8-byte aligned");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) &&
                    has(a.union_count, 4u),
                "moe_gate_up: routing views too small");
    QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_gate_up: h view too small");
    const Qw4MoeExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, xs, a.ew.n_experts, 0u, 0u};
    QW4_CUDA(detail::launch_moe_gate_up(raw(s), p, a.rows * a.top_k, a.x.dev_ptr<const uint16_t>(),
                                        a.ids.dev_ptr<const int32_t>(), a.union_ids.dev_ptr<const int32_t>(),
                                        a.union_count.dev_ptr<const uint32_t>(), a.ew.w_gate.dev_ptr<const uint8_t>(),
                                        a.ew.s_gate.dev_ptr<const float>(), a.ew.w_up.dev_ptr<const uint8_t>(),
                                        a.ew.s_up.dev_ptr<const float>(), a.h.dev_ptr<uint16_t>()),
             "moe_gate_up");
    return Status::Ok();
}

Status Qwen4Kernels::moe_down(CudaStream& s, const MoeDownArgs& a) const {
    QW4_REQUIRE(ready_, "moe_down: kernels not initialised");
    QW4_TRY(check_experts(a.ew));
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS && a.top_k > 0 && a.top_k <= 16, "moe_down: bad rows/top_k");
    QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_down: h view too small");
    QW4_REQUIRE(aligned(a.h, 8), "moe_down: h must be 8-byte aligned");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.weights, uint64_t(a.rows) * a.top_k * 2u) &&
                    has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_count, 4u),
                "moe_down: routing views too small");
    QW4_REQUIRE(has(a.y, uint64_t(a.rows) * a.top_k * a.ew.d_model * 2u), "moe_down: y view too small");
    const Qw4MoeExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, a.ew.d_ff, a.ew.n_experts, 0u, 0u};
    QW4_CUDA(detail::launch_moe_down(raw(s), p, a.rows * a.top_k, a.h.dev_ptr<const uint16_t>(),
                                     a.ids.dev_ptr<const int32_t>(), a.weights.dev_ptr<const uint16_t>(),
                                     a.union_ids.dev_ptr<const int32_t>(), a.union_count.dev_ptr<const uint32_t>(),
                                     a.ew.w_down.dev_ptr<const uint8_t>(), a.ew.s_down.dev_ptr<const float>(),
                                     a.y.dev_ptr<uint16_t>()),
             "moe_down");
    return Status::Ok();
}

Status Qwen4Kernels::swiglu(CudaStream& s, const SwigluArgs& a) const {
    QW4_REQUIRE(ready_, "swiglu: kernels not initialised");
    const uint32_t gs = or_default(a.g_stride, a.n), us = or_default(a.u_stride, a.n), hs = or_default(a.h_stride, a.n);
    QW4_REQUIRE(a.rows > 0 && a.n > 0, "swiglu: empty shape");
    QW4_REQUIRE(has(a.g, span(a.rows, gs, a.n, 2)) && has(a.u, span(a.rows, us, a.n, 2)) &&
                    has(a.h, span(a.rows, hs, a.n, 2)),
                "swiglu: view too small");
    const Qw4SwigluParams p{a.rows, a.n, gs, us, hs, 0u, 0u, 0u};
    QW4_CUDA(detail::launch_swiglu(raw(s), p, a.g.dev_ptr<const uint16_t>(), a.u.dev_ptr<const uint16_t>(),
                                   a.h.dev_ptr<uint16_t>()),
             "swiglu");
    return Status::Ok();
}

Status Qwen4Kernels::moe_combine(CudaStream& s, const MoeCombineArgs& a) const {
    QW4_REQUIRE(ready_, "moe_combine: kernels not initialised");
    const uint32_t ss = or_default(a.shared_stride, a.d_model);
    const uint32_t gs = or_default(a.gate_stride, 1);
    const uint32_t os = or_default(a.out_stride, a.d_model);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.d_model);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.top_k > 0 && a.top_k <= 16 && a.d_model > 0, "moe_combine: bad shape");
    QW4_REQUIRE(has(a.y_experts, uint64_t(a.rows) * a.top_k * a.d_model * 2u), "moe_combine: y view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_combine: ids view too small");
    QW4_REQUIRE(has(a.out, span(a.rows, os, a.d_model, 2)), "moe_combine: out view too small");
    if (a.has_shared) {
        QW4_REQUIRE(has(a.shared, span(a.rows, ss, a.d_model, 2)) && has(a.shared_gate, span(a.rows, gs, 1, 2)),
                    "moe_combine: shared views too small");
    }
    if (a.hc_fuse) {
        QW4_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "moe_combine: hc_count out of range");
        QW4_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.d_model, 2)) &&
                        has(a.hc_inj, span(a.rows, is, a.hc_count, 2)),
                    "moe_combine: hc views too small");
    }
    Qw4MoeCombineParams p{};
    p.rows          = a.rows;
    p.top_k         = a.top_k;
    p.d_model       = a.d_model;
    p.hf_bitwise    = a.hf_bitwise ? 1u : 0u;
    p.has_shared    = a.has_shared ? 1u : 0u;
    p.shared_stride = ss;
    p.gate_stride   = gs;
    p.out_stride    = os;
    p.hc_fuse       = a.hc_fuse ? 1u : 0u;
    p.hc_count      = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride    = is;
    QW4_CUDA(detail::launch_moe_combine_v18(raw(s), p, a.y_experts.dev_ptr<const uint16_t>(), a.ids.dev_ptr<const int32_t>(),
                                        a.has_shared ? a.shared.dev_ptr<const uint16_t>() : nullptr,
                                        a.has_shared ? a.shared_gate.dev_ptr<const uint16_t>() : nullptr,
                                        a.out.dev_ptr<uint16_t>(), a.hc_fuse ? a.hc_x.dev_ptr<uint16_t>() : nullptr,
                                        a.hc_fuse ? a.hc_inj.dev_ptr<const uint16_t>() : nullptr),
             "moe_combine");
    return Status::Ok();
}

Status Qwen4Kernels::moe_layer(CudaStream& s, const MoeLayerArgs& a) const {
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "moe_layer: rows must be 1..8");
    const MoeExpertWeights& ew = a.experts;
    const uint32_t D = ew.d_model, E = ew.n_experts, Is = a.shared_ff;

    Bf16GemvArgs g{};
    g.x = a.x; g.w = a.w_router; g.y = a.logits; g.rows = a.rows; g.n = E; g.k = D;
    QW4_TRY(bf16_gemv(s, g));
    // Shared expert gate/up and scalar gate are independent of routing.
    g.w = a.w_sh_gate; g.y = a.sh_g; g.n = Is;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_sh_up; g.y = a.sh_u;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_sh_gate_scalar; g.y = a.sh_gate; g.n = 1;
    QW4_TRY(bf16_gemv(s, g));

    const MoeRouteArgs ra{a.logits, a.ids, a.weights, a.probs, a.rows, E, a.top_k, E};
    QW4_TRY(moe_route(s, ra));
    const SwigluArgs sw{a.sh_g, a.sh_u, a.sh_h, a.rows, Is, 0, 0, 0};
    QW4_TRY(swiglu(s, sw));

    const MoeUnionArgs ua{a.ids, a.union_ids, a.union_count, a.rows, a.top_k, E};
    QW4_TRY(moe_union(s, ua));
    Bf16GemvArgs gd{};
    gd.x = a.sh_h; gd.w = a.w_sh_down; gd.y = a.sh_out; gd.rows = a.rows; gd.n = D; gd.k = Is;
    QW4_TRY(bf16_gemv(s, gd));

    MoeGateUpArgs gu{};
    gu.x = a.x; gu.ids = a.ids; gu.union_ids = a.union_ids; gu.union_count = a.union_count; gu.h = a.h;
    gu.ew = ew; gu.rows = a.rows; gu.top_k = a.top_k;
    QW4_TRY(moe_gate_up(s, gu));

    MoeDownArgs dn{};
    dn.h = a.h; dn.ids = a.ids; dn.weights = a.weights; dn.union_ids = a.union_ids; dn.union_count = a.union_count;
    dn.y = a.y_experts; dn.ew = ew; dn.rows = a.rows; dn.top_k = a.top_k;
    QW4_TRY(moe_down(s, dn));

    MoeCombineArgs cb{};
    cb.y_experts = a.y_experts; cb.ids = a.ids; cb.shared = a.sh_out; cb.shared_gate = a.sh_gate; cb.out = a.out;
    cb.hc_x = a.hc_x; cb.hc_inj = a.hc_inj; cb.rows = a.rows; cb.top_k = a.top_k; cb.d_model = D;
    cb.gate_stride = 1; cb.has_shared = true; cb.hf_bitwise = a.hf_bitwise; cb.hc_fuse = a.hc_fuse;
    cb.hc_count = a.hc_count;
    return moe_combine(s, cb);
}

// =================================================================================================================
// Norms / HC / RoPE
// =================================================================================================================
Status Qwen4Kernels::rmsnorm(CudaStream& s, const RmsNormArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.n_seg > 0 && a.seg_len > 0, "rmsnorm: empty shape");
    const uint32_t xss = or_default(a.x_seg_stride, a.seg_len);
    const uint32_t yss = or_default(a.y_seg_stride, a.seg_len);
    const uint32_t xrs = or_default(a.x_row_stride, a.n_seg * xss);
    const uint32_t yrs = or_default(a.y_row_stride, a.n_seg * yss);
    const uint32_t wl  = or_default(a.w_len, a.seg_len);
    QW4_REQUIRE((wl % a.seg_len) == 0, "rmsnorm: w_len must be a multiple of seg_len");
    QW4_REQUIRE(has(a.w, uint64_t(wl) * 2u), "rmsnorm: w view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, 0, 2) + span(a.n_seg, xss, a.seg_len, 2)), "rmsnorm: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, yrs, 0, 2) + span(a.n_seg, yss, a.seg_len, 2)), "rmsnorm: y view too small");
    const Qw4RmsNormParams p{a.rows, a.n_seg, a.seg_len, xrs, xss, yrs, yss, wl, a.add_one ? 1u : 0u, a.eps, 0u, 0u};
    QW4_CUDA(detail::launch_rmsnorm(raw(s), p, a.x.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint16_t>(),
                                    a.y.dev_ptr<uint16_t>()),
             "rmsnorm");
    return Status::Ok();
}

Status Qwen4Kernels::rmsnorm_gated(CudaStream& s, const GatedNormArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm_gated: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.dim > 0 && (a.dim % 32u) == 0, "rmsnorm_gated: bad shape");
    const uint32_t xs = or_default(a.x_row_stride, a.heads * a.dim);
    const uint32_t zs = or_default(a.z_row_stride, a.heads * a.dim);
    const uint32_t ys = or_default(a.y_row_stride, a.heads * a.dim);
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.heads * a.dim, 2)) && has(a.z, span(a.rows, zs, a.heads * a.dim, 2)) &&
                    has(a.y, span(a.rows, ys, a.heads * a.dim, 2)) && has(a.w, uint64_t(a.dim) * 2u),
                "rmsnorm_gated: view too small");
    const Qw4GatedNormParams p{a.rows, a.heads, a.dim, xs, zs, ys, a.eps, 0u};
    QW4_CUDA(detail::launch_rmsnorm_gated(raw(s), p, a.x.dev_ptr<const uint16_t>(), a.z.dev_ptr<const uint16_t>(),
                                          a.w.dev_ptr<const uint16_t>(), a.y.dev_ptr<uint16_t>()),
             "rmsnorm_gated");
    return Status::Ok();
}

namespace {

Status validate_hc_read_args(const HcReadArgs& a) {
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0 && a.hc_count <= 8 && a.rank > 0, "hc_read: bad shape");
    const uint32_t W = a.hc_count * a.d_model;
    QW4_REQUIRE(has(a.x_in, uint64_t(a.rows) * a.d_model * 2u), "hc_read: x_in view too small");
    QW4_REQUIRE(has(a.a, uint64_t(a.rows) * a.rank * 2u) && has(a.d, uint64_t(a.rows) * a.rank * 2u) &&
                    has(a.u, uint64_t(a.rows) * W * 2u),
                "hc_read: scratch views too small");
    if (a.has_inj) {
        QW4_REQUIRE(has(a.inj, uint64_t(a.rows) * a.hc_count * 2u) &&
                        has(a.inj_raw, uint64_t(a.rows) * a.hc_count * 2u),
                    "hc_read: inj views too small");
    }
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::hc_lowrank_act(CudaStream& s, const HcReadArgs& a) const {
    QW4_REQUIRE(ready_, "hc_lowrank_act: kernels not initialised");
    QW4_TRY(validate_hc_read_args(a));
    const Qw4HcActParams p{a.rows, a.rank, a.hc_count, a.rank, a.rank, a.hc_count, a.hc_count, a.has_inj ? 1u : 0u};
    QW4_CUDA(detail::launch_hc_lowrank_act(raw(s), p, a.d.dev_ptr<const uint16_t>(), a.a.dev_ptr<uint16_t>(),
                                           a.has_inj ? a.inj_raw.dev_ptr<const uint16_t>() : nullptr,
                                           a.has_inj ? a.inj.dev_ptr<uint16_t>() : nullptr),
             "hc_lowrank_act");
    return Status::Ok();
}

Status Qwen4Kernels::hc_mix(CudaStream& s, const HcReadArgs& a) const {
    QW4_REQUIRE(ready_, "hc_mix: kernels not initialised");
    QW4_TRY(validate_hc_read_args(a));
    const uint32_t W = a.hc_count * a.d_model;
    const Qw4HcMixParams mp{a.rows, a.d_model, a.hc_count, W, W, a.d_model, 0u, 0u};
    QW4_CUDA(detail::launch_hc_mix(raw(s), mp, a.normed.dev_ptr<const uint16_t>(), a.u.dev_ptr<const uint16_t>(),
                                   a.x_in.dev_ptr<uint16_t>()),
             "hc_mix");
    return Status::Ok();
}

Status Qwen4Kernels::hc_up_mix_nvfp4(CudaStream& s, const HcUpMixNvfp4Args& a) const {
    QW4_REQUIRE(ready_, "hc_up_mix_nvfp4: kernels not initialised");
    QW4_REQUIRE(hc_up_mix_nvfp4_shape_ok(a.rows, a.d_model, a.hc_count, a.rank),
                "hc_up_mix_nvfp4: bad shape (rank 64 | 128 | 256 | 512, hc_count 1..8, rows >= 1)");
    const uint32_t W = a.hc_count * a.d_model;
    QW4_REQUIRE(has(a.a, uint64_t(a.rows) * a.rank * 2u) && aligned(a.a, 4u),
                "hc_up_mix_nvfp4: a view too small or not 4-byte aligned");
    QW4_REQUIRE(has(a.w_up, uint64_t(W) * (a.rank / 2u)) && aligned(a.w_up, 16u),
                "hc_up_mix_nvfp4: w_up view too small or not 16-byte aligned");
    QW4_REQUIRE(has(a.s_block, uint64_t(W) * (a.rank / 16u)) && aligned(a.s_block, 2u),
                "hc_up_mix_nvfp4: s_block view too small or not 2-byte aligned");
    if (a.s_tensor.valid()) {
        QW4_REQUIRE(a.s_tensor.size >= 4u && aligned(a.s_tensor, 4u), "hc_up_mix_nvfp4: s_tensor must be F32 [1]");
    }
    QW4_REQUIRE(has(a.normed, uint64_t(a.rows) * W * 2u), "hc_up_mix_nvfp4: normed view too small");
    QW4_REQUIRE(has(a.x_in, uint64_t(a.rows) * a.d_model * 2u), "hc_up_mix_nvfp4: x_in view too small");
    QW4_REQUIRE(!overlaps(a.x_in, a.a) && !overlaps(a.x_in, a.normed), "hc_up_mix_nvfp4: x_in aliases a / normed");
    const Qw4HcUpMixParams p{a.rows, a.d_model, a.hc_count, a.rank, a.rank, W, a.d_model, a.tensor_scale};
    QW4_CUDA(detail::launch_hc_up_mix_nvfp4(raw(s), p, a.a.dev_ptr<const uint16_t>(), a.w_up.dev_ptr<const uint8_t>(),
                                            a.s_block.dev_ptr<const uint8_t>(),
                                            a.s_tensor.valid() ? a.s_tensor.dev_ptr<const float>() : nullptr,
                                            a.normed.dev_ptr<const uint16_t>(), a.x_in.dev_ptr<uint16_t>()),
             "hc_up_mix_nvfp4");
    return Status::Ok();
}

Status Qwen4Kernels::hc_read(CudaStream& s, const HcReadArgs& a) const {
    QW4_REQUIRE(ready_, "hc_read: kernels not initialised");
    QW4_TRY(validate_hc_read_args(a));
    const uint32_t W = a.hc_count * a.d_model;

    RmsNormArgs n{};
    n.x = a.x; n.w = a.w_norm; n.y = a.normed; n.rows = a.rows; n.n_seg = a.hc_count; n.seg_len = a.d_model;
    n.w_len = W; n.add_one = true; n.eps = a.eps;
    QW4_TRY(rmsnorm(s, n));

    Bf16GemvArgs g{};
    g.x = a.normed; g.w = a.w_down; g.y = a.d; g.rows = a.rows; g.n = a.rank; g.k = W;
    QW4_TRY(bf16_gemv(s, g));
    if (a.has_inj) {
        g.w = a.w_inj; g.y = a.inj_raw; g.n = a.hc_count;
        QW4_TRY(bf16_gemv(s, g));
    }

    QW4_TRY(hc_lowrank_act(s, a));

    Bf16GemvArgs gu{};
    gu.x = a.a; gu.w = a.w_up; gu.y = a.u; gu.rows = a.rows; gu.n = W; gu.k = a.rank;
    QW4_TRY(bf16_gemv(s, gu));

    return hc_mix(s, a);
}

Status Qwen4Kernels::hc_write(CudaStream& s, const HcWriteArgs& a) const {
    QW4_REQUIRE(ready_, "hc_write: kernels not initialised");
    const uint32_t xs = or_default(a.x_row_stride, a.hc_count * a.d_model);
    const uint32_t ys = or_default(a.y_stride, a.d_model);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0, "hc_write: bad shape");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.hc_count * a.d_model, 2)) && has(a.y, span(a.rows, ys, a.d_model, 2)) &&
                    has(a.inj, span(a.rows, is, a.hc_count, 2)),
                "hc_write: view too small");
    const Qw4HcWriteParams p{a.rows, a.d_model, a.hc_count, xs, ys, is, 0u, 0u};
    QW4_CUDA(detail::launch_hc_write(raw(s), p, a.x.dev_ptr<uint16_t>(), a.y.dev_ptr<const uint16_t>(),
                                     a.inj.dev_ptr<const uint16_t>()),
             "hc_write");
    return Status::Ok();
}

Status Qwen4Kernels::embed_hc_init(CudaStream& s, const EmbedArgs& a) const {
    QW4_REQUIRE(ready_, "embed_hc_init: kernels not initialised");
    const uint32_t xs = or_default(a.x_row_stride, a.hc_count * a.d_model);
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.vocab > 0, "embed_hc_init: bad shape");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * 4u) && has(a.embed, uint64_t(a.vocab) * a.d_model * 2u) &&
                    has(a.x, span(a.rows, xs, a.hc_count * a.d_model, 2)),
                "embed_hc_init: view too small");
    const Qw4EmbedParams p{a.rows, a.d_model, a.hc_count, a.vocab, xs, 0u, 0u, 0u};
    QW4_CUDA(detail::launch_embed_hc_init(raw(s), p, a.ids.dev_ptr<const int32_t>(), a.embed.dev_ptr<const uint16_t>(),
                                          a.x.dev_ptr<uint16_t>()),
             "embed_hc_init");
    return Status::Ok();
}

Status Qwen4Kernels::rope64(CudaStream& s, const RopeArgs& a) const {
    QW4_REQUIRE(ready_, "rope64: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.head_dim >= QW4_ROT_DIM, "rope64: bad shape");
    const uint32_t xhs = or_default(a.x_head_stride, a.head_dim);
    const uint32_t yhs = or_default(a.y_head_stride, a.head_dim);
    const uint32_t xrs = or_default(a.x_row_stride, a.heads * xhs);
    const uint32_t yrs = or_default(a.y_row_stride, a.heads * yhs);
    const uint32_t ps  = or_default(a.pos_stride, a.rows);
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, 0, 2) + span(a.heads, xhs, a.head_dim, 2)), "rope64: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, yrs, 0, 2) + span(a.heads, yhs, a.head_dim, 2)), "rope64: y view too small");
    QW4_REQUIRE(has(a.positions, uint64_t(2u * ps + a.rows) * 4u), "rope64: positions view too small");
    QW4_REQUIRE(has(a.inv_freq, QW4_ROT_PAIRS * 4u), "rope64: inv_freq view too small");
    const Qw4RopeParams p{a.rows, a.heads, a.head_dim, xrs, xhs, yrs, yhs, ps, a.sec_h, a.sec_w, 0u, 0u};
    QW4_CUDA(detail::launch_rope64(raw(s), p, a.x.dev_ptr<const uint16_t>(), a.positions.dev_ptr<const int32_t>(),
                                   a.inv_freq.dev_ptr<const float>(), a.y.dev_ptr<uint16_t>()),
             "rope64");
    return Status::Ok();
}

// =================================================================================================================
// Gated DeltaNet
// =================================================================================================================
Status Qwen4Kernels::gdn_conv(CudaStream& s, const GdnConvArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_conv: kernels not initialised");
    const uint32_t C  = a.channels;
    const uint32_t xs = or_default(a.x_stride, C), ys = or_default(a.y_stride, C);
    QW4_REQUIRE(a.rows > 0 && C > 0, "gdn_conv: empty shape");
    QW4_REQUIRE(has(a.mixed, span(a.rows, xs, C, 2)) && has(a.y, span(a.rows, ys, C, 2)), "gdn_conv: x/y too small");
    QW4_REQUIRE(has(a.state_in, uint64_t(3) * C * 2u) && has(a.state_out, uint64_t(3) * C * 2u) &&
                    has(a.w, uint64_t(C) * 8u),
                "gdn_conv: state / weight view too small");
    QW4_REQUIRE(!overlaps(a.state_in, a.state_out), "gdn_conv: state_out must not alias state_in");
    if (a.write_tape) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "gdn_conv: tape requires rows <= 8");
        QW4_REQUIRE(a.tape_row_bytes >= a.tape_mixed_off + C * 2u, "gdn_conv: tape row too small");
        QW4_REQUIRE((a.tape_row_bytes % 2u) == 0 && (a.tape_mixed_off % 2u) == 0, "gdn_conv: tape offsets must be even");
        QW4_REQUIRE(a.rows < 2 || has(a.tape, uint64_t(a.rows - 1) * a.tape_row_bytes), "gdn_conv: tape too small");
    }
    const Qw4GdnConvParams p{a.rows, C, xs, ys, a.write_tape ? 1u : 0u, a.tape_row_bytes, a.tape_mixed_off, 0u};
    QW4_CUDA(detail::launch_gdn_conv(raw(s), p, a.mixed.dev_ptr<const uint16_t>(), a.state_in.dev_ptr<const uint16_t>(),
                                     a.w.dev_ptr<const uint16_t>(), a.y.dev_ptr<uint16_t>(),
                                     a.state_out.dev_ptr<uint16_t>(),
                                     (a.write_tape && a.rows > 1) ? a.tape.dev_ptr<uint8_t>() : nullptr),
             "gdn_conv");
    return Status::Ok();
}

Status Qwen4Kernels::ring_commit(CudaStream& s, const RingCommitArgs& a) const {
    QW4_REQUIRE(ready_, "ring_commit: kernels not initialised");
    QW4_REQUIRE(a.lags > 0 && a.channels > 0 && a.accepted > 0, "ring_commit: bad shape");
    QW4_REQUIRE(has(a.old_state, uint64_t(a.lags) * a.channels * 2u) &&
                    has(a.new_state, uint64_t(a.lags) * a.channels * 2u),
                "ring_commit: state view too small");
    QW4_REQUIRE(!overlaps(a.old_state, a.new_state), "ring_commit: new_state must not alias old_state");
    QW4_REQUIRE(has(a.rows, uint64_t(a.accepted - 1) * a.src_row_bytes + a.src_off_bytes + uint64_t(a.channels) * 2u),
                "ring_commit: rows view too small");
    QW4_REQUIRE((a.src_row_bytes % 2u) == 0 && (a.src_off_bytes % 2u) == 0 && aligned(a.rows, 2),
                "ring_commit: source rows must be 2-byte aligned");
    const Qw4RingCommitParams p{a.lags, a.channels, a.accepted, a.src_row_bytes, a.src_off_bytes, 0u, 0u, 0u};
    QW4_CUDA(detail::launch_ring_commit(raw(s), p, a.old_state.dev_ptr<const uint16_t>(),
                                        a.rows.dev_ptr<const uint8_t>(), a.new_state.dev_ptr<uint16_t>()),
             "ring_commit");
    return Status::Ok();
}

Status Qwen4Kernels::gdn_gates(CudaStream& s, const GdnGatesArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_gates: kernels not initialised");
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(a.rows > 0 && a.hv > 0, "gdn_gates: empty shape");
    QW4_REQUIRE(has(a.a, span(a.rows, as, a.hv, 2)) && has(a.b, span(a.rows, bs, a.hv, 2)) &&
                    has(a.a_log, uint64_t(a.hv) * 2u) && has(a.dt_bias, uint64_t(a.hv) * 2u) &&
                    has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_gates: view too small");
    const Qw4GdnGatesParams p{a.rows, a.hv, as, bs};
    QW4_CUDA(detail::launch_gdn_gates(raw(s), p, a.a.dev_ptr<const uint16_t>(), a.b.dev_ptr<const uint16_t>(),
                                      a.a_log.dev_ptr<const uint16_t>(), a.dt_bias.dev_ptr<const uint16_t>(),
                                      a.beta.dev_ptr<float>(), a.g.dev_ptr<float>()),
             "gdn_gates");
    return Status::Ok();
}

namespace {

Status check_gdn_heads(uint32_t hv, uint32_t hk) {
    QW4_REQUIRE(hv > 0 && hk > 0 && hv >= hk && (hv % hk) == 0, "gdn: hv must be a positive multiple of hk");
    QW4_REQUIRE(hv <= 65535u, "gdn: hv exceeds the CUDA grid y limit");
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::gdn_recurrent(CudaStream& s, const GdnRecurrentArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_recurrent: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.rows > 0, "gdn_recurrent: rows must be > 0");
    const uint32_t width  = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs     = or_default(a.qkv_stride, width);
    const uint32_t trb    = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.qkv, span(a.rows, qs, width, 2)), "gdn_recurrent: qkv view too small");
    QW4_REQUIRE(has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_recurrent: gate views too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_recurrent: state views too small");
    QW4_REQUIRE(a.state_in.dev_addr == a.state_out.dev_addr || !overlaps(a.state_in, a.state_out),
                "gdn_recurrent: state_out must equal or not overlap state_in");
    if (a.write_out) {
        QW4_REQUIRE(has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u), "gdn_recurrent: out view too small");
    }
    if (a.write_tape) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "gdn_recurrent: tape requires rows <= 8");
        QW4_REQUIRE(trb >= gdn_tape_mixed_off(a.hk, a.hv), "gdn_recurrent: tape row too small");
        QW4_REQUIRE((trb % 4u) == 0 && aligned(a.tape, 4), "gdn_recurrent: tape rows must be 4-byte aligned");
        QW4_REQUIRE(a.rows < 2 || has(a.tape, uint64_t(a.rows - 1) * trb), "gdn_recurrent: tape view too small");
    }
    const bool         tape = a.write_tape && a.rows > 1;
    const Qw4GdnParams p{a.rows, a.hv, a.hk, qs, a.write_out ? 1u : 0u, tape ? 1u : 0u, trb, 0u};
    QW4_CUDA(detail::launch_gdn_recurrent(raw(s), p, a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(),
                                          a.g.dev_ptr<const float>(), a.state_in.dev_ptr<const float>(),
                                          a.state_out.dev_ptr<float>(),
                                          a.write_out ? a.out.dev_ptr<uint16_t>() : nullptr,
                                          tape ? a.tape.dev_ptr<uint8_t>() : nullptr),
             "gdn_recurrent");
    return Status::Ok();
}

Status Qwen4Kernels::gdn_replay(CudaStream& s, const GdnReplayArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_replay: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.accepted > 0, "gdn_replay: accepted must be > 0");
    const uint32_t trb    = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.tape, uint64_t(a.accepted) * trb), "gdn_replay: tape view too small");
    QW4_REQUIRE((trb % 4u) == 0 && aligned(a.tape, 4), "gdn_replay: tape rows must be 4-byte aligned");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_replay: state views too small");
    QW4_REQUIRE(a.state_in.dev_addr == a.state_out.dev_addr || !overlaps(a.state_in, a.state_out),
                "gdn_replay: state_out must equal or not overlap state_in");
    const Qw4GdnParams p{a.accepted, a.hv, a.hk, 0u, 0u, 0u, trb, 0u};
    QW4_CUDA(detail::launch_gdn_replay(raw(s), p, a.tape.dev_ptr<const uint8_t>(), a.state_in.dev_ptr<const float>(),
                                       a.state_out.dev_ptr<float>()),
             "gdn_replay");
    return Status::Ok();
}

Status Qwen4Kernels::gdn_chunk(CudaStream& s, const GdnChunkArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_chunk: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.tokens > 0, "gdn_chunk: tokens must be > 0");
    const uint32_t width  = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs     = or_default(a.qkv_stride, width);
    const uint32_t nch    = ceil_div(a.tokens, QW4_GDN_CHUNK);
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.qkv, span(a.tokens, qs, width, 2)), "gdn_chunk: qkv view too small");
    QW4_REQUIRE(has(a.beta, uint64_t(a.tokens) * a.hv * 4u) && has(a.g, uint64_t(a.tokens) * a.hv * 4u),
                "gdn_chunk: gate views too small");
    QW4_REQUIRE(has(a.work, gdn_chunk_work_bytes(a.tokens, a.hv)), "gdn_chunk: work view too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_chunk: state views too small");
    QW4_REQUIRE(a.state_in.dev_addr == a.state_out.dev_addr || !overlaps(a.state_in, a.state_out),
                "gdn_chunk: state_out must equal or not overlap state_in");
    QW4_REQUIRE(has(a.out, uint64_t(a.tokens) * a.hv * QW4_GDN_DV * 2u), "gdn_chunk: out view too small");
    const Qw4GdnChunkParams p{a.tokens, nch, a.hv, a.hk, qs, 0u, 0u, 0u};
    QW4_CUDA(detail::launch_gdn_chunk(raw(s), p, a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(),
                                      a.g.dev_ptr<const float>(), a.work.dev_ptr<float>(),
                                      a.state_in.dev_ptr<const float>(), a.state_out.dev_ptr<float>(),
                                      a.out.dev_ptr<uint16_t>()),
             "gdn_chunk");
    return Status::Ok();
}

// =================================================================================================================
// QSA + attention
// =================================================================================================================
Status Qwen4Kernels::qsa_compress(CudaStream& s, const QsaCompressArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_compress: kernels not initialised");
    QW4_REQUIRE(a.rows > 0, "qsa_compress: rows must be > 0");
    const uint32_t ks   = or_default(a.k_stride, QW4_QSA_DIM);
    const uint32_t g_lo = a.pos0 / QW4_QSA_RATIO;
    const uint32_t g_hi = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    if (g_hi <= g_lo) {
        return Status::Ok(); // no group completes in this step
    }
    QW4_REQUIRE(has(a.k_rows, span(a.rows, ks, QW4_QSA_DIM, 2)), "qsa_compress: k_rows view too small");
    QW4_REQUIRE(has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u) && has(a.w_norm, QW4_QSA_DIM * 2u) &&
                    has(a.inv_freq, QW4_ROT_PAIRS * 4u),
                "qsa_compress: tail / weight view too small");
    QW4_REQUIRE(has(a.pool, uint64_t(g_hi) * QW4_QSA_DIM * 2u), "qsa_compress: pool view too small");
    const Qw4QsaCompressParams p{a.pos0, a.rows, g_lo, ks, a.eps, 0u, 0u, 0u};
    QW4_CUDA(detail::launch_qsa_compress(raw(s), p, g_hi - g_lo, a.k_rows.dev_ptr<const uint16_t>(),
                                         a.tail.dev_ptr<const uint16_t>(), a.w_norm.dev_ptr<const uint16_t>(),
                                         a.inv_freq.dev_ptr<const float>(), a.pool.dev_ptr<uint16_t>()),
             "qsa_compress");
    return Status::Ok();
}

Status Qwen4Kernels::qsa_tail_commit(CudaStream& s, const QsaTailCommitArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_tail_commit: kernels not initialised");
    QW4_REQUIRE(a.accepted > 0, "qsa_tail_commit: accepted must be > 0");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    QW4_REQUIRE(has(a.k_rows, span(a.accepted, ks, QW4_QSA_DIM, 2)) &&
                    has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u),
                "qsa_tail_commit: view too small");
    const Qw4QsaTailParams p{a.pos0, a.accepted, ks, 0u};
    QW4_CUDA(detail::launch_qsa_tail_commit(raw(s), p, a.k_rows.dev_ptr<const uint16_t>(), a.tail.dev_ptr<uint16_t>()),
             "qsa_tail_commit");
    return Status::Ok();
}

Status Qwen4Kernels::qsa_score(CudaStream& s, const QsaScoreArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_score: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.n_heads > 0, "qsa_score: bad shape");
    const uint32_t ng = (a.pos0 + a.rows) / QW4_QSA_RATIO; // cg of the last row
    if (ng == 0) {
        return Status::Ok();
    }
    const uint32_t qrs = or_default(a.q_row_stride, a.n_heads * a.q_head_stride);
    const uint32_t ss  = or_default(a.score_stride, ng);
    QW4_REQUIRE(ss >= ng, "qsa_score: score_stride smaller than cg");
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.n_heads, a.q_head_stride, QW4_QSA_DIM, 2)),
                "qsa_score: q view too small");
    QW4_REQUIRE(has(a.pool, uint64_t(ng) * QW4_QSA_DIM * 2u), "qsa_score: pool view too small");
    QW4_REQUIRE(has(a.scores, span(a.rows, ss, ng, 4)), "qsa_score: scores view too small");
    const Qw4QsaScoreParams p{a.rows, a.pos0, a.n_heads, qrs, a.q_head_stride, ss, ng, 0u};
    QW4_CUDA(detail::launch_qsa_score(raw(s), p, a.q.dev_ptr<const uint16_t>(), a.pool.dev_ptr<const uint16_t>(),
                                      a.scores.dev_ptr<float>()),
             "qsa_score");
    return Status::Ok();
}

Status Qwen4Kernels::qsa_topk(CudaStream& s, const QsaTopkArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_topk: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.budget_groups > 0, "qsa_topk: bad shape");
    const uint32_t ng  = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    const uint32_t ss  = or_default(a.score_stride, std::max(ng, 1u));
    const uint32_t sls = or_default(a.sel_stride, a.budget_groups);
    QW4_REQUIRE(sls >= std::min(a.budget_groups, std::max(ng, 1u)), "qsa_topk: sel_stride too small");
    QW4_REQUIRE(ng == 0 || has(a.scores, span(a.rows, ss, ng, 4)), "qsa_topk: scores view too small");
    QW4_REQUIRE(has(a.sel, uint64_t(a.rows) * sls * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                "qsa_topk: sel views too small");
    const Qw4QsaTopkParams p{a.rows, a.pos0, a.budget_groups, ss, sls, 0u, 0u, 0u};
    QW4_CUDA(detail::launch_qsa_topk(raw(s), p, ng == 0 ? nullptr : a.scores.dev_ptr<const float>(),
                                     a.sel.dev_ptr<int32_t>(), a.sel_count.dev_ptr<uint32_t>()),
             "qsa_topk");
    return Status::Ok();
}

Status Qwen4Kernels::kv_append(CudaStream& s, const KvAppendArgs& a) const {
    QW4_REQUIRE(ready_, "kv_append: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.hk > 0 && a.head_dim > 0 && a.page_tokens > 0, "kv_append: bad shape");
    const uint32_t w  = a.hk * a.head_dim;
    const uint32_t ks = or_default(a.k_row_stride, w), vs = or_default(a.v_row_stride, w);
    const uint32_t last_page = (a.pos0 + a.rows - 1) / a.page_tokens;
    QW4_REQUIRE(has(a.k, span(a.rows, ks, w, 2)) && has(a.v, span(a.rows, vs, w, 2)), "kv_append: k/v too small");
    QW4_REQUIRE(has(a.page_table, uint64_t(last_page + 1) * 4u), "kv_append: page_table too small");
    QW4_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "kv_append: pools required");
    const Qw4KvAppendParams p{a.rows, a.pos0, a.hk, a.head_dim, a.page_tokens, ks, vs, 0u};
    QW4_CUDA(detail::launch_kv_append(raw(s), p, a.k.dev_ptr<const uint16_t>(), a.v.dev_ptr<const uint16_t>(),
                                      a.page_table.dev_ptr<const int32_t>(), a.k_pool.dev_ptr<uint16_t>(),
                                      a.v_pool.dev_ptr<uint16_t>()),
             "kv_append");
    return Status::Ok();
}

Status Qwen4Kernels::attn_common(CudaStream& s, const AttnArgs& a, Kernel k) const {
    QW4_REQUIRE(ready_, "attn: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.hk > 0 && (a.heads % a.hk) == 0, "attn: bad head geometry");
    QW4_REQUIRE(a.head_dim >= 32 && a.head_dim <= QW4_ATTN_MAX_HEAD_DIM && (a.head_dim % 32u) == 0,
                "attn: head_dim must be multiple 32 in [32, 256]");
    QW4_REQUIRE(a.page_tokens > 0, "attn: page_tokens must be > 0");
    QW4_REQUIRE(a.rows <= 65535u, "attn: rows exceed the CUDA grid y limit");
    if (k == Kernel::AttnDecode) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "attn_decode: rows must be 1..8 (use attn_ref prefill)");
    }
    const uint32_t qhs = or_default(a.q_head_stride, a.head_dim);
    const uint32_t ghs = or_default(a.g_head_stride, a.head_dim);
    const uint32_t ohs = or_default(a.o_head_stride, a.head_dim);
    const uint32_t qrs = or_default(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = or_default(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_default(a.o_row_stride, a.heads * ohs);
    const uint32_t last_page = (a.pos0 + a.rows - 1) / a.page_tokens;
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.heads, qhs, a.head_dim, 2)), "attn: q view too small");
    QW4_REQUIRE(has(a.gate, span(a.rows, grs, 0, 2) + span(a.heads, ghs, a.head_dim, 2)), "attn: gate too small");
    QW4_REQUIRE(has(a.out, span(a.rows, ors, 0, 2) + span(a.heads, ohs, a.head_dim, 2)), "attn: out too small");
    QW4_REQUIRE(has(a.page_table, uint64_t(last_page + 1) * 4u), "attn: page_table too small");
    QW4_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "attn: pools required");
    if (a.sparse) {
        QW4_REQUIRE(has(a.sel, uint64_t(a.rows) * a.sel_stride * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                    "attn: sparse selection views too small");
    }
    Qw4AttnParams p{};
    p.rows          = a.rows;
    p.pos0          = a.pos0;
    p.heads         = a.heads;
    p.hk            = a.hk;
    p.head_dim      = a.head_dim;
    p.page_tokens   = a.page_tokens;
    p.q_row_stride  = qrs;
    p.q_head_stride = qhs;
    p.g_row_stride  = grs;
    p.g_head_stride = ghs;
    p.o_row_stride  = ors;
    p.o_head_stride = ohs;
    p.sparse        = a.sparse ? 1u : 0u;
    p.sel_stride    = a.sel_stride;
    p.scale         = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    QW4_CUDA(detail::launch_attn(raw(s), p, k == Kernel::AttnRef, a.q.dev_ptr<const uint16_t>(),
                                 a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
                                 a.v_pool.dev_ptr<const uint16_t>(), a.page_table.dev_ptr<const int32_t>(),
                                 a.sparse ? a.sel.dev_ptr<const int32_t>() : nullptr,
                                 a.sparse ? a.sel_count.dev_ptr<const uint32_t>() : nullptr, a.out.dev_ptr<uint16_t>()),
             k == Kernel::AttnRef ? "attn_ref" : "attn_decode");
    return Status::Ok();
}

Status Qwen4Kernels::attn_decode(CudaStream& s, const AttnArgs& a) const {
    return attn_common(s, a, Kernel::AttnDecode);
}

Status Qwen4Kernels::attn_ref(CudaStream& s, const AttnArgs& a) const {
    return attn_common(s, a, Kernel::AttnRef);
}

// =================================================================================================================
// PLE
// =================================================================================================================
Status Qwen4Kernels::ple_ngram_ids(CudaStream& s, const PleIdsArgs& a) const {
    QW4_REQUIRE(ready_, "ple_ngram_ids: kernels not initialised");
    QW4_REQUIRE(a.rows > 0, "ple_ngram_ids: rows must be > 0");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * 4u) && has(a.consts, sizeof(Qw4PleHashConsts)) &&
                    has(a.row_ids, uint64_t(a.rows) * QW4_PLE_HEADS * 4u),
                "ple_ngram_ids: view too small");
    QW4_REQUIRE(aligned(a.consts, 8), "ple_ngram_ids: consts must be 8-byte aligned");
    const Qw4PleIdsParams p{a.rows, a.eos, a.ctx0, a.ctx1};
    QW4_CUDA(detail::launch_ple_ngram_ids(raw(s), p, a.ids.dev_ptr<const int32_t>(),
                                          a.consts.dev_ptr<const Qw4PleHashConsts>(), a.row_ids.dev_ptr<uint32_t>()),
             "ple_ngram_ids");
    return Status::Ok();
}

Status Qwen4Kernels::ple_gather(CudaStream& s, const PleGatherArgs& a) const {
    QW4_REQUIRE(ready_, "ple_gather: kernels not initialised");
    const uint32_t w  = a.n_heads * a.head_dim;
    const uint32_t os = or_default(a.out_stride, w);
    QW4_REQUIRE(a.rows > 0 && w > 0, "ple_gather: bad shape");
    QW4_REQUIRE(a.table.valid() && has(a.row_ids, uint64_t(a.rows) * a.n_heads * 4u) &&
                    has(a.e, span(a.rows, os, w, 2)),
                "ple_gather: view too small");
    const Qw4PleGatherParams p{a.rows, a.n_heads, a.head_dim, os, a.scale, 0u, 0u, 0u};
    QW4_CUDA(detail::launch_ple_gather(raw(s), p, a.table.dev_ptr<const uint8_t>(), a.row_ids.dev_ptr<const uint32_t>(),
                                       a.e.dev_ptr<uint16_t>()),
             "ple_gather");
    return Status::Ok();
}

Status Qwen4Kernels::ple_gate(CudaStream& s, const PleGateArgs& a) const {
    QW4_REQUIRE(ready_, "ple_gate: kernels not initialised");
    const uint32_t W  = a.hc_count * a.d_model;
    const uint32_t ks = or_default(a.k_stride, W), qs = or_default(a.q_stride, W);
    const uint32_t vs = or_default(a.v_stride, a.d_model), gs = or_default(a.g_stride, W);
    QW4_REQUIRE(a.rows > 0 && W > 0, "ple_gate: bad shape");
    QW4_REQUIRE(has(a.k, span(a.rows, ks, W, 2)) && has(a.q, span(a.rows, qs, W, 2)) &&
                    has(a.v, span(a.rows, vs, a.d_model, 2)) && has(a.g, span(a.rows, gs, W, 2)),
                "ple_gate: view too small");
    const Qw4PleGateParams p{a.rows, a.hc_count, a.d_model, ks, qs, vs, gs, std::sqrt(static_cast<float>(a.d_model))};
    QW4_CUDA(detail::launch_ple_gate(raw(s), p, a.k.dev_ptr<const uint16_t>(), a.q.dev_ptr<const uint16_t>(),
                                     a.v.dev_ptr<const uint16_t>(), a.g.dev_ptr<uint16_t>()),
             "ple_gate");
    return Status::Ok();
}

Status Qwen4Kernels::ple_conv(CudaStream& s, const PleConvArgs& a) const {
    QW4_REQUIRE(ready_, "ple_conv: kernels not initialised");
    const uint32_t C   = a.channels;
    const uint32_t gns = or_default(a.gn_stride, C), gs = or_default(a.g_stride, C);
    const uint32_t xs  = or_default(a.x_stride, C), ps = or_default(a.ple_stride, C);
    QW4_REQUIRE(a.rows > 0 && C > 0, "ple_conv: bad shape");
    QW4_REQUIRE(has(a.gn, span(a.rows, gns, C, 2)) && has(a.g, span(a.rows, gs, C, 2)) &&
                    has(a.x, span(a.rows, xs, C, 2)) && has(a.w, uint64_t(C) * 8u),
                "ple_conv: view too small");
    QW4_REQUIRE(has(a.ring_in, uint64_t(QW4_PLE_CONV_LAGS) * C * 2u) &&
                    has(a.ring_out, uint64_t(QW4_PLE_CONV_LAGS) * C * 2u),
                "ple_conv: ring view too small");
    QW4_REQUIRE(!overlaps(a.ring_in, a.ring_out), "ple_conv: ring_out must not alias ring_in");
    if (a.write_ple) {
        QW4_REQUIRE(has(a.ple_out, span(a.rows, ps, C, 2)), "ple_conv: ple_out view too small");
    }
    const Qw4PleConvParams p{a.rows, C, gns, gs, xs, a.write_ple ? 1u : 0u, ps, 0u};
    QW4_CUDA(detail::launch_ple_conv(raw(s), p, a.gn.dev_ptr<const uint16_t>(), a.ring_in.dev_ptr<const uint16_t>(),
                                     a.w.dev_ptr<const uint16_t>(), a.g.dev_ptr<const uint16_t>(),
                                     a.x.dev_ptr<uint16_t>(), a.write_ple ? a.ple_out.dev_ptr<uint16_t>() : nullptr,
                                     a.ring_out.dev_ptr<uint16_t>()),
             "ple_conv");
    return Status::Ok();
}

Status Qwen4Kernels::ple_layer(CudaStream& s, const PleLayerArgs& a) const {
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "ple_layer: rows must be 1..8");
    const uint32_t D = a.d_model, W = a.hc_count * a.d_model;

    Bf16GemvArgs g{};
    g.x = a.e; g.w = a.w_key; g.y = a.kp; g.rows = a.rows; g.n = W; g.k = D;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_value; g.y = a.v; g.n = D;
    QW4_TRY(bf16_gemv(s, g));
    RmsNormArgs nq{};
    nq.x = a.x; nq.w = a.w_norm_query; nq.y = a.qn; nq.rows = a.rows; nq.n_seg = a.hc_count; nq.seg_len = D;
    nq.w_len = W; nq.eps = a.eps;
    QW4_TRY(rmsnorm(s, nq));

    RmsNormArgs nk = nq;
    nk.x = a.kp; nk.w = a.w_norm_key; nk.y = a.kn;
    QW4_TRY(rmsnorm(s, nk));

    const PleGateArgs ga{a.kn, a.qn, a.v, a.g, a.rows, a.hc_count, D, 0, 0, 0, 0};
    QW4_TRY(ple_gate(s, ga));

    RmsNormArgs nc = nq;
    nc.x = a.g; nc.w = a.w_norm_conv; nc.y = a.gn;
    QW4_TRY(rmsnorm(s, nc));

    PleConvArgs ca{};
    ca.gn = a.gn; ca.ring_in = a.ring_in; ca.w = a.w_conv; ca.g = a.g; ca.x = a.x; ca.ple_out = a.ple_out;
    ca.ring_out = a.ring_out; ca.rows = a.rows; ca.channels = W; ca.write_ple = a.ple_out.valid();
    return ple_conv(s, ca);
}

// =================================================================================================================
// Sampling
// =================================================================================================================
Status Qwen4Kernels::argmax(CudaStream& s, const ArgmaxArgs& a) const {
    QW4_REQUIRE(ready_, "argmax: kernels not initialised");
    const uint32_t st = or_default(a.stride, a.vocab);
    QW4_REQUIRE(a.rows > 0 && a.vocab > 0, "argmax: bad shape");
    QW4_REQUIRE(has(a.logits, span(a.rows, st, a.vocab, 4)) && has(a.ids, uint64_t(a.rows) * 4u) &&
                    has(a.vals, uint64_t(a.rows) * 4u),
                "argmax: view too small");
    const Qw4ArgmaxParams p{a.rows, a.vocab, st, 0u};
    detail::qw4_argmax<<<dim3(a.rows), dim3(1024), 0, raw(s)>>>(a.logits.dev_ptr<const float>(),
                                                               a.ids.dev_ptr<int32_t>(), a.vals.dev_ptr<float>(), p);
    QW4_CUDA(cudaGetLastError(), "argmax");
    return Status::Ok();
}

Status Qwen4Kernels::sample(CudaStream& s, const SampleArgs& a) const {
    QW4_REQUIRE(ready_, "sample: kernels not initialised");
    const uint32_t st = or_default(a.stride, a.vocab);
    QW4_REQUIRE(a.rows > 0 && a.vocab > 0 && a.temperature > 0.0f, "sample: bad shape / temperature");
    QW4_REQUIRE(has(a.logits, span(a.rows, st, a.vocab, 4)) && has(a.ids, uint64_t(a.rows) * 4u),
                "sample: view too small");
    const Qw4SampleParams p{a.rows, a.vocab, st, uint32_t(a.seed), uint32_t(a.seed >> 32), a.pos0,
                            1.0f / a.temperature, a.softcap};
    detail::qw4_sample<<<dim3(a.rows), dim3(1024), 0, raw(s)>>>(a.logits.dev_ptr<const float>(),
                                                               a.ids.dev_ptr<int32_t>(), p);
    QW4_CUDA(cudaGetLastError(), "sample");
    return Status::Ok();
}

Status Qwen4Kernels::spec_verify_mode_b(CudaStream& s, const ModeBArgs& a) const {
    QW4_REQUIRE(ready_, "spec_verify_mode_b: kernels not initialised");
    const uint32_t ls = or_default(a.logit_stride, a.vocab), qs = or_default(a.q_stride, a.vocab);
    QW4_REQUIRE(a.rows >= 1 && a.rows <= QW4_MAX_ROWS && a.vocab > 0 && a.n_seq > 0 && a.temperature > 0.0f,
                "spec_verify_mode_b: bad shape / temperature");
    const uint32_t K = a.rows - 1;
    QW4_REQUIRE(has(a.logits, uint64_t(a.n_seq) * a.rows * ls * 4u), "spec_verify_mode_b: logits too small");
    if (K > 0) {
        QW4_REQUIRE(has(a.q_probs, uint64_t(a.n_seq) * K * qs * 4u) && has(a.drafts, uint64_t(a.n_seq) * K * 4u),
                    "spec_verify_mode_b: draft views too small");
    }
    QW4_REQUIRE(has(a.tokens, uint64_t(a.n_seq) * a.rows * 4u) && has(a.count, uint64_t(a.n_seq) * 4u),
                "spec_verify_mode_b: output views too small");
    const Qw4ModeBParams p{a.rows, a.vocab, ls, qs, uint32_t(a.seed), uint32_t(a.seed >> 32), a.pos0,
                           1.0f / a.temperature, a.softcap, a.n_seq, 0u, 0u};
    detail::qw4_spec_verify_mode_b<<<dim3(a.n_seq), dim3(1024), 0, raw(s)>>>(
        a.logits.dev_ptr<const float>(), K > 0 ? a.q_probs.dev_ptr<const float>() : nullptr,
        K > 0 ? a.drafts.dev_ptr<const int32_t>() : nullptr, a.tokens.dev_ptr<int32_t>(), a.count.dev_ptr<uint32_t>(),
        p);
    QW4_CUDA(cudaGetLastError(), "spec_verify_mode_b");
    return Status::Ok();
}

Status Qwen4Kernels::philox_fill(CudaStream& s, const PhiloxArgs& a) const {
    QW4_REQUIRE(ready_, "philox_fill: kernels not initialised");
    QW4_REQUIRE(a.count > 0 && has(a.out, uint64_t(a.count) * 16u), "philox_fill: view too small");
    QW4_REQUIRE(aligned(a.out, 16), "philox_fill: out must be 16-byte aligned");
    const Qw4PhiloxParams p{a.count, uint32_t(a.key), uint32_t(a.key >> 32), a.ctr_x0, a.ctr_y, a.ctr_z, a.ctr_w, 0u};
    detail::qw4_philox_fill<<<dim3(ceil_div(a.count, 256u)), dim3(256), 0, raw(s)>>>(a.out.dev_ptr<uint4>(), p);
    QW4_CUDA(cudaGetLastError(), "philox_fill");
    return Status::Ok();
}

} // namespace stator::qwen4
