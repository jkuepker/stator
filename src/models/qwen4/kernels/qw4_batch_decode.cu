// src/models/qwen4/kernels/qw4_batch_decode.cu — Qwen4 Phase 3 (v0.3.0) batched R = 1 decode kernels (up to 16
// concurrent sequences per CUDA Graph step), IEEE-strict (sm_121a). File name matches no fast-math pattern.
//
// Every stateful kernel here is the single-row (rows = 1) body of its eager twin (qw4_ple_exact.cu,
// qw4_gdn_exact.cu, qw4_norm_hc_exact.cu, qw4_qsa_attn_exact.cu) with the per-sequence values (position, QSA regime,
// page table, recurrent / conv / ring / tail / landmark-key pointers) loaded from the device-resident Qw4BatchCtrl
// by sequence index b. Same instruction sequences and reduction trees => 0-bit difference against B single-sequence
// eager launches.
//
// Bucket padding rule: the host launches grids sized for the capture-time `batch_bucket`; the live count
// `ctrl->active_count` (<= batch_bucket) varies across replays of ONE captured graph. Every kernel maps the
// sequence index to a grid dimension and returns block-uniformly (before any barrier) when b >= active_count, so
// inactive slots / rows are never read or written. Kernels that depend on the per-sequence QSA regime
// (score / topk) also return when sparse[b] == 0; attention picks dense or sparse visible sets per sequence.
//
// CUDA_SEPARABLE_COMPILATION is OFF: no cross-TU device calls; device helpers copied from the eager TUs carry the
// `qw4b_` prefix. Host launchers are shared through qwen4_batch_decode.hpp.
//
// Parity reference: the batched kernels must match the c = 1 decode path the engine actually runs. For attention that
// is the GRAPH decode kernel family qw4_attn_decode_ctrl{,_vec256,_v2} (qw4_decode_graph.cu): 16 position streams for
// head_dim 256 (see qw4_batch_attn_decode_vec256 for the v0.20 parity fix), 8 warps otherwise.
//
// v0.20 (rollback STATOR_NO_V20_BATCH_DECODE_V2=1, cached by qw4_batch_decode_v2_enabled(), refreshed once per
// Qwen4BatchDecodeRunner::run_step / init -- never a getenv per launch): qw4_batch_attn_decode_v2 (GQA-pair cp.async
// ring) and qw4_batch_qsa_score_v2 (SMEM-tiled uint4). Both are 0-bit identical to their v0.3 / vec256 twins, so a
// graph captured under either setting replays exactly the bits of the other (no GraphKey bit needed).

#include "qw4_common.cuh"

#include "models/qwen4/qwen4_batch_decode.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::qwen4::detail {

inline constexpr float kQw4bL2Eps       = 1e-6f;
inline constexpr float kQw4bQScale      = 0.08838834764831845f; // 128^-0.5
inline constexpr float kQw4bLog2e       = 1.4426950408889634f;
inline constexpr float kQw4bSqrtQsaDim  = 11.313708498984761f; // sqrt(128)

// ---------------------------------------------------------------------------------------------------------------
// Device helpers (token-for-token copies of the eager helpers; same operation order)
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kWarps>
__device__ __forceinline__ void qw4b_gdn_update2(float* S0, float* S1, const float* khat, uint32_t kb,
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
__device__ __forceinline__ float qw4b_gdn_sum128(float sq, float* red, uint32_t sgi, uint32_t lane) {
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

template <uint32_t kWarps>
__device__ __forceinline__ void qw4b_gdn_load_k(float kraw, float* khat, float* red, uint32_t tid, uint32_t sgi,
                                                uint32_t lane) {
    const float sq = (kWarps == 4u || tid < QW4_GDN_DK) ? __fmul_rn(kraw, kraw) : 0.0f;
    const float ss = qw4b_gdn_sum128<kWarps>(sq, red, sgi, lane);
    if (kWarps == 4u || tid < QW4_GDN_DK) {
        khat[tid] = __fmul_rn(kraw, rsqrtf(__fadd_rn(ss, kQw4bL2Eps)));
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4b_gdn_load_q(float qraw, float* qhat, float* red, uint32_t tid, uint32_t sgi,
                                                uint32_t lane) {
    const float sq = (kWarps == 4u || tid < QW4_GDN_DK) ? __fmul_rn(qraw, qraw) : 0.0f;
    const float ss = qw4b_gdn_sum128<kWarps>(sq, red, sgi, lane);
    if (kWarps == 4u || tid < QW4_GDN_DK) {
        qhat[tid] = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ss, kQw4bL2Eps))), kQw4bQScale);
    }
}

__device__ __forceinline__ uint64_t qw4b_kv_addr(const int32_t* page_table, uint32_t pos, uint32_t page_tokens,
                                                 uint32_t hk, uint32_t kvh, uint32_t head_dim) {
    const uint64_t page = uint64_t(uint32_t(page_table[pos / page_tokens]));
    const uint64_t slot = uint64_t(pos % page_tokens);
    return ((page * uint64_t(page_tokens) + slot) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
}

// Exclusive block scan over 1024 threads (32 warps). `tot` gets the block total. 3 barriers (block-uniform call).
__device__ __forceinline__ uint32_t qw4b_block_excl_scan(uint32_t v, uint32_t* sgt, uint32_t tid, uint32_t sg,
                                                         uint32_t lane, uint32_t& tot) {
    const uint32_t ex = qw4_warp_excl_scan(v, lane);
    if (lane == 31u) {
        sgt[sg] = ex + v;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t s = 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t t = sgt[i];
            sgt[i] = s;
            s += t;
        }
        sgt[32] = s;
    }
    __syncthreads();
    const uint32_t res = sgt[sg] + ex;
    tot = sgt[32];
    __syncthreads();
    return res;
}

struct Qw4bVisible {
    uint32_t       nvis;
    uint32_t       nsel4;
    uint32_t       tail0;
    const int32_t* selrow;
};

__device__ __forceinline__ Qw4bVisible qw4b_visible(uint32_t sparse, uint32_t sel_stride, const int32_t* sel,
                                                    const uint32_t* sel_count, uint32_t b, uint32_t t) {
    Qw4bVisible v;
    if (sparse != 0u) {
        const uint32_t cg   = (t + 1u) / QW4_QSA_RATIO;
        const uint32_t nsel = sel_count[b];
        v.selrow = sel + uint64_t(b) * sel_stride;
        v.nsel4  = nsel * QW4_QSA_RATIO;
        v.tail0  = cg * QW4_QSA_RATIO;
        v.nvis   = v.nsel4 + (t + 1u - v.tail0);
    } else {
        v.selrow = nullptr;
        v.nsel4  = 0u;
        v.tail0  = 0u;
        v.nvis   = t + 1u;
    }
    return v;
}

__device__ __forceinline__ uint32_t qw4b_visible_pos(const Qw4bVisible& v, uint32_t i) {
    if (i < v.nsel4) {
        return uint32_t(v.selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO);
    }
    return v.tail0 + (i - v.nsel4);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_ple_conv. Grid (ceil(C / 256), batch_bucket) x 256. rows = 1 per sequence; the ring is per sequence.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_ple_conv(const uint16_t* gn, const uint16_t* w, const uint16_t* gv, uint16_t* hx, uint16_t* ple_out, const Qw4BatchCtrl* ctrl, Qw4PleConvParams p) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b  = blockIdx.y;
    const uint32_t C  = p.channels;
    if (ch >= C || b >= ctrl->active_count) {
        return;
    }
    const uint16_t* ring_in  = ctrl->ple_ring_in[b];
    uint16_t*       ring_out = ctrl->ple_ring_out[b];
    const uint16_t* gn_b     = gn + uint64_t(b) * p.gn_stride;
    float           acc      = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const int32_t src = 0 - int32_t(QW4_PLE_DILATION * (3u - j));
        const float   xv  = (src >= 0) ? qw4_bf2f(gn_b[ch])
                                       : qw4_bf2f(ring_in[uint64_t(int32_t(QW4_PLE_CONV_LAGS) + src) * C + ch]);
        acc = fmaf(qw4_bf2f(w[uint64_t(ch) * 4u + j]), xv, acc);
    }
    const float    cv  = qw4_rA(qw4_silu(acc));
    const float    ple = qw4_rA(__fadd_rn(qw4_bf2f(gv[uint64_t(b) * p.g_stride + ch]), cv));
    const uint64_t xi  = uint64_t(b) * p.x_stride + ch;
    hx[xi] = qw4_f2bf(__fadd_rn(qw4_bf2f(hx[xi]), ple));
    if (p.write_ple != 0u) {
        ple_out[uint64_t(b) * p.ple_stride + ch] = qw4_f2bf(ple);
    }
    for (uint32_t i = 0u; i < QW4_PLE_CONV_LAGS; ++i) {
        const uint32_t idx = 1u + i;
        ring_out[uint64_t(i) * C + ch] = (idx < QW4_PLE_CONV_LAGS) ? ring_in[uint64_t(idx) * C + ch] : gn_b[ch];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_gdn_conv. Grid (ceil(C / 256), batch_bucket) x 256. conv_out must not alias conv_in.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_gdn_conv(const uint16_t* mixed, const uint16_t* w, uint16_t* y, const Qw4BatchCtrl* ctrl, Qw4GdnConvParams p, uint32_t layer) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b  = blockIdx.y;
    const uint32_t C  = p.channels;
    if (ch >= C || b >= ctrl->active_count) {
        return;
    }
    const uint16_t* state_in  = ctrl->gdn_conv_in[b] + uint64_t(layer) * 3u * C;
    uint16_t*       state_out = ctrl->gdn_conv_out[b] + uint64_t(layer) * 3u * C;
    const uint16_t* mixed_b   = mixed + uint64_t(b) * p.x_stride;
    float           acc       = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const int32_t src = int32_t(j) - 3;
        const float   v   = (src >= 0) ? qw4_bf2f(mixed_b[ch]) : qw4_bf2f(state_in[uint64_t(3 + src) * C + ch]);
        acc = fmaf(qw4_bf2f(w[uint64_t(ch) * 4u + j]), v, acc);
    }
    y[uint64_t(b) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));
    state_out[0u * C + ch] = state_in[1u * C + ch];
    state_out[1u * C + ch] = state_in[2u * C + ch];
    state_out[2u * C + ch] = mixed_b[ch];
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_gdn_recurrent. Grid (2, Hv, batch_bucket) x (kWarps * 32). Each thread owns 2 adjacent V columns
// (v0, v0 + 1) across 128/kWarps K rows (64 V-cols per warp = 256-byte coalesced float2 streaming __ldcs / __stcs).
// The committed state is updated in place (every thread reads its own entries into registers first and writes last).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kWarps>
__launch_bounds__(kWarps * 32u, kWarps == 8u ? 4 : 1)
__global__ void qw4_batch_gdn_recurrent(const uint16_t* qkv, const float* beta, const float* g, uint16_t* out, const Qw4BatchCtrl* ctrl, Qw4GdnParams p, uint32_t beta_stride, uint32_t g_stride, uint32_t out_stride, uint32_t layer) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_batch_gdn_recurrent assumes DK == DV == 128");
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_q[QW4_GDN_DK];
    __shared__ float tg_red[4];
    __shared__ float tg_part[kWarps][64];

    const uint32_t b = blockIdx.z;
    if (b >= ctrl->active_count) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t v0    = slice * 64u + lane * 2u;
    const uint32_t kb    = sgi * kK;
    float*         state = ctrl->gdn_state[b] + uint64_t(layer) * uint64_t(p.hv) * QW4_GDN_DK * QW4_GDN_DV;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;
    const bool     s_al8 = (reinterpret_cast<uintptr_t>(state) & 7u) == 0u;

    float S0[kK];
    float S1[kK];
    if (s_al8) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float2 sv =
                __ldcs(reinterpret_cast<const float2*>(state + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0));
            S0[i] = sv.x;
            S1[i] = sv.y;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            S0[i] = __ldcs(&state[off]);
            S1[i] = __ldcs(&state[off + 1u]);
        }
    }

    const uint16_t* row   = qkv + uint64_t(b) * p.qkv_stride;
    const uint16_t  kbits = (kWarps == 4u || tid < QW4_GDN_DK) ? row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid] : 0u;
    const uint16_t  qbits = (kWarps == 4u || tid < QW4_GDN_DK) ? row[hk * QW4_GDN_DK + tid] : 0u;
    const uint16_t* vptr  = row + 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v0;
    uint16_t        vbits0;
    uint16_t        vbits1;
    if ((reinterpret_cast<uintptr_t>(vptr) & 3u) == 0u) {
        const uint32_t vp = *reinterpret_cast<const uint32_t*>(vptr);
        vbits0 = uint16_t(vp & 0xFFFFu);
        vbits1 = uint16_t(vp >> 16);
    } else {
        vbits0 = vptr[0];
        vbits1 = vptr[1];
    }
    qw4b_gdn_load_k<kWarps>(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
    qw4b_gdn_load_q<kWarps>(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
    __syncthreads();

    const float bt    = beta[uint64_t(b) * beta_stride + j];
    const float gt    = g[uint64_t(b) * g_stride + j];
    const float decay = expf(gt);
    qw4b_gdn_update2<kWarps>(S0, S1, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, decay, tg_part, sgi, lane);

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
            const uint16_t b0  = qw4_f2bf(o0);
            const uint16_t b1  = qw4_f2bf(o1);
            uint16_t*      dst = out + uint64_t(b) * out_stride + uint64_t(j) * QW4_GDN_DV + v0;
            if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
                *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
            } else {
                dst[0] = b0;
                dst[1] = b1;
            }
        }
    }
    if (s_al8) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            __stcs(reinterpret_cast<float2*>(state + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0),
                   make_float2(S0[i], S1[i]));
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            __stcs(&state[off], S0[i]);
            __stcs(&state[off + 1u], S1[i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_gdn_recurrent_f4. Grid (1, Hv, batch_bucket) x 256 (8 warps, kK = 16).
// Each thread owns 4 adjacent V columns (v0 .. v0 + 3, v0 = lane * 4) -> 16B float4 streaming __ldcs / __stcs
// when 16B-aligned (fallback to float2 / scalar for 8B / 4B alignment). Preserves exact kWarps = 8 binary-tree
// __fadd_rn reduction order => 0-bit identical to qw4_batch_gdn_recurrent<8>.
// ---------------------------------------------------------------------------------------------------------------
__launch_bounds__(256, 2)
__global__ void qw4_batch_gdn_recurrent_f4(const uint16_t* qkv, const float* beta, const float* g, uint16_t* out,
                                           const Qw4BatchCtrl* ctrl, Qw4GdnParams p, uint32_t beta_stride,
                                           uint32_t g_stride, uint32_t out_stride, uint32_t layer) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_batch_gdn_recurrent_f4 assumes DK == DV == 128");
    constexpr uint32_t kK = QW4_GDN_DK / 8u; // 16
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_q[QW4_GDN_DK];
    __shared__ float tg_red[4];
    __shared__ float tg_part[8][128];

    const uint32_t b = blockIdx.z;
    if (b >= ctrl->active_count) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t v0    = lane * 4u;
    const uint32_t kb    = sgi * kK;
    float*         state = ctrl->gdn_state[b] + uint64_t(layer) * uint64_t(p.hv) * QW4_GDN_DK * QW4_GDN_DV;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;
    const uintptr_t saddr = reinterpret_cast<uintptr_t>(state);
    const bool     s_al16 = (saddr & 15u) == 0u;
    const bool     s_al8  = (saddr & 7u) == 0u;

    float S0[kK];
    float S1[kK];
    float S2[kK];
    float S3[kK];
    if (s_al16) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float4 sv =
                __ldcs(reinterpret_cast<const float4*>(state + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0));
            S0[i] = sv.x;
            S1[i] = sv.y;
            S2[i] = sv.z;
            S3[i] = sv.w;
        }
    } else if (s_al8) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            const float2   sa  = __ldcs(reinterpret_cast<const float2*>(state + off));
            const float2   sb  = __ldcs(reinterpret_cast<const float2*>(state + off + 2u));
            S0[i] = sa.x;
            S1[i] = sa.y;
            S2[i] = sb.x;
            S3[i] = sb.y;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            S0[i] = __ldcs(&state[off + 0u]);
            S1[i] = __ldcs(&state[off + 1u]);
            S2[i] = __ldcs(&state[off + 2u]);
            S3[i] = __ldcs(&state[off + 3u]);
        }
    }

    const uint16_t* row   = qkv + uint64_t(b) * p.qkv_stride;
    const uint16_t  kbits = (tid < QW4_GDN_DK) ? row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid] : 0u;
    const uint16_t  qbits = (tid < QW4_GDN_DK) ? row[hk * QW4_GDN_DK + tid] : 0u;
    const uint16_t* vptr  = row + 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v0;
    uint16_t        vb0, vb1, vb2, vb3;
    const uintptr_t vaddr = reinterpret_cast<uintptr_t>(vptr);
    if ((vaddr & 7u) == 0u) {
        const uint2 vp = *reinterpret_cast<const uint2*>(vptr);
        vb0 = uint16_t(vp.x & 0xFFFFu);
        vb1 = uint16_t(vp.x >> 16);
        vb2 = uint16_t(vp.y & 0xFFFFu);
        vb3 = uint16_t(vp.y >> 16);
    } else if ((vaddr & 3u) == 0u) {
        const uint32_t va = *reinterpret_cast<const uint32_t*>(vptr);
        const uint32_t vb = *reinterpret_cast<const uint32_t*>(vptr + 2u);
        vb0 = uint16_t(va & 0xFFFFu);
        vb1 = uint16_t(va >> 16);
        vb2 = uint16_t(vb & 0xFFFFu);
        vb3 = uint16_t(vb >> 16);
    } else {
        vb0 = vptr[0];
        vb1 = vptr[1];
        vb2 = vptr[2];
        vb3 = vptr[3];
    }

    qw4b_gdn_load_k<8u>(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
    qw4b_gdn_load_q<8u>(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
    __syncthreads();

    const float bt    = beta[uint64_t(b) * beta_stride + j];
    const float gt    = g[uint64_t(b) * g_stride + j];
    const float decay = expf(gt);

    {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float kh = tg_k[kb + i];
            S0[i] = __fmul_rn(S0[i], decay);
            S1[i] = __fmul_rn(S1[i], decay);
            S2[i] = __fmul_rn(S2[i], decay);
            S3[i] = __fmul_rn(S3[i], decay);
            acc0  = fmaf(S0[i], kh, acc0);
            acc1  = fmaf(S1[i], kh, acc1);
            acc2  = fmaf(S2[i], kh, acc2);
            acc3  = fmaf(S3[i], kh, acc3);
        }
        tg_part[sgi][lane]       = acc0;
        tg_part[sgi][32u + lane] = acc1;
        tg_part[sgi][64u + lane] = acc2;
        tg_part[sgi][96u + lane] = acc3;
        __syncthreads();

        auto red8 = [&](uint32_t col_off) -> float {
            const float p01 = __fadd_rn(tg_part[0][col_off + lane], tg_part[1][col_off + lane]);
            const float p23 = __fadd_rn(tg_part[2][col_off + lane], tg_part[3][col_off + lane]);
            const float p45 = __fadd_rn(tg_part[4][col_off + lane], tg_part[5][col_off + lane]);
            const float p67 = __fadd_rn(tg_part[6][col_off + lane], tg_part[7][col_off + lane]);
            return __fadd_rn(__fadd_rn(p01, p23), __fadd_rn(p45, p67));
        };
        const float kv0 = red8(0u);
        const float kv1 = red8(32u);
        const float kv2 = red8(64u);
        const float kv3 = red8(96u);
        __syncthreads();

        const float delta0 = __fmul_rn(__fsub_rn(qw4_bf2f(vb0), kv0), bt);
        const float delta1 = __fmul_rn(__fsub_rn(qw4_bf2f(vb1), kv1), bt);
        const float delta2 = __fmul_rn(__fsub_rn(qw4_bf2f(vb2), kv2), bt);
        const float delta3 = __fmul_rn(__fsub_rn(qw4_bf2f(vb3), kv3), bt);
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float kh = tg_k[kb + i];
            S0[i] = fmaf(kh, delta0, S0[i]);
            S1[i] = fmaf(kh, delta1, S1[i]);
            S2[i] = fmaf(kh, delta2, S2[i]);
            S3[i] = fmaf(kh, delta3, S3[i]);
        }
    }

    if (p.write_out != 0u) { // block-uniform
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float qh = tg_q[kb + i];
            acc0 = fmaf(S0[i], qh, acc0);
            acc1 = fmaf(S1[i], qh, acc1);
            acc2 = fmaf(S2[i], qh, acc2);
            acc3 = fmaf(S3[i], qh, acc3);
        }
        tg_part[sgi][lane]       = acc0;
        tg_part[sgi][32u + lane] = acc1;
        tg_part[sgi][64u + lane] = acc2;
        tg_part[sgi][96u + lane] = acc3;
        __syncthreads();
        if (sgi == 0u) {
            auto red8 = [&](uint32_t col_off) -> float {
                const float p01 = __fadd_rn(tg_part[0][col_off + lane], tg_part[1][col_off + lane]);
                const float p23 = __fadd_rn(tg_part[2][col_off + lane], tg_part[3][col_off + lane]);
                const float p45 = __fadd_rn(tg_part[4][col_off + lane], tg_part[5][col_off + lane]);
                const float p67 = __fadd_rn(tg_part[6][col_off + lane], tg_part[7][col_off + lane]);
                return __fadd_rn(__fadd_rn(p01, p23), __fadd_rn(p45, p67));
            };
            const uint16_t  o0   = qw4_f2bf(red8(0u));
            const uint16_t  o1   = qw4_f2bf(red8(32u));
            const uint16_t  o2   = qw4_f2bf(red8(64u));
            const uint16_t  o3   = qw4_f2bf(red8(96u));
            uint16_t*       dst  = out + uint64_t(b) * out_stride + uint64_t(j) * QW4_GDN_DV + v0;
            const uintptr_t daddr = reinterpret_cast<uintptr_t>(dst);
            if ((daddr & 7u) == 0u) {
                *reinterpret_cast<uint2*>(dst) =
                    make_uint2(uint32_t(o0) | (uint32_t(o1) << 16), uint32_t(o2) | (uint32_t(o3) << 16));
            } else if ((daddr & 3u) == 0u) {
                *reinterpret_cast<uint32_t*>(dst)      = uint32_t(o0) | (uint32_t(o1) << 16);
                *reinterpret_cast<uint32_t*>(dst + 2u) = uint32_t(o2) | (uint32_t(o3) << 16);
            } else {
                dst[0] = o0;
                dst[1] = o1;
                dst[2] = o2;
                dst[3] = o3;
            }
        }
    }

    if (s_al16) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            __stcs(reinterpret_cast<float4*>(state + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0),
                   make_float4(S0[i], S1[i], S2[i], S3[i]));
        }
    } else if (s_al8) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            __stcs(reinterpret_cast<float2*>(state + off), make_float2(S0[i], S1[i]));
            __stcs(reinterpret_cast<float2*>(state + off + 2u), make_float2(S2[i], S3[i]));
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            __stcs(&state[off + 0u], S0[i]);
            __stcs(&state[off + 1u], S1[i]);
            __stcs(&state[off + 2u], S2[i]);
            __stcs(&state[off + 3u], S3[i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_gdn_recurrent_f4_occ (v0.13.0). Grid (1, Hv, batch_bucket) x 512 (16 warps = 2 V-halves x 8 K-warps,
// kK = 16, 2 V-cols float2 per thread => 32 FP32 state regs/thread instead of f4's 64, REG <= 64, 2 CTAs/SM =
// 1024 resident threads/SM, ~5.02 KiB SMEM, LOCAL: 0, STACK: 0). Preserves exact qw4_gdn_recurrent<8> & f4
// kK=16 fmaf + 8-way __fadd_rn binary tree order => 0-bit identical output and state.
// ---------------------------------------------------------------------------------------------------------------
__launch_bounds__(512, 2)
__global__ void qw4_batch_gdn_recurrent_f4_occ(const uint16_t* qkv, const float* beta, const float* g, uint16_t* out,
                                               const Qw4BatchCtrl* ctrl, Qw4GdnParams p, uint32_t beta_stride,
                                               uint32_t g_stride, uint32_t out_stride, uint32_t layer) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_batch_gdn_recurrent_f4_occ assumes DK == DV == 128");
    constexpr uint32_t kK = QW4_GDN_DK / 8u; // 16
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_q[QW4_GDN_DK];
    __shared__ float tg_red[4];
    __shared__ float tg_part[2][8][64];

    const uint32_t b = blockIdx.z;
    if (b >= ctrl->active_count) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;   // 0..15
    const uint32_t lane  = tid & 31u;  // 0..31
    const uint32_t slice = sgi >> 3;   // 0 (V 0..63) | 1 (V 64..127)
    const uint32_t kgrp  = sgi & 7u;   // 0..7 K-group (identical to qw4_gdn_recurrent<8>)
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t v0    = slice * 64u + lane * 2u;
    const uint32_t kb    = kgrp * kK;
    float*         state = ctrl->gdn_state[b] + uint64_t(layer) * uint64_t(p.hv) * QW4_GDN_DK * QW4_GDN_DV;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;
    const bool     s_al8 = (reinterpret_cast<uintptr_t>(state) & 7u) == 0u;

    float S0[kK];
    float S1[kK];
    if (s_al8) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float2 sv =
                __ldcs(reinterpret_cast<const float2*>(state + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0));
            S0[i] = sv.x;
            S1[i] = sv.y;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            S0[i] = __ldcs(&state[off]);
            S1[i] = __ldcs(&state[off + 1u]);
        }
    }

    const uint16_t* row   = qkv + uint64_t(b) * p.qkv_stride;
    const uint16_t  kbits = (tid < QW4_GDN_DK) ? row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid] : 0u;
    const uint16_t  qbits = (tid < QW4_GDN_DK) ? row[hk * QW4_GDN_DK + tid] : 0u;
    const uint16_t* vptr  = row + 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v0;
    uint16_t        vbits0;
    uint16_t        vbits1;
    if ((reinterpret_cast<uintptr_t>(vptr) & 3u) == 0u) {
        const uint32_t vp = *reinterpret_cast<const uint32_t*>(vptr);
        vbits0 = uint16_t(vp & 0xFFFFu);
        vbits1 = uint16_t(vp >> 16);
    } else {
        vbits0 = vptr[0];
        vbits1 = vptr[1];
    }
    qw4b_gdn_load_k<8u>(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
    qw4b_gdn_load_q<8u>(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
    __syncthreads();

    const float bt    = beta[uint64_t(b) * beta_stride + j];
    const float gt    = g[uint64_t(b) * g_stride + j];
    const float decay = expf(gt);
    qw4b_gdn_update2<8u>(S0, S1, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, decay, tg_part[slice], kgrp, lane);

    if (p.write_out != 0u) { // block-uniform
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float qh = tg_q[kb + i];
            acc0 = fmaf(S0[i], qh, acc0);
            acc1 = fmaf(S1[i], qh, acc1);
        }
        tg_part[slice][kgrp][lane]       = acc0;
        tg_part[slice][kgrp][32u + lane] = acc1;
        __syncthreads();
        if (kgrp == 0u) {
            const float p01_0 = __fadd_rn(tg_part[slice][0][lane], tg_part[slice][1][lane]);
            const float p23_0 = __fadd_rn(tg_part[slice][2][lane], tg_part[slice][3][lane]);
            const float p45_0 = __fadd_rn(tg_part[slice][4][lane], tg_part[slice][5][lane]);
            const float p67_0 = __fadd_rn(tg_part[slice][6][lane], tg_part[slice][7][lane]);
            const float o0    = __fadd_rn(__fadd_rn(p01_0, p23_0), __fadd_rn(p45_0, p67_0));
            const float p01_1 = __fadd_rn(tg_part[slice][0][32u + lane], tg_part[slice][1][32u + lane]);
            const float p23_1 = __fadd_rn(tg_part[slice][2][32u + lane], tg_part[slice][3][32u + lane]);
            const float p45_1 = __fadd_rn(tg_part[slice][4][32u + lane], tg_part[slice][5][32u + lane]);
            const float p67_1 = __fadd_rn(tg_part[slice][6][32u + lane], tg_part[slice][7][32u + lane]);
            const float o1    = __fadd_rn(__fadd_rn(p01_1, p23_1), __fadd_rn(p45_1, p67_1));
            const uint16_t b0  = qw4_f2bf(o0);
            const uint16_t b1  = qw4_f2bf(o1);
            uint16_t*      dst = out + uint64_t(b) * out_stride + uint64_t(j) * QW4_GDN_DV + v0;
            if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
                *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
            } else {
                dst[0] = b0;
                dst[1] = b1;
            }
        }
    }
    if (s_al8) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            __stcs(reinterpret_cast<float2*>(state + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0),
                   make_float2(S0[i], S1[i]));
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            __stcs(&state[off], S0[i]);
            __stcs(&state[off + 1u], S1[i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_rope64. Grid (heads, batch_bucket) x 64. Text-only positions: T == H == W == pos[b].
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_rope64(const uint16_t* x, const float* inv_freq, uint16_t* y, const Qw4BatchCtrl* ctrl, Qw4RopeParams p) {
    const uint32_t h   = blockIdx.x;
    const uint32_t b   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (b >= ctrl->active_count) {
        return; // block-uniform
    }
    const uint16_t* xr = x + uint64_t(b) * p.x_row_stride + uint64_t(h) * p.x_head_stride;
    uint16_t*       yr = y + uint64_t(b) * p.y_row_stride + uint64_t(h) * p.y_head_stride;
    if (tid < QW4_ROT_PAIRS) {
        const uint32_t i     = tid;
        const float    theta = __fmul_rn(float(int32_t(ctrl->pos[b])), inv_freq[i]);
        const float    x1    = qw4_bf2f(xr[i]);
        const float    x2    = qw4_bf2f(xr[i + QW4_ROT_PAIRS]);
        uint16_t       y1;
        uint16_t       y2;
        qw4_rope_pair(x1, x2, theta, y1, y2);
        yr[i]                 = y1;
        yr[i + QW4_ROT_PAIRS] = y2;
    }
    for (uint32_t d = QW4_ROT_DIM + tid; d < p.head_dim; d += 64u) {
        yr[d] = xr[d];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_kv_append / qw4_batch_kv_append_vec. One shared pool, per-sequence page table.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_kv_append(const uint16_t* k, const uint16_t* v, uint16_t* k_pool, uint16_t* v_pool, const Qw4BatchCtrl* ctrl, Qw4KvAppendParams p) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (e >= p.hk * p.head_dim || b >= ctrl->active_count) {
        return;
    }
    const uint32_t kvh = e / p.head_dim;
    const uint32_t d   = e % p.head_dim;
    const uint64_t a   = qw4b_kv_addr(ctrl->page_table[b], ctrl->pos[b], p.page_tokens, p.hk, kvh, p.head_dim) + d;
    k_pool[a] = k[uint64_t(b) * p.k_row_stride + e];
    v_pool[a] = v[uint64_t(b) * p.v_row_stride + e];
}

__global__ void qw4_batch_kv_append_vec(const uint16_t* k, const uint16_t* v, uint16_t* k_pool, uint16_t* v_pool, const Qw4BatchCtrl* ctrl, Qw4KvAppendParams p) {
    const uint32_t w8 = (p.hk * p.head_dim) >> 3;
    const uint32_t e8 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b  = blockIdx.y;
    if (e8 >= w8 || b >= ctrl->active_count) {
        return;
    }
    const uint32_t pos  = ctrl->pos[b];
    const uint64_t page = uint64_t(uint32_t(ctrl->page_table[b][pos / p.page_tokens]));
    const uint64_t slot = uint64_t(pos % p.page_tokens);
    const uint64_t dst8 = (page * uint64_t(p.page_tokens) + slot) * uint64_t(w8) + uint64_t(e8);
    const uint64_t k8   = uint64_t(b) * uint64_t(p.k_row_stride >> 3) + uint64_t(e8);
    const uint64_t v8   = uint64_t(b) * uint64_t(p.v_row_stride >> 3) + uint64_t(e8);
    reinterpret_cast<uint4*>(k_pool)[dst8] = __ldg(reinterpret_cast<const uint4*>(k) + k8);
    reinterpret_cast<uint4*>(v_pool)[dst8] = __ldg(reinterpret_cast<const uint4*>(v) + v8);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_qsa_compress. Grid batch_bucket x 128. At most ONE group completes per R = 1 step (pos % 4 == 3).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_qsa_compress(const uint16_t* k_rows, const uint16_t* w, const float* inv_freq, const Qw4BatchCtrl* ctrl, Qw4QsaCompressParams p, uint32_t layer) {
    __shared__ float tg_red[4];
    __shared__ float tg_kn[QW4_QSA_DIM];
    const uint32_t b = blockIdx.x;
    if (b >= ctrl->active_count) {
        return; // block-uniform, before any barrier
    }
    const uint32_t pos0 = ctrl->pos[b];
    const uint32_t g_lo = pos0 / QW4_QSA_RATIO;
    const uint32_t g_hi = (pos0 + 1u) / QW4_QSA_RATIO;
    if (g_lo == g_hi) {
        return; // block-uniform: no group completes
    }
    const uint32_t g    = g_lo;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = tid;

    const uint16_t* tail  = ctrl->qsa_tail_in[b] + uint64_t(layer) * QW4_QSA_RATIO * QW4_QSA_DIM;
    const uint16_t* krow  = k_rows + uint64_t(b) * p.k_stride;
    uint16_t*       pool  = ctrl->qsa_keys[b][layer];
    float           sum   = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint32_t pos = g * QW4_QSA_RATIO + i;
        const uint16_t bb  = (pos < pos0) ? tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + d] : krow[d];
        sum = __fadd_rn(sum, qw4_bf2f(bb));
    }
    const float kbar = qw4_rA(__fmul_rn(sum, 0.25f));
    const float ss   = qw4_block_sum128(__fmul_rn(kbar, kbar), tg_red, sg, lane);
    const float rs   = rsqrtf(__fadd_rn(ss / float(QW4_QSA_DIM), p.eps));
    tg_kn[d] = qw4_rA(__fmul_rn(__fmul_rn(kbar, rs), __fadd_rn(1.0f, qw4_bf2f(w[d]))));
    __syncthreads();

    uint16_t* dst = pool + uint64_t(g) * QW4_QSA_DIM;
    if (d < QW4_ROT_PAIRS) {
        const float theta = __fmul_rn(float(g * QW4_QSA_RATIO), inv_freq[d]);
        uint16_t    y1;
        uint16_t    y2;
        qw4_rope_pair(tg_kn[d], tg_kn[d + QW4_ROT_PAIRS], theta, y1, y2);
        dst[d]                 = y1;
        dst[d + QW4_ROT_PAIRS] = y2;
    } else if (d >= QW4_ROT_DIM) {
        dst[d] = qw4_f2bf(tg_kn[d]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_qsa_tail_commit. Grid batch_bucket x 128. Must run AFTER qw4_batch_qsa_compress when in == out.
// When qsa_tail_out[b] != qsa_tail_in[b] (ping-pong tail buffers), copies the 3 unchanged ring slots from tail_in.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_qsa_tail_commit(const uint16_t* k_rows, const Qw4BatchCtrl* ctrl, Qw4QsaTailParams p, uint32_t layer) {
    const uint32_t b = blockIdx.x;
    if (b >= ctrl->active_count) {
        return;
    }
    const uint32_t  tid      = threadIdx.x;
    const uint32_t  pos0     = ctrl->pos[b];
    const uint32_t  cur_slot = pos0 % QW4_QSA_RATIO;
    const uint64_t  lay_off  = uint64_t(layer) * QW4_QSA_RATIO * QW4_QSA_DIM;
    const uint16_t* tail_in  = ctrl->qsa_tail_in[b] != nullptr ? (ctrl->qsa_tail_in[b] + lay_off) : nullptr;
    uint16_t*       tail_out = ctrl->qsa_tail_out[b] + lay_off;
    if (tail_in != nullptr && tail_out != tail_in) {
#pragma unroll
        for (uint32_t s = 0u; s < QW4_QSA_RATIO; ++s) {
            if (s != cur_slot) {
                tail_out[s * QW4_QSA_DIM + tid] = tail_in[s * QW4_QSA_DIM + tid];
            }
        }
    }
    tail_out[cur_slot * QW4_QSA_DIM + tid] = k_rows[uint64_t(b) * p.k_stride + tid];
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_qsa_score. Grid (ceil(score_stride / 256), batch_bucket) x 256; dense sequences exit.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_qsa_score(const uint16_t* q, float* scores, const Qw4BatchCtrl* ctrl, Qw4QsaScoreParams p, uint32_t layer) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= ctrl->active_count || ctrl->sparse[b] == 0u) {
        return;
    }
    const uint32_t n_groups = (ctrl->pos[b] + 1u) / QW4_QSA_RATIO;
    if (g >= n_groups || g >= p.score_stride) {
        return;
    }
    const uint16_t* kg  = ctrl->qsa_keys[b][layer] + uint64_t(g) * QW4_QSA_DIM;
    float           tot = 0.0f;
    for (uint32_t h = 0u; h < p.n_heads; ++h) {
        const uint16_t* qh  = q + uint64_t(b) * p.q_row_stride + uint64_t(h) * p.q_head_stride;
        float           dot = 0.0f;
        for (uint32_t d = 0u; d < QW4_QSA_DIM; ++d) {
            dot = fmaf(qw4_bf2f(qh[d]), qw4_bf2f(kg[d]), dot);
        }
        tot = __fadd_rn(tot, fmaxf(dot, 0.0f));
    }
    scores[uint64_t(b) * p.score_stride + g] = tot / kQw4bSqrtQsaDim;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_qsa_topk. Exact top-min(budget, cg) by (score desc, g asc); ascending group ids. Grid batch_bucket x 1024.
// ---------------------------------------------------------------------------------------------------------------
__launch_bounds__(1024)
__global__ void qw4_batch_qsa_topk(const float* scores, int32_t* sel, uint32_t* sel_count, const Qw4BatchCtrl* ctrl, Qw4QsaTopkParams p) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t tg_state[2]; // prefix, remaining
    __shared__ uint32_t sgt[33];

    const uint32_t b = blockIdx.x;
    if (b >= ctrl->active_count || ctrl->sparse[b] == 0u) {
        return; // block-uniform
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = ctrl->pos[b];
    const uint32_t cg   = (t + 1u) / QW4_QSA_RATIO;
    const uint32_t K    = p.budget_groups;
    int32_t*       outp = sel + uint64_t(b) * p.sel_stride;

    if (cg <= K) { // block-uniform
        for (uint32_t g = tid; g < cg; g += 1024u) {
            outp[g] = int32_t(g);
        }
        if (tid == 0u) {
            sel_count[b] = cg;
        }
        return;
    }
    const float* row = scores + uint64_t(b) * p.score_stride;

    if (tid == 0u) {
        tg_state[0] = 0u;
        tg_state[1] = K;
    }
    uint32_t mask = 0u;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (tid < 256u) {
            hist[tid] = 0u;
        }
        __syncthreads();
        const uint32_t prefix = tg_state[0];
        for (uint32_t g = tid; g < cg; g += 1024u) {
            const uint32_t key = qw4_order_key(row[g]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            const uint32_t rem = tg_state[1];
            uint32_t       cum = 0u;
            for (int32_t bk = 255; bk >= 0; --bk) {
                const uint32_t hb = hist[bk];
                if (cum + hb >= rem) {
                    tg_state[0] = prefix | (uint32_t(bk) << shift);
                    tg_state[1] = rem - cum;
                    break;
                }
                cum += hb;
            }
        }
        __syncthreads();
        mask |= 0xFFu << shift;
    }
    const uint32_t T       = tg_state[0];
    const uint32_t need_eq = tg_state[1];

    uint32_t run_eq  = 0u;
    uint32_t run_out = 0u;
    for (uint32_t base = 0u; base < cg; base += 1024u) { // block-uniform trip count
        const uint32_t g        = base + tid;
        const uint32_t key      = (g < cg) ? qw4_order_key(row[g]) : 0u;
        const uint32_t is_gt    = (g < cg && key > T) ? 1u : 0u;
        const uint32_t is_eq    = (g < cg && key == T) ? 1u : 0u;
        uint32_t       tot_eq   = 0u;
        const uint32_t eq_rank  = run_eq + qw4b_block_excl_scan(is_eq, sgt, tid, sg, lane, tot_eq);
        const uint32_t take     = (is_gt != 0u || (is_eq != 0u && eq_rank < need_eq)) ? 1u : 0u;
        uint32_t       tot_take = 0u;
        const uint32_t opos     = run_out + qw4b_block_excl_scan(take, sgt, tid, sg, lane, tot_take);
        if (take != 0u) {
            outp[opos] = int32_t(g);
        }
        run_eq += tot_eq;
        run_out += tot_take;
    }
    if (tid == 0u) {
        sel_count[b] = K;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_attn_decode. Grid (H, batch_bucket) x 256. Per-sequence dense / sparse visible set, page table, position.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_batch_attn_decode(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, const Qw4BatchCtrl* ctrl, Qw4AttnParams p) {
    __shared__ float tg_m[8];
    __shared__ float tg_l[8];
    __shared__ float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t b = blockIdx.y;
    if (b >= ctrl->active_count) {
        return; // block-uniform, before any barrier
    }
    const int32_t* page_table = ctrl->page_table[b];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t t    = ctrl->pos[b];
    const uint32_t kvh  = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint32_t per  = p.head_dim / 32u;
    const uint16_t* qr  = q + uint64_t(b) * p.q_row_stride + uint64_t(h) * p.q_head_stride;

    float qf[8];
    float o[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
        o[i]  = 0.0f;
    }
    const float       sl2 = __fmul_rn(p.scale, kQw4bLog2e);
    const Qw4bVisible vis = qw4b_visible(ctrl->sparse[b], p.sel_stride, sel, sel_count, b, t);

    float m = -qw4_inf();
    float l = 0.0f;
    for (uint32_t i = sg; i < vis.nvis; i += 8u) { // warp-uniform
        const uint32_t pos = qw4b_visible_pos(vis, i);
        const uint64_t a   = qw4b_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, p.head_dim);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) {
                acc = fmaf(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
            }
        }
        const float s2   = __fmul_rn(qw4_warp_sum(acc), sl2);
        const float mn   = fmaxf(m, s2);
        const float corr = exp2f(__fsub_rn(m, mn));
        const float pe   = exp2f(__fsub_rn(s2, mn));
        l = fmaf(l, corr, pe);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) {
                o[e] = fmaf(pe, qw4_bf2f(v_pool[a + lane + 32u * e]), __fmul_rn(o[e], corr));
            }
        }
        m = mn;
    }
    if (lane == 0u) {
        tg_m[sg] = m;
        tg_l[sg] = l;
    }
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        if (e < per) {
            tg_o[sg][lane + 32u * e] = o[e];
        }
    }
    __syncthreads();

    for (uint32_t d = tid; d < p.head_dim; d += 256u) {
        float M = tg_m[0];
#pragma unroll
        for (uint32_t s = 1u; s < 8u; ++s) {
            M = fmaxf(M, tg_m[s]);
        }
        float L = 0.0f;
        float O = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const float f = (tg_m[s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tg_m[s], M));
            L = fmaf(tg_l[s], f, L);
            O = fmaf(tg_o[s][d], f, O);
        }
        const float ov = qw4_rA(O / L);
        const float gv =
            qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(b) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
        out[uint64_t(b) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_attn_decode_vec256. Grid (H, batch_bucket) x 512 (16 warps / position streams).
// Used when head_dim == 256 and q / k_pool / v_pool are 16B aligned: each lane owns 8 contiguous dims [lane*8..+7]
// and loads q, k_pool, v_pool via uint4 (512 B coalesced per warp).
//
// v0.20 parity fix (spec-off c=4 / alternating c=1 <-> c=2/c=4 divergence): this kernel MUST be the token-for-token
// twin of the c = 1 graph decode kernel qw4_attn_decode_ctrl_vec256 (qw4_decode_graph.cu; its v0.18 v2 variant is
// bitwise identical to it), which walks the visible set with 16 interleaved streams (i = sg + 16 k) and combines
// 16 partials. Up to v0.19 this batch kernel ran 8 streams (i = sg + 8 k) with an 8-way combine, so whenever a
// sequence saw > 8 visible positions its online-softmax partition, and therefore its rounding, differed from the
// c = 1 path: greedy tokens drifted between c = 1 and c >= 2 once both paths fed the same sequence (spec off c = 4,
// alternating c = 1 MTP <-> c = 2 / c = 4). The generic (head_dim != 256) 8-warp qw4_batch_attn_decode already
// matched qw4_attn_decode_ctrl and is unchanged.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4bAttnStreams = 16u; // == qw4_attn_decode_ctrl_vec256 / _v2 warps

__launch_bounds__(512)
__global__ void qw4_batch_attn_decode_vec256(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, const Qw4BatchCtrl* ctrl, Qw4AttnParams p) {
    __shared__ float tg_m[kQw4bAttnStreams];
    __shared__ float tg_l[kQw4bAttnStreams];
    __shared__ float tg_o[kQw4bAttnStreams][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t b = blockIdx.y;
    if (b >= ctrl->active_count) {
        return; // block-uniform, before any barrier
    }
    const int32_t* page_table = ctrl->page_table[b];

    const uint32_t  tid  = threadIdx.x;
    const uint32_t  sg   = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  h    = blockIdx.x;
    const uint32_t  t    = ctrl->pos[b];
    const uint32_t  kvh  = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint16_t* qr   = q + uint64_t(b) * p.q_row_stride + uint64_t(h) * p.q_head_stride;

    float qf[8];
    float o[8];
    qw4_unpack8(__ldg(reinterpret_cast<const uint4*>(qr + lane * 8u)), qf);
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        o[e] = 0.0f;
    }
    const float       sl2 = __fmul_rn(p.scale, kQw4bLog2e);
    const Qw4bVisible vis = qw4b_visible(ctrl->sparse[b], p.sel_stride, sel, sel_count, b, t);

    float m = -qw4_inf();
    float l = 0.0f;
    for (uint32_t i = sg; i < vis.nvis; i += kQw4bAttnStreams) { // warp-uniform
        const uint32_t pos = qw4b_visible_pos(vis, i);
        const uint64_t a   = qw4b_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, 256u);
        const uint4    kv  = __ldg(reinterpret_cast<const uint4*>(k_pool + a + lane * 8u));
        const uint4    vv  = __ldg(reinterpret_cast<const uint4*>(v_pool + a + lane * 8u));
        float kf[8];
        float vf[8];
        qw4_unpack8(kv, kf);
        qw4_unpack8(vv, vf);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            acc = fmaf(qf[e], kf[e], acc);
        }
        const float s2   = __fmul_rn(qw4_warp_sum(acc), sl2);
        const float mn   = fmaxf(m, s2);
        const float corr = exp2f(__fsub_rn(m, mn));
        const float pe   = exp2f(__fsub_rn(s2, mn));
        l = fmaf(l, corr, pe);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            o[e] = fmaf(pe, vf[e], __fmul_rn(o[e], corr));
        }
        m = mn;
    }
    if (lane == 0u) {
        tg_m[sg] = m;
        tg_l[sg] = l;
    }
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        tg_o[sg][lane * 8u + e] = o[e];
    }
    __syncthreads();

    if (tid < 256u) {
        const uint32_t d = tid;
        float M = tg_m[0];
#pragma unroll
        for (uint32_t s = 1u; s < kQw4bAttnStreams; ++s) {
            M = fmaxf(M, tg_m[s]);
        }
        float L = 0.0f;
        float O = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < kQw4bAttnStreams; ++s) {
            const float f = (tg_m[s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tg_m[s], M));
            L = fmaf(tg_l[s], f, L);
            O = fmaf(tg_o[s][d], f, O);
        }
        const float ov = qw4_rA(O / L);
        const float gv =
            qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(b) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
        out[uint64_t(b) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_attn_decode_v2 (v0.20, rollback STATOR_NO_V20_BATCH_DECODE_V2=1 => qw4_batch_attn_decode_vec256 above).
// Batched twin of qw4_attn_decode_ctrl_v2 (qw4_decode_graph.cu, v0.18): CTA = (pair of query heads h0 = 2 *
// blockIdx.x, h0 + 1 sharing one KV head, sequence b). Grid (H / 2, batch_bucket) x 512. Same 16 streams / lane ->
// dims ownership / fmaf chain / qw4_warp_sum tree / exp2f updates as qw4_batch_attn_decode_vec256 warp sg, ascending
// positions per stream, the two heads as independent register chains; one sel -> page-table walk and one K | V row
// fetch per position serves both heads (half the L2 KV traffic and index work of vec256 at c = 4 .. 16), and a
// per-warp 2-stage cp.async.cg ring keeps position k + 1 in flight while k computes (address chain of k + 2 resolved
// one step earlier). The ring is reused (union) for the [2][16][256] o partials and the fixed-order 16-stream
// combine runs with one thread per (head, dim) with identical expressions => 0-bit identical to vec256 (and so to
// the c = 1 graph path) for every (b, h). Requires head_dim == 256, (H / Hk) % 2 == 0, 16 B aligned q / k_pool /
// v_pool (launcher gate). Early exit only on b >= active_count (block-uniform, before any barrier).
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4bV2Heads   = 2u;                         // query heads per CTA (share one KV head)
inline constexpr uint32_t kQw4bV2Threads = 32u * kQw4bAttnStreams;     // 512
inline constexpr uint32_t kQw4bV2Hd      = 256u;
static_assert(kQw4bV2Heads * kQw4bV2Hd == kQw4bV2Threads, "combine: one thread per (head, dim)");

// Ring [stage][warp][K | V][256 BF16] (32 KB) during the loop; o partials [head][stream][dim] (32 KB) afterwards.
union alignas(16) Qw4bV2Smem {
    uint16_t ring[2][kQw4bAttnStreams][2u * kQw4bV2Hd];
    float    o[kQw4bV2Heads][kQw4bAttnStreams][kQw4bV2Hd];
};
static_assert(sizeof(Qw4bV2Smem) == 32768u, "qw4_batch_attn_decode_v2: 32 KB static SMEM ring / combine union");

__device__ __forceinline__ void qw4b_cp_async16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(gmem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gaddr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void qw4b_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void qw4b_cp_async_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void qw4b_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Element offset (incl. the lane's 16 B chunk) of visible index i's K / V row of KV head kvh.
__device__ __forceinline__ uint64_t qw4b_v2_addr(const Qw4bVisible& vis, uint32_t i, const int32_t* page_table,
                                                 uint32_t page_tokens, uint32_t hk, uint32_t kvh, uint32_t lane) {
    return qw4b_kv_addr(page_table, qw4b_visible_pos(vis, i), page_tokens, hk, kvh, kQw4bV2Hd) + lane * 8u;
}

// Async copy of the lane's 16 B K and V chunks into its ring slot (slot: K at +0, V at +256 BF16).
__device__ __forceinline__ void qw4b_v2_issue(uint16_t* slot, const uint16_t* k_pool, const uint16_t* v_pool,
                                              uint64_t a) {
    qw4b_cp_async16(slot, k_pool + a);
    qw4b_cp_async16(slot + kQw4bV2Hd, v_pool + a);
}

__launch_bounds__(kQw4bV2Threads)
__global__ void qw4_batch_attn_decode_v2(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, const Qw4BatchCtrl* ctrl, Qw4AttnParams p) {
    __shared__ Qw4bV2Smem sm;                                  // 32 KB: ring, then o partials
    __shared__ float      tg_m[kQw4bV2Heads][kQw4bAttnStreams];
    __shared__ float      tg_l[kQw4bV2Heads][kQw4bAttnStreams];

    const uint32_t b = blockIdx.y;
    if (b >= ctrl->active_count) {
        return; // block-uniform, before any barrier
    }
    const int32_t* page_table = ctrl->page_table[b];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5; // == vec256 warp / stream index
    const uint32_t lane = tid & 31u;
    const uint32_t h0   = blockIdx.x * kQw4bV2Heads;
    const uint32_t t    = ctrl->pos[b];
    const uint32_t kvh  = h0 / qw4_maxu(p.heads / p.hk, 1u); // == kvh of h0 + 1 ((H / Hk) % 2 == 0)

    float qf[kQw4bV2Heads][8];
    float o[kQw4bV2Heads][8];
    float m[kQw4bV2Heads];
    float l[kQw4bV2Heads];
#pragma unroll
    for (uint32_t hh = 0u; hh < kQw4bV2Heads; ++hh) {
        const uint16_t* qr = q + uint64_t(b) * p.q_row_stride + uint64_t(h0 + hh) * p.q_head_stride;
        qw4_unpack8(__ldg(reinterpret_cast<const uint4*>(qr + lane * 8u)), qf[hh]);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            o[hh][e] = 0.0f;
        }
        m[hh] = -qw4_inf();
        l[hh] = 0.0f;
    }
    const float       sl2 = __fmul_rn(p.scale, kQw4bLog2e);
    const Qw4bVisible vis = qw4b_visible(ctrl->sparse[b], p.sel_stride, sel, sel_count, b, t);

    // Stream sg visits i = sg + 16 k, k = 0 .. cnt - 1 (warp-uniform), exactly the vec256 warp sg sequence.
    const uint32_t cnt   = (vis.nvis > sg) ? ((vis.nvis - 1u - sg) / kQw4bAttnStreams + 1u) : 0u;
    uint16_t*      slot0 = &sm.ring[0][sg][lane * 8u];
    uint16_t*      slot1 = &sm.ring[1][sg][lane * 8u];

    if (cnt > 0u) {
        qw4b_v2_issue(slot0, k_pool, v_pool, qw4b_v2_addr(vis, sg, page_table, p.page_tokens, p.hk, kvh, lane));
    }
    qw4b_cp_async_commit();
    uint64_t a_next =
        (cnt > 1u) ? qw4b_v2_addr(vis, sg + kQw4bAttnStreams, page_table, p.page_tokens, p.hk, kvh, lane) : 0u;

    for (uint32_t k = 0u; k < cnt; ++k) { // warp-uniform
        if (k + 1u < cnt) {
            qw4b_v2_issue(((k + 1u) & 1u) != 0u ? slot1 : slot0, k_pool, v_pool, a_next);
        }
        qw4b_cp_async_commit(); // possibly empty group: keeps wait_group 1 == "position k landed"
        if (k + 2u < cnt) {     // resolve the sel -> page-table chain one step ahead of its copy
            a_next = qw4b_v2_addr(vis, sg + (k + 2u) * kQw4bAttnStreams, page_table, p.page_tokens, p.hk, kvh, lane);
        }
        qw4b_cp_async_wait1(); // this lane's own chunks of position k are in SMEM (no cross-lane reads)

        const uint16_t* sb = ((k & 1u) != 0u) ? slot1 : slot0;
        float           kf[8];
        float           vf[8];
        qw4_unpack8(*reinterpret_cast<const uint4*>(sb), kf);
        qw4_unpack8(*reinterpret_cast<const uint4*>(sb + kQw4bV2Hd), vf);
#pragma unroll
        for (uint32_t hh = 0u; hh < kQw4bV2Heads; ++hh) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                acc = fmaf(qf[hh][e], kf[e], acc);
            }
            const float s2   = __fmul_rn(qw4_warp_sum(acc), sl2);
            const float mn   = fmaxf(m[hh], s2);
            const float corr = exp2f(__fsub_rn(m[hh], mn));
            const float pe   = exp2f(__fsub_rn(s2, mn));
            l[hh] = fmaf(l[hh], corr, pe);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                o[hh][e] = fmaf(pe, vf[e], __fmul_rn(o[hh][e], corr));
            }
            m[hh] = mn;
        }
        // The slot read above is only overwritten by this same lane's copy issued in iteration k + 1; the warp-level
        // barrier (memory-ordering) makes that write-after-read formally ordered at negligible cost.
        __syncwarp();
    }
    qw4b_cp_async_wait0();
    __syncthreads(); // every warp is done with the ring before it is reused for the o partials

#pragma unroll
    for (uint32_t hh = 0u; hh < kQw4bV2Heads; ++hh) {
        if (lane == 0u) {
            tg_m[hh][sg] = m[hh];
            tg_l[hh][sg] = l[hh];
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            sm.o[hh][sg][lane * 8u + e] = o[hh][e];
        }
    }
    __syncthreads();

    // Combine: thread (hh, d) == vec256 thread d of head h0 + hh, same s = 0..15 order and expressions.
    const uint32_t hh = tid / kQw4bV2Hd;
    const uint32_t d  = tid % kQw4bV2Hd;
    const uint32_t h  = h0 + hh;
    float          M  = tg_m[hh][0];
#pragma unroll
    for (uint32_t s = 1u; s < kQw4bAttnStreams; ++s) {
        M = fmaxf(M, tg_m[hh][s]);
    }
    float L = 0.0f;
    float O = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < kQw4bAttnStreams; ++s) {
        const float f = (tg_m[hh][s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tg_m[hh][s], M));
        L = fmaf(tg_l[hh][s], f, L);
        O = fmaf(sm.o[hh][s][d], f, O);
    }
    const float ov = qw4_rA(O / L);
    const float gv =
        qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(b) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
    out[uint64_t(b) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_batch_qsa_score_v2 (v0.20, rollback STATOR_NO_V20_BATCH_DECODE_V2=1 => qw4_batch_qsa_score above).
// Grid (min(ceil(score_stride / 128), 128), batch_bucket) x 128; grid-stride over 128-group tiles of sequence b.
// The q row of b (n_heads <= 4 heads x 128) is staged ONCE per CTA as FP32 in SMEM, and each 128-group x 256 B key
// tile is loaded with coalesced uint4 loads into padded SMEM (272 B rows: conflict-free 16 B reads), instead of 128
// strided scalar BF16 loads per (thread, head) in qw4_batch_qsa_score. Exactness: per (b, g) each head's dot is the
// SAME sequential fmaf chain over d = 0..127 (heads as independent chains), ReLU-sums are __fadd_rn'ed in ascending h
// and divided by sqrt(128) exactly as in qw4_batch_qsa_score => 0-bit identical scores and the identical write set
// (g < cg(pos[b]) and g < score_stride only). Dense sequences and b >= active_count exit block-uniformly before any
// barrier; a pool pointer that is not 16 B aligned falls back (block-uniform) to the scalar loads.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4bScoreTile     = 128u;              // groups per tile == blockDim.x
inline constexpr uint32_t kQw4bScoreMaxHeads = 4u;
inline constexpr uint32_t kQw4bScoreKPad     = QW4_QSA_DIM + 8u;  // 136 BF16 = 272 B SMEM row
inline constexpr uint32_t kQw4bScoreMaxGrid  = 128u;              // grid-stride cap per sequence

__launch_bounds__(kQw4bScoreTile)
__global__ void qw4_batch_qsa_score_v2(const uint16_t* q, float* scores, const Qw4BatchCtrl* ctrl, Qw4QsaScoreParams p, uint32_t layer) {
    __shared__ __align__(16) float    sq[kQw4bScoreMaxHeads][QW4_QSA_DIM];       // 2 KB
    __shared__ __align__(16) uint16_t sk[kQw4bScoreTile][kQw4bScoreKPad];        // 34 KB

    const uint32_t b = blockIdx.y;
    if (b >= ctrl->active_count || ctrl->sparse[b] == 0u) {
        return; // block-uniform, before any barrier
    }
    const uint32_t n_groups = (ctrl->pos[b] + 1u) / QW4_QSA_RATIO;
    const uint32_t g_lim    = qw4_minu(n_groups, p.score_stride);
    if (blockIdx.x * kQw4bScoreTile >= g_lim) {
        return; // block-uniform: no tile of this CTA is live
    }
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  nh   = p.n_heads; // 1 .. 4 (launcher gate)
    const uint16_t* pool = ctrl->qsa_keys[b][layer];
    const bool      al16 = (reinterpret_cast<uintptr_t>(pool) & 15u) == 0u; // block-uniform

    for (uint32_t idx = tid; idx < nh * QW4_QSA_DIM; idx += kQw4bScoreTile) {
        const uint32_t hh = idx / QW4_QSA_DIM;
        const uint32_t d  = idx - hh * QW4_QSA_DIM;
        sq[hh][d] = qw4_bf2f(q[uint64_t(b) * p.q_row_stride + uint64_t(hh) * p.q_head_stride + d]);
    }

    for (uint32_t g0 = blockIdx.x * kQw4bScoreTile; g0 < g_lim; g0 += gridDim.x * kQw4bScoreTile) { // block-uniform
        __syncthreads(); // q staged (first tile) / previous tile fully consumed
        if (al16) {
            const uint4* pool4 = reinterpret_cast<const uint4*>(pool);
            for (uint32_t idx = tid; idx < kQw4bScoreTile * (QW4_QSA_DIM / 8u); idx += kQw4bScoreTile) {
                const uint32_t gi = idx / (QW4_QSA_DIM / 8u);
                const uint32_t c  = idx % (QW4_QSA_DIM / 8u);
                const uint32_t g  = g0 + gi;
                if (g < g_lim) {
                    *reinterpret_cast<uint4*>(&sk[gi][c * 8u]) = __ldg(pool4 + uint64_t(g) * (QW4_QSA_DIM / 8u) + c);
                }
            }
        } else {
            for (uint32_t idx = tid; idx < kQw4bScoreTile * QW4_QSA_DIM; idx += kQw4bScoreTile) {
                const uint32_t gi = idx / QW4_QSA_DIM;
                const uint32_t d  = idx % QW4_QSA_DIM;
                const uint32_t g  = g0 + gi;
                if (g < g_lim) {
                    sk[gi][d] = pool[uint64_t(g) * QW4_QSA_DIM + d];
                }
            }
        }
        __syncthreads();
        const uint32_t g = g0 + tid;
        if (g < g_lim) {
            float dot[kQw4bScoreMaxHeads];
#pragma unroll
            for (uint32_t hh = 0u; hh < kQw4bScoreMaxHeads; ++hh) {
                dot[hh] = 0.0f;
            }
#pragma unroll 2
            for (uint32_t c = 0u; c < QW4_QSA_DIM / 8u; ++c) {
                float kf[8];
                qw4_unpack8(*reinterpret_cast<const uint4*>(&sk[tid][c * 8u]), kf);
#pragma unroll
                for (uint32_t hh = 0u; hh < kQw4bScoreMaxHeads; ++hh) {
                    if (hh < nh) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[hh][c * 8u]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[hh][c * 8u + 4u]);
                        dot[hh] = fmaf(qa.x, kf[0], dot[hh]);
                        dot[hh] = fmaf(qa.y, kf[1], dot[hh]);
                        dot[hh] = fmaf(qa.z, kf[2], dot[hh]);
                        dot[hh] = fmaf(qa.w, kf[3], dot[hh]);
                        dot[hh] = fmaf(qb.x, kf[4], dot[hh]);
                        dot[hh] = fmaf(qb.y, kf[5], dot[hh]);
                        dot[hh] = fmaf(qb.z, kf[6], dot[hh]);
                        dot[hh] = fmaf(qb.w, kf[7], dot[hh]);
                    }
                }
            }
            float tot = 0.0f;
#pragma unroll
            for (uint32_t hh = 0u; hh < kQw4bScoreMaxHeads; ++hh) {
                if (hh < nh) {
                    tot = __fadd_rn(tot, fmaxf(dot[hh], 0.0f));
                }
            }
            scores[uint64_t(b) * p.score_stride + g] = tot / kQw4bSqrtQsaDim;
        }
    }
}

} // namespace stator::qwen4::detail

// =================================================================================================================
// Host launchers (stator::qwen4). Validation depends ONLY on batch_bucket and capture-time geometry, never on the
// live ctrl contents (the graph is captured once per bucket). Each launcher returns after cudaGetLastError().
// =================================================================================================================
namespace stator::qwen4 {

namespace {

Status bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, std::string("qw4_batch: ") + msg); }

Status cuda_fail(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

bool has(const BufferView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }

// Bytes of a [rows, row_stride] tensor whose last row is `width` elements of `elem` bytes.
uint64_t span_bytes(uint32_t rows, uint32_t row_stride, uint32_t width, uint32_t elem) {
    return (uint64_t(rows - 1u) * row_stride + width) * elem;
}

uint32_t or_dflt(uint32_t v, uint32_t d) { return v != 0u ? v : d; }

bool bucket_ok(const Qw4BatchCtrl* ctrl, uint32_t bucket) {
    return ctrl != nullptr && bucket >= 1u && bucket <= kMaxBatchDecode && batch_bucket_of(bucket) == bucket;
}

Status finish(const char* name) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, name);
}

cudaStream_t raw_of(CudaStream& s) { return static_cast<cudaStream_t>(s.raw_stream()); }

bool env_value_disables(const char* v) noexcept {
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

template <typename F>
void probe_local_bytes(F* fn, uint32_t* mx, uint32_t* cnt, Status* first_err) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        if (first_err->ok()) {
            *first_err = cuda_fail(e, "cudaFuncGetAttributes");
        }
        (void)cudaGetLastError();
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    if (lb > *mx) {
        *mx = lb;
    }
    ++(*cnt);
}

// v0.20 LOCAL / REG probe (max over kernels; first error kept).
template <typename F>
void probe_attrs(F* fn, uint32_t* mx_local, uint32_t* mx_regs, uint32_t* cnt, Status* first_err) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        if (first_err->ok()) {
            *first_err = cuda_fail(e, "cudaFuncGetAttributes");
        }
        (void)cudaGetLastError();
        return;
    }
    const uint32_t lb   = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    const uint32_t regs = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
    if (lb > *mx_local) {
        *mx_local = lb;
    }
    if (regs > *mx_regs) {
        *mx_regs = regs;
    }
    ++(*cnt);
}

// v0.20 host-side launch counters (test observability only: prove which path ran and that the live rollback switches
// it; relaxed, never read on the hot path).
std::atomic<uint64_t> g_v20_attn_v2_launches{0u};
std::atomic<uint64_t> g_v20_attn_vec256_launches{0u};
std::atomic<uint64_t> g_v20_score_v2_launches{0u};
std::atomic<uint64_t> g_v20_score_v1_launches{0u};

} // namespace

Qw4BatchV20Counters qw4_batch_v20_counters_for_test() noexcept {
    Qw4BatchV20Counters c{};
    c.attn_v2     = g_v20_attn_v2_launches.load(std::memory_order_relaxed);
    c.attn_vec256 = g_v20_attn_vec256_launches.load(std::memory_order_relaxed);
    c.score_v2    = g_v20_score_v2_launches.load(std::memory_order_relaxed);
    c.score_v1    = g_v20_score_v1_launches.load(std::memory_order_relaxed);
    return c;
}

// Test-only probe: cudaFuncGetAttributes of the v0.20 batch kernels {attn_vec256 (16-stream), attn_v2, score_v2}.
Status qw4_batch_v20_func_attrs_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* n_kernels) {
    if (max_local == nullptr || max_regs == nullptr || n_kernels == nullptr) {
        return bad("qw4_batch_v20_func_attrs_for_test: null output");
    }
    *max_local = 0u;
    *max_regs  = 0u;
    *n_kernels = 0u;
    Status err = Status::Ok();
    probe_attrs(detail::qw4_batch_attn_decode_vec256, max_local, max_regs, n_kernels, &err);
    probe_attrs(detail::qw4_batch_attn_decode_v2, max_local, max_regs, n_kernels, &err);
    probe_attrs(detail::qw4_batch_qsa_score_v2, max_local, max_regs, n_kernels, &err);
    return err;
}

Status qw4_batch_ple_conv(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchPleConvArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("ple_conv: bad ctrl / batch_bucket");
    const uint32_t C = a.channels, B = a.batch_bucket;
    if (C == 0u) return bad("ple_conv: channels must be > 0");
    const uint32_t gns = or_dflt(a.gn_stride, C), gs = or_dflt(a.g_stride, C);
    const uint32_t xs = or_dflt(a.x_stride, C), ps = or_dflt(a.ple_stride, C);
    if (!has(a.gn, span_bytes(B, gns, C, 2)) || !has(a.g, span_bytes(B, gs, C, 2)) ||
        !has(a.x, span_bytes(B, xs, C, 2)) || !has(a.w, uint64_t(C) * 8u)) {
        return bad("ple_conv: view too small");
    }
    if (a.write_ple && !has(a.ple_out, span_bytes(B, ps, C, 2))) return bad("ple_conv: ple_out too small");
    const Qw4PleConvParams p{1u, C, gns, gs, xs, a.write_ple ? 1u : 0u, ps, 0u};
    detail::qw4_batch_ple_conv<<<dim3(detail::qw4_ceil_div(C, 256u), B), dim3(256), 0, raw_of(s)>>>(
        a.gn.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint16_t>(), a.g.dev_ptr<const uint16_t>(),
        a.x.dev_ptr<uint16_t>(), a.write_ple ? a.ple_out.dev_ptr<uint16_t>() : nullptr, ctrl, p);
    return finish("qw4_batch_ple_conv");
}

Status qw4_batch_gdn_conv(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchGdnConvArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("gdn_conv: bad ctrl / batch_bucket");
    const uint32_t C = a.channels, B = a.batch_bucket;
    if (C == 0u) return bad("gdn_conv: channels must be > 0");
    const uint32_t xs = or_dflt(a.x_stride, C), ys = or_dflt(a.y_stride, C);
    if (!has(a.mixed, span_bytes(B, xs, C, 2)) || !has(a.y, span_bytes(B, ys, C, 2)) || !has(a.w, uint64_t(C) * 8u)) {
        return bad("gdn_conv: view too small");
    }
    const Qw4GdnConvParams p{1u, C, xs, ys, 0u, 0u, 0u, 0u};
    detail::qw4_batch_gdn_conv<<<dim3(detail::qw4_ceil_div(C, 256u), B), dim3(256), 0, raw_of(s)>>>(
        a.mixed.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint16_t>(), a.y.dev_ptr<uint16_t>(), ctrl, p,
        a.gdn_layer_idx);
    return finish("qw4_batch_gdn_conv");
}

Status qw4_batch_gdn_recurrent(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchGdnRecurrentArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("gdn_recurrent: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.hv == 0u || a.hk == 0u || a.hv < a.hk || (a.hv % a.hk) != 0u || a.hv > 65535u) {
        return bad("gdn_recurrent: hv must be a positive multiple of hk");
    }
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_dflt(a.qkv_stride, width), bs = or_dflt(a.beta_stride, a.hv);
    const uint32_t gs = or_dflt(a.g_stride, a.hv), os = or_dflt(a.out_stride, a.hv * QW4_GDN_DV);
    if (!has(a.qkv, span_bytes(B, qs, width, 2)) || !has(a.beta, span_bytes(B, bs, a.hv, 4)) ||
        !has(a.g, span_bytes(B, gs, a.hv, 4))) {
        return bad("gdn_recurrent: view too small");
    }
    if (a.write_out && !has(a.out, span_bytes(B, os, a.hv * QW4_GDN_DV, 2))) return bad("gdn_recurrent: out too small");
    const Qw4GdnParams p{1u, a.hv, a.hk, qs, a.write_out ? 1u : 0u, 0u, 0u, 0u};
    if (qw4_batch_env_flag_set("STATOR_NO_V11_GDN_FAST")) {
        detail::qw4_batch_gdn_recurrent<4u><<<dim3(2u, a.hv, B), dim3(128), 0, raw_of(s)>>>(
            a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.write_out ? a.out.dev_ptr<uint16_t>() : nullptr, ctrl, p, bs, gs, os, a.gdn_layer_idx);
    } else if (!env_value_disables(std::getenv("STATOR_NO_V13_BATCH_GDN_OCC"))) {
        detail::qw4_batch_gdn_recurrent_f4_occ<<<dim3(1u, a.hv, B), dim3(512), 0, raw_of(s)>>>(
            a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.write_out ? a.out.dev_ptr<uint16_t>() : nullptr, ctrl, p, bs, gs, os, a.gdn_layer_idx);
    } else if (B >= 4u && !qw4_batch_env_flag_set("STATOR_NO_V12_BATCH_GDN_F4")) {
        detail::qw4_batch_gdn_recurrent_f4<<<dim3(1u, a.hv, B), dim3(256), 0, raw_of(s)>>>(
            a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.write_out ? a.out.dev_ptr<uint16_t>() : nullptr, ctrl, p, bs, gs, os, a.gdn_layer_idx);
    } else {
        detail::qw4_batch_gdn_recurrent<8u><<<dim3(2u, a.hv, B), dim3(256), 0, raw_of(s)>>>(
            a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.write_out ? a.out.dev_ptr<uint16_t>() : nullptr, ctrl, p, bs, gs, os, a.gdn_layer_idx);
    }
    return finish("qw4_batch_gdn_recurrent");
}

// Test-only probe (v0.13.0 `LOCAL: 0` runtime check for batch GDN kernels).
Status qw4_batch_gdn_v13_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    if (max_local == nullptr || n_kernels == nullptr) {
        return bad("qw4_batch_gdn_v13_local_bytes_for_test: null output");
    }
    uint32_t mx  = 0u;
    uint32_t cnt = 0u;
    Status   err = Status::Ok();
    probe_local_bytes(detail::qw4_batch_gdn_recurrent_f4_occ, &mx, &cnt, &err);
    probe_local_bytes(detail::qw4_batch_gdn_recurrent_f4, &mx, &cnt, &err);
    probe_local_bytes(detail::qw4_batch_gdn_recurrent<8u>, &mx, &cnt, &err);
    probe_local_bytes(detail::qw4_batch_gdn_recurrent<4u>, &mx, &cnt, &err);
    *max_local = mx;
    *n_kernels = cnt;
    return err;
}

Status qw4_batch_rope64(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchRopeArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("rope64: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.heads == 0u || a.head_dim < QW4_ROT_DIM) return bad("rope64: bad shape");
    const uint32_t xhs = or_dflt(a.x_head_stride, a.head_dim), yhs = or_dflt(a.y_head_stride, a.head_dim);
    const uint32_t xrs = or_dflt(a.x_row_stride, a.heads * xhs), yrs = or_dflt(a.y_row_stride, a.heads * yhs);
    if (!has(a.x, span_bytes(B, xrs, 0u, 2) + span_bytes(a.heads, xhs, a.head_dim, 2)) ||
        !has(a.y, span_bytes(B, yrs, 0u, 2) + span_bytes(a.heads, yhs, a.head_dim, 2)) ||
        !has(a.inv_freq, QW4_ROT_PAIRS * 4u)) {
        return bad("rope64: view too small");
    }
    const Qw4RopeParams p{1u, a.heads, a.head_dim, xrs, xhs, yrs, yhs, 1u, 0u, 0u, 0u, 0u};
    detail::qw4_batch_rope64<<<dim3(a.heads, B), dim3(64), 0, raw_of(s)>>>(
        a.x.dev_ptr<const uint16_t>(), a.inv_freq.dev_ptr<const float>(), a.y.dev_ptr<uint16_t>(), ctrl, p);
    return finish("qw4_batch_rope64");
}

Status qw4_batch_kv_append(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchKvAppendArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("kv_append: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.hk == 0u || a.head_dim == 0u || a.page_tokens == 0u) return bad("kv_append: bad shape");
    const uint32_t w = a.hk * a.head_dim;
    const uint32_t ks = or_dflt(a.k_row_stride, w), vs = or_dflt(a.v_row_stride, w);
    if (!has(a.k, span_bytes(B, ks, w, 2)) || !has(a.v, span_bytes(B, vs, w, 2))) return bad("kv_append: k/v too small");
    if (!a.k_pool.valid() || !a.v_pool.valid()) return bad("kv_append: pools required");
    const Qw4KvAppendParams p{1u, 0u, a.hk, a.head_dim, a.page_tokens, ks, vs, 0u};
    const bool vec16 = ((a.head_dim & 7u) == 0u) && ((ks & 7u) == 0u) && ((vs & 7u) == 0u) &&
                       ((a.k.dev_addr & 15u) == 0u) && ((a.v.dev_addr & 15u) == 0u) &&
                       ((a.k_pool.dev_addr & 15u) == 0u) && ((a.v_pool.dev_addr & 15u) == 0u);
    if (vec16) {
        const uint32_t w8  = w >> 3;
        const uint32_t blk = (w8 <= 64u) ? 64u : 128u;
        detail::qw4_batch_kv_append_vec<<<dim3(detail::qw4_ceil_div(w8, blk), B), dim3(blk), 0, raw_of(s)>>>(
            a.k.dev_ptr<const uint16_t>(), a.v.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<uint16_t>(),
            a.v_pool.dev_ptr<uint16_t>(), ctrl, p);
    } else {
        detail::qw4_batch_kv_append<<<dim3(detail::qw4_ceil_div(w, 256u), B), dim3(256), 0, raw_of(s)>>>(
            a.k.dev_ptr<const uint16_t>(), a.v.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<uint16_t>(),
            a.v_pool.dev_ptr<uint16_t>(), ctrl, p);
    }
    return finish("qw4_batch_kv_append");
}

Status qw4_batch_qsa_compress(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaCompressArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("qsa_compress: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.full_layer_idx >= kMaxBatchFullLayers) return bad("qsa_compress: full_layer_idx out of range");
    const uint32_t ks = or_dflt(a.k_stride, QW4_QSA_DIM);
    if (!has(a.k_rows, span_bytes(B, ks, QW4_QSA_DIM, 2)) || !has(a.w_norm, QW4_QSA_DIM * 2u) ||
        !has(a.inv_freq, QW4_ROT_PAIRS * 4u)) {
        return bad("qsa_compress: view too small");
    }
    const Qw4QsaCompressParams p{0u, 1u, 0u, ks, a.eps, 0u, 0u, 0u};
    detail::qw4_batch_qsa_compress<<<dim3(B), dim3(QW4_QSA_DIM), 0, raw_of(s)>>>(
        a.k_rows.dev_ptr<const uint16_t>(), a.w_norm.dev_ptr<const uint16_t>(), a.inv_freq.dev_ptr<const float>(),
        ctrl, p, a.full_layer_idx);
    return finish("qw4_batch_qsa_compress");
}

Status qw4_batch_qsa_tail_commit(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaTailCommitArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("qsa_tail_commit: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.full_layer_idx >= kMaxBatchFullLayers) return bad("qsa_tail_commit: full_layer_idx out of range");
    const uint32_t ks = or_dflt(a.k_stride, QW4_QSA_DIM);
    if (!has(a.k_rows, span_bytes(B, ks, QW4_QSA_DIM, 2))) return bad("qsa_tail_commit: k_rows too small");
    const Qw4QsaTailParams p{0u, 1u, ks, 0u};
    detail::qw4_batch_qsa_tail_commit<<<dim3(B), dim3(QW4_QSA_DIM), 0, raw_of(s)>>>(
        a.k_rows.dev_ptr<const uint16_t>(), ctrl, p, a.full_layer_idx);
    return finish("qw4_batch_qsa_tail_commit");
}

Status qw4_batch_qsa_score(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaScoreArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("qsa_score: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.full_layer_idx >= kMaxBatchFullLayers || a.n_heads == 0u || a.score_stride == 0u) {
        return bad("qsa_score: bad shape (score_stride must be > 0)");
    }
    const uint32_t qrs = or_dflt(a.q_row_stride, a.n_heads * a.q_head_stride);
    if (!has(a.q, span_bytes(B, qrs, 0u, 2) + span_bytes(a.n_heads, a.q_head_stride, QW4_QSA_DIM, 2)) ||
        !has(a.scores, span_bytes(B, a.score_stride, a.score_stride, 4))) {
        return bad("qsa_score: view too small");
    }
    const Qw4QsaScoreParams p{1u, 0u, a.n_heads, qrs, a.q_head_stride, a.score_stride, 0u, 0u};
    // v0.20 SMEM-tiled uint4 kernel (0-bit identical, same write set); STATOR_NO_V20_BATCH_DECODE_V2=1 => v0.3 kernel.
    if (qw4_batch_decode_v2_enabled() && a.n_heads <= detail::kQw4bScoreMaxHeads) {
        const uint32_t tiles = detail::qw4_ceil_div(a.score_stride, detail::kQw4bScoreTile);
        detail::qw4_batch_qsa_score_v2<<<dim3(std::min(tiles, detail::kQw4bScoreMaxGrid), B),
                                         dim3(detail::kQw4bScoreTile), 0, raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.scores.dev_ptr<float>(), ctrl, p, a.full_layer_idx);
        g_v20_score_v2_launches.fetch_add(1u, std::memory_order_relaxed);
    } else {
        detail::qw4_batch_qsa_score<<<dim3(detail::qw4_ceil_div(a.score_stride, 256u), B), dim3(256), 0, raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.scores.dev_ptr<float>(), ctrl, p, a.full_layer_idx);
        g_v20_score_v1_launches.fetch_add(1u, std::memory_order_relaxed);
    }
    return finish("qw4_batch_qsa_score");
}

Status qw4_batch_qsa_topk(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaTopkArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("qsa_topk: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.budget_groups == 0u || a.score_stride == 0u) return bad("qsa_topk: budget / score_stride must be > 0");
    const uint32_t sls = or_dflt(a.sel_stride, a.budget_groups);
    if (sls < a.budget_groups) return bad("qsa_topk: sel_stride smaller than budget_groups");
    if (!has(a.scores, span_bytes(B, a.score_stride, a.score_stride, 4)) || !has(a.sel, uint64_t(B) * sls * 4u) ||
        !has(a.sel_count, uint64_t(B) * 4u)) {
        return bad("qsa_topk: view too small");
    }
    const Qw4QsaTopkParams p{1u, 0u, a.budget_groups, a.score_stride, sls, 0u, 0u, 0u};
    detail::qw4_batch_qsa_topk<<<dim3(B), dim3(1024), 0, raw_of(s)>>>(
        a.scores.dev_ptr<const float>(), a.sel.dev_ptr<int32_t>(), a.sel_count.dev_ptr<uint32_t>(), ctrl, p);
    return finish("qw4_batch_qsa_topk");
}

Status qw4_batch_attn_decode(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchAttnDecodeArgs& a) {
    if (!bucket_ok(ctrl, a.batch_bucket)) return bad("attn_decode: bad ctrl / batch_bucket");
    const uint32_t B = a.batch_bucket;
    if (a.heads == 0u || a.hk == 0u || (a.heads % a.hk) != 0u) return bad("attn_decode: bad head geometry");
    if (a.head_dim < 32u || a.head_dim > QW4_ATTN_MAX_HEAD_DIM || (a.head_dim % 32u) != 0u || a.page_tokens == 0u) {
        return bad("attn_decode: head_dim must be a multiple of 32 in [32, 256]");
    }
    const uint32_t qhs = or_dflt(a.q_head_stride, a.head_dim), ghs = or_dflt(a.g_head_stride, a.head_dim);
    const uint32_t ohs = or_dflt(a.o_head_stride, a.head_dim);
    const uint32_t qrs = or_dflt(a.q_row_stride, a.heads * qhs), grs = or_dflt(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_dflt(a.o_row_stride, a.heads * ohs);
    if (!has(a.q, span_bytes(B, qrs, 0u, 2) + span_bytes(a.heads, qhs, a.head_dim, 2)) ||
        !has(a.gate, span_bytes(B, grs, 0u, 2) + span_bytes(a.heads, ghs, a.head_dim, 2)) ||
        !has(a.out, span_bytes(B, ors, 0u, 2) + span_bytes(a.heads, ohs, a.head_dim, 2))) {
        return bad("attn_decode: q / gate / out view too small");
    }
    if (!a.k_pool.valid() || !a.v_pool.valid()) return bad("attn_decode: pools required");
    // The sparse sequences of a mixed batch read sel / sel_count; require them to cover the bucket.
    if (!has(a.sel, uint64_t(B) * a.sel_stride * 4u) || !has(a.sel_count, uint64_t(B) * 4u)) {
        return bad("attn_decode: sel / sel_count views required (cover batch_bucket rows)");
    }
    Qw4AttnParams p{};
    p.rows          = 1u;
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
    p.sel_stride    = a.sel_stride;
    p.scale         = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    // Same vec256 gate as qw4_attn_decode_ctrl (c = 1 graph decode), so a sequence takes the bitwise-equivalent
    // kernel family on both paths: 16-stream vec256 / v2 for head_dim 256 + 16 B alignment, else the 8-warp kernel.
    const bool vec256 = (a.head_dim == 256u) && ((a.q.dev_addr & 15u) == 0u) && ((qrs & 7u) == 0u) &&
                        ((qhs & 7u) == 0u) && ((a.k_pool.dev_addr & 15u) == 0u) && ((a.v_pool.dev_addr & 15u) == 0u);
    // v0.20 GQA-pair cp.async kernel (bitwise == vec256); STATOR_NO_V20_BATCH_DECODE_V2=1 => vec256.
    const bool v2 = vec256 && ((a.heads / a.hk) % detail::kQw4bV2Heads) == 0u && qw4_batch_decode_v2_enabled();
    if (v2) {
        detail::qw4_batch_attn_decode_v2<<<dim3(a.heads / detail::kQw4bV2Heads, B), dim3(detail::kQw4bV2Threads), 0,
                                           raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
            a.v_pool.dev_ptr<const uint16_t>(), a.sel.dev_ptr<const int32_t>(), a.sel_count.dev_ptr<const uint32_t>(),
            a.out.dev_ptr<uint16_t>(), ctrl, p);
        g_v20_attn_v2_launches.fetch_add(1u, std::memory_order_relaxed);
    } else if (vec256) {
        detail::qw4_batch_attn_decode_vec256<<<dim3(a.heads, B), dim3(32u * detail::kQw4bAttnStreams), 0,
                                               raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
            a.v_pool.dev_ptr<const uint16_t>(), a.sel.dev_ptr<const int32_t>(), a.sel_count.dev_ptr<const uint32_t>(),
            a.out.dev_ptr<uint16_t>(), ctrl, p);
        g_v20_attn_vec256_launches.fetch_add(1u, std::memory_order_relaxed);
    } else {
        detail::qw4_batch_attn_decode<<<dim3(a.heads, B), dim3(256), 0, raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
            a.v_pool.dev_ptr<const uint16_t>(), a.sel.dev_ptr<const int32_t>(), a.sel_count.dev_ptr<const uint32_t>(),
            a.out.dev_ptr<uint16_t>(), ctrl, p);
    }
    return finish("qw4_batch_attn_decode");
}

} // namespace stator::qwen4
