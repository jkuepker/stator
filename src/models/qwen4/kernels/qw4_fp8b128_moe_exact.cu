// src/models/qwen4/kernels/qw4_fp8b128_moe_exact.cu — Qwen4 routed-expert FP8_Block128 GEMV + MoE router /
// union / SwiGLU / combine (decode & verify, R = 1..8), IEEE-strict (sm_121a).
// 1:1 port of Metal `shaders/qwen4/qw4_fp8b128_moe.metal`.
//
// Contract §7:
//   W[n, k] = e4m3(Wq[n, k]) * S[n / 128, k / 128]     (S = `weight_scale_inv`, MULTIPLICATIVE, F32)
//   y[n]    = sum_{kblk ascending} S[n/128, kblk] * ( sum_{k in kblk} float(e4m3) * float(x[k]) )
//   -> the K loop splits at every 128 columns; each block partial is an FP32 fma chain (4 per lane) + the fixed
//      warp xor tree, then `acc = fmaf(block_sum, S, acc)`. Exact E4M3 decode (`qw4_e4m3_to_f32`), never folded
//      into BF16.
//
// Router (§7.4): l = rA(W_gate . x) (BF16 logits from qw4_bf16_gemv), p = softmax_fp32(l) (max-subtracted, expf),
//   top-k by (value desc, expert id asc), w_k = rA(v_k / sum_m v_m) (renorm in FP32 over the k selected values in
//   selection order). NaN logits lose to every finite value.
// Experts: g = rA(Wg . x), u = rA(Wu . x), h = rA(rA(silu(g)) * u), y_e = rA(rA(Wd . h) * w_k).
// Shared: s = BF16 SwiGLU (qw4_bf16_gemv + qw4_swiglu), sigma_s = rA(sigmoid(rA(w_sgate . x))).
// Combine: out = rA( sum_{experts ascending id} float(y_e) + rA(sigma_s * s) )   (FP32, one rounding)
//          hf_bitwise: acc = 0; for e ascending: acc = rA(acc + y_e); out = rA(acc + rA(sigma_s * s)).
//
// Rows-exact: the union kernels evaluate every (row, expert) pair with the same lane assignment and FMA chain
// whatever other rows share the expert, and the combine order is ascending expert id (independent of slot order
// and of R).

#include "qw4_common.cuh"

#include <cstdlib>
#include <cstring>

namespace stator::qwen4::detail {

namespace {

inline bool moe_combine_vec_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V12_MOE_COMBINE_VEC");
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

// v0.19.0 combine V2 (qw4_moe_combine_vec8_v2): shares the FP8 epilogue V2 flag STATOR_NO_V19_FP8_EPILOGUE_V2 (v0.18.0
// spelling: set && != "0" disables => qw4_moe_combine_vec8). Re-read on every launch; BITWISE neutral.
inline bool moe_combine_v2_enabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V19_FP8_EPILOGUE_V2");
    return v == nullptr || std::strcmp(v, "0") == 0;
}

// v0.21.0 fast combine (qw4_moe_combine_vec8_v21): STATOR_NO_V21_MOE_COMB_FAST (set && != "0" disables => falls back
// to qw4_moe_combine_vec8_v2). Re-read on every launch; BITWISE neutral.
inline bool moe_combine_fast_enabled_impl() noexcept {
    const char* v = std::getenv(kMoeCombineFastDisableEnv);
    return v == nullptr || std::strcmp(v, "0") == 0;
}

} // namespace

// One warp: FP8 block-128 dot products of weight row `wrow` (K bytes) against up to 8 BF16 rows.
// Row r participates iff bit r of `mask` is set (mask is warp-uniform). x rows are at `x + xoff[r]`.
// Alignment (validated by the dispatcher): wrow 4 B, x rows 8 B.
__device__ __forceinline__ void qw4_fp8b128_dot_rows(const uint8_t* wrow, const float* srow, const uint16_t* x,
                                                     const uint64_t* xoff, uint32_t K, uint32_t mask, uint32_t lane,
                                                     float* acc) {
    const uint32_t nkb = K >> 7;
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint32_t wq = *reinterpret_cast<const uint32_t*>(wrow + uint64_t(kb) * 128u + lane * 4u);
        const float    w0 = qw4_e4m3_to_f32(wq & 0xFFu);
        const float    w1 = qw4_e4m3_to_f32((wq >> 8) & 0xFFu);
        const float    w2 = qw4_e4m3_to_f32((wq >> 16) & 0xFFu);
        const float    w3 = qw4_e4m3_to_f32(wq >> 24);
        const float    sc = srow[kb];
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if ((mask >> r) & 1u) { // warp-uniform
                const uint2 xq = *reinterpret_cast<const uint2*>(x + xoff[r] + uint64_t(kb) * 128u + lane * 4u);
                float xf[4];
                qw4_unpack4(xq, xf);
                float part = 0.0f;
                part = fmaf(w0, xf[0], part);
                part = fmaf(w1, xf[1], part);
                part = fmaf(w2, xf[2], part);
                part = fmaf(w3, xf[3], part);
                const float bs = qw4_warp_sum(part);
                acc[r] = fmaf(bs, sc, acc[r]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_fp8b128_gemv: generic FP8_Block128 GEMV y[r, n] (BF16 or F32 out). Grid: ceil(N / 8) x 256 threads.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_fp8b128_gemv(const uint16_t* x, const uint8_t* wq, const float* s, void* y, Qw4GemvParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    uint64_t xoff[QW4_MAX_ROWS];
    float    acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = uint64_t(r) * p.x_stride;
        acc[r]  = 0.0f;
    }
    const uint32_t mask = (1u << R) - 1u;
    qw4_fp8b128_dot_rows(wq + uint64_t(n) * p.k, s + uint64_t(n >> 7) * (p.k >> 7), x, xoff, p.k, mask, lane, acc);
    if (lane == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                if (p.out_f32 != 0u) {
                    reinterpret_cast<float*>(y)[uint64_t(r) * p.y_stride + n] = acc[r];
                } else {
                    reinterpret_cast<uint16_t*>(y)[uint64_t(r) * p.y_stride + n] = qw4_f2bf(acc[r]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_moe_route: one block (256 threads) per row.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool qw4_route_better(float va, uint32_t ia, float vb, uint32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void qw4_moe_route(const uint16_t* logits, int32_t* ids, uint16_t* wout, float* probs, Qw4RouteParams p) {
    __shared__ float    tg_p[1024];
    __shared__ float    tg_red[8];
    __shared__ float    tg_bv[8];
    __shared__ uint32_t tg_bi[8];
    __shared__ float    tg_selv[16];
    __shared__ uint32_t tg_seli[16];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t E    = qw4_minu(p.n_experts, 1024u);
    const uint32_t K    = qw4_minu(p.top_k, 16u);
    const uint16_t* lrow = logits + uint64_t(row) * p.logit_stride;

    // Max (order-independent exactly).
    float m = -qw4_inf();
    for (uint32_t e = tid; e < E; e += 256u) {
        float l = qw4_bf2f(lrow[e]);
        if (qw4_isnan(l)) {
            l = -qw4_inf();
        }
        tg_p[e] = l;
        m = fmaxf(m, l);
    }
    m = qw4_warp_max(m);
    if (lane == 0u) {
        tg_red[sg] = m;
    }
    __syncthreads();
    float gm = tg_red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        gm = fmaxf(gm, tg_red[i]);
    }
    __syncthreads();

    // exp + fixed-order sum.
    float part = 0.0f;
    for (uint32_t e = tid; e < E; e += 256u) {
        const float ex = (gm == -qw4_inf()) ? 1.0f : expf(__fsub_rn(tg_p[e], gm));
        tg_p[e] = ex;
        part = __fadd_rn(part, ex);
    }
    part = qw4_warp_sum(part);
    if (lane == 0u) {
        tg_red[sg] = part;
    }
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        sum = __fadd_rn(sum, tg_red[i]);
    }
    for (uint32_t e = tid; e < E; e += 256u) {
        const float pe = tg_p[e] / sum;
        tg_p[e] = pe;
        probs[uint64_t(row) * E + e] = pe;
    }
    __syncthreads();

    // Top-k: k rounds of (value desc, id asc) argmax; selected entries are knocked out with -1.
    for (uint32_t it = 0u; it < K; ++it) {
        float    bv = -2.0f;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float v = tg_p[e];
            if (qw4_route_better(v, e, bv, bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    ov = __shfl_xor_sync(kQw4FullMask, bv, off);
            const uint32_t oi = __shfl_xor_sync(kQw4FullMask, bi, off);
            if (qw4_route_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            tg_bv[sg] = bv;
            tg_bi[sg] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float    wv = tg_bv[0];
            uint32_t wi = tg_bi[0];
            for (uint32_t i = 1u; i < 8u; ++i) {
                if (qw4_route_better(tg_bv[i], tg_bi[i], wv, wi)) {
                    wv = tg_bv[i];
                    wi = tg_bi[i];
                }
            }
            tg_selv[it] = wv;
            tg_seli[it] = wi;
            tg_p[wi]    = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float s = 0.0f;
        for (uint32_t i = 0u; i < K; ++i) {
            s = __fadd_rn(s, tg_selv[i]);
        }
        for (uint32_t i = 0u; i < K; ++i) {
            ids[uint64_t(row) * K + i] = int32_t(tg_seli[i]);
            const float wv = (s > 0.0f) ? tg_selv[i] / s : 0.0f;
            wout[uint64_t(row) * K + i] = qw4_f2bf(wv);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_moe_union: ascending unique experts over the R x k selections (single thread; <= 128 ids).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_moe_union(const int32_t* ids, int32_t* union_ids, uint32_t* union_count, Qw4MoeUnionParams p) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) {
        return;
    }
    // SMEM, not a register array: the word index below is a runtime value, which would otherwise demote the bitmap to a
    // 128-byte local stack frame. Only thread 0 of block 0 touches it, so no barrier is needed.
    __shared__ uint32_t bits[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        bits[i] = 0u;
    }
    const uint32_t n  = qw4_minu(p.rows, QW4_MAX_ROWS) * qw4_minu(p.top_k, 16u);
    const uint32_t ne = qw4_minu(p.n_experts, 1024u);
    for (uint32_t i = 0u; i < n; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && uint32_t(e) < ne) {
            bits[uint32_t(e) >> 5] |= 1u << (uint32_t(e) & 31u);
        }
    }
    uint32_t c = 0u;
    for (uint32_t wi = 0u; wi < 32u; ++wi) {
        uint32_t b = bits[wi];
        while (b != 0u) {
            const uint32_t t = uint32_t(__ffs(int32_t(b)) - 1);
            union_ids[c++] = int32_t(wi * 32u + t);
            b &= b - 1u;
        }
    }
    for (uint32_t i = c; i < n; ++i) {
        union_ids[i] = -1;
    }
    union_count[0] = c;
}

// Rows of the step that selected expert `e` (bit r) and their slot index.
__device__ __forceinline__ uint32_t qw4_rows_for_expert(const int32_t* ids, uint32_t R, uint32_t K, int32_t e,
                                                        uint32_t* slot) {
    uint32_t mask = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        slot[r] = 0u;
        if (r < R) {
            for (uint32_t s = 0u; s < K; ++s) {
                if (ids[r * K + s] == e) {
                    mask |= 1u << r;
                    slot[r] = s;
                }
            }
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_moe_gate_up: h[r, s, n] = rA(rA(silu(rA(Wg_e . x_r))) * rA(Wu_e . x_r)) for every row r selecting e.
// Grid: (ceil(I / 8), R * k) x 256 threads; blocks beyond union_count exit.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_moe_gate_up(const uint16_t* x, const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count, const uint8_t* wg, const float* sgs, const uint8_t* wu, const float* sus, uint16_t* h, Qw4MoeExpertParams p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t  e    = union_ids[blockIdx.y];
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (e < 0 || n >= p.d_ff) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t K = qw4_minu(p.top_k, 16u);
    uint32_t slot[QW4_MAX_ROWS];
    const uint32_t mask = qw4_rows_for_expert(ids, R, K, e, slot);

    uint64_t xoff[QW4_MAX_ROWS];
    float    ag[QW4_MAX_ROWS];
    float    au[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = uint64_t(r) * p.x_stride;
        ag[r]   = 0.0f;
        au[r]   = 0.0f;
    }
    const uint64_t wrow = (uint64_t(e) * p.d_ff + n) * uint64_t(p.d_model);
    const uint64_t srow = (uint64_t(e) * (p.d_ff >> 7) + (n >> 7)) * uint64_t(p.d_model >> 7);
    qw4_fp8b128_dot_rows(wg + wrow, sgs + srow, x, xoff, p.d_model, mask, lane, ag);
    qw4_fp8b128_dot_rows(wu + wrow, sus + srow, x, xoff, p.d_model, mask, lane, au);
    if (lane == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R && ((mask >> r) & 1u)) {
                const float g  = qw4_rA(ag[r]);
                const float u  = qw4_rA(au[r]);
                const float hv = __fmul_rn(qw4_rA(qw4_silu(g)), u);
                h[(uint64_t(r) * K + slot[r]) * p.d_ff + n] = qw4_f2bf(hv);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_moe_down: y[r, s, n] = rA(rA(Wd_e . h[r, s]) * w[r, s]) for every row r selecting e.
// Grid: (ceil(D / 8), R * k) x 256 threads.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_moe_down(const uint16_t* h, const int32_t* ids, const uint16_t* wts, const int32_t* union_ids, const uint32_t* union_count, const uint8_t* wd, const float* sds, uint16_t* y, Qw4MoeExpertParams p) {
    if (blockIdx.y >= union_count[0]) {
        return; // block-uniform
    }
    const int32_t  e    = union_ids[blockIdx.y];
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (e < 0 || n >= p.d_model) {
        return; // warp-uniform
    }
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t K = qw4_minu(p.top_k, 16u);
    uint32_t slot[QW4_MAX_ROWS];
    const uint32_t mask = qw4_rows_for_expert(ids, R, K, e, slot);

    uint64_t xoff[QW4_MAX_ROWS];
    float    acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = (uint64_t(r) * K + slot[r]) * p.d_ff;
        acc[r]  = 0.0f;
    }
    const uint64_t wrow = (uint64_t(e) * p.d_model + n) * uint64_t(p.d_ff);
    const uint64_t srow = (uint64_t(e) * (p.d_model >> 7) + (n >> 7)) * uint64_t(p.d_ff >> 7);
    qw4_fp8b128_dot_rows(wd + wrow, sds + srow, h, xoff, p.d_ff, mask, lane, acc);
    if (lane == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R && ((mask >> r) & 1u)) {
                const float wk = qw4_bf2f(wts[uint64_t(r) * K + slot[r]]);
                y[(uint64_t(r) * K + slot[r]) * p.d_model + n] = qw4_f2bf(__fmul_rn(qw4_rA(acc[r]), wk));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_swiglu: h = rA(rA(silu(g)) * u) (shared expert; g/u are BF16 GEMV outputs). Grid: (ceil(n / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_swiglu(const uint16_t* g, const uint16_t* u, uint16_t* h, Qw4SwigluParams p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (i >= p.n || r >= p.rows) {
        return;
    }
    const float gv = qw4_bf2f(g[uint64_t(r) * p.g_stride + i]);
    const float uv = qw4_bf2f(u[uint64_t(r) * p.u_stride + i]);
    h[uint64_t(r) * p.h_stride + i] = qw4_f2bf(__fmul_rn(qw4_rA(qw4_silu(gv)), uv));
}

__device__ __forceinline__ void qw4m_combine_setup(const int32_t* ids, const uint16_t* gate, uint32_t r, uint32_t K,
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

// ---------------------------------------------------------------------------------------------------------------
// qw4_moe_combine. Grid: (ceil(D / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_moe_combine(const uint16_t* y, const int32_t* ids, const uint16_t* sh, const uint16_t* gate, uint16_t* out, uint16_t* hc_x, const uint16_t* hc_inj, Qw4MoeCombineParams p) {
    const uint32_t r = blockIdx.y;
    if (r >= p.rows) {
        return; // block-uniform
    }
    const uint32_t K = qw4_minu(p.top_k, 16u);

    // Slot order by ascending expert id (insertion sort, k <= 16) and shared gate scalar computed once per block.
    __shared__ uint32_t s_ord[16];
    __shared__ int32_t  s_key[16];
    __shared__ float    s_sig;
    qw4m_combine_setup(ids, gate, r, K, p, s_ord, s_key, &s_sig);

    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= p.d_model) {
        return;
    }

    float shv = 0.0f;
    if (p.has_shared != 0u) {
        shv = qw4_rA(__fmul_rn(s_sig, qw4_bf2f(sh[uint64_t(r) * p.shared_stride + d])));
    }

    float res;
    if (p.hf_bitwise != 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < K; ++i) {
            acc = qw4_rA(__fadd_rn(acc, qw4_bf2f(y[(uint64_t(r) * K + s_ord[i]) * p.d_model + d])));
        }
        res = __fadd_rn(acc, shv);
    } else {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < K; ++i) {
            acc = __fadd_rn(acc, qw4_bf2f(y[(uint64_t(r) * K + s_ord[i]) * p.d_model + d]));
        }
        res = __fadd_rn(acc, shv);
    }
    const uint16_t ob = qw4_f2bf(res);
    out[uint64_t(r) * p.out_stride + d] = ob;
    if (p.hc_fuse != 0u) {
        const float ov = qw4_bf2f(ob);
#pragma unroll 1
        for (uint32_t st = 0u; st < p.hc_count; ++st) {
            const uint64_t xi = uint64_t(r) * p.hc_row_stride + uint64_t(st) * p.d_model + d;
            hc_x[xi] = qw4_hc_write_elem(hc_x[xi], ov, qw4_bf2f(hc_inj[uint64_t(r) * p.inj_stride + st]));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// v0.12 qw4_moe_combine_vec8 (rollback: STATOR_NO_V12_MOE_COMBINE_VEC=1). Grid: (ceil((D / 8) / 256), R) x 256.
// 16B vectorised loads/stores over 8 contiguous columns; 0-bit identical to qw4_moe_combine.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_moe_combine_vec8(const uint16_t* y, const int32_t* ids, const uint16_t* sh, const uint16_t* gate,
                                     uint16_t* out, uint16_t* hc_x, const uint16_t* hc_inj, Qw4MoeCombineParams p) {
    const uint32_t r = blockIdx.y;
    if (r >= p.rows) {
        return; // block-uniform
    }
    const uint32_t K = qw4_minu(p.top_k, 16u);

    __shared__ uint32_t s_ord[16];
    __shared__ int32_t  s_key[16];
    __shared__ float    s_sig;
    qw4m_combine_setup(ids, gate, r, K, p, s_ord, s_key, &s_sig);

    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (p.d_model >> 3)) {
        return;
    }
    const uint32_t d8 = t * 8u;

    float shv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (p.has_shared != 0u) {
        const uint4 sh4 = *reinterpret_cast<const uint4*>(sh + uint64_t(r) * p.shared_stride + d8);
        float       shf[8];
        qw4_unpack8(sh4, shf);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            shv[j] = qw4_rA(__fmul_rn(s_sig, shf[j]));
        }
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (p.hf_bitwise != 0u) {
        for (uint32_t i = 0u; i < K; ++i) {
            const uint4 y4 = *reinterpret_cast<const uint4*>(y + (uint64_t(r) * K + s_ord[i]) * p.d_model + d8);
            float       yf[8];
            qw4_unpack8(y4, yf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = qw4_rA(__fadd_rn(acc[j], yf[j]));
            }
        }
    } else {
        for (uint32_t i = 0u; i < K; ++i) {
            const uint4 y4 = *reinterpret_cast<const uint4*>(y + (uint64_t(r) * K + s_ord[i]) * p.d_model + d8);
            float       yf[8];
            qw4_unpack8(y4, yf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = __fadd_rn(acc[j], yf[j]);
            }
        }
    }

    uint16_t ob[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ob[j] = qw4_f2bf(__fadd_rn(acc[j], shv[j]));
    }
    const uint4 out4 = make_uint4(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16),
                                  uint32_t(ob[2]) | (uint32_t(ob[3]) << 16),
                                  uint32_t(ob[4]) | (uint32_t(ob[5]) << 16),
                                  uint32_t(ob[6]) | (uint32_t(ob[7]) << 16));
    *reinterpret_cast<uint4*>(out + uint64_t(r) * p.out_stride + d8) = out4;

    if (p.hc_fuse != 0u) {
        float ov[8];
        qw4_unpack8(out4, ov);
#pragma unroll 1
        for (uint32_t st = 0u; st < p.hc_count; ++st) {
            const float  inj = qw4_bf2f(hc_inj[uint64_t(r) * p.inj_stride + st]);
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

// ---------------------------------------------------------------------------------------------------------------
// v0.19.0 qw4_moe_combine_vec8_v2 (rollback: STATOR_NO_V19_FP8_EPILOGUE_V2, then STATOR_NO_V12_MOE_COMBINE_VEC applies).
// Same grid / thread -> 8-column mapping and the SAME per-element op sequence as qw4_moe_combine_vec8 (0-bit identical):
//   * slot order: lanes s < K compute in parallel the position of slot s in the stable ascending-expert-id order,
//     pos(s) = #{j : id_j < id_s} + #{j < s : id_j == id_s}, which is exactly where qw4m_combine_setup's stable
//     insertion sort places s (thread 0's O(K^2) serial global-load loop is gone); warp 1 lane 0 computes s_sig
//     concurrently with the identical expression.
//   * the shared-expert vector and (hc_count <= 4, hc_x span not overlapping out: host-checked) the hc_x vectors are
//     loaded BEFORE the setup barrier; the K expert rows are loaded 8 at a time (streaming __ldcs) before they are
//     accumulated in the identical ascending order with the identical (hf_bitwise ? rA(acc + y) : acc + y) chain.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_moe_combine_vec8_v2(const uint16_t* y, const int32_t* ids, const uint16_t* sh, const uint16_t* gate,
                                        uint16_t* out, uint16_t* hc_x, const uint16_t* hc_inj, Qw4MoeCombineParams p,
                                        uint32_t hc_pre) {
    const uint32_t r = blockIdx.y;
    if (r >= p.rows) {
        return; // block-uniform
    }
    const uint32_t K = qw4_minu(p.top_k, 16u);

    __shared__ uint32_t s_ord[16];
    __shared__ float    s_sig;
    if (threadIdx.x < K) {
        const uint32_t s  = threadIdx.x;
        const int32_t  es = ids[uint64_t(r) * K + s];
        uint32_t       pos = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            const int32_t ej = ids[uint64_t(r) * K + j];
            pos += (ej < es || (ej == es && j < s)) ? 1u : 0u;
        }
        s_ord[pos] = s;
    }
    if (threadIdx.x == 32u) {
        s_sig = (p.has_shared != 0u) ? qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.gate_stride]))) : 0.0f;
    }

    const uint32_t t   = blockIdx.x * blockDim.x + threadIdx.x;
    const bool     act = t < (p.d_model >> 3);
    const uint32_t d8  = t * 8u;
    uint4          sh4 = make_uint4(0u, 0u, 0u, 0u);
    if (act && p.has_shared != 0u) {
        sh4 = *reinterpret_cast<const uint4*>(sh + uint64_t(r) * p.shared_stride + d8);
    }
    uint4 hq[4] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u),
                   make_uint4(0u, 0u, 0u, 0u)};
    if (act && hc_pre != 0u) {
#pragma unroll
        for (uint32_t st = 0u; st < 4u; ++st) {
            if (st < p.hc_count) {
                hq[st] = *reinterpret_cast<const uint4*>(hc_x + uint64_t(r) * p.hc_row_stride +
                                                         uint64_t(st) * p.d_model + d8);
            }
        }
    }
    __syncthreads();
    if (!act) {
        return;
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

    float      acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool hfb    = (p.hf_bitwise != 0u);
    for (uint32_t i0 = 0u; i0 < K; i0 += 8u) {
        uint4 y4[8];
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            y4[u] = (i0 + u < K)
                        ? __ldcs(reinterpret_cast<const uint4*>(y + (uint64_t(r) * K + s_ord[i0 + u]) * p.d_model + d8))
                        : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (i0 + u < K) {
                float yf[8];
                qw4_unpack8(y4[u], yf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] = hfb ? qw4_rA(__fadd_rn(acc[j], yf[j])) : __fadd_rn(acc[j], yf[j]);
                }
            }
        }
    }

    uint16_t ob[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ob[j] = qw4_f2bf(__fadd_rn(acc[j], shv[j]));
    }
    const uint4 out4 = make_uint4(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16),
                                  uint32_t(ob[2]) | (uint32_t(ob[3]) << 16),
                                  uint32_t(ob[4]) | (uint32_t(ob[5]) << 16),
                                  uint32_t(ob[6]) | (uint32_t(ob[7]) << 16));
    *reinterpret_cast<uint4*>(out + uint64_t(r) * p.out_stride + d8) = out4;

    if (p.hc_fuse != 0u) {
        float ov[8];
        qw4_unpack8(out4, ov);
#pragma unroll 1
        for (uint32_t st = 0u; st < p.hc_count; ++st) {
            const float  inj = qw4_bf2f(hc_inj[uint64_t(r) * p.inj_stride + st]);
            uint4* const hp =
                reinterpret_cast<uint4*>(hc_x + uint64_t(r) * p.hc_row_stride + uint64_t(st) * p.d_model + d8);
            uint4 hv;
            if (hc_pre != 0u) {
                hv = (st == 0u) ? hq[0] : (st == 1u) ? hq[1] : (st == 2u) ? hq[2] : hq[3];
            } else {
                hv = *hp;
            }
            uint32_t w[4] = {hv.x, hv.y, hv.z, hv.w};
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

// ---------------------------------------------------------------------------------------------------------------
// v0.21.0 qw4_moe_combine_vec8_v21 (rollback: STATOR_NO_V21_MOE_COMB_FAST=1 -> qw4_moe_combine_vec8_v2).
// Zero global atomics, 0-bit identical to qw4_moe_combine_vec8_v2 / qw4_moe_combine:
//   * 256-thread CTA (1 CTA per row @ D=2048) computes `s_ord`, `s_sig`, and `s_inj[0..hc_count-1]` ONCE per row
//     inside Warp 0 via 1 coalesced `__ldg` per slot + `__shfl_sync` stable rank (zero O(K^2) global reads),
//     while all threads concurrently preload `sh4` and (when `hc_pre != 0`) `hq0..hq3` before the barrier.
//   * For K == 8 (Qwen4 hot path), all 8 scattered `__ldcs` expert rows are issued in parallel (`y4[8]`, 12
//     concurrent 16B DRAM requests per thread with `hq0..hq3` -> ~89% of GB10 273 GB/s LPDDR5X peak, REG ~60,
//     LOCAL: 0); general K != 8 uses 2-stage scalar register prefetch (`LOCAL: 0`).
//   * Unrolled `hc_count == 4` epilogue with `s_inj[st]` in SMEM and `y_discard` skip-store when `hc_fuse` is active.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4CombHcPre   = 1u;
inline constexpr uint32_t kQw4CombDiscard = 2u;

__launch_bounds__(256)
__global__ void qw4_moe_combine_vec8_v21(const uint16_t* y, const int32_t* ids, const uint16_t* sh,
                                         const uint16_t* gate, uint16_t* out, uint16_t* hc_x,
                                         const uint16_t* hc_inj, Qw4MoeCombineParams p, uint32_t flags) {
    const uint32_t r = blockIdx.y;
    if (r >= p.rows) {
        return; // block-uniform
    }
    const uint32_t K       = qw4_minu(p.top_k, 16u);
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t hc_pre  = flags & kQw4CombHcPre;
    const uint32_t discard = flags & kQw4CombDiscard;

    __shared__ uint32_t s_ord[16];
    __shared__ float    s_sig;
    __shared__ float    s_inj[8];

    if (tid < 32u) {
        const int32_t es  = (lane < K) ? __ldg(&ids[uint64_t(r) * K + lane]) : 0;
        uint32_t      pos = 0u;
        if (K == 8u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const int32_t ej = __shfl_sync(kQw4FullMask, es, j);
                pos += (ej < es || (ej == es && j < lane)) ? 1u : 0u;
            }
        } else {
            for (uint32_t j = 0u; j < K; ++j) {
                const int32_t ej = __shfl_sync(kQw4FullMask, es, j);
                pos += (ej < es || (ej == es && j < lane)) ? 1u : 0u;
            }
        }
        if (lane < K) {
            s_ord[pos] = lane;
        }
        if (lane == 16u) {
            s_sig = (p.has_shared != 0u) ? qw4_rA(qw4_sigmoid(qw4_bf2f(__ldg(&gate[uint64_t(r) * p.gate_stride]))))
                                         : 0.0f;
        }
        if (p.hc_fuse != 0u && lane >= 20u && lane < 20u + qw4_minu(p.hc_count, 8u)) {
            const uint32_t st = lane - 20u;
            s_inj[st]         = qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * p.inj_stride + st]));
        }
    }

    const uint32_t t   = blockIdx.x * 256u + tid;
    const bool     act = t < (p.d_model >> 3);
    const uint32_t d8  = t * 8u;
    uint4          sh4 = make_uint4(0u, 0u, 0u, 0u);
    if (act && p.has_shared != 0u) {
        sh4 = __ldg(reinterpret_cast<const uint4*>(sh + uint64_t(r) * p.shared_stride + d8));
    }
    uint4 hq0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 hq1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 hq2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 hq3 = make_uint4(0u, 0u, 0u, 0u);
    if (act && hc_pre != 0u) {
        uint16_t* const hc_base = hc_x + uint64_t(r) * p.hc_row_stride + d8;
        if (p.hc_count > 0u) hq0 = *reinterpret_cast<const uint4*>(hc_base + uint64_t(0u) * p.d_model);
        if (p.hc_count > 1u) hq1 = *reinterpret_cast<const uint4*>(hc_base + uint64_t(1u) * p.d_model);
        if (p.hc_count > 2u) hq2 = *reinterpret_cast<const uint4*>(hc_base + uint64_t(2u) * p.d_model);
        if (p.hc_count > 3u) hq3 = *reinterpret_cast<const uint4*>(hc_base + uint64_t(3u) * p.d_model);
    }
    __syncthreads();
    if (!act) {
        return;
    }

    const uint64_t y_row_base = uint64_t(r) * K * p.d_model + d8;
    float          acc[8]     = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool     hfb        = (p.hf_bitwise != 0u);

    if (K == 8u) {
        uint4 y4[8];
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            y4[u] = __ldcs(reinterpret_cast<const uint4*>(y + y_row_base + uint64_t(s_ord[u]) * p.d_model));
        }
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            float yf[8];
            qw4_unpack8(y4[u], yf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = hfb ? qw4_rA(__fadd_rn(acc[j], yf[j])) : __fadd_rn(acc[j], yf[j]);
            }
        }
    } else {
        uint4 cur = __ldcs(reinterpret_cast<const uint4*>(y + y_row_base + uint64_t(s_ord[0]) * p.d_model));
        for (uint32_t i = 0u; i < K; ++i) {
            uint4 nxt = make_uint4(0u, 0u, 0u, 0u);
            if (i + 1u < K) {
                nxt = __ldcs(
                    reinterpret_cast<const uint4*>(y + y_row_base + uint64_t(s_ord[i + 1u]) * p.d_model));
            }
            float yf[8];
            qw4_unpack8(cur, yf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = hfb ? qw4_rA(__fadd_rn(acc[j], yf[j])) : __fadd_rn(acc[j], yf[j]);
            }
            cur = nxt;
        }
    }

    uint16_t ob[8];
    if (p.has_shared != 0u) {
        float shf[8];
        qw4_unpack8(sh4, shf);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float shv = qw4_rA(__fmul_rn(s_sig, shf[j]));
            ob[j]           = qw4_f2bf(__fadd_rn(acc[j], shv));
        }
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ob[j] = qw4_f2bf(__fadd_rn(acc[j], 0.0f));
        }
    }
    const uint4 out4 = make_uint4(uint32_t(ob[0]) | (uint32_t(ob[1]) << 16),
                                  uint32_t(ob[2]) | (uint32_t(ob[3]) << 16),
                                  uint32_t(ob[4]) | (uint32_t(ob[5]) << 16),
                                  uint32_t(ob[6]) | (uint32_t(ob[7]) << 16));
    if (discard == 0u) {
        *reinterpret_cast<uint4*>(out + uint64_t(r) * p.out_stride + d8) = out4;
    }

    if (p.hc_fuse != 0u) {
        float ov[8];
        qw4_unpack8(out4, ov);
        uint16_t* const hc_base = hc_x + uint64_t(r) * p.hc_row_stride + d8;
        if (hc_pre != 0u && p.hc_count == 4u) {
            const uint4 hq_arr[4] = {hq0, hq1, hq2, hq3};
#pragma unroll
            for (uint32_t st = 0u; st < 4u; ++st) {
                const float  inj  = s_inj[st];
                uint4* const hp   = reinterpret_cast<uint4*>(hc_base + uint64_t(st) * p.d_model);
                uint32_t     w[4] = {hq_arr[st].x, hq_arr[st].y, hq_arr[st].z, hq_arr[st].w};
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t lo = qw4_hc_write_elem(static_cast<uint16_t>(w[j] & 0xFFFFu), ov[2u * j], inj);
                    const uint32_t hi = qw4_hc_write_elem(static_cast<uint16_t>(w[j] >> 16), ov[2u * j + 1u], inj);
                    w[j]              = lo | (hi << 16);
                }
                *hp = make_uint4(w[0], w[1], w[2], w[3]);
            }
        } else {
#pragma unroll 1
            for (uint32_t st = 0u; st < p.hc_count; ++st) {
                const float  inj = s_inj[st];
                uint4* const hp  = reinterpret_cast<uint4*>(hc_base + uint64_t(st) * p.d_model);
                const uint4  hv  = (hc_pre != 0u)
                                       ? ((st == 0u) ? hq0 : (st == 1u) ? hq1 : (st == 2u) ? hq2 : hq3)
                                       : *hp;
                uint32_t     w[4] = {hv.x, hv.y, hv.z, hv.w};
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
}

// ===============================================================================================================
// Host launchers
// ===============================================================================================================
cudaError_t launch_fp8b128_gemv(cudaStream_t s, const Qw4GemvParams& p, const uint16_t* x, const uint8_t* wq,
                                const float* scale, void* y) {
    qw4_fp8b128_gemv<<<dim3(qw4_ceil_div(p.n, 8u)), dim3(256), 0, s>>>(x, wq, scale, y, p);
    return cudaGetLastError();
}

cudaError_t launch_moe_route(cudaStream_t s, const Qw4RouteParams& p, const uint16_t* logits, int32_t* ids,
                             uint16_t* weights, float* probs) {
    qw4_moe_route<<<dim3(p.rows), dim3(256), 0, s>>>(logits, ids, weights, probs, p);
    return cudaGetLastError();
}

cudaError_t launch_moe_union(cudaStream_t s, const Qw4MoeUnionParams& p, const int32_t* ids, int32_t* union_ids,
                             uint32_t* union_count) {
    qw4_moe_union<<<dim3(1), dim3(32), 0, s>>>(ids, union_ids, union_count, p);
    return cudaGetLastError();
}

cudaError_t launch_moe_gate_up(cudaStream_t s, const Qw4MoeExpertParams& p, uint32_t grid_y, const uint16_t* x,
                               const int32_t* ids, const int32_t* union_ids, const uint32_t* union_count,
                               const uint8_t* wg, const float* sg, const uint8_t* wu, const float* su, uint16_t* h) {
    qw4_moe_gate_up<<<dim3(qw4_ceil_div(p.d_ff, 8u), grid_y), dim3(256), 0, s>>>(x, ids, union_ids, union_count, wg,
                                                                                 sg, wu, su, h, p);
    return cudaGetLastError();
}

cudaError_t launch_moe_down(cudaStream_t s, const Qw4MoeExpertParams& p, uint32_t grid_y, const uint16_t* h,
                            const int32_t* ids, const uint16_t* weights, const int32_t* union_ids,
                            const uint32_t* union_count, const uint8_t* wd, const float* sd, uint16_t* y) {
    qw4_moe_down<<<dim3(qw4_ceil_div(p.d_model, 8u), grid_y), dim3(256), 0, s>>>(h, ids, weights, union_ids,
                                                                                union_count, wd, sd, y, p);
    return cudaGetLastError();
}

cudaError_t launch_swiglu(cudaStream_t s, const Qw4SwigluParams& p, const uint16_t* g, const uint16_t* u,
                          uint16_t* h) {
    qw4_swiglu<<<dim3(qw4_ceil_div(p.n, 256u), p.rows), dim3(256), 0, s>>>(g, u, h, p);
    return cudaGetLastError();
}

cudaError_t launch_moe_combine_v21(cudaStream_t s, const Qw4MoeCombineParams& p, const uint16_t* y,
                                   const int32_t* ids, const uint16_t* sh, const uint16_t* gate, uint16_t* out,
                                   uint16_t* hc_x, const uint16_t* hc_inj, bool discard) {
    const bool has_shared = (p.has_shared != 0u);
    const bool hc_fuse    = (p.hc_fuse != 0u);
    const bool use_vec8 =
        (p.rows >= 8u) && !moe_combine_vec_disabled() && (p.d_model % 8u == 0u) && (p.out_stride % 8u == 0u) &&
        (p.shared_stride % 8u == 0u) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) &&
        (!has_shared || ((reinterpret_cast<uintptr_t>(sh) & 15u) == 0u)) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
        (!hc_fuse || ((p.hc_row_stride % 8u == 0u) && ((reinterpret_cast<uintptr_t>(hc_x) & 15u) == 0u)));
    if (use_vec8) {
        // hc_x vectors may be loaded before `out` is stored when `discard` skips `out` (fast v21 kernel) or spans are disjoint.
        const bool v2     = moe_combine_v2_enabled();
        const bool fast   = v2 && moe_combine_fast_enabled_impl();
        uint32_t   hc_pre = 0u;
        if (hc_fuse && p.hc_count <= 4u && p.rows != 0u) {
            if (discard && fast) {
                hc_pre = 1u;
            } else {
                const uintptr_t o0 = reinterpret_cast<uintptr_t>(out);
                const uintptr_t o1 = o0 + (uint64_t(p.rows - 1u) * p.out_stride + p.d_model) * 2u;
                const uintptr_t h0 = reinterpret_cast<uintptr_t>(hc_x);
                const uintptr_t h1 =
                    h0 + (uint64_t(p.rows - 1u) * p.hc_row_stride + uint64_t(p.hc_count) * p.d_model) * 2u;
                hc_pre = (o1 <= h0 || h1 <= o0) ? 1u : 0u;
            }
        }
        if (fast) {
            const uint32_t flags = (hc_pre != 0u ? kQw4CombHcPre : 0u) | ((discard && hc_fuse) ? kQw4CombDiscard : 0u);
            qw4_moe_combine_vec8_v21<<<dim3(qw4_ceil_div(p.d_model / 8u, 256u), p.rows), dim3(256), 0, s>>>(
                y, ids, sh, gate, out, hc_x, hc_inj, p, flags);
            return cudaGetLastError();
        }
        if (v2) {
            qw4_moe_combine_vec8_v2<<<dim3(qw4_ceil_div(p.d_model / 8u, 256u), p.rows), dim3(256), 0, s>>>(
                y, ids, sh, gate, out, hc_x, hc_inj, p, hc_pre);
            return cudaGetLastError();
        }
        qw4_moe_combine_vec8<<<dim3(qw4_ceil_div(p.d_model / 8u, 256u), p.rows), dim3(256), 0, s>>>(
            y, ids, sh, gate, out, hc_x, hc_inj, p);
        return cudaGetLastError();
    }
    qw4_moe_combine<<<dim3(qw4_ceil_div(p.d_model, 256u), p.rows), dim3(256), 0, s>>>(y, ids, sh, gate, out, hc_x,
                                                                                     hc_inj, p);
    return cudaGetLastError();
}

cudaError_t launch_moe_combine(cudaStream_t s, const Qw4MoeCombineParams& p, const uint16_t* y, const int32_t* ids,
                               const uint16_t* sh, const uint16_t* gate, uint16_t* out, uint16_t* hc_x,
                               const uint16_t* hc_inj) {
    return launch_moe_combine_v21(s, p, y, ids, sh, gate, out, hc_x, hc_inj, /*discard=*/false);
}

} // namespace stator::qwen4::detail

namespace stator::qwen4 {

bool moe_combine_fast_enabled() noexcept {
    return detail::moe_combine_fast_enabled_impl();
}

Status moe_combine_v21_probe_for_test(uint32_t* local_bytes, uint32_t* regs, uint32_t* static_smem,
                                      uint32_t* blocks_per_sm) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, detail::qw4_moe_combine_vec8_v21);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return Status::Err(ErrorCode::BackendError, std::string("qw4_moe_combine_vec8_v21: ") + cudaGetErrorString(e));
    }
    if (local_bytes != nullptr) {
        *local_bytes = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    }
    if (regs != nullptr) {
        *regs = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
    }
    if (static_smem != nullptr) {
        *static_smem = fa.sharedSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.sharedSizeBytes);
    }
    if (blocks_per_sm != nullptr) {
        int               nb = 0;
        const cudaError_t oe =
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, detail::qw4_moe_combine_vec8_v21, 256, 0);
        if (oe != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("qw4_moe_combine_vec8_v21 occupancy: ") + cudaGetErrorString(oe));
        }
        *blocks_per_sm = nb > 0 ? static_cast<uint32_t>(nb) : 0u;
    }
    return Status::Ok();
}

} // namespace stator::qwen4
