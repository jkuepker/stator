// src/models/muse_glimmer/kernels/mg_tree_attn_exact.cu — Muse-Glimmer-1.5 tree-masked exact verify attention (SWA ring
// + paged full) and accepted-path KV compaction for multi-branch DFlash-2 tree speculation (R <= 64, sm_121a).
//
// Compiled WITHOUT fast math (--ftz=false --prec-div=true --prec-sqrt=true, CMake filename rule: no
// (_mma|_prefill|_screen) suffix). Every rounding step is an explicit __*_rn intrinsic (never contracted / reassociated);
// libdevice expf only. No tcgen05 / TMEM; no local arrays (per-thread arrays use compile-time-unrolled indices only,
// the depth -> ancestor table lives in SHARED memory) => mg_tree_attn_kernel_attrs_for_test expects localSizeBytes 0.
//
// The attention kernels are the mg_exact.cu mg_attn_decode_kernel / mg_attn_combine_kernel with only the key range
// (mg_tree_key_range) and the key-row resolution (ring / pool for p < hist_len, k_step row of the path ancestor at p
// otherwise) replaced; tile geometry, split schedule, online-softmax and every reduction order are copied verbatim so
// a tree row is BITWISE identical to a sequential 1-row decode along its path (see mg_tree_attn_exact.hpp).

#include "mg_tree_attn_exact.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace stator::muse_glimmer::kernels {

namespace {

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status bad(const char* fn, const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what);
}
Status unsupported(const char* fn, const char* what) {
    return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": " + what);
}
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
uint32_t grid_1d(uint64_t n, uint32_t threads) noexcept {
    const uint64_t g = (n + threads - 1u) / threads;
    return static_cast<uint32_t>(g > 65535ull * 16ull ? 65535ull * 16ull : (g == 0u ? 1u : g));
}

// =====================================================================================================================
// Device helpers (== mg_exact.cu)
// =====================================================================================================================
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }

// IEEE RNE float -> BF16 (NaN kept NaN and quietened).
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

constexpr uint32_t kFull = 0xFFFFFFFFu;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, off));
    return v;
}

// inv = 1 / sqrt(ss / dim + eps), correctly rounded (== mg_exact.cu rms_inv).
__device__ __forceinline__ float rms_inv(float ss, uint32_t dim, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(dim)), eps)));
}

// == mg_exact.cu sigmoid_exact (libdevice expf, IEEE add / divide).
__device__ __forceinline__ float sigmoid_exact(float g) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g))); }

// Attention output element o (FP32) -> BF16, optionally gated: == f2bf(o) followed by mg_attn_gate_exact's
// f2bf(bf2f(attn) * sigmoid_exact(bf2f(gate))) (two RNE roundings, identical operations => identical bits).
__device__ __forceinline__ uint16_t tree_out_bf16(float o, const uint16_t* gate, uint64_t idx) {
    const uint16_t ab = f2bf(o);
    if (gate == nullptr) return ab;
    return f2bf(__fmul_rn(bf2f(ab), sigmoid_exact(bf2f(gate[idx]))));
}

// Paged pool element offset of (position p, element e) or -1 when masked (device guards of MgPagedKv).
__device__ __forceinline__ int64_t paged_off(const MgPagedKv& kv, int64_t p, uint32_t width, uint32_t e) {
    if (p < 0) return -1;
    const int64_t page = p / int64_t(kv.page_tokens);
    if (page >= int64_t(kv.max_blocks)) return -1;
    const int32_t ent = kv.block_table[page];
    if (ent < 0 || uint32_t(ent) >= kv.num_pages) return -1;
    const int64_t slot = p - page * int64_t(kv.page_tokens);
    return (int64_t(ent) * kv.page_tokens + slot) * int64_t(width) + e;
}

// =====================================================================================================================
// Tree attention (geometry == mg_exact.cu decode attention)
// =====================================================================================================================
constexpr uint32_t kAttnThreads = 128;  // == head_dim
constexpr uint32_t kAttnTile    = 32;   // keys per tile
constexpr uint32_t kAttnMaxG    = 16;   // q heads per kv head
constexpr uint32_t kKPad        = 65;   // K tile row stride in uint32 words (130 bf16) => conflict-free dots

static_assert(kMgTreeMaxNodes <= kAttnThreads, "one thread per tree depth fills the ancestor table");

struct TreeArgs {
    const uint16_t*      q;
    const uint16_t*      k_step;
    const uint16_t*      v_step;
    const uint16_t*      k_ring;
    const uint16_t*      v_ring;
    MgPagedKv            kv;
    uint16_t*            out;
    const uint16_t*      gate;  // optional fused attn_gate (same layout as out); nullptr => ungated
    float*               partial;
    const MgTreeMetaDev* meta;
    uint32_t             rows;
    uint32_t             q_heads;
    uint32_t             kv_heads;
    uint32_t             ring_cap;
    uint32_t             window;
    float                scale;
    int                  split;  // 1 => split-KV into partial, 0 => one split, direct epilogue
};

// Visible key range [lo, hi) of tree row r (empty for padding / malformed rows) and the committed history length.
template <bool kPaged>
__device__ __forceinline__ void tree_range(const TreeArgs& a, uint32_t r, int64_t* lo, int64_t* hi, int64_t* hist) {
    const uint64_t       pool_cap = kPaged ? uint64_t(a.kv.max_blocks) * uint64_t(a.kv.page_tokens) : 0ull;
    const MgTreeKeyRange kr       = mg_tree_key_range(*a.meta, r, a.rows, kPaged, a.ring_cap, a.window, pool_cap);
    *lo                           = kr.lo;
    *hi                           = kr.hi;
    *hist                         = int64_t(a.meta->hist_len);
}

// Key row (kv head g) at position p, or nullptr when masked. p < hist: committed history (ring slot / paged pool);
// p >= hist: the step row of the path ancestor at depth p - hist (anc: shared [kMgTreeMaxNodes] table, -1 = none;
// resolved from the u64 ancestor_mask by mg_tree_ancestor_at).
template <bool kPaged>
__device__ __forceinline__ const uint16_t* tree_key_row(const TreeArgs& a, int64_t p, int64_t hist,
                                                        const int32_t* anc, uint32_t g, bool v) {
    const uint32_t width = a.kv_heads * kMgHeadDim;
    if (kPaged) {
        const int64_t o = paged_off(a.kv, p, width, g * kMgHeadDim);
        if (o < 0) return nullptr;  // unmapped slot: the reference write-then-attend masks it as well
        if (p < hist) return static_cast<const uint16_t*>(v ? a.kv.v_pool : a.kv.k_pool) + o;
    } else if (p < hist) {
        const uint64_t slot = uint64_t(p) % a.ring_cap;
        return (v ? a.v_ring : a.k_ring) + slot * width + uint64_t(g) * kMgHeadDim;
    }
    const int64_t j = p - hist;
    if (j < 0 || j >= int64_t(kMgTreeMaxNodes)) return nullptr;
    const int32_t node = anc[j];
    if (node < 0) return nullptr;
    return (v ? a.v_step : a.k_step) + uint64_t(node) * width + uint64_t(g) * kMgHeadDim;
}

__device__ __forceinline__ uint64_t part_off(uint32_t r, uint32_t hq, uint32_t s, uint32_t q_heads) {
    return ((uint64_t(r) * q_heads + hq) * kMgAttnMaxSplits + s) * (2ull + kMgHeadDim);
}

// grid (splits, kv_heads, rows), 128 threads. Thread d owns output dimension d of the G q heads.
template <bool kPaged>
__global__ void mg_tree_attn_decode_kernel(TreeArgs a) {
    __shared__ uint32_t k_s[kAttnTile * kKPad];
    __shared__ __align__(16) uint16_t v_s[kAttnTile * kMgHeadDim];
    __shared__ float    q_s[kAttnMaxG * kMgHeadDim];
    __shared__ float    p_s[kAttnMaxG * kAttnTile];
    __shared__ float    alpha_s[kAttnMaxG];
    __shared__ float    mnew_s[kAttnMaxG];
    __shared__ float    l_s[kAttnMaxG];
    __shared__ int      valid_s[kAttnTile];
    __shared__ int32_t  anc_s[kMgTreeMaxNodes];
    __shared__ const uint32_t* krow_s[kAttnTile];
    __shared__ const uint32_t* vrow_s[kAttnTile];

    const uint32_t s   = blockIdx.x;
    const uint32_t g   = blockIdx.y;
    const uint32_t r   = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t G   = a.q_heads / a.kv_heads;

    int64_t lo = 0, hi = 0, hist = 0;
    tree_range<kPaged>(a, r, &lo, &hi, &hist);
    const int64_t  n_keys = hi > lo ? hi - lo : 0;
    const uint32_t nsplit = a.split != 0 ? mg_attn_num_splits(uint32_t(n_keys)) : 1u;
    if (s >= nsplit) return;  // uniform per block
    const int64_t len  = a.split != 0 ? int64_t(mg_attn_split_len(uint32_t(n_keys))) : n_keys;
    int64_t       s_lo = lo + int64_t(s) * len;
    int64_t       s_hi = s_lo + len;
    if (s_hi > hi) s_hi = hi;
    if (s_lo > hi) s_lo = hi;

    // ---- depth -> path ancestor table (visible after the first __syncthreads of the tile loop, like q_s)
    if (tid < kMgTreeMaxNodes) anc_s[tid] = mg_tree_ancestor_at(*a.meta, r, hist + int64_t(tid), a.rows);

    for (uint32_t idx = tid; idx < G * kMgHeadDim; idx += kAttnThreads) {
        const uint32_t h = idx / kMgHeadDim, d = idx % kMgHeadDim;
        q_s[idx]         = bf2f(a.q[uint64_t(r) * a.q_heads * kMgHeadDim + uint64_t(g * G + h) * kMgHeadDim + d]);
    }
    float m_reg = -INFINITY, l_reg = 0.0f;  // owned by threads tid < G
    float acc[kAttnMaxG];
#pragma unroll
    for (uint32_t h = 0; h < kAttnMaxG; ++h) acc[h] = 0.0f;

    for (int64_t t0 = s_lo; t0 < s_hi; t0 += kAttnTile) {
        __syncthreads();  // previous tile fully consumed (and q_s / anc_s visible on the first pass)
        // ---- resolve the tile's key rows once (ring / pool / path ancestor); nullptr => masked key
        if (tid < kAttnTile) {
            const int64_t   p  = t0 + tid;
            const uint16_t* kr = nullptr;
            const uint16_t* vr = nullptr;
            if (p < s_hi) {
                kr = tree_key_row<kPaged>(a, p, hist, anc_s, g, false);
                vr = tree_key_row<kPaged>(a, p, hist, anc_s, g, true);
            }
            const bool ok = kr != nullptr && vr != nullptr;
            krow_s[tid]   = ok ? reinterpret_cast<const uint32_t*>(kr) : nullptr;
            vrow_s[tid]   = ok ? reinterpret_cast<const uint32_t*>(vr) : nullptr;
            valid_s[tid]  = ok ? 1 : 0;
        }
        __syncthreads();
        // ---- load K (padded, uint32 pairs) and V tiles (4-byte loads, rows 4-byte aligned); zero masked keys
        for (uint32_t idx = tid; idx < kAttnTile * 64u; idx += kAttnThreads) {
            const uint32_t  j  = idx >> 6, wd = idx & 63u;
            const uint32_t* kr = krow_s[j];
            const uint32_t* vr = vrow_s[j];
            uint32_t        kw = 0u, vw = 0u;
            if (kr != nullptr) {
                kw = kr[wd];
                vw = vr[wd];
            }
            k_s[j * kKPad + wd]                            = kw;
            reinterpret_cast<uint32_t*>(v_s)[j * 64u + wd] = vw;
        }
        __syncthreads();
        // ---- scores: thread -> key j = lane, heads h = warp + 4 i (i < 4); dot over d = 0..127 in order
        {
            const uint32_t j = tid & 31u;
#pragma unroll
            for (uint32_t i = 0; i < kAttnMaxG / 4u; ++i) {
                const uint32_t h = (tid >> 5) + 4u * i;
                if (h < G) {
                    float dot = 0.0f;
                    for (uint32_t wd = 0; wd < 64u; ++wd) {
                        const uint32_t kw = k_s[j * kKPad + wd];
                        dot = __fmaf_rn(q_s[h * kMgHeadDim + 2u * wd], __uint_as_float(kw << 16), dot);
                        dot = __fmaf_rn(q_s[h * kMgHeadDim + 2u * wd + 1u], __uint_as_float(kw & 0xFFFF0000u), dot);
                    }
                    p_s[h * kAttnTile + j] = valid_s[j] != 0 ? __fmul_rn(dot, a.scale) : -INFINITY;
                }
            }
        }
        __syncthreads();
        // ---- per-head running max (sequential over the tile)
        if (tid < G) {
            float tmax = -INFINITY;
            for (uint32_t j = 0; j < kAttnTile; ++j) tmax = fmaxf(tmax, p_s[tid * kAttnTile + j]);
            const float m_new = fmaxf(m_reg, tmax);
            float       alpha = 1.0f;
            if (m_new != -INFINITY) alpha = (m_reg == -INFINITY) ? 0.0f : expf(__fsub_rn(m_reg, m_new));
            alpha_s[tid] = alpha;
            mnew_s[tid]  = m_new;
            m_reg        = m_new;
        }
        __syncthreads();
        // ---- probabilities (each thread its own 4 scores)
        {
            const uint32_t j = tid & 31u;
#pragma unroll
            for (uint32_t i = 0; i < kAttnMaxG / 4u; ++i) {
                const uint32_t h = (tid >> 5) + 4u * i;
                if (h < G) {
                    const float sc         = p_s[h * kAttnTile + j];
                    const float mn         = mnew_s[h];
                    p_s[h * kAttnTile + j] = (sc == -INFINITY || mn == -INFINITY) ? 0.0f : expf(__fsub_rn(sc, mn));
                }
            }
        }
        __syncthreads();
        // ---- l update (sequential) and o update (thread d)
        if (tid < G) {
            float ts = 0.0f;
            for (uint32_t j = 0; j < kAttnTile; ++j) ts = __fadd_rn(ts, p_s[tid * kAttnTile + j]);
            l_reg = __fadd_rn(__fmul_rn(l_reg, alpha_s[tid]), ts);
        }
#pragma unroll
        for (uint32_t h = 0; h < kAttnMaxG; ++h) {
            if (h < G) {
                float o = __fmul_rn(acc[h], alpha_s[h]);
                for (uint32_t j = 0; j < kAttnTile; ++j)
                    o = __fmaf_rn(p_s[h * kAttnTile + j], bf2f(v_s[j * kMgHeadDim + tid]), o);
                acc[h] = o;
            }
        }
    }
    if (tid < G) l_s[tid] = l_reg;
    if (tid < G) mnew_s[tid] = m_reg;
    __syncthreads();
    if (a.split != 0) {
        for (uint32_t h = 0; h < G; ++h) {
            float* part = a.partial + part_off(r, g * G + h, s, a.q_heads);
            if (tid == 0u) {
                part[0] = mnew_s[h];
                part[1] = l_s[h];
            }
        }
#pragma unroll
        for (uint32_t h = 0; h < kAttnMaxG; ++h)
            if (h < G) a.partial[part_off(r, g * G + h, s, a.q_heads) + 2u + tid] = acc[h];
        return;
    }
#pragma unroll
    for (uint32_t h = 0; h < kAttnMaxG; ++h) {
        if (h < G) {
            const float    l   = l_s[h];
            const float    o   = l > 0.0f ? __fdiv_rn(acc[h], l) : 0.0f;
            const uint64_t idx = uint64_t(r) * a.q_heads * kMgHeadDim + uint64_t(g * G + h) * kMgHeadDim + tid;
            a.out[idx]         = tree_out_bf16(o, a.gate, idx);
        }
    }
}

// Split combine: grid (q_heads, rows), 128 threads. Splits merged in index order (== mg_attn_combine_kernel).
template <bool kPaged>
__global__ void mg_tree_attn_combine_kernel(TreeArgs a) {
    const uint32_t hq = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    int64_t        lo = 0, hi = 0, hist = 0;
    tree_range<kPaged>(a, r, &lo, &hi, &hist);
    const int64_t  n_keys = hi > lo ? hi - lo : 0;
    const uint32_t nsplit = mg_attn_num_splits(uint32_t(n_keys));
    float          M      = -INFINITY;
    for (uint32_t s = 0; s < nsplit; ++s) M = fmaxf(M, a.partial[part_off(r, hq, s, a.q_heads)]);
    float L = 0.0f, o = 0.0f;
    if (n_keys > 0 && M != -INFINITY) {
        for (uint32_t s = 0; s < nsplit; ++s) {
            const float* part = a.partial + part_off(r, hq, s, a.q_heads);
            const float  ms   = part[0];
            if (ms == -INFINITY) continue;
            const float w = expf(__fsub_rn(ms, M));
            L             = __fmaf_rn(part[1], w, L);
            o             = __fmaf_rn(part[2u + d], w, o);
        }
    }
    const float    y   = L > 0.0f ? __fdiv_rn(o, L) : 0.0f;
    const uint64_t idx = uint64_t(r) * a.q_heads * kMgHeadDim + uint64_t(hq) * kMgHeadDim + d;
    a.out[idx]         = tree_out_bf16(y, a.gate, idx);
}

// =====================================================================================================================
// Single-launch tree QK norm + RoPE (== mg_exact.cu mg_qk_norm_rope_kernel with pos from the tree image)
// =====================================================================================================================
// Row blockIdx.x, head blockIdx.y, 64 threads: thread i owns the RoPE pair (i, i + 64) of one head.
__device__ __forceinline__ void qk_norm_rope_cta(const uint16_t* q_in, const uint16_t* k_in, uint16_t* q_out,
                                                 uint16_t* k_out, const float* __restrict__ inv_freq, uint32_t rows,
                                                 uint32_t q_heads, uint32_t kv_heads,
                                                 const MgTreeMetaDev* __restrict__ meta, int apply_rope, float q_scale,
                                                 float k_scale, float eps) {
    __shared__ float red[2];
    const uint32_t   r    = blockIdx.x;
    const uint32_t   hh   = blockIdx.y;
    const bool       is_q = hh < q_heads;
    const uint32_t   h    = is_q ? hh : hh - q_heads;
    const uint64_t   off  = uint64_t(r) * ((is_q ? q_heads : kv_heads) * kMgHeadDim) + uint64_t(h) * kMgHeadDim;
    const uint16_t*  src  = (is_q ? q_in : k_in) + off;
    uint16_t*        dst  = (is_q ? q_out : k_out) + off;
    const uint32_t   i    = threadIdx.x;
    const float      x0   = bf2f(src[i]);
    const float      x1   = bf2f(src[i + 64u]);
    float            ss   = warp_sum(__fmaf_rn(x1, x1, __fmul_rn(x0, x0)));
    if ((i & 31u) == 0u) red[i >> 5] = ss;
    __syncthreads();
    ss                  = __fadd_rn(red[0], red[1]);
    const float inv     = rms_inv(ss, kMgHeadDim, eps);
    const float sc      = is_q ? q_scale : k_scale;
    const float xs0     = __fmul_rn(__fmul_rn(x0, inv), sc);
    const float xs1     = __fmul_rn(__fmul_rn(x1, inv), sc);
    float       y0      = xs0;
    float       y1      = xs1;
    if (apply_rope != 0) {
        // == the engine's half-meta image: pos[r] = live ? node_pos[r] : -1, negative => 0.
        int32_t pos = r < mg_tree_live_rows(*meta, rows) ? meta->node_pos[r] : -1;
        if (pos < 0) pos = 0;
        const float ang = __fmul_rn(float(pos), inv_freq[i]);
        float       s   = 0.0f;
        float       c   = 0.0f;
        mg_sincosf_bits_exact(ang, __float_as_uint(ang), &s, &c);
        y0 = __fsub_rn(__fmul_rn(xs0, c), __fmul_rn(xs1, s));
        y1 = __fadd_rn(__fmul_rn(xs1, c), __fmul_rn(xs0, s));
    }
    dst[i]       = f2bf(y0);
    dst[i + 64u] = f2bf(y1);
}

// grid (rows, q_heads + kv_heads).
__global__ void mg_tree_qk_norm_rope_kernel(const uint16_t* q_in, const uint16_t* k_in, uint16_t* q_out,
                                            uint16_t* k_out, const float* __restrict__ inv_freq, uint32_t rows,
                                            uint32_t q_heads, uint32_t kv_heads,
                                            const MgTreeMetaDev* __restrict__ meta, int apply_rope, float q_scale,
                                            float k_scale, float eps) {
    qk_norm_rope_cta(q_in, k_in, q_out, k_out, inv_freq, rows, q_heads, kv_heads, meta, apply_rope, q_scale, k_scale, eps);
}

// Slots of a multi-slot launch (blockIdx.z = slot index), by value in the kernel arguments.
struct BatchSlots {
    MgBatchTreeSlotDesc s[kMgBatchTreeZ];
};
BatchSlots batch_slots(const MgBatchTreeSlotDesc* slots, uint32_t n) {
    BatchSlots b{};
    for (uint32_t i = 0; i < n; ++i) b.s[i] = slots[i];
    return b;
}

// grid (rows, q_heads + kv_heads, n_slots).
__global__ void mg_tree_qk_norm_rope_batch_kernel(const uint16_t* q_in, const uint16_t* k_in, uint16_t* q_out,
                                                  uint16_t* k_out, const float* __restrict__ inv_freq,
                                                  const BatchSlots slots, uint32_t rows, uint32_t q_heads,
                                                  uint32_t kv_heads, int apply_rope, float q_scale, float k_scale,
                                                  float eps) {
    const uint64_t row = slots.s[blockIdx.z].row_off;
    const uint64_t qe  = row * q_heads * kMgHeadDim, ke = row * kv_heads * kMgHeadDim;
    qk_norm_rope_cta(q_in + qe, k_in + ke, q_out + qe, k_out + ke, inv_freq, rows, q_heads, kv_heads,
                     slots.s[blockIdx.z].meta, apply_rope, q_scale, k_scale, eps);
}

// =====================================================================================================================
// Accepted-path commits
// =====================================================================================================================
// Clamped commit count and live node count of a tree step.
__device__ __forceinline__ void commit_counts(const MgTreeMetaDev* meta, uint32_t rows, int32_t* n, int32_t* nn) {
    int32_t c = meta->n_commit;
    c         = c < 0 ? 0 : (c > int32_t(rows) ? int32_t(rows) : c);
    *n        = c;
    *nn       = int32_t(mg_tree_live_rows(*meta, rows));
}

// SWA ring: grid-stride over (j, element) of the committed rows j in [max(0, n - ring_cap), n).
__device__ __forceinline__ void commit_swa(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
                                           uint16_t* __restrict__ kr, uint16_t* __restrict__ vr, uint32_t rows,
                                           uint32_t width, uint32_t ring_cap, const MgTreeMetaDev* __restrict__ meta) {
    const int32_t base = meta->hist_len;
    if (base < 0) return;
    int32_t n = 0, nn = 0;
    commit_counts(meta, rows, &n, &nn);
    const int32_t  j0    = n > int32_t(ring_cap) ? n - int32_t(ring_cap) : 0;
    const uint64_t total = uint64_t(n - j0) * width;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t j    = uint32_t(j0) + uint32_t(idx / width);
        const uint32_t e    = uint32_t(idx % width);
        const int32_t  node = meta->commit_nodes[j];
        if (node < 0 || node >= nn) continue;
        const uint64_t slot  = (uint64_t(base) + j) % ring_cap;
        kr[slot * width + e] = ks[uint64_t(node) * width + e];
        vr[slot * width + e] = vs[uint64_t(node) * width + e];
    }
}
__global__ void mg_tree_kv_commit_swa_kernel(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
                                             uint16_t* __restrict__ kr, uint16_t* __restrict__ vr, uint32_t rows,
                                             uint32_t width, uint32_t ring_cap, const MgTreeMetaDev* __restrict__ meta) {
    commit_swa(ks, vs, kr, vr, rows, width, ring_cap, meta);
}
__global__ void mg_tree_kv_commit_swa_batch_kernel(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
                                                   const BatchSlots slots, uint32_t rows, uint32_t width,
                                                   uint32_t ring_cap) {
    const uint64_t off = slots.s[blockIdx.z].row_off * width;
    commit_swa(ks + off, vs + off, slots.s[blockIdx.z].k_ring, slots.s[blockIdx.z].v_ring, rows, width, ring_cap,
               slots.s[blockIdx.z].meta);
}

// Paged pool: grid-stride over (j, element), position hist_len + j.
__device__ __forceinline__ void commit_paged(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
                                             const MgPagedKv& kv, uint32_t rows, uint32_t width,
                                             const MgTreeMetaDev* __restrict__ meta) {
    const int32_t base = meta->hist_len;
    if (base < 0) return;
    int32_t n = 0, nn = 0;
    commit_counts(meta, rows, &n, &nn);
    const uint64_t total = uint64_t(n) * width;
    uint16_t*      kp    = static_cast<uint16_t*>(kv.k_pool);
    uint16_t*      vp    = static_cast<uint16_t*>(kv.v_pool);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t j    = uint32_t(idx / width);
        const uint32_t e    = uint32_t(idx % width);
        const int32_t  node = meta->commit_nodes[j];
        if (node < 0 || node >= nn) continue;
        const int64_t o = paged_off(kv, int64_t(base) + j, width, e);
        if (o < 0) continue;
        kp[o] = ks[uint64_t(node) * width + e];
        vp[o] = vs[uint64_t(node) * width + e];
    }
}
__global__ void mg_tree_kv_commit_paged_kernel(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
                                               MgPagedKv kv, uint32_t rows, uint32_t width,
                                               const MgTreeMetaDev* __restrict__ meta) {
    commit_paged(ks, vs, kv, rows, width, meta);
}
__global__ void mg_tree_kv_commit_paged_batch_kernel(const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
                                                     MgPagedKv kv, const BatchSlots slots, uint32_t rows,
                                                     uint32_t width) {
    const uint64_t off = slots.s[blockIdx.z].row_off * width;
    kv.block_table     = slots.s[blockIdx.z].block_table;
    commit_paged(ks + off, vs + off, kv, rows, width, slots.s[blockIdx.z].meta);
}

// =====================================================================================================================
// Shared host validation
// =====================================================================================================================
Status check_heads(const char* fn, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim) {
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (q_heads == 0u || kv_heads == 0u || q_heads % kv_heads != 0u) return bad(fn, "q_heads % kv_heads != 0 or zero");
    if (q_heads / kv_heads > kAttnMaxG) return unsupported(fn, "q_heads / kv_heads > 16");
    return Status::Ok();
}

Status check_paged(const char* fn, const MgPagedKv& kv) {
    if (kv.kv_dtype == KVDtype::FP4_E2M1_G16) return unsupported(fn, "FP4_E2M1_G16 KV is a reserved hook");
    if (kv.kv_dtype != KVDtype::BF16) return unsupported(fn, "kv_dtype must be BF16");
    if (kv.k_scale != nullptr || kv.v_scale != nullptr) return bad(fn, "BF16 pool takes no k_scale / v_scale");
    if (kv.k_pool == nullptr || kv.v_pool == nullptr || kv.block_table == nullptr) return bad(fn, "null pool / table");
    if (kv.page_tokens == 0u || kv.num_pages == 0u || kv.max_blocks == 0u) return bad(fn, "empty pool geometry");
    return Status::Ok();
}

// Optional fused gate: nullptr => ungated; else must not overlap q (q is read by other blocks while out is written).
Status check_gate(const char* fn, const uint16_t* gate, const uint16_t* q, uint32_t rows, uint32_t q_heads) {
    if (gate == nullptr) return Status::Ok();
    const uint64_t  bytes = uint64_t(rows) * q_heads * kMgHeadDim * 2u;
    const uintptr_t ga = reinterpret_cast<uintptr_t>(gate), qa = reinterpret_cast<uintptr_t>(q);
    if (ga < qa + bytes && qa < ga + bytes) return bad(fn, "gate_bf16 must not alias q_bf16");
    return Status::Ok();
}

Status tree_attn_common(const char* fn, cudaStream_t stream, const TreeArgs& a, bool paged, float* partial,
                        uint64_t partial_bytes) {
    const bool split = partial != nullptr;
    if (split && partial_bytes < mg_tree_attn_partial_bytes(a.rows, a.q_heads))
        return bad(fn, "partial_bytes < mg_tree_attn_partial_bytes(rows, q_heads)");
    if (split && !aligned(partial, 4u)) return bad(fn, "partial_f32 must be 4-byte aligned");
    TreeArgs args = a;
    args.partial  = partial;
    args.split    = split ? 1 : 0;
    const dim3 grid(split ? kMgAttnMaxSplits : 1u, a.kv_heads, a.rows);
    if (paged) mg_tree_attn_decode_kernel<true><<<grid, kAttnThreads, 0, stream>>>(args);
    else mg_tree_attn_decode_kernel<false><<<grid, kAttnThreads, 0, stream>>>(args);
    if (split) {
        const dim3 cg(a.q_heads, a.rows);
        if (paged) mg_tree_attn_combine_kernel<true><<<cg, kAttnThreads, 0, stream>>>(args);
        else mg_tree_attn_combine_kernel<false><<<cg, kAttnThreads, 0, stream>>>(args);
    }
    return launch_status(fn);
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_swa_attn_tree_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                              const uint16_t* v_step_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                              uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                              uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap,
                              uint32_t window, const MgTreeMetaDev* d_meta, float softmax_scale,
                              const uint16_t* gate_bf16) {
    constexpr const char* fn = "mg_swa_attn_tree_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgTreeMaxNodes) return bad(fn, "rows > 64");
    if (Status st = check_heads(fn, q_heads, kv_heads, head_dim); !st.ok()) return st;
    if (q_bf16 == nullptr || k_step_bf16 == nullptr || v_step_bf16 == nullptr || k_ring_bf16 == nullptr ||
        v_ring_bf16 == nullptr || out_bf16 == nullptr || d_meta == nullptr)
        return bad(fn, "null pointer");
    if (ring_cap == 0u || ring_cap < window) return bad(fn, "ring_cap must be >= window and > 0");
    if (!aligned(k_step_bf16, 4u) || !aligned(v_step_bf16, 4u) || !aligned(k_ring_bf16, 4u) ||
        !aligned(v_ring_bf16, 4u))
        return bad(fn, "K / V pointers must be 4-byte aligned");
    if (!aligned(d_meta, 8u)) return bad(fn, "d_meta must be 8-byte aligned");
    if (Status st = check_gate(fn, gate_bf16, q_bf16, rows, q_heads); !st.ok()) return st;
    TreeArgs a{};
    a.q        = q_bf16;
    a.k_step   = k_step_bf16;
    a.v_step   = v_step_bf16;
    a.k_ring   = k_ring_bf16;
    a.v_ring   = v_ring_bf16;
    a.out      = out_bf16;
    a.gate     = gate_bf16;
    a.meta     = d_meta;
    a.rows     = rows;
    a.q_heads  = q_heads;
    a.kv_heads = kv_heads;
    a.ring_cap = ring_cap;
    a.window   = window;
    a.scale    = softmax_scale;
    return tree_attn_common(fn, stream, a, false, partial_f32, partial_bytes);
}

Status mg_full_attn_tree_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                               const uint16_t* v_step_bf16, const MgPagedKv& kv, uint16_t* out_bf16, float* partial_f32,
                               uint64_t partial_bytes, uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                               uint32_t head_dim, const MgTreeMetaDev* d_meta, float softmax_scale,
                               const uint16_t* gate_bf16) {
    constexpr const char* fn = "mg_full_attn_tree_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgTreeMaxNodes) return bad(fn, "rows > 64");
    if (Status st = check_heads(fn, q_heads, kv_heads, head_dim); !st.ok()) return st;
    if (Status st = check_paged(fn, kv); !st.ok()) return st;
    if (q_bf16 == nullptr || k_step_bf16 == nullptr || v_step_bf16 == nullptr || out_bf16 == nullptr ||
        d_meta == nullptr)
        return bad(fn, "null pointer");
    if (!aligned(kv.k_pool, 4u) || !aligned(kv.v_pool, 4u) || !aligned(k_step_bf16, 4u) || !aligned(v_step_bf16, 4u))
        return bad(fn, "K / V pointers must be 4-byte aligned");
    if (!aligned(d_meta, 8u)) return bad(fn, "d_meta must be 8-byte aligned");
    if (Status st = check_gate(fn, gate_bf16, q_bf16, rows, q_heads); !st.ok()) return st;
    TreeArgs a{};
    a.q        = q_bf16;
    a.k_step   = k_step_bf16;
    a.v_step   = v_step_bf16;
    a.kv       = kv;
    a.out      = out_bf16;
    a.gate     = gate_bf16;
    a.meta     = d_meta;
    a.rows     = rows;
    a.q_heads  = q_heads;
    a.kv_heads = kv_heads;
    a.ring_cap = 1u;
    a.window   = 0u;
    a.scale    = softmax_scale;
    return tree_attn_common(fn, stream, a, true, partial_f32, partial_bytes);
}

Status mg_tree_kv_commit_swa_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                                   uint16_t* k_ring_bf16, uint16_t* v_ring_bf16, uint32_t rows, uint32_t kv_heads,
                                   uint32_t head_dim, uint32_t ring_cap, const MgTreeMetaDev* d_meta) {
    constexpr const char* fn = "mg_tree_kv_commit_swa_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgTreeMaxNodes) return bad(fn, "rows > 64");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (kv_heads == 0u || ring_cap == 0u) return bad(fn, "kv_heads / ring_cap == 0");
    if (k_step_bf16 == nullptr || v_step_bf16 == nullptr || k_ring_bf16 == nullptr || v_ring_bf16 == nullptr ||
        d_meta == nullptr)
        return bad(fn, "null pointer");
    if (!aligned(d_meta, 8u)) return bad(fn, "d_meta must be 8-byte aligned");
    const uint32_t width = kv_heads * kMgHeadDim;
    mg_tree_kv_commit_swa_kernel<<<grid_1d(uint64_t(rows) * width, 256u), 256u, 0, stream>>>(
        k_step_bf16, v_step_bf16, k_ring_bf16, v_ring_bf16, rows, width, ring_cap, d_meta);
    return launch_status(fn);
}

Status mg_tree_kv_commit_paged_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                                     const MgPagedKv& kv, uint32_t rows, uint32_t kv_heads, uint32_t head_dim,
                                     const MgTreeMetaDev* d_meta) {
    constexpr const char* fn = "mg_tree_kv_commit_paged_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgTreeMaxNodes) return bad(fn, "rows > 64");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (kv_heads == 0u) return bad(fn, "kv_heads == 0");
    if (Status st = check_paged(fn, kv); !st.ok()) return st;
    if (k_step_bf16 == nullptr || v_step_bf16 == nullptr || d_meta == nullptr) return bad(fn, "null pointer");
    if (!aligned(d_meta, 8u)) return bad(fn, "d_meta must be 8-byte aligned");
    const uint32_t width = kv_heads * kMgHeadDim;
    mg_tree_kv_commit_paged_kernel<<<grid_1d(uint64_t(rows) * width, 256u), 256u, 0, stream>>>(
        k_step_bf16, v_step_bf16, kv, rows, width, d_meta);
    return launch_status(fn);
}

Status mg_tree_attn_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_tree_attn_kernel_attrs_for_test", "null out");
    const void* fns[] = {
        reinterpret_cast<const void*>(&mg_tree_attn_decode_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_decode_kernel<true>),
        reinterpret_cast<const void*>(&mg_tree_attn_combine_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_combine_kernel<true>),
        reinterpret_cast<const void*>(&mg_tree_kv_commit_swa_kernel),
        reinterpret_cast<const void*>(&mg_tree_kv_commit_paged_kernel),
    };
    constexpr uint32_t count = static_cast<uint32_t>(sizeof(fns) / sizeof(fns[0]));
    uint32_t           mx_lb = 0u, mx_regs = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_tree_attn_kernel_attrs_for_test: ") + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        mx_lb             = std::max(mx_lb, lb);
        mx_regs           = std::max(mx_regs, fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u);
    }
    *max_local_bytes = mx_lb;
    *max_regs        = mx_regs;
    *num_kernels     = count;
    return Status::Ok();
}

Status mg_tree_qk_norm_rope_exact(cudaStream_t stream, const uint16_t* q_in, const uint16_t* k_in, uint16_t* q_out,
                                  uint16_t* k_out, const float* inv_freq, uint32_t rows, uint32_t q_heads,
                                  uint32_t kv_heads, uint32_t head_dim, const MgTreeMetaDev* d_tree, bool use_rope,
                                  float q_scale, float k_scale, float eps) {
    constexpr const char* fn = "mg_tree_qk_norm_rope_exact";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgTreeMaxNodes) return bad(fn, "rows > 64");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (q_heads + kv_heads == 0u || q_heads + kv_heads > 65535u) return bad(fn, "bad head counts");
    if ((q_heads != 0u && (q_in == nullptr || q_out == nullptr)) ||
        (kv_heads != 0u && (k_in == nullptr || k_out == nullptr)))
        return bad(fn, "null q / k pointer");
    if (use_rope && (inv_freq == nullptr || d_tree == nullptr)) return bad(fn, "use_rope needs inv_freq and d_tree");
    if (d_tree != nullptr && !aligned(d_tree, 8u)) return bad(fn, "d_tree must be 8-byte aligned");
    const dim3 grid(rows, q_heads + kv_heads);
    mg_tree_qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(q_in, k_in, q_out, k_out, inv_freq, rows, q_heads, kv_heads,
                                                         d_tree, use_rope ? 1 : 0, q_scale, k_scale, eps);
    return launch_status(fn);
}

Status mg_tree_attn_ext_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_tree_attn_ext_kernel_attrs_for_test", "null out");
    const void* fns[] = {
        reinterpret_cast<const void*>(&mg_tree_qk_norm_rope_kernel),
        reinterpret_cast<const void*>(&mg_tree_attn_decode_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_decode_kernel<true>),
        reinterpret_cast<const void*>(&mg_tree_attn_combine_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_combine_kernel<true>),
    };
    constexpr uint32_t count = static_cast<uint32_t>(sizeof(fns) / sizeof(fns[0]));
    static_assert(count == kMgTreeAttnExtNumKernels, "ext audit list");
    uint32_t mx_lb   = 0u;
    uint32_t mx_regs = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_tree_attn_ext_kernel_attrs_for_test: ") + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        mx_lb             = std::max(mx_lb, lb);
        mx_regs           = std::max(mx_regs, fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u);
    }
    *max_local_bytes = mx_lb;
    *max_regs        = mx_regs;
    *num_kernels     = count;
    return Status::Ok();
}

// =====================================================================================================================
// Multi-slot launchers
// =====================================================================================================================
namespace {
Status check_batch(const char* fn, const MgBatchTreeSlotDesc* slots, uint32_t n_slots, uint32_t rows, bool need_meta) {
    if (!mg_batch_tree_slots_ok(slots, n_slots, rows)) return bad(fn, "bad slot slices");
    for (uint32_t b = 0; b < n_slots; ++b) {
        if (need_meta && slots[b].meta == nullptr) return bad(fn, "null slot meta");
        if (!aligned(slots[b].meta, 8u)) return bad(fn, "slot meta must be 8-byte aligned");
    }
    return Status::Ok();
}
dim3 commit_grid(uint32_t rows, uint32_t width, uint32_t n_slots) {
    return dim3(grid_1d(uint64_t(rows) * width, 256u), 1u, n_slots);
}
} // namespace

Status mg_tree_qk_norm_rope_exact_batch(cudaStream_t stream, const uint16_t* q_in, const uint16_t* k_in,
                                        uint16_t* q_out, uint16_t* k_out, const float* inv_freq,
                                        const MgBatchTreeSlotDesc* slots, uint32_t n_slots, uint32_t rows,
                                        uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, bool use_rope,
                                        float q_scale, float k_scale, float eps) {
    constexpr const char* fn = "mg_tree_qk_norm_rope_exact_batch";
    if (rows == 0u || n_slots == 0u) return Status::Ok();
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (q_heads == 0u || kv_heads == 0u || uint64_t(q_heads) + kv_heads > 65535u) return bad(fn, "bad head counts");
    if (q_in == nullptr || q_out == nullptr || k_in == nullptr || k_out == nullptr) return bad(fn, "null q / k pointer");
    if (use_rope && inv_freq == nullptr) return bad(fn, "use_rope needs inv_freq");
    if (Status st = check_batch(fn, slots, n_slots, rows, use_rope); !st.ok()) return st;
    const dim3 grid(rows, q_heads + kv_heads, n_slots);
    mg_tree_qk_norm_rope_batch_kernel<<<grid, 64, 0, stream>>>(q_in, k_in, q_out, k_out, inv_freq,
                                                               batch_slots(slots, n_slots), rows, q_heads, kv_heads,
                                                               use_rope ? 1 : 0, q_scale, k_scale, eps);
    return launch_status(fn);
}

Status mg_tree_kv_commit_swa_exact_batch(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                                         const MgBatchTreeSlotDesc* slots, uint32_t n_slots, uint32_t rows,
                                         uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap) {
    constexpr const char* fn = "mg_tree_kv_commit_swa_exact_batch";
    if (rows == 0u || n_slots == 0u) return Status::Ok();
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (kv_heads == 0u || ring_cap == 0u) return bad(fn, "kv_heads / ring_cap == 0");
    if (k_step_bf16 == nullptr || v_step_bf16 == nullptr) return bad(fn, "null pointer");
    if (Status st = check_batch(fn, slots, n_slots, rows, true); !st.ok()) return st;
    for (uint32_t b = 0; b < n_slots; ++b) {
        if (slots[b].k_ring == nullptr || slots[b].v_ring == nullptr) return bad(fn, "null ring");
    }
    const uint32_t width = kv_heads * kMgHeadDim;
    mg_tree_kv_commit_swa_batch_kernel<<<commit_grid(rows, width, n_slots), 256u, 0, stream>>>(
        k_step_bf16, v_step_bf16, batch_slots(slots, n_slots), rows, width, ring_cap);
    return launch_status(fn);
}

Status mg_tree_kv_commit_paged_exact_batch(cudaStream_t stream, const uint16_t* k_step_bf16,
                                           const uint16_t* v_step_bf16, const MgPagedKv& kv,
                                           const MgBatchTreeSlotDesc* slots, uint32_t n_slots, uint32_t rows,
                                           uint32_t kv_heads, uint32_t head_dim) {
    constexpr const char* fn = "mg_tree_kv_commit_paged_exact_batch";
    if (rows == 0u || n_slots == 0u) return Status::Ok();
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (kv_heads == 0u) return bad(fn, "kv_heads == 0");
    if (k_step_bf16 == nullptr || v_step_bf16 == nullptr) return bad(fn, "null pointer");
    if (Status st = check_batch(fn, slots, n_slots, rows, true); !st.ok()) return st;
    for (uint32_t b = 0; b < n_slots; ++b) {
        MgPagedKv skv   = kv;
        skv.block_table = slots[b].block_table;
        if (Status st = check_paged(fn, skv); !st.ok()) return st;
    }
    const uint32_t width = kv_heads * kMgHeadDim;
    mg_tree_kv_commit_paged_batch_kernel<<<commit_grid(rows, width, n_slots), 256u, 0, stream>>>(
        k_step_bf16, v_step_bf16, kv, batch_slots(slots, n_slots), rows, width);
    return launch_status(fn);
}

Status mg_tree_batch_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    constexpr const char* fn = "mg_tree_batch_kernel_attrs_for_test";
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr) return bad(fn, "null out");
    *max_local_bytes = *max_regs = *num_kernels = 0u;
    for (const void* f : {reinterpret_cast<const void*>(&mg_tree_qk_norm_rope_batch_kernel),
                          reinterpret_cast<const void*>(&mg_tree_kv_commit_swa_batch_kernel),
                          reinterpret_cast<const void*>(&mg_tree_kv_commit_paged_batch_kernel)}) {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, f) != cudaSuccess) return launch_status(fn);
        *max_local_bytes = std::max(*max_local_bytes, static_cast<uint32_t>(fa.localSizeBytes));
        *max_regs        = std::max(*max_regs, static_cast<uint32_t>(fa.numRegs));
        ++*num_kernels;
    }
    return Status::Ok();
}

} // namespace stator::muse_glimmer::kernels
