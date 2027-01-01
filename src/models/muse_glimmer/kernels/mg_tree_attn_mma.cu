// src/models/muse_glimmer/kernels/mg_tree_attn_mma.cu — Muse-Glimmer-1.5 GQA-grouped warp-MMA tree-masked verify
// attention (SWA ring + paged full, R = 1..64, fused output gate), sm_121a.
//
// `*_mma.cu` => fast-math TU (--use_fast_math: ftz, approximate division, expf -> __expf). Every numerically relevant
// FP32 operation outside the tensor cores is explicit non-ftz PTX (mul.rn / add.rn / sub.rn / div.rn / fma.rn), exp is
// libdevice __nv_expf called directly (the entry strict TUs reach through `expf`; its ftz-reflected variant differs
// only for subnormal inputs / results, which never change a sigmoid or a softmax weight beyond FP32 noise), BF16
// packing is cvt.rn.bf16x2.f32. Warp MMA only (mma.sync m16n8k16 BF16, ldmatrix, cp.async) — NO tcgen05 / TMEM.
// No local arrays (all per-thread arrays use compile-time-unrolled indices; per-warp tables live in SHARED memory)
// => mg_tree_attn_mma_kernel_attrs_for_test expects localSizeBytes 0. Design: mg_tree_attn_mma.hpp.

#include "mg_tree_attn_mma.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

// libdevice IEEE expf (<= 2 ulp). Declared here because the fast-math headers map `expf` to `__expf`.
extern "C" __device__ float __nv_expf(float);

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

// =====================================================================================================================
// Geometry
// =====================================================================================================================
constexpr uint32_t kWarps         = kMgTreeMmaRowsPerCta;       // 1 warp == 1 tree row
constexpr uint32_t kThreads       = 32u * kWarps;               // 128
constexpr uint32_t kRowB          = kMgTreeMmaSmemRowBytes;     // padded SMEM row (conflict-free ldmatrix)
constexpr uint32_t kTK            = kMgTreeMmaTileKeys;         // 32 history keys per tile
constexpr uint32_t kPK            = kMgTreeMmaPathTileKeys;     // 16 path keys per per-warp tile
constexpr uint32_t kTileBytes     = kTK * kRowB;                // one K (or V) history tile: 8704 B
constexpr uint32_t kStageBytes    = 2u * kTileBytes;            // K tile then V tile
constexpr uint32_t kBufBytes      = 2u * kStageBytes;           // double-buffered: 34816 B
constexpr uint32_t kPathTileBytes = kPK * kRowB;                // one K (or V) path tile: 4352 B
constexpr uint32_t kPathWarpBytes = 2u * kPathTileBytes;        // per-warp path slice (aliases the history stages)
constexpr uint32_t kPartStride    = 2u + kMgHeadDim;            // (m, l, o[128]) floats per partial entry
constexpr uint32_t kFullMask      = 0xFFFFFFFFu;

static_assert(kThreads == 4u * kTK, "4 loader threads per history key (4 x 16 B of K and of V each)");
static_assert(kWarps * kPathWarpBytes <= kBufBytes, "the per-warp path slices fit in the history buffers");
static_assert(32u == 2u * kPK, "2 loader lanes per path key (8 x 16 B of K and of V each)");
static_assert(kTK % 16u == 0u && kPK % 16u == 0u, "tiles are whole m16n8k16 k-steps");

struct MmaArgs {
    const uint16_t*      q;
    const uint16_t*      k_step;
    const uint16_t*      v_step;
    const uint16_t*      k_ring;  // SWA
    const uint16_t*      v_ring;
    const uint16_t*      k_pool;  // paged
    const uint16_t*      v_pool;
    const int32_t*       block_table;
    uint16_t*            out;
    const uint16_t*      gate;  // optional fused attn_gate (same layout as out); nullptr => ungated
    float*               partial;
    const MgTreeMetaDev* meta;
    uint32_t             rows;
    uint32_t             q_heads;
    uint32_t             kv_heads;
    uint32_t             ring_cap;
    uint32_t             window;
    uint32_t             page_tokens;
    uint32_t             num_pages;
    uint32_t             max_blocks;
    float                scale;
    int                  split;  // 1 => split-KV into partial + combine, 0 => one split, direct epilogue
};

// =====================================================================================================================
// Device primitives (non-ftz RN scalar PTX, cp.async, ldmatrix, mma.sync)
// =====================================================================================================================
__device__ __forceinline__ float f_mul(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float f_add(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float f_sub(float a, float b) {
    float d;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float f_div(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float f_fma(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
// max without ftz (fmaxf would lower to max.ftz.f32 here): NaN-ignoring like fmaxf.
__device__ __forceinline__ float f_max(float a, float b) {
    float d;
    asm("max.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }

// IEEE RNE float -> BF16 (NaN kept NaN and quietened) == mg_tree_attn_exact.cu f2bf.
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// Attention output (FP32) -> BF16, optionally gated: == mg_tree_attn_exact.cu tree_out_bf16 (sigmoid_exact with
// non-ftz add / div and libdevice expf; -g is an exact sign flip).
__device__ __forceinline__ uint16_t out_bf16(float o, const uint16_t* gate, uint64_t idx) {
    const uint16_t ab = f2bf(o);
    if (gate == nullptr) return ab;
    const float g   = bf2f(gate[idx]);
    const float e   = __nv_expf(__uint_as_float(__float_as_uint(g) ^ 0x80000000u));
    const float sig = f_div(1.0f, f_add(1.0f, e));
    return f2bf(f_mul(bf2f(ab), sig));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16-byte async global -> shared copy; src_bytes == 0 zero-fills the destination without reading src.
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
#else
    (void)dst;
    (void)src;
    (void)src_bytes;
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
#else
    (void)addr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t* r, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
#else
    (void)addr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

// {lo, hi} -> packed BF16x2 (lo in the low half), IEEE round-to-nearest-even (NaN stays NaN).
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    uint32_t r = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
#else
    (void)lo;
    (void)hi;
#endif
    return r;
}
// Residual pair (x - bf16 hi part) of a packed hi pair: exact in FP32 (x and its BF16 rounding share the exponent
// range), then rounded to BF16 => P = hi + lo to ~2^-17 relative.
__device__ __forceinline__ uint32_t pack_lo(float x0, float x1, uint32_t hi) {
    return pack_bf2(f_sub(x0, __uint_as_float(hi << 16)), f_sub(x1, __uint_as_float(hi & 0xFFFF0000u)));
}

// Paged pool element offset of (position p, kv head g, element 0) or -1 when masked (device guards of MgPagedKv).
__device__ __forceinline__ int64_t pool_off(const MmaArgs& a, int64_t p, uint32_t g) {
    if (p < 0) return -1;
    const uint64_t page = uint64_t(p) / a.page_tokens;
    if (page >= a.max_blocks) return -1;
    const int32_t ent = __ldg(a.block_table + page);
    if (ent < 0 || uint32_t(ent) >= a.num_pages) return -1;
    const uint64_t slot = uint64_t(p) - page * a.page_tokens;
    return int64_t((uint64_t(uint32_t(ent)) * a.page_tokens + slot) * (uint64_t(a.kv_heads) * kMgHeadDim) +
                   uint64_t(g) * kMgHeadDim);
}

__device__ __forceinline__ uint64_t part_off(uint32_t r, uint32_t hq, uint32_t s, uint32_t q_heads) {
    return ((uint64_t(r) * q_heads + hq) * kMgTreeMmaMaxSplits + s) * kPartStride;
}

// Online-softmax state of the two M rows (heads grp, grp + 8) a thread holds. l is a per-lane partial (summed over
// the quad once, in the epilogue); m is quad-uniform.
struct RowStats {
    float mA, mB, lA, lB;
};

// One key tile of one warp (16 heads x kKeys keys): S = Q K^T (tensor cores), mask (bit j of `mask` <=> key j of the
// tile visible to this row; mask != 0), scale, online softmax update, O += P V with P = BF16 hi + lo.
// s_k / s_v: SMEM K / V tiles [kKeys][kRowB]. Fixed operation order, a function of (Q, tile content, mask) only.
template <uint32_t kKeys>
__device__ __forceinline__ void tile_update(uint32_t s_k, uint32_t s_v, uint32_t mask, const uint32_t (&qf)[8][4],
                                            float (&o)[16][4], RowStats& st, float scale, uint32_t lane) {
    constexpr uint32_t kNT = kKeys / 8u;   // score n-tiles
    constexpr uint32_t kKS = kKeys / 16u;  // P @ V k-steps
    const uint32_t     tig = lane & 3u;

    float sc[kNT][4];
#pragma unroll
    for (uint32_t i = 0; i < kNT; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f;
#pragma unroll
    for (uint32_t k2 = 0; k2 < 4u; ++k2) {
#pragma unroll
        for (uint32_t nt = 0; nt < kNT; ++nt) {
            uint32_t b[4];
            ldsm_x4(b, s_k + (nt * 8u + (lane & 7u)) * kRowB + k2 * 64u + (lane >> 3) * 16u);
            mma_bf16(sc[nt], qf[2u * k2][0], qf[2u * k2][1], qf[2u * k2][2], qf[2u * k2][3], b[0], b[1]);
            mma_bf16(sc[nt], qf[2u * k2 + 1u][0], qf[2u * k2 + 1u][1], qf[2u * k2 + 1u][2], qf[2u * k2 + 1u][3], b[2],
                     b[3]);
        }
    }

    // ---- mask + scale; tile max per head row (quad reduction, fixed order)
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (uint32_t nt = 0; nt < kNT; ++nt) {
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint32_t j   = nt * 8u + tig * 2u + (c & 1u);
            const bool     vis = ((mask >> j) & 1u) != 0u;
            sc[nt][c]          = vis ? f_mul(sc[nt][c], scale) : -INFINITY;
        }
        mxA = f_max(mxA, f_max(sc[nt][0], sc[nt][1]));
        mxB = f_max(mxB, f_max(sc[nt][2], sc[nt][3]));
    }
    mxA            = f_max(mxA, __shfl_xor_sync(kFullMask, mxA, 1));
    mxA            = f_max(mxA, __shfl_xor_sync(kFullMask, mxA, 2));
    mxB            = f_max(mxB, __shfl_xor_sync(kFullMask, mxB, 1));
    mxB            = f_max(mxB, __shfl_xor_sync(kFullMask, mxB, 2));
    const float nA = f_max(st.mA, mxA), nB = f_max(st.mB, mxB);
    float       alA = 1.0f, alB = 1.0f;
    if (nA != -INFINITY) alA = (st.mA == -INFINITY) ? 0.0f : __nv_expf(f_sub(st.mA, nA));
    if (nB != -INFINITY) alB = (st.mB == -INFINITY) ? 0.0f : __nv_expf(f_sub(st.mB, nB));
    st.mA = nA;
    st.mB = nB;

    // ---- probabilities + per-lane row sums (fixed order)
    float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
    for (uint32_t nt = 0; nt < kNT; ++nt) {
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const float mn = c < 2u ? nA : nB;
            sc[nt][c]      = (sc[nt][c] == -INFINITY || mn == -INFINITY) ? 0.0f : __nv_expf(f_sub(sc[nt][c], mn));
        }
        sumA = f_add(sumA, f_add(sc[nt][0], sc[nt][1]));
        sumB = f_add(sumB, f_add(sc[nt][2], sc[nt][3]));
    }
    st.lA = f_add(f_mul(st.lA, alA), sumA);
    st.lB = f_add(f_mul(st.lB, alB), sumB);
#pragma unroll
    for (uint32_t dn = 0; dn < 16u; ++dn) {
        o[dn][0] = f_mul(o[dn][0], alA);
        o[dn][1] = f_mul(o[dn][1], alA);
        o[dn][2] = f_mul(o[dn][2], alB);
        o[dn][3] = f_mul(o[dn][3], alB);
    }

    // ---- O += (P_hi + P_lo) V: P A-fragments from the score accumulators, V B-fragments via ldmatrix.x4.trans
#pragma unroll
    for (uint32_t kk = 0; kk < kKS; ++kk) {
        const uint32_t h0   = pack_bf2(sc[2u * kk][0], sc[2u * kk][1]);
        const uint32_t h1   = pack_bf2(sc[2u * kk][2], sc[2u * kk][3]);
        const uint32_t h2   = pack_bf2(sc[2u * kk + 1u][0], sc[2u * kk + 1u][1]);
        const uint32_t h3   = pack_bf2(sc[2u * kk + 1u][2], sc[2u * kk + 1u][3]);
        const uint32_t l0   = pack_lo(sc[2u * kk][0], sc[2u * kk][1], h0);
        const uint32_t l1   = pack_lo(sc[2u * kk][2], sc[2u * kk][3], h1);
        const uint32_t l2   = pack_lo(sc[2u * kk + 1u][0], sc[2u * kk + 1u][1], h2);
        const uint32_t l3   = pack_lo(sc[2u * kk + 1u][2], sc[2u * kk + 1u][3], h3);
        const uint32_t vrow = s_v + (kk * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u) * kRowB + (lane >> 4) * 16u;
#pragma unroll
        for (uint32_t d2 = 0; d2 < 8u; ++d2) {
            uint32_t b[4];
            ldsm_x4_trans(b, vrow + d2 * 32u);
            mma_bf16(o[2u * d2], h0, h1, h2, h3, b[0], b[1]);
            mma_bf16(o[2u * d2], l0, l1, l2, l3, b[0], b[1]);
            mma_bf16(o[2u * d2 + 1u], h0, h1, h2, h3, b[2], b[3]);
            mma_bf16(o[2u * d2 + 1u], l0, l1, l2, l3, b[2], b[3]);
        }
    }
}

// Cooperative (128 threads) cp.async of the history tile of keys [t0, t0 + 32) into one stage. Thread tid owns key
// tid / 4 and 16-byte chunks (tid % 4) + 4 i (i = 0..3) of its K and V rows. Keys outside [ld_lo, ld_hi) or masked by
// the page table are zero-filled; flag[key] = 1 <=> the key holds real data. The content is a function of
// (t0, ld_lo, ld_hi, KV data) only (never of the CTA's rows).
template <bool kPaged>
__device__ __forceinline__ void issue_hist_tile(const MmaArgs& a, uint32_t g, uint32_t s_stage, uint8_t* flag,
                                                int64_t t0, int64_t ld_lo, int64_t ld_hi, uint32_t tid) {
    const uint32_t  key  = tid >> 2, sub = tid & 3u;
    const int64_t   p    = t0 + int64_t(key);
    const uint16_t* kr   = a.q;  // valid dummy source for zero-fill copies (never read)
    const uint16_t* vr   = a.q;
    bool            have = p >= ld_lo && p < ld_hi;
    if (have) {
        if constexpr (kPaged) {
            const int64_t off = pool_off(a, p, g);
            have              = off >= 0;
            if (have) {
                kr = a.k_pool + off;
                vr = a.v_pool + off;
            }
        } else {
            const uint64_t off = uint64_t(uint32_t(p) % a.ring_cap) * (uint64_t(a.kv_heads) * kMgHeadDim) +
                                 uint64_t(g) * kMgHeadDim;
            kr = a.k_ring + off;
            vr = a.v_ring + off;
        }
    }
    const uint32_t sz = have ? 16u : 0u;
    const uint32_t dk = s_stage + key * kRowB, dv = dk + kTileBytes;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t part = i * 4u + sub;
        cp_async16(dk + part * 16u, have ? kr + part * 8u : kr, sz);
        cp_async16(dv + part * 16u, have ? vr + part * 8u : vr, sz);
    }
    if (sub == 0u) flag[key] = have ? uint8_t(1u) : uint8_t(0u);
}

// =====================================================================================================================
// Attention kernels
// =====================================================================================================================
// One CTA of split s: 128 threads, warp w <=> tree row 4 blockIdx.x + w, kv head blockIdx.y.
template <bool kPaged>
__device__ __forceinline__ void tree_attn_cta(const MmaArgs& a, uint32_t s) {
    __shared__ __align__(16) uint8_t sbuf[kBufBytes];
    __shared__ uint8_t               hflag[2][kTK];
    __shared__ uint8_t               pflag[kWarps][kPK];
    __shared__ int32_t               anc_s[kWarps][kMgTreeMaxNodes];
    __shared__ int64_t               span_s[kWarps][2];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t grp = lane >> 2, tig = lane & 3u;
    const uint32_t g = blockIdx.y;
    const uint32_t r = blockIdx.x * kWarps + warp;

    const MgTreeMetaDev&     meta     = *a.meta;
    const int64_t            hist     = int64_t(meta.hist_len);
    const uint64_t           pool_cap = kPaged ? uint64_t(a.max_blocks) * uint64_t(a.page_tokens) : 0ull;
    const MgTreeMmaSplitPlan plan     = mg_tree_mma_split_plan(hist, kPaged, a.ring_cap, a.window, a.split != 0);
    if (s >= plan.n_splits) return;  // uniform per CTA
    const MgTreeMmaSpan sp         = mg_tree_mma_split_span(plan, hist, s);
    const bool          path_split = s + 1u == plan.n_splits;

    // ---- this warp's row: visible key range and its history keys inside split s
    MgTreeKeyRange kr{};
    if (r < a.rows) kr = mg_tree_key_range(meta, r, a.rows, kPaged, a.ring_cap, a.window, pool_cap);
    const bool          live = kr.hi > kr.lo;
    const MgTreeMmaSpan hs   = live ? mg_tree_mma_intersect(kr.lo, kr.hi, sp.lo, sp.hi) : MgTreeMmaSpan{};
    if (lane == 0u) {
        span_s[warp][0] = hs.lo;
        span_s[warp][1] = hs.hi;
    }

    // ---- Q A-fragments: 16 heads (M rows) x 128 d of row r, kv head g; straight from global (4-byte loads)
    uint32_t qf[8][4];
    if (live) {
        const uint16_t* qrow = a.q + (uint64_t(r) * a.q_heads + uint64_t(g) * kMgTreeMmaGroup) * kMgHeadDim;
        const uint32_t* qa   = reinterpret_cast<const uint32_t*>(qrow + grp * kMgHeadDim + 2u * tig);
        const uint32_t* qb   = reinterpret_cast<const uint32_t*>(qrow + (grp + 8u) * kMgHeadDim + 2u * tig);
#pragma unroll
        for (uint32_t kk = 0; kk < 8u; ++kk) {
            qf[kk][0] = __ldg(qa + 8u * kk);
            qf[kk][1] = __ldg(qb + 8u * kk);
            qf[kk][2] = __ldg(qa + 8u * kk + 4u);
            qf[kk][3] = __ldg(qb + 8u * kk + 4u);
        }
    } else {
#pragma unroll
        for (uint32_t kk = 0; kk < 8u; ++kk) qf[kk][0] = qf[kk][1] = qf[kk][2] = qf[kk][3] = 0u;
    }
    float o[16][4];
#pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    RowStats rs{-INFINITY, -INFINITY, 0.0f, 0.0f};

    __syncthreads();  // span_s visible

    // ---- CTA tile range: union of the warps' history spans inside the split (tiles aligned to plan.tile_base)
    int64_t u_lo = 0, u_hi = 0;
    bool    any  = false;
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
        const int64_t lo = span_s[w][0], hi = span_s[w][1];
        if (hi > lo) {
            u_lo = any ? (lo < u_lo ? lo : u_lo) : lo;
            u_hi = any ? (hi > u_hi ? hi : u_hi) : hi;
            any  = true;
        }
    }
    const MgTreeMmaTiles tiles = mg_tree_mma_hist_tiles(plan, u_lo, any ? u_hi : u_lo);
    // Loaded keys: [max(hist_base, split lo), split hi) — rows-invariant tile content.
    const int64_t  ld_lo  = plan.hist_base > sp.lo ? plan.hist_base : sp.lo;
    const int64_t  ld_hi  = sp.hi;
    const uint32_t s_base = smem_u32(sbuf);

    if (tiles.count > 0u) issue_hist_tile<kPaged>(a, g, s_base, hflag[0], tiles.first, ld_lo, ld_hi, tid);
    cp_async_commit();
    for (uint32_t it = 0; it < tiles.count; ++it) {
        const uint32_t st = it & 1u;
        const int64_t  t0 = tiles.first + int64_t(it) * int64_t(kTK);
        if (it + 1u < tiles.count)
            issue_hist_tile<kPaged>(a, g, s_base + (st ^ 1u) * kStageBytes, hflag[st ^ 1u], t0 + int64_t(kTK), ld_lo,
                                    ld_hi, tid);
        cp_async_commit();   // (possibly empty) group of tile it + 1
        cp_async_wait<1>();  // tile it has landed (this thread's copies)
        __syncthreads();     // ... and every thread's copies + flags are visible
        if (hs.hi > hs.lo) {  // warp-uniform
            const int64_t  p    = t0 + int64_t(lane);
            const bool     vis  = hflag[st][lane] != 0u && p >= hs.lo && p < hs.hi;
            const uint32_t mask = __ballot_sync(kFullMask, vis);
            if (mask != 0u) {
                const uint32_t s_k = s_base + st * kStageBytes;
                tile_update<kTK>(s_k, s_k + kTileBytes, mask, qf, o, rs, a.scale, lane);
            }
        }
        __syncthreads();  // every warp is done with this stage before it is refilled (tile it + 2)
    }
    cp_async_wait<0>();

    // ---- path keys p >= hist (last split only): per-warp 16-key tiles at hist + 16 k in a private SMEM slice
    if (path_split) {  // uniform per CTA
        __syncthreads();  // the path slices alias the history stages
        const MgTreeMmaSpan ps = live ? mg_tree_mma_intersect(kr.lo, kr.hi, hist, kr.hi) : MgTreeMmaSpan{};
        if (ps.hi > ps.lo) {  // warp-uniform
            const int64_t n_path = ps.hi - hist;  // <= 64
#pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t j = lane + 32u * h;
                if (int64_t(j) < n_path) anc_s[warp][j] = mg_tree_ancestor_at(meta, r, hist + int64_t(j), a.rows);
            }
            __syncwarp();
            const MgTreeMmaTiles pt   = mg_tree_mma_path_tiles(hist, ps.lo, ps.hi);
            const uint32_t       s_pk = s_base + warp * kPathWarpBytes, s_pv = s_pk + kPathTileBytes;
            const uint64_t       wd   = uint64_t(a.kv_heads) * kMgHeadDim;
            const uint32_t       key = lane >> 1, sub = lane & 1u;
            for (uint32_t it = 0; it < pt.count; ++it) {
                const int64_t   t0   = pt.first + int64_t(it) * int64_t(kPK);
                const int64_t   p    = t0 + int64_t(key);
                const uint16_t* kp   = a.q;  // dummy zero-fill source
                const uint16_t* vp   = a.q;
                bool            have = p >= ps.lo && p < ps.hi;
                int32_t         node = -1;
                if (have) node = anc_s[warp][p - hist];
                have = have && node >= 0;
                if constexpr (kPaged) {
                    if (have) have = pool_off(a, p, g) >= 0;  // unmapped slot: the reference masks it as well
                }
                if (have) {
                    const uint64_t off = uint64_t(node) * wd + uint64_t(g) * kMgHeadDim;
                    kp                 = a.k_step + off;
                    vp                 = a.v_step + off;
                }
                const uint32_t sz = have ? 16u : 0u;
                const uint32_t dk = s_pk + key * kRowB, dv = s_pv + key * kRowB;
#pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const uint32_t part = i * 2u + sub;
                    cp_async16(dk + part * 16u, have ? kp + part * 8u : kp, sz);
                    cp_async16(dv + part * 16u, have ? vp + part * 8u : vp, sz);
                }
                if (sub == 0u) pflag[warp][key] = have ? uint8_t(1u) : uint8_t(0u);
                cp_async_commit();
                cp_async_wait<0>();
                __syncwarp();
                const uint32_t mask = __ballot_sync(kFullMask, lane < kPK && pflag[warp][lane & (kPK - 1u)] != 0u);
                if (mask != 0u) tile_update<kPK>(s_pk, s_pv, mask, qf, o, rs, a.scale, lane);
                __syncwarp();  // slice consumed before the next path tile overwrites it
            }
        }
    }

    // ---- epilogue: quad-sum l (commutative pair sums => identical in all 4 lanes)
    rs.lA = f_add(rs.lA, __shfl_xor_sync(kFullMask, rs.lA, 1));
    rs.lA = f_add(rs.lA, __shfl_xor_sync(kFullMask, rs.lA, 2));
    rs.lB = f_add(rs.lB, __shfl_xor_sync(kFullMask, rs.lB, 1));
    rs.lB = f_add(rs.lB, __shfl_xor_sync(kFullMask, rs.lB, 2));
    if (r >= a.rows) return;  // warp-uniform; no barrier follows
    const uint32_t hA = g * kMgTreeMmaGroup + grp, hB = hA + 8u;
    if (a.split != 0) {
        if (!live) return;  // the combine writes padding rows without reading partials
        float* pa = a.partial + part_off(r, hA, s, a.q_heads);
        float* pb = a.partial + part_off(r, hB, s, a.q_heads);
        if (tig == 0u) {
            pa[0] = rs.mA;
            pa[1] = rs.lA;
            pb[0] = rs.mB;
            pb[1] = rs.lB;
        }
#pragma unroll
        for (uint32_t dn = 0; dn < 16u; ++dn) {
            const uint32_t d = dn * 8u + 2u * tig;
            pa[2u + d]       = o[dn][0];
            pa[3u + d]       = o[dn][1];
            pb[2u + d]       = o[dn][2];
            pb[3u + d]       = o[dn][3];
        }
        return;
    }
    const uint64_t rowA = (uint64_t(r) * a.q_heads + hA) * kMgHeadDim;
    const uint64_t rowB = (uint64_t(r) * a.q_heads + hB) * kMgHeadDim;
#pragma unroll
    for (uint32_t dn = 0; dn < 16u; ++dn) {
        const uint32_t d   = dn * 8u + 2u * tig;
        const float    y0  = rs.lA > 0.0f ? f_div(o[dn][0], rs.lA) : 0.0f;
        const float    y1  = rs.lA > 0.0f ? f_div(o[dn][1], rs.lA) : 0.0f;
        const float    y2  = rs.lB > 0.0f ? f_div(o[dn][2], rs.lB) : 0.0f;
        const float    y3  = rs.lB > 0.0f ? f_div(o[dn][3], rs.lB) : 0.0f;
        const uint32_t wA0 = out_bf16(y0, a.gate, rowA + d), wA1 = out_bf16(y1, a.gate, rowA + d + 1u);
        const uint32_t wB0 = out_bf16(y2, a.gate, rowB + d), wB1 = out_bf16(y3, a.gate, rowB + d + 1u);
        *reinterpret_cast<uint32_t*>(a.out + rowA + d) = wA0 | (wA1 << 16);
        *reinterpret_cast<uint32_t*>(a.out + rowB + d) = wB0 | (wB1 << 16);
    }
}

// Split combine of (head blockIdx.x, row blockIdx.y), 128 threads (thread d <=> output dimension d). Splits merged in
// index order.
template <bool kPaged>
__device__ __forceinline__ void tree_combine_cta(const MmaArgs& a) {
    const uint32_t           hq = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const MgTreeMetaDev&     meta     = *a.meta;
    const int64_t            hist     = int64_t(meta.hist_len);
    const uint64_t           pool_cap = kPaged ? uint64_t(a.max_blocks) * uint64_t(a.page_tokens) : 0ull;
    const MgTreeKeyRange     kr       = mg_tree_key_range(meta, r, a.rows, kPaged, a.ring_cap, a.window, pool_cap);
    const MgTreeMmaSplitPlan plan     = mg_tree_mma_split_plan(hist, kPaged, a.ring_cap, a.window, true);
    float                    M        = -INFINITY;
    if (kr.hi > kr.lo) {
        for (uint32_t s = 0; s < plan.n_splits; ++s) M = f_max(M, a.partial[part_off(r, hq, s, a.q_heads)]);
    }
    float L = 0.0f, o = 0.0f;
    if (M != -INFINITY) {
        for (uint32_t s = 0; s < plan.n_splits; ++s) {
            const float* part = a.partial + part_off(r, hq, s, a.q_heads);
            const float  ms   = part[0];
            if (ms == -INFINITY) continue;
            const float w = __nv_expf(f_sub(ms, M));
            L             = f_fma(part[1], w, L);
            o             = f_fma(part[2u + d], w, o);
        }
    }
    const float    y   = L > 0.0f ? f_div(o, L) : 0.0f;
    const uint64_t idx = (uint64_t(r) * a.q_heads + hq) * kMgHeadDim + d;
    a.out[idx]         = out_bf16(y, a.gate, idx);
}

// Solo: grid (row CTAs, kv_heads, split ? kMgTreeMmaMaxSplits : 1).
template <bool kPaged>
__launch_bounds__(kThreads)
__global__ void mg_tree_attn_mma_kernel(const MmaArgs a) {
    tree_attn_cta<kPaged>(a, blockIdx.z);
}

// Solo combine: grid (q_heads, rows).
template <bool kPaged>
__global__ void mg_tree_attn_mma_combine_kernel(const MmaArgs a) {
    tree_combine_cta<kPaged>(a);
}

// Multi-slot launch: `base` holds the batch-wide buffers, slot[b] what differs between the slots.
struct MmaBatchArgs {
    MmaArgs             base;
    MgBatchTreeSlotDesc slot[kMgBatchTreeZ];
};

// Arguments of slot b == those of its solo launch on its row slice, except that each slot has its own partial rows.
__host__ __device__ __forceinline__ MmaArgs slot_args(const MmaBatchArgs& in, uint32_t b) {
    MmaArgs        a   = in.base;
    const uint64_t row = in.slot[b].row_off;
    const uint64_t qe  = row * a.q_heads * kMgHeadDim;
    const uint64_t ke  = row * a.kv_heads * kMgHeadDim;
    a.q += qe;
    a.out += qe;
    if (a.gate != nullptr) a.gate += qe;
    a.k_step += ke;
    a.v_step += ke;
    if (a.partial != nullptr) a.partial += row * a.q_heads * kMgTreeMmaMaxSplits * kPartStride;
    a.meta        = in.slot[b].meta;
    a.k_ring      = in.slot[b].k_ring;
    a.v_ring      = in.slot[b].v_ring;
    a.block_table = in.slot[b].block_table;
    return a;
}

// grid (row CTAs, kv_heads, n_slots * (split ? kMgTreeMmaMaxSplits : 1)): z = b * splits + s.
template <bool kPaged>
__launch_bounds__(kThreads)
__global__ void mg_tree_attn_mma_batch_kernel(const MmaBatchArgs in) {
    const uint32_t nz = in.base.split != 0 ? kMgTreeMmaMaxSplits : 1u;
    const MmaArgs  a  = slot_args(in, blockIdx.z / nz);
    tree_attn_cta<kPaged>(a, blockIdx.z % nz);
}

// grid (q_heads, rows, n_slots).
template <bool kPaged>
__launch_bounds__(kMgHeadDim)
__global__ void mg_tree_attn_mma_batch_combine_kernel(const MmaBatchArgs in) {
    const MmaArgs a = slot_args(in, blockIdx.z);
    tree_combine_cta<kPaged>(a);
}

// =====================================================================================================================
// Host validation + launch
// =====================================================================================================================
// Checks shared by both launchers (order: rows, shape, nulls by caller, then these).
Status check_rows_shape(const char* fn, uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim) {
    if (rows > kMgTreeMaxNodes) return bad(fn, "rows > 64");
    if (mg_tree_attn_mma_shape_code(q_heads, kv_heads, head_dim) != ErrorCode::Ok)
        return unsupported(fn, "needs head_dim 128 and q_heads / kv_heads == 16 (use mg_*_attn_tree_exact)");
    return Status::Ok();
}

// Optional fused gate: must not overlap q (q is read by other CTAs while out is written).
Status check_gate(const char* fn, const uint16_t* gate, const uint16_t* q, uint32_t rows, uint32_t q_heads) {
    if (gate == nullptr) return Status::Ok();
    const uint64_t  bytes = uint64_t(rows) * q_heads * kMgHeadDim * 2u;
    const uintptr_t ga = reinterpret_cast<uintptr_t>(gate), qa = reinterpret_cast<uintptr_t>(q);
    if (ga < qa + bytes && qa < ga + bytes) return bad(fn, "gate_bf16 must not alias q_bf16");
    return Status::Ok();
}

// Argument checks of one launch after check_rows_shape (shared by the solo and batched launchers).
Status check_swa(const char* fn, const MmaArgs& a) {
    if (a.q == nullptr || a.k_step == nullptr || a.v_step == nullptr || a.k_ring == nullptr || a.v_ring == nullptr ||
        a.out == nullptr || a.meta == nullptr)
        return bad(fn, "null pointer");
    if (a.ring_cap == 0u || a.ring_cap < a.window) return bad(fn, "ring_cap must be >= window and > 0");
    if (!aligned(a.meta, 8u)) return bad(fn, "d_meta must be 8-byte aligned");
    if (Status st = check_gate(fn, a.gate, a.q, a.rows, a.q_heads); !st.ok()) return st;
    if (!aligned(a.q, 4u) || !aligned(a.out, 4u))
        return unsupported(fn, "q / out must be 4-byte aligned (use mg_swa_attn_tree_exact)");
    if (!aligned(a.k_step, 16u) || !aligned(a.v_step, 16u) || !aligned(a.k_ring, 16u) || !aligned(a.v_ring, 16u))
        return unsupported(fn, "K / V pointers must be 16-byte aligned (use mg_swa_attn_tree_exact)");
    return Status::Ok();
}

Status check_pool(const char* fn, const MgPagedKv& kv) {
    if (kv.kv_dtype == KVDtype::FP4_E2M1_G16) return unsupported(fn, "FP4_E2M1_G16 KV is a reserved hook");
    if (kv.kv_dtype != KVDtype::BF16) return unsupported(fn, "kv_dtype must be BF16");
    if (kv.k_scale != nullptr || kv.v_scale != nullptr) return bad(fn, "BF16 pool takes no k_scale / v_scale");
    return Status::Ok();
}

Status check_full(const char* fn, const MmaArgs& a) {
    if (a.k_pool == nullptr || a.v_pool == nullptr || a.block_table == nullptr) return bad(fn, "null pool / table");
    if (a.page_tokens == 0u || a.num_pages == 0u || a.max_blocks == 0u) return bad(fn, "empty pool geometry");
    if (a.q == nullptr || a.k_step == nullptr || a.v_step == nullptr || a.out == nullptr || a.meta == nullptr)
        return bad(fn, "null pointer");
    if (!aligned(a.meta, 8u)) return bad(fn, "d_meta must be 8-byte aligned");
    if (Status st = check_gate(fn, a.gate, a.q, a.rows, a.q_heads); !st.ok()) return st;
    if (!aligned(a.q, 4u) || !aligned(a.out, 4u))
        return unsupported(fn, "q / out must be 4-byte aligned (use mg_full_attn_tree_exact)");
    if (!aligned(a.k_pool, 16u) || !aligned(a.v_pool, 16u) || !aligned(a.k_step, 16u) || !aligned(a.v_step, 16u))
        return unsupported(fn, "K / V pointers must be 16-byte aligned (use mg_full_attn_tree_exact)");
    return Status::Ok();
}

MmaArgs swa_args(const uint16_t* q, const uint16_t* k_step, const uint16_t* v_step, const uint16_t* k_ring,
                 const uint16_t* v_ring, uint16_t* out, const uint16_t* gate, const MgTreeMetaDev* meta, uint32_t rows,
                 uint32_t q_heads, uint32_t kv_heads, uint32_t ring_cap, uint32_t window, float scale) {
    MmaArgs a{};
    a.q        = q;
    a.k_step   = k_step;
    a.v_step   = v_step;
    a.k_ring   = k_ring;
    a.v_ring   = v_ring;
    a.out      = out;
    a.gate     = gate;
    a.meta     = meta;
    a.rows     = rows;
    a.q_heads  = q_heads;
    a.kv_heads = kv_heads;
    a.ring_cap = ring_cap;
    a.window   = window;
    a.scale    = scale;
    return a;
}

MmaArgs full_args(const uint16_t* q, const uint16_t* k_step, const uint16_t* v_step, const MgPagedKv& kv, uint16_t* out,
                  const uint16_t* gate, const MgTreeMetaDev* meta, uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                  float scale) {
    MmaArgs a     = swa_args(q, k_step, v_step, nullptr, nullptr, out, gate, meta, rows, q_heads, kv_heads, 1u, 0u, scale);
    a.k_pool      = static_cast<const uint16_t*>(kv.k_pool);
    a.v_pool      = static_cast<const uint16_t*>(kv.v_pool);
    a.block_table = kv.block_table;
    a.page_tokens = kv.page_tokens;
    a.num_pages   = kv.num_pages;
    a.max_blocks  = kv.max_blocks;
    return a;
}

// Split mode of a launch whose highest row is end_row - 1.
Status set_partial(const char* fn, float* partial, uint64_t partial_bytes, uint64_t end_row, MmaArgs* a) {
    a->partial = partial;
    a->split   = partial != nullptr ? 1 : 0;
    if (partial == nullptr) return Status::Ok();
    if (partial_bytes < mg_tree_attn_mma_partial_bytes(static_cast<uint32_t>(end_row), a->q_heads))
        return bad(fn, "partial_bytes < mg_tree_attn_mma_partial_bytes(rows, q_heads)");
    if (!aligned(partial, 4u)) return bad(fn, "partial_f32 must be 4-byte aligned");
    return Status::Ok();
}

Status launch(const char* fn, cudaStream_t stream, MmaArgs a, bool paged, float* partial, uint64_t partial_bytes) {
    if (Status st = set_partial(fn, partial, partial_bytes, a.rows, &a); !st.ok()) return st;
    const bool split = a.split != 0;
    const dim3 grid(mg_tree_attn_mma_row_ctas(a.rows), a.kv_heads, split ? kMgTreeMmaMaxSplits : 1u);
    if (paged) mg_tree_attn_mma_kernel<true><<<grid, kThreads, 0, stream>>>(a);
    else mg_tree_attn_mma_kernel<false><<<grid, kThreads, 0, stream>>>(a);
    if (split) {
        const dim3 cg(a.q_heads, a.rows);
        if (paged) mg_tree_attn_mma_combine_kernel<true><<<cg, kMgHeadDim, 0, stream>>>(a);
        else mg_tree_attn_mma_combine_kernel<false><<<cg, kMgHeadDim, 0, stream>>>(a);
    }
    return launch_status(fn);
}

// Every slot passes the solo checks on its own slice before anything is enqueued.
Status launch_batch(const char* fn, cudaStream_t stream, const MmaArgs& base, const MgBatchTreeSlotDesc* slots,
                    uint32_t n_slots, bool paged, float* partial, uint64_t partial_bytes) {
    if (!mg_batch_tree_slots_ok(slots, n_slots, base.rows)) return bad(fn, "bad slot slices");
    // Base pointers are offset below: reject null ones here, where they are still recognisable.
    if (base.q == nullptr || base.k_step == nullptr || base.v_step == nullptr || base.out == nullptr)
        return bad(fn, "null pointer");
    MmaBatchArgs in{};
    in.base          = base;
    uint64_t end_row = 0u;
    for (uint32_t b = 0; b < n_slots; ++b) {
        in.slot[b] = slots[b];
        end_row    = std::max(end_row, slots[b].row_off + base.rows);
    }
    if (Status st = check_gate(fn, base.gate, base.q, static_cast<uint32_t>(end_row), base.q_heads); !st.ok()) return st;
    for (uint32_t b = 0; b < n_slots; ++b) {
        const MmaArgs a = slot_args(in, b);
        if (Status st = paged ? check_full(fn, a) : check_swa(fn, a); !st.ok()) return st;
    }
    if (Status st = set_partial(fn, partial, partial_bytes, end_row, &in.base); !st.ok()) return st;
    const bool split = in.base.split != 0;
    const dim3 grid(mg_tree_attn_mma_row_ctas(base.rows), base.kv_heads, n_slots * (split ? kMgTreeMmaMaxSplits : 1u));
    if (paged) mg_tree_attn_mma_batch_kernel<true><<<grid, kThreads, 0, stream>>>(in);
    else mg_tree_attn_mma_batch_kernel<false><<<grid, kThreads, 0, stream>>>(in);
    if (split) {
        const dim3 cg(base.q_heads, base.rows, n_slots);
        if (paged) mg_tree_attn_mma_batch_combine_kernel<true><<<cg, kMgHeadDim, 0, stream>>>(in);
        else mg_tree_attn_mma_batch_combine_kernel<false><<<cg, kMgHeadDim, 0, stream>>>(in);
    }
    return launch_status(fn);
}

} // namespace

// =====================================================================================================================
// Public API
// =====================================================================================================================
bool mg_tree_attn_mma_enabled() noexcept {
    const char* e = std::getenv(kMgNoTreeAttnMmaEnv);
    return e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0');
}

Status mg_swa_attn_tree_mma(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                            const uint16_t* v_step_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                            uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                            uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t window,
                            const MgTreeMetaDev* d_meta, float softmax_scale, const uint16_t* gate_bf16) {
    constexpr const char* fn = "mg_swa_attn_tree_mma";
    if (rows == 0u) return Status::Ok();
    if (Status st = check_rows_shape(fn, rows, q_heads, kv_heads, head_dim); !st.ok()) return st;
    const MmaArgs a = swa_args(q_bf16, k_step_bf16, v_step_bf16, k_ring_bf16, v_ring_bf16, out_bf16, gate_bf16, d_meta,
                               rows, q_heads, kv_heads, ring_cap, window, softmax_scale);
    if (Status st = check_swa(fn, a); !st.ok()) return st;
    return launch(fn, stream, a, false, partial_f32, partial_bytes);
}

Status mg_full_attn_tree_mma(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                             const uint16_t* v_step_bf16, const MgPagedKv& kv, uint16_t* out_bf16, float* partial_f32,
                             uint64_t partial_bytes, uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                             uint32_t head_dim, const MgTreeMetaDev* d_meta, float softmax_scale,
                             const uint16_t* gate_bf16) {
    constexpr const char* fn = "mg_full_attn_tree_mma";
    if (rows == 0u) return Status::Ok();
    if (Status st = check_rows_shape(fn, rows, q_heads, kv_heads, head_dim); !st.ok()) return st;
    if (Status st = check_pool(fn, kv); !st.ok()) return st;
    const MmaArgs a = full_args(q_bf16, k_step_bf16, v_step_bf16, kv, out_bf16, gate_bf16, d_meta, rows, q_heads,
                                kv_heads, softmax_scale);
    if (Status st = check_full(fn, a); !st.ok()) return st;
    return launch(fn, stream, a, true, partial_f32, partial_bytes);
}

Status mg_swa_attn_tree_mma_batch(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                                  const uint16_t* v_step_bf16, const MgBatchTreeSlotDesc* slots, uint32_t n_slots,
                                  uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                                  uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap,
                                  uint32_t window, float softmax_scale, const uint16_t* gate_bf16) {
    constexpr const char* fn = "mg_swa_attn_tree_mma_batch";
    if (rows == 0u || n_slots == 0u) return Status::Ok();
    if (Status st = check_rows_shape(fn, rows, q_heads, kv_heads, head_dim); !st.ok()) return st;
    return launch_batch(fn, stream,
                        swa_args(q_bf16, k_step_bf16, v_step_bf16, nullptr, nullptr, out_bf16, gate_bf16, nullptr, rows,
                                 q_heads, kv_heads, ring_cap, window, softmax_scale),
                        slots, n_slots, false, partial_f32, partial_bytes);
}

Status mg_full_attn_tree_mma_batch(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                                   const uint16_t* v_step_bf16, const MgPagedKv& kv, const MgBatchTreeSlotDesc* slots,
                                   uint32_t n_slots, uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes,
                                   uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                                   float softmax_scale, const uint16_t* gate_bf16) {
    constexpr const char* fn = "mg_full_attn_tree_mma_batch";
    if (rows == 0u || n_slots == 0u) return Status::Ok();
    if (Status st = check_rows_shape(fn, rows, q_heads, kv_heads, head_dim); !st.ok()) return st;
    if (Status st = check_pool(fn, kv); !st.ok()) return st;
    return launch_batch(fn, stream,
                        full_args(q_bf16, k_step_bf16, v_step_bf16, kv, out_bf16, gate_bf16, nullptr, rows, q_heads,
                                  kv_heads, softmax_scale),
                        slots, n_slots, true, partial_f32, partial_bytes);
}

Status mg_tree_attn_mma_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_tree_attn_mma_kernel_attrs_for_test", "null out");
    const void* fns[] = {
        reinterpret_cast<const void*>(&mg_tree_attn_mma_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_mma_kernel<true>),
        reinterpret_cast<const void*>(&mg_tree_attn_mma_combine_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_mma_combine_kernel<true>),
        reinterpret_cast<const void*>(&mg_tree_attn_mma_batch_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_mma_batch_kernel<true>),
        reinterpret_cast<const void*>(&mg_tree_attn_mma_batch_combine_kernel<false>),
        reinterpret_cast<const void*>(&mg_tree_attn_mma_batch_combine_kernel<true>),
    };
    constexpr uint32_t count = static_cast<uint32_t>(sizeof(fns) / sizeof(fns[0]));
    static_assert(count == kMgTreeMmaNumKernels, "audit list");
    uint32_t mx_lb = 0u, mx_regs = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_tree_attn_mma_kernel_attrs_for_test: ") + cudaGetErrorString(e));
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

} // namespace stator::muse_glimmer::kernels
