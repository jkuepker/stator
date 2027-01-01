// src/models/muse_glimmer/kernels/mg_prefill_attn_mma.cu — Wave G12 Lane P2: fast-math GQA-grouped flash prefill
// attention with optional fused attn_gate (sm_121a).
//
// Fast-math TU (NAME_WE "mg_prefill_attn_mma" matches CMake fast-math rule (_mma|_prefill|_screen)$):
// replaces software libdevice exp2f with SM121 hardware MUFU ex2.approx.ftz.f32 and 1 / l with rcp.approx.ftz.f32,
// and optionally fuses out = out * sigmoid(gate) in registers before the final BF16 store.
// Warp MMA only (mma.sync m16n8k16 BF16, ldmatrix, cp.async) — NO tcgen05 / TMEM. STACK:0 LOCAL:0.

#include "mg_prefill_attn.hpp"
#include "../mg_c2r1_helpers.hpp"

#include <cuda_runtime.h>

#include <climits>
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

// =====================================================================================================================
// Tile configuration
// =====================================================================================================================
constexpr uint32_t kGRowBytes = kMgGqaPrefillSmemRowBytes;  // 128 BF16 + 16 B pad => conflict-free ldmatrix rows
constexpr float    kLog2e     = 1.4426950408889634f;

template <uint32_t kWarps>
struct GqaMmaCfg {
    static constexpr uint32_t kThreads    = 32u * kWarps;
    static constexpr uint32_t kBM         = 16u * kWarps;     // M rows (position, grouped head) per CTA
    static constexpr uint32_t kBK         = 8u * kWarps;      // keys per tile
    static constexpr uint32_t kNT         = kBK / 8u;         // score n-tiles per warp
    static constexpr uint32_t kKS         = kBK / 16u;        // P @ V k-steps per tile
    static constexpr uint32_t kTileBytes  = kBK * kGRowBytes; // one K (or V) tile
    static constexpr uint32_t kStageBytes = 2u * kTileBytes;  // K tile then V tile
    static constexpr uint32_t kFlagOff    = 2u * kStageBytes; // per-stage key validity bytes (paged)
    static constexpr uint32_t kSmemBytes  = kFlagOff + 2u * kBK;
    static_assert(kWarps == 4u || kWarps == 8u, "4 or 8 warps");
    static_assert(kBM * kGRowBytes == kStageBytes, "the Q tile aliases exactly one stage");
    static_assert(kThreads == 4u * kBK, "4 loader threads per key (4 x 16 B of K and of V each)");
    static_assert(kBM * 16u == 8u * kThreads, "8 Q / O 16-byte chunks per thread");
    static_assert(kKS * 16u == kBK && kNT % 2u == 0u, "tile shape");
    static_assert(kSmemBytes == mg_prefill_gqa_attn_smem_bytes(kWarps), "header SMEM formula");
};

struct GqaMmaArgs {
    const uint16_t* q;
    const uint16_t* k_chunk;     // SWA: chunk rows (positions base ..)
    const uint16_t* v_chunk;
    const uint16_t* k_ring;      // SWA: committed history, slot p % ring_cap
    const uint16_t* v_ring;
    const uint16_t* k_pool;      // paged
    const uint16_t* v_pool;
    const int32_t*  block_table;
    const uint16_t* gate;        // optional fused attn_gate (same layout as out); nullptr => ungated
    uint16_t*       out;
    uint32_t        T;
    uint32_t        G;           // q_heads / kv_heads
    uint32_t        q_heads;
    uint32_t        kv_heads;
    int32_t         base;        // SWA: hist_len; full: pos0 (chunk row t has position base + t)
    uint32_t        ring_cap;
    uint32_t        window;
    uint32_t        page_tokens;
    uint32_t        num_pages;
    uint32_t        max_blocks;
    float           scale_log2;  // softmax_scale * log2(e)
    uint32_t        align_mask;  // 8- / 4-warp SWA: 0 = per-CTA tile grid, 63 = absolute 64-key grid
};

// =====================================================================================================================
// Device primitives (sm_80+ PTX; built for sm_121a)
// =====================================================================================================================
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
#else
    r = exp2f(x);
#endif
    return r;
}

__device__ __forceinline__ float fast_rcp(float x) {
    float r = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
#else
    r = 1.0f / x;
#endif
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float g) {
    return fast_rcp(1.0f + fast_exp2f(-g * kLog2e));
}

__device__ __forceinline__ float bf2f_u16(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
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

// =====================================================================================================================
// Attention geometry
// =====================================================================================================================
template <bool kPaged>
__device__ __forceinline__ int32_t gqa_mma_key_lo(const GqaMmaArgs& a, int32_t qp) {
    if constexpr (kPaged) {
        return 0;
    } else {
        return mg_c2r1_swa_key_lo(qp, a.base, a.ring_cap, a.window);
    }
}

template <bool kPaged>
__device__ __forceinline__ bool gqa_mma_kv_rows(const GqaMmaArgs& a, uint32_t p, uint32_t g, const uint16_t** kr,
                                                const uint16_t** vr) {
    const uint64_t width = uint64_t(a.kv_heads) * kMgHeadDim;
    bool           ok    = true;
    if constexpr (kPaged) {
        const uint32_t page = p / a.page_tokens;
        const int32_t  ent  = page < a.max_blocks ? __ldg(a.block_table + page) : -1;
        ok                  = ent >= 0 && uint32_t(ent) < a.num_pages;
        if (ok) {
            const uint64_t off = (uint64_t(uint32_t(ent)) * a.page_tokens + (p - page * a.page_tokens)) * width +
                                 uint64_t(g) * kMgHeadDim;
            *kr = a.k_pool + off;
            *vr = a.v_pool + off;
        }
    } else {
        const uint32_t base = uint32_t(a.base);
        if (p < base) {
            const uint64_t off = uint64_t(p % a.ring_cap) * width + uint64_t(g) * kMgHeadDim;
            *kr                = a.k_ring + off;
            *vr                = a.v_ring + off;
        } else {
            const uint64_t off = uint64_t(p - base) * width + uint64_t(g) * kMgHeadDim;
            *kr                = a.k_chunk + off;
            *vr                = a.v_chunk + off;
        }
    }
    return ok;
}

template <bool kPaged, uint32_t kWarps>
__device__ __forceinline__ bool gqa_mma_issue_kv(const GqaMmaArgs& a, uint32_t g, uint32_t s_stage,
                                                 uint8_t* flags_stage, int64_t t0, int64_t key_min, int64_t blk_hi,
                                                 uint32_t tid) {
    using C              = GqaMmaCfg<kWarps>;
    const uint32_t  key  = tid >> 2, sub = tid & 3u;
    const int64_t   p    = t0 + int64_t(key);
    const uint16_t* kr   = a.q;  // valid dummy source for zero-fill copies (never read)
    const uint16_t* vr   = a.q;
    bool            have = false;
    if (p >= key_min && p < blk_hi) have = gqa_mma_kv_rows<kPaged>(a, uint32_t(p), g, &kr, &vr);
    const uint32_t sz = have ? 16u : 0u;
    const uint32_t dk = s_stage + key * kGRowBytes, dv = dk + C::kTileBytes;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t part = i * 4u + sub;
        cp_async16(dk + part * 16u, have ? kr + part * 8u : kr, sz);
        cp_async16(dv + part * 16u, have ? vr + part * 8u : vr, sz);
    }
    if constexpr (kPaged) {
        if (sub == 0u) flags_stage[key] = have ? uint8_t(1u) : uint8_t(0u);
    }
    return have || p >= blk_hi;
}

// =====================================================================================================================
// Kernel
// =====================================================================================================================
template <bool kPaged, uint32_t kWarps, bool kGated>
__launch_bounds__(GqaMmaCfg<kWarps>::kThreads)
__global__ void mg_prefill_gqa_attn_mma_kernel(const GqaMmaArgs a) {
    using C = GqaMmaCfg<kWarps>;
    extern __shared__ __align__(16) uint8_t gqa_smem[];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t grp = lane >> 2, tig = lane & 3u;
    const uint32_t g      = blockIdx.y;
    const uint32_t n_flat = a.T * a.G;
    const uint32_t f0     = (gridDim.x - 1u - blockIdx.x) * C::kBM;  // latest positions (most keys) first
    const uint32_t f_end  = (f0 + C::kBM < n_flat) ? f0 + C::kBM : n_flat;
    const uint64_t q_ld   = uint64_t(a.q_heads) * kMgHeadDim;
    const uint32_t head0  = g * a.G;
    const uint32_t s_base = smem_u32(gqa_smem);
    const uint32_t s_q    = s_base + C::kStageBytes;  // Q tile aliases stage 1 (free until tile 1 is issued)
    uint8_t* const flags  = gqa_smem + C::kFlagOff;

    // ---- Q tile (cp.async, zero rows beyond n_flat)
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t  c = tid + i * C::kThreads, row = c >> 4, part = c & 15u, f = f0 + row;
        const uint16_t* src = a.q;
        uint32_t        sz  = 0u;
        if (f < f_end) {
            const uint32_t t = f / a.G;
            src = a.q + uint64_t(t) * q_ld + uint64_t(head0 + (f - t * a.G)) * kMgHeadDim + part * 8u;
            sz  = 16u;
        }
        cp_async16(s_q + row * kGRowBytes + part * 16u, src, sz);
    }

    // ---- CTA key range: [key_lo(first position), last position + 1)
    const int32_t  qp_first = a.base + int32_t(f0 / a.G);
    const int32_t  qp_last  = a.base + int32_t((f_end - 1u) / a.G);
    const int32_t  blk_lo   = gqa_mma_key_lo<kPaged>(a, qp_first);
    const int32_t  lo_max   = gqa_mma_key_lo<kPaged>(a, qp_last);
    const int64_t  blk_hi   = int64_t(qp_last) + 1;
    const int32_t  t_base   = mg_c2r1_tile_anchor(blk_lo, a.align_mask);
    const uint32_t n_tiles  = uint32_t((blk_hi - int64_t(t_base) + int64_t(C::kBK) - 1) / int64_t(C::kBK));

    // Keys in [t_base, blk_lo) are masked for every row: zero-filled, never read (the ring may hold nothing there).
    bool v_cur = gqa_mma_issue_kv<kPaged, kWarps>(a, g, s_base, flags, int64_t(t_base), int64_t(blk_lo), blk_hi, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // ---- Q A-fragments (16 M rows x 128 d per warp) stay in registers for the whole key loop
    uint32_t qf[8][4];
    {
        const uint32_t addr = s_q + (warp * 16u + (lane & 15u)) * kGRowBytes + (lane >> 4) * 16u;
#pragma unroll
        for (uint32_t kk = 0; kk < 8u; ++kk) ldsm_x4(qf[kk], addr + kk * 32u);
    }
    const uint32_t fA  = f0 + warp * 16u + grp, fB = fA + 8u;
    const int32_t  qpA = fA < f_end ? a.base + int32_t(fA / a.G) : -1;
    const int32_t  qpB = fB < f_end ? a.base + int32_t(fB / a.G) : -1;
    const int32_t  loA = gqa_mma_key_lo<kPaged>(a, qpA < 0 ? 0 : qpA);
    const int32_t  loB = gqa_mma_key_lo<kPaged>(a, qpB < 0 ? 0 : qpB);
    __syncthreads();  // every warp holds its Q fragments => stage 1 may be overwritten

    float o[16][4];
#pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    for (uint32_t it = 0; it < n_tiles; ++it) {
        const uint32_t st = it & 1u;
        const int64_t  t0 = int64_t(t_base) + int64_t(it) * int64_t(C::kBK);
        bool           v_next = true;
        if (it + 1u < n_tiles)
            v_next = gqa_mma_issue_kv<kPaged, kWarps>(a, g, s_base + (st ^ 1u) * C::kStageBytes,
                                                      flags + (st ^ 1u) * C::kBK, t0 + int64_t(C::kBK),
                                                      int64_t(blk_lo), blk_hi, tid);
        cp_async_commit();
        cp_async_wait<1>();
        bool all_valid = true;
        if constexpr (kPaged) {
            all_valid = __syncthreads_and(v_cur ? 1 : 0) != 0;
        } else {
            __syncthreads();
            (void)v_cur;
        }
        v_cur = v_next;

        const uint32_t s_k = s_base + st * C::kStageBytes, s_v = s_k + C::kTileBytes;

        // ---- S = Q K^T
        float s[C::kNT][4];
#pragma unroll
        for (uint32_t i = 0; i < C::kNT; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
#pragma unroll
        for (uint32_t k2 = 0; k2 < 4u; ++k2) {
#pragma unroll
            for (uint32_t nt = 0; nt < C::kNT; ++nt) {
                uint32_t b[4];
                ldsm_x4(b, s_k + (nt * 8u + (lane & 7u)) * kGRowBytes + k2 * 64u + (lane >> 3) * 16u);
                mma_bf16(s[nt], qf[2u * k2][0], qf[2u * k2][1], qf[2u * k2][2], qf[2u * k2][3], b[0], b[1]);
                mma_bf16(s[nt], qf[2u * k2 + 1u][0], qf[2u * k2 + 1u][1], qf[2u * k2 + 1u][2], qf[2u * k2 + 1u][3],
                         b[2], b[3]);
            }
        }

        // ---- scale (log2 domain) + mask
        const bool full_tile = all_valid && t0 >= int64_t(lo_max) && t0 + int64_t(C::kBK) - 1 <= int64_t(qp_first);
        if (full_tile) {
#pragma unroll
            for (uint32_t nt = 0; nt < C::kNT; ++nt) {
#pragma unroll
                for (uint32_t c = 0; c < 4u; ++c) s[nt][c] *= a.scale_log2;
            }
        } else {
            const int64_t kb   = int64_t(C::kBK);
            const int64_t hA64 = int64_t(qpA) - t0, hB64 = int64_t(qpB) - t0;
            const int64_t lA64 = int64_t(loA) - t0, lB64 = int64_t(loB) - t0;
            const int32_t hiA  = int32_t(hA64 < -1 ? -1 : (hA64 > kb ? kb : hA64));
            const int32_t hiB  = int32_t(hB64 < -1 ? -1 : (hB64 > kb ? kb : hB64));
            const int32_t loAr = int32_t(lA64 < 0 ? 0 : (lA64 > kb ? kb : lA64));
            const int32_t loBr = int32_t(lB64 < 0 ? 0 : (lB64 > kb ? kb : lB64));
#pragma unroll
            for (uint32_t nt = 0; nt < C::kNT; ++nt) {
#pragma unroll
                for (uint32_t c = 0; c < 4u; ++c) {
                    const int32_t j   = int32_t(nt * 8u + tig * 2u + (c & 1u));
                    bool          vis = c < 2u ? (j >= loAr && j <= hiA) : (j >= loBr && j <= hiB);
                    if constexpr (kPaged) vis = vis && flags[st * C::kBK + uint32_t(j)] != uint8_t(0);
                    s[nt][c] = vis ? s[nt][c] * a.scale_log2 : -INFINITY;
                }
            }
        }

        // ---- online softmax using SM121 MUFU ex2.approx.ftz.f32
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (uint32_t nt = 0; nt < C::kNT; ++nt) {
            mxA = fmaxf(mxA, fmaxf(s[nt][0], s[nt][1]));
            mxB = fmaxf(mxB, fmaxf(s[nt][2], s[nt][3]));
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xFFFFFFFFu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xFFFFFFFFu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xFFFFFFFFu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xFFFFFFFFu, mxB, 2));
        const float nA  = fmaxf(mA, mxA), nB = fmaxf(mB, mxB);
        const float uA  = nA == -INFINITY ? 0.0f : nA, uB = nB == -INFINITY ? 0.0f : nB;
        const float alA = mA == -INFINITY ? 0.0f : fast_exp2f(mA - uA);
        const float alB = mB == -INFINITY ? 0.0f : fast_exp2f(mB - uB);
        mA = nA;
        mB = nB;
        float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
        for (uint32_t nt = 0; nt < C::kNT; ++nt) {
            s[nt][0] = fast_exp2f(s[nt][0] - uA);  // masked (-inf) => +0
            s[nt][1] = fast_exp2f(s[nt][1] - uA);
            s[nt][2] = fast_exp2f(s[nt][2] - uB);
            s[nt][3] = fast_exp2f(s[nt][3] - uB);
            sumA += s[nt][0] + s[nt][1];
            sumB += s[nt][2] + s[nt][3];
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;
#pragma unroll
        for (uint32_t dn = 0; dn < 16u; ++dn) {
            o[dn][0] *= alA;
            o[dn][1] *= alA;
            o[dn][2] *= alB;
            o[dn][3] *= alB;
        }

        // ---- O += P V
#pragma unroll
        for (uint32_t kk = 0; kk < C::kKS; ++kk) {
            const uint32_t pa0  = pack_bf2(s[2u * kk][0], s[2u * kk][1]);
            const uint32_t pa1  = pack_bf2(s[2u * kk][2], s[2u * kk][3]);
            const uint32_t pa2  = pack_bf2(s[2u * kk + 1u][0], s[2u * kk + 1u][1]);
            const uint32_t pa3  = pack_bf2(s[2u * kk + 1u][2], s[2u * kk + 1u][3]);
            const uint32_t vrow = s_v + (kk * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u) * kGRowBytes +
                                  (lane >> 4) * 16u;
#pragma unroll
            for (uint32_t d2 = 0; d2 < 8u; ++d2) {
                uint32_t b[4];
                ldsm_x4_trans(b, vrow + d2 * 32u);
                mma_bf16(o[2u * d2], pa0, pa1, pa2, pa3, b[0], b[1]);
                mma_bf16(o[2u * d2 + 1u], pa0, pa1, pa2, pa3, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    // ---- normalise (fast rcp.approx.ftz.f32), optional fused attn_gate, stage BF16 O rows in SMEM
    lA += __shfl_xor_sync(0xFFFFFFFFu, lA, 1);
    lA += __shfl_xor_sync(0xFFFFFFFFu, lA, 2);
    lB += __shfl_xor_sync(0xFFFFFFFFu, lB, 1);
    lB += __shfl_xor_sync(0xFFFFFFFFu, lB, 2);
    const bool  okA = lA > 0.0f && mA != -INFINITY;
    const bool  okB = lB > 0.0f && mB != -INFINITY;
    const float iA  = okA ? fast_rcp(lA) : 0.0f;
    const float iB  = okB ? fast_rcp(lB) : 0.0f;
    {
        uint8_t* const rowA = gqa_smem + (warp * 16u + grp) * kGRowBytes + tig * 4u;
        uint8_t* const rowB = rowA + 8u * kGRowBytes;
        const uint16_t* gA  = nullptr;
        const uint16_t* gB  = nullptr;
        if constexpr (kGated) {
            if (fA < f_end) {
                const uint32_t tA = fA / a.G;
                gA = a.gate + uint64_t(tA) * q_ld + uint64_t(head0 + (fA - tA * a.G)) * kMgHeadDim + tig * 2u;
            }
            if (fB < f_end) {
                const uint32_t tB = fB / a.G;
                gB = a.gate + uint64_t(tB) * q_ld + uint64_t(head0 + (fB - tB * a.G)) * kMgHeadDim + tig * 2u;
            }
        }
#pragma unroll
        for (uint32_t dn = 0; dn < 16u; ++dn) {
            float oA0 = okA ? o[dn][0] * iA : 0.0f;
            float oA1 = okA ? o[dn][1] * iA : 0.0f;
            float oB0 = okB ? o[dn][2] * iB : 0.0f;
            float oB1 = okB ? o[dn][3] * iB : 0.0f;
            if constexpr (kGated) {
                if (okA && gA != nullptr) {
                    const uint32_t gb = *reinterpret_cast<const uint32_t*>(gA + dn * 8u);
                    oA0 *= fast_sigmoid(bf2f_u16(uint16_t(gb & 0xFFFFu)));
                    oA1 *= fast_sigmoid(bf2f_u16(uint16_t(gb >> 16)));
                }
                if (okB && gB != nullptr) {
                    const uint32_t gb = *reinterpret_cast<const uint32_t*>(gB + dn * 8u);
                    oB0 *= fast_sigmoid(bf2f_u16(uint16_t(gb & 0xFFFFu)));
                    oB1 *= fast_sigmoid(bf2f_u16(uint16_t(gb >> 16)));
                }
            }
            *reinterpret_cast<uint32_t*>(rowA + dn * 16u) = pack_bf2(oA0, oA1);
            *reinterpret_cast<uint32_t*>(rowB + dn * 16u) = pack_bf2(oB0, oB1);
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t c = tid + i * C::kThreads, row = c >> 4, part = c & 15u, f = f0 + row;
        if (f < f_end) {
            const uint32_t t   = f / a.G;
            uint16_t*      dst = a.out + uint64_t(t) * q_ld + uint64_t(head0 + (f - t * a.G)) * kMgHeadDim + part * 8u;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(gqa_smem + row * kGRowBytes + part * 16u);
        }
    }
}

// =====================================================================================================================
// Round 1 KV-reuse kernel (paged full attention): 16 warps x 16 M rows = 256 M rows (16 positions at G = 16) per
// streamed K / V tile. Twice the Q positions of the 8-warp kernel share every K / V tile (half the K / V global -> SMEM
// traffic per row), and paged full attention always anchors tiles at key 0 => 0-bit identical to the 8-warp kernel
// while running 10-23% faster. C2R1 (swa_bm192, rollback STATOR_NO_MG_C2R1_SWA_BM192=1): SWA layers use it too, with
// tiles on the absolute 64-key grid => 0-bit identical to the 8-warp kernel with swa_align_tiles, and to the legacy
// 8-warp kernel while the window has not moved (hist + T <= window).
// Register hygiene: keep loop-invariant pointers/offsets out of the K-tile loop and pack softmax P[8][4] -> bf16x2[16]
// before O += P V so all 512 threads fit <= 128 regs with STACK:0 LOCAL:0.
struct GqaReuseCfg {
    static constexpr uint32_t kWarps     = kMgGqaKvReuseWarps;
    static constexpr uint32_t kThreads   = 32u * kWarps;       // 384 threads => 168-reg hardware ceiling (STACK:0)
    static constexpr uint32_t kBM        = 16u * kWarps;       // 192 M rows (12 positions at G = 16)
    static constexpr uint32_t kBK        = 64u;
    static constexpr uint32_t kNT        = kBK / 8u;
    static constexpr uint32_t kKS        = kBK / 16u;
    static constexpr uint32_t kLPK       = 4u;                 // 256 loader threads (4 per key, 4 x 16B chunks each)
    static constexpr uint32_t kCPT       = 16u / kLPK;
    static constexpr uint32_t kLoadThrs  = kLPK * kBK;
    static constexpr uint32_t kQRowBytes = 256u;
    static constexpr uint32_t kKOff      = kBM * kQRowBytes;
    static constexpr uint32_t kVOff      = kKOff + kBK * kGRowBytes;
    static constexpr uint32_t kFlagOff   = kVOff + kBK * kGRowBytes;
    static constexpr uint32_t kSmemBytes = kFlagOff + kBK;
    static_assert(kLPK * kCPT == 16u && kLoadThrs <= kThreads, "loader partition");
    static_assert(kBM * 16u == 8u * kThreads, "8 Q / O 16-byte chunks per thread");
    static_assert(kSmemBytes == kMgGqaKvReuseSmemBytes && kSmemBytes <= 99u * 1024u, "header SMEM formula / GB10 limit");
};

// Byte offset of 16-byte chunk `part` of Q / O row `row` (rotated: 8 consecutive rows of one part hit 8 distinct bank groups).
__device__ __forceinline__ uint32_t reuse_q_off(uint32_t row, uint32_t part) {
    return row * GqaReuseCfg::kQRowBytes + ((part + row) & 15u) * 16u;
}

// First visible key of the CTA (that of its first grouped row; paged full attention: 0).
template <bool kPaged>
__device__ __forceinline__ int32_t reuse_key_min(const GqaMmaArgs& a) {
    const uint32_t f0 = (gridDim.x - 1u - blockIdx.x) * GqaReuseCfg::kBM;
    return gqa_mma_key_lo<kPaged>(a, a.base + int32_t(f0 / a.G));
}

// First key of the CTA's tile grid, on the absolute 64-key grid.
template <bool kPaged>
__device__ __forceinline__ int32_t reuse_t_base(const GqaMmaArgs& a) {
    return mg_c2r1_tile_anchor(reuse_key_min<kPaged>(a), GqaReuseCfg::kBK - 1u);
}

// Issues the K (kV = false; also writes the paged validity bytes) or V tile of keys [t0, t0 + 64) into s_dst. Keys
// outside [key_min, blk_hi) are zero-filled. Returns false when this thread's key is inside the range but unmapped.
template <bool kPaged, bool kV>
__device__ __forceinline__ bool reuse_issue(const GqaMmaArgs& a, uint32_t g, uint32_t s_dst, uint8_t* flags, int32_t t0,
                                            int32_t key_min, int32_t blk_hi, uint32_t tid) {
    using C = GqaReuseCfg;
    if (tid >= C::kLoadThrs) return true;
    const uint32_t  key  = tid / C::kLPK, sub = tid % C::kLPK;
    const int32_t   p    = t0 + int32_t(key);
    const uint16_t* kr   = a.q;  // valid dummy source for zero-fill copies (never read)
    const uint16_t* vr   = a.q;
    bool            have = false;
    if (p >= key_min && p < blk_hi) have = gqa_mma_kv_rows<kPaged>(a, uint32_t(p), g, &kr, &vr);
    const uint16_t* src = kV ? vr : kr;
    const uint32_t  sz  = have ? 16u : 0u;
#pragma unroll
    for (uint32_t i = 0; i < C::kCPT; ++i) {
        const uint32_t part = i * C::kLPK + sub;
        cp_async16(s_dst + key * kGRowBytes + part * 16u, have ? src + part * 8u : src, sz);
    }
    if constexpr (kPaged && !kV) {
        if (sub == 0u) flags[key] = have ? uint8_t(1u) : uint8_t(0u);
    }
    return have || p >= blk_hi;
}

template <bool kPaged, bool kGated>
__launch_bounds__(GqaReuseCfg::kThreads, 1)
__global__ void mg_prefill_gqa_attn_kvreuse_kernel(const GqaMmaArgs a) {
    using C = GqaReuseCfg;
    extern __shared__ __align__(16) uint8_t gqa_smem[];

    const uint32_t s_base = smem_u32(gqa_smem);
    const uint32_t n_tiles = [&]() -> uint32_t {
        const uint32_t tid    = threadIdx.x;
        const uint32_t g      = blockIdx.y;
        const uint32_t n_flat = a.T * a.G;
        const uint32_t f0     = (gridDim.x - 1u - blockIdx.x) * C::kBM;
        const uint32_t f_end  = (f0 + C::kBM < n_flat) ? f0 + C::kBM : n_flat;
        const uint64_t q_ld   = uint64_t(a.q_heads) * kMgHeadDim;
        const uint32_t head0  = g * a.G;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t  c = tid + i * C::kThreads, row = c >> 4, part = c & 15u, f = f0 + row;
            const uint16_t* src = a.q;
            uint32_t        sz  = 0u;
            if (f < f_end) {
                const uint32_t t = f / a.G;
                src = a.q + uint64_t(t) * q_ld + uint64_t(head0 + (f - t * a.G)) * kMgHeadDim + part * 8u;
                sz  = 16u;
            }
            cp_async16(s_base + reuse_q_off(row, part), src, sz);
        }
        const int32_t qp_last = a.base + int32_t((f_end - 1u) / a.G);
        const int32_t blk_hi  = qp_last + 1;
        return uint32_t((blk_hi - reuse_t_base<kPaged>(a) + int32_t(C::kBK) - 1) / int32_t(C::kBK));
    }();

    bool all_valid;
    {
        const uint32_t n_flat = a.T * a.G;
        const uint32_t f0     = (gridDim.x - 1u - blockIdx.x) * C::kBM;
        const uint32_t f_end  = (f0 + C::kBM < n_flat) ? f0 + C::kBM : n_flat;
        const int32_t  blk_hi = a.base + int32_t((f_end - 1u) / a.G) + 1;
        const bool     k_ok   = reuse_issue<kPaged, false>(a, blockIdx.y, s_base + C::kKOff, gqa_smem + C::kFlagOff,
                                                           reuse_t_base<kPaged>(a), reuse_key_min<kPaged>(a), blk_hi,
                                                           threadIdx.x);
        cp_async_commit();
        cp_async_wait<0>();
        all_valid = __syncthreads_and((!kPaged || k_ok) ? 1 : 0) != 0;  // SWA has no validity bytes
    }

    float o[16][4];
#pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    for (uint32_t it = 0; it < n_tiles; ++it) {
        const int32_t t0 = reuse_t_base<kPaged>(a) + int32_t(it * C::kBK);
        {
            const uint32_t n_flat = a.T * a.G;
            const uint32_t f0     = (gridDim.x - 1u - blockIdx.x) * C::kBM;
            const uint32_t f_end  = (f0 + C::kBM < n_flat) ? f0 + C::kBM : n_flat;
            const int32_t  blk_hi = a.base + int32_t((f_end - 1u) / a.G) + 1;
            (void)reuse_issue<kPaged, true>(a, blockIdx.y, s_base + C::kVOff, gqa_smem + C::kFlagOff, t0,
                                            reuse_key_min<kPaged>(a), blk_hi, threadIdx.x);
            cp_async_commit();
        }

        uint32_t p_bf2[C::kKS][4];
        {
            const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
            const uint32_t s_k  = s_base + C::kKOff;
            float          s[C::kNT][4];
#pragma unroll
            for (uint32_t i = 0; i < C::kNT; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
#pragma unroll
            for (uint32_t ks = 0; ks < 8u; ++ks) {
                uint32_t q[4];
                ldsm_x4(q, s_base + reuse_q_off(warp * 16u + (lane & 15u), 2u * ks + (lane >> 4)));
#pragma unroll
                for (uint32_t np = 0; np < C::kNT / 2u; ++np) {
                    uint32_t b[4];
                    ldsm_x4(b, s_k + (np * 16u + (lane >> 4) * 8u + (lane & 7u)) * kGRowBytes + ks * 32u +
                                   ((lane >> 3) & 1u) * 16u);
                    mma_bf16(s[2u * np], q[0], q[1], q[2], q[3], b[0], b[1]);
                    mma_bf16(s[2u * np + 1u], q[0], q[1], q[2], q[3], b[2], b[3]);
                }
            }

            const uint32_t n_flat   = a.T * a.G;
            const uint32_t f0       = (gridDim.x - 1u - blockIdx.x) * C::kBM;
            const int32_t  qp_first = a.base + int32_t(f0 / a.G);
            bool           full_tile = all_valid && t0 + int32_t(C::kBK) - 1 <= qp_first;
            if constexpr (!kPaged) {  // no row's window may start inside the tile
                const uint32_t f_last = (f0 + C::kBM < n_flat ? f0 + C::kBM : n_flat) - 1u;
                full_tile = full_tile && t0 >= gqa_mma_key_lo<kPaged>(a, a.base + int32_t(f_last / a.G));
            }
            if (full_tile) {
#pragma unroll
                for (uint32_t nt = 0; nt < C::kNT; ++nt) {
#pragma unroll
                    for (uint32_t c = 0; c < 4u; ++c) s[nt][c] *= a.scale_log2;
                }
            } else {
                const uint32_t       f_end = (f0 + C::kBM < n_flat) ? f0 + C::kBM : n_flat;
                const uint32_t       grp = lane >> 2, tig = lane & 3u;
                const uint32_t       fA = f0 + warp * 16u + grp, fB = fA + 8u;
                const int32_t        qpA   = fA < f_end ? a.base + int32_t(fA / a.G) : -1;
                const int32_t        qpB   = fB < f_end ? a.base + int32_t(fB / a.G) : -1;
                const int32_t        hiA   = qpA - t0;
                const int32_t        hiB   = qpB - t0;
                const int32_t        loA   = gqa_mma_key_lo<kPaged>(a, qpA < 0 ? 0 : qpA) - t0;  // paged: <= 0
                const int32_t        loB   = gqa_mma_key_lo<kPaged>(a, qpB < 0 ? 0 : qpB) - t0;
                const uint8_t* const flags = gqa_smem + C::kFlagOff;
#pragma unroll
                for (uint32_t nt = 0; nt < C::kNT; ++nt) {
#pragma unroll
                    for (uint32_t c = 0; c < 4u; ++c) {
                        const int32_t j   = int32_t(nt * 8u + tig * 2u + (c & 1u));
                        bool          vis = c < 2u ? (j <= hiA) : (j <= hiB);
                        if constexpr (kPaged) vis = vis && flags[uint32_t(j)] != uint8_t(0);
                        else vis = vis && j >= (c < 2u ? loA : loB);
                        s[nt][c] = vis ? s[nt][c] * a.scale_log2 : -INFINITY;
                    }
                }
            }

            // ---- online softmax (identical to 8-warp), then immediately pack P into 16 bf16x2 regs
            float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
            for (uint32_t nt = 0; nt < C::kNT; ++nt) {
                mxA = fmaxf(mxA, fmaxf(s[nt][0], s[nt][1]));
                mxB = fmaxf(mxB, fmaxf(s[nt][2], s[nt][3]));
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xFFFFFFFFu, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xFFFFFFFFu, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xFFFFFFFFu, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xFFFFFFFFu, mxB, 2));
            const float nA  = fmaxf(mA, mxA), nB = fmaxf(mB, mxB);
            const float uA  = nA == -INFINITY ? 0.0f : nA, uB = nB == -INFINITY ? 0.0f : nB;
            const float alA = mA == -INFINITY ? 0.0f : fast_exp2f(mA - uA);
            const float alB = mB == -INFINITY ? 0.0f : fast_exp2f(mB - uB);
            mA = nA;
            mB = nB;
            float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
            for (uint32_t kk = 0; kk < C::kKS; ++kk) {
                const float e00 = fast_exp2f(s[2u * kk][0] - uA);
                const float e01 = fast_exp2f(s[2u * kk][1] - uA);
                const float e02 = fast_exp2f(s[2u * kk][2] - uB);
                const float e03 = fast_exp2f(s[2u * kk][3] - uB);
                const float e10 = fast_exp2f(s[2u * kk + 1u][0] - uA);
                const float e11 = fast_exp2f(s[2u * kk + 1u][1] - uA);
                const float e12 = fast_exp2f(s[2u * kk + 1u][2] - uB);
                const float e13 = fast_exp2f(s[2u * kk + 1u][3] - uB);
                sumA += e00 + e01;
                sumA += e10 + e11;
                sumB += e02 + e03;
                sumB += e12 + e13;
                p_bf2[kk][0] = pack_bf2(e00, e01);
                p_bf2[kk][1] = pack_bf2(e02, e03);
                p_bf2[kk][2] = pack_bf2(e10, e11);
                p_bf2[kk][3] = pack_bf2(e12, e13);
            }
            lA = lA * alA + sumA;
            lB = lB * alB + sumB;
#pragma unroll
            for (uint32_t dn = 0; dn < 16u; ++dn) {
                o[dn][0] *= alA;
                o[dn][1] *= alA;
                o[dn][2] *= alB;
                o[dn][3] *= alB;
            }
        }

        // ---- V(it) visible; K(it + 1) lands during O += P V
        cp_async_wait<0>();
        __syncthreads();
        bool k_ok = true;
        if (it + 1u < n_tiles) {
            const uint32_t n_flat = a.T * a.G;
            const uint32_t f0     = (gridDim.x - 1u - blockIdx.x) * C::kBM;
            const uint32_t f_end  = (f0 + C::kBM < n_flat) ? f0 + C::kBM : n_flat;
            const int32_t  blk_hi = a.base + int32_t((f_end - 1u) / a.G) + 1;
            k_ok = reuse_issue<kPaged, false>(a, blockIdx.y, s_base + C::kKOff, gqa_smem + C::kFlagOff,
                                              t0 + int32_t(C::kBK), reuse_key_min<kPaged>(a), blk_hi, threadIdx.x);
        }
        cp_async_commit();

        {
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t s_v  = s_base + C::kVOff;
#pragma unroll
            for (uint32_t kk = 0; kk < C::kKS; ++kk) {
                const uint32_t vrow = s_v + (kk * 16u + (lane & 15u)) * kGRowBytes + (lane >> 4) * 16u;
#pragma unroll
                for (uint32_t d2 = 0; d2 < 8u; ++d2) {
                    uint32_t b[4];
                    ldsm_x4_trans(b, vrow + d2 * 32u);
                    mma_bf16(o[2u * d2], p_bf2[kk][0], p_bf2[kk][1], p_bf2[kk][2], p_bf2[kk][3], b[0], b[1]);
                    mma_bf16(o[2u * d2 + 1u], p_bf2[kk][0], p_bf2[kk][1], p_bf2[kk][2], p_bf2[kk][3], b[2], b[3]);
                }
            }
        }
        cp_async_wait<0>();
        if constexpr (kPaged) {
            all_valid = __syncthreads_and(k_ok ? 1 : 0) != 0;
        } else {
            __syncthreads();
            (void)k_ok;
        }
    }

    // ---- normalise, optional fused attn_gate, stage BF16 O rows over the Q tile
    lA += __shfl_xor_sync(0xFFFFFFFFu, lA, 1);
    lA += __shfl_xor_sync(0xFFFFFFFFu, lA, 2);
    lB += __shfl_xor_sync(0xFFFFFFFFu, lB, 1);
    lB += __shfl_xor_sync(0xFFFFFFFFu, lB, 2);
    const bool  okA = lA > 0.0f && mA != -INFINITY;
    const bool  okB = lB > 0.0f && mB != -INFINITY;
    const float iA  = okA ? fast_rcp(lA) : 0.0f;
    const float iB  = okB ? fast_rcp(lB) : 0.0f;
    const uint32_t tid    = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t grp    = lane >> 2, tig = lane & 3u;
    const uint32_t n_flat = a.T * a.G;
    const uint32_t f0     = (gridDim.x - 1u - blockIdx.x) * C::kBM;
    const uint32_t f_end  = (f0 + C::kBM < n_flat) ? f0 + C::kBM : n_flat;
    const uint64_t q_ld   = uint64_t(a.q_heads) * kMgHeadDim;
    const uint32_t head0  = blockIdx.y * a.G;
    {
        const uint32_t  rA = warp * 16u + grp, rB = rA + 8u;
        const uint16_t* gA = nullptr;
        const uint16_t* gB = nullptr;
        if constexpr (kGated) {
            const uint32_t fA = f0 + rA, fB = f0 + rB;
            if (fA < f_end) {
                const uint32_t tA = fA / a.G;
                gA = a.gate + uint64_t(tA) * q_ld + uint64_t(head0 + (fA - tA * a.G)) * kMgHeadDim + tig * 2u;
            }
            if (fB < f_end) {
                const uint32_t tB = fB / a.G;
                gB = a.gate + uint64_t(tB) * q_ld + uint64_t(head0 + (fB - tB * a.G)) * kMgHeadDim + tig * 2u;
            }
        }
#pragma unroll
        for (uint32_t dn = 0; dn < 16u; ++dn) {
            float oA0 = okA ? o[dn][0] * iA : 0.0f;
            float oA1 = okA ? o[dn][1] * iA : 0.0f;
            float oB0 = okB ? o[dn][2] * iB : 0.0f;
            float oB1 = okB ? o[dn][3] * iB : 0.0f;
            if constexpr (kGated) {
                if (okA && gA != nullptr) {
                    const uint32_t gb = *reinterpret_cast<const uint32_t*>(gA + dn * 8u);
                    oA0 *= fast_sigmoid(bf2f_u16(uint16_t(gb & 0xFFFFu)));
                    oA1 *= fast_sigmoid(bf2f_u16(uint16_t(gb >> 16)));
                }
                if (okB && gB != nullptr) {
                    const uint32_t gb = *reinterpret_cast<const uint32_t*>(gB + dn * 8u);
                    oB0 *= fast_sigmoid(bf2f_u16(uint16_t(gb & 0xFFFFu)));
                    oB1 *= fast_sigmoid(bf2f_u16(uint16_t(gb >> 16)));
                }
            }
            *reinterpret_cast<uint32_t*>(gqa_smem + reuse_q_off(rA, dn) + tig * 4u) = pack_bf2(oA0, oA1);
            *reinterpret_cast<uint32_t*>(gqa_smem + reuse_q_off(rB, dn) + tig * 4u) = pack_bf2(oB0, oB1);
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t c = tid + i * C::kThreads, row = c >> 4, part = c & 15u, f = f0 + row;
        if (f < f_end) {
            const uint32_t t   = f / a.G;
            uint16_t*      dst = a.out + uint64_t(t) * q_ld + uint64_t(head0 + (f - t * a.G)) * kMgHeadDim + part * 8u;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(gqa_smem + reuse_q_off(row, part));
        }
    }
}

// =====================================================================================================================
// Host launch
// =====================================================================================================================
template <bool kPaged, uint32_t kWarps, bool kGated>
Status gqa_mma_launch(cudaStream_t stream, const GqaMmaArgs& a, const char* fn) {
    using C              = GqaMmaCfg<kWarps>;
    const cudaError_t ea = cudaFuncSetAttribute(mg_prefill_gqa_attn_mma_kernel<kPaged, kWarps, kGated>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(C::kSmemBytes));
    if (ea != cudaSuccess) {
        (void)cudaGetLastError();
        return Status::Err(ErrorCode::BackendError,
                           std::string(fn) + ": cudaFuncSetAttribute(MaxDynamicSharedMemorySize): " +
                               cudaGetErrorString(ea));
    }
    const dim3 grid((a.T * a.G + C::kBM - 1u) / C::kBM, a.kv_heads);
    mg_prefill_gqa_attn_mma_kernel<kPaged, kWarps, kGated><<<grid, C::kThreads, C::kSmemBytes, stream>>>(a);
    return launch_status(fn);
}

template <bool kPaged, bool kGated>
Status gqa_reuse_launch(cudaStream_t stream, const GqaMmaArgs& a, const char* fn) {
    using C              = GqaReuseCfg;
    const cudaError_t ea = cudaFuncSetAttribute(mg_prefill_gqa_attn_kvreuse_kernel<kPaged, kGated>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(C::kSmemBytes));
    if (ea != cudaSuccess) {
        (void)cudaGetLastError();
        return Status::Err(ErrorCode::BackendError,
                           std::string(fn) + ": cudaFuncSetAttribute(MaxDynamicSharedMemorySize): " +
                               cudaGetErrorString(ea));
    }
    const dim3 grid((a.T * a.G + C::kBM - 1u) / C::kBM, a.kv_heads);
    mg_prefill_gqa_attn_kvreuse_kernel<kPaged, kGated><<<grid, C::kThreads, C::kSmemBytes, stream>>>(a);
    return launch_status(fn);
}

template <bool kPaged>
Status gqa_mma_dispatch(cudaStream_t stream, const GqaMmaArgs& a, const char* fn, bool reuse) {
    const bool gated = a.gate != nullptr;
    if (reuse && mg_prefill_gqa_attn_kv_reuse_selected(a.T, a.q_heads, a.kv_heads)) {
        if (gated) return gqa_reuse_launch<kPaged, true>(stream, a, fn);
        return gqa_reuse_launch<kPaged, false>(stream, a, fn);
    }
    if (mg_prefill_gqa_attn_warps(a.T, a.q_heads, a.kv_heads) == 8u) {
        if (gated) return gqa_mma_launch<kPaged, 8u, true>(stream, a, fn);
        return gqa_mma_launch<kPaged, 8u, false>(stream, a, fn);
    }
    if (gated) return gqa_mma_launch<kPaged, 4u, true>(stream, a, fn);
    return gqa_mma_launch<kPaged, 4u, false>(stream, a, fn);
}

Status check_gqa_mma_common(const char* fn, uint32_t t_rows, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                            const void* q, const void* out, const uint16_t* gate) {
    if (t_rows > kMgMaxPrefillRows) return bad(fn, "t_rows > kMgMaxPrefillRows");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (q_heads == 0u || kv_heads == 0u || q_heads % kv_heads != 0u || q_heads > 65535u)
        return bad(fn, "bad q_heads / kv_heads");
    if (q == nullptr || out == nullptr) return bad(fn, "null q / out");
    if (gate != nullptr) {
        if (!mg_prefill_gqa_aligned16(gate)) return unsupported(fn, "gate_bf16 must be 16-byte aligned");
        const uint64_t  bytes = uint64_t(t_rows) * q_heads * head_dim * sizeof(uint16_t);
        const uintptr_t ga    = reinterpret_cast<uintptr_t>(gate);
        const uintptr_t qa    = reinterpret_cast<uintptr_t>(q);
        if (ga < qa + bytes && qa < ga + bytes) return bad(fn, "gate_bf16 must not alias q_bf16");
    }
    return Status::Ok();
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_prefill_swa_attn_gqa_mma(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_chunk_bf16,
                                   const uint16_t* v_chunk_bf16, const uint16_t* k_ring_bf16,
                                   const uint16_t* v_ring_bf16, uint16_t* out_bf16, uint32_t chunk_len,
                                   int32_t hist_len, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
                                   uint32_t ring_cap, uint32_t window, float softmax_scale,
                                   const uint16_t* gate_bf16, bool kv_reuse, bool swa_bm192, bool swa_align_tiles) {
    constexpr const char* fn = "mg_prefill_swa_attn_gqa_mma";
    if (chunk_len == 0u) return Status::Ok();
    if (Status st = check_gqa_mma_common(fn, chunk_len, num_q_heads, num_kv_heads, head_dim, q_bf16, out_bf16,
                                         gate_bf16);
        !st.ok())
        return st;
    if (hist_len < 0) return bad(fn, "hist_len < 0");
    if (int64_t(hist_len) + chunk_len > int64_t(INT32_MAX)) return bad(fn, "hist_len + chunk_len overflows int32");
    if (ring_cap == 0u || ring_cap < window) return bad(fn, "ring_cap must be >= window and > 0");
    if (k_chunk_bf16 == nullptr || v_chunk_bf16 == nullptr || k_ring_bf16 == nullptr || v_ring_bf16 == nullptr)
        return bad(fn, "null K / V pointer");
    if (!mg_prefill_swa_attn_gqa_eligible(q_bf16, k_chunk_bf16, v_chunk_bf16, k_ring_bf16, v_ring_bf16, out_bf16))
        return unsupported(fn, "q / out / K / V pointers must be 16-byte aligned");
    GqaMmaArgs a{};
    a.q          = q_bf16;
    a.k_chunk    = k_chunk_bf16;
    a.v_chunk    = v_chunk_bf16;
    a.k_ring     = k_ring_bf16;
    a.v_ring     = v_ring_bf16;
    a.gate       = gate_bf16;
    a.out        = out_bf16;
    a.T          = chunk_len;
    a.G          = num_q_heads / num_kv_heads;
    a.q_heads    = num_q_heads;
    a.kv_heads   = num_kv_heads;
    a.base       = hist_len;
    a.ring_cap   = ring_cap;
    a.window     = window;
    a.scale_log2 = softmax_scale * kLog2e;
    a.align_mask = swa_align_tiles ? 63u : 0u;
    return gqa_mma_dispatch<false>(stream, a, fn, kv_reuse && swa_bm192);
}

Status mg_prefill_full_attn_gqa_mma(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv,
                                    uint16_t* out_bf16, uint32_t chunk_len, int32_t pos0, uint32_t num_q_heads,
                                    uint32_t num_kv_heads, uint32_t head_dim, float softmax_scale,
                                    const uint16_t* gate_bf16, bool kv_reuse) {
    constexpr const char* fn = "mg_prefill_full_attn_gqa_mma";
    if (chunk_len == 0u) return Status::Ok();
    if (Status st = check_gqa_mma_common(fn, chunk_len, num_q_heads, num_kv_heads, head_dim, q_bf16, out_bf16,
                                         gate_bf16);
        !st.ok())
        return st;
    if (pos0 < 0) return bad(fn, "pos0 < 0");
    if (int64_t(pos0) + chunk_len > int64_t(INT32_MAX)) return bad(fn, "pos0 + chunk_len overflows int32");
    if (kv.kv_dtype == KVDtype::FP4_E2M1_G16) return unsupported(fn, "FP4_E2M1_G16 KV is a reserved hook");
    if (kv.kv_dtype != KVDtype::BF16) return unsupported(fn, "kv_dtype must be BF16");
    if (kv.k_scale != nullptr || kv.v_scale != nullptr) return bad(fn, "BF16 pool takes no k_scale / v_scale");
    if (kv.k_pool == nullptr || kv.v_pool == nullptr || kv.block_table == nullptr) return bad(fn, "null pool / table");
    if (kv.page_tokens == 0u || kv.num_pages == 0u || kv.max_blocks == 0u) return bad(fn, "empty pool geometry");
    if (!mg_prefill_full_attn_gqa_eligible(q_bf16, kv, out_bf16))
        return unsupported(fn, "q / out / K / V pools must be 16-byte aligned");
    GqaMmaArgs a{};
    a.q           = q_bf16;
    a.k_pool      = static_cast<const uint16_t*>(kv.k_pool);
    a.v_pool      = static_cast<const uint16_t*>(kv.v_pool);
    a.block_table = kv.block_table;
    a.gate        = gate_bf16;
    a.out         = out_bf16;
    a.T           = chunk_len;
    a.G           = num_q_heads / num_kv_heads;
    a.q_heads     = num_q_heads;
    a.kv_heads    = num_kv_heads;
    a.base        = pos0;
    a.ring_cap    = 1u;
    a.window      = 0u;
    a.page_tokens = kv.page_tokens;
    a.num_pages   = kv.num_pages;
    a.max_blocks  = kv.max_blocks;
    a.scale_log2  = softmax_scale * kLog2e;
    return gqa_mma_dispatch<true>(stream, a, fn, kv_reuse);
}

Status mg_prefill_attn_gqa_mma_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs,
                                                     uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_prefill_attn_gqa_mma_kernel_attrs_for_test", "null out");
    const void* fns[8] = {
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<false, 4u, false>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<false, 4u, true>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<false, 8u, false>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<false, 8u, true>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<true, 4u, false>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<true, 4u, true>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<true, 8u, false>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_mma_kernel<true, 8u, true>),
    };
    uint32_t lb = 0u, rg = 0u;
    for (const void* f : fns) {
        cudaFuncAttributes at{};
        const cudaError_t  e = cudaFuncGetAttributes(&at, f);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_prefill_attn_gqa_mma_kernel_attrs_for_test: ") +
                                   cudaGetErrorString(e));
        }
        if (uint32_t(at.localSizeBytes) > lb) lb = uint32_t(at.localSizeBytes);
        if (uint32_t(at.numRegs) > rg) rg = uint32_t(at.numRegs);
    }
    *max_local_bytes = lb;
    *max_regs        = rg;
    *num_kernels     = 8u;
    return Status::Ok();
}

Status mg_prefill_attn_kvreuse_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs,
                                                     uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_prefill_attn_kvreuse_kernel_attrs_for_test", "null out");
    const void* fns[4] = {
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_kvreuse_kernel<false, false>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_kvreuse_kernel<false, true>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_kvreuse_kernel<true, false>),
        reinterpret_cast<const void*>(&mg_prefill_gqa_attn_kvreuse_kernel<true, true>),
    };
    uint32_t lb = 0u, rg = 0u;
    for (const void* f : fns) {
        cudaFuncAttributes at{};
        const cudaError_t  e = cudaFuncGetAttributes(&at, f);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_prefill_attn_kvreuse_kernel_attrs_for_test: ") +
                                   cudaGetErrorString(e));
        }
        if (uint32_t(at.localSizeBytes) > lb) lb = uint32_t(at.localSizeBytes);
        if (uint32_t(at.numRegs) > rg) rg = uint32_t(at.numRegs);
    }
    *max_local_bytes = lb;
    *max_regs        = rg;
    *num_kernels     = 4u;
    return Status::Ok();
}

} // namespace stator::muse_glimmer::kernels
