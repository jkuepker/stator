// src/models/qwen4/kernels/qw4_gdn_prefill.cu — Qwen4 v0.12.0 SM121 (`sm_121a`) Gated DeltaNet TF32 Tensor Core
// prefill (`qw4_gdn_chunk_prep_tc`, `qw4_gdn_chunk_scan_tc`). Fast-math TU (`*_prefill.cu`).
//
// Uses warp-level `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` via `cvt.rna.tf32.f32` (Ampere..Blackwell
// SM121; NO `tcgen05` / TMEM). Cumulative gamma and lower-triangular forward substitution `T = (I - L)^{-1}` stay in
// FP32. State `S` is carried in FP32 across chunks in `qw4_gdn_chunk_scan_tc`.
//
// v0.20.0 (rollback STATOR_NO_V20_GDN_PREFILL_V2=1): `qw4_gdn_chunk_prep_v20` / `qw4_gdn_chunk_scan_v20` — fully
// BF16-packed work slab (scan-ready K' / Q', U, W, Aqk), ldmatrix operands, barrier-free column-parallel solve, and a
// cp.async.cg double-buffered scan with register-resident FP32 state (see the v0.20 section below).

#include "qw4_prefill_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::qwen4::detail {

inline constexpr float kQw4GpL2Eps  = 1e-6f;
inline constexpr float kQw4GpQScale = 0.08838834764831845f; // 128^-0.5

__device__ __forceinline__ uint32_t qw4gp_f2tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void qw4gp_mma_tf32_1688(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ uint32_t qw4gp_f2bf2(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    uint32_t             r;
    std::memcpy(&r, &v, sizeof(r));
    return r;
}

__device__ __forceinline__ uint32_t qw4gp_u16p(uint16_t a, uint16_t b) {
    return uint32_t(a) | (uint32_t(b) << 16);
}

__device__ __forceinline__ void qw4gp_mma_bf16_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ uint32_t qw4gp_sw32(uint32_t r, uint32_t c) {
    return c ^ ((r & 3u) << 3);
}

// v0.17.0 cp.async helpers (SM80+ `cp.async.cg` 16 B, L2-only; NO tcgen05 / TMEM / TMA).
__device__ __forceinline__ void qw4gp_cp_async16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(gmem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gaddr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void qw4gp_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kN>
__device__ __forceinline__ void qw4gp_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kN) : "memory");
#endif
}

// v0.20.0 ldmatrix helpers (SM75+ `ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16`; NO tcgen05 / TMEM). Lane l
// supplies the 16 B-aligned row address of row (l & 7) of 8 x 8 matrix (l >> 3); register i receives matrix i in the
// m16n8k16 fragment layout (non-trans: row l / 4, cols 2 (l % 4) + {0, 1}; trans: rows 2 (l % 4) + {0, 1}, col l / 4;
// the lower 16 bits always hold the lower column / row index, exactly like qw4gp_f2bf2 / qw4gp_u16p packing).
__device__ __forceinline__ void qw4gp_ldsm_x4(uint32_t* r, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a)
                 : "memory");
#else
    (void)smem_ptr;
    r[0] = 0u;
    r[1] = 0u;
    r[2] = 0u;
    r[3] = 0u;
#endif
}

__device__ __forceinline__ void qw4gp_ldsm_x4_trans(uint32_t* r, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a)
                 : "memory");
#else
    (void)smem_ptr;
    r[0] = 0u;
    r[1] = 0u;
    r[2] = 0u;
    r[3] = 0u;
#endif
}

// v0.20.0: L2 prefetch hint (no data returned, no completion tracking; purely a latency hint).
__device__ __forceinline__ void qw4gp_prefetch_l2(const void* gptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(static_cast<uint64_t>(__cvta_generic_to_global(gptr))));
#else
    (void)gptr;
#endif
}

// Single-element RNE BF16 with the exact qw4gp_f2bf2 rounding (low half of the packed pair).
__device__ __forceinline__ uint16_t qw4gp_f2bf1(float x) {
    return static_cast<uint16_t>(qw4gp_f2bf2(x, 0.0f) & 0xFFFFu);
}

// v0.20.0: element offset of (row, 16 B chunk `ck`) in an unpadded 64 x 64 BF16 tile (128 B rows) whose 16 B chunks are
// XOR-swizzled by (row & 7): 8 consecutive rows of one logical chunk hit 8 distinct bank groups (ldmatrix
// conflict-free, normal or .trans) without padding.
__device__ __forceinline__ uint32_t qw4gp_swz64(uint32_t row, uint32_t ck) {
    return row * 64u + (((ck ^ row) & 7u) << 3);
}

// v0.17.0 GDN_BF16WA: stage one 64 x 64 BF16 tile (row stride `src_stride` u16) from the work buffer into a
// [64][72] u16 SMEM tile with 128 threads (4 x 16 B per thread). `aligned16` -> cp.async (async; caller commits /
// waits); otherwise synchronous 4 B loads (the work buffer is always >= 4 B aligned, every BF16 pair offset is even).
__device__ __forceinline__ void qw4gp_stage_bf16_tile64(uint16_t (*dst)[72u], const uint16_t* src, uint32_t src_stride,
                                                        uint32_t tid, bool aligned16) {
#pragma unroll
    for (uint32_t p4 = 0u; p4 < 4u; ++p4) {
        const uint32_t e   = tid + p4 * 128u;
        const uint32_t row = e >> 3;
        const uint32_t c8  = (e & 7u) * 8u;
        const uint16_t* sp = src + row * src_stride + c8;
        if (aligned16) {
            qw4gp_cp_async16(&dst[row][c8], sp);
        } else {
            const uint32_t* sp32                          = reinterpret_cast<const uint32_t*>(sp);
            *reinterpret_cast<uint4*>(&dst[row][c8]) = make_uint4(sp32[0], sp32[1], sp32[2], sp32[3]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Lower-triangular solve T = (I - Lo)^{-1} (Lo strictly lower, FP32). `tg_T` must hold the identity on entry and
// `Lo` must be fully written; both are block-shared. Called by all 256 threads (contains __syncthreads()).
// ---------------------------------------------------------------------------------------------------------------
// Single-warp rows 1..31, then 32 block-wide serial rows (bitwise v0.16.0).
__device__ __forceinline__ void qw4gp_tri_solve_serial(const float (*Lo)[QW4_GDN_CHUNK], float (*tg_T)[68u],
                                                       uint32_t tid) {
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (warp == 0u) {
        for (uint32_t i = 1u; i < 32u; ++i) {
            if (lane < i) {
                float nv = Lo[i][lane];
#pragma unroll 4
                for (uint32_t m = lane + 1u; m < i; ++m) {
                    nv = fmaf(Lo[i][m], tg_T[m][lane], nv);
                }
                tg_T[i][lane] = nv;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    for (uint32_t i = 32u; i < QW4_GDN_CHUNK; ++i) {
        if (tid < i) {
            float nv = Lo[i][tid];
#pragma unroll 4
            for (uint32_t m = tid + 1u; m < i; ++m) {
                nv = fmaf(Lo[i][m], tg_T[m][tid], nv);
            }
            tg_T[i][tid] = nv;
        }
        __syncthreads();
    }
}

// ===============================================================================================================
// qw4_gdn_chunk_prep_tc: Grid (n_chunks, Hv) x 256 (8 warps).
//   * Computes beta, cumulative gamma (FP32), L2-normalized khat & qhat.
//   * Computes L = -strictlower((beta_i khat_i . khat_j) * exp(gamma_i - gamma_j)) and Aqk = (qhat_i . khat_j) * Gamma
//     using m16n8k8 TF32 Tensor Cores across 4 x 32-col K tiles.
//   * Exact FP32 forward substitution T = (I - L)^{-1} into tg_L[64][68] (diagonal = 1, upper = 0).
//   * Computes U = T * (beta V) and W = T * (beta e^gamma khat) using m16n8k8 TF32 Tensor Cores (lower-triangular
//     k0 < (w_m + 1) * 16).
//   * Static SMEM: 36,608 B (<= 48 KiB default).
// ===============================================================================================================
__launch_bounds__(256)
__global__ void qw4_gdn_chunk_prep_tc(const uint16_t* qkv, const float* beta, const float* g, float* work,
                                      Qw4GdnChunkParams p) {
    static_assert(QW4_GDN_CHUNK == 64u && QW4_GDN_DK == 128u && QW4_GDN_DV == 128u,
                  "qw4_gdn_chunk_prep_tc assumes C=64, DK=DV=128");

    __shared__ __align__(16) float tg_L[QW4_GDN_CHUNK][68u]; // 17,408 B
    __shared__ __align__(16) union {
        struct {
            float khat[QW4_GDN_CHUNK][36u]; // 9,216 B
            float qhat[QW4_GDN_CHUNK][36u]; // 9,216 B
        } kq;
        float L_old[QW4_GDN_CHUNK][QW4_GDN_CHUNK]; // 16,384 B
        struct {
            float vb[QW4_GDN_CHUNK][32u];  // 8,192 B (XOR-swizzled)
            float kbv[QW4_GDN_CHUNK][32u]; // 8,192 B (XOR-swizzled)
        } uw;
    } smem;                                        // 18,432 B
    __shared__ float tg_gamma[QW4_GDN_CHUNK];          // 256 B
    __shared__ float tg_beta[QW4_GDN_CHUNK];           // 256 B
    __shared__ float tg_beta_exp_gamma[QW4_GDN_CHUNK]; // 256 B

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t c    = blockIdx.x;
    const uint32_t j    = blockIdx.y;
    const uint32_t hk   = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t C    = QW4_GDN_CHUNK;

    float*         wk             = work + (uint64_t(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
    float*         khat           = wk + QW4_GDN_WORK_KHAT;
    float*         qhat           = wk + QW4_GDN_WORK_QHAT;
    float*         U              = wk + QW4_GDN_WORK_U;
    float*         W              = wk + QW4_GDN_WORK_W;
    float*         Aqk            = wk + QW4_GDN_WORK_AQK;
    float*         gam            = wk + QW4_GDN_WORK_GAMMA;
    const uint32_t kofs           = p.hk * QW4_GDN_DK + hk * QW4_GDN_DK;
    const uint32_t qofs           = hk * QW4_GDN_DK;
    const uint32_t vofs           = 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;
    const bool     qkv_aligned8   = ((reinterpret_cast<uintptr_t>(qkv) & 7u) == 0u) && ((p.qkv_stride & 3u) == 0u);
    const bool     work_aligned16 = (reinterpret_cast<uintptr_t>(work) & 15u) == 0u;

    // 1. Load beta / g, cumulative gamma (FP32), and beta * exp(gamma).
    if (tid < C) {
        const uint32_t t = c * C + tid;
        tg_beta[tid]     = (t < p.tokens) ? beta[uint64_t(t) * p.hv + j] : 0.0f;
        tg_gamma[tid]    = (t < p.tokens) ? g[uint64_t(t) * p.hv + j] : 0.0f;
    }
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < C; ++i) {
            acc         = __fadd_rn(acc, tg_gamma[i]);
            tg_gamma[i] = acc;
            gam[i]      = acc;
        }
    }
    __syncthreads();
    if (tid < C) {
        tg_beta_exp_gamma[tid] = __fmul_rn(tg_beta[tid], expf(tg_gamma[tid]));
    }

    // 2. Coalesced k/q L2 norm + khat / qhat stores (8 warps x 32 lanes, 4 dims per lane).
    for (uint32_t i = warp; i < C; i += 8u) {
        const uint32_t t = c * C + i;
        float          k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float          q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (t < p.tokens) {
            const uint16_t* rowp = qkv + uint64_t(t) * p.qkv_stride;
            float           kf[4];
            float           qf[4];
            if (qkv_aligned8) {
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + kofs + lane * 4u), kf);
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + qofs + lane * 4u), qf);
            } else {
                for (uint32_t z = 0u; z < 4u; ++z) {
                    kf[z] = qw4_bf2f(rowp[kofs + lane * 4u + z]);
                    qf[z] = qw4_bf2f(rowp[qofs + lane * 4u + z]);
                }
            }
            const float ssk = qw4_warp_sum(
                fmaf(kf[3], kf[3], fmaf(kf[2], kf[2], fmaf(kf[1], kf[1], fmaf(kf[0], kf[0], 0.0f)))));
            const float ssq = qw4_warp_sum(
                fmaf(qf[3], qf[3], fmaf(qf[2], qf[2], fmaf(qf[1], qf[1], fmaf(qf[0], qf[0], 0.0f)))));
            const float rsk = rsqrtf(__fadd_rn(ssk, kQw4GpL2Eps));
            const float rsq = rsqrtf(__fadd_rn(ssq, kQw4GpL2Eps));
            k0 = __fmul_rn(kf[0], rsk);
            k1 = __fmul_rn(kf[1], rsk);
            k2 = __fmul_rn(kf[2], rsk);
            k3 = __fmul_rn(kf[3], rsk);
            q0 = __fmul_rn(__fmul_rn(qf[0], rsq), kQw4GpQScale);
            q1 = __fmul_rn(__fmul_rn(qf[1], rsq), kQw4GpQScale);
            q2 = __fmul_rn(__fmul_rn(qf[2], rsq), kQw4GpQScale);
            q3 = __fmul_rn(__fmul_rn(qf[3], rsq), kQw4GpQScale);
        }
        if (work_aligned16) {
            *reinterpret_cast<float4*>(&khat[i * QW4_GDN_DK + lane * 4u]) = make_float4(k0, k1, k2, k3);
            *reinterpret_cast<float4*>(&qhat[i * QW4_GDN_DK + lane * 4u]) = make_float4(q0, q1, q2, q3);
        } else {
            khat[i * QW4_GDN_DK + lane * 4u + 0u] = k0;
            khat[i * QW4_GDN_DK + lane * 4u + 1u] = k1;
            khat[i * QW4_GDN_DK + lane * 4u + 2u] = k2;
            khat[i * QW4_GDN_DK + lane * 4u + 3u] = k3;
            qhat[i * QW4_GDN_DK + lane * 4u + 0u] = q0;
            qhat[i * QW4_GDN_DK + lane * 4u + 1u] = q1;
            qhat[i * QW4_GDN_DK + lane * 4u + 2u] = q2;
            qhat[i * QW4_GDN_DK + lane * 4u + 3u] = q3;
        }
    }
    __syncthreads();

    // 3. TF32 Tensor Core GEMMs for khat.khat^T and qhat.khat^T (64x64x128 in 4 x 32-col slices).
    float dk[4][4];
    float dq[4][4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dk[m][i] = 0.0f;
            dq[m][i] = 0.0f;
        }
    }

    for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 32u) {
#pragma unroll
        for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
            const uint32_t e    = tid + p2 * 256u;
            const uint32_t row  = e >> 3;
            const uint32_t col4 = e & 7u;
            const uint32_t d    = d0 + col4 * 4u;
            float4         kv, qv;
            if (work_aligned16) {
                kv = *reinterpret_cast<const float4*>(&khat[row * QW4_GDN_DK + d]);
                qv = *reinterpret_cast<const float4*>(&qhat[row * QW4_GDN_DK + d]);
            } else {
                kv = make_float4(khat[row * QW4_GDN_DK + d + 0u], khat[row * QW4_GDN_DK + d + 1u],
                                 khat[row * QW4_GDN_DK + d + 2u], khat[row * QW4_GDN_DK + d + 3u]);
                qv = make_float4(qhat[row * QW4_GDN_DK + d + 0u], qhat[row * QW4_GDN_DK + d + 1u],
                                 qhat[row * QW4_GDN_DK + d + 2u], qhat[row * QW4_GDN_DK + d + 3u]);
            }
            *reinterpret_cast<float4*>(&smem.kq.khat[row][col4 * 4u]) = kv;
            *reinterpret_cast<float4*>(&smem.kq.qhat[row][col4 * 4u]) = qv;
        }
        __syncthreads();

        const uint32_t n_row = warp * 8u + gid;
        for (uint32_t k0 = 0u; k0 < 32u; k0 += 8u) {
            const uint32_t b0 = qw4gp_f2tf32(smem.kq.khat[n_row][k0 + tig]);
            const uint32_t b1 = qw4gp_f2tf32(smem.kq.khat[n_row][k0 + tig + 4u]);
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t r0 = m * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       ak[4];
                ak[0] = qw4gp_f2tf32(smem.kq.khat[r0][k0 + tig]);
                ak[1] = qw4gp_f2tf32(smem.kq.khat[r1][k0 + tig]);
                ak[2] = qw4gp_f2tf32(smem.kq.khat[r0][k0 + tig + 4u]);
                ak[3] = qw4gp_f2tf32(smem.kq.khat[r1][k0 + tig + 4u]);
                qw4gp_mma_tf32_1688(dk[m], ak, b0, b1);

                uint32_t aq[4];
                aq[0] = qw4gp_f2tf32(smem.kq.qhat[r0][k0 + tig]);
                aq[1] = qw4gp_f2tf32(smem.kq.qhat[r1][k0 + tig]);
                aq[2] = qw4gp_f2tf32(smem.kq.qhat[r0][k0 + tig + 4u]);
                aq[3] = qw4gp_f2tf32(smem.kq.qhat[r1][k0 + tig + 4u]);
                qw4gp_mma_tf32_1688(dq[m], aq, b0, b1);
            }
        }
        __syncthreads();
    }

    // Apply causal mask + exp(gamma_i - gamma_j) + beta; write L_old, initialize tg_L diagonal=1/upper=0, store Aqk.
    const uint32_t ca  = warp * 8u + tig * 2u;
    const uint32_t cb  = ca + 1u;
    const float    gca = tg_gamma[ca];
    const float    gcb = tg_gamma[cb];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t r  = m * 16u + gid + sub * 8u;
            const float    gr = tg_gamma[r];
            const float    br = tg_beta[r];
            float          lva = 0.0f, ava = 0.0f;
            float          lvb = 0.0f, avb = 0.0f;
            if (ca <= r) {
                const float dec = expf(__fsub_rn(gr, gca));
                ava             = __fmul_rn(dq[m][sub * 2u + 0u], dec);
                if (ca < r) {
                    lva = -__fmul_rn(__fmul_rn(dk[m][sub * 2u + 0u], br), dec);
                }
            }
            if (cb <= r) {
                const float dec = expf(__fsub_rn(gr, gcb));
                avb             = __fmul_rn(dq[m][sub * 2u + 1u], dec);
                if (cb < r) {
                    lvb = -__fmul_rn(__fmul_rn(dk[m][sub * 2u + 1u], br), dec);
                }
            }
            smem.L_old[r][ca] = lva;
            smem.L_old[r][cb] = lvb;
            tg_L[r][ca]       = (ca == r) ? 1.0f : 0.0f;
            tg_L[r][cb]       = (cb == r) ? 1.0f : 0.0f;
            if (work_aligned16) {
                *reinterpret_cast<float2*>(&Aqk[r * C + ca]) = make_float2(ava, avb);
            } else {
                Aqk[r * C + ca] = ava;
                Aqk[r * C + cb] = avb;
            }
        }
    }
    __syncthreads();

    // 4. Exact FP32 forward substitution: tg_L[i][j] = L_old[i][j] + sum_{m=j+1}^{i-1} L_old[i][m] * tg_L[m][j].
    if (warp == 0u) {
        for (uint32_t i = 1u; i < 32u; ++i) {
            if (lane < i) {
                float nv = smem.L_old[i][lane];
#pragma unroll 4
                for (uint32_t m = lane + 1u; m < i; ++m) {
                    nv = fmaf(smem.L_old[i][m], tg_L[m][lane], nv);
                }
                tg_L[i][lane] = nv;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    for (uint32_t i = 32u; i < C; ++i) {
        if (tid < i) {
            float nv = smem.L_old[i][tid];
#pragma unroll 4
            for (uint32_t m = tid + 1u; m < i; ++m) {
                nv = fmaf(smem.L_old[i][m], tg_L[m][tid], nv);
            }
            tg_L[i][tid] = nv;
        }
        __syncthreads();
    }

    // 5. TF32 Tensor Core U = T * (beta V) and W = T * (beta e^gamma khat) across 4 x 32-col slices.
    const bool     qkv_v_aligned8 = qkv_aligned8 && ((vofs & 3u) == 0u);
    const uint32_t w_m            = warp >> 1;          // 0..3 (16 rows)
    const uint32_t w_n            = (warp & 1u) * 16u;  // 0 or 16 (2 N-tiles)
    const uint32_t k_end          = (w_m + 1u) * 16u;   // T is lower-triangular

    for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 32u) {
#pragma unroll
        for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
            const uint32_t e       = tid + p2 * 256u;
            const uint32_t row     = e >> 3;
            const uint32_t col4    = e & 7u;
            const uint32_t c_local = col4 * 4u;
            const uint32_t d       = d0 + c_local;
            const uint32_t t       = c * C + row;
            const uint32_t sw_c    = qw4gp_sw32(row, c_local);

            float4 vb4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < p.tokens) {
                const float     bt = tg_beta[row];
                const uint16_t* vp = qkv + uint64_t(t) * p.qkv_stride + vofs + d;
                float           vf[4];
                if (qkv_v_aligned8) {
                    qw4_unpack4(*reinterpret_cast<const uint2*>(vp), vf);
                } else {
                    vf[0] = qw4_bf2f(vp[0]);
                    vf[1] = qw4_bf2f(vp[1]);
                    vf[2] = qw4_bf2f(vp[2]);
                    vf[3] = qw4_bf2f(vp[3]);
                }
                vb4 = make_float4(__fmul_rn(vf[0], bt), __fmul_rn(vf[1], bt), __fmul_rn(vf[2], bt),
                                  __fmul_rn(vf[3], bt));
            }
            *reinterpret_cast<float4*>(&smem.uw.vb[row][sw_c]) = vb4;

            float4 kv;
            if (work_aligned16) {
                kv = *reinterpret_cast<const float4*>(&khat[row * QW4_GDN_DK + d]);
            } else {
                kv = make_float4(khat[row * QW4_GDN_DK + d + 0u], khat[row * QW4_GDN_DK + d + 1u],
                                 khat[row * QW4_GDN_DK + d + 2u], khat[row * QW4_GDN_DK + d + 3u]);
            }
            const float beg = tg_beta_exp_gamma[row];
            *reinterpret_cast<float4*>(&smem.uw.kbv[row][sw_c]) = make_float4(
                __fmul_rn(kv.x, beg), __fmul_rn(kv.y, beg), __fmul_rn(kv.z, beg), __fmul_rn(kv.w, beg));
        }
        __syncthreads();

        float u_acc[2][4];
        float w_acc[2][4];
#pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                u_acc[ns][i] = 0.0f;
                w_acc[ns][i] = 0.0f;
            }
        }

        for (uint32_t k0 = 0u; k0 < k_end; k0 += 8u) {
            const uint32_t r0 = w_m * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            uint32_t       at[4];
            at[0] = qw4gp_f2tf32(tg_L[r0][k0 + tig]);
            at[1] = qw4gp_f2tf32(tg_L[r1][k0 + tig]);
            at[2] = qw4gp_f2tf32(tg_L[r0][k0 + tig + 4u]);
            at[3] = qw4gp_f2tf32(tg_L[r1][k0 + tig + 4u]);

            const uint32_t kr0 = k0 + tig;
            const uint32_t kr1 = k0 + tig + 4u;
#pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const uint32_t ncol = w_n + ns * 8u + gid;
                const uint32_t sw0  = qw4gp_sw32(kr0, ncol);
                const uint32_t sw1  = qw4gp_sw32(kr1, ncol);
                const uint32_t bv0  = qw4gp_f2tf32(smem.uw.vb[kr0][sw0]);
                const uint32_t bv1  = qw4gp_f2tf32(smem.uw.vb[kr1][sw1]);
                qw4gp_mma_tf32_1688(u_acc[ns], at, bv0, bv1);
                const uint32_t bk0  = qw4gp_f2tf32(smem.uw.kbv[kr0][sw0]);
                const uint32_t bk1  = qw4gp_f2tf32(smem.uw.kbv[kr1][sw1]);
                qw4gp_mma_tf32_1688(w_acc[ns], at, bk0, bk1);
            }
        }

        const uint32_t ra = w_m * 16u + gid;
        const uint32_t rb = ra + 8u;
#pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
            const uint32_t col_a = d0 + w_n + ns * 8u + tig * 2u;
            if (work_aligned16) {
                *reinterpret_cast<float2*>(&U[ra * QW4_GDN_DV + col_a]) = make_float2(u_acc[ns][0], u_acc[ns][1]);
                *reinterpret_cast<float2*>(&U[rb * QW4_GDN_DV + col_a]) = make_float2(u_acc[ns][2], u_acc[ns][3]);
                *reinterpret_cast<float2*>(&W[ra * QW4_GDN_DK + col_a]) = make_float2(w_acc[ns][0], w_acc[ns][1]);
                *reinterpret_cast<float2*>(&W[rb * QW4_GDN_DK + col_a]) = make_float2(w_acc[ns][2], w_acc[ns][3]);
            } else {
                U[ra * QW4_GDN_DV + col_a + 0u] = u_acc[ns][0];
                U[ra * QW4_GDN_DV + col_a + 1u] = u_acc[ns][1];
                U[rb * QW4_GDN_DV + col_a + 0u] = u_acc[ns][2];
                U[rb * QW4_GDN_DV + col_a + 1u] = u_acc[ns][3];
                W[ra * QW4_GDN_DK + col_a + 0u] = w_acc[ns][0];
                W[ra * QW4_GDN_DK + col_a + 1u] = w_acc[ns][1];
                W[rb * QW4_GDN_DK + col_a + 0u] = w_acc[ns][2];
                W[rb * QW4_GDN_DK + col_a + 1u] = w_acc[ns][3];
            }
        }
        __syncthreads();
    }
}

// ===============================================================================================================
// qw4_gdn_chunk_scan_tc: Grid (4, Hv) x 128 (4 warps). Sequential chunk recurrence for (v head j, 32-col slice).
//   * Carries state S[128][32] in FP32 XOR-swizzled SMEM across chunks (state_out may alias state_in).
//   * Accelerates W*S, Q*S, Aqk*V_new, and K'^T*V_new via m16n8k8 TF32 Tensor Cores.
//   * Static SMEM: 42,496 B (41.5 KiB <= 48 KiB default).
// ===============================================================================================================
__launch_bounds__(128)
__global__ void qw4_gdn_chunk_scan_tc(const float* work, const float* state_in, float* state_out, uint16_t* out,
                                      Qw4GdnChunkParams p) {
    static_assert(QW4_GDN_CHUNK == 64u && QW4_GDN_DK == 128u && QW4_GDN_DV == 128u,
                  "qw4_gdn_chunk_scan_tc assumes C=64, DK=DV=128");

    __shared__ __align__(16) float tg_S[QW4_GDN_DK][32u];     // 16,384 B (XOR-swizzled)
    __shared__ __align__(16) float tg_vnew[QW4_GDN_CHUNK][32u]; //  8,192 B (XOR-swizzled)
    __shared__ __align__(16) float tg_buf[QW4_GDN_CHUNK][68u];  // 17,408 B
    __shared__ float tg_qdec[QW4_GDN_CHUNK];                    //    256 B
    __shared__ float tg_kdec[QW4_GDN_CHUNK];                    //    256 B

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tig    = lane & 3u;
    const uint32_t slice  = blockIdx.x;
    const uint32_t j      = blockIdx.y;
    const uint32_t v_base = slice * 32u;
    const uint32_t C      = QW4_GDN_CHUNK;
    const uint64_t sbase  = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    const bool work_aligned16 = (reinterpret_cast<uintptr_t>(work) & 15u) == 0u;
    const bool sin_aligned16  = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool sout_aligned16 = (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;
    const bool out_aligned4   = (reinterpret_cast<uintptr_t>(out) & 3u) == 0u;

    // Load initial state S[128][32] into SMEM.
#pragma unroll
    for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
        const uint32_t e    = tid + p8 * 128u;
        const uint32_t row  = e >> 3;
        const uint32_t col4 = e & 7u;
        const uint32_t c_lo = col4 * 4u;
        const uint32_t sw_c = qw4gp_sw32(row, c_lo);
        const float*   sp   = state_in + sbase + uint64_t(row) * QW4_GDN_DV + v_base + c_lo;
        float4         sv;
        if (sin_aligned16) {
            sv = *reinterpret_cast<const float4*>(sp);
        } else {
            sv = make_float4(sp[0], sp[1], sp[2], sp[3]);
        }
        *reinterpret_cast<float4*>(&tg_S[row][sw_c]) = sv;
    }
    __syncthreads();

    const uint32_t m0 = warp * 16u;

    for (uint32_t ch = 0u; ch < p.n_chunks; ++ch) {
        const float* wk    = work + (uint64_t(ch) * p.hv + j) * QW4_GDN_WORK_FLOATS;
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
        __syncthreads();

        // 1. V_new = U - W * S
        float ws[4][4];
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                ws[ns][i] = 0.0f;
            }
        }
        for (uint32_t k_tile = 0u; k_tile < QW4_GDN_DK; k_tile += 64u) {
#pragma unroll
            for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
                const uint32_t e    = tid + p8 * 128u;
                const uint32_t row  = e >> 4;
                const uint32_t col4 = e & 15u;
                const float*   wp   = W + row * QW4_GDN_DK + k_tile + col4 * 4u;
                float4         wv;
                if (work_aligned16) {
                    wv = *reinterpret_cast<const float4*>(wp);
                } else {
                    wv = make_float4(wp[0], wp[1], wp[2], wp[3]);
                }
                *reinterpret_cast<float4*>(&tg_buf[row][col4 * 4u]) = wv;
            }
            __syncthreads();

            for (uint32_t k0 = 0u; k0 < 64u; k0 += 8u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = qw4gp_f2tf32(tg_buf[r0][k0 + tig]);
                a[1] = qw4gp_f2tf32(tg_buf[r1][k0 + tig]);
                a[2] = qw4gp_f2tf32(tg_buf[r0][k0 + tig + 4u]);
                a[3] = qw4gp_f2tf32(tg_buf[r1][k0 + tig + 4u]);

                const uint32_t sr0 = k_tile + k0 + tig;
                const uint32_t sr1 = sr0 + 4u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0   = qw4gp_f2tf32(tg_S[sr0][qw4gp_sw32(sr0, ncol)]);
                    const uint32_t b1   = qw4gp_f2tf32(tg_S[sr1][qw4gp_sw32(sr1, ncol)]);
                    qw4gp_mma_tf32_1688(ws[ns], a, b0, b1);
                }
            }
            __syncthreads();
        }

        {
            const uint32_t ra    = m0 + gid;
            const uint32_t rb    = ra + 8u;
            const uint32_t sw_ra = (ra & 3u) << 3;
            const uint32_t sw_rb = (rb & 3u) << 3;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ca = ns * 8u + tig * 2u;
                const uint32_t cb = ca + 1u;
                float2         ua, ub;
                if (work_aligned16) {
                    ua = *reinterpret_cast<const float2*>(&U[ra * QW4_GDN_DV + v_base + ca]);
                    ub = *reinterpret_cast<const float2*>(&U[rb * QW4_GDN_DV + v_base + ca]);
                } else {
                    ua = make_float2(U[ra * QW4_GDN_DV + v_base + ca], U[ra * QW4_GDN_DV + v_base + cb]);
                    ub = make_float2(U[rb * QW4_GDN_DV + v_base + ca], U[rb * QW4_GDN_DV + v_base + cb]);
                }
                tg_vnew[ra][ca ^ sw_ra] = __fsub_rn(ua.x, ws[ns][0]);
                tg_vnew[ra][cb ^ sw_ra] = __fsub_rn(ua.y, ws[ns][1]);
                tg_vnew[rb][ca ^ sw_rb] = __fsub_rn(ub.x, ws[ns][2]);
                tg_vnew[rb][cb ^ sw_rb] = __fsub_rn(ub.y, ws[ns][3]);
            }
        }
        __syncthreads();

        // 2. O = (qhat * e^gamma) * S + Aqk * V_new
        float o_acc[4][4];
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                o_acc[ns][i] = 0.0f;
            }
        }
        for (uint32_t k_tile = 0u; k_tile < QW4_GDN_DK; k_tile += 64u) {
#pragma unroll
            for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
                const uint32_t e    = tid + p8 * 128u;
                const uint32_t row  = e >> 4;
                const uint32_t col4 = e & 15u;
                const float    qd   = tg_qdec[row];
                const float*   qp   = qhat + row * QW4_GDN_DK + k_tile + col4 * 4u;
                float4         qv;
                if (work_aligned16) {
                    qv = *reinterpret_cast<const float4*>(qp);
                } else {
                    qv = make_float4(qp[0], qp[1], qp[2], qp[3]);
                }
                *reinterpret_cast<float4*>(&tg_buf[row][col4 * 4u]) = make_float4(
                    __fmul_rn(qv.x, qd), __fmul_rn(qv.y, qd), __fmul_rn(qv.z, qd), __fmul_rn(qv.w, qd));
            }
            __syncthreads();

            for (uint32_t k0 = 0u; k0 < 64u; k0 += 8u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = qw4gp_f2tf32(tg_buf[r0][k0 + tig]);
                a[1] = qw4gp_f2tf32(tg_buf[r1][k0 + tig]);
                a[2] = qw4gp_f2tf32(tg_buf[r0][k0 + tig + 4u]);
                a[3] = qw4gp_f2tf32(tg_buf[r1][k0 + tig + 4u]);

                const uint32_t sr0 = k_tile + k0 + tig;
                const uint32_t sr1 = sr0 + 4u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0   = qw4gp_f2tf32(tg_S[sr0][qw4gp_sw32(sr0, ncol)]);
                    const uint32_t b1   = qw4gp_f2tf32(tg_S[sr1][qw4gp_sw32(sr1, ncol)]);
                    qw4gp_mma_tf32_1688(o_acc[ns], a, b0, b1);
                }
            }
            __syncthreads();
        }

        // + Aqk * V_new (lower-triangular)
#pragma unroll
        for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
            const uint32_t e    = tid + p8 * 128u;
            const uint32_t row  = e >> 4;
            const uint32_t col4 = e & 15u;
            const float*   ap   = Aqk + row * C + col4 * 4u;
            float4         av;
            if (work_aligned16) {
                av = *reinterpret_cast<const float4*>(ap);
            } else {
                av = make_float4(ap[0], ap[1], ap[2], ap[3]);
            }
            *reinterpret_cast<float4*>(&tg_buf[row][col4 * 4u]) = av;
        }
        __syncthreads();

        {
            const uint32_t k_end = (warp + 1u) * 16u;
            for (uint32_t k0 = 0u; k0 < k_end; k0 += 8u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = qw4gp_f2tf32(tg_buf[r0][k0 + tig]);
                a[1] = qw4gp_f2tf32(tg_buf[r1][k0 + tig]);
                a[2] = qw4gp_f2tf32(tg_buf[r0][k0 + tig + 4u]);
                a[3] = qw4gp_f2tf32(tg_buf[r1][k0 + tig + 4u]);

                const uint32_t vr0 = k0 + tig;
                const uint32_t vr1 = vr0 + 4u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0   = qw4gp_f2tf32(tg_vnew[vr0][qw4gp_sw32(vr0, ncol)]);
                    const uint32_t b1   = qw4gp_f2tf32(tg_vnew[vr1][qw4gp_sw32(vr1, ncol)]);
                    qw4gp_mma_tf32_1688(o_acc[ns], a, b0, b1);
                }
            }
        }
        __syncthreads();

        {
            const uint32_t ra = m0 + gid;
            const uint32_t rb = ra + 8u;
            const uint32_t ta = ch * C + ra;
            const uint32_t tb = ch * C + rb;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ca = ns * 8u + tig * 2u;
                if (ta < p.tokens) {
                    uint16_t*      dst = out + (uint64_t(ta) * p.hv + j) * QW4_GDN_DV + v_base + ca;
                    const uint16_t b0  = qw4_f2bf(o_acc[ns][0]);
                    const uint16_t b1  = qw4_f2bf(o_acc[ns][1]);
                    if (out_aligned4) {
                        *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
                    } else {
                        dst[0] = b0;
                        dst[1] = b1;
                    }
                }
                if (tb < p.tokens) {
                    uint16_t*      dst = out + (uint64_t(tb) * p.hv + j) * QW4_GDN_DV + v_base + ca;
                    const uint16_t b0  = qw4_f2bf(o_acc[ns][2]);
                    const uint16_t b1  = qw4_f2bf(o_acc[ns][3]);
                    if (out_aligned4) {
                        *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
                    } else {
                        dst[0] = b0;
                        dst[1] = b1;
                    }
                }
            }
        }

        // 3. S <- e^{gamma_63} * S + K'^T * V_new
        const float sdec = expf(glast);
        for (uint32_t m_half = 0u; m_half < QW4_GDN_DK; m_half += 64u) {
            // Load khat[0..63][m_half .. m_half+63] * tg_kdec[t] transposed into tg_buf[64_kdim][68_t].
#pragma unroll
            for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
                const uint32_t e    = tid + p8 * 128u;
                const uint32_t t    = e >> 4;
                const uint32_t col4 = e & 15u;
                const float    kd   = tg_kdec[t];
                const float*   kp   = khat + t * QW4_GDN_DK + m_half + col4 * 4u;
                float4         kv;
                if (work_aligned16) {
                    kv = *reinterpret_cast<const float4*>(kp);
                } else {
                    kv = make_float4(kp[0], kp[1], kp[2], kp[3]);
                }
                tg_buf[col4 * 4u + 0u][t] = __fmul_rn(kv.x, kd);
                tg_buf[col4 * 4u + 1u][t] = __fmul_rn(kv.y, kd);
                tg_buf[col4 * 4u + 2u][t] = __fmul_rn(kv.z, kd);
                tg_buf[col4 * 4u + 3u][t] = __fmul_rn(kv.w, kd);
            }
            __syncthreads();

            float su[4][4];
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    su[ns][i] = 0.0f;
                }
            }
            for (uint32_t k0 = 0u; k0 < C; k0 += 8u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = qw4gp_f2tf32(tg_buf[r0][k0 + tig]);
                a[1] = qw4gp_f2tf32(tg_buf[r1][k0 + tig]);
                a[2] = qw4gp_f2tf32(tg_buf[r0][k0 + tig + 4u]);
                a[3] = qw4gp_f2tf32(tg_buf[r1][k0 + tig + 4u]);

                const uint32_t vr0 = k0 + tig;
                const uint32_t vr1 = vr0 + 4u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0   = qw4gp_f2tf32(tg_vnew[vr0][qw4gp_sw32(vr0, ncol)]);
                    const uint32_t b1   = qw4gp_f2tf32(tg_vnew[vr1][qw4gp_sw32(vr1, ncol)]);
                    qw4gp_mma_tf32_1688(su[ns], a, b0, b1);
                }
            }

            const uint32_t ra    = m_half + m0 + gid;
            const uint32_t rb    = ra + 8u;
            const uint32_t sw_ra = (ra & 3u) << 3;
            const uint32_t sw_rb = (rb & 3u) << 3;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ca = ns * 8u + tig * 2u;
                const uint32_t cb = ca + 1u;
                tg_S[ra][ca ^ sw_ra] = __fadd_rn(__fmul_rn(tg_S[ra][ca ^ sw_ra], sdec), su[ns][0]);
                tg_S[ra][cb ^ sw_ra] = __fadd_rn(__fmul_rn(tg_S[ra][cb ^ sw_ra], sdec), su[ns][1]);
                tg_S[rb][ca ^ sw_rb] = __fadd_rn(__fmul_rn(tg_S[rb][ca ^ sw_rb], sdec), su[ns][2]);
                tg_S[rb][cb ^ sw_rb] = __fadd_rn(__fmul_rn(tg_S[rb][cb ^ sw_rb], sdec), su[ns][3]);
            }
            __syncthreads();
        }
    }

    // Store final state S[128][32] from SMEM.
#pragma unroll
    for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
        const uint32_t e    = tid + p8 * 128u;
        const uint32_t row  = e >> 3;
        const uint32_t col4 = e & 7u;
        const uint32_t c_lo = col4 * 4u;
        const uint32_t sw_c = qw4gp_sw32(row, c_lo);
        const float4   sv   = *reinterpret_cast<const float4*>(&tg_S[row][sw_c]);
        float*         dp   = state_out + sbase + uint64_t(row) * QW4_GDN_DV + v_base + c_lo;
        if (sout_aligned16) {
            *reinterpret_cast<float4*>(dp) = sv;
        } else {
            dp[0] = sv.x;
            dp[1] = sv.y;
            dp[2] = sv.z;
            dp[3] = sv.w;
        }
    }
}

// ===============================================================================================================
// v0.15.0 BF16 Tensor Core GDN kernels (`m16n8k16` -> ~4x SM121 TC throughput vs TF32 `m16n8k8`):
//   * Cumulative gamma (warp-parallel Hillis-Steele), lower-triangular forward substitution T=(I-L)^{-1}, expf, and
//     recurrent state S[128][32] stay in FP32; transient GEMM operands are rounded-to-nearest-even BF16.
// v0.17.0 (template flags, selected once per launch_gdn_chunk_tc call so prep and scan always agree on layout):
//   * kBf16Wa (GDN_BF16WA, rollback STATOR_NO_V17_GDN_BF16WA=1): prep stores W [64][128] and Aqk [64][64] as packed
//     BF16 (the exact qw4gp_f2bf2 RNE rounding scan applied on load -> out / state bitwise identical) in the LOWER
//     half of their FP32 work slabs (byte offsets unchanged, work size unchanged); scan stages them with cp.async
//     (double-buffered W k-tiles; Aqk overlapped with the qhat GEMM; next chunk's W tile 0 with the khat S-update).
// ===============================================================================================================
template <bool kBf16Wa>
__launch_bounds__(256)
__global__ void qw4_gdn_chunk_prep_bf16_tc(const uint16_t* qkv, const float* beta, const float* g, float* work,
                                           Qw4GdnChunkParams p) {
    static_assert(QW4_GDN_CHUNK == 64u && QW4_GDN_DK == 128u && QW4_GDN_DV == 128u,
                  "qw4_gdn_chunk_prep_bf16_tc assumes C=64, DK=DV=128");

    __shared__ __align__(16) float tg_L[QW4_GDN_CHUNK][68u]; // 17,408 B (FP32 T)
    __shared__ __align__(16) union {
        struct {
            uint16_t khat[QW4_GDN_CHUNK][72u]; // 9,216 B
            uint16_t qhat[QW4_GDN_CHUNK][72u]; // 9,216 B
        } kq;
        float L_old[QW4_GDN_CHUNK][QW4_GDN_CHUNK]; // 16,384 B
        struct {
            uint16_t vb[QW4_GDN_CHUNK][72u];  // 9,216 B
            uint16_t kbv[QW4_GDN_CHUNK][72u]; // 9,216 B
        } uw;
    } smem;                                            // 18,432 B
    __shared__ float tg_gamma[QW4_GDN_CHUNK];          // 256 B
    __shared__ float tg_beta[QW4_GDN_CHUNK];           // 256 B
    __shared__ float tg_beta_exp_gamma[QW4_GDN_CHUNK]; // 256 B

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t c    = blockIdx.x;
    const uint32_t j    = blockIdx.y;
    const uint32_t hk   = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t C    = QW4_GDN_CHUNK;

    float*         wk             = work + (uint64_t(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
    float*         khat           = wk + QW4_GDN_WORK_KHAT;
    float*         qhat           = wk + QW4_GDN_WORK_QHAT;
    float*         U              = wk + QW4_GDN_WORK_U;
    float*         W              = wk + QW4_GDN_WORK_W;
    float*         Aqk            = wk + QW4_GDN_WORK_AQK;
    float*         gam            = wk + QW4_GDN_WORK_GAMMA;
    const uint32_t kofs           = p.hk * QW4_GDN_DK + hk * QW4_GDN_DK;
    const uint32_t qofs           = hk * QW4_GDN_DK;
    const uint32_t vofs           = 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;
    const bool     qkv_aligned8   = ((reinterpret_cast<uintptr_t>(qkv) & 7u) == 0u) && ((p.qkv_stride & 3u) == 0u);
    const bool     work_aligned16 = (reinterpret_cast<uintptr_t>(work) & 15u) == 0u;

    // 1. Warp-parallel Hillis-Steele FP32 prefix sum of gamma across C = 64 tokens.
    float gv = 0.0f;
    if (tid < C) {
        const uint32_t t = c * C + tid;
        tg_beta[tid]     = (t < p.tokens) ? beta[uint64_t(t) * p.hv + j] : 0.0f;
        gv               = (t < p.tokens) ? g[uint64_t(t) * p.hv + j] : 0.0f;
    }
    if (warp < 2u) {
#pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const float o = __shfl_up_sync(0xffffffffu, gv, off);
            if (lane >= off) {
                gv = __fadd_rn(gv, o);
            }
        }
        tg_gamma[tid] = gv;
    }
    __syncthreads();
    if (tid >= 32u && tid < C) {
        gv            = __fadd_rn(gv, tg_gamma[31u]);
        tg_gamma[tid] = gv;
    }
    __syncthreads();
    if (tid < C) {
        gam[tid]               = tg_gamma[tid];
        tg_beta_exp_gamma[tid] = __fmul_rn(tg_beta[tid], expf(tg_gamma[tid]));
    }

    // 2. Coalesced k/q L2 norm + khat / qhat stores (8 warps x 32 lanes, 4 dims per lane).
    for (uint32_t i = warp; i < C; i += 8u) {
        const uint32_t t = c * C + i;
        float          k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float          q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (t < p.tokens) {
            const uint16_t* rowp = qkv + uint64_t(t) * p.qkv_stride;
            float           kf[4];
            float           qf[4];
            if (qkv_aligned8) {
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + kofs + lane * 4u), kf);
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + qofs + lane * 4u), qf);
            } else {
                for (uint32_t z = 0u; z < 4u; ++z) {
                    kf[z] = qw4_bf2f(rowp[kofs + lane * 4u + z]);
                    qf[z] = qw4_bf2f(rowp[qofs + lane * 4u + z]);
                }
            }
            const float ssk = qw4_warp_sum(
                fmaf(kf[3], kf[3], fmaf(kf[2], kf[2], fmaf(kf[1], kf[1], fmaf(kf[0], kf[0], 0.0f)))));
            const float ssq = qw4_warp_sum(
                fmaf(qf[3], qf[3], fmaf(qf[2], qf[2], fmaf(qf[1], qf[1], fmaf(qf[0], qf[0], 0.0f)))));
            const float rsk = rsqrtf(__fadd_rn(ssk, kQw4GpL2Eps));
            const float rsq = rsqrtf(__fadd_rn(ssq, kQw4GpL2Eps));
            k0              = __fmul_rn(kf[0], rsk);
            k1              = __fmul_rn(kf[1], rsk);
            k2              = __fmul_rn(kf[2], rsk);
            k3              = __fmul_rn(kf[3], rsk);
            q0              = __fmul_rn(__fmul_rn(qf[0], rsq), kQw4GpQScale);
            q1              = __fmul_rn(__fmul_rn(qf[1], rsq), kQw4GpQScale);
            q2              = __fmul_rn(__fmul_rn(qf[2], rsq), kQw4GpQScale);
            q3              = __fmul_rn(__fmul_rn(qf[3], rsq), kQw4GpQScale);
        }
        if (work_aligned16) {
            *reinterpret_cast<float4*>(&khat[i * QW4_GDN_DK + lane * 4u]) = make_float4(k0, k1, k2, k3);
            *reinterpret_cast<float4*>(&qhat[i * QW4_GDN_DK + lane * 4u]) = make_float4(q0, q1, q2, q3);
        } else {
            khat[i * QW4_GDN_DK + lane * 4u + 0u] = k0;
            khat[i * QW4_GDN_DK + lane * 4u + 1u] = k1;
            khat[i * QW4_GDN_DK + lane * 4u + 2u] = k2;
            khat[i * QW4_GDN_DK + lane * 4u + 3u] = k3;
            qhat[i * QW4_GDN_DK + lane * 4u + 0u] = q0;
            qhat[i * QW4_GDN_DK + lane * 4u + 1u] = q1;
            qhat[i * QW4_GDN_DK + lane * 4u + 2u] = q2;
            qhat[i * QW4_GDN_DK + lane * 4u + 3u] = q3;
        }
    }
    __syncthreads();

    // 3. m16n8k16 BF16 Tensor Core GEMMs for khat.khat^T and qhat.khat^T (2 x 64-col K-tiles).
    float dk[4][4];
    float dq[4][4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dk[m][i] = 0.0f;
            dq[m][i] = 0.0f;
        }
    }

    for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 64u) {
#pragma unroll
        for (uint32_t p4 = 0u; p4 < 4u; ++p4) {
            const uint32_t e    = tid + p4 * 256u;
            const uint32_t row  = e >> 4;
            const uint32_t col4 = e & 15u;
            const uint32_t d    = d0 + col4 * 4u;
            float4         kv, qv;
            if (work_aligned16) {
                kv = *reinterpret_cast<const float4*>(&khat[row * QW4_GDN_DK + d]);
                qv = *reinterpret_cast<const float4*>(&qhat[row * QW4_GDN_DK + d]);
            } else {
                kv = make_float4(khat[row * QW4_GDN_DK + d + 0u], khat[row * QW4_GDN_DK + d + 1u],
                                 khat[row * QW4_GDN_DK + d + 2u], khat[row * QW4_GDN_DK + d + 3u]);
                qv = make_float4(qhat[row * QW4_GDN_DK + d + 0u], qhat[row * QW4_GDN_DK + d + 1u],
                                 qhat[row * QW4_GDN_DK + d + 2u], qhat[row * QW4_GDN_DK + d + 3u]);
            }
            *reinterpret_cast<uint2*>(&smem.kq.khat[row][col4 * 4u]) =
                make_uint2(qw4gp_f2bf2(kv.x, kv.y), qw4gp_f2bf2(kv.z, kv.w));
            *reinterpret_cast<uint2*>(&smem.kq.qhat[row][col4 * 4u]) =
                make_uint2(qw4gp_f2bf2(qv.x, qv.y), qw4gp_f2bf2(qv.z, qv.w));
        }
        __syncthreads();

        const uint32_t n_row = warp * 8u + gid;
        for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.kq.khat[n_row][k0 + tig * 2u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.kq.khat[n_row][k0 + 8u + tig * 2u]);
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t r0 = m * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       ak[4];
                ak[0] = *reinterpret_cast<const uint32_t*>(&smem.kq.khat[r0][k0 + tig * 2u]);
                ak[1] = *reinterpret_cast<const uint32_t*>(&smem.kq.khat[r1][k0 + tig * 2u]);
                ak[2] = *reinterpret_cast<const uint32_t*>(&smem.kq.khat[r0][k0 + 8u + tig * 2u]);
                ak[3] = *reinterpret_cast<const uint32_t*>(&smem.kq.khat[r1][k0 + 8u + tig * 2u]);
                qw4gp_mma_bf16_16816(dk[m], ak, b0, b1);

                uint32_t aq[4];
                aq[0] = *reinterpret_cast<const uint32_t*>(&smem.kq.qhat[r0][k0 + tig * 2u]);
                aq[1] = *reinterpret_cast<const uint32_t*>(&smem.kq.qhat[r1][k0 + tig * 2u]);
                aq[2] = *reinterpret_cast<const uint32_t*>(&smem.kq.qhat[r0][k0 + 8u + tig * 2u]);
                aq[3] = *reinterpret_cast<const uint32_t*>(&smem.kq.qhat[r1][k0 + 8u + tig * 2u]);
                qw4gp_mma_bf16_16816(dq[m], aq, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t ca  = warp * 8u + tig * 2u;
    const uint32_t cb  = ca + 1u;
    const float    gca = tg_gamma[ca];
    const float    gcb = tg_gamma[cb];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t r   = m * 16u + gid + sub * 8u;
            const float    gr  = tg_gamma[r];
            const float    br  = tg_beta[r];
            float          lva = 0.0f, ava = 0.0f;
            float          lvb = 0.0f, avb = 0.0f;
            if (ca <= r) {
                const float dec = expf(__fsub_rn(gr, gca));
                ava             = __fmul_rn(dq[m][sub * 2u + 0u], dec);
                if (ca < r) {
                    lva = -__fmul_rn(__fmul_rn(dk[m][sub * 2u + 0u], br), dec);
                }
            }
            if (cb <= r) {
                const float dec = expf(__fsub_rn(gr, gcb));
                avb             = __fmul_rn(dq[m][sub * 2u + 1u], dec);
                if (cb < r) {
                    lvb = -__fmul_rn(__fmul_rn(dk[m][sub * 2u + 1u], br), dec);
                }
            }
            smem.L_old[r][ca] = lva;
            smem.L_old[r][cb] = lvb;
            tg_L[r][ca]       = (ca == r) ? 1.0f : 0.0f;
            tg_L[r][cb]       = (cb == r) ? 1.0f : 0.0f;
            if constexpr (kBf16Wa) {
                // ca even -> 4 B aligned pair store (work is always >= 4 B aligned).
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(Aqk) + r * C + ca) = qw4gp_f2bf2(ava, avb);
            } else {
                if (work_aligned16) {
                    *reinterpret_cast<float2*>(&Aqk[r * C + ca]) = make_float2(ava, avb);
                } else {
                    Aqk[r * C + ca] = ava;
                    Aqk[r * C + cb] = avb;
                }
            }
        }
    }
    __syncthreads();

    // 4. FP32 lower-triangular solve: T = (I - L)^{-1}.
    qw4gp_tri_solve_serial(smem.L_old, tg_L, tid);

    // 5. m16n8k16 BF16 Tensor Core U = T * (beta V) and W = T * (beta e^gamma khat) across 2 x 64-col slices.
    const bool     qkv_v_aligned8 = qkv_aligned8 && ((vofs & 3u) == 0u);
    const uint32_t w_m            = warp >> 1;         // 0..3 (16 rows)
    const uint32_t w_n            = (warp & 1u) * 32u; // 0 or 32 (4 N-tiles)
    const uint32_t k_end          = (w_m + 1u) * 16u;

    for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 64u) {
#pragma unroll
        for (uint32_t p4 = 0u; p4 < 4u; ++p4) {
            const uint32_t e    = tid + p4 * 256u;
            const uint32_t row  = e >> 4;
            const uint32_t col4 = e & 15u;
            const uint32_t d    = d0 + col4 * 4u;
            const uint32_t t    = c * C + row;

            uint2 vb2 = make_uint2(0u, 0u);
            if (t < p.tokens) {
                const float     bt = tg_beta[row];
                const uint16_t* vp = qkv + uint64_t(t) * p.qkv_stride + vofs + d;
                float           vf[4];
                if (qkv_v_aligned8) {
                    qw4_unpack4(*reinterpret_cast<const uint2*>(vp), vf);
                } else {
                    vf[0] = qw4_bf2f(vp[0]);
                    vf[1] = qw4_bf2f(vp[1]);
                    vf[2] = qw4_bf2f(vp[2]);
                    vf[3] = qw4_bf2f(vp[3]);
                }
                vb2 = make_uint2(qw4gp_f2bf2(__fmul_rn(vf[0], bt), __fmul_rn(vf[1], bt)),
                                 qw4gp_f2bf2(__fmul_rn(vf[2], bt), __fmul_rn(vf[3], bt)));
            }
            *reinterpret_cast<uint2*>(&smem.uw.vb[row][col4 * 4u]) = vb2;

            float4 kv;
            if (work_aligned16) {
                kv = *reinterpret_cast<const float4*>(&khat[row * QW4_GDN_DK + d]);
            } else {
                kv = make_float4(khat[row * QW4_GDN_DK + d + 0u], khat[row * QW4_GDN_DK + d + 1u],
                                 khat[row * QW4_GDN_DK + d + 2u], khat[row * QW4_GDN_DK + d + 3u]);
            }
            const float beg = tg_beta_exp_gamma[row];
            *reinterpret_cast<uint2*>(&smem.uw.kbv[row][col4 * 4u]) =
                make_uint2(qw4gp_f2bf2(__fmul_rn(kv.x, beg), __fmul_rn(kv.y, beg)),
                           qw4gp_f2bf2(__fmul_rn(kv.z, beg), __fmul_rn(kv.w, beg)));
        }
        __syncthreads();

        float u_acc[4][4];
        float w_acc[4][4];
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                u_acc[ns][i] = 0.0f;
                w_acc[ns][i] = 0.0f;
            }
        }

        for (uint32_t k0 = 0u; k0 < k_end; k0 += 16u) {
            const uint32_t r0  = w_m * 16u + gid;
            const uint32_t r1  = r0 + 8u;
            const uint32_t kr0 = k0 + tig * 2u;
            const uint32_t kr1 = k0 + 8u + tig * 2u;
            uint32_t       at[4];
            at[0] = qw4gp_f2bf2(tg_L[r0][kr0], tg_L[r0][kr0 + 1u]);
            at[1] = qw4gp_f2bf2(tg_L[r1][kr0], tg_L[r1][kr0 + 1u]);
            at[2] = qw4gp_f2bf2(tg_L[r0][kr1], tg_L[r0][kr1 + 1u]);
            at[3] = qw4gp_f2bf2(tg_L[r1][kr1], tg_L[r1][kr1 + 1u]);

#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ncol = w_n + ns * 8u + gid;
                const uint32_t bv0  = qw4gp_u16p(smem.uw.vb[kr0][ncol], smem.uw.vb[kr0 + 1u][ncol]);
                const uint32_t bv1  = qw4gp_u16p(smem.uw.vb[kr1][ncol], smem.uw.vb[kr1 + 1u][ncol]);
                qw4gp_mma_bf16_16816(u_acc[ns], at, bv0, bv1);
                const uint32_t bk0  = qw4gp_u16p(smem.uw.kbv[kr0][ncol], smem.uw.kbv[kr0 + 1u][ncol]);
                const uint32_t bk1  = qw4gp_u16p(smem.uw.kbv[kr1][ncol], smem.uw.kbv[kr1 + 1u][ncol]);
                qw4gp_mma_bf16_16816(w_acc[ns], at, bk0, bk1);
            }
        }

        const uint32_t ra = w_m * 16u + gid;
        const uint32_t rb = ra + 8u;
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col_a = d0 + w_n + ns * 8u + tig * 2u;
            if (work_aligned16) {
                *reinterpret_cast<float2*>(&U[ra * QW4_GDN_DV + col_a]) = make_float2(u_acc[ns][0], u_acc[ns][1]);
                *reinterpret_cast<float2*>(&U[rb * QW4_GDN_DV + col_a]) = make_float2(u_acc[ns][2], u_acc[ns][3]);
            } else {
                U[ra * QW4_GDN_DV + col_a + 0u] = u_acc[ns][0];
                U[ra * QW4_GDN_DV + col_a + 1u] = u_acc[ns][1];
                U[rb * QW4_GDN_DV + col_a + 0u] = u_acc[ns][2];
                U[rb * QW4_GDN_DV + col_a + 1u] = u_acc[ns][3];
            }
            if constexpr (kBf16Wa) {
                uint16_t* W16 = reinterpret_cast<uint16_t*>(W);
                *reinterpret_cast<uint32_t*>(W16 + ra * QW4_GDN_DK + col_a) = qw4gp_f2bf2(w_acc[ns][0], w_acc[ns][1]);
                *reinterpret_cast<uint32_t*>(W16 + rb * QW4_GDN_DK + col_a) = qw4gp_f2bf2(w_acc[ns][2], w_acc[ns][3]);
            } else {
                if (work_aligned16) {
                    *reinterpret_cast<float2*>(&W[ra * QW4_GDN_DK + col_a]) =
                        make_float2(w_acc[ns][0], w_acc[ns][1]);
                    *reinterpret_cast<float2*>(&W[rb * QW4_GDN_DK + col_a]) =
                        make_float2(w_acc[ns][2], w_acc[ns][3]);
                } else {
                    W[ra * QW4_GDN_DK + col_a + 0u] = w_acc[ns][0];
                    W[ra * QW4_GDN_DK + col_a + 1u] = w_acc[ns][1];
                    W[rb * QW4_GDN_DK + col_a + 0u] = w_acc[ns][2];
                    W[rb * QW4_GDN_DK + col_a + 1u] = w_acc[ns][3];
                }
            }
        }
        __syncthreads();
    }
}

template <bool kBf16Wa>
__launch_bounds__(128)
__global__ void qw4_gdn_chunk_scan_bf16_tc(const float* work, const float* state_in, float* state_out, uint16_t* out,
                                           Qw4GdnChunkParams p) {
    static_assert(QW4_GDN_CHUNK == 64u && QW4_GDN_DK == 128u && QW4_GDN_DV == 128u,
                  "qw4_gdn_chunk_scan_bf16_tc assumes C=64, DK=DV=128");

    __shared__ __align__(16) float    tg_S[QW4_GDN_DK][32u];       // 16,384 B (FP32 recurrent state)
    __shared__ __align__(16) uint16_t tg_vnew[QW4_GDN_CHUNK][40u]; //  5,120 B (BF16)
    __shared__ __align__(16) uint16_t tg_buf[QW4_GDN_CHUNK][72u];  //  9,216 B (BF16)
    __shared__ float                  tg_qdec[QW4_GDN_CHUNK];      //    256 B
    __shared__ float                  tg_kdec[QW4_GDN_CHUNK];      //    256 B

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tig    = lane & 3u;
    const uint32_t slice  = blockIdx.x;
    const uint32_t j      = blockIdx.y;
    const uint32_t v_base = slice * 32u;
    const uint32_t C      = QW4_GDN_CHUNK;
    const uint64_t sbase  = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    const bool work_aligned16 = (reinterpret_cast<uintptr_t>(work) & 15u) == 0u;
    const bool sin_aligned16  = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool sout_aligned16 = (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;
    const bool out_aligned4   = (reinterpret_cast<uintptr_t>(out) & 3u) == 0u;

#pragma unroll
    for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
        const uint32_t e    = tid + p8 * 128u;
        const uint32_t row  = e >> 3;
        const uint32_t col4 = e & 7u;
        const uint32_t c_lo = col4 * 4u;
        const uint32_t sw_c = qw4gp_sw32(row, c_lo);
        const float*   sp   = state_in + sbase + uint64_t(row) * QW4_GDN_DV + v_base + c_lo;
        float4         sv;
        if (sin_aligned16) {
            sv = *reinterpret_cast<const float4*>(sp);
        } else {
            sv = make_float4(sp[0], sp[1], sp[2], sp[3]);
        }
        *reinterpret_cast<float4*>(&tg_S[row][sw_c]) = sv;
    }
    __syncthreads();

    const uint32_t m0 = warp * 16u;

    for (uint32_t ch = 0u; ch < p.n_chunks; ++ch) {
        const float* wk    = work + (uint64_t(ch) * p.hv + j) * QW4_GDN_WORK_FLOATS;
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
        __syncthreads();

        // 1. V_new = U - W * S
        float ws[4][4];
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                ws[ns][i] = 0.0f;
            }
        }
        for (uint32_t k_tile = 0u; k_tile < QW4_GDN_DK; k_tile += 64u) {
            if constexpr (kBf16Wa) {
                // prep stored W as packed RNE BF16 (identical rounding to the FP32 path below).
                qw4gp_stage_bf16_tile64(tg_buf, reinterpret_cast<const uint16_t*>(W) + k_tile, QW4_GDN_DK, tid,
                                        work_aligned16);
                qw4gp_cp_async_commit();
                qw4gp_cp_async_wait<0>();
            } else {
#pragma unroll
                for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
                    const uint32_t e    = tid + p8 * 128u;
                    const uint32_t row  = e >> 4;
                    const uint32_t col4 = e & 15u;
                    const float*   wp   = W + row * QW4_GDN_DK + k_tile + col4 * 4u;
                    float4         wv;
                    if (work_aligned16) {
                        wv = *reinterpret_cast<const float4*>(wp);
                    } else {
                        wv = make_float4(wp[0], wp[1], wp[2], wp[3]);
                    }
                    *reinterpret_cast<uint2*>(&tg_buf[row][col4 * 4u]) =
                        make_uint2(qw4gp_f2bf2(wv.x, wv.y), qw4gp_f2bf2(wv.z, wv.w));
                }
            }
            __syncthreads();

            for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + tig * 2u]);
                a[1] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + tig * 2u]);
                a[2] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + 8u + tig * 2u]);
                a[3] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + 8u + tig * 2u]);

                const uint32_t sr0a = k_tile + k0 + tig * 2u;
                const uint32_t sr0b = sr0a + 1u;
                const uint32_t sr1a = k_tile + k0 + 8u + tig * 2u;
                const uint32_t sr1b = sr1a + 1u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0 =
                        qw4gp_f2bf2(tg_S[sr0a][qw4gp_sw32(sr0a, ncol)], tg_S[sr0b][qw4gp_sw32(sr0b, ncol)]);
                    const uint32_t b1 =
                        qw4gp_f2bf2(tg_S[sr1a][qw4gp_sw32(sr1a, ncol)], tg_S[sr1b][qw4gp_sw32(sr1b, ncol)]);
                    qw4gp_mma_bf16_16816(ws[ns], a, b0, b1);
                }
            }
            __syncthreads();
        }

        {
            const uint32_t ra = m0 + gid;
            const uint32_t rb = ra + 8u;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ca = ns * 8u + tig * 2u;
                const uint32_t cb = ca + 1u;
                float2         ua, ub;
                if (work_aligned16) {
                    ua = *reinterpret_cast<const float2*>(&U[ra * QW4_GDN_DV + v_base + ca]);
                    ub = *reinterpret_cast<const float2*>(&U[rb * QW4_GDN_DV + v_base + ca]);
                } else {
                    ua = make_float2(U[ra * QW4_GDN_DV + v_base + ca], U[ra * QW4_GDN_DV + v_base + cb]);
                    ub = make_float2(U[rb * QW4_GDN_DV + v_base + ca], U[rb * QW4_GDN_DV + v_base + cb]);
                }
                tg_vnew[ra][ca] = qw4_f2bf(__fsub_rn(ua.x, ws[ns][0]));
                tg_vnew[ra][cb] = qw4_f2bf(__fsub_rn(ua.y, ws[ns][1]));
                tg_vnew[rb][ca] = qw4_f2bf(__fsub_rn(ub.x, ws[ns][2]));
                tg_vnew[rb][cb] = qw4_f2bf(__fsub_rn(ub.y, ws[ns][3]));
            }
        }
        __syncthreads();

        // 2. O = (qhat * e^gamma) * S + Aqk * V_new
        float o_acc[4][4];
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                o_acc[ns][i] = 0.0f;
            }
        }
        for (uint32_t k_tile = 0u; k_tile < QW4_GDN_DK; k_tile += 64u) {
#pragma unroll
            for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
                const uint32_t e    = tid + p8 * 128u;
                const uint32_t row  = e >> 4;
                const uint32_t col4 = e & 15u;
                const float    qd   = tg_qdec[row];
                const float*   qp   = qhat + row * QW4_GDN_DK + k_tile + col4 * 4u;
                float4         qv;
                if (work_aligned16) {
                    qv = *reinterpret_cast<const float4*>(qp);
                } else {
                    qv = make_float4(qp[0], qp[1], qp[2], qp[3]);
                }
                *reinterpret_cast<uint2*>(&tg_buf[row][col4 * 4u]) = make_uint2(
                    qw4gp_f2bf2(__fmul_rn(qv.x, qd), __fmul_rn(qv.y, qd)),
                    qw4gp_f2bf2(__fmul_rn(qv.z, qd), __fmul_rn(qv.w, qd)));
            }
            __syncthreads();

            for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + tig * 2u]);
                a[1] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + tig * 2u]);
                a[2] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + 8u + tig * 2u]);
                a[3] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + 8u + tig * 2u]);

                const uint32_t sr0a = k_tile + k0 + tig * 2u;
                const uint32_t sr0b = sr0a + 1u;
                const uint32_t sr1a = k_tile + k0 + 8u + tig * 2u;
                const uint32_t sr1b = sr1a + 1u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0 =
                        qw4gp_f2bf2(tg_S[sr0a][qw4gp_sw32(sr0a, ncol)], tg_S[sr0b][qw4gp_sw32(sr0b, ncol)]);
                    const uint32_t b1 =
                        qw4gp_f2bf2(tg_S[sr1a][qw4gp_sw32(sr1a, ncol)], tg_S[sr1b][qw4gp_sw32(sr1b, ncol)]);
                    qw4gp_mma_bf16_16816(o_acc[ns], a, b0, b1);
                }
            }
            __syncthreads();
        }

        if constexpr (kBf16Wa) {
            qw4gp_stage_bf16_tile64(tg_buf, reinterpret_cast<const uint16_t*>(Aqk), C, tid, work_aligned16);
            qw4gp_cp_async_commit();
            qw4gp_cp_async_wait<0>();
        } else {
#pragma unroll
            for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
                const uint32_t e    = tid + p8 * 128u;
                const uint32_t row  = e >> 4;
                const uint32_t col4 = e & 15u;
                const float*   ap   = Aqk + row * C + col4 * 4u;
                float4         av;
                if (work_aligned16) {
                    av = *reinterpret_cast<const float4*>(ap);
                } else {
                    av = make_float4(ap[0], ap[1], ap[2], ap[3]);
                }
                *reinterpret_cast<uint2*>(&tg_buf[row][col4 * 4u]) =
                    make_uint2(qw4gp_f2bf2(av.x, av.y), qw4gp_f2bf2(av.z, av.w));
            }
        }
        __syncthreads();

        {
            const uint32_t k_end = (warp + 1u) * 16u;
            for (uint32_t k0 = 0u; k0 < k_end; k0 += 16u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + tig * 2u]);
                a[1] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + tig * 2u]);
                a[2] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + 8u + tig * 2u]);
                a[3] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + 8u + tig * 2u]);

                const uint32_t vr0 = k0 + tig * 2u;
                const uint32_t vr1 = k0 + 8u + tig * 2u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0   = qw4gp_u16p(tg_vnew[vr0][ncol], tg_vnew[vr0 + 1u][ncol]);
                    const uint32_t b1   = qw4gp_u16p(tg_vnew[vr1][ncol], tg_vnew[vr1 + 1u][ncol]);
                    qw4gp_mma_bf16_16816(o_acc[ns], a, b0, b1);
                }
            }
        }
        __syncthreads();

        {
            const uint32_t ra = m0 + gid;
            const uint32_t rb = ra + 8u;
            const uint32_t ta = ch * C + ra;
            const uint32_t tb = ch * C + rb;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ca = ns * 8u + tig * 2u;
                if (ta < p.tokens) {
                    uint16_t*      dst = out + (uint64_t(ta) * p.hv + j) * QW4_GDN_DV + v_base + ca;
                    const uint16_t b0  = qw4_f2bf(o_acc[ns][0]);
                    const uint16_t b1  = qw4_f2bf(o_acc[ns][1]);
                    if (out_aligned4) {
                        *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
                    } else {
                        dst[0] = b0;
                        dst[1] = b1;
                    }
                }
                if (tb < p.tokens) {
                    uint16_t*      dst = out + (uint64_t(tb) * p.hv + j) * QW4_GDN_DV + v_base + ca;
                    const uint16_t b0  = qw4_f2bf(o_acc[ns][2]);
                    const uint16_t b1  = qw4_f2bf(o_acc[ns][3]);
                    if (out_aligned4) {
                        *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
                    } else {
                        dst[0] = b0;
                        dst[1] = b1;
                    }
                }
            }
        }

        // 3. S <- e^{gamma_63} * S + K'^T * V_new
        const float sdec = expf(glast);
        for (uint32_t m_half = 0u; m_half < QW4_GDN_DK; m_half += 64u) {
#pragma unroll
            for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
                const uint32_t e    = tid + p8 * 128u;
                const uint32_t t    = e >> 4;
                const uint32_t col4 = e & 15u;
                const float    kd   = tg_kdec[t];
                const float*   kp   = khat + t * QW4_GDN_DK + m_half + col4 * 4u;
                float4         kv;
                if (work_aligned16) {
                    kv = *reinterpret_cast<const float4*>(kp);
                } else {
                    kv = make_float4(kp[0], kp[1], kp[2], kp[3]);
                }
                const uint32_t k01        = qw4gp_f2bf2(__fmul_rn(kv.x, kd), __fmul_rn(kv.y, kd));
                const uint32_t k23        = qw4gp_f2bf2(__fmul_rn(kv.z, kd), __fmul_rn(kv.w, kd));
                tg_buf[col4 * 4u + 0u][t] = static_cast<uint16_t>(k01);
                tg_buf[col4 * 4u + 1u][t] = static_cast<uint16_t>(k01 >> 16);
                tg_buf[col4 * 4u + 2u][t] = static_cast<uint16_t>(k23);
                tg_buf[col4 * 4u + 3u][t] = static_cast<uint16_t>(k23 >> 16);
            }
            __syncthreads();

            float su[4][4];
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    su[ns][i] = 0.0f;
                }
            }
            for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
                const uint32_t r0 = m0 + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + tig * 2u]);
                a[1] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + tig * 2u]);
                a[2] = *reinterpret_cast<const uint32_t*>(&tg_buf[r0][k0 + 8u + tig * 2u]);
                a[3] = *reinterpret_cast<const uint32_t*>(&tg_buf[r1][k0 + 8u + tig * 2u]);

                const uint32_t vr0 = k0 + tig * 2u;
                const uint32_t vr1 = k0 + 8u + tig * 2u;
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t ncol = ns * 8u + gid;
                    const uint32_t b0   = qw4gp_u16p(tg_vnew[vr0][ncol], tg_vnew[vr0 + 1u][ncol]);
                    const uint32_t b1   = qw4gp_u16p(tg_vnew[vr1][ncol], tg_vnew[vr1 + 1u][ncol]);
                    qw4gp_mma_bf16_16816(su[ns], a, b0, b1);
                }
            }

            const uint32_t ra    = m_half + m0 + gid;
            const uint32_t rb    = ra + 8u;
            const uint32_t sw_ra = (ra & 3u) << 3;
            const uint32_t sw_rb = (rb & 3u) << 3;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ca = ns * 8u + tig * 2u;
                const uint32_t cb = ca + 1u;
                tg_S[ra][ca ^ sw_ra] = __fadd_rn(__fmul_rn(tg_S[ra][ca ^ sw_ra], sdec), su[ns][0]);
                tg_S[ra][cb ^ sw_ra] = __fadd_rn(__fmul_rn(tg_S[ra][cb ^ sw_ra], sdec), su[ns][1]);
                tg_S[rb][ca ^ sw_rb] = __fadd_rn(__fmul_rn(tg_S[rb][ca ^ sw_rb], sdec), su[ns][2]);
                tg_S[rb][cb ^ sw_rb] = __fadd_rn(__fmul_rn(tg_S[rb][cb ^ sw_rb], sdec), su[ns][3]);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t p8 = 0u; p8 < 8u; ++p8) {
        const uint32_t e    = tid + p8 * 128u;
        const uint32_t row  = e >> 3;
        const uint32_t col4 = e & 7u;
        const uint32_t c_lo = col4 * 4u;
        const uint32_t sw_c = qw4gp_sw32(row, c_lo);
        const float4   sv   = *reinterpret_cast<const float4*>(&tg_S[row][sw_c]);
        float*         dp   = state_out + sbase + uint64_t(row) * QW4_GDN_DV + v_base + c_lo;
        if (sout_aligned16) {
            *reinterpret_cast<float4*>(dp) = sv;
        } else {
            dp[0] = sv.x;
            dp[1] = sv.y;
            dp[2] = sv.z;
            dp[3] = sv.w;
        }
    }
}

// ===============================================================================================================
// v0.20.0 GDN prefill V2 (rollback STATOR_NO_V20_GDN_PREFILL_V2=1 -> the v0.17 *_bf16_tc pair above).
//
// Fully BF16-packed `work` slab (byte offsets / QW4_GDN_WORK_FLOATS unchanged, so gdn_chunk_work_bytes() and every
// caller allocation stay valid). Each operand lives in the LOWER half of its FP32 sub-slab as packed RNE BF16:
//   KHAT : K'[t][d] = bf16(khat[t][d] * exp(gamma_63 - gamma_t))  [64][128]  (scan-ready S-update operand)
//   QHAT : Q'[t][d] = bf16(qhat[t][d] * exp(gamma_t))             [64][128]  (scan-ready output operand)
//   U    : bf16(U) [64][128]  (kPackU; FP32 [64][128] when !kPackU)
//   W    : bf16(W) [64][128];  AQK: bf16(Aqk) [64][64];  GAMMA: FP32 cumulative gamma [64]
// K' / Q' / W / Aqk carry exactly the RNE BF16 values the v0.17 scan formed on load (same expf / __fmul_rn operands),
// so with kPackU == false the V2 pair is BITWISE identical (out + state) to qw4_gdn_chunk_{prep,scan}_bf16_tc<true>;
// kPackU == true (production) only adds the BF16 rounding of U before V_new = U - W S.
// Alignment invariants: QW4_GDN_WORK_FLOATS * 4 = 147,712 B and every sub-slab offset are multiples of 16 B, and every
// BF16 row stride is 256 B (KHAT / QHAT / U / W) or 128 B (AQK), so for a 16 B-aligned `work` (enforced by the
// launcher; else the v0.17 path runs) every slab / sub-slab / row base is 16 B aligned for ANY chunk count, head and
// tail length. The prep writes every element of every lower-half operand (tail rows t >= tokens included), so the
// scan never reads uninitialised (or NaN-poisoned) work bytes.
// ===============================================================================================================

// Prep, grid (n_chunks, Hv) x 256 (8 warps). Static SMEM 45,056 B (<= 48 KiB; 2 blocks / SM like v0.17).
//   1. Every warp forms the FP32 Hillis-Steele gamma prefix of all 64 tokens itself (bitwise == v0.15) -> no barrier.
//   2. k / q L2 norms per row (warp per row): BF16 khat / qhat -> SMEM (full K = 128), scan-ready K' / Q' -> work,
//      rsqrt(|k|^2 + eps) / beta e^gamma per row -> SMEM.
//   3. khat khat^T and qhat khat^T (m16n8k16, ldmatrix operands) over K = 128 in ONE pass (v0.17: 2 K-tiles + 4 barriers
//      + an FP32 global re-read of khat / qhat).
//   4. Masked L (FP32, [64][72] bank-conflict-free float2 stores) + BF16 Aqk.
//   5. Barrier-free column-parallel forward substitution: thread j owns column j of T = (I - L)^{-1} (column j only
//      depends on column j), same fmaf order as v0.16 (v0.16: 33 block barriers), and writes BF16 T directly.
//   6. U = T (beta V), W = T (beta e^gamma khat) (m16n8k16, ldmatrix / ldmatrix.trans), khat re-formed bitwise from the
//      raw k row and the SMEM rsqrt (16 B qkv loads; V rows were L2-prefetched at kernel start).
// 7 block barriers total (v0.17: 44).
template <bool kPackU>
__launch_bounds__(256, 2)
__global__ void qw4_gdn_chunk_prep_v20(const uint16_t* qkv, const float* beta, const float* g, float* work,
                                       Qw4GdnChunkParams p) {
    static_assert(QW4_GDN_CHUNK == 64u && QW4_GDN_DK == 128u && QW4_GDN_DV == 128u,
                  "qw4_gdn_chunk_prep_v20 assumes C=64, DK=DV=128");
    static_assert((QW4_GDN_WORK_FLOATS % 4u) == 0u && (QW4_GDN_WORK_KHAT % 4u) == 0u && (QW4_GDN_WORK_QHAT % 4u) == 0u &&
                      (QW4_GDN_WORK_U % 4u) == 0u && (QW4_GDN_WORK_W % 4u) == 0u && (QW4_GDN_WORK_AQK % 4u) == 0u &&
                      (QW4_GDN_WORK_GAMMA % 4u) == 0u,
                  "v0.20 work slab / sub-slab offsets must stay 16-byte multiples");

    __shared__ __align__(16) union {
        struct {
            uint16_t khat[QW4_GDN_CHUNK][136u]; // 17,408 B (BF16 khat, full K; 272 B rows: ldmatrix conflict-free)
            uint16_t qhat[QW4_GDN_CHUNK][136u]; // 17,408 B
        } kq;
        struct {
            float T[QW4_GDN_CHUNK][QW4_GDN_CHUNK]; // 16,384 B (FP32 T, column-private during the solve)
            float L[QW4_GDN_CHUNK][72u];           // 18,432 B (FP32 strictly-lower L; 288 B rows)
        } sv;
        struct {
            uint16_t vb[QW4_GDN_CHUNK][72u];  // 9,216 B (BF16 beta V, [t][d] 64-col tile)
            uint16_t kbv[QW4_GDN_CHUNK][72u]; // 9,216 B (BF16 beta e^gamma khat)
        } uw;
    } sm;                                                  // 34,816 B
    __shared__ __align__(16) uint16_t tg_tb[QW4_GDN_CHUNK][72u]; // 9,216 B (BF16 T, MMA A operand)
    __shared__ float                  tg_gamma[QW4_GDN_CHUNK];   // 256 B
    __shared__ float                  tg_beta[QW4_GDN_CHUNK];    // 256 B
    __shared__ float                  tg_beg[QW4_GDN_CHUNK];     // 256 B
    __shared__ float                  tg_rsk[QW4_GDN_CHUNK];     // 256 B

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t q8   = lane >> 3; // ldmatrix: matrix supplied by this lane
    const uint32_t r8   = lane & 7u; // ldmatrix: row supplied by this lane
    const uint32_t c    = blockIdx.x;
    const uint32_t j    = blockIdx.y;
    const uint32_t hk   = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t C    = QW4_GDN_CHUNK;
    const uint32_t t0   = c * C;

    float*         wk   = work + (uint64_t(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
    uint16_t*      K16  = reinterpret_cast<uint16_t*>(wk + QW4_GDN_WORK_KHAT);
    uint16_t*      Q16  = reinterpret_cast<uint16_t*>(wk + QW4_GDN_WORK_QHAT);
    float*         U    = wk + QW4_GDN_WORK_U;
    uint16_t*      W16  = reinterpret_cast<uint16_t*>(wk + QW4_GDN_WORK_W);
    uint16_t*      A16  = reinterpret_cast<uint16_t*>(wk + QW4_GDN_WORK_AQK);
    float*         gam  = wk + QW4_GDN_WORK_GAMMA;
    const uint32_t kofs = p.hk * QW4_GDN_DK + hk * QW4_GDN_DK;
    const uint32_t qofs = hk * QW4_GDN_DK;
    const uint32_t vofs = 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;
    const bool     qkv_aligned8  = ((reinterpret_cast<uintptr_t>(qkv) & 7u) == 0u) && ((p.qkv_stride & 3u) == 0u);
    const bool     qkv_aligned16 = ((reinterpret_cast<uintptr_t>(qkv) & 15u) == 0u) && ((p.qkv_stride & 7u) == 0u);

    // 0. Warm L2 with this block's V rows (first touched in phase 6).
    if (tid < 2u * C) {
        const uint32_t t = t0 + (tid >> 1);
        if (t < p.tokens) {
            qw4gp_prefetch_l2(qkv + uint64_t(t) * p.qkv_stride + vofs + (tid & 1u) * 64u);
        }
    }

    // 1. Per-warp FP32 Hillis-Steele prefix (low / high 32 tokens; high += low total, bitwise == v0.15) + beta.
    float glo = 0.0f, ghi = 0.0f, blo = 0.0f, bhi = 0.0f;
    {
        const uint32_t ta = t0 + lane;
        const uint32_t tb = ta + 32u;
        if (ta < p.tokens) {
            glo = g[uint64_t(ta) * p.hv + j];
            blo = beta[uint64_t(ta) * p.hv + j];
        }
        if (tb < p.tokens) {
            ghi = g[uint64_t(tb) * p.hv + j];
            bhi = beta[uint64_t(tb) * p.hv + j];
        }
    }
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const float ol = __shfl_up_sync(0xffffffffu, glo, off);
        const float oh = __shfl_up_sync(0xffffffffu, ghi, off);
        if (lane >= off) {
            glo = __fadd_rn(glo, ol);
            ghi = __fadd_rn(ghi, oh);
        }
    }
    ghi               = __fadd_rn(ghi, __shfl_sync(0xffffffffu, glo, 31));
    const float glast = __shfl_sync(0xffffffffu, ghi, 31);
    if (warp == 0u) {
        tg_gamma[lane]       = glo;
        tg_gamma[32u + lane] = ghi;
        tg_beta[lane]        = blo;
        tg_beta[32u + lane]  = bhi;
        gam[lane]            = glo;
        gam[32u + lane]      = ghi;
    }

    // 2. k / q L2 norm per row (warp per row, 4 dims per lane): BF16 khat / qhat -> SMEM, K' / Q' -> work.
    for (uint32_t i = warp; i < C; i += 8u) {
        const uint32_t t  = t0 + i;
        const float    gi = __shfl_sync(0xffffffffu, (i < 32u) ? glo : ghi, i & 31u); // i is warp-uniform
        const float    bi = __shfl_sync(0xffffffffu, (i < 32u) ? blo : bhi, i & 31u);
        float          k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float          q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float          rsk = 0.0f;
        if (t < p.tokens) {
            const uint16_t* rowp = qkv + uint64_t(t) * p.qkv_stride;
            float           kf[4];
            float           qf[4];
            if (qkv_aligned8) {
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + kofs + lane * 4u), kf);
                qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + qofs + lane * 4u), qf);
            } else {
                for (uint32_t z = 0u; z < 4u; ++z) {
                    kf[z] = qw4_bf2f(rowp[kofs + lane * 4u + z]);
                    qf[z] = qw4_bf2f(rowp[qofs + lane * 4u + z]);
                }
            }
            const float ssk = qw4_warp_sum(
                fmaf(kf[3], kf[3], fmaf(kf[2], kf[2], fmaf(kf[1], kf[1], fmaf(kf[0], kf[0], 0.0f)))));
            const float ssq = qw4_warp_sum(
                fmaf(qf[3], qf[3], fmaf(qf[2], qf[2], fmaf(qf[1], qf[1], fmaf(qf[0], qf[0], 0.0f)))));
            rsk             = rsqrtf(__fadd_rn(ssk, kQw4GpL2Eps));
            const float rsq = rsqrtf(__fadd_rn(ssq, kQw4GpL2Eps));
            k0              = __fmul_rn(kf[0], rsk);
            k1              = __fmul_rn(kf[1], rsk);
            k2              = __fmul_rn(kf[2], rsk);
            k3              = __fmul_rn(kf[3], rsk);
            q0              = __fmul_rn(__fmul_rn(qf[0], rsq), kQw4GpQScale);
            q1              = __fmul_rn(__fmul_rn(qf[1], rsq), kQw4GpQScale);
            q2              = __fmul_rn(__fmul_rn(qf[2], rsq), kQw4GpQScale);
            q3              = __fmul_rn(__fmul_rn(qf[3], rsq), kQw4GpQScale);
        }
        const float qd = expf(gi);                   // == v0.17 scan tg_qdec
        const float kd = expf(__fsub_rn(glast, gi)); // == v0.17 scan tg_kdec
        *reinterpret_cast<uint2*>(&sm.kq.khat[i][lane * 4u]) =
            make_uint2(qw4gp_f2bf2(k0, k1), qw4gp_f2bf2(k2, k3));
        *reinterpret_cast<uint2*>(&sm.kq.qhat[i][lane * 4u]) =
            make_uint2(qw4gp_f2bf2(q0, q1), qw4gp_f2bf2(q2, q3));
        *reinterpret_cast<uint2*>(K16 + i * QW4_GDN_DK + lane * 4u) =
            make_uint2(qw4gp_f2bf2(__fmul_rn(k0, kd), __fmul_rn(k1, kd)),
                       qw4gp_f2bf2(__fmul_rn(k2, kd), __fmul_rn(k3, kd)));
        *reinterpret_cast<uint2*>(Q16 + i * QW4_GDN_DK + lane * 4u) =
            make_uint2(qw4gp_f2bf2(__fmul_rn(q0, qd), __fmul_rn(q1, qd)),
                       qw4gp_f2bf2(__fmul_rn(q2, qd), __fmul_rn(q3, qd)));
        if (lane == 0u) {
            tg_rsk[i] = rsk;
            tg_beg[i] = __fmul_rn(bi, qd); // == v0.17 tg_beta_exp_gamma
        }
    }
    __syncthreads(); // (1) kq / tg_* complete

    // 3. khat khat^T and qhat khat^T over the full K = 128 (warp: 8 cols x 64 rows).
    float dk[4][4];
    float dq[4][4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dk[m][i] = 0.0f;
            dq[m][i] = 0.0f;
        }
    }
    {
        const uint32_t n_row = warp * 8u + r8;
#pragma unroll 2
        for (uint32_t k0 = 0u; k0 < QW4_GDN_DK; k0 += 32u) {
            uint32_t bb[4]; // {b0, b1} of k-step k0, {b0, b1} of k-step k0 + 16
            qw4gp_ldsm_x4(bb, &sm.kq.khat[n_row][k0 + q8 * 8u]);
#pragma unroll
            for (uint32_t s2 = 0u; s2 < 2u; ++s2) {
                const uint32_t acol = k0 + s2 * 16u + (q8 >> 1) * 8u;
#pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t arow = m * 16u + r8 + (q8 & 1u) * 8u;
                    uint32_t       ak[4];
                    uint32_t       aq[4];
                    qw4gp_ldsm_x4(ak, &sm.kq.khat[arow][acol]);
                    qw4gp_mma_bf16_16816(dk[m], ak, bb[s2 * 2u], bb[s2 * 2u + 1u]);
                    qw4gp_ldsm_x4(aq, &sm.kq.qhat[arow][acol]);
                    qw4gp_mma_bf16_16816(dq[m], aq, bb[s2 * 2u], bb[s2 * 2u + 1u]);
                }
            }
        }
    }
    __syncthreads(); // (2) kq dead -> sv.L / sv.T may overwrite it

    // 4. Causal mask + exp(gamma_i - gamma_j) + beta -> FP32 L (strictly lower) and BF16 Aqk.
    {
        const uint32_t ca  = warp * 8u + tig * 2u;
        const uint32_t cb  = ca + 1u;
        const float    gca = tg_gamma[ca];
        const float    gcb = tg_gamma[cb];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t r   = m * 16u + gid + sub * 8u;
                const float    gr  = tg_gamma[r];
                const float    br  = tg_beta[r];
                float          lva = 0.0f, ava = 0.0f;
                float          lvb = 0.0f, avb = 0.0f;
                if (ca <= r) {
                    const float dec = expf(__fsub_rn(gr, gca));
                    ava             = __fmul_rn(dq[m][sub * 2u + 0u], dec);
                    if (ca < r) {
                        lva = -__fmul_rn(__fmul_rn(dk[m][sub * 2u + 0u], br), dec);
                    }
                }
                if (cb <= r) {
                    const float dec = expf(__fsub_rn(gr, gcb));
                    avb             = __fmul_rn(dq[m][sub * 2u + 1u], dec);
                    if (cb < r) {
                        lvb = -__fmul_rn(__fmul_rn(dk[m][sub * 2u + 1u], br), dec);
                    }
                }
                *reinterpret_cast<float2*>(&sm.sv.L[r][ca])                = make_float2(lva, lvb);
                *reinterpret_cast<uint32_t*>(A16 + r * C + ca)             = qw4gp_f2bf2(ava, avb);
            }
        }
    }
    __syncthreads(); // (3) L complete

    // 5. T = (I - L)^{-1}: thread j < 64 solves column j top-down; T[m][j] (m > j) is only ever produced and consumed by
    //    thread j, so no barrier is needed until the end (fmaf order identical to qw4gp_tri_solve_serial).
    if (tid < C) {
        const uint32_t jc = tid;
        for (uint32_t i = 0u; i < C; ++i) {
            if (jc < i) {
                float nv = sm.sv.L[i][jc];
#pragma unroll 4
                for (uint32_t m = jc + 1u; m < i; ++m) {
                    nv = fmaf(sm.sv.L[i][m], sm.sv.T[m][jc], nv);
                }
                sm.sv.T[i][jc] = nv;
                tg_tb[i][jc]   = qw4gp_f2bf1(nv);
            } else {
                tg_tb[i][jc] = (i == jc) ? uint16_t(0x3F80u) : uint16_t(0u); // BF16 1.0 diagonal, 0 above
            }
        }
    }
    __syncthreads(); // (4) tg_tb complete; sv dead -> uw may overwrite it

    // 6. U = T (beta V), W = T (beta e^gamma khat) over 2 x 64-col slices (warp: 16 rows x 32 cols).
    const uint32_t w_m   = warp >> 1;
    const uint32_t w_n   = (warp & 1u) * 32u;
    const uint32_t k_end = (w_m + 1u) * 16u; // T is lower-triangular
    for (uint32_t d0 = 0u; d0 < QW4_GDN_DK; d0 += 64u) {
        if (d0 != 0u) {
            __syncthreads(); // (6) WAR: previous slice's ldmatrix reads of uw
        }
#pragma unroll
        for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
            const uint32_t e   = tid + p2 * 256u;
            const uint32_t row = e >> 3;
            const uint32_t c8  = (e & 7u) * 8u;
            const uint32_t t   = t0 + row;
            uint4          vb4 = make_uint4(0u, 0u, 0u, 0u);
            uint4          kb4 = make_uint4(0u, 0u, 0u, 0u);
            if (t < p.tokens) {
                const uint16_t* rowp = qkv + uint64_t(t) * p.qkv_stride + d0 + c8;
                float           vf[8];
                float           kf[8];
                if (qkv_aligned16) {
                    qw4_unpack8(*reinterpret_cast<const uint4*>(rowp + vofs), vf);
                    qw4_unpack8(*reinterpret_cast<const uint4*>(rowp + kofs), kf);
                } else if (qkv_aligned8) {
                    qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + vofs), vf);
                    qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + vofs + 4u), vf + 4);
                    qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + kofs), kf);
                    qw4_unpack4(*reinterpret_cast<const uint2*>(rowp + kofs + 4u), kf + 4);
                } else {
#pragma unroll
                    for (uint32_t z = 0u; z < 8u; ++z) {
                        vf[z] = qw4_bf2f(rowp[vofs + z]);
                        kf[z] = qw4_bf2f(rowp[kofs + z]);
                    }
                }
                const float bt = tg_beta[row];
                const float rs = tg_rsk[row];
                const float bg = tg_beg[row];
                float       kb[8];
#pragma unroll
                for (uint32_t z = 0u; z < 8u; ++z) {
                    kb[z] = __fmul_rn(__fmul_rn(kf[z], rs), bg); // khat bitwise == phase 2, then * beta e^gamma
                }
                vb4 = make_uint4(qw4gp_f2bf2(__fmul_rn(vf[0], bt), __fmul_rn(vf[1], bt)),
                                 qw4gp_f2bf2(__fmul_rn(vf[2], bt), __fmul_rn(vf[3], bt)),
                                 qw4gp_f2bf2(__fmul_rn(vf[4], bt), __fmul_rn(vf[5], bt)),
                                 qw4gp_f2bf2(__fmul_rn(vf[6], bt), __fmul_rn(vf[7], bt)));
                kb4 = make_uint4(qw4gp_f2bf2(kb[0], kb[1]), qw4gp_f2bf2(kb[2], kb[3]), qw4gp_f2bf2(kb[4], kb[5]),
                                 qw4gp_f2bf2(kb[6], kb[7]));
            }
            *reinterpret_cast<uint4*>(&sm.uw.vb[row][c8])  = vb4;
            *reinterpret_cast<uint4*>(&sm.uw.kbv[row][c8]) = kb4;
        }
        __syncthreads(); // (5) / (7) uw slice complete

        float u_acc[4][4];
        float w_acc[4][4];
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                u_acc[ns][i] = 0.0f;
                w_acc[ns][i] = 0.0f;
            }
        }
        for (uint32_t k0 = 0u; k0 < k_end; k0 += 16u) {
            uint32_t at[4];
            qw4gp_ldsm_x4(at, &tg_tb[w_m * 16u + r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
            const uint32_t brow = k0 + r8 + (q8 & 1u) * 8u;
            uint32_t       bv[4][2];
            uint32_t       bk[4][2];
#pragma unroll
            for (uint32_t np = 0u; np < 2u; ++np) {
                const uint32_t bcol = w_n + np * 16u + (q8 >> 1) * 8u;
                uint32_t       r4[4];
                qw4gp_ldsm_x4_trans(r4, &sm.uw.vb[brow][bcol]);
                bv[np * 2u][0]      = r4[0];
                bv[np * 2u][1]      = r4[1];
                bv[np * 2u + 1u][0] = r4[2];
                bv[np * 2u + 1u][1] = r4[3];
                qw4gp_ldsm_x4_trans(r4, &sm.uw.kbv[brow][bcol]);
                bk[np * 2u][0]      = r4[0];
                bk[np * 2u][1]      = r4[1];
                bk[np * 2u + 1u][0] = r4[2];
                bk[np * 2u + 1u][1] = r4[3];
            }
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                qw4gp_mma_bf16_16816(u_acc[ns], at, bv[ns][0], bv[ns][1]);
                qw4gp_mma_bf16_16816(w_acc[ns], at, bk[ns][0], bk[ns][1]);
            }
        }

        const uint32_t ra = w_m * 16u + gid;
        const uint32_t rb = ra + 8u;
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col_a = d0 + w_n + ns * 8u + tig * 2u;
            if constexpr (kPackU) {
                uint16_t* U16 = reinterpret_cast<uint16_t*>(U);
                *reinterpret_cast<uint32_t*>(U16 + ra * QW4_GDN_DV + col_a) = qw4gp_f2bf2(u_acc[ns][0], u_acc[ns][1]);
                *reinterpret_cast<uint32_t*>(U16 + rb * QW4_GDN_DV + col_a) = qw4gp_f2bf2(u_acc[ns][2], u_acc[ns][3]);
            } else {
                *reinterpret_cast<float2*>(&U[ra * QW4_GDN_DV + col_a]) = make_float2(u_acc[ns][0], u_acc[ns][1]);
                *reinterpret_cast<float2*>(&U[rb * QW4_GDN_DV + col_a]) = make_float2(u_acc[ns][2], u_acc[ns][3]);
            }
            *reinterpret_cast<uint32_t*>(W16 + ra * QW4_GDN_DK + col_a) = qw4gp_f2bf2(w_acc[ns][0], w_acc[ns][1]);
            *reinterpret_cast<uint32_t*>(W16 + rb * QW4_GDN_DK + col_a) = qw4gp_f2bf2(w_acc[ns][2], w_acc[ns][3]);
        }
    }
}

// Scan tile schedule per chunk (7 x [64][64] BF16 tiles, 8 KiB each, global tile g = 7 ch + i uses ring[g & 1]):
//   i = 0, 1: W[:, 64 i ..]        (V_new = U - W S)
//   i = 2, 3: Q'[:, 64 (i - 2) ..] (O  = Q' S ...)
//   i = 4   : Aqk                  (O += Aqk V_new)
//   i = 5, 6: K'[:, 64 (i - 5) ..] (S <- e^{gamma_63} S + K'^T V_new, rows 64 (i - 5) ..)
__device__ __forceinline__ void qw4gp_v20_issue_tile(uint16_t* dst, const float* work, uint32_t hv, uint32_t j,
                                                     uint32_t ch, uint32_t i, uint32_t tid) {
    const uint16_t* wk16 = reinterpret_cast<const uint16_t*>(work + (uint64_t(ch) * hv + j) * QW4_GDN_WORK_FLOATS);
    const uint16_t* src;
    uint32_t        stride = QW4_GDN_DK;
    if (i < 2u) {
        src = wk16 + 2u * QW4_GDN_WORK_W + i * 64u;
    } else if (i < 4u) {
        src = wk16 + 2u * QW4_GDN_WORK_QHAT + (i - 2u) * 64u;
    } else if (i == 4u) {
        src    = wk16 + 2u * QW4_GDN_WORK_AQK;
        stride = QW4_GDN_CHUNK;
    } else {
        src = wk16 + 2u * QW4_GDN_WORK_KHAT + (i - 5u) * 64u;
    }
#pragma unroll
    for (uint32_t p4 = 0u; p4 < 4u; ++p4) {
        const uint32_t e   = tid + p4 * 128u;
        const uint32_t row = e >> 3;
        const uint32_t ck  = e & 7u;
        qw4gp_cp_async16(dst + qw4gp_swz64(row, ck), src + row * stride + ck * 8u);
    }
}

// One pipeline step: tile g has landed for every thread and every warp finished tile g - 1 (one barrier), then the
// async copy of tile g + 1 (if any) is issued into the buffer tile g - 1 used, overlapping tile g's MMAs.
__device__ __forceinline__ void qw4gp_v20_step(uint16_t (*ring)[QW4_GDN_CHUNK * 64u], const float* work, uint32_t hv,
                                               uint32_t j, bool has_next, uint32_t next_ch, uint32_t next_i,
                                               uint32_t tid) {
    qw4gp_cp_async_wait<0>();
    __syncthreads();
    if (has_next) {
        qw4gp_v20_issue_tile(ring[(next_ch + next_i) & 1u], work, hv, j, next_ch, next_i, tid);
    }
    qw4gp_cp_async_commit();
}

// acc[ns] += A(rows m0 .. m0 + 15 of a swizzled ring tile, k = 0 .. k_end) * B(rows kb .. kb + k_end of a [k][40]
// BF16 SMEM matrix, 32 cols). Same k order as the v0.17 scan GEMMs.
__device__ __forceinline__ void qw4gp_v20_mma_a_tile(float (&acc)[4][4], const uint16_t* tile,
                                                     const uint16_t (*bm)[40u], uint32_t kb, uint32_t k_end,
                                                     uint32_t m0, uint32_t lane) {
    const uint32_t q8   = lane >> 3;
    const uint32_t r8   = lane & 7u;
    const uint32_t arow = m0 + r8 + (q8 & 1u) * 8u;
#pragma unroll 4
    for (uint32_t k0 = 0u; k0 < k_end; k0 += 16u) {
        uint32_t a[4];
        qw4gp_ldsm_x4(a, tile + qw4gp_swz64(arow, (k0 >> 3) + (q8 >> 1)));
        uint32_t       b[4][2];
        const uint32_t brow = kb + k0 + r8 + (q8 & 1u) * 8u;
#pragma unroll
        for (uint32_t np = 0u; np < 2u; ++np) {
            uint32_t r4[4];
            qw4gp_ldsm_x4_trans(r4, &bm[brow][np * 16u + (q8 >> 1) * 8u]);
            b[np * 2u][0]      = r4[0];
            b[np * 2u][1]      = r4[1];
            b[np * 2u + 1u][0] = r4[2];
            b[np * 2u + 1u][1] = r4[3];
        }
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            qw4gp_mma_bf16_16816(acc[ns], a, b[ns][0], b[ns][1]);
        }
    }
}

// acc[ns] += K'^T(rows d = m0 .. m0 + 15 of the [t][d] ring tile, via ldmatrix.trans) * V_new([t][v]), t = 0 .. 63.
__device__ __forceinline__ void qw4gp_v20_mma_kt_tile(float (&acc)[4][4], const uint16_t* tile,
                                                      const uint16_t (*vn)[40u], uint32_t m0, uint32_t lane) {
    const uint32_t q8 = lane >> 3;
    const uint32_t r8 = lane & 7u;
#pragma unroll
    for (uint32_t k0 = 0u; k0 < QW4_GDN_CHUNK; k0 += 16u) {
        uint32_t       a[4];
        const uint32_t trow = k0 + r8 + (q8 >> 1) * 8u;
        qw4gp_ldsm_x4_trans(a, tile + qw4gp_swz64(trow, (m0 >> 3) + (q8 & 1u)));
        uint32_t       b[4][2];
        const uint32_t brow = k0 + r8 + (q8 & 1u) * 8u;
#pragma unroll
        for (uint32_t np = 0u; np < 2u; ++np) {
            uint32_t r4[4];
            qw4gp_ldsm_x4_trans(r4, &vn[brow][np * 16u + (q8 >> 1) * 8u]);
            b[np * 2u][0]      = r4[0];
            b[np * 2u][1]      = r4[1];
            b[np * 2u + 1u][0] = r4[2];
            b[np * 2u + 1u][1] = r4[3];
        }
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            qw4gp_mma_bf16_16816(acc[ns], a, b[ns][0], b[ns][1]);
        }
    }
}

__device__ __forceinline__ void qw4gp_zero44(float (&acc)[4][4]) {
#pragma unroll
    for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            acc[ns][i] = 0.0f;
        }
    }
}

// Scan, grid (4, Hv) x 128 (4 warps). Static SMEM 31,744 B (<= 33 KiB keeps 3 blocks / SM => all 4 x 32 blocks of a
// Qwen4 layer co-resident on 48 SMs, like v0.17's 31,232 B).
//   * FP32 recurrent state S[128][32] lives in REGISTERS in the m16n8 accumulator layout (32 floats / thread): warp w
//     owns rows {h * 64 + 16 w + gid (+ 8)}, cols {8 ns + 2 tig (+ 1)} — exactly the S-update output fragment. A BF16
//     copy tg_sb (the RNE values the v0.17 scan formed per k-step) feeds W S / Q' S through ldmatrix.trans.
//   * cp.async.cg 16 B double-buffered ring of swizzled 64 x 64 BF16 tiles: tile g + 1 (crossing chunk boundaries)
//     streams in while tile g's MMAs run; ONE block barrier per tile (7 per chunk; v0.17: ~16).
//   * U (this slice's 32 cols) is prefetched into registers at chunk start and consumed after W S.
template <bool kPackU>
__launch_bounds__(128, 4)
__global__ void qw4_gdn_chunk_scan_v20(const float* work, const float* state_in, float* state_out, uint16_t* out,
                                       Qw4GdnChunkParams p) {
    static_assert(QW4_GDN_CHUNK == 64u && QW4_GDN_DK == 128u && QW4_GDN_DV == 128u,
                  "qw4_gdn_chunk_scan_v20 assumes C=64, DK=DV=128");

    __shared__ __align__(16) uint16_t tg_ring[2][QW4_GDN_CHUNK * 64u]; // 16,384 B (swizzled BF16 tiles)
    __shared__ __align__(16) uint16_t tg_sb[QW4_GDN_DK][40u];           // 10,240 B (BF16 S [d][v]; 80 B rows)
    __shared__ __align__(16) uint16_t tg_vn[QW4_GDN_CHUNK][40u];        //  5,120 B (BF16 V_new [t][v])

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tig    = lane & 3u;
    const uint32_t j      = blockIdx.y;
    const uint32_t v_base = blockIdx.x * 32u;
    const uint32_t C      = QW4_GDN_CHUNK;
    const uint64_t sbase  = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;
    const uint32_t m0     = warp * 16u;
    const uint32_t ra     = m0 + gid;
    const uint32_t rb     = ra + 8u;

    const bool sin_aligned8  = (reinterpret_cast<uintptr_t>(state_in) & 7u) == 0u;
    const bool sout_aligned8 = (reinterpret_cast<uintptr_t>(state_out) & 7u) == 0u;
    const bool out_aligned4  = (reinterpret_cast<uintptr_t>(out) & 3u) == 0u;

    // Prologue: stream tile 0 while the state loads.
    if (p.n_chunks > 0u) {
        qw4gp_v20_issue_tile(tg_ring[0], work, p.hv, j, 0u, 0u, tid);
    }
    qw4gp_cp_async_commit();

    float s[2][4][4];
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col = v_base + ns * 8u + tig * 2u;
            const float*   pa  = state_in + sbase + uint64_t(h * 64u + ra) * QW4_GDN_DV + col;
            const float*   pb  = pa + 8u * QW4_GDN_DV;
            if (sin_aligned8) {
                const float2 va = *reinterpret_cast<const float2*>(pa);
                const float2 vb = *reinterpret_cast<const float2*>(pb);
                s[h][ns][0]     = va.x;
                s[h][ns][1]     = va.y;
                s[h][ns][2]     = vb.x;
                s[h][ns][3]     = vb.y;
            } else {
                s[h][ns][0] = pa[0];
                s[h][ns][1] = pa[1];
                s[h][ns][2] = pb[0];
                s[h][ns][3] = pb[1];
            }
            *reinterpret_cast<uint32_t*>(&tg_sb[h * 64u + ra][ns * 8u + tig * 2u]) =
                qw4gp_f2bf2(s[h][ns][0], s[h][ns][1]);
            *reinterpret_cast<uint32_t*>(&tg_sb[h * 64u + rb][ns * 8u + tig * 2u]) =
                qw4gp_f2bf2(s[h][ns][2], s[h][ns][3]);
        }
    }

    // v0.20.0 register budget (128 threads, __launch_bounds__(128, 4) => <= 128 regs): only s[32] + acc[16] + MMA
    // fragments live across the tile loop. U is NOT held in registers across the W S MMAs (that cost 8 / 16 live regs
    // and spilled 8 / 48 B): kPackU streams it by cp.async into tg_vn, !kPackU (test-only) loads it at point of use;
    // the chunk's work base pointer and gamma_63 are re-derived where needed.
    float acc[4][4];
    for (uint32_t ch = 0u; ch < p.n_chunks; ++ch) {
        // ---- 1. V_new = U - W S  (tiles 0, 1)
        qw4gp_zero44(acc);
        qw4gp_v20_step(tg_ring, work, p.hv, j, true, ch, 1u, tid);
        if constexpr (kPackU) {
            // BF16 U slice [64][32] -> tg_vn[t][0..31] (free: the barrier just passed retired the previous chunk's
            // V_new reads). Its own group, drained by the wait_group 0 + barrier of the tile-1 step; each thread later
            // reads exactly the 32-bit words it overwrites with V_new, so the in-place reuse is race-free.
            const float*    Uf  = work + (uint64_t(ch) * p.hv + j) * QW4_GDN_WORK_FLOATS + QW4_GDN_WORK_U;
            const uint16_t* U16 = reinterpret_cast<const uint16_t*>(Uf) + v_base;
#pragma unroll
            for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                const uint32_t e   = tid + p2 * 128u;
                const uint32_t row = e >> 2;
                const uint32_t ck  = e & 3u;
                qw4gp_cp_async16(&tg_vn[row][ck * 8u], U16 + row * QW4_GDN_DV + ck * 8u);
            }
            qw4gp_cp_async_commit();
        }
        qw4gp_v20_mma_a_tile(acc, tg_ring[ch & 1u], tg_sb, 0u, 64u, m0, lane);
        qw4gp_v20_step(tg_ring, work, p.hv, j, true, ch, 2u, tid);
        qw4gp_v20_mma_a_tile(acc, tg_ring[(ch + 1u) & 1u], tg_sb, 64u, 64u, m0, lane);
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t ca = ns * 8u + tig * 2u;
            float          uax, uay, ubx, uby;
            if constexpr (kPackU) {
                const uint32_t ua = *reinterpret_cast<const uint32_t*>(&tg_vn[ra][ca]);
                const uint32_t ub = *reinterpret_cast<const uint32_t*>(&tg_vn[rb][ca]);
                uax               = __uint_as_float(ua << 16);
                uay               = __uint_as_float(ua & 0xFFFF0000u);
                ubx               = __uint_as_float(ub << 16);
                uby               = __uint_as_float(ub & 0xFFFF0000u);
            } else {
                const float* Uf =
                    work + (uint64_t(ch) * p.hv + j) * QW4_GDN_WORK_FLOATS + QW4_GDN_WORK_U + v_base + ca;
                const float2 ua = *reinterpret_cast<const float2*>(Uf + ra * QW4_GDN_DV);
                const float2 ub = *reinterpret_cast<const float2*>(Uf + rb * QW4_GDN_DV);
                uax             = ua.x;
                uay             = ua.y;
                ubx             = ub.x;
                uby             = ub.y;
            }
            *reinterpret_cast<uint32_t*>(&tg_vn[ra][ca]) =
                qw4gp_u16p(qw4_f2bf(__fsub_rn(uax, acc[ns][0])), qw4_f2bf(__fsub_rn(uay, acc[ns][1])));
            *reinterpret_cast<uint32_t*>(&tg_vn[rb][ca]) =
                qw4gp_u16p(qw4_f2bf(__fsub_rn(ubx, acc[ns][2])), qw4_f2bf(__fsub_rn(uby, acc[ns][3])));
        }

        // ---- 2. O = Q' S + Aqk V_new  (tiles 2, 3, 4); tg_vn is published by the tile-2..4 barriers.
        qw4gp_zero44(acc);
        qw4gp_v20_step(tg_ring, work, p.hv, j, true, ch, 3u, tid);
        qw4gp_v20_mma_a_tile(acc, tg_ring[ch & 1u], tg_sb, 0u, 64u, m0, lane);
        qw4gp_v20_step(tg_ring, work, p.hv, j, true, ch, 4u, tid);
        qw4gp_v20_mma_a_tile(acc, tg_ring[(ch + 1u) & 1u], tg_sb, 64u, 64u, m0, lane);
        qw4gp_v20_step(tg_ring, work, p.hv, j, true, ch, 5u, tid);
        qw4gp_v20_mma_a_tile(acc, tg_ring[ch & 1u], tg_vn, 0u, (warp + 1u) * 16u, m0, lane); // Aqk lower-triangular
        // gamma_63 load issued here so its latency overlaps the output stores (1 live reg, not one across the chunk).
        const float glast = work[(uint64_t(ch) * p.hv + j) * QW4_GDN_WORK_FLOATS + QW4_GDN_WORK_GAMMA + C - 1u];
        {
            const uint32_t ta = ch * C + ra;
            const uint32_t tb = ch * C + rb;
#pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t ca = ns * 8u + tig * 2u;
                if (ta < p.tokens) {
                    uint16_t*      dst = out + (uint64_t(ta) * p.hv + j) * QW4_GDN_DV + v_base + ca;
                    const uint16_t b0  = qw4_f2bf(acc[ns][0]);
                    const uint16_t b1  = qw4_f2bf(acc[ns][1]);
                    if (out_aligned4) {
                        *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
                    } else {
                        dst[0] = b0;
                        dst[1] = b1;
                    }
                }
                if (tb < p.tokens) {
                    uint16_t*      dst = out + (uint64_t(tb) * p.hv + j) * QW4_GDN_DV + v_base + ca;
                    const uint16_t b0  = qw4_f2bf(acc[ns][2]);
                    const uint16_t b1  = qw4_f2bf(acc[ns][3]);
                    if (out_aligned4) {
                        *reinterpret_cast<uint32_t*>(dst) = uint32_t(b0) | (uint32_t(b1) << 16);
                    } else {
                        dst[0] = b0;
                        dst[1] = b1;
                    }
                }
            }
        }

        // ---- 3. S <- e^{gamma_63} S + K'^T V_new  (tiles 5, 6); tg_sb rows are rewritten for the next chunk (all
        //         reads of tg_sb in this chunk finished before the tile-4 barrier).
        const float sdec = expf(glast);
        qw4gp_zero44(acc);
        qw4gp_v20_step(tg_ring, work, p.hv, j, true, ch, 6u, tid);
        qw4gp_v20_mma_kt_tile(acc, tg_ring[(ch + 1u) & 1u], tg_vn, m0, lane);
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                s[0][ns][i] = __fadd_rn(__fmul_rn(s[0][ns][i], sdec), acc[ns][i]);
            }
            *reinterpret_cast<uint32_t*>(&tg_sb[ra][ns * 8u + tig * 2u]) = qw4gp_f2bf2(s[0][ns][0], s[0][ns][1]);
            *reinterpret_cast<uint32_t*>(&tg_sb[rb][ns * 8u + tig * 2u]) = qw4gp_f2bf2(s[0][ns][2], s[0][ns][3]);
        }
        qw4gp_zero44(acc);
        qw4gp_v20_step(tg_ring, work, p.hv, j, ch + 1u < p.n_chunks, ch + 1u, 0u, tid);
        qw4gp_v20_mma_kt_tile(acc, tg_ring[ch & 1u], tg_vn, m0, lane);
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                s[1][ns][i] = __fadd_rn(__fmul_rn(s[1][ns][i], sdec), acc[ns][i]);
            }
            *reinterpret_cast<uint32_t*>(&tg_sb[64u + ra][ns * 8u + tig * 2u]) =
                qw4gp_f2bf2(s[1][ns][0], s[1][ns][1]);
            *reinterpret_cast<uint32_t*>(&tg_sb[64u + rb][ns * 8u + tig * 2u]) =
                qw4gp_f2bf2(s[1][ns][2], s[1][ns][3]);
        }
    }
    qw4gp_cp_async_wait<0>(); // only empty groups can remain; keep the async-copy state clean at exit

#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
#pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col = v_base + ns * 8u + tig * 2u;
            float*         pa  = state_out + sbase + uint64_t(h * 64u + ra) * QW4_GDN_DV + col;
            float*         pb  = pa + 8u * QW4_GDN_DV;
            if (sout_aligned8) {
                *reinterpret_cast<float2*>(pa) = make_float2(s[h][ns][0], s[h][ns][1]);
                *reinterpret_cast<float2*>(pb) = make_float2(s[h][ns][2], s[h][ns][3]);
            } else {
                pa[0] = s[h][ns][0];
                pa[1] = s[h][ns][1];
                pb[0] = s[h][ns][2];
                pb[1] = s[h][ns][3];
            }
        }
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4::prefill::detail {

// v0.17.0 flags: re-read on every call (tests toggle them live); prep and scan share one `kWa` so layouts agree.
static bool gdn_v17_bf16wa_enabled() noexcept {
    return !env_value_disables(std::getenv("STATOR_NO_V17_GDN_BF16WA"));
}

template <bool kWa>
static Status launch_gdn_bf16_pair(cudaStream_t cs, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                                   const float* g, float* work, const float* state_in, float* state_out,
                                   uint16_t* out) {
    namespace q4 = ::stator::qwen4::detail;
    q4::qw4_gdn_chunk_prep_bf16_tc<kWa><<<dim3(p.n_chunks, p.hv), dim3(256), 0, cs>>>(qkv, beta, g, work, p);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_gdn_chunk_prep_bf16_tc: ") + cudaGetErrorString(e));
    }
    q4::qw4_gdn_chunk_scan_bf16_tc<kWa><<<dim3(4u, p.hv), dim3(128), 0, cs>>>(work, state_in, state_out, out, p);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_gdn_chunk_scan_bf16_tc: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

// v0.20.0 V2 pair (prep and scan share one kPackU so the U slab layout always agrees).
template <bool kPackU>
static Status launch_gdn_v20_pair(cudaStream_t cs, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                                  const float* g, float* work, const float* state_in, float* state_out,
                                  uint16_t* out) {
    namespace q4 = ::stator::qwen4::detail;
    q4::qw4_gdn_chunk_prep_v20<kPackU><<<dim3(p.n_chunks, p.hv), dim3(256), 0, cs>>>(qkv, beta, g, work, p);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_gdn_chunk_prep_v20: ") + cudaGetErrorString(e));
    }
    q4::qw4_gdn_chunk_scan_v20<kPackU><<<dim3(4u, p.hv), dim3(128), 0, cs>>>(work, state_in, state_out, out, p);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_gdn_chunk_scan_v20: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

static bool gdn_v20_work_ok(const float* work) noexcept {
    return (reinterpret_cast<uintptr_t>(work) & 15u) == 0u; // cp.async.cg 16 B + uint2 / uint4 work IO
}

Status launch_gdn_chunk_tc(void* stream, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                           const float* g, float* work, const float* state_in, float* state_out, uint16_t* out) {
    namespace q4    = ::stator::qwen4::detail;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (gdn_bf16_tc_enabled()) {
        if (gdn_prefill_v2_enabled() && gdn_v20_work_ok(work)) { // live STATOR_NO_V20_GDN_PREFILL_V2 rollback
            return launch_gdn_v20_pair<true>(cs, p, qkv, beta, g, work, state_in, state_out, out);
        }
        return gdn_v17_bf16wa_enabled()
                   ? launch_gdn_bf16_pair<true>(cs, p, qkv, beta, g, work, state_in, state_out, out)
                   : launch_gdn_bf16_pair<false>(cs, p, qkv, beta, g, work, state_in, state_out, out);
    }
    q4::qw4_gdn_chunk_prep_tc<<<dim3(p.n_chunks, p.hv), dim3(256), 0, cs>>>(qkv, beta, g, work, p);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_gdn_chunk_prep_tc: ") + cudaGetErrorString(e));
    }
    q4::qw4_gdn_chunk_scan_tc<<<dim3(4u, p.hv), dim3(128), 0, cs>>>(work, state_in, state_out, out, p);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_gdn_chunk_scan_tc: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

Status gdn_v15_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    namespace q4    = ::stator::qwen4::detail;
    uint32_t mx = 0u, n = 0u;
    auto probe = [&](auto* fn, const char* name) -> Status {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        if (lb > mx) mx = lb;
        ++n;
        return Status::Ok();
    };
    Status st = probe(q4::qw4_gdn_chunk_prep_bf16_tc<false>, "prep<0>");
    if (st.ok()) st = probe(q4::qw4_gdn_chunk_prep_bf16_tc<true>, "prep<1>");
    if (st.ok()) st = probe(q4::qw4_gdn_chunk_scan_bf16_tc<false>, "scan<0>");
    if (st.ok()) st = probe(q4::qw4_gdn_chunk_scan_bf16_tc<true>, "scan<1>");
    if (max_local != nullptr) *max_local = mx;
    if (n_kernels != nullptr) *n_kernels = n;
    return st;
}

Status launch_gdn_chunk_v20_for_test(void* stream, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                                     const float* g, float* work, const float* state_in, float* state_out,
                                     uint16_t* out, bool pack_u) {
    if (!gdn_v20_work_ok(work)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_gdn_chunk_v20_for_test: work must be 16-byte aligned");
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    return pack_u ? launch_gdn_v20_pair<true>(cs, p, qkv, beta, g, work, state_in, state_out, out)
                  : launch_gdn_v20_pair<false>(cs, p, qkv, beta, g, work, state_in, state_out, out);
}

Status gdn_v20_attrs_for_test(GdnV20Attrs* out) {
    namespace q4 = ::stator::qwen4::detail;
    GdnV20Attrs a{};
    a.scan_blocks = 0xFFFFFFFFu;
    a.prep_blocks = 0xFFFFFFFFu;
    auto probe    = [&](auto* fn, const char* name, int threads, bool is_scan) -> Status {
        cudaFuncAttributes fa{};
        cudaError_t        e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        }
        int nb = 0;
        e      = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, threads, 0);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(name) + " occupancy: " + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        const uint32_t sb = fa.sharedSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.sharedSizeBytes);
        const uint32_t rg = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
        const uint32_t bl = nb > 0 ? static_cast<uint32_t>(nb) : 0u;
        a.max_local       = lb > a.max_local ? lb : a.max_local;
        a.max_regs        = rg > a.max_regs ? rg : a.max_regs;
        a.max_smem        = sb > a.max_smem ? sb : a.max_smem;
        if (is_scan) {
            a.scan_smem   = sb > a.scan_smem ? sb : a.scan_smem;
            a.scan_blocks = bl < a.scan_blocks ? bl : a.scan_blocks;
        } else {
            a.prep_smem   = sb > a.prep_smem ? sb : a.prep_smem;
            a.prep_blocks = bl < a.prep_blocks ? bl : a.prep_blocks;
        }
        ++a.n_kernels;
        return Status::Ok();
    };
    Status st = probe(q4::qw4_gdn_chunk_prep_v20<true>, "qw4_gdn_chunk_prep_v20<1>", 256, false);
    if (st.ok()) st = probe(q4::qw4_gdn_chunk_prep_v20<false>, "qw4_gdn_chunk_prep_v20<0>", 256, false);
    if (st.ok()) st = probe(q4::qw4_gdn_chunk_scan_v20<true>, "qw4_gdn_chunk_scan_v20<1>", 128, true);
    if (st.ok()) st = probe(q4::qw4_gdn_chunk_scan_v20<false>, "qw4_gdn_chunk_scan_v20<0>", 128, true);
    if (a.scan_blocks == 0xFFFFFFFFu) a.scan_blocks = 0u;
    if (a.prep_blocks == 0xFFFFFFFFu) a.prep_blocks = 0u;
    if (out != nullptr) *out = a;
    return st;
}

} // namespace stator::qwen4::prefill::detail
