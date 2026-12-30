// src/models/nemochonk/kernels/nc_dsa_gdp_prefill.cu — High-throughput sm_121a Tensor Core prefill kernels for
// NemoChonk (`nc_*`). Compiles with `--use_fast_math` per `cmake/CudaBlackwell.cmake` (`*_prefill.cu`).
//
// Kernels (all prefixed `nc_*`, zero tcgen05 / TMEM, strictly unrolled register arrays -> STACK:0 LOCAL:0):
//   1. `nc_dsa_mqa_prefill_mma_kernel<kHq, kFp8>`:
//      1 CTA (128 threads = 4 warps) per query token `t`, covering all `Hq` in {8, 16} heads simultaneously so each
//      paged K/V row is read ONCE per token (8x less KV traffic than kHG=2). Hardware `cvt.rn.f16x2.e4m3x2` FP8
//      dequantization into shared `sKV[32][264]` (reused for K then V, 26 KiB static SMEM -> 3 CTAs/SM),
//      `ldmatrix.m8n8.x4[.trans]` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for both QK^T and PV,
//      and parallel 128-thread online softmax with `ex2.approx.ftz.f32`.
//   2. `nc_gdp_wy_plan_kernel` + `nc_gdp_wy_prep_kernel<kHr>` + `nc_gdp_wy_scan_kernel<kHr>`:
//      Chunkwise WY (`BT = 16` tokens -> `M = 16 * Hr` in {16, 32, 48} micro-steps) Tensor Core prefill for rank-Hr
//      Householder Gated Delta Product.
//      - Stage 0 (`nc_gdp_wy_plan_kernel`): 1-thread on-device chunk planner from `cu_seqlens` (zero host sync).
//      - Stage 1 (`nc_gdp_wy_prep_kernel`): parallel over `(chunk, head)`, TF32 `m16n8k8` for `K@K^T`, `Q@K^T`,
//        `U = T@(beta*V)`, `W = T@(beta*exp(g)*K)` and exact FP32 column-parallel `T = (I + L)^{-1}`.
//      - Stage 2 (`nc_gdp_wy_scan_kernel`): 1 CTA (256 threads = 8 warps) per `(seq, head)`, keeps FP32 `S[64, 128]`
//        in registers (32 floats/thread) with BF16 SMEM shadow `sS[64][136]`, `ldmatrix` + `m16n8k16` BF16 MMA for
//        `U_corr = U - W@S^T`, `O = Q_dec@S^T + A_qk@U_corr`, and `S = exp(g_end)*S + U_corr^T@K_dec`.

#include "nc_dsa_gdp_prefill.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::nemochonk {
namespace {

constexpr uint32_t kFullMask   = 0xFFFFFFFFu;
constexpr uint32_t kMaxGridX   = 0x7FFFFFFFu;
constexpr uint32_t kMaxGridY   = 65535u;
constexpr float    kLog2E      = 1.4426950408889634074f;
constexpr float    kInvSqrtDk  = 0.0883883476483184405f; // 1 / sqrt(128)
constexpr uint32_t kDsaHd      = 256u;
constexpr uint32_t kDsaBk      = 32u;
constexpr uint32_t kGdpDk      = 128u;
constexpr uint32_t kGdpDv      = 64u;

// =====================================================================================================================
// Device primitives (sm_121a warp-level MMA & hardware FP8/BF16/SFU helpers; ZERO tcgen05 / TMEM)
// =====================================================================================================================
__device__ __forceinline__ float nc_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float nc_bf2f(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float nc_bf_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float nc_bf_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint16_t nc_f2bf_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
#endif

__device__ __forceinline__ uint32_t nc_f2bf2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    uint32_t             r;
    std::memcpy(&r, &v, sizeof(r));
    return r;
#else
    return static_cast<uint32_t>(nc_f2bf_rne(a)) | (static_cast<uint32_t>(nc_f2bf_rne(b)) << 16);
#endif
}

__device__ __forceinline__ float nc_ex2_approx(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float nc_sigmoid_f32(float v) {
    return 1.0f / (1.0f + expf(-v));
}

__device__ __forceinline__ float nc_softplus_f32(float v) {
    return (v < 20.0f) ? log1pf(expf(v)) : v;
}

__device__ __forceinline__ float nc_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float nc_e4m3fn_to_f32_sw(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xFu;
    const uint32_t m = v & 7u;
    float          mag;
    if (e == 15u && m == 7u) {
        mag = __uint_as_float(0x7FC00000u);
    } else if (e == 0u) {
        mag = static_cast<float>(m) * 0.001953125f;
    } else {
        mag = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return (s != 0u) ? -mag : mag;
}
#endif

// Hardware E4M3FN x 8 -> scaled BF16 x 8 (sm_89+ / sm_121a).
__device__ __forceinline__ uint4 nc_fp8x8_to_bf16x8(uint2 q2, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t       h01, h23, h45, h67;
    const uint16_t b01 = static_cast<uint16_t>(q2.x & 0xFFFFu);
    const uint16_t b23 = static_cast<uint16_t>(q2.x >> 16);
    const uint16_t b45 = static_cast<uint16_t>(q2.y & 0xFFFFu);
    const uint16_t b67 = static_cast<uint16_t>(q2.y >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(b01));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(b23));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h45) : "h"(b45));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h67) : "h"(b67));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&h45));
    const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&h67));
    return make_uint4(nc_f2bf2(f01.x * scale, f01.y * scale), nc_f2bf2(f23.x * scale, f23.y * scale),
                      nc_f2bf2(f45.x * scale, f45.y * scale), nc_f2bf2(f67.x * scale, f67.y * scale));
#else
    float f[8];
    f[0] = nc_e4m3fn_to_f32_sw(q2.x & 0xFFu) * scale;
    f[1] = nc_e4m3fn_to_f32_sw((q2.x >> 8) & 0xFFu) * scale;
    f[2] = nc_e4m3fn_to_f32_sw((q2.x >> 16) & 0xFFu) * scale;
    f[3] = nc_e4m3fn_to_f32_sw((q2.x >> 24) & 0xFFu) * scale;
    f[4] = nc_e4m3fn_to_f32_sw(q2.y & 0xFFu) * scale;
    f[5] = nc_e4m3fn_to_f32_sw((q2.y >> 8) & 0xFFu) * scale;
    f[6] = nc_e4m3fn_to_f32_sw((q2.y >> 16) & 0xFFu) * scale;
    f[7] = nc_e4m3fn_to_f32_sw((q2.y >> 24) & 0xFFu) * scale;
    return make_uint4(nc_f2bf2(f[0], f[1]), nc_f2bf2(f[2], f[3]), nc_f2bf2(f[4], f[5]), nc_f2bf2(f[6], f[7]));
#endif
}

// Hardware E4M3FN x 4 -> scaled BF16 x 4 (sm_89+ / sm_121a).
__device__ __forceinline__ uint2 nc_fp8x4_to_bf16x4(uint32_t q4, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t       h01, h23;
    const uint16_t b01 = static_cast<uint16_t>(q4 & 0xFFFFu);
    const uint16_t b23 = static_cast<uint16_t>(q4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(b01));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(b23));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    return make_uint2(nc_f2bf2(f01.x * scale, f01.y * scale), nc_f2bf2(f23.x * scale, f23.y * scale));
#else
    const float f0 = nc_e4m3fn_to_f32_sw(q4 & 0xFFu) * scale;
    const float f1 = nc_e4m3fn_to_f32_sw((q4 >> 8) & 0xFFu) * scale;
    const float f2 = nc_e4m3fn_to_f32_sw((q4 >> 16) & 0xFFu) * scale;
    const float f3 = nc_e4m3fn_to_f32_sw((q4 >> 24) & 0xFFu) * scale;
    return make_uint2(nc_f2bf2(f0, f1), nc_f2bf2(f2, f3));
#endif
}

__device__ __forceinline__ uint32_t nc_f2tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void nc_mma_tf32_1688(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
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

__device__ __forceinline__ void nc_mma_bf16_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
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

__device__ __forceinline__ void nc_ldsm_x4(uint32_t (&r)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void nc_ldsm_x2(uint32_t (&r)[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr)
                 : "memory");
#else
    (void)smem_ptr;
    r[0] = r[1] = 0u;
#endif
}

__device__ __forceinline__ void nc_ldsm_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void nc_ldsm_x2_trans(uint32_t (&r)[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr)
                 : "memory");
#else
    (void)smem_ptr;
    r[0] = r[1] = 0u;
#endif
}

// =====================================================================================================================
// 1. DSA MQA Tensor Core Prefill Kernel
//    Grid = (num_tokens), Block = (128) (4 warps, warp wd in 0..3 owns head_dim slice wd*64 .. wd*64+63).
//    Static SMEM = 26,880 B (26.25 KiB -> 3 CTAs / SM on GB10).
// =====================================================================================================================
template <bool kFp8>
__device__ __forceinline__ void nc_dsa_load_kv_tile(uint16_t (&sKV)[kDsaBk][264u], const int64_t (&s_krow)[kDsaBk],
                                                    const void* __restrict__ slab, const float* __restrict__ scale_ptr,
                                                    uint32_t warp, uint32_t lane) {
    // 4 warps, 1 warp per row (32 lanes x 8 elems = full 256-elem row in one coalesced transaction), 8 rows / warp.
#pragma unroll
    for (uint32_t ri = 0u; ri < kDsaBk / 4u; ++ri) {
        const uint32_t row  = ri * 4u + warp;
        const int64_t  krow = s_krow[row];
        uint4          v4;
        if (krow >= 0) {
            const uint64_t kr = static_cast<uint64_t>(krow);
            if constexpr (kFp8) {
                const float sc = __ldg(scale_ptr + kr);
                const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(slab) +
                                                                      kr * kDsaHd + lane * 8u));
                v4             = nc_fp8x8_to_bf16x8(q2, sc);
            } else {
                v4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(slab) + kr * kDsaHd +
                                                          lane * 8u));
            }
        } else {
            v4 = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&sKV[row][lane * 8u]) = v4;
    }
}

template <uint32_t kHq, bool kFp8>
__launch_bounds__(128, 3)
__global__ void nc_dsa_mqa_prefill_mma_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ k_slab, const void* __restrict__ v_slab,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ topk_pos,
    uint16_t* __restrict__ out, uint32_t maxp, uint32_t ptok, uint32_t index_topk, float attn_scale_log2e,
    uint32_t num_pages, uint32_t num_slots, uint32_t out_aligned4) {
    static_assert(kHq == 8u || kHq == 16u, "nc_dsa_mqa_prefill_mma_kernel supports Hq in {8, 16}");

    __shared__ __align__(16) uint16_t sKV[kDsaBk][264u];  // 16,896 B (K then V; 528 B stride, 0 ldmatrix bank conf)
    __shared__ __align__(16) float    sS[4][16u][kDsaBk]; //  8,192 B (per-warp QK^T partial dot products)
    __shared__ __align__(16) uint16_t sP[16u][40u];       //  1,280 B (BF16 softmax weights; 80 B stride, 0 bank conf)
    __shared__ float                  sM[16u];            //     64 B
    __shared__ float                  sL[16u];            //     64 B
    __shared__ float                  sAlpha[16u];        //     64 B
    __shared__ int64_t                s_krow[kDsaBk];     //    256 B
    __shared__ uint32_t               s_vmask;            //      4 B

    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..3 (dim slice wd)
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2; // 0..7
    const uint32_t t    = lane & 3u; // 0..3
    const uint32_t q8   = lane >> 3; // 0..3
    const uint32_t r8   = lane & 7u; // 0..7

    const int32_t ps   = tok_pos[tok];
    const int32_t sl   = tok_slot[tok];
    const bool    live = (ps >= 0) && (sl >= 0) && (static_cast<uint32_t>(sl) < num_slots);
    if (!live) {
        uint16_t* dst = out + uint64_t(tok) * kHq * kDsaHd;
        for (uint32_t i = tid; i < kHq * kDsaHd; i += 128u) {
            dst[i] = 0u;
        }
        return;
    }

    const uint32_t pmax   = static_cast<uint32_t>(ps);
    const uint32_t L      = pmax + 1u;
    const bool     sparse = (topk_pos != nullptr) && (L > index_topk);
    const uint32_t n_item = sparse ? index_topk : L;
    const int32_t* tk     = sparse ? (topk_pos + uint64_t(tok) * index_topk) : nullptr;
    const int32_t* ptr    = page_table + uint64_t(static_cast<uint32_t>(sl)) * maxp;

    // Load Q[kHq, 64] for this warp's dim slice ONCE into 16 uint32 registers.
    const uint64_t  q_tok_base = uint64_t(tok) * kHq * kDsaHd;
    const uint16_t* q_ptr0     = q + q_tok_base + uint64_t(g) * kDsaHd;

    uint32_t q_reg[4][4];
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t db = warp * 64u + kk * 16u;
        q_reg[kk][0]      = __ldg(reinterpret_cast<const uint32_t*>(q_ptr0 + db + 2u * t));
        q_reg[kk][2]      = __ldg(reinterpret_cast<const uint32_t*>(q_ptr0 + db + 8u + 2u * t));
        if constexpr (kHq == 16u) {
            const uint16_t* q_ptr1 = q + q_tok_base + uint64_t(g + 8u) * kDsaHd;
            q_reg[kk][1]           = __ldg(reinterpret_cast<const uint32_t*>(q_ptr1 + db + 2u * t));
            q_reg[kk][3]           = __ldg(reinterpret_cast<const uint32_t*>(q_ptr1 + db + 8u + 2u * t));
        } else {
            q_reg[kk][1] = 0u;
            q_reg[kk][3] = 0u;
        }
    }

    float o_reg[8][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }

    // Initialize online softmax state & unused sP rows (rows 8..15 when kHq == 8).
    if (tid < 16u) {
        sM[tid]     = nc_neg_inf();
        sL[tid]     = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    if constexpr (kHq == 8u) {
        for (uint32_t i = tid; i < 8u * 40u; i += 128u) {
            sP[8u + (i / 40u)][i % 40u] = 0u;
        }
    }
    __syncthreads();

    const float neg_inf = nc_neg_inf();

    for (uint32_t base = 0u; base < n_item; base += kDsaBk) {
        // 1. Resolve physical KV row indices for this 32-key tile in parallel (warp 0).
        if (warp == 0u) {
            int64_t        krow = -1;
            const uint32_t idx  = base + lane;
            if (idx < n_item) {
                uint32_t j  = idx;
                bool     ok = true;
                if (sparse) {
                    const int32_t jj = tk[idx];
                    if (jj < 0 || static_cast<uint32_t>(jj) > pmax) {
                        ok = false;
                    } else {
                        j = static_cast<uint32_t>(jj);
                    }
                }
                if (ok) {
                    const uint32_t lp = j / ptok;
                    if (lp < maxp) {
                        const int32_t pg = ptr[lp];
                        if (pg >= 0 && static_cast<uint32_t>(pg) < num_pages) {
                            krow = static_cast<int64_t>(uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok));
                        }
                    }
                }
            }
            s_krow[lane]      = krow;
            const uint32_t vm = __ballot_sync(kFullMask, krow >= 0);
            if (lane == 0u) s_vmask = vm;
        }
        __syncthreads();

        const uint32_t vmask = s_vmask;
        if (vmask == 0u) {
            __syncthreads();
            continue;
        }

        // 2. Load & dequantize K[32, 256] -> sKV[32][264] (once across all Hq heads).
        nc_dsa_load_kv_tile<kFp8>(sKV, s_krow, k_slab, k_scale, warp, lane);
        __syncthreads();

        // 3. QK^T Tensor Core MMA: warp `warp` computes partial [16, 32] over its 64-dim slice.
        float s_part[4][4];
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            s_part[nt][0] = 0.0f;
            s_part[nt][1] = 0.0f;
            s_part[nt][2] = 0.0f;
            s_part[nt][3] = 0.0f;
        }

#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t db = warp * 64u + kk * 16u;
#pragma unroll
            for (uint32_t np = 0u; np < 2u; ++np) {
                uint32_t b4[4];
                nc_ldsm_x4(b4, &sKV[np * 16u + (q8 >> 1) * 8u + r8][db + (q8 & 1u) * 8u]);
                nc_mma_bf16_16816(s_part[np * 2u], q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3], b4[0],
                                  b4[1]);
                nc_mma_bf16_16816(s_part[np * 2u + 1u], q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3], b4[2],
                                  b4[3]);
            }
        }

#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            sS[warp][g][nt * 8u + 2u * t]      = s_part[nt][0];
            sS[warp][g][nt * 8u + 2u * t + 1u] = s_part[nt][1];
            if constexpr (kHq == 16u) {
                sS[warp][g + 8u][nt * 8u + 2u * t]      = s_part[nt][2];
                sS[warp][g + 8u][nt * 8u + 2u * t + 1u] = s_part[nt][3];
            }
        }
        __syncthreads();

        // 4. Online softmax across all Hq heads (8 lanes / head, 4 keys / lane) + load V into sKV (zero extra sync!).
        {
            const uint32_t h  = warp * 4u + (lane >> 3); // 0..15 (warp-uniform for kHq==8: warps 0..1 active)
            const uint32_t kl = lane & 7u;               // 0..7 (keys kl*4 .. kl*4+3)
            if (h < kHq) {
                const float4 p0 = *reinterpret_cast<const float4*>(&sS[0][h][kl * 4u]);
                const float4 p1 = *reinterpret_cast<const float4*>(&sS[1][h][kl * 4u]);
                const float4 p2 = *reinterpret_cast<const float4*>(&sS[2][h][kl * 4u]);
                const float4 p3 = *reinterpret_cast<const float4*>(&sS[3][h][kl * 4u]);

                float sc[4];
                sc[0] = ((p0.x + p1.x) + (p2.x + p3.x)) * attn_scale_log2e;
                sc[1] = ((p0.y + p1.y) + (p2.y + p3.y)) * attn_scale_log2e;
                sc[2] = ((p0.z + p1.z) + (p2.z + p3.z)) * attn_scale_log2e;
                sc[3] = ((p0.w + p1.w) + (p2.w + p3.w)) * attn_scale_log2e;

                float lmax = neg_inf;
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t k = kl * 4u + i;
                    if (((vmask >> k) & 1u) != 0u) {
                        lmax = fmaxf(lmax, sc[i]);
                    } else {
                        sc[i] = neg_inf;
                    }
                }
                // 8-lane group max reduction (mask 4, 2, 1 stays within each 8-lane head group).
                lmax = fmaxf(lmax, __shfl_xor_sync(kFullMask, lmax, 4));
                lmax = fmaxf(lmax, __shfl_xor_sync(kFullMask, lmax, 2));
                lmax = fmaxf(lmax, __shfl_xor_sync(kFullMask, lmax, 1));

                const float m_old = sM[h];
                float       m_new = m_old;
                float       alpha = 1.0f;
                float       p[4];
                float       l_add = 0.0f;
                if (lmax > neg_inf) {
                    m_new = fmaxf(m_old, lmax);
                    alpha = (m_old == neg_inf) ? 0.0f : nc_ex2_approx(m_old - m_new);
#pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t k = kl * 4u + i;
                        if (((vmask >> k) & 1u) != 0u) {
                            p[i] = nc_ex2_approx(sc[i] - m_new);
                            l_add += p[i];
                        } else {
                            p[i] = 0.0f;
                        }
                    }
                } else {
#pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) p[i] = 0.0f;
                }

                // 8-lane group sum reduction.
                l_add += __shfl_xor_sync(kFullMask, l_add, 4);
                l_add += __shfl_xor_sync(kFullMask, l_add, 2);
                l_add += __shfl_xor_sync(kFullMask, l_add, 1);

                *reinterpret_cast<uint2*>(&sP[h][kl * 4u]) = make_uint2(nc_f2bf2(p[0], p[1]), nc_f2bf2(p[2], p[3]));
                if (kl == 0u) {
                    sM[h]     = m_new;
                    sL[h]     = sL[h] * alpha + l_add;
                    sAlpha[h] = alpha;
                }
            }
        }

        // Load & dequantize V[32, 256] -> sKV[32][264] (sKV K-reads all completed before barrier above).
        nc_dsa_load_kv_tile<kFp8>(sKV, s_krow, v_slab, v_scale, warp, lane);
        __syncthreads();

        // 5. Rescale O + Tensor Core PV: O[16, 64] += P[16, 32] @ V[32, 64].
        const float a0 = sAlpha[g];
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            o_reg[nt][0] *= a0;
            o_reg[nt][1] *= a0;
            if constexpr (kHq == 16u) {
                const float a1 = sAlpha[g + 8u];
                o_reg[nt][2] *= a1;
                o_reg[nt][3] *= a1;
            }
        }

#pragma unroll
        for (uint32_t k0 = 0u; k0 < kDsaBk; k0 += 16u) {
            uint32_t pa[4];
            nc_ldsm_x4(pa, &sP[r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
            const uint32_t vrow = k0 + r8 + (q8 & 1u) * 8u;
#pragma unroll
            for (uint32_t np = 0u; np < 4u; ++np) {
                uint32_t vb[4];
                nc_ldsm_x4_trans(vb, &sKV[vrow][warp * 64u + np * 16u + (q8 >> 1) * 8u]);
                nc_mma_bf16_16816(o_reg[np * 2u], pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
                nc_mma_bf16_16816(o_reg[np * 2u + 1u], pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize & store out[tok, 0..kHq-1, 0..255] BF16.
    const float l0     = sL[g];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    uint16_t*   out0   = out + q_tok_base + uint64_t(g) * kDsaHd;

#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        const uint32_t d0 = warp * 64u + nt * 8u + 2u * t;
        const uint32_t p0 = nc_f2bf2(o_reg[nt][0] * inv_l0, o_reg[nt][1] * inv_l0);
        if (out_aligned4 != 0u) {
            *reinterpret_cast<uint32_t*>(out0 + d0) = p0;
        } else {
            out0[d0]      = static_cast<uint16_t>(p0 & 0xFFFFu);
            out0[d0 + 1u] = static_cast<uint16_t>(p0 >> 16);
        }
        if constexpr (kHq == 16u) {
            const float    l1     = sL[g + 8u];
            const float    inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            uint16_t*      out1   = out + q_tok_base + uint64_t(g + 8u) * kDsaHd;
            const uint32_t p1     = nc_f2bf2(o_reg[nt][2] * inv_l1, o_reg[nt][3] * inv_l1);
            if (out_aligned4 != 0u) {
                *reinterpret_cast<uint32_t*>(out1 + d0) = p1;
            } else {
                out1[d0]      = static_cast<uint16_t>(p1 & 0xFFFFu);
                out1[d0 + 1u] = static_cast<uint16_t>(p1 >> 16);
            }
        }
    }
}

// =====================================================================================================================
// 2. Chunkwise WY Rank-Hr Householder GDP Prefill Kernels (BT = 16, dk = 128, dv = 64, 1 <= Hr <= 3)
// =====================================================================================================================

// Stage 0: On-device ragged chunk planner (zero host sync). Splits each sequence [cu[s], cu[s+1]) into BT=16 chunks,
// optionally splitting at mid-chunk `tok_state_out[t] >= 0` checkpoints while chunk budget allows.
__launch_bounds__(32)
__global__ void nc_gdp_wy_plan_kernel(const int32_t* __restrict__ cu_seqlens,
                                      const int32_t* __restrict__ tok_state_out, uint32_t num_seqs, uint32_t max_chunks,
                                      uint4* __restrict__ chunk_meta, uint32_t* __restrict__ seq_chunk_off,
                                      uint32_t* __restrict__ total_chunks) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;

    uint32_t min_chunks = 0u;
    for (uint32_t sq = 0u; sq < num_seqs; ++sq) {
        const int32_t t0 = cu_seqlens[sq];
        const int32_t t1 = cu_seqlens[sq + 1u];
        if (t1 > t0) {
            const uint32_t slen = static_cast<uint32_t>(t1 - t0);
            min_chunks += (slen + kNcGdpWyChunkTokens - 1u) / kNcGdpWyChunkTokens;
        }
    }
    uint32_t extra_budget = (max_chunks > min_chunks) ? (max_chunks - min_chunks) : 0u;

    uint32_t c_idx = 0u;
    for (uint32_t sq = 0u; sq < num_seqs; ++sq) {
        seq_chunk_off[sq] = c_idx;
        const int32_t t0  = cu_seqlens[sq];
        const int32_t t1  = cu_seqlens[sq + 1u];
        int32_t       pos = t0;
        while (pos < t1 && c_idx < max_chunks) {
            const uint32_t rem = static_cast<uint32_t>(t1 - pos);
            uint32_t       len = (rem < kNcGdpWyChunkTokens) ? rem : kNcGdpWyChunkTokens;
            if (extra_budget > 0u && len > 1u) {
                for (uint32_t k = 0u; k + 1u < len; ++k) {
                    if (tok_state_out[pos + static_cast<int32_t>(k)] >= 0) {
                        len = k + 1u;
                        --extra_budget;
                        break;
                    }
                }
            }
            chunk_meta[c_idx] = make_uint4(static_cast<uint32_t>(pos), len, sq, 0u);
            ++c_idx;
            pos += static_cast<int32_t>(len);
        }
    }
    seq_chunk_off[num_seqs] = c_idx;
    total_chunks[0]         = c_idx;
}

// Stage 1: Chunk WY preparation — Grid = (max_chunks, num_heads), Block = (256) (8 warps).
//   Computes cumulative decay g, L2-normalized K/Q, K_dec, Q_dec, A_qk, exact FP32 T = (I + L)^{-1},
//   U = T @ (beta * V), and W = T @ (beta * exp(g) * K) using TF32 m16n8k8 Tensor Cores.
//   Static SMEM <= 34,624 B (33.8 KiB <= 48 KiB default).
template <uint32_t kHr>
__launch_bounds__(256)
__global__ void nc_gdp_wy_prep_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ decay, const uint16_t* __restrict__ beta, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const uint4* __restrict__ chunk_meta, const uint32_t* __restrict__ total_chunks,
    uint16_t* __restrict__ slab_u16, float* __restrict__ g_end_out, uint32_t nh, float l2_eps, uint32_t v_aligned8) {
    static_assert(kHr >= 1u && kHr <= 3u, "kHr must be in [1, 3]");
    constexpr uint32_t kBT        = kNcGdpWyChunkTokens; // 16
    constexpr uint32_t kM         = kBT * kHr;           // 16, 32, or 48
    constexpr uint32_t kNt        = kHr * 2u;            // 2, 4, or 6 N-tiles of 8 cols
    constexpr uint64_t kChunkU16  = nc_gdp_wy_chunk_u16_elems(kHr);
    constexpr uint64_t kOffW      = 0u;
    constexpr uint64_t kOffU      = kOffW + uint64_t(kM) * kGdpDk;
    constexpr uint64_t kOffKdec   = kOffU + uint64_t(kM) * kGdpDv;
    constexpr uint64_t kOffQdec   = kOffKdec + uint64_t(kM) * kGdpDk;
    constexpr uint64_t kOffAqk    = kOffQdec + uint64_t(kBT) * kGdpDk;

    const uint32_t ch = blockIdx.x;
    if (ch >= total_chunks[0]) return; // block-uniform early exit

    __shared__ __align__(16) union {
        struct {
            float k[kM][132u];  // max 48 * 132 * 4 = 25,344 B
            float q[kBT][132u]; // 16 * 132 * 4     =  8,448 B  (sum 33,792 B)
        } kq;
        struct {
            float T[kM][52u];   // max 48 * 52 * 4  =  9,984 B
            union {
                float L[kM][52u];   // max 48 * 52 * 4  =  9,984 B
                float rhs[kM][68u]; // max 48 * 68 * 4  = 13,056 B
            } sub;
        } sv;
    } sm;
    __shared__ float s_gtok[kBT];
    __shared__ float s_g[kM];
    __shared__ float s_beta[kM];
    __shared__ float s_beg[kM];
    __shared__ float s_rsk[kM];

    const uint32_t h       = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tig     = lane & 3u;
    const uint4    meta    = chunk_meta[ch];
    const uint32_t t_start = meta.x;
    const uint32_t len     = meta.y;

    uint16_t* wk      = slab_u16 + (uint64_t(ch) * nh + h) * kChunkU16;
    uint16_t* W_ws    = wk + kOffW;
    uint16_t* U_ws    = wk + kOffU;
    uint16_t* Kdec_ws = wk + kOffKdec;
    uint16_t* Qdec_ws = wk + kOffQdec;
    uint16_t* Aqk_ws  = wk + kOffAqk;

    // 1. Per-token decay, cumulative g, beta, and beta * exp(g).
    if (warp == 0u) {
        const float neg_a = -expf(a_log[h]);
        const float dtb   = dt_bias[h];
        float       d     = 0.0f;
        if (lane < len) {
            d = neg_a * nc_softplus_f32(nc_bf2f(decay[uint64_t(t_start + lane) * nh + h]) + dtb);
        }
#pragma unroll
        for (uint32_t off = 1u; off < kBT; off <<= 1u) {
            const float up = __shfl_up_sync(kFullMask, d, off);
            if (lane >= off && lane < kBT) d += up;
        }
        if (lane < kBT) s_gtok[lane] = d;
    }
    __syncthreads();

    const float g_end = s_gtok[kBT - 1u];
    if (tid == 0u) {
        g_end_out[uint64_t(ch) * nh + h] = g_end;
    }
    if (tid < kM) {
        const uint32_t i  = tid / kHr;
        const uint32_t r  = tid - i * kHr;
        const float    bt = (i < len) ? nc_sigmoid_f32(nc_bf2f(beta[(uint64_t(t_start + i) * nh + h) * kHr + r])) : 0.0f;
        const float    gu = s_gtok[i];
        s_beta[tid]       = bt;
        s_g[tid]          = gu;
        s_beg[tid]        = bt * expf(gu);
    }
    __syncthreads();

    // 2. L2-normalize K[kM, 128] and Q[16, 128]; stage FP32 in SMEM and write BF16 K_dec / Q_dec to workspace.
    for (uint32_t u = warp; u < kM; u += 8u) {
        const uint32_t i   = u / kHr;
        const uint32_t r   = u - i * kHr;
        float          k0  = 0.0f;
        float          k1  = 0.0f;
        float          k2  = 0.0f;
        float          k3  = 0.0f;
        float          rsk = 0.0f;
        if (i < len) {
            const uint64_t thr = (uint64_t(t_start + i) * nh + h) * kHr + r;
            const uint2    raw = *reinterpret_cast<const uint2*>(k + thr * kGdpDk + lane * 4u);
            const float    f0  = nc_bf_lo(raw.x);
            const float    f1  = nc_bf_hi(raw.x);
            const float    f2  = nc_bf_lo(raw.y);
            const float    f3  = nc_bf_hi(raw.y);
            const float    ss  = nc_warp_sum_f32(fmaf(f3, f3, fmaf(f2, f2, fmaf(f1, f1, f0 * f0))));
            rsk                = rsqrtf(ss + l2_eps);
            k0                 = f0 * rsk;
            k1                 = f1 * rsk;
            k2                 = f2 * rsk;
            k3                 = f3 * rsk;
        }
        if (lane == 0u) s_rsk[u] = rsk;
        *reinterpret_cast<float4*>(&sm.kq.k[u][lane * 4u]) = make_float4(k0, k1, k2, k3);
        const float gu   = s_g[u];
        const float kdec = expf((g_end == gu) ? 0.0f : (g_end - gu));
        *reinterpret_cast<uint2*>(Kdec_ws + u * kGdpDk + lane * 4u) =
            make_uint2(nc_f2bf2(k0 * kdec, k1 * kdec), nc_f2bf2(k2 * kdec, k3 * kdec));
    }

    for (uint32_t i = warp; i < kBT; i += 8u) {
        float q0 = 0.0f;
        float q1 = 0.0f;
        float q2 = 0.0f;
        float q3 = 0.0f;
        if (i < len) {
            const uint64_t th  = uint64_t(t_start + i) * nh + h;
            const uint2    raw = *reinterpret_cast<const uint2*>(q + th * kGdpDk + lane * 4u);
            const float    f0  = nc_bf_lo(raw.x);
            const float    f1  = nc_bf_hi(raw.x);
            const float    f2  = nc_bf_lo(raw.y);
            const float    f3  = nc_bf_hi(raw.y);
            const float    ss  = nc_warp_sum_f32(fmaf(f3, f3, fmaf(f2, f2, fmaf(f1, f1, f0 * f0))));
            const float    rsq = rsqrtf(ss + l2_eps) * kInvSqrtDk;
            q0                 = f0 * rsq;
            q1                 = f1 * rsq;
            q2                 = f2 * rsq;
            q3                 = f3 * rsq;
        }
        *reinterpret_cast<float4*>(&sm.kq.q[i][lane * 4u]) = make_float4(q0, q1, q2, q3);
        const float qdec = expf(s_gtok[i]);
        *reinterpret_cast<uint2*>(Qdec_ws + i * kGdpDk + lane * 4u) =
            make_uint2(nc_f2bf2(q0 * qdec, q1 * qdec), nc_f2bf2(q2 * qdec, q3 * qdec));
    }
    __syncthreads();

    // 3. TF32 Tensor Core GEMMs: K @ K^T [kM, kM] and Q @ K^T [16, kM] (active warps 0..kNt-1).
    float dk_acc[kHr][4];
    float dq_acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < kHr; ++m) {
#pragma unroll
        for (uint32_t z = 0u; z < 4u; ++z) dk_acc[m][z] = 0.0f;
    }
#pragma unroll
    for (uint32_t z = 0u; z < 4u; ++z) dq_acc[z] = 0.0f;

    if (warp < kNt) {
        const uint32_t n_row = warp * 8u + gid;
        for (uint32_t k0 = 0u; k0 < kGdpDk; k0 += 8u) {
            const uint32_t b0 = nc_f2tf32(sm.kq.k[n_row][k0 + tig]);
            const uint32_t b1 = nc_f2tf32(sm.kq.k[n_row][k0 + tig + 4u]);
#pragma unroll
            for (uint32_t m = 0u; m < kHr; ++m) {
                const uint32_t r0 = m * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       ak[4];
                ak[0] = nc_f2tf32(sm.kq.k[r0][k0 + tig]);
                ak[1] = nc_f2tf32(sm.kq.k[r1][k0 + tig]);
                ak[2] = nc_f2tf32(sm.kq.k[r0][k0 + tig + 4u]);
                ak[3] = nc_f2tf32(sm.kq.k[r1][k0 + tig + 4u]);
                nc_mma_tf32_1688(dk_acc[m], ak, b0, b1);
            }
            {
                const uint32_t r0 = gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t       aq[4];
                aq[0] = nc_f2tf32(sm.kq.q[r0][k0 + tig]);
                aq[1] = nc_f2tf32(sm.kq.q[r1][k0 + tig]);
                aq[2] = nc_f2tf32(sm.kq.q[r0][k0 + tig + 4u]);
                aq[3] = nc_f2tf32(sm.kq.q[r1][k0 + tig + 4u]);
                nc_mma_tf32_1688(dq_acc, aq, b0, b1);
            }
        }
    }
    __syncthreads(); // sm.kq dead -> sm.sv may overwrite it

    // 4. Write strictly lower NegL = -L to sm.sv.sub.L and causal BF16 A_qk to workspace.
    if (warp < kNt) {
        const uint32_t ca  = warp * 8u + tig * 2u;
        const uint32_t cb  = ca + 1u;
        const float    gca = s_g[ca];
        const float    gcb = s_g[cb];

#pragma unroll
        for (uint32_t m = 0u; m < kHr; ++m) {
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t r   = m * 16u + gid + sub * 8u;
                const float    gr  = s_g[r];
                const float    br  = s_beta[r];
                float          lva = 0.0f;
                float          lvb = 0.0f;
                if (ca < r) {
                    const float dec = expf((gr == gca) ? 0.0f : (gr - gca));
                    lva             = -(dk_acc[m][sub * 2u + 0u] * br * dec);
                }
                if (cb < r) {
                    const float dec = expf((gr == gcb) ? 0.0f : (gr - gcb));
                    lvb             = -(dk_acc[m][sub * 2u + 1u] * br * dec);
                }
                sm.sv.sub.L[r][ca] = lva;
                sm.sv.sub.L[r][cb] = lvb;
            }
        }

#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t i     = gid + sub * 8u;
            const uint32_t u_max = i * kHr + (kHr - 1u);
            const float    gi    = s_gtok[i];
            float          ava   = 0.0f;
            float          avb   = 0.0f;
            if (ca <= u_max) {
                ava = dq_acc[sub * 2u + 0u] * expf((gi == gca) ? 0.0f : (gi - gca));
            }
            if (cb <= u_max) {
                avb = dq_acc[sub * 2u + 1u] * expf((gi == gcb) ? 0.0f : (gi - gcb));
            }
            *reinterpret_cast<uint32_t*>(Aqk_ws + i * kM + ca) = nc_f2bf2(ava, avb);
        }
    }
    __syncthreads();

    // 5. Exact FP32 column-parallel forward substitution: T = (I + L)^{-1} = (I - NegL)^{-1}.
    //    Thread jc solves column jc top-down with zero inner barriers.
    if (tid < kM) {
        const uint32_t jc = tid;
        for (uint32_t i = 0u; i < kM; ++i) {
            if (jc < i) {
                float nv = sm.sv.sub.L[i][jc];
#pragma unroll 4
                for (uint32_t m = jc + 1u; m < i; ++m) {
                    nv = fmaf(sm.sv.sub.L[i][m], sm.sv.T[m][jc], nv);
                }
                sm.sv.T[i][jc] = nv;
            } else {
                sm.sv.T[i][jc] = (i == jc) ? 1.0f : 0.0f;
            }
        }
    }
    __syncthreads(); // sm.sv.T ready; sm.sv.sub.L dead -> reuse sm.sv.sub.rhs

    // 6a. U = T @ (beta * V)  ([kM, kM] x [kM, 64] -> BF16 U_ws[kM, 64]).
    for (uint32_t e = tid; e < kM * 16u; e += 256u) {
        const uint32_t u   = e >> 4;
        const uint32_t c4  = (e & 15u) * 4u;
        const uint32_t i   = u / kHr;
        const uint32_t r   = u - i * kHr;
        float4         vb4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < len) {
            const float     bt = s_beta[u];
            const uint64_t  tv = (uint64_t(t_start + i) * nh + h) * kHr + r;
            const uint16_t* vp = v + tv * kGdpDv + c4;
            if (v_aligned8 != 0u) {
                const uint2 raw = *reinterpret_cast<const uint2*>(vp);
                vb4             = make_float4(nc_bf_lo(raw.x) * bt, nc_bf_hi(raw.x) * bt, nc_bf_lo(raw.y) * bt,
                                              nc_bf_hi(raw.y) * bt);
            } else {
                vb4 = make_float4(nc_bf2f(vp[0]) * bt, nc_bf2f(vp[1]) * bt, nc_bf2f(vp[2]) * bt, nc_bf2f(vp[3]) * bt);
            }
        }
        *reinterpret_cast<float4*>(&sm.sv.sub.rhs[u][c4]) = vb4;
    }
    __syncthreads();

    {
        const uint32_t ncol_base = warp * 8u;
        const uint32_t col_a     = ncol_base + tig * 2u;
#pragma unroll
        for (uint32_t m = 0u; m < kHr; ++m) {
            const uint32_t k_end  = (m + 1u) * 16u; // T is lower-triangular
            const uint32_t r0     = m * 16u + gid;
            const uint32_t r1     = r0 + 8u;
            float          acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t k0 = 0u; k0 < k_end; k0 += 8u) {
                uint32_t at[4];
                at[0]             = nc_f2tf32(sm.sv.T[r0][k0 + tig]);
                at[1]             = nc_f2tf32(sm.sv.T[r1][k0 + tig]);
                at[2]             = nc_f2tf32(sm.sv.T[r0][k0 + tig + 4u]);
                at[3]             = nc_f2tf32(sm.sv.T[r1][k0 + tig + 4u]);
                const uint32_t b0 = nc_f2tf32(sm.sv.sub.rhs[k0 + tig][ncol_base + gid]);
                const uint32_t b1 = nc_f2tf32(sm.sv.sub.rhs[k0 + tig + 4u][ncol_base + gid]);
                nc_mma_tf32_1688(acc, at, b0, b1);
            }
            *reinterpret_cast<uint32_t*>(U_ws + r0 * kGdpDv + col_a) = nc_f2bf2(acc[0], acc[1]);
            *reinterpret_cast<uint32_t*>(U_ws + r1 * kGdpDv + col_a) = nc_f2bf2(acc[2], acc[3]);
        }
    }
    __syncthreads();

    // 6b. W = T @ (beta * exp(g) * K)  ([kM, kM] x [kM, 128] -> BF16 W_ws[kM, 128]) in 2 x 64-col slices.
    for (uint32_t d0 = 0u; d0 < kGdpDk; d0 += 64u) {
        if (d0 != 0u) __syncthreads();
        for (uint32_t e = tid; e < kM * 16u; e += 256u) {
            const uint32_t u   = e >> 4;
            const uint32_t c4  = (e & 15u) * 4u;
            const uint32_t i   = u / kHr;
            const uint32_t r   = u - i * kHr;
            float4         kb4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < len) {
                const float    scale = s_rsk[u] * s_beg[u];
                const uint64_t tk    = (uint64_t(t_start + i) * nh + h) * kHr + r;
                const uint2    raw   = *reinterpret_cast<const uint2*>(k + tk * kGdpDk + d0 + c4);
                kb4 = make_float4(nc_bf_lo(raw.x) * scale, nc_bf_hi(raw.x) * scale, nc_bf_lo(raw.y) * scale,
                                  nc_bf_hi(raw.y) * scale);
            }
            *reinterpret_cast<float4*>(&sm.sv.sub.rhs[u][c4]) = kb4;
        }
        __syncthreads();

        const uint32_t ncol_base = warp * 8u;
        const uint32_t col_a     = d0 + ncol_base + tig * 2u;
#pragma unroll
        for (uint32_t m = 0u; m < kHr; ++m) {
            const uint32_t k_end  = (m + 1u) * 16u;
            const uint32_t r0     = m * 16u + gid;
            const uint32_t r1     = r0 + 8u;
            float          acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t k0 = 0u; k0 < k_end; k0 += 8u) {
                uint32_t at[4];
                at[0]             = nc_f2tf32(sm.sv.T[r0][k0 + tig]);
                at[1]             = nc_f2tf32(sm.sv.T[r1][k0 + tig]);
                at[2]             = nc_f2tf32(sm.sv.T[r0][k0 + tig + 4u]);
                at[3]             = nc_f2tf32(sm.sv.T[r1][k0 + tig + 4u]);
                const uint32_t b0 = nc_f2tf32(sm.sv.sub.rhs[k0 + tig][ncol_base + gid]);
                const uint32_t b1 = nc_f2tf32(sm.sv.sub.rhs[k0 + tig + 4u][ncol_base + gid]);
                nc_mma_tf32_1688(acc, at, b0, b1);
            }
            *reinterpret_cast<uint32_t*>(W_ws + r0 * kGdpDk + col_a) = nc_f2bf2(acc[0], acc[1]);
            *reinterpret_cast<uint32_t*>(W_ws + r1 * kGdpDk + col_a) = nc_f2bf2(acc[2], acc[3]);
        }
    }
}

// Wave 10 Stage 1: BF16 m16n8k16 Tensor Core WY preparation (replaces TF32 m16n8k8 + scalar cvt.rna.tf32 + second
// global read of `k`, while keeping `T = (I + L)^{-1}` solve in exact FP32). Static SMEM <= 38.4 KiB -> 2 CTAs/SM.
template <uint32_t kHr>
__launch_bounds__(256, 2)
__global__ void nc_gdp_wy_prep_bf16_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ decay, const uint16_t* __restrict__ beta, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const uint4* __restrict__ chunk_meta, const uint32_t* __restrict__ total_chunks,
    uint16_t* __restrict__ slab_u16, float* __restrict__ g_end_out, uint32_t nh, float l2_eps, uint32_t v_aligned8) {
    static_assert(kHr >= 1u && kHr <= 3u, "kHr must be in [1, 3]");
    constexpr uint32_t kBT       = kNcGdpWyChunkTokens; // 16
    constexpr uint32_t kM        = kBT * kHr;           // 16, 32, or 48
    constexpr uint32_t kNt       = kHr * 2u;            // 2, 4, or 6 N-tiles of 8 cols
    constexpr uint64_t kChunkU16 = nc_gdp_wy_chunk_u16_elems(kHr);
    constexpr uint64_t kOffW     = 0u;
    constexpr uint64_t kOffU     = kOffW + uint64_t(kM) * kGdpDk;
    constexpr uint64_t kOffKdec  = kOffU + uint64_t(kM) * kGdpDv;
    constexpr uint64_t kOffQdec  = kOffKdec + uint64_t(kM) * kGdpDk;
    constexpr uint64_t kOffAqk   = kOffQdec + uint64_t(kBT) * kGdpDk;

    const uint32_t ch = blockIdx.x;
    if (ch >= total_chunks[0]) return;

    __shared__ __align__(16) uint16_t sK[kM][136u];    // <= 13,056 B (resident across entire kernel -> 0 k re-read!)
    __shared__ __align__(16) uint16_t sTbf[kM][56u];   // <=  5,376 B (BF16 shadow of T for Steps 6a/6b)
    __shared__ __align__(16) union {
        uint16_t sQ[kBT][136u];                        //  4,352 B (live Steps 2-3)
        struct {
            float T[kM][52u];                          //  9,984 B (live Steps 5-5b)
            float L[kM][52u];                          //  9,984 B (live Steps 4-5)
        } sv;                                          // 19,968 B
        uint16_t rhs[kM][136u];                        // 13,056 B (live Steps 6a-6b, full 128 cols in 1 pass!)
    } sm;
    __shared__ float s_gtok[kBT];
    __shared__ float s_g[kM];
    __shared__ float s_beta[kM];
    __shared__ float s_beg[kM];

    const uint32_t h       = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tig     = lane & 3u;
    const uint32_t q8      = lane >> 3;
    const uint32_t r8      = lane & 7u;
    const uint4    meta    = chunk_meta[ch];
    const uint32_t t_start = meta.x;
    const uint32_t len     = meta.y;

    uint16_t* wk      = slab_u16 + (uint64_t(ch) * nh + h) * kChunkU16;
    uint16_t* W_ws    = wk + kOffW;
    uint16_t* U_ws    = wk + kOffU;
    uint16_t* Kdec_ws = wk + kOffKdec;
    uint16_t* Qdec_ws = wk + kOffQdec;
    uint16_t* Aqk_ws  = wk + kOffAqk;

    // 1. Per-token decay, cumulative g, beta, and beta * exp(g).
    if (warp == 0u) {
        const float neg_a = -expf(a_log[h]);
        const float dtb   = dt_bias[h];
        float       d     = 0.0f;
        if (lane < len) {
            d = neg_a * nc_softplus_f32(nc_bf2f(decay[uint64_t(t_start + lane) * nh + h]) + dtb);
        }
#pragma unroll
        for (uint32_t off = 1u; off < kBT; off <<= 1u) {
            const float up = __shfl_up_sync(kFullMask, d, off);
            if (lane >= off && lane < kBT) d += up;
        }
        if (lane < kBT) s_gtok[lane] = d;
    }
    __syncthreads();

    const float g_end = s_gtok[kBT - 1u];
    if (tid == 0u) {
        g_end_out[uint64_t(ch) * nh + h] = g_end;
    }
    if (tid < kM) {
        const uint32_t i  = tid / kHr;
        const uint32_t r  = tid - i * kHr;
        const float    bt = (i < len) ? nc_sigmoid_f32(nc_bf2f(beta[(uint64_t(t_start + i) * nh + h) * kHr + r])) : 0.0f;
        const float    gu = s_gtok[i];
        s_beta[tid]       = bt;
        s_g[tid]          = gu;
        s_beg[tid]        = bt * expf(gu);
    }
    __syncthreads();

    // 2. L2-normalize K[kM, 128] and Q[16, 128]; stage BF16 in sK / sm.sQ and write BF16 K_dec / Q_dec to workspace.
    for (uint32_t u = warp; u < kM; u += 8u) {
        const uint32_t i  = u / kHr;
        const uint32_t r  = u - i * kHr;
        float          k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (i < len) {
            const uint64_t thr = (uint64_t(t_start + i) * nh + h) * kHr + r;
            const uint2    raw = *reinterpret_cast<const uint2*>(k + thr * kGdpDk + lane * 4u);
            const float    f0  = nc_bf_lo(raw.x);
            const float    f1  = nc_bf_hi(raw.x);
            const float    f2  = nc_bf_lo(raw.y);
            const float    f3  = nc_bf_hi(raw.y);
            const float    ss  = nc_warp_sum_f32(fmaf(f3, f3, fmaf(f2, f2, fmaf(f1, f1, f0 * f0))));
            const float    rsk = rsqrtf(ss + l2_eps);
            k0                 = f0 * rsk;
            k1                 = f1 * rsk;
            k2                 = f2 * rsk;
            k3                 = f3 * rsk;
        }
        *reinterpret_cast<uint2*>(&sK[u][lane * 4u]) = make_uint2(nc_f2bf2(k0, k1), nc_f2bf2(k2, k3));
        const float gu                               = s_g[u];
        const float kdec                             = expf((g_end == gu) ? 0.0f : (g_end - gu));
        *reinterpret_cast<uint2*>(Kdec_ws + u * kGdpDk + lane * 4u) =
            make_uint2(nc_f2bf2(k0 * kdec, k1 * kdec), nc_f2bf2(k2 * kdec, k3 * kdec));
    }

    for (uint32_t i = warp; i < kBT; i += 8u) {
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (i < len) {
            const uint64_t th  = uint64_t(t_start + i) * nh + h;
            const uint2    raw = *reinterpret_cast<const uint2*>(q + th * kGdpDk + lane * 4u);
            const float    f0  = nc_bf_lo(raw.x);
            const float    f1  = nc_bf_hi(raw.x);
            const float    f2  = nc_bf_lo(raw.y);
            const float    f3  = nc_bf_hi(raw.y);
            const float    ss  = nc_warp_sum_f32(fmaf(f3, f3, fmaf(f2, f2, fmaf(f1, f1, f0 * f0))));
            const float    rsq = rsqrtf(ss + l2_eps) * kInvSqrtDk;
            q0                 = f0 * rsq;
            q1                 = f1 * rsq;
            q2                 = f2 * rsq;
            q3                 = f3 * rsq;
        }
        *reinterpret_cast<uint2*>(&sm.sQ[i][lane * 4u]) = make_uint2(nc_f2bf2(q0, q1), nc_f2bf2(q2, q3));
        const float qdec                                = expf(s_gtok[i]);
        *reinterpret_cast<uint2*>(Qdec_ws + i * kGdpDk + lane * 4u) =
            make_uint2(nc_f2bf2(q0 * qdec, q1 * qdec), nc_f2bf2(q2 * qdec, q3 * qdec));
    }
    __syncthreads();

    // 3. BF16 m16n8k16 Tensor Core GEMMs: K @ K^T [kM, kM] and Q @ K^T [16, kM] (active warps 0..kNt-1).
    float dk_acc[kHr][4];
    float dq_acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < kHr; ++m) {
#pragma unroll
        for (uint32_t z = 0u; z < 4u; ++z) dk_acc[m][z] = 0.0f;
    }
#pragma unroll
    for (uint32_t z = 0u; z < 4u; ++z) dq_acc[z] = 0.0f;

    if (warp < kNt) {
        const uint32_t n0 = warp * 8u;
#pragma unroll
        for (uint32_t k0 = 0u; k0 < kGdpDk; k0 += 16u) {
            uint32_t b2[2];
            nc_ldsm_x2(b2, &sK[n0 + r8][k0 + (q8 & 1u) * 8u]);
#pragma unroll
            for (uint32_t m = 0u; m < kHr; ++m) {
                uint32_t ak[4];
                nc_ldsm_x4(ak, &sK[m * 16u + r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
                nc_mma_bf16_16816(dk_acc[m], ak[0], ak[1], ak[2], ak[3], b2[0], b2[1]);
            }
            {
                uint32_t aq[4];
                nc_ldsm_x4(aq, &sm.sQ[r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
                nc_mma_bf16_16816(dq_acc, aq[0], aq[1], aq[2], aq[3], b2[0], b2[1]);
            }
        }
    }
    __syncthreads(); // sm.sQ dead -> sm.sv may overwrite it

    // 4. Write strictly lower NegL = -L to sm.sv.L and causal BF16 A_qk to workspace.
    if (warp < kNt) {
        const uint32_t ca  = warp * 8u + tig * 2u;
        const uint32_t cb  = ca + 1u;
        const float    gca = s_g[ca];
        const float    gcb = s_g[cb];

#pragma unroll
        for (uint32_t m = 0u; m < kHr; ++m) {
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t r   = m * 16u + gid + sub * 8u;
                const float    gr  = s_g[r];
                const float    br  = s_beta[r];
                float          lva = 0.0f;
                float          lvb = 0.0f;
                if (ca < r) {
                    const float dec = expf((gr == gca) ? 0.0f : (gr - gca));
                    lva             = -(dk_acc[m][sub * 2u + 0u] * br * dec);
                }
                if (cb < r) {
                    const float dec = expf((gr == gcb) ? 0.0f : (gr - gcb));
                    lvb             = -(dk_acc[m][sub * 2u + 1u] * br * dec);
                }
                sm.sv.L[r][ca] = lva;
                sm.sv.L[r][cb] = lvb;
            }
        }

#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t i     = gid + sub * 8u;
            const uint32_t u_max = i * kHr + (kHr - 1u);
            const float    gi    = s_gtok[i];
            float          ava   = 0.0f;
            float          avb   = 0.0f;
            if (ca <= u_max) {
                ava = dq_acc[sub * 2u + 0u] * expf((gi == gca) ? 0.0f : (gi - gca));
            }
            if (cb <= u_max) {
                avb = dq_acc[sub * 2u + 1u] * expf((gi == gcb) ? 0.0f : (gi - gcb));
            }
            *reinterpret_cast<uint32_t*>(Aqk_ws + i * kM + ca) = nc_f2bf2(ava, avb);
        }
    }
    __syncthreads();

    // 5. Exact FP32 column-parallel forward substitution: T = (I + L)^{-1} = (I - NegL)^{-1}.
    if (tid < kM) {
        const uint32_t jc = tid;
        for (uint32_t i = 0u; i < kM; ++i) {
            if (jc < i) {
                float nv = sm.sv.L[i][jc];
#pragma unroll 4
                for (uint32_t m = jc + 1u; m < i; ++m) {
                    nv = fmaf(sm.sv.L[i][m], sm.sv.T[m][jc], nv);
                }
                sm.sv.T[i][jc] = nv;
            } else {
                sm.sv.T[i][jc] = (i == jc) ? 1.0f : 0.0f;
            }
        }
    }
    __syncthreads();

    // 5b. Cast T -> BF16 in sTbf[kM][56] (disjoint from sm.sv), then sm.rhs may reuse sm.
    for (uint32_t e = tid; e < kM * (kM / 2u); e += 256u) {
        const uint32_t r  = e / (kM / 2u);
        const uint32_t c2 = (e % (kM / 2u)) * 2u;
        *reinterpret_cast<uint32_t*>(&sTbf[r][c2]) = nc_f2bf2(sm.sv.T[r][c2], sm.sv.T[r][c2 + 1u]);
    }
    __syncthreads();

    // 6a. U = T @ (beta * V)  ([kM, kM] x [kM, 64] -> BF16 U_ws[kM, 64]) via BF16 m16n8k16.
    for (uint32_t e = tid; e < kM * 16u; e += 256u) {
        const uint32_t u  = e >> 4;
        const uint32_t c4 = (e & 15u) * 4u;
        const uint32_t i  = u / kHr;
        const uint32_t r  = u - i * kHr;
        uint2          v2 = make_uint2(0u, 0u);
        if (i < len) {
            const float     bt = s_beta[u];
            const uint64_t  tv = (uint64_t(t_start + i) * nh + h) * kHr + r;
            const uint16_t* vp = v + tv * kGdpDv + c4;
            if (v_aligned8 != 0u) {
                const uint2 raw = *reinterpret_cast<const uint2*>(vp);
                v2              = make_uint2(nc_f2bf2(nc_bf_lo(raw.x) * bt, nc_bf_hi(raw.x) * bt),
                                             nc_f2bf2(nc_bf_lo(raw.y) * bt, nc_bf_hi(raw.y) * bt));
            } else {
                v2 = make_uint2(nc_f2bf2(nc_bf2f(vp[0]) * bt, nc_bf2f(vp[1]) * bt),
                                nc_f2bf2(nc_bf2f(vp[2]) * bt, nc_bf2f(vp[3]) * bt));
            }
        }
        *reinterpret_cast<uint2*>(&sm.rhs[u][c4]) = v2;
    }
    __syncthreads();

    {
        const uint32_t ncol_base = warp * 8u;
        const uint32_t col_a     = ncol_base + tig * 2u;
#pragma unroll
        for (uint32_t m = 0u; m < kHr; ++m) {
            const uint32_t k_end  = (m + 1u) * 16u;
            const uint32_t r0     = m * 16u + gid;
            const uint32_t r1     = r0 + 8u;
            float          acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t k0 = 0u; k0 < k_end; k0 += 16u) {
                uint32_t at[4], b2[2];
                nc_ldsm_x4(at, &sTbf[m * 16u + r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
                nc_ldsm_x2_trans(b2, &sm.rhs[k0 + r8 + (q8 & 1u) * 8u][ncol_base]);
                nc_mma_bf16_16816(acc, at[0], at[1], at[2], at[3], b2[0], b2[1]);
            }
            *reinterpret_cast<uint32_t*>(U_ws + r0 * kGdpDv + col_a) = nc_f2bf2(acc[0], acc[1]);
            *reinterpret_cast<uint32_t*>(U_ws + r1 * kGdpDv + col_a) = nc_f2bf2(acc[2], acc[3]);
        }
    }
    __syncthreads();

    // 6b. W = T @ (beta * exp(g) * K)  ([kM, kM] x [kM, 128] -> BF16 W_ws[kM, 128]) in ONE pass from resident sK!
    for (uint32_t e = tid; e < kM * 16u; e += 256u) {
        const uint32_t u   = e >> 4;
        const uint32_t c8  = (e & 15u) * 8u;
        const float    beg = s_beg[u];
        const uint4    kv  = *reinterpret_cast<const uint4*>(&sK[u][c8]);
        *reinterpret_cast<uint4*>(&sm.rhs[u][c8]) =
            make_uint4(nc_f2bf2(nc_bf_lo(kv.x) * beg, nc_bf_hi(kv.x) * beg),
                       nc_f2bf2(nc_bf_lo(kv.y) * beg, nc_bf_hi(kv.y) * beg),
                       nc_f2bf2(nc_bf_lo(kv.z) * beg, nc_bf_hi(kv.z) * beg),
                       nc_f2bf2(nc_bf_lo(kv.w) * beg, nc_bf_hi(kv.w) * beg));
    }
    __syncthreads();

    {
        const uint32_t ncol_base = warp * 16u;
        const uint32_t col_a0    = ncol_base + tig * 2u;
        const uint32_t col_a1    = ncol_base + 8u + tig * 2u;
#pragma unroll
        for (uint32_t m = 0u; m < kHr; ++m) {
            const uint32_t k_end   = (m + 1u) * 16u;
            const uint32_t r0      = m * 16u + gid;
            const uint32_t r1      = r0 + 8u;
            float          acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float          acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t k0 = 0u; k0 < k_end; k0 += 16u) {
                uint32_t at[4], b4[4];
                nc_ldsm_x4(at, &sTbf[m * 16u + r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
                nc_ldsm_x4_trans(b4, &sm.rhs[k0 + r8 + (q8 & 1u) * 8u][ncol_base + (q8 >> 1) * 8u]);
                nc_mma_bf16_16816(acc0, at[0], at[1], at[2], at[3], b4[0], b4[1]);
                nc_mma_bf16_16816(acc1, at[0], at[1], at[2], at[3], b4[2], b4[3]);
            }
            *reinterpret_cast<uint32_t*>(W_ws + r0 * kGdpDk + col_a0) = nc_f2bf2(acc0[0], acc0[1]);
            *reinterpret_cast<uint32_t*>(W_ws + r1 * kGdpDk + col_a0) = nc_f2bf2(acc0[2], acc0[3]);
            *reinterpret_cast<uint32_t*>(W_ws + r0 * kGdpDk + col_a1) = nc_f2bf2(acc1[0], acc1[1]);
            *reinterpret_cast<uint32_t*>(W_ws + r1 * kGdpDk + col_a1) = nc_f2bf2(acc1[2], acc1[3]);
        }
    }
}

// Stage 2: Chunkwise WY recurrent scan with V-row splitting (kVSplits in {1, 2, 4} -> 256 / 128 / 64 threads/CTA).
//   Grid = (num_heads, kVSplits, num_seqs): fills all 48 GB10 SMs at both TP=1 (24*2=48) and TP=2 (12*4=48)!
//   Keeps FP32 S[64/kVSplits, 128] in registers (32 floats / thread) with BF16 SMEM shadow sS; 0-bit identical
//   across kVSplits in {1, 2, 4}.
template <uint32_t kHr, uint32_t kVSplits = 1u>
__launch_bounds__(256u / kVSplits, kVSplits == 1u ? 2 : (kVSplits == 2u ? 3 : 4))
__global__ void nc_gdp_wy_scan_kernel(
    const uint16_t* __restrict__ slab_u16, const float* __restrict__ g_end_in, const uint4* __restrict__ chunk_meta,
    const uint32_t* __restrict__ seq_chunk_off, const int32_t* __restrict__ seq_state_in,
    const int32_t* __restrict__ tok_state_out, float* ssm_state, uint64_t rec_f32, uint16_t* __restrict__ out_bf16,
    uint32_t nh, uint32_t out_aligned4) {
    static_assert(kHr >= 1u && kHr <= 3u, "kHr must be in [1, 3]");
    static_assert(kVSplits == 1u || kVSplits == 2u || kVSplits == 4u, "kVSplits must be in {1, 2, 4}");
    constexpr uint32_t kThreads  = 256u / kVSplits;            // 256, 128, or 64
    constexpr uint32_t kVChunk   = kGdpDv / kVSplits;          // 64, 32, or 16
    constexpr uint32_t kUcStride = kVChunk + 8u;               // 72, 40, or 24 (16 B aligned, 0 bank conflicts)
    constexpr uint32_t kBT       = kNcGdpWyChunkTokens;        // 16
    constexpr uint32_t kM        = kBT * kHr;                  // 16, 32, or 48
    constexpr uint32_t kTileRows = (kM >= 32u) ? kM : 32u;     // >= 32 so Q_dec[0..15] + A_qk[16..31] co-reside
    constexpr uint64_t kChunkU16 = nc_gdp_wy_chunk_u16_elems(kHr);
    constexpr uint64_t kOffW     = 0u;
    constexpr uint64_t kOffU     = kOffW + uint64_t(kM) * kGdpDk;
    constexpr uint64_t kOffKdec  = kOffU + uint64_t(kM) * kGdpDv;
    constexpr uint64_t kOffQdec  = kOffKdec + uint64_t(kM) * kGdpDk;
    constexpr uint64_t kOffAqk   = kOffQdec + uint64_t(kBT) * kGdpDk;

    const uint32_t h      = blockIdx.x;
    const uint32_t v_base = blockIdx.y * kVChunk;
    const uint32_t sq     = blockIdx.z;
    const uint32_t ch0    = seq_chunk_off[sq];
    const uint32_t ch1    = seq_chunk_off[sq + 1u];
    if (ch0 >= ch1) return; // empty sequence

    __shared__ __align__(16) uint16_t sS[kVChunk][136u];      // 17,408 / 8,704 / 4,352 B
    __shared__ __align__(16) uint16_t sUc[kM][kUcStride];     // <= 6,912 / 3,840 / 2,304 B
    __shared__ __align__(16) uint16_t sTile[kTileRows][136u]; // <= 13,056 B (W, Q_dec+A_qk, K_dec)

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tig     = lane & 3u;
    const uint32_t q8      = lane >> 3;
    const uint32_t r8      = lane & 7u;

    // Warp mapping for S[kVChunk, 128]: wv in 0..(kVChunk/16 - 1) (16 v-rows), wk_half in 0..1 (64 k-cols).
    const uint32_t wv      = warp >> 1;
    const uint32_t wk_half = warp & 1u;
    const uint32_t v0_s    = wv * 16u;
    const uint32_t ra_s    = v0_s + gid;
    const uint32_t rb_s    = ra_s + 8u;
    const uint32_t k_base  = wk_half * 64u;
    const uint32_t v_col   = warp * 8u; // N-tile within slice [0 .. kVChunk - 8]

    float         s_reg[8][4];
    const int32_t rin = seq_state_in[sq];
    if (rin >= 0) {
        const float* sp = ssm_state + uint64_t(rin) * rec_f32 + uint64_t(h) * kGdpDv * kGdpDk;
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            const uint32_t col = k_base + ns * 8u + tig * 2u;
            const float2   va  = *reinterpret_cast<const float2*>(sp + uint64_t(v_base + ra_s) * kGdpDk + col);
            const float2   vb  = *reinterpret_cast<const float2*>(sp + uint64_t(v_base + rb_s) * kGdpDk + col);
            s_reg[ns][0]       = va.x;
            s_reg[ns][1]       = va.y;
            s_reg[ns][2]       = vb.x;
            s_reg[ns][3]       = vb.y;
            *reinterpret_cast<uint32_t*>(&sS[ra_s][col]) = nc_f2bf2(va.x, va.y);
            *reinterpret_cast<uint32_t*>(&sS[rb_s][col]) = nc_f2bf2(vb.x, vb.y);
        }
    } else {
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            const uint32_t col = k_base + ns * 8u + tig * 2u;
            s_reg[ns][0]       = 0.0f;
            s_reg[ns][1]       = 0.0f;
            s_reg[ns][2]       = 0.0f;
            s_reg[ns][3]       = 0.0f;
            *reinterpret_cast<uint32_t*>(&sS[ra_s][col]) = 0u;
            *reinterpret_cast<uint32_t*>(&sS[rb_s][col]) = 0u;
        }
    }
    __syncthreads();

    for (uint32_t ch = ch0; ch < ch1; ++ch) {
        const uint4     meta    = chunk_meta[ch];
        const uint32_t  t_start = meta.x;
        const uint32_t  len     = meta.y;
        const uint16_t* wk      = slab_u16 + (uint64_t(ch) * nh + h) * kChunkU16;
        const uint16_t* W_ws    = wk + kOffW;
        const uint16_t* U_ws    = wk + kOffU;
        const uint16_t* Kdec_ws = wk + kOffKdec;
        const uint16_t* Qdec_ws = wk + kOffQdec;
        const uint16_t* Aqk_ws  = wk + kOffAqk;
        const float     g_end   = g_end_in[uint64_t(ch) * nh + h];

        // ---- 1. U_corr = U - W @ S^T  ([kM, 128] x [128, kVChunk] -> sUc[kM, kVChunk])
        for (uint32_t e = tid; e < kM * 16u; e += kThreads) {
            const uint32_t row = e >> 4;
            const uint32_t c8  = (e & 15u) * 8u;
            *reinterpret_cast<uint4*>(&sTile[row][c8]) = *reinterpret_cast<const uint4*>(W_ws + row * kGdpDk + c8);
        }
        __syncthreads();

        float ws_acc[kHr][4];
#pragma unroll
        for (uint32_t m = 0u; m < kHr; ++m) {
            ws_acc[m][0] = 0.0f;
            ws_acc[m][1] = 0.0f;
            ws_acc[m][2] = 0.0f;
            ws_acc[m][3] = 0.0f;
        }
#pragma unroll
        for (uint32_t k0 = 0u; k0 < kGdpDk; k0 += 32u) {
            uint32_t bb[4];
            nc_ldsm_x4(bb, &sS[v_col + r8][k0 + q8 * 8u]);
#pragma unroll
            for (uint32_t s2 = 0u; s2 < 2u; ++s2) {
                const uint32_t acol = k0 + s2 * 16u + (q8 >> 1) * 8u;
#pragma unroll
                for (uint32_t m = 0u; m < kHr; ++m) {
                    uint32_t a[4];
                    nc_ldsm_x4(a, &sTile[m * 16u + r8 + (q8 & 1u) * 8u][acol]);
                    nc_mma_bf16_16816(ws_acc[m], a[0], a[1], a[2], a[3], bb[s2 * 2u], bb[s2 * 2u + 1u]);
                }
            }
        }
        {
            const uint32_t col_a = v_col + tig * 2u;
#pragma unroll
            for (uint32_t m = 0u; m < kHr; ++m) {
                const uint32_t ra = m * 16u + gid;
                const uint32_t rb = ra + 8u;
                const uint32_t ua = *reinterpret_cast<const uint32_t*>(U_ws + ra * kGdpDv + v_base + col_a);
                const uint32_t ub = *reinterpret_cast<const uint32_t*>(U_ws + rb * kGdpDv + v_base + col_a);
                *reinterpret_cast<uint32_t*>(&sUc[ra][col_a]) =
                    nc_f2bf2(nc_bf_lo(ua) - ws_acc[m][0], nc_bf_hi(ua) - ws_acc[m][1]);
                *reinterpret_cast<uint32_t*>(&sUc[rb][col_a]) =
                    nc_f2bf2(nc_bf_lo(ub) - ws_acc[m][2], nc_bf_hi(ub) - ws_acc[m][3]);
            }
        }
        __syncthreads();

        // ---- 2. O = Q_dec @ S^T + A_qk @ U_corr  ([16, kVChunk] -> out_bf16)
        for (uint32_t e = tid; e < kBT * 16u; e += kThreads) {
            const uint32_t qrow = e >> 4;
            const uint32_t qc8  = (e & 15u) * 8u;
            *reinterpret_cast<uint4*>(&sTile[qrow][qc8]) =
                *reinterpret_cast<const uint4*>(Qdec_ws + qrow * kGdpDk + qc8);
        }
        constexpr uint32_t kAqkVecs = kBT * (kM / 8u); // 32, 64, or 96
        for (uint32_t e = tid; e < kAqkVecs; e += kThreads) {
            const uint32_t arow = e / (kM / 8u);
            const uint32_t ac8  = (e % (kM / 8u)) * 8u;
            *reinterpret_cast<uint4*>(&sTile[kBT + arow][ac8]) =
                *reinterpret_cast<const uint4*>(Aqk_ws + arow * kM + ac8);
        }
        __syncthreads();

        float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0u; k0 < kGdpDk; k0 += 32u) {
            uint32_t bb[4];
            nc_ldsm_x4(bb, &sS[v_col + r8][k0 + q8 * 8u]);
#pragma unroll
            for (uint32_t s2 = 0u; s2 < 2u; ++s2) {
                uint32_t a[4];
                nc_ldsm_x4(a, &sTile[r8 + (q8 & 1u) * 8u][k0 + s2 * 16u + (q8 >> 1) * 8u]);
                nc_mma_bf16_16816(o_acc, a[0], a[1], a[2], a[3], bb[s2 * 2u], bb[s2 * 2u + 1u]);
            }
        }
#pragma unroll
        for (uint32_t k0 = 0u; k0 < kM; k0 += 16u) {
            uint32_t a[4];
            uint32_t b[2];
            nc_ldsm_x4(a, &sTile[kBT + r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
            nc_ldsm_x2_trans(b, &sUc[k0 + r8 + (q8 & 1u) * 8u][v_col]);
            nc_mma_bf16_16816(o_acc, a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        {
            const uint32_t ia    = gid;
            const uint32_t ib    = gid + 8u;
            const uint32_t col_a = v_base + v_col + tig * 2u;
            if (ia < len) {
                uint16_t*      dst = out_bf16 + (uint64_t(t_start + ia) * nh + h) * kGdpDv + col_a;
                const uint32_t p0  = nc_f2bf2(o_acc[0], o_acc[1]);
                if (out_aligned4 != 0u) {
                    *reinterpret_cast<uint32_t*>(dst) = p0;
                } else {
                    dst[0] = static_cast<uint16_t>(p0 & 0xFFFFu);
                    dst[1] = static_cast<uint16_t>(p0 >> 16);
                }
            }
            if (ib < len) {
                uint16_t*      dst = out_bf16 + (uint64_t(t_start + ib) * nh + h) * kGdpDv + col_a;
                const uint32_t p1  = nc_f2bf2(o_acc[2], o_acc[3]);
                if (out_aligned4 != 0u) {
                    *reinterpret_cast<uint32_t*>(dst) = p1;
                } else {
                    dst[0] = static_cast<uint16_t>(p1 & 0xFFFFu);
                    dst[1] = static_cast<uint16_t>(p1 >> 16);
                }
            }
        }
        __syncthreads();

        // ---- 3. S = exp(g_end) * S + U_corr^T @ K_dec  ([kVChunk, kM] x [kM, 128] -> S[kVChunk, 128])
        for (uint32_t e = tid; e < kM * 16u; e += kThreads) {
            const uint32_t row = e >> 4;
            const uint32_t c8  = (e & 15u) * 8u;
            *reinterpret_cast<uint4*>(&sTile[row][c8]) = *reinterpret_cast<const uint4*>(Kdec_ws + row * kGdpDk + c8);
        }
        __syncthreads();

        const float sdec = expf(g_end);
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            s_reg[ns][0] *= sdec;
            s_reg[ns][1] *= sdec;
            s_reg[ns][2] *= sdec;
            s_reg[ns][3] *= sdec;
        }

#pragma unroll
        for (uint32_t k0 = 0u; k0 < kM; k0 += 16u) {
            uint32_t a[4];
            nc_ldsm_x4_trans(a, &sUc[k0 + r8 + (q8 >> 1) * 8u][v0_s + (q8 & 1u) * 8u]);
            const uint32_t brow = k0 + r8 + (q8 & 1u) * 8u;
#pragma unroll
            for (uint32_t np = 0u; np < 4u; ++np) {
                uint32_t r4[4];
                nc_ldsm_x4_trans(r4, &sTile[brow][k_base + np * 16u + (q8 >> 1) * 8u]);
                nc_mma_bf16_16816(s_reg[np * 2u], a[0], a[1], a[2], a[3], r4[0], r4[1]);
                nc_mma_bf16_16816(s_reg[np * 2u + 1u], a[0], a[1], a[2], a[3], r4[2], r4[3]);
            }
        }

        // Refresh BF16 shadow sS and optionally flush FP32 state if chunk ends on a `tok_state_out >= 0`.
        const int32_t ro    = tok_state_out[t_start + len - 1u];
        float*        dst_s = (ro >= 0) ? (ssm_state + uint64_t(ro) * rec_f32 + uint64_t(h) * kGdpDv * kGdpDk)
                                        : nullptr;
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            const uint32_t col                           = k_base + ns * 8u + tig * 2u;
            *reinterpret_cast<uint32_t*>(&sS[ra_s][col]) = nc_f2bf2(s_reg[ns][0], s_reg[ns][1]);
            *reinterpret_cast<uint32_t*>(&sS[rb_s][col]) = nc_f2bf2(s_reg[ns][2], s_reg[ns][3]);
            if (dst_s != nullptr) {
                *reinterpret_cast<float2*>(dst_s + uint64_t(v_base + ra_s) * kGdpDk + col) =
                    make_float2(s_reg[ns][0], s_reg[ns][1]);
                *reinterpret_cast<float2*>(dst_s + uint64_t(v_base + rb_s) * kGdpDk + col) =
                    make_float2(s_reg[ns][2], s_reg[ns][3]);
            }
        }
        __syncthreads();
    }
}

// =====================================================================================================================
// 3. Wave 10: Tensor Core BF16 m16n8k16 DSA Lightning Indexer Scoring (H = 4, D = 128)
//    Grid = (ceil(T / 16), ceil(stride / 64)), Block = (128) (4 warps = 1 warp per indexer head h in 0..3).
//    Shares K[64, 128] across 16 query tokens -> 16x less idx_k_slab DRAM traffic at 4K/16K+.
//    Static SMEM = 35.0 KiB (<= 48 KiB -> 2 CTAs/SM), REG <= 80, STACK:0 LOCAL:0, tcgen05=0.
// =====================================================================================================================
__device__ __forceinline__ uint32_t nc_idx_mma_len(int32_t ps, int32_t sl, uint32_t num_slots, uint32_t stride) {
    if (ps < 0 || sl < 0 || static_cast<uint32_t>(sl) >= num_slots) return 0u;
    const uint32_t l = static_cast<uint32_t>(ps) + 1u;
    return (l < stride) ? l : stride;
}

template <bool kFp8>
__launch_bounds__(128, 2)
__global__ void nc_dsa_idx_scores_mma_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ wq, const void* __restrict__ ik_slab,
    const float* __restrict__ ik_scale, const int32_t* __restrict__ page_table, const int32_t* __restrict__ tok_slot,
    const int32_t* __restrict__ tok_pos, float* __restrict__ scratch, uint32_t stride, uint32_t num_tokens,
    uint32_t maxp, uint32_t ptok, uint32_t topk, float ws, uint32_t num_pages, uint32_t num_slots,
    uint32_t q_aligned16) {
    constexpr uint32_t kIdxH = 4u;
    constexpr uint32_t kIdxD = 128u;
    constexpr uint32_t kBmQ  = 16u;
    constexpr uint32_t kBnK  = 64u;

    __shared__ __align__(16) uint16_t sQ[kIdxH][kBmQ][136u]; // 17,408 B (survives across multi-slot loop)
    __shared__ __align__(16) union {
        uint16_t k[kBnK][136u];                              // 17,408 B
        float    part[kIdxH][kBmQ][kBnK];                    // 16,384 B
    } sm;
    __shared__ float    sW[kBmQ][kIdxH];                     //    256 B
    __shared__ int32_t  s_slot[kBmQ];                        //     64 B
    __shared__ uint32_t s_L[kBmQ];                           //     64 B
    __shared__ int64_t  s_krow[kBnK];                        //    512 B
    __shared__ uint8_t  s_kvalid[kBnK];                      //     64 B
    __shared__ uint32_t s_need_mask;                         //      4 B

    const uint32_t t0   = blockIdx.x * kBmQ;
    const uint32_t j0   = blockIdx.y * kBnK;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..3 (head h)
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t q8   = lane >> 3;
    const uint32_t r8   = lane & 7u;

    if (warp == 0u) {
        bool need = false;
        if (lane < kBmQ) {
            const uint32_t t  = t0 + lane;
            const int32_t  sl = (t < num_tokens) ? tok_slot[t] : -1;
            const uint32_t L  = (t < num_tokens) ? nc_idx_mma_len(tok_pos[t], sl, num_slots, stride) : 0u;
            s_slot[lane]      = sl;
            s_L[lane]         = L;
            need              = (L > topk) && (j0 < L);
        }
        const uint32_t mask = __ballot_sync(kFullMask, need ? 1 : 0) & 0xFFFFu;
        if (lane == 0u) s_need_mask = mask;
    }
    __syncthreads();

    uint32_t rem_mask = s_need_mask;
    if (rem_mask == 0u) return; // block-uniform early exit (dense prefix & upper-triangular causal tiles)

    // Load Q[16, 4, 128] -> sQ[h][i][0..127] and W[16, 4] * ws -> sW[i][h] ONCE per CTA.
    if (tid < kBmQ * kIdxH) {
        const uint32_t i = tid >> 2;
        const uint32_t h = tid & 3u;
        const uint32_t t = t0 + i;
        sW[i][h]         = (((rem_mask >> i) & 1u) != 0u) ? (nc_bf2f(wq[uint64_t(t) * kIdxH + h]) * ws) : 0.0f;
    }
    // 4 warps: warp h loads head h for all 16 tokens (32 lanes x 4 BF16 = 128 elems/token).
    for (uint32_t i = 0u; i < kBmQ; ++i) {
        uint2 qv = make_uint2(0u, 0u);
        if (((rem_mask >> i) & 1u) != 0u) {
            const uint16_t* qp = q + (uint64_t(t0 + i) * kIdxH + warp) * kIdxD + lane * 4u;
            if (q_aligned16 != 0u) {
                qv = __ldg(reinterpret_cast<const uint2*>(qp));
            } else {
                const uint32_t lo = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 16);
                const uint32_t hi = static_cast<uint32_t>(qp[2]) | (static_cast<uint32_t>(qp[3]) << 16);
                qv                = make_uint2(lo, hi);
            }
        }
        *reinterpret_cast<uint2*>(&sQ[warp][i][lane * 4u]) = qv;
    }

    const float neg_inf = nc_neg_inf();

    while (rem_mask != 0u) {
        const uint32_t first_i  = static_cast<uint32_t>(__ffs(static_cast<int>(rem_mask)) - 1);
        const int32_t  cur_slot = s_slot[first_i];
        uint32_t       slot_mask = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < kBmQ; ++i) {
            if (((rem_mask >> i) & 1u) != 0u && s_slot[i] == cur_slot) slot_mask |= (1u << i);
        }

        // Resolve physical IK rows for j0 .. j0 + 63 of cur_slot.
        if (tid < kBnK) {
            const uint32_t j    = j0 + tid;
            int64_t        krow = -1;
            if (j < stride && cur_slot >= 0) {
                const uint32_t lp = j / ptok;
                if (lp < maxp) {
                    const int32_t pg = page_table[uint64_t(static_cast<uint32_t>(cur_slot)) * maxp + lp];
                    if (pg >= 0 && static_cast<uint32_t>(pg) < num_pages) {
                        krow = static_cast<int64_t>(uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok));
                    }
                }
            }
            s_krow[tid]   = krow;
            s_kvalid[tid] = (krow >= 0) ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
        }
        __syncthreads();

        // Load K[64, 128] -> sm.k[64][136] (4 warps x 16 rows/warp, 32 lanes x 4 elems/lane = 128 elems/row).
#pragma unroll
        for (uint32_t ri = 0u; ri < kBnK / 4u; ++ri) {
            const uint32_t row  = ri * 4u + warp;
            const int64_t  krow = s_krow[row];
            uint2          kv   = make_uint2(0u, 0u);
            if (krow >= 0) {
                const uint64_t kr = static_cast<uint64_t>(krow);
                if constexpr (kFp8) {
                    const float    sc = __ldg(ik_scale + kr);
                    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(ik_slab) +
                                                                                kr * kIdxD + lane * 4u));
                    kv                = nc_fp8x4_to_bf16x4(q4, sc);
                } else {
                    kv = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ik_slab) + kr * kIdxD +
                                                              lane * 4u));
                }
            }
            *reinterpret_cast<uint2*>(&sm.k[row][lane * 4u]) = kv;
        }
        __syncthreads();

        // BF16 m16n8k16 Tensor Core GEMM: warp `warp` computes head `h = warp` over [16, 64] = 8 N-tiles.
        float acc[8][4];
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

#pragma unroll
        for (uint32_t k0 = 0u; k0 < kIdxD; k0 += 16u) {
            uint32_t af[4];
            nc_ldsm_x4(af, &sQ[warp][r8 + (q8 & 1u) * 8u][k0 + (q8 >> 1) * 8u]);
#pragma unroll
            for (uint32_t np = 0u; np < 4u; ++np) {
                uint32_t bf[4];
                nc_ldsm_x4(bf, &sm.k[np * 16u + (q8 >> 1) * 8u + r8][k0 + (q8 & 1u) * 8u]);
                nc_mma_bf16_16816(acc[np * 2u],      af[0], af[1], af[2], af[3], bf[0], bf[1]);
                nc_mma_bf16_16816(acc[np * 2u + 1u], af[0], af[1], af[2], af[3], bf[2], bf[3]);
            }
        }
        __syncthreads(); // sm.k dead -> sm.part may overwrite

        // Fused ReLU * w[i, h] into sm.part[h][16][64].
        const float w0 = sW[gid][warp];
        const float w1 = sW[gid + 8u][warp];
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const uint32_t c0               = nt * 8u + tig * 2u;
            sm.part[warp][gid][c0]          = w0 * fmaxf(0.0f, acc[nt][0]);
            sm.part[warp][gid][c0 + 1u]     = w0 * fmaxf(0.0f, acc[nt][1]);
            sm.part[warp][gid + 8u][c0]     = w1 * fmaxf(0.0f, acc[nt][2]);
            sm.part[warp][gid + 8u][c0 + 1u] = w1 * fmaxf(0.0f, acc[nt][3]);
        }
        __syncthreads();

        // Coalesced reduce over h = 0..3 and write to scores_scratch[t, j].
#pragma unroll
        for (uint32_t e = tid; e < kBmQ * kBnK; e += 128u) {
            const uint32_t i  = e >> 6;
            const uint32_t jc = e & 63u;
            if (((slot_mask >> i) & 1u) != 0u) {
                const uint32_t j = j0 + jc;
                if (j < s_L[i]) {
                    const float val = (s_kvalid[jc] != 0u)
                                          ? (((sm.part[0][i][jc] + sm.part[1][i][jc]) + sm.part[2][i][jc]) +
                                             sm.part[3][i][jc])
                                          : neg_inf;
                    scratch[uint64_t(t0 + i) * stride + j] = val;
                }
            }
        }

        rem_mask &= ~slot_mask;
        if (rem_mask != 0u) __syncthreads();
    }
}

std::atomic<int> g_nc_dsa_idx_mma_override{-1};

bool nc_dsa_idx_mma_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("STATOR_NO_NC_W10_IDX_MMA");
        return !(e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
    }();
    return on;
}

// =====================================================================================================================
// Host validation helpers
// =====================================================================================================================
Status cuda_err(cudaError_t err, const char* op) {
    if (err == cudaSuccess) return Status::Ok();
    return Status::Err(err == cudaErrorMemoryAllocation ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + cudaGetErrorString(err));
}

Status bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool holds(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

bool aligned(const BufferView& v, uint64_t a) noexcept {
    return (v.dev_addr & (a - 1u)) == 0u;
}

cudaStream_t native_stream(CudaStream& stream) noexcept {
    return static_cast<cudaStream_t>(stream.raw_stream());
}

} // namespace

// =====================================================================================================================
// Public launchers
// =====================================================================================================================
Status nc_dsa_mqa_prefill_mma(CudaStream& stream, BufferView q_bf16, BufferView k_slab, BufferView v_slab,
                              BufferView k_scale_f32, BufferView v_scale_f32, BufferView page_table_i32,
                              BufferView tok_slot_i32, BufferView tok_pos_i32, BufferView topk_pos_i32,
                              BufferView out_bf16, uint32_t num_tokens, uint32_t max_pages_per_slot,
                              uint32_t page_tokens, uint32_t num_q_heads, uint32_t head_dim, uint32_t index_topk,
                              float attn_scale, uint32_t num_pages, uint32_t num_slots, bool kv_fp8) {
    constexpr const char* fn = "nc_dsa_mqa_prefill_mma";
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_dsa_mqa_prefill_mma_supported(num_q_heads, head_dim)) {
        return Status::Err(ErrorCode::Unsupported,
                           "nc_dsa_mqa_prefill_mma: requires head_dim == 256 and num_q_heads in {8, 16}");
    }
    if (num_tokens > kMaxGridX) return bad(fn, "num_tokens exceeds grid");
    if (max_pages_per_slot == 0u || page_tokens == 0u || num_pages == 0u || num_slots == 0u) {
        return bad(fn, "max_pages_per_slot, page_tokens, num_pages, num_slots must be > 0");
    }
    if (!std::isfinite(attn_scale)) return bad(fn, "attn_scale must be finite");

    const uint64_t T      = num_tokens;
    const uint64_t qbytes = T * num_q_heads * head_dim * 2u;
    const uint64_t kvrows = uint64_t(num_pages) * page_tokens;
    const uint64_t kbytes = kvrows * head_dim * (kv_fp8 ? 1u : 2u);
    if (!holds(q_bf16, qbytes) || !holds(out_bf16, qbytes) || !holds(k_slab, kbytes) || !holds(v_slab, kbytes) ||
        !holds(page_table_i32, uint64_t(num_slots) * max_pages_per_slot * 4u) || !holds(tok_slot_i32, T * 4u) ||
        !holds(tok_pos_i32, T * 4u)) {
        return bad(fn, "views too small");
    }
    if (kv_fp8) {
        if (!holds(k_scale_f32, kvrows * 4u) || !holds(v_scale_f32, kvrows * 4u)) {
            return bad(fn, "FP8 KV requires valid k_scale_f32 and v_scale_f32");
        }
        if (!aligned(k_scale_f32, 4u) || !aligned(v_scale_f32, 4u)) {
            return bad(fn, "FP8 KV scales must be 4 B aligned");
        }
    }
    const bool has_topk = topk_pos_i32.valid();
    if (has_topk) {
        if (index_topk == 0u) return bad(fn, "index_topk must be > 0 when topk_pos_i32 is valid");
        if (!holds(topk_pos_i32, T * index_topk * 4u) || !aligned(topk_pos_i32, 4u)) {
            return bad(fn, "topk_pos_i32 too small or unaligned");
        }
    }
    const uint64_t kv_al = kv_fp8 ? 8u : 16u;
    if (!aligned(q_bf16, 4u) || !aligned(k_slab, kv_al) || !aligned(v_slab, kv_al) || !aligned(out_bf16, 2u) ||
        !aligned(page_table_i32, 4u) || !aligned(tok_slot_i32, 4u) || !aligned(tok_pos_i32, 4u)) {
        return bad(fn, "alignment (q 4 B, k/v 16 B BF16 / 8 B FP8, out 2 B, I32 4 B) required");
    }

    const cudaStream_t st           = native_stream(stream);
    const float        scale_log2e  = attn_scale * kLog2E;
    const uint32_t     out_aligned4 = aligned(out_bf16, 4u) ? 1u : 0u;
    const auto*        qp           = q_bf16.dev_ptr<const uint16_t>();
    const void*        kp           = k_slab.dev_ptr<const void>();
    const void*        vp           = v_slab.dev_ptr<const void>();
    const float*       ks           = kv_fp8 ? k_scale_f32.dev_ptr<const float>() : nullptr;
    const float*       vs           = kv_fp8 ? v_scale_f32.dev_ptr<const float>() : nullptr;
    const auto*        pt           = page_table_i32.dev_ptr<const int32_t>();
    const auto*        ts           = tok_slot_i32.dev_ptr<const int32_t>();
    const auto*        tp           = tok_pos_i32.dev_ptr<const int32_t>();
    const auto*        tk           = has_topk ? topk_pos_i32.dev_ptr<const int32_t>() : nullptr;
    auto*              op           = out_bf16.dev_ptr<uint16_t>();

#define NC_DSA_MMA_LAUNCH(HQ, FP8)                                                                                     \
    nc_dsa_mqa_prefill_mma_kernel<HQ, FP8><<<dim3(num_tokens), dim3(128u), 0, st>>>(                                   \
        qp, kp, vp, ks, vs, pt, ts, tp, tk, op, max_pages_per_slot, page_tokens, index_topk, scale_log2e, num_pages,   \
        num_slots, out_aligned4)

    if (num_q_heads == 16u) {
        if (kv_fp8) {
            NC_DSA_MMA_LAUNCH(16u, true);
        } else {
            NC_DSA_MMA_LAUNCH(16u, false);
        }
    } else {
        if (kv_fp8) {
            NC_DSA_MMA_LAUNCH(8u, true);
        } else {
            NC_DSA_MMA_LAUNCH(8u, false);
        }
    }
#undef NC_DSA_MMA_LAUNCH
    return cuda_err(cudaGetLastError(), fn);
}

Status nc_gdp_householder_prefill_wy(CudaStream& stream, BufferView q_bf16, BufferView k_bf16, BufferView v_bf16,
                                     BufferView decay_bf16, BufferView beta_bf16, BufferView a_log_f32,
                                     BufferView dt_bias_f32, SlotStateView ssm_state, BufferView cu_seqlens_i32,
                                     BufferView seq_state_in_i32, BufferView tok_state_out_i32,
                                     BufferView workspace_u8, BufferView out_bf16, uint32_t num_tokens,
                                     uint32_t num_seqs, uint32_t num_heads, uint32_t num_householder, uint32_t dk,
                                     uint32_t dv, float l2_eps) {
    constexpr const char* fn = "nc_gdp_householder_prefill_wy";
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_gdp_prefill_wy_supported(dk, dv, num_householder)) {
        return Status::Err(ErrorCode::Unsupported,
                           "nc_gdp_householder_prefill_wy: requires dk == 128, dv == 64, 1 <= num_householder <= 3");
    }
    if (num_heads == 0u || num_heads > 4096u) return bad(fn, "num_heads must be in [1, 4096]");
    if (num_seqs == 0u || num_seqs > kMaxGridY) return bad(fn, "num_seqs must be in [1, 65535]");
    if (num_tokens > static_cast<uint32_t>(INT32_MAX)) return bad(fn, "num_tokens exceeds INT32_MAX");
    if (!(l2_eps > 0.0f) || !std::isfinite(l2_eps)) return bad(fn, "l2_eps must be finite and > 0");

    if (!holds(cu_seqlens_i32, uint64_t(num_seqs + 1u) * 4u) || !holds(seq_state_in_i32, uint64_t(num_seqs) * 4u) ||
        !holds(tok_state_out_i32, uint64_t(num_tokens) * 4u)) {
        return bad(fn, "cu_seqlens / seq_state_in / tok_state_out too small");
    }
    if (!aligned(cu_seqlens_i32, 4u) || !aligned(seq_state_in_i32, 4u) || !aligned(tok_state_out_i32, 4u)) {
        return bad(fn, "I32 control views must be 4 B aligned");
    }

    const uint64_t th  = uint64_t(num_tokens) * num_heads;
    const uint64_t thr = th * num_householder;
    if (!holds(q_bf16, th * kGdpDk * 2u) || !holds(k_bf16, thr * kGdpDk * 2u) || !holds(v_bf16, thr * kGdpDv * 2u) ||
        !holds(decay_bf16, th * 2u) || !holds(beta_bf16, thr * 2u) || !holds(a_log_f32, uint64_t(num_heads) * 4u) ||
        !holds(dt_bias_f32, uint64_t(num_heads) * 4u) || !holds(out_bf16, th * kGdpDv * 2u)) {
        return bad(fn, "tensor views too small");
    }
    if (!aligned(q_bf16, 16u) || !aligned(k_bf16, 16u) || !aligned(a_log_f32, 4u) || !aligned(dt_bias_f32, 4u) ||
        !aligned(out_bf16, 2u)) {
        return bad(fn, "alignment (q / k 16 B, a_log / dt_bias 4 B, out 2 B) required");
    }
    const uint64_t rec_bytes = uint64_t(num_heads) * kGdpDv * kGdpDk * 4u;
    if (!ssm_state.base.valid() || (ssm_state.base.dev_addr & 15u) != 0u || ssm_state.stride_bytes < rec_bytes ||
        (ssm_state.stride_bytes & 15u) != 0u || ssm_state.base.size < rec_bytes) {
        return bad(fn, "ssm_state invalid, too small, or not 16 B aligned");
    }

    // Derive max_chunks supported by workspace_u8 (at least enough for num_tokens across num_seqs).
    const uint64_t k_min      = std::min<uint64_t>(num_tokens, num_seqs);
    const uint64_t min_chunks = (uint64_t(num_tokens) + 15u * k_min) / 16u;
    const uint32_t seq_cap    = std::max(num_seqs, kNcGdpWyDefaultMaxSeqs);
    const uint64_t k_def      = std::min<uint64_t>(num_tokens, seq_cap);
    const uint64_t def_chunks = (uint64_t(num_tokens) + 15u * k_def) / 16u;

    uint64_t max_chunks = def_chunks;
    uint32_t ws_seq_cap = seq_cap;
    uint64_t req_bytes  = nc_gdp_wy_workspace_bytes_for_chunks(max_chunks, ws_seq_cap, num_heads, num_householder);
    if (!holds(workspace_u8, req_bytes)) {
        // Retry with tight min_chunks / num_seqs if caller sized workspace tightly for fewer sequences.
        max_chunks = min_chunks;
        ws_seq_cap = num_seqs;
        req_bytes  = nc_gdp_wy_workspace_bytes_for_chunks(max_chunks, ws_seq_cap, num_heads, num_householder);
        if (!holds(workspace_u8, req_bytes)) {
            return bad(fn, "workspace_u8 too small");
        }
    }
    if (!aligned(workspace_u8, 16u)) return bad(fn, "workspace_u8 must be 16 B aligned");
    if (max_chunks == 0u || max_chunks > kMaxGridX) return bad(fn, "chunk count exceeds grid");

    // Partition workspace_u8 into 256 B-aligned regions.
    uint8_t* base = workspace_u8.dev_ptr<uint8_t>();
    auto     take = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* p = base;
        base += nc_prefill_align256(bytes);
        return p;
    };
    const uint64_t chunk_u16 = nc_gdp_wy_chunk_u16_elems(num_householder);
    auto*          slab_u16  = reinterpret_cast<uint16_t*>(take(max_chunks * uint64_t(num_heads) * chunk_u16 * 2u));
    auto*          g_end_buf = reinterpret_cast<float*>(take(max_chunks * uint64_t(num_heads) * 4u));
    auto*          meta_buf  = reinterpret_cast<uint4*>(take(max_chunks * 16u));
    auto*          seq_off   = reinterpret_cast<uint32_t*>(take((uint64_t(ws_seq_cap) + 1u) * 4u));
    auto*          tot_ch    = reinterpret_cast<uint32_t*>(take(256u));

    const cudaStream_t st           = native_stream(stream);
    const uint32_t     mc32         = static_cast<uint32_t>(max_chunks);
    const uint32_t     v_aligned8   = aligned(v_bf16, 8u) ? 1u : 0u;
    const uint32_t     out_aligned4 = aligned(out_bf16, 4u) ? 1u : 0u;

    // Stage 0: Plan ragged chunks on device.
    nc_gdp_wy_plan_kernel<<<dim3(1u), dim3(32u), 0, st>>>(cu_seqlens_i32.dev_ptr<const int32_t>(),
                                                          tok_state_out_i32.dev_ptr<const int32_t>(), num_seqs, mc32,
                                                          meta_buf, seq_off, tot_ch);
    Status s = cuda_err(cudaGetLastError(), "nc_gdp_wy_plan_kernel");
    if (!s.ok()) return s;

    // Stage 1 + Stage 2 dispatch by Hr in {1, 2, 3}.
    const bool     use_w10   = nc_gdp_w10_opt_enabled();
    const uint64_t base_ctas = uint64_t(num_heads) * num_seqs;
    const uint32_t v_splits  = !use_w10 ? 1u : (base_ctas <= 16u ? 4u : (base_ctas <= 32u ? 2u : 1u));

#define NC_GDP_WY_LAUNCH(HR)                                                                                           \
    do {                                                                                                               \
        if (use_w10) {                                                                                                 \
            nc_gdp_wy_prep_bf16_kernel<HR><<<dim3(mc32, num_heads), dim3(256u), 0, st>>>(                              \
                q_bf16.dev_ptr<const uint16_t>(), k_bf16.dev_ptr<const uint16_t>(), v_bf16.dev_ptr<const uint16_t>(),  \
                decay_bf16.dev_ptr<const uint16_t>(), beta_bf16.dev_ptr<const uint16_t>(),                             \
                a_log_f32.dev_ptr<const float>(), dt_bias_f32.dev_ptr<const float>(), meta_buf, tot_ch, slab_u16,      \
                g_end_buf, num_heads, l2_eps, v_aligned8);                                                             \
            s = cuda_err(cudaGetLastError(), "nc_gdp_wy_prep_bf16_kernel");                                            \
        } else {                                                                                                       \
            nc_gdp_wy_prep_kernel<HR><<<dim3(mc32, num_heads), dim3(256u), 0, st>>>(                                   \
                q_bf16.dev_ptr<const uint16_t>(), k_bf16.dev_ptr<const uint16_t>(), v_bf16.dev_ptr<const uint16_t>(),  \
                decay_bf16.dev_ptr<const uint16_t>(), beta_bf16.dev_ptr<const uint16_t>(),                             \
                a_log_f32.dev_ptr<const float>(), dt_bias_f32.dev_ptr<const float>(), meta_buf, tot_ch, slab_u16,      \
                g_end_buf, num_heads, l2_eps, v_aligned8);                                                             \
            s = cuda_err(cudaGetLastError(), "nc_gdp_wy_prep_kernel");                                                 \
        }                                                                                                              \
        if (!s.ok()) return s;                                                                                         \
        if (v_splits == 4u) {                                                                                          \
            nc_gdp_wy_scan_kernel<HR, 4u><<<dim3(num_heads, 4u, num_seqs), dim3(64u), 0, st>>>(                        \
                slab_u16, g_end_buf, meta_buf, seq_off, seq_state_in_i32.dev_ptr<const int32_t>(),                     \
                tok_state_out_i32.dev_ptr<const int32_t>(), ssm_state.base.dev_ptr<float>(),                           \
                ssm_state.stride_bytes / 4u, out_bf16.dev_ptr<uint16_t>(), num_heads, out_aligned4);                   \
        } else if (v_splits == 2u) {                                                                                   \
            nc_gdp_wy_scan_kernel<HR, 2u><<<dim3(num_heads, 2u, num_seqs), dim3(128u), 0, st>>>(                       \
                slab_u16, g_end_buf, meta_buf, seq_off, seq_state_in_i32.dev_ptr<const int32_t>(),                     \
                tok_state_out_i32.dev_ptr<const int32_t>(), ssm_state.base.dev_ptr<float>(),                           \
                ssm_state.stride_bytes / 4u, out_bf16.dev_ptr<uint16_t>(), num_heads, out_aligned4);                   \
        } else {                                                                                                       \
            nc_gdp_wy_scan_kernel<HR, 1u><<<dim3(num_heads, 1u, num_seqs), dim3(256u), 0, st>>>(                       \
                slab_u16, g_end_buf, meta_buf, seq_off, seq_state_in_i32.dev_ptr<const int32_t>(),                     \
                tok_state_out_i32.dev_ptr<const int32_t>(), ssm_state.base.dev_ptr<float>(),                           \
                ssm_state.stride_bytes / 4u, out_bf16.dev_ptr<uint16_t>(), num_heads, out_aligned4);                   \
        }                                                                                                              \
        return cuda_err(cudaGetLastError(), "nc_gdp_wy_scan_kernel");                                                  \
    } while (0)

    if (num_householder == 1u) {
        NC_GDP_WY_LAUNCH(1u);
    } else if (num_householder == 2u) {
        NC_GDP_WY_LAUNCH(2u);
    } else {
        NC_GDP_WY_LAUNCH(3u);
    }
#undef NC_GDP_WY_LAUNCH
}

bool nc_dsa_idx_mma_enabled() noexcept {
    const int ov = g_nc_dsa_idx_mma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_dsa_idx_mma_env();
}

void nc_set_dsa_idx_mma_override_for_test(int mode) noexcept {
    g_nc_dsa_idx_mma_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status nc_dsa_idx_scores_mma(CudaStream& stream, BufferView q_idx_bf16, BufferView w_idx_bf16, BufferView idx_k_slab,
                             BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                             BufferView scores_scratch_f32, uint32_t scores_stride, uint32_t num_tokens,
                             uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t idx_n_heads,
                             uint32_t idx_head_dim, uint32_t topk, float weights_scale, BufferView idx_k_scale_f32) {
    constexpr const char* fn  = "nc_dsa_idx_scores_mma";
    const bool            fp8 = idx_k_scale_f32.valid();
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_dsa_idx_scores_mma_supported(idx_n_heads, idx_head_dim)) {
        return Status::Err(ErrorCode::Unsupported, "nc_dsa_idx_scores_mma: requires idx_n_heads == 4 and dim == 128");
    }
    if (topk == 0u || scores_stride == 0u || max_pages_per_slot == 0u || page_tokens == 0u) {
        return bad(fn, "topk, scores_stride, max_pages_per_slot, page_tokens must be > 0");
    }
    const uint64_t qtiles = (uint64_t(num_tokens) + 15u) / 16u;
    const uint64_t ktiles = (uint64_t(scores_stride) + 63u) / 64u;
    if (qtiles > kMaxGridX || ktiles > kMaxGridY) return bad(fn, "grid exceeds CUDA limits");

    const uint64_t T = num_tokens;
    if (!holds(q_idx_bf16, T * idx_n_heads * idx_head_dim * 2u) || !holds(w_idx_bf16, T * idx_n_heads * 2u) ||
        !holds(tok_slot_i32, T * 4u) || !holds(tok_pos_i32, T * 4u) ||
        !holds(scores_scratch_f32, T * scores_stride * 4u)) {
        return bad(fn, "views too small");
    }
    const uint64_t slot_bytes = uint64_t(max_pages_per_slot) * 4u;
    const uint32_t num_slots =
        page_table_i32.valid() ? static_cast<uint32_t>(page_table_i32.size / slot_bytes) : 0u;
    uint32_t num_pages = 0u;
    if (fp8) {
        if (idx_k_slab.valid() && idx_k_scale_f32.valid()) {
            const uint64_t p_d = idx_k_slab.size / (uint64_t(page_tokens) * idx_head_dim);
            const uint64_t p_s = idx_k_scale_f32.size / (uint64_t(page_tokens) * 4u);
            num_pages          = static_cast<uint32_t>(std::min(p_d, p_s));
        }
    } else if (idx_k_slab.valid()) {
        num_pages = static_cast<uint32_t>(idx_k_slab.size / (uint64_t(page_tokens) * idx_head_dim * 2u));
    }
    if (num_slots == 0u || num_pages == 0u) return bad(fn, "page table / idx_k_slab smaller than one slot / page");
    if (!aligned(q_idx_bf16, 2u) || !aligned(w_idx_bf16, 2u) || !aligned(idx_k_slab, fp8 ? 8u : 16u) ||
        !aligned(page_table_i32, 4u) || !aligned(tok_slot_i32, 4u) || !aligned(tok_pos_i32, 4u) ||
        !aligned(scores_scratch_f32, 4u) || (fp8 && !aligned(idx_k_scale_f32, 4u))) {
        return bad(fn, "alignment (idx_k_slab 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }

    const cudaStream_t st          = native_stream(stream);
    const dim3         grid(static_cast<uint32_t>(qtiles), static_cast<uint32_t>(ktiles));
    const uint32_t     q_aligned16 = aligned(q_idx_bf16, 8u) ? 1u : 0u;
    if (fp8) {
        nc_dsa_idx_scores_mma_kernel<true><<<grid, dim3(128u), 0, st>>>(
            q_idx_bf16.dev_ptr<const uint16_t>(), w_idx_bf16.dev_ptr<const uint16_t>(),
            idx_k_slab.dev_ptr<const void>(), idx_k_scale_f32.dev_ptr<const float>(),
            page_table_i32.dev_ptr<const int32_t>(), tok_slot_i32.dev_ptr<const int32_t>(),
            tok_pos_i32.dev_ptr<const int32_t>(), scores_scratch_f32.dev_ptr<float>(), scores_stride, num_tokens,
            max_pages_per_slot, page_tokens, topk, weights_scale, num_pages, num_slots, q_aligned16);
    } else {
        nc_dsa_idx_scores_mma_kernel<false><<<grid, dim3(128u), 0, st>>>(
            q_idx_bf16.dev_ptr<const uint16_t>(), w_idx_bf16.dev_ptr<const uint16_t>(),
            idx_k_slab.dev_ptr<const void>(), nullptr, page_table_i32.dev_ptr<const int32_t>(),
            tok_slot_i32.dev_ptr<const int32_t>(), tok_pos_i32.dev_ptr<const int32_t>(),
            scores_scratch_f32.dev_ptr<float>(), scores_stride, num_tokens, max_pages_per_slot, page_tokens, topk,
            weights_scale, num_pages, num_slots, q_aligned16);
    }
    return cuda_err(cudaGetLastError(), fn);
}

} // namespace stator::nemochonk
