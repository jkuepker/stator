// src/models/nemochonk/kernels/nc_prefill_mma.cu — NemoChonk (`nc_*`) expert-grouped MXFP4 Shortcut Latent MoE
// prefill on NVIDIA Blackwell `sm_121a` warp-level BF16 MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: `--use_fast_math`):
//   * ZERO `tcgen05` / TMEM instructions (`sm_121a` has none; warp-level `mma.sync` + shared memory only).
//   * `STACK:0 LOCAL:0` across every kernel (all register arrays indexed strictly by compile-time unrolled indices).
//   * Self-contained (zero cross-TU device link dependencies): on-device 512-thread bucketing + tile table +
//     stage-1 BF16 MMA + stage-2 exact hi+lo BF16-split MMA + k-ascending non-ftz FP32 reduce.
//
// Tiling (both stages):
//   * Tile = (expert e, up to BM = 32 consecutive pairs of e) x (BN = 128 output cols), BK = 32 (one MXFP4 block!).
//   * 256 threads = 8 warps arranged as 2 (M) x 4 (N): each warp owns 16 pair rows x 32 output cols (1 x 4 m16n8 tiles,
//     16 FP32 accumulators/thread).
//   * Weights: each MXFP4 block (32 E2M1 nibbles + 1 UE8M0 scale byte) is read ONCE per 32-pair tile and dequantized
//     EXACTLY to BF16 (E2M1 has <= 2 significant bits; UE8M0 is a power of two -> exact in BF16) into shared `sb`.
//   * Stage 1: A = BF16 x[tok, :] -> `sa[32 x 40]` (2.5 KiB), B = W1 -> `sb[128 x 40]` (10 KiB) => 12.6 KiB smem.
//   * Stage 2: A = F32 inter[pair, :] split into `hi = bf16_rne(x)` and `lo = bf16_rne(x - hi)` (~16 mantissa bits)
//     -> `sa_hi[32 x 40]` + `sa_lo[32 x 40]` + `sb[128 x 40]` => 15.1 KiB smem.

#include "nc_dsa_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace stator::nemochonk {
namespace {

inline constexpr uint32_t kWarp     = 32u;
inline constexpr unsigned kFullMask = 0xFFFFFFFFu;
inline constexpr uint32_t kNoIdx    = 0xFFFFFFFFu;

inline constexpr uint32_t kBkThreads  = 512u;
inline constexpr uint32_t kBkWarps    = kBkThreads / kWarp; // 16
inline constexpr uint32_t kMmaThreads = 256u;
inline constexpr uint32_t kRedThreads = 256u;

inline constexpr uint32_t kBM  = kNcMoeTileM; // 32 pair rows per tile
inline constexpr uint32_t kBN  = 128u;        // output cols per block (4 N-warps x 32)
inline constexpr uint32_t kBK  = 32u;         // K slice per step = exactly 1 MXFP4 block
inline constexpr uint32_t kLDS = kBK + 8u;    // 40 uint16 = 80 B/row (16 B aligned, bank-conflict-free)

inline constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;
inline constexpr uint64_t kMaxGridY = 65535u;

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
__device__ __forceinline__ uint32_t nc_lane() {
    return threadIdx.x & (kWarp - 1u);
}

__device__ __forceinline__ uint32_t nc_warp_incl_scan(uint32_t v) {
    const uint32_t lane = nc_lane();
#pragma unroll
    for (uint32_t d = 1u; d < kWarp; d <<= 1u) {
        const uint32_t o = __shfl_up_sync(kFullMask, v, d);
        if (lane >= d) v += o;
    }
    return v;
}

// Non-ftz IEEE RN ops (immune to `--use_fast_math` / `--ftz=true`).
__device__ __forceinline__ float nc_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float nc_sub_rn(float a, float b) {
    float d;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float nc_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ uint16_t nc_f2bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);                   // IEEE RNE
}

__device__ __forceinline__ uint32_t nc_ld32(const uint16_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// OCP E2M1 nibble -> F32 (register-only, exact on all 16 codes including -0.0f).
__device__ __forceinline__ float nc_e2m1(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t bits = (mag >= 2u) ? ((mag + 252u) << 22) : ((mag == 1u) ? 0x3F000000u : 0u);
    return __uint_as_float(bits | ((nib & 8u) << 28));
}

// Literal UE8M0 scale: u8=0 -> 0.0f, u8=255 -> +inf.
__device__ __forceinline__ float nc_ue8m0(uint32_t u8) {
    return __uint_as_float(u8 << 23);
}

// 8 packed E2M1 nibbles (one uint32 word) x UE8M0 scale -> 8 BF16 packed in uint4.
// Uses non-ftz `nc_mul_rn` + `nc_f2bf16` so subnormals, u8=0 (0.0f), and u8=255 (+inf / 0*inf=NaN) stay exact.
__device__ __forceinline__ uint4 nc_dequant8_e2m1_bf16(uint32_t w, float sc) {
    const uint32_t b0 = nc_f2bf16(nc_mul_rn(nc_e2m1(w & 15u), sc));
    const uint32_t b1 = nc_f2bf16(nc_mul_rn(nc_e2m1((w >> 4) & 15u), sc));
    const uint32_t b2 = nc_f2bf16(nc_mul_rn(nc_e2m1((w >> 8) & 15u), sc));
    const uint32_t b3 = nc_f2bf16(nc_mul_rn(nc_e2m1((w >> 12) & 15u), sc));
    const uint32_t b4 = nc_f2bf16(nc_mul_rn(nc_e2m1((w >> 16) & 15u), sc));
    const uint32_t b5 = nc_f2bf16(nc_mul_rn(nc_e2m1((w >> 20) & 15u), sc));
    const uint32_t b6 = nc_f2bf16(nc_mul_rn(nc_e2m1((w >> 24) & 15u), sc));
    const uint32_t b7 = nc_f2bf16(nc_mul_rn(nc_e2m1(w >> 28), sc));
    return make_uint4(b0 | (b1 << 16), b2 | (b3 << 16), b4 | (b5 << 16), b6 | (b7 << 16));
}

// Split one F32 into exact hi + lo BF16 pair (hi = bf16_rne(f); lo = bf16_rne(f - hi) if finite, else 0).
__device__ __forceinline__ void nc_split1(float f, uint32_t& h, uint32_t& l) {
    const uint16_t hb = nc_f2bf16(f);
    h                 = static_cast<uint32_t>(hb);
    if ((hb & 0x7FFFu) >= 0x7F80u) {
        l = 0u; // non-finite hi (+inf/-inf/NaN): keep lo = 0 so inf + (inf - inf) never turns into NaN
    } else {
        const float hf = __uint_as_float(h << 16);
        l              = static_cast<uint32_t>(nc_f2bf16(nc_sub_rn(f, hf)));
    }
}

// 8 F32 (two float4) -> hi (uint4) + lo (uint4) BF16 pairs.
__device__ __forceinline__ void nc_split8(const float4& p, const float4& q, uint4& hi, uint4& lo) {
    uint32_t h0, l0, h1, l1, h2, l2, h3, l3, h4, l4, h5, l5, h6, l6, h7, l7;
    nc_split1(p.x, h0, l0);
    nc_split1(p.y, h1, l1);
    nc_split1(p.z, h2, l2);
    nc_split1(p.w, h3, l3);
    nc_split1(q.x, h4, l4);
    nc_split1(q.y, h5, l5);
    nc_split1(q.z, h6, l6);
    nc_split1(q.w, h7, l7);
    hi = make_uint4(h0 | (h1 << 16), h2 | (h3 << 16), h4 | (h5 << 16), h6 | (h7 << 16));
    lo = make_uint4(l0 | (l1 << 16), l2 | (l3 << 16), l4 | (l5 << 16), l6 | (l7 << 16));
}

__device__ __forceinline__ float nc_clamped_relu2(float v, float c) {
    const float y = fmaxf(0.0f, c * tanhf(v / c));
    return y * y;
}

// Warp-level m16n8k16 BF16 Tensor Core MMA (Ampere/Hopper/Blackwell sm_80+ incl. sm_121a; ZERO tcgen05/TMEM).
__device__ __forceinline__ void nc_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    // Portable warp-shuffle fallback for architectures < sm_80.
    const uint32_t lane = nc_lane();
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t src_a = gid * 4u + kk;
        const uint32_t a0_w  = __shfl_sync(kFullMask, a[0], static_cast<int>(src_a));
        const uint32_t a1_w  = __shfl_sync(kFullMask, a[1], static_cast<int>(src_a));
        const uint32_t a2_w  = __shfl_sync(kFullMask, a[2], static_cast<int>(src_a));
        const uint32_t a3_w  = __shfl_sync(kFullMask, a[3], static_cast<int>(src_a));
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t src_b = (tig * 2u + j) * 4u + kk;
            const uint32_t b0_w  = __shfl_sync(kFullMask, b0, static_cast<int>(src_b));
            const uint32_t b1_w  = __shfl_sync(kFullMask, b1, static_cast<int>(src_b));
            const float    b0l   = __uint_as_float(b0_w << 16);
            const float    b0h   = __uint_as_float(b0_w & 0xFFFF0000u);
            const float    b1l   = __uint_as_float(b1_w << 16);
            const float    b1h   = __uint_as_float(b1_w & 0xFFFF0000u);
            c[j]      = fmaf(__uint_as_float(a0_w << 16), b0l, c[j]);
            c[j]      = fmaf(__uint_as_float(a0_w & 0xFFFF0000u), b0h, c[j]);
            c[j]      = fmaf(__uint_as_float(a2_w << 16), b1l, c[j]);
            c[j]      = fmaf(__uint_as_float(a2_w & 0xFFFF0000u), b1h, c[j]);
            c[2u + j] = fmaf(__uint_as_float(a1_w << 16), b0l, c[2u + j]);
            c[2u + j] = fmaf(__uint_as_float(a1_w & 0xFFFF0000u), b0h, c[2u + j]);
            c[2u + j] = fmaf(__uint_as_float(a3_w << 16), b1l, c[2u + j]);
            c[2u + j] = fmaf(__uint_as_float(a3_w & 0xFFFF0000u), b1h, c[2u + j]);
        }
    }
#endif
}

// =====================================================================================================================
// 1. On-device 512-thread bucketing & tile-table builder (E <= 512, zero host sync, CudaGraph-capturable).
// =====================================================================================================================
__launch_bounds__(kBkThreads)
__global__ void nc_moe_grouped_bucket_kernel(const int32_t* __restrict__ ids, uint32_t P, uint32_t E,
                                             uint32_t* __restrict__ cnt, uint32_t* __restrict__ offs,
                                             uint32_t* __restrict__ scal, uint2* __restrict__ tiles,
                                             uint32_t* __restrict__ pair_pos, uint32_t* __restrict__ sorted) {
    __shared__ uint32_t s_cnt[kBkThreads];
    __shared__ uint32_t s_off[kBkThreads];
    __shared__ uint32_t s_wt[2][kBkWarps];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;

    s_cnt[tid] = 0u;
    __syncthreads();
    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t e = static_cast<uint32_t>(ids[p]); // negative ids wrap to >= E
        pair_pos[p]      = (e < E) ? atomicAdd(&s_cnt[e], 1u) : kNoIdx;
    }
    __syncthreads();

    const uint32_t c  = (tid < E) ? s_cnt[tid] : 0u;
    const uint32_t tc = (c + kBM - 1u) / kBM;
    const uint32_t ic = nc_warp_incl_scan(c);
    const uint32_t it = nc_warp_incl_scan(tc);
    if (lane == kWarp - 1u) {
        s_wt[0][wid] = ic;
        s_wt[1][wid] = it;
    }
    __syncthreads();

    uint32_t bc = 0u, bt = 0u, tot_c = 0u, tot_t = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < kBkWarps; ++w) {
        if (w < wid) {
            bc += s_wt[0][w];
            bt += s_wt[1][w];
        }
        tot_c += s_wt[0][w];
        tot_t += s_wt[1][w];
    }
    const uint32_t ex_c = bc + ic - c;
    const uint32_t ex_t = bt + it - tc;
    s_off[tid]          = ex_c;
    if (tid < E) {
        cnt[tid]  = c;
        offs[tid] = ex_c;
    }
    for (uint32_t j = 0u; j < tc; ++j) tiles[ex_t + j] = make_uint2(tid, j * kBM);
    if (tid == 0u) {
        offs[E] = tot_c;
        scal[0] = tot_c;
        scal[1] = tot_t;
        scal[2] = 0u;
        scal[3] = 0u;
    }
    __syncthreads();

    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t pos = pair_pos[p];
        if (pos != kNoIdx) sorted[s_off[static_cast<uint32_t>(ids[p])] + pos] = p;
    }
}

// =====================================================================================================================
// 2. Stage 1 Grouped BF16 MMA: inter[p, n] = clamped_relu2(x[p / topk] @ W1[e][n]^T, clamp_scale).
//    Grid: (N1 / 128, max_tiles), Block: 256 threads = 2(M) x 4(N) warps.
// =====================================================================================================================
__launch_bounds__(kMmaThreads)
__global__ void nc_moe_grouped_s1_mma_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w1,
                                             const uint8_t* __restrict__ s1, const uint32_t* __restrict__ cnt,
                                             const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
                                             const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
                                             float* __restrict__ inter, uint32_t topk, uint32_t K1, uint32_t N1,
                                             float clamp_scale) {
    __shared__ __align__(16) uint16_t sa[kBM * kLDS];
    __shared__ __align__(16) uint16_t sb[kBN * kLDS];
    __shared__ uint32_t               spair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return; // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= N1) return;

    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rem  = cnt[e] - m0;
    const uint32_t  rows = (rem < kBM) ? rem : kBM;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) spair[tid] = (tid < rows) ? srt[tid] : kNoIdx;
    __syncthreads();

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;  // 0..1 -> 16 pair rows
    const uint32_t wn   = warp >> 1u; // 0..3 -> 32 output cols (4 x n8)
    const uint32_t gid  = lane >> 2;  // 0..7
    const uint32_t tig  = lane & 3u;  // 0..3

    // A loader (threads 0..127 cover 32 rows x 4 chunks of 8 BF16).
    const bool      do_a = tid < (kBM * 4u);
    const uint32_t  arow = tid >> 2;
    const uint32_t  ach  = tid & 3u;
    const uint32_t  ap   = do_a ? spair[arow] : kNoIdx;
    const bool      a_ok = do_a && (ap != kNoIdx);
    const uint16_t* aptr = a_ok ? (x + uint64_t(ap / topk) * K1 + ach * 8u) : nullptr;

    // B loader (256 threads cover 128 rows x 4 chunks of 8 E2M1 = 2 rows/thread: brow0 and brow0 + 64).
    const uint32_t  brow0 = tid >> 2;
    const uint32_t  brow1 = brow0 + 64u;
    const uint32_t  bch   = tid & 3u;
    const uint32_t  nk    = K1 / kBK; // number of 32-element MXFP4 blocks per row
    const uint64_t  wrow0 = uint64_t(e) * N1 + n0 + brow0;
    const uint64_t  wrow1 = uint64_t(e) * N1 + n0 + brow1;
    const uint32_t* wp0   = reinterpret_cast<const uint32_t*>(w1 + wrow0 * (K1 / 2u)) + bch; // stride 4 words per kt
    const uint32_t* wp1   = reinterpret_cast<const uint32_t*>(w1 + wrow1 * (K1 / 2u)) + bch;
    const uint8_t*  sp0   = s1 + wrow0 * nk;                                                 // stride 1 byte per kt
    const uint8_t*  sp1   = s1 + wrow1 * nk;

    float acc[4][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) acc[nt][i] = 0.0f;
    }

    // Register prefetch k-tile 0.
    uint4    ra  = a_ok ? *reinterpret_cast<const uint4*>(aptr) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t rb0 = wp0[0];
    uint32_t rb1 = wp1[0];
    uint32_t rs0 = sp0[0];
    uint32_t rs1 = sp1[0];

    for (uint32_t kt = 0u; kt < nk; ++kt) {
        if (do_a) {
            *reinterpret_cast<uint4*>(&sa[arow * kLDS + ach * 8u]) = ra;
        }
        *reinterpret_cast<uint4*>(&sb[brow0 * kLDS + bch * 8u]) = nc_dequant8_e2m1_bf16(rb0, nc_ue8m0(rs0));
        *reinterpret_cast<uint4*>(&sb[brow1 * kLDS + bch * 8u]) = nc_dequant8_e2m1_bf16(rb1, nc_ue8m0(rs1));
        __syncthreads();

        if (kt + 1u < nk) {
            const uint32_t kn = kt + 1u;
            ra                = a_ok ? *reinterpret_cast<const uint4*>(aptr + kn * kBK) : make_uint4(0u, 0u, 0u, 0u);
            rb0               = wp0[kn * 4u];
            rb1               = wp1[kn * 4u];
            rs0               = sp0[kn];
            rs1               = sp1[kn];
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < kBK / 16u; ++ks) {
            const uint32_t kc = ks * 16u + tig * 2u;
            const uint32_t r  = wm * 16u + gid;
            uint32_t       af[4];
            af[0] = nc_ld32(&sa[r * kLDS + kc]);
            af[1] = nc_ld32(&sa[(r + 8u) * kLDS + kc]);
            af[2] = nc_ld32(&sa[r * kLDS + kc + 8u]);
            af[3] = nc_ld32(&sa[(r + 8u) * kLDS + kc + 8u]);
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c  = wn * 32u + nt * 8u + gid;
                const uint32_t b0 = nc_ld32(&sb[c * kLDS + kc]);
                const uint32_t b1 = nc_ld32(&sb[c * kLDS + kc + 8u]);
                nc_mma_bf16_16816(acc[nt], af, b0, b1);
            }
        }
        if (kt + 1u < nk) __syncthreads();
    }

    const uint32_t r0 = wm * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const uint32_t p0 = spair[r0];
    const uint32_t p1 = spair[r1];
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t n = n0 + wn * 32u + nt * 8u + tig * 2u;
        if (p0 != kNoIdx) {
            *reinterpret_cast<float2*>(inter + uint64_t(p0) * N1 + n) =
                make_float2(nc_clamped_relu2(acc[nt][0], clamp_scale), nc_clamped_relu2(acc[nt][1], clamp_scale));
        }
        if (p1 != kNoIdx) {
            *reinterpret_cast<float2*>(inter + uint64_t(p1) * N1 + n) =
                make_float2(nc_clamped_relu2(acc[nt][2], clamp_scale), nc_clamped_relu2(acc[nt][3], clamp_scale));
        }
    }
}

// =====================================================================================================================
// 3. Stage 2 Grouped BF16 MMA with exact hi+lo BF16 split of F32 `inter`: part[p, j] = inter[p] @ W2[e][j]^T.
//    Grid: (N2 / 128, max_tiles), Block: 256 threads = 2(M) x 4(N) warps.
// =====================================================================================================================
__launch_bounds__(kMmaThreads)
__global__ void nc_moe_grouped_s2_mma_kernel(const float* __restrict__ inter, const uint8_t* __restrict__ w2,
                                             const uint8_t* __restrict__ s2, const uint32_t* __restrict__ cnt,
                                             const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
                                             const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
                                             float* __restrict__ part, uint32_t N2, uint32_t K2) {
    __shared__ __align__(16) uint16_t sa_hi[kBM * kLDS];
    __shared__ __align__(16) uint16_t sa_lo[kBM * kLDS];
    __shared__ __align__(16) uint16_t sb[kBN * kLDS];
    __shared__ uint32_t               spair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return; // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= N2) return;

    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rem  = cnt[e] - m0;
    const uint32_t  rows = (rem < kBM) ? rem : kBM;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) spair[tid] = (tid < rows) ? srt[tid] : kNoIdx;
    __syncthreads();

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;
    const uint32_t wn   = warp >> 1u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const bool     do_a = tid < (kBM * 4u);
    const uint32_t arow = tid >> 2;
    const uint32_t ach  = tid & 3u;
    const uint32_t ap   = do_a ? spair[arow] : kNoIdx;
    const bool     a_ok = do_a && (ap != kNoIdx);
    const float*   aptr = a_ok ? (inter + uint64_t(ap) * K2 + ach * 8u) : nullptr;

    const uint32_t  brow0 = tid >> 2;
    const uint32_t  brow1 = brow0 + 64u;
    const uint32_t  bch   = tid & 3u;
    const uint32_t  nk    = K2 / kBK;
    const uint64_t  wrow0 = uint64_t(e) * N2 + n0 + brow0;
    const uint64_t  wrow1 = uint64_t(e) * N2 + n0 + brow1;
    const uint32_t* wp0   = reinterpret_cast<const uint32_t*>(w2 + wrow0 * (K2 / 2u)) + bch;
    const uint32_t* wp1   = reinterpret_cast<const uint32_t*>(w2 + wrow1 * (K2 / 2u)) + bch;
    const uint8_t*  sp0   = s2 + wrow0 * nk;
    const uint8_t*  sp1   = s2 + wrow1 * nk;

    float acc[4][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) acc[nt][i] = 0.0f;
    }

    float4   ra0 = a_ok ? *reinterpret_cast<const float4*>(aptr) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4   ra1 = a_ok ? *reinterpret_cast<const float4*>(aptr + 4u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint32_t rb0 = wp0[0];
    uint32_t rb1 = wp1[0];
    uint32_t rs0 = sp0[0];
    uint32_t rs1 = sp1[0];

    for (uint32_t kt = 0u; kt < nk; ++kt) {
        if (do_a) {
            uint4 hi, lo;
            nc_split8(ra0, ra1, hi, lo);
            *reinterpret_cast<uint4*>(&sa_hi[arow * kLDS + ach * 8u]) = hi;
            *reinterpret_cast<uint4*>(&sa_lo[arow * kLDS + ach * 8u]) = lo;
        }
        *reinterpret_cast<uint4*>(&sb[brow0 * kLDS + bch * 8u]) = nc_dequant8_e2m1_bf16(rb0, nc_ue8m0(rs0));
        *reinterpret_cast<uint4*>(&sb[brow1 * kLDS + bch * 8u]) = nc_dequant8_e2m1_bf16(rb1, nc_ue8m0(rs1));
        __syncthreads();

        if (kt + 1u < nk) {
            const uint32_t kn = kt + 1u;
            ra0               = a_ok ? *reinterpret_cast<const float4*>(aptr + kn * kBK) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ra1               = a_ok ? *reinterpret_cast<const float4*>(aptr + kn * kBK + 4u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            rb0               = wp0[kn * 4u];
            rb1               = wp1[kn * 4u];
            rs0               = sp0[kn];
            rs1               = sp1[kn];
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < kBK / 16u; ++ks) {
            const uint32_t kc = ks * 16u + tig * 2u;
            const uint32_t r  = wm * 16u + gid;
            uint32_t       af_hi[4], af_lo[4];
            af_hi[0] = nc_ld32(&sa_hi[r * kLDS + kc]);
            af_hi[1] = nc_ld32(&sa_hi[(r + 8u) * kLDS + kc]);
            af_hi[2] = nc_ld32(&sa_hi[r * kLDS + kc + 8u]);
            af_hi[3] = nc_ld32(&sa_hi[(r + 8u) * kLDS + kc + 8u]);
            af_lo[0] = nc_ld32(&sa_lo[r * kLDS + kc]);
            af_lo[1] = nc_ld32(&sa_lo[(r + 8u) * kLDS + kc]);
            af_lo[2] = nc_ld32(&sa_lo[r * kLDS + kc + 8u]);
            af_lo[3] = nc_ld32(&sa_lo[(r + 8u) * kLDS + kc + 8u]);
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c  = wn * 32u + nt * 8u + gid;
                const uint32_t b0 = nc_ld32(&sb[c * kLDS + kc]);
                const uint32_t b1 = nc_ld32(&sb[c * kLDS + kc + 8u]);
                nc_mma_bf16_16816(acc[nt], af_hi, b0, b1);
                nc_mma_bf16_16816(acc[nt], af_lo, b0, b1);
            }
        }
        if (kt + 1u < nk) __syncthreads();
    }

    const uint32_t r0 = wm * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const uint32_t p0 = spair[r0];
    const uint32_t p1 = spair[r1];
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t n = n0 + wn * 32u + nt * 8u + tig * 2u;
        if (p0 != kNoIdx) {
            *reinterpret_cast<float2*>(part + uint64_t(p0) * N2 + n) = make_float2(acc[nt][0], acc[nt][1]);
        }
        if (p1 != kNoIdx) {
            *reinterpret_cast<float2*>(part + uint64_t(p1) * N2 + n) = make_float2(acc[nt][2], acc[nt][3]);
        }
    }
}

// =====================================================================================================================
// 4. Local k-ascending reduce (non-ftz IEEE RN, identical to `nc_mxfp4_moe_reduce_kernel` in `nc_dsa_moe_exact.cu`).
// =====================================================================================================================
__launch_bounds__(kRedThreads)
__global__ void nc_moe_grouped_reduce_kernel(const float* __restrict__ part, const int32_t* __restrict__ ids,
                                             const float* __restrict__ wts, uint16_t* __restrict__ out, uint32_t T,
                                             uint32_t E, uint32_t topk, uint32_t k_in) {
    const uint64_t i = uint64_t(blockIdx.x) * kRedThreads + threadIdx.x;
    if (i >= uint64_t(T) * k_in) return;
    const uint32_t t   = static_cast<uint32_t>(i / k_in);
    const uint32_t j   = static_cast<uint32_t>(i - uint64_t(t) * k_in);
    float          acc = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t p   = t * topk + k;
        const int32_t  eid = ids[p];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
        acc = nc_add_rn(acc, nc_mul_rn(wts[p], part[uint64_t(p) * k_in + j]));
    }
    out[i] = nc_f2bf16(acc);
}

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status nc_cuda(cudaError_t err, const char* op) {
    if (err == cudaSuccess) return Status::Ok();
    const ErrorCode code = (err == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(op) + " failed: " + cudaGetErrorString(err));
}

Status nc_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool nc_aligned(const BufferView& v, uint64_t a) noexcept {
    return (v.dev_addr & (a - 1u)) == 0u;
}

bool nc_holds(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

} // namespace

// =====================================================================================================================
// Public launcher
// =====================================================================================================================
Status nc_mxfp4_moe_forward_grouped(CudaStream& stream, BufferView x_bf16, BufferView w1_packed_u8,
                                    BufferView w1_scale_u8, BufferView w2_packed_u8, BufferView w2_scale_u8,
                                    BufferView topk_ids_i32, BufferView topk_weights_f32, BufferView workspace_u8,
                                    BufferView out_bf16, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                    uint32_t k_in, uint32_t n_inter_local, float clamp_scale) {
    constexpr const char* fn = "nc_mxfp4_moe_forward_grouped";
    if (num_tokens == 0u) return Status::Ok();
    if (topk == 0u) return nc_bad(fn, "topk must be > 0");
    if (!nc_mxfp4_moe_grouped_supported(num_experts, k_in, n_inter_local)) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string(fn) + ": needs 1 <= E <= 512 and k_in, n_inter_local multiples of 128 <= 4096");
    }
    if (!(clamp_scale > 0.0f) || !std::isfinite(clamp_scale)) return nc_bad(fn, "clamp_scale must be finite > 0");
    const uint64_t T = num_tokens;
    const uint64_t P = T * topk;
    if (P > 0x7FFFFFFFull) return nc_bad(fn, "num_tokens * topk overflows");
    const uint64_t max_tiles = nc_mxfp4_moe_grouped_max_tiles(P, num_experts);
    if (max_tiles > kMaxGridY) return nc_bad(fn, "too many tiles for grid.y (num_tokens * topk too large)");
    const uint64_t E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_u8,
                  nc_mxfp4_moe_grouped_workspace_bytes(num_tokens, topk, n_inter_local, k_in, num_experts)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 16u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(w1_scale_u8, 4u) || !nc_aligned(w2_scale_u8, 4u) || !nc_aligned(topk_ids_i32, 4u) ||
        !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_u8, 256u) || !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x / packed weights 16 B, scales / ids 4 B, workspace 256 B) required");
    }

    // Carve 256 B-aligned regions matching `nc_mxfp4_moe_grouped_workspace_bytes`:
    //   inter | part | sorted | pair_pos | cnt | offs | scal | tiles
    uint8_t* base = workspace_u8.dev_ptr<uint8_t>();
    auto     take = [&](uint64_t bytes) {
        uint8_t* p = base;
        base += nc_moe_align256(bytes);
        return p;
    };
    float*    inter    = reinterpret_cast<float*>(take(P * N * 4u));
    float*    part     = reinterpret_cast<float*>(take(P * K * 4u));
    uint32_t* sorted   = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* pair_pos = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* cnt      = reinterpret_cast<uint32_t*>(take(E * 4u));
    uint32_t* offs     = reinterpret_cast<uint32_t*>(take((E + 1u) * 4u));
    uint32_t* scal     = reinterpret_cast<uint32_t*>(take(16u));
    uint2*    tiles    = reinterpret_cast<uint2*>(take(max_tiles * 8u));

    const cudaStream_t st = static_cast<cudaStream_t>(stream.raw_stream());

    nc_moe_grouped_bucket_kernel<<<dim3(1), dim3(kBkThreads), 0, st>>>(
        topk_ids_i32.dev_ptr<const int32_t>(), static_cast<uint32_t>(P), num_experts, cnt, offs, scal, tiles, pair_pos,
        sorted);
    Status s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(bucket)");
    if (!s.ok()) return s;

    nc_moe_grouped_s1_mma_kernel<<<dim3(n_inter_local / kBN, static_cast<uint32_t>(max_tiles)), dim3(kMmaThreads), 0,
                                   st>>>(
        x_bf16.dev_ptr<const uint16_t>(), w1_packed_u8.dev_ptr<const uint8_t>(), w1_scale_u8.dev_ptr<const uint8_t>(),
        cnt, offs, sorted, tiles, scal, inter, topk, k_in, n_inter_local, clamp_scale);
    s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage1)");
    if (!s.ok()) return s;

    nc_moe_grouped_s2_mma_kernel<<<dim3(k_in / kBN, static_cast<uint32_t>(max_tiles)), dim3(kMmaThreads), 0, st>>>(
        inter, w2_packed_u8.dev_ptr<const uint8_t>(), w2_scale_u8.dev_ptr<const uint8_t>(), cnt, offs, sorted, tiles,
        scal, part, k_in, n_inter_local);
    s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage2)");
    if (!s.ok()) return s;

    const uint64_t n_out  = T * K;
    const uint64_t blocks = (n_out + kRedThreads - 1u) / kRedThreads;
    if (blocks > kMaxGridX) return nc_bad(fn, "reduce grid too large");
    nc_moe_grouped_reduce_kernel<<<dim3(static_cast<uint32_t>(blocks)), dim3(kRedThreads), 0, st>>>(
        part, topk_ids_i32.dev_ptr<const int32_t>(), topk_weights_f32.dev_ptr<const float>(),
        out_bf16.dev_ptr<uint16_t>(), num_tokens, num_experts, topk, k_in);
    return nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(reduce)");
}

} // namespace stator::nemochonk
