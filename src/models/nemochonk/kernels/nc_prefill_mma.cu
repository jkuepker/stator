// src/models/nemochonk/kernels/nc_prefill_mma.cu — NemoChonk (`nc_*`) expert-grouped MXFP4 Shortcut Latent MoE
// prefill on NVIDIA Blackwell `sm_121a` warp-level BF16 MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: `--use_fast_math`):
//   * ZERO `tcgen05` / TMEM instructions (`sm_121a` has none; warp-level `mma.sync` + shared memory only).
//   * `STACK:0 LOCAL:0` across every kernel (all register arrays indexed strictly by compile-time unrolled indices).
//   * Self-contained (zero cross-TU device link dependencies): on-device 512-thread bucketing + tile table +
//     stage-1 BF16 MMA + stage-2 BF16 MMA + k-ascending non-ftz FP32 reduce.
//   * `inter` (stage-1 output) and `part` (stage-2 output) are BF16 (IEEE RNE).
//
// Tiling (both stages):
//   * Tile = (expert e, up to BM = 128 consecutive pairs of e) x (BN = 128 output cols), BK = 32 (one MXFP4 block).
//   * 256 threads = 8 warps arranged as 4 (M) x 2 (N): each warp owns 32 pair rows x 64 output cols (2 x 8 m16n8 tiles,
//     64 FP32 accumulators/thread -> ~96 regs <= 128 -> 2 CTAs/SM, STACK:0 LOCAL:0).
//   * 2-stage SMEM pipeline, one barrier per k-step: A (BF16) arrives by 2 x cp.async (16 B each); B is read as raw
//     MXFP4 (uint2 = 16 weights + 1 UE8M0 byte per thread) one step ahead in registers and expanded EXACTLY to BF16
//     with integer byte permutes. Fragments are loaded with `ldmatrix.x4`.
//   * SMEM: 2 x (A [128 x 40] + B [128 x 40] uint16) = 40 KiB (+ 512 B spair -> 2 CTAs/SM on sm_121a).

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

inline constexpr uint32_t kBM  = kNcMoeTileM; // 128 pair rows per tile (eliminates 2x-3x expert re-reads at R=2K..4K)
inline constexpr uint32_t kBN  = 128u;        // output cols per block (2 N-warps x 64)
inline constexpr uint32_t kBK  = 32u;         // K slice per step = exactly 1 MXFP4 block
inline constexpr uint32_t kLDS = kBK + 8u;    // 40 uint16 = 80 B/row (16 B aligned, bank-conflict-free ldmatrix)

inline constexpr uint32_t kSaElems = kBM * kLDS;
inline constexpr uint32_t kSbElems = kBN * kLDS;
inline constexpr uint32_t kStage   = kSaElems + kSbElems; // uint16 per pipeline stage: A then B
inline constexpr uint32_t kStages  = 2u;
static_assert(kStages * kStage * 2u <= 48u * 1024u, "static SMEM limit");
static_assert(kBM * (kBK / 8u) == 2u * kMmaThreads, "two 16 B A chunks per thread");
static_assert(kBN * 2u == kMmaThreads, "one 8 B packed-weight half-block per thread");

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

// 4 packed E2M1 nibbles (low 16 bits of `h`) x 2^(u8 - 127) -> 4 BF16 in two words; requires u8 in [2, 252], where
// every non-zero product is a normal BF16, so scaling is an exact integer add on the exponent field. Zeros keep sign.
__device__ __forceinline__ uint2 nc_e2m1x4_bf16(uint32_t h, uint32_t delta) {
    const uint32_t sel = h & 0x7777u;                                // 4 magnitudes
    const uint32_t lo  = __byte_perm(0xC0800000u, 0xC0804000u, sel); // BF16 low bytes of {0,.5,1,1.5,2,3,4,6}
    const uint32_t hi  = __byte_perm(0x3F3F3F00u, 0x40404040u, sel); // BF16 high bytes
    uint32_t       v0  = __byte_perm(lo, hi, 0x5140u);
    uint32_t       v1  = __byte_perm(lo, hi, 0x7362u);
    v0 += (((v0 + 0x7FFF7FFFu) >> 15) & 0x00010001u) * delta; // add delta to non-zero lanes only
    v1 += (((v1 + 0x7FFF7FFFu) >> 15) & 0x00010001u) * delta;
    v0 |= ((h << 12) & 0x00008000u) | ((h << 24) & 0x80000000u);
    v1 |= ((h << 4) & 0x00008000u) | ((h << 16) & 0x80000000u);
    return make_uint2(v0, v1);
}

// Exact generic path for one byte (any UE8M0 byte: 0, subnormal products, 255 -> inf / NaN).
__device__ __forceinline__ uint32_t nc_e2m1x2_bf16_slow(uint32_t byte, float sc) {
    const uint32_t a = nc_f2bf16(nc_mul_rn(nc_e2m1(byte & 15u), sc));
    const uint32_t b = nc_f2bf16(nc_mul_rn(nc_e2m1((byte >> 4) & 15u), sc));
    return a | (b << 16);
}

// 8 packed E2M1 nibbles x UE8M0 scale byte -> 8 BF16 packed in uint4.
__device__ __forceinline__ uint4 nc_dequant8_e2m1_bf16(uint32_t w, uint32_t u8) {
    if (u8 - 2u <= 250u) {
        const uint32_t delta = (u8 - 127u) * 128u; // mod 2^32
        const uint2    a     = nc_e2m1x4_bf16(w & 0xFFFFu, delta);
        const uint2    b     = nc_e2m1x4_bf16(w >> 16, delta);
        return make_uint4(a.x, a.y, b.x, b.y);
    }
    const float sc = nc_ue8m0(u8);
    return make_uint4(nc_e2m1x2_bf16_slow(w, sc), nc_e2m1x2_bf16_slow(w >> 8, sc), nc_e2m1x2_bf16_slow(w >> 16, sc),
                      nc_e2m1x2_bf16_slow(w >> 24, sc));
}

// One 8 B packed chunk (16 weights = half of one MXFP4 block) -> 16 BF16 at `dst` (16 B aligned shared memory).
__device__ __forceinline__ void nc_dequant16_store(uint16_t* dst, const uint2& w, uint32_t u8) {
    *reinterpret_cast<uint4*>(dst)      = nc_dequant8_e2m1_bf16(w.x, u8);
    *reinterpret_cast<uint4*>(dst + 8u) = nc_dequant8_e2m1_bf16(w.y, u8);
}

__device__ __forceinline__ float nc_clamped_relu2(float v, float c) {
    const float y = fmaxf(0.0f, c * tanhf(v / c));
    return y * y;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Warp-level m16n8k16 BF16 Tensor Core MMA (sm_80+ incl. sm_121a; ZERO tcgen05/TMEM).
__device__ __forceinline__ void nc_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void nc_ldsm4(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}
// 16 B cp.async with zero fill (src_bytes = 0 reads nothing and writes 16 zero bytes).
__device__ __forceinline__ void nc_cp16(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void nc_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void nc_cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// Shared stage-1 / stage-2 tile GEMM: acc += A[spair[0..128) / a_div, 0..K) @ W[e][n0 .. n0 + 128, 0..K)^T.
// A = BF16 [*, K]; W = MXFP4 [E, N, K / 2] + UE8M0 [E, N, K / 32]; K % 32 == 0. All 256 threads of the block call it.
__device__ __forceinline__ void nc_grouped_tile_mma(uint16_t* smem, const uint32_t* spair, const uint16_t* a_base,
                                                    uint32_t a_div, const uint8_t* w, const uint8_t* ws, uint32_t e,
                                                    uint32_t n0, uint32_t N, uint32_t K, float (&acc)[2][8][4]) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm   = warp & 3u;  // 0..3 -> 32 pair rows (2 x m16)
    const uint32_t wn   = warp >> 2u; // 0..1 -> 64 output cols (8 x n8)

    // A producer: each thread loads two 16 B chunks (8 BF16 each): rows arow0 (0..63) and arow1 (64..127).
    const uint32_t  arow0    = tid >> 2;
    const uint32_t  arow1    = arow0 + 64u;
    const uint32_t  ach      = tid & 3u;
    const uint32_t  ap0      = spair[arow0];
    const uint32_t  ap1      = spair[arow1];
    const bool      a_ok0    = ap0 != kNoIdx;
    const bool      a_ok1    = ap1 != kNoIdx;
    const uint16_t* a_src0   = a_ok0 ? (a_base + uint64_t(ap0 / a_div) * K + ach * 8u) : a_base;
    const uint16_t* a_src1   = a_ok1 ? (a_base + uint64_t(ap1 / a_div) * K + ach * 8u) : a_base;
    const uint32_t  a_bytes0 = a_ok0 ? 16u : 0u;
    const uint32_t  a_bytes1 = a_ok1 ? 16u : 0u;
    const uint32_t  a_step0  = a_ok0 ? kBK : 0u;
    const uint32_t  a_step1  = a_ok1 ? kBK : 0u;

    // B producer: each thread loads 8 packed bytes (16 weights = half `half` of 32-weight MXFP4 block) of row `brow`.
    const uint32_t brow = tid >> 1;
    const uint32_t half = tid & 1u;
    const uint64_t wrow = uint64_t(e) * N + n0 + brow;
    const uint2*   wp   = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + half; // stride 2 x uint2 per k-step
    const uint8_t* sp   = ws + wrow * (K / 32u);                                      // stride 1 byte per k-step

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t a_dst0 = (arow0 * kLDS + ach * 8u) * 2u;         // bytes within a stage
    const uint32_t a_dst1 = (arow1 * kLDS + ach * 8u) * 2u;         // bytes within a stage
    const uint32_t b_dst  = kSaElems + brow * kLDS + half * 16u;    // uint16 within a stage

    // ldmatrix row addresses (bytes within a stage, k-subtile 0). q = matrix index, r = row within the 8 x 8.
    const uint32_t q     = lane >> 3;
    const uint32_t r     = lane & 7u;
    const uint32_t a_ld0 = ((wm * 32u + (q & 1u) * 8u + r) * kLDS + (q >> 1) * 8u) * 2u;
    const uint32_t a_ld1 = a_ld0 + 16u * kLDS * 2u;
    const uint32_t b_ld  = (kSaElems + (wn * 64u + (q >> 1) * 8u + r) * kLDS + (q & 1u) * 8u) * 2u;

    const uint32_t nk = K / kBK;

    // Prologue: k-step 0 -> stage 0; raw weights of k-step 1 stay in registers.
    nc_cp16(s_base + a_dst0, a_src0, a_bytes0);
    nc_cp16(s_base + a_dst1, a_src1, a_bytes1);
    nc_cp_commit();
    uint2    rw = __ldg(wp);
    uint32_t rs = __ldg(sp);
    nc_dequant16_store(smem + b_dst, rw, rs);
    if (nk > 1u) {
        rw = __ldg(wp + 2u);
        rs = __ldg(sp + 1u);
    }

    for (uint32_t kt = 0u; kt < nk; ++kt) {
        const uint32_t cur = (kt & 1u) * kStage;        // uint16 offset of the stage consumed now
        const uint32_t nxt = ((kt + 1u) & 1u) * kStage; // stage being refilled (retired by this barrier)
        nc_cp_wait_all();
        __syncthreads();

        if (kt + 1u < nk) {
            const uint32_t kn = kt + 1u;
            nc_cp16(s_base + nxt * 2u + a_dst0, a_src0 + uint64_t(kn) * a_step0, a_bytes0);
            nc_cp16(s_base + nxt * 2u + a_dst1, a_src1 + uint64_t(kn) * a_step1, a_bytes1);
            nc_cp_commit();
            nc_dequant16_store(smem + nxt + b_dst, rw, rs);
            if (kn + 1u < nk) {
                rw = __ldg(wp + uint64_t(kn + 1u) * 2u);
                rs = __ldg(sp + uint64_t(kn + 1u));
            }
        }

        const uint32_t s_cur = s_base + cur * 2u;
#pragma unroll
        for (uint32_t ks = 0u; ks < kBK / 16u; ++ks) {
            uint32_t af0[4], af1[4];
            nc_ldsm4(s_cur + a_ld0 + ks * 32u, af0);
            nc_ldsm4(s_cur + a_ld1 + ks * 32u, af1);
#pragma unroll
            for (uint32_t np = 0u; np < 4u; ++np) {
                uint32_t bf[4];
                nc_ldsm4(s_cur + b_ld + ks * 32u + np * 16u * kLDS * 2u, bf);
                nc_mma_bf16_16816(acc[0][np * 2u],      af0, bf[0], bf[1]);
                nc_mma_bf16_16816(acc[0][np * 2u + 1u], af0, bf[2], bf[3]);
                nc_mma_bf16_16816(acc[1][np * 2u],      af1, bf[0], bf[1]);
                nc_mma_bf16_16816(acc[1][np * 2u + 1u], af1, bf[2], bf[3]);
            }
        }
    }
}
#endif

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
// 2. Stage 1 Grouped BF16 MMA: inter[p, n] = bf16(clamped_relu2(x[p / topk] @ W1[e][n]^T, clamp_scale)).
//    Grid: (N1 / 128, max_tiles), Block: 256 threads = 2(M) x 4(N) warps.
// =====================================================================================================================
__launch_bounds__(kMmaThreads, 2)
__global__ void nc_moe_grouped_s1_mma_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w1,
                                             const uint8_t* __restrict__ s1, const uint32_t* __restrict__ cnt,
                                             const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
                                             const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
                                             uint16_t* __restrict__ inter, uint32_t topk, uint32_t K1, uint32_t N1,
                                             float clamp_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t smem[kStages * kStage];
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

    float acc[2][8][4];
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) acc[mi][nt][i] = 0.0f;
        }
    }
    nc_grouped_tile_mma(smem, spair, x, topk, w1, s1, e, n0, N1, K1, acc);

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 3u;
    const uint32_t wn   = warp >> 2u;
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t r0 = wm * 32u + mi * 16u + (lane >> 2);
        const uint32_t p0 = spair[r0];
        const uint32_t p1 = spair[r0 + 8u];
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const uint32_t n = n0 + wn * 64u + nt * 8u + (lane & 3u) * 2u;
            if (p0 != kNoIdx) {
                const uint32_t v0 = nc_f2bf16(nc_clamped_relu2(acc[mi][nt][0], clamp_scale));
                const uint32_t v1 = nc_f2bf16(nc_clamped_relu2(acc[mi][nt][1], clamp_scale));
                *reinterpret_cast<uint32_t*>(inter + uint64_t(p0) * N1 + n) = v0 | (v1 << 16);
            }
            if (p1 != kNoIdx) {
                const uint32_t v0 = nc_f2bf16(nc_clamped_relu2(acc[mi][nt][2], clamp_scale));
                const uint32_t v1 = nc_f2bf16(nc_clamped_relu2(acc[mi][nt][3], clamp_scale));
                *reinterpret_cast<uint32_t*>(inter + uint64_t(p1) * N1 + n) = v0 | (v1 << 16);
            }
        }
    }
#else
    (void)x, (void)w1, (void)s1, (void)cnt, (void)offs, (void)sorted, (void)tiles, (void)scal, (void)inter;
#if defined(__CUDA_ARCH__)
    __trap(); // needs ldmatrix / cp.async / BF16 MMA (sm_80+)
#endif
#endif
}

// =====================================================================================================================
// 3. Stage 2 Grouped BF16 MMA: part[p, j] = bf16(inter[p] @ W2[e][j]^T).
//    Grid: (N2 / 128, max_tiles), Block: 256 threads = 2(M) x 4(N) warps.
// =====================================================================================================================
__launch_bounds__(kMmaThreads, 2)
__global__ void nc_moe_grouped_s2_mma_kernel(const uint16_t* __restrict__ inter, const uint8_t* __restrict__ w2,
                                             const uint8_t* __restrict__ s2, const uint32_t* __restrict__ cnt,
                                             const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
                                             const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
                                             uint16_t* __restrict__ part, uint32_t N2, uint32_t K2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t smem[kStages * kStage];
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

    float acc[2][8][4];
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) acc[mi][nt][i] = 0.0f;
        }
    }
    nc_grouped_tile_mma(smem, spair, inter, 1u, w2, s2, e, n0, N2, K2, acc);

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 3u;
    const uint32_t wn   = warp >> 2u;
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t r0 = wm * 32u + mi * 16u + (lane >> 2);
        const uint32_t p0 = spair[r0];
        const uint32_t p1 = spair[r0 + 8u];
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const uint32_t n = n0 + wn * 64u + nt * 8u + (lane & 3u) * 2u;
            if (p0 != kNoIdx) {
                const uint32_t v0 = nc_f2bf16(acc[mi][nt][0]);
                const uint32_t v1 = nc_f2bf16(acc[mi][nt][1]);
                *reinterpret_cast<uint32_t*>(part + uint64_t(p0) * N2 + n) = v0 | (v1 << 16);
            }
            if (p1 != kNoIdx) {
                const uint32_t v0 = nc_f2bf16(acc[mi][nt][2]);
                const uint32_t v1 = nc_f2bf16(acc[mi][nt][3]);
                *reinterpret_cast<uint32_t*>(part + uint64_t(p1) * N2 + n) = v0 | (v1 << 16);
            }
        }
    }
#else
    (void)inter, (void)w2, (void)s2, (void)cnt, (void)offs, (void)sorted, (void)tiles, (void)scal, (void)part;
#if defined(__CUDA_ARCH__)
    __trap(); // needs ldmatrix / cp.async / BF16 MMA (sm_80+)
#endif
#endif
}

// =====================================================================================================================
// 4. Local k-ascending reduce of BF16 partials (non-ftz IEEE RN FP32 accumulation, BF16 output).
// =====================================================================================================================
__launch_bounds__(kRedThreads)
__global__ void nc_moe_grouped_reduce_kernel(const uint16_t* __restrict__ part, const int32_t* __restrict__ ids,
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
        const float v = __uint_as_float(uint32_t(part[uint64_t(p) * k_in + j]) << 16);
        acc           = nc_add_rn(acc, nc_mul_rn(wts[p], v));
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
    uint16_t* inter    = reinterpret_cast<uint16_t*>(take(P * N * 2u));
    uint16_t* part     = reinterpret_cast<uint16_t*>(take(P * K * 2u));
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
