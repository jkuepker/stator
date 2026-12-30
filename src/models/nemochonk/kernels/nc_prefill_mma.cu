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
#include "nc_fp8_trunk_mma.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
// =====================================================================================================================
// Native Blackwell sm_120a / sm_121a block-scaled `mxf8f6f4` (`e4m3 x e2m1`, `m16n8k32`, `UE8M0`) grouped MoE MMA
// (ZERO tcgen05 / TMEM; warp-level `mma.sync` + `ldmatrix` + 2-stage register-prefetched SMEM ring; STACK:0 LOCAL:0).
// =====================================================================================================================
struct __align__(16) NcMxf8Stage {
    uint16_t a[kBM][24];  // 128 x 48 B = 6,144 B (32 E4M3 bytes + 16 B bank-conflict pad per row)
    uint16_t b[kBN][24];  // 128 x 48 B = 6,144 B (32 8-bit E2M1 [5:2] container bytes + 16 B pad per row)
    uint8_t  sa[kBM];     // 128 B per-row UE8M0 scales
    uint8_t  sb[kBN];     // 128 B per-col UE8M0 scales
};
static_assert(sizeof(NcMxf8Stage) == 12544u && (sizeof(NcMxf8Stage) % 16u) == 0u, "16 B aligned NcMxf8Stage");
static_assert(2u * sizeof(NcMxf8Stage) + kBM * 4u <= 48u * 1024u, "fits 48 KiB static SMEM (>= 2 CTAs/SM)");

__device__ __forceinline__ void nc_mma_mxf8f4_16832(float* d, const uint32_t* a, uint32_t b0, uint32_t b1,
                                                    uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// Unpack 8 packed E2M1 nibbles (low nibble = even k, high nibble = odd k) into 8 bytes with each nibble at bits [5:2].
__device__ __forceinline__ uint2 nc_unpack8_e2m1_mxf8f6f4(uint32_t w) {
    const uint32_t ev = (w & 0x0F0F0F0Fu) << 2;
    const uint32_t od = (w >> 2) & 0x3C3C3C3Cu;
    return make_uint2(__byte_perm(ev, od, 0x5140u), __byte_perm(ev, od, 0x7362u));
}

__device__ __forceinline__ uint4 nc_unpack16_e2m1_mxf8f6f4(const uint2& w, uint32_t u8) {
    if (u8 == 0u) return make_uint4(0u, 0u, 0u, 0u);
    const uint2 a = nc_unpack8_e2m1_mxf8f6f4(w.x);
    const uint2 b = nc_unpack8_e2m1_mxf8f6f4(w.y);
    return make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float nc_bf16_lo_f(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float nc_bf16_hi_f(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

__device__ __forceinline__ float nc_abs_merge(float acc, float v) {
    const float a = fabsf(v);
    return (a <= 3.402823466e38f) ? fmaxf(acc, a) : __uint_as_float(0x7F800000u);
}

// PTX cvt.rn.satfinite.e4m3x2.f32 places its FIRST source in the UPPER byte of the .b16 output.
__device__ __forceinline__ uint16_t nc_f32x2_to_e4m3x2(float f0, float f1, float inv_s) {
    const float s0 = f0 * inv_s;
    const float s1 = f1 * inv_s;
    uint16_t    d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(d) : "f"(s0), "f"(s1));
    return d;
}

__device__ __forceinline__ uint32_t nc_f32x4_to_e4m3x4(float f0, float f1, float f2, float f3, float inv_s) {
    const uint16_t lo = nc_f32x2_to_e4m3x2(f0, f1, inv_s);
    const uint16_t hi = nc_f32x2_to_e4m3x2(f2, f3, inv_s);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void nc_mxf8_scale_from_amax(float amax, uint32_t& exp_a, float& inv_s) {
    exp_a               = 127u;
    inv_s               = 0.0f;
    const uint32_t am_u = __float_as_uint(amax);
    if (am_u >= 0x7F800000u) {
        exp_a = 255u;
        inv_s = 1.0f;
    } else if (am_u != 0u) {
        // Smallest power-of-two UE8M0 scale 2^(exp_a - 127) >= amax / 448.0f (448 = 1.75 * 2^8; 1.75 mantissa 0x600000).
        const uint32_t e_ceil = (am_u + 0x1FFFFFu) >> 23;
        exp_a                 = (e_ceil <= 9u) ? 1u : ((e_ceil >= 262u) ? 254u : (e_ceil - 8u));
        inv_s                 = (exp_a < 254u) ? __uint_as_float((254u - exp_a) << 23) : __uint_as_float(0x00400000u);
    }
}

__device__ __forceinline__ void nc_load_a_half16(const uint16_t* a_row_ptr, bool a_ok, uint32_t kt, uint4& a0,
                                                 uint4& a1) {
    if (a_ok) {
        const uint4* p = reinterpret_cast<const uint4*>(a_row_ptr + uint64_t(kt) * kBK);
        a0             = __ldg(p);
        a1             = __ldg(p + 1u);
    } else {
        a0 = make_uint4(0u, 0u, 0u, 0u);
        a1 = make_uint4(0u, 0u, 0u, 0u);
    }
}

// Quantize one 32-BF16 row block across partner lanes (2*arow, 2*arow + 1) into 32 E4M3 bytes + 1 UE8M0 scale byte.
__device__ __forceinline__ void nc_store_a_mxf8(NcMxf8Stage& dst, uint32_t arow, uint32_t ahalf, const uint4& a0,
                                                const uint4& a1) {
    const float f0  = nc_bf16_lo_f(a0.x), f1  = nc_bf16_hi_f(a0.x);
    const float f2  = nc_bf16_lo_f(a0.y), f3  = nc_bf16_hi_f(a0.y);
    const float f4  = nc_bf16_lo_f(a0.z), f5  = nc_bf16_hi_f(a0.z);
    const float f6  = nc_bf16_lo_f(a0.w), f7  = nc_bf16_hi_f(a0.w);
    const float f8  = nc_bf16_lo_f(a1.x), f9  = nc_bf16_hi_f(a1.x);
    const float f10 = nc_bf16_lo_f(a1.y), f11 = nc_bf16_hi_f(a1.y);
    const float f12 = nc_bf16_lo_f(a1.z), f13 = nc_bf16_hi_f(a1.z);
    const float f14 = nc_bf16_lo_f(a1.w), f15 = nc_bf16_hi_f(a1.w);

    float amax = 0.0f;
    amax = nc_abs_merge(amax, f0);  amax = nc_abs_merge(amax, f1);
    amax = nc_abs_merge(amax, f2);  amax = nc_abs_merge(amax, f3);
    amax = nc_abs_merge(amax, f4);  amax = nc_abs_merge(amax, f5);
    amax = nc_abs_merge(amax, f6);  amax = nc_abs_merge(amax, f7);
    amax = nc_abs_merge(amax, f8);  amax = nc_abs_merge(amax, f9);
    amax = nc_abs_merge(amax, f10); amax = nc_abs_merge(amax, f11);
    amax = nc_abs_merge(amax, f12); amax = nc_abs_merge(amax, f13);
    amax = nc_abs_merge(amax, f14); amax = nc_abs_merge(amax, f15);
    amax = nc_abs_merge(amax, __shfl_xor_sync(kFullMask, amax, 1));

    uint32_t exp_a = 127u;
    float    inv_s = 0.0f;
    nc_mxf8_scale_from_amax(amax, exp_a, inv_s);

    if (ahalf == 0u) dst.sa[arow] = static_cast<uint8_t>(exp_a);
    *reinterpret_cast<uint4*>(&dst.a[arow][ahalf * 8u]) =
        make_uint4(nc_f32x4_to_e4m3x4(f0, f1, f2, f3, inv_s), nc_f32x4_to_e4m3x4(f4, f5, f6, f7, inv_s),
                   nc_f32x4_to_e4m3x4(f8, f9, f10, f11, inv_s), nc_f32x4_to_e4m3x4(f12, f13, f14, f15, inv_s));
}

struct __align__(16) NcMxf8EpStage {
    uint8_t data[kBM][kBN];         // 128 x 128 = 16,384 B (coalesced 16 B uint4 store staging)
    uint8_t scale[kBM][kBN / 32u];  // 128 x 4   =    512 B (coalesced 4 B uint32 store staging)
};
static_assert(sizeof(NcMxf8EpStage) <= 2u * sizeof(NcMxf8Stage), "epilogue fits in s_stg union");

// Pre-quantized E4M3 + UE8M0 tile MMA (cp.async 16 B for A -> ZERO per-N-block BF16->E4M3 re-quantization!).
__device__ __forceinline__ void nc_store_b_mxf4(NcMxf8Stage& dst, uint32_t brow, uint32_t bhalf, const uint2& rw,
                                                uint32_t rs) {
    *reinterpret_cast<uint4*>(&dst.b[brow][bhalf * 8u]) = nc_unpack16_e2m1_mxf8f6f4(rw, rs);
    if (bhalf == 0u) dst.sb[brow] = (rs == 0u) ? 127u : static_cast<uint8_t>(rs);
}

__device__ __forceinline__ void nc_grouped_tile_mma_mxf8f4_preq(NcMxf8Stage (&s_stg)[2], const uint32_t* spair,
                                                                const uint8_t* a_e4m3, const uint8_t* a_ue8m0,
                                                                uint32_t a_div, const uint8_t* w, const uint8_t* ws,
                                                                uint32_t e, uint32_t n0, uint32_t N, uint32_t K,
                                                                float (&acc)[2][8][4]) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm   = warp & 3u;
    const uint32_t wn   = warp >> 2u;

    const uint32_t arow    = tid >> 1;
    const uint32_t ahalf   = tid & 1u;
    const uint32_t ap      = spair[arow];
    const bool     a_ok    = ap != kNoIdx;
    const uint64_t row_idx = a_ok ? uint64_t(ap / a_div) : 0ull;
    const uint8_t* a_src   = a_ok ? (a_e4m3 + row_idx * K + ahalf * 16u) : a_e4m3;
    const uint8_t* sa_ptr  = a_ok ? (a_ue8m0 + row_idx * (K / 32u)) : a_ue8m0;
    const uint32_t a_bytes = a_ok ? 16u : 0u;
    const uint32_t a_step  = a_ok ? kBK : 0u;
    const uint32_t s_a0    = static_cast<uint32_t>(__cvta_generic_to_shared(&s_stg[0].a[arow][ahalf * 8u]));
    const uint32_t s_a1    = static_cast<uint32_t>(__cvta_generic_to_shared(&s_stg[1].a[arow][ahalf * 8u]));

    const uint32_t brow  = tid >> 1;
    const uint32_t bhalf = tid & 1u;
    const uint64_t wrow  = uint64_t(e) * N + n0 + brow;
    const uint2*   wp    = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + bhalf;
    const uint8_t* sp    = ws + wrow * (K / 32u);

    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t a_sr = gid + 8u * (tig & 1u);
    const uint32_t q    = lane >> 3;
    const uint32_t r    = lane & 7u;
    const uint32_t nk   = K / kBK;

    nc_cp16(s_a0, a_src, a_bytes);
    nc_cp_commit();
    if (ahalf == 0u) s_stg[0].sa[arow] = a_ok ? __ldg(sa_ptr) : static_cast<uint8_t>(127u);
    uint2    rw = __ldg(wp);
    uint32_t rs = __ldg(sp);
    nc_store_b_mxf4(s_stg[0], brow, bhalf, rw, rs);
    uint32_t rsa_nxt = 127u;
    if (nk > 1u) {
        if (ahalf == 0u && a_ok) rsa_nxt = __ldg(sa_ptr + 1u);
        rw = __ldg(wp + 2u);
        rs = __ldg(sp + 1u);
    }

    for (uint32_t kt = 0u; kt < nk; ++kt) {
        const uint32_t cur = kt & 1u;
        const uint32_t nxt = cur ^ 1u;
        nc_cp_wait_all();
        __syncthreads();

        if (kt + 1u < nk) {
            const uint32_t kn = kt + 1u;
            nc_cp16(nxt ? s_a1 : s_a0, a_src + uint64_t(kn) * a_step, a_bytes);
            nc_cp_commit();
            if (ahalf == 0u) s_stg[nxt].sa[arow] = static_cast<uint8_t>(rsa_nxt);
            nc_store_b_mxf4(s_stg[nxt], brow, bhalf, rw, rs);
            if (kn + 1u < nk) {
                if (ahalf == 0u && a_ok) rsa_nxt = __ldg(sa_ptr + kn + 1u);
                rw = __ldg(wp + uint64_t(kn + 1u) * 2u);
                rs = __ldg(sp + uint64_t(kn + 1u));
            }
        }

        const uint32_t a_s0 =
            static_cast<uint32_t>(__cvta_generic_to_shared(&s_stg[cur].a[wm * 32u + (q & 1u) * 8u + r][(q >> 1) * 8u]));
        const uint32_t a_s1 = static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_stg[cur].a[wm * 32u + 16u + (q & 1u) * 8u + r][(q >> 1) * 8u]));
        uint32_t af0[4], af1[4];
        nc_ldsm4(a_s0, af0);
        nc_ldsm4(a_s1, af1);

        const uint32_t sfa0 = static_cast<uint32_t>(s_stg[cur].sa[wm * 32u + a_sr]);
        const uint32_t sfa1 = static_cast<uint32_t>(s_stg[cur].sa[wm * 32u + 16u + a_sr]);

#pragma unroll
        for (uint32_t np = 0u; np < 4u; ++np) {
            const uint32_t b_s = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_stg[cur].b[wn * 64u + np * 16u + (q >> 1) * 8u + r][(q & 1u) * 8u]));
            uint32_t bf[4];
            nc_ldsm4(b_s, bf);
            const uint32_t b_col = wn * 64u + np * 16u + gid;
            const uint32_t sfb0  = static_cast<uint32_t>(s_stg[cur].sb[b_col]);
            const uint32_t sfb1  = static_cast<uint32_t>(s_stg[cur].sb[b_col + 8u]);

            nc_mma_mxf8f4_16832(acc[0][np * 2u],      af0, bf[0], bf[1], sfa0, sfb0);
            nc_mma_mxf8f4_16832(acc[0][np * 2u + 1u], af0, bf[2], bf[3], sfa0, sfb1);
            nc_mma_mxf8f4_16832(acc[1][np * 2u],      af1, bf[0], bf[1], sfa1, sfb0);
            nc_mma_mxf8f4_16832(acc[1][np * 2u + 1u], af1, bf[2], bf[3], sfa1, sfb1);
        }
    }
}

__device__ __forceinline__ void nc_grouped_tile_mma_mxf8f4(NcMxf8Stage (&s_stg)[2], const uint32_t* spair,
                                                           const uint16_t* a_base, uint32_t a_div, const uint8_t* w,
                                                           const uint8_t* ws, uint32_t e, uint32_t n0, uint32_t N,
                                                           uint32_t K, float (&acc)[2][8][4]) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm   = warp & 3u;  // 0..3 -> 32 pair rows (2 x m16)
    const uint32_t wn   = warp >> 2u; // 0..1 -> 64 output cols (8 x n8)

    // A producer: 2 threads per row (16 BF16s = 32 B each), warp-shuffle amax across tid ^ 1 -> E4M3 + UE8M0.
    const uint32_t  arow      = tid >> 1;
    const uint32_t  ahalf     = tid & 1u;
    const uint32_t  ap        = spair[arow];
    const bool      a_ok      = ap != kNoIdx;
    const uint16_t* a_row_ptr = a_ok ? (a_base + uint64_t(ap / a_div) * K + ahalf * 16u) : a_base;

    // B producer: 2 threads per weight row (8 packed bytes = 16 E2M1 weights each) + 1 UE8M0 scale byte.
    const uint32_t brow  = tid >> 1;
    const uint32_t bhalf = tid & 1u;
    const uint64_t wrow  = uint64_t(e) * N + n0 + brow;
    const uint2*   wp    = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + bhalf; // stride 2 x uint2 per k-step
    const uint8_t* sp    = ws + wrow * (K / 32u);                                       // stride 1 byte per k-step

    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t a_sr = gid + 8u * (tig & 1u);
    const uint32_t q    = lane >> 3;
    const uint32_t r    = lane & 7u;
    const uint32_t nk   = K / kBK;

    uint4 a_p0, a_p1;
    nc_load_a_half16(a_row_ptr, a_ok, 0u, a_p0, a_p1);
    uint2    rw = __ldg(wp);
    uint32_t rs = __ldg(sp);
    nc_store_a_mxf8(s_stg[0], arow, ahalf, a_p0, a_p1);
    nc_store_b_mxf4(s_stg[0], brow, bhalf, rw, rs);
    if (nk > 1u) {
        nc_load_a_half16(a_row_ptr, a_ok, 1u, a_p0, a_p1);
        rw = __ldg(wp + 2u);
        rs = __ldg(sp + 1u);
    }

    for (uint32_t kt = 0u; kt < nk; ++kt) {
        const uint32_t cur = kt & 1u;
        const uint32_t nxt = (kt + 1u) & 1u;
        __syncthreads();

        if (kt + 1u < nk) {
            const uint32_t kn = kt + 1u;
            nc_store_a_mxf8(s_stg[nxt], arow, ahalf, a_p0, a_p1);
            nc_store_b_mxf4(s_stg[nxt], brow, bhalf, rw, rs);
            if (kn + 1u < nk) {
                nc_load_a_half16(a_row_ptr, a_ok, kn + 1u, a_p0, a_p1);
                rw = __ldg(wp + uint64_t(kn + 1u) * 2u);
                rs = __ldg(sp + uint64_t(kn + 1u));
            }
        }

        const uint32_t a_s0 =
            static_cast<uint32_t>(__cvta_generic_to_shared(&s_stg[cur].a[wm * 32u + (q & 1u) * 8u + r][(q >> 1) * 8u]));
        const uint32_t a_s1 = static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_stg[cur].a[wm * 32u + 16u + (q & 1u) * 8u + r][(q >> 1) * 8u]));
        uint32_t af0[4], af1[4];
        nc_ldsm4(a_s0, af0);
        nc_ldsm4(a_s1, af1);

        const uint32_t sfa0 = static_cast<uint32_t>(s_stg[cur].sa[wm * 32u + a_sr]);
        const uint32_t sfa1 = static_cast<uint32_t>(s_stg[cur].sa[wm * 32u + 16u + a_sr]);

#pragma unroll
        for (uint32_t np = 0u; np < 4u; ++np) {
            const uint32_t b_s = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_stg[cur].b[wn * 64u + np * 16u + (q >> 1) * 8u + r][(q & 1u) * 8u]));
            uint32_t bf[4];
            nc_ldsm4(b_s, bf);
            const uint32_t b_col = wn * 64u + np * 16u + gid;
            const uint32_t sfb0  = static_cast<uint32_t>(s_stg[cur].sb[b_col]);
            const uint32_t sfb1  = static_cast<uint32_t>(s_stg[cur].sb[b_col + 8u]);

            nc_mma_mxf8f4_16832(acc[0][np * 2u],      af0, bf[0], bf[1], sfa0, sfb0);
            nc_mma_mxf8f4_16832(acc[0][np * 2u + 1u], af0, bf[2], bf[3], sfa0, sfb1);
            nc_mma_mxf8f4_16832(acc[1][np * 2u],      af1, bf[0], bf[1], sfa1, sfb0);
            nc_mma_mxf8f4_16832(acc[1][np * 2u + 1u], af1, bf[2], bf[3], sfa1, sfb1);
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
// 3b. Native Blackwell sm_121a Grouped `mxf8f6f4` (`e4m3 x e2m1`, `m16n8k32`, `UE8M0`) Stage 1, Stage 2 & Probe
// =====================================================================================================================
__launch_bounds__(kMmaThreads, 2)
__global__ void nc_moe_grouped_s1_mxf8f4_mma_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
    const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal, uint16_t* __restrict__ inter, uint32_t topk,
    uint32_t K1, uint32_t N1, float clamp_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ __align__(16) NcMxf8Stage s_stg[2];
    __shared__ uint32_t                  spair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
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
    nc_grouped_tile_mma_mxf8f4(s_stg, spair, x, topk, w1, s1, e, n0, N1, K1, acc);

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
    (void)topk, (void)K1, (void)N1, (void)clamp_scale;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

__launch_bounds__(kMmaThreads, 2)
__global__ void nc_moe_grouped_s2_mxf8f4_mma_kernel(
    const uint16_t* __restrict__ inter, const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
    const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
    const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal, uint16_t* __restrict__ part, uint32_t N2,
    uint32_t K2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ __align__(16) NcMxf8Stage s_stg[2];
    __shared__ uint32_t                  spair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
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
    nc_grouped_tile_mma_mxf8f4(s_stg, spair, inter, 1u, w2, s2, e, n0, N2, K2, acc);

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
    (void)N2, (void)K2;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// Wave 10: Pre-quantize BF16 `x [T, K]` ONCE -> OCP MXFP8 (`E4M3` + `UE8M0` block-32), 0-bit identical to
// `nc_store_a_mxf8`, eliminating 32x redundant quantization across Stage-1 N-blocks.
__launch_bounds__(kMmaThreads)
__global__ void nc_moe_quant_mxf8_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ out_e4m3,
                                         uint8_t* __restrict__ out_ue8m0, uint64_t num_blocks) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t gtid = uint64_t(blockIdx.x) * kMmaThreads + threadIdx.x;
    const uint64_t blk  = gtid >> 1;
    const uint32_t half = static_cast<uint32_t>(gtid & 1u);
    const bool     ok   = blk < num_blocks;

    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        const uint4* p = reinterpret_cast<const uint4*>(x + blk * 32u + half * 16u);
        a0             = __ldg(p);
        a1             = __ldg(p + 1u);
    }

    const float f0  = nc_bf16_lo_f(a0.x), f1  = nc_bf16_hi_f(a0.x);
    const float f2  = nc_bf16_lo_f(a0.y), f3  = nc_bf16_hi_f(a0.y);
    const float f4  = nc_bf16_lo_f(a0.z), f5  = nc_bf16_hi_f(a0.z);
    const float f6  = nc_bf16_lo_f(a0.w), f7  = nc_bf16_hi_f(a0.w);
    const float f8  = nc_bf16_lo_f(a1.x), f9  = nc_bf16_hi_f(a1.x);
    const float f10 = nc_bf16_lo_f(a1.y), f11 = nc_bf16_hi_f(a1.y);
    const float f12 = nc_bf16_lo_f(a1.z), f13 = nc_bf16_hi_f(a1.z);
    const float f14 = nc_bf16_lo_f(a1.w), f15 = nc_bf16_hi_f(a1.w);

    float amax = 0.0f;
    amax = nc_abs_merge(amax, f0);  amax = nc_abs_merge(amax, f1);
    amax = nc_abs_merge(amax, f2);  amax = nc_abs_merge(amax, f3);
    amax = nc_abs_merge(amax, f4);  amax = nc_abs_merge(amax, f5);
    amax = nc_abs_merge(amax, f6);  amax = nc_abs_merge(amax, f7);
    amax = nc_abs_merge(amax, f8);  amax = nc_abs_merge(amax, f9);
    amax = nc_abs_merge(amax, f10); amax = nc_abs_merge(amax, f11);
    amax = nc_abs_merge(amax, f12); amax = nc_abs_merge(amax, f13);
    amax = nc_abs_merge(amax, f14); amax = nc_abs_merge(amax, f15);
    amax = nc_abs_merge(amax, __shfl_xor_sync(kFullMask, amax, 1));

    uint32_t exp_a = 127u;
    float    inv_s = 0.0f;
    nc_mxf8_scale_from_amax(amax, exp_a, inv_s);

    if (ok) {
        if (half == 0u) out_ue8m0[blk] = static_cast<uint8_t>(exp_a);
        *reinterpret_cast<uint4*>(out_e4m3 + blk * 32u + half * 16u) =
            make_uint4(nc_f32x4_to_e4m3x4(f0, f1, f2, f3, inv_s), nc_f32x4_to_e4m3x4(f4, f5, f6, f7, inv_s),
                       nc_f32x4_to_e4m3x4(f8, f9, f10, f11, inv_s), nc_f32x4_to_e4m3x4(f12, f13, f14, f15, inv_s));
    }
#else
    (void)x, (void)out_e4m3, (void)out_ue8m0, (void)num_blocks;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// Wave 10 Stage 1: Reads pre-quantized E4M3+UE8M0 `x` via cp.async and emits direct E4M3+UE8M0 `inter` with coalesced
// 16 B uint4 stores (halving `inter` VRAM & DRAM traffic and eliminating Stage 2's redundant BF16->MXFP8 quant).
__launch_bounds__(kMmaThreads, 2)
__global__ void nc_moe_grouped_s1_mxf8f4_e4m3_mma_kernel(
    const uint8_t* __restrict__ x_e4m3, const uint8_t* __restrict__ x_ue8m0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ s1, const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs,
    const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
    uint8_t* __restrict__ inter_e4m3, uint8_t* __restrict__ inter_ue8m0, uint32_t topk, uint32_t K1, uint32_t N1,
    float clamp_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ __align__(16) union {
        NcMxf8Stage   stg[2];
        NcMxf8EpStage ep;
    } sm;
    __shared__ uint32_t spair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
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
    nc_grouped_tile_mma_mxf8f4_preq(sm.stg, spair, x_e4m3, x_ue8m0, topk, w1, s1, e, n0, N1, K1, acc);
    __syncthreads(); // sm.stg dead -> sm.ep may overwrite

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 3u;
    const uint32_t wn   = warp >> 2u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t r    = wm * 32u + mi * 16u + gid + h * 8u;
            const uint32_t idx0 = h * 2u;
            const uint32_t idx1 = idx0 + 1u;
#pragma unroll
            for (uint32_t blk = 0u; blk < 2u; ++blk) {
                const uint32_t ntb = blk * 4u;
                // Round through BF16 before MXFP8 quantization so Stage-2 `inter` is 0-bit identical to the BF16-inter path.
                const float v0 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 0u][idx0], clamp_scale)));
                const float v1 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 0u][idx1], clamp_scale)));
                const float v2 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 1u][idx0], clamp_scale)));
                const float v3 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 1u][idx1], clamp_scale)));
                const float v4 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 2u][idx0], clamp_scale)));
                const float v5 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 2u][idx1], clamp_scale)));
                const float v6 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 3u][idx0], clamp_scale)));
                const float v7 = nc_bf16_lo_f(nc_f2bf16(nc_clamped_relu2(acc[mi][ntb + 3u][idx1], clamp_scale)));

                float amax = 0.0f;
                amax       = nc_abs_merge(amax, v0);
                amax       = nc_abs_merge(amax, v1);
                amax       = nc_abs_merge(amax, v2);
                amax       = nc_abs_merge(amax, v3);
                amax       = nc_abs_merge(amax, v4);
                amax       = nc_abs_merge(amax, v5);
                amax       = nc_abs_merge(amax, v6);
                amax       = nc_abs_merge(amax, v7);
                amax       = nc_abs_merge(amax, __shfl_xor_sync(kFullMask, amax, 1));
                amax       = nc_abs_merge(amax, __shfl_xor_sync(kFullMask, amax, 2));

                uint32_t exp_a = 127u;
                float    inv_s = 0.0f;
                nc_mxf8_scale_from_amax(amax, exp_a, inv_s);

                const uint32_t c0 = wn * 64u + blk * 32u + tig * 2u;
                *reinterpret_cast<uint16_t*>(&sm.ep.data[r][c0 + 0u])  = nc_f32x2_to_e4m3x2(v0, v1, inv_s);
                *reinterpret_cast<uint16_t*>(&sm.ep.data[r][c0 + 8u])  = nc_f32x2_to_e4m3x2(v2, v3, inv_s);
                *reinterpret_cast<uint16_t*>(&sm.ep.data[r][c0 + 16u]) = nc_f32x2_to_e4m3x2(v4, v5, inv_s);
                *reinterpret_cast<uint16_t*>(&sm.ep.data[r][c0 + 24u]) = nc_f32x2_to_e4m3x2(v6, v7, inv_s);
                if (tig == 0u) sm.ep.scale[r][wn * 2u + blk] = static_cast<uint8_t>(exp_a);
            }
        }
    }
    __syncthreads();

    // 100% coalesced 128 B row stores (8 threads x 16 B per row) + coalesced 4 B scale stores.
    const uint32_t c16    = (tid & 7u) * 16u;
    const uint32_t r_base = tid >> 3;
#pragma unroll
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        const uint32_t r = r_base + ri * 32u;
        const uint32_t p = spair[r];
        if (p != kNoIdx) {
            *reinterpret_cast<uint4*>(inter_e4m3 + uint64_t(p) * N1 + n0 + c16) =
                *reinterpret_cast<const uint4*>(&sm.ep.data[r][c16]);
        }
    }
    if (tid < kBM) {
        const uint32_t p = spair[tid];
        if (p != kNoIdx) {
            *reinterpret_cast<uint32_t*>(inter_ue8m0 + uint64_t(p) * (N1 / 32u) + (n0 / 32u)) =
                *reinterpret_cast<const uint32_t*>(&sm.ep.scale[tid][0]);
        }
    }
#else
    (void)x_e4m3, (void)x_ue8m0, (void)w1, (void)s1, (void)cnt, (void)offs, (void)sorted, (void)tiles, (void)scal;
    (void)inter_e4m3, (void)inter_ue8m0, (void)topk, (void)K1, (void)N1, (void)clamp_scale;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// Wave 10 Stage 2: Reads pre-quantized E4M3+UE8M0 `inter` via cp.async (zero per-N-block BF16->MXFP8 re-quant).
__launch_bounds__(kMmaThreads, 2)
__global__ void nc_moe_grouped_s2_mxf8f4_e4m3_mma_kernel(
    const uint8_t* __restrict__ inter_e4m3, const uint8_t* __restrict__ inter_ue8m0, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2, const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs,
    const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
    uint16_t* __restrict__ part, uint32_t N2, uint32_t K2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ __align__(16) NcMxf8Stage s_stg[2];
    __shared__ uint32_t                  spair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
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
    nc_grouped_tile_mma_mxf8f4_preq(s_stg, spair, inter_e4m3, inter_ue8m0, 1u, w2, s2, e, n0, N2, K2, acc);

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
    (void)inter_e4m3, (void)inter_ue8m0, (void)w2, (void)s2, (void)cnt, (void)offs, (void)sorted, (void)tiles;
    (void)scal, (void)part, (void)N2, (void)K2;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

__launch_bounds__(kWarp)
__global__ void nc_mxf8f6f4_mma_probe_kernel(uint32_t n_cases, const uint32_t* __restrict__ a_frags,
                                             const uint32_t* __restrict__ b_frags,
                                             const uint32_t* __restrict__ sa_regs,
                                             const uint32_t* __restrict__ sb_regs,
                                             const float* __restrict__ c_frags, float* __restrict__ d_frags) {
    const uint32_t cid  = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (cid >= n_cases || lane >= kWarp) return;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t* ap   = a_frags + uint64_t(cid) * 128u + lane * 4u;
    const uint32_t* bp   = b_frags + uint64_t(cid) * 64u + lane * 2u;
    const uint32_t  sa   = sa_regs[uint64_t(cid) * 32u + lane];
    const uint32_t  sb   = sb_regs[uint64_t(cid) * 32u + lane];
    const uint32_t  a[4] = {ap[0], ap[1], ap[2], ap[3]};
    float           d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (c_frags != nullptr) {
        const float* cp = c_frags + uint64_t(cid) * 128u + lane * 4u;
        d[0]            = cp[0];
        d[1]            = cp[1];
        d[2]            = cp[2];
        d[3]            = cp[3];
    }
    nc_mma_mxf8f4_16832(d, a, bp[0], bp[1], sa, sb);
    float* dp = d_frags + uint64_t(cid) * 128u + lane * 4u;
    dp[0]     = d[0];
    dp[1]     = d[1];
    dp[2]     = d[2];
    dp[3]     = d[3];
#else
    (void)a_frags, (void)b_frags, (void)sa_regs, (void)sb_regs, (void)c_frags;
    float* dp = d_frags + uint64_t(cid) * 128u + lane * 4u;
    dp[0]     = 0.0f;
    dp[1]     = 0.0f;
    dp[2]     = 0.0f;
    dp[3]     = 0.0f;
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

std::atomic<int> g_nc_moe_mxf8f4_override{-1};      // -1 = env/default (on), 0 = off, 1 = on
std::atomic<int> g_nc_moe_e4m3_inter_override{-1};  // -1 = env/default (on), 0 = off, 1 = on
std::atomic<int> g_nc_mxf8f4_dev_verified[16];      // 0 = unchecked, 1 = verified OK, -1 = failed / unsupported

bool nc_moe_mxf8f4_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("STATOR_NO_NC_MOE_MXF8F4");
        return !(e != nullptr && e[0] != '\0' && std::string_view(e) != "0");
    }();
    return on;
}

bool nc_moe_e4m3_inter_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("STATOR_NO_NC_W10_MOE_E4M3_INTER");
        return !(e != nullptr && e[0] != '\0' && std::string_view(e) != "0");
    }();
    return on;
}

double nc_host_e4m3_to_d(uint8_t b) noexcept {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    if (e == 15 && m == 7) return 0.0;
    const double mag = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + double(m) / 8.0, e - 7);
    return s ? -mag : mag;
}

double nc_host_e2m1_to_d(uint8_t nib) noexcept {
    static constexpr double kLut[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nib & 15u];
}

} // namespace

bool nc_moe_mxf8f4_enabled() noexcept {
    const int ov = g_nc_moe_mxf8f4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_moe_mxf8f4_env();
}

void nc_set_moe_mxf8f4_override_for_test(int mode) noexcept {
    g_nc_moe_mxf8f4_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_moe_e4m3_inter_enabled() noexcept {
    const int ov = g_nc_moe_e4m3_inter_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_moe_e4m3_inter_env();
}

void nc_set_moe_e4m3_inter_override_for_test(int mode) noexcept {
    g_nc_moe_e4m3_inter_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_moe_mxf8f4_device_supported() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    static std::atomic<int> s_cc_cache[16];  // 0 = unknown, 1 = >= sm_120, -1 = < sm_120
    if (dev < 16) {
        const int cached = s_cc_cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    const bool ok = maj >= 12;
    if (dev < 16) s_cc_cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

Status nc_mxf8f6f4_mma_probe(CudaStream& stream, BufferView a_frags_u32, BufferView b_frags_u32, BufferView sa_u32,
                             BufferView sb_u32, BufferView c_frags_f32, BufferView d_frags_f32, uint32_t n_cases) {
    constexpr const char* fn = "nc_mxf8f6f4_mma_probe";
    if (!nc_moe_mxf8f4_device_supported()) {
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": requires Blackwell sm_120+ (mxf8f6f4)");
    }
    if (n_cases == 0u) return Status::Ok();
    if (n_cases > kMaxGridX) return nc_bad(fn, "n_cases too large");
    const uint64_t N = n_cases;
    if (!nc_holds(a_frags_u32, N * 128u * 4u) || !nc_holds(b_frags_u32, N * 64u * 4u) ||
        !nc_holds(sa_u32, N * 32u * 4u) || !nc_holds(sb_u32, N * 32u * 4u) || !nc_holds(d_frags_f32, N * 128u * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (c_frags_f32.valid() && (!nc_holds(c_frags_f32, N * 128u * 4u) || !nc_aligned(c_frags_f32, 4u))) {
        return nc_bad(fn, "c_frags_f32 too small / not 4 B aligned");
    }
    if (!nc_aligned(a_frags_u32, 4u) || !nc_aligned(b_frags_u32, 4u) || !nc_aligned(sa_u32, 4u) ||
        !nc_aligned(sb_u32, 4u) || !nc_aligned(d_frags_f32, 4u)) {
        return nc_bad(fn, "4 B alignment required");
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream.raw_stream());
    nc_mxf8f6f4_mma_probe_kernel<<<dim3(n_cases), dim3(kWarp), 0, st>>>(
        n_cases, a_frags_u32.dev_ptr<const uint32_t>(), b_frags_u32.dev_ptr<const uint32_t>(),
        sa_u32.dev_ptr<const uint32_t>(), sb_u32.dev_ptr<const uint32_t>(),
        c_frags_f32.valid() ? c_frags_f32.dev_ptr<const float>() : nullptr, d_frags_f32.dev_ptr<float>());
    return nc_cuda(cudaGetLastError(), fn);
}

bool nc_verify_mxf8f6f4_device_once(CudaDevice& dev, CudaStream& stream) noexcept {
    if (!nc_moe_mxf8f4_device_supported()) return false;
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0) dev_id = 0;
    if (dev_id < 16) {
        const int cached = g_nc_mxf8f4_dev_verified[dev_id].load(std::memory_order_acquire);
        if (cached != 0) return cached > 0;
    }

    // Build non-symmetric [16, 32] E4M3 x [8, 32] E2M1 with 16 distinct row UE8M0 scales and 8 distinct col UE8M0
    // scales chosen so every product is an exact dyadic integer/fraction in FP32 (0-ULP deterministic oracle).
    static constexpr uint8_t kE4M3Pool[8] = {
        0x38u, // +1.0
        0x3Cu, // +1.5
        0x40u, // +2.0
        0x30u, // +0.5
        0xBCu, // -1.5
        0xC2u, // -2.5
        0x46u, // +3.5
        0xB4u, // -0.75
    };
    uint8_t matA[16][32];
    uint8_t matB[8][32];
    uint8_t scA[16];
    uint8_t scB[8];
    for (uint32_t m = 0u; m < 16u; ++m) {
        scA[m] = static_cast<uint8_t>(125u + m); // 2^-2 .. 2^13 (all 16 rows distinct!)
        for (uint32_t k = 0u; k < 32u; ++k) {
            matA[m][k] = kE4M3Pool[(m * 5u + k * 3u + (k >> 3)) & 7u];
        }
    }
    for (uint32_t n = 0u; n < 8u; ++n) {
        scB[n] = static_cast<uint8_t>(124u + n); // 2^-3 .. 2^4 (all 8 cols distinct!)
        for (uint32_t k = 0u; k < 32u; ++k) {
            matB[n][k] = static_cast<uint8_t>((n * 7u + k * 11u + 1u) & 15u); // all 16 E2M1 codes incl. -0 (0x8)
        }
    }

    std::vector<uint32_t> h_a(128u, 0u), h_b(64u, 0u), h_sa(32u, 0u), h_sb(32u, 0u);
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t gid = lane >> 2;
        const uint32_t tig = lane & 3u;
        uint32_t       a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t       b0 = 0u, b1 = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            a0 |= uint32_t(matA[gid][4u * tig + j]) << (8u * j);
            a1 |= uint32_t(matA[gid + 8u][4u * tig + j]) << (8u * j);
            a2 |= uint32_t(matA[gid][16u + 4u * tig + j]) << (8u * j);
            a3 |= uint32_t(matA[gid + 8u][16u + 4u * tig + j]) << (8u * j);
            b0 |= (uint32_t(matB[gid][4u * tig + j] & 15u) << 2) << (8u * j);
            b1 |= (uint32_t(matB[gid][16u + 4u * tig + j] & 15u) << 2) << (8u * j);
        }
        h_a[lane * 4u + 0u] = a0;
        h_a[lane * 4u + 1u] = a1;
        h_a[lane * 4u + 2u] = a2;
        h_a[lane * 4u + 3u] = a3;
        h_b[lane * 2u + 0u] = b0;
        h_b[lane * 2u + 1u] = b1;
        h_sa[lane]          = uint32_t(scA[gid + 8u * (tig & 1u)]);
        h_sb[lane]          = uint32_t(scB[gid]);
    }

    CudaBuffer d_buf;
    if (!dev.alloc_device(2048u, 256u, &d_buf).ok()) return false;
    BufferView va  = d_buf.view(0u, 512u);
    BufferView vb  = d_buf.view(512u, 256u);
    BufferView vsa = d_buf.view(768u, 128u);
    BufferView vsb = d_buf.view(896u, 128u);
    BufferView vd  = d_buf.view(1024u, 512u);

    bool ok = stream.copy_h2d_async(va, h_a.data(), 512u).ok() &&
              stream.copy_h2d_async(vb, h_b.data(), 256u).ok() &&
              stream.copy_h2d_async(vsa, h_sa.data(), 128u).ok() &&
              stream.copy_h2d_async(vsb, h_sb.data(), 128u).ok() &&
              nc_mxf8f6f4_mma_probe(stream, va, vb, vsa, vsb, BufferView{}, vd, 1u).ok();
    std::vector<float> h_d(128u, 0.0f);
    ok = ok && stream.copy_d2h_async(h_d.data(), vd, 512u).ok() && stream.synchronize().ok();

    if (ok) {
        for (uint32_t lane = 0u; lane < 32u && ok; ++lane) {
            for (uint32_t dr = 0u; dr < 4u; ++dr) {
                const uint32_t m = (lane >> 2) + ((dr >= 2u) ? 8u : 0u);
                const uint32_t n = (lane & 3u) * 2u + (dr & 1u);
                double         s = 0.0;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    s += nc_host_e4m3_to_d(matA[m][k]) * nc_host_e2m1_to_d(matB[n][k]);
                }
                const double scale_ab = std::ldexp(1.0, int(scA[m]) - 127 + int(scB[n]) - 127);
                const float  ref      = static_cast<float>(s * scale_ab);
                if (h_d[lane * 4u + dr] != ref) {
                    ok = false;
                    break;
                }
            }
        }
    }

    if (dev_id < 16) g_nc_mxf8f4_dev_verified[dev_id].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

// =====================================================================================================================
// Public launcher
// =====================================================================================================================
Status nc_mxfp4_moe_forward_grouped(CudaStream& stream, BufferView x_bf16, BufferView w1_packed_u8,
                                    BufferView w1_scale_u8, BufferView w2_packed_u8, BufferView w2_scale_u8,
                                    BufferView topk_ids_i32, BufferView topk_weights_f32, BufferView workspace_u8,
                                    BufferView out_bf16, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                    uint32_t k_in, uint32_t n_inter_local, float clamp_scale, bool allow_mxf8f4) {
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
    //   inter_blk | part | sorted | pair_pos | cnt | offs | scal | tiles
    uint8_t* base = workspace_u8.dev_ptr<uint8_t>();
    auto     take = [&](uint64_t bytes) {
        uint8_t* p = base;
        base += nc_moe_align256(bytes);
        return p;
    };
    const uint64_t bf16_blk  = nc_moe_align256(P * N * 2u);
    const uint64_t e4m3_blk  = nc_mxfp4_moe_grouped_e4m3_inter_bytes(num_tokens, topk, n_inter_local, k_in);
    const uint64_t inter_blk = (bf16_blk >= e4m3_blk) ? bf16_blk : e4m3_blk;
    uint8_t*       inter_raw = take(inter_blk);
    uint16_t*      inter     = reinterpret_cast<uint16_t*>(inter_raw);
    uint16_t*      part      = reinterpret_cast<uint16_t*>(take(P * K * 2u));
    uint32_t*      sorted    = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t*      pair_pos  = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t*      cnt       = reinterpret_cast<uint32_t*>(take(E * 4u));
    uint32_t*      offs      = reinterpret_cast<uint32_t*>(take((E + 1u) * 4u));
    uint32_t*      scal      = reinterpret_cast<uint32_t*>(take(16u));
    uint2*         tiles     = reinterpret_cast<uint2*>(take(max_tiles * 8u));

    const cudaStream_t st = static_cast<cudaStream_t>(stream.raw_stream());

    nc_moe_grouped_bucket_kernel<<<dim3(1), dim3(kBkThreads), 0, st>>>(
        topk_ids_i32.dev_ptr<const int32_t>(), static_cast<uint32_t>(P), num_experts, cnt, offs, scal, tiles, pair_pos,
        sorted);
    Status s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(bucket)");
    if (!s.ok()) return s;

    const bool use_mxf8f4 = allow_mxf8f4 && nc_moe_mxf8f4_enabled() && nc_moe_mxf8f4_device_supported();
    if (use_mxf8f4) {
        if (nc_moe_e4m3_inter_enabled()) {
            uint8_t* cur_e4      = inter_raw;
            auto     take_e4     = [&](uint64_t bytes) {
                uint8_t* p = cur_e4;
                cur_e4 += nc_moe_align256(bytes);
                return p;
            };
            uint8_t* inter_e4m3  = take_e4(P * N);
            uint8_t* inter_ue8m0 = take_e4(P * (N / 32u));
            uint8_t* x_e4m3      = take_e4(T * K);
            uint8_t* x_ue8m0     = take_e4(T * (K / 32u));

            const uint64_t x_blocks = T * (K / 32u);
            const uint64_t q_blocks = (x_blocks * 2u + kMmaThreads - 1u) / kMmaThreads;
            if (q_blocks > kMaxGridX) return nc_bad(fn, "quant grid too large");
            nc_moe_quant_mxf8_kernel<<<dim3(static_cast<uint32_t>(q_blocks)), dim3(kMmaThreads), 0, st>>>(
                x_bf16.dev_ptr<const uint16_t>(), x_e4m3, x_ue8m0, x_blocks);
            s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(quant_x_mxf8)");
            if (!s.ok()) return s;

            nc_moe_grouped_s1_mxf8f4_e4m3_mma_kernel<<<dim3(n_inter_local / kBN, static_cast<uint32_t>(max_tiles)),
                                                       dim3(kMmaThreads), 0, st>>>(
                x_e4m3, x_ue8m0, w1_packed_u8.dev_ptr<const uint8_t>(), w1_scale_u8.dev_ptr<const uint8_t>(), cnt,
                offs, sorted, tiles, scal, inter_e4m3, inter_ue8m0, topk, k_in, n_inter_local, clamp_scale);
            s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage1_mxf8f4_e4m3)");
            if (!s.ok()) return s;

            nc_moe_grouped_s2_mxf8f4_e4m3_mma_kernel<<<dim3(k_in / kBN, static_cast<uint32_t>(max_tiles)),
                                                       dim3(kMmaThreads), 0, st>>>(
                inter_e4m3, inter_ue8m0, w2_packed_u8.dev_ptr<const uint8_t>(), w2_scale_u8.dev_ptr<const uint8_t>(),
                cnt, offs, sorted, tiles, scal, part, k_in, n_inter_local);
            s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage2_mxf8f4_e4m3)");
            if (!s.ok()) return s;
        } else {
            nc_moe_grouped_s1_mxf8f4_mma_kernel<<<dim3(n_inter_local / kBN, static_cast<uint32_t>(max_tiles)),
                                                  dim3(kMmaThreads), 0, st>>>(
                x_bf16.dev_ptr<const uint16_t>(), w1_packed_u8.dev_ptr<const uint8_t>(),
                w1_scale_u8.dev_ptr<const uint8_t>(), cnt, offs, sorted, tiles, scal, inter, topk, k_in, n_inter_local,
                clamp_scale);
            s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage1_mxf8f4)");
            if (!s.ok()) return s;

            nc_moe_grouped_s2_mxf8f4_mma_kernel<<<dim3(k_in / kBN, static_cast<uint32_t>(max_tiles)), dim3(kMmaThreads),
                                                  0, st>>>(
                inter, w2_packed_u8.dev_ptr<const uint8_t>(), w2_scale_u8.dev_ptr<const uint8_t>(), cnt, offs, sorted,
                tiles, scal, part, k_in, n_inter_local);
            s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage2_mxf8f4)");
            if (!s.ok()) return s;
        }
    } else {
        nc_moe_grouped_s1_mma_kernel<<<dim3(n_inter_local / kBN, static_cast<uint32_t>(max_tiles)), dim3(kMmaThreads),
                                       0, st>>>(
            x_bf16.dev_ptr<const uint16_t>(), w1_packed_u8.dev_ptr<const uint8_t>(),
            w1_scale_u8.dev_ptr<const uint8_t>(), cnt, offs, sorted, tiles, scal, inter, topk, k_in, n_inter_local,
            clamp_scale);
        s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage1)");
        if (!s.ok()) return s;

        nc_moe_grouped_s2_mma_kernel<<<dim3(k_in / kBN, static_cast<uint32_t>(max_tiles)), dim3(kMmaThreads), 0, st>>>(
            inter, w2_packed_u8.dev_ptr<const uint8_t>(), w2_scale_u8.dev_ptr<const uint8_t>(), cnt, offs, sorted,
            tiles, scal, part, k_in, n_inter_local);
        s = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(stage2)");
        if (!s.ok()) return s;
    }

    const uint64_t n_out  = T * K;
    const uint64_t blocks = (n_out + kRedThreads - 1u) / kRedThreads;
    if (blocks > kMaxGridX) return nc_bad(fn, "reduce grid too large");
    nc_moe_grouped_reduce_kernel<<<dim3(static_cast<uint32_t>(blocks)), dim3(kRedThreads), 0, st>>>(
        part, topk_ids_i32.dev_ptr<const int32_t>(), topk_weights_f32.dev_ptr<const float>(),
        out_bf16.dev_ptr<uint16_t>(), num_tokens, num_experts, topk, k_in);
    return nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_forward_grouped(reduce)");
}

// =====================================================================================================================
// Wave 7 / Wave 9: FP8 E4M3 m16n8k32 trunk projection (128x64 2-stage pipeline, 2 CTAs/SM; see nc_fp8_trunk_mma.hpp).
// =====================================================================================================================
namespace {

constexpr uint32_t                  kTmThreads  = 256u;
constexpr uint32_t                  kTmTileM    = 128u; // 4 M-warps x 32 rows (2 x m16)
constexpr uint32_t                  kTmTileN    = 64u;  // 2 N-warps x 32 cols (4 x n8) -> 32 F32 acc/thread -> 2 CTAs/SM
[[maybe_unused]] constexpr uint32_t kTmRowWords = 12u;  // 48 B/row: 32 E4M3 bytes (8 words) + 16 B pad (16 B aligned + 0 bank conflicts)

// 4 unsigned INT4 values in the low nibbles of the 4 bytes of `u` (each in 0..15) minus `zp4` (`zp * 0x01010101u`,
// zp in 0..15) -> 4 exact signed OCP E4M3FN bytes for (u_i - zp) in [-15..+15].
// Exact magnitude LUT (OCP E4M3FN, bias 7):
//   a =  0..3 : {0x00, 0x38, 0x40, 0x44} -> 0x44403800u
//   a =  4..7 : {0x48, 0x4A, 0x4C, 0x4E} -> 0x4E4C4A48u
//   a =  8..11: {0x50, 0x51, 0x52, 0x53} -> 0x53525150u
//   a = 12..15: {0x54, 0x55, 0x56, 0x57} -> 0x57565554u
__device__ __forceinline__ uint32_t nc_tm_u4x4_e4m3(uint32_t u, uint32_t zp4) {
    const uint32_t d      = (u | 0x10101010u) - zp4;                 // per-byte 16 + u_i - zp in [1..31]: zero borrow
    const uint32_t neg    = (~d) & 0x10101010u;                      // 0x10 where u_i < zp, else 0x00
    const uint32_t sign   = neg << 3;                                // 0x80 where u_i < zp, else 0x00
    const uint32_t c01    = neg >> 4;                                // 0x01 where u_i < zp, else 0x00
    const uint32_t a      = ((d & 0x0F0F0F0Fu) ^ (neg - c01)) + c01; // |u_i - zp| in [0..15] per byte
    const uint32_t p      = a | (a >> 4);
    const uint32_t sel    = __byte_perm(p, 0u, 0x4420u) & 0x7777u;   // 4 nibbles (low 3 bits, sign-ext bit cleared)
    const uint32_t lo8    = __byte_perm(0x44403800u, 0x4E4C4A48u, sel);
    const uint32_t hi8    = __byte_perm(0x53525150u, 0x57565554u, sel);
    const uint32_t b8     = a & 0x08080808u;
    const uint32_t ge8_7f = (b8 << 4) - (b8 >> 3);                   // 0x7F where a_i >= 8, else 0x00
    return ((hi8 & ge8_7f) | (lo8 & ~ge8_7f)) | sign;
}

// 8 INT4 nibbles (low nibble first) -> two words of 4 E4M3 codes of (q_j - zp), zp in [0..15].
__device__ __forceinline__ void nc_tm_int4x8(uint32_t q, uint32_t zp, uint32_t& lo, uint32_t& hi) {
    const uint32_t zp4  = (zp & 0xFu) * 0x01010101u;
    const uint32_t e_ev = nc_tm_u4x4_e4m3(q & 0x0F0F0F0Fu, zp4);
    const uint32_t e_od = nc_tm_u4x4_e4m3((q >> 4) & 0x0F0F0F0Fu, zp4);
    lo                  = __byte_perm(e_ev, e_od, 0x5140u);
    hi                  = __byte_perm(e_ev, e_od, 0x7362u);
}

__launch_bounds__(256)
__global__ void nc_int4_e4m3_lut_probe_kernel(uint32_t* __restrict__ out_words) {
    const uint32_t tid = threadIdx.x; // 0..255 -> zp = tid >> 4, nib = tid & 15
    const uint32_t zp  = (tid >> 4) & 0xFu;
    const uint32_t nib = tid & 0xFu;
    const uint32_t q   = nib * 0x11111111u;
    uint32_t       lo = 0u, hi = 0u;
    nc_tm_int4x8(q, zp, lo, hi);
    out_words[2u * tid]      = lo;
    out_words[2u * tid + 1u] = hi;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// low byte = e4m3(f0), high byte = e4m3(f1)
__device__ __forceinline__ uint16_t nc_tm_e4m3x2(float f0, float f1) {
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(d) : "f"(f0), "f"(f1));
    return d;
}
#endif

// One block per row: scale = amax / 448, codes = e4m3(x * 448 / amax). Non-finite rows yield a NaN scale.
__launch_bounds__(kTmThreads)
__global__ void nc_fp8_act_quant_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ codes,
                                        float* __restrict__ scale, uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ uint32_t s_max[kTmThreads / kWarp];
    const uint32_t      row  = blockIdx.x;
    const uint4*        src  = reinterpret_cast<const uint4*>(x + uint64_t(row) * K);
    uint2*              dst  = reinterpret_cast<uint2*>(codes + uint64_t(row) * K);
    const uint32_t      n4   = K / 8u;
    uint32_t            amax = 0u; // BF16 magnitude bits
    for (uint32_t i = threadIdx.x; i < n4; i += kTmThreads) {
        const uint4    u    = src[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) amax = max(amax, max(w[j] & 0x7FFFu, (w[j] >> 16) & 0x7FFFu));
    }
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1u) amax = max(amax, __shfl_xor_sync(kFullMask, amax, off));
    if (nc_lane() == 0u) s_max[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kTmThreads / kWarp; ++i) amax = max(amax, s_max[i]);

    const bool  bad = amax >= 0x7F80u;
    const float am  = __uint_as_float(amax << 16);
    const bool  nz  = !bad && am > 1e-30f;
    const float inv = nz ? __fdiv_rn(448.0f, am) : 0.0f;
    if (threadIdx.x == 0u) scale[row] = bad ? __uint_as_float(0x7FC00000u) : (nz ? __fdiv_rn(am, 448.0f) : 0.0f);
    for (uint32_t i = threadIdx.x; i < n4; i += kTmThreads) {
        const uint4    u    = src[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        uint32_t       c[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float f0 = bad ? 0.0f : __uint_as_float(w[j] << 16) * inv;
            const float f1 = bad ? 0.0f : __uint_as_float(w[j] & 0xFFFF0000u) * inv;
            c[j]           = nc_tm_e4m3x2(f0, f1);
        }
        dst[i] = make_uint2(c[0] | (c[1] << 16), c[2] | (c[3] << 16));
    }
#else
    (void)x;
    (void)codes;
    (void)scale;
    (void)K;
#endif
}

// Grid (ceil(M / 128), ceil(N / 64)); 8 warps = 4 row slices (32 rows) x 2 column slices (32 cols = m16 x 2, n8 x 4).
// True 2-stage SMEM pipeline with __launch_bounds__(256, 2) across BOTH FP8 and INT4-g32 weights (32 F32 acc/thread,
// REG <= 116, STACK:0 LOCAL:0, 2 CTAs/SM = 18.5 KiB SMEM/CTA):
//   - A (and FP8 B): 16 B cp.async.cg.shared.global with src_bytes = 0 zero-fill on tail rows/cols.
//   - INT4 B: all 256 threads prefetch 1 uint32 (8 nibbles, coalesced 16 B per 4 lanes) + 1 uint32 meta in 2 VGPRs
//     while the 8 warp-level m16n8k32 E4M3 MMAs execute, then unpack via branchless __byte_perm LUT into s_b[nxt].
template <bool kInt4, bool kOutF32>
__launch_bounds__(kTmThreads, 2)
__global__ void nc_fp8_trunk_mma_kernel(const uint8_t* __restrict__ x8, const float* __restrict__ xs,
                                        const void* __restrict__ wq, const void* __restrict__ waux,
                                        void* __restrict__ out, uint32_t M, uint32_t N, uint32_t K, uint32_t ldc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ __align__(16) uint32_t s_a[2][kTmTileM][kTmRowWords];
    __shared__ __align__(16) uint32_t s_b[2][kTmTileN][kTmRowWords];
    __shared__ float                  s_sc[2][kTmTileN];

    const uint32_t kc = K / 32u;
    if (kc == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm   = warp & 3u;
    const uint32_t wn   = warp >> 2;
    const uint32_t m0   = blockIdx.x * kTmTileM;
    const uint32_t n0   = blockIdx.y * kTmTileN;

    // A producer (all 256 threads): row lr = tid >> 1 (0..127), half = tid & 1 (0..1), 16 B per thread.
    const uint32_t     lr            = tid >> 1;
    const uint32_t     half          = tid & 1u;
    const bool         a_on          = (m0 + lr) < M;
    const uint8_t*     a_gbase       = a_on ? (x8 + uint64_t(m0 + lr) * K + half * 16u) : x8;
    const uint32_t     a_bytes       = a_on ? 16u : 0u;
    const uint64_t     a_kstep       = a_on ? 32u : 0u;
    const uint32_t     s_a_s0        = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[0][lr][half * 4u]));
    constexpr uint32_t kSaStageBytes = kTmTileM * kTmRowWords * sizeof(uint32_t);

    // B producer:
    //   - kInt4 : all 256 threads unpack 1 uint32 (8 nibbles): b_col = tid >> 2 (0..63), b_word = tid & 3 (0..3).
    //   - !kInt4: threads 0..127 issue 16 B cp.async for col lr (0..63), half (0..1).
    [[maybe_unused]] const uint32_t  b_col         = tid >> 2;
    [[maybe_unused]] const uint32_t  b_word        = tid & 3u;
    [[maybe_unused]] const bool      b4_on         = (n0 + b_col) < N;
    [[maybe_unused]] const uint64_t  b4_g0         = b4_on ? (uint64_t(n0 + b_col) * kc) : 0ull;
    [[maybe_unused]] const uint32_t* wq4_ptr       = kInt4 ? (static_cast<const uint32_t*>(wq) + b4_g0 * 4u + b_word)
                                                           : nullptr;
    [[maybe_unused]] const uint32_t* wa4_ptr       = kInt4 ? (static_cast<const uint32_t*>(waux) + b4_g0) : nullptr;
    [[maybe_unused]] const bool      bfp8_on       = !kInt4 && (tid < 128u) && ((n0 + lr) < N);
    [[maybe_unused]] const uint8_t*  b8_gbase      = !kInt4
                                                         ? (bfp8_on ? (static_cast<const uint8_t*>(wq) +
                                                                       uint64_t(n0 + lr) * K + half * 16u)
                                                                    : static_cast<const uint8_t*>(wq))
                                                         : nullptr;
    [[maybe_unused]] const uint32_t  b8_bytes      = bfp8_on ? 16u : 0u;
    [[maybe_unused]] const uint64_t  b8_kstep      = bfp8_on ? 32u : 0u;
    [[maybe_unused]] const uint32_t  s_b_s0        = (!kInt4 && tid < 128u)
                                                         ? static_cast<uint32_t>(
                                                               __cvta_generic_to_shared(&s_b[0][lr][half * 4u]))
                                                         : 0u;
    [[maybe_unused]] constexpr uint32_t kSbStageBytes = kTmTileN * kTmRowWords * sizeof(uint32_t);

    // Prologue: load stage 0 (ks = 0).
    nc_cp16(s_a_s0, a_gbase, a_bytes);
    if constexpr (kInt4) {
        nc_cp_commit();
        const uint32_t qw0   = b4_on ? __ldg(wq4_ptr) : 0u;
        const uint32_t meta0 = b4_on ? __ldg(wa4_ptr) : 0u;
        uint32_t       lo0, hi0;
        nc_tm_int4x8(qw0, meta0 >> 16, lo0, hi0);
        s_b[0][b_col][2u * b_word]      = lo0;
        s_b[0][b_col][2u * b_word + 1u] = hi0;
        if (b_word == 0u) s_sc[0][b_col] = __uint_as_float((meta0 & 0xFFFFu) << 16);
    } else {
        if (tid < 128u) nc_cp16(s_b_s0, b8_gbase, b8_bytes);
        nc_cp_commit();
    }

    float acc[2][4][4];
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) acc[mi][nt][e] = 0.0f;
        }
    }

    nc_cp_wait_all();
    __syncthreads();

    for (uint32_t ks = 0u; ks < kc; ++ks) {
        const uint32_t st       = ks & 1u;
        const uint32_t nxt      = st ^ 1u;
        const bool     has_next = (ks + 1u) < kc;

        [[maybe_unused]] uint32_t qw_next   = 0u;
        [[maybe_unused]] uint32_t meta_next = 0u;
        if (has_next) {
            const uint64_t kn = ks + 1u;
            nc_cp16(s_a_s0 + nxt * kSaStageBytes, a_gbase + kn * a_kstep, a_bytes);
            if constexpr (kInt4) {
                nc_cp_commit();
                if (b4_on) {
                    qw_next   = __ldg(wq4_ptr + kn * 4u);
                    meta_next = __ldg(wa4_ptr + kn);
                }
            } else {
                if (tid < 128u) nc_cp16(s_b_s0 + nxt * kSbStageBytes, b8_gbase + kn * b8_kstep, b8_bytes);
                nc_cp_commit();
            }
        }

        // m16n8k32 fragments: a0..a3 = rows {gid, gid+8} x k {4 tig, 16 + 4 tig}; b0, b1 = column gid.
        uint32_t fa[2][4];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t r = wm * 32u + mi * 16u + gid;
            fa[mi][0]        = s_a[st][r][tig];
            fa[mi][1]        = s_a[st][r + 8u][tig];
            fa[mi][2]        = s_a[st][r][4u + tig];
            fa[mi][3]        = s_a[st][r + 8u][4u + tig];
        }
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t         c   = wn * 32u + nt * 8u;
            const uint32_t         b0  = s_b[st][c + gid][tig];
            const uint32_t         b1  = s_b[st][c + gid][4u + tig];
            [[maybe_unused]] float sc0 = 1.0f, sc1 = 1.0f;
            if constexpr (kInt4) {
                sc0 = s_sc[st][c + 2u * tig];
                sc1 = s_sc[st][c + 2u * tig + 1u];
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                float d0, d1, d2, d3;
                if constexpr (kInt4) {
                    d0 = d1 = d2 = d3 = 0.0f;
                } else {
                    d0 = acc[mi][nt][0];
                    d1 = acc[mi][nt][1];
                    d2 = acc[mi][nt][2];
                    d3 = acc[mi][nt][3];
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]), "r"(b0), "r"(b1));
                if constexpr (kInt4) {
                    acc[mi][nt][0] = fmaf(d0, sc0, acc[mi][nt][0]);
                    acc[mi][nt][1] = fmaf(d1, sc1, acc[mi][nt][1]);
                    acc[mi][nt][2] = fmaf(d2, sc0, acc[mi][nt][2]);
                    acc[mi][nt][3] = fmaf(d3, sc1, acc[mi][nt][3]);
                } else {
                    acc[mi][nt][0] = d0;
                    acc[mi][nt][1] = d1;
                    acc[mi][nt][2] = d2;
                    acc[mi][nt][3] = d3;
                }
            }
        }

        if (has_next) {
            if constexpr (kInt4) {
                uint32_t lo_n, hi_n;
                nc_tm_int4x8(qw_next, meta_next >> 16, lo_n, hi_n);
                s_b[nxt][b_col][2u * b_word]      = lo_n;
                s_b[nxt][b_col][2u * b_word + 1u] = hi_n;
                if (b_word == 0u) s_sc[nxt][b_col] = __uint_as_float((meta_next & 0xFFFFu) << 16);
            }
            nc_cp_wait_all();
            __syncthreads();
        }
    }

    // c0, c1 = row gid, cols {2 tig, 2 tig + 1}; c2, c3 = row gid + 8, same cols.
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t m = m0 + wm * 32u + mi * 16u + gid + h * 8u;
            if (m >= M) continue;
            const float    sx   = xs[m];
            const uint64_t base = uint64_t(m) * ldc;
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t n = n0 + wn * 32u + nt * 8u + 2u * tig;
                if (n >= N) continue; // N is even: both columns of the pair are valid together
                float v0 = acc[mi][nt][2u * h] * sx;
                float v1 = acc[mi][nt][2u * h + 1u] * sx;
                if constexpr (!kInt4) {
                    v0 *= static_cast<const float*>(waux)[n];
                    v1 *= static_cast<const float*>(waux)[n + 1u];
                }
                if constexpr (kOutF32) {
                    float* o = static_cast<float*>(out) + base + n;
                    o[0]     = v0;
                    o[1]     = v1;
                } else {
                    uint16_t* o = static_cast<uint16_t*>(out) + base + n;
                    o[0]        = nc_f2bf16(v0);
                    o[1]        = nc_f2bf16(v1);
                }
            }
        }
    }
#else
    (void)x8;
    (void)xs;
    (void)wq;
    (void)waux;
    (void)out;
    (void)M;
    (void)N;
    (void)K;
    (void)ldc;
#endif
}

std::atomic<int> g_nc_fp8_trunk_mma_override{-1};
std::atomic<int> g_nc_int4_fp8_mma_override{-1};

bool nc_tm_env_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace

bool nc_fp8_trunk_mma_enabled() noexcept {
    const int ov = g_nc_fp8_trunk_mma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on =
        nc_tm_env_set("STATOR_NC_W7_FP8_TRUNK_MMA") && !nc_tm_env_set("STATOR_NO_NC_W7_FP8_TRUNK_MMA");
    return on;
}

bool nc_int4_fp8_mma_enabled() noexcept {
    const int ov = g_nc_int4_fp8_mma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on =
        nc_tm_env_set("STATOR_NC_W7_INT4_FP8_MMA") && !nc_tm_env_set("STATOR_NO_NC_W7_INT4_FP8_MMA");
    return on;
}

void nc_set_fp8_trunk_mma_override_for_test(int mode) noexcept {
    g_nc_fp8_trunk_mma_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void nc_set_int4_fp8_mma_override_for_test(int mode) noexcept {
    g_nc_int4_fp8_mma_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status nc_int4_e4m3_lut_probe(CudaStream& stream, BufferView out_u32) {
    constexpr const char* fn = "nc_int4_e4m3_lut_probe";
    if (!nc_holds(out_u32, 256u * 2u * sizeof(uint32_t)) || !nc_aligned(out_u32, 4u)) {
        return nc_bad(fn, "out_u32 must hold 512 U32 words (4 B aligned)");
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream.raw_stream());
    nc_int4_e4m3_lut_probe_kernel<<<dim3(1u), dim3(256u), 0, st>>>(out_u32.dev_ptr<uint32_t>());
    return nc_cuda(cudaGetLastError(), fn);
}

Status nc_fp8_trunk_mma(CudaStream& stream, BufferView x_bf16, BufferView w_q, BufferView w_aux, BufferView scratch,
                        BufferView out, uint32_t M, uint32_t N, uint32_t K, uint32_t ldc, bool out_f32, bool int4,
                        bool reuse_quant) {
    constexpr const char* fn = "nc_fp8_trunk_mma";
    if (M == 0u) return Status::Ok();
    if (!nc_fp8_trunk_mma_shape_ok(M, N, K) || ldc < N) return nc_bad(fn, "unsupported shape");
    const uint32_t elem = out_f32 ? 4u : 2u;
    if (!nc_holds(x_bf16, uint64_t(M) * K * 2u) || !nc_holds(w_q, uint64_t(N) * (int4 ? K / 2u : K)) ||
        !nc_holds(w_aux, int4 ? uint64_t(N) * (K / 32u) * 4u : uint64_t(N) * 4u) || !scratch.valid() ||
        !nc_holds(out, (uint64_t(M - 1u) * ldc + N) * elem)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 16u) || !nc_aligned(w_q, 16u) || !nc_aligned(w_aux, 4u) || !nc_aligned(scratch, 16u) ||
        !nc_aligned(out, elem)) {
        return nc_bad(fn, "alignment (x/weights/scratch 16 B) required");
    }
    // Activation quantization is per row, so M may be split into any chunks that fit the scratch without changing bits.
    // Reusing `(codes, xs)` from a preceding sibling projection is valid iff the entire `[M, K]` activation fit in one
    // unchunked pass (`scratch.size >= nc_fp8_trunk_scratch_bytes(M, K)`).
    const bool full_fit = scratch.size >= nc_fp8_trunk_scratch_bytes(M, K);
    uint32_t   chunk    = M;
    if (!full_fit) {
        const uint64_t fit = scratch.size > 16u ? (scratch.size - 16u) / (uint64_t(K) + 4u) : 0u;
        chunk              = static_cast<uint32_t>(std::min<uint64_t>(fit, M)) / kTmTileM * kTmTileM;
        if (chunk == 0u) return nc_bad(fn, "scratch smaller than one 128-row chunk");
    }
    const bool skip_quant = reuse_quant && full_fit;

    const cudaStream_t st    = static_cast<cudaStream_t>(stream.raw_stream());
    uint8_t*           codes = scratch.dev_ptr<uint8_t>();
    const void*        wq    = w_q.dev_ptr<const uint8_t>();
    const void*        wa    = w_aux.dev_ptr<const uint8_t>();
    for (uint32_t off = 0u; off < M; off += chunk) {
        const uint32_t  rows = std::min(chunk, M - off);
        float*          xs   = reinterpret_cast<float*>(codes + ((uint64_t(rows) * K + 15u) & ~uint64_t(15u)));
        const uint16_t* x    = x_bf16.dev_ptr<const uint16_t>() + uint64_t(off) * K;
        void*           dst  = out.dev_ptr<uint8_t>() + uint64_t(off) * ldc * elem;
        if (!skip_quant) {
            nc_fp8_act_quant_kernel<<<rows, kTmThreads, 0, st>>>(x, codes, xs, K);
            const Status q = nc_cuda(cudaGetLastError(), "nc_fp8_trunk_mma(quantize)");
            if (!q.ok()) return q;
        }

        const dim3 grid((rows + kTmTileM - 1u) / kTmTileM, (N + kTmTileN - 1u) / kTmTileN);
        if (int4) {
            if (out_f32) {
                nc_fp8_trunk_mma_kernel<true, true><<<grid, kTmThreads, 0, st>>>(codes, xs, wq, wa, dst, rows, N, K,
                                                                                 ldc);
            } else {
                nc_fp8_trunk_mma_kernel<true, false><<<grid, kTmThreads, 0, st>>>(codes, xs, wq, wa, dst, rows, N, K,
                                                                                  ldc);
            }
        } else {
            if (out_f32) {
                nc_fp8_trunk_mma_kernel<false, true><<<grid, kTmThreads, 0, st>>>(codes, xs, wq, wa, dst, rows, N, K,
                                                                                  ldc);
            } else {
                nc_fp8_trunk_mma_kernel<false, false><<<grid, kTmThreads, 0, st>>>(codes, xs, wq, wa, dst, rows, N, K,
                                                                                   ldc);
            }
        }
        const Status m = nc_cuda(cudaGetLastError(), "nc_fp8_trunk_mma(mma)");
        if (!m.ok()) return m;
    }
    return Status::Ok();
}

} // namespace stator::nemochonk
