// src/models/muse_glimmer/kernels/mg_dflash_screen.cu — Muse-Glimmer DFlash-2 drafter 2-stage SVD lm_head screen
// (sm_121a). Contract: mg_dflash_screen.hpp.
//
// `*_screen.cu` => compiled with --use_fast_math (CMake filename rule). Consequences handled here:
//   * the screen scores (projection, FP8 dot, scale) are approximate BY DESIGN and only rank candidates;
//   * every value that reaches an OUTPUT (the exact rescore) is computed with explicit non-ftz PTX (fma.rn.f32,
//     add.rn.f32, mul.rn.f32), operation for operation equal to mg_exact.cu's mg_nvfp4_gemv_kernel<., true> (vec path);
//   * every ordering (per-slice top-32, shortlist sort, final top-16) compares 64-bit INTEGER keys (sign-magnitude ->
//     ordered bits, NaN -> -inf, -0 -> +0, low word ~id => exact ties pick the smaller id) == mg_df_better.
// No tcgen05 / TMEM; every per-thread array is indexed by compile-time-unrolled indices only (STACK:0 LOCAL:0, audited
// by mg_df_screen_kernel_attrs_for_test).

#include "mg_dflash_screen.hpp"

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
Status cuda_err(const char* fn, const char* what, cudaError_t e) {
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + what + ": " + cudaGetErrorString(e));
}
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
}
Status lt_status(cublasStatus_t s, const char* fn, const char* what) {
    if (s == CUBLAS_STATUS_SUCCESS) return Status::Ok();
    return Status::Err(ErrorCode::BackendError,
                       std::string(fn) + ": " + what + " failed (cublasStatus " + std::to_string(int(s)) + ")");
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
bool env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}
// Decimal env value, or `fallback` when unset / not a plain non-negative integer.
uint32_t env_u32(const char* name, uint32_t fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    uint64_t x = 0;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        x = x * 10u + uint64_t(*p - '0');
        if (x > 0xFFFFFFFFull) return fallback;
    }
    return static_cast<uint32_t>(x);
}

constexpr uint64_t a256(uint64_t v) noexcept { return (v + 255u) & ~uint64_t(255u); }

// =====================================================================================================================
// Constants
// =====================================================================================================================
constexpr uint32_t kFull        = 0xFFFFFFFFu;
constexpr uint32_t kThreads     = 256;   // 8 warps
constexpr uint32_t kRmax        = 16;    // rows per call (drafter block rows)
constexpr uint32_t kSub         = 128;   // vocab rows scored per screen sub-slice (then merged into the running top-32)
constexpr uint32_t kSortThreads = 1024;  // shortlist bitonic sort
constexpr uint32_t kFinSlots    = kMgDfScreenMaxM / kThreads;  // 4 candidates per thread in the final top-16
constexpr uint32_t kTop         = kMgDfTopK;                   // 16
static_assert(kMgDfScreenPerCta == 32u, "the per-slice merge keeps one candidate per lane");
static_assert(kFinSlots * kThreads == kMgDfScreenMaxM, "final kernel covers the largest shortlist");
static_assert((kMgDfScreenPool & (kMgDfScreenPool - 1u)) == 0u, "bitonic sort needs a power-of-two pool");

// Scratch layout of mg_df_head_screen_top16.
struct ScrLayout {
    uint64_t hp = 0, cand = 0, sl = 0, rv = 0, ri = 0, total = 0;
};
constexpr ScrLayout scr_layout(uint32_t rows, uint32_t S, uint32_t M) noexcept {
    ScrLayout l{};
    l.hp    = 0u;
    l.cand  = a256(l.hp + uint64_t(rows) * S * 4u);
    l.sl    = a256(l.cand + uint64_t(rows) * kMgDfScreenPool * 8u);
    l.rv    = a256(l.sl + uint64_t(rows) * M * 4u);
    l.ri    = a256(l.rv + uint64_t(rows) * M * 4u);
    l.total = a256(l.ri + uint64_t(rows) * M * 4u);
    return l;
}

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }

__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// IEEE RN FP32 ops WITHOUT .ftz (this TU is compiled with --use_fast_math: __f*_rn intrinsics would flush).
__device__ __forceinline__ float mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// E2M1 code -> FP32 (exact, integer-only; == mg_exact.cu e2m1f).
__device__ __forceinline__ float e2m1f(uint32_t c) {
    const uint32_t mag  = c & 7u;
    uint32_t       bits = mag < 2u ? (mag != 0u ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}
// float8_e4m3fn -> FP32 (exact, integer-only: subnormal m * 2^-9 is a NORMAL FP32 value; 0x7F / 0xFF => NaN; == the
// value mg_exact.cu e4m3f produces).
__device__ __forceinline__ float e4m3f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u, s = (b & 0x80u) << 24;
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u | s);
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        uint32_t ex = 118u, mm = m;  // normalise m * 2^-9
        while ((mm & 4u) == 0u) {
            mm <<= 1;
            --ex;
        }
        return __uint_as_float(s | ((ex + 2u) << 23) | ((mm & 3u) << 21));
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// Approximate (screen) warp sum.
__device__ __forceinline__ float warp_sum_fast(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFull, v, off);
    return v;
}
// Exact warp sum (== mg_exact.cu warp_sum: xor 16 .. 1, add.rn non-ftz).
__device__ __forceinline__ float warp_sum_rn(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = add_rn(v, __shfl_xor_sync(kFull, v, off));
    return v;
}
__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(kFull, v, off);
        v                = o > v ? o : v;
    }
    return v;
}

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xFF800000u); }
// NaN -> -inf (bit test: immune to fast math).
__device__ __forceinline__ float sanitize(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u ? neg_inf() : v;
}
// Candidate key: higher value first, exact value ties -> smaller id (== mg_df_better on sanitized values, -0 == +0).
// 0 is "absent" (below every real key: the ordered bits of -inf are 0x007FFFFF > 0).
__device__ __forceinline__ uint64_t cand_key(float v, uint32_t id) {
    uint32_t u = __float_as_uint(sanitize(v));
    if (u == 0x80000000u) u = 0u;  // -0 -> +0
    const uint32_t ord = (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
    return (uint64_t(ord) << 32) | uint64_t(~id);
}

__device__ __forceinline__ void unpack8(uint4 u, float* f) {
    f[0] = bf2f(u.x);
    f[1] = bf2f(u.x >> 16);
    f[2] = bf2f(u.y);
    f[3] = bf2f(u.y >> 16);
    f[4] = bf2f(u.z);
    f[5] = bf2f(u.z >> 16);
    f[6] = bf2f(u.w);
    f[7] = bf2f(u.w >> 16);
}

// =====================================================================================================================
// Build kernels
// =====================================================================================================================
// Exact NVFP4 -> BF16 tile (scalar_scale NOT applied): out (BF16 pairs) [nt, K / 2] for weight rows [n0, n0 + nt).
// e2m1 * e4m3 is exact in FP32 and BF16 (<= 6 significant bits, |.| >= 2^-10 or 0 => never subnormal).
__global__ void mg_df_screen_dequant_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sb, uint32_t K,
                                            uint32_t n0, uint32_t nt, uint32_t* __restrict__ out) {
    const uint32_t half = K / 2u;
    const uint32_t sb_k = K / 16u;
    for (uint32_t n = blockIdx.x; n < nt; n += gridDim.x) {
        const uint64_t row  = uint64_t(n0) + n;
        const uint8_t* wr   = w + row * half;
        const uint8_t* sbr  = sb + row * sb_k;
        uint32_t*      outr = out + uint64_t(n) * half;
        for (uint32_t j = threadIdx.x; j < half; j += blockDim.x) {
            const uint32_t byte = wr[j];
            const float    sc   = e4m3f(sbr[j >> 3]);
            const float    lo   = mul_rn(e2m1f(byte & 15u), sc);
            const float    hi   = mul_rn(e2m1f(byte >> 4), sc);
            outr[j]             = uint32_t(f2bf(lo)) | (uint32_t(f2bf(hi)) << 16);
        }
    }
}

// Per-row FP8 E4M3 quantization of the FP32 projected tile [nt, S]: scale = amax / 448 (amax == 0 => 1), q = satfinite
// e4m3(v / scale). One warp per row.
__global__ void mg_df_screen_quant_kernel(const float* __restrict__ wpf, uint32_t nt, uint32_t S,
                                          uint8_t* __restrict__ wp, float* __restrict__ wsc) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * (kThreads / 32u) + (threadIdx.x >> 5);
    if (row >= nt) return;  // whole warp
    const float* src  = wpf + uint64_t(row) * S;
    float        amax = 0.0f;
    for (uint32_t i = lane; i < S; i += 32u) amax = fmaxf(amax, fabsf(src[i]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, off));
    const float scale = amax > 0.0f ? div_rn(amax, 448.0f) : 1.0f;
    uint8_t*    dst   = wp + uint64_t(row) * S;
    for (uint32_t i = lane; i < S; i += 32u)
        dst[i] = uint8_t(__nv_cvt_float_to_fp8(div_rn(src[i], scale), __NV_SATFINITE, __NV_E4M3));
    if (lane == 0u) wsc[row] = scale;
}

// =====================================================================================================================
// Runtime kernels
// =====================================================================================================================
// (1) h_proj [R, S] = h [R, D] @ P^T (approximate FP32). One warp per basis row s; grid ceil(S / 8).
__launch_bounds__(kThreads)
__global__ void mg_df_screen_project_kernel(const uint16_t* __restrict__ h, const uint16_t* __restrict__ P, uint32_t D,
                                            uint32_t S, uint32_t R, float* __restrict__ hp) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s    = blockIdx.x * (kThreads / 32u) + (threadIdx.x >> 5);
    if (s >= S) return;  // whole warp
    float acc[kRmax];
#pragma unroll
    for (uint32_t r = 0; r < kRmax; ++r) acc[r] = 0.0f;
    const uint4*   prow = reinterpret_cast<const uint4*>(P + uint64_t(s) * D);
    const uint32_t C    = D / 8u;
    for (uint32_t c = lane; c < C; c += 32u) {
        float pf[8];
        unpack8(__ldg(prow + c), pf);
#pragma unroll
        for (uint32_t r = 0; r < kRmax; ++r) {
            if (r < R) {
                float xf[8];
                unpack8(__ldg(reinterpret_cast<const uint4*>(h + uint64_t(r) * D) + c), xf);
                float a = acc[r];
#pragma unroll
                for (uint32_t e = 0; e < 8u; ++e) a = fmaf(xf[e], pf[e], a);
                acc[r] = a;
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < kRmax; ++r) {
        if (r < R) {
            const float tot = warp_sum_fast(acc[r]);
            if (lane == r) hp[uint64_t(r) * S + s] = tot;
        }
    }
}

// (2) Screen: CTA b scores vocab slice [b L, min(Vl, (b + 1) L)) (L = ceil(Vl / kMgDfScreenCtas)) for all rows and keeps
// the per-row top kMgDfScreenPerCta (32) by cand_key in shared memory. One warp per vocab row (coalesced FP8 row,
// lane-strided 4-byte words), sub-slices of kSub rows, then a warp per output row merges the sub-slice into its running
// list (32 rounds of warp max over per-lane sorted 5-key stacks). cand [R][kMgDfScreenCtas][32] keys (0 = absent).
__launch_bounds__(kThreads)
__global__ void mg_df_screen_select_kernel(const float* __restrict__ hp, const uint8_t* __restrict__ wp,
                                           const float* __restrict__ wsc, uint32_t Vl, uint32_t S, uint32_t R,
                                           uint64_t* __restrict__ cand) {
    __shared__ __align__(16) float hp_s[kRmax * kMgDfScreenMaxRank];  // [r][S] (32 KB at S = 512)
    __shared__ float               sc_s[kRmax * kSub];                // [r][j] sub-slice scores
    __shared__ uint64_t            run_s[kRmax * kMgDfScreenPerCta];  // [r][lane] running top-32 keys
    const uint32_t                 tid  = threadIdx.x;
    const uint32_t                 lane = tid & 31u;
    const uint32_t                 warp = tid >> 5;
    for (uint32_t i = tid; i < R * S; i += kThreads) hp_s[i] = hp[i];
    for (uint32_t i = tid; i < kRmax * kMgDfScreenPerCta; i += kThreads) run_s[i] = 0ull;
    const uint32_t L  = (Vl + kMgDfScreenCtas - 1u) / kMgDfScreenCtas;
    const uint64_t b0 = uint64_t(blockIdx.x) * L;
    const uint32_t v0 = b0 < Vl ? uint32_t(b0) : Vl;
    const uint32_t v1 = uint64_t(v0) + L < Vl ? v0 + L : Vl;
    const uint32_t nw = S / 128u;  // 4-byte words per lane per vocab row (S in {128, 256, 512})
    const uint32_t s4 = S / 4u;
    for (uint32_t sub = v0; sub < v1; sub += kSub) {
        __syncthreads();  // init visible (first pass) / previous merge done with sc_s
        const uint32_t nv = v1 - sub < kSub ? v1 - sub : kSub;
        for (uint32_t j = warp; j < nv; j += kThreads / 32u) {
            const uint32_t v = sub + j;
            float          acc[kRmax];
#pragma unroll
            for (uint32_t r = 0; r < kRmax; ++r) acc[r] = 0.0f;
            const uint32_t* row = reinterpret_cast<const uint32_t*>(wp + uint64_t(v) * S);
            for (uint32_t k = 0; k < nw; ++k) {
                const uint32_t wi = k * 32u + lane;
                const uint32_t wd = __ldg(row + wi);
                const float    f0 = e4m3f(wd & 0xFFu);
                const float    f1 = e4m3f((wd >> 8) & 0xFFu);
                const float    f2 = e4m3f((wd >> 16) & 0xFFu);
                const float    f3 = e4m3f(wd >> 24);
#pragma unroll
                for (uint32_t r = 0; r < kRmax; ++r) {
                    if (r < R) {
                        const float4 hv = reinterpret_cast<const float4*>(hp_s)[r * s4 + wi];
                        float        a  = acc[r];
                        a               = fmaf(f0, hv.x, a);
                        a               = fmaf(f1, hv.y, a);
                        a               = fmaf(f2, hv.z, a);
                        a               = fmaf(f3, hv.w, a);
                        acc[r]          = a;
                    }
                }
            }
            const float scale = __ldg(wsc + v);
#pragma unroll
            for (uint32_t r = 0; r < kRmax; ++r) {
                if (r < R) {
                    const float tot = warp_sum_fast(acc[r]);
                    if (lane == r) sc_s[r * kSub + j] = tot * scale;
                }
            }
        }
        __syncthreads();
        for (uint32_t r = warp; r < R; r += kThreads / 32u) {
            uint64_t k[5];
            k[0] = run_s[r * kMgDfScreenPerCta + lane];
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t j = lane + 32u * i;
                k[1u + i]        = j < nv ? cand_key(sc_s[r * kSub + j], sub + j) : 0ull;
            }
            // sort the lane's 5 keys descending (bubble network, compile-time indices)
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
#pragma unroll
                for (uint32_t q = 0; q < 4u - i; ++q) {
                    const uint64_t x = k[q], y = k[q + 1u];
                    k[q]             = x > y ? x : y;
                    k[q + 1u]        = x > y ? y : x;
                }
            }
            uint64_t mine = 0ull;
            for (uint32_t o = 0; o < kMgDfScreenPerCta; ++o) {
                const uint64_t m = warp_max_u64(k[0]);
                if (m == 0ull) break;  // warp-uniform: nothing left
                if (k[0] == m) {       // unique owner (keys carry distinct ids)
                    k[0] = k[1];
                    k[1] = k[2];
                    k[2] = k[3];
                    k[3] = k[4];
                    k[4] = 0ull;
                }
                if (lane == o) mine = m;
            }
            run_s[r * kMgDfScreenPerCta + lane] = mine;
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < R * kMgDfScreenPerCta; i += kThreads) {
        const uint32_t r = i / kMgDfScreenPerCta, q = i - r * kMgDfScreenPerCta;
        cand[(uint64_t(r) * kMgDfScreenCtas + blockIdx.x) * kMgDfScreenPerCta + q] = run_s[i];
    }
}

// (3) Shortlist: per row, bitonic sort (descending) of the kMgDfScreenPool candidate keys, ids of the first M
// (absent => -1). Grid R, 1024 threads.
__launch_bounds__(kSortThreads)
__global__ void mg_df_screen_shortlist_kernel(const uint64_t* __restrict__ cand, uint32_t M,
                                              int32_t* __restrict__ sl) {
    __shared__ uint64_t s[kMgDfScreenPool];  // 32 KB
    const uint32_t      r   = blockIdx.x;
    const uint32_t      tid = threadIdx.x;
    for (uint32_t i = tid; i < kMgDfScreenPool; i += kSortThreads) s[i] = cand[uint64_t(r) * kMgDfScreenPool + i];
    __syncthreads();
    for (uint32_t k = 2u; k <= kMgDfScreenPool; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = tid; i < kMgDfScreenPool; i += kSortThreads) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t a    = s[i];
                    const uint64_t b    = s[ixj];
                    const bool     desc = (i & k) == 0u;
                    if (desc ? a < b : a > b) {
                        s[i]   = b;
                        s[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (uint32_t i = tid; i < M; i += kSortThreads) {
        const uint64_t key            = s[i];
        sl[uint64_t(r) * M + i] = key == 0ull ? -1 : int32_t(~uint32_t(key & 0xFFFFFFFFull));
    }
}

// (4) Exact rescore: warp per (row r, shortlist slot m): the F32 logit of mg_nvfp4_gemv_exact (vec path) for column id,
// operation for operation (lane-strided 32-element chunks, decode8 order, fma.rn lo / hi per BF16 pair, xor 16 .. 1
// add.rn, mul.rn by scalar_scale). Grid (ceil(M / 8), R).
__launch_bounds__(kThreads)
__global__ void mg_df_screen_rescore_kernel(const uint16_t* __restrict__ h, const uint8_t* __restrict__ w,
                                            const uint8_t* __restrict__ sb, float s2, uint32_t K, uint32_t M,
                                            const int32_t* __restrict__ sl, float* __restrict__ rv,
                                            int32_t* __restrict__ ri) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.y;
    const uint32_t m    = blockIdx.x * (kThreads / 32u) + (threadIdx.x >> 5);
    if (m >= M) return;  // whole warp
    const uint64_t o  = uint64_t(r) * M + m;
    const int32_t  id = sl[o];
    if (id < 0) {
        if (lane == 0u) {
            rv[o] = neg_inf();
            ri[o] = -1;
        }
        return;
    }
    const uint4*   wrow = reinterpret_cast<const uint4*>(w + uint64_t(id) * (K / 2u));
    const uint8_t* srow = sb + uint64_t(id) * (K / 16u);
    const uint4*   xr   = reinterpret_cast<const uint4*>(h + uint64_t(r) * K);
    const uint32_t C    = K / 32u;
    float          a    = 0.0f;
    for (uint32_t c = lane; c < C; c += 32u) {
        const uint4 wq = __ldg(wrow + c);
        const float s0 = e4m3f(__ldg(srow + 2u * c));
        const float s1 = e4m3f(__ldg(srow + 2u * c + 1u));
        float       wf[32];
        const uint32_t ww[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const float sc = q < 2u ? s0 : s1;
#pragma unroll
            for (uint32_t bb = 0; bb < 4u; ++bb) {
                const uint32_t byte       = (ww[q] >> (8u * bb)) & 0xFFu;
                wf[8u * q + 2u * bb]      = mul_rn(e2m1f(byte & 15u), sc);
                wf[8u * q + 2u * bb + 1u] = mul_rn(e2m1f(byte >> 4), sc);
            }
        }
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const uint4    xv    = __ldg(xr + 4u * c + q);
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                a = fma_rn(__uint_as_float(xw[e] << 16), wf[8u * q + 2u * e], a);
                a = fma_rn(__uint_as_float(xw[e] & 0xFFFF0000u), wf[8u * q + 2u * e + 1u], a);
            }
        }
    }
    const float y = mul_rn(warp_sum_rn(a), s2);
    if (lane == 0u) {
        rv[o] = y;
        ri[o] = id;
    }
}

// (5) Final exact top-16 per row over the M rescored candidates (integer keys == mg_df_better). Grid R, 256 threads,
// kFinSlots candidates per thread; 16 rounds of block max, the (unique) owner writes the slot.
__launch_bounds__(kThreads)
__global__ void mg_df_screen_final_kernel(const float* __restrict__ rv, const int32_t* __restrict__ ri, uint32_t M,
                                          int32_t vocab_offset, int32_t* __restrict__ out_ids,
                                          float* __restrict__ out_vals) {
    __shared__ uint64_t red[kThreads / 32u];
    const uint32_t      r    = blockIdx.x;
    const uint32_t      tid  = threadIdx.x;
    const uint32_t      lane = tid & 31u;
    uint64_t            key[kFinSlots];
    float               val[kFinSlots];
    int32_t             idv[kFinSlots];
#pragma unroll
    for (uint32_t i = 0; i < kFinSlots; ++i) {
        const uint32_t m = tid + kThreads * i;
        key[i]           = 0ull;
        val[i]           = neg_inf();
        idv[i]           = -1;
        if (m < M) {
            const int32_t id = ri[uint64_t(r) * M + m];
            if (id >= 0) {
                val[i] = sanitize(rv[uint64_t(r) * M + m]);
                idv[i] = id;
                key[i] = cand_key(val[i], uint32_t(id));
            }
        }
    }
    for (uint32_t j = 0; j < kTop; ++j) {
        uint64_t best = key[0];
#pragma unroll
        for (uint32_t i = 1; i < kFinSlots; ++i) best = key[i] > best ? key[i] : best;
        best = warp_max_u64(best);
        __syncthreads();  // previous round's readers are done with red
        if (lane == 0u) red[tid >> 5] = best;
        __syncthreads();
        uint64_t m = red[0];
#pragma unroll
        for (uint32_t i = 1; i < kThreads / 32u; ++i) m = red[i] > m ? red[i] : m;
        const uint64_t o = uint64_t(r) * kTop + j;
        if (m == 0ull) {  // block-uniform
            if (tid == 0u) {
                out_ids[o]  = -1;
                out_vals[o] = neg_inf();
            }
            continue;
        }
#pragma unroll
        for (uint32_t i = 0; i < kFinSlots; ++i) {
            if (key[i] == m) {
                out_ids[o]  = vocab_offset + idv[i];
                out_vals[o] = val[i];
                key[i]      = 0ull;
            }
        }
    }
}

// =====================================================================================================================
// Build host side
// =====================================================================================================================
// Device allocation released on scope exit.
struct DevMem {
    void* p = nullptr;
    DevMem() = default;
    ~DevMem() {
        if (p != nullptr) (void)cudaFree(p);
    }
    DevMem(const DevMem&)            = delete;
    DevMem& operator=(const DevMem&) = delete;
    cudaError_t alloc(uint64_t bytes) { return cudaMalloc(&p, bytes == 0u ? 1u : bytes); }
    void*       release() noexcept {
        void* q = p;
        p       = nullptr;
        return q;
    }
};

// Temporary cuBLASLt handle (only when the caller passes nullptr).
struct LtGuard {
    cublasLtHandle_t h     = nullptr;
    bool             owned = false;
    ~LtGuard() {
        if (owned && h != nullptr) (void)cublasLtDestroy(h);
    }
};

// Host splitmix64 (deterministic Omega / replacement vectors).
struct HostRng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double gauss() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

uint16_t host_f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// Column-major cuBLASLt GEMM C[m, n] = alpha * op(A) op(B) + beta * C (A / B BF16, C BF16 or F32, FP32 compute).
// a_rows x a_cols / b_rows x b_cols are the STORED (pre-op) shapes.
Status lt_gemm(const char* fn, cublasLtHandle_t lt, cudaStream_t stream, cublasOperation_t ta, cublasOperation_t tb,
               uint64_t m, uint64_t n, uint64_t k, const void* A, uint64_t lda, const void* B, uint64_t ldb, void* C,
               cudaDataType_t ctype, uint64_t ldc, float beta, void* ws, uint64_t ws_bytes) {
    cublasLtMatmulDesc_t   op   = nullptr;
    cublasLtMatrixLayout_t la   = nullptr;
    cublasLtMatrixLayout_t lb   = nullptr;
    cublasLtMatrixLayout_t lc   = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    Status                 st   = lt_status(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), fn,
                                            "cublasLtMatmulDescCreate");
    if (st.ok())
        st = lt_status(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), fn, "TRANSA");
    if (st.ok())
        st = lt_status(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), fn, "TRANSB");
    const uint64_t ar = ta == CUBLAS_OP_N ? m : k;
    const uint64_t ac = ta == CUBLAS_OP_N ? k : m;
    const uint64_t br = tb == CUBLAS_OP_N ? k : n;
    const uint64_t bc = tb == CUBLAS_OP_N ? n : k;
    if (st.ok()) st = lt_status(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, ar, ac, int64_t(lda)), fn, "layout A");
    if (st.ok()) st = lt_status(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, br, bc, int64_t(ldb)), fn, "layout B");
    if (st.ok()) st = lt_status(cublasLtMatrixLayoutCreate(&lc, ctype, m, n, int64_t(ldc)), fn, "layout C");
    if (st.ok()) st = lt_status(cublasLtMatmulPreferenceCreate(&pref), fn, "preference");
    if (st.ok()) {
        uint64_t wsb = ws_bytes;
        st = lt_status(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb,
                                                            sizeof(wsb)),
                       fn, "workspace preference");
    }
    cublasLtMatmulHeuristicResult_t heur{};
    int                             nres = 0;
    if (st.ok())
        st = lt_status(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &heur, &nres), fn, "heuristic");
    if (st.ok() && nres == 0) st = unsupported(fn, "cuBLASLt found no algorithm");
    if (st.ok()) {
        const float alpha = 1.0f;
        st = lt_status(cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, C, lc, &heur.algo, ws, ws_bytes,
                                      stream),
                       fn, "cublasLtMatmul");
    }
    if (pref != nullptr) (void)cublasLtMatmulPreferenceDestroy(pref);
    if (lc != nullptr) (void)cublasLtMatrixLayoutDestroy(lc);
    if (lb != nullptr) (void)cublasLtMatrixLayoutDestroy(lb);
    if (la != nullptr) (void)cublasLtMatrixLayoutDestroy(la);
    if (op != nullptr) (void)cublasLtMatmulDescDestroy(op);
    return st;
}

double dot_d(const double* a, const double* b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Two-pass modified Gram-Schmidt of the S rows of Q [S, D] (in place, FP64). A row whose residual collapses (rank-
// deficient W, < 1e-9 of its norm) is replaced by a seeded Gaussian vector and re-orthogonalized.
void host_mgs(std::vector<double>& Q, uint32_t S, uint32_t D) {
    HostRng rng{0x4D47444653435245ULL};  // "MGDFSCRE"
    for (uint32_t i = 0; i < S; ++i) {
        double* q = Q.data() + uint64_t(i) * D;
        for (uint32_t attempt = 0; attempt < 8u; ++attempt) {
            const double n0 = std::sqrt(dot_d(q, q, D));
            for (uint32_t pass = 0; pass < 2u; ++pass) {
                for (uint32_t j = 0; j < i; ++j) {
                    const double* p = Q.data() + uint64_t(j) * D;
                    const double  c = dot_d(p, q, D);
                    for (uint32_t d = 0; d < D; ++d) q[d] -= c * p[d];
                }
            }
            const double n1 = std::sqrt(dot_d(q, q, D));
            if (std::isfinite(n1) && n1 > 0.0 && n1 > 1e-9 * n0) {
                const double inv = 1.0 / n1;
                for (uint32_t d = 0; d < D; ++d) q[d] *= inv;
                break;
            }
            for (uint32_t d = 0; d < D; ++d) q[d] = rng.gauss();
        }
    }
}

} // namespace

// =====================================================================================================================
// Env helpers
// =====================================================================================================================
// Opt-in (Wave E-A: default OFF, the real lm_head is full-rank); the legacy kill switch still wins.
bool mg_df_head_screen_enabled() noexcept {
    return env_flag_set(kMgDfHeadScreenEnv) && !env_flag_set(kMgNoDfHeadScreenEnv);
}

uint32_t mg_df_screen_rank_from_env() noexcept {
    const uint32_t v = env_u32(kMgDfScreenRankEnv, kMgDfScreenDefaultRank);
    return mg_df_screen_rank_ok(v) ? v : kMgDfScreenDefaultRank;
}

uint32_t mg_df_screen_m_from_env() noexcept {
    const uint32_t v = env_u32(kMgDfScreenMEnv, kMgDfScreenDefaultM);
    return (v >= kMgDfScreenEnvMinM && v <= kMgDfScreenMaxM) ? v : kMgDfScreenDefaultM;
}

// =====================================================================================================================
// MgDfHeadScreen
// =====================================================================================================================
MgDfHeadScreen::~MgDfHeadScreen() { free(); }

MgDfHeadScreen::MgDfHeadScreen(MgDfHeadScreen&& o) noexcept
    : P_bf16(o.P_bf16), W_proj_fp8(o.W_proj_fp8), W_scale_f32(o.W_scale_f32), vocab_local(o.vocab_local),
      d_model(o.d_model), rank_S(o.rank_S), ortho_err(o.ortho_err) {
    o.P_bf16      = nullptr;
    o.W_proj_fp8  = nullptr;
    o.W_scale_f32 = nullptr;
    o.vocab_local = 0u;
    o.d_model     = 0u;
    o.rank_S      = 0u;
    o.ortho_err   = 0.0;
}

MgDfHeadScreen& MgDfHeadScreen::operator=(MgDfHeadScreen&& o) noexcept {
    if (this != &o) {
        free();
        P_bf16        = o.P_bf16;
        W_proj_fp8    = o.W_proj_fp8;
        W_scale_f32   = o.W_scale_f32;
        vocab_local   = o.vocab_local;
        d_model       = o.d_model;
        rank_S        = o.rank_S;
        ortho_err     = o.ortho_err;
        o.P_bf16      = nullptr;
        o.W_proj_fp8  = nullptr;
        o.W_scale_f32 = nullptr;
        o.vocab_local = 0u;
        o.d_model     = 0u;
        o.rank_S      = 0u;
        o.ortho_err   = 0.0;
    }
    return *this;
}

void MgDfHeadScreen::free() noexcept {
    if (P_bf16 != nullptr) (void)cudaFree(P_bf16);
    if (W_proj_fp8 != nullptr) (void)cudaFree(W_proj_fp8);
    if (W_scale_f32 != nullptr) (void)cudaFree(W_scale_f32);
    P_bf16      = nullptr;
    W_proj_fp8  = nullptr;
    W_scale_f32 = nullptr;
    vocab_local = 0u;
    d_model     = 0u;
    rank_S      = 0u;
    ortho_err   = 0.0;
}

// =====================================================================================================================
// Build
// =====================================================================================================================
Status mg_df_head_screen_build(cudaStream_t stream, void* lt_handle, const MgNvfp4Weight& lm_w, uint32_t rank_S,
                               MgDfHeadScreen* out) {
    constexpr const char* fn = "mg_df_head_screen_build";
    if (out == nullptr) return bad(fn, "out == nullptr");
    out->free();
    if (lm_w.w == nullptr || lm_w.s_block == nullptr) return bad(fn, "null weight pointer");
    if (lm_w.n == 0u || lm_w.k == 0u || lm_w.k % 16u != 0u) return bad(fn, "lm_w.n == 0 or lm_w.k % 16 != 0");
    if (!mg_df_screen_rank_ok(rank_S)) return bad(fn, "rank_S must be 128, 256 or 512");
    if (rank_S > lm_w.k) return bad(fn, "rank_S > lm_w.k");
    const uint32_t S = rank_S, D = lm_w.k, Vl = lm_w.n;

    // Tile rows: W_blk BF16 <= 32 MB, the [tile_n, S] Y / W_proj tile (FP32) <= 4 MB, <= 4096, multiple of 16.
    uint64_t tn = std::min<uint64_t>(4096u, (32ull << 20) / (uint64_t(D) * 2u));
    tn          = std::min<uint64_t>(tn, (4ull << 20) / (uint64_t(S) * 4u));
    tn &= ~uint64_t(15u);
    if (tn < 16u) return unsupported(fn, "d_model too large for a 16-row 32 MB dequant tile");
    const uint32_t tile_n = static_cast<uint32_t>(std::min<uint64_t>(tn, Vl));

    LtGuard lt;
    lt.h = static_cast<cublasLtHandle_t>(lt_handle);
    if (lt.h == nullptr) {
        if (Status st = lt_status(cublasLtCreate(&lt.h), fn, "cublasLtCreate"); !st.ok()) return st;
        lt.owned = true;
    }

    // Outputs (moved into *out on success; freed by the guards otherwise).
    DevMem d_P, d_Wp, d_sc;
    // Temporaries (<= 64 MB total).
    DevMem d_Wb, d_om, d_Z, d_YT, d_ws;
    const uint64_t ws_bytes = 4ull << 20;
    const uint64_t wb_bytes = uint64_t(tile_n) * D * 2u;
    const uint64_t om_bytes = uint64_t(S) * D * 2u;
    const uint64_t z_bytes  = uint64_t(S) * D * 4u;
    const uint64_t yt_bytes = uint64_t(tile_n) * S * 4u;  // Y (BF16, pass 1) / W_proj tile (FP32, pass 2)
    static_assert(kMgDfScreenBuildTempMax >= (32ull << 20) + (14ull << 20) + (7ull << 20) + (4ull << 20) + (4ull << 20),
                  "temp budget");
    cudaError_t e = cudaSuccess;
    if ((e = d_P.alloc(om_bytes)) != cudaSuccess || (e = d_Wp.alloc(uint64_t(Vl) * S)) != cudaSuccess ||
        (e = d_sc.alloc(uint64_t(Vl) * 4u)) != cudaSuccess || (e = d_Wb.alloc(wb_bytes)) != cudaSuccess ||
        (e = d_om.alloc(om_bytes)) != cudaSuccess || (e = d_Z.alloc(z_bytes)) != cudaSuccess ||
        (e = d_YT.alloc(yt_bytes)) != cudaSuccess || (e = d_ws.alloc(ws_bytes)) != cudaSuccess) {
        (void)cudaGetLastError();
        return cuda_err(fn, "cudaMalloc", e);
    }

    // Omega: seeded Rademacher +-1 (exact in BF16), [S, D] row-major.
    {
        std::vector<uint16_t> om(uint64_t(S) * D);
        HostRng               rng{0x4D474446534F4D47ULL};
        for (uint64_t i = 0; i < om.size(); i += 64u) {
            const uint64_t bits = rng.next();
            const uint64_t lim  = std::min<uint64_t>(64u, om.size() - i);
            for (uint64_t b = 0; b < lim; ++b) om[i + b] = ((bits >> b) & 1u) != 0u ? uint16_t(0xBF80u) : uint16_t(0x3F80u);
        }
        if ((e = cudaMemcpyAsync(d_om.p, om.data(), om_bytes, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
            (e = cudaMemsetAsync(d_Z.p, 0, z_bytes, stream)) != cudaSuccess ||
            (e = cudaStreamSynchronize(stream)) != cudaSuccess)
            return cuda_err(fn, "Omega upload", e);
    }

    const auto dequant = [&](uint32_t n0, uint32_t nt) -> Status {
        const uint64_t total = uint64_t(nt) * (D / 2u);
        const uint32_t grid  = static_cast<uint32_t>(std::min<uint64_t>((total + kThreads - 1u) / kThreads, 65535ull * 4u));
        mg_df_screen_dequant_kernel<<<grid, kThreads, 0, stream>>>(lm_w.w, lm_w.s_block, D, n0, nt,
                                                                   static_cast<uint32_t*>(d_Wb.p));
        return launch_status(fn);
    };

    // ---- Pass 1: Z [D, S] (col-major, ld D == row-major [S, D]) += W_blk^T (W_blk Omega^T)
    for (uint32_t n0 = 0; n0 < Vl; n0 += tile_n) {
        const uint32_t nt = std::min(tile_n, Vl - n0);
        if (Status st = dequant(n0, nt); !st.ok()) return st;
        // Y^T [S, nt] (ld S, BF16) = Omega [S, D] . W_blk^T [D, nt]
        if (Status st = lt_gemm(fn, lt.h, stream, CUBLAS_OP_T, CUBLAS_OP_N, S, nt, D, d_om.p, D, d_Wb.p, D, d_YT.p,
                                CUDA_R_16BF, S, 0.0f, d_ws.p, ws_bytes);
            !st.ok())
            return st;
        // Z [D, S] (ld D, F32) += W_blk^T [D, nt] . Y [nt, S]
        if (Status st = lt_gemm(fn, lt.h, stream, CUBLAS_OP_N, CUBLAS_OP_T, D, S, nt, d_Wb.p, D, d_YT.p, S, d_Z.p,
                                CUDA_R_32F, D, 1.0f, d_ws.p, ws_bytes);
            !st.ok())
            return st;
    }

    // ---- Host: orthonormal basis P [S, D] (FP64 two-pass MGS), BF16 upload
    MgDfHeadScreen res;
    {
        std::vector<float> zh(uint64_t(S) * D);
        if ((e = cudaMemcpyAsync(zh.data(), d_Z.p, z_bytes, cudaMemcpyDeviceToHost, stream)) != cudaSuccess ||
            (e = cudaStreamSynchronize(stream)) != cudaSuccess)
            return cuda_err(fn, "Z download", e);
        std::vector<double> q(zh.begin(), zh.end());
        host_mgs(q, S, D);
        double err = 0.0;
        for (uint32_t i = 0; i < S; ++i)
            for (uint32_t j = 0; j <= i; ++j) {
                const double dd = dot_d(q.data() + uint64_t(i) * D, q.data() + uint64_t(j) * D, D);
                err             = std::max(err, std::fabs(dd - (i == j ? 1.0 : 0.0)));
            }
        res.ortho_err = err;
        std::vector<uint16_t> pb(q.size());
        for (uint64_t i = 0; i < q.size(); ++i) pb[i] = host_f2bf(float(q[i]));
        if ((e = cudaMemcpyAsync(d_P.p, pb.data(), om_bytes, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
            (e = cudaStreamSynchronize(stream)) != cudaSuccess)
            return cuda_err(fn, "P upload", e);
    }

    // ---- Pass 2: W_proj_blk [nt, S] = W_blk P_bf16^T (F32) -> per-row FP8 E4M3 + scale
    for (uint32_t n0 = 0; n0 < Vl; n0 += tile_n) {
        const uint32_t nt = std::min(tile_n, Vl - n0);
        if (Status st = dequant(n0, nt); !st.ok()) return st;
        if (Status st = lt_gemm(fn, lt.h, stream, CUBLAS_OP_T, CUBLAS_OP_N, S, nt, D, d_P.p, D, d_Wb.p, D, d_YT.p,
                                CUDA_R_32F, S, 0.0f, d_ws.p, ws_bytes);
            !st.ok())
            return st;
        const uint32_t grid = (nt + kThreads / 32u - 1u) / (kThreads / 32u);
        mg_df_screen_quant_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const float*>(d_YT.p), nt, S,
                                                                 static_cast<uint8_t*>(d_Wp.p) + uint64_t(n0) * S,
                                                                 static_cast<float*>(d_sc.p) + n0);
        if (Status st = launch_status(fn); !st.ok()) return st;
    }
    if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) return cuda_err(fn, "build sync", e);

    res.P_bf16      = static_cast<uint16_t*>(d_P.release());
    res.W_proj_fp8  = static_cast<uint8_t*>(d_Wp.release());
    res.W_scale_f32 = static_cast<float*>(d_sc.release());
    res.vocab_local = Vl;
    res.d_model     = D;
    res.rank_S      = S;
    *out            = std::move(res);
    return Status::Ok();  // temporaries freed by their guards
}

// =====================================================================================================================
// Runtime
// =====================================================================================================================
uint64_t mg_df_head_screen_scratch_bytes(uint32_t rows, uint32_t rank_S, uint32_t shortlist_M) noexcept {
    return scr_layout(rows, rank_S, shortlist_M).total;
}

Status mg_df_head_screen_top16(cudaStream_t stream, const uint16_t* h_bf16, const MgDfHeadScreen& screen,
                               const MgNvfp4Weight& lm_w, uint32_t rows, int32_t vocab_offset, uint32_t shortlist_M,
                               void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32, float* out_vals_f32) {
    constexpr const char* fn = "mg_df_head_screen_top16";
    if (rows == 0u) return Status::Ok();
    if (rows > kRmax) return bad(fn, "rows must be 1..16");
    if (shortlist_M < kMgDfScreenMinM || shortlist_M > kMgDfScreenMaxM) return bad(fn, "shortlist_M must be 16..1024");
    if (!screen.valid()) return bad(fn, "screen not built");
    if (screen.vocab_local != lm_w.n || screen.d_model != lm_w.k) return bad(fn, "screen built for another lm_w shape");
    if (h_bf16 == nullptr || lm_w.w == nullptr || lm_w.s_block == nullptr || scratch == nullptr ||
        out_ids_i32 == nullptr || out_vals_f32 == nullptr)
        return bad(fn, "null pointer");
    if (!aligned(h_bf16, 16u)) return bad(fn, "h_bf16 must be 16-byte aligned");
    if (!aligned(scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (!aligned(out_ids_i32, 4u) || !aligned(out_vals_f32, 4u)) return bad(fn, "outputs must be 4-byte aligned");
    if (vocab_offset < 0 || int64_t(vocab_offset) + int64_t(lm_w.n) > int64_t(INT32_MAX))
        return bad(fn, "vocab_offset < 0 or vocab_offset + vocab_local > INT32_MAX");
    if (lm_w.k % 32u != 0u || !aligned(lm_w.w, 16u))
        return unsupported(fn, "exact rescore needs lm_w.k % 32 == 0 and a 16-byte aligned lm_w.w");
    const uint32_t  S = screen.rank_S, D = lm_w.k;
    const ScrLayout L = scr_layout(rows, S, shortlist_M);
    if (scratch_bytes < L.total) return bad(fn, "scratch_bytes < mg_df_head_screen_scratch_bytes(rows, S, M)");
    const uint32_t M = std::min(shortlist_M, lm_w.n);

    uint8_t* const base = static_cast<uint8_t*>(scratch);
    float* const    hp   = reinterpret_cast<float*>(base + L.hp);
    uint64_t* const cand = reinterpret_cast<uint64_t*>(base + L.cand);
    int32_t* const  sl   = reinterpret_cast<int32_t*>(base + L.sl);
    float* const    rv   = reinterpret_cast<float*>(base + L.rv);
    int32_t* const  ri   = reinterpret_cast<int32_t*>(base + L.ri);

    mg_df_screen_project_kernel<<<(S + 7u) / 8u, kThreads, 0, stream>>>(h_bf16, screen.P_bf16, D, S, rows, hp);
    if (Status st = launch_status(fn); !st.ok()) return st;
    mg_df_screen_select_kernel<<<kMgDfScreenCtas, kThreads, 0, stream>>>(hp, screen.W_proj_fp8, screen.W_scale_f32,
                                                                        lm_w.n, S, rows, cand);
    if (Status st = launch_status(fn); !st.ok()) return st;
    mg_df_screen_shortlist_kernel<<<rows, kSortThreads, 0, stream>>>(cand, M, sl);
    if (Status st = launch_status(fn); !st.ok()) return st;
    mg_df_screen_rescore_kernel<<<dim3((M + 7u) / 8u, rows), kThreads, 0, stream>>>(
        h_bf16, lm_w.w, lm_w.s_block, lm_w.scalar_scale, D, M, sl, rv, ri);
    if (Status st = launch_status(fn); !st.ok()) return st;
    mg_df_screen_final_kernel<<<rows, kThreads, 0, stream>>>(rv, ri, M, vocab_offset, out_ids_i32, out_vals_f32);
    return launch_status(fn);
}

Status mg_df_screen_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_df_screen_kernel_attrs_for_test", "null out");
    const void* fns[] = {
        reinterpret_cast<const void*>(&mg_df_screen_dequant_kernel),
        reinterpret_cast<const void*>(&mg_df_screen_quant_kernel),
        reinterpret_cast<const void*>(&mg_df_screen_project_kernel),
        reinterpret_cast<const void*>(&mg_df_screen_select_kernel),
        reinterpret_cast<const void*>(&mg_df_screen_shortlist_kernel),
        reinterpret_cast<const void*>(&mg_df_screen_rescore_kernel),
        reinterpret_cast<const void*>(&mg_df_screen_final_kernel),
    };
    constexpr uint32_t count = static_cast<uint32_t>(sizeof(fns) / sizeof(fns[0]));
    static_assert(count == kMgDfScreenNumKernels, "audit list");
    uint32_t mx_lb   = 0u;
    uint32_t mx_regs = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return cuda_err("mg_df_screen_kernel_attrs_for_test", "cudaFuncGetAttributes", e);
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
