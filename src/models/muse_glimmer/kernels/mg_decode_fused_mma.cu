// src/models/muse_glimmer/kernels/mg_decode_fused_mma.cu — Muse-Glimmer-1.5 fused decode / verify W4A16 warp-MMA
// kernels (sm_121a; `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, NO tcgen05 / TMEM). Contract:
// mg_decode_fused_mma.hpp.
//
// ONE templated kernel, mg_w4f_kernel<kEpi, kP, kD, kR1>, serves every launcher:
//   * kP  (1 | 2)  : n8 weight tiles per warp. kP = 2 pairs two weights of identical (N, K) (q + gate, k + v,
//                    mlp_gate + mlp_up): the warp loads ONE set of x fragments per chunk and feeds both tiles, each
//                    with its own accumulator chain (x read once per pair, half the A-fragment traffic).
//   * kD           : weight prefetch depth (register ring of kD chunks, ld.global.nc.L1::no_allocate.v4). x
//                    fragments (L1 / L2 resident) are prefetched one chunk ahead. kD only reorders LOADS.
//   * kR1          : R == 1 specialisation — the rows-8..15 A fragments are compile-time zero registers (no loads, 16
//                    fewer live registers) which buys a deeper weight ring. The MMA operands are the very values the
//                    generic kernel uses at R == 1 => same bits.
//   * kEpi         : Store (BF16 / F32 out), SwiGLU (kP = 2: gate, up -> silu(g) * u, BF16 out), Argmax (kP = 1:
//                    per-CTA (value, id) partials; mg_w4f_argmax_final_kernel reduces them per row).
// Each CTA belongs to one "segment" (a weight pair / single weight with its own N and (kWN, kWK) = tiling of
// mg_nvfp4_w4a16_r16_mma for that N), so one launch can mix q / gate CTAs with k / v CTAs. Per n8 tile the arithmetic
// is EXACTLY mg_mma.cu's mg_nvfp4_w4a16_mma_kernel<kWN, kWK> (fragment layout, chunk -> warp map, step order, the
// fixed K-split reduction and the scalar-scale multiply), hence BITWISE equal to mg_nvfp4_w4a16_r16_mma.
//
// This is a `*_mma.cu` TU (--use_fast_math => ftz, approximate division, expf -> __expf). Every numerically relevant
// FP32 operation is therefore explicit non-ftz PTX (mul.rn / add.rn / div.rn), the SwiGLU exp calls libdevice
// __nv_expf directly (the function mg_exact.cu's expf lowers to; see the header for the FTZ argument), and the argmax
// compares integer keys (an ftz `setp` would treat subnormal logits as 0).

#include "mg_decode_fused_mma.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

// libdevice IEEE expf (<= 2 ulp; the same entry point strict TUs reach through `expf`). Declared here because the
// fast-math headers map `expf` to `__expf`.
extern "C" __device__ float __nv_expf(float);

namespace stator::muse_glimmer::kernels {

namespace {

Status bad(const char* fn, const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what);
}
Status unsupported(const char* fn, const char* what) {
    return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": " + what);
}
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::CudaError, std::string(fn) + ": " + cudaGetErrorString(e));
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
// [a, a + an) and [b, b + bn) intersect (byte ranges).
bool overlaps(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t ao = reinterpret_cast<uintptr_t>(a), bo = reinterpret_cast<uintptr_t>(b);
    return ao < bo + bn && bo < ao + an;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers (bit-identical copies of mg_mma.cu's W4A16 helpers; separate TU, anonymous namespace)
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }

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
    __trap();
#endif
}

__device__ __forceinline__ uint32_t w4_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// Exact BF16x2 product (e2m1 * e4m3 is exactly representable; + (-0) keeps signed zeros / NaN).
__device__ __forceinline__ uint32_t w4_bf2_mul(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    return d;
#else
    const float lo = __uint_as_float(a << 16) * __uint_as_float(b << 16);
    const float hi = __uint_as_float(a & 0xFFFF0000u) * __uint_as_float(b & 0xFFFF0000u);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
#endif
}

// float8_e4m3fn byte -> BF16 bits (exact; == bf16(mg_e4m3_value(b))).
__device__ __forceinline__ uint32_t w4_e4m3_bf16(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    uint32_t       r   = (mag << 4) + 0x3C00u;
    if (mag < 8u) r = __float_as_uint(__fmul_rn(__uint2float_rn(mag), 0.001953125f)) >> 16;
    if (mag == 0x7Fu) r = 0x7FC0u;
    return r | ((b & 0x80u) << 8);
}

// 8 E2M1 nibbles x BF16 block scale -> 4 BF16 pairs (prmt LUT; identical to mg_mma.cu w4_decode8).
__device__ __forceinline__ void w4_decode8(uint32_t w, uint32_t s2, uint32_t* o) {
    constexpr uint32_t kLoA = 0xC0800000u;
    constexpr uint32_t kLoB = 0xC0804000u;
    constexpr uint32_t kHiA = 0x3F3F3F00u;
    constexpr uint32_t kHiB = 0x40404040u;
    const uint32_t     sel0 = w & 0x7777u;
    const uint32_t     sel1 = (w >> 16) & 0x7777u;
    const uint32_t     l0 = w4_prmt(kLoA, kLoB, sel0), h0 = w4_prmt(kHiA, kHiB, sel0);
    const uint32_t     l1 = w4_prmt(kLoA, kLoB, sel1), h1 = w4_prmt(kHiA, kHiB, sel1);
    const uint32_t     w4 = w << 4;
    const uint32_t     m0 = w4_prmt(l0, h0, 0x5140u) | (w4_prmt(w4, w, 0xC080u) & 0x80008000u);
    const uint32_t     m1 = w4_prmt(l0, h0, 0x7362u) | (w4_prmt(w4, w, 0xD090u) & 0x80008000u);
    const uint32_t     m2 = w4_prmt(l1, h1, 0x5140u) | (w4_prmt(w4, w, 0xE0A0u) & 0x80008000u);
    const uint32_t     m3 = w4_prmt(l1, h1, 0x7362u) | (w4_prmt(w4, w, 0xF0B0u) & 0x80008000u);
    o[0]                  = w4_bf2_mul(m0, s2);
    o[1]                  = w4_bf2_mul(m1, s2);
    o[2]                  = w4_bf2_mul(m2, s2);
    o[3]                  = w4_bf2_mul(m3, s2);
}

// Streaming 16-byte weight load (read once: no L1 allocation, L1 stays with the re-read activations).
__device__ __forceinline__ uint4 w4_ld_stream(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4          v;
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(g));
    return v;
#else
    return __ldg(p);
#endif
}

// IEEE RN FP32 ops WITHOUT .ftz (the fast-math TU would otherwise flush / approximate).
__device__ __forceinline__ float w4_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float w4_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float w4_div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// SwiGLU of the BF16 gate / up projections == mg_exact.cu mg_swiglu_kernel:
//   bf16(__fmul_rn(__fmul_rn(g, __fdiv_rn(1, __fadd_rn(1, expf(-g)))), u)).
// -g is an exact sign flip (== neg.f32). libdevice expf: the ftz-reflected variant differs from the strict one only by
// flushing a SUBNORMAL result (g > ~87.3) or a subnormal input (=> exp == 1 either way); 1 + e is 1.0f in both cases.
__device__ __forceinline__ uint16_t w4f_swiglu(uint16_t gb, uint16_t ub) {
    const float g   = bf2f(gb);
    const float u   = bf2f(ub);
    const float e   = __nv_expf(__uint_as_float(__float_as_uint(g) ^ 0x80000000u));
    const float sig = w4_div_rn(1.0f, w4_add_rn(1.0f, e));
    return f2bf(w4_mul_rn(w4_mul_rn(g, sig), u));
}

// ---------------------------------------------------------------------------------------------------------------------
// Argmax order on FP32 BITS (no float compare => immune to ftz): key = sign-magnitude -> two's-complement order with
// -0 == +0; NaN never enters. (key, id) better <=> key larger, or equal key and smaller id == mg_argmax_better.
// "none" = (-inf, kNoId): loses to every real candidate including a real -inf.
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kNoneBits = 0xFF800000u;  // -inf
constexpr int32_t  kNoId     = 0x7FFFFFFF;

__device__ __forceinline__ int32_t am_key(uint32_t b) {
    return (b & 0x80000000u) != 0u ? -int32_t(b & 0x7FFFFFFFu) : int32_t(b);
}
__device__ __forceinline__ bool am_is_nan(uint32_t b) { return (b & 0x7FFFFFFFu) > 0x7F800000u; }
__device__ __forceinline__ void am_take(uint32_t vb, int32_t ib, uint32_t* va, int32_t* ia) {
    const int32_t kb = am_key(vb), ka = am_key(*va);
    if (kb > ka || (kb == ka && ib < *ia)) {
        *va = vb;
        *ia = ib;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused W4A16 kernel
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kThreads  = 256;  // 8 warps = kWN x kWK
constexpr uint32_t kChunk    = 128;  // K elements per warp chunk (== mg_mma.cu kW4Chunk)
constexpr uint32_t kRedSlots = 7;    // max (kWK - 1) * kWN over the tilings {8x1, 4x2, 2x4, 1x8}

constexpr int kEpiStore  = 0;
constexpr int kEpiSwiglu = 1;
constexpr int kEpiArgmax = 2;

// Weight prefetch depth (chunks in the register ring). Generic: x fragments of 16 rows take 64 registers (cur + next),
// so the ring stays shallow; R == 1 frees 32 of them. Starting points — tune with test_mg_decode_fused's bench.
constexpr uint32_t w4f_depth(uint32_t p, bool r1) { return r1 ? (p == 1u ? 6u : 4u) : (p == 1u ? 3u : 2u); }

// One CTA group: kP weights of identical (N, K) and tiling, outputs with a common ldo.
struct FSeg {
    const uint8_t* w0;
    const uint8_t* w1;
    const uint8_t* s0;
    const uint8_t* s1;
    void*          o0;
    void*          o1;
    float          sc0;
    float          sc1;
    uint32_t       N;
    uint32_t       ldo;
    uint32_t       wn;    // kWN of mg_w4f_cfg_wn(N); kWK = 8 / wn
    uint32_t       cta0;  // first CTA of this segment
};

struct FArgs {
    const uint16_t* x;
    uint32_t        ldx;
    uint32_t        K;
    uint32_t        R;        // 1..16
    uint32_t        nseg;     // 1 or 2 (CTAs >= seg1.cta0 belong to seg1)
    int             out_f32;  // kEpiStore: 1 => F32 outputs, 0 => BF16
    FSeg            seg0;
    FSeg            seg1;
    uint32_t*       pv;       // kEpiArgmax: partial value bits [16][G]
    int32_t*        pi;       //             partial local ids  [16][G]
    uint32_t        G;        //             CTAs of the launch
};

template <uint32_t kP>
struct WPtr {
    const uint4*    w[kP];  // weight row n0 + g as uint4 (chunk c, lane t: index 4 c + t)
    const uint16_t* s[kP];  // its block scales as u16  (chunk c, lane t: index 4 c + t)
};
template <uint32_t kP>
struct WSt {
    uint4    w[kP];  // 32 E2M1 nibbles: elements 32 t .. 32 t + 31 of the chunk
    uint32_t s[kP];  // their 2 E4M3 block scales
};
template <bool kR1>
struct XFr {
    uint4 a[4];  // x row g,     elements 32 t + 8 q .. + 7
    uint4 b[4];  // x row g + 8, same elements
};
template <>
struct XFr<true> {  // R == 1: rows g + 8 are never real => no registers at all
    uint4 a[4];
};

template <uint32_t kP>
__device__ __forceinline__ void w4f_wload(WSt<kP>& st, const WPtr<kP>& P, bool n_ok, uint32_t c, uint32_t t,
                                          uint32_t C, uint32_t K) {
    const bool ok = n_ok && c < C && c * kChunk + 32u * t < K;  // this lane's 32 elements exist (K % 32 == 0)
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) {
        if (ok) {
            st.w[p] = w4_ld_stream(P.w[p] + 4u * c + t);
            st.s[p] = uint32_t(__ldg(P.s[p] + 4u * c + t));
        } else {
            st.w[p] = make_uint4(0u, 0u, 0u, 0u);
            st.s[p] = 0u;
        }
    }
}

template <bool kR1>
__device__ __forceinline__ void w4f_xload(XFr<kR1>& f, const uint4* xa, const uint4* xb, bool ra, bool rb, uint32_t c,
                                          uint32_t t, uint32_t C, uint32_t K) {
    const uint4    z   = make_uint4(0u, 0u, 0u, 0u);
    const bool     seg = c < C && c * kChunk + 32u * t < K;
    const uint32_t xo  = 16u * c + 4u * t;
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        f.a[q] = (seg && ra) ? __ldg(xa + xo + q) : z;
        if constexpr (!kR1) f.b[q] = (seg && rb) ? __ldg(xb + xo + q) : z;
    }
}

// One chunk of every tile p: 8 MMA steps in mg_mma.cu's w4_compute order.
template <uint32_t kP, bool kR1>
__device__ __forceinline__ void w4f_compute(float (&acc)[kP][4], const WSt<kP>& st, const XFr<kR1>& f) {
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) {
        const uint32_t e0 = w4_e4m3_bf16(st.s[p] & 0xFFu), e1 = w4_e4m3_bf16((st.s[p] >> 8) & 0xFFu);
        const uint32_t s0 = e0 | (e0 << 16), s1 = e1 | (e1 << 16);
        const uint32_t wv[4] = {st.w[p].x, st.w[p].y, st.w[p].z, st.w[p].w};
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            uint32_t bq[4];
            w4_decode8(wv[q], q < 2u ? s0 : s1, bq);
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;  // A rows g + 8 (zero for R == 1)
            if constexpr (!kR1) {
                b0 = f.b[q].x;
                b1 = f.b[q].y;
                b2 = f.b[q].z;
                b3 = f.b[q].w;
            }
            mma_bf16(acc[p], f.a[q].x, b0, f.a[q].y, b1, bq[0], bq[1]);  // step 2q
            mma_bf16(acc[p], f.a[q].z, b2, f.a[q].w, b3, bq[2], bq[3]);  // step 2q + 1
        }
    }
}

// grid = sum of the segments' CTAs, 256 threads.
template <int kEpi, uint32_t kP, uint32_t kD, bool kR1>
__launch_bounds__(kThreads, 2)
__global__ void mg_w4f_kernel(const FArgs a) {
    static_assert(kP == 1u || kP == 2u, "1 or 2 tiles per warp");
    static_assert(kEpi != kEpiSwiglu || kP == 2u, "SwiGLU pairs gate + up");
    static_assert(kEpi != kEpiArgmax || kP == 1u, "argmax runs on one weight");
    static_assert(kD >= 1u, "prefetch depth");
    __shared__ __align__(16) float red[kRedSlots * kP * 128u];

    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    // Segment of this CTA (field-wise selects: no dynamic indexing of the parameter block).
    const bool     sg     = a.nseg > 1u && blockIdx.x >= a.seg1.cta0;
    const uint32_t N      = sg ? a.seg1.N : a.seg0.N;
    const uint32_t wn_cnt = sg ? a.seg1.wn : a.seg0.wn;
    const uint32_t wk_cnt = 8u / wn_cnt;
    const uint32_t cta    = blockIdx.x - (sg ? a.seg1.cta0 : a.seg0.cta0);
    const uint32_t wn = warp % wn_cnt, wk = warp / wn_cnt;
    const uint32_t n0 = cta * (8u * wn_cnt) + 8u * wn;
    const uint32_t n  = n0 + g;
    const bool     n_ok = n < N;
    const uint32_t K = a.K, C = (K + kChunk - 1u) / kChunk, R = a.R;

    WPtr<kP>       P;
    const uint64_t nr = n_ok ? n : 0u;
    P.w[0] = reinterpret_cast<const uint4*>((sg ? a.seg1.w0 : a.seg0.w0) + nr * (K / 2u));
    P.s[0] = reinterpret_cast<const uint16_t*>((sg ? a.seg1.s0 : a.seg0.s0) + nr * (K / 16u));
    if constexpr (kP == 2u) {
        P.w[1] = reinterpret_cast<const uint4*>((sg ? a.seg1.w1 : a.seg0.w1) + nr * (K / 2u));
        P.s[1] = reinterpret_cast<const uint16_t*>((sg ? a.seg1.s1 : a.seg0.s1) + nr * (K / 16u));
    }
    const bool   ra = g < R;
    const bool   rb = !kR1 && g + 8u < R;
    const uint4* xa = reinterpret_cast<const uint4*>(a.x + uint64_t(ra ? g : 0u) * a.ldx);
    const uint4* xb = reinterpret_cast<const uint4*>(a.x + uint64_t(rb ? g + 8u : 0u) * a.ldx);

    float acc[kP][4];
#pragma unroll
    for (uint32_t p = 0; p < kP; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

    // Chunks of this warp: c_i = wk + i * kWK, i < nmy (== mg_mma.cu's `for (c = wk; c < C; c += kWK)`).
    const uint32_t nmy = wk < C ? (C - wk + wk_cnt - 1u) / wk_cnt : 0u;
    WSt<kP>        ring[kD];
#pragma unroll
    for (uint32_t d = 0; d < kD; ++d) w4f_wload(ring[d], P, n_ok, wk + d * wk_cnt, t, C, K);
    XFr<kR1> xc;
    w4f_xload(xc, xa, xb, ra, rb, wk, t, C, K);
    for (uint32_t i0 = 0; i0 < nmy; i0 += kD) {
#pragma unroll
        for (uint32_t d = 0; d < kD; ++d) {
            if (i0 + d < nmy) {  // warp-uniform
                const uint32_t c = wk + (i0 + d) * wk_cnt;
                XFr<kR1>       xn;
                w4f_xload(xn, xa, xb, ra, rb, c + wk_cnt, t, C, K);       // x one chunk ahead
                w4f_compute<kP, kR1>(acc, ring[d], xc);
                w4f_wload(ring[d], P, n_ok, c + kD * wk_cnt, t, C, K);   // refill: kD chunks ahead
                xc = xn;
            }
        }
    }

    // Fixed-order intra-CTA K reduction: acc_0 + p_1 + p_2 + ... (left to right, non-ftz) — mg_mma.cu order.
    if (wk_cnt > 1u) {  // CTA-uniform
        if (wk != 0u) {
#pragma unroll
            for (uint32_t p = 0; p < kP; ++p) {
                float* q = red + (((wk - 1u) * wn_cnt + wn) * kP + p) * 128u + lane * 4u;
                *reinterpret_cast<float4*>(q) = make_float4(acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
            }
        }
        __syncthreads();
        if (wk == 0u) {
            for (uint32_t j = 1; j < wk_cnt; ++j) {
#pragma unroll
                for (uint32_t p = 0; p < kP; ++p) {
                    const float4 v = *reinterpret_cast<const float4*>(red + (((j - 1u) * wn_cnt + wn) * kP + p) * 128u +
                                                                      lane * 4u);
                    acc[p][0] = w4_add_rn(acc[p][0], v.x);
                    acc[p][1] = w4_add_rn(acc[p][1], v.y);
                    acc[p][2] = w4_add_rn(acc[p][2], v.z);
                    acc[p][3] = w4_add_rn(acc[p][3], v.w);
                }
            }
        }
    }
    const bool live = wk == 0u;  // warps holding final sums (no early return: the argmax epilogue syncs again)

    // C fragment: acc[p][0, 1] = row g, columns n0 + 2t, + 1; acc[p][2, 3] = row g + 8, same columns.
    if constexpr (kEpi == kEpiStore || kEpi == kEpiSwiglu) {
        const uint32_t ldo = sg ? a.seg1.ldo : a.seg0.ldo;
        void* const    o0  = sg ? a.seg1.o0 : a.seg0.o0;
        const float    sc0 = sg ? a.seg1.sc0 : a.seg0.sc0;
        if (live) {
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t r  = i < 2u ? g : g + 8u;
                const uint32_t cn = n0 + 2u * t + (i & 1u);
                if (r < R && cn < N) {
                    const uint64_t o = uint64_t(r) * ldo + cn;
                    if constexpr (kEpi == kEpiSwiglu) {
                        const float    sc1 = sg ? a.seg1.sc1 : a.seg0.sc1;
                        const uint16_t gb  = f2bf(w4_mul_rn(acc[0][i], sc0));
                        const uint16_t ub  = f2bf(w4_mul_rn(acc[kP - 1u][i], sc1));
                        static_cast<uint16_t*>(o0)[o] = w4f_swiglu(gb, ub);
                    } else {
#pragma unroll
                        for (uint32_t p = 0; p < kP; ++p) {
                            void* const op = p == 0u ? o0 : (sg ? a.seg1.o1 : a.seg0.o1);
                            const float y  = w4_mul_rn(acc[p][i], p == 0u ? sc0 : (sg ? a.seg1.sc1 : a.seg0.sc1));
                            if (a.out_f32 != 0) static_cast<float*>(op)[o] = y;
                            else static_cast<uint16_t*>(op)[o] = f2bf(y);
                        }
                    }
                }
            }
        }
    }

    if constexpr (kEpi == kEpiArgmax) {
        __shared__ uint32_t am_v[8u * kMgMaxRows];
        __shared__ int32_t  am_i[8u * kMgMaxRows];
        const float         sc0 = a.seg0.sc0;
        uint32_t            bv0 = kNoneBits, bv1 = kNoneBits;  // rows g, g + 8
        int32_t             bi0 = kNoId, bi1 = kNoId;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t r  = i < 2u ? g : g + 8u;
            const uint32_t cn = n0 + 2u * t + (i & 1u);
            if (live && r < R && cn < N) {
                const uint32_t yb = __float_as_uint(w4_mul_rn(acc[0][i], sc0));  // == the r16 F32 logit bits
                if (!am_is_nan(yb)) {
                    if (i < 2u) am_take(yb, int32_t(cn), &bv0, &bi0);
                    else am_take(yb, int32_t(cn), &bv1, &bi1);
                }
            }
        }
        // Quad (t = 0..3) reduction per row; a total order => the tree shape cannot change the winner.
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const uint32_t ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
            const int32_t  oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
            const uint32_t ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
            const int32_t  oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
            am_take(ov0, oi0, &bv0, &bi0);
            am_take(ov1, oi1, &bv1, &bi1);
        }
        if (live && t == 0u) {
            am_v[wn * kMgMaxRows + g]      = bv0;
            am_i[wn * kMgMaxRows + g]      = bi0;
            am_v[wn * kMgMaxRows + g + 8u] = bv1;
            am_i[wn * kMgMaxRows + g + 8u] = bi1;
        }
        __syncthreads();
        if (threadIdx.x < R) {
            const uint32_t row = threadIdx.x;
            uint32_t       v   = kNoneBits;
            int32_t        id  = kNoId;
            for (uint32_t w = 0; w < wn_cnt; ++w) am_take(am_v[w * kMgMaxRows + row], am_i[w * kMgMaxRows + row], &v, &id);
            a.pv[uint64_t(row) * a.G + blockIdx.x] = v;
            a.pi[uint64_t(row) * a.G + blockIdx.x] = id;
        }
    }
}

// Per-row reduction of the CTA partials: grid rows, 256 threads. Same "none" semantics as mg_argmax_exact.
constexpr uint32_t kFinThreads = 256;
__global__ void mg_w4f_argmax_final_kernel(const uint32_t* __restrict__ pv, const int32_t* __restrict__ pi,
                                           uint32_t G, int32_t vocab_offset, int32_t* __restrict__ out_ids,
                                           float* __restrict__ out_vals) {
    __shared__ uint32_t sv[kFinThreads / 32u];
    __shared__ int32_t  si[kFinThreads / 32u];
    const uint32_t      r  = blockIdx.x;
    uint32_t            bv = kNoneBits;
    int32_t             bi = kNoId;
    for (uint32_t j = threadIdx.x; j < G; j += kFinThreads) am_take(pv[uint64_t(r) * G + j], pi[uint64_t(r) * G + j], &bv, &bi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        am_take(ov, oi, &bv, &bi);
    }
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x != 0u) return;
    for (uint32_t w = 1; w < kFinThreads / 32u; ++w) am_take(sv[w], si[w], &bv, &bi);
    if (bi == kNoId) {
        out_ids[r] = vocab_offset;
        if (out_vals != nullptr) out_vals[r] = __uint_as_float(0x7FC00000u);
    } else {
        out_ids[r] = vocab_offset + bi;
        if (out_vals != nullptr) out_vals[r] = __uint_as_float(bv);
    }
}

// Test hook: the fused SwiGLU epilogue elementwise.
__global__ void mg_w4f_swiglu_test_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                          uint16_t* __restrict__ out, uint32_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = w4f_swiglu(gate[i], up[i]);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------------------------------
template <int kEpi, uint32_t kP>
void w4f_launch(cudaStream_t st, const FArgs& a, uint32_t grid) {
    if (a.R == 1u) {
        mg_w4f_kernel<kEpi, kP, w4f_depth(kP, true), true><<<grid, kThreads, 0, st>>>(a);
    } else {
        mg_w4f_kernel<kEpi, kP, w4f_depth(kP, false), false><<<grid, kThreads, 0, st>>>(a);
    }
}

FSeg make_seg(const MgNvfp4Weight& w0, const MgNvfp4Weight* w1, void* o0, void* o1, uint32_t ldo, uint32_t cta0) {
    FSeg s{};
    s.w0   = w0.w;
    s.s0   = w0.s_block;
    s.sc0  = w0.scalar_scale;
    s.w1   = w1 != nullptr ? w1->w : nullptr;
    s.s1   = w1 != nullptr ? w1->s_block : nullptr;
    s.sc1  = w1 != nullptr ? w1->scalar_scale : 1.0f;
    s.o0   = o0;
    s.o1   = o1;
    s.N    = w0.n;
    s.ldo  = ldo;
    s.wn   = mg_w4f_cfg_wn(w0.n);
    s.cta0 = cta0;
    return s;
}

// Shape / pointer / alignment checks of one weight against x (same codes as mg_nvfp4_w4a16_r16_mma).
Status check_weight(const char* fn, const uint16_t* x, const MgNvfp4Weight& w, uint32_t ldx) {
    if (w.w == nullptr || w.s_block == nullptr) return bad(fn, "null weight pointer");
    if (w.n == 0u || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n == 0 or w.k % 16 != 0");
    if (ldx < w.k) return bad(fn, "ldx < w.k");
    if (!mg_nvfp4_w4a16_r16_mma_eligible(x, w, ldx))
        return unsupported(fn, "needs w.k % 32 == 0, 16-byte aligned x / w.w, ldx % 8 == 0, 2-byte aligned s_block");
    return Status::Ok();
}

uint64_t x_bytes(uint32_t rows, uint32_t ldx, uint32_t k) noexcept { return (uint64_t(rows - 1u) * ldx + k) * 2u; }
uint64_t o_bytes(uint32_t rows, uint32_t ldo, uint32_t n, uint64_t es) noexcept {
    return (uint64_t(rows - 1u) * ldo + n) * es;
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_nvfp4_w4a16_single_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                                 DType out_dtype, uint32_t rows, uint32_t ldo, uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_w4a16_single_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (x_bf16 == nullptr || out == nullptr) return bad(fn, "null pointer");
    if (ldx == 0u) ldx = w.k;
    if (ldo == 0u) ldo = w.n;
    if (Status s = check_weight(fn, x_bf16, w, ldx); !s.ok()) return s;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    const uint64_t es = out_dtype == DType::F32 ? 4u : 2u;
    if (!aligned(out, es)) return bad(fn, "out must be aligned to its element size");
    if (overlaps(x_bf16, x_bytes(rows, ldx, w.k), out, o_bytes(rows, ldo, w.n, es))) return bad(fn, "out aliases x");

    FArgs a{};
    a.ldx     = ldx;
    a.K       = w.k;
    a.nseg    = 1u;
    a.out_f32 = out_dtype == DType::F32 ? 1 : 0;
    const uint32_t grid = mg_w4f_ctas(w.n);
    for (uint32_t r0 = 0; r0 < rows; r0 += kMgMaxRows) {
        a.x    = x_bf16 + uint64_t(r0) * ldx;
        a.R    = std::min(kMgMaxRows, rows - r0);
        a.seg0 = make_seg(w, nullptr, static_cast<uint8_t*>(out) + uint64_t(r0) * ldo * es, nullptr, ldo, 0u);
        w4f_launch<kEpiStore, 1u>(stream, a, grid);
        if (Status s = launch_status(fn); !s.ok()) return s;
    }
    return Status::Ok();
}

Status mg_nvfp4_qkvg_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& wq,
                               const MgNvfp4Weight& wk, const MgNvfp4Weight& wv, const MgNvfp4Weight& wg,
                               uint16_t* q_out_bf16, uint16_t* k_out_bf16, uint16_t* v_out_bf16, uint16_t* g_out_bf16,
                               uint32_t rows, uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_qkvg_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (x_bf16 == nullptr || q_out_bf16 == nullptr || k_out_bf16 == nullptr || v_out_bf16 == nullptr ||
        g_out_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (ldx == 0u) ldx = wq.k;
    const MgNvfp4Weight* ws[4]   = {&wq, &wk, &wv, &wg};
    uint16_t* const      outs[4] = {q_out_bf16, k_out_bf16, v_out_bf16, g_out_bf16};
    for (uint32_t i = 0; i < 4u; ++i) {
        if (Status s = check_weight(fn, x_bf16, *ws[i], ldx); !s.ok()) return s;
        if (ws[i]->k != wq.k) return bad(fn, "q / k / v / gate must share K");
        if (!aligned(outs[i], 2u)) return bad(fn, "outputs must be 2-byte aligned");
        if (overlaps(x_bf16, x_bytes(rows, ldx, wq.k), outs[i], o_bytes(rows, ws[i]->n, ws[i]->n, 2u)))
            return bad(fn, "an output aliases x");
    }
    if (wq.n != wg.n) return unsupported(fn, "q and gate must have the same N (paired tiles)");
    if (wk.n != wv.n) return unsupported(fn, "k and v must have the same N (paired tiles)");

    FArgs a{};
    a.ldx     = ldx;
    a.K       = wq.k;
    a.nseg    = 2u;
    a.out_f32 = 0;
    const uint32_t c0 = mg_w4f_ctas(wq.n), c1 = mg_w4f_ctas(wk.n);
    for (uint32_t r0 = 0; r0 < rows; r0 += kMgMaxRows) {
        a.x    = x_bf16 + uint64_t(r0) * ldx;
        a.R    = std::min(kMgMaxRows, rows - r0);
        a.seg0 = make_seg(wq, &wg, q_out_bf16 + uint64_t(r0) * wq.n, g_out_bf16 + uint64_t(r0) * wg.n, wq.n, 0u);
        a.seg1 = make_seg(wk, &wv, k_out_bf16 + uint64_t(r0) * wk.n, v_out_bf16 + uint64_t(r0) * wv.n, wk.n, c0);
        w4f_launch<kEpiStore, 2u>(stream, a, c0 + c1);
        if (Status s = launch_status(fn); !s.ok()) return s;
    }
    return Status::Ok();
}

Status mg_nvfp4_gate_up_swiglu_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w_gate,
                                         const MgNvfp4Weight& w_up, uint16_t* out_bf16, uint32_t rows, uint32_t ldo,
                                         uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_gate_up_swiglu_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (x_bf16 == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    if (ldx == 0u) ldx = w_gate.k;
    if (ldo == 0u) ldo = w_gate.n;
    if (Status s = check_weight(fn, x_bf16, w_gate, ldx); !s.ok()) return s;
    if (Status s = check_weight(fn, x_bf16, w_up, ldx); !s.ok()) return s;
    if (w_gate.n != w_up.n || w_gate.k != w_up.k) return unsupported(fn, "gate and up must have the same [N, K]");
    if (ldo < w_gate.n) return bad(fn, "ldo < w.n");
    if (!aligned(out_bf16, 2u)) return bad(fn, "out must be 2-byte aligned");
    if (overlaps(x_bf16, x_bytes(rows, ldx, w_gate.k), out_bf16, o_bytes(rows, ldo, w_gate.n, 2u)))
        return bad(fn, "out aliases x");

    FArgs a{};
    a.ldx     = ldx;
    a.K       = w_gate.k;
    a.nseg    = 1u;
    a.out_f32 = 0;
    const uint32_t grid = mg_w4f_ctas(w_gate.n);
    for (uint32_t r0 = 0; r0 < rows; r0 += kMgMaxRows) {
        a.x    = x_bf16 + uint64_t(r0) * ldx;
        a.R    = std::min(kMgMaxRows, rows - r0);
        a.seg0 = make_seg(w_gate, &w_up, out_bf16 + uint64_t(r0) * ldo, nullptr, ldo, 0u);
        w4f_launch<kEpiSwiglu, 2u>(stream, a, grid);
        if (Status s = launch_status(fn); !s.ok()) return s;
    }
    return Status::Ok();
}

Status mg_nvfp4_lm_head_argmax_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w,
                                         int32_t* out_ids_i32, float* out_vals_f32, uint32_t rows,
                                         int32_t vocab_offset, void* workspace, uint64_t workspace_bytes,
                                         uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_lm_head_argmax_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > kMgMaxRows");
    if (x_bf16 == nullptr || out_ids_i32 == nullptr || workspace == nullptr) return bad(fn, "null pointer");
    if (ldx == 0u) ldx = w.k;
    if (Status s = check_weight(fn, x_bf16, w, ldx); !s.ok()) return s;
    if (w.n > uint32_t(INT32_MAX) - 1u) return bad(fn, "w.n too large for int32 ids");
    if (vocab_offset < 0) return bad(fn, "vocab_offset < 0");
    if (int64_t(vocab_offset) + int64_t(w.n) > int64_t(INT32_MAX)) return bad(fn, "vocab_offset + w.n overflows int32");
    if (!aligned(workspace, 4u) || !aligned(out_ids_i32, 4u) || (out_vals_f32 != nullptr && !aligned(out_vals_f32, 4u)))
        return bad(fn, "workspace / outputs must be 4-byte aligned");
    if (workspace_bytes < mg_nvfp4_lm_head_argmax_workspace_bytes(w.n))
        return bad(fn, "workspace_bytes < mg_nvfp4_lm_head_argmax_workspace_bytes(w.n)");

    const uint32_t G = mg_w4f_ctas(w.n);
    FArgs          a{};
    a.x       = x_bf16;
    a.ldx     = ldx;
    a.K       = w.k;
    a.R       = rows;
    a.nseg    = 1u;
    a.out_f32 = 1;
    a.seg0    = make_seg(w, nullptr, nullptr, nullptr, w.n, 0u);
    a.pv      = static_cast<uint32_t*>(workspace);
    a.pi      = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) + 4ull * kMgMaxRows * G);
    a.G       = G;
    w4f_launch<kEpiArgmax, 1u>(stream, a, G);
    if (Status s = launch_status(fn); !s.ok()) return s;
    mg_w4f_argmax_final_kernel<<<rows, kFinThreads, 0, stream>>>(a.pv, a.pi, G, vocab_offset, out_ids_i32,
                                                                 out_vals_f32);
    return launch_status(fn);
}

Status mg_decode_fused_swiglu_epilogue_for_test(cudaStream_t stream, const uint16_t* gate_bf16, const uint16_t* up_bf16,
                                                uint16_t* out_bf16, uint32_t n) {
    constexpr const char* fn = "mg_decode_fused_swiglu_epilogue_for_test";
    if (n == 0u) return Status::Ok();
    if (gate_bf16 == nullptr || up_bf16 == nullptr || out_bf16 == nullptr) return bad(fn, "null pointer");
    if (n > (1u << 31)) return bad(fn, "n > 2^31");
    const uint32_t grid = std::min<uint32_t>((n + 255u) / 256u, 4096u);
    mg_w4f_swiglu_test_kernel<<<grid, 256u, 0, stream>>>(gate_bf16, up_bf16, out_bf16, n);
    return launch_status(fn);
}

Status mg_decode_fused_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    constexpr const char* fn = "mg_decode_fused_kernel_attrs_for_test";
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr) return bad(fn, "null out");
    const void* fns[] = {
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 1u, w4f_depth(1u, false), false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 1u, w4f_depth(1u, true), true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 2u, w4f_depth(2u, false), false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiStore, 2u, w4f_depth(2u, true), true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiSwiglu, 2u, w4f_depth(2u, false), false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiSwiglu, 2u, w4f_depth(2u, true), true>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiArgmax, 1u, w4f_depth(1u, false), false>),
        reinterpret_cast<const void*>(&mg_w4f_kernel<kEpiArgmax, 1u, w4f_depth(1u, true), true>),
        reinterpret_cast<const void*>(&mg_w4f_argmax_final_kernel),
        reinterpret_cast<const void*>(&mg_w4f_swiglu_test_kernel),
    };
    uint32_t mx_lb = 0u, mx_regs = 0u, count = 0u;
    for (const void* f : fns) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, f);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::CudaError, std::string(fn) + ": " + cudaGetErrorString(e));
        }
        mx_lb   = std::max(mx_lb, static_cast<uint32_t>(fa.localSizeBytes));
        mx_regs = std::max(mx_regs, static_cast<uint32_t>(fa.numRegs));
        ++count;
    }
    *max_local_bytes = mx_lb;
    *max_regs        = mx_regs;
    *num_kernels     = count;
    return Status::Ok();
}

} // namespace stator::muse_glimmer::kernels
