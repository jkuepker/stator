// src/models/muse_glimmer/kernels/mg_dflash_mma.cu — Muse-Glimmer DFlash-2 fast-math TU (sm_121a):
//   * mg_dfm_linear_bf16_mma: BF16 W16A16 warp-MMA linear for the drafter's BF16 projections (conv kernel projections
//     [1664, 6656], selector hidden projection [256, 6656]) at <= 16 rows.
//   * mg_df_qkv_w4a16_mma: Q | K | V NVFP4 projections of the drafter in ONE launch (shared x; per-segment tiling ==
//     mg_nvfp4_w4a16_r16_mma => BITWISE equal to three separate W4A16 MMA calls).
//   * mg_df_gate_up_swiglu_w4a16_mma: gate + up NVFP4 projections with the x fragments shared by both weight streams and
//     the SwiGLU in the epilogue (no [rows, I] gate / up round trip; BF16 g / u bitwise == the unfused W4A16 MMA).
//   * mg_df_lm_head_top16_mma: target lm_head shard (W4A16 MMA, K order == the unfused <8,1> tiling) fused with a
//     per-CTA running top-16 (persistent grid of <= kMgDfHeadCtas CTAs) + the exact list merge; the [rows, V_local] F32
//     logits are never materialised.
//
// Warp MMA: `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (SM80+ warp MMA, available on SM121; NO tcgen05 /
// TMEM). BF16 linear fragment layout (PTX ISA, m16n8k16 .bf16), g = lane / 4, q = lane % 4:
//   A regs {a0a1, a2a3, a4a5, a6a7} = x[g][kb + 2q .. +1], x[g + 8][kb + 2q .. +1], x[g][kb + 2q + 8 .. +9],
//                                     x[g + 8][kb + 2q + 8 .. +9]     (rows >= R read as 0)
//   B regs {b0b1, b2b3}             = W[n0 + g][kb + 2q .. +1], W[n0 + g][kb + 2q + 8 .. +9]   (B[k][n] = W[n][k])
//   C regs {c0, c1, c2, c3}         = out[g][n0 + 2q], out[g][n0 + 2q + 1], out[g + 8][n0 + 2q], out[g + 8][n0 + 2q + 1]
// (the lower-addressed BF16 of each 32-bit register is the lower column index).
//
// The W4A16 helpers below (w4_*) are verbatim copies of mg_mma.cu's (anonymous namespace there): NVFP4 -> BF16 decoded
// EXACTLY in registers, the same K permutation, chunk -> warp map, fixed left-to-right intra-CTA K reduction and the
// non-ftz `mul.rn` scalar-scale epilogue => identical per-output bits to mg_nvfp4_w4a16_r16_mma for the same (N, K).
// Every comparison of the top-16 is done on an integer sort key (NaN -> -inf, -0 == +0) so the TU's FTZ / fast math can
// never change the order vs mg_df_top16_exact.

#include "mg_dflash_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace stator::muse_glimmer::kernels {

namespace {

Status bad(const char* fn, const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what); }
Status unsupported(const char* fn, const char* what) {
    return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": " + what);
}
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::CudaError, std::string(fn) + ": " + cudaGetErrorString(e));
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
// Byte ranges [a, a + an) and [b, b + bn) overlap.
bool overlap(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return an > 0u && bn > 0u && x < y + bn && y < x + an;
}

constexpr uint32_t kMmaWarps   = 4;
constexpr uint32_t kMmaThreads = kMmaWarps * 32u;
constexpr uint32_t kFull       = 0xFFFFFFFFu;

__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }

__device__ __forceinline__ void mma_bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    __trap();
#endif
}

__device__ __forceinline__ void store_out(void* out, int out_f32, uint32_t row, uint32_t col, uint32_t R, uint32_t N,
                                          uint32_t ldo, float v) {
    if (row >= R || col >= N) return;
    const uint64_t o = uint64_t(row) * ldo + col;
    if (out_f32 != 0) static_cast<float*>(out)[o] = v;
    else static_cast<uint16_t*>(out)[o] = f2bf(v);
}

// No launch-bounds attribute: the 128-thread block needs few registers (and the prefix check wants the name first).
__global__ void mg_dfm_linear_bf16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, void* out,
                                          int out_f32, uint32_t N, uint32_t K, uint32_t R, uint32_t ldo) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t n0   = (blockIdx.x * kMmaWarps + warp) * 8u;
    if (n0 >= N) return;  // whole warp
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t n = n0 + g;
    const bool     r0ok = g < R, r1ok = g + 8u < R, nok = n < N;
    const uint32_t* xr0 = reinterpret_cast<const uint32_t*>(x + uint64_t(r0ok ? g : 0u) * K);
    const uint32_t* xr1 = reinterpret_cast<const uint32_t*>(x + uint64_t(r1ok ? g + 8u : 0u) * K);
    const uint32_t* wr  = reinterpret_cast<const uint32_t*>(w + uint64_t(nok ? n : 0u) * K);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint32_t kb = 0; kb < K; kb += 16u) {
        const uint32_t c0 = (kb >> 1) + q;  // 32-bit word of elements kb + 2q, kb + 2q + 1
        const uint32_t c1 = c0 + 4u;        // ... of elements kb + 2q + 8, kb + 2q + 9
        const uint32_t a0 = r0ok ? __ldg(xr0 + c0) : 0u;
        const uint32_t a1 = r1ok ? __ldg(xr1 + c0) : 0u;
        const uint32_t a2 = r0ok ? __ldg(xr0 + c1) : 0u;
        const uint32_t a3 = r1ok ? __ldg(xr1 + c1) : 0u;
        const uint32_t b0 = nok ? __ldg(wr + c0) : 0u;
        const uint32_t b1 = nok ? __ldg(wr + c1) : 0u;
        mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    const uint32_t col = n0 + 2u * q;
    store_out(out, out_f32, g, col, R, N, ldo, d0);
    store_out(out, out_f32, g, col + 1u, R, N, ldo, d1);
    store_out(out, out_f32, g + 8u, col, R, N, ldo, d2);
    store_out(out, out_f32, g + 8u, col + 1u, R, N, ldo, d3);
}

// =====================================================================================================================
// W4A16 warp-MMA building blocks (verbatim copies of mg_mma.cu; see the comments there for the K permutation)
// =====================================================================================================================
constexpr uint32_t kW4Threads = 256;  // 8 warps
constexpr uint32_t kW4Chunk   = 128;  // K elements per warp chunk
constexpr uint32_t kW4RedMax  = 7u * 128u;  // max (kWK - 1) * kWN * 128 over kWN * kWK == 8

// prmt.b32 (generic mode): byte i of d = byte sel_i (3 lsbs) of {b, a}; sel_i msb set => sign-replicate that byte.
__device__ __forceinline__ uint32_t w4_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// Exact BF16x2 product of two BF16x2 operands whose products are exactly representable (e2m1 * e4m3).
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

// 8 E2M1 nibbles of `w` times the BF16 block scale `s2` (both halves) -> o[j] = BF16 pair (element 2j, 2j + 1).
__device__ __forceinline__ void w4_decode8(uint32_t w, uint32_t s2, uint32_t* o) {
    constexpr uint32_t kLoA = 0xC0800000u;  // low bytes of magnitudes 0..3
    constexpr uint32_t kLoB = 0xC0804000u;  // low bytes of magnitudes 4..7
    constexpr uint32_t kHiA = 0x3F3F3F00u;  // high bytes of magnitudes 0..3
    constexpr uint32_t kHiB = 0x40404040u;  // high bytes of magnitudes 4..7
    const uint32_t     sel0 = w & 0x7777u;
    const uint32_t     sel1 = (w >> 16) & 0x7777u;
    const uint32_t     l0 = w4_prmt(kLoA, kLoB, sel0), h0 = w4_prmt(kHiA, kHiB, sel0);
    const uint32_t     l1 = w4_prmt(kLoA, kLoB, sel1), h1 = w4_prmt(kHiA, kHiB, sel1);
    const uint32_t     w4 = w << 4;
    const uint32_t m0 = w4_prmt(l0, h0, 0x5140u) | (w4_prmt(w4, w, 0xC080u) & 0x80008000u);  // elements 0, 1
    const uint32_t m1 = w4_prmt(l0, h0, 0x7362u) | (w4_prmt(w4, w, 0xD090u) & 0x80008000u);  // elements 2, 3
    const uint32_t m2 = w4_prmt(l1, h1, 0x5140u) | (w4_prmt(w4, w, 0xE0A0u) & 0x80008000u);  // elements 4, 5
    const uint32_t m3 = w4_prmt(l1, h1, 0x7362u) | (w4_prmt(w4, w, 0xF0B0u) & 0x80008000u);  // elements 6, 7
    o[0] = w4_bf2_mul(m0, s2);
    o[1] = w4_bf2_mul(m1, s2);
    o[2] = w4_bf2_mul(m2, s2);
    o[3] = w4_bf2_mul(m3, s2);
}

// Streaming 16-byte weight load (read once: no L1 allocation, keeps L1 for the re-read activations).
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

// IEEE RN FP32 multiply / add WITHOUT .ftz (this TU is compiled with --use_fast_math => __fmul_rn would flush).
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

// One warp chunk's operands (registers only: every index below is a compile-time constant after unrolling).
struct W4Frag {
    uint4    w;     // 32 E2M1 nibbles of weight row n0 + g, elements 32 t .. 32 t + 31 of the chunk
    uint32_t s;     // their 2 E4M3 block scales (low byte: elements 0..15, high byte: 16..31)
    uint4    a[4];  // x row g,     elements 32 t + 8 q .. + 7 (q = 0..3)
    uint4    b[4];  // x row g + 8, same elements
};

struct W4Lane {
    const uint4*    wrow;  // weight row n0 + g as uint4 (chunk c, lane t: index 4 c + t)
    const uint16_t* srow;  // its block scales as u16 (chunk c, lane t: index 4 c + t)
    const uint4*    xa;    // x row g as uint4 (chunk c, lane t, q: index 16 c + 4 t + q)
    const uint4*    xb;    // x row g + 8
    uint32_t        t;
    uint32_t        K;
    uint32_t        C;     // chunks = ceil(K / 128)
    bool            n_ok, ra, rb;
};

__device__ __forceinline__ void w4_load(W4Frag& f, const W4Lane& L, uint32_t c) {
    const uint4 z   = make_uint4(0u, 0u, 0u, 0u);
    const bool  seg = c < L.C && c * kW4Chunk + 32u * L.t < L.K;  // this lane's 32 elements exist (K % 32 == 0)
    f.w             = z;
    f.s             = 0u;
    if (seg && L.n_ok) {
        f.w = w4_ld_stream(L.wrow + 4u * c + L.t);
        f.s = __ldg(L.srow + 4u * c + L.t);
    }
    const uint32_t xo = 16u * c + 4u * L.t;
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        f.a[q] = (seg && L.ra) ? __ldg(L.xa + xo + q) : z;
        f.b[q] = (seg && L.rb) ? __ldg(L.xb + xo + q) : z;
    }
}

// acc[0..3] += A(f.a, f.b) x B(decode(w, s)) over the chunk's 8 MMA steps (same step order as mg_mma.cu).
__device__ __forceinline__ void w4_compute_ws(float* acc, const uint4& wq, uint32_t s, const uint4* a, const uint4* b) {
    const uint32_t e0 = w4_e4m3_bf16(s & 0xFFu), e1 = w4_e4m3_bf16((s >> 8) & 0xFFu);
    const uint32_t s0 = e0 | (e0 << 16), s1 = e1 | (e1 << 16);
    const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {  // weight word q = elements 8 q .. 8 q + 7 = MMA steps 2 q, 2 q + 1
        uint32_t bq[4];
        w4_decode8(wv[q], q < 2u ? s0 : s1, bq);
        mma_bf16(acc[0], acc[1], acc[2], acc[3], a[q].x, b[q].x, a[q].y, b[q].y, bq[0], bq[1]);
        mma_bf16(acc[0], acc[1], acc[2], acc[3], a[q].z, b[q].z, a[q].w, b[q].w, bq[2], bq[3]);
    }
}
__device__ __forceinline__ void w4_compute(float* acc, const W4Frag& f) { w4_compute_ws(acc, f.w, f.s, f.a, f.b); }

// Lane setup shared by every W4A16 kernel below (x rows g / g + 8 of an R-row block).
__device__ __forceinline__ void w4_lane_init(W4Lane& L, const uint16_t* x, uint32_t ldx, uint32_t K, uint32_t R,
                                             uint32_t g, uint32_t t) {
    L.t  = t;
    L.K  = K;
    L.C  = (K + kW4Chunk - 1u) / kW4Chunk;
    L.ra = g < R;
    L.rb = g + 8u < R;
    L.xa = reinterpret_cast<const uint4*>(x + uint64_t(L.ra ? g : 0u) * ldx);
    L.xb = reinterpret_cast<const uint4*>(x + uint64_t(L.rb ? g + 8u : 0u) * ldx);
}
__device__ __forceinline__ void w4_lane_row(W4Lane& L, const uint8_t* w, const uint8_t* sb, uint32_t n, uint32_t N) {
    L.n_ok = n < N;
    L.wrow = reinterpret_cast<const uint4*>(w + uint64_t(L.n_ok ? n : 0u) * (L.K / 2u));
    L.srow = reinterpret_cast<const uint16_t*>(sb + uint64_t(L.n_ok ? n : 0u) * (L.K / 16u));
}

// Fixed-order intra-CTA K reduction (acc_0 + p_1 + p_2 + ..., left to right) == mg_mma.cu's. Block-uniform kWK.
// Returns false for the warps that only contributed partials (they must not write outputs).
__device__ __forceinline__ bool w4_reduce(float* acc, float* red, uint32_t kWN, uint32_t kWK, uint32_t wn, uint32_t wk,
                                          uint32_t lane) {
    if (kWK <= 1u) return true;
    if (wk != 0u) {
        float* p = red + ((wk - 1u) * kWN + wn) * 128u + lane * 4u;
        *reinterpret_cast<float4*>(p) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    __syncthreads();
    if (wk != 0u) return false;
    for (uint32_t j = 1; j < kWK; ++j) {
        const float4 p = *reinterpret_cast<const float4*>(red + ((j - 1u) * kWN + wn) * 128u + lane * 4u);
        acc[0]         = w4_add_rn(acc[0], p.x);
        acc[1]         = w4_add_rn(acc[1], p.y);
        acc[2]         = w4_add_rn(acc[2], p.z);
        acc[3]         = w4_add_rn(acc[3], p.w);
    }
    return true;
}

// W4A16 GEMV tiling == mg_mma.cu's w4_cfg_wn (a pure function of N): kWN columns-of-8 per CTA, kWK = 8 / kWN.
uint32_t w4_cfg_wn(uint32_t N) noexcept {
    if (N >= 12288u) return 8u;
    if (N >= 3072u) return 4u;
    if (N >= 768u) return 2u;
    return 1u;
}

// =====================================================================================================================
// Fused Q | K | V (up to 3 NVFP4 segments sharing x; each segment keeps its own unfused tiling)
// =====================================================================================================================
struct DfmSeg {
    const uint8_t* w       = nullptr;
    const uint8_t* sb      = nullptr;
    uint16_t*      out     = nullptr;
    float          s2      = 1.0f;
    uint32_t       n       = 0;
    uint32_t       wn      = 1;  // kWN of w4_cfg_wn(n); kWK = 8 / wn
    uint32_t       cta_end = 0;  // exclusive end of this segment's CTA range (segments are consecutive)
};
struct DfmSegs {
    DfmSeg s0, s1, s2;  // named members (no runtime-indexed param array => no local copy)
};

__launch_bounds__(kW4Threads, 2)
__global__ void mg_dfm_qkv_w4a16_kernel(const uint16_t* __restrict__ x, uint32_t K, uint32_t R, const DfmSegs p) {
    __shared__ __align__(16) float red[kW4RedMax];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    // Block-uniform segment selection by field-wise copies (never a runtime index into the parameter struct).
    DfmSeg   sg    = p.s0;
    uint32_t begin = 0u;
    if (blockIdx.x >= p.s0.cta_end) {
        sg    = p.s1;
        begin = p.s0.cta_end;
    }
    if (blockIdx.x >= p.s1.cta_end) {  // implies >= p.s0.cta_end (consecutive ranges)
        sg    = p.s2;
        begin = p.s1.cta_end;
    }
    const uint32_t kWN = sg.wn, kWK = 8u / sg.wn;
    const uint32_t wn = warp % kWN, wk = warp / kWN;
    const uint32_t n0 = (blockIdx.x - begin) * (8u * kWN) + 8u * wn;

    W4Lane L;
    w4_lane_init(L, x, K, K, R, g, t);
    w4_lane_row(L, sg.w, sg.sb, n0 + g, sg.n);

    float  acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    W4Frag cur, nxt;
    w4_load(cur, L, wk);
    for (uint32_t c = wk; c < L.C; c += kWK) {
        w4_load(nxt, L, c + kWK);  // prefetch (zero fragments past the last chunk, no memory access)
        w4_compute(acc, cur);
        cur = nxt;
    }
    if (!w4_reduce(acc, red, kWN, kWK, wn, wk, lane)) return;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t r  = i < 2u ? g : g + 8u;
        const uint32_t cn = n0 + 2u * t + (i & 1u);
        if (r < R && cn < sg.n) sg.out[uint64_t(r) * sg.n + cn] = f2bf(w4_mul_rn(acc[i], sg.s2));
    }
}

// =====================================================================================================================
// Fused gate + up + SwiGLU (two weight streams per warp sharing the x fragments)
// =====================================================================================================================
struct W4Frag2 {
    uint4    wg, wu;  // gate / up row n0 + g, elements 32 t .. 32 t + 31 of the chunk
    uint32_t sg, su;  // their block scales
    uint4    a[4];
    uint4    b[4];
};

__device__ __forceinline__ void w4_load2(W4Frag2& f, const W4Lane& Lg, const W4Lane& Lu, uint32_t c) {
    const uint4 z   = make_uint4(0u, 0u, 0u, 0u);
    const bool  seg = c < Lg.C && c * kW4Chunk + 32u * Lg.t < Lg.K;
    f.wg            = z;
    f.wu            = z;
    f.sg            = 0u;
    f.su            = 0u;
    if (seg && Lg.n_ok) {  // gate and up share n (same N): Lg.n_ok == Lu.n_ok
        f.wg = w4_ld_stream(Lg.wrow + 4u * c + Lg.t);
        f.sg = __ldg(Lg.srow + 4u * c + Lg.t);
        f.wu = w4_ld_stream(Lu.wrow + 4u * c + Lu.t);
        f.su = __ldg(Lu.srow + 4u * c + Lu.t);
    }
    const uint32_t xo = 16u * c + 4u * Lg.t;
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        f.a[q] = (seg && Lg.ra) ? __ldg(Lg.xa + xo + q) : z;
        f.b[q] = (seg && Lg.rb) ? __ldg(Lg.xb + xo + q) : z;
    }
}

// grid ceil(N / (8 kWN)), 256 threads; 1 CTA / SM worth of registers (two weight streams in flight per warp).
__launch_bounds__(kW4Threads, 1)
__global__ void mg_dfm_gate_up_swiglu_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ wg,
                                             const uint8_t* __restrict__ sbg, float s2g, const uint8_t* __restrict__ wu,
                                             const uint8_t* __restrict__ sbu, float s2u, uint16_t* __restrict__ out,
                                             uint32_t N, uint32_t K, uint32_t R, uint32_t ldo, uint32_t kWN) {
    __shared__ __align__(16) float red_g[kW4RedMax];
    __shared__ __align__(16) float red_u[kW4RedMax];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t kWK = 8u / kWN;
    const uint32_t wn = warp % kWN, wk = warp / kWN;
    const uint32_t n0 = blockIdx.x * (8u * kWN) + 8u * wn;

    W4Lane Lg, Lu;
    w4_lane_init(Lg, x, K, K, R, g, t);
    w4_lane_init(Lu, x, K, K, R, g, t);
    w4_lane_row(Lg, wg, sbg, n0 + g, N);
    w4_lane_row(Lu, wu, sbu, n0 + g, N);

    float   ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float   au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    W4Frag2 cur, nxt;
    w4_load2(cur, Lg, Lu, wk);
    for (uint32_t c = wk; c < Lg.C; c += kWK) {
        w4_load2(nxt, Lg, Lu, c + kWK);
        w4_compute_ws(ag, cur.wg, cur.sg, cur.a, cur.b);
        w4_compute_ws(au, cur.wu, cur.su, cur.a, cur.b);
        cur = nxt;
    }
    const bool keep_g = w4_reduce(ag, red_g, kWN, kWK, wn, wk, lane);
    const bool keep_u = w4_reduce(au, red_u, kWN, kWK, wn, wk, lane);
    if (!keep_g || !keep_u) return;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t r  = i < 2u ? g : g + 8u;
        const uint32_t cn = n0 + 2u * t + (i & 1u);
        if (r < R && cn < N) {
            // g / u rounded to BF16 exactly as the unfused W4A16 MMA writes them, then mg_swiglu_exact's expression
            // (fast-math expf / reciprocal here: tolerance-tested, not bitwise).
            const float gv = bf2f(f2bf(w4_mul_rn(ag[i], s2g)));
            const float uv = bf2f(f2bf(w4_mul_rn(au[i], s2u)));
            out[uint64_t(r) * ldo + cn] = f2bf((gv * (1.0f / (1.0f + __expf(-gv)))) * uv);
        }
    }
}

// =====================================================================================================================
// Fused lm_head -> per-CTA top-16 (persistent grid; every comparison on an FTZ-proof integer key)
// =====================================================================================================================
constexpr uint32_t kHeadBN     = 64;  // columns per CTA tile (8 warps x n8; == the unfused <8,1> tiling)
constexpr uint32_t kHeadStride = kHeadBN + 4u;

__device__ __forceinline__ float dfm_neg_inf() { return __uint_as_float(0xFF800000u); }
// NaN -> -inf by bits (independent of fast-math NaN handling).
__device__ __forceinline__ float dfm_sanitize(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u ? dfm_neg_inf() : v;
}
// Monotonic map of a non-NaN float to u32 under IEEE order with -0 == +0 (denormals keep their order: no FTZ).
__device__ __forceinline__ uint32_t dfm_key(float v) {
    uint32_t b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
// == mg_dflash_exact.cu's cand_better(): absent (id < 0) below everything, then mg_df_better on sanitized values.
__device__ __forceinline__ bool dfm_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    const uint32_t ka = dfm_key(va), kb = dfm_key(vb);
    return ka > kb || (ka == kb && ia < ib);
}

// Merges tile row r (kHeadBN new candidates, global ids id_base + col) into the sorted running list lv / li[r] (top-16
// of everything seen so far, descending, absent slots (-inf, -1) at the end). One warp; ids of the tile never occur in
// the list (tiles are disjoint), so the unique round winner is consumed from exactly one lane slot.
__device__ __forceinline__ void dfm_merge_row(const float* tile_row, float* lv, int32_t* li, uint32_t lane,
                                              uint32_t col0, uint32_t N, int32_t vocab_offset) {
    float          v0 = tile_row[lane], v1 = tile_row[lane + 32u];
    const uint32_t c0 = col0 + lane, c1 = col0 + lane + 32u;
    int32_t        i0 = c0 < N ? int32_t(c0) + vocab_offset : -1;
    int32_t        i1 = c1 < N ? int32_t(c1) + vocab_offset : -1;
    const float    tv = lv[kMgDfTopK - 1u];
    const int32_t  ti = li[kMgDfTopK - 1u];
    // A full list's 16th entry beats every dropped candidate; a non-full list (ti < 0) keeps every present candidate.
    if (!dfm_better(v0, i0, tv, ti)) i0 = -1;
    if (!dfm_better(v1, i1, tv, ti)) i1 = -1;
    if (__ballot_sync(kFull, i0 >= 0 || i1 >= 0) == 0u) return;  // warp-uniform: nothing enters the list
    float   ev = lane < kMgDfTopK ? lv[lane] : dfm_neg_inf();
    int32_t ei = lane < kMgDfTopK ? li[lane] : -1;
    __syncwarp();  // every lane read the list before lane 0 rewrites it
    for (uint32_t j = 0; j < kMgDfTopK; ++j) {
        float   bv = ev;
        int32_t bi = ei;
        if (dfm_better(v0, i0, bv, bi)) {
            bv = v0;
            bi = i0;
        }
        if (dfm_better(v1, i1, bv, bi)) {
            bv = v1;
            bi = i1;
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            const float   ov = __shfl_xor_sync(kFull, bv, off);
            const int32_t oi = __shfl_xor_sync(kFull, bi, off);
            if (dfm_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi >= 0) {
            if (ei == bi) ei = -1;
            else if (i0 == bi) i0 = -1;
            else if (i1 == bi) i1 = -1;
        }
        if (lane == 0u) {
            lv[j] = bi >= 0 ? bv : dfm_neg_inf();
            li[j] = bi;
        }
    }
    __syncwarp();
}

// grid G <= kMgDfHeadCtas (persistent over the 64-column tiles), 256 threads. x [R, K] BF16 (R <= 16). Writes list b =
// blockIdx.x: ids[b * R * 16 + r * 16 + j], vals likewise (sorted descending; absent = (-1, -inf)).
__launch_bounds__(kW4Threads, 2)
__global__ void mg_dfm_lm_head_top16_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                            const uint8_t* __restrict__ sb, float s2, uint32_t N, uint32_t K,
                                            uint32_t R, int32_t vocab_offset, int32_t* __restrict__ lid,
                                            float* __restrict__ lval) {
    __shared__ __align__(16) float tile[kMgMaxRows * kHeadStride];
    __shared__ float               lv[kMgMaxRows * kMgDfTopK];
    __shared__ int32_t             li[kMgMaxRows * kMgDfTopK];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    lv[threadIdx.x] = dfm_neg_inf();  // 256 threads == 16 rows x 16 slots
    li[threadIdx.x] = -1;

    W4Lane L;
    w4_lane_init(L, x, K, K, R, g, t);
    const uint32_t tiles = (N + kHeadBN - 1u) / kHeadBN;
    for (uint32_t ti = blockIdx.x; ti < tiles; ti += gridDim.x) {
        const uint32_t col0 = ti * kHeadBN;
        const uint32_t n0   = col0 + 8u * warp;
        w4_lane_row(L, w, sb, n0 + g, N);
        float  acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        W4Frag cur, nxt;
        w4_load(cur, L, 0u);
        for (uint32_t c = 0; c < L.C; ++c) {  // kWK = 1: chunks 0 .. C - 1 in order (== mg_nvfp4_w4a16_mma_kernel<8, 1>)
            w4_load(nxt, L, c + 1u);
            w4_compute(acc, cur);
            cur = nxt;
        }
        __syncthreads();  // the previous tile's merge finished reading `tile` (and the list init is visible)
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t r = i < 2u ? g : g + 8u;
            tile[r * kHeadStride + 8u * warp + 2u * t + (i & 1u)] = dfm_sanitize(w4_mul_rn(acc[i], s2));
        }
        __syncthreads();
        for (uint32_t r = warp; r < R; r += 8u) {
            dfm_merge_row(tile + r * kHeadStride, lv + r * kMgDfTopK, li + r * kMgDfTopK, lane, col0, N, vocab_offset);
        }
    }
    __syncthreads();
    if (threadIdx.x < R * kMgDfTopK) {
        const uint64_t o = uint64_t(blockIdx.x) * R * kMgDfTopK + threadIdx.x;
        lid[o]           = li[threadIdx.x];
        lval[o]          = lv[threadIdx.x];
    }
}

} // namespace

namespace detail {
uint32_t mg_dfm_kernel_fns(const void** out, uint32_t cap) noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(&mg_dfm_linear_bf16_kernel),
        reinterpret_cast<const void*>(&mg_dfm_qkv_w4a16_kernel),
        reinterpret_cast<const void*>(&mg_dfm_gate_up_swiglu_kernel),
        reinterpret_cast<const void*>(&mg_dfm_lm_head_top16_kernel),
    };
    const uint32_t n = cap < 4u ? cap : 4u;
    for (uint32_t i = 0; i < n; ++i) out[i] = fns[i];
    return n;
}
} // namespace detail

Status mg_dfm_linear_bf16_mma(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16, void* out,
                              DType out_dtype, uint32_t rows, uint32_t n_rows, uint32_t k_cols, uint32_t ldo) {
    constexpr const char* fn = "mg_dfm_linear_bf16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32)
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": out_dtype must be BF16 or F32");
    if (x_bf16 == nullptr || w_bf16 == nullptr || out == nullptr) return bad(fn, "null pointer");
    if (n_rows == 0u || k_cols == 0u || k_cols % 16u != 0u) return bad(fn, "n_rows == 0 or k_cols % 16 != 0");
    if (!aligned(x_bf16, 4u) || !aligned(w_bf16, 4u)) return bad(fn, "x / w must be 4-byte aligned");
    if (ldo == 0u) ldo = n_rows;
    if (ldo < n_rows) return bad(fn, "ldo < n_rows");
    {
        const uint64_t  es = out_dtype == DType::F32 ? 4u : 2u;
        const uintptr_t xo = reinterpret_cast<uintptr_t>(x_bf16), xe = xo + uint64_t(rows) * k_cols * 2u;
        const uintptr_t oo = reinterpret_cast<uintptr_t>(out), oe = oo + (uint64_t(rows - 1u) * ldo + n_rows) * es;
        if (oo < xe && xo < oe) return bad(fn, "out aliases x");
    }
    const uint32_t cols_per_block = kMmaWarps * 8u;
    const uint32_t grid           = (n_rows + cols_per_block - 1u) / cols_per_block;
    mg_dfm_linear_bf16_kernel<<<grid, kMmaThreads, 0, stream>>>(x_bf16, w_bf16, out, out_dtype == DType::F32 ? 1 : 0, n_rows,
                                                                k_cols, rows, ldo);
    return launch_status(fn);
}

Status mg_df_qkv_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& wq, uint16_t* q_out_bf16,
                           const MgNvfp4Weight& wk, uint16_t* k_out_bf16, const MgNvfp4Weight& wv,
                           uint16_t* v_out_bf16, uint32_t rows) {
    constexpr const char* fn = "mg_df_qkv_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (x_bf16 == nullptr) return bad(fn, "null x");
    const MgNvfp4Weight* ws[3]   = {&wq, &wk, &wv};
    uint16_t*            outs[3] = {q_out_bf16, k_out_bf16, v_out_bf16};
    DfmSeg               segs[3];
    uint32_t             nseg = 0u, ctas = 0u, K = 0u;
    for (uint32_t i = 0; i < 3u; ++i) {
        if (outs[i] == nullptr) continue;  // absent segment (e.g. Q during context ingest)
        const MgNvfp4Weight& w = *ws[i];
        if (w.w == nullptr || w.s_block == nullptr) return bad(fn, "null weight");
        if (w.n == 0u || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n == 0 or w.k % 16 != 0");
        if (K != 0u && w.k != K) return bad(fn, "segments must share K");
        K = w.k;
        if (!mg_nvfp4_w4a16_r16_mma_eligible(x_bf16, w))
            return unsupported(fn, "needs w.k % 32 == 0, 16-byte aligned x / w.w, 2-byte aligned s_block");
        if (!aligned(outs[i], 2u)) return bad(fn, "out must be 2-byte aligned");
        if (overlap(x_bf16, uint64_t(rows) * K * 2u, outs[i], uint64_t(rows) * w.n * 2u)) return bad(fn, "out aliases x");
        DfmSeg& s = segs[nseg++];
        s.w       = w.w;
        s.sb      = w.s_block;
        s.out     = outs[i];
        s.s2      = w.scalar_scale;
        s.n       = w.n;
        s.wn      = w4_cfg_wn(w.n);
        ctas += (w.n + 8u * s.wn - 1u) / (8u * s.wn);
        s.cta_end = ctas;
    }
    if (nseg == 0u) return Status::Ok();
    DfmSegs p{};
    p.s0 = segs[0];
    // Unused trailing segments repeat the last real one with an empty CTA range (never selected).
    p.s1 = nseg > 1u ? segs[1] : segs[0];
    p.s2 = nseg > 2u ? segs[2] : p.s1;
    mg_dfm_qkv_w4a16_kernel<<<ctas, kW4Threads, 0, stream>>>(x_bf16, K, rows, p);
    return launch_status(fn);
}

Status mg_df_gate_up_swiglu_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& wg,
                                      const MgNvfp4Weight& wu, uint16_t* out_bf16, uint32_t rows) {
    constexpr const char* fn = "mg_df_gate_up_swiglu_w4a16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (x_bf16 == nullptr || out_bf16 == nullptr || wg.w == nullptr || wg.s_block == nullptr || wu.w == nullptr ||
        wu.s_block == nullptr)
        return bad(fn, "null pointer");
    if (wg.n == 0u || wg.k == 0u || wg.k % 16u != 0u || wu.n != wg.n || wu.k != wg.k)
        return bad(fn, "gate / up must share a non-zero [N, K] with K % 16 == 0");
    if (!mg_nvfp4_w4a16_r16_mma_eligible(x_bf16, wg) || !mg_nvfp4_w4a16_r16_mma_eligible(x_bf16, wu))
        return unsupported(fn, "needs w.k % 32 == 0, 16-byte aligned x / w.w, 2-byte aligned s_block");
    if (!aligned(out_bf16, 2u)) return bad(fn, "out must be 2-byte aligned");
    if (overlap(x_bf16, uint64_t(rows) * wg.k * 2u, out_bf16, uint64_t(rows) * wg.n * 2u)) return bad(fn, "out aliases x");
    const uint32_t wn   = w4_cfg_wn(wg.n);
    const uint32_t grid = (wg.n + 8u * wn - 1u) / (8u * wn);
    mg_dfm_gate_up_swiglu_kernel<<<grid, kW4Threads, 0, stream>>>(x_bf16, wg.w, wg.s_block, wg.scalar_scale, wu.w,
                                                                   wu.s_block, wu.scalar_scale, out_bf16, wg.n, wg.k,
                                                                   rows, wg.n, wn);
    return launch_status(fn);
}

Status mg_df_lm_head_top16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, uint32_t rows,
                               int32_t vocab_offset, void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32,
                               float* out_vals_f32) {
    constexpr const char* fn = "mg_df_lm_head_top16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxRows) return bad(fn, "rows > 16");
    if (x_bf16 == nullptr || w.w == nullptr || w.s_block == nullptr || scratch == nullptr || out_ids_i32 == nullptr ||
        out_vals_f32 == nullptr)
        return bad(fn, "null pointer");
    if (w.n == 0u || w.n > 0x7FFFFFFFu || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n / w.k out of range");
    if (vocab_offset < 0 || int64_t(vocab_offset) + w.n > 0x7FFFFFFFLL) return bad(fn, "vocab_offset out of range");
    if (scratch_bytes < mg_df_lm_head_top16_scratch_bytes(rows)) return bad(fn, "scratch too small");
    if (!aligned(scratch, 4u)) return bad(fn, "scratch must be 4-byte aligned");
    if (!mg_nvfp4_w4a16_r16_mma_eligible(x_bf16, w))
        return unsupported(fn, "needs w.k % 32 == 0, 16-byte aligned x / w.w, 2-byte aligned s_block");
    const uint64_t ls    = uint64_t(rows) * kMgDfTopK;  // list stride (elements)
    const uint64_t slots = uint64_t(kMgDfHeadCtas) + 2u;
    auto* const    ids   = static_cast<int32_t*>(scratch);
    auto* const    vals  = reinterpret_cast<float*>(ids + slots * ls);
    const uint32_t tiles = (w.n + kHeadBN - 1u) / kHeadBN;
    const uint32_t G     = std::min(kMgDfHeadCtas, tiles);
    mg_dfm_lm_head_top16_kernel<<<G, kW4Threads, 0, stream>>>(x_bf16, w.w, w.s_block, w.scalar_scale, w.n, w.k, rows,
                                                               vocab_offset, ids, vals);
    if (Status st = launch_status(fn); !st.ok()) return st;
    // Exact list merge (mg_dflash_exact.cu): the top-16 of the union is unique under the strict total order, so the
    // grouping below never changes the result.
    if (G <= kMgDfMaxMergeLists) return mg_df_top16_merge_exact(stream, ids, vals, G, ls, rows, out_ids_i32, out_vals_f32);
    int32_t* const t_ids  = ids + uint64_t(kMgDfHeadCtas) * ls;
    float* const   t_vals = vals + uint64_t(kMgDfHeadCtas) * ls;
    if (Status st = mg_df_top16_merge_exact(stream, ids, vals, kMgDfMaxMergeLists, ls, rows, t_ids, t_vals); !st.ok())
        return st;
    const uint64_t o = uint64_t(kMgDfMaxMergeLists) * ls;
    if (Status st = mg_df_top16_merge_exact(stream, ids + o, vals + o, G - kMgDfMaxMergeLists, ls, rows, t_ids + ls,
                                            t_vals + ls);
        !st.ok())
        return st;
    return mg_df_top16_merge_exact(stream, t_ids, t_vals, 2u, ls, rows, out_ids_i32, out_vals_f32);
}

} // namespace stator::muse_glimmer::kernels
