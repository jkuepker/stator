// src/models/muse_glimmer/kernels/mg_mma.cu — Muse-Glimmer-1.5 prefill kernels (sm_121a, fast-math TU).
//
//   * mg_nvfp4_gemm_prefill: per N tile, mg_nvfp4_dequant_bf16_kernel writes the EXACT BF16 e2m1 * e4m3 weights
//     (<= 6 significant bits => no rounding) into the caller's scratch, then one cuBLASLt BF16 x BF16 -> FP32-compute
//     matmul with alpha = scalar_scale (the single scalar rounding point shared with the exact GEMV).
//   * mg_prefill_attn_kernel<kPaged>: flash-style causal attention with warp-level
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (NO tcgen05 / TMEM). Block = 4 warps x 16 query rows of
//     one q head; keys in tiles of 32 (K tile row-major, V tile transposed in shared memory); online softmax in FP32
//     with the row statistics shared by the 4 lanes of a quad. Probabilities are rounded to BF16 for P @ V.
//   * mg_nvfp4_w4a16_r16_mma: decode / verify W4A16 GEMV, R = 1..16 rows as one m16 tile of the same BF16 warp MMA
//     (R = 17..32: two m16 tiles, R = 33..64: four m16 tiles fed by the SAME decoded weight registers => the weights
//     stream once per 64-row pass), NVFP4 -> BF16
//     decoded EXACTLY in registers (prmt LUT + exact BF16x2 scale multiply), zero scratch, rows-exact (R-row == 1-row
//     bitwise); the only FP32 roundings outside the MMA are explicit non-ftz add.rn / mul.rn.
// Prefill paths are tolerance-checked against the exact paths (not bitwise).

#include "mg_kernels.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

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
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
}
Status lt_status(cublasStatus_t s, const char* fn, const char* what) {
    if (s == CUBLAS_STATUS_SUCCESS) return Status::Ok();
    return Status::Err(ErrorCode::BackendError,
                       std::string(fn) + ": " + what + " failed (cublasStatus " + std::to_string(int(s)) + ")");
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
uint32_t align_of(const void* p) noexcept {
    const uintptr_t v = reinterpret_cast<uintptr_t>(p);
    uint32_t        a = 256u;
    while (a > 1u && (v & (a - 1u)) != 0u) a >>= 1;
    return a;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers (duplicated from mg_exact.cu: separate TU, exact bit manipulations unaffected by fast math)
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) { return uint32_t(f2bf(lo)) | (uint32_t(f2bf(hi)) << 16); }
__device__ __forceinline__ float e2m1f(uint32_t c) {
    const uint32_t mag  = c & 7u;
    uint32_t       bits = mag < 2u ? (mag != 0u ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}
// Integer-only E4M3 decode (subnormals m * 2^-9 are normal FP32 values, so FTZ never applies).
__device__ __forceinline__ float e4m3f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u, s = (b & 0x80u) << 24;
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u | s);
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        // m * 2^-9 with m in 1..7: normalise the 3-bit mantissa.
        uint32_t ex = 118u, mm = m;  // 2^-9 => biased exponent 118 for mantissa 1.xxx
        while ((mm & 4u) == 0u) {
            mm <<= 1;
            --ex;
        }
        return __uint_as_float(s | ((ex + 2u) << 23) | ((mm & 3u) << 21));
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// ---------------------------------------------------------------------------------------------------------------------
// NVFP4 -> exact BF16 weight tile
// ---------------------------------------------------------------------------------------------------------------------
// out (BF16 pairs) [nt, K / 2] for weight rows [n0, n0 + nt).
__global__ void mg_nvfp4_dequant_bf16_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sb, uint32_t K,
                                             uint32_t n0, uint32_t nt, uint32_t* __restrict__ out) {
    const uint32_t half  = K / 2u;
    const uint64_t total = uint64_t(nt) * half;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t n    = idx / half;
        const uint32_t j    = uint32_t(idx % half);
        const uint64_t row  = uint64_t(n0) + n;
        const uint32_t byte = w[row * half + j];
        const float    sc   = e4m3f(sb[row * (K / 16u) + j / 8u]);
        // e2m1 * e4m3 is exact in FP32 and in BF16 (both operands are exactly representable, <= 6 significant bits).
        out[idx] = pack_bf2(e2m1f(byte & 15u) * sc, e2m1f(byte >> 4) * sc);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Warp MMA (BF16 m16n8k16, FP32 accumulate)
// ---------------------------------------------------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------------------------------------------------
// W4A16 warp-MMA NVFP4 GEMV (mg_nvfp4_w4a16_r16_mma): decode / verify rows R = 1..16 as ONE m16 MMA tile, R = 17..32
// as TWO m16 tiles sharing every decoded weight register (kM32), R = 33..64 as FOUR (kM64, separate kernel below)
// ---------------------------------------------------------------------------------------------------------------------
// CTA = 8 warps = kWN (along N) x kWK (intra-CTA split of K); every warp owns ONE n8 output tile (weight rows
// n0 .. n0 + 7) and the K chunks c = wk, wk + kWK, ... of kW4Chunk = 128 elements. (kWN, kWK) is chosen from N alone.
//
// K permutation (exact: a dot product is order-free mathematically and the chosen order is FIXED per (N, K)):
//   lane (g = lane / 4, t = lane % 4) loads ONE uint4 of weight row n0 + g per chunk = elements k = 128 c + 32 t + i,
//   i = 0..31 (the 4 lanes of a row read 64 contiguous bytes), plus the matching 2 E4M3 block scales (one u16).
//   MMA step s = 0..7 of the chunk feeds lane (g, t)'s B fragment slots (k_mma = 2t, 2t+1 | 2t+8, 2t+9) with its own
//   elements i = 4s, 4s+1 | 4s+2, 4s+3. The A fragment of the same lane takes the SAME real k of x rows g and g + 8,
//   i.e. x[row][128 c + 32 t + 4 s .. + 3] — contiguous, so A is one uint4 per (row, step pair) straight from global
//   memory / L1 (x is a few hundred KB, L2-resident), no shared-memory staging and no shuffles. Rows >= R are +0.0
//   registers (never dereferenced); weight rows >= N and K tails (K % 128 != 0) are zero A and B fragments.
// Bitwise rows-invariance: D[m, n] of mma.sync depends only on A row m, B column n and C[m, n]; the chunk -> warp map,
// the step order and the reduction ((p_0 + p_1) + p_2) + ... depend only on (N, K) => row m has the same bits for every
// R (the tests check R-row == 1-row with memcmp).
//
// Dual m16 (kM32, R = 17..32): the warp keeps a second accumulator tile for x rows 16..31 (A rows g + 16, g + 24) and
// issues the same 8 MMA steps on it with the SAME B fragments (bq) — the NVFP4 weights are streamed and decoded ONCE for
// 32 rows. Tile 1 is K-split-reduced in the same fixed order, so rows 16..31 carry exactly the bits of a separate 16-row
// pass on x + 16 ldx (and of 1-row calls). kM32 = false (R <= 16) compiles exactly the single-tile kernel (no extra
// registers); kM32 = true trades occupancy for registers (__launch_bounds__(256, 1): STACK 0 / LOCAL 0 with the 128
// x-fragment registers of cur + next).
//
// Block scales (cold DRAM, one u16 per lane per chunk): the warp's OWN chunks are taken in groups of 4 (own index
// i = 4 G .. 4 G + 3, chunk wk + i kWK):
//   * coalesced (K % 128 == 0 and s_block 8-byte aligned => every row's scales are 8-byte aligned and no chunk is
//     partial): lane (g, t) loads ONE uint2 = all 8 scale bytes of weight row n0 + g for group chunk t (kWK == 1: the 4
//     lanes of a row read one contiguous 32-byte sector), then a 4 x 4 u16 transpose inside the quad (2 shfl.xor +
//     prmt, w4_scale_xpose) leaves lane t holding u16 t of chunks 0..3 — exactly what the per-chunk load srow[4 c + t]
//     returns. 1 load instruction per 4 chunks instead of 4.
//   * fallback (K % 128 != 0, or s_block only 2 / 4-byte aligned): lane t loads its 4 u16 directly.
//   Both deliver the same scale bytes to the same lanes for the same chunks => the arithmetic (and every output bit,
//   incl. the K reduction order) is unchanged. The next group is prefetched one group (4 own chunks) ahead.
constexpr uint32_t kW4Threads = 256;  // 8 warps
constexpr uint32_t kW4Chunk   = 128;  // K elements per warp chunk
constexpr uint32_t kW4Rows32  = 32;   // rows of one dual-m16 (kM32) pass

// prmt.b32 (generic mode): byte i of d = byte sel_i (3 lsbs) of {b, a}; sel_i msb set => sign-replicate that byte.
__device__ __forceinline__ uint32_t w4_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// Exact BF16x2 product of two BF16x2 operands whose products are exactly representable (e2m1 * e4m3): the RN
// rounding is the identity, and + (-0) keeps every product's bits (incl. signed zeros and NaN).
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

// float8_e4m3fn byte -> BF16 bits (exact; == bf16(mg_e4m3_value(b))): normal e != 0 => exponent e + 120, mantissa
// m << 4; subnormal m * 2^-9 is a normal BF16 (via an exact FP32 product); 0x7F / 0xFF => quiet NaN.
__device__ __forceinline__ uint32_t w4_e4m3_bf16(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    uint32_t       r   = (mag << 4) + 0x3C00u;
    if (mag < 8u) r = __float_as_uint(__fmul_rn(__uint2float_rn(mag), 0.001953125f)) >> 16;
    if (mag == 0x7Fu) r = 0x7FC0u;
    return r | ((b & 0x80u) << 8);
}

// 8 E2M1 nibbles of `w` (nibble i = element i, low nibble = even element) times the BF16 block scale `s2` (both
// halves) -> o[j] = BF16 pair (element 2j low half, 2j + 1 high half). Magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} =
// BF16 {0000, 3F00, 3F80, 3FC0, 4000, 4040, 4080, 40C0}: two byte LUT lookups (prmt indexed by the 3-bit magnitude),
// one interleave, the sign bit of every nibble via prmt sign replication, then one exact BF16x2 multiply.
__device__ __forceinline__ void w4_decode8(uint32_t w, uint32_t s2, uint32_t* o) {
    constexpr uint32_t kLoA = 0xC0800000u;  // low bytes of magnitudes 0..3
    constexpr uint32_t kLoB = 0xC0804000u;  // low bytes of magnitudes 4..7
    constexpr uint32_t kHiA = 0x3F3F3F00u;  // high bytes of magnitudes 0..3
    constexpr uint32_t kHiB = 0x40404040u;  // high bytes of magnitudes 4..7
    const uint32_t     sel0 = w & 0x7777u;           // magnitudes of elements 0..3 (selector msbs clear => copy)
    const uint32_t     sel1 = (w >> 16) & 0x7777u;   // magnitudes of elements 4..7
    const uint32_t     l0 = w4_prmt(kLoA, kLoB, sel0), h0 = w4_prmt(kHiA, kHiB, sel0);
    const uint32_t     l1 = w4_prmt(kLoA, kLoB, sel1), h1 = w4_prmt(kHiA, kHiB, sel1);
    // Sign bytes: byte j of (w << 4) has msb = sign of element 2j, byte j of w has msb = sign of element 2j + 1.
    const uint32_t w4 = w << 4;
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
// kM32 = false: x rows g, g + 8 (one m16 tile); kM32 = true: x rows g, g + 8, g + 16, g + 24 (two m16 tiles).
template <bool kM32>
struct W4Frag {
    uint4 w;                    // 32 E2M1 nibbles of weight row n0 + g, elements 32 t .. 32 t + 31 of the chunk
    uint4 x[kM32 ? 4 : 2][4];   // x row g + 8 j, elements 32 t + 8 q .. + 7 (q = 0..3)
};

template <bool kM32>
struct W4Lane {
    const uint4*    wrow;                // weight row n0 + g as uint4 (chunk c, lane t: index 4 c + t)
    const uint16_t* srow;                // its block scales as u16 (chunk c, lane t: index 4 c + t)
    const uint4*    x[kM32 ? 4 : 2];     // x row g + 8 j as uint4 (chunk c, lane t, q: index 16 c + 4 t + q)
    uint32_t        t;
    uint32_t        K;
    uint32_t        C;                   // chunks = ceil(K / 128)
    bool            n_ok;
    bool            s8;                  // coalesced uint2 scale path (warp-uniform: depends on K and s_block only)
    bool            rx[kM32 ? 4 : 2];    // x row g + 8 j < R
};

template <bool kM32>
__device__ __forceinline__ void w4_load(W4Frag<kM32>& f, const W4Lane<kM32>& L, uint32_t c) {
    constexpr uint32_t kXR = kM32 ? 4u : 2u;
    const uint4        z   = make_uint4(0u, 0u, 0u, 0u);
    const bool         seg = c < L.C && c * kW4Chunk + 32u * L.t < L.K;  // this lane's 32 elements exist (K % 32 == 0)
    f.w                    = z;
    if (seg && L.n_ok) f.w = w4_ld_stream(L.wrow + 4u * c + L.t);
    const uint32_t xo = 16u * c + 4u * L.t;
#pragma unroll
    for (uint32_t j = 0; j < kXR; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) f.x[j][q] = (seg && L.rx[j]) ? __ldg(L.x[j] + xo + q) : z;
    }
}

// Raw block scales of the warp's own chunks i0 .. i0 + 3 (chunk wk + i kWK). Coalesced: lane t's uint2 = the 8 scale
// bytes of own chunk i0 + t (made per-lane by w4_scale_xpose). Fallback: lane t's own u16 of chunks i0 .. i0 + 3,
// already in the final layout {x: chunk 0 | chunk 1 << 16, y: chunk 2 | chunk 3 << 16}. Missing chunks / rows => 0.
template <bool kM32>
__device__ __forceinline__ uint2 w4_sload(const W4Lane<kM32>& L, uint32_t wk, uint32_t kwk, uint32_t i0) {
    if (L.s8) {
        const uint32_t c = wk + (i0 + L.t) * kwk;
        return (L.n_ok && c < L.C) ? __ldg(reinterpret_cast<const uint2*>(L.srow) + c) : make_uint2(0u, 0u);
    }
    uint32_t h[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t c = wk + (i0 + j) * kwk;
        h[j] = (L.n_ok && c < L.C && c * kW4Chunk + 32u * L.t < L.K) ? uint32_t(__ldg(L.srow + 4u * c + L.t)) : 0u;
    }
    return make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
}

// 4 x 4 u16 transpose inside each quad (lanes 4 g .. 4 g + 3; full-warp shuffles, warp-uniform call sites).
// In : lane t holds row t = A[t][0..3] (A[j][k] = u16 k of group chunk j) as {x: A[t][0] | A[t][1] << 16, y: A[t][2..3]}.
// Out: lane t holds column t = {x: A[0][t] | A[1][t] << 16, y: A[2][t] | A[3][t] << 16}.
__device__ __forceinline__ uint2 w4_scale_xpose(uint2 v, uint32_t t) {
    // Stage 1 (xor 2): swap the off-diagonal 2 x 2 blocks => lane t: P = A[t & 1][2 (t >> 1) ..], Q = A[(t & 1) + 2][..].
    const bool     hi2 = (t & 2u) != 0u;
    const uint32_t r1  = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? v.x : v.y, 2);
    const uint32_t P   = hi2 ? r1 : v.x;
    const uint32_t Q   = hi2 ? v.y : r1;
    // Stage 2 (xor 1): keep the halves of column t, send the partner's column halves.
    const bool     odd  = (t & 1u) != 0u;
    const uint32_t lo2  = w4_prmt(P, Q, 0x5410u);  // {P.lo, Q.lo}: column 2 (t >> 1)
    const uint32_t hi2w = w4_prmt(P, Q, 0x7632u);  // {P.hi, Q.hi}: column 2 (t >> 1) + 1
    const uint32_t r2   = __shfl_xor_sync(0xFFFFFFFFu, odd ? lo2 : hi2w, 1);
    const uint32_t keep = odd ? hi2w : lo2;        // rows (t & 1), (t & 1) + 2 of column t
    const uint32_t ev   = odd ? r2 : keep;         // rows 0, 2
    const uint32_t od   = odd ? keep : r2;         // rows 1, 3
    return make_uint2(w4_prmt(ev, od, 0x5410u), w4_prmt(ev, od, 0x7632u));
}

// u16 scale pair of group chunk j (compile-time j after unrolling, or two selects).
__device__ __forceinline__ uint32_t w4_group_scale(uint2 sg, uint32_t j) {
    const uint32_t v = j < 2u ? sg.x : sg.y;
    return (j & 1u) != 0u ? (v >> 16) : (v & 0xFFFFu);
}

// One chunk: 8 MMA steps per m16 tile; every tile consumes the SAME decoded B fragments.
template <bool kM32>
__device__ __forceinline__ void w4_compute(float (&acc)[kM32 ? 2 : 1][4], const W4Frag<kM32>& f, uint32_t s) {
    constexpr uint32_t kT = kM32 ? 2u : 1u;
    const uint32_t     e0 = w4_e4m3_bf16(s & 0xFFu), e1 = w4_e4m3_bf16((s >> 8) & 0xFFu);
    const uint32_t     s0 = e0 | (e0 << 16), s1 = e1 | (e1 << 16);
    const uint32_t     wv[4] = {f.w.x, f.w.y, f.w.z, f.w.w};
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {  // weight word q = elements 8 q .. 8 q + 7 = MMA steps 2 q, 2 q + 1
        uint32_t bq[4];
        w4_decode8(wv[q], q < 2u ? s0 : s1, bq);
#pragma unroll
        for (uint32_t tt = 0; tt < kT; ++tt) {
            const uint4& a = f.x[2u * tt][q];       // x row 16 tt + g
            const uint4& b = f.x[2u * tt + 1u][q];  // x row 16 tt + g + 8
            // step 2q   : A {x[g][8q + 0, 1], x[g + 8][..], x[g][8q + 2, 3], x[g + 8][..]}, B {elements 0, 1 | 2, 3}
            mma_bf16(acc[tt], a.x, b.x, a.y, b.y, bq[0], bq[1]);
            // step 2q+1 : elements 8q + 4 .. 8q + 7
            mma_bf16(acc[tt], a.z, b.z, a.w, b.w, bq[2], bq[3]);
        }
    }
}

// grid ceil(N / (8 kWN)), 256 threads. x [R, ldx] BF16 (R <= 16, or 17..32 with kM32), out [R, ldo] (F32 or BF16).
template <uint32_t kWN, uint32_t kWK, bool kM32>
__launch_bounds__(kW4Threads, kM32 ? 1 : 2)
__global__ void mg_nvfp4_w4a16_mma_kernel(const uint16_t* __restrict__ x, uint32_t ldx, const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ sb, float s2, void* __restrict__ out,
                                          int out_f32, uint32_t N, uint32_t K, uint32_t R, uint32_t ldo) {
    static_assert(kWN * kWK * 32u == kW4Threads, "8 warps = kWN x kWK");
    constexpr uint32_t kT  = kM32 ? 2u : 1u;  // m16 tiles
    constexpr uint32_t kXR = 2u * kT;         // x rows per lane: g + 8 j
    const uint32_t     lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t     wn = warp % kWN, wk = warp / kWN;
    const uint32_t     g = lane >> 2, t = lane & 3u;
    const uint32_t     n0 = blockIdx.x * (8u * kWN) + 8u * wn;
    const uint32_t     n  = n0 + g;

    W4Lane<kM32> L;
    L.t    = t;
    L.K    = K;
    L.C    = (K + kW4Chunk - 1u) / kW4Chunk;
    L.n_ok = n < N;
    L.s8   = (K % kW4Chunk) == 0u && (reinterpret_cast<uintptr_t>(sb) & 7u) == 0u;
    L.wrow = reinterpret_cast<const uint4*>(w + uint64_t(L.n_ok ? n : 0u) * (K / 2u));
    L.srow = reinterpret_cast<const uint16_t*>(sb + uint64_t(L.n_ok ? n : 0u) * (K / 16u));
#pragma unroll
    for (uint32_t j = 0; j < kXR; ++j) {
        const uint32_t r = g + 8u * j;
        L.rx[j]          = r < R;
        L.x[j]           = reinterpret_cast<const uint4*>(x + uint64_t(L.rx[j] ? r : 0u) * ldx);
    }

    float acc[kT][4];
#pragma unroll
    for (uint32_t tt = 0; tt < kT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

    // Own chunks c_i = wk + i kWK, i < nmy (== `for (c = wk; c < C; c += kWK)`), in groups of 4 for the scales.
    const uint32_t nmy  = wk < L.C ? (L.C - wk + kWK - 1u) / kWK : 0u;
    uint2          sraw = w4_sload(L, wk, kWK, 0u);
    W4Frag<kM32>   cur, nxt;
    w4_load(cur, L, wk);
    for (uint32_t i0 = 0; i0 < nmy; i0 += 4u) {  // warp-uniform trip count
        uint2 sg = sraw;
        if (L.s8) sg = w4_scale_xpose(sraw, t);  // grid-uniform branch: all 32 lanes shuffle
        sraw = w4_sload(L, wk, kWK, i0 + 4u);    // next group, 4 own chunks ahead
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (i0 + j < nmy) {  // warp-uniform
                w4_load(nxt, L, wk + (i0 + j + 1u) * kWK);  // prefetch (zero fragments past the last chunk, no access)
                w4_compute<kM32>(acc, cur, w4_group_scale(sg, j));
                cur = nxt;
            }
        }
    }

    if constexpr (kWK > 1u) {  // fixed-order intra-CTA K reduction per tile: acc_0 + p_1 + p_2 + ... (left to right)
        __shared__ __align__(16) float red[(kWK - 1u) * kWN * kT * 128u];
        if (wk != 0u) {
#pragma unroll
            for (uint32_t tt = 0; tt < kT; ++tt) {
                float* p = red + (((wk - 1u) * kWN + wn) * kT + tt) * 128u + lane * 4u;
                *reinterpret_cast<float4*>(p) = make_float4(acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3]);
            }
        }
        __syncthreads();
        if (wk != 0u) return;
#pragma unroll
        for (uint32_t j = 1; j < kWK; ++j) {
#pragma unroll
            for (uint32_t tt = 0; tt < kT; ++tt) {
                const float4 p =
                    *reinterpret_cast<const float4*>(red + (((j - 1u) * kWN + wn) * kT + tt) * 128u + lane * 4u);
                acc[tt][0] = w4_add_rn(acc[tt][0], p.x);
                acc[tt][1] = w4_add_rn(acc[tt][1], p.y);
                acc[tt][2] = w4_add_rn(acc[tt][2], p.z);
                acc[tt][3] = w4_add_rn(acc[tt][3], p.w);
            }
        }
    }

    // C fragment of tile tt: acc[tt][0, 1] = row 16 tt + g, columns n0 + 2t, + 1; acc[tt][2, 3] = row 16 tt + g + 8.
#pragma unroll
    for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t r  = 16u * tt + (i < 2u ? g : g + 8u);
            const uint32_t cn = n0 + 2u * t + (i & 1u);
            if (r < R && cn < N) {
                const float    y = w4_mul_rn(acc[tt][i], s2);
                const uint64_t o = uint64_t(r) * ldo + cn;
                if (out_f32 != 0) static_cast<float*>(out)[o] = y;
                else static_cast<uint16_t*>(out)[o] = f2bf(y);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Quad m16 (kM64, R = 33..64): ONE pass, weights streamed and decoded ONCE for up to 64 rows
// ---------------------------------------------------------------------------------------------------------------------
// Same CTA / warp / chunk map, same block-scale groups and same K-split reduction as mg_nvfp4_w4a16_mma_kernel; the
// warp keeps FOUR accumulator tiles (rows 16 tt .. 16 tt + 15, tt = 0..3; tiles with 16 tt >= R are skipped, a
// CTA-uniform test). Per own chunk the lane's weight uint4 (register ring kW4M64Depth chunks deep) and its block scale
// are decoded ONCE into the 16 B-fragment registers of the 8 MMA steps; then, tile by tile, the lane loads the tile's
// A fragments (x rows 16 tt + g and 16 tt + g + 8: 8 uint4, L1 / L2 resident — every warp of the grid reads the same
// x) right before the tile's 8 MMA steps. Only one tile's x fragments are live (never 64 rows), so the kernel stays
// at STACK 0 / LOCAL 0 under __launch_bounds__(256, 1).
// Bits: every tile receives steps 0..7 of each own chunk in ascending chunk order with the SAME A / B operands as the
// single-tile kernel run on x + 16 tt ldx (rows >= R and K tails are +0.0 A, missing weights +0.0 B), and the K-split
// partials of tile tt are reduced in the same fixed order ((p0 + p1) + p2) + ... through ONE tile-sized shared buffer
// reused tile after tile (__syncthreads between tiles) => rows 16 tt .. 16 tt + 15 == a separate 16-row pass, bitwise.
constexpr uint32_t kW4Rows64    = 64;  // rows of one quad-m16 (kM64) pass
constexpr uint32_t kW4M64Depth  = 3;   // weight prefetch depth (chunks) of the kM64 kernel
constexpr uint32_t kW4M64Tiles  = 4;   // m16 tiles of the kM64 kernel

// Weight uint4 of own chunk c (zero past the last chunk / K tail / row N) — the weight half of w4_load.
__device__ __forceinline__ uint4 w4_wload(const W4Lane<false>& L, uint32_t c) {
    const bool seg = c < L.C && c * kW4Chunk + 32u * L.t < L.K;
    return (seg && L.n_ok) ? w4_ld_stream(L.wrow + 4u * c + L.t) : make_uint4(0u, 0u, 0u, 0u);
}

// Decode one chunk's weight uint4 (32 E2M1 nibbles, u16 scale pair s) into the B fragments of MMA steps 0..7:
// b[4 q + 0, 1] = step 2 q, b[4 q + 2, 3] = step 2 q + 1 (== w4_compute's per-q w4_decode8).
__device__ __forceinline__ void w4_decode_chunk(uint4 wq, uint32_t s, uint32_t (&b)[16]) {
    const uint32_t e0 = w4_e4m3_bf16(s & 0xFFu);
    const uint32_t e1 = w4_e4m3_bf16((s >> 8) & 0xFFu);
    const uint32_t s0 = e0 | (e0 << 16);
    const uint32_t s1 = e1 | (e1 << 16);
    w4_decode8(wq.x, s0, b + 0);
    w4_decode8(wq.y, s0, b + 4);
    w4_decode8(wq.z, s1, b + 8);
    w4_decode8(wq.w, s1, b + 12);
}

// grid ceil(N / (8 kWN)), 256 threads. x [R, ldx] BF16 (R = 33..64; any R <= 64 is correct), out [R, ldo].
template <uint32_t kWN, uint32_t kWK>
__launch_bounds__(kW4Threads, 1)
__global__ void mg_nvfp4_w4a16_mma_m64_kernel(const uint16_t* __restrict__ x, uint32_t ldx,
                                              const uint8_t* __restrict__ w, const uint8_t* __restrict__ sb, float s2,
                                              void* __restrict__ out, int out_f32, uint32_t N, uint32_t K, uint32_t R,
                                              uint32_t ldo) {
    static_assert(kWN * kWK * 32u == kW4Threads, "8 warps = kWN x kWK");
    constexpr uint32_t kT = kW4M64Tiles;
    constexpr uint32_t kD = kW4M64Depth;
    const uint32_t     lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t     wn = warp % kWN, wk = warp / kWN;
    const uint32_t     g = lane >> 2, t = lane & 3u;
    const uint32_t     n0 = blockIdx.x * (8u * kWN) + 8u * wn;
    const uint32_t     n  = n0 + g;
    const uint32_t     nt = (R + 15u) / 16u;  // live m16 tiles (CTA-uniform)

    W4Lane<false> L;  // weight / scale fields only (x fields unused by this kernel)
    L.t     = t;
    L.K     = K;
    L.C     = (K + kW4Chunk - 1u) / kW4Chunk;
    L.n_ok  = n < N;
    L.s8    = (K % kW4Chunk) == 0u && (reinterpret_cast<uintptr_t>(sb) & 7u) == 0u;
    L.wrow  = reinterpret_cast<const uint4*>(w + uint64_t(L.n_ok ? n : 0u) * (K / 2u));
    L.srow  = reinterpret_cast<const uint16_t*>(sb + uint64_t(L.n_ok ? n : 0u) * (K / 16u));
    L.x[0]  = nullptr;
    L.x[1]  = nullptr;
    L.rx[0] = false;
    L.rx[1] = false;
    const uint4*   xv  = reinterpret_cast<const uint4*>(x);  // row r, chunk c, lane t, q: r ldx4 + 16 c + 4 t + q
    const uint64_t ld4 = ldx / 8u;

    float acc[kT][4];
#pragma unroll
    for (uint32_t tt = 0; tt < kT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

    const uint32_t nmy = wk < L.C ? (L.C - wk + kWK - 1u) / kWK : 0u;
    uint4          ring[kD];
#pragma unroll
    for (uint32_t d = 0; d < kD; ++d) ring[d] = w4_wload(L, wk + d * kWK);
    uint2       sraw = w4_sload(L, wk, kWK, 0u);
    uint2       sg   = make_uint2(0u, 0u);
    const uint4 z    = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t i0 = 0; i0 < nmy; i0 += kD) {  // warp-uniform trip count
#pragma unroll
        for (uint32_t d = 0; d < kD; ++d) {
            const uint32_t i = i0 + d;
            if (i < nmy) {  // warp-uniform
                const uint32_t c = wk + i * kWK;
                if ((i & 3u) == 0u) {  // warp-uniform: new scale group (all 32 lanes shuffle)
                    sg   = L.s8 ? w4_scale_xpose(sraw, t) : sraw;
                    sraw = w4_sload(L, wk, kWK, i + 4u);  // 4 own chunks ahead
                }
                uint32_t bq[16];
                w4_decode_chunk(ring[d], w4_group_scale(sg, i & 3u), bq);
                ring[d] = w4_wload(L, c + kD * kWK);  // refill: kD own chunks ahead
                const bool     seg = c * kW4Chunk + 32u * t < K;  // lane's 32 elements exist (c < C here)
                const uint64_t xo  = 16u * uint64_t(c) + 4u * t;
#pragma unroll
                for (uint32_t tt = 0; tt < kT; ++tt) {
                    if (tt < nt) {  // CTA-uniform
                        const uint32_t ra = 16u * tt + g, rb = ra + 8u;
                        const bool     oa = seg && ra < R, ob = seg && rb < R;
                        uint4          a[4], b[4];
#pragma unroll
                        for (uint32_t q = 0; q < 4u; ++q) {
                            a[q] = oa ? __ldg(xv + uint64_t(ra) * ld4 + xo + q) : z;
                            b[q] = ob ? __ldg(xv + uint64_t(rb) * ld4 + xo + q) : z;
                        }
#pragma unroll
                        for (uint32_t q = 0; q < 4u; ++q) {
                            mma_bf16(acc[tt], a[q].x, b[q].x, a[q].y, b[q].y, bq[4u * q], bq[4u * q + 1u]);  // 2q
                            mma_bf16(acc[tt], a[q].z, b[q].z, a[q].w, b[q].w, bq[4u * q + 2u], bq[4u * q + 3u]);
                        }
                    }
                }
            }
        }
    }

    if constexpr (kWK > 1u) {  // fixed-order K reduction per tile, ONE tile-sized buffer reused tile after tile
        __shared__ __align__(16) float red[(kWK - 1u) * kWN * 128u];
#pragma unroll
        for (uint32_t tt = 0; tt < kT; ++tt) {
            if (tt < nt) {  // CTA-uniform: every thread reaches both barriers
                if (wk != 0u) {
                    float* p = red + ((wk - 1u) * kWN + wn) * 128u + lane * 4u;
                    *reinterpret_cast<float4*>(p) = make_float4(acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3]);
                }
                __syncthreads();
                if (wk == 0u) {
#pragma unroll
                    for (uint32_t j = 1; j < kWK; ++j) {
                        const float4 p =
                            *reinterpret_cast<const float4*>(red + ((j - 1u) * kWN + wn) * 128u + lane * 4u);
                        acc[tt][0] = w4_add_rn(acc[tt][0], p.x);
                        acc[tt][1] = w4_add_rn(acc[tt][1], p.y);
                        acc[tt][2] = w4_add_rn(acc[tt][2], p.z);
                        acc[tt][3] = w4_add_rn(acc[tt][3], p.w);
                    }
                }
                __syncthreads();  // buffer free for the next tile
            }
        }
        if (wk != 0u) return;
    }

#pragma unroll
    for (uint32_t tt = 0; tt < kT; ++tt) {
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t r  = 16u * tt + (i < 2u ? g : g + 8u);
            const uint32_t cn = n0 + 2u * t + (i & 1u);
            if (r < R && cn < N) {
                const float    y = w4_mul_rn(acc[tt][i], s2);
                const uint64_t o = uint64_t(r) * ldo + cn;
                if (out_f32 != 0) static_cast<float*>(out)[o] = y;
                else static_cast<uint16_t*>(out)[o] = f2bf(y);
            }
        }
    }
}

constexpr uint32_t kPThreads  = 128;  // 4 warps
constexpr uint32_t kPQ        = 64;   // query rows per block (16 per warp)
constexpr uint32_t kPK        = 32;   // keys per tile
constexpr uint32_t kQStride   = 136;  // bf16 per Q row in smem (128 + 8 pad => conflict-free A fragments)
constexpr uint32_t kKStride   = 136;  // bf16 per K row in smem
constexpr uint32_t kVtStride  = 40;   // bf16 per transposed V row (32 keys + 8 pad)
constexpr uint32_t kDTiles    = kMgHeadDim / 8u;   // 16 output n-tiles
constexpr uint32_t kKTiles    = kPK / 8u;          // 4 score n-tiles

struct PrefillArgs {
    const uint16_t* q;
    const uint16_t* k_chunk;
    const uint16_t* v_chunk;
    const uint16_t* k_ring;
    const uint16_t* v_ring;
    MgPagedKv       kv;
    uint16_t*       out;
    uint32_t        T;
    int64_t         base;  // SWA: hist_len (chunk row t has position base + t); full: pos0
    uint32_t        q_heads;
    uint32_t        kv_heads;
    uint32_t        ring_cap;
    uint32_t        window;
    float           scale;
};

// Lowest visible key of query position qp.
template <bool kPaged>
__device__ __forceinline__ int64_t key_lo(const PrefillArgs& a, int64_t qp) {
    if (kPaged) return 0;
    int64_t lo = 0;
    if (a.window != 0u && qp + 1 > int64_t(a.window)) lo = qp + 1 - int64_t(a.window);
    if (a.base - int64_t(a.ring_cap) > lo) lo = a.base - int64_t(a.ring_cap);
    return lo;
}

template <bool kPaged>
__device__ __forceinline__ const uint16_t* prefill_key_row(const PrefillArgs& a, int64_t p, uint32_t g, bool v) {
    const uint32_t width = a.kv_heads * kMgHeadDim;
    if (kPaged) {
        if (p < 0) return nullptr;
        const int64_t page = p / int64_t(a.kv.page_tokens);
        if (page >= int64_t(a.kv.max_blocks)) return nullptr;
        const int32_t ent = a.kv.block_table[page];
        if (ent < 0 || uint32_t(ent) >= a.kv.num_pages) return nullptr;
        const int64_t slot = p - page * int64_t(a.kv.page_tokens);
        const int64_t off  = (int64_t(ent) * a.kv.page_tokens + slot) * int64_t(width) + int64_t(g) * kMgHeadDim;
        return static_cast<const uint16_t*>(v ? a.kv.v_pool : a.kv.k_pool) + off;
    }
    if (p < 0) return nullptr;
    if (p < a.base) return (v ? a.v_ring : a.k_ring) + (uint64_t(p) % a.ring_cap) * width + uint64_t(g) * kMgHeadDim;
    return (v ? a.v_chunk : a.k_chunk) + uint64_t(p - a.base) * width + uint64_t(g) * kMgHeadDim;
}

// grid (ceil(T / 64), q_heads), 128 threads.
template <bool kPaged>
__global__ void mg_prefill_attn_kernel(PrefillArgs a) {
    __shared__ __align__(16) uint16_t q_s[kPQ * kQStride];
    __shared__ __align__(16) uint16_t k_s[kPK * kKStride];
    __shared__ __align__(16) uint16_t vt_s[kMgHeadDim * kVtStride];
    __shared__ const uint32_t*        krow_s[kPK];
    __shared__ const uint32_t*        vrow_s[kPK];

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t grp = lane >> 2, tig = lane & 3u;
    const uint32_t h = blockIdx.y, G = a.q_heads / a.kv_heads, g = h / G;
    const uint32_t row0 = blockIdx.x * kPQ;
    const uint64_t q_ld = uint64_t(a.q_heads) * kMgHeadDim;

    // ---- Q tile (zero rows beyond T)
    for (uint32_t idx = tid; idx < kPQ * 64u; idx += kPThreads) {
        const uint32_t rr = idx >> 6, wd = idx & 63u;
        uint32_t       v  = 0u;
        if (row0 + rr < a.T)
            v = reinterpret_cast<const uint32_t*>(a.q + uint64_t(row0 + rr) * q_ld + uint64_t(h) * kMgHeadDim)[wd];
        *reinterpret_cast<uint32_t*>(&q_s[rr * kQStride + 2u * wd]) = v;
    }

    const uint32_t last_row = (row0 + kPQ - 1u < a.T) ? row0 + kPQ - 1u : a.T - 1u;
    const int64_t  blk_lo   = key_lo<kPaged>(a, a.base + row0);
    const int64_t  blk_hi   = a.base + last_row + 1;  // exclusive

    const uint32_t rA = row0 + warp * 16u + grp, rB = rA + 8u;
    const int64_t  pA = a.base + rA, pB = a.base + rB;
    const int64_t  loA = key_lo<kPaged>(a, pA), loB = key_lo<kPaged>(a, pB);
    const bool     vA = rA < a.T, vB = rB < a.T;

    float o[kDTiles][4];
#pragma unroll
    for (uint32_t i = 0; i < kDTiles; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    for (int64_t t0 = blk_lo; t0 < blk_hi; t0 += kPK) {
        __syncthreads();  // previous tile consumed; Q tile visible on the first pass
        if (tid < kPK) {
            const int64_t   p  = t0 + tid;
            const uint16_t* kr = nullptr;
            const uint16_t* vr = nullptr;
            if (p < blk_hi) {
                kr = prefill_key_row<kPaged>(a, p, g, false);
                vr = prefill_key_row<kPaged>(a, p, g, true);
            }
            const bool ok = kr != nullptr && vr != nullptr;
            krow_s[tid]   = ok ? reinterpret_cast<const uint32_t*>(kr) : nullptr;
            vrow_s[tid]   = ok ? reinterpret_cast<const uint32_t*>(vr) : nullptr;
        }
        __syncthreads();
        for (uint32_t idx = tid; idx < kPK * 64u; idx += kPThreads) {
            const uint32_t  j  = idx >> 6, wd = idx & 63u;
            const uint32_t* kr = krow_s[j];
            uint32_t        kw = 0u, vw = 0u;
            if (kr != nullptr) {
                kw = kr[wd];
                vw = vrow_s[j][wd];
            }
            *reinterpret_cast<uint32_t*>(&k_s[j * kKStride + 2u * wd]) = kw;
            vt_s[(2u * wd) * kVtStride + j]                             = uint16_t(vw & 0xFFFFu);
            vt_s[(2u * wd + 1u) * kVtStride + j]                        = uint16_t(vw >> 16);
        }
        __syncthreads();

        // ---- S = Q K^T (16 rows x 32 keys per warp)
        float s[kKTiles][4];
#pragma unroll
        for (uint32_t i = 0; i < kKTiles; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
        const uint16_t* qa = q_s + (warp * 16u + grp) * kQStride + tig * 2u;
#pragma unroll
        for (uint32_t kk = 0; kk < kMgHeadDim / 16u; ++kk) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qa + kk * 16u);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qa + 8u * kQStride + kk * 16u);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qa + kk * 16u + 8u);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qa + 8u * kQStride + kk * 16u + 8u);
#pragma unroll
            for (uint32_t nt = 0; nt < kKTiles; ++nt) {
                const uint16_t* kb = k_s + (nt * 8u + grp) * kKStride + kk * 16u + tig * 2u;
                mma_bf16(s[nt], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(kb),
                         *reinterpret_cast<const uint32_t*>(kb + 8u));
            }
        }
        // ---- mask + scale; row maxima over the quad
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (uint32_t nt = 0; nt < kKTiles; ++nt) {
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t j   = nt * 8u + tig * 2u + (c & 1u);
                const int64_t  kp  = t0 + j;
                const bool     isA = c < 2u;
                const bool     vis = krow_s[j] != nullptr && (isA ? (vA && kp <= pA && kp >= loA)
                                                                  : (vB && kp <= pB && kp >= loB));
                s[nt][c]           = vis ? s[nt][c] * a.scale : -INFINITY;
                if (isA) mxA = fmaxf(mxA, s[nt][c]);
                else mxB = fmaxf(mxB, s[nt][c]);
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xFFFFFFFFu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xFFFFFFFFu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xFFFFFFFFu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xFFFFFFFFu, mxB, 2));
        const float nA = fmaxf(mA, mxA), nB = fmaxf(mB, mxB);
        const float uA = nA == -INFINITY ? 0.0f : nA, uB = nB == -INFINITY ? 0.0f : nB;
        const float alA = expf(mA - uA), alB = expf(mB - uB);  // mX == -inf => 0
        mA = nA;
        mB = nB;
        float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
        for (uint32_t nt = 0; nt < kKTiles; ++nt) {
            s[nt][0] = s[nt][0] == -INFINITY ? 0.0f : expf(s[nt][0] - uA);
            s[nt][1] = s[nt][1] == -INFINITY ? 0.0f : expf(s[nt][1] - uA);
            s[nt][2] = s[nt][2] == -INFINITY ? 0.0f : expf(s[nt][2] - uB);
            s[nt][3] = s[nt][3] == -INFINITY ? 0.0f : expf(s[nt][3] - uB);
            sumA += s[nt][0] + s[nt][1];
            sumB += s[nt][2] + s[nt][3];
        }
        lA = lA * alA + sumA;  // per-lane partial (alpha is uniform over the quad)
        lB = lB * alB + sumB;
#pragma unroll
        for (uint32_t dn = 0; dn < kDTiles; ++dn) {
            o[dn][0] *= alA;
            o[dn][1] *= alA;
            o[dn][2] *= alB;
            o[dn][3] *= alB;
        }
        // ---- O += P V (P re-packed from the score accumulators as A fragments)
#pragma unroll
        for (uint32_t kk = 0; kk < kPK / 16u; ++kk) {
            const uint32_t pa0 = pack_bf2(s[2u * kk][0], s[2u * kk][1]);
            const uint32_t pa1 = pack_bf2(s[2u * kk][2], s[2u * kk][3]);
            const uint32_t pa2 = pack_bf2(s[2u * kk + 1u][0], s[2u * kk + 1u][1]);
            const uint32_t pa3 = pack_bf2(s[2u * kk + 1u][2], s[2u * kk + 1u][3]);
#pragma unroll
            for (uint32_t dn = 0; dn < kDTiles; ++dn) {
                const uint16_t* vb = vt_s + (dn * 8u + grp) * kVtStride + kk * 16u + tig * 2u;
                mma_bf16(o[dn], pa0, pa1, pa2, pa3, *reinterpret_cast<const uint32_t*>(vb),
                         *reinterpret_cast<const uint32_t*>(vb + 8u));
            }
        }
    }

    lA += __shfl_xor_sync(0xFFFFFFFFu, lA, 1);
    lA += __shfl_xor_sync(0xFFFFFFFFu, lA, 2);
    lB += __shfl_xor_sync(0xFFFFFFFFu, lB, 1);
    lB += __shfl_xor_sync(0xFFFFFFFFu, lB, 2);
    const float iA = lA > 0.0f ? 1.0f / lA : 0.0f, iB = lB > 0.0f ? 1.0f / lB : 0.0f;
#pragma unroll
    for (uint32_t dn = 0; dn < kDTiles; ++dn) {
        const uint32_t d = dn * 8u + tig * 2u;
        if (vA)
            *reinterpret_cast<uint32_t*>(a.out + uint64_t(rA) * q_ld + uint64_t(h) * kMgHeadDim + d) =
                pack_bf2(o[dn][0] * iA, o[dn][1] * iA);
        if (vB)
            *reinterpret_cast<uint32_t*>(a.out + uint64_t(rB) * q_ld + uint64_t(h) * kMgHeadDim + d) =
                pack_bf2(o[dn][2] * iB, o[dn][3] * iB);
    }
}

Status check_prefill_common(const char* fn, uint32_t t_rows, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                            const void* q, const void* out) {
    if (t_rows > kMgMaxPrefillRows) return bad(fn, "t_rows > kMgMaxPrefillRows");
    if (head_dim != kMgHeadDim) return unsupported(fn, "head_dim must be 128");
    if (q_heads == 0u || kv_heads == 0u || q_heads % kv_heads != 0u || q_heads > 65535u)
        return bad(fn, "bad q_heads / kv_heads");
    if (q == nullptr || out == nullptr) return bad(fn, "null q / out");
    if (!aligned(q, 4u) || !aligned(out, 4u)) return bad(fn, "q / out must be 4-byte aligned");
    return Status::Ok();
}

// RAII holder of the per-call cuBLASLt descriptors (host objects; no stream work => capture-safe).
struct LtDescs {
    cublasLtMatmulDesc_t       op   = nullptr;
    cublasLtMatrixLayout_t     a    = nullptr;
    cublasLtMatrixLayout_t     b    = nullptr;
    cublasLtMatrixLayout_t     c    = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    LtDescs()                       = default;
    LtDescs(const LtDescs&)         = delete;
    LtDescs& operator=(const LtDescs&) = delete;
    ~LtDescs() {
        if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (a != nullptr) cublasLtMatrixLayoutDestroy(a);
        if (op != nullptr) cublasLtMatmulDescDestroy(op);
    }
};

// C[nt x T, ld ldo] (column-major view of row-major out[T, ldo] at column n0) = alpha * Wt^T (nt x K) * X^T (K x T).
Status lt_gemm_tile(const char* fn, cublasLtHandle_t h, cudaStream_t stream, const uint16_t* wt, const uint16_t* x,
                    void* c, bool c_f32, uint32_t nt, uint32_t T, uint32_t K, uint32_t ldo, float alpha, void* ws,
                    uint64_t ws_bytes) {
    LtDescs d;
    if (Status st = lt_status(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), fn, "MatmulDescCreate");
        !st.ok())
        return st;
    const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    if (Status st = lt_status(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)),
                              fn, "TRANSA");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)),
                              fn, "TRANSB");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, K, nt, int64_t(K)), fn, "layout A");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, K, T, int64_t(K)), fn, "layout B");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatrixLayoutCreate(&d.c, c_f32 ? CUDA_R_32F : CUDA_R_16BF, nt, T, int64_t(ldo)),
                              fn, "layout C");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatmulPreferenceCreate(&d.pref), fn, "PreferenceCreate"); !st.ok()) return st;
    const uint64_t ws_b = ws != nullptr ? ws_bytes : 0u;
    const uint32_t al_a = align_of(wt), al_b = align_of(x), al_c = align_of(c);
    if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                                   &ws_b, sizeof(ws_b)),
                              fn, "pref workspace");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                                                   &al_a, sizeof(al_a)),
                              fn, "pref align A");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                                                   &al_b, sizeof(al_b)),
                              fn, "pref align B");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                                                   &al_c, sizeof(al_c)),
                              fn, "pref align C");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
                                                                   &al_c, sizeof(al_c)),
                              fn, "pref align D");
        !st.ok())
        return st;
    cublasLtMatmulHeuristicResult_t res{};
    int                             found = 0;
    if (Status st = lt_status(cublasLtMatmulAlgoGetHeuristic(h, d.op, d.a, d.b, d.c, d.c, d.pref, 1, &res, &found), fn,
                              "AlgoGetHeuristic");
        !st.ok())
        return st;
    if (found < 1) return unsupported(fn, "cuBLASLt found no algorithm for this shape / alignment");
    const float beta = 0.0f;
    return lt_status(cublasLtMatmul(h, d.op, &alpha, wt, d.a, x, d.b, &beta, c, d.c, c, d.c, &res.algo,
                                    ws_b != 0u ? ws : nullptr, ws_b, stream),
                     fn, "cublasLtMatmul");
}

// W4A16 GEMV tiling: a pure function of N (never of rows) => rows-exact. GB10 has 48 SMs; the split variants keep
// >= 48 CTAs (8 warps each) down to N = 384 without cross-CTA reductions:
//   N >= 12288: BN 64 (8 x n8, no K split)   e.g. 19968 -> 312 CTAs, lm_head 202048 / 101024 -> 3157 / 1579
//   N >=  3072: BN 32 (4 x n8, 2-way K)      e.g. 3328 -> 104, 6656 -> 208, 9984 -> 312
//   N >=   768: BN 16 (2 x n8, 4-way K)      e.g. 1024 -> 64, 2048 -> 128
//   else      : BN  8 (1 x n8, 8-way K)      e.g. 128 -> 16, 256 -> 32, 512 -> 64
uint32_t w4_cfg_wn(uint32_t N) noexcept {
    if (N >= 12288u) return 8u;
    if (N >= 3072u) return 4u;
    if (N >= 768u) return 2u;
    return 1u;
}

template <bool kM32>
void w4_launch_t(cudaStream_t st, const uint16_t* x, uint32_t ldx, const MgNvfp4Weight& w, void* out, int f32,
                 uint32_t R, uint32_t ldo) {
    const uint32_t wn   = w4_cfg_wn(w.n);
    const dim3     grid((w.n + 8u * wn - 1u) / (8u * wn));
    switch (wn) {
        case 8u:
            mg_nvfp4_w4a16_mma_kernel<8, 1, kM32><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                              out, f32, w.n, w.k, R, ldo);
            break;
        case 4u:
            mg_nvfp4_w4a16_mma_kernel<4, 2, kM32><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                              out, f32, w.n, w.k, R, ldo);
            break;
        case 2u:
            mg_nvfp4_w4a16_mma_kernel<2, 4, kM32><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                              out, f32, w.n, w.k, R, ldo);
            break;
        default:
            mg_nvfp4_w4a16_mma_kernel<1, 8, kM32><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                              out, f32, w.n, w.k, R, ldo);
            break;
    }
}

// R = 33..64: quad m16 (kM64, weights streamed once for up to 64 rows).
void w4_launch_m64(cudaStream_t st, const uint16_t* x, uint32_t ldx, const MgNvfp4Weight& w, void* out, int f32,
                   uint32_t R, uint32_t ldo) {
    const uint32_t wn   = w4_cfg_wn(w.n);
    const dim3     grid((w.n + 8u * wn - 1u) / (8u * wn));
    switch (wn) {
        case 8u:
            mg_nvfp4_w4a16_mma_m64_kernel<8, 1><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                            out, f32, w.n, w.k, R, ldo);
            break;
        case 4u:
            mg_nvfp4_w4a16_mma_m64_kernel<4, 2><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                            out, f32, w.n, w.k, R, ldo);
            break;
        case 2u:
            mg_nvfp4_w4a16_mma_m64_kernel<2, 4><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                            out, f32, w.n, w.k, R, ldo);
            break;
        default:
            mg_nvfp4_w4a16_mma_m64_kernel<1, 8><<<grid, kW4Threads, 0, st>>>(x, ldx, w.w, w.s_block, w.scalar_scale,
                                                                            out, f32, w.n, w.k, R, ldo);
            break;
    }
}

// R = 1..16: single m16 tile; R = 17..32: dual m16; R = 33..64: quad m16 (weights streamed once per pass). Same
// per-row bits either way.
void w4_launch(cudaStream_t st, const uint16_t* x, uint32_t ldx, const MgNvfp4Weight& w, void* out, int f32,
               uint32_t R, uint32_t ldo) {
    if (R > kW4Rows32) w4_launch_m64(st, x, ldx, w, out, f32, R, ldo);
    else if (R > kMgMaxRows) w4_launch_t<true>(st, x, ldx, w, out, f32, R, ldo);
    else w4_launch_t<false>(st, x, ldx, w, out, f32, R, ldo);
}

} // namespace

namespace detail {
// The 7 kernels audited by mg_kernel_attrs_for_test (count fixed by tests/muse_glimmer/test_mg_kernels).
uint32_t mg_mma_kernel_fns(const void** out, uint32_t cap) noexcept {
    const void* fns[7] = {
        reinterpret_cast<const void*>(&mg_nvfp4_dequant_bf16_kernel),
        reinterpret_cast<const void*>(&mg_prefill_attn_kernel<false>),
        reinterpret_cast<const void*>(&mg_prefill_attn_kernel<true>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<8, 1, false>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<4, 2, false>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<2, 4, false>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<1, 8, false>),
    };
    const uint32_t n = cap < 7u ? cap : 7u;
    for (uint32_t i = 0; i < n; ++i) out[i] = fns[i];
    return n;
}
// The 4 dual-m16 (R = 17..32) W4A16 kernels, audited by mg_decode_fused_kernel_attrs_for_test (STACK 0 / LOCAL 0).
uint32_t mg_mma_m32_kernel_fns(const void** out, uint32_t cap) noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<8, 1, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<4, 2, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<2, 4, true>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_kernel<1, 8, true>),
    };
    const uint32_t n = cap < 4u ? cap : 4u;
    for (uint32_t i = 0; i < n; ++i) out[i] = fns[i];
    return n;
}
// The 4 quad-m16 (R = 33..64) W4A16 kernels, audited by mg_decode_fused_kernel_attrs_for_test (STACK 0 / LOCAL 0).
uint32_t mg_mma_m64_kernel_fns(const void** out, uint32_t cap) noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_m64_kernel<8, 1>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_m64_kernel<4, 2>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_m64_kernel<2, 4>),
        reinterpret_cast<const void*>(&mg_nvfp4_w4a16_mma_m64_kernel<1, 8>),
    };
    const uint32_t n = cap < 4u ? cap : 4u;
    for (uint32_t i = 0; i < n; ++i) out[i] = fns[i];
    return n;
}
} // namespace detail

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_nvfp4_gemm_prefill(cudaStream_t stream, void* cublaslt_handle, const uint16_t* x_bf16,
                             const MgNvfp4Weight& w, void* out, DType out_dtype, uint32_t t_rows,
                             uint16_t* w_scratch_bf16, uint64_t w_scratch_bytes, void* lt_workspace,
                             uint64_t lt_workspace_bytes, uint32_t ldo) {
    constexpr const char* fn = "mg_nvfp4_gemm_prefill";
    if (t_rows == 0u) return Status::Ok();
    if (t_rows > kMgMaxPrefillRows) return bad(fn, "t_rows > kMgMaxPrefillRows");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (cublaslt_handle == nullptr) return bad(fn, "null cuBLASLt handle");
    if (x_bf16 == nullptr || out == nullptr || w.w == nullptr || w.s_block == nullptr || w_scratch_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (w.n == 0u || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n == 0 or w.k % 16 != 0");
    if (!aligned(w_scratch_bf16, 4u)) return bad(fn, "w_scratch_bf16 must be 4-byte aligned");
    if (ldo == 0u) ldo = w.n;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    const uint64_t cap_rows = w_scratch_bytes / mg_nvfp4_gemm_prefill_scratch_bytes(1u, w.k);
    uint32_t       n_tile   = 0u;
    if (cap_rows >= w.n) n_tile = w.n;
    else n_tile = static_cast<uint32_t>(cap_rows / 16u) * 16u;
    if (n_tile == 0u || (n_tile < 16u && n_tile < w.n)) return bad(fn, "w_scratch_bytes holds < 16 weight rows");
    const auto     h  = static_cast<cublasLtHandle_t>(cublaslt_handle);
    const bool     f32 = out_dtype == DType::F32;
    const uint64_t es = f32 ? 4u : 2u;
    for (uint32_t n0 = 0; n0 < w.n; n0 += n_tile) {
        const uint32_t nt    = std::min(n_tile, w.n - n0);
        const uint64_t pairs = uint64_t(nt) * (w.k / 2u);
        const uint32_t grid  = static_cast<uint32_t>(std::min<uint64_t>((pairs + 255u) / 256u, 65535ull * 8ull));
        mg_nvfp4_dequant_bf16_kernel<<<grid, 256u, 0, stream>>>(w.w, w.s_block, w.k, n0, nt,
                                                               reinterpret_cast<uint32_t*>(w_scratch_bf16));
        if (Status st = launch_status(fn); !st.ok()) return st;
        void* c = static_cast<uint8_t*>(out) + uint64_t(n0) * es;
        if (Status st = lt_gemm_tile(fn, h, stream, w_scratch_bf16, x_bf16, c, f32, nt, t_rows, w.k, ldo,
                                     w.scalar_scale, lt_workspace, lt_workspace_bytes);
            !st.ok())
            return st;
    }
    return Status::Ok();
}

Status mg_nvfp4_w4a16_r16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                              DType out_dtype, uint32_t rows, uint32_t ldo, uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_w4a16_r16_mma";
    if (rows == 0u) return Status::Ok();
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (x_bf16 == nullptr || out == nullptr || w.w == nullptr || w.s_block == nullptr) return bad(fn, "null pointer");
    if (w.n == 0u || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n == 0 or w.k % 16 != 0");
    if (ldx == 0u) ldx = w.k;
    if (ldx < w.k) return bad(fn, "ldx < w.k");
    if (ldo == 0u) ldo = w.n;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    if (!mg_nvfp4_w4a16_r16_mma_eligible(x_bf16, w, ldx))
        return unsupported(fn, "needs w.k % 32 == 0, 16-byte aligned x / w.w, ldx % 8 == 0, 2-byte aligned s_block");
    const uint64_t es = out_dtype == DType::F32 ? 4u : 2u;
    if (!aligned(out, es)) return bad(fn, "out must be aligned to its element size");
    {
        const uintptr_t xo = reinterpret_cast<uintptr_t>(x_bf16), xe = xo + (uint64_t(rows - 1u) * ldx + w.k) * 2u;
        const uintptr_t oo = reinterpret_cast<uintptr_t>(out), oe = oo + (uint64_t(rows - 1u) * ldo + w.n) * es;
        if (oo < xe && xo < oe) return bad(fn, "out aliases x");
    }
    const int f32 = out_dtype == DType::F32 ? 1 : 0;
    // 64-row passes (33..64 rows: quad m16, 17..32: dual m16, <= 16: single m16); every pass computes its rows with
    // exactly the 1-row bits.
    for (uint32_t r0 = 0; r0 < rows; r0 += kW4Rows64) {
        const uint32_t R = std::min(kW4Rows64, rows - r0);
        w4_launch(stream, x_bf16 + uint64_t(r0) * ldx, ldx, w, static_cast<uint8_t*>(out) + uint64_t(r0) * ldo * es, f32,
                  R, ldo);
        if (Status st = launch_status(fn); !st.ok()) return st;
    }
    return Status::Ok();
}

Status mg_nvfp4_gemv_or_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                            DType out_dtype, uint32_t rows, bool use_mma, uint32_t ldo) {
    if (use_mma && mg_nvfp4_w4a16_r16_mma_eligible(x_bf16, w))
        return mg_nvfp4_w4a16_r16_mma(stream, x_bf16, w, out, out_dtype, rows, ldo);
    return mg_nvfp4_gemv_exact(stream, x_bf16, w, out, out_dtype, rows, ldo);
}

Status mg_prefill_swa_attn(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_chunk_bf16,
                           const uint16_t* v_chunk_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                           uint16_t* out_bf16, uint32_t t_rows, int32_t hist_len, uint32_t q_heads, uint32_t kv_heads,
                           uint32_t head_dim, uint32_t ring_cap, uint32_t window, float softmax_scale) {
    constexpr const char* fn = "mg_prefill_swa_attn";
    if (t_rows == 0u) return Status::Ok();
    if (Status st = check_prefill_common(fn, t_rows, q_heads, kv_heads, head_dim, q_bf16, out_bf16); !st.ok())
        return st;
    if (hist_len < 0) return bad(fn, "hist_len < 0");
    if (int64_t(hist_len) + t_rows > int64_t(INT32_MAX)) return bad(fn, "hist_len + t_rows overflows int32");
    if (ring_cap == 0u || ring_cap < window) return bad(fn, "ring_cap must be >= window and > 0");
    if (k_chunk_bf16 == nullptr || v_chunk_bf16 == nullptr || k_ring_bf16 == nullptr || v_ring_bf16 == nullptr)
        return bad(fn, "null K / V pointer");
    if (!aligned(k_chunk_bf16, 4u) || !aligned(v_chunk_bf16, 4u) || !aligned(k_ring_bf16, 4u) ||
        !aligned(v_ring_bf16, 4u))
        return bad(fn, "K / V pointers must be 4-byte aligned");
    PrefillArgs a{};
    a.q        = q_bf16;
    a.k_chunk  = k_chunk_bf16;
    a.v_chunk  = v_chunk_bf16;
    a.k_ring   = k_ring_bf16;
    a.v_ring   = v_ring_bf16;
    a.out      = out_bf16;
    a.T        = t_rows;
    a.base     = hist_len;
    a.q_heads  = q_heads;
    a.kv_heads = kv_heads;
    a.ring_cap = ring_cap;
    a.window   = window;
    a.scale    = softmax_scale;
    const dim3 grid((t_rows + kPQ - 1u) / kPQ, q_heads);
    mg_prefill_attn_kernel<false><<<grid, kPThreads, 0, stream>>>(a);
    return launch_status(fn);
}

Status mg_prefill_full_attn(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv, uint16_t* out_bf16,
                            uint32_t t_rows, int32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                            float softmax_scale) {
    constexpr const char* fn = "mg_prefill_full_attn";
    if (t_rows == 0u) return Status::Ok();
    if (Status st = check_prefill_common(fn, t_rows, q_heads, kv_heads, head_dim, q_bf16, out_bf16); !st.ok())
        return st;
    if (pos0 < 0) return bad(fn, "pos0 < 0");
    if (int64_t(pos0) + t_rows > int64_t(INT32_MAX)) return bad(fn, "pos0 + t_rows overflows int32");
    if (kv.kv_dtype == KVDtype::FP4_E2M1_G16) return unsupported(fn, "FP4_E2M1_G16 KV is a reserved hook");
    if (kv.kv_dtype != KVDtype::BF16) return unsupported(fn, "kv_dtype must be BF16");
    if (kv.k_scale != nullptr || kv.v_scale != nullptr) return bad(fn, "BF16 pool takes no k_scale / v_scale");
    if (kv.k_pool == nullptr || kv.v_pool == nullptr || kv.block_table == nullptr) return bad(fn, "null pool / table");
    if (kv.page_tokens == 0u || kv.num_pages == 0u || kv.max_blocks == 0u) return bad(fn, "empty pool geometry");
    if (!aligned(kv.k_pool, 4u) || !aligned(kv.v_pool, 4u)) return bad(fn, "K / V pools must be 4-byte aligned");
    PrefillArgs a{};
    a.q        = q_bf16;
    a.kv       = kv;
    a.out      = out_bf16;
    a.T        = t_rows;
    a.base     = pos0;
    a.q_heads  = q_heads;
    a.kv_heads = kv_heads;
    a.ring_cap = 1u;
    a.window   = 0u;
    a.scale    = softmax_scale;
    const dim3 grid((t_rows + kPQ - 1u) / kPQ, q_heads);
    mg_prefill_attn_kernel<true><<<grid, kPThreads, 0, stream>>>(a);
    return launch_status(fn);
}

} // namespace stator::muse_glimmer::kernels
