// src/models/qwen4/kernels/qw4_nvfp4_dense_mma.cu — Qwen4 v0.23.0 W4A4_DENSE: native SM121 (`sm_121a`) NVFP4_G16 x
// NVFP4 dense prefill GEMM (mma.sync mxf4nvf4 block_scale m16n8k64) + 1-pass T-term activation quantizer + the five
// fused qw4_fp8row_mma_fused_v22 epilogues. Contract / layout documentation: qw4_nvfp4_dense_dispatch.hpp.
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: --use_fast_math). Every multiply / add that defines a contract value
// uses non-ftz inline PTX (`mul.rn.f32`, `add.rn.f32`, `div.rn.f32`), so the compile flags cannot change the
// epilogue element sequences (the v22 FP8 epilogue sequences; v22's __fdiv_rn becomes non-ftz div.rn.f32 here, which
// differs from v22 only when a quotient is FP32-subnormal, see qw4nd_div_rn). The activation quantizer reuses the
// qw4_nvfp4_mxf4_quant_rows_v22 per-block sequence (cvt.rn.satfinite.e2m1x2.f32 + exact-FMA residual).
//
// Fragment / scale operand map of mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (identical to
// qw4_nvfp4_moe_mma_fp4_ring_bm64_v22; gid = lane / 4, tig = lane % 4):
//   a[0] = A[gid][k 8 tig .. +7], a[1] = A[gid + 8][same], a[2] = A[gid][32 + 8 tig ..], a[3] = A[gid + 8][32 + ..]
//   b[0] = B[col gid][k 8 tig .. +7], b[1] = B[col gid][32 + 8 tig ..]
//   scale-a = UE4M3 x4 word of row gid + 8 (tig & 1) (thread-id-a 0), scale-b = word of column gid (thread-id-b 0),
//   byte j of a word = scale of the 16-element block j of the 64-wide k-tile.
// One SMEM operand row = 32 B (one k-tile); its 16 B halves are XOR-swizzled by bit 2 of the row, so the 8 rows of
// every ldmatrix 8x16 B matrix and every warp's cp.async 16 B writes hit 32 distinct banks with zero padding. With that
// layout one ldmatrix.x4 yields a whole A fragment (matrices: rows +0 / +8 at half 0, rows +0 / +8 at half 1) or the B
// fragments of two n8 subtiles (subtile 2 pp half 0 / 1, subtile 2 pp + 1 half 0 / 1).

#include "qw4_nvfp4_dense_dispatch.hpp"

#include "../qwen4_weights.hpp"
#include "qw4_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

namespace stator::qwen4::nvfp4dense {

namespace v23_impl {

namespace q4 = ::stator::qwen4::detail;

constexpr uint32_t kModePlain     = static_cast<uint32_t>(HcMode::Plain);
constexpr uint32_t kModeHcKeepY   = static_cast<uint32_t>(HcMode::HcKeepY);
constexpr uint32_t kModeHcDropY   = static_cast<uint32_t>(HcMode::HcDropY);
constexpr uint32_t kModeMixNormed = static_cast<uint32_t>(HcMode::MixNormed);
constexpr uint32_t kModeMixFromRs = static_cast<uint32_t>(HcMode::MixFromRs);

constexpr uint32_t kBN     = 128u; // W rows per CTA tile (Mix: 4 streams x kMixBD d_model columns)
constexpr uint32_t kMixBD  = 32u;  // d_model columns per Mix CTA
constexpr uint32_t kGroupM = 8u;   // grouped CTA raster (consecutive CTAs share W / A tiles in L2)
constexpr uint32_t kCfg128 = 0u;   // BM 128: 2 (M) x 4 (N) warps of 64 x 32 (4 x m16, 64 FP32 acc), 256 thr, (256, 2)
constexpr uint32_t kCfg64  = 1u;   // BM  64: 2 (M) x 4 (N) warps of 32 x 32 (2 x m16, 32 FP32 acc), 256 thr, (256, 2)
constexpr uint32_t kCfg32  = 2u;   // BM  32: 1 (M) x 4 (N) warps of 32 x 32 (2 x m16, 32 FP32 acc), 128 thr, (128, 4)

static_assert(kMixBD * kV23HcCount == kBN, "Mix tile: 4 streams x kMixBD W rows == kBN");
static_assert(kV23RowAlign == 128u && kV23KAlign == 64u, "rows_padded multiple of the largest BM; one k-tile = 64");
static_assert(kV23NumTileCfgs == 3u, "three tile configs");

template <uint32_t kTileCfg>
struct Tile {
    static_assert(kTileCfg <= kCfg32, "tile config 0 (BM 128), 1 (BM 64) or 2 (BM 32)");
    static constexpr uint32_t kWM      = (kTileCfg == kCfg32) ? 1u : 2u;  // M warps
    static constexpr uint32_t kMT      = (kTileCfg == kCfg128) ? 4u : 2u; // m16 tiles per warp
    static constexpr uint32_t kThreads = 128u * kWM;
    static constexpr uint32_t kBM      = kWM * 16u * kMT;
    static constexpr uint32_t kMinCtas = (kTileCfg == kCfg32) ? 4u : 2u; // 512 threads / SM => <= 128 regs / thread
    static constexpr uint32_t kSAW     = kBM < 64u ? 64u : kBM;          // A-scale words staged per term (64-row blocks)
};
static_assert(Tile<kCfg128>::kBM == 128u && Tile<kCfg64>::kBM == 64u && Tile<kCfg32>::kBM == 32u, "BM 128 / 64 / 32");

// Ring depth: 4 stages only where the extra stage stays below the occupancy cliff (BM 128, T = 1: 36 KiB x 2 CTAs);
// otherwise 3 (BM 128 / T 2: 40.5 KiB x 2; BM 64: 20.3 / 27 KiB => smem allows 3-4 CTAs, registers decide).
template <uint32_t kTileCfg, uint32_t kTerms>
inline constexpr uint32_t kStagesOf = (kTileCfg == kCfg128 && kTerms == 1u) ? 4u : 3u;

// Per-stage SMEM: A E2M1 [T][BM][32 B] | B E2M1 [BN][32 B] | A scales [T][kSAW] words (64-row slot permutation, see
// nvfp4_dense_v23_scale_slot) | B scales [BN] words (lane-contiguous permutation).
template <uint32_t kTileCfg, uint32_t kTerms>
struct Smem {
    static constexpr uint32_t kBM     = Tile<kTileCfg>::kBM;
    static constexpr uint32_t kSAW    = Tile<kTileCfg>::kSAW;
    static constexpr uint32_t kBQOff  = kTerms * kBM * 32u;
    static constexpr uint32_t kASOff  = kBQOff + kBN * 32u;
    static constexpr uint32_t kBSOff  = kASOff + kTerms * kSAW * 4u;
    static constexpr uint32_t kStage  = kBSOff + kBN * 4u;
    static constexpr uint32_t kStages = kStagesOf<kTileCfg, kTerms>;
    static constexpr uint32_t kBytes  = kStages * kStage;
};

struct Qw4NdQuantParams {
    const uint16_t* x;
    uint8_t*        q;           // workspace E2M1 base: (row, kt, t) at row * q_row + (kt * T + t) * 32
    uint32_t*       s;           // workspace scale words base: (kt, t, row) at kt * s_kt + t * s_term + slot(row)
    float*          row_scale;   // workspace F32 [rows_padded]
    uint64_t        q_row;       // bytes (nvfp4_dense_v23_q_row_bytes)
    uint64_t        s_term;      // words (= rows_padded)
    uint64_t        s_kt;        // words (= T * rows_padded)
    uint32_t        x_stride;
    uint32_t        rows;
    uint32_t        rows_padded;
    uint32_t        k;
};

struct Qw4NdGemmParams {
    const uint8_t*  aq;          // workspace E2M1 base
    const uint8_t*  as;          // workspace scale words base (bytes)
    const float*    a_row;       // workspace s_row [rows_padded]
    const uint8_t*  w;           // [n, k / 2]
    const uint8_t*  sb;          // [n, k / 16]
    const float*    s_tensor;    // F32 [1] or null (=> tensor_scale)
    uint16_t*       y;
    uint16_t*       hc_x;
    const uint16_t* hc_inj;
    const uint16_t* mix_normed;
    const uint16_t* mix_x;
    const float*    mix_rs;
    const uint16_t* mix_wn;
    uint16_t*       mix_out;
    uint64_t        aq_row;      // E2M1 row stride, bytes (term-interleaved, skewed: nvfp4_dense_v23_q_row_bytes)
    uint64_t        as_term;     // bytes between activation terms of one k-tile (scales, = rows_padded * 4)
    uint64_t        as_kt;       // bytes between k-tiles of the scale words (= T * rows_padded * 4)
    float           tensor_scale;
    uint32_t        rows;
    uint32_t        n;           // W rows (Mix: 4 * d_model)
    uint32_t        k;
    uint32_t        y_stride;
    uint32_t        hc_row_stride;
    uint32_t        inj_stride;
    uint32_t        d_model;     // Mix only
    uint32_t        y_pair;      // 1 => y 4 B-aligned BF16-pair stores
    uint32_t        hc_pair;     // 1 => hc_x 4 B-aligned BF16-pair loads / stores
};

// ===============================================================================================================
// Device helpers (unique qw4nd_ prefix; external linkage so unused helpers never warn)
// ===============================================================================================================
__device__ __forceinline__ float qw4nd_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float qw4nd_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// == qw4f_hc_write_elem (qw4_fp8row_mma.cu): X <- f2bf(add.rn(X, rA(mul.rn(y, inj)))).
__device__ __forceinline__ uint16_t qw4nd_hc_write_elem(uint16_t x_bits, float y, float inj) {
    const float t = q4::qw4_rA(qw4nd_mul_rn(y, inj));
    return q4::qw4_f2bf(qw4nd_add_rn(q4::qw4_bf2f(x_bits), t));
}

// == qw4f_hc_normed_elem: f2bf(mul.rn(mul.rn(x, rs), add.rn(1, w))).
__device__ __forceinline__ uint16_t qw4nd_hc_normed_elem(float x, float rs, float w) {
    return q4::qw4_f2bf(qw4nd_mul_rn(qw4nd_mul_rn(x, rs), qw4nd_add_rn(1.0f, w)));
}

// Non-ftz IEEE RN division. __fdiv_rn inherits this TU's -ftz=true (--use_fast_math) and emits div.rn.ftz.f32, which
// flushes SUBNORMAL quotients to 0: sigmoid(u) for u in (-88.72, -87.34) (FP32 subnormal 2.9e-39 .. 1.2e-38) and
// acc / 4 below 2^-126. When all 4 streams of an hc_mix element sit there, the ftz result is 0 instead of ~1e-38
// (up to ~180 BF16 ULP in the subnormal / min-normal range). Explicit div.rn.f32 keeps the IEEE contract result.
__device__ __forceinline__ float qw4nd_div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// qw4f_sigmoid_rn with the division made ftz-immune (bitwise identical whenever the quotient is a normal float).
// expf (-> ex2.approx under --use_fast_math) can only flush exp(-u) for u > 87.3, where 1 / (1 + 0) == 1 exactly.
__device__ __forceinline__ float qw4nd_sigmoid_rn(float x) {
    return qw4nd_div_rn(1.0f, qw4nd_add_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float qw4nd_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float qw4nd_hi(uint32_t w) {
    return __uint_as_float(w & 0xFFFF0000u);
}

// Two adjacent BF16 (low = element c, high = c + 1): one 32-bit access when 4 B-aligned, else two 16-bit accesses.
__device__ __forceinline__ uint32_t qw4nd_ld2(const uint16_t* p, uint32_t pair) {
    if (pair != 0u) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    return uint32_t(p[0]) | (uint32_t(p[1]) << 16);
}

__device__ __forceinline__ void qw4nd_st2(uint16_t* p, uint32_t v, uint32_t pair) {
    if (pair != 0u) {
        *reinterpret_cast<uint32_t*>(p) = v;
    } else {
        p[0] = static_cast<uint16_t>(v & 0xFFFFu);
        p[1] = static_cast<uint16_t>(v >> 16);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// D += A (16 x 64 E2M1, row) * B (64 x 8 E2M1, col) with UE4M3 block-16 scales, FP32 accumulate.
__device__ __forceinline__ void qw4nd_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa,
                                          uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// Lanes 8 i .. 8 i + 7 supply the 8 16-byte row addresses of matrix i; lane l receives bytes [4 (l % 4), +3] of row
// l / 4 of matrix i in r[i].
__device__ __forceinline__ void qw4nd_ldsm4(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}

__device__ __forceinline__ uint32_t qw4nd_lds32(uint32_t saddr) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(saddr));
    return v;
}

__device__ __forceinline__ uint2 qw4nd_lds64(uint32_t saddr) {
    uint2 v;
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(saddr));
    return v;
}

__device__ __forceinline__ uint4 qw4nd_lds128(uint32_t saddr) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(saddr));
    return v;
}

// 16 B cp.async (L2 only) with zero fill: src_bytes = 0 reads nothing and writes 16 zero bytes.
__device__ __forceinline__ void qw4nd_cp16(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}

// 4 B cp.async (.ca: L1-cached, the other 7 words of the 32 B scale sector are re-read by the next 7 k-tiles).
__device__ __forceinline__ void qw4nd_cp4(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void qw4nd_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void qw4nd_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Magnitude merge that preserves non-finite inputs (+Inf or NaN -> +Inf), since fmaxf drops NaNs.
__device__ __forceinline__ float qw4nd_abs_merge(float acc, float v) {
    return (!isfinite(v)) ? __uint_as_float(0x7F800000u) : fmaxf(acc, fabsf(v));
}

// == qw4nm_pow2_ceil_div1024: smallest power of 2 >= amax / 1024 (qNaN for non-finite amax, 0 for amax == 0).
__device__ __forceinline__ float qw4nd_pow2_ceil_div1024(float amax) {
    if (!isfinite(amax)) {
        return __uint_as_float(0x7FC00000u);
    }
    if (!(amax > 0.0f)) {
        return 0.0f;
    }
    const bool     tiny = (amax < 3.01e-35f);
    const float    v    = tiny ? (amax * 16384.0f) : (amax * 0.0009765625f);
    const uint32_t u    = (__float_as_uint(v) + 0x007FFFFFu) & 0x7F800000u;
    const float    p    = __uint_as_float(u);
    return tiny ? (p * 5.960464477539063e-8f) : p;
}

// == qw4nm_ue4m3_ceil: smallest normal UE4M3 code in [8, 126] (0 iff v <= 0) whose value >= v.
__device__ __forceinline__ uint32_t qw4nd_ue4m3_ceil(float v) {
    if (!(v > 0.0f)) {
        return 0u;
    }
    const float    vc = fminf(fmaxf(v, 0.015625f), 448.0f);
    const uint32_t u  = __float_as_uint(vc);
    const uint32_t c  = ((u + 0x000FFFFFu) >> 20) - 960u;
    return (c > 126u) ? 126u : c;
}

__device__ __forceinline__ float qw4nd_ue4m3_to_f32(uint32_t c) {
    return (c == 0u) ? 0.0f : __uint_as_float((c + 960u) << 20);
}

// == qw4nm_quant8_e2m1: 8 floats r[0..7] * inv_sb -> 8 packed E2M1 nibbles (low nibble = even element); with
// compute_res, r[j] -= q[j] * s_blk (exact FMA on the hardware-decoded E2M1 value).
__device__ __forceinline__ uint32_t qw4nd_quant8_e2m1(float* r, float inv_sb, float s_blk, bool compute_res) {
    uint32_t packed;
    if (compute_res) {
        uint32_t h0, h1, h2, h3;
        asm("{\n"
            "  .reg .b8 q0, q1, q2, q3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q0, %6, %5;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q1, %8, %7;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q2, %10, %9;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q3, %12, %11;\n"
            "  mov.b32 %0, {q0, q1, q2, q3};\n"
            "  cvt.rn.f16x2.e2m1x2 %1, q0;\n"
            "  cvt.rn.f16x2.e2m1x2 %2, q1;\n"
            "  cvt.rn.f16x2.e2m1x2 %3, q2;\n"
            "  cvt.rn.f16x2.e2m1x2 %4, q3;\n"
            "}\n"
            : "=r"(packed), "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
            : "f"(r[0] * inv_sb), "f"(r[1] * inv_sb), "f"(r[2] * inv_sb), "f"(r[3] * inv_sb), "f"(r[4] * inv_sb),
              "f"(r[5] * inv_sb), "f"(r[6] * inv_sb), "f"(r[7] * inv_sb));
        const uint32_t hs[4] = {h0, h1, h2, h3};
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float2 qf = __half22float2(__halves2half2(__ushort_as_half(static_cast<unsigned short>(hs[p] & 0xFFFFu)),
                                                            __ushort_as_half(static_cast<unsigned short>(hs[p] >> 16))));
            r[p * 2u]      = fmaf(-qf.x, s_blk, r[p * 2u]);
            r[p * 2u + 1u] = fmaf(-qf.y, s_blk, r[p * 2u + 1u]);
        }
    } else {
        asm("{\n"
            "  .reg .b8 q0, q1, q2, q3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;\n"
            "  mov.b32 %0, {q0, q1, q2, q3};\n"
            "}\n"
            : "=r"(packed)
            : "f"(r[0] * inv_sb), "f"(r[1] * inv_sb), "f"(r[2] * inv_sb), "f"(r[3] * inv_sb), "f"(r[4] * inv_sb),
              "f"(r[5] * inv_sb), "f"(r[6] * inv_sb), "f"(r[7] * inv_sb));
    }
    return packed;
}

// == qw4nm_v22_quant_block: T residual E2M1 terms of one 16-element block xs[0..15] (finite, already divided by s_row;
// consumed): q[t][0 | 1] = elements 0..7 | 8..15, sc[t] = UE4M3 code (0 for an all-zero residual).
template <uint32_t kTerms>
__device__ __forceinline__ void qw4nd_quant_block(float (&xs)[16], uint32_t (&q)[kTerms][2], uint32_t (&sc)[kTerms]) {
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        float am = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            am = fmaxf(am, fabsf(xs[j]));
        }
        const uint32_t c      = qw4nd_ue4m3_ceil(am * (1.0f / 6.0f));
        const float    s_blk  = qw4nd_ue4m3_to_f32(c);
        const float    inv_sb = (s_blk > 0.0f) ? __frcp_rn(s_blk) : 0.0f;
        const bool     do_res = (t + 1u < kTerms);
        q[t][0]               = qw4nd_quant8_e2m1(&xs[0], inv_sb, s_blk, do_res);
        q[t][1]               = qw4nd_quant8_e2m1(&xs[8], inv_sb, s_blk, do_res);
        sc[t]                 = c;
    }
}
#endif

// ===============================================================================================================
// (A) qw4_nvfp4_dense_quant_v23<kTerms, kThreads, kBPT>: one CTA per padded row. Thread t owns the 16-element blocks
// b = t + i * kThreads (i < kBPT): their BF16 bits stay in registers between the row-max pass and the quantization
// pass (ONE DRAM read of x). Lanes 4 j .. 4 j + 3 own the 4 blocks of one k-tile, so the k-tile's 4 UE4M3 codes are
// OR-merged by two xor shuffles into one coalesced 32-bit word store.
// ===============================================================================================================
template <uint32_t kTerms, uint32_t kThreads, uint32_t kBPT>
__launch_bounds__(kThreads, 512u / kThreads)
__global__ void qw4_nvfp4_dense_quant_v23(Qw4NdQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kThreads % 32u == 0u && kThreads >= 64u && kThreads <= 512u, "whole warps");
    static_assert(kBPT >= 1u && kBPT <= 4u, "<= 4 register-resident blocks per thread");
    __shared__ float red[kThreads / 32u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t row  = blockIdx.x;
    const uint32_t nblk = p.k >> 4; // multiple of 4
    const uint32_t nkt  = p.k >> 6;
    const uint32_t slot = nvfp4_dense_v23_scale_slot(row);
    uint8_t* const qrow = p.q + uint64_t(row) * p.q_row;
    // Block b (k-tile b / 4, quarter b % 4) of term t: term-interleaved k-tiles, (kt * T + t) * 32 + (b % 4) * 8. A warp's
    // 32 consecutive blocks therefore cover 8 k-tiles x T x 32 B = one contiguous 256 / 512 B span of the row.
    auto q_at = [qrow](uint32_t b, uint32_t t) -> uint2* {
        return reinterpret_cast<uint2*>(qrow + (uint64_t(b >> 2) * kTerms + t) * 32u + (b & 3u) * 8u);
    };

    if (row >= p.rows) {
        // Padded row (block-uniform branch, no barrier below): exact zeros (q = 0, scale code 0 = 0.0, s_row = 0).
        for (uint32_t b = tid; b < nblk; b += kThreads) {
#pragma unroll
            for (uint32_t t = 0u; t < kTerms; ++t) {
                *q_at(b, t) = make_uint2(0u, 0u);
            }
        }
        for (uint32_t j = tid; j < nkt; j += kThreads) {
#pragma unroll
            for (uint32_t t = 0u; t < kTerms; ++t) {
                p.s[uint64_t(j) * p.s_kt + t * p.s_term + slot] = 0u;
            }
        }
        if (tid == 0u) {
            p.row_scale[row] = 0.0f;
        }
        return;
    }

    // Pass 1 (the only DRAM read): load the owned blocks, row max (non-finite -> +Inf).
    const uint16_t* const xrow = p.x + uint64_t(row) * p.x_stride;
    uint4                 xr[kBPT][2];
    float                 am = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            xr[i][0] = __ldcs(reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u));
            xr[i][1] = __ldcs(reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u + 8u));
        } else {
            xr[i][0] = make_uint4(0u, 0u, 0u, 0u);
            xr[i][1] = make_uint4(0u, 0u, 0u, 0u);
        }
        float f[16];
        q4::qw4_unpack8(xr[i][0], &f[0]);
        q4::qw4_unpack8(xr[i][1], &f[8]);
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            am = qw4nd_abs_merge(am, f[j]);
        }
    }
    am = q4::qw4_warp_max(am);
    if (lane == 0u) {
        red[warp] = am;
    }
    __syncthreads();
    float rmax = red[0];
#pragma unroll
    for (uint32_t w = 1u; w < kThreads / 32u; ++w) {
        rmax = fmaxf(rmax, red[w]);
    }
    const float s_row   = qw4nd_pow2_ceil_div1024(rmax);
    const float inv_row = (isfinite(s_row) && s_row > 0.0f) ? __frcp_rn(s_row) : 0.0f; // exact (power of 2)

    // Pass 2 (registers only). Every lane runs every iteration (the shuffles need the full warp).
    const uint32_t sub = lane & 3u; // == b & 3 (kThreads % 4 == 0)
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b   = tid + i * kThreads;
        const bool     act = (b < nblk); // 4-aligned groups of lanes are all active or all inactive (nblk % 4 == 0)
        float          xs[16];
        q4::qw4_unpack8(xr[i][0], &xs[0]);
        q4::qw4_unpack8(xr[i][1], &xs[8]);
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            xs[j] = (inv_row > 0.0f) ? qw4nd_mul_rn(xs[j], inv_row) : 0.0f; // non-finite row: all-zero codes
        }
        uint32_t q[kTerms][2];
        uint32_t sc[kTerms];
        qw4nd_quant_block<kTerms>(xs, q, sc);
        const uint32_t kt = b >> 2;
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) {
            uint32_t w = (sc[t] & 0xFFu) << (8u * sub);
            w |= __shfl_xor_sync(0xffffffffu, w, 1);
            w |= __shfl_xor_sync(0xffffffffu, w, 2);
            if (act) {
                *q_at(b, t) = make_uint2(q[t][0], q[t][1]);
                if (sub == 0u) {
                    p.s[uint64_t(kt) * p.s_kt + t * p.s_term + slot] = w;
                }
            }
        }
    }
    if (tid == 0u) {
        p.row_scale[row] = s_row;
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on nvfp4_dense_v23_device_ok() (sm_120+)
#endif
#endif
}

// ===============================================================================================================
// (B) qw4_nvfp4_dense_mma_v23<kMode, kTileCfg, kTerms>: kWM (M) x 4 (N) warps, warp tile (16 kMT) rows x 32 cols
// (kMT x m16, 4 x n8) = 16 kMT FP32 accumulators / thread (BM 128: 64). kStages-deep cp.async ring, one commit group
// per k-tile slot (empty groups keep the count uniform), ONE barrier per k-tile: iteration kt waits for group kt, the
// barrier publishes stage kt % kStages and retires every warp's reads of stage (kt - 1) % kStages, which is then
// refilled with k-tile kt + kStages - 1. Per k-tile and warp: 2 ldmatrix.x4 (B, 4 subtiles) + 1 ld.shared.v4 (B
// scales) once, then per term 1 ld.shared.v4 / .v2 (the A scales of ALL kMT m16 tiles: 64-row slot permutation) and
// per (m16, term) 1 ldmatrix.x4 (A) + 4 MMAs into the SAME accumulators (both terms and all m16 tiles share the B
// registers). BM 128: 16 (T 1) / 32 (T 2) MMAs per barrier per warp, B fragments reused 4x, half the B L2 traffic.
// ===============================================================================================================
template <uint32_t kMode, uint32_t kTileCfg, uint32_t kTerms>
__launch_bounds__(Tile<kTileCfg>::kThreads, Tile<kTileCfg>::kMinCtas)
__global__ void qw4_nvfp4_dense_mma_v23(Qw4NdGemmParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using TC = Tile<kTileCfg>;
    using SM = Smem<kTileCfg, kTerms>;
    constexpr bool                  kMix     = kMode == kModeMixNormed || kMode == kModeMixFromRs;
    [[maybe_unused]] constexpr bool kFromRs  = kMode == kModeMixFromRs;
    [[maybe_unused]] constexpr bool kHc      = kMode == kModeHcKeepY || kMode == kModeHcDropY;
    [[maybe_unused]] constexpr bool kWriteY  = kMode == kModePlain || kMode == kModeHcKeepY;
    constexpr uint32_t              kThreads = TC::kThreads;
    constexpr uint32_t              kBM      = TC::kBM;
    constexpr uint32_t              kMT      = TC::kMT;
    constexpr uint32_t              kSAW     = TC::kSAW;
    constexpr uint32_t              kStages  = SM::kStages;
    constexpr uint32_t              kAQc     = kTerms * kBM * 2u;                // 16 B A E2M1 chunks / stage
    constexpr uint32_t              kAQi     = (kAQc + kThreads - 1u) / kThreads;
    constexpr uint32_t              kASc     = kTerms * kSAW / 4u;               // 16 B A scale chunks / stage
    constexpr uint32_t              kBQi     = (kBN * 2u) / kThreads;            // 16 B B E2M1 chunks / thread
    static_assert(kMode < kV23NumModes, "five epilogue modes");
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kMT == 2u || kMT == 4u, "2 or 4 m16 tiles per warp");
    static_assert(kASc <= kThreads && kBN <= kThreads && (kBN * 2u) % kThreads == 0u, "loader coverage");
    static_assert(SM::kStage % 128u == 0u, "stages stay 128 B aligned");
    static_assert(kStages >= 2u && SM::kBytes <= 48u * 1024u, "static SMEM <= 48 KiB (no opt-in)");
    static_assert(TC::kMinCtas * (SM::kBytes + 1024u) <= 100u * 1024u,
                  "minBlocksPerMultiprocessor CTAs (+ 1 KiB reserved each) fit 100 KiB SMEM / SM (sm_12x)");
    __shared__ __align__(128) uint8_t smem[SM::kBytes];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wn   = warp & 3u;
    const uint32_t wm   = warp >> 2;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    // Grouped CTA raster: kGroupM consecutive M-tiles sweep the N-tiles together (bijective over the grid).
    const uint32_t num_n     = gridDim.x;
    const uint32_t num_m     = gridDim.y;
    const uint32_t pid       = blockIdx.y * num_n + blockIdx.x;
    const uint32_t per_group = kGroupM * num_n;
    const uint32_t group_id  = pid / per_group;
    const uint32_t first_m   = group_id * kGroupM;
    const uint32_t group_m   = q4::qw4_minu(num_m - first_m, kGroupM);
    const uint32_t in_group  = pid - group_id * per_group;
    const uint32_t m0        = (first_m + in_group % group_m) * kBM;          // m0 < rows, m0 + kBM <= rows_padded
    const uint32_t c0        = (in_group / group_m) * (kMix ? kMixBD : kBN);  // W row / d_model column base

    const uint32_t nk = p.k >> 6;
    const uint64_t kh = p.k >> 1;  // weight E2M1 bytes per row (activations use the skewed p.aq_row)
    const uint64_t kb = p.k >> 4;  // block-scale bytes per weight row

    // ---- cp.async producers. A rows m0 .. m0 + kBM - 1 < rows_padded always exist (zero-padded by the quantizer).
    // A E2M1 is term-interleaved per k-tile in global memory (row, kt, t at row * aq_row + (kt * T + t) * 32: both terms
    // of a row's k-tile share one 64 B span of one 128 B line). The thread mapping stays term-outer (chunk idx -> term
    // idx / 2 BM, row, half) so every 8-thread cp.async phase writes 128 distinct-bank SMEM bytes (row-outer would put
    // term 0 / term 1 of a row, kBM * 32 B apart, into the same banks); both terms' requests leave in the same issue().
    const uint8_t* aq_src[kAQi];
    uint32_t       aq_dst[kAQi];
    bool           aq_on[kAQi];
#pragma unroll
    for (uint32_t i = 0u; i < kAQi; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        aq_on[i]            = idx < kAQc;
        const uint32_t ii   = aq_on[i] ? idx : 0u;
        const uint32_t t    = ii / (kBM * 2u);
        const uint32_t rem  = ii % (kBM * 2u);
        const uint32_t row  = rem >> 1;
        const uint32_t half = rem & 1u;
        aq_src[i]           = p.aq + uint64_t(m0 + row) * p.aq_row + t * 32u + half * 16u;
        aq_dst[i]           = t * (kBM * 32u) + row * 32u + ((half ^ ((row >> 2) & 1u)) << 4);
    }
    // A scales: the kSAW (>= 64) slot-permuted words of the 64-row block(s) starting at m0 & ~63 (BM 32 stages its whole
    // 64-row block; rows_padded % 128 == 0 so it always exists), copied verbatim in 16 B chunks.
    const uint32_t       ma     = m0 & ~63u;
    const bool           as_on  = tid < kASc;
    const uint32_t       as_t   = as_on ? tid / (kSAW / 4u) : 0u;
    const uint32_t       as_j   = as_on ? tid % (kSAW / 4u) : 0u;
    const uint8_t* const as_src = p.as + as_t * p.as_term + uint64_t(ma + 4u * as_j) * 4u;
    const uint32_t       as_dst = SM::kASOff + as_t * (kSAW * 4u) + as_j * 16u;
    const uint64_t       as_kt  = p.as_kt;

    // B (raw weight rows). Plain / Hc: SMEM row br <- W row c0 + br. Mix: br <- W row (br / 32) * D + c0 + br % 32.
    const uint8_t* bq_src[kBQi];
    uint32_t       bq_dst[kBQi];
    uint32_t       bq_bytes[kBQi];
#pragma unroll
    for (uint32_t i = 0u; i < kBQi; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        const uint32_t br   = idx >> 1;
        const uint32_t half = idx & 1u;
        uint32_t       grow;
        bool           ok;
        if constexpr (kMix) {
            const uint32_t col = c0 + (br % kMixBD);
            ok                 = col < p.d_model;
            grow               = (br / kMixBD) * p.d_model + col;
        } else {
            grow = c0 + br;
            ok   = grow < p.n;
        }
        bq_src[i]   = p.w + (ok ? uint64_t(grow) * kh : 0u) + half * 16u;
        bq_dst[i]   = SM::kBQOff + br * 32u + ((half ^ ((br >> 2) & 1u)) << 4);
        bq_bytes[i] = ok ? 16u : 0u;
    }
    // B block scales: thread tid < kBN copies the 4-byte word of SMEM row br = tid into a permuted slot so that every
    // lane later reads its 4 subtile words with ONE ld.shared.v4: slot = (br % 8) * 16 + (subtile index of br) * 4 +
    // (warp-column index of br), i.e. lane gid of warp column wn reads slots gid * 16 + wn * 4 + nt, nt = 0..3.
    const bool     bs_on = tid < kBN;
    const uint32_t bs_br = tid & (kBN - 1u);
    uint32_t       bs_grow;
    bool           bs_ok;
    uint32_t       bs_slot;
    if constexpr (kMix) {
        const uint32_t col = c0 + (bs_br % kMixBD);
        bs_ok              = col < p.d_model;
        bs_grow            = (bs_br / kMixBD) * p.d_model + col;
        bs_slot            = (bs_br & 7u) * 16u + ((bs_br >> 3) & 3u) * 4u + (bs_br >> 5); // nt = br / 32, wn = (br/8)%4
    } else {
        bs_grow = c0 + bs_br;
        bs_ok   = bs_grow < p.n;
        bs_slot = (bs_br & 7u) * 16u + ((bs_br >> 3) & 3u) + (bs_br >> 5) * 4u;          // wn = br / 32, nt = (br/8)%4
    }
    const uint8_t* const bs_src   = p.sb + (bs_ok ? uint64_t(bs_grow) * kb : 0u);
    const uint32_t       bs_dst   = SM::kBSOff + bs_slot * 4u;
    const uint32_t       bs_bytes = bs_ok ? 4u : 0u;

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    // By-value captures only (no address of the kernel parameter / register arrays escapes => LOCAL 0).
    auto issue = [=](uint32_t kt, uint32_t stage) {
        const uint32_t sb = s_base + stage * SM::kStage;
        const uint64_t ko = uint64_t(kt) * 32u;           // B: 32 B per row and k-tile
        const uint64_t ka = uint64_t(kt) * (kTerms * 32u); // A: T x 32 B per row and k-tile (term-interleaved)
#pragma unroll
        for (uint32_t i = 0u; i < kAQi; ++i) {
            if (aq_on[i]) {
                qw4nd_cp16(sb + aq_dst[i], aq_src[i] + ka, 16u);
            }
        }
        if (as_on) {
            qw4nd_cp16(sb + as_dst, as_src + uint64_t(kt) * as_kt, 16u);
        }
#pragma unroll
        for (uint32_t i = 0u; i < kBQi; ++i) {
            qw4nd_cp16(sb + bq_dst[i], bq_src[i] + ko, bq_bytes[i]);
        }
        if (bs_on) {
            qw4nd_cp4(sb + bs_dst, bs_src + uint64_t(kt) * 4u, bs_bytes);
        }
    };

    // ---- ldmatrix / ld.shared consumer addressing. Every 8-row group starts at a multiple of 8, so the swizzle bit
    // of row base + r8 is (r8 >> 2) & 1 for all of them.
    const uint32_t q8  = lane >> 3;
    const uint32_t r8  = lane & 7u;
    const uint32_t swz = (r8 >> 2) & 1u;
    // A fragment of m16 tile mt: matrices 0 / 1 = rows +0..7 / +8..15 at half 0, matrices 2 / 3 = the same rows at half
    // 1 (== a[0..3]); tile mt sits at + mt * 16 rows * 32 B (row + 16 keeps the swizzle bit).
    const uint32_t a_ld = (wm * (16u * kMT) + ((q8 & 1u) << 3) + r8) * 32u + (((q8 >> 1) ^ swz) << 4);
    // A scales: this lane's rows are rb + gid + 8 (tig & 1) + 16 mt, rb = the warp's first row relative to m0 & ~63.
    // Slot permutation (nvfp4_dense_v23_scale_slot) => the kMT words are contiguous at slot (2 gid + (tig & 1)) * 4 +
    // mt: one conflict-free ld.shared.v4 (kMT 4) / .v2 (kMT 2) per term.
    const uint32_t a_rb = (m0 & 63u) + wm * (16u * kMT);
    const uint32_t a_sc =
        SM::kASOff + ((a_rb >> 6) * 64u + ((gid << 1) | (tig & 1u)) * 4u + ((a_rb & 63u) >> 4)) * 4u;
    uint32_t b_ld[2];
#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
        // matrices 0 / 1: subtile 2 pp at half 0 / 1; matrices 2 / 3: subtile 2 pp + 1 at half 0 / 1.
        // Plain: subtile j = SMEM rows wn * 32 + 8 j. Mix: subtile j = stream j = SMEM rows 32 j + wn * 8.
        const uint32_t j    = 2u * pp + (q8 >> 1);
        const uint32_t base = kMix ? (j * 32u + wn * 8u) : (wn * 32u + j * 8u);
        b_ld[pp]            = SM::kBQOff + (base + r8) * 32u + (((q8 & 1u) ^ swz) << 4);
    }
    const uint32_t b_sc = SM::kBSOff + (gid * 16u + wn * 4u) * 4u;

    float acc[kMT][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                acc[mt][j][e] = 0.0f;
            }
        }
    }

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nk) {
            issue(s, s);
        }
        qw4nd_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        qw4nd_wait<int(kStages) - 2>(); // k-tile kt landed (this thread's copies)
        __syncthreads();                // ... and every thread's; stage wr (k-tile kt - 1) fully consumed
        const uint32_t sb = s_base + rd * SM::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;

        // Stage rd is ready: put its B fragments, B scales and term-0 A scales in flight FIRST, so their shared-memory
        // latency hides behind the cp.async address math / issue of k-tile kt + kStages - 1 below (these registers are
        // live during the MMAs anyway, so peak register pressure is unchanged). The A fragments stay just-in-time.
        uint32_t bf[2][4];
        qw4nd_ldsm4(sb + b_ld[0], bf[0]);
        qw4nd_ldsm4(sb + b_ld[1], bf[1]);
        const uint4 sbv = qw4nd_lds128(sb + b_sc);
        uint32_t    saw0[kMT];
        if constexpr (kMT == 4u) {
            const uint4 v = qw4nd_lds128(sb + a_sc);
            saw0[0]       = v.x;
            saw0[1]       = v.y;
            saw0[2]       = v.z;
            saw0[3]       = v.w;
        } else {
            const uint2 v = qw4nd_lds64(sb + a_sc);
            saw0[0]       = v.x;
            saw0[1]       = v.y;
        }

        if (kt + kStages - 1u < nk) {
            issue(kt + kStages - 1u, wr);
        }
        qw4nd_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;

        const uint32_t sbw[4] = {sbv.x, sbv.y, sbv.z, sbv.w};
        // Per element the accumulation order is unchanged: k-tile ascending, term 0 then term 1.
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) {
            uint32_t saw[kMT];
            if (t == 0u) {
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    saw[mt] = saw0[mt];
                }
            } else if constexpr (kMT == 4u) {
                const uint4 v = qw4nd_lds128(sb + a_sc + t * (kSAW * 4u));
                saw[0]        = v.x;
                saw[1]        = v.y;
                saw[2]        = v.z;
                saw[3]        = v.w;
            } else {
                const uint2 v = qw4nd_lds64(sb + a_sc + t * (kSAW * 4u));
                saw[0]        = v.x;
                saw[1]        = v.y;
            }
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                uint32_t af[4];
                qw4nd_ldsm4(sb + t * (kBM * 32u) + a_ld + mt * 512u, af);
#pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    qw4nd_mma(acc[mt][nt], af, bf[nt >> 1][(nt & 1u) * 2u], bf[nt >> 1][(nt & 1u) * 2u + 1u],
                              saw[mt], sbw[nt]);
                }
            }
        }
    }
    qw4nd_wait<0>(); // drain the trailing (empty) groups: nothing may be in flight at exit

    // ---- Epilogue: acc[mt][j][2 h + e] = D[row m0 + wm * 16 kMT + mt * 16 + 8 h + gid][subtile j, col 2 tig + e].
    const float ts = (p.s_tensor != nullptr) ? __ldg(p.s_tensor) : p.tensor_scale;
    if constexpr (!kMix) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t r = m0 + wm * (16u * kMT) + mt * 16u + h * 8u + gid;
                if (r >= p.rows) {
                    continue;
                }
                const float            sc     = qw4nd_mul_rn(__ldg(&p.a_row[r]), ts);
                [[maybe_unused]] float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (kHc) {
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        inj[s] = q4::qw4_bf2f(__ldg(&p.hc_inj[uint64_t(r) * p.inj_stride + s]));
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t c = c0 + wn * 32u + j * 8u + 2u * tig; // n % 8 == 0 => c + 1 < n too
                    if (c >= p.n) {
                        continue;
                    }
                    const uint32_t y0 = q4::qw4_f2bf(qw4nd_mul_rn(acc[mt][j][2u * h], sc));
                    const uint32_t y1 = q4::qw4_f2bf(qw4nd_mul_rn(acc[mt][j][2u * h + 1u], sc));
                    if constexpr (kWriteY) {
                        qw4nd_st2(p.y + uint64_t(r) * p.y_stride + c, y0 | (y1 << 16), p.y_pair);
                    }
                    if constexpr (kHc) {
                        uint16_t* hp = p.hc_x + uint64_t(r) * p.hc_row_stride + c;
                        uint32_t  hv[4];
#pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            hv[s] = qw4nd_ld2(hp + uint64_t(s) * p.n, p.hc_pair);
                        }
                        const float yv0 = q4::qw4_bf2f(static_cast<uint16_t>(y0));
                        const float yv1 = q4::qw4_bf2f(static_cast<uint16_t>(y1));
#pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            const uint32_t lo = qw4nd_hc_write_elem(static_cast<uint16_t>(hv[s] & 0xFFFFu), yv0, inj[s]);
                            const uint32_t hi = qw4nd_hc_write_elem(static_cast<uint16_t>(hv[s] >> 16), yv1, inj[s]);
                            qw4nd_st2(hp + uint64_t(s) * p.n, lo | (hi << 16), p.hc_pair);
                        }
                    }
                }
            }
        }
    } else {
        const uint32_t D     = p.d_model;
        const uint64_t n_tot = 4ull * D;
        const uint32_t c     = c0 + wn * 8u + 2u * tig; // D % 8 == 0 => the warp's 8 columns are all in or all out
        if (c < D) {
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t r = m0 + wm * (16u * kMT) + mt * 16u + h * 8u + gid;
                    if (r >= p.rows) {
                        continue;
                    }
                    // DRAM streams of all 4 HC streams in flight before any math.
                    uint32_t               q[4];
                    [[maybe_unused]] float rsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint64_t off = uint64_t(r) * n_tot + uint64_t(s) * D + c;
                        if constexpr (kFromRs) {
                            q[s]   = __ldg(reinterpret_cast<const unsigned int*>(p.mix_x + off));
                            rsv[s] = __ldg(&p.mix_rs[uint64_t(r) * 4u + s]);
                        } else {
                            q[s] = __ldg(reinterpret_cast<const unsigned int*>(p.mix_normed + off));
                        }
                    }
                    const float sc = qw4nd_mul_rn(__ldg(&p.a_row[r]), ts);
                    float       a0 = 0.0f;
                    float       a1 = 0.0f;
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        float nf0;
                        float nf1;
                        if constexpr (kFromRs) {
                            const uint32_t wnv = __ldg(reinterpret_cast<const unsigned int*>(p.mix_wn + s * D + c));
                            nf0 = q4::qw4_bf2f(qw4nd_hc_normed_elem(qw4nd_lo(q[s]), rsv[s], qw4nd_lo(wnv)));
                            nf1 = q4::qw4_bf2f(qw4nd_hc_normed_elem(qw4nd_hi(q[s]), rsv[s], qw4nd_hi(wnv)));
                        } else {
                            nf0 = qw4nd_lo(q[s]);
                            nf1 = qw4nd_hi(q[s]);
                        }
                        const float u0  = q4::qw4_rA(qw4nd_mul_rn(acc[mt][s][2u * h], sc));
                        const float u1  = q4::qw4_rA(qw4nd_mul_rn(acc[mt][s][2u * h + 1u], sc));
                        const float m0f = q4::qw4_rA(qw4nd_sigmoid_rn(u0));
                        const float m1f = q4::qw4_rA(qw4nd_sigmoid_rn(u1));
                        a0              = qw4nd_add_rn(a0, q4::qw4_rA(qw4nd_mul_rn(m0f, nf0)));
                        a1              = qw4nd_add_rn(a1, q4::qw4_rA(qw4nd_mul_rn(m1f, nf1)));
                    }
                    const uint32_t o = uint32_t(q4::qw4_f2bf(qw4nd_div_rn(a0, 4.0f))) |
                                       (uint32_t(q4::qw4_f2bf(qw4nd_div_rn(a1, 4.0f))) << 16);
                    *reinterpret_cast<uint32_t*>(p.mix_out + uint64_t(r) * D + c) = o;
                }
            }
        }
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on nvfp4_dense_v23_device_ok() (sm_120+)
#endif
#endif
}

// ===============================================================================================================
// Host side
// ===============================================================================================================
std::atomic<uint64_t> g_quant_launches{0u};
std::atomic<uint64_t> g_gemm_launches[kV23NumModes]{};
std::atomic<uint32_t> g_last_cfg{0u};
std::atomic<uint32_t> g_last_terms{0u};

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

inline bool fail(Status* err, Status st) {
    if (err != nullptr) {
        *err = std::move(st);
    }
    return false;
}

inline void reset(Status* err) {
    if (err != nullptr) {
        *err = Status::Ok();
    }
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

inline uint64_t span(uint32_t rows, uint32_t stride, uint64_t width, uint32_t elem) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * stride + width) * elem;
}

// True iff the byte ranges [a, a + a_bytes) and [b, b + b_bytes) intersect (empty / null ranges never overlap).
inline bool ranges_overlap(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) noexcept {
    if (a == 0u || b == 0u || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    return a < b + b_bytes && b < a + a_bytes;
}

Status cuda_status(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

// Compute capability (major * 10 + minor) and SM count of the current device; hardware properties cached per device
// id (env flags are never cached).
constexpr int kMaxCachedDevs = 16;

bool device_info(int* cc, int* sms, int* dev_out = nullptr) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev_out != nullptr) {
        *dev_out = dev;
    }
    static std::atomic<int> s_cc_plus_one[kMaxCachedDevs]{};
    static std::atomic<int> s_sms[kMaxCachedDevs]{};
    if (dev >= 0 && dev < kMaxCachedDevs) {
        const int cached = s_cc_plus_one[dev].load(std::memory_order_relaxed);
        if (cached > 0) {
            *cc  = cached - 1;
            *sms = s_sms[dev].load(std::memory_order_relaxed);
            return true;
        }
    }
    int maj = 0;
    int mnr = 0;
    int nsm = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    *cc  = maj * 10 + mnr;
    *sms = nsm > 0 ? nsm : 1;
    if (dev >= 0 && dev < kMaxCachedDevs) {
        s_sms[dev].store(*sms, std::memory_order_relaxed);
        s_cc_plus_one[dev].store(*cc + 1, std::memory_order_relaxed);
    }
    return true;
}

// 0 => invalid (decline), else 1 | 2.
inline uint32_t resolve_terms(uint32_t requested) noexcept {
    if (requested == 0u) {
        return nvfp4_dense_v23_terms();
    }
    return (requested == 1u || requested == 2u) ? requested : 0u;
}

// ---- Quantizer plan ----------------------------------------------------------------------------------------------
struct QuantPlan {
    Qw4NdQuantParams p{};
    uint32_t         terms   = 2u;
    uint32_t         variant = 0u; // 0: (128, 1), 1: (128, 2), 2: (128, 4), 3: (256, 4)
    uint32_t         grid    = 0u;
};

bool plan_quant(const BufferView& x, uint32_t rows, uint32_t k, uint32_t x_stride, uint32_t terms,
                const BufferView& ws, QuantPlan* out) noexcept {
    if (terms == 0u || rows == 0u || rows > kV23MaxRows || k < kV23KAlign || (k % kV23KAlign) != 0u ||
        k > kV23MaxQuantK) {
        return false;
    }
    const uint32_t xs = or_default(x_stride, k);
    if (xs < k || (xs % 8u) != 0u || (x.dev_addr % 16u) != 0u || !has(x, span(rows, xs, k, 2u))) {
        return false;
    }
    const Nvfp4DenseV23Layout l = nvfp4_dense_v23_layout(rows, k, terms);
    if (!has(ws, l.total) || (ws.dev_addr % 16u) != 0u ||
        ranges_overlap(x.dev_addr, span(rows, xs, k, 2u), ws.dev_addr, l.total)) {
        return false;
    }
    QuantPlan         r{};
    Qw4NdQuantParams& p = r.p;
    p.x                 = x.dev_ptr<const uint16_t>();
    p.q                 = reinterpret_cast<uint8_t*>(ws.dev_addr + l.q_off);
    p.s                 = reinterpret_cast<uint32_t*>(ws.dev_addr + l.s_off);
    p.row_scale         = reinterpret_cast<float*>(ws.dev_addr + l.r_off);
    p.q_row             = l.q_row_bytes;
    p.s_term            = l.s_term_bytes / 4u;
    p.s_kt              = l.s_kt_bytes / 4u;
    p.x_stride          = xs;
    p.rows              = rows;
    p.rows_padded       = l.rows_padded;
    p.k                 = k;
    const uint32_t nblk = k / 16u;
    r.variant           = nblk <= 128u ? 0u : nblk <= 256u ? 1u : nblk <= 512u ? 2u : 3u;
    r.terms             = terms;
    r.grid              = l.rows_padded;
    *out                = r;
    return true;
}

template <uint32_t kTerms>
void enqueue_quant_t(cudaStream_t st, const QuantPlan& pl) {
    const dim3 grid(pl.grid);
    switch (pl.variant) {
    case 0u: qw4_nvfp4_dense_quant_v23<kTerms, 128u, 1u><<<grid, dim3(128u), 0, st>>>(pl.p); break;
    case 1u: qw4_nvfp4_dense_quant_v23<kTerms, 128u, 2u><<<grid, dim3(128u), 0, st>>>(pl.p); break;
    case 2u: qw4_nvfp4_dense_quant_v23<kTerms, 128u, 4u><<<grid, dim3(128u), 0, st>>>(pl.p); break;
    default: qw4_nvfp4_dense_quant_v23<kTerms, 256u, 4u><<<grid, dim3(256u), 0, st>>>(pl.p); break;
    }
}

Status launch_quant(cudaStream_t st, const QuantPlan& pl) {
    if (pl.terms == 1u) {
        enqueue_quant_t<1u>(st, pl);
    } else {
        enqueue_quant_t<2u>(st, pl);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return cuda_status(e, "qw4_nvfp4_dense_quant_v23");
    }
    g_quant_launches.fetch_add(1u, std::memory_order_relaxed);
    return Status::Ok();
}

// ---- GEMM plan ---------------------------------------------------------------------------------------------------
struct GemmPlan {
    Qw4NdGemmParams p{};
    uint32_t        mode  = kModePlain;
    uint32_t        terms = 2u;
    uint32_t        cfg   = kCfg64;
    uint32_t        gx    = 1u;
    uint32_t        gy    = 1u;
};

// ---- Tile selection ----------------------------------------------------------------------------------------------
// Resident CTAs / SM of one instantiation (cudaOccupancyMaxActiveBlocksPerMultiprocessor: registers AND static SMEM),
// a hardware property cached per (device, mode, cfg, terms). Host-only query: safe while a stream is capturing.
template <uint32_t kMode, uint32_t kCfg, uint32_t kTerms>
int occ_query() noexcept {
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, qw4_nvfp4_dense_mma_v23<kMode, kCfg, kTerms>,
                                                      int(Tile<kCfg>::kThreads), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return n;
}

template <uint32_t kMode, uint32_t kTerms>
int occ_cfg(uint32_t cfg) noexcept {
    switch (cfg) {
    case kCfg128: return occ_query<kMode, kCfg128, kTerms>();
    case kCfg64: return occ_query<kMode, kCfg64, kTerms>();
    default: return occ_query<kMode, kCfg32, kTerms>();
    }
}

template <uint32_t kMode>
int occ_mode(uint32_t cfg, uint32_t terms) noexcept {
    return terms == 1u ? occ_cfg<kMode, 1u>(cfg) : occ_cfg<kMode, 2u>(cfg);
}

int occupancy(int dev, uint32_t mode, uint32_t cfg, uint32_t terms) noexcept {
    static std::atomic<int> s_occ_plus_one[kMaxCachedDevs][kV23NumModes][kV23NumTileCfgs][2]{};
    const bool              cacheable = dev >= 0 && dev < kMaxCachedDevs && mode < kV23NumModes &&
                           cfg < kV23NumTileCfgs && (terms == 1u || terms == 2u);
    if (cacheable) {
        const int c = s_occ_plus_one[dev][mode][cfg][terms - 1u].load(std::memory_order_relaxed);
        if (c > 0) {
            return c - 1;
        }
    }
    int n = 0;
    switch (mode) {
    case kModePlain: n = occ_mode<kModePlain>(cfg, terms); break;
    case kModeHcKeepY: n = occ_mode<kModeHcKeepY>(cfg, terms); break;
    case kModeHcDropY: n = occ_mode<kModeHcDropY>(cfg, terms); break;
    case kModeMixNormed: n = occ_mode<kModeMixNormed>(cfg, terms); break;
    default: n = occ_mode<kModeMixFromRs>(cfg, terms); break;
    }
    if (cacheable) {
        s_occ_plus_one[dev][mode][cfg][terms - 1u].store(n + 1, std::memory_order_relaxed);
    }
    return n;
}

// Makespan model (relative units) of `ctas` equal CTAs of config `cfg` on `sms` SMs with `occ` resident CTAs / SM:
// the busiest SM runs n = ceil(ctas / sms) CTAs, in rounds of occ concurrent CTAs; a round of k CTAs (w = k * warps
// resident warps) costs k / sat(w), sat = 1 (>= 16 warps), 0.8 (>= 8), 0.6 (fewer) — an under-filled SM cannot keep
// the tensor pipe busy. Per CTA: BM / eff(cfg). eff calibrated on GB10 (spark1, 2026-12-15, [4096, 4096, 2048] T = 1
// GEMM-only, every tile forced): BM 128 0.4016 ms = 1.0, BM 64 0.6536 ms => 0.61, BM 32 1.0994 ms => 0.37 (the old
// guesses 0.85 / 0.7 made auto pick BM 64 = 0.139 ms over BM 128 = 0.106 ms on [4096, 256, 8192] T = 1).
// Re-calibrate with STATOR_V23_W4A4_TILE + `prop_nvfp4_dense_mma --bench`.
double tile_cost(uint32_t cfg, uint64_t ctas, int occ, int sms) noexcept {
    static constexpr double   kEff[kV23NumTileCfgs]   = {1.0, 0.62, 0.38};
    static constexpr uint32_t kBMs[kV23NumTileCfgs]   = {128u, 64u, 32u};
    static constexpr uint32_t kWarps[kV23NumTileCfgs] = {8u, 8u, 4u};
    const uint64_t            o   = uint64_t(occ < 1 ? 1 : occ);
    const uint64_t            s   = uint64_t(sms < 1 ? 1 : sms);
    const uint64_t            n   = (ctas + s - 1u) / s;
    auto                      sat = [&](uint64_t k) -> double {
        const uint64_t w = k * kWarps[cfg];
        return w >= 16u ? 1.0 : (w >= 8u ? 0.8 : 0.6);
    };
    const uint64_t full = n / o;
    const uint64_t rem  = n % o;
    double         u    = double(full * o) / sat(o);
    if (rem != 0u) {
        u += double(rem) / sat(rem);
    }
    return u * double(kBMs[cfg]) / kEff[cfg];
}

// STATOR_V23_W4A4_TILE override (if resident at all), else the cheapest modeled config (ties -> larger tile).
uint32_t choose_cfg(uint32_t mode, uint32_t terms, uint32_t gx, uint32_t rows, int dev, int sms) noexcept {
    static constexpr uint32_t kBMs[kV23NumTileCfgs] = {128u, 64u, 32u};
    int                       occ[kV23NumTileCfgs];
    for (uint32_t c = 0u; c < kV23NumTileCfgs; ++c) {
        occ[c] = occupancy(dev, mode, c, terms);
    }
    const int forced = nvfp4_dense_v23_tile_override();
    if (forced >= 0 && forced < int(kV23NumTileCfgs) && occ[forced] > 0) {
        return uint32_t(forced);
    }
    uint32_t best      = kCfg64;
    double   best_cost = 0.0;
    bool     have      = false;
    for (uint32_t c = 0u; c < kV23NumTileCfgs; ++c) {
        if (occ[c] <= 0) {
            continue;
        }
        const uint64_t ctas = uint64_t(gx) * ((uint64_t(rows) + kBMs[c] - 1u) / kBMs[c]);
        const double   cost = tile_cost(c, ctas, occ[c], sms);
        if (!have || cost < best_cost) {
            best      = c;
            best_cost = cost;
            have      = true;
        }
    }
    return best;
}

// Pure host eligibility + launch geometry (touches nothing). False => this call cannot run (shape / alignment / view
// size / aliasing).
bool plan_gemm(const Nvfp4DenseV23Args& a, uint32_t terms, int dev, int sms, GemmPlan* out) noexcept {
    if (terms == 0u || a.rows == 0u || a.rows > kV23MaxRows || a.n < kV23NAlign || (a.n % kV23NAlign) != 0u ||
        a.k < kV23KAlign || (a.k % kV23KAlign) != 0u) {
        return false;
    }
    const uint64_t            rows = a.rows;
    const uint64_t            wq_b = uint64_t(a.n) * (a.k / 2u);
    const uint64_t            sb_b = uint64_t(a.n) * (a.k / 16u);
    const Nvfp4DenseV23Layout l    = nvfp4_dense_v23_layout(a.rows, a.k, terms);
    if (!has(a.w, wq_b) || (a.w.dev_addr % 16u) != 0u || !has(a.s_block, sb_b) || (a.s_block.dev_addr % 4u) != 0u ||
        !has(a.workspace, l.total) || (a.workspace.dev_addr % 16u) != 0u) {
        return false;
    }
    const bool tptr = a.s_tensor.valid();
    if (tptr && (a.s_tensor.size < 4u || (a.s_tensor.dev_addr % 4u) != 0u)) {
        return false;
    }
    const HcMode   hm   = nvfp4_dense_v23_mode(a);
    const uint32_t mode = static_cast<uint32_t>(hm);
    const bool     mix  = hm == HcMode::MixNormed || hm == HcMode::MixFromRs;
    const bool     hc   = hm == HcMode::HcKeepY || hm == HcMode::HcDropY;
    const bool     wy   = hm == HcMode::Plain || hm == HcMode::HcKeepY;
    if (mix && (a.hc_fuse || a.hc_mix_count != kV23HcCount || a.hc_mix_d_model == 0u ||
                (a.hc_mix_d_model % kV23NAlign) != 0u || a.n != kV23HcCount * a.hc_mix_d_model)) {
        return false;
    }
    if (hc && a.hc_count != kV23HcCount) {
        return false;
    }
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, kV23HcCount * a.n);
    const uint32_t is = or_default(a.inj_stride, kV23HcCount);

    // Read-only inputs every CTA streams; no output may alias any of them (or another output).
    uint64_t in_a[8]  = {a.workspace.dev_addr, a.w.dev_addr, a.s_block.dev_addr, tptr ? a.s_tensor.dev_addr : 0u,
                         0u, 0u, 0u, 0u};
    uint64_t in_b[8]  = {l.total, wq_b, sb_b, tptr ? 4u : 0u, 0u, 0u, 0u, 0u};
    uint32_t n_in     = 4u;
    uint64_t out_a[2] = {0u, 0u};
    uint64_t out_b[2] = {0u, 0u};
    uint32_t n_out    = 0u;
    if (wy) {
        if (ys < a.n || !has(a.y, span(a.rows, ys, a.n, 2u)) || (a.y.dev_addr % 2u) != 0u) {
            return false;
        }
        out_a[n_out]   = a.y.dev_addr;
        out_b[n_out++] = span(a.rows, ys, a.n, 2u);
    }
    if (hc) {
        const uint64_t hb = span(a.rows, hs, uint64_t(kV23HcCount) * a.n, 2u);
        const uint64_t ib = span(a.rows, is, kV23HcCount, 2u);
        if (hs < kV23HcCount * a.n || is < kV23HcCount || !has(a.hc_x, hb) || !has(a.hc_inj, ib) ||
            (a.hc_x.dev_addr % 2u) != 0u || (a.hc_inj.dev_addr % 2u) != 0u) {
            return false;
        }
        out_a[n_out]   = a.hc_x.dev_addr;
        out_b[n_out++] = hb;
        in_a[n_in]     = a.hc_inj.dev_addr;
        in_b[n_in++]   = ib;
    }
    if (mix) {
        const uint64_t ob = rows * a.hc_mix_d_model * 2u;
        const uint64_t xb = rows * a.n * 2u;
        if (!has(a.hc_mix_out, ob) || (a.hc_mix_out.dev_addr % 4u) != 0u) {
            return false;
        }
        if (a.hc_mix_from_rs) {
            if (!has(a.hc_mix_x, xb) || !has(a.hc_mix_rs, rows * 16u) || !has(a.hc_mix_w_norm, uint64_t(a.n) * 2u) ||
                (a.hc_mix_x.dev_addr % 4u) != 0u || (a.hc_mix_rs.dev_addr % 4u) != 0u ||
                (a.hc_mix_w_norm.dev_addr % 4u) != 0u) {
                return false;
            }
            in_a[n_in]   = a.hc_mix_x.dev_addr;
            in_b[n_in++] = xb;
            in_a[n_in]   = a.hc_mix_rs.dev_addr;
            in_b[n_in++] = rows * 16u;
            in_a[n_in]   = a.hc_mix_w_norm.dev_addr;
            in_b[n_in++] = uint64_t(a.n) * 2u;
        } else {
            if (!has(a.hc_mix_normed, xb) || (a.hc_mix_normed.dev_addr % 4u) != 0u) {
                return false;
            }
            in_a[n_in]   = a.hc_mix_normed.dev_addr;
            in_b[n_in++] = xb;
        }
        out_a[n_out]   = a.hc_mix_out.dev_addr;
        out_b[n_out++] = ob;
    }
    for (uint32_t o = 0u; o < n_out; ++o) {
        for (uint32_t i = 0u; i < n_in; ++i) {
            if (ranges_overlap(out_a[o], out_b[o], in_a[i], in_b[i])) {
                return false;
            }
        }
        for (uint32_t o2 = o + 1u; o2 < n_out; ++o2) {
            if (ranges_overlap(out_a[o], out_b[o], out_a[o2], out_b[o2])) {
                return false;
            }
        }
    }

    GemmPlan         r{};
    Qw4NdGemmParams& p = r.p;
    p.aq               = reinterpret_cast<const uint8_t*>(a.workspace.dev_addr + l.q_off);
    p.as               = reinterpret_cast<const uint8_t*>(a.workspace.dev_addr + l.s_off);
    p.a_row            = reinterpret_cast<const float*>(a.workspace.dev_addr + l.r_off);
    p.w                = a.w.dev_ptr<const uint8_t>();
    p.sb               = a.s_block.dev_ptr<const uint8_t>();
    p.s_tensor         = tptr ? a.s_tensor.dev_ptr<const float>() : nullptr;
    p.y                = wy ? a.y.dev_ptr<uint16_t>() : nullptr;
    p.hc_x             = hc ? a.hc_x.dev_ptr<uint16_t>() : nullptr;
    p.hc_inj           = hc ? a.hc_inj.dev_ptr<const uint16_t>() : nullptr;
    p.mix_normed       = (mix && !a.hc_mix_from_rs) ? a.hc_mix_normed.dev_ptr<const uint16_t>() : nullptr;
    p.mix_x            = (mix && a.hc_mix_from_rs) ? a.hc_mix_x.dev_ptr<const uint16_t>() : nullptr;
    p.mix_rs           = (mix && a.hc_mix_from_rs) ? a.hc_mix_rs.dev_ptr<const float>() : nullptr;
    p.mix_wn           = (mix && a.hc_mix_from_rs) ? a.hc_mix_w_norm.dev_ptr<const uint16_t>() : nullptr;
    p.mix_out          = mix ? a.hc_mix_out.dev_ptr<uint16_t>() : nullptr;
    p.aq_row           = l.q_row_bytes;
    p.as_term          = l.s_term_bytes;
    p.as_kt            = l.s_kt_bytes;
    p.tensor_scale     = a.tensor_scale;
    p.rows             = a.rows;
    p.n                = a.n;
    p.k                = a.k;
    p.y_stride         = ys;
    p.hc_row_stride    = hs;
    p.inj_stride       = is;
    p.d_model          = mix ? a.hc_mix_d_model : 0u;
    p.y_pair           = (wy && (a.y.dev_addr % 4u) == 0u && (ys % 2u) == 0u) ? 1u : 0u;
    p.hc_pair          = (hc && (a.hc_x.dev_addr % 4u) == 0u && (hs % 2u) == 0u) ? 1u : 0u;
    r.mode             = mode;
    r.terms            = terms;
    r.gx               = mix ? q4::qw4_ceil_div(a.hc_mix_d_model, kMixBD) : q4::qw4_ceil_div(a.n, kBN);
    r.cfg                 = choose_cfg(mode, terms, r.gx, a.rows, dev, sms);
    r.gy                  = q4::qw4_ceil_div(a.rows, r.cfg == kCfg128 ? 128u : (r.cfg == kCfg64 ? 64u : 32u));
    *out                  = r;
    return true;
}

template <uint32_t kMode, uint32_t kTerms>
void enqueue_gemm_mt(cudaStream_t st, const GemmPlan& pl) {
    const dim3 grid(pl.gx, pl.gy);
    if (pl.cfg == kCfg128) {
        qw4_nvfp4_dense_mma_v23<kMode, kCfg128, kTerms><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(pl.p);
    } else if (pl.cfg == kCfg64) {
        qw4_nvfp4_dense_mma_v23<kMode, kCfg64, kTerms><<<grid, dim3(Tile<kCfg64>::kThreads), 0, st>>>(pl.p);
    } else {
        qw4_nvfp4_dense_mma_v23<kMode, kCfg32, kTerms><<<grid, dim3(Tile<kCfg32>::kThreads), 0, st>>>(pl.p);
    }
}

template <uint32_t kMode>
void enqueue_gemm_m(cudaStream_t st, const GemmPlan& pl) {
    if (pl.terms == 1u) {
        enqueue_gemm_mt<kMode, 1u>(st, pl);
    } else {
        enqueue_gemm_mt<kMode, 2u>(st, pl);
    }
}

Status launch_gemm(cudaStream_t st, const GemmPlan& pl) {
    switch (pl.mode) {
    case kModePlain: enqueue_gemm_m<kModePlain>(st, pl); break;
    case kModeHcKeepY: enqueue_gemm_m<kModeHcKeepY>(st, pl); break;
    case kModeHcDropY: enqueue_gemm_m<kModeHcDropY>(st, pl); break;
    case kModeMixNormed: enqueue_gemm_m<kModeMixNormed>(st, pl); break;
    default: enqueue_gemm_m<kModeMixFromRs>(st, pl); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return cuda_status(e, "qw4_nvfp4_dense_mma_v23");
    }
    g_gemm_launches[pl.mode < kV23NumModes ? pl.mode : 0u].fetch_add(1u, std::memory_order_relaxed);
    g_last_cfg.store(pl.cfg, std::memory_order_relaxed);
    g_last_terms.store(pl.terms, std::memory_order_relaxed);
    return Status::Ok();
}

// ---- Test-only attribute probe -----------------------------------------------------------------------------------
template <typename F>
void probe_attrs(F* fn, const char* name, Nvfp4DenseV23FuncAttr* out, uint32_t cap, uint32_t* cnt, Status* st) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        if (st->ok()) {
            *st = cuda_status(e, name);
        }
    } else if (out != nullptr && *cnt < cap) {
        Nvfp4DenseV23FuncAttr& o = out[*cnt];
        o.name                   = name;
        o.num_regs               = static_cast<uint32_t>(fa.numRegs);
        o.local_bytes            = static_cast<uint32_t>(fa.localSizeBytes);
        o.static_smem            = static_cast<uint32_t>(fa.sharedSizeBytes);
        o.max_threads            = static_cast<uint32_t>(fa.maxThreadsPerBlock);
    }
    ++*cnt;
}

constexpr const char* kQuantNames[2][4] = {
    {"qw4_nvfp4_dense_quant_v23<T1,128x1>", "qw4_nvfp4_dense_quant_v23<T1,128x2>",
     "qw4_nvfp4_dense_quant_v23<T1,128x4>", "qw4_nvfp4_dense_quant_v23<T1,256x4>"},
    {"qw4_nvfp4_dense_quant_v23<T2,128x1>", "qw4_nvfp4_dense_quant_v23<T2,128x2>",
     "qw4_nvfp4_dense_quant_v23<T2,128x4>", "qw4_nvfp4_dense_quant_v23<T2,256x4>"},
};

#define QW4ND_GEMM_NAMES(m)                                                                                      \
    {{"qw4_nvfp4_dense_mma_v23<" m ",bm128,T1>", "qw4_nvfp4_dense_mma_v23<" m ",bm128,T2>"},                     \
     {"qw4_nvfp4_dense_mma_v23<" m ",bm64,T1>", "qw4_nvfp4_dense_mma_v23<" m ",bm64,T2>"},                       \
     {"qw4_nvfp4_dense_mma_v23<" m ",bm32,T1>", "qw4_nvfp4_dense_mma_v23<" m ",bm32,T2>"}}
constexpr const char* kGemmNames[kV23NumModes][kV23NumTileCfgs][2] = {
    QW4ND_GEMM_NAMES("plain"),      QW4ND_GEMM_NAMES("hc_keep_y"),   QW4ND_GEMM_NAMES("hc_drop_y"),
    QW4ND_GEMM_NAMES("mix_normed"), QW4ND_GEMM_NAMES("mix_from_rs"),
};
#undef QW4ND_GEMM_NAMES

template <uint32_t kTerms>
void probe_quant(Nvfp4DenseV23FuncAttr* out, uint32_t cap, uint32_t* cnt, Status* st) {
    probe_attrs(qw4_nvfp4_dense_quant_v23<kTerms, 128u, 1u>, kQuantNames[kTerms - 1u][0], out, cap, cnt, st);
    probe_attrs(qw4_nvfp4_dense_quant_v23<kTerms, 128u, 2u>, kQuantNames[kTerms - 1u][1], out, cap, cnt, st);
    probe_attrs(qw4_nvfp4_dense_quant_v23<kTerms, 128u, 4u>, kQuantNames[kTerms - 1u][2], out, cap, cnt, st);
    probe_attrs(qw4_nvfp4_dense_quant_v23<kTerms, 256u, 4u>, kQuantNames[kTerms - 1u][3], out, cap, cnt, st);
}

template <uint32_t kMode, uint32_t kCfg>
void probe_gemm_cfg(Nvfp4DenseV23FuncAttr* out, uint32_t cap, uint32_t* cnt, Status* st) {
    probe_attrs(qw4_nvfp4_dense_mma_v23<kMode, kCfg, 1u>, kGemmNames[kMode][kCfg][0], out, cap, cnt, st);
    probe_attrs(qw4_nvfp4_dense_mma_v23<kMode, kCfg, 2u>, kGemmNames[kMode][kCfg][1], out, cap, cnt, st);
}

template <uint32_t kMode>
void probe_gemm(Nvfp4DenseV23FuncAttr* out, uint32_t cap, uint32_t* cnt, Status* st) {
    probe_gemm_cfg<kMode, kCfg128>(out, cap, cnt, st);
    probe_gemm_cfg<kMode, kCfg64>(out, cap, cnt, st);
    probe_gemm_cfg<kMode, kCfg32>(out, cap, cnt, st);
}

} // namespace v23_impl

// =================================================================================================================
// Public entry points
// =================================================================================================================
bool nvfp4_dense_v23_enabled() noexcept {
    const char* v = std::getenv(kV23W4A4DenseDisableEnv);
    return !(v != nullptr && v[0] != '\0' && v[0] != '0');
}

uint32_t nvfp4_dense_v23_terms() noexcept {
    const char* v = std::getenv(kV23W4A4TermsEnv);
    if (v != nullptr && (v[0] == '1' || v[0] == '2') && v[1] == '\0') {
        return static_cast<uint32_t>(v[0] - '0');
    }
    return kV23DefaultTerms;
}

int nvfp4_dense_v23_tile_override() noexcept {
    const char* v = std::getenv(kV23W4A4TileEnv);
    if (v != nullptr && v[0] >= '0' && v[0] < char('0' + kV23NumTileCfgs) && v[1] == '\0') {
        return v[0] - '0';
    }
    return -1;
}

bool nvfp4_dense_v23_device_ok() noexcept {
    int cc  = 0;
    int sms = 0;
    return v23_impl::device_info(&cc, &sms) && cc >= 120;
}

bool nvfp4_dense_v23_bind_weight(const DenseWeight& dw, Nvfp4DenseV23Args* a) noexcept {
    if (a == nullptr || !dw.is_nvfp4() || !dw.w.valid() || !dw.s_block.valid() || dw.n_rows == 0u ||
        dw.k_cols == 0u) {
        return false;
    }
    a->w        = dw.w;
    a->s_block  = dw.s_block;
    a->s_tensor = dw.s_tensor; // invalid => tensor_scale
    a->n        = dw.n_rows;
    a->k        = dw.k_cols;
    return true;
}

bool nvfp4_dense_quant_v23(CudaStream& s, const BufferView& x, uint32_t rows, uint32_t k, uint32_t x_stride,
                           uint32_t terms, const BufferView& workspace, Status* err) {
    v23_impl::reset(err);
    if (!nvfp4_dense_v23_enabled()) {
        return false;
    }
    v23_impl::QuantPlan qp;
    if (!v23_impl::plan_quant(x, rows, k, x_stride, v23_impl::resolve_terms(terms), workspace, &qp) ||
        !nvfp4_dense_v23_device_ok()) {
        return false; // nothing touched
    }
    const Status st = v23_impl::launch_quant(v23_impl::as_stream(s.raw_stream()), qp);
    if (!st.ok()) {
        return v23_impl::fail(err, st);
    }
    return true;
}

bool nvfp4_dense_gemm_v23(CudaStream& s, const Nvfp4DenseV23Args& a, Status* err) {
    v23_impl::reset(err);
    if (!nvfp4_dense_v23_enabled()) {
        return false;
    }
    const uint32_t terms = v23_impl::resolve_terms(a.terms); // read ONCE: quantizer and GEMM agree
    int            cc    = 0;
    int            sms   = 0;
    int            dev   = 0;
    if (terms == 0u || !v23_impl::device_info(&cc, &sms, &dev) || cc < 120) {
        return false;
    }
    v23_impl::GemmPlan gp;
    if (!v23_impl::plan_gemm(a, terms, dev, sms, &gp)) {
        return false;
    }
    v23_impl::QuantPlan qp;
    if (!a.prequantized_x && !v23_impl::plan_quant(a.x, a.rows, a.k, a.x_stride, terms, a.workspace, &qp)) {
        return false;
    }
    const cudaStream_t st = v23_impl::as_stream(s.raw_stream());
    if (!a.prequantized_x) {
        const Status qs = v23_impl::launch_quant(st, qp);
        if (!qs.ok()) {
            return v23_impl::fail(err, qs);
        }
    }
    const Status gs = v23_impl::launch_gemm(st, gp);
    if (!gs.ok()) {
        return v23_impl::fail(err, gs);
    }
    return true;
}

bool nvfp4_dense_gemm_v23(CudaStream& s, const DenseWeight& dw, const Nvfp4DenseV23Args& a, Status* err) {
    v23_impl::reset(err);
    Nvfp4DenseV23Args b = a;
    if (!nvfp4_dense_v23_bind_weight(dw, &b)) {
        return false;
    }
    return nvfp4_dense_gemm_v23(s, b, err);
}

Status nvfp4_dense_v23_func_attrs_for_test(Nvfp4DenseV23FuncAttr* out, uint32_t cap, uint32_t* n) {
    uint32_t cnt = 0u;
    Status   st  = Status::Ok();
    v23_impl::probe_quant<1u>(out, cap, &cnt, &st);
    v23_impl::probe_quant<2u>(out, cap, &cnt, &st);
    v23_impl::probe_gemm<v23_impl::kModePlain>(out, cap, &cnt, &st);
    v23_impl::probe_gemm<v23_impl::kModeHcKeepY>(out, cap, &cnt, &st);
    v23_impl::probe_gemm<v23_impl::kModeHcDropY>(out, cap, &cnt, &st);
    v23_impl::probe_gemm<v23_impl::kModeMixNormed>(out, cap, &cnt, &st);
    v23_impl::probe_gemm<v23_impl::kModeMixFromRs>(out, cap, &cnt, &st);
    if (n != nullptr) {
        *n = cnt;
    }
    return st;
}

void nvfp4_dense_v23_launch_counts_for_test(uint64_t* quant, uint64_t* gemm_by_mode) {
    if (quant != nullptr) {
        *quant = v23_impl::g_quant_launches.load(std::memory_order_relaxed);
    }
    if (gemm_by_mode != nullptr) {
        for (uint32_t m = 0u; m < kV23NumModes; ++m) {
            gemm_by_mode[m] = v23_impl::g_gemm_launches[m].load(std::memory_order_relaxed);
        }
    }
}

void nvfp4_dense_v23_last_plan_for_test(uint32_t* tile_cfg, uint32_t* terms) {
    if (tile_cfg != nullptr) {
        *tile_cfg = v23_impl::g_last_cfg.load(std::memory_order_relaxed);
    }
    if (terms != nullptr) {
        *terms = v23_impl::g_last_terms.load(std::memory_order_relaxed);
    }
}

} // namespace stator::qwen4::nvfp4dense
