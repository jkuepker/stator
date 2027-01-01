// src/models/muse_glimmer/kernels/mg_prefill_mxf4.cu — Muse-Glimmer-1.5 native SM121 (`sm_121a`) W4A4 prefill GEMM:
// 1-pass T-term NVFP4 activation quantizer + mma.sync mxf4nvf4 block_scale m16n8k64 GEMM over the raw MgNvfp4Weight
// bytes + cached-descriptor cuBLASLt fallback. Contract / layout documentation: mg_prefill_mxf4.hpp.
//
// Compilation: the file name does not match `(_mma|_prefill|_screen)$`, so CudaBlackwell.cmake builds it IEEE-strict.
// Every value-defining FP operation is an integer bit operation or explicit non-ftz PTX (mul.rn / div.rn / fma.rn .f32)
// and comparisons are done on bit patterns, so the results are BITWISE identical with or without --use_fast_math.
//
// Design = qw4_nvfp4_dense_mma_v23 (Qwen4 v0.23 W4A4_DENSE, GB10-calibrated) restricted to the Plain epilogue, with:
//   * an ftz-immune row scale (integer |x| max, exponent arithmetic clamped so s_row and 1 / s_row are normal),
//   * correctly rounded block quotients (div.rn) and exact residuals (fma.rn),
//   * a 512-thread quantizer variant (K <= 24576: TP=1 down_proj K = 19968) and a looping 256-thread "wide" variant
//     (K <= 49152: the DFlash-2 drafter fc, K = 33280),
//   * fused RMSNorm / post-norm residual + next norm -> quantizer kernels (bitwise == the mg_exact.cu norm + quant),
//   * fused SwiGLU / attention gate -> quantizer kernels (bitwise == mg_swiglu_exact / mg_attn_gate_exact + quant),
//   * any N (B rows >= n are zero-filled, per-element output guards), F32 / BF16 output with ldo, scalar_scale epilogue.
//
// Fragment / scale operand map of mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (gid = lane / 4,
// tig = lane % 4):
//   a[0] = A[gid][k 8 tig .. +7], a[1] = A[gid + 8][same], a[2] = A[gid][32 + 8 tig ..], a[3] = A[gid + 8][32 + ..]
//   b[0] = B[col gid][k 8 tig .. +7], b[1] = B[col gid][32 + 8 tig ..]
//   scale-a = UE4M3 x4 word of row gid + 8 (tig & 1), scale-b = word of column gid; byte j of a word = scale of the
//   16-element block j of the 64-wide k-tile.
// One SMEM operand row = 32 B (one k-tile); its 16 B halves are XOR-swizzled by bit 2 of the row, so the 8 rows of
// every ldmatrix 8x16 B matrix and every warp's cp.async 16 B writes hit 32 distinct banks with zero padding.

#include "mg_prefill_mxf4.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// libdevice IEEE expf: the entry point mg_exact.cu's `expf` lowers to (IEEE-strict TU). Called directly (as
// mg_decode_fused_mma.cu does) so the fused gate kernels never depend on the TU flags: under --use_fast_math `expf`
// would become __expf, while __nv_expf could only flush a subnormal RESULT (g > ~87.3, where 1 + e == 1 anyway).
extern "C" __device__ float __nv_expf(float);

namespace stator::muse_glimmer::kernels {

namespace mxf4_impl {

constexpr uint32_t kBN     = kMgMxf4BN;  // weight rows per CTA tile
constexpr uint32_t kGroupM = 8u;         // grouped CTA raster (consecutive CTAs share W / A tiles in L2)
constexpr uint32_t kCfg128 = 0u;         // BM 128: 2 (M) x 4 (N) warps of 64 x 32 (4 x m16), 256 thr, (256, 2)
constexpr uint32_t kCfg64  = 1u;         // BM  64: 2 (M) x 4 (N) warps of 32 x 32 (2 x m16), 256 thr, (256, 2)
constexpr uint32_t kCfg32  = 2u;         // BM  32: 1 (M) x 4 (N) warps of 32 x 32 (2 x m16), 128 thr, (128, 4)

static_assert(kMgMxf4RowAlign == 128u && kMgMxf4KAlign == 64u, "rows_padded multiple of the largest BM; k-tile 64");
static_assert(kMgMxf4NumTileCfgs == 3u && kBN == 128u, "three tile configs, BN 128");

template <uint32_t kTileCfg>
struct Tile {
    static_assert(kTileCfg <= kCfg32, "tile config 0 (BM 128), 1 (BM 64) or 2 (BM 32)");
    static constexpr uint32_t kWM      = (kTileCfg == kCfg32) ? 1u : 2u;   // M warps
    static constexpr uint32_t kMT      = (kTileCfg == kCfg128) ? 4u : 2u;  // m16 tiles per warp
    static constexpr uint32_t kThreads = 128u * kWM;
    static constexpr uint32_t kBM      = kWM * 16u * kMT;
    static constexpr uint32_t kMinCtas = (kTileCfg == kCfg32) ? 4u : 2u;   // 512 threads / SM => <= 128 regs / thread
    static constexpr uint32_t kSAW     = kBM < 64u ? 64u : kBM;            // A-scale words staged per term
};
static_assert(Tile<kCfg128>::kBM == 128u && Tile<kCfg64>::kBM == 64u && Tile<kCfg32>::kBM == 32u, "BM 128 / 64 / 32");

// Ring depth (GB10-calibrated in qw4 v23): 4 stages only where the extra stage stays below the occupancy cliff
// (BM 128, T = 1: 36 KiB x 2 CTAs); otherwise 3.
//
// Wave D audit (sm_121a: 100 KiB SMEM / SM, 99 KiB / CTA, 1 KiB reserved per CTA; stage bytes from Smem below):
//   cfg       T=1 stage  T=2 stage   ring (stages)                    CTAs / SM allowed by SMEM (T1 / T2)
//   BM 128     9216 B    13824 B     T1 4 x = 36864, T2 3 x = 41472    2 / 2 (2 CTAs: 75776 / 84992 B)
//   BM  64     6912 B     9216 B     3 x = 20736 / 27648               4 / 3 (residency decided by registers)
//   BM  32     5888 B     7168 B     3 x = 17664 / 21504               5 / 4 (4 CTAs: 74752 / 90112 B)
//   T = 2, BM 128 with 4 stages = 55296 B: exceeds the 48 KiB static-SMEM limit, and even with a dynamic opt-in
//   2 x (55296 + 1024) = 112640 B > 102400 B => 1 CTA / SM (8 warps: the occupancy cliff the 3-stage ring avoids).
//   => kept at 3 stages (asserted below). BM 32, T = 2 with 4 stages would also drop 4 -> 3 CTAs / SM; BM 64 could
//   hold 4 stages but its residency is register-bound — no change without a GB10 measurement.
template <uint32_t kTileCfg, uint32_t kTerms, uint32_t kGKt = 1u>
inline constexpr uint32_t kStagesOf =
    (kGKt == 1u) ? ((kTileCfg == kCfg128 && kTerms == 1u) ? 4u : 3u)
                 : ((kTileCfg == kCfg64 && kTerms == 1u) ? 3u : 2u);

// Whether (kTileCfg, kTerms) is eligible for kGKt = 2 multi-k-tile cp.async staging (static SMEM <= 48 KiB and
// kMinCtas * (kBytes + 1024) <= 100 KiB on sm_121a).
template <uint32_t kTileCfg, uint32_t kTerms>
inline constexpr bool kGKt2Eligible =
    (kTileCfg == kCfg128 && kTerms == 1u) || (kTileCfg == kCfg64) || (kTileCfg == kCfg32 && kTerms == 1u);

// Per-stage SMEM (one k-tile): A E2M1 [T][BM][32 B] | B E2M1 [BN][32 B] | A scales [T][kSAW] words | B scales [BN] words.
// For kGKt > 1, kGKt k-tiles are packed sequentially inside each stage (kStage = kGKt * kSubStage).
template <uint32_t kTileCfg, uint32_t kTerms, uint32_t kGKt = 1u>
struct Smem {
    static constexpr uint32_t kBM       = Tile<kTileCfg>::kBM;
    static constexpr uint32_t kSAW      = Tile<kTileCfg>::kSAW;
    static constexpr uint32_t kBQOff    = kTerms * kBM * 32u;
    static constexpr uint32_t kASOff    = kBQOff + kBN * 32u;
    static constexpr uint32_t kBSOff    = kASOff + kTerms * kSAW * 4u;
    static constexpr uint32_t kSubStage = kBSOff + kBN * 4u;
    static constexpr uint32_t kStage    = kGKt * kSubStage;
    static constexpr uint32_t kStages   = kStagesOf<kTileCfg, kTerms, kGKt>;
    static constexpr uint32_t kBytes    = kStages * kStage;
};
static_assert(Smem<kCfg128, 1u>::kStage == 9216u && Smem<kCfg128, 2u>::kStage == 13824u, "audit table (BM 128)");
static_assert(Smem<kCfg64, 1u>::kStage == 6912u && Smem<kCfg64, 2u>::kStage == 9216u, "audit table (BM 64)");
static_assert(Smem<kCfg32, 1u>::kStage == 5888u && Smem<kCfg32, 2u>::kStage == 7168u, "audit table (BM 32)");
static_assert(4u * Smem<kCfg128, 2u>::kStage > 48u * 1024u &&
                  2u * (4u * Smem<kCfg128, 2u>::kStage + 1024u) > 100u * 1024u,
              "T = 2, BM 128: a 4-stage ring cannot keep 2 CTAs / SM on sm_12x => 3 stages");
static_assert(Smem<kCfg128, 1u>::kStages == 4u && Smem<kCfg128, 2u>::kStages == 3u, "audited ring depths");
static_assert(Smem<kCfg128, 1u, 2u>::kBytes == 36864u && Smem<kCfg64, 1u, 2u>::kBytes == 41472u &&
                  Smem<kCfg64, 2u, 2u>::kBytes == 36864u && Smem<kCfg32, 1u, 2u>::kBytes == 23552u,
              "audited kGKt=2 ring bytes");

struct MgxQuantParams {
    const uint16_t* x;
    uint8_t*        q;          // scratch E2M1 base: (row, kt, t) at row * q_row + (kt * T + t) * 32
    uint32_t*       s;          // scratch scale words: (kt, t, row) at kt * s_kt + t * s_term + slot(row)
    float*          row_scale;  // scratch F32 [rows_padded]
    uint64_t        q_row;      // bytes
    uint64_t        s_term;     // words (= rows_padded)
    uint64_t        s_kt;       // words (= T * rows_padded)
    uint32_t        ldx;
    uint32_t        rows;
    uint32_t        dst_row_off;  // destination row offset in q / s / row_scale (multiple of 64; 0 for full calls)
    uint32_t        rows_zero;    // padded rows [dst_row_off + rows, rows_zero) are zero-filled
    uint32_t        k;
};

struct MgxGemmParams {
    const uint8_t* aq;       // scratch E2M1 base
    const uint8_t* as;       // scratch scale words base (bytes)
    const float*   a_row;    // scratch s_row [rows_padded]
    const uint8_t* w;        // [n, k / 2]
    const uint8_t* sb;       // [n, k / 16]
    void*          out;      // BF16 / F32 [rows, ldo]
    uint64_t       aq_row;   // E2M1 row stride, bytes
    uint64_t       as_term;  // bytes between activation terms of one k-tile (= rows_padded * 4)
    uint64_t       as_kt;    // bytes between k-tiles of the scale words (= T * rows_padded * 4)
    float          scalar_scale;
    uint32_t       rows;
    uint32_t       n;
    uint32_t       k;
    uint32_t       ldo;
    uint32_t       out_pair;  // 1 => out + r * ldo + c (c even) is aligned for a 2-element store
};

// Segment descriptor for fused 4-segment Q / K / V / Gate projection (select-chain, no dynamic indexing => LOCAL:0).
struct MgxQkvgSeg {
    const uint8_t* w;
    const uint8_t* sb;
    uint16_t*      out;
    float          scalar_scale;
    uint32_t       n;
    uint32_t       gx_end;  // exclusive prefix sum of ceil_div(w_i.n, kBN)
    uint32_t       out_pair;
};
struct MgxQkvgParams {
    const uint8_t* aq;
    const uint8_t* as;
    const float*   a_row;
    uint64_t       aq_row;
    uint64_t       as_term;
    uint64_t       as_kt;
    uint32_t       rows;
    uint32_t       k;
    MgxQkvgSeg     s0;
    MgxQkvgSeg     s1;
    MgxQkvgSeg     s2;
    MgxQkvgSeg     s3;
};

// One split-column pair (A | B, equal n) of the BM128 fused Q / K / V / Gate projection.
struct MgxQkvgPair {
    const uint8_t* wa;
    const uint8_t* sba;
    const uint8_t* wb;
    const uint8_t* sbb;
    uint16_t*      out_a;
    uint16_t*      out_b;
    float          ss_a;
    float          ss_b;
    uint32_t       n;
    uint32_t       gx;        // ceil_div(n, 64) grid columns
    uint32_t       out_pair;  // both outputs 4-byte aligned with even n
};
struct MgxQkvgBm128Params {
    const uint8_t* aq;
    const uint8_t* as;
    const float*   a_row;
    uint64_t       aq_row;
    uint64_t       as_term;
    uint64_t       as_kt;
    uint32_t       rows;
    uint32_t       k;
    MgxQkvgPair    qg;
    MgxQkvgPair    kv;
};

// Params for fused Gate + Up + SwiGLU projection (BF16 out, single launch over shared quantized `a`).
struct MgxGateUpParams {
    const uint8_t* aq;
    const uint8_t* as;
    const float*   a_row;
    const uint8_t* wg;
    const uint8_t* sbg;
    const uint8_t* wu;
    const uint8_t* sbu;
    uint16_t*      out;
    uint64_t       aq_row;
    uint64_t       as_term;
    uint64_t       as_kt;
    float          ss_g;
    float          ss_u;
    uint32_t       rows;
    uint32_t       row_off;   // input row offset in `a` (multiple of 128 for BM128 strip-mining; 0 for full calls)
    uint32_t       n;
    uint32_t       k;
    uint32_t       out_pair;
};

// Fused norm + quant (A'). q.x / q.ldx are unused (the activation is produced in SMEM); q.k == row width == norm dim.
struct MgxNormQuantParams {
    MgxQuantParams  q;
    const void*     x;         // norm input (norm kernel) / sub-layer output o (res kernel), [rows, k], dense
    const uint16_t* w;         // norm weight (norm kernel) / post-norm weight, always centered (res kernel)
    uint16_t*       h;         // res kernel: residual stream [rows, k], updated in place
    const uint16_t* next_w;    // res kernel: next norm weight
    uint16_t*       x_out;     // optional BF16 copy of the quantized activation [rows, k] (nullptr => none)
    float           eps;       // norm eps (norm kernel) / post-norm eps (res kernel)
    float           next_eps;  // res kernel
    uint32_t        x_f32;     // 1 => x is F32
    uint32_t        centered;  // mode of the norm that produces the quantized activation: 1 => (1 + w), 0 => w
};

// Fused elementwise gate + quant (A''). q.x / q.ldx are unused; inputs / out are dense [rows, q.k].
constexpr uint32_t kGluSwiglu   = 0u;  // v = bf16(mul(mul(a, sig(a)), b)), a = gate, b = up      (== mg_swiglu_kernel)
constexpr uint32_t kGluAttnGate = 1u;  // v = bf16(mul(a, sig(b))),          a = attn, b = g      (== mg_attn_gate_kernel)
struct MgxGluQuantParams {
    MgxQuantParams  q;
    const uint16_t* a;    // gate (SwiGLU) / attn (attention gate)
    const uint16_t* b;    // up (SwiGLU) / g (attention gate)
    uint16_t*       out;  // optional BF16 copy of v (nullptr => none); may be EXACTLY a or b (in place)
};

// =====================================================================================================================
// Device helpers (mgx_ prefix, external linkage in a named namespace => unused helpers never warn)
// =====================================================================================================================
__host__ __device__ __forceinline__ uint32_t mgx_minu(uint32_t a, uint32_t b) { return a < b ? a : b; }
__host__ __device__ __forceinline__ uint32_t mgx_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
// == mg_mxf4_scale_slot (header, host constexpr) — duplicated so no --expt-relaxed-constexpr dependency.
__host__ __device__ __forceinline__ uint32_t mgx_slot(uint32_t r) {
    return (r & ~63u) | ((((r & 7u) << 1) | ((r >> 3) & 1u)) << 2) | ((r >> 4) & 3u);
}

__device__ __forceinline__ float mgx_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mgx_div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mgx_fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float mgx_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mgx_sqrt_rn(float a) {
    float d;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}
__device__ __forceinline__ float mgx_bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }
// FP32 -> BF16 bits, round-to-nearest-even, NaN quietened (== mg_mma.cu / mg_exact.cu f2bf).
__device__ __forceinline__ uint32_t mgx_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ((u >> 16) | 0x40u) & 0xFFFFu;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}
// E2M1 nibble -> FP32 (integer only; code 8 = -0.0f).
__device__ __forceinline__ float mgx_e2m1f(uint32_t c) {
    const uint32_t mag  = c & 7u;
    uint32_t       bits = mag < 2u ? (mag != 0u ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}
// float8_e4m3fn byte -> FP32 (integer only; subnormals m * 2^-9 are normal FP32 values; 0x7F / 0xFF => NaN).
__device__ __forceinline__ float mgx_e4m3f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u, s = (b & 0x80u) << 24;
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u | s);
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        uint32_t ex = 118u, mm = m;
        while ((mm & 4u) == 0u) {
            mm <<= 1;
            --ex;
        }
        return __uint_as_float(s | ((ex + 2u) << 23) | ((mm & 3u) << 21));
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}
// Running max of the |BF16| bit patterns of one packed BF16 pair; non-finite (>= 0x7F80) saturates at 0x7F80 (= Inf).
__device__ __forceinline__ uint32_t mgx_absmax_pair(uint32_t acc, uint32_t w) {
    const uint32_t lo = mgx_minu(w & 0x7FFFu, 0x7F80u);
    const uint32_t hi = mgx_minu((w >> 16) & 0x7FFFu, 0x7F80u);
    const uint32_t m  = lo > hi ? lo : hi;
    return acc > m ? acc : m;
}
// s_row = 2^e, e = max(-126, ceil(log2(amax)) - 10) from the |BF16| max bits; 0 (zero row) / qNaN (non-finite row).
// inv_row = 2^-e (normal: e in [-126, 118]) or 0 when the row produces all-zero codes.
__device__ __forceinline__ void mgx_row_scale(uint32_t am16, float* s_row, float* inv_row) {
    if (am16 >= 0x7F80u) {
        *s_row   = __uint_as_float(0x7FC00000u);
        *inv_row = 0.0f;
        return;
    }
    if (am16 == 0u) {
        *s_row   = 0.0f;
        *inv_row = 0.0f;
        return;
    }
    const uint32_t ab = am16 << 16;
    int            e  = int(ab >> 23) - 127 + ((ab & 0x007FFFFFu) != 0u ? 1 : 0) - 10;
    if (e < -126) e = -126;
    *s_row   = __uint_as_float(uint32_t(e + 127) << 23);
    *inv_row = __uint_as_float(uint32_t(127 - e) << 23);
}
// UE4M3 code of a block with |.| max bits `amb` (finite): 0 iff amb == 0, else the smallest normal code 8..126 whose
// value is >= div.rn(amax, 6), clamped to [2^-6, 448]. Integer only (ftz-immune).
__device__ __forceinline__ uint32_t mgx_block_code(uint32_t amb) {
    if (amb == 0u) return 0u;
    const uint32_t vb = __float_as_uint(mgx_div_rn(__uint_as_float(amb), 6.0f));
    if (vb <= 0x3C800000u) return 8u;    // <= 2^-6 (incl. a quotient that underflowed to 0)
    if (vb >= 0x43E00000u) return 126u;  // >= 448
    const uint32_t c = ((vb + 0x000FFFFFu) >> 20) - 960u;
    return c > 126u ? 126u : c;
}
__device__ __forceinline__ float mgx_ue4m3_f32(uint32_t c) { return c == 0u ? 0.0f : __uint_as_float((c + 960u) << 20); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// 8 residuals r[0..7] -> 8 packed E2M1 nibbles of r / s_blk (low nibble = even element); with compute_res,
// r[j] = fma.rn(-q[j], s_blk, r[j]) (exact). live == false (all-zero block, s_blk == 0) => zero codes, r unchanged.
__device__ __forceinline__ uint32_t mgx_quant8(float* r, float s_blk, bool live, bool compute_res) {
    float v[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = live ? mgx_div_rn(r[j], s_blk) : 0.0f;
    uint32_t packed;
    asm("{\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;\n"
        "  mov.b32 %0, {q0, q1, q2, q3};\n"
        "}\n"
        : "=r"(packed)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    if (compute_res && live) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) r[j] = mgx_fma_rn(-mgx_e2m1f((packed >> (4u * j)) & 0xFu), s_blk, r[j]);
    }
    return packed;
}

// T residual E2M1 terms of one 16-element block xs[0..15] (finite, |.| <= 1024; consumed): q[t][0 | 1] = elements
// 0..7 | 8..15, sc[t] = UE4M3 code (0 for an all-zero residual block).
template <uint32_t kTerms>
__device__ __forceinline__ void mgx_quant_block(float (&xs)[16], uint32_t (&q)[kTerms][2], uint32_t (&sc)[kTerms]) {
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t amb = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t a = __float_as_uint(xs[j]) & 0x7FFFFFFFu;
            amb              = amb > a ? amb : a;
        }
        const uint32_t c      = mgx_block_code(amb);
        const float    s_blk  = mgx_ue4m3_f32(c);
        const bool     do_res = (t + 1u < kTerms);
        q[t][0]               = mgx_quant8(&xs[0], s_blk, c != 0u, do_res);
        q[t][1]               = mgx_quant8(&xs[8], s_blk, c != 0u, do_res);
        sc[t]                 = c;
    }
}

// D += A (16 x 64 E2M1, row) * B (64 x 8 E2M1, col) with UE4M3 block-16 scales, FP32 accumulate.
__device__ __forceinline__ void mgx_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa,
                                        uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ void mgx_ldsm4(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}
__device__ __forceinline__ uint2 mgx_lds64(uint32_t saddr) {
    uint2 v;
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(saddr));
    return v;
}
__device__ __forceinline__ uint4 mgx_lds128(uint32_t saddr) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(saddr));
    return v;
}
// 16 B cp.async (L2 only) with zero fill: src_bytes = 0 reads nothing and writes 16 zero bytes.
__device__ __forceinline__ void mgx_cp16(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}
// 4 B cp.async (.ca: L1-cached, the other 7 words of the 32 B scale sector are re-read by the next 7 k-tiles).
__device__ __forceinline__ void mgx_cp4(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void mgx_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int kPending>
__device__ __forceinline__ void mgx_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}
#endif

// =====================================================================================================================
// (A) Quantizer: one CTA per padded row. Thread t owns the 16-element blocks b = t + i * kThreads (i < kBPT); their
// BF16 bits stay in registers between the row-max pass and the quantization pass (ONE DRAM read of x). Lanes
// 4 j .. 4 j + 3 own the 4 blocks of one k-tile, so the k-tile's 4 UE4M3 codes are OR-merged by two xor shuffles
// into one coalesced 32-bit word store. The per-block code (mgx_quant_emit) is shared by every quantizer variant and
// by the fused norm + quant kernels (A'), so they all produce the same scratch bits for the same BF16 row.
// =====================================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Padded row (row >= rows; block-uniform caller branch, no barrier): exact zeros (q = 0, scale words 0, s_row +0).
// Vectorized to 16 B uint4 stores (q is 16 B aligned, q_row % 16 == 0, k % 64 == 0 => exact (kTerms * k) >> 5 uint4s).
template <uint32_t kTerms>
__device__ __forceinline__ void mgx_quant_zero_row(MgxQuantParams p, uint32_t row, uint32_t tid, uint32_t nthr) {
    const uint32_t nq16 = (kTerms * p.k) >> 5;
    const uint32_t nkt  = p.k >> 6;
    const uint32_t slot = mgx_slot(row);
    uint4* const   q16  = reinterpret_cast<uint4*>(p.q + uint64_t(row) * p.q_row);
    const uint4    z4   = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t i = tid; i < nq16; i += nthr) q16[i] = z4;
    for (uint32_t j = tid; j < nkt; j += nthr) {
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) p.s[uint64_t(j) * p.s_kt + t * p.s_term + slot] = 0u;
    }
    if (tid == 0u) p.row_scale[row] = 0.0f;
}

// Packed padded-row CTA (cta_row >= p.rows): zero-fills up to kMgMxf4PadRowsPerCta (32) padded rows in
// [p.dst_row_off + p.rows, p.rows_zero).
template <uint32_t kTerms>
__device__ __forceinline__ void mgx_quant_zero_rows(MgxQuantParams p, uint32_t cta_row, uint32_t tid, uint32_t nthr) {
    const uint32_t first = p.dst_row_off + p.rows + (cta_row - p.rows) * kMgMxf4PadRowsPerCta;
    const uint32_t last  = mgx_minu(first + kMgMxf4PadRowsPerCta, p.rows_zero);
    for (uint32_t r = first; r < last; ++r) mgx_quant_zero_row<kTerms>(p, r, tid, nthr);
}

// |BF16| max bits of one 16-element block held as 8 packed BF16 pairs.
__device__ __forceinline__ uint32_t mgx_absmax_block(uint32_t am, uint4 x0, uint4 x1) {
    am = mgx_absmax_pair(am, x0.x);
    am = mgx_absmax_pair(am, x0.y);
    am = mgx_absmax_pair(am, x0.z);
    am = mgx_absmax_pair(am, x0.w);
    am = mgx_absmax_pair(am, x1.x);
    am = mgx_absmax_pair(am, x1.y);
    am = mgx_absmax_pair(am, x1.z);
    return mgx_absmax_pair(am, x1.w);
}

// Block-wide max of the per-thread |BF16| max bits (red: [kThreads / 32] shared words, written once per kernel).
template <uint32_t kThreads>
__device__ __forceinline__ uint32_t mgx_block_max(uint32_t am, uint32_t* red) {
    am = __reduce_max_sync(0xffffffffu, am);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = am;
    __syncthreads();
    uint32_t rmax = red[0];
#pragma unroll
    for (uint32_t w = 1u; w < kThreads / 32u; ++w) rmax = rmax > red[w] ? rmax : red[w];
    return rmax;
}

// Quantize block b of `row` (BF16 pairs x0 | x1, low half = even element) and store its E2M1 bytes and (lane
// sub == 0) the OR-merged k-tile scale word. EVERY lane of the warp must call it (shuffles); act = b < nblk (4-aligned
// lane groups are all active or all inactive since nblk % 4 == 0); inactive lanes pass zeros and store nothing.
template <uint32_t kTerms>
__device__ __forceinline__ void mgx_quant_emit(MgxQuantParams p, uint8_t* qrow, uint32_t slot, uint32_t b, bool act,
                                               uint4 x0, uint4 x1, bool live, float inv_row, uint32_t sub) {
    const uint32_t wv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float          xs[16];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        xs[2u * j]      = live ? mgx_mul_rn(__uint_as_float(wv[j] << 16), inv_row) : 0.0f;
        xs[2u * j + 1u] = live ? mgx_mul_rn(__uint_as_float(wv[j] & 0xFFFF0000u), inv_row) : 0.0f;
    }
    uint32_t q[kTerms][2];
    uint32_t sc[kTerms];
    mgx_quant_block<kTerms>(xs, q, sc);
    const uint32_t kt = b >> 2;
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t w = (sc[t] & 0xFFu) << (8u * sub);
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        if (act) {
            *reinterpret_cast<uint2*>(qrow + (uint64_t(kt) * kTerms + t) * 32u + (b & 3u) * 8u) =
                make_uint2(q[t][0], q[t][1]);
            if (sub == 0u) p.s[uint64_t(kt) * p.s_kt + t * p.s_term + slot] = w;
        }
    }
}

// Row max -> s_row, then quantize the kBPT register-resident blocks b = tid + i * kThreads and store s_row.
template <uint32_t kTerms, uint32_t kThreads, uint32_t kBPT>
__device__ __forceinline__ void mgx_quant_finish(MgxQuantParams p, uint32_t row, uint32_t am,
                                                 const uint4 (&xr)[kBPT][2], uint32_t* red) {
    const uint32_t rmax    = mgx_block_max<kThreads>(am, red);
    float          s_row   = 0.0f;
    float          inv_row = 0.0f;
    mgx_row_scale(rmax, &s_row, &inv_row);
    const bool     live = rmax != 0u && rmax < 0x7F80u;  // finite, non-zero row
    const uint32_t tid  = threadIdx.x;
    const uint32_t nblk = p.k >> 4;
    const uint32_t slot = mgx_slot(row);
    const uint32_t sub  = tid & 3u;  // == b & 3 (kThreads % 4 == 0)
    uint8_t* const qrow = p.q + uint64_t(row) * p.q_row;
    // Registers only. Every lane runs every iteration (the shuffles need the full warp).
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        mgx_quant_emit<kTerms>(p, qrow, slot, b, b < nblk, xr[i][0], xr[i][1], live, inv_row, sub);
    }
    if (tid == 0u) p.row_scale[row] = s_row;
}
#endif

template <uint32_t kTerms, uint32_t kThreads, uint32_t kBPT>
__launch_bounds__(kThreads, (512u / kThreads) > 0u ? (512u / kThreads) : 1u)
__global__ void mg_nvfp4_mxf4_quant_kernel(MgxQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kThreads % 32u == 0u && kThreads >= 64u && kThreads <= 512u, "whole warps");
    static_assert(kBPT >= 1u && kBPT <= 4u, "<= 4 register-resident blocks per thread");
    __shared__ uint32_t red[kThreads / 32u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lrow = blockIdx.x;
    const uint32_t nblk = p.k >> 4;  // multiple of 4
    if (lrow >= p.rows) {
        mgx_quant_zero_rows<kTerms>(p, lrow, tid, kThreads);  // padded rows: block-uniform branch, no barrier below
        return;
    }

    // Pass 1 (the only DRAM read): load the owned blocks, |x| max on the BF16 bit patterns.
    const uint16_t* const xrow = p.x + uint64_t(lrow) * p.ldx;
    uint4                 xr[kBPT][2];
    uint32_t              am = 0u;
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
        am = mgx_absmax_block(am, xr[i][0], xr[i][1]);
    }
    // Pass 2 (registers only).
    mgx_quant_finish<kTerms, kThreads, kBPT>(p, p.dst_row_off + lrow, am, xr, red);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();  // unreachable: the host dispatch is gated on mg_nvfp4_prefill_mxf4_device_ok() (sm_120+)
#endif
#endif
}

// Wide rows (kMgMxf4MaxRegK < k <= kMgMxf4MaxK): 256 threads loop over the row. Pass 1 reads x with default caching
// (one row is <= 96 KiB, so the pass-2 re-read of a resident CTA's row hits L2), pass 2 re-reads each block
// (evict-first) and quantizes it with the shared per-block code => the same scratch bits a register-resident variant
// would write. Register-light (no row in registers): no spill risk at any k.
template <uint32_t kTerms>
__launch_bounds__(256u, 2u)
__global__ void mg_nvfp4_mxf4_quant_wide_kernel(MgxQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    constexpr uint32_t  kThreads = 256u;
    __shared__ uint32_t red[kThreads / 32u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lrow = blockIdx.x;
    const uint32_t nblk = p.k >> 4;  // multiple of 4
    if (lrow >= p.rows) {
        mgx_quant_zero_rows<kTerms>(p, lrow, tid, kThreads);
        return;
    }
    const uint16_t* const xrow = p.x + uint64_t(lrow) * p.ldx;
    uint32_t              am   = 0u;
    for (uint32_t b = tid; b < nblk; b += kThreads) {
        const uint4 x0 = *reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u + 8u);
        am             = mgx_absmax_block(am, x0, x1);
    }
    const uint32_t rmax    = mgx_block_max<kThreads>(am, red);
    float          s_row   = 0.0f;
    float          inv_row = 0.0f;
    mgx_row_scale(rmax, &s_row, &inv_row);
    const bool     live    = rmax != 0u && rmax < 0x7F80u;
    const uint32_t dst_row = p.dst_row_off + lrow;
    const uint32_t slot    = mgx_slot(dst_row);
    const uint32_t sub     = tid & 3u;
    uint8_t* const qrow    = p.q + uint64_t(dst_row) * p.q_row;
    // Uniform trip count (nblk is block-uniform): every lane runs every iteration (shuffles).
    for (uint32_t b0 = 0u; b0 < nblk; b0 += kThreads) {
        const uint32_t b   = b0 + tid;
        const bool     act = b < nblk;
        uint4          x0  = make_uint4(0u, 0u, 0u, 0u);
        uint4          x1  = make_uint4(0u, 0u, 0u, 0u);
        if (act) {
            x0 = __ldcs(reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u));
            x1 = __ldcs(reinterpret_cast<const uint4*>(xrow + uint64_t(b) * 16u + 8u));
        }
        mgx_quant_emit<kTerms>(p, qrow, slot, b, act, x0, x1, live, inv_row, sub);
    }
    if (tid == 0u) p.row_scale[dst_row] = s_row;
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();  // unreachable: the host dispatch is gated on mg_nvfp4_prefill_mxf4_device_ok() (sm_120+)
#endif
#endif
}

// =====================================================================================================================
// (A') Fused norm + quant: 256 threads per padded row, the row staged in SMEM (FP32), RMS statistics in EXACTLY the
// order / rounding of mg_exact.cu (row_sumsq + block_sum256 + rms_inv + norm_apply), the normalised value rounded to
// BF16 (RNE) and handed to the shared quantizer code in registers (thread t owns blocks t, t + 256).
// =====================================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// == mg_exact.cu row_sumsq + block_sum256 (256 threads): thread t accumulates xs[t], xs[t + 256], ... with fma.rn,
// warp xor butterfly 16, 8, 4, 2, 1 (add.rn), warp partials 0..7 summed in order. Identical bits in every thread;
// `red` [8] is safe for back-to-back calls (barrier before the write).
__device__ __forceinline__ float mgx_row_sumsq256(const float* xs, uint32_t dim, float* red) {
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += kMgMxf4NormThreads) acc = mgx_fma_rn(xs[i], xs[i], acc);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc = mgx_add_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < kMgMxf4NormThreads / 32u; ++i) s = mgx_add_rn(s, red[i]);
    return s;
}
// == mg_exact.cu rms_inv: 1 / sqrt(ss / dim + eps), every step correctly rounded.
__device__ __forceinline__ float mgx_rms_inv(float ss, uint32_t dim, float eps) {
    return mgx_div_rn(1.0f, mgx_sqrt_rn(mgx_add_rn(mgx_div_rn(ss, float(dim)), eps)));
}
// == mg_exact.cu norm_apply modes 1 (standard: * w) / 2 (centered: * (1 + w)).
__device__ __forceinline__ float mgx_norm_apply(float x, float inv, uint32_t w_bits, bool centered) {
    const float y  = mgx_mul_rn(x, inv);
    const float wf = mgx_bf2f(w_bits);
    return mgx_mul_rn(y, centered ? mgx_add_rn(1.0f, wf) : wf);
}

// 8 consecutive BF16 elements (one uint4, low half = even element) -> SMEM FP32.
__device__ __forceinline__ void mgx_stage_block(float* xs, uint4 v) {
    const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        reinterpret_cast<float2*>(xs)[j] =
            make_float2(__uint_as_float(wv[j] << 16), __uint_as_float(wv[j] & 0xFFFF0000u));
    }
}
// One packed BF16 pair of h += bf16(centered_norm(o)); the new h is also written back to xs[0..1].
__device__ __forceinline__ uint32_t mgx_res_pair(float* xs, const uint16_t* __restrict__ w, float inv, uint32_t h) {
    const float2   o  = *reinterpret_cast<const float2*>(xs);
    const float    n0 = mgx_bf2f(mgx_f2bf(mgx_norm_apply(o.x, inv, __ldg(w), true)));
    const float    n1 = mgx_bf2f(mgx_f2bf(mgx_norm_apply(o.y, inv, __ldg(w + 1), true)));
    const uint32_t h0 = mgx_f2bf(mgx_add_rn(__uint_as_float(h << 16), n0));
    const uint32_t h1 = mgx_f2bf(mgx_add_rn(__uint_as_float(h & 0xFFFF0000u), n1));
    *reinterpret_cast<float2*>(xs) = make_float2(mgx_bf2f(h0), mgx_bf2f(h1));
    return h0 | (h1 << 16);
}
__device__ __forceinline__ uint4 mgx_res_block(float* xs, const uint16_t* __restrict__ w, float inv, uint4 h) {
    const uint32_t x = mgx_res_pair(xs, w, inv, h.x);
    const uint32_t y = mgx_res_pair(xs + 2, w + 2, inv, h.y);
    const uint32_t z = mgx_res_pair(xs + 4, w + 4, inv, h.z);
    const uint32_t u = mgx_res_pair(xs + 6, w + 6, inv, h.w);
    return make_uint4(x, y, z, u);
}

// The kBPT owned blocks b = tid + i * 256 of the normalised row: y = bf16(norm(xs)), packed as the BF16 row in memory
// (low half = even element) into xr, optional BF16 copy to xo_row, returns the running |y| max bits. SMEM reads are
// float4 (16 B aligned rows); w goes through the read-only path (any 2-byte alignment).
template <uint32_t kBPT>
__device__ __forceinline__ uint32_t mgx_norm_blocks(const float* xs, const uint16_t* __restrict__ w, float inv,
                                                    bool centered, uint32_t nblk, uint16_t* xo_row,
                                                    uint4 (&xr)[kBPT][2]) {
    uint32_t am = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = threadIdx.x + i * kMgMxf4NormThreads;
        if (b < nblk) {
            uint32_t pk[8];
#pragma unroll
            for (uint32_t qd = 0u; qd < 4u; ++qd) {
                const float4   v  = reinterpret_cast<const float4*>(xs)[b * 4u + qd];
                const uint32_t e  = b * 16u + qd * 4u;
                const uint32_t y0 = mgx_f2bf(mgx_norm_apply(v.x, inv, __ldg(w + e), centered));
                const uint32_t y1 = mgx_f2bf(mgx_norm_apply(v.y, inv, __ldg(w + e + 1u), centered));
                const uint32_t y2 = mgx_f2bf(mgx_norm_apply(v.z, inv, __ldg(w + e + 2u), centered));
                const uint32_t y3 = mgx_f2bf(mgx_norm_apply(v.w, inv, __ldg(w + e + 3u), centered));
                pk[2u * qd]       = y0 | (y1 << 16);
                pk[2u * qd + 1u]  = y2 | (y3 << 16);
            }
            xr[i][0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            xr[i][1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
            if (xo_row != nullptr) {
                uint4* const dst = reinterpret_cast<uint4*>(xo_row + uint64_t(b) * 16u);
                dst[0]           = xr[i][0];
                dst[1]           = xr[i][1];
            }
        } else {
            xr[i][0] = make_uint4(0u, 0u, 0u, 0u);
            xr[i][1] = make_uint4(0u, 0u, 0u, 0u);
        }
        am = mgx_absmax_block(am, xr[i][0], xr[i][1]);
    }
    return am;
}
#endif

// RMSNorm (standard / centered) of x (BF16, or F32 rounded to BF16 first) -> BF16 -> MXF4 rows.
// == mg_rmsnorm_kernel (mg_exact.cu) + mg_nvfp4_mxf4_quant_kernel, bitwise.
template <uint32_t kTerms, uint32_t kBPT>
__launch_bounds__(kMgMxf4NormThreads, 2u)
__global__ void mg_nvfp4_mxf4_norm_quant_kernel(MgxNormQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kBPT == 1u || kBPT == 2u, "kMgMxf4MaxNormK / 16 <= 2 x 256 blocks");
    static_assert(kMgMxf4MaxNormK <= 2u * 16u * kMgMxf4NormThreads, "two blocks per thread cover the row");
    constexpr uint32_t kThreads = kMgMxf4NormThreads;
    __shared__ __align__(16) float xs[kMgMxf4MaxNormK];
    __shared__ float               red[kThreads / 32u];
    __shared__ uint32_t            redm[kThreads / 32u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t row  = blockIdx.x;
    const uint32_t dim  = p.q.k;
    const uint32_t nblk = dim >> 4;
    if (row >= p.q.rows) {
        mgx_quant_zero_rows<kTerms>(p.q, row, tid, kThreads);  // block-uniform, before any barrier
        return;
    }
    const uint64_t base = uint64_t(row) * dim;
    if (p.x_f32 != 0u) {
        const float* const xf = static_cast<const float*>(p.x) + base;  // rounded to BF16 first
        for (uint32_t i = tid; i < dim; i += kThreads) xs[i] = mgx_bf2f(mgx_f2bf(xf[i]));
    } else {
        const uint16_t* const xb = static_cast<const uint16_t*>(p.x) + base;
        for (uint32_t i = tid; i < dim; i += kThreads) xs[i] = mgx_bf2f(xb[i]);
    }
    __syncthreads();
    const float    inv = mgx_rms_inv(mgx_row_sumsq256(xs, dim, red), dim, p.eps);
    uint4          xr[kBPT][2];
    const uint32_t am =
        mgx_norm_blocks<kBPT>(xs, p.w, inv, p.centered != 0u, nblk, p.x_out != nullptr ? p.x_out + base : nullptr, xr);
    mgx_quant_finish<kTerms, kThreads, kBPT>(p.q, row, am, xr, redm);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();  // unreachable: the host dispatch is gated on mg_nvfp4_prefill_mxf4_device_ok() (sm_120+)
#endif
#endif
}

// h = bf16(h + bf16(CenteredRMSNorm(o, post_w, post_eps))); y = bf16(next norm of h); MXF4 rows of y.
// == mg_rmsnorm_res_add_kernel (mg_exact.cu, with next_w) + mg_nvfp4_mxf4_quant_kernel, bitwise.
// kVec (BF16 o, o and h 16 B aligned): each thread loads all its o and h blocks as uint4 up front (every load in flight
// at once) instead of two serial 16-bit loops. SMEM contents, reduction order and every output bit are unchanged.
template <uint32_t kTerms, uint32_t kBPT, bool kVec>
__launch_bounds__(kMgMxf4NormThreads, 2u)
__global__ void mg_nvfp4_mxf4_res_norm_quant_kernel(MgxNormQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kBPT == 1u || kBPT == 2u, "kMgMxf4MaxNormK / 16 <= 2 x 256 blocks");
    constexpr uint32_t kThreads = kMgMxf4NormThreads;
    __shared__ __align__(16) float xs[kMgMxf4MaxNormK];
    __shared__ float               red[kThreads / 32u];
    __shared__ uint32_t            redm[kThreads / 32u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t row  = blockIdx.x;
    const uint32_t dim  = p.q.k;
    const uint32_t nblk = dim >> 4;
    if (row >= p.q.rows) {
        mgx_quant_zero_rows<kTerms>(p.q, row, tid, kThreads);  // never touches h / x_out
        return;
    }
    const uint64_t base = uint64_t(row) * dim;
    if constexpr (kVec) {
        const uint16_t* const orow = static_cast<const uint16_t*>(p.x) + base;
        uint16_t* const       hrow = p.h + base;
        uint4                 ov[kBPT][2];
        uint4                 hv[kBPT][2];
#pragma unroll
        for (uint32_t i = 0u; i < kBPT; ++i) {
            const uint32_t b = tid + i * kThreads;
            if (b < nblk) {
                ov[i][0] = __ldcs(reinterpret_cast<const uint4*>(orow + uint64_t(b) * 16u));
                ov[i][1] = __ldcs(reinterpret_cast<const uint4*>(orow + uint64_t(b) * 16u + 8u));
                hv[i][0] = *reinterpret_cast<const uint4*>(hrow + uint64_t(b) * 16u);
                hv[i][1] = *reinterpret_cast<const uint4*>(hrow + uint64_t(b) * 16u + 8u);
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < kBPT; ++i) {
            const uint32_t b = tid + i * kThreads;
            if (b < nblk) {
                mgx_stage_block(xs + b * 16u, ov[i][0]);
                mgx_stage_block(xs + b * 16u + 8u, ov[i][1]);
            }
        }
        __syncthreads();
        const float inv = mgx_rms_inv(mgx_row_sumsq256(xs, dim, red), dim, p.eps);
        // Each thread reads back only the xs elements it staged itself, so no barrier is needed before the update.
#pragma unroll
        for (uint32_t i = 0u; i < kBPT; ++i) {
            const uint32_t b = tid + i * kThreads;
            if (b < nblk) {
                const uint4 h0 = mgx_res_block(xs + b * 16u, p.w + b * 16u, inv, hv[i][0]);
                const uint4 h1 = mgx_res_block(xs + b * 16u + 8u, p.w + b * 16u + 8u, inv, hv[i][1]);
                *reinterpret_cast<uint4*>(hrow + uint64_t(b) * 16u)      = h0;
                *reinterpret_cast<uint4*>(hrow + uint64_t(b) * 16u + 8u) = h1;
            }
        }
    } else {
        if (p.x_f32 != 0u) {
            const float* const xf = static_cast<const float*>(p.x) + base;  // FP32 read as-is (== the exact launcher)
            for (uint32_t i = tid; i < dim; i += kThreads) xs[i] = xf[i];
        } else {
            const uint16_t* const xb = static_cast<const uint16_t*>(p.x) + base;
            for (uint32_t i = tid; i < dim; i += kThreads) xs[i] = mgx_bf2f(xb[i]);
        }
        __syncthreads();
        const float inv = mgx_rms_inv(mgx_row_sumsq256(xs, dim, red), dim, p.eps);
        // Thread t owns i = t + 256 j: reads xs[i] and h[i], then overwrites xs[i] with the new BF16 h.
        uint16_t* const hrow = p.h + base;
        for (uint32_t i = tid; i < dim; i += kThreads) {
            const float    n  = mgx_bf2f(mgx_f2bf(mgx_norm_apply(xs[i], inv, __ldg(p.w + i), true)));
            const uint32_t hb = mgx_f2bf(mgx_add_rn(mgx_bf2f(hrow[i]), n));
            hrow[i]           = static_cast<uint16_t>(hb);
            xs[i]             = mgx_bf2f(hb);
        }
    }
    __syncthreads();
    const float    inv2 = mgx_rms_inv(mgx_row_sumsq256(xs, dim, red), dim, p.next_eps);
    uint4          xr[kBPT][2];
    const uint32_t am   = mgx_norm_blocks<kBPT>(xs, p.next_w, inv2, p.centered != 0u, nblk,
                                                p.x_out != nullptr ? p.x_out + base : nullptr, xr);
    mgx_quant_finish<kTerms, kThreads, kBPT>(p.q, row, am, xr, redm);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();  // unreachable: the host dispatch is gated on mg_nvfp4_prefill_mxf4_device_ok() (sm_120+)
#endif
#endif
}

// Round 3 zero-SMEM register-direct res_norm_quant (BF16 o, 16 B aligned o & h, !strict prefill rows > 64):
// eliminates xs[8192] (32 KiB SMEM -> 96 B SMEM), keeps rv[kBPT][2] in registers across all 3 passes, and reduces
// sumsq / amax via warp shuffles + 8-warp SMEM partials (3 barriers total, STACK:0 LOCAL:0).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ float mgx_u4_sumsq(uint4 v, float acc) {
    const float f0 = __uint_as_float(v.x << 16);
    const float f1 = __uint_as_float(v.x & 0xFFFF0000u);
    const float f2 = __uint_as_float(v.y << 16);
    const float f3 = __uint_as_float(v.y & 0xFFFF0000u);
    const float f4 = __uint_as_float(v.z << 16);
    const float f5 = __uint_as_float(v.z & 0xFFFF0000u);
    const float f6 = __uint_as_float(v.w << 16);
    const float f7 = __uint_as_float(v.w & 0xFFFF0000u);
    acc            = mgx_fma_rn(f0, f0, acc);
    acc            = mgx_fma_rn(f1, f1, acc);
    acc            = mgx_fma_rn(f2, f2, acc);
    acc            = mgx_fma_rn(f3, f3, acc);
    acc            = mgx_fma_rn(f4, f4, acc);
    acc            = mgx_fma_rn(f5, f5, acc);
    acc            = mgx_fma_rn(f6, f6, acc);
    return mgx_fma_rn(f7, f7, acc);
}
__device__ __forceinline__ float mgx_block_sum256(float acc, float* red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc = mgx_add_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < kMgMxf4NormThreads / 32u; ++i) s = mgx_add_rn(s, red[i]);
    return s;
}
__device__ __forceinline__ uint32_t mgx_res_pair_reg(uint32_t o, uint32_t h, const uint16_t* __restrict__ w, float inv,
                                                     float* ss2) {
    const float    n0 = mgx_bf2f(mgx_f2bf(mgx_norm_apply(__uint_as_float(o << 16), inv, __ldg(w), true)));
    const float    n1 = mgx_bf2f(mgx_f2bf(mgx_norm_apply(__uint_as_float(o & 0xFFFF0000u), inv, __ldg(w + 1), true)));
    const uint32_t h0 = mgx_f2bf(mgx_add_rn(__uint_as_float(h << 16), n0));
    const uint32_t h1 = mgx_f2bf(mgx_add_rn(__uint_as_float(h & 0xFFFF0000u), n1));
    const float    f0 = mgx_bf2f(h0);
    const float    f1 = mgx_bf2f(h1);
    *ss2              = mgx_fma_rn(f0, f0, *ss2);
    *ss2              = mgx_fma_rn(f1, f1, *ss2);
    return h0 | (h1 << 16);
}
__device__ __forceinline__ uint4 mgx_res_u4_reg(uint4 o, uint4 h, const uint16_t* __restrict__ w, float inv,
                                                float* ss2) {
    const uint32_t x = mgx_res_pair_reg(o.x, h.x, w, inv, ss2);
    const uint32_t y = mgx_res_pair_reg(o.y, h.y, w + 2, inv, ss2);
    const uint32_t z = mgx_res_pair_reg(o.z, h.z, w + 4, inv, ss2);
    const uint32_t u = mgx_res_pair_reg(o.w, h.w, w + 6, inv, ss2);
    return make_uint4(x, y, z, u);
}
__device__ __forceinline__ uint32_t mgx_norm_pair_reg(uint32_t h, const uint16_t* __restrict__ w, float inv,
                                                      bool centered) {
    const uint32_t y0 = mgx_f2bf(mgx_norm_apply(__uint_as_float(h << 16), inv, __ldg(w), centered));
    const uint32_t y1 = mgx_f2bf(mgx_norm_apply(__uint_as_float(h & 0xFFFF0000u), inv, __ldg(w + 1), centered));
    return y0 | (y1 << 16);
}
__device__ __forceinline__ uint4 mgx_norm_u4_reg(uint4 h, const uint16_t* __restrict__ w, float inv, bool centered) {
    const uint32_t x = mgx_norm_pair_reg(h.x, w, inv, centered);
    const uint32_t y = mgx_norm_pair_reg(h.y, w + 2, inv, centered);
    const uint32_t z = mgx_norm_pair_reg(h.z, w + 4, inv, centered);
    const uint32_t u = mgx_norm_pair_reg(h.w, w + 6, inv, centered);
    return make_uint4(x, y, z, u);
}
#endif

template <uint32_t kTerms, uint32_t kBPT>
__launch_bounds__(kMgMxf4NormThreads, 2u)
__global__ void mg_nvfp4_mxf4_res_norm_quant_reg_kernel(MgxNormQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kBPT == 1u || kBPT == 2u, "kMgMxf4MaxNormK / 16 <= 2 x 256 blocks");
    constexpr uint32_t  kThreads = kMgMxf4NormThreads;
    __shared__ float    red1[kThreads / 32u];
    __shared__ float    red2[kThreads / 32u];
    __shared__ uint32_t redm[kThreads / 32u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t row  = blockIdx.x;
    const uint32_t dim  = p.q.k;
    const uint32_t nblk = dim >> 4;
    if (row >= p.q.rows) {
        mgx_quant_zero_rows<kTerms>(p.q, row, tid, kThreads);  // never touches h / x_out
        return;
    }
    const uint64_t        base = uint64_t(row) * dim;
    const uint16_t* const orow = static_cast<const uint16_t*>(p.x) + base;
    uint16_t* const       hrow = p.h + base;
    uint4                 rv[kBPT][2];
    float                 ss1 = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            rv[i][0] = __ldcs(reinterpret_cast<const uint4*>(orow + uint64_t(b) * 16u));
            rv[i][1] = __ldcs(reinterpret_cast<const uint4*>(orow + uint64_t(b) * 16u + 8u));
            ss1      = mgx_u4_sumsq(rv[i][0], ss1);
            ss1      = mgx_u4_sumsq(rv[i][1], ss1);
        } else {
            rv[i][0] = make_uint4(0u, 0u, 0u, 0u);
            rv[i][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const float inv1 = mgx_rms_inv(mgx_block_sum256(ss1, red1), dim, p.eps);

    uint4 hv[kBPT][2];
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            hv[i][0] = *reinterpret_cast<const uint4*>(hrow + uint64_t(b) * 16u);
            hv[i][1] = *reinterpret_cast<const uint4*>(hrow + uint64_t(b) * 16u + 8u);
        } else {
            hv[i][0] = make_uint4(0u, 0u, 0u, 0u);
            hv[i][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    float ss2 = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            const uint4 h0 = mgx_res_u4_reg(rv[i][0], hv[i][0], p.w + b * 16u, inv1, &ss2);
            const uint4 h1 = mgx_res_u4_reg(rv[i][1], hv[i][1], p.w + b * 16u + 8u, inv1, &ss2);
            *reinterpret_cast<uint4*>(hrow + uint64_t(b) * 16u)      = h0;
            *reinterpret_cast<uint4*>(hrow + uint64_t(b) * 16u + 8u) = h1;
            rv[i][0]                                                 = h0;
            rv[i][1]                                                 = h1;
        }
    }
    const float inv2 = mgx_rms_inv(mgx_block_sum256(ss2, red2), dim, p.next_eps);

    uint16_t* const xo_row   = p.x_out != nullptr ? p.x_out + base : nullptr;
    const bool      centered = p.centered != 0u;
    uint32_t        am       = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            rv[i][0] = mgx_norm_u4_reg(rv[i][0], p.next_w + b * 16u, inv2, centered);
            rv[i][1] = mgx_norm_u4_reg(rv[i][1], p.next_w + b * 16u + 8u, inv2, centered);
            if (xo_row != nullptr) {
                *reinterpret_cast<uint4*>(xo_row + uint64_t(b) * 16u)      = rv[i][0];
                *reinterpret_cast<uint4*>(xo_row + uint64_t(b) * 16u + 8u) = rv[i][1];
            }
        } else {
            rv[i][0] = make_uint4(0u, 0u, 0u, 0u);
            rv[i][1] = make_uint4(0u, 0u, 0u, 0u);
        }
        am = mgx_absmax_block(am, rv[i][0], rv[i][1]);
    }
    mgx_quant_finish<kTerms, kThreads, kBPT>(p.q, row, am, rv, redm);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();  // unreachable: the host dispatch is gated on mg_nvfp4_prefill_mxf4_device_ok() (sm_120+)
#endif
#endif
}

// =====================================================================================================================
// (A'') Fused elementwise gate + quant: the (A) register-resident quantizer with the BF16 row produced in registers
// from TWO inputs. Per element EXACTLY mg_exact.cu (sigmoid_exact + mg_swiglu_kernel / mg_attn_gate_kernel):
//   sig(g) = div.rn(1, add.rn(1, expf(-g)));  SwiGLU v = f2bf(mul.rn(mul.rn(g, sig(g)), u));  gate v = f2bf(mul.rn(a,
//   sig(g))). The values are then handed to mgx_quant_finish (the same code as mg_nvfp4_mxf4_quant_kernel) => the same
//   scratch bits as mg_swiglu_exact / mg_attn_gate_exact + mg_nvfp4_prefill_mxf4_quant_rows.
// In place (out == a or b): thread t reads ALL its blocks of both inputs before it writes any of them, and no other
// thread touches those elements => safe (plain coherent ld.global.cs loads, no __restrict__ / .nc).
// =====================================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// == mg_exact.cu sigmoid_exact (the sign flip of -g as a bit XOR: exact, NaN-agnostic — == mg_decode_fused_mma.cu
// w4f_swiglu, exhaustively verified against mg_swiglu_exact).
__device__ __forceinline__ float mgx_sigmoid_exact(float g) {
    const float e = __nv_expf(__uint_as_float(__float_as_uint(g) ^ 0x80000000u));
    return mgx_div_rn(1.0f, mgx_add_rn(1.0f, e));
}
// One element -> BF16 bits (low 16).
template <uint32_t kOp>
__device__ __forceinline__ uint32_t mgx_glu1(float a, float b) {
    const float s = mgx_sigmoid_exact(kOp == kGluSwiglu ? a : b);
    const float v = kOp == kGluSwiglu ? mgx_mul_rn(mgx_mul_rn(a, s), b) : mgx_mul_rn(a, s);
    return mgx_f2bf(v);
}
// One packed BF16 pair of each input (low half = even element) -> packed BF16 pair of v.
template <uint32_t kOp>
__device__ __forceinline__ uint32_t mgx_glu_pair(uint32_t wa, uint32_t wb) {
    const uint32_t lo = mgx_glu1<kOp>(__uint_as_float(wa << 16), __uint_as_float(wb << 16));
    const uint32_t hi = mgx_glu1<kOp>(__uint_as_float(wa & 0xFFFF0000u), __uint_as_float(wb & 0xFFFF0000u));
    return lo | (hi << 16);
}
template <uint32_t kOp>
__device__ __forceinline__ uint4 mgx_glu_vec(uint4 a, uint4 b) {
    return make_uint4(mgx_glu_pair<kOp>(a.x, b.x), mgx_glu_pair<kOp>(a.y, b.y), mgx_glu_pair<kOp>(a.z, b.z),
                      mgx_glu_pair<kOp>(a.w, b.w));
}
#endif

template <uint32_t kOp, uint32_t kTerms, uint32_t kThreads, uint32_t kBPT>
__launch_bounds__(kThreads, (512u / kThreads) > 0u ? (512u / kThreads) : 1u)
__global__ void mg_nvfp4_mxf4_glu_quant_kernel(MgxGluQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kOp == kGluSwiglu || kOp == kGluAttnGate, "SwiGLU or attention gate");
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kThreads % 32u == 0u && kThreads >= 64u && kThreads <= 512u, "whole warps");
    static_assert(kBPT >= 1u && kBPT <= 4u, "<= 4 register-resident blocks per thread");
    __shared__ uint32_t red[kThreads / 32u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t row  = blockIdx.x;
    const uint32_t nblk = p.q.k >> 4;  // multiple of 4
    if (row >= p.q.rows) {
        mgx_quant_zero_rows<kTerms>(p.q, row, tid, kThreads);  // padded rows: never touches out; no barrier below
        return;
    }

    // Pass 1 (the only DRAM read): every owned block of both inputs in flight before any arithmetic / store.
    const uint64_t        base = uint64_t(row) * p.q.k;
    const uint16_t* const arow = p.a + base;
    const uint16_t* const brow = p.b + base;
    uint4                 xr[kBPT][2];
    uint4                 yr[kBPT][2];
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            xr[i][0] = __ldcs(reinterpret_cast<const uint4*>(arow + uint64_t(b) * 16u));
            xr[i][1] = __ldcs(reinterpret_cast<const uint4*>(arow + uint64_t(b) * 16u + 8u));
            yr[i][0] = __ldcs(reinterpret_cast<const uint4*>(brow + uint64_t(b) * 16u));
            yr[i][1] = __ldcs(reinterpret_cast<const uint4*>(brow + uint64_t(b) * 16u + 8u));
        } else {
            xr[i][0] = make_uint4(0u, 0u, 0u, 0u);
            xr[i][1] = make_uint4(0u, 0u, 0u, 0u);
            yr[i][0] = make_uint4(0u, 0u, 0u, 0u);
            yr[i][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    // Pass 2 (registers): v = BF16 gate value, optional BF16 copy, running |v| max bits.
    uint16_t* const orow = p.out != nullptr ? p.out + base : nullptr;
    uint32_t        am   = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kThreads;
        if (b < nblk) {
            xr[i][0] = mgx_glu_vec<kOp>(xr[i][0], yr[i][0]);
            xr[i][1] = mgx_glu_vec<kOp>(xr[i][1], yr[i][1]);
            if (orow != nullptr) {
                uint4* const dst = reinterpret_cast<uint4*>(orow + uint64_t(b) * 16u);
                dst[0]           = xr[i][0];
                dst[1]           = xr[i][1];
            }
        }
        am = mgx_absmax_block(am, xr[i][0], xr[i][1]);
    }
    // Pass 3 (registers only): the shared (A) row scale + per-block code.
    mgx_quant_finish<kTerms, kThreads, kBPT>(p.q, row, am, xr, red);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();  // unreachable: the host dispatch is gated on mg_nvfp4_prefill_mxf4_device_ok() (sm_120+)
#endif
#endif
}

// =====================================================================================================================
// (B) GEMM: kWM (M) x 4 (N) warps, warp tile (16 kMT) rows x 32 cols (kMT x m16, 4 x n8) = 16 kMT FP32 accumulators
// per thread. kStages-deep cp.async ring, one commit group per k-tile slot (empty groups keep the count uniform), ONE
// barrier per k-tile: iteration kt waits for group kt, the barrier publishes stage kt % kStages and retires every
// warp's reads of stage (kt - 1) % kStages, which is then refilled with k-tile kt + kStages - 1. Per k-tile and warp:
// 2 ldmatrix.x4 (B, 4 subtiles) + 1 ld.shared.v4 (B scales) once, then per term 1 ld.shared.v4 / .v2 (A scales of
// all kMT m16 tiles) and per (m16, term) 1 ldmatrix.x4 (A) + 4 MMAs into the SAME accumulators.
// =====================================================================================================================
template <uint32_t kTileCfg, uint32_t kTerms, bool kF32, uint32_t kGKt = 1u>
__launch_bounds__(Tile<kTileCfg>::kThreads, Tile<kTileCfg>::kMinCtas)
__global__ void mg_nvfp4_mxf4_gemm_kernel(MgxGemmParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using TC = Tile<kTileCfg>;
    using SM = Smem<kTileCfg, kTerms, kGKt>;
    constexpr uint32_t kThreads = TC::kThreads;
    constexpr uint32_t kBM      = TC::kBM;
    constexpr uint32_t kMT      = TC::kMT;
    constexpr uint32_t kSAW     = TC::kSAW;
    constexpr uint32_t kStages  = SM::kStages;
    constexpr uint32_t kAQc     = kTerms * kBM * 2u;  // 16 B A E2M1 chunks / sub-stage
    constexpr uint32_t kAQi     = (kAQc + kThreads - 1u) / kThreads;
    constexpr uint32_t kASc     = kTerms * kSAW / 4u;  // 16 B A scale chunks / sub-stage
    constexpr uint32_t kBQi     = (kBN * 2u) / kThreads;  // 16 B B E2M1 chunks / thread
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kGKt == 1u || kGKt == 2u, "1 or 2 k-tiles per stage");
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
    const uint32_t group_m   = mgx_minu(num_m - first_m, kGroupM);
    const uint32_t in_group  = pid - group_id * per_group;
    const uint32_t m0        = (first_m + in_group % group_m) * kBM;  // m0 < rows, m0 + kBM <= rows_padded
    const uint32_t c0        = (in_group / group_m) * kBN;            // weight row base

    const uint32_t nk  = p.k >> 6;
    const uint32_t nst = (kGKt == 2u) ? (nk >> 1) : nk;
    const uint64_t kh  = p.k >> 1;  // weight E2M1 bytes per row
    const uint64_t kb  = p.k >> 4;  // block-scale bytes per weight row (% 4 == 0)

    // ---- cp.async producers. A rows m0 .. m0 + kBM - 1 < rows_padded always exist (zero-padded by the quantizer).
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
    const uint32_t       ma     = m0 & ~63u;
    const bool           as_on  = tid < kASc;
    const uint32_t       as_t   = as_on ? tid / (kSAW / 4u) : 0u;
    const uint32_t       as_j   = as_on ? tid % (kSAW / 4u) : 0u;
    const uint8_t* const as_src = p.as + as_t * p.as_term + uint64_t(ma + 4u * as_j) * 4u;
    const uint32_t       as_dst = SM::kASOff + as_t * (kSAW * 4u) + as_j * 16u;
    const uint64_t       as_kt  = p.as_kt;

    const uint8_t* bq_src[kBQi];
    uint32_t       bq_dst[kBQi];
    uint32_t       bq_bytes[kBQi];
#pragma unroll
    for (uint32_t i = 0u; i < kBQi; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        const uint32_t br   = idx >> 1;
        const uint32_t half = idx & 1u;
        const uint32_t grow = c0 + br;
        const bool     ok   = grow < p.n;
        bq_src[i]           = p.w + (ok ? uint64_t(grow) * kh : 0u) + half * 16u;
        bq_dst[i]           = SM::kBQOff + br * 32u + ((half ^ ((br >> 2) & 1u)) << 4);
        bq_bytes[i]         = ok ? 16u : 0u;
    }
    const bool           bs_on    = tid < kBN;
    const uint32_t       bs_br    = tid & (kBN - 1u);
    const uint32_t       bs_grow  = c0 + bs_br;
    const bool           bs_ok    = bs_grow < p.n;
    const uint32_t       bs_slot  = (bs_br & 7u) * 16u + ((bs_br >> 3) & 3u) + (bs_br >> 5) * 4u;
    const uint8_t* const bs_src   = p.sb + (bs_ok ? uint64_t(bs_grow) * kb : 0u);
    const uint32_t       bs_dst   = SM::kBSOff + bs_slot * 4u;
    const uint32_t       bs_bytes = bs_ok ? 4u : 0u;

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    auto issue_sub = [=](uint32_t kt, uint32_t sb) {
        const uint64_t ko = uint64_t(kt) * 32u;
        const uint64_t ka = uint64_t(kt) * (kTerms * 32u);
#pragma unroll
        for (uint32_t i = 0u; i < kAQi; ++i) {
            if (aq_on[i]) mgx_cp16(sb + aq_dst[i], aq_src[i] + ka, 16u);
        }
        if (as_on) mgx_cp16(sb + as_dst, as_src + uint64_t(kt) * as_kt, 16u);
#pragma unroll
        for (uint32_t i = 0u; i < kBQi; ++i) mgx_cp16(sb + bq_dst[i], bq_src[i] + ko, bq_bytes[i]);
        if (bs_on) mgx_cp4(sb + bs_dst, bs_src + uint64_t(kt) * 4u, bs_bytes);
    };
    auto issue = [=](uint32_t st_idx, uint32_t stage) {
        const uint32_t sb = s_base + stage * SM::kStage;
#pragma unroll
        for (uint32_t g = 0u; g < kGKt; ++g) issue_sub(st_idx * kGKt + g, sb + g * SM::kSubStage);
    };

    const uint32_t q8  = lane >> 3;
    const uint32_t r8  = lane & 7u;
    const uint32_t swz = (r8 >> 2) & 1u;
    const uint32_t a_ld = (wm * (16u * kMT) + ((q8 & 1u) << 3) + r8) * 32u + (((q8 >> 1) ^ swz) << 4);
    const uint32_t a_rb = (m0 & 63u) + wm * (16u * kMT);
    const uint32_t a_sc = SM::kASOff + ((a_rb >> 6) * 64u + ((gid << 1) | (tig & 1u)) * 4u + ((a_rb & 63u) >> 4)) * 4u;
    uint32_t       b_ld[2];
#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
        const uint32_t j    = 2u * pp + (q8 >> 1);
        const uint32_t base = wn * 32u + j * 8u;
        b_ld[pp]            = SM::kBQOff + (base + r8) * 32u + (((q8 & 1u) ^ swz) << 4);
    }
    const uint32_t b_sc = SM::kBSOff + (gid * 16u + wn * 4u) * 4u;

    float acc[kMT][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) acc[mt][j][e] = 0.0f;
        }
    }

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nst) issue(s, s);
        mgx_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t st_idx = 0u; st_idx < nst; ++st_idx) {
        mgx_wait<int(kStages) - 2>();
        __syncthreads();
        const uint32_t sb_stage = s_base + rd * SM::kStage;
        rd                      = (rd + 1u == kStages) ? 0u : rd + 1u;

        // First sub-stage B fragments, B scales and term-0 A scales in flight BEFORE next issue().
        uint32_t bf0[2][4];
        mgx_ldsm4(sb_stage + b_ld[0], bf0[0]);
        mgx_ldsm4(sb_stage + b_ld[1], bf0[1]);
        const uint4 sbv0 = mgx_lds128(sb_stage + b_sc);
        uint32_t    saw0[kMT];
        if constexpr (kMT == 4u) {
            const uint4 v = mgx_lds128(sb_stage + a_sc);
            saw0[0]       = v.x;
            saw0[1]       = v.y;
            saw0[2]       = v.z;
            saw0[3]       = v.w;
        } else {
            const uint2 v = mgx_lds64(sb_stage + a_sc);
            saw0[0]       = v.x;
            saw0[1]       = v.y;
        }

        if (st_idx + kStages - 1u < nst) issue(st_idx + kStages - 1u, wr);
        mgx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;

        // Per element the accumulation order is fixed: k-tile ascending, term 0 then term 1.
#pragma unroll
        for (uint32_t g = 0u; g < kGKt; ++g) {
            const uint32_t sb = sb_stage + g * SM::kSubStage;
            uint32_t       bf[2][4];
            uint4          sbv;
            if (g == 0u) {
#pragma unroll
                for (uint32_t pp = 0u; pp < 2u; ++pp)
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) bf[pp][e] = bf0[pp][e];
                sbv = sbv0;
            } else {
                mgx_ldsm4(sb + b_ld[0], bf[0]);
                mgx_ldsm4(sb + b_ld[1], bf[1]);
                sbv = mgx_lds128(sb + b_sc);
            }
            const uint32_t sbw[4] = {sbv.x, sbv.y, sbv.z, sbv.w};
#pragma unroll
            for (uint32_t t = 0u; t < kTerms; ++t) {
                uint32_t saw[kMT];
                if (g == 0u && t == 0u) {
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) saw[mt] = saw0[mt];
                } else if constexpr (kMT == 4u) {
                    const uint4 v = mgx_lds128(sb + a_sc + t * (kSAW * 4u));
                    saw[0]        = v.x;
                    saw[1]        = v.y;
                    saw[2]        = v.z;
                    saw[3]        = v.w;
                } else {
                    const uint2 v = mgx_lds64(sb + a_sc + t * (kSAW * 4u));
                    saw[0]        = v.x;
                    saw[1]        = v.y;
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    uint32_t af[4];
                    mgx_ldsm4(sb + t * (kBM * 32u) + a_ld + mt * 512u, af);
#pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        mgx_mma(acc[mt][nt], af, bf[nt >> 1][(nt & 1u) * 2u], bf[nt >> 1][(nt & 1u) * 2u + 1u], saw[mt],
                                sbw[nt]);
                    }
                }
            }
        }
    }
    mgx_wait<0>();

    const float ss = p.scalar_scale;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t r = m0 + wm * (16u * kMT) + mt * 16u + h * 8u + gid;
            if (r >= p.rows) continue;
            const float srow = __ldg(&p.a_row[r]);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = c0 + wn * 32u + j * 8u + 2u * tig;
                if (c >= p.n) continue;
                const bool     two  = c + 1u < p.n;
                const float    y0   = mgx_mul_rn(mgx_mul_rn(acc[mt][j][2u * h], srow), ss);
                const float    y1   = mgx_mul_rn(mgx_mul_rn(acc[mt][j][2u * h + 1u], srow), ss);
                const uint64_t base = uint64_t(r) * p.ldo + c;
                if constexpr (kF32) {
                    float* o = static_cast<float*>(p.out) + base;
                    if (two && p.out_pair != 0u) {
                        *reinterpret_cast<float2*>(o) = make_float2(y0, y1);
                    } else {
                        o[0] = y0;
                        if (two) o[1] = y1;
                    }
                } else {
                    uint16_t*      o  = static_cast<uint16_t*>(p.out) + base;
                    const uint32_t b0 = mgx_f2bf(y0);
                    const uint32_t b1 = mgx_f2bf(y1);
                    if (two && p.out_pair != 0u) {
                        *reinterpret_cast<uint32_t*>(o) = b0 | (b1 << 16);
                    } else {
                        o[0] = static_cast<uint16_t>(b0);
                        if (two) o[1] = static_cast<uint16_t>(b1);
                    }
                }
            }
        }
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// (B') Fused 4-segment Q / K / V / Gate GEMM (BF16 out, select-chain => LOCAL:0, 0-bit == 4 separate GEMMs).
// =====================================================================================================================
template <uint32_t kTileCfg, uint32_t kTerms>
__launch_bounds__(Tile<kTileCfg>::kThreads, Tile<kTileCfg>::kMinCtas)
__global__ void mg_nvfp4_mxf4_qkvg_kernel(MgxQkvgParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using TC = Tile<kTileCfg>;
    using SM = Smem<kTileCfg, kTerms, 1u>;
    constexpr uint32_t kThreads = TC::kThreads;
    constexpr uint32_t kBM      = TC::kBM;
    constexpr uint32_t kMT      = TC::kMT;
    constexpr uint32_t kSAW     = TC::kSAW;
    constexpr uint32_t kStages  = SM::kStages;
    constexpr uint32_t kAQc     = kTerms * kBM * 2u;
    constexpr uint32_t kAQi     = (kAQc + kThreads - 1u) / kThreads;
    constexpr uint32_t kASc     = kTerms * kSAW / 4u;
    constexpr uint32_t kBQi     = (kBN * 2u) / kThreads;
    __shared__ __align__(128) uint8_t smem[SM::kBytes];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wn   = warp & 3u;
    const uint32_t wm   = warp >> 2;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const uint32_t bx = blockIdx.x;
    // Select-chain over 4 segments (zero dynamic indexing => LOCAL:0).
    MgxQkvgSeg seg = p.s3;
    uint32_t   gx0 = p.s2.gx_end;
    if (bx < p.s0.gx_end) {
        seg = p.s0;
        gx0 = 0u;
    } else if (bx < p.s1.gx_end) {
        seg = p.s1;
        gx0 = p.s0.gx_end;
    } else if (bx < p.s2.gx_end) {
        seg = p.s2;
        gx0 = p.s1.gx_end;
    }
    const uint32_t m0 = blockIdx.y * kBM;
    const uint32_t c0 = (bx - gx0) * kBN;

    const uint32_t nk = p.k >> 6;
    const uint64_t kh = p.k >> 1;
    const uint64_t kb = p.k >> 4;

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
    const uint32_t       ma     = m0 & ~63u;
    const bool           as_on  = tid < kASc;
    const uint32_t       as_t   = as_on ? tid / (kSAW / 4u) : 0u;
    const uint32_t       as_j   = as_on ? tid % (kSAW / 4u) : 0u;
    const uint8_t* const as_src = p.as + as_t * p.as_term + uint64_t(ma + 4u * as_j) * 4u;
    const uint32_t       as_dst = SM::kASOff + as_t * (kSAW * 4u) + as_j * 16u;
    const uint64_t       as_kt  = p.as_kt;

    const uint8_t* bq_src[kBQi];
    uint32_t       bq_dst[kBQi];
    uint32_t       bq_bytes[kBQi];
#pragma unroll
    for (uint32_t i = 0u; i < kBQi; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        const uint32_t br   = idx >> 1;
        const uint32_t half = idx & 1u;
        const uint32_t grow = c0 + br;
        const bool     ok   = grow < seg.n;
        bq_src[i]           = seg.w + (ok ? uint64_t(grow) * kh : 0u) + half * 16u;
        bq_dst[i]           = SM::kBQOff + br * 32u + ((half ^ ((br >> 2) & 1u)) << 4);
        bq_bytes[i]         = ok ? 16u : 0u;
    }
    const bool           bs_on    = tid < kBN;
    const uint32_t       bs_br    = tid & (kBN - 1u);
    const uint32_t       bs_grow  = c0 + bs_br;
    const bool           bs_ok    = bs_grow < seg.n;
    const uint32_t       bs_slot  = (bs_br & 7u) * 16u + ((bs_br >> 3) & 3u) + (bs_br >> 5) * 4u;
    const uint8_t* const bs_src   = seg.sb + (bs_ok ? uint64_t(bs_grow) * kb : 0u);
    const uint32_t       bs_dst   = SM::kBSOff + bs_slot * 4u;
    const uint32_t       bs_bytes = bs_ok ? 4u : 0u;

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    auto issue = [=](uint32_t kt, uint32_t stage) {
        const uint32_t sb = s_base + stage * SM::kStage;
        const uint64_t ko = uint64_t(kt) * 32u;
        const uint64_t ka = uint64_t(kt) * (kTerms * 32u);
#pragma unroll
        for (uint32_t i = 0u; i < kAQi; ++i) {
            if (aq_on[i]) mgx_cp16(sb + aq_dst[i], aq_src[i] + ka, 16u);
        }
        if (as_on) mgx_cp16(sb + as_dst, as_src + uint64_t(kt) * as_kt, 16u);
#pragma unroll
        for (uint32_t i = 0u; i < kBQi; ++i) mgx_cp16(sb + bq_dst[i], bq_src[i] + ko, bq_bytes[i]);
        if (bs_on) mgx_cp4(sb + bs_dst, bs_src + uint64_t(kt) * 4u, bs_bytes);
    };

    const uint32_t q8   = lane >> 3;
    const uint32_t r8   = lane & 7u;
    const uint32_t swz  = (r8 >> 2) & 1u;
    const uint32_t a_ld = (wm * (16u * kMT) + ((q8 & 1u) << 3) + r8) * 32u + (((q8 >> 1) ^ swz) << 4);
    const uint32_t a_rb = (m0 & 63u) + wm * (16u * kMT);
    const uint32_t a_sc = SM::kASOff + ((a_rb >> 6) * 64u + ((gid << 1) | (tig & 1u)) * 4u + ((a_rb & 63u) >> 4)) * 4u;
    uint32_t       b_ld[2];
#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
        const uint32_t j    = 2u * pp + (q8 >> 1);
        const uint32_t base = wn * 32u + j * 8u;
        b_ld[pp]            = SM::kBQOff + (base + r8) * 32u + (((q8 & 1u) ^ swz) << 4);
    }
    const uint32_t b_sc = SM::kBSOff + (gid * 16u + wn * 4u) * 4u;

    float acc[kMT][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt)
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j)
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) acc[mt][j][e] = 0.0f;

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nk) issue(s, s);
        mgx_commit();
    }
    uint32_t rd = 0u, wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        mgx_wait<int(kStages) - 2>();
        __syncthreads();
        const uint32_t sb = s_base + rd * SM::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;

        uint32_t bf[2][4];
        mgx_ldsm4(sb + b_ld[0], bf[0]);
        mgx_ldsm4(sb + b_ld[1], bf[1]);
        const uint4 sbv = mgx_lds128(sb + b_sc);
        uint32_t    saw0[kMT];
        if constexpr (kMT == 4u) {
            const uint4 v = mgx_lds128(sb + a_sc);
            saw0[0]       = v.x;
            saw0[1]       = v.y;
            saw0[2]       = v.z;
            saw0[3]       = v.w;
        } else {
            const uint2 v = mgx_lds64(sb + a_sc);
            saw0[0]       = v.x;
            saw0[1]       = v.y;
        }

        if (kt + kStages - 1u < nk) issue(kt + kStages - 1u, wr);
        mgx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;

        const uint32_t sbw[4] = {sbv.x, sbv.y, sbv.z, sbv.w};
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) {
            uint32_t saw[kMT];
            if (t == 0u) {
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) saw[mt] = saw0[mt];
            } else if constexpr (kMT == 4u) {
                const uint4 v = mgx_lds128(sb + a_sc + t * (kSAW * 4u));
                saw[0]        = v.x;
                saw[1]        = v.y;
                saw[2]        = v.z;
                saw[3]        = v.w;
            } else {
                const uint2 v = mgx_lds64(sb + a_sc + t * (kSAW * 4u));
                saw[0]        = v.x;
                saw[1]        = v.y;
            }
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                uint32_t af[4];
                mgx_ldsm4(sb + t * (kBM * 32u) + a_ld + mt * 512u, af);
#pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    mgx_mma(acc[mt][nt], af, bf[nt >> 1][(nt & 1u) * 2u], bf[nt >> 1][(nt & 1u) * 2u + 1u], saw[mt],
                            sbw[nt]);
                }
            }
        }
    }
    mgx_wait<0>();

    const float ss = seg.scalar_scale;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t r = m0 + wm * (16u * kMT) + mt * 16u + h * 8u + gid;
            if (r >= p.rows) continue;
            const float srow = __ldg(&p.a_row[r]);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = c0 + wn * 32u + j * 8u + 2u * tig;
                if (c >= seg.n) continue;
                const bool     two = c + 1u < seg.n;
                const float    y0  = mgx_mul_rn(mgx_mul_rn(acc[mt][j][2u * h], srow), ss);
                const float    y1  = mgx_mul_rn(mgx_mul_rn(acc[mt][j][2u * h + 1u], srow), ss);
                uint16_t*      o   = seg.out + uint64_t(r) * seg.n + c;
                const uint32_t b0  = mgx_f2bf(y0);
                const uint32_t b1  = mgx_f2bf(y1);
                if (two && seg.out_pair != 0u) {
                    *reinterpret_cast<uint32_t*>(o) = b0 | (b1 << 16);
                } else {
                    o[0] = static_cast<uint16_t>(b0);
                    if (two) o[1] = static_cast<uint16_t>(b1);
                }
            }
        }
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// (B'') Fused Gate + Up + SwiGLU GEMM (BF16 out, single launch over shared `a`, 0-bit == 2 GEMMs + mg_swiglu_exact).
// =====================================================================================================================
template <uint32_t kTileCfg, uint32_t kTerms>
__launch_bounds__(Tile<kTileCfg>::kThreads, Tile<kTileCfg>::kMinCtas)
__global__ void mg_nvfp4_mxf4_gate_up_swiglu_kernel(MgxGateUpParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using TC = Tile<kTileCfg>;
    using SM = Smem<kTileCfg, kTerms, 1u>;
    constexpr uint32_t kThreads = TC::kThreads;
    constexpr uint32_t kBM      = TC::kBM;
    constexpr uint32_t kMT      = TC::kMT;
    constexpr uint32_t kSAW     = TC::kSAW;
    constexpr uint32_t kStages  = SM::kStages;
    constexpr uint32_t kAQc     = kTerms * kBM * 2u;
    constexpr uint32_t kAQi     = (kAQc + kThreads - 1u) / kThreads;
    constexpr uint32_t kASc     = kTerms * kSAW / 4u;
    constexpr uint32_t kBQi     = (kBN * 2u) / kThreads;
    __shared__ __align__(128) uint8_t smem[SM::kBytes];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wn   = warp & 3u;
    const uint32_t wm   = warp >> 2;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const uint32_t num_n     = gridDim.x;
    const uint32_t num_m     = gridDim.y;
    const uint32_t pid       = blockIdx.y * num_n + blockIdx.x;
    const uint32_t per_group = kGroupM * num_n;
    const uint32_t group_id  = pid / per_group;
    const uint32_t first_m   = group_id * kGroupM;
    const uint32_t group_m   = mgx_minu(num_m - first_m, kGroupM);
    const uint32_t in_group  = pid - group_id * per_group;
    const uint32_t m0        = (first_m + in_group % group_m) * kBM;
    const uint32_t c0        = (in_group / group_m) * kBN;

    const uint32_t nk = p.k >> 6;
    const uint64_t kh = p.k >> 1;
    const uint64_t kb = p.k >> 4;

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
    const uint32_t       ma     = m0 & ~63u;
    const bool           as_on  = tid < kASc;
    const uint32_t       as_t   = as_on ? tid / (kSAW / 4u) : 0u;
    const uint32_t       as_j   = as_on ? tid % (kSAW / 4u) : 0u;
    const uint8_t* const as_src = p.as + as_t * p.as_term + uint64_t(ma + 4u * as_j) * 4u;
    const uint32_t       as_dst = SM::kASOff + as_t * (kSAW * 4u) + as_j * 16u;
    const uint64_t       as_kt  = p.as_kt;

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t q8     = lane >> 3;
    const uint32_t r8     = lane & 7u;
    const uint32_t swz    = (r8 >> 2) & 1u;
    const uint32_t a_ld   = (wm * (16u * kMT) + ((q8 & 1u) << 3) + r8) * 32u + (((q8 >> 1) ^ swz) << 4);
    const uint32_t a_rb   = (m0 & 63u) + wm * (16u * kMT);
    const uint32_t a_sc   = SM::kASOff + ((a_rb >> 6) * 64u + ((gid << 1) | (tig & 1u)) * 4u + ((a_rb & 63u) >> 4)) * 4u;
    uint32_t       b_ld[2];
#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
        const uint32_t j    = 2u * pp + (q8 >> 1);
        const uint32_t base = wn * 32u + j * 8u;
        b_ld[pp]            = SM::kBQOff + (base + r8) * 32u + (((q8 & 1u) ^ swz) << 4);
    }
    const uint32_t b_sc = SM::kBSOff + (gid * 16u + wn * 4u) * 4u;

    auto run_proj = [&](const uint8_t* w_ptr, const uint8_t* sb_ptr, float (&acc)[kMT][4][4]) {
        const uint8_t* bq_src[kBQi];
        uint32_t       bq_dst[kBQi];
        uint32_t       bq_bytes[kBQi];
#pragma unroll
        for (uint32_t i = 0u; i < kBQi; ++i) {
            const uint32_t idx  = tid + i * kThreads;
            const uint32_t br   = idx >> 1;
            const uint32_t half = idx & 1u;
            const uint32_t grow = c0 + br;
            const bool     ok   = grow < p.n;
            bq_src[i]           = w_ptr + (ok ? uint64_t(grow) * kh : 0u) + half * 16u;
            bq_dst[i]           = SM::kBQOff + br * 32u + ((half ^ ((br >> 2) & 1u)) << 4);
            bq_bytes[i]         = ok ? 16u : 0u;
        }
        const bool           bs_on    = tid < kBN;
        const uint32_t       bs_br    = tid & (kBN - 1u);
        const uint32_t       bs_grow  = c0 + bs_br;
        const bool           bs_ok    = bs_grow < p.n;
        const uint32_t       bs_slot  = (bs_br & 7u) * 16u + ((bs_br >> 3) & 3u) + (bs_br >> 5) * 4u;
        const uint8_t* const bs_src   = sb_ptr + (bs_ok ? uint64_t(bs_grow) * kb : 0u);
        const uint32_t       bs_dst   = SM::kBSOff + bs_slot * 4u;
        const uint32_t       bs_bytes = bs_ok ? 4u : 0u;

        auto issue = [=](uint32_t kt, uint32_t stage) {
            const uint32_t sb = s_base + stage * SM::kStage;
            const uint64_t ko = uint64_t(kt) * 32u;
            const uint64_t ka = uint64_t(kt) * (kTerms * 32u);
#pragma unroll
            for (uint32_t i = 0u; i < kAQi; ++i) {
                if (aq_on[i]) mgx_cp16(sb + aq_dst[i], aq_src[i] + ka, 16u);
            }
            if (as_on) mgx_cp16(sb + as_dst, as_src + uint64_t(kt) * as_kt, 16u);
#pragma unroll
            for (uint32_t i = 0u; i < kBQi; ++i) mgx_cp16(sb + bq_dst[i], bq_src[i] + ko, bq_bytes[i]);
            if (bs_on) mgx_cp4(sb + bs_dst, bs_src + uint64_t(kt) * 4u, bs_bytes);
        };

#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt)
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j)
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) acc[mt][j][e] = 0.0f;

#pragma unroll
        for (uint32_t s = 0u; s + 1u < kStages; ++s) {
            if (s < nk) issue(s, s);
            mgx_commit();
        }
        uint32_t rd = 0u, wr = kStages - 1u;
#pragma unroll 1
        for (uint32_t kt = 0u; kt < nk; ++kt) {
            mgx_wait<int(kStages) - 2>();
            __syncthreads();
            const uint32_t sb = s_base + rd * SM::kStage;
            rd                = (rd + 1u == kStages) ? 0u : rd + 1u;

            uint32_t bf[2][4];
            mgx_ldsm4(sb + b_ld[0], bf[0]);
            mgx_ldsm4(sb + b_ld[1], bf[1]);
            const uint4 sbv = mgx_lds128(sb + b_sc);
            uint32_t    saw0[kMT];
            if constexpr (kMT == 4u) {
                const uint4 v = mgx_lds128(sb + a_sc);
                saw0[0]       = v.x;
                saw0[1]       = v.y;
                saw0[2]       = v.z;
                saw0[3]       = v.w;
            } else {
                const uint2 v = mgx_lds64(sb + a_sc);
                saw0[0]       = v.x;
                saw0[1]       = v.y;
            }

            if (kt + kStages - 1u < nk) issue(kt + kStages - 1u, wr);
            mgx_commit();
            wr = (wr + 1u == kStages) ? 0u : wr + 1u;

            const uint32_t sbw[4] = {sbv.x, sbv.y, sbv.z, sbv.w};
#pragma unroll
            for (uint32_t t = 0u; t < kTerms; ++t) {
                uint32_t saw[kMT];
                if (t == 0u) {
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) saw[mt] = saw0[mt];
                } else if constexpr (kMT == 4u) {
                    const uint4 v = mgx_lds128(sb + a_sc + t * (kSAW * 4u));
                    saw[0]        = v.x;
                    saw[1]        = v.y;
                    saw[2]        = v.z;
                    saw[3]        = v.w;
                } else {
                    const uint2 v = mgx_lds64(sb + a_sc + t * (kSAW * 4u));
                    saw[0]        = v.x;
                    saw[1]        = v.y;
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    uint32_t af[4];
                    mgx_ldsm4(sb + t * (kBM * 32u) + a_ld + mt * 512u, af);
#pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        mgx_mma(acc[mt][nt], af, bf[nt >> 1][(nt & 1u) * 2u], bf[nt >> 1][(nt & 1u) * 2u + 1u], saw[mt],
                                sbw[nt]);
                    }
                }
            }
        }
        mgx_wait<0>();
    };

    float acc_g[kMT][4][4];
    float acc_u[kMT][4][4];
    run_proj(p.wg, p.sbg, acc_g);
    __syncthreads();
    run_proj(p.wu, p.sbu, acc_u);

    const float ssg = p.ss_g;
    const float ssu = p.ss_u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t r = m0 + wm * (16u * kMT) + mt * 16u + h * 8u + gid;
            if (r >= p.rows) continue;
            const float srow = __ldg(&p.a_row[r]);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = c0 + wn * 32u + j * 8u + 2u * tig;
                if (c >= p.n) continue;
                const bool     two = c + 1u < p.n;
                const float    g0  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc_g[mt][j][2u * h], srow), ssg)));
                const float    u0  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc_u[mt][j][2u * h], srow), ssu)));
                const float    g1  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc_g[mt][j][2u * h + 1u], srow), ssg)));
                const float    u1  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc_u[mt][j][2u * h + 1u], srow), ssu)));
                const uint32_t b0  = mgx_glu1<kGluSwiglu>(g0, u0);
                const uint32_t b1  = mgx_glu1<kGluSwiglu>(g1, u1);
                uint16_t*      o   = p.out + uint64_t(r) * p.n + c;
                if (two && p.out_pair != 0u) {
                    *reinterpret_cast<uint32_t*>(o) = b0 | (b1 << 16);
                } else {
                    o[0] = static_cast<uint16_t>(b0);
                    if (two) o[1] = static_cast<uint16_t>(b1);
                }
            }
        }
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// (B''') Wave 12 BM128 Split-Column Fused Gate + Up + SwiGLU GEMM (64 gate + 64 up cols per CTA, single K-loop).
// Each of the 4 N-warps owns 16 output columns [c0 + wn*16, +16) as 4 n8 subtiles: nt 0..1 = gate, nt 2..3 = up.
// Accumulator footprint is identical to plain BM128 GEMM (acc[4][4][4] = 64 FP32 regs => STACK:0 LOCAL:0, REG <= 128),
// A is streamed ONCE per k-tile, and T=1 with k % 128 == 0 uses kGKt=2 (36 KiB SMEM, 2 CTAs/SM).
// =====================================================================================================================
template <uint32_t kTerms, uint32_t kGKt = 1u>
__launch_bounds__(Tile<kCfg128>::kThreads, Tile<kCfg128>::kMinCtas)
__global__ void mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel(MgxGateUpParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using TC = Tile<kCfg128>;
    using SM = Smem<kCfg128, kTerms, kGKt>;
    constexpr uint32_t kThreads    = TC::kThreads;
    constexpr uint32_t kBM         = TC::kBM;
    constexpr uint32_t kMT         = TC::kMT;
    constexpr uint32_t kSAW        = TC::kSAW;
    constexpr uint32_t kStages     = SM::kStages;
    constexpr uint32_t kColsPerCta = kBN / 2u;  // 64 output columns (64 gate + 64 up = 128 B rows)
    constexpr uint32_t kAQc        = kTerms * kBM * 2u;
    constexpr uint32_t kAQi        = (kAQc + kThreads - 1u) / kThreads;
    constexpr uint32_t kASc        = kTerms * kSAW / 4u;
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kGKt == 1u || (kGKt == 2u && kTerms == 1u), "kGKt=2 fits SMEM only for T=1 at BM128");
    static_assert(kThreads == 256u && kBM == 128u && kMT == 4u && kBN == 128u && kColsPerCta == 64u,
                  "BM128 split-col geometry");
    static_assert(SM::kStage % 128u == 0u && kStages >= 2u && SM::kBytes <= 48u * 1024u, "static SMEM <= 48 KiB");
    static_assert(TC::kMinCtas * (SM::kBytes + 1024u) <= 100u * 1024u, "2 CTAs/SM fit 100 KiB SMEM on sm_12x");
    __shared__ __align__(128) uint8_t smem[SM::kBytes];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wn   = warp & 3u;
    const uint32_t wm   = warp >> 2;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const uint32_t num_n     = gridDim.x;
    const uint32_t num_m     = gridDim.y;
    const uint32_t pid       = blockIdx.y * num_n + blockIdx.x;
    const uint32_t per_group = kGroupM * num_n;
    const uint32_t group_id  = pid / per_group;
    const uint32_t first_m   = group_id * kGroupM;
    const uint32_t group_m   = mgx_minu(num_m - first_m, kGroupM);
    const uint32_t in_group  = pid - group_id * per_group;
    const uint32_t m0        = (first_m + in_group % group_m) * kBM;
    const uint32_t a_m0      = p.row_off + m0;
    const uint32_t c0        = (in_group / group_m) * kColsPerCta;

    const uint32_t nk  = p.k >> 6;
    const uint32_t nst = (kGKt == 2u) ? (nk >> 1) : nk;
    const uint64_t kh  = p.k >> 1;
    const uint64_t kb  = p.k >> 4;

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
        aq_src[i]           = p.aq + uint64_t(a_m0 + row) * p.aq_row + t * 32u + half * 16u;
        aq_dst[i]           = t * (kBM * 32u) + row * 32u + ((half ^ ((row >> 2) & 1u)) << 4);
    }
    const uint32_t       ma     = a_m0 & ~63u;
    const bool           as_on  = tid < kASc;
    const uint32_t       as_t   = as_on ? tid / (kSAW / 4u) : 0u;
    const uint32_t       as_j   = as_on ? tid % (kSAW / 4u) : 0u;
    const uint8_t* const as_src = p.as + as_t * p.as_term + uint64_t(ma + 4u * as_j) * 4u;
    const uint32_t       as_dst = SM::kASOff + as_t * (kSAW * 4u) + as_j * 16u;
    const uint64_t       as_kt  = p.as_kt;

    // Split-column B mapping: each 32-row N-warp slice holds 16 gate rows [0..15] + 16 up rows [16..31].
    const uint32_t       br       = tid >> 1;
    const uint32_t       half     = tid & 1u;
    const uint32_t       b_wn     = br >> 5;
    const uint32_t       b_inw    = br & 31u;
    const bool           b_is_up  = b_inw >= 16u;
    const uint32_t       b_grow   = c0 + b_wn * 16u + (b_inw & 15u);
    const bool           b_ok     = b_grow < p.n;
    const uint8_t* const bq_src   = (b_is_up ? p.wu : p.wg) + (b_ok ? uint64_t(b_grow) * kh : 0u) + half * 16u;
    const uint32_t       bq_dst   = SM::kBQOff + br * 32u + ((half ^ ((br >> 2) & 1u)) << 4);
    const uint32_t       bq_bytes = b_ok ? 16u : 0u;

    const bool           bs_on    = tid < kBN;
    const uint32_t       bs_br    = tid & (kBN - 1u);
    const uint32_t       bs_wn    = bs_br >> 5;
    const uint32_t       bs_inw   = bs_br & 31u;
    const bool           bs_is_up = bs_inw >= 16u;
    const uint32_t       bs_grow  = c0 + bs_wn * 16u + (bs_inw & 15u);
    const bool           bs_ok    = bs_grow < p.n;
    const uint32_t       bs_slot  = (bs_br & 7u) * 16u + ((bs_br >> 3) & 3u) + (bs_br >> 5) * 4u;
    const uint8_t* const bs_src   = (bs_is_up ? p.sbu : p.sbg) + (bs_ok ? uint64_t(bs_grow) * kb : 0u);
    const uint32_t       bs_dst   = SM::kBSOff + bs_slot * 4u;
    const uint32_t       bs_bytes = bs_ok ? 4u : 0u;

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    auto issue_sub = [=](uint32_t kt, uint32_t sb) {
        const uint64_t ko = uint64_t(kt) * 32u;
        const uint64_t ka = uint64_t(kt) * (kTerms * 32u);
#pragma unroll
        for (uint32_t i = 0u; i < kAQi; ++i) {
            if (aq_on[i]) mgx_cp16(sb + aq_dst[i], aq_src[i] + ka, 16u);
        }
        if (as_on) mgx_cp16(sb + as_dst, as_src + uint64_t(kt) * as_kt, 16u);
        mgx_cp16(sb + bq_dst, bq_src + ko, bq_bytes);
        if (bs_on) mgx_cp4(sb + bs_dst, bs_src + uint64_t(kt) * 4u, bs_bytes);
    };
    auto issue = [=](uint32_t st_idx, uint32_t stage) {
        const uint32_t sb = s_base + stage * SM::kStage;
#pragma unroll
        for (uint32_t g = 0u; g < kGKt; ++g) issue_sub(st_idx * kGKt + g, sb + g * SM::kSubStage);
    };

    const uint32_t q8   = lane >> 3;
    const uint32_t r8   = lane & 7u;
    const uint32_t swz  = (r8 >> 2) & 1u;
    const uint32_t a_ld = (wm * (16u * kMT) + ((q8 & 1u) << 3) + r8) * 32u + (((q8 >> 1) ^ swz) << 4);
    const uint32_t a_rb = (a_m0 & 63u) + wm * (16u * kMT);
    const uint32_t a_sc = SM::kASOff + ((a_rb >> 6) * 64u + ((gid << 1) | (tig & 1u)) * 4u + ((a_rb & 63u) >> 4)) * 4u;
    uint32_t       b_ld[2];
#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
        const uint32_t j    = 2u * pp + (q8 >> 1);
        const uint32_t base = wn * 32u + j * 8u;
        b_ld[pp]            = SM::kBQOff + (base + r8) * 32u + (((q8 & 1u) ^ swz) << 4);
    }
    const uint32_t b_sc = SM::kBSOff + (gid * 16u + wn * 4u) * 4u;

    float acc[kMT][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) acc[mt][j][e] = 0.0f;
        }
    }

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nst) issue(s, s);
        mgx_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t st_idx = 0u; st_idx < nst; ++st_idx) {
        mgx_wait<int(kStages) - 2>();
        __syncthreads();
        const uint32_t sb_stage = s_base + rd * SM::kStage;
        rd                      = (rd + 1u == kStages) ? 0u : rd + 1u;

        uint32_t bf0[2][4];
        mgx_ldsm4(sb_stage + b_ld[0], bf0[0]);
        mgx_ldsm4(sb_stage + b_ld[1], bf0[1]);
        const uint4 sbv0 = mgx_lds128(sb_stage + b_sc);
        const uint4 sawv = mgx_lds128(sb_stage + a_sc);
        uint32_t    saw0[kMT] = {sawv.x, sawv.y, sawv.z, sawv.w};

        if (st_idx + kStages - 1u < nst) issue(st_idx + kStages - 1u, wr);
        mgx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;

#pragma unroll
        for (uint32_t g = 0u; g < kGKt; ++g) {
            const uint32_t sb = sb_stage + g * SM::kSubStage;
            uint32_t       bf[2][4];
            uint4          sbv;
            if (g == 0u) {
#pragma unroll
                for (uint32_t pp = 0u; pp < 2u; ++pp)
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) bf[pp][e] = bf0[pp][e];
                sbv = sbv0;
            } else {
                mgx_ldsm4(sb + b_ld[0], bf[0]);
                mgx_ldsm4(sb + b_ld[1], bf[1]);
                sbv = mgx_lds128(sb + b_sc);
            }
            const uint32_t sbw[4] = {sbv.x, sbv.y, sbv.z, sbv.w};
#pragma unroll
            for (uint32_t t = 0u; t < kTerms; ++t) {
                uint32_t saw[kMT];
                if (g == 0u && t == 0u) {
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) saw[mt] = saw0[mt];
                } else {
                    const uint4 v = mgx_lds128(sb + a_sc + t * (kSAW * 4u));
                    saw[0]        = v.x;
                    saw[1]        = v.y;
                    saw[2]        = v.z;
                    saw[3]        = v.w;
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    uint32_t af[4];
                    mgx_ldsm4(sb + t * (kBM * 32u) + a_ld + mt * 512u, af);
#pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        mgx_mma(acc[mt][nt], af, bf[nt >> 1][(nt & 1u) * 2u], bf[nt >> 1][(nt & 1u) * 2u + 1u], saw[mt],
                                sbw[nt]);
                    }
                }
            }
        }
    }
    mgx_wait<0>();

    const float ssg = p.ss_g;
    const float ssu = p.ss_u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t r = m0 + wm * (16u * kMT) + mt * 16u + h * 8u + gid;
            if (r >= p.rows) continue;
            const float srow = __ldg(&p.a_row[p.row_off + r]);
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t c = c0 + wn * 16u + j * 8u + 2u * tig;
                if (c >= p.n) continue;
                const bool     two = c + 1u < p.n;
                const float    g0  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc[mt][j][2u * h], srow), ssg)));
                const float    u0  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc[mt][j + 2u][2u * h], srow), ssu)));
                const float    g1  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc[mt][j][2u * h + 1u], srow), ssg)));
                const float    u1  = mgx_bf2f(mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc[mt][j + 2u][2u * h + 1u], srow), ssu)));
                const uint32_t b0  = mgx_glu1<kGluSwiglu>(g0, u0);
                const uint32_t b1  = mgx_glu1<kGluSwiglu>(g1, u1);
                uint16_t*      o   = p.out + uint64_t(r) * p.n + c;
                if (two && p.out_pair != 0u) {
                    *reinterpret_cast<uint32_t*>(o) = b0 | (b1 << 16);
                } else {
                    o[0] = static_cast<uint16_t>(b0);
                    if (two) o[1] = static_cast<uint16_t>(b1);
                }
            }
        }
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// (B'''') Round 1 BM128 Split-Column Fused Q + K + V + Gate GEMM (one launch over shared quantized `a`, BF16 out).
// Every CTA owns 64 columns of segment A and 64 columns of segment B of ONE pair: (q, gate) for the first qg.gx grid
// columns, (k, v) for the rest (2-way select => LOCAL:0). Accumulator footprint, K-loop and per-element epilogue are
// those of the plain BM128 GEMM (acc[4][4][4]) => 0-bit == 4 separate mg_nvfp4_prefill_mxf4_gemm calls.
// =====================================================================================================================
template <uint32_t kTerms, uint32_t kGKt = 1u>
__launch_bounds__(Tile<kCfg128>::kThreads, Tile<kCfg128>::kMinCtas)
__global__ void mg_nvfp4_mxf4_qkvg_bm128_kernel(MgxQkvgBm128Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using TC = Tile<kCfg128>;
    using SM = Smem<kCfg128, kTerms, kGKt>;
    constexpr uint32_t kThreads    = TC::kThreads;
    constexpr uint32_t kBM         = TC::kBM;
    constexpr uint32_t kMT         = TC::kMT;
    constexpr uint32_t kSAW        = TC::kSAW;
    constexpr uint32_t kStages     = SM::kStages;
    constexpr uint32_t kColsPerCta = kBN / 2u;  // 64 + 64 output columns of a pair (128 B rows)
    constexpr uint32_t kAQc        = kTerms * kBM * 2u;
    constexpr uint32_t kAQi        = (kAQc + kThreads - 1u) / kThreads;
    constexpr uint32_t kASc        = kTerms * kSAW / 4u;
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kGKt == 1u || (kGKt == 2u && kTerms == 1u), "kGKt=2 fits SMEM only for T=1 at BM128");
    static_assert(kThreads == 256u && kBM == 128u && kMT == 4u && kBN == 128u && kColsPerCta == 64u,
                  "BM128 split-col geometry");
    static_assert(SM::kStage % 128u == 0u && kStages >= 2u && SM::kBytes <= 48u * 1024u, "static SMEM <= 48 KiB");
    static_assert(TC::kMinCtas * (SM::kBytes + 1024u) <= 100u * 1024u, "2 CTAs/SM fit 100 KiB SMEM on sm_12x");
    __shared__ __align__(128) uint8_t smem[SM::kBytes];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wn   = warp & 3u;
    const uint32_t wm   = warp >> 2;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const uint32_t num_n     = gridDim.x;
    const uint32_t num_m     = gridDim.y;
    const uint32_t pid       = blockIdx.y * num_n + blockIdx.x;
    const uint32_t per_group = kGroupM * num_n;
    const uint32_t group_id  = pid / per_group;
    const uint32_t first_m   = group_id * kGroupM;
    const uint32_t group_m   = mgx_minu(num_m - first_m, kGroupM);
    const uint32_t in_group  = pid - group_id * per_group;
    const uint32_t m0        = (first_m + in_group % group_m) * kBM;
    const uint32_t cb        = in_group / group_m;  // column block over both pairs

    // Pair select (field-wise, no dynamic indexing).
    const bool           is_qg = cb < p.qg.gx;
    const uint32_t       c0    = (is_qg ? cb : cb - p.qg.gx) * kColsPerCta;
    const uint32_t       n     = is_qg ? p.qg.n : p.kv.n;
    const uint8_t* const w_a   = is_qg ? p.qg.wa : p.kv.wa;
    const uint8_t* const w_b   = is_qg ? p.qg.wb : p.kv.wb;
    const uint8_t* const sb_a  = is_qg ? p.qg.sba : p.kv.sba;
    const uint8_t* const sb_b  = is_qg ? p.qg.sbb : p.kv.sbb;

    const uint32_t nk  = p.k >> 6;
    const uint32_t nst = (kGKt == 2u) ? (nk >> 1) : nk;
    const uint64_t kh  = p.k >> 1;
    const uint64_t kb  = p.k >> 4;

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
    const uint32_t       ma     = m0 & ~63u;
    const bool           as_on  = tid < kASc;
    const uint32_t       as_t   = as_on ? tid / (kSAW / 4u) : 0u;
    const uint32_t       as_j   = as_on ? tid % (kSAW / 4u) : 0u;
    const uint8_t* const as_src = p.as + as_t * p.as_term + uint64_t(ma + 4u * as_j) * 4u;
    const uint32_t       as_dst = SM::kASOff + as_t * (kSAW * 4u) + as_j * 16u;
    const uint64_t       as_kt  = p.as_kt;

    // Split-column B mapping: each 32-row N-warp slice holds 16 A rows [0..15] + 16 B rows [16..31].
    const uint32_t       br       = tid >> 1;
    const uint32_t       half     = tid & 1u;
    const uint32_t       b_wn     = br >> 5;
    const uint32_t       b_inw    = br & 31u;
    const bool           b_is_b   = b_inw >= 16u;
    const uint32_t       b_grow   = c0 + b_wn * 16u + (b_inw & 15u);
    const bool           b_ok     = b_grow < n;
    const uint8_t* const bq_src   = (b_is_b ? w_b : w_a) + (b_ok ? uint64_t(b_grow) * kh : 0u) + half * 16u;
    const uint32_t       bq_dst   = SM::kBQOff + br * 32u + ((half ^ ((br >> 2) & 1u)) << 4);
    const uint32_t       bq_bytes = b_ok ? 16u : 0u;

    const bool           bs_on    = tid < kBN;
    const uint32_t       bs_br    = tid & (kBN - 1u);
    const uint32_t       bs_wn    = bs_br >> 5;
    const uint32_t       bs_inw   = bs_br & 31u;
    const bool           bs_is_b = bs_inw >= 16u;
    const uint32_t       bs_grow  = c0 + bs_wn * 16u + (bs_inw & 15u);
    const bool           bs_ok    = bs_grow < n;
    const uint32_t       bs_slot  = (bs_br & 7u) * 16u + ((bs_br >> 3) & 3u) + (bs_br >> 5) * 4u;
    const uint8_t* const bs_src   = (bs_is_b ? sb_b : sb_a) + (bs_ok ? uint64_t(bs_grow) * kb : 0u);
    const uint32_t       bs_dst   = SM::kBSOff + bs_slot * 4u;
    const uint32_t       bs_bytes = bs_ok ? 4u : 0u;

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    auto issue_sub = [=](uint32_t kt, uint32_t sb) {
        const uint64_t ko = uint64_t(kt) * 32u;
        const uint64_t ka = uint64_t(kt) * (kTerms * 32u);
#pragma unroll
        for (uint32_t i = 0u; i < kAQi; ++i) {
            if (aq_on[i]) mgx_cp16(sb + aq_dst[i], aq_src[i] + ka, 16u);
        }
        if (as_on) mgx_cp16(sb + as_dst, as_src + uint64_t(kt) * as_kt, 16u);
        mgx_cp16(sb + bq_dst, bq_src + ko, bq_bytes);
        if (bs_on) mgx_cp4(sb + bs_dst, bs_src + uint64_t(kt) * 4u, bs_bytes);
    };
    auto issue = [=](uint32_t st_idx, uint32_t stage) {
        const uint32_t sb = s_base + stage * SM::kStage;
#pragma unroll
        for (uint32_t g = 0u; g < kGKt; ++g) issue_sub(st_idx * kGKt + g, sb + g * SM::kSubStage);
    };

    const uint32_t q8   = lane >> 3;
    const uint32_t r8   = lane & 7u;
    const uint32_t swz  = (r8 >> 2) & 1u;
    const uint32_t a_ld = (wm * (16u * kMT) + ((q8 & 1u) << 3) + r8) * 32u + (((q8 >> 1) ^ swz) << 4);
    const uint32_t a_rb = (m0 & 63u) + wm * (16u * kMT);
    const uint32_t a_sc = SM::kASOff + ((a_rb >> 6) * 64u + ((gid << 1) | (tig & 1u)) * 4u + ((a_rb & 63u) >> 4)) * 4u;
    uint32_t       b_ld[2];
#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
        const uint32_t j    = 2u * pp + (q8 >> 1);
        const uint32_t base = wn * 32u + j * 8u;
        b_ld[pp]            = SM::kBQOff + (base + r8) * 32u + (((q8 & 1u) ^ swz) << 4);
    }
    const uint32_t b_sc = SM::kBSOff + (gid * 16u + wn * 4u) * 4u;

    float acc[kMT][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) acc[mt][j][e] = 0.0f;
        }
    }

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nst) issue(s, s);
        mgx_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t st_idx = 0u; st_idx < nst; ++st_idx) {
        mgx_wait<int(kStages) - 2>();
        __syncthreads();
        const uint32_t sb_stage = s_base + rd * SM::kStage;
        rd                      = (rd + 1u == kStages) ? 0u : rd + 1u;

        uint32_t bf0[2][4];
        mgx_ldsm4(sb_stage + b_ld[0], bf0[0]);
        mgx_ldsm4(sb_stage + b_ld[1], bf0[1]);
        const uint4 sbv0 = mgx_lds128(sb_stage + b_sc);
        const uint4 sawv = mgx_lds128(sb_stage + a_sc);
        uint32_t    saw0[kMT] = {sawv.x, sawv.y, sawv.z, sawv.w};

        if (st_idx + kStages - 1u < nst) issue(st_idx + kStages - 1u, wr);
        mgx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;

#pragma unroll
        for (uint32_t g = 0u; g < kGKt; ++g) {
            const uint32_t sb = sb_stage + g * SM::kSubStage;
            uint32_t       bf[2][4];
            uint4          sbv;
            if (g == 0u) {
#pragma unroll
                for (uint32_t pp = 0u; pp < 2u; ++pp)
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) bf[pp][e] = bf0[pp][e];
                sbv = sbv0;
            } else {
                mgx_ldsm4(sb + b_ld[0], bf[0]);
                mgx_ldsm4(sb + b_ld[1], bf[1]);
                sbv = mgx_lds128(sb + b_sc);
            }
            const uint32_t sbw[4] = {sbv.x, sbv.y, sbv.z, sbv.w};
#pragma unroll
            for (uint32_t t = 0u; t < kTerms; ++t) {
                uint32_t saw[kMT];
                if (g == 0u && t == 0u) {
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) saw[mt] = saw0[mt];
                } else {
                    const uint4 v = mgx_lds128(sb + a_sc + t * (kSAW * 4u));
                    saw[0]        = v.x;
                    saw[1]        = v.y;
                    saw[2]        = v.z;
                    saw[3]        = v.w;
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    uint32_t af[4];
                    mgx_ldsm4(sb + t * (kBM * 32u) + a_ld + mt * 512u, af);
#pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        mgx_mma(acc[mt][nt], af, bf[nt >> 1][(nt & 1u) * 2u], bf[nt >> 1][(nt & 1u) * 2u + 1u], saw[mt],
                                sbw[nt]);
                    }
                }
            }
        }
    }
    mgx_wait<0>();

    const float     ss_a  = is_qg ? p.qg.ss_a : p.kv.ss_a;
    const float     ss_b  = is_qg ? p.qg.ss_b : p.kv.ss_b;
    uint16_t* const o_a   = is_qg ? p.qg.out_a : p.kv.out_a;
    uint16_t* const o_b   = is_qg ? p.qg.out_b : p.kv.out_b;
    const bool      opair = (is_qg ? p.qg.out_pair : p.kv.out_pair) != 0u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t r = m0 + wm * (16u * kMT) + mt * 16u + h * 8u + gid;
            if (r >= p.rows) continue;
            const float srow = __ldg(&p.a_row[r]);
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c = c0 + wn * 16u + (nt & 1u) * 8u + 2u * tig;
                if (c >= n) continue;
                const bool     two = c + 1u < n;
                const float    ss  = nt < 2u ? ss_a : ss_b;
                const uint32_t b0  = mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc[mt][nt][2u * h], srow), ss));
                const uint32_t b1  = mgx_f2bf(mgx_mul_rn(mgx_mul_rn(acc[mt][nt][2u * h + 1u], srow), ss));
                uint16_t*      o   = (nt < 2u ? o_a : o_b) + uint64_t(r) * n + c;
                if (two && opair) {
                    *reinterpret_cast<uint32_t*>(o) = b0 | (b1 << 16);
                } else {
                    o[0] = static_cast<uint16_t>(b0);
                    if (two) o[1] = static_cast<uint16_t>(b1);
                }
            }
        }
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// (C) Fallback: NVFP4 -> exact BF16 weight tile (out BF16 pairs [nt, K / 2] for weight rows [n0, n0 + nt)).
// e2m1 * e4m3 is exact in FP32 and in BF16 (<= 6 significant bits; e4m3 subnormals are normal FP32 values).
// =====================================================================================================================
__global__ void mg_nvfp4_mxf4_fb_dequant_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sb,
                                                uint32_t K, uint32_t n0, uint32_t nt, uint32_t* __restrict__ out) {
    const uint32_t half  = K / 2u;
    const uint64_t total = uint64_t(nt) * half;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t n    = idx / half;
        const uint32_t j    = uint32_t(idx % half);
        const uint64_t row  = uint64_t(n0) + n;
        const uint32_t byte = w[row * half + j];
        const float    sc   = mgx_e4m3f(sb[row * (K / 16u) + j / 8u]);
        out[idx] = mgx_f2bf(mgx_mul_rn(mgx_e2m1f(byte & 15u), sc)) | (mgx_f2bf(mgx_mul_rn(mgx_e2m1f(byte >> 4), sc)) << 16);
    }
}

// =====================================================================================================================
// Host side
// =====================================================================================================================
Status bad(const char* fn, const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what); }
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
// True iff [a, a + a_bytes) and [b, b + b_bytes) intersect (empty ranges never overlap).
bool overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    if (pa == 0u || pb == 0u || a_bytes == 0u || b_bytes == 0u) return false;
    return pa < pb + b_bytes && pb < pa + a_bytes;
}
uint64_t span_bytes(uint32_t rows, uint32_t ld, uint32_t width, uint32_t es) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * ld + width) * es;
}

// Compute capability (major * 10 + minor) and SM count of the current device; cached per device id.
constexpr int kMaxCachedDevs = 16;

bool device_info(int* cc, int* sms, int* dev_out) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev_out != nullptr) *dev_out = dev;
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
    int maj = 0, mnr = 0, nsm = 0;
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

// ---- Quantizer ------------------------------------------------------------------------------------------------------
// Variant by block count: 0 (128, 1) <= 128 blocks, 1 (128, 2) <= 256, 2 (128, 4) <= 512, 3 (256, 3) <= 768
// (Il = 9984 => 624 blocks: zero dead 4th block, 24 regs instead of 32), 4 (256, 4) <= 1024, 5 (512, 3) <= 1536
// (k <= kMgMxf4MaxRegK), 6 = the looping wide kernel (k <= kMgMxf4MaxK).
static_assert(512u * 3u * 16u == kMgMxf4MaxRegK, "largest register-resident quantizer variant covers kMgMxf4MaxRegK");
uint32_t quant_variant(uint32_t k) noexcept {
    const uint32_t nblk = k / 16u;
    return nblk <= 128u ? 0u : nblk <= 256u ? 1u : nblk <= 512u ? 2u : nblk <= 768u ? 3u : nblk <= 1024u ? 4u
                                                                                         : nblk <= 1536u ? 5u
                                                                                                         : 6u;
}

uint32_t quant_grid(uint32_t rows, uint32_t rz) noexcept {
    return rows + (rz - rows + kMgMxf4PadRowsPerCta - 1u) / kMgMxf4PadRowsPerCta;
}

template <uint32_t kTerms>
void enqueue_quant_t(cudaStream_t st, const MgxQuantParams& p, uint32_t variant, uint32_t grid) {
    const dim3 g(grid);
    switch (variant) {
        case 0u: mg_nvfp4_mxf4_quant_kernel<kTerms, 128u, 1u><<<g, dim3(128u), 0, st>>>(p); break;
        case 1u: mg_nvfp4_mxf4_quant_kernel<kTerms, 128u, 2u><<<g, dim3(128u), 0, st>>>(p); break;
        case 2u: mg_nvfp4_mxf4_quant_kernel<kTerms, 128u, 4u><<<g, dim3(128u), 0, st>>>(p); break;
        case 3u: mg_nvfp4_mxf4_quant_kernel<kTerms, 256u, 3u><<<g, dim3(256u), 0, st>>>(p); break;
        case 4u: mg_nvfp4_mxf4_quant_kernel<kTerms, 256u, 4u><<<g, dim3(256u), 0, st>>>(p); break;
        case 5u: mg_nvfp4_mxf4_quant_kernel<kTerms, 512u, 3u><<<g, dim3(512u), 0, st>>>(p); break;
        default: mg_nvfp4_mxf4_quant_wide_kernel<kTerms><<<g, dim3(256u), 0, st>>>(p); break;
    }
}

// Fused norm + quant: blocks per thread 1 (k <= 4096) | 2 (k <= kMgMxf4MaxNormK).
template <uint32_t kTerms>
void enqueue_norm_quant_t(cudaStream_t st, const MgxNormQuantParams& p, bool res, bool vec, bool reg, uint32_t grid) {
    const dim3 g(grid), b(kMgMxf4NormThreads);
    const bool one = (p.q.k / 16u) <= kMgMxf4NormThreads;
    if (res) {
        if (reg) {
            if (one) mg_nvfp4_mxf4_res_norm_quant_reg_kernel<kTerms, 1u><<<g, b, 0, st>>>(p);
            else mg_nvfp4_mxf4_res_norm_quant_reg_kernel<kTerms, 2u><<<g, b, 0, st>>>(p);
        } else if (one && vec) mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 1u, true><<<g, b, 0, st>>>(p);
        else if (one) mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 1u, false><<<g, b, 0, st>>>(p);
        else if (vec) mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 2u, true><<<g, b, 0, st>>>(p);
        else mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 2u, false><<<g, b, 0, st>>>(p);
    } else {
        if (one) mg_nvfp4_mxf4_norm_quant_kernel<kTerms, 1u><<<g, b, 0, st>>>(p);
        else mg_nvfp4_mxf4_norm_quant_kernel<kTerms, 2u><<<g, b, 0, st>>>(p);
    }
}

// Shared host validation + launch of (A'). res == false: x / w / eps / centered; res == true: o / post_w / h /
// next_w / eps (post) / next_eps / centered (next mode). Nothing is enqueued on rejection.
Status launch_norm_quant(const char* fn, cudaStream_t stream, bool res, const void* x, DType x_dtype,
                         const uint16_t* w, uint16_t* h, const uint16_t* next_w, float eps, float next_eps,
                         bool centered, uint32_t rows, uint32_t k, uint32_t terms, void* scratch,
                         uint64_t scratch_bytes, MgMxf4Rows* out, uint16_t* x_out, uint32_t rows_zero,
                         bool vec_io = true, bool reg_direct = false) {
    if (out == nullptr) return bad(fn, "null out");
    if (terms != 1u && terms != 2u) return bad(fn, "terms must be 1 or 2");
    if (rows == 0u) {
        if (rows_zero != 0u) return bad(fn, "rows_zero must be 0 when rows == 0");
        *out = MgMxf4Rows{static_cast<const uint8_t*>(scratch), mg_nvfp4_prefill_mxf4_layout(0u, k, terms)};
        return Status::Ok();
    }
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (x == nullptr || w == nullptr || scratch == nullptr) return bad(fn, "null x / w / scratch");
    if (res && (h == nullptr || next_w == nullptr)) return bad(fn, "null h_inout / next_w");
    if (x_dtype != DType::BF16 && x_dtype != DType::F32) return unsupported(fn, "x dtype must be BF16 or F32");
    if (!mg_mxf4_norm_quant_k_ok(k)) return unsupported(fn, "needs 64 <= k <= kMgMxf4MaxNormK (8192), k % 64 == 0");
    const uint32_t     xes = x_dtype == DType::F32 ? 4u : 2u;
    const MgMxf4Layout l   = mg_nvfp4_prefill_mxf4_layout(rows, k, terms);
    if (rows_zero != 0u && (rows_zero < rows || rows_zero > l.rows_padded))
        return bad(fn, "rows_zero must be 0 or in [rows, rows_padded]");
    const uint32_t rz = rows_zero == 0u ? l.rows_padded : rows_zero;
    if (!aligned(scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (scratch_bytes < l.total) return bad(fn, "scratch_bytes < mg_nvfp4_prefill_mxf4_layout(rows, k, terms).total");
    if (!aligned(x, 4u) || (h != nullptr && !aligned(h, 4u))) return bad(fn, "x / h_inout must be 4-byte aligned");
    if (x_out != nullptr && !aligned(x_out, 16u)) return bad(fn, "x_bf16_out must be 16-byte aligned");
    const uint64_t xb = uint64_t(rows) * k * xes, hb = uint64_t(rows) * k * 2u;
    if (overlap(x, xb, scratch, l.total) || overlap(h, res ? hb : 0u, scratch, l.total) ||
        overlap(x_out, hb, scratch, l.total) || overlap(x_out, hb, x, xb) || overlap(x, xb, h, res ? hb : 0u) ||
        overlap(x_out, hb, h, res ? hb : 0u))
        return bad(fn, "scratch / x / h_inout / x_bf16_out overlap");
    if (!mg_nvfp4_prefill_mxf4_device_ok()) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    uint8_t* const     base = static_cast<uint8_t*>(scratch);
    MgxNormQuantParams p{};
    p.q.x         = nullptr;
    p.q.q         = base + l.q_off;
    p.q.s         = reinterpret_cast<uint32_t*>(base + l.s_off);
    p.q.row_scale = reinterpret_cast<float*>(base + l.r_off);
    p.q.q_row     = l.q_row_bytes;
    p.q.s_term    = l.s_term_bytes / 4u;
    p.q.s_kt      = l.s_kt_bytes / 4u;
    p.q.ldx       = k;
    p.q.rows      = rows;
    p.q.rows_zero = rz;
    p.q.k         = k;
    p.x           = x;
    p.w           = w;
    p.h           = res ? h : nullptr;
    p.next_w      = res ? next_w : nullptr;
    p.x_out       = x_out;
    p.eps         = eps;
    p.next_eps    = next_eps;
    p.x_f32       = x_dtype == DType::F32 ? 1u : 0u;
    p.centered    = centered ? 1u : 0u;
    const uint32_t grid = quant_grid(rows, rz);
    const bool     al16 = res && x_dtype == DType::BF16 && aligned(x, 16u) && aligned(h, 16u);
    const bool     reg  = reg_direct && al16;
    const bool     vec  = vec_io && al16;
    if (terms == 1u) enqueue_norm_quant_t<1u>(stream, p, res, vec, reg, grid);
    else enqueue_norm_quant_t<2u>(stream, p, res, vec, reg, grid);
    if (Status st = launch_status(fn); !st.ok()) return st;
    *out = MgMxf4Rows{base, l};
    return Status::Ok();
}

// Fused gate + quant (A''): the SAME (threads, blocks / thread) variant quant_variant(k) picks for the plain quantizer
// (0..5; k <= kMgMxf4MaxRegK is validated before, so the looping wide variant 6 never applies).
template <uint32_t kOp, uint32_t kTerms>
void enqueue_glu_quant_t(cudaStream_t st, const MgxGluQuantParams& p, uint32_t variant, uint32_t grid) {
    const dim3 g(grid);
    switch (variant) {
        case 0u: mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 128u, 1u><<<g, dim3(128u), 0, st>>>(p); break;
        case 1u: mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 128u, 2u><<<g, dim3(128u), 0, st>>>(p); break;
        case 2u: mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 128u, 4u><<<g, dim3(128u), 0, st>>>(p); break;
        case 3u: mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 256u, 3u><<<g, dim3(256u), 0, st>>>(p); break;
        case 4u: mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 256u, 4u><<<g, dim3(256u), 0, st>>>(p); break;
        default: mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 512u, 3u><<<g, dim3(512u), 0, st>>>(p); break;
    }
}

// Shared host validation + launch of (A''). Nothing is enqueued on rejection.
Status launch_glu_quant(const char* fn, uint32_t op, cudaStream_t stream, const uint16_t* a, const uint16_t* b,
                        uint32_t rows, uint32_t k, uint32_t terms, void* scratch, uint64_t scratch_bytes,
                        MgMxf4Rows* out, uint16_t* bf16_out, uint32_t rows_zero) {
    if (out == nullptr) return bad(fn, "null out");
    if (terms != 1u && terms != 2u) return bad(fn, "terms must be 1 or 2");
    if (rows == 0u) {
        if (rows_zero != 0u) return bad(fn, "rows_zero must be 0 when rows == 0");
        *out = MgMxf4Rows{static_cast<const uint8_t*>(scratch), mg_nvfp4_prefill_mxf4_layout(0u, k, terms)};
        return Status::Ok();
    }
    if (rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (a == nullptr || b == nullptr || scratch == nullptr) return bad(fn, "null input / scratch");
    if (!mg_mxf4_glu_quant_k_ok(k)) return unsupported(fn, "needs 64 <= k <= kMgMxf4MaxRegK (24576), k % 64 == 0");
    if (!aligned(a, 16u) || !aligned(b, 16u)) return unsupported(fn, "inputs must be 16-byte aligned");
    const MgMxf4Layout l = mg_nvfp4_prefill_mxf4_layout(rows, k, terms);
    if (rows_zero != 0u && (rows_zero < rows || rows_zero > l.rows_padded))
        return bad(fn, "rows_zero must be 0 or in [rows, rows_padded]");
    const uint32_t rz = rows_zero == 0u ? l.rows_padded : rows_zero;
    if (!aligned(scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (scratch_bytes < l.total) return bad(fn, "scratch_bytes < mg_nvfp4_prefill_mxf4_layout(rows, k, terms).total");
    if (bf16_out != nullptr && !aligned(bf16_out, 16u)) return bad(fn, "bf16_out must be 16-byte aligned");
    const uint64_t eb = uint64_t(rows) * k * 2u;
    if (overlap(a, eb, scratch, l.total) || overlap(b, eb, scratch, l.total) || overlap(bf16_out, eb, scratch, l.total))
        return bad(fn, "scratch overlaps an input / bf16_out");
    // In place is fine (each element is read before the same thread writes it); a partial overlap is a race.
    if ((bf16_out != a && overlap(bf16_out, eb, a, eb)) || (bf16_out != b && overlap(bf16_out, eb, b, eb)))
        return bad(fn, "bf16_out partially overlaps an input (only exact in-place aliasing is allowed)");
    if (!mg_nvfp4_prefill_mxf4_device_ok()) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    uint8_t* const    base = static_cast<uint8_t*>(scratch);
    MgxGluQuantParams p{};
    p.q.x         = nullptr;
    p.q.q         = base + l.q_off;
    p.q.s         = reinterpret_cast<uint32_t*>(base + l.s_off);
    p.q.row_scale = reinterpret_cast<float*>(base + l.r_off);
    p.q.q_row     = l.q_row_bytes;
    p.q.s_term    = l.s_term_bytes / 4u;
    p.q.s_kt      = l.s_kt_bytes / 4u;
    p.q.ldx       = k;
    p.q.rows      = rows;
    p.q.rows_zero = rz;
    p.q.k         = k;
    p.a           = a;
    p.b           = b;
    p.out         = bf16_out;
    const uint32_t variant = quant_variant(k);
    const uint32_t grid    = quant_grid(rows, rz);
    if (op == kGluSwiglu) {
        if (terms == 1u) enqueue_glu_quant_t<kGluSwiglu, 1u>(stream, p, variant, grid);
        else enqueue_glu_quant_t<kGluSwiglu, 2u>(stream, p, variant, grid);
    } else {
        if (terms == 1u) enqueue_glu_quant_t<kGluAttnGate, 1u>(stream, p, variant, grid);
        else enqueue_glu_quant_t<kGluAttnGate, 2u>(stream, p, variant, grid);
    }
    if (Status st = launch_status(fn); !st.ok()) return st;
    *out = MgMxf4Rows{base, l};
    return Status::Ok();
}

// ---- GEMM tile selection --------------------------------------------------------------------------------------------
template <uint32_t kCfg, uint32_t kTerms, bool kF32>
int occ_query() noexcept {
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mg_nvfp4_mxf4_gemm_kernel<kCfg, kTerms, kF32>,
                                                      int(Tile<kCfg>::kThreads), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return n;
}
template <uint32_t kTerms, bool kF32>
int occ_cfg(uint32_t cfg) noexcept {
    switch (cfg) {
        case kCfg128: return occ_query<kCfg128, kTerms, kF32>();
        case kCfg64: return occ_query<kCfg64, kTerms, kF32>();
        default: return occ_query<kCfg32, kTerms, kF32>();
    }
}
// Resident CTAs / SM (registers AND static SMEM), cached per (device, cfg, terms, out dtype).
int occupancy(int dev, uint32_t cfg, uint32_t terms, bool f32) noexcept {
    static std::atomic<int> s_occ_plus_one[kMaxCachedDevs][kMgMxf4NumTileCfgs][2][2]{};
    const bool cacheable = dev >= 0 && dev < kMaxCachedDevs && cfg < kMgMxf4NumTileCfgs && (terms == 1u || terms == 2u);
    if (cacheable) {
        const int c = s_occ_plus_one[dev][cfg][terms - 1u][f32 ? 1 : 0].load(std::memory_order_relaxed);
        if (c > 0) return c - 1;
    }
    int n = 0;
    if (terms == 1u) n = f32 ? occ_cfg<1u, true>(cfg) : occ_cfg<1u, false>(cfg);
    else n = f32 ? occ_cfg<2u, true>(cfg) : occ_cfg<2u, false>(cfg);
    if (cacheable) s_occ_plus_one[dev][cfg][terms - 1u][f32 ? 1 : 0].store(n + 1, std::memory_order_relaxed);
    return n;
}

// Makespan model (relative units; == qw4 v23 tile_cost, GB10-calibrated): the busiest SM runs n = ceil(ctas / sms)
// CTAs in rounds of occ concurrent CTAs; a round of k CTAs (w = k * warps) costs k / sat(w), sat = 1 (>= 16 warps),
// 0.8 (>= 8), 0.6 (fewer). Per CTA: BM / eff(cfg), eff = {1.0, 0.62, 0.38} for BM {128, 64, 32}.
//
// Wave D audit (GB10: 48 SMs; occ BM 128 = 2 for T = 1 and 2 — SMEM table above, <= 128 regs by launch bounds;
// BM 64 = 2..3; BM 32 = 4). Costs (BM 128 | BM 64 | BM 32), MG-1.5 TP=2 [N, K]:
//   gx 52 ([6656, 6656] / [6656, 2048] / [6656, 9984]): M 1024 1184 | 1858 | 3010, M 2048 2304 | 3639 | ...,
//                                                       M 4096 4512 | 7226 | ...                      => BM 128
//   gx 78 ([9984, 6656]):                               M 1024 1696 | 2684, M 2048 3328 | 5368          => BM 128
//   gx 16 ([2048, 6656]):                               M 1024  416 |  619 | 989, M 2048 768 | 1161     => BM 128
//   gx  1 ([128, 6656]):                                M 1024 / 2048  160 | 129 | 140 / 210 => BM 64 (16 / 32 CTAs
//                                                       on 48 SMs beat 8 / 16), M 4096 160 | 206        => BM 128
// BM 64 is therefore never picked for [6656, 9984] or [2048, 6656] at M = 1024..2048 (it is picked only for the tiny
// gx = 1 grid, where it doubles the busy SMs), and T does not change any pick => no retune (selection unchanged).
double tile_cost(uint32_t cfg, uint64_t ctas, int occ, int sms) noexcept {
    static constexpr double   kEff[kMgMxf4NumTileCfgs]   = {1.0, 0.62, 0.38};
    static constexpr uint32_t kBMs[kMgMxf4NumTileCfgs]   = {128u, 64u, 32u};
    static constexpr uint32_t kWarps[kMgMxf4NumTileCfgs] = {8u, 8u, 4u};
    const uint64_t            o = uint64_t(occ < 1 ? 1 : occ);
    const uint64_t            s = uint64_t(sms < 1 ? 1 : sms);
    const uint64_t            n = (ctas + s - 1u) / s;
    auto                      sat = [&](uint64_t k) -> double {
        const uint64_t w = k * kWarps[cfg];
        return w >= 16u ? 1.0 : (w >= 8u ? 0.8 : 0.6);
    };
    const uint64_t full = n / o;
    const uint64_t rem  = n % o;
    double         u    = double(full * o) / sat(o);
    if (rem != 0u) u += double(rem) / sat(rem);
    return u * double(kBMs[cfg]) / kEff[cfg];
}

uint32_t choose_cfg(uint32_t terms, bool f32, uint32_t gx, uint32_t rows, int dev, int sms) noexcept {
    static constexpr uint32_t kBMs[kMgMxf4NumTileCfgs] = {128u, 64u, 32u};
    uint32_t                  best                     = kCfg64;
    double                    best_cost                = 0.0;
    bool                      have                     = false;
    for (uint32_t c = 0u; c < kMgMxf4NumTileCfgs; ++c) {
        const int occ = occupancy(dev, c, terms, f32);
        if (occ <= 0) continue;
        const uint64_t ctas = uint64_t(gx) * ((uint64_t(rows) + kBMs[c] - 1u) / kBMs[c]);
        const double   cost = tile_cost(c, ctas, occ, sms);
        if (!have || cost < best_cost) {
            best      = c;
            best_cost = cost;
            have      = true;
        }
    }
    return best;
}

template <uint32_t kTerms, bool kF32>
void enqueue_gemm_tf(cudaStream_t st, const MgxGemmParams& p, uint32_t cfg, dim3 grid) {
    const bool g2 = (p.k % 128u == 0u);
    if (cfg == kCfg128) {
        if constexpr (kGKt2Eligible<kCfg128, kTerms>) {
            if (g2) {
                mg_nvfp4_mxf4_gemm_kernel<kCfg128, kTerms, kF32, 2u><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(p);
                return;
            }
        }
        mg_nvfp4_mxf4_gemm_kernel<kCfg128, kTerms, kF32, 1u><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(p);
    } else if (cfg == kCfg64) {
        if (g2) {
            mg_nvfp4_mxf4_gemm_kernel<kCfg64, kTerms, kF32, 2u><<<grid, dim3(Tile<kCfg64>::kThreads), 0, st>>>(p);
            return;
        }
        mg_nvfp4_mxf4_gemm_kernel<kCfg64, kTerms, kF32, 1u><<<grid, dim3(Tile<kCfg64>::kThreads), 0, st>>>(p);
    } else {
        if constexpr (kGKt2Eligible<kCfg32, kTerms>) {
            if (g2) {
                mg_nvfp4_mxf4_gemm_kernel<kCfg32, kTerms, kF32, 2u><<<grid, dim3(Tile<kCfg32>::kThreads), 0, st>>>(p);
                return;
            }
        }
        mg_nvfp4_mxf4_gemm_kernel<kCfg32, kTerms, kF32, 1u><<<grid, dim3(Tile<kCfg32>::kThreads), 0, st>>>(p);
    }
}

template <uint32_t kTerms>
void enqueue_qkvg_t(cudaStream_t st, const MgxQkvgParams& p, uint32_t cfg, dim3 grid) {
    if (cfg == kCfg128) mg_nvfp4_mxf4_qkvg_kernel<kCfg128, kTerms><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(p);
    else if (cfg == kCfg64) mg_nvfp4_mxf4_qkvg_kernel<kCfg64, kTerms><<<grid, dim3(Tile<kCfg64>::kThreads), 0, st>>>(p);
    else mg_nvfp4_mxf4_qkvg_kernel<kCfg32, kTerms><<<grid, dim3(Tile<kCfg32>::kThreads), 0, st>>>(p);
}

template <uint32_t kTerms>
void enqueue_gate_up_t(cudaStream_t st, const MgxGateUpParams& p, uint32_t cfg, dim3 grid) {
    // kCfg128 (kMT = 4) holds 2 x 64 FP32 accumulators (128 regs alone -> STACK spill under REG <= 128), so fused
    // gate_up_swiglu runs on kCfg64 (BM=64, kMT=2) or kCfg32 (BM=32, kMT=2) with STACK:0 LOCAL:0.
    if (cfg == kCfg64)
        mg_nvfp4_mxf4_gate_up_swiglu_kernel<kCfg64, kTerms><<<grid, dim3(Tile<kCfg64>::kThreads), 0, st>>>(p);
    else mg_nvfp4_mxf4_gate_up_swiglu_kernel<kCfg32, kTerms><<<grid, dim3(Tile<kCfg32>::kThreads), 0, st>>>(p);
}

template <uint32_t kTerms>
void enqueue_gate_up_bm128_t(cudaStream_t st, const MgxGateUpParams& p, dim3 grid) {
    if constexpr (kTerms == 1u) {
        if ((p.k % 128u) == 0u) {
            mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<1u, 2u><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(p);
            return;
        }
    }
    mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<kTerms, 1u><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(p);
}

template <uint32_t kTerms>
void enqueue_qkvg_bm128_t(cudaStream_t st, const MgxQkvgBm128Params& p, dim3 grid) {
    if constexpr (kTerms == 1u) {
        if ((p.k % 128u) == 0u) {
            mg_nvfp4_mxf4_qkvg_bm128_kernel<1u, 2u><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(p);
            return;
        }
    }
    mg_nvfp4_mxf4_qkvg_bm128_kernel<kTerms, 1u><<<grid, dim3(Tile<kCfg128>::kThreads), 0, st>>>(p);
}

// ---- cuBLASLt plan cache --------------------------------------------------------------------------------------------
struct LtKey {
    uintptr_t handle = 0;
    int       dev    = 0;
    uint32_t  nt = 0, T = 0, K = 0, ldx = 0, ldo = 0, f32 = 0, al_a = 0, al_b = 0, al_c = 0;
    uint64_t  ws = 0;
    bool      same(const LtKey& o) const noexcept {
        return handle == o.handle && dev == o.dev && nt == o.nt && T == o.T && K == o.K && ldx == o.ldx && ldo == o.ldo &&
               f32 == o.f32 && al_a == o.al_a && al_b == o.al_b && al_c == o.al_c && ws == o.ws;
    }
};

// Immutable after construction (host objects only: shared by concurrent callers, destroyed with the last reference).
struct LtPlan {
    cublasLtMatmulDesc_t   op = nullptr;
    cublasLtMatrixLayout_t a  = nullptr;
    cublasLtMatrixLayout_t b  = nullptr;
    cublasLtMatrixLayout_t c  = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    LtPlan()                         = default;
    LtPlan(const LtPlan&)            = delete;
    LtPlan& operator=(const LtPlan&) = delete;
    ~LtPlan() {
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (a != nullptr) cublasLtMatrixLayoutDestroy(a);
        if (op != nullptr) cublasLtMatmulDescDestroy(op);
    }
};

struct LtPref {
    cublasLtMatmulPreference_t p = nullptr;
    LtPref()                         = default;
    LtPref(const LtPref&)            = delete;
    LtPref& operator=(const LtPref&) = delete;
    ~LtPref() {
        if (p != nullptr) cublasLtMatmulPreferenceDestroy(p);
    }
};

constexpr size_t kLtCacheCap = 256;

class LtPlanCache {
public:
    std::shared_ptr<const LtPlan> find(const LtKey& k) {
        std::lock_guard<std::mutex> lk(mu_);
        for (Entry& e : entries_) {
            if (e.key.same(k)) {
                e.tick = ++tick_;
                return e.plan;
            }
        }
        return nullptr;
    }
    void insert(const LtKey& k, std::shared_ptr<const LtPlan> plan) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Entry& e : entries_) {
            if (e.key.same(k)) return;  // a concurrent miss already inserted an equivalent plan
        }
        if (entries_.size() < kLtCacheCap) {
            entries_.push_back(Entry{k, std::move(plan), ++tick_});
            return;
        }
        size_t lru = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].tick < entries_[lru].tick) lru = i;
        }
        entries_[lru] = Entry{k, std::move(plan), ++tick_};  // in-flight users keep their shared_ptr
    }
    uint64_t size() {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

private:
    struct Entry {
        LtKey                         key;
        std::shared_ptr<const LtPlan> plan;
        uint64_t                      tick = 0;
    };
    std::mutex         mu_;
    std::vector<Entry> entries_;
    uint64_t           tick_ = 0;
};

// Intentionally leaked (no static-destruction-order hazard against the cuBLASLt library at exit).
LtPlanCache& lt_cache() {
    static LtPlanCache* c = new LtPlanCache();
    return *c;
}
std::atomic<uint64_t> g_lt_hits{0u};
std::atomic<uint64_t> g_lt_misses{0u};

// C[nt x T, ld ldo] (column-major view of row-major out[T, ldo] at column n0) = alpha * Wt^T (nt x K) * X^T (K x T).
Status lt_make_plan(const char* fn, cublasLtHandle_t h, const LtKey& k, std::shared_ptr<const LtPlan>* out) {
    auto p = std::make_shared<LtPlan>();
    if (Status st = lt_status(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F), fn, "MatmulDescCreate");
        !st.ok())
        return st;
    const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    if (Status st = lt_status(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)),
                              fn, "TRANSA");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)),
                              fn, "TRANSB");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, k.K, k.nt, int64_t(k.K)), fn, "layout A");
        !st.ok())
        return st;
    if (Status st = lt_status(cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, k.K, k.T, int64_t(k.ldx)), fn, "layout B");
        !st.ok())
        return st;
    if (Status st = lt_status(
            cublasLtMatrixLayoutCreate(&p->c, k.f32 != 0u ? CUDA_R_32F : CUDA_R_16BF, k.nt, k.T, int64_t(k.ldo)), fn,
            "layout C");
        !st.ok())
        return st;
    LtPref pref;
    if (Status st = lt_status(cublasLtMatmulPreferenceCreate(&pref.p), fn, "PreferenceCreate"); !st.ok()) return st;
    const uint64_t ws_b = k.ws;
    if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(pref.p, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                                   &ws_b, sizeof(ws_b)),
                              fn, "pref workspace");
        !st.ok())
        return st;
    // ONE output rounding: split-K partials must be reduced in the FP32 compute type. Without this mask the heuristic
    // may pick INPLACE / OUTPUT_TYPE split-K for small-N tall-K tiles, summing partials in BF16 (several BF16
    // roundings: breaks the FP32-accumulate contract vs mg_nvfp4_gemv_exact) and, for INPLACE, using atomics (breaks
    // bitwise repeatability). NONE (no split-K) is 0 and stays allowed.
    const uint32_t red_mask = static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
    if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(pref.p, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                                   &red_mask, sizeof(red_mask)),
                              fn, "pref reduction scheme");
        !st.ok())
        return st;
    const uint32_t als[4] = {k.al_a, k.al_b, k.al_c, k.al_c};
    const cublasLtMatmulPreferenceAttributes_t attrs[4] = {
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
    for (uint32_t i = 0; i < 4u; ++i) {
        if (Status st = lt_status(cublasLtMatmulPreferenceSetAttribute(pref.p, attrs[i], &als[i], sizeof(als[i])), fn,
                                  "pref alignment");
            !st.ok())
            return st;
    }
    cublasLtMatmulHeuristicResult_t res{};
    int                             found = 0;
    if (Status st = lt_status(cublasLtMatmulAlgoGetHeuristic(h, p->op, p->a, p->b, p->c, p->c, pref.p, 1, &res, &found),
                              fn, "AlgoGetHeuristic");
        !st.ok())
        return st;
    if (found < 1) return unsupported(fn, "cuBLASLt found no algorithm for this shape / alignment");
    p->algo = res.algo;
    *out    = std::move(p);
    return Status::Ok();
}

// ---- Test-only attribute probe --------------------------------------------------------------------------------------
struct AttrAcc {
    uint32_t max_local = 0, max_regs = 0, n = 0;
    Status   st        = Status::Ok();
};
template <typename F>
void probe(F* fn, const char* name, AttrAcc* acc) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        if (acc->st.ok()) acc->st = Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
    } else {
        acc->max_local = std::max<uint32_t>(acc->max_local, static_cast<uint32_t>(fa.localSizeBytes));
        acc->max_regs  = std::max<uint32_t>(acc->max_regs, static_cast<uint32_t>(fa.numRegs));
    }
    ++acc->n;
}
template <uint32_t kTerms>
void probe_quant(AttrAcc* a) {
    probe(mg_nvfp4_mxf4_quant_kernel<kTerms, 128u, 1u>, "mg_nvfp4_mxf4_quant_kernel<128x1>", a);
    probe(mg_nvfp4_mxf4_quant_kernel<kTerms, 128u, 2u>, "mg_nvfp4_mxf4_quant_kernel<128x2>", a);
    probe(mg_nvfp4_mxf4_quant_kernel<kTerms, 128u, 4u>, "mg_nvfp4_mxf4_quant_kernel<128x4>", a);
    probe(mg_nvfp4_mxf4_quant_kernel<kTerms, 256u, 3u>, "mg_nvfp4_mxf4_quant_kernel<256x3>", a);
    probe(mg_nvfp4_mxf4_quant_kernel<kTerms, 256u, 4u>, "mg_nvfp4_mxf4_quant_kernel<256x4>", a);
    probe(mg_nvfp4_mxf4_quant_kernel<kTerms, 512u, 3u>, "mg_nvfp4_mxf4_quant_kernel<512x3>", a);
    probe(mg_nvfp4_mxf4_quant_wide_kernel<kTerms>, "mg_nvfp4_mxf4_quant_wide_kernel", a);
    probe(mg_nvfp4_mxf4_norm_quant_kernel<kTerms, 1u>, "mg_nvfp4_mxf4_norm_quant_kernel<1>", a);
    probe(mg_nvfp4_mxf4_norm_quant_kernel<kTerms, 2u>, "mg_nvfp4_mxf4_norm_quant_kernel<2>", a);
    probe(mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 1u, false>, "mg_nvfp4_mxf4_res_norm_quant_kernel<1>", a);
    probe(mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 2u, false>, "mg_nvfp4_mxf4_res_norm_quant_kernel<2>", a);
    probe(mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 1u, true>, "mg_nvfp4_mxf4_res_norm_quant_kernel<1,vec>", a);
    probe(mg_nvfp4_mxf4_res_norm_quant_kernel<kTerms, 2u, true>, "mg_nvfp4_mxf4_res_norm_quant_kernel<2,vec>", a);
    probe(mg_nvfp4_mxf4_res_norm_quant_reg_kernel<kTerms, 1u>, "mg_nvfp4_mxf4_res_norm_quant_reg_kernel<1>", a);
    probe(mg_nvfp4_mxf4_res_norm_quant_reg_kernel<kTerms, 2u>, "mg_nvfp4_mxf4_res_norm_quant_reg_kernel<2>", a);
}
template <uint32_t kOp, uint32_t kTerms>
void probe_glu(AttrAcc* a) {
    probe(mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 128u, 1u>, "mg_nvfp4_mxf4_glu_quant_kernel<128x1>", a);
    probe(mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 128u, 2u>, "mg_nvfp4_mxf4_glu_quant_kernel<128x2>", a);
    probe(mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 128u, 4u>, "mg_nvfp4_mxf4_glu_quant_kernel<128x4>", a);
    probe(mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 256u, 3u>, "mg_nvfp4_mxf4_glu_quant_kernel<256x3>", a);
    probe(mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 256u, 4u>, "mg_nvfp4_mxf4_glu_quant_kernel<256x4>", a);
    probe(mg_nvfp4_mxf4_glu_quant_kernel<kOp, kTerms, 512u, 3u>, "mg_nvfp4_mxf4_glu_quant_kernel<512x3>", a);
}
template <uint32_t kCfg>
void probe_gemm(AttrAcc* a) {
    probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 1u, false, 1u>, "mg_nvfp4_mxf4_gemm_kernel<T1,bf16,g1>", a);
    probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 1u, true, 1u>, "mg_nvfp4_mxf4_gemm_kernel<T1,f32,g1>", a);
    probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 2u, false, 1u>, "mg_nvfp4_mxf4_gemm_kernel<T2,bf16,g1>", a);
    probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 2u, true, 1u>, "mg_nvfp4_mxf4_gemm_kernel<T2,f32,g1>", a);
    if constexpr (kGKt2Eligible<kCfg, 1u>) {
        probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 1u, false, 2u>, "mg_nvfp4_mxf4_gemm_kernel<T1,bf16,g2>", a);
        probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 1u, true, 2u>, "mg_nvfp4_mxf4_gemm_kernel<T1,f32,g2>", a);
    }
    if constexpr (kGKt2Eligible<kCfg, 2u>) {
        probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 2u, false, 2u>, "mg_nvfp4_mxf4_gemm_kernel<T2,bf16,g2>", a);
        probe(mg_nvfp4_mxf4_gemm_kernel<kCfg, 2u, true, 2u>, "mg_nvfp4_mxf4_gemm_kernel<T2,f32,g2>", a);
    }
    probe(mg_nvfp4_mxf4_qkvg_kernel<kCfg, 1u>, "mg_nvfp4_mxf4_qkvg_kernel<T1>", a);
    probe(mg_nvfp4_mxf4_qkvg_kernel<kCfg, 2u>, "mg_nvfp4_mxf4_qkvg_kernel<T2>", a);
    if constexpr (kCfg != kCfg128) {
        probe(mg_nvfp4_mxf4_gate_up_swiglu_kernel<kCfg, 1u>, "mg_nvfp4_mxf4_gate_up_swiglu_kernel<T1>", a);
        probe(mg_nvfp4_mxf4_gate_up_swiglu_kernel<kCfg, 2u>, "mg_nvfp4_mxf4_gate_up_swiglu_kernel<T2>", a);
    } else {
        probe(mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<1u, 1u>, "mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<T1,g1>", a);
        probe(mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<1u, 2u>, "mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<T1,g2>", a);
        probe(mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<2u, 1u>, "mg_nvfp4_mxf4_gate_up_swiglu_bm128_kernel<T2,g1>", a);
        probe(mg_nvfp4_mxf4_qkvg_bm128_kernel<1u, 1u>, "mg_nvfp4_mxf4_qkvg_bm128_kernel<T1,g1>", a);
        probe(mg_nvfp4_mxf4_qkvg_bm128_kernel<1u, 2u>, "mg_nvfp4_mxf4_qkvg_bm128_kernel<T1,g2>", a);
        probe(mg_nvfp4_mxf4_qkvg_bm128_kernel<2u, 1u>, "mg_nvfp4_mxf4_qkvg_bm128_kernel<T2,g1>", a);
    }
}

}  // namespace mxf4_impl

// =====================================================================================================================
// Public entry points
// =====================================================================================================================
bool mg_nvfp4_prefill_mxf4_enabled() noexcept {
    const char* v = std::getenv(kMgNoMxf4PrefillEnv);
    return !(v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0'));
}

bool mg_prefill_fused_quant_enabled() noexcept {
    const char* v = std::getenv(kMgNoPrefillFusedQuantEnv);
    return !(v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0'));
}

bool mg_nvfp4_prefill_mxf4_device_ok() noexcept {
    int cc = 0, sms = 0;
    return mxf4_impl::device_info(&cc, &sms, nullptr) && cc >= 120;
}

Status mg_nvfp4_prefill_mxf4_quant_rows_slice(cudaStream_t stream, const uint16_t* x_bf16, uint32_t strip_rows,
                                              uint32_t dst_row_off, uint32_t total_rows, uint32_t k, uint32_t terms,
                                              void* scratch, uint64_t scratch_bytes, MgMxf4Rows* out, uint32_t ldx,
                                              uint32_t rows_zero) {
    using namespace mxf4_impl;
    constexpr const char* fn = "mg_nvfp4_prefill_mxf4_quant_rows_slice";
    if (out == nullptr) return bad(fn, "null out");
    if (terms != 1u && terms != 2u) return bad(fn, "terms must be 1 or 2");
    if (total_rows == 0u) {
        if (strip_rows != 0u || dst_row_off != 0u || rows_zero != 0u)
            return bad(fn, "strip_rows / dst_row_off / rows_zero must be 0 when total_rows == 0");
        *out = MgMxf4Rows{static_cast<const uint8_t*>(scratch), mg_nvfp4_prefill_mxf4_layout(0u, k, terms)};
        return Status::Ok();
    }
    if (total_rows > kMgMaxPrefillRows) return bad(fn, "total_rows > kMgMaxPrefillRows");
    if (strip_rows == 0u) return bad(fn, "strip_rows must be > 0 when total_rows > 0");
    if ((dst_row_off % 64u) != 0u) return bad(fn, "dst_row_off must be a multiple of 64");
    if (uint64_t(dst_row_off) + strip_rows > total_rows) return bad(fn, "dst_row_off + strip_rows > total_rows");
    if (x_bf16 == nullptr || scratch == nullptr) return bad(fn, "null x / scratch");
    if (!mg_nvfp4_prefill_mxf4_x_eligible(x_bf16, k, ldx))
        return unsupported(fn, "needs 64 <= k <= kMgMxf4MaxK, k % 64 == 0, 16-byte aligned x, ldx >= k, ldx % 8 == 0");
    const uint32_t     lx          = ldx == 0u ? k : ldx;
    const MgMxf4Layout l           = mg_nvfp4_prefill_mxf4_layout(total_rows, k, terms);
    const bool         final_strip = (dst_row_off + strip_rows == total_rows);
    uint32_t           rz          = dst_row_off + strip_rows;
    if (final_strip) {
        if (rows_zero != 0u && (rows_zero < total_rows || rows_zero > l.rows_padded))
            return bad(fn, "rows_zero must be 0 or in [total_rows, rows_padded]");
        rz = rows_zero == 0u ? l.rows_padded : rows_zero;
    } else if (rows_zero != 0u) {
        return bad(fn, "rows_zero must be 0 on non-final strips");
    }
    if (!aligned(scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (scratch_bytes < l.total) return bad(fn, "scratch_bytes < mg_nvfp4_prefill_mxf4_layout(total_rows, k, terms).total");
    if (overlap(x_bf16, span_bytes(strip_rows, lx, k, 2u), scratch, l.total)) return bad(fn, "x overlaps scratch");
    if (!mg_nvfp4_prefill_mxf4_device_ok()) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    uint8_t* const base = static_cast<uint8_t*>(scratch);
    MgxQuantParams p{};
    p.x           = x_bf16;
    p.q           = base + l.q_off;
    p.s           = reinterpret_cast<uint32_t*>(base + l.s_off);
    p.row_scale   = reinterpret_cast<float*>(base + l.r_off);
    p.q_row       = l.q_row_bytes;
    p.s_term      = l.s_term_bytes / 4u;
    p.s_kt        = l.s_kt_bytes / 4u;
    p.ldx         = lx;
    p.rows        = strip_rows;
    p.dst_row_off = dst_row_off;
    p.rows_zero   = rz;
    p.k           = k;
    const uint32_t variant  = quant_variant(k);
    const uint32_t pad_rows = rz - (dst_row_off + strip_rows);
    const uint32_t grid     = strip_rows + (pad_rows + kMgMxf4PadRowsPerCta - 1u) / kMgMxf4PadRowsPerCta;
    if (terms == 1u) enqueue_quant_t<1u>(stream, p, variant, grid);
    else enqueue_quant_t<2u>(stream, p, variant, grid);
    if (Status st = launch_status(fn); !st.ok()) return st;
    *out = MgMxf4Rows{base, l};
    return Status::Ok();
}

Status mg_nvfp4_prefill_mxf4_quant_rows(cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k,
                                        uint32_t terms, void* scratch, uint64_t scratch_bytes, MgMxf4Rows* out,
                                        uint32_t ldx, uint32_t rows_zero) {
    return mg_nvfp4_prefill_mxf4_quant_rows_slice(stream, x_bf16, rows, 0u, rows, k, terms, scratch, scratch_bytes, out,
                                                  ldx, rows_zero);
}

Status mg_rmsnorm_mxf4_quant_rows(cudaStream_t stream, const void* x, DType x_dtype, const uint16_t* w_bf16, float eps,
                                  bool centered, uint32_t rows, uint32_t k, uint32_t terms, void* scratch,
                                  uint64_t scratch_bytes, MgMxf4Rows* out, uint16_t* x_bf16_out, uint32_t rows_zero) {
    return mxf4_impl::launch_norm_quant("mg_rmsnorm_mxf4_quant_rows", stream, false, x, x_dtype, w_bf16, nullptr,
                                        nullptr, eps, eps, centered, rows, k, terms, scratch, scratch_bytes, out,
                                        x_bf16_out, rows_zero);
}

Status mg_post_norm_res_add_norm_mxf4_quant_rows(cudaStream_t stream, const void* o, DType o_dtype,
                                                 const uint16_t* post_w_bf16, uint16_t* h_inout_bf16,
                                                 const uint16_t* next_w_bf16, uint32_t rows, uint32_t k, float post_eps,
                                                 float next_eps, bool next_centered, uint32_t terms, void* scratch,
                                                 uint64_t scratch_bytes, MgMxf4Rows* out, uint16_t* x_bf16_out,
                                                 uint32_t rows_zero, bool vec_io, bool reg_direct) {
    return mxf4_impl::launch_norm_quant("mg_post_norm_res_add_norm_mxf4_quant_rows", stream, true, o, o_dtype,
                                        post_w_bf16, h_inout_bf16, next_w_bf16, post_eps, next_eps, next_centered, rows,
                                        k, terms, scratch, scratch_bytes, out, x_bf16_out, rows_zero, vec_io,
                                        reg_direct);
}

Status mg_swiglu_mxf4_quant_rows(cudaStream_t stream, const uint16_t* gate_bf16, const uint16_t* up_bf16, uint32_t rows,
                                 uint32_t k, uint32_t terms, void* scratch, uint64_t scratch_bytes, MgMxf4Rows* out,
                                 uint16_t* bf16_out, uint32_t rows_zero) {
    return mxf4_impl::launch_glu_quant("mg_swiglu_mxf4_quant_rows", mxf4_impl::kGluSwiglu, stream, gate_bf16, up_bf16,
                                       rows, k, terms, scratch, scratch_bytes, out, bf16_out, rows_zero);
}

Status mg_attn_gate_mxf4_quant_rows(cudaStream_t stream, const uint16_t* attn_bf16, const uint16_t* g_bf16,
                                    uint32_t rows, uint32_t k, uint32_t terms, void* scratch, uint64_t scratch_bytes,
                                    MgMxf4Rows* out, uint16_t* bf16_out, uint32_t rows_zero) {
    return mxf4_impl::launch_glu_quant("mg_attn_gate_mxf4_quant_rows", mxf4_impl::kGluAttnGate, stream, attn_bf16,
                                       g_bf16, rows, k, terms, scratch, scratch_bytes, out, bf16_out, rows_zero);
}

Status mg_nvfp4_prefill_mxf4_gemm(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w, void* out,
                                  DType out_dtype, uint32_t ldo, int tile_cfg) {
    using namespace mxf4_impl;
    constexpr const char* fn = "mg_nvfp4_prefill_mxf4_gemm";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (l.rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (a.scratch == nullptr || out == nullptr || w.w == nullptr || w.s_block == nullptr) return bad(fn, "null pointer");
    if (tile_cfg < -1 || tile_cfg >= int(kMgMxf4NumTileCfgs)) return bad(fn, "tile_cfg must be -1, 0, 1 or 2");
    {
        const MgMxf4Layout r = mg_nvfp4_prefill_mxf4_layout(l.rows, l.k, l.terms);
        if ((l.terms != 1u && l.terms != 2u) || r.rows_padded != l.rows_padded || r.q_row_bytes != l.q_row_bytes ||
            r.s_off != l.s_off || r.r_off != l.r_off || r.total != l.total || r.nkt != l.nkt ||
            r.s_kt_bytes != l.s_kt_bytes || r.s_term_bytes != l.s_term_bytes)
            return bad(fn, "MgMxf4Rows layout is inconsistent (not produced by mg_nvfp4_prefill_mxf4_quant_rows?)");
    }
    if (!aligned(a.scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (w.k != l.k) return bad(fn, "w.k != quantized activation k");
    if (!mg_nvfp4_prefill_mxf4_eligible(w))
        return unsupported(fn, "needs 64 <= w.k <= kMgMxf4MaxK, w.k % 64 == 0, 16-byte aligned w.w, 4-byte aligned s_block");
    if (ldo == 0u) ldo = w.n;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    const bool     f32 = out_dtype == DType::F32;
    const uint32_t es  = f32 ? 4u : 2u;
    if (!aligned(out, es)) return bad(fn, "out must be aligned to its element size");
    const uint64_t ob = span_bytes(l.rows, ldo, w.n, es);
    if (overlap(out, ob, a.scratch, l.total) || overlap(out, ob, w.w, uint64_t(w.n) * (w.k / 2u)) ||
        overlap(out, ob, w.s_block, uint64_t(w.n) * (w.k / 16u)))
        return bad(fn, "out overlaps the scratch or the weights");
    int cc = 0, sms = 0, dev = 0;
    if (!device_info(&cc, &sms, &dev) || cc < 120) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    MgxGemmParams p{};
    p.aq           = a.scratch + l.q_off;
    p.as           = a.scratch + l.s_off;
    p.a_row        = reinterpret_cast<const float*>(a.scratch + l.r_off);
    p.w            = w.w;
    p.sb           = w.s_block;
    p.out          = out;
    p.aq_row       = l.q_row_bytes;
    p.as_term      = l.s_term_bytes;
    p.as_kt        = l.s_kt_bytes;
    p.scalar_scale = w.scalar_scale;
    p.rows         = l.rows;
    p.n            = w.n;
    p.k            = w.k;
    p.ldo          = ldo;
    p.out_pair     = (aligned(out, 2u * es) && (ldo % 2u) == 0u) ? 1u : 0u;
    const uint32_t gx  = mgx_ceil_div(w.n, kBN);
    const uint32_t cfg = tile_cfg >= 0 ? uint32_t(tile_cfg) : choose_cfg(l.terms, f32, gx, l.rows, dev, sms);
    const uint32_t bm  = cfg == kCfg128 ? 128u : (cfg == kCfg64 ? 64u : 32u);
    const dim3     grid(gx, mgx_ceil_div(l.rows, bm));
    if (l.terms == 1u) {
        if (f32) enqueue_gemm_tf<1u, true>(stream, p, cfg, grid);
        else enqueue_gemm_tf<1u, false>(stream, p, cfg, grid);
    } else {
        if (f32) enqueue_gemm_tf<2u, true>(stream, p, cfg, grid);
        else enqueue_gemm_tf<2u, false>(stream, p, cfg, grid);
    }
    return launch_status(fn);
}

Status mg_nvfp4_prefill_mxf4(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                             DType out_dtype, uint32_t rows, uint32_t terms, void* scratch, uint64_t scratch_bytes,
                             uint32_t ldo, uint32_t ldx) {
    constexpr const char* fn = "mg_nvfp4_prefill_mxf4";
    if (rows == 0u) return Status::Ok();
    // Validate the GEMM side up front so a rejected call enqueues nothing (not even the quantizer).
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return mxf4_impl::unsupported(fn, "out_dtype must be BF16 or F32");
    if (out == nullptr || w.w == nullptr || w.s_block == nullptr) return mxf4_impl::bad(fn, "null pointer");
    if (!mg_nvfp4_prefill_mxf4_eligible(w)) return mxf4_impl::unsupported(fn, "weight not MXF4-eligible");
    const uint32_t lo = ldo == 0u ? w.n : ldo;
    const uint32_t es = out_dtype == DType::F32 ? 4u : 2u;
    if (lo < w.n) return mxf4_impl::bad(fn, "ldo < w.n");
    if (!mxf4_impl::aligned(out, es)) return mxf4_impl::bad(fn, "out must be aligned to its element size");
    if (rows <= kMgMaxPrefillRows && scratch != nullptr) {
        const uint64_t ob = mxf4_impl::span_bytes(rows, lo, w.n, es);
        if (mxf4_impl::overlap(out, ob, scratch, mg_nvfp4_prefill_mxf4_layout(rows, w.k, terms).total) ||
            mxf4_impl::overlap(out, ob, w.w, uint64_t(w.n) * (w.k / 2u)) ||
            mxf4_impl::overlap(out, ob, w.s_block, uint64_t(w.n) * (w.k / 16u)))
            return mxf4_impl::bad(fn, "out overlaps the scratch or the weights");
    }
    MgMxf4Rows a{};
    if (Status st = mg_nvfp4_prefill_mxf4_quant_rows(stream, x_bf16, rows, w.k, terms, scratch, scratch_bytes, &a, ldx);
        !st.ok())
        return st;
    return mg_nvfp4_prefill_mxf4_gemm(stream, a, w, out, out_dtype, ldo, -1);
}

Status mg_nvfp4_prefill_mxf4_qkvg(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& wq,
                                  const MgNvfp4Weight& wk, const MgNvfp4Weight& wv, const MgNvfp4Weight& wg,
                                  uint16_t* q_out, uint16_t* k_out, uint16_t* v_out, uint16_t* g_out) {
    using namespace mxf4_impl;
    constexpr const char* fn = "mg_nvfp4_prefill_mxf4_qkvg";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (l.rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (a.scratch == nullptr || !q_out || !k_out || !v_out || !g_out) return bad(fn, "null pointer");
    if (!aligned(a.scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    {
        const MgMxf4Layout r = mg_nvfp4_prefill_mxf4_layout(l.rows, l.k, l.terms);
        if ((l.terms != 1u && l.terms != 2u) || r.rows_padded != l.rows_padded || r.q_row_bytes != l.q_row_bytes ||
            r.s_off != l.s_off || r.r_off != l.r_off || r.total != l.total || r.nkt != l.nkt ||
            r.s_kt_bytes != l.s_kt_bytes || r.s_term_bytes != l.s_term_bytes)
            return bad(fn, "MgMxf4Rows layout is inconsistent");
    }
    const MgNvfp4Weight* ws[4]   = {&wq, &wk, &wv, &wg};
    uint16_t*            outs[4] = {q_out, k_out, v_out, g_out};
    for (int i = 0; i < 4; ++i) {
        const MgNvfp4Weight& w = *ws[i];
        if (!w.w || !w.s_block) return bad(fn, "null weight pointer");
        if (w.k != l.k) return bad(fn, "w.k != quantized activation k");
        if (!mg_nvfp4_prefill_mxf4_eligible(w)) return unsupported(fn, "weight not MXF4-eligible");
        if (!aligned(outs[i], 2u)) return bad(fn, "out must be 2-byte aligned");
        const uint64_t ob = span_bytes(l.rows, w.n, w.n, 2u);
        if (overlap(outs[i], ob, a.scratch, l.total) || overlap(outs[i], ob, w.w, uint64_t(w.n) * (w.k / 2u)) ||
            overlap(outs[i], ob, w.s_block, uint64_t(w.n) * (w.k / 16u)))
            return bad(fn, "out overlaps scratch or weights");
    }
    int cc = 0, sms = 0, dev = 0;
    if (!device_info(&cc, &sms, &dev) || cc < 120) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    const uint32_t g0 = mgx_ceil_div(wq.n, kBN);
    const uint32_t g1 = g0 + mgx_ceil_div(wk.n, kBN);
    const uint32_t g2 = g1 + mgx_ceil_div(wv.n, kBN);
    const uint32_t g3 = g2 + mgx_ceil_div(wg.n, kBN);
    MgxQkvgParams  p{};
    p.aq      = a.scratch + l.q_off;
    p.as      = a.scratch + l.s_off;
    p.a_row   = reinterpret_cast<const float*>(a.scratch + l.r_off);
    p.aq_row  = l.q_row_bytes;
    p.as_term = l.s_term_bytes;
    p.as_kt   = l.s_kt_bytes;
    p.rows    = l.rows;
    p.k       = l.k;
    p.s0      = {wq.w, wq.s_block, q_out, wq.scalar_scale, wq.n, g0, (aligned(q_out, 4u) && (wq.n % 2u) == 0u) ? 1u : 0u};
    p.s1      = {wk.w, wk.s_block, k_out, wk.scalar_scale, wk.n, g1, (aligned(k_out, 4u) && (wk.n % 2u) == 0u) ? 1u : 0u};
    p.s2      = {wv.w, wv.s_block, v_out, wv.scalar_scale, wv.n, g2, (aligned(v_out, 4u) && (wv.n % 2u) == 0u) ? 1u : 0u};
    p.s3      = {wg.w, wg.s_block, g_out, wg.scalar_scale, wg.n, g3, (aligned(g_out, 4u) && (wg.n % 2u) == 0u) ? 1u : 0u};
    const uint32_t cfg = choose_cfg(l.terms, false, g3, l.rows, dev, sms);
    const uint32_t bm  = cfg == kCfg128 ? 128u : (cfg == kCfg64 ? 64u : 32u);
    const dim3     grid(g3, mgx_ceil_div(l.rows, bm));
    if (l.terms == 1u) enqueue_qkvg_t<1u>(stream, p, cfg, grid);
    else enqueue_qkvg_t<2u>(stream, p, cfg, grid);
    return launch_status(fn);
}

Status mg_nvfp4_prefill_mxf4_qkvg_bm128(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& wq,
                                        const MgNvfp4Weight& wk, const MgNvfp4Weight& wv, const MgNvfp4Weight& wg,
                                        uint16_t* q_out, uint16_t* k_out, uint16_t* v_out, uint16_t* g_out) {
    using namespace mxf4_impl;
    constexpr const char* fn = "mg_nvfp4_prefill_mxf4_qkvg_bm128";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (l.rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (a.scratch == nullptr || !q_out || !k_out || !v_out || !g_out) return bad(fn, "null pointer");
    if (!aligned(a.scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    {
        const MgMxf4Layout r = mg_nvfp4_prefill_mxf4_layout(l.rows, l.k, l.terms);
        if ((l.terms != 1u && l.terms != 2u) || r.rows_padded != l.rows_padded || r.q_row_bytes != l.q_row_bytes ||
            r.s_off != l.s_off || r.r_off != l.r_off || r.total != l.total || r.nkt != l.nkt ||
            r.s_kt_bytes != l.s_kt_bytes || r.s_term_bytes != l.s_term_bytes)
            return bad(fn, "MgMxf4Rows layout is inconsistent");
    }
    const MgNvfp4Weight* ws[4]   = {&wq, &wk, &wv, &wg};
    uint16_t*            outs[4] = {q_out, k_out, v_out, g_out};
    for (int i = 0; i < 4; ++i) {
        const MgNvfp4Weight& w = *ws[i];
        if (!w.w || !w.s_block) return bad(fn, "null weight pointer");
        if (w.k != l.k) return bad(fn, "w.k != quantized activation k");
        if (!mg_nvfp4_prefill_mxf4_eligible(w)) return unsupported(fn, "weight not MXF4-eligible");
        if (!aligned(outs[i], 2u)) return bad(fn, "out must be 2-byte aligned");
        const uint64_t ob = span_bytes(l.rows, w.n, w.n, 2u);
        if (overlap(outs[i], ob, a.scratch, l.total) || overlap(outs[i], ob, w.w, uint64_t(w.n) * (w.k / 2u)) ||
            overlap(outs[i], ob, w.s_block, uint64_t(w.n) * (w.k / 16u)))
            return bad(fn, "out overlaps scratch or weights");
    }
    if (wq.n != wg.n || wk.n != wv.n) return unsupported(fn, "split-column pairs need n(q) == n(gate) and n(k) == n(v)");
    int cc = 0, sms = 0, dev = 0;
    if (!device_info(&cc, &sms, &dev) || cc < 120) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    constexpr uint32_t kColsPerCta = kBN / 2u;
    auto pair = [](const MgNvfp4Weight& wa, const MgNvfp4Weight& wb, uint16_t* oa, uint16_t* ob) {
        MgxQkvgPair r{};
        r.wa       = wa.w;
        r.sba      = wa.s_block;
        r.wb       = wb.w;
        r.sbb      = wb.s_block;
        r.out_a    = oa;
        r.out_b    = ob;
        r.ss_a     = wa.scalar_scale;
        r.ss_b     = wb.scalar_scale;
        r.n        = wa.n;
        r.gx       = mgx_ceil_div(wa.n, kColsPerCta);
        r.out_pair = (aligned(oa, 4u) && aligned(ob, 4u) && (wa.n % 2u) == 0u) ? 1u : 0u;
        return r;
    };
    MgxQkvgBm128Params p{};
    p.aq      = a.scratch + l.q_off;
    p.as      = a.scratch + l.s_off;
    p.a_row   = reinterpret_cast<const float*>(a.scratch + l.r_off);
    p.aq_row  = l.q_row_bytes;
    p.as_term = l.s_term_bytes;
    p.as_kt   = l.s_kt_bytes;
    p.rows    = l.rows;
    p.k       = l.k;
    p.qg      = pair(wq, wg, q_out, g_out);
    p.kv      = pair(wk, wv, k_out, v_out);
    const dim3 grid(p.qg.gx + p.kv.gx, mgx_ceil_div(l.rows, Tile<kCfg128>::kBM));
    if (l.terms == 1u) enqueue_qkvg_bm128_t<1u>(stream, p, grid);
    else enqueue_qkvg_bm128_t<2u>(stream, p, grid);
    return launch_status(fn);
}

Status mg_nvfp4_prefill_mxf4_gate_up_swiglu(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w_gate,
                                            const MgNvfp4Weight& w_up, uint16_t* out_bf16) {
    using namespace mxf4_impl;
    constexpr const char* fn = "mg_nvfp4_prefill_mxf4_gate_up_swiglu";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (l.rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if (a.scratch == nullptr || !out_bf16 || !w_gate.w || !w_gate.s_block || !w_up.w || !w_up.s_block)
        return bad(fn, "null pointer");
    if (!aligned(a.scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    {
        const MgMxf4Layout r = mg_nvfp4_prefill_mxf4_layout(l.rows, l.k, l.terms);
        if ((l.terms != 1u && l.terms != 2u) || r.rows_padded != l.rows_padded || r.q_row_bytes != l.q_row_bytes ||
            r.s_off != l.s_off || r.r_off != l.r_off || r.total != l.total || r.nkt != l.nkt ||
            r.s_kt_bytes != l.s_kt_bytes || r.s_term_bytes != l.s_term_bytes)
            return bad(fn, "MgMxf4Rows layout is inconsistent");
    }
    if (w_gate.n != w_up.n || w_gate.k != l.k || w_up.k != l.k)
        return bad(fn, "w_gate / w_up shape mismatch with quantized activation");
    if (!mg_nvfp4_prefill_mxf4_eligible(w_gate) || !mg_nvfp4_prefill_mxf4_eligible(w_up))
        return unsupported(fn, "weight not MXF4-eligible");
    if (!aligned(out_bf16, 2u)) return bad(fn, "out_bf16 must be 2-byte aligned");
    const uint64_t ob = span_bytes(l.rows, w_gate.n, w_gate.n, 2u);
    if (overlap(out_bf16, ob, a.scratch, l.total) ||
        overlap(out_bf16, ob, w_gate.w, uint64_t(w_gate.n) * (w_gate.k / 2u)) ||
        overlap(out_bf16, ob, w_up.w, uint64_t(w_up.n) * (w_up.k / 2u)))
        return bad(fn, "out_bf16 overlaps scratch or weights");
    int cc = 0, sms = 0, dev = 0;
    if (!device_info(&cc, &sms, &dev) || cc < 120) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    MgxGateUpParams p{};
    p.aq       = a.scratch + l.q_off;
    p.as       = a.scratch + l.s_off;
    p.a_row    = reinterpret_cast<const float*>(a.scratch + l.r_off);
    p.wg       = w_gate.w;
    p.sbg      = w_gate.s_block;
    p.wu       = w_up.w;
    p.sbu      = w_up.s_block;
    p.out      = out_bf16;
    p.aq_row   = l.q_row_bytes;
    p.as_term  = l.s_term_bytes;
    p.as_kt    = l.s_kt_bytes;
    p.ss_g     = w_gate.scalar_scale;
    p.ss_u     = w_up.scalar_scale;
    p.rows     = l.rows;
    p.n        = w_gate.n;
    p.k        = l.k;
    p.out_pair = (aligned(out_bf16, 4u) && (w_gate.n % 2u) == 0u) ? 1u : 0u;
    const uint32_t gx   = mgx_ceil_div(w_gate.n, kBN);
    const uint32_t raw  = choose_cfg(l.terms, false, gx, l.rows, dev, sms);
    const uint32_t cfg  = raw == kCfg128 ? kCfg64 : raw;
    const uint32_t bm   = cfg == kCfg64 ? 64u : 32u;
    const dim3     grid(gx, mgx_ceil_div(l.rows, bm));
    if (l.terms == 1u) enqueue_gate_up_t<1u>(stream, p, cfg, grid);
    else enqueue_gate_up_t<2u>(stream, p, cfg, grid);
    return launch_status(fn);
}

Status mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w_gate,
                                                  const MgNvfp4Weight& w_up, uint16_t* out_bf16, uint32_t row_off,
                                                  uint32_t strip_rows) {
    using namespace mxf4_impl;
    constexpr const char* fn = "mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) {
        if (row_off != 0u || strip_rows != 0u) return bad(fn, "row_off / strip_rows must be 0 when a.layout.rows == 0");
        return Status::Ok();
    }
    if (l.rows > kMgMaxPrefillRows) return bad(fn, "rows > kMgMaxPrefillRows");
    if ((row_off % Tile<kCfg128>::kBM) != 0u) return bad(fn, "row_off must be a multiple of 128");
    if (row_off > l.rows) return bad(fn, "row_off > a.layout.rows");
    const uint32_t run_rows = strip_rows == 0u ? (l.rows - row_off) : strip_rows;
    if (run_rows == 0u) return Status::Ok();
    if (uint64_t(row_off) + run_rows > l.rows) return bad(fn, "row_off + strip_rows > a.layout.rows");
    if (a.scratch == nullptr || !out_bf16 || !w_gate.w || !w_gate.s_block || !w_up.w || !w_up.s_block)
        return bad(fn, "null pointer");
    if (!aligned(a.scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    {
        const MgMxf4Layout r = mg_nvfp4_prefill_mxf4_layout(l.rows, l.k, l.terms);
        if ((l.terms != 1u && l.terms != 2u) || r.rows_padded != l.rows_padded || r.q_row_bytes != l.q_row_bytes ||
            r.s_off != l.s_off || r.r_off != l.r_off || r.total != l.total || r.nkt != l.nkt ||
            r.s_kt_bytes != l.s_kt_bytes || r.s_term_bytes != l.s_term_bytes)
            return bad(fn, "MgMxf4Rows layout is inconsistent");
    }
    if (w_gate.n != w_up.n || w_gate.k != l.k || w_up.k != l.k)
        return bad(fn, "w_gate / w_up shape mismatch with quantized activation");
    if (!mg_nvfp4_prefill_mxf4_eligible(w_gate) || !mg_nvfp4_prefill_mxf4_eligible(w_up))
        return unsupported(fn, "weight not MXF4-eligible");
    if (!aligned(out_bf16, 2u)) return bad(fn, "out_bf16 must be 2-byte aligned");
    const uint64_t ob = span_bytes(run_rows, w_gate.n, w_gate.n, 2u);
    if (overlap(out_bf16, ob, a.scratch, l.total) ||
        overlap(out_bf16, ob, w_gate.w, uint64_t(w_gate.n) * (w_gate.k / 2u)) ||
        overlap(out_bf16, ob, w_gate.s_block, uint64_t(w_gate.n) * (w_gate.k / 16u)) ||
        overlap(out_bf16, ob, w_up.w, uint64_t(w_up.n) * (w_up.k / 2u)) ||
        overlap(out_bf16, ob, w_up.s_block, uint64_t(w_up.n) * (w_up.k / 16u)))
        return bad(fn, "out_bf16 overlaps scratch or weights");
    int cc = 0, sms = 0, dev = 0;
    if (!device_info(&cc, &sms, &dev) || cc < 120) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");

    MgxGateUpParams p{};
    p.aq       = a.scratch + l.q_off;
    p.as       = a.scratch + l.s_off;
    p.a_row    = reinterpret_cast<const float*>(a.scratch + l.r_off);
    p.wg       = w_gate.w;
    p.sbg      = w_gate.s_block;
    p.wu       = w_up.w;
    p.sbu      = w_up.s_block;
    p.out      = out_bf16;
    p.aq_row   = l.q_row_bytes;
    p.as_term  = l.s_term_bytes;
    p.as_kt    = l.s_kt_bytes;
    p.ss_g     = w_gate.scalar_scale;
    p.ss_u     = w_up.scalar_scale;
    p.rows     = run_rows;
    p.row_off  = row_off;
    p.n        = w_gate.n;
    p.k        = l.k;
    p.out_pair = (aligned(out_bf16, 4u) && (w_gate.n % 2u) == 0u) ? 1u : 0u;
    constexpr uint32_t kColsPerCta = kBN / 2u;
    const dim3         grid(mgx_ceil_div(w_gate.n, kColsPerCta), mgx_ceil_div(run_rows, Tile<kCfg128>::kBM));
    if (l.terms == 1u) enqueue_gate_up_bm128_t<1u>(stream, p, grid);
    else enqueue_gate_up_bm128_t<2u>(stream, p, grid);
    return launch_status(fn);
}

uint32_t mg_nvfp4_prefill_mxf4_auto_tile(uint32_t rows, uint32_t n, uint32_t terms, DType out_dtype) noexcept {
    int cc = 0, sms = 0, dev = 0;
    if (rows == 0u || n == 0u || (terms != 1u && terms != 2u) || !mxf4_impl::device_info(&cc, &sms, &dev) || cc < 120)
        return mxf4_impl::kCfg64;
    return mxf4_impl::choose_cfg(terms, out_dtype == DType::F32, mxf4_impl::mgx_ceil_div(n, mxf4_impl::kBN), rows, dev,
                                 sms);
}

Status mg_nvfp4_prefill_cublaslt_cached(cudaStream_t stream, void* cublaslt_handle, const uint16_t* x_bf16,
                                        const MgNvfp4Weight& w, void* out, DType out_dtype, uint32_t t_rows,
                                        uint16_t* w_scratch_bf16, uint64_t w_scratch_bytes, void* lt_workspace,
                                        uint64_t lt_workspace_bytes, uint32_t ldo, uint32_t ldx) {
    using namespace mxf4_impl;
    constexpr const char* fn = "mg_nvfp4_prefill_cublaslt_cached";
    if (t_rows == 0u) return Status::Ok();
    if (t_rows > kMgMaxPrefillRows) return bad(fn, "t_rows > kMgMaxPrefillRows");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (cublaslt_handle == nullptr) return bad(fn, "null cuBLASLt handle");
    if (x_bf16 == nullptr || out == nullptr || w.w == nullptr || w.s_block == nullptr || w_scratch_bf16 == nullptr)
        return bad(fn, "null pointer");
    if (w.n == 0u || w.k == 0u || w.k % 16u != 0u) return bad(fn, "w.n == 0 or w.k % 16 != 0");
    if (!aligned(w_scratch_bf16, 4u)) return bad(fn, "w_scratch_bf16 must be 4-byte aligned");
    if (!aligned(x_bf16, 2u)) return bad(fn, "x must be 2-byte aligned");
    if (ldx == 0u) ldx = w.k;
    if (ldx < w.k) return bad(fn, "ldx < w.k");
    if (ldo == 0u) ldo = w.n;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    const bool     f32 = out_dtype == DType::F32;
    const uint32_t es  = f32 ? 4u : 2u;
    if (!aligned(out, es)) return bad(fn, "out must be aligned to its element size");
    const uint64_t cap_rows = w_scratch_bytes / mg_nvfp4_gemm_prefill_scratch_bytes(1u, w.k);
    uint32_t       n_tile   = 0u;
    if (cap_rows >= w.n) n_tile = w.n;
    else n_tile = static_cast<uint32_t>(cap_rows / 16u) * 16u;
    if (n_tile == 0u || (n_tile < 16u && n_tile < w.n)) return bad(fn, "w_scratch_bytes holds < 16 weight rows");
    {
        const uint64_t ob = span_bytes(t_rows, ldo, w.n, es);
        if (overlap(out, ob, x_bf16, span_bytes(t_rows, ldx, w.k, 2u)) ||
            overlap(out, ob, w_scratch_bf16, mg_nvfp4_gemm_prefill_scratch_bytes(n_tile, w.k)) ||
            overlap(w_scratch_bf16, mg_nvfp4_gemm_prefill_scratch_bytes(n_tile, w.k), x_bf16,
                    span_bytes(t_rows, ldx, w.k, 2u)))
            return bad(fn, "out / x / w_scratch overlap");
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return Status::Err(ErrorCode::BackendError, std::string(fn) + ": cudaGetDevice failed");
    }
    const auto     h    = static_cast<cublasLtHandle_t>(cublaslt_handle);
    const uint64_t ws_b = lt_workspace != nullptr ? lt_workspace_bytes : 0u;
    for (uint32_t n0 = 0; n0 < w.n; n0 += n_tile) {
        const uint32_t nt    = mgx_minu(n_tile, w.n - n0);
        const uint64_t pairs = uint64_t(nt) * (w.k / 2u);
        const uint64_t blk   = (pairs + 255u) / 256u;
        const uint32_t grid  = static_cast<uint32_t>(blk < 65535ull * 8ull ? blk : 65535ull * 8ull);
        mg_nvfp4_mxf4_fb_dequant_kernel<<<grid, 256u, 0, stream>>>(w.w, w.s_block, w.k, n0, nt,
                                                                    reinterpret_cast<uint32_t*>(w_scratch_bf16));
        if (Status st = launch_status(fn); !st.ok()) return st;
        void*  c = static_cast<uint8_t*>(out) + uint64_t(n0) * es;
        LtKey  key{};
        key.handle = reinterpret_cast<uintptr_t>(cublaslt_handle);
        key.dev    = dev;
        key.nt     = nt;
        key.T      = t_rows;
        key.K      = w.k;
        key.ldx    = ldx;
        key.ldo    = ldo;
        key.f32    = f32 ? 1u : 0u;
        key.al_a   = align_of(w_scratch_bf16);
        key.al_b   = align_of(x_bf16);
        key.al_c   = align_of(c);
        key.ws     = ws_b;
        std::shared_ptr<const LtPlan> plan = lt_cache().find(key);
        if (plan != nullptr) {
            g_lt_hits.fetch_add(1u, std::memory_order_relaxed);
        } else {
            g_lt_misses.fetch_add(1u, std::memory_order_relaxed);
            if (Status st = lt_make_plan(fn, h, key, &plan); !st.ok()) return st;
            lt_cache().insert(key, plan);
        }
        const float alpha = w.scalar_scale, beta = 0.0f;
        if (Status st = lt_status(cublasLtMatmul(h, plan->op, &alpha, w_scratch_bf16, plan->a, x_bf16, plan->b, &beta, c,
                                                 plan->c, c, plan->c, &plan->algo, ws_b != 0u ? lt_workspace : nullptr,
                                                 ws_b, stream),
                                  fn, "cublasLtMatmul");
            !st.ok())
            return st;
    }
    return Status::Ok();
}

void mg_nvfp4_prefill_cublaslt_cache_stats(uint64_t* hits, uint64_t* misses, uint64_t* entries) noexcept {
    if (hits != nullptr) *hits = mxf4_impl::g_lt_hits.load(std::memory_order_relaxed);
    if (misses != nullptr) *misses = mxf4_impl::g_lt_misses.load(std::memory_order_relaxed);
    if (entries != nullptr) {
        try {
            *entries = mxf4_impl::lt_cache().size();
        } catch (...) {
            *entries = 0u;
        }
    }
}

Status mg_prefill_mxf4_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    mxf4_impl::AttrAcc a;
    mxf4_impl::probe_quant<1u>(&a);
    mxf4_impl::probe_quant<2u>(&a);
    mxf4_impl::probe_glu<mxf4_impl::kGluSwiglu, 1u>(&a);
    mxf4_impl::probe_glu<mxf4_impl::kGluSwiglu, 2u>(&a);
    mxf4_impl::probe_glu<mxf4_impl::kGluAttnGate, 1u>(&a);
    mxf4_impl::probe_glu<mxf4_impl::kGluAttnGate, 2u>(&a);
    mxf4_impl::probe_gemm<mxf4_impl::kCfg128>(&a);
    mxf4_impl::probe_gemm<mxf4_impl::kCfg64>(&a);
    mxf4_impl::probe_gemm<mxf4_impl::kCfg32>(&a);
    mxf4_impl::probe(mxf4_impl::mg_nvfp4_mxf4_fb_dequant_kernel, "mg_nvfp4_mxf4_fb_dequant_kernel", &a);
    if (max_local_bytes != nullptr) *max_local_bytes = a.max_local;
    if (max_regs != nullptr) *max_regs = a.max_regs;
    if (num_kernels != nullptr) *num_kernels = a.n;
    return a.st;
}

}  // namespace stator::muse_glimmer::kernels
