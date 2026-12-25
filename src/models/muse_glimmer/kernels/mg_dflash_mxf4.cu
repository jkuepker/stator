// src/models/muse_glimmer/kernels/mg_dflash_mxf4.cu — Muse-Glimmer DFlash-2 drafter native SM121 (`sm_121a`) W4A4
// kernels: 16-row activation quantizer, mxf4nvf4 block_scale m16n8k64 linear / Q|K|V / paired gate+up+SwiGLU, the
// persistent lm_head -> top-16 head, and the BF16 -> NVFP4 weight quantizer. Contract: mg_dflash_mxf4.hpp.
//
// Compilation: the file name does not match `(_mma|_prefill|_screen)$`, so CudaBlackwell.cmake builds it IEEE-strict.
// Every value-defining FP operation is an integer bit operation or explicit non-ftz PTX (mul.rn / add.rn / div.rn /
// fma.rn .f32), comparisons of top-16 candidates use integer sort keys, and the SwiGLU exp is libdevice __nv_expf =>
// outputs are independent of the TU flags.
//
// Fragment / scale operand map of mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (gid = lane / 4,
// tig = lane % 4; == mg_prefill_mxf4.cu):
//   a[0] = A[gid][k 8 tig .. +7], a[1] = A[gid + 8][same], a[2] = A[gid][32 + 8 tig ..], a[3] = A[gid + 8][32 + ..]
//   b[0] = B[col gid][k 8 tig .. +7], b[1] = B[col gid][32 + 8 tig ..]
//   scale-a = UE4M3 x4 word of row gid + 8 (tig & 1), scale-b = word of column gid; byte j = block j of the k-tile.
//
// Wave G2c structure (== mg_verify_mxf4.cu BM 16, the 202-218 GB/s GB10 pattern; Wave F3's CTA-ring version ran at
// ~140-155 GB/s because (a) every 256-k stage ended in a __syncthreads, so the CTA advanced at the pace of its slowest
// warp with only 2 stages in flight, (b) each CTA re-staged the quantized activation through cp.async + SMEM per stage
// (50 % of the weight bytes at BN 32, 2x at BN 8), and (c) the head merged into SMEM lists behind two CTA barriers per
// 64-column tile):
//   * every warp owns a PRIVATE ring of 256-k weight groups: stage = E2M1 [rows][128 B] (16 B chunk c of row lr at
//     slot c ^ (lr & 7): conflict-free cp.async + ldmatrix) + block-scale chunks [rows][16 B] (the 4 scale words of a
//     weight row for the group: k % 256 == 0 and a 16 B aligned s_block). wait_group + __syncwarp publish group i and
//     retire the warp's reads of the slot refilled next; NO CTA barrier in the main loop.
//   * A fragments / scale words: 32-bit ld.global.nc straight from the compact activation scratch (L1 / L2 resident).
//   * the only CTA barrier of a GEMM is the end-of-kernel K-split reduction (cfgs 1 / 2); the head has one at its end.

#include "mg_dflash_mxf4.hpp"

#include "mg_dflash_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

// libdevice IEEE expf (== what the strict mg_exact.cu `expf` lowers to; see mg_prefill_mxf4.cu).
extern "C" __device__ float __nv_expf(float);

namespace stator::muse_glimmer::kernels {

namespace mg_dfx {

constexpr uint32_t kThreads    = kMgDfMxf4Threads;  // 4 independent warps
constexpr uint32_t kGroupKt    = kMgDfMxf4GroupKt;  // k-tiles per weight group (warp-ring stage)
constexpr uint32_t kQThreads   = 256;               // quantizer CTA
constexpr uint32_t kHeadBN     = kMgDfMxf4HeadBN;
constexpr uint32_t kLS         = kMgDfMxf4ListStride;
constexpr uint32_t kFull       = 0xFFFFFFFFu;
constexpr uint32_t kModeBf16   = 0u;
constexpr uint32_t kModeF32    = 1u;
constexpr uint32_t kModeSwiglu = 2u;
static_assert(kThreads == 32u * kMgDfMxf4Warps && kMgDfMxf4Warps == 4u, "4 warps");
static_assert(kMgDfMxf4KAlign == 64u * kGroupKt && kGroupKt == 4u, "weight group == 4 k-tiles == 8 x 16 B per row");
static_assert(kMgDfMxf4HeadCtas == kMgDfHeadCtas, "same list count / scratch formula as the W4A16 fused head");
static_assert(kHeadBN == 16u * kMgDfMxf4Warps, "head CTA round = 4 warps x 2 n8 subtiles");
static_assert(kMgDfTopK == 16u && kLS >= kMgDfTopK && kLS % 2u == 1u, "odd list stride: conflict-free per-row lists");

// Warp-ring tile of kRows weight rows (8 = n8, 16 = n8 pair) and kStages groups (plain in-class arithmetic; pinned to
// the mg_dflash_mxf4.hpp helpers by the static_asserts below).
template <uint32_t kRows, uint32_t kStages>
struct Ring {
    static_assert(kRows == 8u || kRows == 16u, "n8 / n8 pair");
    static constexpr uint32_t kQBytes = kRows * kGroupKt * 32u;    // E2M1 [rows][128 B]
    static constexpr uint32_t kStage  = kQBytes + kRows * 16u;     // + scale chunks [rows][16 B]
    static constexpr uint32_t kBytes  = kStages * kStage;          // one warp
    static constexpr uint32_t kQi     = kRows * 8u / 32u;          // 16 B E2M1 chunks per lane per group
    static_assert(kStage % 128u == 0u && kQBytes % 128u == 0u, "stages / sections stay 128 B aligned");
    static_assert(kStages >= 2u && kQi * 32u == kRows * 8u, "ring depth / loader coverage");
};
template <uint32_t kNT>
struct GemmCfg {
    static constexpr uint32_t kStages  = kNT == 2u ? kMgDfMxf4PairStages : kMgDfMxf4BodyStages;
    using R                            = Ring<8u * kNT, kStages>;
    static constexpr uint32_t kBytes   = kMgDfMxf4Warps * R::kBytes;
    static constexpr uint32_t kMinCtas = mg_df_mxf4_min_ctas_for_smem(kBytes);
    static_assert(kBytes == mg_df_mxf4_gemm_smem_bytes(kNT == 2u), "kernel tile == header arithmetic");
    static_assert(kBytes <= kMgDfMxf4StaticSmemMax, "static SMEM <= 48 KiB (no opt-in)");
    static_assert(kMinCtas * (kBytes + kMgDfMxf4SmemResCta) <= kMgDfMxf4SmemPerSm, "min CTAs fit 100 KiB / SM");
    static_assert(3u * 4u * 32u * 4u * kNT <= kBytes, "K-split partials (<= 3 warps x kNT x 4 x 32 words) fit");
};
struct HeadCfg {
    using R                             = Ring<16u, kMgDfMxf4HeadStages>;
    static constexpr uint32_t kListB    = kMgDfMxf4Rows * kLS * 4u;  // one array (values or ids) of one warp
    static constexpr uint32_t kWarpB    = R::kBytes + 2u * kListB;
    static constexpr uint32_t kBytes    = kMgDfMxf4Warps * kWarpB;
    static constexpr uint32_t kMinCtas  = mg_df_mxf4_min_ctas_for_smem(kBytes);
    static_assert(kListB == mg_df_mxf4_head_list_bytes() && kWarpB == mg_df_mxf4_head_warp_bytes() &&
                      kBytes == mg_df_mxf4_head_smem_bytes(),
                  "kernel tile == header arithmetic");
    static_assert(kBytes <= kMgDfMxf4StaticSmemMax, "static SMEM <= 48 KiB (no opt-in)");
    static_assert(kMinCtas * (kBytes + kMgDfMxf4SmemResCta) <= kMgDfMxf4SmemPerSm, "min CTAs fit 100 KiB / SM");
    static_assert(kMinCtas * 48u >= kMgDfMxf4HeadCtas, "every persistent CTA resident at once on 48 SMs");
    static_assert(R::kBytes % 16u == 0u && kListB % 16u == 0u && kWarpB % 128u == 0u, "aligned warp regions");
};
// Audit: n8 18432 B (4 x 4 x 1152) -> 5 CTAs / SM; n8 pair 27648 B (4 x 3 x 2304) -> 3; head 45568 B -> 2.
static_assert(GemmCfg<1u>::kBytes == 18432u && GemmCfg<1u>::kMinCtas == 5u && GemmCfg<2u>::kBytes == 27648u &&
                  GemmCfg<2u>::kMinCtas == 3u && HeadCfg::kBytes == 45568u && HeadCfg::kMinCtas == 2u,
              "audit table");

struct DfxQuantParams {
    const uint16_t* x;
    uint8_t*        q;
    uint32_t*       s;
    float*          rs;
    uint32_t        q_row;
    uint32_t        ldx;
    uint32_t        rows;
    uint32_t        k;
};

struct DfxConv0QuantParams {
    DfxQuantParams  q;       // q.q, q.s, q.rs, q.q_row, q.rows, q.k (= hidden)
    const uint16_t* x;       // [rows, H] BF16, 16 B aligned
    const uint16_t* kp;      // [rows, 2 * conv_k * G] BF16, 2 B aligned
    const uint16_t* base;    // [2, conv_k, H] BF16, 16 B aligned (side 0 = [0..conv_k-1, H])
    uint32_t        conv_k;  // 1 | 2
    uint32_t        G;       // H / conv_g
    uint32_t        conv_g;  // > 0, H % conv_g == 0
};

struct DfxConv1QuantParams {
    DfxQuantParams  q;                 // q.q, q.s, q.rs, q.q_row, q.rows (= input rows), q.k (= hidden)
    const void*     x;                 // [rows, H] BF16 or F32
    const uint16_t* kp;                // [rows, 2 * conv_k * G] BF16
    const uint16_t* base;              // [2, conv_k, H] BF16 (side 1 = [conv_k..2*conv_k-1, H])
    uint16_t*       res;               // [rows, H] BF16 in-out
    const uint16_t* nw;                // [H] BF16 norm weights
    uint16_t*       nout;              // [rows, H] BF16 norm output
    float           eps;
    int             x_f32;             // 1 => x is F32, 0 => BF16
    uint32_t        conv_k;            // 1 | 2
    uint32_t        G;                 // H / conv_g
    uint32_t        conv_g;            // > 0, H % conv_g == 0
    uint32_t        quant_row_offset;  // 0 | 1
};

struct DfxSeg {
    const uint8_t* w;
    const uint8_t* sb;
    void*          out;
    float          ss;
    uint32_t       n;
    uint32_t       tiles;  // CTAs of this segment (0 => absent)
    uint32_t       ldo;
    uint32_t       pair;   // 1 => out + r * ldo + c (c even) is aligned for a 2-element store
};

struct DfxGemmParams {
    const uint8_t* aq;  // activation E2M1 base
    const uint8_t* as;  // activation scale words base
    const float*   ar;  // s_row [16]
    uint32_t       a_qrow;
    uint32_t       rows;
    uint32_t       k;
    uint32_t       pad;
    DfxSeg         seg[kMgDfMxf4MaxSegs];  // linear: [0]; Q | K | V: [0..2]; SwiGLU: [0] gate (+ out), [1] up
};

struct DfxHeadParams {
    const uint8_t* aq;
    const uint8_t* as;
    const float*   ar;
    const uint8_t* w;
    const uint8_t* sb;
    int32_t*       lid;
    float*         lval;
    float          ss;
    uint32_t       a_qrow;
    uint32_t       rows;
    uint32_t       k;
    uint32_t       n;
    int32_t        vocab_offset;
};

// =====================================================================================================================
// Device helpers (dfx_ prefix)
// =====================================================================================================================
__device__ __forceinline__ uint32_t dfx_minu(uint32_t a, uint32_t b) { return a < b ? a : b; }
__device__ __forceinline__ float dfx_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float dfx_div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float dfx_fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float dfx_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float dfx_bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }
// FP32 -> BF16 bits, RNE, NaN quietened (== mg_exact.cu / mg_prefill_mxf4.cu).
__device__ __forceinline__ uint32_t dfx_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ((u >> 16) | 0x40u) & 0xFFFFu;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}
// E2M1 nibble -> FP32 (integer only; code 8 = -0.0f).
__device__ __forceinline__ float dfx_e2m1f(uint32_t c) {
    const uint32_t mag  = c & 7u;
    uint32_t       bits = mag < 2u ? (mag != 0u ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint32_t dfx_absmax_pair(uint32_t acc, uint32_t w) {
    const uint32_t lo = dfx_minu(w & 0x7FFFu, 0x7F80u);
    const uint32_t hi = dfx_minu((w >> 16) & 0x7FFFu, 0x7F80u);
    const uint32_t m  = lo > hi ? lo : hi;
    return acc > m ? acc : m;
}
__device__ __forceinline__ uint32_t dfx_absmax_block(uint32_t am, uint4 x0, uint4 x1) {
    am = dfx_absmax_pair(am, x0.x);
    am = dfx_absmax_pair(am, x0.y);
    am = dfx_absmax_pair(am, x0.z);
    am = dfx_absmax_pair(am, x0.w);
    am = dfx_absmax_pair(am, x1.x);
    am = dfx_absmax_pair(am, x1.y);
    am = dfx_absmax_pair(am, x1.z);
    return dfx_absmax_pair(am, x1.w);
}
// == mgx_row_scale (mg_prefill_mxf4.cu): s_row = 2^e, e = max(-126, ceil(log2(amax)) - 10); 0 / qNaN rows.
__device__ __forceinline__ void dfx_row_scale(uint32_t am16, float* s_row, float* inv_row) {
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
// == mgx_block_code: smallest normal UE4M3 code 8..126 >= div.rn(amax, 6), clamped; 0 iff amax == 0.
__device__ __forceinline__ uint32_t dfx_block_code(uint32_t amb) {
    if (amb == 0u) return 0u;
    const uint32_t vb = __float_as_uint(dfx_div_rn(__uint_as_float(amb), 6.0f));
    if (vb <= 0x3C800000u) return 8u;
    if (vb >= 0x43E00000u) return 126u;
    const uint32_t c = ((vb + 0x000FFFFFu) >> 20) - 960u;
    return c > 126u ? 126u : c;
}
__device__ __forceinline__ float dfx_ue4m3_f32(uint32_t c) { return c == 0u ? 0.0f : __uint_as_float((c + 960u) << 20); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// == mgx_quant8 (8 residuals -> 8 packed E2M1 nibbles, optional exact fma.rn residual update).
__device__ __forceinline__ uint32_t dfx_quant8(float* r, float s_blk, bool live, bool compute_res) {
    float v[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = live ? dfx_div_rn(r[j], s_blk) : 0.0f;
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
        for (uint32_t j = 0u; j < 8u; ++j) r[j] = dfx_fma_rn(-dfx_e2m1f((packed >> (4u * j)) & 0xFu), s_blk, r[j]);
    }
    return packed;
}
// == mgx_quant_block.
template <uint32_t kTerms>
__device__ __forceinline__ void dfx_quant_block(float (&xs)[16], uint32_t (&q)[kTerms][2], uint32_t (&sc)[kTerms]) {
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t amb = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t a = __float_as_uint(xs[j]) & 0x7FFFFFFFu;
            amb              = amb > a ? amb : a;
        }
        const uint32_t c      = dfx_block_code(amb);
        const float    s_blk  = dfx_ue4m3_f32(c);
        const bool     do_res = (t + 1u < kTerms);
        q[t][0]               = dfx_quant8(&xs[0], s_blk, c != 0u, do_res);
        q[t][1]               = dfx_quant8(&xs[8], s_blk, c != 0u, do_res);
        sc[t]                 = c;
    }
}
// Quantize block b of `row` (every lane of the warp calls it: shuffles) into the compact layout.
template <uint32_t kTerms>
__device__ __forceinline__ void dfx_quant_emit(const DfxQuantParams& p, uint8_t* qrow, uint32_t row, uint32_t b,
                                               bool act, uint4 x0, uint4 x1, bool live, float inv_row, uint32_t sub) {
    const uint32_t wv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float          xs[16];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        xs[2u * j]      = live ? dfx_mul_rn(__uint_as_float(wv[j] << 16), inv_row) : 0.0f;
        xs[2u * j + 1u] = live ? dfx_mul_rn(__uint_as_float(wv[j] & 0xFFFF0000u), inv_row) : 0.0f;
    }
    uint32_t q[kTerms][2];
    uint32_t sc[kTerms];
    dfx_quant_block<kTerms>(xs, q, sc);
    const uint32_t kt = b >> 2;
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t w = (sc[t] & 0xFFu) << (8u * sub);
        w |= __shfl_xor_sync(kFull, w, 1);
        w |= __shfl_xor_sync(kFull, w, 2);
        if (act) {
            *reinterpret_cast<uint2*>(qrow + (uint64_t(kt) * kTerms + t) * 32u + (b & 3u) * 8u) = make_uint2(q[t][0], q[t][1]);
            if (sub == 0u) p.s[(uint64_t(kt) * kTerms + t) * kMgDfMxf4Rows + row] = w;
        }
    }
}

__device__ __forceinline__ void dfx_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ void dfx_ldsm4(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}
__device__ __forceinline__ void dfx_ldsm2(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(saddr));
}
__device__ __forceinline__ uint32_t dfx_lds32(uint32_t saddr) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(saddr));
    return v;
}
// 16 B cp.async (L2 only) with zero fill (src_bytes = 0 reads nothing, writes 16 zero bytes).
__device__ __forceinline__ void dfx_cp16(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}
// Read-only global load of a 32-bit activation fragment / scale word (ld.global.nc: L1-allocating; the scratch is
// produced by an earlier kernel on the stream).
__device__ __forceinline__ uint32_t dfx_ldg32(const uint8_t* p) { return __ldg(reinterpret_cast<const uint32_t*>(p)); }
__device__ __forceinline__ void dfx_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int kPending>
__device__ __forceinline__ void dfx_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}
// == mg_exact.cu sigmoid_exact (sign flip as a bit XOR: exact).
__device__ __forceinline__ float dfx_sigmoid_exact(float g) {
    const float e = __nv_expf(__uint_as_float(__float_as_uint(g) ^ 0x80000000u));
    return dfx_div_rn(1.0f, dfx_add_rn(1.0f, e));
}
// v = bf16(mul.rn(mul.rn(g, sig(g)), u)) of BF16-rounded g / u (== mg_swiglu_exact).
__device__ __forceinline__ uint32_t dfx_swiglu_bf16(float yg, float yu) {
    const float g = dfx_bf2f(dfx_f2bf(yg));
    const float u = dfx_bf2f(dfx_f2bf(yu));
    return dfx_f2bf(dfx_mul_rn(dfx_mul_rn(g, dfx_sigmoid_exact(g)), u));
}
#endif

// ---- top-16 (== mg_dflash_mma.cu dfm_*; integer keys => identical order to mg_df_top16_exact) ----------------------
__device__ __forceinline__ float dfx_neg_inf() { return __uint_as_float(0xFF800000u); }
__device__ __forceinline__ float dfx_sanitize(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u ? dfx_neg_inf() : v;
}
__device__ __forceinline__ uint32_t dfx_key(float v) {
    uint32_t b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ bool dfx_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    const uint32_t ka = dfx_key(va), kb = dfx_key(vb);
    return ka > kb || (ka == kb && ia < ib);
}
// Exact insertion of candidate (v, id) (id >= 0, v sanitized) into the sorted running list lv / li of one row
// (descending under dfx_better; empty slots (id -1) at the tail). One lane per row; the list is dropped past slot 15.
__device__ __forceinline__ void dfx_list_insert(float* lv, int32_t* li, float v, int32_t id) {
    if (!dfx_better(v, id, lv[kMgDfTopK - 1u], li[kMgDfTopK - 1u])) return;
    uint32_t j = kMgDfTopK - 1u;
    while (j > 0u && dfx_better(v, id, lv[j - 1u], li[j - 1u])) {
        lv[j] = lv[j - 1u];
        li[j] = li[j - 1u];
        --j;
    }
    lv[j] = v;
    li[j] = id;
}
// Fast-reject threshold of a row list: key of its 16th entry, or 0 (below every key: key(-inf) = 0x007FFFFF) while
// the list has an empty slot. A candidate of a LATER column (larger id) enters iff dfx_key(v) > threshold.
__device__ __forceinline__ uint32_t dfx_list_thr(const float* lv, const int32_t* li) {
    return li[kMgDfTopK - 1u] >= 0 ? dfx_key(lv[kMgDfTopK - 1u]) : 0u;
}
// Number of entries of the sorted list (lv, li) that are better than (v, id) (lower bound, 5 fixed steps over 16).
__device__ __forceinline__ uint32_t dfx_list_rank(const float* lv, const int32_t* li, float v, int32_t id) {
    uint32_t pos = 0u;
#pragma unroll
    for (uint32_t s = kMgDfTopK; s > 0u; s >>= 1) {
        if (pos + s <= kMgDfTopK && dfx_better(lv[pos + s - 1u], li[pos + s - 1u], v, id)) pos += s;
    }
    return pos;
}

// =====================================================================================================================
// (1) Activation quantizers: one CTA per row of the m16 tile (grid 16), 256 threads.
//     * 1-pass register-resident (k <= kMgDfMxf4MaxRegK = 12288; kBPT = 1/2/3 for nblk <= 256/512/768): ONE DRAM read
//       of x held in xr[kBPT][2] registers, block max -> s_row -> dfx_quant_emit.
//     * 2-pass wide (k > 12288, e.g. fc_chunk / TP=1 down): pass 1 |BF16| max, pass 2 re-read from L2 + emit.
//     * Fused side-0 dyn_conv + quant (H <= kMgDfMxf4ConvMaxH = 8192): computes side-0 conv with the EXACT IEEE-strict
//       rounding of mg_df_dyn_conv_exact into xr[2][2] registers (ZERO SMEM row buffer, ZERO intermediate cp DRAM
//       write/read), then dfx_quant_finish.
//     Rows >= rows: exact zeros (vectorized uint4 E2M1 zero-fill).
// =====================================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
template <uint32_t kTerms>
__device__ __forceinline__ void dfx_quant_zero_row(const DfxQuantParams& p, uint32_t row, uint32_t tid) {
    const uint32_t nq16 = (kTerms * p.k) >> 5;  // q_row = kTerms * k / 2, k % 256 == 0 => exact 16 B multiple
    const uint32_t nkt  = p.k >> 6;
    uint4* const   q16  = reinterpret_cast<uint4*>(p.q + uint64_t(row) * p.q_row);
    const uint4    z4   = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t i = tid; i < nq16; i += kQThreads) q16[i] = z4;
    for (uint32_t i = tid; i < nkt * kTerms; i += kQThreads) p.s[uint64_t(i) * kMgDfMxf4Rows + row] = 0u;
    if (tid == 0u) p.rs[row] = 0.0f;
}

template <uint32_t kTerms, uint32_t kBPT>
__device__ __forceinline__ void dfx_quant_finish(const DfxQuantParams& p, uint32_t row, uint32_t am,
                                                 const uint4 (&xr)[kBPT][2], uint32_t* red) {
    const uint32_t tid = threadIdx.x;
    am                 = __reduce_max_sync(kFull, am);
    if ((tid & 31u) == 0u) red[tid >> 5] = am;
    __syncthreads();
    uint32_t rmax = red[0];
#pragma unroll
    for (uint32_t w = 1u; w < kQThreads / 32u; ++w) rmax = rmax > red[w] ? rmax : red[w];
    float s_row = 0.0f, inv_row = 0.0f;
    dfx_row_scale(rmax, &s_row, &inv_row);
    const bool     live = rmax != 0u && rmax < 0x7F80u;
    const uint32_t nblk = p.k >> 4;
    const uint32_t sub  = tid & 3u;
    uint8_t* const qrow = p.q + uint64_t(row) * p.q_row;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kQThreads;
        dfx_quant_emit<kTerms>(p, qrow, row, b, b < nblk, xr[i][0], xr[i][1], live, inv_row, sub);
    }
    if (tid == 0u) p.rs[row] = s_row;
}

// One packed BF16 pair of side-0 dynamic conv (EXACT IEEE-strict rounding of mg_df_dyn_conv_exact):
//   w0 = add.rn(base0, k0); y = mul.rn(w0, x[t]); if has_prev: y = add.rn(y, mul.rn(add.rn(base1, k1), x[t - 1])); f2bf(y)
__device__ __forceinline__ uint32_t dfx_conv0_pair(uint32_t x0p, uint32_t b0p, float k0_lo, float k0_hi, bool has_prev,
                                                   uint32_t x1p, uint32_t b1p, float k1_lo, float k1_hi) {
    const float w0_lo = dfx_add_rn(__uint_as_float(b0p << 16), k0_lo);
    float       y_lo  = dfx_mul_rn(w0_lo, __uint_as_float(x0p << 16));
    const float w0_hi = dfx_add_rn(__uint_as_float(b0p & 0xFFFF0000u), k0_hi);
    float       y_hi  = dfx_mul_rn(w0_hi, __uint_as_float(x0p & 0xFFFF0000u));
    if (has_prev) {
        const float w1_lo = dfx_add_rn(__uint_as_float(b1p << 16), k1_lo);
        y_lo              = dfx_add_rn(y_lo, dfx_mul_rn(w1_lo, __uint_as_float(x1p << 16)));
        const float w1_hi = dfx_add_rn(__uint_as_float(b1p & 0xFFFF0000u), k1_hi);
        y_hi              = dfx_add_rn(y_hi, dfx_mul_rn(w1_hi, __uint_as_float(x1p & 0xFFFF0000u)));
    }
    return dfx_f2bf(y_lo) | (dfx_f2bf(y_hi) << 16);
}

__device__ __forceinline__ uint4 dfx_conv0_vec_uniform(uint4 xv, uint4 bv, float k0, bool has_prev, uint4 xpv,
                                                       uint4 bpv, float k1) {
    return make_uint4(dfx_conv0_pair(xv.x, bv.x, k0, k0, has_prev, xpv.x, bpv.x, k1, k1),
                      dfx_conv0_pair(xv.y, bv.y, k0, k0, has_prev, xpv.y, bpv.y, k1, k1),
                      dfx_conv0_pair(xv.z, bv.z, k0, k0, has_prev, xpv.z, bpv.z, k1, k1),
                      dfx_conv0_pair(xv.w, bv.w, k0, k0, has_prev, xpv.w, bpv.w, k1, k1));
}

__device__ __forceinline__ uint32_t dfx_conv0_pair_gen(uint32_t x0p, uint32_t b0p, bool has_prev, uint32_t x1p,
                                                       uint32_t b1p, const uint16_t* kr, uint32_t G, uint32_t conv_g,
                                                       uint32_t col) {
    const uint32_t g0  = col / conv_g;
    const uint32_t g1  = (col + 1u) / conv_g;
    const float    k0l = dfx_bf2f(__ldg(kr + g0));
    const float    k0h = dfx_bf2f(__ldg(kr + g1));
    const float    k1l = has_prev ? dfx_bf2f(__ldg(kr + G + g0)) : 0.0f;
    const float    k1h = has_prev ? dfx_bf2f(__ldg(kr + G + g1)) : 0.0f;
    return dfx_conv0_pair(x0p, b0p, k0l, k0h, has_prev, x1p, b1p, k1l, k1h);
}

__device__ __forceinline__ uint4 dfx_conv0_vec_gen(uint4 xv, uint4 bv, bool has_prev, uint4 xpv, uint4 bpv,
                                                   const uint16_t* kr, uint32_t G, uint32_t conv_g, uint32_t c0) {
    return make_uint4(dfx_conv0_pair_gen(xv.x, bv.x, has_prev, xpv.x, bpv.x, kr, G, conv_g, c0),
                      dfx_conv0_pair_gen(xv.y, bv.y, has_prev, xpv.y, bpv.y, kr, G, conv_g, c0 + 2u),
                      dfx_conv0_pair_gen(xv.z, bv.z, has_prev, xpv.z, bpv.z, kr, G, conv_g, c0 + 4u),
                      dfx_conv0_pair_gen(xv.w, bv.w, has_prev, xpv.w, bpv.w, kr, G, conv_g, c0 + 6u));
}
#endif

template <uint32_t kTerms, uint32_t kBPT>
__launch_bounds__(kQThreads, 2)
__global__ void mg_df_mxf4_quant_kernel(DfxQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kBPT >= 1u && kBPT <= 3u, "1..3 register-resident blocks per thread (k <= 12288)");
    static_assert(3u * 16u * kQThreads == kMgDfMxf4MaxRegK, "kBPT = 3 covers kMgDfMxf4MaxRegK");
    __shared__ uint32_t red[kQThreads / 32u];
    const uint32_t      row  = blockIdx.x;
    const uint32_t      tid  = threadIdx.x;
    const uint32_t      nblk = p.k >> 4;
    if (row >= p.rows) {
        dfx_quant_zero_row<kTerms>(p, row, tid);
        return;
    }
    const uint4* const xr_in = reinterpret_cast<const uint4*>(p.x + uint64_t(row) * p.ldx);
    const uint4        z4    = make_uint4(0u, 0u, 0u, 0u);
    uint4              xr[kBPT][2];
    uint32_t           am = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kBPT; ++i) {
        const uint32_t b = tid + i * kQThreads;
        if (b < nblk) {
            xr[i][0] = __ldg(xr_in + 2u * b);
            xr[i][1] = __ldg(xr_in + 2u * b + 1u);
        } else {
            xr[i][0] = z4;
            xr[i][1] = z4;
        }
        am = dfx_absmax_block(am, xr[i][0], xr[i][1]);
    }
    dfx_quant_finish<kTerms, kBPT>(p, row, am, xr, red);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

template <uint32_t kTerms>
__launch_bounds__(kQThreads, 2)
__global__ void mg_df_mxf4_quant_wide_kernel(DfxQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    __shared__ uint32_t red[kQThreads / 32u];
    const uint32_t      row  = blockIdx.x;
    const uint32_t      tid  = threadIdx.x;
    const uint32_t      nblk = p.k >> 4;
    uint8_t* const      qrow = p.q + uint64_t(row) * p.q_row;
    if (row >= p.rows) {  // block-uniform: padded row of the m16 tile
        dfx_quant_zero_row<kTerms>(p, row, tid);
        return;
    }
    const uint4* const xr = reinterpret_cast<const uint4*>(p.x + uint64_t(row) * p.ldx);
    uint32_t           am = 0u;
    for (uint32_t b = tid; b < nblk; b += kQThreads) am = dfx_absmax_block(am, __ldg(xr + 2u * b), __ldg(xr + 2u * b + 1u));
    am = __reduce_max_sync(kFull, am);
    if ((tid & 31u) == 0u) red[tid >> 5] = am;
    __syncthreads();
    uint32_t rmax = red[0];
#pragma unroll
    for (uint32_t w = 1u; w < kQThreads / 32u; ++w) rmax = rmax > red[w] ? rmax : red[w];
    float s_row = 0.0f, inv_row = 0.0f;
    dfx_row_scale(rmax, &s_row, &inv_row);
    const bool     live = rmax != 0u && rmax < 0x7F80u;
    const uint32_t sub  = tid & 3u;
#pragma unroll 1
    for (uint32_t base = 0u; base < nblk; base += kQThreads) {
        const uint32_t b   = base + tid;
        const bool     act = b < nblk;
        uint4          x0  = make_uint4(0u, 0u, 0u, 0u);
        uint4          x1  = x0;
        if (act) {
            x0 = __ldg(xr + 2u * b);
            x1 = __ldg(xr + 2u * b + 1u);
        }
        dfx_quant_emit<kTerms>(p, qrow, row, b, act, x0, x1, live, inv_row, sub);
    }
    if (tid == 0u) p.rs[row] = s_row;
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

template <uint32_t kTerms>
__launch_bounds__(kQThreads, 2)
__global__ void mg_df_dyn_conv_side0_mxf4_quant_kernel(DfxConv0QuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(2u * 16u * kQThreads == kMgDfMxf4ConvMaxH, "2 blocks per thread cover H <= 8192");
    __shared__ uint32_t red[kQThreads / 32u];
    const uint32_t      row  = blockIdx.x;
    const uint32_t      tid  = threadIdx.x;
    const uint32_t      nblk = p.q.k >> 4;
    if (row >= p.q.rows) {
        dfx_quant_zero_row<kTerms>(p.q, row, tid);
        return;
    }
    const bool            has_prev = (p.conv_k == 2u && row > 0u);
    const uint4* const    xcur     = reinterpret_cast<const uint4*>(p.x + uint64_t(row) * p.q.k);
    const uint4* const    xprev    = has_prev ? reinterpret_cast<const uint4*>(p.x + uint64_t(row - 1u) * p.q.k) : xcur;
    const uint4* const    b0ptr    = reinterpret_cast<const uint4*>(p.base);
    const uint4* const    b1ptr    = has_prev ? reinterpret_cast<const uint4*>(p.base + p.q.k) : b0ptr;
    const uint16_t* const kr       = p.kp + uint64_t(row) * (2u * p.conv_k * p.G);
    const bool            g_blk16  = (p.conv_g & 15u) == 0u;
    const uint32_t        g_div16  = g_blk16 ? (p.conv_g >> 4) : 1u;
    const uint4           z4       = make_uint4(0u, 0u, 0u, 0u);
    uint4                 xr[2][2];
    uint32_t              am = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t b = tid + i * kQThreads;
        if (b < nblk) {
            const uint4 x0 = __ldg(xcur + 2u * b);
            const uint4 x1 = __ldg(xcur + 2u * b + 1u);
            const uint4 b0 = __ldg(b0ptr + 2u * b);
            const uint4 b1 = __ldg(b0ptr + 2u * b + 1u);
            uint4       xp0 = z4, xp1 = z4, bp0 = z4, bp1 = z4;
            if (has_prev) {
                xp0 = __ldg(xprev + 2u * b);
                xp1 = __ldg(xprev + 2u * b + 1u);
                bp0 = __ldg(b1ptr + 2u * b);
                bp1 = __ldg(b1ptr + 2u * b + 1u);
            }
            if (g_blk16) {
                const uint32_t g  = (g_div16 == 1u) ? b : (b / g_div16);
                const float    k0 = dfx_bf2f(__ldg(kr + g));
                const float    k1 = has_prev ? dfx_bf2f(__ldg(kr + p.G + g)) : 0.0f;
                xr[i][0]          = dfx_conv0_vec_uniform(x0, b0, k0, has_prev, xp0, bp0, k1);
                xr[i][1]          = dfx_conv0_vec_uniform(x1, b1, k0, has_prev, xp1, bp1, k1);
            } else {
                const uint32_t c0 = b * 16u;
                xr[i][0]          = dfx_conv0_vec_gen(x0, b0, has_prev, xp0, bp0, kr, p.G, p.conv_g, c0);
                xr[i][1]          = dfx_conv0_vec_gen(x1, b1, has_prev, xp1, bp1, kr, p.G, p.conv_g, c0 + 8u);
            }
        } else {
            xr[i][0] = z4;
            xr[i][1] = z4;
        }
        am = dfx_absmax_block(am, xr[i][0], xr[i][1]);
    }
    dfx_quant_finish<kTerms, 2u>(p.q, row, am, xr, red);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// Fused side-1 dynamic conv (+ residual) + RMSNorm + MXF4 activation quantizer (Wave G13):
// Matches mg_df_conv1_rmsnorm_kernel (mg_dflash_fused_exact.cu) operation-for-operation in SMEM `sm_bf16[8192]`
// (16 KiB static SMEM), then loads 2 contiguous uint4 blocks per thread from SMEM into registers and calls
// dfx_quant_finish<kTerms, 2u> => 100% BITWISE IDENTICAL to mg_df_dyn_conv_side1_rmsnorm_exact + mg_df_mxf4_quant.
// =====================================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ float dfx_warp_sum_rn(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, off));
    return v;
}
__device__ __forceinline__ float dfx_block_sum256_rn(float v, float* red) {
    v = dfx_warp_sum_rn(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = __fadd_rn(s, red[i]);
    return s;
}
__device__ __forceinline__ float dfx_rms_inv_rn(float ss, uint32_t dim, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(dim)), eps)));
}
__device__ __forceinline__ float dfx_conv_xv(uint32_t raw, int x_f32) {
    return x_f32 != 0 ? dfx_bf2f(dfx_f2bf(__uint_as_float(raw))) : dfx_bf2f(raw);
}
#endif

template <uint32_t kTerms>
__launch_bounds__(kQThreads, 2)
__global__ void mg_df_dyn_conv_side1_rmsnorm_mxf4_quant_kernel(DfxConv1QuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(2u * 16u * kQThreads == kMgDfMxf4ConvMaxH, "2 blocks per thread cover H <= 8192");
    constexpr uint32_t kConvBatch = 16u;
    constexpr uint32_t kConvSlots = kMgDfMxf4ConvMaxH / kQThreads;  // 32
    __shared__ uint16_t sm_bf16[kMgDfMxf4ConvMaxH];                 // 16 KiB: hb then norm_out
    __shared__ uint32_t red[kQThreads / 32u];
    const uint32_t      row  = blockIdx.x;
    const uint32_t      tid  = threadIdx.x;
    const uint32_t      H    = p.q.k;
    const uint32_t      nblk = H >> 4;
    if (row >= p.q.rows) {
        dfx_quant_zero_row<kTerms>(p.q, row, tid);
        return;
    }
    const uint64_t        rowo  = uint64_t(row) * H;
    const uint32_t        nslot = tid < H ? (H - tid + kQThreads - 1u) / kQThreads : 0u;
    const uint16_t* const kr0   = p.kp + uint64_t(row) * (2u * p.conv_k * p.G) + uint64_t(p.conv_k) * p.G;
    const uint16_t* const kr1   = kr0 + p.G;
    const uint16_t* const b0    = p.base + uint64_t(p.conv_k) * H + tid;
    const uint16_t* const b1    = b0 + H;
    uint16_t* const       rrow  = p.res + rowo + tid;
    const bool            two   = (p.conv_k == 2u && row > 0u);
    const bool            pow2  = (p.conv_g & (p.conv_g - 1u)) == 0u;
    const uint32_t        gsh   = pow2 ? uint32_t(__ffs(int(p.conv_g)) - 1) : 0u;
    const float* const    xf    = p.x_f32 != 0 ? static_cast<const float*>(p.x) + rowo + tid : nullptr;
    const uint16_t* const xb    = p.x_f32 != 0 ? nullptr : static_cast<const uint16_t*>(p.x) + rowo + tid;
    const float* const    xfp   = (p.x_f32 != 0 && two) ? xf - H : nullptr;
    const uint16_t* const xbp   = (p.x_f32 == 0 && two) ? xb - H : nullptr;

    float acc = 0.0f;
#pragma unroll
    for (uint32_t bs = 0u; bs < kConvSlots; bs += kConvBatch) {
        if (bs < nslot) {
            uint32_t xv0[kConvBatch], xv1[kConvBatch], bv0[kConvBatch], bv1[kConvBatch], kv0[kConvBatch],
                kv1[kConvBatch], rv[kConvBatch];
#pragma unroll
            for (uint32_t j = 0u; j < kConvBatch; ++j) {
                const uint32_t s = bs + j;
                xv0[j] = xv1[j] = bv0[j] = bv1[j] = kv0[j] = kv1[j] = rv[j] = 0u;
                if (s < nslot) {
                    const uint32_t c = tid + s * kQThreads;
                    const uint32_t g = pow2 ? (c >> gsh) : (c / p.conv_g);
                    const uint64_t o = uint64_t(s) * kQThreads;
                    if (p.x_f32 != 0) xv0[j] = __float_as_uint(__ldg(xf + o));
                    else xv0[j] = __ldg(xb + o);
                    bv0[j] = __ldg(b0 + o);
                    kv0[j] = __ldg(kr0 + g);
                    rv[j]  = rrow[o];
                    if (two) {
                        if (p.x_f32 != 0) xv1[j] = __float_as_uint(__ldg(xfp + o));
                        else xv1[j] = __ldg(xbp + o);
                        bv1[j] = __ldg(b1 + o);
                        kv1[j] = __ldg(kr1 + g);
                    }
                }
            }
#pragma unroll
            for (uint32_t j = 0u; j < kConvBatch; ++j) {
                const uint32_t s = bs + j;
                if (s < nslot) {
                    const float w0 = __fadd_rn(dfx_bf2f(bv0[j]), dfx_bf2f(kv0[j]));
                    float       y  = __fmul_rn(w0, dfx_conv_xv(xv0[j], p.x_f32));
                    if (two) {
                        const float w1 = __fadd_rn(dfx_bf2f(bv1[j]), dfx_bf2f(kv1[j]));
                        y              = __fadd_rn(y, __fmul_rn(w1, dfx_conv_xv(xv1[j], p.x_f32)));
                    }
                    const uint16_t hb = uint16_t(dfx_f2bf(__fadd_rn(dfx_bf2f(rv[j]), dfx_bf2f(dfx_f2bf(y)))));
                    const float    hf = dfx_bf2f(hb);
                    rrow[uint64_t(s) * kQThreads] = hb;
                    sm_bf16[tid + s * kQThreads]  = hb;
                    acc                           = __fmaf_rn(hf, hf, acc);
                }
            }
        }
    }
    uint32_t nwv[kConvSlots];
#pragma unroll
    for (uint32_t s = 0u; s < kConvSlots; ++s) nwv[s] = s < nslot ? uint32_t(__ldg(p.nw + tid + s * kQThreads)) : 0u;
    const float inv = dfx_rms_inv_rn(dfx_block_sum256_rn(acc, reinterpret_cast<float*>(red)), H, p.eps);
#pragma unroll
    for (uint32_t s = 0u; s < kConvSlots; ++s) {
        if (s < nslot) {
            const uint32_t c  = tid + s * kQThreads;
            const uint16_t nb = uint16_t(dfx_f2bf(__fmul_rn(__fmul_rn(dfx_bf2f(sm_bf16[c]), inv), dfx_bf2f(nwv[s]))));
            p.nout[rowo + c]  = nb;
            sm_bf16[c]        = nb;
        }
    }
    if (row < p.quant_row_offset) {
        // Row 0 when quant_row_offset == 1: skip quantizing row 0, and zero the tail slot p.q.rows - 1.
        dfx_quant_zero_row<kTerms>(p.q, p.q.rows - 1u, tid);
        return;
    }
    __syncthreads();
    const uint4* const sm4 = reinterpret_cast<const uint4*>(sm_bf16);
    const uint4        z4  = make_uint4(0u, 0u, 0u, 0u);
    uint4              xr[2][2];
    uint32_t           am = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t b = tid + i * kQThreads;
        if (b < nblk) {
            xr[i][0] = sm4[2u * b];
            xr[i][1] = sm4[2u * b + 1u];
        } else {
            xr[i][0] = z4;
            xr[i][1] = z4;
        }
        am = dfx_absmax_block(am, xr[i][0], xr[i][1]);
    }
    dfx_quant_finish<kTerms, 2u>(p.q, row - p.quant_row_offset, am, xr, red);
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// (2) Shared warp-ring consumer: one landed 256-k weight group (ring stage `sb`) x the m16 activation tile.
// Per k-tile j (ascending): the kNT B fragments (ldmatrix from the swizzled rows; matrix q8 = subtile
// (kNT == 2 ? q8 >> 1 : 0) at half q8 & 1, chunk 2 j + half at slot (2 j + half) ^ r8) and scale words, then per term
// t (ascending) the A fragment + scale word straight from global memory and one MMA per subtile. Per element: k-tile
// ascending, term 0 then term 1 (== mg_prefill_mxf4.cu). A: row gid (+8) bytes 4 tig (+16) of the (k-tile, term) 32 B;
// A scale word of row gid + 8 (tig & 1) at byte ((kt T + t) 16 + row) 4 (natural row order, NOT verify's slot blocks).
// Every group is full (k % 256 == 0): no k-tile guard, so the 4 k-tiles' global loads can be hoisted for ILP.
// =====================================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
template <uint32_t kNT, uint32_t kTerms, uint32_t kQBytes>
__device__ __forceinline__ void dfx_group_mma(float (&acc)[kNT][4], uint32_t sb, uint32_t b_ld, uint32_t b_half,
                                              uint32_t r8, uint32_t s_rd, const uint8_t* a_base, uint64_t a_r8,
                                              const uint8_t* as_base, uint32_t g) {
#pragma unroll
    for (uint32_t j = 0u; j < kGroupKt; ++j) {
        const uint32_t kt = g * kGroupKt + j;
        uint32_t       bf[2u * kNT];
        const uint32_t baddr = sb + b_ld + (((2u * j + b_half) ^ r8) << 4);
        if constexpr (kNT == 2u) {
            dfx_ldsm4(baddr, bf);
        } else {
            dfx_ldsm2(baddr, bf);
        }
        uint32_t sbw[kNT];
#pragma unroll
        for (uint32_t nt = 0u; nt < kNT; ++nt) sbw[nt] = dfx_lds32(sb + kQBytes + s_rd + nt * 128u + j * 4u);
        const uint8_t* const ak  = a_base + uint64_t(kt) * (kTerms * 32u);
        const uint8_t* const ask = as_base + uint64_t(kt) * (kTerms * 64u);
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) {
            const uint8_t* const am = ak + t * 32u;
            uint32_t             af[4];
            af[0]             = dfx_ldg32(am);
            af[1]             = dfx_ldg32(am + a_r8);
            af[2]             = dfx_ldg32(am + 16u);
            af[3]             = dfx_ldg32(am + a_r8 + 16u);
            const uint32_t sa = dfx_ldg32(ask + t * 64u);
#pragma unroll
            for (uint32_t nt = 0u; nt < kNT; ++nt) dfx_mma(acc[nt], af, bf[2u * nt], bf[2u * nt + 1u], sa, sbw[nt]);
        }
    }
}
#endif

// =====================================================================================================================
// (3) Linear / Q|K|V / paired gate+up+SwiGLU: one m16 tile, BN = 8 kWN output columns per CTA (per weight), 4
// independent warps = kWN (N) x kWK (K). Warp (wn, wk) streams the weight rows of columns [c0 + 8 wn, +8) (paired:
// warp-local rows 0..7 = gate, 8..15 = up of the same columns) over the 256-k groups g == wk (mod kWK), ascending,
// through its private ring (lane chunk i = warp-local row (lane >> 3) + 4 i, 16 B chunk lane & 7; lane lr < rows copies
// the row's 16 B scale chunk). The kWK partial accumulators are summed in fixed order after ONE CTA barrier.
// =====================================================================================================================
template <uint32_t kWN, uint32_t kTerms, uint32_t kMode>
__launch_bounds__(kThreads, GemmCfg<(kMode == kModeSwiglu ? 2u : 1u)>::kMinCtas)
__global__ void mg_df_mxf4_gemm_kernel(DfxGemmParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr bool     kPair   = kMode == kModeSwiglu;
    constexpr uint32_t kWK     = 4u / kWN;
    constexpr uint32_t kNT     = kPair ? 2u : 1u;
    constexpr uint32_t kRows   = 8u * kNT;
    constexpr uint32_t kBN     = 8u * kWN;
    using C                    = GemmCfg<kNT>;
    using R                    = typename C::R;
    constexpr uint32_t kStages = C::kStages;
    static_assert(kWN * kWK == 4u && (kWN == 1u || kWN == 2u || kWN == 4u), "4 warps");
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    __shared__ __align__(128) uint8_t smem[C::kBytes];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wn   = warp % kWN;
    const uint32_t wk   = warp / kWN;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    // Segment of this CTA (constant-index selects only: the parameter struct is never dynamically indexed).
    uint32_t t  = blockIdx.x;
    DfxSeg   sg = p.seg[0];
    if constexpr (!kPair) {
        if (t >= p.seg[0].tiles) {
            t -= p.seg[0].tiles;
            sg = p.seg[1];
            if (t >= p.seg[1].tiles) {
                t -= p.seg[1].tiles;
                sg = p.seg[2];
            }
        }
    }
    const DfxSeg   su = p.seg[1];  // paired: up weight
    const uint32_t c0 = t * kBN;
    const uint32_t cw = c0 + wn * 8u;                              // first output column of this warp
    const uint32_t ng = p.k >> 8;                                  // 256-k groups (k % 256 == 0: all full)
    const uint32_t nl = ng > wk ? (ng - 1u - wk) / kWK + 1u : 0u;  // this warp's groups: wk + i kWK, i < nl
    const uint64_t kh = p.k >> 1;
    const uint64_t kb = p.k >> 4;

    // ---- per-warp producers (rows past n: zero-filled from a valid address inside row 0) -------------------------
    const uint8_t* q_src[R::kQi];
    uint32_t       q_dst[R::kQi];
    uint32_t       q_bytes[R::kQi];
#pragma unroll
    for (uint32_t i = 0u; i < R::kQi; ++i) {
        const uint32_t lr   = (lane >> 3) + 4u * i;
        const uint32_t ch   = lane & 7u;
        const bool     up   = kPair && lr >= 8u;
        const uint32_t grow = cw + (lr & 7u);
        const bool     ok   = grow < (up ? su.n : sg.n);
        q_src[i]            = (up ? su.w : sg.w) + (ok ? uint64_t(grow) * kh : 0u) + ch * 16u;
        q_dst[i]            = lr * 128u + ((ch ^ (lr & 7u)) << 4);
        q_bytes[i]          = ok ? 16u : 0u;
    }
    const bool           s_on   = lane < kRows;
    const bool           s_up   = kPair && lane >= 8u;
    const uint32_t       s_grow = cw + (lane & 7u);
    const bool           s_ok   = s_on && s_grow < (s_up ? su.n : sg.n);
    const uint8_t* const s_src  = (s_up ? su.sb : sg.sb) + (s_ok ? uint64_t(s_grow) * kb : 0u);
    const uint32_t       s_dst  = R::kQBytes + lane * 16u;
    const uint32_t       s_b    = s_ok ? 16u : 0u;

    const uint32_t s_warp = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * R::kBytes;
    // By-value captures only (no address of the parameter / register arrays escapes => LOCAL 0).
    auto issue = [=](uint32_t g, uint32_t stage) {
        const uint32_t sb = s_warp + stage * R::kStage;
#pragma unroll
        for (uint32_t i = 0u; i < R::kQi; ++i) dfx_cp16(sb + q_dst[i], q_src[i] + uint64_t(g) * 128u, q_bytes[i]);
        if (s_on) dfx_cp16(sb + s_dst, s_src + uint64_t(g) * 16u, s_b);
    };

    // ---- consumer addressing ---------------------------------------------------------------------------------------
    const uint32_t       q8      = lane >> 3;
    const uint32_t       r8      = lane & 7u;
    const uint32_t       b_ld    = ((kNT == 2u ? (q8 >> 1) * 8u : 0u) + r8) * 128u;
    const uint32_t       b_half  = q8 & 1u;
    const uint32_t       s_rd    = gid * 16u;
    const uint8_t* const a_base  = p.aq + uint64_t(gid) * p.a_qrow + 4u * tig;
    const uint64_t       a_r8    = 8ull * p.a_qrow;
    const uint8_t* const as_base = p.as + (gid + 8u * (tig & 1u)) * 4u;

    float acc[kNT][4];
#pragma unroll
    for (uint32_t j = 0u; j < kNT; ++j) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) acc[j][e] = 0.0f;
    }

    // One commit group per ring slot (empty groups keep the count uniform): iteration i waits for its group
    // (wait_group kStages - 2), __syncwarp publishes it to the warp and retires the warp's reads of the slot consumed
    // in iteration i - 1, which is refilled with group i + kStages - 1. No CTA barrier.
#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nl) issue(wk + s * kWK, s);
        dfx_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t i = 0u; i < nl; ++i) {
        dfx_wait<int(kStages) - 2>();  // group i landed (this lane's copies)
        __syncwarp();                  // ... and every lane's; slot wr (group i - 1) fully consumed by the warp
        const uint32_t sb = s_warp + rd * R::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;
        if (i + kStages - 1u < nl) issue(wk + (i + kStages - 1u) * kWK, wr);
        dfx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;
        dfx_group_mma<kNT, kTerms, R::kQBytes>(acc, sb, b_ld, b_half, r8, s_rd, a_base, a_r8, as_base, wk + i * kWK);
    }
    dfx_wait<0>();  // nothing in flight at exit / before the ring is reused

    if constexpr (kWK > 1u) {
        __syncthreads();  // every warp finished reading its ring
        float* const red = reinterpret_cast<float*>(smem);
        if (wk > 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < kNT; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e)
                    red[((((wk - 1u) * kWN + wn) * kNT + j) * 4u + e) * 32u + lane] = acc[j][e];
            }
        }
        __syncthreads();
        if (wk == 0u) {
#pragma unroll
            for (uint32_t w = 1u; w < kWK; ++w) {
#pragma unroll
                for (uint32_t j = 0u; j < kNT; ++j) {
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e)
                        acc[j][e] = dfx_add_rn(acc[j][e], red[((((w - 1u) * kWN + wn) * kNT + j) * 4u + e) * 32u + lane]);
                }
            }
        }
    }
    if (wk != 0u) return;

    // ---- epilogue: acc[j][2 h + e] = D[row gid + 8 h][col 2 tig + e] of subtile j ----------------------------------
    const uint32_t c = cw + 2u * tig;  // even
    if (c >= sg.n) return;
    const bool two = c + 1u < sg.n;
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t r = gid + 8u * h;
        if (r >= p.rows) continue;
        const float    srow = __ldg(&p.ar[r]);
        const uint64_t o    = uint64_t(r) * sg.ldo + c;
        const float    y0   = dfx_mul_rn(dfx_mul_rn(acc[0][2u * h], srow), sg.ss);
        const float    y1   = dfx_mul_rn(dfx_mul_rn(acc[0][2u * h + 1u], srow), sg.ss);
        if constexpr (kMode == kModeF32) {
            float* const op = static_cast<float*>(sg.out) + o;
            if (two && sg.pair != 0u) {
                *reinterpret_cast<float2*>(op) = make_float2(y0, y1);
            } else {
                op[0] = y0;
                if (two) op[1] = y1;
            }
        } else {
            uint32_t b0 = 0u, b1 = 0u;
            if constexpr (kPair) {
                const float u0 = dfx_mul_rn(dfx_mul_rn(acc[kNT - 1u][2u * h], srow), su.ss);
                const float u1 = dfx_mul_rn(dfx_mul_rn(acc[kNT - 1u][2u * h + 1u], srow), su.ss);
                b0             = dfx_swiglu_bf16(y0, u0);
                b1             = dfx_swiglu_bf16(y1, u1);
            } else {
                b0 = dfx_f2bf(y0);
                b1 = dfx_f2bf(y1);
            }
            uint16_t* const op = static_cast<uint16_t*>(sg.out) + o;
            if (two && sg.pair != 0u) {
                *reinterpret_cast<uint32_t*>(op) = b0 | (b1 << 16);
            } else {
                op[0] = static_cast<uint16_t>(b0);
                if (two) op[1] = static_cast<uint16_t>(b1);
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
// (4) Persistent lm_head -> per-CTA top-16. Global warp gw = 4 b + w owns the n8 subtiles s = gw + m W (W = 4 G,
// m = 0, 1, ...: ascending columns); pair i = subtiles m = 2 i (warp-local rows 0..7) and 2 i + 1 (rows 8..15). The
// (pair, group) stream is flattened into the warp ring (the next pair's weights load while a pair finishes). After the
// last group of a pair each lane holds rows gid / gid + 8 x columns 2 tig + {0, 1} of both subtiles = 8 logits, BITWISE
// the cfg 0 linear chain + epilogue, sanitized. Fast reject: a candidate survives iff dfx_key(v) > thr of its row (ONE
// register per row and lane: key of the warp list's 16th entry, 0 while the list has an empty slot). Exact because
// every list entry has a smaller id (earlier pair) than every new candidate, so a key tie loses, and key(-inf) > 0.
// Only when a lane of the warp holds a survivor: 4 rounds (tig = 0..3) in which each lane inserts its survivors into
// rows gid / gid + 8 (distinct gid => distinct rows) with the full (key, id) order, then every lane refreshes its two
// thresholds. End: ONE CTA barrier; warp w ranks the 64 entries of rows w, w + 4, ... over the 4 sorted warp lists.
//
// Wave G10c audit (T = 2 / ht2, TP = 2 shard [101024, 6656]): left UNCHANGED. The shard streams 336 MB E2M1 + 42 MB
// scales = 378 MB per call; nsys_g9c's 1.90 ms/step is ~199 GB/s, already ~86 % of the 231 GB/s best GEMM ring on
// GB10, so the kernel is weight-stream bound, not issue bound. Checked: (a) grid = mg_df_mxf4_head_ctas(101024) = 96 =
// 2 CTAs x 48 SMs, the SMEM-limited maximum (45568 B / CTA) — more CTAs would need a smaller ring AND a different
// kMgDfMxf4HeadCtas scratch formula (header-owned); (b) the per-k-tile dfx_ldg32 A loads (5 x kTerms per lane) hit the
// 16-row activation scratch in L1 and are already fully unrolled inside dfx_group_mma (kGroupKt x kTerms constant
// trip counts); (c) dfx_key / the fast-reject run once per subtile pair (8 values per lane per 2 x ng groups), < 1 %
// of the MMA issue. No candidate was strictly bit-identical AND measurably faster without a GB10 run; the --bench
// "W4A4 T2" head line (V_local 101024 == the TP = 2 shard) reports its GB/s for the next recalibration.
// =====================================================================================================================
template <uint32_t kTerms>
__launch_bounds__(kThreads, HeadCfg::kMinCtas)
__global__ void mg_df_mxf4_head_kernel(DfxHeadParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using R                    = HeadCfg::R;
    constexpr uint32_t kStages = kMgDfMxf4HeadStages;
    constexpr uint32_t kListB  = HeadCfg::kListB;
    constexpr uint32_t kWarpB  = HeadCfg::kWarpB;
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(R::kQi == 4u, "16 rows x 8 chunks / 32 lanes");
    __shared__ __align__(128) uint8_t smem[HeadCfg::kBytes];

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t warp  = tid >> 5;
    const uint32_t gid   = lane >> 2;
    const uint32_t tig   = lane & 3u;
    uint8_t* const wbase = smem + warp * kWarpB;
    float* const   lv    = reinterpret_cast<float*>(wbase + R::kBytes);             // [16][kLS] sanitized values
    int32_t* const li    = reinterpret_cast<int32_t*>(wbase + R::kBytes + kListB);  // [16][kLS] ids (-1: empty)
    for (uint32_t i = lane; i < kMgDfMxf4Rows * kLS; i += 32u) {
        lv[i] = dfx_neg_inf();
        li[i] = -1;
    }
    __syncwarp();

    const uint32_t W    = gridDim.x * kMgDfMxf4Warps;
    const uint32_t gw   = blockIdx.x * kMgDfMxf4Warps + warp;
    const uint32_t s8   = (p.n + 7u) >> 3;                         // n8 subtiles of the shard
    const uint32_t cnt  = gw < s8 ? (s8 - 1u - gw) / W + 1u : 0u;  // subtiles of this warp
    const uint32_t npr  = (cnt + 1u) >> 1;                         // subtile pairs (the last may be half empty)
    const uint32_t ng   = p.k >> 8;
    const uint32_t n_it = npr * ng;
    const uint64_t kh   = p.k >> 1;
    const uint64_t kb   = p.k >> 4;

    // ---- producers: lane chunk i -> warp-local row lr = (lane >> 3) + 4 i (subtile i >> 1), 16 B chunk lane & 7;
    //      lane < 16 copies the scale chunk of row lane (subtile lane >> 3). Dead rows: zero fill, valid address.
    uint32_t q_dst[R::kQi];
    uint32_t q_r[R::kQi];
#pragma unroll
    for (uint32_t i = 0u; i < R::kQi; ++i) {
        const uint32_t lr = (lane >> 3) + 4u * i;
        q_r[i]            = lr & 7u;
        q_dst[i]          = lr * 128u + (((lane & 7u) ^ (lr & 7u)) << 4);
    }
    const uint32_t q_ch   = (lane & 7u) * 16u;
    const bool     s_on   = lane < 16u;
    const uint32_t s_m    = lane >> 3;
    const uint32_t s_r    = lane & 7u;
    const uint32_t s_warp = static_cast<uint32_t>(__cvta_generic_to_shared(wbase));
    // By-value captures only (LOCAL 0).
    auto issue = [=](uint32_t pr, uint32_t g, uint32_t stage) {
        const uint32_t sb = s_warp + stage * R::kStage;
#pragma unroll
        for (uint32_t i = 0u; i < R::kQi; ++i) {
            const uint32_t m    = 2u * pr + (i >> 1);
            const uint32_t grow = (gw + m * W) * 8u + q_r[i];
            const bool     ok   = m < cnt && grow < p.n;
            dfx_cp16(sb + q_dst[i], p.w + (ok ? uint64_t(grow) * kh + uint64_t(g) * 128u : 0u) + q_ch, ok ? 16u : 0u);
        }
        if (s_on) {
            const uint32_t m    = 2u * pr + s_m;
            const uint32_t grow = (gw + m * W) * 8u + s_r;
            const bool     ok   = m < cnt && grow < p.n;
            dfx_cp16(sb + R::kQBytes + lane * 16u, p.sb + (ok ? uint64_t(grow) * kb + uint64_t(g) * 16u : 0u),
                     ok ? 16u : 0u);
        }
    };

    // ---- consumer addressing (== the GEMM with kNT = 2) --------------------------------------------------------------
    const uint32_t       q8      = lane >> 3;
    const uint32_t       r8      = lane & 7u;
    const uint32_t       b_ld    = ((q8 >> 1) * 8u + r8) * 128u;
    const uint32_t       b_half  = q8 & 1u;
    const uint32_t       s_rd    = gid * 16u;
    const uint8_t* const a_base  = p.aq + uint64_t(gid) * p.a_qrow + 4u * tig;
    const uint64_t       a_r8    = 8ull * p.a_qrow;
    const uint8_t* const as_base = p.as + (gid + 8u * (tig & 1u)) * 4u;
    const bool           live0   = gid < p.rows;
    const bool           live1   = gid + 8u < p.rows;
    const float          srow0   = live0 ? __ldg(&p.ar[gid]) : 0.0f;
    const float          srow1   = live1 ? __ldg(&p.ar[gid + 8u]) : 0.0f;
    float* const         lv0     = lv + gid * kLS;
    int32_t* const       li0     = li + gid * kLS;
    float* const         lv1     = lv + (gid + 8u) * kLS;
    int32_t* const       li1     = li + (gid + 8u) * kLS;
    uint32_t             thr0    = 0u;  // fast-reject thresholds of rows gid / gid + 8 (lists empty)
    uint32_t             thr1    = 0u;

    float acc[2][4];
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) acc[j][e] = 0.0f;
    }
    uint32_t ipr = 0u, ig = 0u;  // issue cursor (pair, group)
#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < n_it) {
            issue(ipr, ig, s);
            if (++ig == ng) {
                ig = 0u;
                ++ipr;
            }
        }
        dfx_commit();
    }
    uint32_t rd = 0u, wr = kStages - 1u, cpr = 0u, cg = 0u;  // ring slots, consume cursor (pair, group)
#pragma unroll 1
    for (uint32_t it = 0u; it < n_it; ++it) {
        dfx_wait<int(kStages) - 2>();
        __syncwarp();
        const uint32_t sb = s_warp + rd * R::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;
        if (it + kStages - 1u < n_it) {
            issue(ipr, ig, wr);
            if (++ig == ng) {
                ig = 0u;
                ++ipr;
            }
        }
        dfx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;
        dfx_group_mma<2u, kTerms, R::kQBytes>(acc, sb, b_ld, b_half, r8, s_rd, a_base, a_r8, as_base, cg);
        if (++cg != ng) continue;
        // ---- pair cpr complete (warp-uniform): logits, single-register fast reject, rare exact insertion ----------
        cg = 0u;
        float    y[2][4];
        uint32_t pass = 0u;
#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t m  = 2u * cpr + nt;
            const uint32_t cb = (gw + m * W) * 8u + 2u * tig;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const bool  hi  = (e >> 1) != 0u;
                const float v   = dfx_sanitize(dfx_mul_rn(dfx_mul_rn(acc[nt][e], hi ? srow1 : srow0), p.ss));
                y[nt][e]        = v;
                acc[nt][e]      = 0.0f;
                const bool live = (hi ? live1 : live0) && m < cnt && cb + (e & 1u) < p.n;
                if (live && dfx_key(v) > (hi ? thr1 : thr0)) pass |= 1u << (nt * 4u + e);
            }
        }
        if (__ballot_sync(kFull, pass != 0u) != 0u) {
#pragma unroll
            for (uint32_t rnd = 0u; rnd < 4u; ++rnd) {
                if (tig == rnd && pass != 0u) {
#pragma unroll
                    for (uint32_t nt = 0u; nt < 2u; ++nt) {
                        const uint32_t cb = (gw + (2u * cpr + nt) * W) * 8u + 2u * tig;
#pragma unroll
                        for (uint32_t e = 0u; e < 4u; ++e) {
                            if (((pass >> (nt * 4u + e)) & 1u) != 0u) {
                                const int32_t id = int32_t(cb + (e & 1u)) + p.vocab_offset;
                                if ((e >> 1) != 0u) dfx_list_insert(lv1, li1, y[nt][e], id);
                                else dfx_list_insert(lv0, li0, y[nt][e], id);
                            }
                        }
                    }
                }
                __syncwarp();
            }
            thr0 = dfx_list_thr(lv0, li0);
            thr1 = dfx_list_thr(lv1, li1);
        }
        ++cpr;
    }
    dfx_wait<0>();
    __syncthreads();  // every warp list final and visible

    // ---- CTA list: rank of each of the 64 (warp list, slot) entries of row r over the 4 sorted lists (strict total
    //      order, unique ids => the real entries get the distinct ranks 0 .. nreal - 1); slots >= nreal: (-1, -inf).
    const uint64_t lbase = uint64_t(blockIdx.x) * p.rows * kMgDfTopK;
    for (uint32_t r = warp; r < p.rows; r += kMgDfMxf4Warps) {
        float    v[2];
        int32_t  id[2];
        uint32_t rk[2];
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint8_t* const lb = smem + ((lane >> 4) + 2u * h) * kWarpB + R::kBytes;
            v[h]                    = reinterpret_cast<const float*>(lb)[r * kLS + (lane & 15u)];
            id[h]                   = reinterpret_cast<const int32_t*>(lb + kListB)[r * kLS + (lane & 15u)];
            rk[h]                   = 0u;
            if (id[h] >= 0) {
#pragma unroll
                for (uint32_t w = 0u; w < kMgDfMxf4Warps; ++w) {
                    const uint8_t* const ob = smem + w * kWarpB + R::kBytes;
                    rk[h] += dfx_list_rank(reinterpret_cast<const float*>(ob) + r * kLS,
                                           reinterpret_cast<const int32_t*>(ob + kListB) + r * kLS, v[h], id[h]);
                }
            }
        }
        const uint32_t nreal = uint32_t(__popc(__ballot_sync(kFull, id[0] >= 0))) +
                               uint32_t(__popc(__ballot_sync(kFull, id[1] >= 0)));
        int32_t* const oi = p.lid + lbase + uint64_t(r) * kMgDfTopK;
        float* const   ov = p.lval + lbase + uint64_t(r) * kMgDfTopK;
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            if (id[h] >= 0 && rk[h] < kMgDfTopK) {
                oi[rk[h]] = id[h];
                ov[rk[h]] = v[h];
            }
        }
        if (lane < kMgDfTopK && lane >= nreal) {
            oi[lane] = -1;
            ov[lane] = dfx_neg_inf();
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
// (5) BF16 -> NVFP4_G16 weight quantizer (one thread per 16-element block; BITWISE == mg_df_quant_bf16_to_nvfp4_host).
// =====================================================================================================================
__global__ void mg_df_nvfp4_wquant_kernel(const uint16_t* __restrict__ w, uint32_t n, uint32_t k, float scale2,
                                          uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
    const uint32_t nb    = k >> 4;
    const uint64_t total = uint64_t(n) * nb;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint4* const src = reinterpret_cast<const uint4*>(w + idx * 16u);
        const uint4        x0 = __ldg(src), x1 = __ldg(src + 1);
        const uint32_t     wv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        uint32_t           am    = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t lo = wv[j] & 0x7FFFu, hi = (wv[j] >> 16) & 0x7FFFu;
            am                = am > lo ? am : lo;
            am                = am > hi ? am : hi;
        }
        const float    sv    = dfx_div_rn(__uint_as_float(am << 16), dfx_mul_rn(6.0f, scale2));
        const uint32_t code  = mg_df_e4m3_rne_code(__float_as_uint(sv));
        const float    denom = dfx_mul_rn(__uint_as_float(mg_df_e4m3_f32_bits(code)), scale2);
        uint32_t       pk[2] = {0u, 0u};
        if (code != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t bits = (j & 1u) != 0u ? (wv[j >> 1] & 0xFFFF0000u) : (wv[j >> 1] << 16);
                const uint32_t nib  = mg_df_e2m1_rne_code(__float_as_uint(dfx_div_rn(__uint_as_float(bits), denom)));
                pk[j >> 3] |= nib << (4u * (j & 7u));
            }
        }
        *reinterpret_cast<uint2*>(q + idx * 8u) = make_uint2(pk[0], pk[1]);
        s[idx]                                  = static_cast<uint8_t>(code);
    }
}

} // namespace mg_dfx

// =====================================================================================================================
// Host side
// =====================================================================================================================
using namespace mg_dfx;

namespace {

Status bad(const char* fn, const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what); }
Status unsupported(const char* fn, const char* what) {
    return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": " + what);
}
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
}
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
bool overlap(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return an > 0u && bn > 0u && x < y + bn && y < x + an;
}
uint32_t f2u(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float u2f(uint32_t u) noexcept {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct DevInfo {
    bool     ok  = false;
    uint32_t sms = 48;
};
const DevInfo& dev_info() noexcept {
    static const DevInfo info = []() {
        DevInfo r{};
        int     dev = 0, major = 0, sms = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return r;
        }
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return r;
        }
        r.ok  = major >= 12;
        r.sms = sms > 0 ? uint32_t(sms) : 48u;
        return r;
    }();
    return info;
}

Status check_act(const char* fn, const MgDfMxf4Act& a) {
    if (a.scratch == nullptr) return bad(fn, "null activation scratch");
    if (!aligned(a.scratch, 16u)) return bad(fn, "activation scratch must be 16-byte aligned");
    if (a.rows == 0u || a.rows > kMgDfMxf4Rows) return bad(fn, "activation rows must be in 1..16");
    if (a.layout.terms != 1u && a.layout.terms != 2u) return bad(fn, "activation terms must be 1 or 2");
    if (!(mg_df_mxf4_layout(a.layout.k, a.layout.terms) == a.layout)) return bad(fn, "inconsistent activation layout");
    if (a.layout.k < kMgDfMxf4KAlign || a.layout.k % kMgDfMxf4KAlign != 0u || a.layout.k > kMgDfMxf4MaxK)
        return unsupported(fn, "activation k must be a multiple of 256 in [256, 49152]");
    return Status::Ok();
}
Status check_w(const char* fn, const MgNvfp4Weight& w, uint32_t k) {
    if (w.w == nullptr || w.s_block == nullptr) return bad(fn, "null weight");
    if (w.k != k) return bad(fn, "w.k != activation k");
    if (!mg_df_mxf4_w_eligible(w))
        return unsupported(fn, "needs k % 256 == 0, 16-byte aligned w / s_block and a finite scalar_scale");
    return Status::Ok();
}
void fill_act(DfxGemmParams& p, const MgDfMxf4Act& a) {
    p.aq     = a.scratch + a.layout.q_off;
    p.as     = a.scratch + a.layout.s_off;
    p.ar     = reinterpret_cast<const float*>(a.scratch + a.layout.r_off);
    p.a_qrow = a.layout.q_row;
    p.rows   = a.rows;
    p.k      = a.layout.k;
    p.pad    = 0u;
}
uint32_t bn_of(uint32_t cfg) noexcept { return 32u >> cfg; }

template <uint32_t kWN, uint32_t kMode>
void launch_gemm_t(uint32_t terms, uint32_t grid, cudaStream_t s, const DfxGemmParams& p) {
    if (terms == 1u) mg_df_mxf4_gemm_kernel<kWN, 1u, kMode><<<grid, kThreads, 0, s>>>(p);
    else mg_df_mxf4_gemm_kernel<kWN, 2u, kMode><<<grid, kThreads, 0, s>>>(p);
}
// cfg 0 / 1 / 2 => kWN 4 / 2 / 1 (BN 32 / 16 / 8) for every mode (the paired kernel included).
template <uint32_t kMode>
void launch_gemm(uint32_t cfg, uint32_t terms, uint32_t grid, cudaStream_t s, const DfxGemmParams& p) {
    if (cfg == 0u) launch_gemm_t<4u, kMode>(terms, grid, s, p);
    else if (cfg == 1u) launch_gemm_t<2u, kMode>(terms, grid, s, p);
    else launch_gemm_t<1u, kMode>(terms, grid, s, p);
}

template <uint32_t kTerms>
void launch_quant_t(cudaStream_t stream, const DfxQuantParams& p, bool force_wide) {
    if (!force_wide) {
        const uint32_t nblk = p.k >> 4;
        if (nblk <= 256u) {
            mg_df_mxf4_quant_kernel<kTerms, 1u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
            return;
        }
        if (nblk <= 512u) {
            mg_df_mxf4_quant_kernel<kTerms, 2u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
            return;
        }
        if (nblk <= 768u) {
            mg_df_mxf4_quant_kernel<kTerms, 3u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
            return;
        }
    }
    mg_df_mxf4_quant_wide_kernel<kTerms><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
}

Status quant_impl(const char* fn, cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k,
                  uint32_t terms, void* scratch, uint64_t scratch_bytes, MgDfMxf4Act* out, uint32_t ldx,
                  bool force_wide) {
    if (out == nullptr || x_bf16 == nullptr || scratch == nullptr) return bad(fn, "null pointer");
    if (rows == 0u || rows > kMgDfMxf4Rows) return bad(fn, "rows must be in 1..16");
    if (terms != 1u && terms != 2u) return bad(fn, "terms must be 1 or 2");
    if (!aligned(scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (!mg_df_mxf4_x_eligible(x_bf16, k, ldx))
        return unsupported(fn, "x must be 16-byte aligned, k % 256 == 0 in [256, 49152], ldx >= k and % 8 == 0");
    const MgDfMxf4Layout l = mg_df_mxf4_layout(k, terms);
    if (scratch_bytes < l.total) return bad(fn, "scratch too small");
    const uint32_t lx = ldx == 0u ? k : ldx;
    if (overlap(x_bf16, (uint64_t(rows - 1u) * lx + k) * 2u, scratch, l.total)) return bad(fn, "x overlaps the scratch");
    if (!dev_info().ok) return unsupported(fn, "needs sm_120+ (mxf4nvf4)");
    uint8_t* const base = static_cast<uint8_t*>(scratch);
    DfxQuantParams p{};
    p.x     = x_bf16;
    p.q     = base + l.q_off;
    p.s     = reinterpret_cast<uint32_t*>(base + l.s_off);
    p.rs    = reinterpret_cast<float*>(base + l.r_off);
    p.q_row = l.q_row;
    p.ldx   = lx;
    p.rows  = rows;
    p.k     = k;
    if (terms == 1u) launch_quant_t<1u>(stream, p, force_wide);
    else launch_quant_t<2u>(stream, p, force_wide);
    if (Status st = launch_status(fn); !st.ok()) return st;
    out->scratch = base;
    out->layout  = l;
    out->rows    = rows;
    return Status::Ok();
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Host NVFP4 weight quantizer
// ---------------------------------------------------------------------------------------------------------------------
float mg_df_nvfp4_scale2_host(const uint16_t* w_bf16, uint64_t count, bool* finite) noexcept {
    uint32_t am = 0u;
    bool     fin = true;
    for (uint64_t i = 0; i < count; ++i) {
        const uint32_t a = w_bf16[i] & 0x7FFFu;
        if (a >= 0x7F80u) fin = false;
        am = am > a ? am : a;
    }
    if (finite != nullptr) *finite = fin;
    if (!fin) return 1.0f;
    const float s2 = u2f(am << 16) / 2688.0f;
    return (s2 >= 1.17549435e-38f) ? s2 : 1.0f;  // all-zero / non-normal => 1 (every block code 0 or tiny)
}

void mg_df_quant_bf16_to_nvfp4_host(const uint16_t* w_bf16, uint32_t k, float scale2, uint8_t* q, uint8_t* s,
                                    uint32_t row0, uint32_t nrows) noexcept {
    const uint32_t nb = k / 16u;
    const float    d6 = 6.0f * scale2;
    for (uint32_t r = row0; r < row0 + nrows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const uint64_t idx = uint64_t(r) * nb + b;
            const uint16_t* x  = w_bf16 + idx * 16u;
            uint32_t        am = 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t a = x[j] & 0x7FFFu;
                am               = am > a ? am : a;
            }
            const float    sv    = u2f(am << 16) / d6;
            const uint32_t code  = mg_df_e4m3_rne_code(f2u(sv));
            const float    denom = u2f(mg_df_e4m3_f32_bits(code)) * scale2;
            uint32_t       pk[2] = {0u, 0u};
            if (code != 0u) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    const float    v   = u2f(uint32_t(x[j]) << 16) / denom;
                    const uint32_t nib = mg_df_e2m1_rne_code(f2u(v));
                    pk[j >> 3] |= nib << (4u * (j & 7u));
                }
            }
            for (uint32_t j = 0; j < 8u; ++j) q[idx * 8u + j] = uint8_t((pk[j >> 2] >> (8u * (j & 3u))) & 0xFFu);
            s[idx] = uint8_t(code);
        }
    }
}

Status mg_df_quant_bf16_to_nvfp4(cudaStream_t stream, const uint16_t* w_bf16, uint32_t n, uint32_t k, float scale2,
                                 uint8_t* q, uint8_t* s) {
    constexpr const char* fn = "mg_df_quant_bf16_to_nvfp4";
    if (n == 0u) return Status::Ok();
    if (w_bf16 == nullptr || q == nullptr || s == nullptr) return bad(fn, "null pointer");
    if (k == 0u || k % 16u != 0u) return bad(fn, "k must be a non-zero multiple of 16");
    if (!aligned(w_bf16, 16u) || !aligned(q, 8u)) return bad(fn, "w must be 16-byte and q 8-byte aligned");
    if (!std::isfinite(scale2) || !(scale2 > 0.0f)) return bad(fn, "scale2 must be finite and > 0");
    const uint64_t total = uint64_t(n) * (k / 16u);
    const uint32_t grid  = uint32_t(std::min<uint64_t>((total + 255u) / 256u, 4096u));
    mg_df_nvfp4_wquant_kernel<<<grid, 256, 0, stream>>>(w_bf16, n, k, scale2, q, s);
    return launch_status(fn);
}

// ---------------------------------------------------------------------------------------------------------------------
// Predicates / launchers
// ---------------------------------------------------------------------------------------------------------------------
bool mg_df_mxf4_device_ok() noexcept { return dev_info().ok; }

// Wave G3c recalibration (GB10, test_mg_dflash_mxf4 --bench cfg sweep, W4A4 T 1, 5 layers, ms):
//   op (n_cols, k)              cfg 0    cfg 1    cfg 2    old model (cfg -1)   new pick vs old auto
//   kp x2 (1664, 6656)          0.3533   0.3563   0.3587   2 (0.3584)           0: -1.4 %
//   q|k|v (6144, 6656)          0.5997   0.6175   0.5649   0 (0.5993)           2: -5.7 %
//   o_proj (6656, 4096)         0.3984   0.3856   0.3744   0 (0.3984)           2: -6.0 %
//   gate/up pair (19968, 6656)  3.7469   3.6334   3.4971   1 (3.6471)           2: -4.1 %
//   down (6656, 19968)          1.9628   1.9309   1.9428   0 (1.9604)           2: -0.9 % (cfg 1 within noise)
// The makespan model (waves x per-CTA bytes) is inverted on GB10: every config of these shapes moves the same weight
// bytes, and the time is set by how many independent per-warp weight streams keep the LPDDR5X queue full — cfg 2 (one
// n8 strip per CTA, 4 warps splitting k => 4x the CTAs of cfg 0) wins every shape whose cfg 0 grid already gives each
// SM >= 2 CTAs, while kp (52 cfg 0 CTAs on 48 SMs) is the one shape where cfg 0 leads. Rule (T = 1 AND T = 2):
//   cfg 2 iff ceil(n_cols / 32) >= 2 x SMs (n_cols >= 3072 on 48 SMs), else cfg 0.
// The TP = 2 body shapes (q|k|v 3072 — exactly on the boundary —, o_proj / down 6656, gate/up 9984, fc 6656) therefore
// take cfg 2 and kp (1664) cfg 0.
// Wave G10c: T = 2 used to keep the occupancy-aware makespan model (and its occupancy table, now removed) — i.e. the
// model the T = 1 sweep showed to be inverted on GB10 — although the live DFlash-2 config runs the drafter body (bt2)
// and the fc / K|V ingest at T = 2. T = 2 doubles the per-k-tile A-fragment loads (L1 / L2 resident) but not the weight
// bytes, so the same weight-stream-count argument holds. test_mg_dflash_mxf4 --bench prints "cfg sweep W4A4 T2 (TP = 2
// shapes)" (kp, q|k|v, o_proj, gate/up, down, fc at cfg -1 / 0 / 1 / 2) to confirm on GB10. `k` / `paired` / `terms`
// do not enter the rule (kept in the signature for future recalibration).
uint32_t mg_df_mxf4_auto_cfg(uint32_t n_cols, uint32_t k, uint32_t terms, bool paired) noexcept {
    const uint64_t tiles0 = (uint64_t(n_cols) + bn_of(0u) - 1u) / bn_of(0u);
    if (tiles0 < 2ull * dev_info().sms) return 0u;
    // Wave G13 GB10 #20751 recalibration: at T = 2 on 48 SMs, cfg 1 beats cfg 2 on non-paired shapes
    // q|k|v (n=3072: +5.7%) and o_proj (n=6656, k=2048: +3.3%), while cfg 2 wins gate/up, down, fc.
    if (terms == 2u && !paired && (n_cols <= 3072u || k <= 2048u)) return 1u;
    return 2u;
}

Status mg_df_mxf4_quant(cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k, uint32_t terms,
                        void* scratch, uint64_t scratch_bytes, MgDfMxf4Act* out, uint32_t ldx) {
    return quant_impl("mg_df_mxf4_quant", stream, x_bf16, rows, k, terms, scratch, scratch_bytes, out, ldx, false);
}

Status mg_df_mxf4_quant_wide_for_test(cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k,
                                      uint32_t terms, void* scratch, uint64_t scratch_bytes, MgDfMxf4Act* out,
                                      uint32_t ldx) {
    return quant_impl("mg_df_mxf4_quant_wide_for_test", stream, x_bf16, rows, k, terms, scratch, scratch_bytes, out,
                      ldx, true);
}

Status mg_df_dyn_conv_side0_mxf4_quant(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* kp_bf16,
                                       const uint16_t* base_bf16, uint32_t rows, uint32_t hidden, uint32_t conv_k,
                                       uint32_t conv_g, uint32_t terms, void* scratch, uint64_t scratch_bytes,
                                       MgDfMxf4Act* out) {
    constexpr const char* fn = "mg_df_dyn_conv_side0_mxf4_quant";
    if (out == nullptr || x_bf16 == nullptr || kp_bf16 == nullptr || base_bf16 == nullptr || scratch == nullptr)
        return bad(fn, "null pointer");
    if (rows == 0u || rows > kMgDfMxf4Rows) return bad(fn, "rows must be in 1..16");
    if (terms != 1u && terms != 2u) return bad(fn, "terms must be 1 or 2");
    if (conv_k != 1u && conv_k != 2u) return unsupported(fn, "conv_k must be 1 or 2");
    if (hidden < kMgDfMxf4KAlign || hidden % kMgDfMxf4KAlign != 0u || hidden > kMgDfMxf4ConvMaxH)
        return unsupported(fn, "hidden must be a multiple of 256 in [256, 8192]");
    if (conv_g == 0u || (hidden % conv_g) != 0u) return bad(fn, "conv_g must divide hidden");
    if (!aligned(scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (!aligned(kp_bf16, 2u)) return bad(fn, "kp must be 2-byte aligned");
    if (!aligned(x_bf16, 16u) || !aligned(base_bf16, 16u))
        return unsupported(fn, "x and base must be 16-byte aligned");
    const MgDfMxf4Layout l = mg_df_mxf4_layout(hidden, terms);
    if (scratch_bytes < l.total) return bad(fn, "scratch too small");
    const uint32_t G = hidden / conv_g;
    if (overlap(x_bf16, uint64_t(rows) * hidden * 2u, scratch, l.total) ||
        overlap(kp_bf16, uint64_t(rows) * (2u * conv_k * G) * 2u, scratch, l.total) ||
        overlap(base_bf16, uint64_t(2u * conv_k) * hidden * 2u, scratch, l.total))
        return bad(fn, "scratch overlaps x / kp / base");
    if (!dev_info().ok) return unsupported(fn, "needs sm_120+ (mxf4nvf4)");
    uint8_t* const      base = static_cast<uint8_t*>(scratch);
    DfxConv0QuantParams p{};
    p.q.x     = nullptr;
    p.q.q     = base + l.q_off;
    p.q.s     = reinterpret_cast<uint32_t*>(base + l.s_off);
    p.q.rs    = reinterpret_cast<float*>(base + l.r_off);
    p.q.q_row = l.q_row;
    p.q.ldx   = hidden;
    p.q.rows  = rows;
    p.q.k     = hidden;
    p.x       = x_bf16;
    p.kp      = kp_bf16;
    p.base    = base_bf16;
    p.conv_k  = conv_k;
    p.G       = G;
    p.conv_g  = conv_g;
    if (terms == 1u) mg_df_dyn_conv_side0_mxf4_quant_kernel<1u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
    else mg_df_dyn_conv_side0_mxf4_quant_kernel<2u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
    if (Status st = launch_status(fn); !st.ok()) return st;
    out->scratch = base;
    out->layout  = l;
    out->rows    = rows;
    return Status::Ok();
}

Status mg_df_dyn_conv_side1_rmsnorm_mxf4_quant(cudaStream_t stream, const void* x_in, DType x_dtype,
                                               const uint16_t* kp_bf16, const uint16_t* base_bf16,
                                               uint16_t* res_inout_bf16, const uint16_t* norm_w_bf16,
                                               uint16_t* norm_out_bf16, uint32_t rows, uint32_t hidden,
                                               uint32_t conv_k, uint32_t conv_g, float eps, uint32_t terms,
                                               uint32_t quant_row_offset, void* scratch, uint64_t scratch_bytes,
                                               MgDfMxf4Act* out) {
    constexpr const char* fn = "mg_df_dyn_conv_side1_rmsnorm_mxf4_quant";
    if (out == nullptr || x_in == nullptr || kp_bf16 == nullptr || base_bf16 == nullptr || res_inout_bf16 == nullptr ||
        norm_w_bf16 == nullptr || norm_out_bf16 == nullptr || scratch == nullptr)
        return bad(fn, "null pointer");
    if (x_dtype != DType::BF16 && x_dtype != DType::F32) return unsupported(fn, "x_dtype must be BF16 or F32");
    if (rows == 0u || rows > kMgDfMxf4Rows) return bad(fn, "rows must be in 1..16");
    if (quant_row_offset > 1u || rows <= quant_row_offset)
        return bad(fn, "quant_row_offset must be 0 or 1 and < rows");
    if (terms != 1u && terms != 2u) return bad(fn, "terms must be 1 or 2");
    if (conv_k != 1u && conv_k != 2u) return unsupported(fn, "conv_k must be 1 or 2");
    if (hidden < kMgDfMxf4KAlign || hidden % kMgDfMxf4KAlign != 0u || hidden > kMgDfMxf4ConvMaxH)
        return unsupported(fn, "hidden must be a multiple of 256 in [256, 8192]");
    if (conv_g == 0u || (hidden % conv_g) != 0u) return bad(fn, "conv_g must divide hidden");
    if (!aligned(scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    const MgDfMxf4Layout l = mg_df_mxf4_layout(hidden, terms);
    if (scratch_bytes < l.total) return bad(fn, "scratch too small");
    const uint32_t G     = hidden / conv_g;
    const uint64_t bytes = uint64_t(rows) * hidden * 2u;
    const uint64_t xb    = bytes * (x_dtype == DType::F32 ? 2u : 1u);
    const uint64_t kpb   = uint64_t(rows) * 2u * conv_k * G * 2u;
    const uint64_t baseb = uint64_t(2u * conv_k) * hidden * 2u;
    const uint64_t nwb   = uint64_t(hidden) * 2u;
    if (overlap(x_in, xb, res_inout_bf16, bytes) || overlap(x_in, xb, norm_out_bf16, bytes) ||
        overlap(norm_out_bf16, bytes, res_inout_bf16, bytes) || overlap(norm_out_bf16, bytes, kp_bf16, kpb) ||
        overlap(kp_bf16, kpb, res_inout_bf16, bytes) || overlap(base_bf16, baseb, res_inout_bf16, bytes) ||
        overlap(norm_w_bf16, nwb, res_inout_bf16, bytes) || overlap(base_bf16, baseb, norm_out_bf16, bytes) ||
        overlap(norm_w_bf16, nwb, norm_out_bf16, bytes))
        return bad(fn, "aliased conv1_rmsnorm operands");
    if (overlap(x_in, xb, scratch, l.total) || overlap(kp_bf16, kpb, scratch, l.total) ||
        overlap(base_bf16, baseb, scratch, l.total) || overlap(res_inout_bf16, bytes, scratch, l.total) ||
        overlap(norm_w_bf16, nwb, scratch, l.total) || overlap(norm_out_bf16, bytes, scratch, l.total))
        return bad(fn, "scratch overlaps conv1_rmsnorm operands");
    if (!dev_info().ok) return unsupported(fn, "needs sm_120+ (mxf4nvf4)");
    uint8_t* const      base = static_cast<uint8_t*>(scratch);
    DfxConv1QuantParams p{};
    p.q.x              = nullptr;
    p.q.q              = base + l.q_off;
    p.q.s              = reinterpret_cast<uint32_t*>(base + l.s_off);
    p.q.rs             = reinterpret_cast<float*>(base + l.r_off);
    p.q.q_row          = l.q_row;
    p.q.ldx            = hidden;
    p.q.rows           = rows;
    p.q.k              = hidden;
    p.x                = x_in;
    p.kp               = kp_bf16;
    p.base             = base_bf16;
    p.res              = res_inout_bf16;
    p.nw               = norm_w_bf16;
    p.nout             = norm_out_bf16;
    p.eps              = eps;
    p.x_f32            = x_dtype == DType::F32 ? 1 : 0;
    p.conv_k           = conv_k;
    p.G                = G;
    p.conv_g           = conv_g;
    p.quant_row_offset = quant_row_offset;
    if (terms == 1u) mg_df_dyn_conv_side1_rmsnorm_mxf4_quant_kernel<1u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
    else mg_df_dyn_conv_side1_rmsnorm_mxf4_quant_kernel<2u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
    if (Status st = launch_status(fn); !st.ok()) return st;
    out->scratch = base;
    out->layout  = l;
    out->rows    = rows - quant_row_offset;
    return Status::Ok();
}

Status mg_df_mxf4_linear(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& w, void* out, DType out_dtype,
                         uint32_t ldo, int cfg) {
    constexpr const char* fn = "mg_df_mxf4_linear";
    if (Status st = check_act(fn, a); !st.ok()) return st;
    if (Status st = check_w(fn, w, a.layout.k); !st.ok()) return st;
    if (out == nullptr) return bad(fn, "null out");
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (cfg < -1 || cfg >= int(kMgDfMxf4NumCfgs)) return bad(fn, "cfg must be -1, 0, 1 or 2");
    const uint32_t lo = ldo == 0u ? w.n : ldo;
    if (lo < w.n) return bad(fn, "ldo < w.n");
    const uint64_t es = out_dtype == DType::F32 ? 4u : 2u;
    if (!aligned(out, es)) return bad(fn, "out misaligned for its dtype");
    if (overlap(out, (uint64_t(a.rows - 1u) * lo + w.n) * es, a.scratch, a.layout.total)) return bad(fn, "out overlaps the scratch");
    if (!dev_info().ok) return unsupported(fn, "needs sm_120+ (mxf4nvf4)");
    const uint32_t c = cfg < 0 ? mg_df_mxf4_auto_cfg(w.n, a.layout.k, a.layout.terms, false) : uint32_t(cfg);
    DfxGemmParams  p{};
    fill_act(p, a);
    DfxSeg& sg = p.seg[0];
    sg.w       = w.w;
    sg.sb      = w.s_block;
    sg.out     = out;
    sg.ss      = w.scalar_scale;
    sg.n       = w.n;
    sg.tiles   = (w.n + bn_of(c) - 1u) / bn_of(c);
    sg.ldo     = lo;
    sg.pair    = (lo % 2u == 0u && aligned(out, 2u * es)) ? 1u : 0u;
    if (out_dtype == DType::F32) launch_gemm<kModeF32>(c, a.layout.terms, sg.tiles, stream, p);
    else launch_gemm<kModeBf16>(c, a.layout.terms, sg.tiles, stream, p);
    return launch_status(fn);
}

Status mg_df_mxf4_qkv(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& wq, uint16_t* q_out,
                      const MgNvfp4Weight& wk, uint16_t* k_out, const MgNvfp4Weight& wv, uint16_t* v_out, int cfg) {
    constexpr const char* fn = "mg_df_mxf4_qkv";
    if (Status st = check_act(fn, a); !st.ok()) return st;
    if (cfg < -1 || cfg >= int(kMgDfMxf4NumCfgs)) return bad(fn, "cfg must be -1, 0, 1 or 2");
    const MgNvfp4Weight* ws[3]   = {&wq, &wk, &wv};
    uint16_t*            outs[3] = {q_out, k_out, v_out};
    uint32_t             nseg = 0u, ncols = 0u;
    for (uint32_t i = 0; i < 3u; ++i) {
        if (outs[i] == nullptr) continue;
        if (Status st = check_w(fn, *ws[i], a.layout.k); !st.ok()) return st;
        if (!aligned(outs[i], 2u)) return bad(fn, "out must be 2-byte aligned");
        if (overlap(outs[i], uint64_t(a.rows) * ws[i]->n * 2u, a.scratch, a.layout.total))
            return bad(fn, "out overlaps the scratch");
        ncols += ws[i]->n;
        ++nseg;
    }
    if (nseg == 0u) return Status::Ok();
    if (!dev_info().ok) return unsupported(fn, "needs sm_120+ (mxf4nvf4)");
    const uint32_t c = cfg < 0 ? mg_df_mxf4_auto_cfg(ncols, a.layout.k, a.layout.terms, false) : uint32_t(cfg);
    DfxGemmParams  p{};
    fill_act(p, a);
    uint32_t si = 0u, grid = 0u;
    for (uint32_t i = 0; i < 3u; ++i) {
        if (outs[i] == nullptr) continue;
        const MgNvfp4Weight& w  = *ws[i];
        DfxSeg&              sg = p.seg[si++];
        sg.w                    = w.w;
        sg.sb                   = w.s_block;
        sg.out                  = outs[i];
        sg.ss                   = w.scalar_scale;
        sg.n                    = w.n;
        sg.tiles                = (w.n + bn_of(c) - 1u) / bn_of(c);
        sg.ldo                  = w.n;
        sg.pair                 = (w.n % 2u == 0u && aligned(outs[i], 4u)) ? 1u : 0u;
        grid += sg.tiles;
    }
    launch_gemm<kModeBf16>(c, a.layout.terms, grid, stream, p);
    return launch_status(fn);
}

Status mg_df_mxf4_gate_up_swiglu(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& wg,
                                 const MgNvfp4Weight& wu, uint16_t* out_bf16, int cfg) {
    constexpr const char* fn = "mg_df_mxf4_gate_up_swiglu";
    if (Status st = check_act(fn, a); !st.ok()) return st;
    if (Status st = check_w(fn, wg, a.layout.k); !st.ok()) return st;
    if (Status st = check_w(fn, wu, a.layout.k); !st.ok()) return st;
    if (wu.n != wg.n) return bad(fn, "gate / up must share [N, K]");
    if (out_bf16 == nullptr) return bad(fn, "null out");
    if (!aligned(out_bf16, 2u)) return bad(fn, "out must be 2-byte aligned");
    if (cfg < -1 || cfg >= int(kMgDfMxf4NumCfgs)) return bad(fn, "cfg must be -1, 0, 1 or 2");
    if (overlap(out_bf16, uint64_t(a.rows) * wg.n * 2u, a.scratch, a.layout.total)) return bad(fn, "out overlaps the scratch");
    if (!dev_info().ok) return unsupported(fn, "needs sm_120+ (mxf4nvf4)");
    const uint32_t c = cfg < 0 ? mg_df_mxf4_auto_cfg(wg.n, a.layout.k, a.layout.terms, true) : uint32_t(cfg);
    DfxGemmParams  p{};
    fill_act(p, a);
    DfxSeg& g = p.seg[0];
    g.w       = wg.w;
    g.sb      = wg.s_block;
    g.out     = out_bf16;
    g.ss      = wg.scalar_scale;
    g.n       = wg.n;
    g.tiles   = (wg.n + bn_of(c) - 1u) / bn_of(c);
    g.ldo     = wg.n;
    g.pair    = (wg.n % 2u == 0u && aligned(out_bf16, 4u)) ? 1u : 0u;
    DfxSeg& u = p.seg[1];
    u.w       = wu.w;
    u.sb      = wu.s_block;
    u.ss      = wu.scalar_scale;
    u.n       = wu.n;
    launch_gemm<kModeSwiglu>(c, a.layout.terms, g.tiles, stream, p);
    return launch_status(fn);
}

Status mg_df_mxf4_lm_head_top16(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& w, int32_t vocab_offset,
                                void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32, float* out_vals_f32) {
    constexpr const char* fn = "mg_df_mxf4_lm_head_top16";
    if (Status st = check_act(fn, a); !st.ok()) return st;
    if (Status st = check_w(fn, w, a.layout.k); !st.ok()) return st;
    if (scratch == nullptr || out_ids_i32 == nullptr || out_vals_f32 == nullptr) return bad(fn, "null pointer");
    if (w.n > 0x7FFFFFFFu) return bad(fn, "w.n out of range");
    if (vocab_offset < 0 || int64_t(vocab_offset) + w.n > 0x7FFFFFFFLL) return bad(fn, "vocab_offset out of range");
    const uint32_t rows = a.rows;
    if (scratch_bytes < mg_df_lm_head_top16_scratch_bytes(rows)) return bad(fn, "scratch too small");
    if (!aligned(scratch, 4u)) return bad(fn, "scratch must be 4-byte aligned");
    if (!dev_info().ok) return unsupported(fn, "needs sm_120+ (mxf4nvf4)");
    const uint64_t ls    = uint64_t(rows) * kMgDfTopK;
    const uint64_t slots = uint64_t(kMgDfMxf4HeadCtas) + 2u;
    auto* const    ids   = static_cast<int32_t*>(scratch);
    auto* const    vals  = reinterpret_cast<float*>(ids + slots * ls);
    const uint32_t G     = mg_df_mxf4_head_ctas(w.n);
    DfxHeadParams  p{};
    p.aq           = a.scratch + a.layout.q_off;
    p.as           = a.scratch + a.layout.s_off;
    p.ar           = reinterpret_cast<const float*>(a.scratch + a.layout.r_off);
    p.w            = w.w;
    p.sb           = w.s_block;
    p.lid          = ids;
    p.lval         = vals;
    p.ss           = w.scalar_scale;
    p.a_qrow       = a.layout.q_row;
    p.rows         = rows;
    p.k            = a.layout.k;
    p.n            = w.n;
    p.vocab_offset = vocab_offset;
    if (a.layout.terms == 1u) mg_df_mxf4_head_kernel<1u><<<G, kThreads, 0, stream>>>(p);
    else mg_df_mxf4_head_kernel<2u><<<G, kThreads, 0, stream>>>(p);
    if (Status st = launch_status(fn); !st.ok()) return st;
    // Exact list merge (mg_dflash_exact.cu): the top-16 of the union is unique under the strict total order.
    if (G <= kMgDfMaxMergeLists) return mg_df_top16_merge_exact(stream, ids, vals, G, ls, rows, out_ids_i32, out_vals_f32);
    int32_t* const t_ids  = ids + uint64_t(kMgDfMxf4HeadCtas) * ls;
    float* const   t_vals = vals + uint64_t(kMgDfMxf4HeadCtas) * ls;
    if (Status st = mg_df_top16_merge_exact(stream, ids, vals, kMgDfMaxMergeLists, ls, rows, t_ids, t_vals); !st.ok())
        return st;
    const uint64_t o = uint64_t(kMgDfMaxMergeLists) * ls;
    if (Status st = mg_df_top16_merge_exact(stream, ids + o, vals + o, G - kMgDfMaxMergeLists, ls, rows, t_ids + ls,
                                            t_vals + ls);
        !st.ok())
        return st;
    return mg_df_top16_merge_exact(stream, t_ids, t_vals, 2u, ls, rows, out_ids_i32, out_vals_f32);
}

Status mg_df_mxf4_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_df_mxf4_kernel_attrs_for_test", "null out");
    const void* const fns[] = {
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<4u, 1u, kModeBf16>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 1u, kModeBf16>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 1u, kModeBf16>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<4u, 2u, kModeBf16>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 2u, kModeBf16>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 2u, kModeBf16>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<4u, 1u, kModeF32>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 1u, kModeF32>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 1u, kModeF32>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<4u, 2u, kModeF32>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 2u, kModeF32>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 2u, kModeF32>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<4u, 1u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 1u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 1u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<4u, 2u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 2u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 2u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_head_kernel<1u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_head_kernel<2u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<1u, 1u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<1u, 2u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<1u, 3u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<2u, 1u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<2u, 2u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<2u, 3u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_wide_kernel<1u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_wide_kernel<2u>),
        reinterpret_cast<const void*>(&mg_df_dyn_conv_side0_mxf4_quant_kernel<1u>),
        reinterpret_cast<const void*>(&mg_df_dyn_conv_side0_mxf4_quant_kernel<2u>),
        reinterpret_cast<const void*>(&mg_df_dyn_conv_side1_rmsnorm_mxf4_quant_kernel<1u>),
        reinterpret_cast<const void*>(&mg_df_dyn_conv_side1_rmsnorm_mxf4_quant_kernel<2u>),
        reinterpret_cast<const void*>(&mg_df_nvfp4_wquant_kernel),
    };
    static_assert(sizeof(fns) / sizeof(fns[0]) == kMgDfMxf4NumKernels, "audit covers every instantiated kernel");
    uint32_t mx_lb = 0u, mx_regs = 0u;
    for (const void* f : fns) {
        cudaFuncAttributes at{};
        const cudaError_t  e = cudaFuncGetAttributes(&at, f);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_df_mxf4_kernel_attrs_for_test: ") + cudaGetErrorString(e));
        }
        mx_lb   = std::max(mx_lb, uint32_t(at.localSizeBytes));
        mx_regs = std::max(mx_regs, uint32_t(at.numRegs));
    }
    *max_local_bytes = mx_lb;
    *max_regs        = mx_regs;
    *num_kernels     = kMgDfMxf4NumKernels;
    return Status::Ok();
}

} // namespace stator::muse_glimmer::kernels
