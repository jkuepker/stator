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
// SMEM operand rows are 32 B (one k-tile); their 16 B halves are XOR-swizzled by bit 2 of the row (conflict-free
// ldmatrix and cp.async). One cp.async stage = kKS = 4 k-tiles:
//   A E2M1 [T][4][16][32 B] | A scale words [4][T][16] | B E2M1 [4][rows_b][32 B] | B scale words [rows_b][4]
// (the B scale words of a weight row for 4 consecutive k-tiles are ONE 16 B chunk: k % 256 == 0, 16 B aligned s_block).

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

constexpr uint32_t kThreads    = 128;  // 4 warps
constexpr uint32_t kKS         = 4;    // k-tiles per cp.async stage
constexpr uint32_t kStages     = 3;    // ring depth
constexpr uint32_t kQThreads   = 256;  // quantizer CTA
constexpr uint32_t kHeadBN     = kMgDfMxf4HeadBN;
constexpr uint32_t kHeadStride = kHeadBN + 4u;
constexpr uint32_t kFull       = 0xFFFFFFFFu;
constexpr uint32_t kModeBf16   = 0u;
constexpr uint32_t kModeF32    = 1u;
constexpr uint32_t kModeSwiglu = 2u;
static_assert(kMgDfMxf4KAlign == 64u * kKS, "k-stage == 4 k-tiles");
static_assert(kMgDfMxf4HeadCtas == kMgDfHeadCtas, "same list count / scratch formula as the W4A16 fused head");

template <uint32_t kRowsB, uint32_t kTerms>
struct Sm {
    static constexpr uint32_t kAQ    = 0u;
    static constexpr uint32_t kAS    = kTerms * kKS * 16u * 32u;
    static constexpr uint32_t kBQ    = kAS + kTerms * kKS * 16u * 4u;
    static constexpr uint32_t kBS    = kBQ + kKS * kRowsB * 32u;
    static constexpr uint32_t kStage = kBS + kRowsB * kKS * 4u;
    static constexpr uint32_t kRing  = kStages * kStage;
};
static_assert(Sm<32u, 1u>::kStage == 6912u && Sm<8u, 1u>::kStage == 3456u && Sm<64u, 1u>::kStage == 11520u,
              "stage audit (T = 1)");
static_assert(Sm<32u, 2u>::kStage == 9216u && Sm<64u, 2u>::kStage == 13824u, "stage audit (T = 2)");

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
// Merges tile row (kHeadBN candidates, ids vocab_offset + col0 + j) into the sorted running list lv / li (one warp).
__device__ __forceinline__ void dfx_merge_row(const float* tile_row, float* lv, int32_t* li, uint32_t lane,
                                              uint32_t col0, uint32_t N, int32_t vocab_offset) {
    float          v0 = tile_row[lane], v1 = tile_row[lane + 32u];
    const uint32_t c0 = col0 + lane, c1 = col0 + lane + 32u;
    int32_t        i0 = c0 < N ? int32_t(c0) + vocab_offset : -1;
    int32_t        i1 = c1 < N ? int32_t(c1) + vocab_offset : -1;
    const float    tv = lv[kMgDfTopK - 1u];
    const int32_t  ti = li[kMgDfTopK - 1u];
    if (!dfx_better(v0, i0, tv, ti)) i0 = -1;
    if (!dfx_better(v1, i1, tv, ti)) i1 = -1;
    if (__ballot_sync(kFull, i0 >= 0 || i1 >= 0) == 0u) return;
    float   ev = lane < kMgDfTopK ? lv[lane] : dfx_neg_inf();
    int32_t ei = lane < kMgDfTopK ? li[lane] : -1;
    __syncwarp();
    for (uint32_t j = 0; j < kMgDfTopK; ++j) {
        float   bv = ev;
        int32_t bi = ei;
        if (dfx_better(v0, i0, bv, bi)) {
            bv = v0;
            bi = i0;
        }
        if (dfx_better(v1, i1, bv, bi)) {
            bv = v1;
            bi = i1;
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            const float   ov = __shfl_xor_sync(kFull, bv, off);
            const int32_t oi = __shfl_xor_sync(kFull, bi, off);
            if (dfx_better(ov, oi, bv, bi)) {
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
            lv[j] = bi >= 0 ? bv : dfx_neg_inf();
            li[j] = bi;
        }
    }
    __syncwarp();
}

// =====================================================================================================================
// (1) Activation quantizer: one CTA per row of the m16 tile (grid 16), 256 threads. Pass 1: |BF16| bit max over the
// row (L1 / L2 resident: <= 96 KB). Pass 2: 16-element blocks b = base + tid (uniform trip count: the 4 lanes of a
// k-tile OR-merge their scale bytes by shuffles). Rows >= rows: exact zeros.
// =====================================================================================================================
template <uint32_t kTerms>
__launch_bounds__(kQThreads, 2)
__global__ void mg_df_mxf4_quant_kernel(DfxQuantParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    __shared__ uint32_t red[kQThreads / 32u];
    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nblk = p.k >> 4;
    const uint32_t nkt  = p.k >> 6;
    uint8_t* const qrow = p.q + uint64_t(row) * p.q_row;
    if (row >= p.rows) {  // block-uniform: padded row of the m16 tile
        for (uint32_t i = tid; i < nblk * kTerms; i += kQThreads)
            *reinterpret_cast<uint2*>(qrow + uint64_t(i) * 8u) = make_uint2(0u, 0u);
        for (uint32_t i = tid; i < nkt * kTerms; i += kQThreads) p.s[uint64_t(i) * kMgDfMxf4Rows + row] = 0u;
        if (tid == 0u) p.rs[row] = 0.0f;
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

// =====================================================================================================================
// (2) Linear / Q|K|V / paired gate+up+SwiGLU: one m16 tile, BN = 8 kWN output columns per CTA (per weight), 4 warps =
// kWN (N) x kWK (K). Warp (wn, wk) computes columns [c0 + 8 wn, +8) (and, paired, the same up columns) over the
// k-tiles kk == wk (mod kWK) of every stage, ascending; the kWK partial accumulators are summed in fixed order.
// =====================================================================================================================
template <uint32_t kWN, uint32_t kTerms, uint32_t kMode>
__launch_bounds__(kThreads, 4)
__global__ void mg_df_mxf4_gemm_kernel(DfxGemmParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr bool     kPair  = kMode == kModeSwiglu;
    constexpr uint32_t kWK    = 4u / kWN;
    constexpr uint32_t kNT    = kPair ? 2u : 1u;
    constexpr uint32_t kRowsB = 8u * kWN * kNT;
    constexpr uint32_t kBN    = 8u * kWN;
    using S                   = Sm<kRowsB, kTerms>;
    static_assert(kWN * kWK == 4u && (kWN == 1u || kWN == 2u || kWN == 4u), "4 warps");
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(S::kRing <= 48u * 1024u, "static SMEM");
    static_assert(kTerms == 2u || 4u * (S::kRing + 1024u) <= 100u * 1024u, "T = 1: 4 CTAs / SM fit 100 KiB SMEM");
    static_assert((kWK - 1u) * kWN * kNT * 4u * 32u * 4u <= S::kRing, "K-split partials fit the drained ring");
    __shared__ __align__(128) uint8_t smem[S::kRing];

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
    const DfxSeg   su  = p.seg[1];  // paired: up weight
    const uint32_t c0  = t * kBN;
    const uint32_t nks = p.k >> 8;
    const uint64_t kh  = p.k >> 1;
    const uint64_t kb  = p.k >> 4;

    // ---- cp.async producers ----------------------------------------------------------------------------------------
    // A E2M1: 128 T 16-B chunks per stage (T per thread); chunk c of a row's 128 T stage bytes = (k-tile c / 2T, term
    // (c / 2) % T, half c % 2).
    uint32_t aq_src[kTerms];
    uint32_t aq_dst[kTerms];
#pragma unroll
    for (uint32_t i = 0u; i < kTerms; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        const uint32_t row  = idx / (8u * kTerms);
        const uint32_t c    = idx % (8u * kTerms);
        const uint32_t kk   = c / (2u * kTerms);
        const uint32_t tt   = (c >> 1) % kTerms;
        const uint32_t half = c & 1u;
        aq_src[i]           = row * p.a_qrow + c * 16u;
        aq_dst[i]           = S::kAQ + ((tt * kKS + kk) * 16u + row) * 32u + ((half ^ ((row >> 2) & 1u)) << 4);
    }
    const bool as_on = tid < kTerms * kKS * 4u;  // A scale words: 16 T chunks per stage, copied verbatim
    // B E2M1: rows_b x 4 k-tiles x 2 halves.
    constexpr uint32_t kBQc = kRowsB * kKS * 2u;
    constexpr uint32_t kBQi = (kBQc + kThreads - 1u) / kThreads;
    const uint8_t*     bq_src[kBQi];
    uint32_t           bq_dst[kBQi];
    uint32_t           bq_bytes[kBQi];
    bool               bq_on[kBQi];
#pragma unroll
    for (uint32_t i = 0u; i < kBQi; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        bq_on[i]            = idx < kBQc;
        const uint32_t ii   = bq_on[i] ? idx : 0u;
        const uint32_t br   = ii >> 3;
        const uint32_t c    = ii & 7u;
        const uint32_t kk   = c >> 1;
        const uint32_t half = c & 1u;
        const bool     up   = kPair && br >= kRowsB / 2u;
        const uint32_t grow = c0 + (up ? br - kRowsB / 2u : br);
        const bool     ok   = bq_on[i] && grow < (up ? su.n : sg.n);
        bq_src[i]           = (up ? su.w : sg.w) + (ok ? uint64_t(grow) * kh : 0u) + c * 16u;
        bq_dst[i]           = S::kBQ + (kk * kRowsB + br) * 32u + ((half ^ ((br >> 2) & 1u)) << 4);
        bq_bytes[i]         = ok ? 16u : 0u;
    }
    // B scale words: one 16 B chunk (4 k-tiles) per weight row and stage.
    const bool           bs_on   = tid < kRowsB;
    const uint32_t       bs_br   = bs_on ? tid : 0u;
    const bool           bs_up   = kPair && bs_br >= kRowsB / 2u;
    const uint32_t       bs_grow = c0 + (bs_up ? bs_br - kRowsB / 2u : bs_br);
    const bool           bs_ok   = bs_on && bs_grow < (bs_up ? su.n : sg.n);
    const uint8_t* const bs_src  = (bs_up ? su.sb : sg.sb) + (bs_ok ? uint64_t(bs_grow) * kb : 0u);
    const uint32_t       bs_dst  = S::kBS + bs_br * 16u;
    const uint32_t       bs_b    = bs_ok ? 16u : 0u;

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    // By-value captures only (no address of the parameter / register arrays escapes => LOCAL 0).
    auto issue = [=](uint32_t st, uint32_t stage) {
        const uint32_t sb  = s_base + stage * S::kStage;
        const uint32_t kt0 = st * kKS;
#pragma unroll
        for (uint32_t i = 0u; i < kTerms; ++i)
            dfx_cp16(sb + aq_dst[i], p.aq + aq_src[i] + uint64_t(kt0) * (kTerms * 32u), 16u);
        if (as_on) dfx_cp16(sb + S::kAS + tid * 16u, p.as + uint64_t(kt0) * (kTerms * 64u) + tid * 16u, 16u);
#pragma unroll
        for (uint32_t i = 0u; i < kBQi; ++i) {
            if (bq_on[i]) dfx_cp16(sb + bq_dst[i], bq_src[i] + uint64_t(kt0) * 32u, bq_bytes[i]);
        }
        if (bs_on) dfx_cp16(sb + bs_dst, bs_src + uint64_t(kt0) * 4u, bs_b);
    };

    // ---- consumer addressing ---------------------------------------------------------------------------------------
    const uint32_t q8   = lane >> 3;
    const uint32_t r8   = lane & 7u;
    const uint32_t swz  = (r8 >> 2) & 1u;
    const uint32_t a_ld = ((((q8 & 1u) << 3) + r8) << 5) + (((q8 >> 1) ^ swz) << 4);
    const uint32_t a_sc = (gid + ((tig & 1u) << 3)) << 2;
    uint32_t       b_row[kNT];
#pragma unroll
    for (uint32_t j = 0u; j < kNT; ++j) b_row[j] = kPair ? j * (kRowsB / 2u) + wn * 8u : wn * 8u;
    const uint32_t b_sel = (kNT == 2u && (q8 >> 1) != 0u) ? b_row[kNT - 1u] : b_row[0];
    const uint32_t b_ld  = ((b_sel + r8) << 5) + (((q8 & 1u) ^ swz) << 4);

    float acc[kNT][4];
#pragma unroll
    for (uint32_t j = 0u; j < kNT; ++j) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) acc[j][e] = 0.0f;
    }

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < nks) issue(s, s);
        dfx_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t st = 0u; st < nks; ++st) {
        dfx_wait<int(kStages) - 2>();  // stage st landed (this thread's copies)
        __syncthreads();               // ... and every thread's; stage wr (st - 1) fully consumed
        const uint32_t sb = s_base + rd * S::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;
        if (st + kStages - 1u < nks) issue(st + kStages - 1u, wr);
        dfx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;
#pragma unroll
        for (uint32_t kq = 0u; kq < kKS / kWK; ++kq) {
            const uint32_t kk = kq * kWK + wk;
            uint32_t       bf[kNT][2];
            if constexpr (kNT == 1u) {
                dfx_ldsm2(sb + S::kBQ + kk * (kRowsB * 32u) + b_ld, bf[0]);
            } else {
                uint32_t r4[4];
                dfx_ldsm4(sb + S::kBQ + kk * (kRowsB * 32u) + b_ld, r4);
                bf[0][0] = r4[0];
                bf[0][1] = r4[1];
                bf[kNT - 1u][0] = r4[2];
                bf[kNT - 1u][1] = r4[3];
            }
            uint32_t sbw[kNT];
#pragma unroll
            for (uint32_t j = 0u; j < kNT; ++j) sbw[j] = dfx_lds32(sb + S::kBS + ((b_row[j] + gid) << 4) + (kk << 2));
            // Per element: k-tile ascending (within the warp's k-group), term 0 then term 1.
#pragma unroll
            for (uint32_t tt = 0u; tt < kTerms; ++tt) {
                uint32_t af[4];
                dfx_ldsm4(sb + S::kAQ + (tt * kKS + kk) * 512u + a_ld, af);
                const uint32_t sa = dfx_lds32(sb + S::kAS + (kk * kTerms + tt) * 64u + a_sc);
#pragma unroll
                for (uint32_t j = 0u; j < kNT; ++j) dfx_mma(acc[j], af, bf[j][0], bf[j][1], sa, sbw[j]);
            }
        }
    }
    dfx_wait<0>();  // nothing in flight at exit / before the ring is reused

    if constexpr (kWK > 1u) {
        __syncthreads();  // every warp finished reading the ring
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
    const uint32_t c = c0 + wn * 8u + 2u * tig;  // even
    if (c >= sg.n) return;
    const bool two = c + 1u < sg.n;
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t r = gid + 8u * h;
        if (r >= p.rows) continue;
        const float    srow = p.ar[r];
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
// (3) Persistent lm_head -> per-CTA top-16. CTA b owns the 64-column tiles b, b + G, ...; the (tile, k-stage) pairs are
// flattened into ONE cp.async stream so the next tile's weights are in flight while the current tile merges. 4 warps x
// 2 n8 subtiles (16 columns) over the full K, ascending k-tiles (== cfg 0 per element).
// =====================================================================================================================
template <uint32_t kTerms>
__launch_bounds__(kThreads, 2)
__global__ void mg_df_mxf4_head_kernel(DfxHeadParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint32_t kRowsB = kHeadBN;
    using S                   = Sm<kRowsB, kTerms>;
    constexpr uint32_t kTileOff = S::kRing;
    constexpr uint32_t kLvOff   = kTileOff + kMgDfMxf4Rows * kHeadStride * 4u;
    constexpr uint32_t kLiOff   = kLvOff + kMgDfMxf4Rows * kMgDfTopK * 4u;
    constexpr uint32_t kBytes   = kLiOff + kMgDfMxf4Rows * kMgDfTopK * 4u;
    static_assert(kBytes <= 48u * 1024u, "static SMEM");
    static_assert(2u * (kBytes + 1024u) <= 100u * 1024u, "2 CTAs / SM (kMgDfMxf4HeadCtas = 2 x 48)");
    __shared__ __align__(128) uint8_t smem[kBytes];
    float* const   tile = reinterpret_cast<float*>(smem + kTileOff);
    float* const   lv   = reinterpret_cast<float*>(smem + kLvOff);
    int32_t* const li   = reinterpret_cast<int32_t*>(smem + kLiOff);

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    for (uint32_t i = tid; i < kMgDfMxf4Rows * kMgDfTopK; i += kThreads) {
        lv[i] = dfx_neg_inf();
        li[i] = -1;
    }

    const uint32_t G        = gridDim.x;
    const uint32_t b        = blockIdx.x;
    const uint32_t tiles    = (p.n + kHeadBN - 1u) / kHeadBN;
    const uint32_t my_tiles = b < tiles ? (tiles - 1u - b) / G + 1u : 0u;
    const uint32_t nks      = p.k >> 8;
    const uint32_t n_it     = my_tiles * nks;
    const uint64_t kh       = p.k >> 1;
    const uint64_t kb       = p.k >> 4;

    uint32_t aq_src[kTerms];
    uint32_t aq_dst[kTerms];
#pragma unroll
    for (uint32_t i = 0u; i < kTerms; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        const uint32_t row  = idx / (8u * kTerms);
        const uint32_t c    = idx % (8u * kTerms);
        const uint32_t kk   = c / (2u * kTerms);
        const uint32_t tt   = (c >> 1) % kTerms;
        const uint32_t half = c & 1u;
        aq_src[i]           = row * p.a_qrow + c * 16u;
        aq_dst[i]           = S::kAQ + ((tt * kKS + kk) * 16u + row) * 32u + ((half ^ ((row >> 2) & 1u)) << 4);
    }
    const bool         as_on = tid < kTerms * kKS * 4u;
    constexpr uint32_t kBQi  = (kRowsB * kKS * 2u) / kThreads;  // 4
    static_assert(kBQi * kThreads == kRowsB * kKS * 2u, "B chunk coverage");
    uint32_t bq_off[kBQi];  // c * 16 (within the row's stage bytes)
    uint32_t bq_row[kBQi];
    uint32_t bq_dst[kBQi];
#pragma unroll
    for (uint32_t i = 0u; i < kBQi; ++i) {
        const uint32_t idx  = tid + i * kThreads;
        const uint32_t br   = idx >> 3;
        const uint32_t c    = idx & 7u;
        bq_off[i]           = c * 16u;
        bq_row[i]           = br;
        bq_dst[i]           = S::kBQ + ((c >> 1) * kRowsB + br) * 32u + (((c & 1u) ^ ((br >> 2) & 1u)) << 4);
    }
    const bool     bs_on  = tid < kRowsB;
    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    auto issue = [=](uint32_t it, uint32_t stage) {
        const uint32_t tl  = it / nks;
        const uint32_t st  = it - tl * nks;
        const uint32_t col = (b + tl * G) * kHeadBN;
        const uint32_t sb  = s_base + stage * S::kStage;
        const uint32_t kt0 = st * kKS;
#pragma unroll
        for (uint32_t i = 0u; i < kTerms; ++i)
            dfx_cp16(sb + aq_dst[i], p.aq + aq_src[i] + uint64_t(kt0) * (kTerms * 32u), 16u);
        if (as_on) dfx_cp16(sb + S::kAS + tid * 16u, p.as + uint64_t(kt0) * (kTerms * 64u) + tid * 16u, 16u);
#pragma unroll
        for (uint32_t i = 0u; i < kBQi; ++i) {
            const uint32_t grow = col + bq_row[i];
            const bool     ok   = grow < p.n;
            dfx_cp16(sb + bq_dst[i], p.w + (ok ? uint64_t(grow) * kh : 0u) + uint64_t(kt0) * 32u + bq_off[i],
                     ok ? 16u : 0u);
        }
        if (bs_on) {
            const uint32_t grow = col + tid;
            const bool     ok   = grow < p.n;
            dfx_cp16(sb + S::kBS + tid * 16u, p.sb + (ok ? uint64_t(grow) * kb : 0u) + uint64_t(kt0) * 4u, ok ? 16u : 0u);
        }
    };

    const uint32_t q8   = lane >> 3;
    const uint32_t r8   = lane & 7u;
    const uint32_t swz  = (r8 >> 2) & 1u;
    const uint32_t a_ld = ((((q8 & 1u) << 3) + r8) << 5) + (((q8 >> 1) ^ swz) << 4);
    const uint32_t a_sc = (gid + ((tig & 1u) << 3)) << 2;
    const uint32_t b_r0 = warp * 16u;  // subtiles warp * 16 + {0, 8}
    const uint32_t b_ld = ((b_r0 + (q8 >> 1) * 8u + r8) << 5) + (((q8 & 1u) ^ swz) << 4);
    const float    srow0 = gid < p.rows ? p.ar[gid] : 0.0f;
    const float    srow1 = gid + 8u < p.rows ? p.ar[gid + 8u] : 0.0f;

    float acc[2][4];
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) acc[j][e] = 0.0f;
    }
#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < n_it) issue(s, s);
        dfx_commit();
    }
    uint32_t rd = 0u, wr = kStages - 1u, st_c = 0u, tl_c = 0u;
#pragma unroll 1
    for (uint32_t it = 0u; it < n_it; ++it) {
        dfx_wait<int(kStages) - 2>();
        __syncthreads();  // stage landed for all threads; previous stage consumed; previous tile merge visible
        const uint32_t sb = s_base + rd * S::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;
        if (it + kStages - 1u < n_it) issue(it + kStages - 1u, wr);
        dfx_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;
#pragma unroll
        for (uint32_t kk = 0u; kk < kKS; ++kk) {
            uint32_t r4[4];
            dfx_ldsm4(sb + S::kBQ + kk * (kRowsB * 32u) + b_ld, r4);
            const uint32_t sb0 = dfx_lds32(sb + S::kBS + ((b_r0 + gid) << 4) + (kk << 2));
            const uint32_t sb1 = dfx_lds32(sb + S::kBS + ((b_r0 + 8u + gid) << 4) + (kk << 2));
#pragma unroll
            for (uint32_t tt = 0u; tt < kTerms; ++tt) {
                uint32_t af[4];
                dfx_ldsm4(sb + S::kAQ + (tt * kKS + kk) * 512u + a_ld, af);
                const uint32_t sa = dfx_lds32(sb + S::kAS + (kk * kTerms + tt) * 64u + a_sc);
                dfx_mma(acc[0], af, r4[0], r4[1], sa, sb0);
                dfx_mma(acc[1], af, r4[2], r4[3], sa, sb1);
            }
        }
        if (++st_c == nks) {  // block-uniform: tile finished -> logits into SMEM -> per-row merge
            const uint32_t col0 = (b + tl_c * G) * kHeadBN;
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t r = gid + ((e >> 1) << 3);
                    const float    y = dfx_mul_rn(dfx_mul_rn(acc[j][e], (e >> 1) != 0u ? srow1 : srow0), p.ss);
                    tile[r * kHeadStride + b_r0 + 8u * j + 2u * tig + (e & 1u)] = dfx_sanitize(y);
                    acc[j][e] = 0.0f;
                }
            }
            __syncthreads();
            for (uint32_t r = warp; r < p.rows; r += 4u)
                dfx_merge_row(tile + r * kHeadStride, lv + r * kMgDfTopK, li + r * kMgDfTopK, lane, col0, p.n,
                              p.vocab_offset);
            st_c = 0u;
            ++tl_c;
        }
    }
    dfx_wait<0>();
    __syncthreads();
    const uint64_t lbase = uint64_t(b) * p.rows * kMgDfTopK;
    for (uint32_t i = tid; i < p.rows * kMgDfTopK; i += kThreads) {
        p.lid[lbase + i]  = li[i];
        p.lval[lbase + i] = lv[i];
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// =====================================================================================================================
// (4) BF16 -> NVFP4_G16 weight quantizer (one thread per 16-element block; BITWISE == mg_df_quant_bf16_to_nvfp4_host).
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
    return Status::Err(ErrorCode::CudaError, std::string(fn) + ": " + cudaGetErrorString(e));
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
template <uint32_t kMode>
void launch_gemm(uint32_t cfg, uint32_t terms, uint32_t grid, cudaStream_t s, const DfxGemmParams& p) {
    if constexpr (kMode == kModeSwiglu) {
        if (cfg == 2u) launch_gemm_t<1u, kMode>(terms, grid, s, p);
        else launch_gemm_t<2u, kMode>(terms, grid, s, p);
    } else {
        if (cfg == 0u) launch_gemm_t<4u, kMode>(terms, grid, s, p);
        else if (cfg == 1u) launch_gemm_t<2u, kMode>(terms, grid, s, p);
        else launch_gemm_t<1u, kMode>(terms, grid, s, p);
    }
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

namespace {
// Resident CTAs per SM of every GEMM config ([paired][cfg][T - 1]; BF16-out variants; 0 = not instantiated). Queried
// once (host-only occupancy API, no stream work).
struct OccTable {
    uint32_t occ[2][kMgDfMxf4NumCfgs][2] = {};
};
template <uint32_t kWN, uint32_t kT, uint32_t kMode>
uint32_t occ_of() noexcept {
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mg_df_mxf4_gemm_kernel<kWN, kT, kMode>, int(kThreads), 0) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return 4u;
    }
    return n > 0 ? uint32_t(n) : 1u;
}
const OccTable& occ_table() noexcept {
    static const OccTable t = []() {
        OccTable o{};
        o.occ[0][0][0] = occ_of<4u, 1u, kModeBf16>();
        o.occ[0][1][0] = occ_of<2u, 1u, kModeBf16>();
        o.occ[0][2][0] = occ_of<1u, 1u, kModeBf16>();
        o.occ[0][0][1] = occ_of<4u, 2u, kModeBf16>();
        o.occ[0][1][1] = occ_of<2u, 2u, kModeBf16>();
        o.occ[0][2][1] = occ_of<1u, 2u, kModeBf16>();
        o.occ[1][1][0] = occ_of<2u, 1u, kModeSwiglu>();
        o.occ[1][2][0] = occ_of<1u, 1u, kModeSwiglu>();
        o.occ[1][1][1] = occ_of<2u, 2u, kModeSwiglu>();
        o.occ[1][2][1] = occ_of<1u, 2u, kModeSwiglu>();
        return o;
    }();
    return t;
}
} // namespace

uint32_t mg_df_mxf4_auto_cfg(uint32_t n_cols, uint32_t k, uint32_t terms, bool paired) noexcept {
    const uint32_t T     = terms == 2u ? 2u : 1u;
    const uint64_t a_cta = uint64_t(kMgDfMxf4Rows) * T * (k / 2u) + uint64_t(k / 64u) * T * 64u;  // L2 re-read
    uint32_t       best  = paired ? 1u : 0u;
    double         bestc = 1e300;
    for (uint32_t c = paired ? 1u : 0u; c < kMgDfMxf4NumCfgs; ++c) {
        const uint64_t bn    = bn_of(c);
        const uint64_t tiles = (uint64_t(n_cols) + bn - 1u) / bn;
        const uint64_t slots = std::max<uint64_t>(1u, uint64_t(dev_info().sms) * occ_table().occ[paired ? 1 : 0][c][T - 1u]);
        const uint64_t waves = (tiles + slots - 1u) / slots;
        const uint64_t b_cta = bn * (paired ? 2u : 1u) * (uint64_t(k) / 2u + uint64_t(k) / 16u);
        const double   cost  = double(waves) * (double(b_cta) + 0.25 * double(a_cta));
        if (cost < bestc) {
            bestc = cost;
            best  = c;
        }
    }
    return best;
}

Status mg_df_mxf4_quant(cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k, uint32_t terms,
                        void* scratch, uint64_t scratch_bytes, MgDfMxf4Act* out, uint32_t ldx) {
    constexpr const char* fn = "mg_df_mxf4_quant";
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
    uint8_t* const   base = static_cast<uint8_t*>(scratch);
    DfxQuantParams p{};
    p.x     = x_bf16;
    p.q     = base + l.q_off;
    p.s     = reinterpret_cast<uint32_t*>(base + l.s_off);
    p.rs    = reinterpret_cast<float*>(base + l.r_off);
    p.q_row = l.q_row;
    p.ldx   = lx;
    p.rows  = rows;
    p.k     = k;
    if (terms == 1u) mg_df_mxf4_quant_kernel<1u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
    else mg_df_mxf4_quant_kernel<2u><<<kMgDfMxf4Rows, kQThreads, 0, stream>>>(p);
    if (Status st = launch_status(fn); !st.ok()) return st;
    out->scratch = base;
    out->layout  = l;
    out->rows    = rows;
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
    uint32_t c = cfg < 0 ? mg_df_mxf4_auto_cfg(wg.n, a.layout.k, a.layout.terms, true) : uint32_t(cfg);
    if (c == 0u) c = 1u;  // paired BN 32 would need 64 weight rows per stage (2 CTAs / SM): use BN 16
    DfxGemmParams p{};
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
    const uint32_t tiles = (w.n + kHeadBN - 1u) / kHeadBN;
    const uint32_t G     = std::min(kMgDfMxf4HeadCtas, tiles);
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
    const void* fns[kMgDfMxf4NumKernels] = {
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
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 1u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 1u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<2u, 2u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_gemm_kernel<1u, 2u, kModeSwiglu>),
        reinterpret_cast<const void*>(&mg_df_mxf4_head_kernel<1u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_head_kernel<2u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<1u>),
        reinterpret_cast<const void*>(&mg_df_mxf4_quant_kernel<2u>),
        reinterpret_cast<const void*>(&mg_df_nvfp4_wquant_kernel),
    };
    uint32_t mx_lb = 0u, mx_regs = 0u;
    for (const void* f : fns) {
        cudaFuncAttributes at{};
        const cudaError_t  e = cudaFuncGetAttributes(&at, f);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::CudaError,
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
