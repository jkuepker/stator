// src/models/muse_glimmer/kernels/mg_verify_mxf4.cu — Muse-Glimmer-1.5 native SM121 (`sm_121a`) small-M (R = 1..64)
// W4A4 verify GEMMs: mma.sync mxf4nvf4 block_scale m16n8k64 over the raw MgNvfp4Weight bytes and an MgMxf4Rows
// quantized activation, with store / gate+up SwiGLU / lm_head argmax epilogues. Contract: mg_verify_mxf4.hpp.
//
// Compilation: the file name does not match `(_mma|_prefill|_screen)$`, so CudaBlackwell.cmake builds it IEEE-strict.
// Every value-defining FP operation is explicit non-ftz PTX (mul.rn / div.rn / add.rn .f32) or an integer bit
// operation (BF16 rounding, argmax keys), and the SwiGLU exp is libdevice __nv_expf => results are flag-independent.
// NO tcgen05 / TMEM: warp-level mma.sync + cp.async + ldmatrix only; device code exists for __CUDA_ARCH__ >= 1200
// (sm_120a / sm_121a), other archs trap and the host gate (mg_nvfp4_prefill_mxf4_device_ok: CC >= 12.0) never
// launches them.
//
// Fragment / scale operand map of mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (gid = lane / 4,
// tig = lane % 4) — identical to mg_prefill_mxf4.cu:
//   a[0] = A[gid][k 8 tig .. +7], a[1] = A[gid + 8][same], a[2] = A[gid][32 + 8 tig ..], a[3] = A[gid + 8][32 + ..]
//   b[0] = B[col gid][k 8 tig .. +7], b[1] = B[col gid][32 + 8 tig ..]
//   scale-a = UE4M3 x4 word of row gid + 8 (tig & 1), scale-b = word of column gid.

#include "mg_verify_mxf4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>

// libdevice IEEE expf: the entry point mg_exact.cu's `expf` lowers to (called directly, as mg_prefill_mxf4.cu and
// mg_decode_fused_mma.cu do, so the SwiGLU epilogue never depends on the TU flags).
extern "C" __device__ float __nv_expf(float);

namespace stator::muse_glimmer::kernels {

namespace mgv_impl {

constexpr uint32_t kThreads    = kMgVerifyMxf4Threads;
constexpr uint32_t kFinThreads = kMgVerifyMxf4FinalThreads;
constexpr int      kEpiStore   = 0;
constexpr int      kEpiSwiglu  = 1;
constexpr int      kEpiArgmax  = 2;
constexpr uint32_t kNoneBits   = 0xFF800000u;  // -inf: the "no candidate" value (loses to every real -inf by id)
constexpr int32_t  kNoId       = 0x7FFFFFFF;
constexpr uint32_t kBNStore    = mg_verify_mxf4_bnw(MgVerifyMxf4Op::Store);         // 32
constexpr uint32_t kBNPair     = mg_verify_mxf4_bnw(MgVerifyMxf4Op::GateUpSwiglu);  // 32 (16 gate + 16 up)
constexpr uint32_t kBNLm       = mg_verify_mxf4_bnw(MgVerifyMxf4Op::LmHeadArgmax);  // 64

static_assert(kThreads == 128u && kBNStore == 32u && kBNPair == 32u && kBNLm == 64u, "tile constants");
static_assert(kBNPair == 2u * kMgVerifyMxf4GateUpBN, "gate_up: 16 gate + 16 up weight rows per 16 output columns");
static_assert(kMgMxf4KAlign == 64u && kMgMxf4RowAlign >= 64u, "k-tile 64; rows_padded covers the 64-row slot block");

// Static tile description (plain in-class arithmetic: no host constexpr call in device code). The namespace-scope
// static_asserts below pin it to the header functions the property test re-derives.
#ifndef MGV_SW32
#define MGV_SW32 4
#endif
#ifndef MGV_SW64
#define MGV_SW64 3
#endif
template <uint32_t kBNW>
struct WCfg {
    static_assert(kBNW == 32u || kBNW == 64u, "BNW 32 / 64");
    static constexpr uint32_t kNT      = kBNW / 32u;             // n8 subtiles per warp
    static constexpr uint32_t kRows    = 8u * kNT;               // weight rows streamed by one warp
    static constexpr uint32_t kGroupKt = kMgVerifyMxf4GroupKt;   // k-tiles per group (128 B per row)
    static constexpr uint32_t kQBytes  = kRows * kGroupKt * 32u;  // E2M1 [rows][128 B]
    static constexpr uint32_t kStage   = kQBytes + kRows * kGroupKt * 4u;  // + scale words [rows][4]
    static constexpr uint32_t kStages  = kBNW == 32u ? MGV_SW32 : MGV_SW64;
    static constexpr uint32_t kWarpBytes = kStages * kStage;
    static constexpr uint32_t kBytes   = kMgVerifyMxf4Warps * kWarpBytes;
    static constexpr uint32_t kBySmem  = kMgVerifyMxf4SmemPerSm / (kBytes + kMgVerifyMxf4SmemReservedCta);
    static constexpr uint32_t kMinCtas =
        kBySmem < 1u ? 1u : (kBySmem < kMgVerifyMxf4MaxMinCtas ? kBySmem : kMgVerifyMxf4MaxMinCtas);

    static_assert(kGroupKt == 4u, "one group = 4 k-tiles = 8 x 16 B chunks per row (the XOR-by-(row & 7) swizzle)");
    static_assert(kStage % 128u == 0u && kQBytes % 128u == 0u, "stages / sections stay 128 B aligned");
    static_assert(kStages >= 2u && kBytes <= kMgVerifyMxf4StaticSmemMax, "static SMEM <= 48 KiB (no opt-in)");
    static_assert(kMinCtas * (kBytes + kMgVerifyMxf4SmemReservedCta) <= kMgVerifyMxf4SmemPerSm,
                  "minBlocksPerMultiprocessor CTAs (+ 1 KiB reserved each) fit 100 KiB SMEM / SM (sm_12x)");
    static_assert(kBytes >= 8u * 4u * kMgVerifyMxf4MaxRows, "the argmax epilogue reuses the rings: [4 warps][64]");
    static_assert(kBytes >= kMgVerifyMxf4MaxRows * 32u, "the SwiGLU epilogue reuses the rings: [2][64][4] BF16-pair words");
};
#if MGV_SW32 == 4 && MGV_SW64 == 3
static_assert(WCfg<32u>::kStage == mg_verify_mxf4_warp_stage_bytes(32u) &&
                  WCfg<64u>::kStage == mg_verify_mxf4_warp_stage_bytes(64u) &&
                  WCfg<32u>::kStages == mg_verify_mxf4_stages(32u) && WCfg<64u>::kStages == mg_verify_mxf4_stages(64u) &&
                  WCfg<32u>::kBytes == mg_verify_mxf4_smem_bytes(32u) &&
                  WCfg<64u>::kBytes == mg_verify_mxf4_smem_bytes(64u) &&
                  WCfg<32u>::kMinCtas == mg_verify_mxf4_min_ctas(32u) &&
                  WCfg<64u>::kMinCtas == mg_verify_mxf4_min_ctas(64u),
              "kernel tiles == mg_verify_mxf4.hpp arithmetic");
// Audit: BNW 32: stage 1152 B x 4 x 4 warps = 18432 B, 5 CTAs / SM; BNW 64: 2304 B x 3 x 4 = 27648 B, 3 CTAs / SM.
static_assert(WCfg<32u>::kStage == 1152u && WCfg<32u>::kBytes == 18432u && WCfg<32u>::kMinCtas == 5u &&
                  WCfg<64u>::kStage == 2304u && WCfg<64u>::kBytes == 27648u && WCfg<64u>::kMinCtas == 3u,
              "audit table");
#endif

// BM 32 / 64 CTA ring (A staged once per CTA; see the header). MGV_CGKT / MGV_CS32 / MGV_CS64 are tuning overrides
// (the header arithmetic is pinned to the defaults below; every override is re-checked by the static_asserts).
#ifndef MGV_CGKT
#define MGV_CGKT 4
#endif
#ifndef MGV_CS32
#define MGV_CS32 3
#endif
#ifndef MGV_CS64
#define MGV_CS64 3
#endif
// The overrides are REQUESTS, clamped per (BM, BNW, T) so every tile keeps static SMEM <= 48 KiB and >= 2 CTAs / SM:
// GKt falls back to 2 when the requested GKt does not fit with 2 stages; stages = the deepest <= the request that fits.
__host__ __device__ constexpr bool mgv_ccfg_fits(uint32_t bytes) {
    return bytes <= kMgVerifyMxf4StaticSmemMax &&
           kMgVerifyMxf4SmemPerSm / (bytes + kMgVerifyMxf4SmemReservedCta) >= 2u;
}
__host__ __device__ constexpr uint32_t mgv_ccfg_gkt(uint32_t per_kt, uint32_t want) {
    return mgv_ccfg_fits(2u * want * per_kt) ? want : 2u;
}
__host__ __device__ constexpr uint32_t mgv_ccfg_stages(uint32_t stage_bytes, uint32_t want) {
    uint32_t s = want;
    while (s > 2u && !mgv_ccfg_fits(s * stage_bytes)) --s;
    return s;
}
template <uint32_t kBM, uint32_t kBNW, uint32_t kTerms>
struct CCfg {
    static_assert(kBM == 32u || kBM == 64u, "CTA ring serves BM 32 / 64 (BM 16: warp ring)");
    static_assert(kBNW == 32u || kBNW == 64u, "BNW 32 / 64");
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static constexpr uint32_t kPerKt   = 32u * kBM * kTerms + 256u * kTerms + 36u * kBNW;  // stage bytes per k-tile
    static constexpr uint32_t kGKt     = mgv_ccfg_gkt(kPerKt, MGV_CGKT);  // k-tiles per stage
    static constexpr uint32_t kRows    = kBNW / kMgVerifyMxf4Warps;  // weight rows consumed by one warp (8 kNT)
    static constexpr uint32_t kRBA     = kGKt * kTerms * 32u;     // A E2M1 bytes per row and stage
    static constexpr uint32_t kCA      = kRBA / 16u;              // A 16 B chunks per row
    static constexpr uint32_t kRBW     = kGKt * 32u;              // weight E2M1 bytes per row and stage
    static constexpr uint32_t kCW      = kRBW / 16u;              // weight 16 B chunks per row
    static constexpr uint32_t kASOff   = kBM * kRBA;              // A scale slot blocks [GKt T][256 B]
    static constexpr uint32_t kASc     = kGKt * kTerms * 16u;     // A scale 16 B chunks per stage
    static constexpr uint32_t kWQOff   = kASOff + kASc * 16u;     // weights E2M1 [BNW][kRBW]
    static constexpr uint32_t kWSOff   = kWQOff + kBNW * kRBW;    // weight scale words [BNW][GKt]
    static constexpr uint32_t kWSc     = kBNW * kGKt;             // weight scale words per stage
    static constexpr uint32_t kStage   = kWSOff + kWSc * 4u;
    static constexpr uint32_t kStages  = mgv_ccfg_stages(kStage, kBNW == 32u ? MGV_CS32 : MGV_CS64);
    static constexpr uint32_t kBytes   = kStages * kStage;
    static constexpr uint32_t kAQi     = kBM * kCA / kThreads;    // A chunks per thread
    static constexpr uint32_t kARStep  = kThreads / kCA;          // A rows between a thread's chunks
    static constexpr uint32_t kWQi     = kBNW * kCW / kThreads;   // weight chunks per thread
    static constexpr uint32_t kWSi     = (kWSc + kThreads - 1u) / kThreads;  // weight scale words per thread
    static constexpr uint32_t kBySmem  = kMgVerifyMxf4SmemPerSm / (kBytes + kMgVerifyMxf4SmemReservedCta);
    static constexpr uint32_t kMinCtas =
        kBySmem < 1u ? 1u : (kBySmem < kMgVerifyMxf4MaxMinCtas ? kBySmem : kMgVerifyMxf4MaxMinCtas);

    static_assert(kGKt == 2u || kGKt == 4u, "2 or 4 k-tiles per stage");
    static_assert(kStage == kGKt * kPerKt, "stage == the section sum");
    static_assert(kCA >= 4u && kCA <= 16u && kThreads % kCA == 0u && kARStep % 8u == 0u,
                  "A chunk column / swizzle phase (row & 7) constant across a thread's chunks");
    static_assert(kCW == 4u || kCW == 8u, "weight row = 4 / 8 chunks (swizzle (row >> 1) & 3 / row & 7)");
    static_assert(kAQi * kThreads == kBM * kCA && kWQi * kThreads == kBNW * kCW && kWQi >= 1u, "loader coverage");
    static_assert(kASc <= kThreads && kThreads % kGKt == 0u, "A scale chunks: <= 1 per thread; weight scale j const");
    static_assert(kASOff % 128u == 0u && kWQOff % 128u == 0u && kWSOff % 128u == 0u && kStage % 128u == 0u,
                  "sections / stages stay 128 B aligned");
    static_assert(kStages >= 2u && kBytes <= kMgVerifyMxf4StaticSmemMax, "static SMEM <= 48 KiB (no opt-in)");
    static_assert(kMinCtas >= 2u, ">= 2 CTAs / SM");
    static_assert(kMinCtas * (kBytes + kMgVerifyMxf4SmemReservedCta) <= kMgVerifyMxf4SmemPerSm,
                  "minBlocksPerMultiprocessor CTAs (+ 1 KiB reserved each) fit 100 KiB SMEM / SM (sm_12x)");
    static_assert(kBytes >= 8u * 4u * kMgVerifyMxf4MaxRows, "the argmax epilogue reuses the ring: [4 warps][64] x 2");
    static_assert(kBytes >= kMgVerifyMxf4MaxRows * 32u, "the SwiGLU epilogue reuses the ring: [2][64][4] BF16-pair words");
};
#if MGV_CGKT == 4 && MGV_CS32 == 3 && MGV_CS64 == 3
template <uint32_t kBM, uint32_t kBNW, uint32_t kTerms>
constexpr bool ccfg_matches_header() {
    using C = CCfg<kBM, kBNW, kTerms>;
    return C::kGKt == mg_verify_mxf4_cta_gkt(kBNW, kBM, kTerms) &&
           C::kStage == mg_verify_mxf4_cta_stage_bytes(kBNW, kBM, kTerms) &&
           C::kStages == mg_verify_mxf4_cta_stages(kBNW, kBM, kTerms) &&
           C::kBytes == mg_verify_mxf4_cta_smem_bytes(kBNW, kBM, kTerms) &&
           C::kMinCtas == mg_verify_mxf4_cta_min_ctas(kBNW, kBM, kTerms);
}
static_assert(ccfg_matches_header<32u, 32u, 1u>() && ccfg_matches_header<32u, 32u, 2u>() &&
                  ccfg_matches_header<32u, 64u, 1u>() && ccfg_matches_header<32u, 64u, 2u>() &&
                  ccfg_matches_header<64u, 32u, 1u>() && ccfg_matches_header<64u, 32u, 2u>() &&
                  ccfg_matches_header<64u, 64u, 1u>() && ccfg_matches_header<64u, 64u, 2u>(),
              "CTA-ring tiles == mg_verify_mxf4.hpp arithmetic");
// Audit (Wave G9c: GKt 4, 3 stages requested, clamped per tile): (BM, BNW, T): stage x stages = SMEM, min CTAs / SM.
static_assert(CCfg<32u, 32u, 1u>::kStage == 9728u && CCfg<32u, 32u, 1u>::kBytes == 29184u &&
                  CCfg<32u, 32u, 1u>::kMinCtas == 3u && CCfg<32u, 32u, 2u>::kStage == 14848u &&
                  CCfg<32u, 32u, 2u>::kBytes == 44544u && CCfg<32u, 32u, 2u>::kMinCtas == 2u &&
                  CCfg<32u, 64u, 1u>::kStage == 14336u && CCfg<32u, 64u, 1u>::kBytes == 43008u &&
                  CCfg<32u, 64u, 1u>::kMinCtas == 2u && CCfg<32u, 64u, 2u>::kStage == 19456u &&
                  CCfg<32u, 64u, 2u>::kBytes == 38912u && CCfg<32u, 64u, 2u>::kMinCtas == 2u,
              "CTA-ring audit table (BM 32)");
static_assert(CCfg<64u, 32u, 1u>::kStage == 13824u && CCfg<64u, 32u, 1u>::kBytes == 41472u &&
                  CCfg<64u, 32u, 1u>::kMinCtas == 2u && CCfg<64u, 32u, 2u>::kStage == 23040u &&
                  CCfg<64u, 32u, 2u>::kBytes == 46080u && CCfg<64u, 32u, 2u>::kMinCtas == 2u &&
                  CCfg<64u, 64u, 1u>::kStage == 18432u && CCfg<64u, 64u, 1u>::kBytes == 36864u &&
                  CCfg<64u, 64u, 1u>::kMinCtas == 2u && CCfg<64u, 64u, 2u>::kStage == 13824u &&
                  CCfg<64u, 64u, 2u>::kBytes == 41472u && CCfg<64u, 64u, 2u>::kMinCtas == 2u,
              "CTA-ring audit table (BM 64)");
#endif

// The configuration serving (BM, BNW, T, schedule): kCta => CTA ring (CCfg), else warp ring (WCfg). std::conditional
// only names the unused alternative (never instantiates its body).
template <uint32_t kBM, uint32_t kBNW, uint32_t kTerms, bool kCta>
using KCfg = std::conditional_t<kCta, CCfg<kBM, kBNW, kTerms>, WCfg<kBNW>>;

// BM 32 schedule per (op, T): bit 2 op + T - 1 set => CTA ring (mg_verify_mxf4_cta_ring_mask). MGV_BM32_CTA is a Spark
// A/B override (e.g. -DMGV_BM32_CTA=0x00: every BM 32 op on the warp ring; 0x03: gate_up back on the warp ring ==
// Wave G7 routing; 0xFF: all on the CTA ring); the header arithmetic (tests, occupancy expectations,
// kMgVerifyMxf4NumKernels) is pinned to the default 0x0F (linear + gate_up T 1 / T 2).
#ifndef MGV_BM32_CTA
#define MGV_BM32_CTA 0xFF
#endif
constexpr uint32_t kBm32CtaMask = MGV_BM32_CTA;
#if MGV_BM32_CTA == 0xFF
static_assert(kBm32CtaMask == kMgVerifyMxf4Bm32CtaMask, "default BM 32 routing == mg_verify_mxf4.hpp");
#endif


// One weight segment of a launch (Store: up to 4 back-to-back segments; Swiglu: seg 0 = gate, seg 1 = up; Argmax: 1).
struct MgvSeg {
    const uint8_t* w;         // [n, k / 2] E2M1
    const uint8_t* sb;        // [n, k / 16] E4M3 (read as UE4M3)
    void*          out;       // BF16 / F32 [rows, ldo] (Store / Swiglu: seg 0 only)
    float          ss;        // scalar_scale
    uint32_t       n;
    uint32_t       ldo;
    uint32_t       cta0;      // first CTA of this segment (unused segments: UINT32_MAX)
    uint32_t       out_pair;  // 1 => out + r * ldo + c (c even) is aligned for a 2-element store
};

struct MgvParams {
    const uint8_t* aq;       // scratch E2M1 base
    const uint8_t* as;       // scratch scale words base (bytes)
    const float*   a_row;    // scratch s_row [rows_padded]
    uint64_t       aq_row;   // E2M1 row stride, bytes
    uint64_t       as_term;  // bytes between activation terms of one k-tile (= rows_padded * 4)
    uint64_t       as_kt;    // bytes between k-tiles of the scale words (= T * rows_padded * 4)
    MgvSeg         seg[kMgVerifyMxf4MaxSegs];
    uint32_t*      pv;       // argmax partial value bits [rows][G]
    int32_t*       pi;       // argmax partial local ids [rows][G]
    uint32_t       G;        // argmax CTAs (gridDim.x)
    uint32_t       rows;     // R (1..64)
    uint32_t       k;
    uint32_t       nseg;
};

// =====================================================================================================================
// Device helpers (mgv_ prefix; external linkage inside the named namespace => unused helpers never warn)
// =====================================================================================================================
__device__ __forceinline__ float mgv_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mgv_div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mgv_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mgv_bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }
// FP32 -> BF16 bits, round-to-nearest-even, NaN quietened (== mg_prefill_mxf4.cu mgx_f2bf / mg_exact.cu f2bf).
__device__ __forceinline__ uint32_t mgv_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ((u >> 16) | 0x40u) & 0xFFFFu;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}
// == mg_exact.cu sigmoid_exact + mg_swiglu_kernel (sign flip of -g as a bit XOR: exact, NaN-agnostic):
//   bf16(mul.rn(mul.rn(g, div.rn(1, add.rn(1, expf(-g)))), u)) on the BF16 inputs gb / ub.
__device__ __forceinline__ uint32_t mgv_swiglu_bf16(uint32_t gb, uint32_t ub) {
    const float g   = mgv_bf2f(gb);
    const float u   = mgv_bf2f(ub);
    const float e   = __nv_expf(__uint_as_float(__float_as_uint(g) ^ 0x80000000u));
    const float sig = mgv_div_rn(1.0f, mgv_add_rn(1.0f, e));
    return mgv_f2bf(mgv_mul_rn(mgv_mul_rn(g, sig), u));
}
// Argmax key order (== mg_verify_mxf4_argmax_better in the header).
__device__ __forceinline__ int32_t mgv_key(uint32_t b) {
    return (b & 0x80000000u) != 0u ? -int32_t(b & 0x7FFFFFFFu) : int32_t(b);
}
__device__ __forceinline__ bool mgv_is_nan(uint32_t b) { return (b & 0x7FFFFFFFu) > 0x7F800000u; }
__device__ __forceinline__ void mgv_take(uint32_t vb, int32_t ib, uint32_t* va, int32_t* ia) {
    const int32_t kb = mgv_key(vb), ka = mgv_key(*va);
    if (kb > ka || (kb == ka && ib < *ia)) {
        *va = vb;
        *ia = ib;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// D += A (16 x 64 E2M1, row) * B (64 x 8 E2M1, col) with UE4M3 block-16 scales, FP32 accumulate.
__device__ __forceinline__ void mgv_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa,
                                        uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ void mgv_ldsm4(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}
__device__ __forceinline__ void mgv_ldsm2(uint32_t saddr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(saddr));
}
__device__ __forceinline__ uint32_t mgv_lds32(uint32_t saddr) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(saddr));
    return v;
}
// kN consecutive 32-bit SMEM words (kN = 2 | 4; saddr aligned to 4 kN bytes) into w[0 .. kN).
template <uint32_t kN>
__device__ __forceinline__ void mgv_lds_words(uint32_t saddr, uint32_t* w) {
    if constexpr (kN == 4u) {
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                     : "r"(saddr));
    } else {
        static_assert(kN == 2u, "2 or 4 words");
        asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(w[0]), "=r"(w[1]) : "r"(saddr));
    }
}
// Read-only global loads of the quantized activations (ld.global.nc: L1-allocating, the scratch is produced by an
// earlier kernel on the stream).
__device__ __forceinline__ uint32_t mgv_ldg32(const uint8_t* p) { return __ldg(reinterpret_cast<const uint32_t*>(p)); }
// kN consecutive 32-bit words (kN = 1 | 2 | 4; p aligned to 4 kN bytes) into w[0 .. kN).
template <uint32_t kN>
__device__ __forceinline__ void mgv_ldg_words(const uint8_t* p, uint32_t* w) {
    if constexpr (kN == 4u) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        w[0]          = v.x;
        w[1]          = v.y;
        w[2]          = v.z;
        w[3]          = v.w;
    } else if constexpr (kN == 2u) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
        w[0]          = v.x;
        w[1]          = v.y;
    } else {
        w[0] = mgv_ldg32(p);
    }
}
// 16 B weight cp.async, L2 only (.cg: streamed once, never pollutes L1), zero fill when src_bytes == 0.
__device__ __forceinline__ void mgv_cp16_cg(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}
// 4 B weight block-scale cp.async (4 lanes = the 16 contiguous scale bytes of one row and group), zero fill.
__device__ __forceinline__ void mgv_cp4_ca(uint32_t saddr, const void* gmem, uint32_t src_bytes) {
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(saddr), "l"(g), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void mgv_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int kPending>
__device__ __forceinline__ void mgv_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}
#endif

// =====================================================================================================================
// The verify GEMM. 4 independent warps along N, warp wn: BM x (8 kNT) outputs = kMT x kNT m16n8 accumulator tiles.
// Warp-local weight row lr = nt * 8 + i (subtile nt, i < 8) is weight row
//   Store / Argmax: c0 + wn * 8 kNT + lr                                (c0 = (blockIdx.x - seg.cta0) * BNW)
//   Swiglu (kNT 1): c0 + (wn / 2) * 8 + lr of gate (wn even) / up (wn odd)  (c0 = blockIdx.x * 16)
// so in the Swiglu tile lane (gid, tig) of warp 2 p (gate) and of warp 2 p + 1 (up) hold the SAME output elements;
// the epilogue pairs them through SMEM.
// Per-warp ring (kStages groups; group g = k-tiles 4 g .. 4 g + 3): stage = E2M1 [8 kNT rows][128 B] (16 B chunk c of
// row lr at chunk slot c ^ (lr & 7)) + scale words [8 kNT rows][4]. One commit group per ring slot (empty groups keep
// the count uniform); iteration g waits for group g (wait_group kStages - 2), __syncwarp publishes it to the warp and
// retires the warp's reads of stage (g - 1) % kStages, which is then refilled with group g + kStages - 1.
// A fragments / A scale words come straight from global memory (L1). (!kCta: BM 16 / 32.)
// kCta — CTA ring (CCfg, BM 32 / 64; group g = k-tiles GKt g .. GKt g + GKt - 1): the whole CTA stages A (rows [0, BM)
// + the 64-word scale slot blocks) and the BNW weight rows of group g into ONE shared stage; wait_group + __syncthreads
// publish it and retire stage (g - 1) % kStages. A fragments: ldmatrix .x4 (mg_prefill_mxf4.cu's fragment map).
// Per element the MMA chain is k-tile ascending, term 0 then term 1 — exactly mg_prefill_mxf4.cu.
// =====================================================================================================================
template <uint32_t kBM, uint32_t kBNW, uint32_t kTerms, int kEpi, bool kF32, bool kCta>
__launch_bounds__(kThreads, KCfg<kBM, kBNW, kTerms, kCta>::kMinCtas)
__global__ void mg_verify_mxf4_kernel(MgvParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint32_t kMT     = kBM / 16u;
    constexpr uint32_t kNT     = kBNW / 32u;
    static_assert(kBM == 16u || kBM == 32u || kBM == 64u, "BM 16 / 32 / 64");
    static_assert(kCta ? kBM >= 32u : kBM <= 32u, "warp ring: BM 16 / 32; CTA ring: BM 32 / 64");
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    static_assert(kEpi == kEpiStore || kEpi == kEpiSwiglu || kEpi == kEpiArgmax, "epilogue");
    static_assert(kEpi != kEpiSwiglu || (kBNW == 32u && kNT == 1u), "gate + up pair = 2 warps x 1 subtile (BNW 32)");
    static_assert(kEpi != kEpiArgmax || !kF32, "argmax has no output dtype");
    __shared__ __align__(128) uint8_t smem[KCfg<kBM, kBNW, kTerms, kCta>::kBytes];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = tid >> 5;  // 0..3
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t bid  = blockIdx.x;

    // ---- segment of this CTA (select chain: no dynamic indexing of the parameter array => LOCAL 0)
    MgvSeg sg = p.seg[0];
    if constexpr (kEpi == kEpiStore) {
        if (p.nseg > 1u && bid >= p.seg[1].cta0) sg = p.seg[1];
        if (p.nseg > 2u && bid >= p.seg[2].cta0) sg = p.seg[2];
        if (p.nseg > 3u && bid >= p.seg[3].cta0) sg = p.seg[3];
    }
    const uint32_t n  = sg.n;  // Swiglu: gate.n == up.n (host-checked)
    const uint32_t c0 = (bid - sg.cta0) * (kEpi == kEpiSwiglu ? kBNW / 2u : kBNW);  // output column base
    const uint32_t nk = p.k >> 6;
    const uint64_t kh = p.k >> 1;  // weight E2M1 bytes per row
    const uint64_t kb = p.k >> 4;  // block-scale bytes per weight row (% 4 == 0)

    float acc[kMT][kNT][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t nt = 0u; nt < kNT; ++nt) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) acc[mt][nt][e] = 0.0f;
        }
    }

    if constexpr (!kCta) {
    // =================================================================================================================
    // Warp ring (BM 16 / 32): per-warp weight ring, A from global (L1), no CTA barrier
    // =================================================================================================================
    using W                    = WCfg<kBNW>;
    constexpr uint32_t kRows   = W::kRows;
    constexpr uint32_t kStages = W::kStages;
    constexpr uint32_t kQi     = kRows * 8u / 32u;  // 16 B E2M1 chunks per lane per group (2 kNT)
    constexpr uint32_t kSi     = kRows * 4u / 32u;  // 4 B scale words per lane per group (kNT)
    static_assert(W::kNT == kNT && kQi * 32u == kRows * 8u && kSi * 32u == kRows * 4u, "loader coverage");
    const uint32_t ng = (nk + 3u) >> 2;

    // ---- per-warp weight producers (row lr of this warp -> weight row / matrix)
    const uint8_t* q_src[kQi];
    uint32_t       q_dst[kQi];
    uint32_t       q_kt[kQi];
    bool           q_ok[kQi];
#pragma unroll
    for (uint32_t i = 0u; i < kQi; ++i) {
        const uint32_t idx = lane + 32u * i;
        const uint32_t lr  = idx >> 3;
        const uint32_t ch  = idx & 7u;
        uint32_t       grow;
        const uint8_t* wb;
        if constexpr (kEpi == kEpiSwiglu) {  // kRows == 8 => lr < 8; warp pair wn / 2, up iff wn odd
            grow = c0 + (wn >> 1) * 8u + lr;
            wb   = (wn & 1u) != 0u ? p.seg[1].w : sg.w;
        } else {
            grow = c0 + wn * kRows + lr;
            wb   = sg.w;
        }
        q_ok[i]  = grow < n;
        q_src[i] = wb + (q_ok[i] ? uint64_t(grow) * kh : 0u) + ch * 16u;
        q_dst[i] = lr * 128u + ((ch ^ (lr & 7u)) << 4);
        q_kt[i]  = ch >> 1;
    }
    const uint8_t* s_src[kSi];
    uint32_t       s_dst[kSi];
    uint32_t       s_kt[kSi];
    bool           s_ok[kSi];
#pragma unroll
    for (uint32_t i = 0u; i < kSi; ++i) {
        const uint32_t idx = lane + 32u * i;
        const uint32_t lr  = idx >> 2;
        const uint32_t j   = idx & 3u;
        uint32_t       grow;
        const uint8_t* sbp;
        if constexpr (kEpi == kEpiSwiglu) {  // == the E2M1 map above
            grow = c0 + (wn >> 1) * 8u + lr;
            sbp  = (wn & 1u) != 0u ? p.seg[1].sb : sg.sb;
        } else {
            grow = c0 + wn * kRows + lr;
            sbp  = sg.sb;
        }
        s_ok[i]  = grow < n;
        s_src[i] = sbp + (s_ok[i] ? uint64_t(grow) * kb : 0u) + j * 4u;
        s_dst[i] = W::kQBytes + lr * 16u + j * 4u;
        s_kt[i]  = j;
    }

    const uint32_t s_warp = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + wn * W::kWarpBytes;
    // By-value captures only (no address of the kernel parameter / register arrays escapes => LOCAL 0). Chunks past
    // nk or past n are zero-filled from a valid base address (never read past a row / the matrix).
    auto issue = [=](uint32_t g, uint32_t stage) {
        const uint32_t sb  = s_warp + stage * W::kStage;
        const uint32_t kt0 = g * 4u;
#pragma unroll
        for (uint32_t i = 0u; i < kQi; ++i) {
            const bool live = q_ok[i] && kt0 + q_kt[i] < nk;
            mgv_cp16_cg(sb + q_dst[i], q_src[i] + (live ? uint64_t(g) * 128u : 0u), live ? 16u : 0u);
        }
#pragma unroll
        for (uint32_t i = 0u; i < kSi; ++i) {
            const bool live = s_ok[i] && kt0 + s_kt[i] < nk;
            mgv_cp4_ca(sb + s_dst[i], s_src[i] + (live ? uint64_t(g) * 16u : 0u), live ? 4u : 0u);
        }
    };

    // ---- consumers. ldmatrix: matrix q8 = subtile (kNT == 2 ? q8 >> 1 : 0) at half q8 & 1 (x2: lanes 16..31 unused);
    // k-tile j of the group lives in chunk 2 j + half, stored at chunk slot (2 j + half) ^ (row & 7), row & 7 == r8.
    const uint32_t q8     = lane >> 3;
    const uint32_t r8     = lane & 7u;
    const uint32_t b_base = ((kNT == 2u ? (q8 >> 1) * 8u : 0u) + r8) * 128u;
    const uint32_t b_half = q8 & 1u;
    const uint32_t s_rd   = W::kQBytes + gid * 16u;  // scale word of subtile nt, k-tile j: + nt * 128 + j * 4
    // A: rows gid (+8) of m16 tile mt (+16 mt), bytes 4 tig (+16) of the (k-tile, term) 32 B; scale words of rows
    // gid + 8 (tig & 1) + 16 mt = slot words (2 gid + (tig & 1)) * 4 + mt (consecutive in mt).
    const uint8_t* const a_base  = p.aq + uint64_t(gid) * p.aq_row + 4u * tig;
    const uint64_t       a_r8    = 8u * p.aq_row;
    const uint8_t* const as_base = p.as + uint64_t(((gid << 1) | (tig & 1u)) * 4u) * 4u;
    const uint64_t       as_kt   = p.as_kt;
    const uint64_t       as_term = p.as_term;

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < ng) issue(s, s);
        mgv_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t g = 0u; g < ng; ++g) {
        mgv_wait<int(kStages) - 2>();  // group g landed (this lane's copies)
        __syncwarp();                  // ... and every lane's; stage wr (group g - 1) fully consumed by the warp
        const uint32_t sb = s_warp + rd * W::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;
        if (g + kStages - 1u < ng) issue(g + kStages - 1u, wr);
        mgv_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;

#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t kt = g * 4u + j;
            if (kt < nk) {
                uint32_t       bf[2u * kNT];
                const uint32_t baddr = sb + b_base + (((2u * j + b_half) ^ r8) << 4);
                if constexpr (kNT == 2u) {
                    mgv_ldsm4(baddr, bf);
                } else {
                    mgv_ldsm2(baddr, bf);
                }
                uint32_t sbw[kNT];
#pragma unroll
                for (uint32_t nt = 0u; nt < kNT; ++nt) sbw[nt] = mgv_lds32(sb + s_rd + nt * 128u + j * 4u);
                const uint8_t* const ak  = a_base + uint64_t(kt) * (kTerms * 32u);
                const uint8_t* const ask = as_base + uint64_t(kt) * as_kt;
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    uint32_t saw[kMT];
                    mgv_ldg_words<kMT>(ask + t * as_term, saw);
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const uint8_t* const am = ak + t * 32u + uint64_t(mt) * 2u * a_r8;
                        uint32_t             af[4];
                        af[0] = mgv_ldg32(am);
                        af[1] = mgv_ldg32(am + a_r8);
                        af[2] = mgv_ldg32(am + 16u);
                        af[3] = mgv_ldg32(am + a_r8 + 16u);
#pragma unroll
                        for (uint32_t nt = 0u; nt < kNT; ++nt) {
                            mgv_mma(acc[mt][nt], af, bf[2u * nt], bf[2u * nt + 1u], saw[mt], sbw[nt]);
                        }
                    }
                }
            }
        }
    }
    mgv_wait<0>();  // drain the trailing (empty) groups: nothing may be in flight at exit / before the ring reuse
    } else {
    // =================================================================================================================
    // CTA ring (BM 32 / 64). Stage layout (CCfg): [A E2M1 BM x kRBA][A scales GKt T x 256][W E2M1 BNW x kRBW][W scales
    // BNW x GKt words]. SMEM weight row br (consumed by warp br / kRows, warp-local row lr = br % kRows) is weight row
    //   Store / Argmax: c0 + br;   Swiglu (BNW 32, br = wn * 8 + lr): c0 + (br / 16) * 8 + (br & 7) of gate
    //   ((br & 8) == 0, wn even) / up ((br & 8) != 0, wn odd) — br / 16 == wn / 2, br & 7 == lr
    // (== the warp-ring warp-local map). A row r chunk c of a stage = global bytes [r * aq_row + g * kRBA + 16 c, + 16):
    // k-tile g GKt + c / (2 T), term (c / 2) % T, half c & 1.
    // =================================================================================================================
    using C                     = CCfg<kBM, kBNW, kTerms>;
    constexpr uint32_t kGKt     = C::kGKt;
    constexpr uint32_t kStages  = C::kStages;
    constexpr uint32_t kRBA     = C::kRBA;
    constexpr uint32_t kRBW     = C::kRBW;
    constexpr uint32_t kCRows   = C::kRows;
    static_assert(kCRows == 8u * kNT, "warp rows");
    const uint32_t ng = (nk + kGKt - 1u) / kGKt;

    // ---- A E2M1 producer: thread chunk column ach (constant), rows arow0 + i kARStep (row & 7 constant).
    const uint32_t       ach    = tid % C::kCA;
    const uint32_t       arow0  = tid / C::kCA;
    const uint32_t       akt    = ach / (2u * kTerms);  // k-tile of the chunk within the group
    const uint8_t* const a_src  = p.aq + uint64_t(arow0) * p.aq_row + ach * 16u;
    const uint64_t       a_step = uint64_t(C::kARStep) * p.aq_row;
    const uint32_t       a_swz  = C::kCA >= 8u ? (arow0 & 7u) : ((arow0 >> 1) & 3u);
    const uint32_t       a_dst  = arow0 * kRBA + ((ach ^ a_swz) << 4);
    // ---- A scale producer: thread tid < kASc copies 16 B chunk (tid & 15) of slot block jt = tid / 16 (k-tile
    //      jt / T, term jt % T) — the whole 64-word slot block (rows_padded >= 64 => always inside the s section).
    const bool           as_on  = tid < C::kASc;
    const uint32_t       as_j   = as_on ? (tid >> 4) / kTerms : 0u;
    const uint32_t       as_t   = as_on ? (tid >> 4) % kTerms : 0u;
    const uint8_t* const as_src = p.as + uint64_t(as_j) * p.as_kt + uint64_t(as_t) * p.as_term + (tid & 15u) * 16u;
    const uint64_t       as_g   = uint64_t(kGKt) * p.as_kt;
    // ---- weight producers (the SMEM row -> weight row map above)
    const uint8_t* wq_src[C::kWQi];
    uint32_t       wq_dst[C::kWQi];
    bool           wq_ok[C::kWQi];
    const uint32_t wch = tid % C::kCW;  // chunk column (constant across i)
    const uint32_t wkt = wch >> 1;      // k-tile of the chunk within the group
#pragma unroll
    for (uint32_t i = 0u; i < C::kWQi; ++i) {
        const uint32_t br = (tid + kThreads * i) / C::kCW;
        uint32_t       grow;
        const uint8_t* wb;
        if constexpr (kEpi == kEpiSwiglu) {
            grow = c0 + (br >> 4) * 8u + (br & 7u);
            wb   = (br & 8u) != 0u ? p.seg[1].w : sg.w;
        } else {
            grow = c0 + br;
            wb   = sg.w;
        }
        const uint32_t swz = C::kCW == 8u ? (br & 7u) : ((br >> 1) & 3u);
        wq_ok[i]           = grow < n;
        wq_src[i]          = wb + (wq_ok[i] ? uint64_t(grow) * kh : 0u) + wch * 16u;
        wq_dst[i]          = C::kWQOff + br * kRBW + ((wch ^ swz) << 4);
    }
    const uint8_t* ws_src[C::kWSi];
    bool           ws_ok[C::kWSi];
    const uint32_t wsj = tid % kGKt;  // scale word (k-tile) within the group (constant across i)
#pragma unroll
    for (uint32_t i = 0u; i < C::kWSi; ++i) {
        const uint32_t idx = tid + kThreads * i;
        const uint32_t br  = (idx < C::kWSc ? idx : 0u) / kGKt;
        uint32_t       grow;
        const uint8_t* sbp;
        if constexpr (kEpi == kEpiSwiglu) {
            grow = c0 + (br >> 4) * 8u + (br & 7u);
            sbp  = (br & 8u) != 0u ? p.seg[1].sb : sg.sb;
        } else {
            grow = c0 + br;
            sbp  = sg.sb;
        }
        ws_ok[i]  = idx < C::kWSc && grow < n;
        ws_src[i] = sbp + (grow < n ? uint64_t(grow) * kb : 0u) + wsj * 4u;
    }

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    // By-value captures only (LOCAL 0). Chunks past nk / past n are zero-filled from a valid base address.
    auto issue = [=](uint32_t g, uint32_t stage) {
        const uint32_t sb  = s_base + stage * C::kStage;
        const uint32_t kt0 = g * kGKt;
        {
            const bool     live = kt0 + akt < nk;
            const uint64_t go   = live ? uint64_t(g) * kRBA : 0u;
#pragma unroll
            for (uint32_t i = 0u; i < C::kAQi; ++i) {
                mgv_cp16_cg(sb + a_dst + i * (C::kARStep * kRBA), a_src + uint64_t(i) * a_step + go, live ? 16u : 0u);
            }
        }
        if (as_on) {
            const bool live = kt0 + as_j < nk;
            mgv_cp16_cg(sb + C::kASOff + tid * 16u, as_src + (live ? uint64_t(g) * as_g : 0u), live ? 16u : 0u);
        }
        {
            const bool kt_live = kt0 + wkt < nk;
#pragma unroll
            for (uint32_t i = 0u; i < C::kWQi; ++i) {
                const bool live = wq_ok[i] && kt_live;
                mgv_cp16_cg(sb + wq_dst[i], wq_src[i] + (live ? uint64_t(g) * kRBW : 0u), live ? 16u : 0u);
            }
        }
        {
            const bool kt_live = kt0 + wsj < nk;
#pragma unroll
            for (uint32_t i = 0u; i < C::kWSi; ++i) {
                const uint32_t idx = tid + kThreads * i;
                if (idx < C::kWSc) {
                    const bool live = ws_ok[i] && kt_live;
                    mgv_cp4_ca(sb + C::kWSOff + idx * 4u, ws_src[i] + (live ? uint64_t(g) * (kGKt * 4u) : 0u),
                               live ? 4u : 0u);
                }
            }
        }
    };

    // ---- consumers (every 8-row group starts at a multiple of 8 => the swizzle of row base + r8 depends on r8 only).
    const uint32_t q8  = lane >> 3;
    const uint32_t r8  = lane & 7u;
    // B: ldmatrix matrix q8 = subtile (kNT == 2 ? q8 >> 1 : 0) at half q8 & 1 (x2: lanes 16..31 unused); k-tile j of
    // the stage = chunk 2 j + half at slot (2 j + half) ^ swz(r8) = (2 j) ^ (half ^ swz(r8)).
    const uint32_t b_ld = C::kWQOff + (wn * kCRows + (kNT == 2u ? (q8 >> 1) * 8u : 0u) + r8) * kRBW;
    const uint32_t b_x  = (q8 & 1u) ^ (C::kCW == 8u ? r8 : ((r8 >> 1) & 3u));
    // B scales: word j of SMEM row wn kRows + nt * 8 + gid.
    const uint32_t b_sc = C::kWSOff + (wn * kCRows + gid) * (kGKt * 4u);
    // A (mg_prefill_mxf4.cu map): matrices 0 / 1 = rows +0..7 / +8..15 at half 0, 2 / 3 = same rows at half 1; the
    // (k-tile j, term t) 32 B = chunks 2 (j T + t) + half at slot (2 (j T + t)) ^ (half ^ swz(r8)).
    const uint32_t a_ld = (((q8 & 1u) << 3) + r8) * kRBA;
    const uint32_t a_x  = (q8 >> 1) ^ (C::kCA >= 8u ? r8 : ((r8 >> 1) & 3u));
    // A scales: rows gid + 8 (tig & 1) + 16 mt = slot words (2 gid + (tig & 1)) * 4 + mt of block (j T + t).
    const uint32_t a_sc = C::kASOff + (((gid << 1) | (tig & 1u)) * 4u) * 4u;

#pragma unroll
    for (uint32_t s = 0u; s + 1u < kStages; ++s) {
        if (s < ng) issue(s, s);
        mgv_commit();
    }
    uint32_t rd = 0u;
    uint32_t wr = kStages - 1u;
#pragma unroll 1
    for (uint32_t g = 0u; g < ng; ++g) {
        mgv_wait<int(kStages) - 2>();  // group g landed (this thread's copies)
        __syncthreads();               // ... and every thread's; slot wr (group g - 1) fully consumed by every warp
        const uint32_t sb = s_base + rd * C::kStage;
        rd                = (rd + 1u == kStages) ? 0u : rd + 1u;
        if (g + kStages - 1u < ng) issue(g + kStages - 1u, wr);
        mgv_commit();
        wr = (wr + 1u == kStages) ? 0u : wr + 1u;

#pragma unroll
        for (uint32_t j = 0u; j < kGKt; ++j) {
            const uint32_t kt = g * kGKt + j;
            if (kt < nk) {
                uint32_t       bf[2u * kNT];
                const uint32_t baddr = sb + b_ld + (((2u * j) ^ b_x) << 4);
                if constexpr (kNT == 2u) {
                    mgv_ldsm4(baddr, bf);
                } else {
                    mgv_ldsm2(baddr, bf);
                }
                uint32_t sbw[kNT];
#pragma unroll
                for (uint32_t nt = 0u; nt < kNT; ++nt) sbw[nt] = mgv_lds32(sb + b_sc + nt * (8u * kGKt * 4u) + j * 4u);
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    const uint32_t jt = j * kTerms + t;
                    uint32_t       saw[kMT];
                    mgv_lds_words<kMT>(sb + a_sc + jt * 256u, saw);
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        uint32_t af[4];
                        mgv_ldsm4(sb + a_ld + mt * (16u * kRBA) + (((2u * jt) ^ a_x) << 4), af);
#pragma unroll
                        for (uint32_t nt = 0u; nt < kNT; ++nt) {
                            mgv_mma(acc[mt][nt], af, bf[2u * nt], bf[2u * nt + 1u], saw[mt], sbw[nt]);
                        }
                    }
                }
            }
        }
    }
    mgv_wait<0>();  // drain the trailing (empty) groups: nothing may be in flight at exit / before the ring reuse
    }


    // ---- Epilogues: acc[mt][nt][2 h + e] = D[row mt * 16 + 8 h + gid][subtile wn * kNT + nt, col 2 tig + e]
    //      (Swiglu: subtile wn / 2 of gate (wn even) / up (wn odd)).
    //      y = mul.rn(mul.rn(acc, s_row), scalar_scale): acc * s_row is exact (power of 2) => ONE rounding.
    if constexpr (kEpi == kEpiStore) {
        const float ss = sg.ss;
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t r = mt * 16u + h * 8u + gid;
                if (r >= p.rows) continue;
                const float srow = __ldg(&p.a_row[r]);
#pragma unroll
                for (uint32_t nt = 0u; nt < kNT; ++nt) {
                    const uint32_t c = c0 + (wn * kNT + nt) * 8u + 2u * tig;  // even
                    if (c >= n) continue;
                    const bool     two  = c + 1u < n;
                    const float    y0   = mgv_mul_rn(mgv_mul_rn(acc[mt][nt][2u * h], srow), ss);
                    const float    y1   = mgv_mul_rn(mgv_mul_rn(acc[mt][nt][2u * h + 1u], srow), ss);
                    const uint64_t base = uint64_t(r) * sg.ldo + c;
                    if constexpr (kF32) {
                        float* o = static_cast<float*>(sg.out) + base;
                        if (two && sg.out_pair != 0u) {
                            *reinterpret_cast<float2*>(o) = make_float2(y0, y1);
                        } else {
                            o[0] = y0;
                            if (two) o[1] = y1;
                        }
                    } else {
                        uint16_t*      o  = static_cast<uint16_t*>(sg.out) + base;
                        const uint32_t b0 = mgv_f2bf(y0);
                        const uint32_t b1 = mgv_f2bf(y1);
                        if (two && sg.out_pair != 0u) {
                            *reinterpret_cast<uint32_t*>(o) = b0 | (b1 << 16);
                        } else {
                            o[0] = static_cast<uint16_t>(b0);
                            if (two) o[1] = static_cast<uint16_t>(b1);
                        }
                    }
                }
            }
        }
    } else if constexpr (kEpi == kEpiSwiglu) {
        // Gate warp 2 p and up warp 2 p + 1 (p = wn / 2) hold the SAME output elements: lane (gid, tig), acc[mt][0][2 h
        // + e] = row mt * 16 + 8 h + gid, column c0 + 8 p + 2 tig + e. The up warps publish their bf16(y_up) pairs
        // through the drained ring — words [pair][BM][4 tig] (2 x BM x 16 B <= 2 KiB): for a fixed (mt, h) a warp's 32
        // lanes touch 32 consecutive words => bank-conflict free — and the gate warps apply SwiGLU and store. Both
        // barriers are unconditional (warp-uniform branches only between them).
        __syncthreads();  // every warp finished reading the ring (+ drained its cp.async groups) before it is reused
        uint32_t* const up_bf16_pair = reinterpret_cast<uint32_t*>(smem);
        const uint32_t  pair         = wn >> 1;
        const bool      is_up        = (wn & 1u) != 0u;
        const uint32_t  slot0        = pair * (kBM * 4u) + tig;  // word of row r: slot0 + 4 r
        if (is_up) {
            const float ss_u = p.seg[1].ss;
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t r = mt * 16u + h * 8u + gid;
                    if (r >= p.rows) continue;
                    const float    srow = __ldg(&p.a_row[r]);
                    const uint32_t ub0  = mgv_f2bf(mgv_mul_rn(mgv_mul_rn(acc[mt][0][2u * h], srow), ss_u));
                    const uint32_t ub1  = mgv_f2bf(mgv_mul_rn(mgv_mul_rn(acc[mt][0][2u * h + 1u], srow), ss_u));
                    up_bf16_pair[slot0 + 4u * r] = ub0 | (ub1 << 16);
                }
            }
        }
        __syncthreads();  // up pairs published
        if (!is_up) {
            const float ss_g = sg.ss;
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t r = mt * 16u + h * 8u + gid;
                    if (r >= p.rows) continue;
                    const uint32_t c = c0 + pair * 8u + 2u * tig;  // even
                    if (c >= n) continue;
                    const bool     two  = c + 1u < n;
                    const float    srow = __ldg(&p.a_row[r]);
                    const uint32_t up2  = up_bf16_pair[slot0 + 4u * r];
                    const uint32_t gb0  = mgv_f2bf(mgv_mul_rn(mgv_mul_rn(acc[mt][0][2u * h], srow), ss_g));
                    const uint32_t gb1  = mgv_f2bf(mgv_mul_rn(mgv_mul_rn(acc[mt][0][2u * h + 1u], srow), ss_g));
                    const uint32_t v0   = mgv_swiglu_bf16(gb0, up2 & 0xFFFFu);
                    const uint32_t v1   = mgv_swiglu_bf16(gb1, up2 >> 16);
                    uint16_t*      o    = static_cast<uint16_t*>(sg.out) + uint64_t(r) * sg.ldo + c;
                    if (two && sg.out_pair != 0u) {
                        *reinterpret_cast<uint32_t*>(o) = v0 | (v1 << 16);
                    } else {
                        o[0] = static_cast<uint16_t>(v0);
                        if (two) o[1] = static_cast<uint16_t>(v1);
                    }
                }
            }
        }
    } else {
        // Argmax: per (row, thread) over its 2 kNT columns, quad xor-shuffle over tig, then [4 warps][BM] partials
        // in the (drained) ring, reduced warp-ascending by thread `row`. Total order => any tree gives the same answer.
        __syncthreads();  // every warp finished reading the ring before it is reused
        uint32_t* const am_v = reinterpret_cast<uint32_t*>(smem);
        int32_t* const  am_i = reinterpret_cast<int32_t*>(smem + 4u * 4u * kBM);
        const float     ss   = sg.ss;
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t r    = mt * 16u + h * 8u + gid;
                const bool     live = r < p.rows;
                const float    srow = live ? __ldg(&p.a_row[r]) : 0.0f;
                uint32_t       bv   = kNoneBits;
                int32_t        bi   = kNoId;
#pragma unroll
                for (uint32_t nt = 0u; nt < kNT; ++nt) {
#pragma unroll
                    for (uint32_t e = 0u; e < 2u; ++e) {
                        const uint32_t c = c0 + (wn * kNT + nt) * 8u + 2u * tig + e;
                        if (live && c < n) {
                            const uint32_t yb =
                                __float_as_uint(mgv_mul_rn(mgv_mul_rn(acc[mt][nt][2u * h + e], srow), ss));
                            if (!mgv_is_nan(yb)) mgv_take(yb, int32_t(c), &bv, &bi);
                        }
                    }
                }
#pragma unroll
                for (uint32_t off = 1u; off <= 2u; off <<= 1) {
                    const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv, int(off));
                    const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, int(off));
                    mgv_take(ov, oi, &bv, &bi);
                }
                if (tig == 0u) {
                    am_v[wn * kBM + r] = bv;
                    am_i[wn * kBM + r] = bi;
                }
            }
        }
        __syncthreads();
        if (tid < kBM && tid < p.rows) {
            uint32_t bv = am_v[tid];
            int32_t  bi = am_i[tid];
#pragma unroll
            for (uint32_t w = 1u; w < 4u; ++w) mgv_take(am_v[w * kBM + tid], am_i[w * kBM + tid], &bv, &bi);
            p.pv[uint64_t(tid) * p.G + bid] = bv;
            p.pi[uint64_t(tid) * p.G + bid] = bi;
        }
    }
#else
    (void)p;
#if defined(__CUDA_ARCH__)
    __trap();  // unreachable: the host dispatch is gated on mg_nvfp4_prefill_mxf4_device_ok() (sm_120+)
#endif
#endif
}

// Per-row reduction of the lm_head CTA partials: grid rows, 256 threads. Same "none" semantics as mg_argmax_exact.
__global__ void mg_verify_mxf4_argmax_final_kernel(const uint32_t* __restrict__ pv, const int32_t* __restrict__ pi,
                                                   uint32_t G, int32_t vocab_offset, int32_t* __restrict__ out_ids,
                                                   float* __restrict__ out_vals) {
    __shared__ uint32_t sv[kFinThreads / 32u];
    __shared__ int32_t  si[kFinThreads / 32u];
    const uint32_t      r  = blockIdx.x;
    uint32_t            bv = kNoneBits;
    int32_t             bi = kNoId;
    for (uint32_t j = threadIdx.x; j < G; j += kFinThreads) mgv_take(pv[uint64_t(r) * G + j], pi[uint64_t(r) * G + j], &bv, &bi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        mgv_take(ov, oi, &bv, &bi);
    }
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x != 0u) return;
    for (uint32_t w = 1u; w < kFinThreads / 32u; ++w) mgv_take(sv[w], si[w], &bv, &bi);
    if (bi == kNoId) {
        out_ids[r] = vocab_offset;
        if (out_vals != nullptr) out_vals[r] = __uint_as_float(0x7FC00000u);
    } else {
        out_ids[r] = vocab_offset + bi;
        if (out_vals != nullptr) out_vals[r] = __uint_as_float(bv);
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
bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
// True iff [a, a + a_bytes) and [b, b + b_bytes) intersect (empty ranges never overlap).
bool overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    if (pa == 0u || pb == 0u || a_bytes == 0u || b_bytes == 0u) return false;
    return pa < pb + b_bytes && pb < pa + a_bytes;
}
uint64_t span_bytes(uint32_t rows, uint32_t ld, uint32_t width, uint32_t es) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * ld + width) * es;
}
uint64_t w_bytes(const MgNvfp4Weight& w) noexcept { return uint64_t(w.n) * (w.k / 2u); }
uint64_t sb_bytes(const MgNvfp4Weight& w) noexcept { return uint64_t(w.n) * (w.k / 16u); }

// Activation view checks shared by every launcher (call only when a.layout.rows != 0).
Status check_rows(const char* fn, const MgMxf4Rows& a) {
    const MgMxf4Layout& l = a.layout;
    if (l.rows > kMgVerifyMxf4MaxRows) return bad(fn, "a.layout.rows > kMgVerifyMxf4MaxRows (64)");
    if (a.scratch == nullptr) return bad(fn, "null activation scratch");
    const MgMxf4Layout r = mg_nvfp4_prefill_mxf4_layout(l.rows, l.k, l.terms);
    if ((l.terms != 1u && l.terms != 2u) || r.rows_padded != l.rows_padded || r.q_row_bytes != l.q_row_bytes ||
        r.s_off != l.s_off || r.r_off != l.r_off || r.total != l.total || r.nkt != l.nkt ||
        r.s_kt_bytes != l.s_kt_bytes || r.s_term_bytes != l.s_term_bytes || r.q_off != l.q_off)
        return bad(fn, "MgMxf4Rows layout is inconsistent (not produced by the mg_prefill_mxf4 quantizers?)");
    if (l.rows_padded < kMgVerifyMxf4MaxRows) return bad(fn, "rows_padded < 64");
    if (!aligned(a.scratch, 16u)) return bad(fn, "scratch must be 16-byte aligned");
    if (!mg_nvfp4_prefill_mxf4_device_ok()) return unsupported(fn, "device lacks mxf4nvf4 mma.sync (needs sm_120+)");
    return Status::Ok();
}
Status check_weight(const char* fn, const MgMxf4Rows& a, const MgNvfp4Weight& w) {
    if (w.w == nullptr || w.s_block == nullptr) return bad(fn, "null weight pointer");
    if (w.k != a.layout.k) return bad(fn, "w.k != quantized activation k");
    if (!mg_nvfp4_prefill_mxf4_eligible(w))
        return unsupported(fn, "needs 64 <= w.k <= kMgMxf4MaxK, w.k % 64 == 0, 16-byte aligned w.w, 4-byte aligned s_block");
    return Status::Ok();
}
// out [rows, ldo] (es-byte elements) must not overlap the scratch or the weight.
bool out_clashes(const void* out, uint64_t ob, const MgMxf4Rows& a, const MgNvfp4Weight& w) noexcept {
    return overlap(out, ob, a.scratch, a.layout.total) || overlap(out, ob, w.w, w_bytes(w)) ||
           overlap(out, ob, w.s_block, sb_bytes(w));
}

MgvParams base_params(const MgMxf4Rows& a) {
    const MgMxf4Layout& l = a.layout;
    MgvParams           p{};
    p.aq      = a.scratch + l.q_off;
    p.as      = a.scratch + l.s_off;
    p.a_row   = reinterpret_cast<const float*>(a.scratch + l.r_off);
    p.aq_row  = l.q_row_bytes;
    p.as_term = l.s_term_bytes;
    p.as_kt   = l.s_kt_bytes;
    p.rows    = l.rows;
    p.k       = l.k;
    p.nseg    = 1u;
    for (uint32_t s = 0u; s < kMgVerifyMxf4MaxSegs; ++s) p.seg[s].cta0 = UINT32_MAX;
    p.seg[0].cta0 = 0u;
    return p;
}
MgvSeg make_seg(const MgNvfp4Weight& w, void* out, uint32_t ldo, uint32_t es, uint32_t cta0) {
    MgvSeg s{};
    s.w        = w.w;
    s.sb       = w.s_block;
    s.out      = out;
    s.ss       = w.scalar_scale;
    s.n        = w.n;
    s.ldo      = ldo;
    s.cta0     = cta0;
    s.out_pair = (out != nullptr && aligned(out, 2u * es) && (ldo % 2u) == 0u) ? 1u : 0u;
    return s;
}

// The kernel serving (op, BM, T, F32 out): tiles / epilogue of the op, schedule per mg_verify_mxf4_cta_ring_mask
// (qkvg == linear's BF16 kernel except at BM 32, where it keeps its own warp-ring schedule).
constexpr int op_epi(MgVerifyMxf4Op op) {
    return op == MgVerifyMxf4Op::GateUpSwiglu   ? kEpiSwiglu
           : op == MgVerifyMxf4Op::LmHeadArgmax ? kEpiArgmax
                                                : kEpiStore;
}
template <MgVerifyMxf4Op kOp, uint32_t kBM, uint32_t kT, bool kF32>
struct OpKernel {
    static constexpr uint32_t kBNW = mg_verify_mxf4_bnw(kOp);
    static constexpr int      kEpi = op_epi(kOp);
    static constexpr bool     kCta = mg_verify_mxf4_cta_ring_mask(kBm32CtaMask, kOp, kBM, kT);
    static_assert(!kF32 || kOp == MgVerifyMxf4Op::Store, "F32 out: linear only");
    static void launch(cudaStream_t st, const MgvParams& p, uint32_t grid) {
        mg_verify_mxf4_kernel<kBM, kBNW, kT, kEpi, kF32, kCta><<<dim3(grid), dim3(kThreads), 0, st>>>(p);
    }
    static const void* ptr() {
        return reinterpret_cast<const void*>(&mg_verify_mxf4_kernel<kBM, kBNW, kT, kEpi, kF32, kCta>);
    }
};
static_assert(!OpKernel<MgVerifyMxf4Op::Store, 16u, 1u, false>::kCta &&
                  OpKernel<MgVerifyMxf4Op::Store, 64u, 2u, false>::kCta &&
                  OpKernel<MgVerifyMxf4Op::GateUpSwiglu, 64u, 1u, false>::kCta,
              "BM 16 => warp ring, BM 64 => CTA ring for every override");

template <MgVerifyMxf4Op kOp, bool kF32>
void enqueue(cudaStream_t st, const MgvParams& p, uint32_t grid, uint32_t bm, uint32_t terms) {
    if (terms == 1u) {
        if (bm == 16u) OpKernel<kOp, 16u, 1u, kF32>::launch(st, p, grid);
        else if (bm == 32u) OpKernel<kOp, 32u, 1u, kF32>::launch(st, p, grid);
        else OpKernel<kOp, 64u, 1u, kF32>::launch(st, p, grid);
    } else {
        if (bm == 16u) OpKernel<kOp, 16u, 2u, kF32>::launch(st, p, grid);
        else if (bm == 32u) OpKernel<kOp, 32u, 2u, kF32>::launch(st, p, grid);
        else OpKernel<kOp, 64u, 2u, kF32>::launch(st, p, grid);
    }
}

// Kernel function pointer of (op, bm, terms, f32) — attrs / occupancy hooks.
template <MgVerifyMxf4Op kOp, bool kF32>
const void* kernel_ptr(uint32_t bm, uint32_t terms) {
    if (terms == 1u) {
        if (bm == 16u) return OpKernel<kOp, 16u, 1u, kF32>::ptr();
        if (bm == 32u) return OpKernel<kOp, 32u, 1u, kF32>::ptr();
        return OpKernel<kOp, 64u, 1u, kF32>::ptr();
    }
    if (bm == 16u) return OpKernel<kOp, 16u, 2u, kF32>::ptr();
    if (bm == 32u) return OpKernel<kOp, 32u, 2u, kF32>::ptr();
    return OpKernel<kOp, 64u, 2u, kF32>::ptr();
}
const void* op_kernel_ptr(MgVerifyMxf4Op op, uint32_t bm, uint32_t terms, bool f32) {
    switch (op) {
        case MgVerifyMxf4Op::Store:
            return f32 ? kernel_ptr<MgVerifyMxf4Op::Store, true>(bm, terms)
                       : kernel_ptr<MgVerifyMxf4Op::Store, false>(bm, terms);
        case MgVerifyMxf4Op::GateUpSwiglu: return kernel_ptr<MgVerifyMxf4Op::GateUpSwiglu, false>(bm, terms);
        case MgVerifyMxf4Op::LmHeadArgmax: return kernel_ptr<MgVerifyMxf4Op::LmHeadArgmax, false>(bm, terms);
        case MgVerifyMxf4Op::Qkvg: return kernel_ptr<MgVerifyMxf4Op::Qkvg, false>(bm, terms);
    }
    return nullptr;
}

}  // namespace mgv_impl

// =====================================================================================================================
// Public entry points
// =====================================================================================================================
Status mg_verify_mxf4_linear(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w, void* out,
                             DType out_dtype, uint32_t ldo) {
    using namespace mgv_impl;
    constexpr const char* fn = "mg_verify_mxf4_linear";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (out_dtype != DType::BF16 && out_dtype != DType::F32) return unsupported(fn, "out_dtype must be BF16 or F32");
    if (out == nullptr) return bad(fn, "null out");
    if (Status st = check_rows(fn, a); !st.ok()) return st;
    if (Status st = check_weight(fn, a, w); !st.ok()) return st;
    if (ldo == 0u) ldo = w.n;
    if (ldo < w.n) return bad(fn, "ldo < w.n");
    const bool     f32 = out_dtype == DType::F32;
    const uint32_t es  = f32 ? 4u : 2u;
    if (!aligned(out, es)) return bad(fn, "out must be aligned to its element size");
    if (out_clashes(out, span_bytes(l.rows, ldo, w.n, es), a, w)) return bad(fn, "out overlaps the scratch or the weights");

    MgvParams p    = base_params(a);
    p.seg[0]       = make_seg(w, out, ldo, es, 0u);
    const uint32_t grid = mg_verify_mxf4_ctas(w.n, MgVerifyMxf4Op::Store);
    const uint32_t bm   = mg_verify_mxf4_bm(l.rows);
    if (f32) enqueue<MgVerifyMxf4Op::Store, true>(stream, p, grid, bm, l.terms);
    else enqueue<MgVerifyMxf4Op::Store, false>(stream, p, grid, bm, l.terms);
    return launch_status(fn);
}

Status mg_verify_mxf4_qkvg(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& wq, const MgNvfp4Weight& wk,
                           const MgNvfp4Weight& wv, const MgNvfp4Weight& wg, uint16_t* q_out_bf16,
                           uint16_t* k_out_bf16, uint16_t* v_out_bf16, uint16_t* g_out_bf16) {
    using namespace mgv_impl;
    constexpr const char* fn = "mg_verify_mxf4_qkvg";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (q_out_bf16 == nullptr || k_out_bf16 == nullptr || v_out_bf16 == nullptr || g_out_bf16 == nullptr)
        return bad(fn, "null output");
    if (Status st = check_rows(fn, a); !st.ok()) return st;
    const MgNvfp4Weight* ws[4]   = {&wq, &wk, &wv, &wg};
    uint16_t*            outs[4] = {q_out_bf16, k_out_bf16, v_out_bf16, g_out_bf16};
    uint64_t             obs[4]  = {};
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (Status st = check_weight(fn, a, *ws[s]); !st.ok()) return st;
        if (!aligned(outs[s], 2u)) return bad(fn, "outputs must be 2-byte aligned");
        obs[s] = span_bytes(l.rows, ws[s]->n, ws[s]->n, 2u);
    }
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (out_clashes(outs[s], obs[s], a, *ws[w])) return bad(fn, "an output overlaps the scratch or a weight");
            if (w != s && overlap(outs[s], obs[s], outs[w], obs[w])) return bad(fn, "outputs overlap each other");
        }
    }
    MgvParams p = base_params(a);
    p.nseg      = 4u;
    uint32_t c  = 0u;
    for (uint32_t s = 0u; s < 4u; ++s) {
        p.seg[s] = make_seg(*ws[s], outs[s], ws[s]->n, 2u, c);
        c += mg_verify_mxf4_ctas(ws[s]->n, MgVerifyMxf4Op::Qkvg);
    }
    enqueue<MgVerifyMxf4Op::Qkvg, false>(stream, p, c, mg_verify_mxf4_bm(l.rows), l.terms);
    return launch_status(fn);
}

Status mg_verify_mxf4_gate_up_swiglu(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w_gate,
                                     const MgNvfp4Weight& w_up, uint16_t* out_bf16, uint32_t ldo) {
    using namespace mgv_impl;
    constexpr const char* fn = "mg_verify_mxf4_gate_up_swiglu";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (out_bf16 == nullptr) return bad(fn, "null out");
    if (Status st = check_rows(fn, a); !st.ok()) return st;
    if (Status st = check_weight(fn, a, w_gate); !st.ok()) return st;
    if (Status st = check_weight(fn, a, w_up); !st.ok()) return st;
    if (w_gate.n != w_up.n) return bad(fn, "w_gate.n != w_up.n");
    if (ldo == 0u) ldo = w_gate.n;
    if (ldo < w_gate.n) return bad(fn, "ldo < w_gate.n");
    if (!aligned(out_bf16, 2u)) return bad(fn, "out must be 2-byte aligned");
    const uint64_t ob = span_bytes(l.rows, ldo, w_gate.n, 2u);
    if (out_clashes(out_bf16, ob, a, w_gate) || out_clashes(out_bf16, ob, a, w_up))
        return bad(fn, "out overlaps the scratch or the weights");

    MgvParams p = base_params(a);
    p.nseg      = 2u;
    p.seg[0]    = make_seg(w_gate, out_bf16, ldo, 2u, 0u);
    p.seg[1]    = make_seg(w_up, nullptr, ldo, 2u, UINT32_MAX);
    enqueue<MgVerifyMxf4Op::GateUpSwiglu, false>(stream, p, mg_verify_mxf4_ctas(w_gate.n, MgVerifyMxf4Op::GateUpSwiglu),
                                                  mg_verify_mxf4_bm(l.rows), l.terms);
    return launch_status(fn);
}

Status mg_verify_mxf4_lm_head_argmax(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w,
                                     int32_t* out_ids_i32, float* out_vals_f32, int32_t vocab_offset, void* workspace,
                                     uint64_t workspace_bytes) {
    using namespace mgv_impl;
    constexpr const char* fn = "mg_verify_mxf4_lm_head_argmax";
    const MgMxf4Layout&   l  = a.layout;
    if (l.rows == 0u) return Status::Ok();
    if (out_ids_i32 == nullptr || workspace == nullptr) return bad(fn, "null out_ids / workspace");
    if (Status st = check_rows(fn, a); !st.ok()) return st;
    if (Status st = check_weight(fn, a, w); !st.ok()) return st;
    if (w.n > uint32_t(INT32_MAX) - 1u) return bad(fn, "w.n too large for int32 ids");
    if (vocab_offset < 0) return bad(fn, "vocab_offset < 0");
    if (int64_t(vocab_offset) + int64_t(w.n) > int64_t(INT32_MAX)) return bad(fn, "vocab_offset + w.n overflows int32");
    if (!aligned(workspace, 4u) || !aligned(out_ids_i32, 4u) || (out_vals_f32 != nullptr && !aligned(out_vals_f32, 4u)))
        return bad(fn, "workspace / outputs must be 4-byte aligned");
    const uint64_t need = mg_verify_mxf4_lm_head_workspace_bytes(w.n, l.rows);
    if (workspace_bytes < need) return bad(fn, "workspace_bytes < mg_verify_mxf4_lm_head_workspace_bytes(w.n, rows)");
    if (out_clashes(workspace, need, a, w)) return bad(fn, "workspace overlaps the scratch or the weights");
    if (overlap(out_ids_i32, 4ull * l.rows, workspace, need) ||
        (out_vals_f32 != nullptr && overlap(out_vals_f32, 4ull * l.rows, workspace, need)))
        return bad(fn, "outputs overlap the workspace");

    const uint32_t G = mg_verify_mxf4_ctas(w.n, MgVerifyMxf4Op::LmHeadArgmax);
    MgvParams      p = base_params(a);
    p.seg[0]         = make_seg(w, nullptr, w.n, 4u, 0u);
    p.pv             = static_cast<uint32_t*>(workspace);
    p.pi             = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) + 4ull * l.rows * G);
    p.G              = G;
    enqueue<MgVerifyMxf4Op::LmHeadArgmax, false>(stream, p, G, mg_verify_mxf4_bm(l.rows), l.terms);
    if (Status st = launch_status(fn); !st.ok()) return st;
    mg_verify_mxf4_argmax_final_kernel<<<l.rows, kFinThreads, 0, stream>>>(p.pv, p.pi, G, vocab_offset, out_ids_i32,
                                                                          out_vals_f32);
    return launch_status(fn);
}

Status mg_verify_mxf4_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels,
                                            uint32_t* max_static_smem) {
    using namespace mgv_impl;
    constexpr const char* fn = "mg_verify_mxf4_kernel_attrs_for_test";
    // Every (op, BM, T, out dtype) launch target, each DISTINCT kernel once (qkvg shares linear's BF16 kernels at BM
    // 16 / 64).
    constexpr uint32_t kTargets = 2u * 3u * 5u + 1u;
    const void*        fns[kTargets] = {};
    uint32_t           nf            = 0u;
    auto add = [&](const void* f) {
        for (uint32_t i = 0u; i < nf; ++i)
            if (fns[i] == f) return;
        fns[nf++] = f;
    };
    for (uint32_t terms = 1u; terms <= 2u; ++terms) {
        for (uint32_t bm = 16u; bm <= 64u; bm *= 2u) {
            add(op_kernel_ptr(MgVerifyMxf4Op::Store, bm, terms, false));
            add(op_kernel_ptr(MgVerifyMxf4Op::Store, bm, terms, true));
            add(op_kernel_ptr(MgVerifyMxf4Op::GateUpSwiglu, bm, terms, false));
            add(op_kernel_ptr(MgVerifyMxf4Op::LmHeadArgmax, bm, terms, false));
            add(op_kernel_ptr(MgVerifyMxf4Op::Qkvg, bm, terms, false));
        }
    }
    add(reinterpret_cast<const void*>(&mg_verify_mxf4_argmax_final_kernel));
    uint32_t ml = 0u, mr = 0u, ms = 0u, n = 0u;
    Status   st = Status::Ok();
    for (uint32_t i = 0u; i < nf; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            if (st.ok()) st = Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
        } else {
            ml = std::max<uint32_t>(ml, static_cast<uint32_t>(fa.localSizeBytes));
            mr = std::max<uint32_t>(mr, static_cast<uint32_t>(fa.numRegs));
            ms = std::max<uint32_t>(ms, static_cast<uint32_t>(fa.sharedSizeBytes));
        }
        ++n;
    }
    if (max_local_bytes != nullptr) *max_local_bytes = ml;
    if (max_regs != nullptr) *max_regs = mr;
    if (num_kernels != nullptr) *num_kernels = n;
    if (max_static_smem != nullptr) *max_static_smem = ms;
    return st;
}

Status mg_verify_mxf4_occupancy_for_test(MgVerifyMxf4Op op, uint32_t rows, uint32_t terms, bool f32_out,
                                         uint32_t* ctas_per_sm, uint32_t* regs, uint32_t* static_smem) {
    using namespace mgv_impl;
    constexpr const char* fn = "mg_verify_mxf4_occupancy_for_test";
    const uint32_t        bm = mg_verify_mxf4_bm(rows);
    if (bm == 0u || (terms != 1u && terms != 2u)) return bad(fn, "rows must be 1..64 and terms 1 | 2");
    if (op != MgVerifyMxf4Op::Store && op != MgVerifyMxf4Op::GateUpSwiglu && op != MgVerifyMxf4Op::LmHeadArgmax &&
        op != MgVerifyMxf4Op::Qkvg)
        return bad(fn, "unknown op");
    const void*        f = op_kernel_ptr(op, bm, terms, f32_out && op == MgVerifyMxf4Op::Store);
    cudaFuncAttributes fa{};
    int                blocks = 0;
    if (cudaFuncGetAttributes(&fa, f) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, int(kThreads), 0) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
    }
    if (ctas_per_sm != nullptr) *ctas_per_sm = static_cast<uint32_t>(blocks);
    if (regs != nullptr) *regs = static_cast<uint32_t>(fa.numRegs);
    if (static_smem != nullptr) *static_smem = static_cast<uint32_t>(fa.sharedSizeBytes);
    return Status::Ok();
}

}  // namespace stator::muse_glimmer::kernels
