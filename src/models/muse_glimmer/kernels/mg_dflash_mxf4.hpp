#pragma once

// src/models/muse_glimmer/kernels/mg_dflash_mxf4.hpp — Muse-Glimmer DFlash-2 drafter native SM121 (`sm_121a`) W4A4
// fast path: the 16-row drafter block (B = 16 rows = ONE m16 tile) on the block-scaled FP4 tensor cores
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// with the raw MgNvfp4Weight bytes as the B operand (cp.async.cg weight streaming, no conversion), plus the load-time
// NVFP4 quantizer of the replicated BF16 conv kernel projections (a_kp / m_kp).
//
// PURE C++20 header (ZERO <cuda_runtime.h>): mg_dflash.cpp and host-only tests include it. Implemented by
// mg_dflash_mxf4.cu (IEEE-strict TU: the name does not match `(_mma|_prefill|_screen)$`; every value-defining FP
// operation is explicit non-ftz PTX mul.rn / add.rn / div.rn / fma.rn or an integer bit operation, so the results are
// flag independent). Every __global__ kernel carries the `mg_` prefix. NO tcgen05 / TMEM (sm_121a has none): warp-level
// mma.sync + ldmatrix + cp.async only; device code is built for __CUDA_ARCH__ >= 1200, older archs trap and the host
// gate (mg_df_mxf4_device_ok(): CC >= 12.0) never launches them. Register-only per-thread arrays => STACK:0 LOCAL:0
// (audited by mg_df_mxf4_kernel_attrs_for_test).
//
// -------------------------------------------------------------------------------------------------------------------
// Activation rows (MgDfMxf4Layout, one device scratch, 256 B sections; quantize ONCE, feed every consumer):
// -------------------------------------------------------------------------------------------------------------------
//   q  : U8  [16][q_row]          packed E2M1 (low nibble = even k), term-interleaved per k-tile: (row, kt, t) at
//                                 row * q_row + (kt * T + t) * 32, q_row = T * k / 2
//   s  : U32 [k / 64][T][16]      UE4M3 block-scale words (byte j = scale of block 4 kt + j), row r at word r (natural
//                                 order: the 16 rows of the single m16 tile)
//   rs : F32 [16]                 s_row
//   Rows [rows, 16) are written as exact zeros (q 0, scale 0, s_row 0) so every m16 tile operand is defined.
//   Per row, the code is BITWISE the prefill quantizer's (mg_nvfp4_prefill_mxf4_quant_rows, mg_prefill_mxf4.hpp (A)):
//     amax = integer max of the |BF16| bits; s_row = 2^e, e = max(-126, ceil(log2 amax) - 10); r_0 = x * (1 / s_row);
//     s_t = ue4m3_ceil(max_16 |r_t| / 6); q_t = cvt.rn.satfinite.e2m1(div.rn(r_t, s_t)); r_{t+1} = fma.rn(-q_t, s_t, r_t)
//   (same (q, scale code, s_row) per (row, kt, t); only the byte layout differs: compact, natural-row scale words).
//
// -------------------------------------------------------------------------------------------------------------------
// GEMM tile configs (Wave G2c: the mg_verify_mxf4 BM 16 pattern — 128 threads = 4 INDEPENDENT warps, one m16 tile):
// -------------------------------------------------------------------------------------------------------------------
//   Every warp streams its own 8 kNT weight rows (kNT = 1; paired gate + up: 2) through a PRIVATE cp.async ring of
//   256-k groups (kMgDfMxf4GroupKt k-tiles = 128 B per row + one 16 B block-scale chunk; kMgDfMxf4BodyStages /
//   kMgDfMxf4PairStages deep), synchronised by __syncwarp only (no CTA barrier in the main loop). The quantized
//   activation fragments / scale words are read straight from global memory (ld.global.nc: L1 / L2 resident, shared
//   by every warp of the SM) — no per-CTA activation staging.
//   cfg 0: BN 32, 4 (N) x 1 (K) warps   (each warp: its n8 strip over the FULL K, ascending k-tiles)
//   cfg 1: BN 16, 2 (N) x 2 (K) warps   (warp k-group wk takes the 256-k groups g == wk (mod 2), ascending; fixed
//                                        (p0 + p1) add.rn reduction after ONE end-of-kernel CTA barrier)
//   cfg 2: BN  8, 1 (N) x 4 (K) warps   (groups g == wk (mod 4); fixed ((p0 + p1) + p2) + p3 add.rn reduction)
//   The paired gate + up kernel supports all three (BN = output columns per CTA; each warp streams gate AND up rows).
//   Auto (-1, mg_df_mxf4_auto_cfg; Wave G3c GB10 recalibration):
//     T = 1 (the drafter body): cfg 2 iff ceil(n_cols / 32) >= 2 x SMs (n_cols >= 3072 on 48 SMs), else cfg 0. On GB10
//       the time is set by how many independent per-warp weight streams keep the LPDDR5X queue full, so cfg 2 (4x the
//       CTAs of cfg 0) wins every shape whose cfg 0 grid already gives each SM >= 2 CTAs: q|k|v (TP = 2: 3072, on the
//       boundary), o_proj / down (6656), gate/up (pair, TP = 2: 9984) take cfg 2; kp (1664: 52 cfg 0 CTAs on 48 SMs) is
//       the one shape where cfg 0 leads (cfg 2 sweep: -0.9 .. -6.0 % vs the old model on the big shapes).
//     T = 2 (the <= 16-row ingest chunks: fc, k|v; not re-swept): the occupancy-aware makespan model per call shape
//       (waves = ceil(CTAs / (SMs x resident CTAs per SM of the config, cudaOccupancyMaxActiveBlocksPerMultiprocessor,
//       cached)); cost = waves x (weight bytes per CTA + activation bytes per CTA / 4) — the activation re-reads hit
//       L1 / L2).
//   The micro-benchmark of test_mg_dflash_mxf4 sweeps every config for recalibration. cfg 0 is BITWISE equal to
//   mg_nvfp4_prefill_mxf4_gemm on the same quantized rows (same per-element k-tile-ascending, term 0 then term 1 MMA
//   chain and the same epilogue); cfgs 1 / 2 differ only in the fixed K-split summation order (deterministic).
//   Epilogue (all kernels): y[r, n] = mul.rn(mul.rn(acc, s_row[r]), w.scalar_scale) (acc * s_row exact: power of 2).
//
// lm_head top-16 (Wave G2c): persistent grid G = min(kMgDfMxf4HeadCtas, ceil(n / 64)); global warp gw = 4 b + w owns
// the n8 column subtiles gw, gw + 4 G, gw + 8 G, ... (ascending ids), streamed two at a time (16 columns) through a
// private kMgDfMxf4HeadStages-deep ring flattened over (subtile pair, k-group) so it never drains at pair boundaries.
// Each warp keeps an exact per-row top-16 list in SMEM; a candidate is pushed only when its sanitized integer key
// strictly beats the row's 16th-best key held in ONE register (ids ascend per warp => a key tie always loses, so the
// key-only compare is exact; empty list => threshold 0 < every key). One CTA barrier at the end ranks the 4 warp lists.
//
// -------------------------------------------------------------------------------------------------------------------
// Numerics: W4A4 is an APPROXIMATION of the drafter's W4A16 contract (activations quantized to NVFP4; T = 1 rel-Frob
// <= 0.20, T = 2 <= 0.05 vs W4A16 on Gaussian data). It changes only drafter numerics (acceptance rate); target
// correctness is untouched (verify is exact). Deterministic: identical inputs => identical bits (TP = 2 ranks agree).
// -------------------------------------------------------------------------------------------------------------------
//
// Rollback flags (read ONCE by MgDFlashDrafter::create(); the launchers NEVER read the environment):
//   STATOR_NO_MG_DF_MXF4_BODY=1   drafter body / <= 16-row ingest chunks keep the W4A16 kernels (also: device < sm_120,
//                                 STATOR_NO_MG_DFLASH_MMA=1, or any ineligible weight)
//   STATOR_NO_MG_DF_MXF4_HEAD=1   the drafter's target lm_head top-16 keeps the W4A16 fused head / GEMV path
//   STATOR_NO_MG_DF_KP_NVFP4=1    a_kp / m_kp stay BF16 (no load-time NVFP4 quantization)
//   STATOR_MG_DF_MXF4_TERMS=1|2   activation terms of the body (default 1; ingest chunks always use 2)

#include "mg_kernels.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace stator::muse_glimmer::kernels {

inline constexpr const char* kMgNoDfMxf4BodyEnv = "STATOR_NO_MG_DF_MXF4_BODY";
inline constexpr const char* kMgNoDfMxf4HeadEnv = "STATOR_NO_MG_DF_MXF4_HEAD";
inline constexpr const char* kMgNoDfKpNvfp4Env  = "STATOR_NO_MG_DF_KP_NVFP4";
inline constexpr const char* kMgDfMxf4TermsEnv  = "STATOR_MG_DF_MXF4_TERMS";
inline constexpr const char* kMgNoG11DfConv0QuantEnv = "STATOR_NO_MG_G11_DF_CONV0_QUANT";
inline constexpr const char* kMgNoG13DfT2CfgEnv      = "STATOR_NO_MG_G13_DF_T2_CFG";
inline constexpr const char* kMgNoG13DfConv1QuantEnv = "STATOR_NO_MG_G13_DF_CONV1_QUANT";

inline constexpr uint32_t kMgDfMxf4Rows       = 16;     // rows of the single m16 tile
inline constexpr uint32_t kMgDfMxf4KAlign     = 256;    // k % 256 == 0 (4 k-tiles per cp.async stage)
inline constexpr uint32_t kMgDfMxf4MaxRegK    = 12288;  // 1-pass register-resident quantizer: 256 thr x 3 x 16
inline constexpr uint32_t kMgDfMxf4ConvMaxH   = 8192;   // fused side-0 conv + quantizer: 256 thr x 2 x 16
inline constexpr uint32_t kMgDfMxf4MaxK       = 49152;  // drafter fc K = 5 x 6656 = 33280 fits
inline constexpr uint32_t kMgDfMxf4MaxTerms   = 2;
inline constexpr uint32_t kMgDfMxf4NumCfgs    = 3;      // BN 32 | 16 | 8
inline constexpr uint32_t kMgDfMxf4MaxSegs    = 3;      // Q | K | V
inline constexpr uint32_t kMgDfMxf4HeadBN     = 64;     // lm_head columns per CTA round (4 warps x 2 n8 subtiles)
inline constexpr uint32_t kMgDfMxf4HeadCtas   = 96;     // == kMgDfHeadCtas (2 x 48 GB10 SMs; same scratch formula)
inline constexpr uint32_t kMgDfMxf4NumKernels = 33;     // 12 linear + 6 SwiGLU + 2 head + 6 reg quant + 2 wide quant +
                                                        // 2 conv0+quant + 2 conv1+rmsnorm+quant + 1 weight quant
static_assert(kMgDfMxf4MaxK % kMgDfMxf4KAlign == 0u, "k-stage multiple");
static_assert(kMgDfMxf4MaxRegK % kMgDfMxf4KAlign == 0u && kMgDfMxf4ConvMaxH % kMgDfMxf4KAlign == 0u,
              "reg quant / conv0 limits must be k-stage multiples");

// Internal tiling constants of mg_dflash_mxf4.cu (pinned by its static_asserts; re-derived by prop_mg_dflash_mxf4).
inline constexpr uint32_t kMgDfMxf4Threads      = 128;  // 4 independent warps
inline constexpr uint32_t kMgDfMxf4Warps        = 4;
inline constexpr uint32_t kMgDfMxf4GroupKt      = 4;    // k-tiles per weight group / warp-ring stage (128 B per row)
inline constexpr uint32_t kMgDfMxf4BodyStages   = 4;    // ring depth, n8 warps (linear / Q|K|V)
inline constexpr uint32_t kMgDfMxf4PairStages   = 3;    // ring depth, n8 gate + n8 up warps (SwiGLU)
inline constexpr uint32_t kMgDfMxf4HeadStages   = 4;    // ring depth, 2 x n8 lm_head warps
inline constexpr uint32_t kMgDfMxf4ListStride   = 17;   // per-warp top-16 list row stride (words; bank-conflict pad)
inline constexpr uint32_t kMgDfMxf4SmemPerSm    = 100u * 1024u;  // sm_12x SMEM / SM
inline constexpr uint32_t kMgDfMxf4SmemResCta   = 1024u;         // driver-reserved SMEM / CTA
inline constexpr uint32_t kMgDfMxf4StaticSmemMax = 48u * 1024u;  // no dynamic-SMEM opt-in
inline constexpr uint32_t kMgDfMxf4MaxMinCtas   = 8;
static_assert(kMgDfMxf4KAlign == 64u * kMgDfMxf4GroupKt, "k % 256 == 0 => only full weight groups");
// One warp-ring stage of `rows` weight rows: E2M1 [rows][128 B] + block-scale chunks [rows][16 B].
constexpr uint32_t mg_df_mxf4_warp_stage_bytes(uint32_t rows) noexcept { return rows * kMgDfMxf4GroupKt * (32u + 4u); }
// Static SMEM of a GEMM CTA (4 private warp rings; the K-split partials reuse it after the final barrier).
constexpr uint32_t mg_df_mxf4_gemm_smem_bytes(bool paired) noexcept {
    return kMgDfMxf4Warps * (paired ? kMgDfMxf4PairStages : kMgDfMxf4BodyStages) *
           mg_df_mxf4_warp_stage_bytes(paired ? 16u : 8u);
}
// Static SMEM of an lm_head CTA: per warp a 16-row ring + top-16 lists (F32 values + I32 ids, [16][kMgDfMxf4ListStride]).
constexpr uint32_t mg_df_mxf4_head_list_bytes() noexcept { return kMgDfMxf4Rows * kMgDfMxf4ListStride * 4u; }
constexpr uint32_t mg_df_mxf4_head_warp_bytes() noexcept {
    return kMgDfMxf4HeadStages * mg_df_mxf4_warp_stage_bytes(16u) + 2u * mg_df_mxf4_head_list_bytes();
}
constexpr uint32_t mg_df_mxf4_head_smem_bytes() noexcept { return kMgDfMxf4Warps * mg_df_mxf4_head_warp_bytes(); }
// __launch_bounds__ minBlocksPerMultiprocessor for a static SMEM size (100 KiB / SM, 1 KiB reserved / CTA), [1, 8].
constexpr uint32_t mg_df_mxf4_min_ctas_for_smem(uint32_t smem) noexcept {
    const uint32_t by = kMgDfMxf4SmemPerSm / (smem + kMgDfMxf4SmemResCta);
    return by < 1u ? 1u : (by < kMgDfMxf4MaxMinCtas ? by : kMgDfMxf4MaxMinCtas);
}
// lm_head grid: min(kMgDfMxf4HeadCtas, ceil(n / 64)) persistent CTAs (one scratch list each).
constexpr uint32_t mg_df_mxf4_head_ctas(uint32_t n) noexcept {
    const uint32_t t = (n + kMgDfMxf4HeadBN - 1u) / kMgDfMxf4HeadBN;
    return t < kMgDfMxf4HeadCtas ? t : kMgDfMxf4HeadCtas;
}

// ---------------------------------------------------------------------------------------------------------------------
// Activation layout (pure arithmetic)
// ---------------------------------------------------------------------------------------------------------------------
struct MgDfMxf4Layout {
    uint32_t k      = 0;
    uint32_t terms  = 0;  // 1 | 2
    uint32_t nkt    = 0;  // k / 64
    uint32_t q_row  = 0;  // bytes per row: terms * k / 2
    uint64_t q_off  = 0;
    uint64_t s_off  = 0;
    uint64_t r_off  = 0;
    uint64_t total  = 0;
    friend constexpr bool operator==(const MgDfMxf4Layout&, const MgDfMxf4Layout&) = default;
};
constexpr uint64_t mg_df_mxf4_align256(uint64_t v) noexcept { return (v + 255u) & ~uint64_t(255u); }
constexpr MgDfMxf4Layout mg_df_mxf4_layout(uint32_t k, uint32_t terms) noexcept {
    MgDfMxf4Layout l{};
    l.k     = k;
    l.terms = terms == 1u ? 1u : 2u;
    l.nkt   = k / 64u;
    l.q_row = l.terms * (k / 2u);
    l.q_off = 0u;
    l.s_off = mg_df_mxf4_align256(uint64_t(kMgDfMxf4Rows) * l.q_row);
    l.r_off = mg_df_mxf4_align256(l.s_off + uint64_t(l.nkt) * l.terms * kMgDfMxf4Rows * 4u);
    l.total = mg_df_mxf4_align256(l.r_off + uint64_t(kMgDfMxf4Rows) * 4u);
    return l;
}
// Scratch bytes for activation rows of width k (default: sized for T = 2, which fits T = 1 too).
constexpr uint64_t mg_df_mxf4_scratch_bytes(uint32_t k, uint32_t terms = kMgDfMxf4MaxTerms) noexcept {
    return mg_df_mxf4_layout(k, terms).total;
}
constexpr uint64_t mg_df_mxf4_q_offset(const MgDfMxf4Layout& l, uint32_t row, uint32_t kt, uint32_t t) noexcept {
    return l.q_off + uint64_t(row) * l.q_row + (uint64_t(kt) * l.terms + t) * 32u;
}
constexpr uint64_t mg_df_mxf4_s_offset(const MgDfMxf4Layout& l, uint32_t row, uint32_t kt, uint32_t t) noexcept {
    return l.s_off + ((uint64_t(kt) * l.terms + t) * kMgDfMxf4Rows + row) * 4u;
}
constexpr uint64_t mg_df_mxf4_r_offset(const MgDfMxf4Layout& l, uint32_t row) noexcept {
    return l.r_off + uint64_t(row) * 4u;
}

// Quantized activation rows (device scratch + layout + live rows). Produced by mg_df_mxf4_quant, consumed by any number
// of GEMMs with w.k == layout.k while the scratch is not overwritten (stream order).
struct MgDfMxf4Act {
    const uint8_t* scratch = nullptr;
    MgDfMxf4Layout layout{};
    uint32_t       rows = 0;  // 1..16
};
static_assert(std::is_trivially_copyable_v<MgDfMxf4Act>, "MgDfMxf4Act must be trivially copyable");

// ---------------------------------------------------------------------------------------------------------------------
// Pure integer NVFP4 encoders (constexpr: host quantizer, device kernels via --expt-relaxed-constexpr, tests).
// Arguments / results are FP32 BIT PATTERNS (no float bit casts in constexpr code).
// ---------------------------------------------------------------------------------------------------------------------
// E2M1 nibble of an FP32 value, round-to-nearest-even with saturation to +-6 (ties: 0.25 -> 0, 0.75 -> 1, 1.25 -> 1,
// 1.75 -> 2, 2.5 -> 2, 3.5 -> 4, 5 -> 4; magnitudes > 5 -> 6). Sign bit kept (a negative value rounding to 0 -> 0x8).
constexpr uint32_t mg_df_e2m1_rne_code(uint32_t fbits) noexcept {
    const uint32_t sgn = (fbits >> 28) & 8u;
    const uint32_t a   = fbits & 0x7FFFFFFFu;
    uint32_t       m   = 7u;
    if (a <= 0x3E800000u) m = 0u;        // <= 0.25
    else if (a < 0x3F400000u) m = 1u;    // <  0.75
    else if (a <= 0x3FA00000u) m = 2u;   // <= 1.25
    else if (a < 0x3FE00000u) m = 3u;    // <  1.75
    else if (a <= 0x40200000u) m = 4u;   // <= 2.5
    else if (a < 0x40600000u) m = 5u;    // <  3.5
    else if (a <= 0x40A00000u) m = 6u;   // <= 5
    return sgn | m;
}
// float8_e4m3fn code (0x00..0x7E) of |value|, round-to-nearest-even, satfinite at 448 (Inf / NaN -> 0x7E). Sign ignored.
constexpr uint32_t mg_df_e4m3_rne_code(uint32_t fbits) noexcept {
    const uint32_t a = fbits & 0x7FFFFFFFu;
    if (a >= 0x43E00000u) return 0x7Eu;  // >= 448 (incl. Inf / NaN)
    const uint32_t e = a >> 23;
    if (e < 121u) {  // < 2^-6: subnormal e4m3 m * 2^-9 (q == 8 is the normal code 0x08 = 2^-6)
        if (e == 0u) return 0u;  // FP32 subnormal / zero
        const uint32_t mant = (a & 0x7FFFFFu) | 0x800000u;  // value = mant * 2^(e - 150); v * 2^9 = mant * 2^(e - 141)
        const uint32_t sh   = 141u - e;                     // >= 21
        if (sh >= 32u) return 0u;
        uint32_t       q    = mant >> sh;
        const uint32_t rem  = mant & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
        return q;
    }
    uint32_t       E    = e - 120u;  // biased e4m3 exponent (1..15)
    const uint32_t m23  = a & 0x7FFFFFu;
    uint32_t       q    = m23 >> 20;
    const uint32_t rem  = m23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) ++q;
    if (q == 8u) {
        q = 0u;
        ++E;
    }
    const uint32_t c = (E << 3) | q;
    return c > 0x7Eu ? 0x7Eu : c;
}
// FP32 bit pattern of a float8_e4m3fn code (exact; 0x7F / 0xFF => qNaN).
constexpr uint32_t mg_df_e4m3_f32_bits(uint32_t code) noexcept {
    const uint32_t s = (code & 0x80u) << 24;
    const uint32_t e = (code >> 3) & 15u, m = code & 7u;
    if (e == 15u && m == 7u) return 0x7FC00000u | s;
    if (e == 0u) {
        if (m == 0u) return s;
        const uint32_t p = m >= 4u ? 2u : (m >= 2u ? 1u : 0u);  // leading bit of m
        return s | ((118u + p) << 23) | ((m - (1u << p)) << (23u - p));
    }
    return s | ((e + 120u) << 23) | (m << 20);
}

// ---------------------------------------------------------------------------------------------------------------------
// Load-time BF16 -> NVFP4_G16 weight quantization (ModelOpt layout: q U8 [n, k / 2] low nibble = even k, s E4M3
// [n, k / 16], F32 scale2). Deterministic and identical on host and device:
//   scale2  = amax(|w|) / 2688 (= 6 * 448), or 1 for an all-zero tensor / a non-normal quotient
//   code_b  = mg_df_e4m3_rne_code(amax_b / (6 * scale2))                (IEEE mul then IEEE div, FP32)
//   q[n, k] = code_b == 0 ? 0 : mg_df_e2m1_rne_code(w / (e4m3(code_b) * scale2))   (IEEE mul then IEEE div)
//   => w ~= e2m1(q) * e4m3(code_b) * scale2 (MgNvfp4Weight dequant), every code a valid UE4M3 (0x00..0x7E).
// ---------------------------------------------------------------------------------------------------------------------
// Tensor scale of `count` BF16 values. *finite = false (and 1.0f returned) when any value is +-Inf / NaN.
float mg_df_nvfp4_scale2_host(const uint16_t* w_bf16, uint64_t count, bool* finite) noexcept;
// Rows [row0, row0 + nrows) of a [n, k] BF16 matrix (k % 16 == 0) -> q / s (FULL-matrix buffers, rows written in place).
void mg_df_quant_bf16_to_nvfp4_host(const uint16_t* w_bf16, uint32_t k, float scale2, uint8_t* q, uint8_t* s,
                                    uint32_t row0, uint32_t nrows) noexcept;
// Device twin (BITWISE == the host function): w_bf16 [n, k] 16-byte aligned, k % 16 == 0, scale2 > 0 finite;
// q [n, k / 2], s [n, k / 16]. Capture safe; nothing is enqueued on InvalidArgument.
Status mg_df_quant_bf16_to_nvfp4(cudaStream_t stream, const uint16_t* w_bf16, uint32_t n, uint32_t k, float scale2,
                                 uint8_t* q, uint8_t* s);

// ---------------------------------------------------------------------------------------------------------------------
// Predicates (host; never touch the device except the cached capability query)
// ---------------------------------------------------------------------------------------------------------------------
// Current device has native mxf4nvf4 mma.sync (CC >= 12.0)? Cached once per process.
bool mg_df_mxf4_device_ok() noexcept;
// Weight requirements of every W4A4 kernel here: n >= 1, k % 256 == 0, 256 <= k <= kMgDfMxf4MaxK, w.w and w.s_block
// 16-byte aligned (block scales are streamed in 16 B chunks = 4 k-tiles), scalar_scale finite. (Plus the documented
// UE4M3 scale precondition: every s_block byte 0x00..0x7E — ModelOpt weights and mg_df_quant_bf16_to_nvfp4 comply.)
inline bool mg_df_mxf4_w_eligible(const MgNvfp4Weight& w) noexcept {
    const uintptr_t wa = reinterpret_cast<uintptr_t>(w.w);
    const uintptr_t sa = reinterpret_cast<uintptr_t>(w.s_block);
    return w.w != nullptr && w.s_block != nullptr && w.n != 0u && w.k >= kMgDfMxf4KAlign &&
           w.k % kMgDfMxf4KAlign == 0u && w.k <= kMgDfMxf4MaxK && (wa & 15u) == 0u && (sa & 15u) == 0u &&
           std::isfinite(w.scalar_scale);
}
// Activation requirements of mg_df_mxf4_quant: x 16-byte aligned, ldx (0 => k) >= k and % 8 == 0, k as above.
inline bool mg_df_mxf4_x_eligible(const uint16_t* x_bf16, uint32_t k, uint32_t ldx = 0) noexcept {
    const uint32_t lx = ldx == 0u ? k : ldx;
    return x_bf16 != nullptr && k >= kMgDfMxf4KAlign && k % kMgDfMxf4KAlign == 0u && k <= kMgDfMxf4MaxK && lx >= k &&
           lx % 8u == 0u && (reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u;
}
// Tile config the automatic selection picks for `n_cols` output columns of width k with `terms` activation terms
// (paired: columns per weight of gate / up).
//   T = 1: 2 iff ceil(n_cols / 32) >= 2 x SMs, else 0 (Wave G3c rule).
//   T = 2: Wave G13 GB10 recalibration (#20751): cfg 1 beats cfg 2 on non-paired shapes with (n_cols <= 3072 || k <= 2048)
//          (q|k|v n=3072 +5.7%, o_proj n=6656 k=2048 +3.3%) when tiles0 >= 2 x SMs; cfg 2 wins gate/up, down, fc.
uint32_t mg_df_mxf4_auto_cfg(uint32_t n_cols, uint32_t k, uint32_t terms, bool paired) noexcept;

// ---------------------------------------------------------------------------------------------------------------------
// Launchers (CUDA-Graph capture safe: no allocation, no sync, no host read of device memory; arguments validated on the
// host BEFORE any launch — a rejected call enqueues NOTHING. InvalidArgument: null / misaligned pointers, rows out of
// 1..16, inconsistent layout, k mismatch, ldo < n, bad cfg. Unsupported: ineligible weight / activation, out dtype,
// device < sm_120.)
// ---------------------------------------------------------------------------------------------------------------------
// Quantize x BF16 [rows, ldx] (rows 1..16, ldx == 0 => k) with `terms` (1 | 2) into `scratch` (>= mg_df_mxf4_layout(k,
// terms).total, 16-byte aligned, disjoint from x). ONE launch of 16 CTAs (1-pass register-resident for k <= 12288,
// 2-pass wide fallback for k > 12288; BITWISE identical).
Status mg_df_mxf4_quant(cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k, uint32_t terms,
                        void* scratch, uint64_t scratch_bytes, MgDfMxf4Act* out, uint32_t ldx = 0);

// Test-only: force the 2-pass wide quantizer kernel for any eligible k (verifies 1-pass vs wide 0-bit parity).
Status mg_df_mxf4_quant_wide_for_test(cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k,
                                      uint32_t terms, void* scratch, uint64_t scratch_bytes, MgDfMxf4Act* out,
                                      uint32_t ldx = 0);

// Fused side-0 grouped dynamic conv + MXF4 activation quantizer (ZERO intermediate BF16 conv DRAM round-trip):
//   c[t, col] = bf16(mul.rn(add.rn(bf(base[0, col]), bf(kp[t, col / conv_g])), bf(x[t, col]))
//                    [+ mul.rn(add.rn(bf(base[1, col]), bf(kp[t, G + col / conv_g])), bf(x[t - 1, col])) if conv_k == 2 && t > 0])
//   *out      = mg_df_mxf4_quant(c, rows, hidden, terms)   (100% BITWISE == mg_df_dyn_conv_exact(side=0) + mg_df_mxf4_quant)
// 16 CTAs x 256 threads; register-resident (no SMEM row buffer, STACK:0 LOCAL:0).
//   InvalidArgument: null pointers, rows not in 1..16, terms not 1 | 2, conv_g == 0 or hidden % conv_g != 0,
//                    scratch too small / misaligned, kp misaligned, scratch overlaps x / kp / base.
//   Unsupported    : hidden not a multiple of 256 in [256, kMgDfMxf4ConvMaxH], conv_k not 1 | 2,
//                    x or base not 16-byte aligned, device < sm_120.
Status mg_df_dyn_conv_side0_mxf4_quant(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* kp_bf16,
                                       const uint16_t* base_bf16, uint32_t rows, uint32_t hidden, uint32_t conv_k,
                                       uint32_t conv_g, uint32_t terms, void* scratch, uint64_t scratch_bytes,
                                       MgDfMxf4Act* out);

// Fused side-1 grouped dynamic conv (+ residual) + RMSNorm + MXF4 activation quantizer (Wave G13):
//   Updates res_inout_bf16 and writes norm_out_bf16 BITWISE == mg_df_dyn_conv_side1_rmsnorm_exact, and directly
//   quantizes rows [quant_row_offset, rows) into quantized rows [0, rows - quant_row_offset) in `scratch` (rows
//   [rows - quant_row_offset, 16) zero-filled) BITWISE == mg_df_mxf4_quant(norm_out_bf16 + quant_row_offset * hidden,
//   rows - quant_row_offset, hidden, terms).
//   quant_row_offset must be 0 (body rows) or 1 (final_norm feeding lm_head_top16 on rows 1..R-1).
//   16 CTAs x 256 threads; static SMEM <= 16 KiB + red[8]; STACK:0 LOCAL:0.
Status mg_df_dyn_conv_side1_rmsnorm_mxf4_quant(cudaStream_t stream, const void* x_in, DType x_dtype,
                                               const uint16_t* kp_bf16, const uint16_t* base_bf16,
                                               uint16_t* res_inout_bf16, const uint16_t* norm_w_bf16,
                                               uint16_t* norm_out_bf16, uint32_t rows, uint32_t hidden,
                                               uint32_t conv_k, uint32_t conv_g, float eps, uint32_t terms,
                                               uint32_t quant_row_offset, void* scratch, uint64_t scratch_bytes,
                                               MgDfMxf4Act* out);

// out[r * ldo + n] = y[r, n] for r < a.rows, n < w.n (ldo == 0 => w.n; columns [w.n, ldo) untouched); out_dtype BF16
// (RNE) or F32; out aligned to its element size. Used for o_proj, down_proj, a_kp / m_kp, fc. ONE launch.
Status mg_df_mxf4_linear(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& w, void* out, DType out_dtype,
                         uint32_t ldo = 0, int cfg = -1);

// Q | K | V in ONE launch reading the quantized x once per CTA: segment i (out_i != nullptr; q_out == nullptr => K | V
// only, context ingest) gets out_i[r * w_i.n + n] = BF16(y). Bitwise == mg_df_mxf4_linear(BF16) per segment with the
// same cfg (auto: chosen for the TOTAL column count). All present segments share w.k == a.layout.k.
Status mg_df_mxf4_qkv(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& wq, uint16_t* q_out,
                      const MgNvfp4Weight& wk, uint16_t* k_out, const MgNvfp4Weight& wv, uint16_t* v_out,
                      int cfg = -1);

// Paired gate + up (each CTA streams the gate AND up rows of the same columns against the shared SMEM activation
// stages) with the exact SwiGLU epilogue: g = bf16(y_gate), u = bf16(y_up) (== two mg_df_mxf4_linear(BF16) calls with
// the same cfg), out[r * wg.n + n] = bf16(mul.rn(mul.rn(g, div.rn(1, add.rn(1, __nv_expf(-g)))), u)) (== mg_swiglu_exact
// of those BF16 g / u, BITWISE). wg / wu share [N, K]. cfg: -1 auto, 0 (BN 32), 1 (BN 16) or 2 (BN 8).
Status mg_df_mxf4_gate_up_swiglu(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& wg,
                                 const MgNvfp4Weight& wu, uint16_t* out_bf16, int cfg = -1);

// Target lm_head shard -> per-row top-16 of the W4A4 logits y[r, n] (the [rows, w.n] logits are NEVER materialised):
// a persistent grid of mg_df_mxf4_head_ctas(w.n) CTAs streams n8 subtile pairs through per-warp cp.async rings (see
// "lm_head top-16" above), keeps exact per-warp running top-16 lists in SMEM (FTZ-proof integer sort key: NaN -> -inf,
// -0 == +0, ties -> smaller id; == mg_df_top16_exact) and writes one list per CTA to the
// scratch, merged by mg_df_top16_merge_exact (<= 64 lists per call, one extra level above 64). Output == mg_df_top16_exact
// over the mg_df_mxf4_linear(F32, cfg 0) logits, BITWISE: out_ids [a.rows, 16] = vocab_offset + n, out_vals (sanitized),
// descending, missing slots (-1, -inf). scratch >= mg_df_lm_head_top16_scratch_bytes(a.rows), 4-byte aligned.
Status mg_df_mxf4_lm_head_top16(cudaStream_t stream, const MgDfMxf4Act& a, const MgNvfp4Weight& w, int32_t vocab_offset,
                                void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32, float* out_vals_f32);

// Test-only resource audit over every instantiated kernel of mg_dflash_mxf4.cu (kMgDfMxf4NumKernels): max
// localSizeBytes (must be 0), max numRegs, number of kernels inspected.
Status mg_df_mxf4_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

} // namespace stator::muse_glimmer::kernels
