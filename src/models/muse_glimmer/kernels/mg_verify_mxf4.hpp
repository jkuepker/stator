#pragma once

// src/models/muse_glimmer/kernels/mg_verify_mxf4.hpp — Muse-Glimmer-1.5 native SM121 (`sm_121a`) small-M (R = 1..64)
// NVFP4 x NVFP4 (W4A4) VERIFY GEMMs on the block-scaled FP4 tensor cores (mma.sync mxf4nvf4, NO tcgen05 / TMEM).
//
// PURE C++20 header (ZERO <cuda_runtime.h>): host-only tests and mg_graph.cpp can include it. Implemented by
// mg_verify_mxf4.cu (IEEE-strict TU: the name does not match `(_mma|_prefill|_screen)$`). Every __global__ kernel
// carries the `mg_` prefix (scripts/check_kernel_prefixes.sh).
//
// -------------------------------------------------------------------------------------------------------------------
// Why a second MXF4 GEMM?  mg_nvfp4_prefill_mxf4_gemm tiles BN = 128 weight rows x BM >= 32 rows per CTA. At verify
// sizes (R = 1..64) that is ONE M tile and N / 128 CTAs: TP=2 o_proj / mlp_down N = 6656 => 52 CTAs on 48 SMs (a 1.08
// wave tail cliff), qkvg N = 4352 => 34 CTAs (14 SMs idle). The kernels below tile BN = 32 output columns (gate_up:
// 16 = 16 gate + 16 up weight rows; lm_head: 64) and BM = 16 / 32 / 64 (the smallest that covers R), 128 threads
// (1 x 4 warps of BM x 8 | BM x 16), so the TP=2 projection grids are (nearly) RESIDENT IN ONE WAVE on a 48-SM GB10
// (the weight stream is DRAM-bound; with every CTA resident the DRAM queue stays full until the very end instead of
// draining through a lone tail wave):
//   qkvg (2048 + 128 + 128 + 2048 = 4352) -> 136 CTAs (<= 3 / SM)     o_proj / mlp_down N = 6656 -> 208 CTAs (<= 5 / SM)
//   gate_up_swiglu N = 9984 (x 2 weights) -> 624 CTAs (= 13 x 48)     lm_head + argmax N = 101024 -> 1579 CTAs
//   (One wave holds on the warp ring (BM 16; qkvg at BM 32) and for o_proj / mlp_down on the BM 32 T 1 CTA ring
//   (5 / SM); the other CTA rings stage A in SMEM, so their residency is 2..4 CTAs / SM — e.g. o_proj at BM 32 T 2 =
//   3 / SM => 2 waves, at BM 64 T 2 = 2 / SM => 3 waves; see the CTA-ring table below. gate_up (Wave G8b): BNW 32 on
//   the BM 32 CTA ring — the o_proj / mlp_down engine — 624 CTAs = exactly 13 CTAs per SM on 48 SMs, no wave tail.)
//
// -------------------------------------------------------------------------------------------------------------------
// Bit contract (G0 rows-exact; bit-compatible with the prefill MXF4 GEMM on the SAME quantized activations)
// -------------------------------------------------------------------------------------------------------------------
//   Activations: an MgMxf4Rows produced by mg_nvfp4_prefill_mxf4_quant_rows / the fused (A') / (A'') quantizers of
//   mg_prefill_mxf4.hpp (T = 1 or 2 residual E2M1 + UE4M3 terms; the quantization of row r depends on row r only).
//   Per output element (r, n) the accumulation chain is EXACTLY the prefill one:
//     acc[r, n] = sum_kt sum_t mxf4nvf4(q_t[r], s_t[r] ; w[n], s_block[n])     (k-tile ascending, term 0 then term 1;
//                                                                             one m16n8k64 MMA per (kt, t), FP32 acc)
//     y[r, n]   = mul.rn(mul.rn(acc, s_row[r]), w.scalar_scale)              (non-ftz PTX; acc * s_row exact)
//   with row r at m16 position r % 16 and column n at n8 position n % 8 (as in every prefill tile config). Hence:
//     * mg_verify_mxf4_linear(a, w, out, dt, ldo)       == mg_nvfp4_prefill_mxf4_gemm(a, w, out, dt, ldo)   (BITWISE)
//     * mg_verify_mxf4_qkvg(a, wq, wk, wv, wg, ...)     == 4 x mg_nvfp4_prefill_mxf4_gemm(a, w., BF16)       (BITWISE)
//     * mg_verify_mxf4_gate_up_swiglu(a, wg, wu, out)   == prefill_gemm(wg, BF16) -> prefill_gemm(wu, BF16)
//                                                          -> mg_swiglu_exact                                (BITWISE)
//     * mg_verify_mxf4_lm_head_argmax(a, w, ...)        == mg_argmax_exact(prefill_gemm(w, F32)) ids AND value bits
//   and row r of an R-row call (R = 1..64, any BM) is BITWISE identical to a 1-row call on that row (nothing in the
//   per-element chain depends on R, BM or the CTA's column window). W4A4 is an APPROXIMATION of the W4A16 decode
//   contract: engines must use the SAME path (and the same T) for spec-off and spec-on so G1 holds (T = 0 parity),
//   which the rows-exact property guarantees within this path.
//   SwiGLU epilogue (per element; gb / ub are the BF16 values the two prefill GEMMs would write):
//     g = float(bf16(y_gate)), u = float(bf16(y_up)), out = bf16(mul.rn(mul.rn(g, div.rn(1, add.rn(1, expf(-g)))), u))
//     with libdevice __nv_expf (== what mg_exact.cu's strict-TU expf lowers to) => == mg_swiglu_exact bit for bit.
//   Argmax: integer keys on the FP32 logit bits (sign-magnitude -> two's complement, -0 == +0), NaN never enters,
//   ties -> lowest id; per-CTA (value bits, local id) partials + ONE final per-row reduce kernel; zero [R, V] logits
//   buffer. All-NaN row => id vocab_offset, value qNaN 0x7FC00000 (== mg_argmax_exact).
//
// -------------------------------------------------------------------------------------------------------------------
// Kernel shape (mg_verify_mxf4_kernel<BM, BNW, T, epilogue, F32 out, CTA ring>; BNW = weight rows streamed per CTA)
// -------------------------------------------------------------------------------------------------------------------
//   128 threads = 4 warps along N; warp wn owns BM x (8 kNT) accumulators (kNT = BNW / 32 n8 subtiles: store 1,
//   lm_head 2, gate_up 1 — warp wn holds the 8 GATE (wn even) / UP (wn odd) weight rows of output columns
//   c0 + (wn / 2) 8 .. + 7; the SwiGLU epilogue hands the up values of warp 2 p + 1 to the gate warp 2 p through
//   2 KiB of the drained ring), kMT = BM / 16 m16 tiles.
//   Two main-loop schedules (same per-element MMA chain => same bits), picked per (op, BM, T) by
//   mg_verify_mxf4_cta_ring():
//       BM 16: warp ring (every op)        BM 64: CTA ring (every op)
//       BM 32: CTA ring for linear (o_proj / mlp_down: T 1 + T 2) and gate_up (T 1 + T 2); warp ring for qkvg and
//              lm_head (Wave G3c, GB10 TP = 2 R = 31 micro-benchmarks, warp ring -> CTA ring: o_proj T2 120 -> 209
//              GB/s, mlp_down T1 176 -> 195 / T2 133 -> 213 GB/s; lm_head T1 stays on the warp ring at 204.2 GB/s,
//              T2 191 vs 189 GB/s. Wave G1 put EVERY BM 32 op on the CTA ring and lost ~1-1.8 ms/step live with
//              gate_up at BNW 64 (312 CTAs = 6.5 waves at 3 / SM); Wave G8b re-tiles gate_up to BNW 32 so its BM 32
//              CTA ring is the o_proj / mlp_down kernel shape: 19456 B (T 1) / 29696 B (T 2), 5 / 3 CTAs per SM.)
//
//   Warp ring (BM 16 / 32) — 4 INDEPENDENT warps, NO CTA barrier in the main loop:
//   * weights: each warp streams ITS OWN 8 kNT weight rows through a PRIVATE kStages-deep cp.async.cg ring, one
//     "group" = kMgVerifyMxf4GroupKt (4) k-tiles = 128 contiguous bytes per weight row (+ 16 B of block scales) per
//     stage, synchronised by cp.async.wait_group + __syncwarp only. (A 32 B-per-row-per-k-tile stream behind a CTA
//     barrier — the prefill schedule — tops out at ~120 GB/s on GB10; full 128 B lines per row keep the LPDDR5X busy.)
//     SMEM rows are 128 B with the 16 B chunk index XOR-swizzled by (row & 7) (ldmatrix + cp.async conflict free).
//     Per k-tile: 1 ldmatrix .x2 / .x4 (B fragments) + kNT ld.shared (B scale words).
//   * activations: the quantized A fragments (4 x 32-bit per m16 tile and term) and A scale words (kMT consecutive
//     slot words per term) are read straight from global memory with ld.global.nc (L1-allocating: the A tile is a few
//     KiB per k-tile and every warp of the SM re-reads it => L1 hits) — no SMEM, no A ring, no barrier.
//   Ring depth: 4 groups (BNW 32) / 3 groups (BNW 64) => 3 / 2 groups (12 / 16 KiB) of weights in flight per CTA.
//   SMEM = 4 warps x stages x 8 kNT x 144 B = 18 KiB (BNW 32) / 27 KiB (BNW 64) static; __launch_bounds__(128, min
//   CTAs) with min CTAs = SMEM residency on 100 KiB / SM (1 KiB reserved per CTA): 5 / 3. static_asserts in the .cu;
//   tests/property/prop_mg_verify_mxf4.cpp re-derives the table.
//
//   CTA ring (BM 64; BM 32 per the table above) — per-warp scalar A loads (kTerms x kMT x 4 ld.global.nc.u32 per
//   k-tile, 4x redundant across the warps: at BM 32 twice the A traffic per weight byte of BM 16) starve the LSU
//   behind the weight stream, so the A tile is staged ONCE per CTA:
//   * one stage = one group of kMgVerifyMxf4CtaGroupKt (2) k-tiles: A E2M1 [BM rows][GKt T 32 B] (the contiguous
//     global row span of the group) + A scale slot blocks [GKt T][64 words] + weights E2M1 [BNW rows][GKt 32 B] +
//     weight scale words [BNW rows][GKt], all via 16 B cp.async.cg (scale words: 4 B cp.async.ca), 16 B chunk c of
//     an SMEM row stored at chunk slot c ^ f(row) (f = row & 7 for >= 8 chunks / row, (row >> 1) & 3 for 4) =>
//     conflict-free cp.async and ldmatrix. A fragments: 1 ldmatrix .x4 per (m16 tile, term, k-tile); A scales: 1
//     ld.shared .v2 / .v4 per (term, k-tile).
//   * kStages (4 for BNW 32, 3 for BNW 64) ring slots, ONE commit group per slot (empty groups on the tail), CTA
//     barrier per group: wait_group kStages - 2 + __syncthreads publishes A (cooperative) and B (per warp) of group
//     g and retires every warp's reads of slot (g - 1) % kStages, which is then refilled with g + kStages - 1.
//   Static SMEM = kStages x GKt x (32 BM T + 256 T + 36 BNW) B (<= 48 KiB) and min CTAs = SMEM residency (1 KiB
//   reserved / CTA), see mg_verify_mxf4_cta_smem_bytes(bnw, bm, terms) / mg_verify_mxf4_cta_min_ctas(bnw, bm, terms):
//       BM BNW T :  stage x stages = SMEM   min CTAs        BM BNW T :  stage x stages = SMEM   min CTAs
//       32  32 1 :   4864 x 4  = 19456 B    5               32  64 1 :   7168 x 3  = 21504 B    4
//       32  32 2 :   7424 x 4  = 29696 B    3               32  64 2 :   9728 x 3  = 29184 B    3
//       64  32 1 :   6912 x 4  = 27648 B    3               64  64 1 :   9216 x 3  = 27648 B    3
//       64  32 2 :  11520 x 4  = 46080 B    2               64  64 2 :  13824 x 3  = 41472 B    2
//
//   rows_padded: the quantizer pads to kMgMxf4RowAlign = 128 >= 64 >= BM, so A rows [0, BM) and the scale slot block
//   [0, 64) always exist (zero-filled beyond R); the grid has ONE M tile (m0 = 0).
//
// -------------------------------------------------------------------------------------------------------------------
// Rollback / configuration (read ONCE at engine init — the launchers NEVER call getenv)
// -------------------------------------------------------------------------------------------------------------------
//   STATOR_NO_MG_VERIFY_MXF4   (kMgNoVerifyMxf4Env): any value but unset / "" / "0" disables the W4A4 verify path
//                               (callers fall back to the W4A16 fused / r16 kernels of mg_decode_fused_mma.hpp).
//   STATOR_MG_VERIFY_MXF4_TERMS (kMgVerifyMxf4TermsEnv): "1" => T = 1, "2" => T = 2, anything else => default 2.

#include "mg_kernels.hpp"
#include "mg_prefill_mxf4.hpp"

#include <cstdint>
#include <cstdlib>

namespace stator::muse_glimmer::kernels {

inline constexpr const char* kMgNoVerifyMxf4Env    = "STATOR_NO_MG_VERIFY_MXF4";     // rollback flag
inline constexpr const char* kMgVerifyMxf4TermsEnv = "STATOR_MG_VERIFY_MXF4_TERMS";  // 1 | 2 (default 2)
inline constexpr uint32_t    kMgVerifyMxf4DefaultTerms = 2;

inline constexpr uint32_t kMgVerifyMxf4MaxRows          = 64;          // R = 1..64 (one M tile)
inline constexpr uint32_t kMgVerifyMxf4Threads          = 128;         // 4 warps along N
inline constexpr uint32_t kMgVerifyMxf4BN               = 32;          // output columns / CTA: linear, qkvg
inline constexpr uint32_t kMgVerifyMxf4GateUpBN         = 16;          // output columns / CTA: gate_up (16 + 16 rows)
inline constexpr uint32_t kMgVerifyMxf4LmBN             = 64;          // vocab columns / CTA: lm_head + argmax
inline constexpr uint32_t kMgVerifyMxf4MaxSegs          = 4;           // q | k | v | gate
inline constexpr uint32_t kMgVerifyMxf4Warps            = 4;           // along N, independent (no CTA barrier)
inline constexpr uint32_t kMgVerifyMxf4GroupKt          = 4;           // k-tiles per weight group: 128 B per row
inline constexpr uint32_t kMgVerifyMxf4SmemPerSm        = 100u * 1024u;  // sm_12x SMEM / SM
inline constexpr uint32_t kMgVerifyMxf4SmemReservedCta  = 1024u;         // driver-reserved SMEM / CTA
inline constexpr uint32_t kMgVerifyMxf4StaticSmemMax    = 48u * 1024u;   // no dynamic-SMEM opt-in needed
inline constexpr uint32_t kMgVerifyMxf4MaxMinCtas       = 8;           // __launch_bounds__ cap (<= 64 regs / thread)
inline constexpr uint32_t kMgVerifyMxf4FinalThreads     = 256;         // argmax final reduce CTA
static_assert(kMgVerifyMxf4MaxRows <= kMgMxf4RowAlign, "rows_padded (multiple of 128) covers the largest BM");
static_assert(kMgVerifyMxf4MaxRows == 4u * kMgMaxRows, "BM 64 = 4 m16 tiles");

// Epilogue / tiling family of a launch.
enum class MgVerifyMxf4Op : uint32_t {
    Store        = 0,  // mg_verify_mxf4_linear                        (BNW 32 weight rows, 32 output columns)
    GateUpSwiglu = 1,  // mg_verify_mxf4_gate_up_swiglu                (BNW 32 = 16 gate + 16 up rows, 16 columns)
    LmHeadArgmax = 2,  // mg_verify_mxf4_lm_head_argmax                (BNW 64 weight rows, 64 vocab columns)
    Qkvg         = 3,  // mg_verify_mxf4_qkvg (Store epilogue + tiles; its own BM 32 schedule)
};

// ---------------------------------------------------------------------------------------------------------------------
// Environment parsing (pure; the getenv wrappers below are the only environment readers — call them ONCE at init)
// ---------------------------------------------------------------------------------------------------------------------
// Rollback-flag value rule: nullptr / "" / "0" => not set (path enabled); anything else => set (path disabled).
constexpr bool mg_verify_mxf4_flag_set(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}
// Terms value rule: exactly "1" => 1, exactly "2" => 2, anything else (nullptr, "", "3", "1x", ...) => 2.
constexpr uint32_t mg_verify_mxf4_parse_terms(const char* v) noexcept {
    if (v != nullptr && v[0] == '1' && v[1] == '\0') return 1u;
    if (v != nullptr && v[0] == '2' && v[1] == '\0') return 2u;
    return kMgVerifyMxf4DefaultTerms;
}
inline bool mg_verify_mxf4_enabled() noexcept { return !mg_verify_mxf4_flag_set(std::getenv(kMgNoVerifyMxf4Env)); }
inline uint32_t mg_verify_mxf4_terms_from_env() noexcept {
    return mg_verify_mxf4_parse_terms(std::getenv(kMgVerifyMxf4TermsEnv));
}

// ---------------------------------------------------------------------------------------------------------------------
// Tiling / occupancy arithmetic (pure; the .cu static_asserts its kernels against these)
// ---------------------------------------------------------------------------------------------------------------------
// M tile for R rows: 16 (R <= 16), 32 (R <= 32), 64 (R <= 64); 0 = not a verify size (R == 0 or R > 64).
constexpr uint32_t mg_verify_mxf4_bm(uint32_t rows) noexcept {
    return (rows == 0u || rows > kMgVerifyMxf4MaxRows) ? 0u : (rows <= 16u ? 16u : (rows <= 32u ? 32u : 64u));
}
// Weight rows staged per CTA (BNW): 32 for linear / qkvg / gate_up (16 gate + 16 up rows), 64 for lm_head.
constexpr uint32_t mg_verify_mxf4_bnw(MgVerifyMxf4Op op) noexcept {
    return op == MgVerifyMxf4Op::LmHeadArgmax ? 2u * kMgVerifyMxf4BN : kMgVerifyMxf4BN;
}
// Output columns per CTA: 32 for linear / qkvg, 16 for gate_up, 64 for lm_head.
constexpr uint32_t mg_verify_mxf4_out_cols(MgVerifyMxf4Op op) noexcept {
    return op == MgVerifyMxf4Op::LmHeadArgmax   ? kMgVerifyMxf4LmBN
           : op == MgVerifyMxf4Op::GateUpSwiglu ? kMgVerifyMxf4GateUpBN
                                                : kMgVerifyMxf4BN;
}
static_assert(mg_verify_mxf4_bnw(MgVerifyMxf4Op::LmHeadArgmax) == kMgVerifyMxf4LmBN &&
                  mg_verify_mxf4_out_cols(MgVerifyMxf4Op::LmHeadArgmax) == kMgVerifyMxf4LmBN,
              "lm_head: BNW == vocab columns == 64");
static_assert(mg_verify_mxf4_bnw(MgVerifyMxf4Op::Store) == 32u && mg_verify_mxf4_bnw(MgVerifyMxf4Op::Qkvg) == 32u &&
                  mg_verify_mxf4_out_cols(MgVerifyMxf4Op::Store) == 32u &&
                  mg_verify_mxf4_out_cols(MgVerifyMxf4Op::Qkvg) == 32u,
              "linear / qkvg: BNW == output columns == 32");
static_assert(mg_verify_mxf4_bnw(MgVerifyMxf4Op::GateUpSwiglu) == 32u &&
                  mg_verify_mxf4_out_cols(MgVerifyMxf4Op::GateUpSwiglu) == kMgVerifyMxf4GateUpBN &&
                  2u * kMgVerifyMxf4GateUpBN == mg_verify_mxf4_bnw(MgVerifyMxf4Op::GateUpSwiglu),
              "gate_up: BNW 32 = 16 gate + 16 up weight rows of 16 output columns");
// Weight rows streamed by ONE warp (8 kNT) and the bytes of one per-warp ring stage: E2M1 [rows][128 B] (4 k-tiles)
// + UE4M3 block-scale words [rows][4 words].
constexpr uint32_t mg_verify_mxf4_warp_rows(uint32_t bnw) noexcept { return bnw / kMgVerifyMxf4Warps; }
constexpr uint32_t mg_verify_mxf4_warp_stage_bytes(uint32_t bnw) noexcept {
    return mg_verify_mxf4_warp_rows(bnw) * kMgVerifyMxf4GroupKt * (32u + 4u);
}
// Ring depth (groups): 4 for BNW 32, 3 for BNW 64.
constexpr uint32_t mg_verify_mxf4_stages(uint32_t bnw) noexcept { return bnw <= 32u ? 4u : 3u; }
// Static SMEM of a BM 16 / 32 CTA (4 private warp rings).
constexpr uint32_t mg_verify_mxf4_smem_bytes(uint32_t bnw) noexcept {
    return kMgVerifyMxf4Warps * mg_verify_mxf4_stages(bnw) * mg_verify_mxf4_warp_stage_bytes(bnw);
}
// __launch_bounds__ minBlocksPerMultiprocessor for a static SMEM size: residency on 100 KiB / SM (1 KiB reserved /
// CTA), clamped to [1, 8].
constexpr uint32_t mg_verify_mxf4_min_ctas_for_smem(uint32_t smem) noexcept {
    const uint32_t by_smem = kMgVerifyMxf4SmemPerSm / (smem + kMgVerifyMxf4SmemReservedCta);
    const uint32_t r       = by_smem < kMgVerifyMxf4MaxMinCtas ? by_smem : kMgVerifyMxf4MaxMinCtas;
    return r < 1u ? 1u : r;
}
// min CTAs of a BM 16 / 32 (warp ring) kernel.
constexpr uint32_t mg_verify_mxf4_min_ctas(uint32_t bnw) noexcept {
    return mg_verify_mxf4_min_ctas_for_smem(mg_verify_mxf4_smem_bytes(bnw));
}

// CTA ring (A staged once per CTA; BM 32 / 64). Wave G9c: default kMgVerifyMxf4CtaGroupKt = 4 (128 B/row per stage,
// matching the warp ring's full DRAM line width; clamped to 2 when 2 stages of GKt=4 exceed 48 KiB or 2 CTAs/SM),
// 3 stages requested (clamped to 2 when 3 stages exceed 48 KiB or 2 CTAs/SM).
inline constexpr uint32_t kMgVerifyMxf4CtaGroupKt = 4;  // requested k-tiles per CTA-ring stage (128 B per weight row)
inline constexpr uint32_t kMgVerifyMxf4CtaStages  = 3;  // requested ring depth (stages), clamped per tile to >= 2
constexpr bool mg_verify_mxf4_cta_fits(uint32_t bytes) noexcept {
    return bytes <= kMgVerifyMxf4StaticSmemMax &&
           kMgVerifyMxf4SmemPerSm / (bytes + kMgVerifyMxf4SmemReservedCta) >= 2u;
}
constexpr uint32_t mg_verify_mxf4_cta_gkt(uint32_t bnw, uint32_t bm, uint32_t terms) noexcept {
    const uint32_t per_kt = 32u * bm * terms + 256u * terms + 36u * bnw;
    return mg_verify_mxf4_cta_fits(2u * kMgVerifyMxf4CtaGroupKt * per_kt) ? kMgVerifyMxf4CtaGroupKt : 2u;
}
constexpr uint32_t mg_verify_mxf4_cta_stage_bytes(uint32_t bnw, uint32_t bm, uint32_t terms) noexcept {
    return mg_verify_mxf4_cta_gkt(bnw, bm, terms) * (32u * bm * terms + 256u * terms + 36u * bnw);
}
// Ring depth (stages), clamped per tile so static SMEM <= 48 KiB and >= 2 CTAs/SM.
constexpr uint32_t mg_verify_mxf4_cta_stages(uint32_t bnw, uint32_t bm = 32u, uint32_t terms = 1u) noexcept {
    const uint32_t sb = mg_verify_mxf4_cta_stage_bytes(bnw, bm, terms);
    uint32_t       s  = kMgVerifyMxf4CtaStages;
    while (s > 2u && !mg_verify_mxf4_cta_fits(s * sb)) --s;
    return s;
}
// CTA-ring groups for k: ceil((k / 64) / GKt).
constexpr uint32_t mg_verify_mxf4_cta_groups(uint32_t k) noexcept {
    return (k / kMgMxf4KAlign + kMgVerifyMxf4CtaGroupKt - 1u) / kMgVerifyMxf4CtaGroupKt;
}
// Static SMEM / min CTAs of a CTA-ring kernel (bnw, bm, terms).
constexpr uint32_t mg_verify_mxf4_cta_smem_bytes(uint32_t bnw, uint32_t bm, uint32_t terms) noexcept {
    return mg_verify_mxf4_cta_stages(bnw, bm, terms) * mg_verify_mxf4_cta_stage_bytes(bnw, bm, terms);
}
constexpr uint32_t mg_verify_mxf4_cta_min_ctas(uint32_t bnw, uint32_t bm, uint32_t terms) noexcept {
    return mg_verify_mxf4_min_ctas_for_smem(mg_verify_mxf4_cta_smem_bytes(bnw, bm, terms));
}

// Main-loop schedule of the kernel serving (op, bm, terms): true => CTA ring, false => warp ring. BM 16 => warp ring,
// BM 64 => CTA ring; BM 32 => CTA ring iff bit (2 op + terms - 1) of kMgVerifyMxf4Bm32CtaMask is set (Wave G9c default
// 0xFF: every BM 32 op on the 128 B/row CTA ring — measured GB10 T1 R 32: mlp_down 223-231 GB/s, gate_up 215 GB/s,
// o_proj 214 GB/s, lm_head 202 GB/s, qkvg 195-209 GB/s). mg_verify_mxf4.cu's MGV_BM32_CTA overrides the mask for Spark
// A/B bisects (-DMGV_BM32_CTA=0x00 == every BM 32 op on the warp ring, 0x0F == Wave G8b); the .cu pins it to 0xFF.
inline constexpr uint32_t kMgVerifyMxf4Bm32CtaMask = 0xFFu;
constexpr bool mg_verify_mxf4_cta_ring_mask(uint32_t mask, MgVerifyMxf4Op op, uint32_t bm, uint32_t terms) noexcept {
    if (bm <= 16u) return false;
    if (bm > 32u) return true;
    const uint32_t bit = 2u * static_cast<uint32_t>(op) + (terms == 1u ? 0u : 1u);
    return bit < 32u && ((mask >> bit) & 1u) != 0u;
}
constexpr bool mg_verify_mxf4_cta_ring(MgVerifyMxf4Op op, uint32_t bm, uint32_t terms) noexcept {
    return mg_verify_mxf4_cta_ring_mask(kMgVerifyMxf4Bm32CtaMask, op, bm, terms);
}
// Static SMEM / min CTAs of the kernel serving (op, bm, terms).
constexpr uint32_t mg_verify_mxf4_smem_bytes(MgVerifyMxf4Op op, uint32_t bm, uint32_t terms) noexcept {
    return mg_verify_mxf4_cta_ring(op, bm, terms) ? mg_verify_mxf4_cta_smem_bytes(mg_verify_mxf4_bnw(op), bm, terms)
                                                  : mg_verify_mxf4_smem_bytes(mg_verify_mxf4_bnw(op));
}
constexpr uint32_t mg_verify_mxf4_min_ctas(MgVerifyMxf4Op op, uint32_t bm, uint32_t terms) noexcept {
    return mg_verify_mxf4_min_ctas_for_smem(mg_verify_mxf4_smem_bytes(op, bm, terms));
}
// Default BM 32 routing (Wave G8b): linear + gate_up on the CTA ring, lm_head + qkvg on the warp ring.
static_assert(mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::Store, 32u, 1u) &&
                  mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::Store, 32u, 2u) &&
                  mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::GateUpSwiglu, 32u, 1u) &&
                  mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::GateUpSwiglu, 32u, 2u) &&
                  !mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::LmHeadArgmax, 32u, 1u) &&
                  !mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::LmHeadArgmax, 32u, 2u) &&
                  !mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::Qkvg, 32u, 1u) &&
                  !mg_verify_mxf4_cta_ring(MgVerifyMxf4Op::Qkvg, 32u, 2u),
              "BM 32 routing == kMgVerifyMxf4Bm32CtaMask 0x0F");
// gate_up at BM 32 == the o_proj / mlp_down CTA-ring tile: 19456 B / 5 CTAs (T 1), 29696 B / 3 CTAs (T 2).
static_assert(mg_verify_mxf4_smem_bytes(MgVerifyMxf4Op::GateUpSwiglu, 32u, 1u) == 19456u &&
                  mg_verify_mxf4_min_ctas(MgVerifyMxf4Op::GateUpSwiglu, 32u, 1u) == 5u &&
                  mg_verify_mxf4_smem_bytes(MgVerifyMxf4Op::GateUpSwiglu, 32u, 2u) == 29696u &&
                  mg_verify_mxf4_min_ctas(MgVerifyMxf4Op::GateUpSwiglu, 32u, 2u) == 3u &&
                  mg_verify_mxf4_smem_bytes(MgVerifyMxf4Op::GateUpSwiglu, 32u, 1u) ==
                      mg_verify_mxf4_smem_bytes(MgVerifyMxf4Op::Store, 32u, 1u),
              "gate_up BM 32 CTA-ring residency");
// Weight groups (ring iterations) for k: ceil((k / 64) / 4); the last group is partial when (k / 64) % 4 != 0.
constexpr uint32_t mg_verify_mxf4_groups(uint32_t k) noexcept {
    return (k / kMgMxf4KAlign + kMgVerifyMxf4GroupKt - 1u) / kMgVerifyMxf4GroupKt;
}
// CTAs covering n output columns of one weight / segment.
constexpr uint32_t mg_verify_mxf4_ctas(uint32_t n, MgVerifyMxf4Op op) noexcept {
    const uint32_t bn = mg_verify_mxf4_out_cols(op);
    return (n + bn - 1u) / bn;
}
// qkvg grid: segments laid out back to back (CTA ranges [cta_begin(s), cta_begin(s + 1))), each segment ceil(n / 32).
constexpr uint32_t mg_verify_mxf4_qkvg_ctas(uint32_t nq, uint32_t nk, uint32_t nv, uint32_t ng) noexcept {
    return mg_verify_mxf4_ctas(nq, MgVerifyMxf4Op::Qkvg) + mg_verify_mxf4_ctas(nk, MgVerifyMxf4Op::Qkvg) +
           mg_verify_mxf4_ctas(nv, MgVerifyMxf4Op::Qkvg) + mg_verify_mxf4_ctas(ng, MgVerifyMxf4Op::Qkvg);
}
// lm_head argmax partials: [rows][ctas] F32 value bits + [rows][ctas] I32 local ids.
constexpr uint64_t mg_verify_mxf4_lm_head_workspace_bytes(uint32_t n, uint32_t rows = kMgVerifyMxf4MaxRows) noexcept {
    return 8ull * rows * mg_verify_mxf4_ctas(n, MgVerifyMxf4Op::LmHeadArgmax);
}

// Argmax order on FP32 bits (== the device code): key larger wins, equal keys -> lower id; NaN never enters.
constexpr bool mg_verify_mxf4_is_nan_bits(uint32_t b) noexcept { return (b & 0x7FFFFFFFu) > 0x7F800000u; }
constexpr int32_t mg_verify_mxf4_argmax_key(uint32_t b) noexcept {
    return (b & 0x80000000u) != 0u ? -int32_t(b & 0x7FFFFFFFu) : int32_t(b);
}
// True iff candidate (vb, ib) beats the incumbent (va, ia).
constexpr bool mg_verify_mxf4_argmax_better(uint32_t vb, int32_t ib, uint32_t va, int32_t ia) noexcept {
    const int32_t kb = mg_verify_mxf4_argmax_key(vb), ka = mg_verify_mxf4_argmax_key(va);
    return kb > ka || (kb == ka && ib < ia);
}

// ---------------------------------------------------------------------------------------------------------------------
// Predicates (host)
// ---------------------------------------------------------------------------------------------------------------------
// rows 1..64, terms 1 | 2 and the prefill MXF4 weight requirements (64 <= k <= kMgMxf4MaxK, k % 64 == 0, w.w 16 B /
// s_block 4 B aligned, n >= 1). (Plus the documented UE4M3 block-scale precondition of mg_prefill_mxf4.hpp.)
inline bool mg_verify_mxf4_eligible(uint32_t rows, uint32_t terms, const MgNvfp4Weight& w) noexcept {
    return rows >= 1u && rows <= kMgVerifyMxf4MaxRows && (terms == 1u || terms == 2u) &&
           mg_nvfp4_prefill_mxf4_eligible(w);
}

// ---------------------------------------------------------------------------------------------------------------------
// Launchers (CUDA-Graph capture safe: no allocation, no sync, no getenv, no host read of device memory; arguments are
// validated on the host BEFORE any launch — a rejected call enqueues NOTHING. a.layout.rows == 0 => Ok no-op.)
// Common errors:
//   InvalidArgument: null pointers, a.layout inconsistent (not produced by the mg_prefill_mxf4 quantizers),
//                    a.layout.rows > 64, w.k != a.layout.k, misaligned / overlapping outputs, ldo < n.
//   Unsupported    : weight not MXF4-eligible (mg_nvfp4_prefill_mxf4_eligible), out dtype not BF16 / F32,
//                    device < sm_120.
// ---------------------------------------------------------------------------------------------------------------------
// out[r * ldo + n] = w.scalar_scale * (x_hat[r] . Wq[n]) for r < R, n < w.n (ldo == 0 => w.n; columns [w.n, ldo)
// untouched). BF16 or F32. == mg_nvfp4_prefill_mxf4_gemm(stream, a, w, out, out_dtype, ldo), BITWISE. ONE launch.
Status mg_verify_mxf4_linear(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w, void* out,
                             DType out_dtype, uint32_t ldo = 0);

// q / k / v / g = x_hat @ w.^T (BF16, dense rows: ld = that weight's n) from ONE quantized activation in ONE launch.
// The four weights may have any n >= 1 (segment s owns CTAs [cta_begin(s), cta_begin(s) + ceil(n_s / 32))) but must
// share k == a.layout.k; scalar scales may differ. Outputs must not overlap each other, the scratch or the weights.
// == 4 x mg_nvfp4_prefill_mxf4_gemm(a, w., BF16), BITWISE.
Status mg_verify_mxf4_qkvg(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& wq, const MgNvfp4Weight& wk,
                           const MgNvfp4Weight& wv, const MgNvfp4Weight& wg, uint16_t* q_out_bf16,
                           uint16_t* k_out_bf16, uint16_t* v_out_bf16, uint16_t* g_out_bf16);

// out[r * ldo + n] = swiglu(bf16(y_gate[r, n]), bf16(y_up[r, n])) (see the bit contract), BF16. Requires
// w_gate.n == w_up.n, w_gate.k == w_up.k == a.layout.k. ldo == 0 => w_gate.n. ONE launch; no gate / up round trip.
// == prefill_gemm(w_gate, BF16) -> prefill_gemm(w_up, BF16) -> mg_swiglu_exact, BITWISE.
Status mg_verify_mxf4_gate_up_swiglu(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w_gate,
                                     const MgNvfp4Weight& w_up, uint16_t* out_bf16, uint32_t ldo = 0);

// Greedy fused lm_head: out_ids_i32[r] = vocab_offset + argmax_v y[r, v] (y = the F32 logits prefill_gemm(w, F32)
// would write; vocab_local = w.n, any value — partial last CTA guarded), out_vals_f32[r] = that y (bits; optional,
// nullptr => not written). TWO launches (fused GEMM + per-CTA argmax, final per-row reduce). workspace >=
// mg_verify_mxf4_lm_head_workspace_bytes(w.n, R) bytes, 4-byte aligned, owned by this call until it completes on
// `stream`. vocab_offset >= 0 and vocab_offset + w.n <= INT32_MAX. T = 0 greedy only (the softcap is strictly
// monotonic => argmax on raw logits == argmax on softcapped logits). TP = 2: each rank passes its shard + offset.
// == mg_argmax_exact(prefill_gemm(w, F32), F32, ids, vals, R, w.n, vocab_offset) — ids and value bits.
Status mg_verify_mxf4_lm_head_argmax(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w,
                                     int32_t* out_ids_i32, float* out_vals_f32, int32_t vocab_offset, void* workspace,
                                     uint64_t workspace_bytes);

// ---------------------------------------------------------------------------------------------------------------------
// Test / diagnostics hooks
// ---------------------------------------------------------------------------------------------------------------------
// Resource audit over every DISTINCT kernel instantiated in mg_verify_mxf4.cu (cudaFuncGetAttributes): linear 3 BM x
// 2 T x 2 out dtypes + gate_up 3 x 2 (BNW 32 like linear, but its own SwiGLU epilogue => distinct) + lm_head 3 x 2 +
// qkvg shares linear's BF16 kernels at every BM (BM 32 CTA ring too under Wave G9c 0xFF) + 1 final reduce = 25.
// max localSizeBytes (must be 0), max numRegs, max static SMEM bytes, number of kernels inspected. Any pointer may be
// null.
inline constexpr uint32_t kMgVerifyMxf4NumKernels = 25;
Status mg_verify_mxf4_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels,
                                            uint32_t* max_static_smem = nullptr);

// Occupancy of the kernel a launch of (op, rows, terms) would use (F32 out for Store when f32_out; Qkvg: the
// mg_verify_mxf4_qkvg kernel): CTAs / SM from cudaOccupancyMaxActiveBlocksPerMultiprocessor, registers / thread,
// static SMEM bytes. Diagnostics / benches.
Status mg_verify_mxf4_occupancy_for_test(MgVerifyMxf4Op op, uint32_t rows, uint32_t terms, bool f32_out,
                                         uint32_t* ctas_per_sm, uint32_t* regs, uint32_t* static_smem);

}  // namespace stator::muse_glimmer::kernels
