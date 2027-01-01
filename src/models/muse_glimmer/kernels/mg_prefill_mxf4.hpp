#pragma once

// src/models/muse_glimmer/kernels/mg_prefill_mxf4.hpp — Muse-Glimmer-1.5 native SM121 (`sm_121a`) NVFP4 x NVFP4 (W4A4)
// dense PREFILL GEMM on the block-scaled FP4 tensor cores, adapted to MgNvfp4Weight (ModelOpt NVFP4_G16, raw bytes).
//
// PURE C++20 header (ZERO <cuda_runtime.h> / <cublasLt.h>): host-only C++ tests and mg_graph.cpp can include it.
// Implemented by mg_prefill_mxf4.cu. Every __global__ kernel carries the `mg_` prefix (scripts/check_kernel_prefixes.sh).
//
// -------------------------------------------------------------------------------------------------------------------
// Kernels (NO tcgen05 / TMEM anywhere: warp-level mma.sync + cp.async + ldmatrix only; device code is compiled for
// __CUDA_ARCH__ >= 1200 (sm_120a / sm_121a), other archs trap and the host gate (CC >= 12.0) never launches them)
// -------------------------------------------------------------------------------------------------------------------
//   (A) mg_nvfp4_prefill_mxf4_quant_rows -> mg_nvfp4_mxf4_quant_kernel<T, threads, blocks/thread>: ONE CTA per padded
//       row, ONE DRAM read of the BF16 row (register resident: K <= kMgMxf4MaxRegK = 512 threads x 3 blocks x 16;
//       kMgMxf4MaxRegK < K <= kMgMxf4MaxK => mg_nvfp4_mxf4_quant_wide_kernel<T>: 256 threads loop over the row, max
//       pass + quantization pass re-reading the row from L2 — e.g. the DFlash-2 drafter fc, K = 5 x 6656 = 33280;
//       bitwise the same scratch as the register-resident variants would produce), then
//       T (= 1 | 2) residual E2M1 + UE4M3 block-16 terms:
//         amax   = max_k |x[k]|                     (integer max of the |x| bit patterns: ftz-immune; Inf / NaN => Inf)
//         s_row  = 2^e, e = max(-126, ceil(log2(amax)) - 10)   (amax / s_row in (512, 1024] unless clamped; 0 for an
//                                                               all-zero row, qNaN for a row holding a non-finite x)
//         r_0    = x * (1 / s_row)                  (power-of-2 scaling: exact unless the product underflows)
//         s_t    = ue4m3_ceil(max_16 |r_t| / 6)     (normal UE4M3 code 8..126, clamped to [2^-6, 448]; 0 iff the
//                                                     residual block is all zero)
//         q_t    = cvt.rn.satfinite.e2m1(r_t / s_t) (div.rn.f32: correctly rounded quotient)
//         r_{t+1}= r_t - q_t * s_t                  (fma.rn.f32 on the hardware-decoded E2M1 value: exact)
//       => x ~= s_row * sum_t q_t * s_t, |x - x_hat| <= s_row * s_{T-1} (1 + 2^-20) per element (+ s_row * 2^-149 for
//       underflowed elements). T = 1 is the fast path; T = 2 adds an exact-FMA residual term (~10x lower error).
//       Padded rows rows .. rows_padded - 1 are written as exact zeros (q = 0, scale code 0, s_row = 0).
//       The result is a reusable MgMxf4Rows view: quantize x ONCE and feed it to every projection that consumes the
//       same activations (q / k / v / gate_proj on input_layernorm(h); mlp gate_proj / up_proj on
//       pre_feedforward_layernorm(h)).
//   (B) mg_nvfp4_prefill_mxf4_gemm -> mg_nvfp4_mxf4_gemm_kernel<tile cfg, T, F32 out>: warp-level
//         mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
//       with cp.async.cg 16 B (+ cp.async.ca 4 B weight block scales) into a 4-stage (BM 128, T 1) / 3-stage (else)
//       SMEM ring, ldmatrix.x4 fragment loads (32 B operand rows, 16 B halves XOR-swizzled by bit 2 of the row: bank
//       conflict free, zero padding) and grouped CTA rasterization (8 M tiles sweep the N tiles together for L2 reuse).
//       The raw MgNvfp4Weight rows (32 B E2M1 + 4 E4M3 bytes per 64-wide k-tile) ARE the B operand (no conversion,
//       block scales applied by the tensor core). Per k-tile the B fragments / scales are loaded once and reused by all
//       m16 tiles and both activation terms:
//         acc[r, n] = sum_kt sum_t mxf4nvf4(q_t, s_t ; w, s_block)          (k-tile ascending, term 0 then term 1)
//         y[r, n]   = mul.rn(mul.rn(acc, s_row[r]), w.scalar_scale)        (acc * s_row exact: power of 2)
//         out[r * ldo + n] = y (DType::F32) or bf16_rne(y) (DType::BF16; NaN stays NaN, quietened)
//       Tile configs (BN = 128 weight rows per CTA):
//         0 = BM 128: 2 x 4 warps of 64 x 32, 256 threads, >= 2 CTAs / SM
//         1 = BM  64: 2 x 4 warps of 32 x 32, 256 threads, >= 2 CTAs / SM
//         2 = BM  32: 1 x 4 warps of 32 x 32, 128 threads, >= 4 CTAs / SM (small grids)
//       All tile configs produce BITWISE identical outputs (same per-element MMA chain), and output row r depends only
//       on activation row r (row-prefix invariant: an M-row call == the first rows of a larger call, bitwise).
//       Auto selection: occupancy-aware makespan model (cudaOccupancyMaxActiveBlocksPerMultiprocessor, cached per
//       device), calibrated on GB10 like qw4_nvfp4_dense_mma_v23.
//   (A') Fused norm + quantizer (ONE launch, the normalised BF16 activation never round-trips DRAM unless asked for):
//       mg_rmsnorm_mxf4_quant_rows -> mg_nvfp4_mxf4_norm_quant_kernel<T, blocks/thread> and
//       mg_post_norm_res_add_norm_mxf4_quant_rows -> mg_nvfp4_mxf4_res_norm_quant_kernel<T, blocks/thread>: 256 threads
//       per padded row, the row staged in SMEM as FP32, the RMS sum of squares in EXACTLY the order of mg_exact.cu
//       (thread t: i = t, t + 256, ... fma.rn; warp xor butterfly 16 .. 1 add.rn; 8 warp partials summed in order;
//       inv = div.rn(1, sqrt.rn(add.rn(div.rn(ss, dim), eps)))), the normalised value rounded to BF16 (RNE) and then
//       quantized by the SAME per-block code as (A). => BITWISE identical to the unfused mg_rmsnorm_exact /
//       mg_centered_rmsnorm_exact / mg_centered_rmsnorm_res_add_exact launch followed by
//       mg_nvfp4_prefill_mxf4_quant_rows (scratch, h_inout and the optional BF16 x copy).
//   (A'') Fused elementwise gate + quantizer (ONE launch; the gated BF16 activation never round-trips DRAM unless asked):
//       mg_swiglu_mxf4_quant_rows / mg_attn_gate_mxf4_quant_rows -> mg_nvfp4_mxf4_glu_quant_kernel<op, T, threads,
//       blocks/thread> (the SAME 5 register-resident (threads, blocks/thread) variants as (A), k <= kMgMxf4MaxRegK:
//       TP=2 I_local 9984, TP=1 I 19968, QD_local 2048, TP=1 QD 4096). Per element, EXACTLY mg_exact.cu:
//         sig(g)  = div.rn(1, add.rn(1, expf(-g)))   (libdevice __nv_expf == what the strict TU's expf lowers to)
//         swiglu  = bf16_rne(mul.rn(mul.rn(g, sig(g)), u))      attn_gate = bf16_rne(mul.rn(attn, sig(g)))
//       then the per-row amax / s_row / per-block code of (A) on the BF16 bits held in registers (ONE DRAM read of
//       both inputs). => BITWISE == mg_swiglu_exact / mg_attn_gate_exact followed by mg_nvfp4_prefill_mxf4_quant_rows
//       (scratch incl. padded rows, and the optional BF16 copy). In-place use (bf16_out == gate / up / attn / g, as
//       the unfused graph does) is supported: every element is read before it is written by the same thread.
//   (C) mg_nvfp4_prefill_cublaslt_cached: exact NVFP4 -> BF16 weight dequant tile + cuBLASLt BF16 x BF16 -> FP32
//       matmul (alpha = scalar_scale) — the SAME math as mg_nvfp4_gemm_prefill (mg_mma.cu), but the matmul descriptors,
//       layouts and heuristic algo are cached per (handle, device, shape, ld, dtype, alignment, workspace) in a
//       mutex-guarded LRU (256 plans): cublasLtMatmulAlgoGetHeuristic runs ONLY on a cache miss, so repeated prefill
//       chunks pay zero heuristic overhead. Use it for every shape / alignment the MXF4 path declines.
//
// -------------------------------------------------------------------------------------------------------------------
// Numerics / compilation
// -------------------------------------------------------------------------------------------------------------------
//   W4A4 prefill is an APPROXIMATION of the W4A16 contract (activations are quantized to NVFP4): it is
//   tolerance-checked against mg_nvfp4_gemv_exact (T = 1: rel-Frobenius <= 0.20, T = 2: <= 0.05 on Gaussian data),
//   never bitwise. Decode / verify (G0 / G1) must keep using mg_nvfp4_gemv_exact / mg_nvfp4_w4a16_r16_mma.
//   Every value-defining FP operation (row max, scale selection, quotient, residual, epilogue) is an integer bit
//   operation or explicit non-ftz PTX (mul.rn / div.rn / fma.rn .f32), so the outputs are BITWISE identical with or
//   without --use_fast_math / -ftz. The TU name `mg_prefill_mxf4.cu` does NOT match `(_mma|_prefill|_screen)$`, so
//   CudaBlackwell.cmake compiles it IEEE-strict (--ftz=false --prec-div=true --prec-sqrt=true). RECOMMENDATION: keep
//   it strict (nothing here is transcendental; fast math would buy nothing and the code is flag-independent anyway).
//
//   Weight precondition (NOT checked on the device): s_block bytes are read by the tensor core as UE4M3, so every
//   block scale must be a non-negative, non-NaN E4M3 code 0x00..0x7E (ModelOpt `weight_scale` always is). Negative
//   (sign bit set) or NaN (0x7F / 0xFF) scales are only supported by the exact GEMV / cuBLASLt paths.
//   A non-finite activation row (any +-Inf / NaN element) produces an all-NaN output row (other rows unaffected).
//
// -------------------------------------------------------------------------------------------------------------------
// Rollback
// -------------------------------------------------------------------------------------------------------------------
//   STATOR_NO_MG_MXF4_PREFILL (kMgNoMxf4PrefillEnv): any value but unset / "" / "0" disables. The launchers NEVER read
//   the environment (no getenv in the hot path): callers latch mg_nvfp4_prefill_mxf4_enabled() ONCE at engine init
//   and route to mg_nvfp4_gemm_prefill / mg_nvfp4_prefill_cublaslt_cached when it is false.
//   STATOR_NO_MG_PREFILL_FUSED_QUANT (kMgNoPrefillFusedQuantEnv): same rule; callers latch
//   mg_prefill_fused_quant_enabled() ONCE and use the unfused norm launch + mg_nvfp4_prefill_mxf4_quant_rows instead
//   of (A') when it is false (bitwise the same results — the flag only exists to isolate the fused kernels).
//
// -------------------------------------------------------------------------------------------------------------------
// Scratch layout (one device buffer, 16 B aligned; mg_nvfp4_prefill_mxf4_layout(rows, k, T))
// -------------------------------------------------------------------------------------------------------------------
//   q  : U8  [rows_padded][q_row_bytes]   packed E2M1 (low nibble = even k), TERM-INTERLEAVED per k-tile:
//                                         (row, kt, t) at row * q_row_bytes + (kt * T + t) * 32; q_row_bytes =
//                                         T * k / 2, rounded up to an ODD multiple of 128 B when >= 512 B (no
//                                         power-of-2 row stride => no L2-set / DRAM-channel aliasing)
//   s  : U32 [k / 64][T][rows_padded]     UE4M3 block scales, k-tile-major: byte j of the word of (kt, t, r) is the
//                                         scale of block 4 kt + j of row r; row r lives at word
//                                         mg_mxf4_scale_slot(r) (64-row blocks; the 4 m16 rows one MMA lane covers are
//                                         4 consecutive words => one conflict-free ld.shared.v4)
//   rs : F32 [rows_padded]                s_row
//   rows_padded = round_up(rows, kMgMxf4RowAlign = 128) (largest BM).

#include "mg_kernels.hpp"

#include <cstdint>

namespace stator::muse_glimmer::kernels {

inline constexpr const char* kMgNoMxf4PrefillEnv = "STATOR_NO_MG_MXF4_PREFILL";  // rollback flag
inline constexpr const char* kMgNoPrefillFusedQuantEnv = "STATOR_NO_MG_PREFILL_FUSED_QUANT";  // rollback flag of (A')
inline constexpr uint32_t    kMgMxf4DefaultTerms = 2;      // T = 2: exact-FMA residual term (high accuracy)
inline constexpr uint32_t    kMgMxf4MaxTerms     = 2;
inline constexpr uint32_t    kMgMxf4NumTileCfgs  = 3;      // BM 128 | 64 | 32
inline constexpr uint32_t    kMgMxf4RowAlign     = 128;    // rows_padded multiple (largest BM)
inline constexpr uint32_t    kMgMxf4PadRowsPerCta = 32;    // padded rows zero-filled per extra quantizer CTA
inline constexpr uint32_t    kMgMxf4KAlign       = 64;     // k % 64 == 0 (one m16n8k64 k-tile)
inline constexpr uint32_t    kMgMxf4MaxRegK      = 24576;  // register-resident 1-pass quantizer: 512 thr x 3 x 16
inline constexpr uint32_t    kMgMxf4MaxK         = 49152;  // looping (L2 re-read) quantizer beyond kMgMxf4MaxRegK
inline constexpr uint32_t    kMgMxf4BN           = 128;    // weight rows per CTA
inline constexpr uint32_t    kMgMxf4NormThreads  = 256;    // fused norm + quant CTA (== mg_exact.cu norm order)
inline constexpr uint32_t    kMgMxf4MaxNormK     = 8192;   // fused norm + quant row limit (== kMgMaxNormDim)
static_assert(kMgMxf4MaxRegK >= kMgInterSize, "TP=1 down_proj (K = 19968) must use the 1-pass quantizer");
static_assert(kMgMxf4MaxK >= 5u * kMgHiddenSize, "DFlash-2 drafter fc (K = 5 x 6656 = 33280) must be MXF4-eligible");
static_assert(kMgMxf4MaxK % kMgMxf4KAlign == 0u && kMgMxf4MaxRegK % kMgMxf4KAlign == 0u, "k-tile multiples");
static_assert(kMgMxf4MaxNormK == kMgMaxNormDim && kMgMxf4MaxNormK <= kMgMxf4MaxRegK, "fused norm row limit");

// ---------------------------------------------------------------------------------------------------------------------
// Scratch layout (pure arithmetic; tests decode the quantized activations with it)
// ---------------------------------------------------------------------------------------------------------------------
struct MgMxf4Layout {
    uint32_t rows         = 0;
    uint32_t rows_padded  = 0;
    uint32_t k            = 0;
    uint32_t nkt          = 0;  // k / 64
    uint32_t terms        = 0;  // 1 | 2 (the layout depends on T)
    uint32_t q_row_bytes  = 0;  // E2M1 row stride (see mg_mxf4_q_row_bytes)
    uint64_t q_off        = 0;  // E2M1 [rows_padded][q_row_bytes]
    uint64_t s_off        = 0;  // U32 [nkt][T][rows_padded] (slot-permuted rows)
    uint64_t s_kt_bytes   = 0;  // T * rows_padded * 4
    uint64_t s_term_bytes = 0;  // rows_padded * 4
    uint64_t r_off        = 0;  // F32 [rows_padded]
    uint64_t total        = 0;  // bytes
};

constexpr uint64_t mg_mxf4_align256(uint64_t v) noexcept { return (v + 255u) & ~uint64_t(255u); }

// Word index of row r inside one (k-tile, term) scale plane: 64-row blocks; within a block row j = 16 mt + 8 h + g
// (g < 8, h < 2, mt < 4) -> (2 g + h) * 4 + mt. A bijection on every 64-row block.
constexpr uint32_t mg_mxf4_scale_slot(uint32_t r) noexcept {
    return (r & ~63u) | ((((r & 7u) << 1) | ((r >> 3) & 1u)) << 2) | ((r >> 4) & 3u);
}

// E2M1 row stride for T terms: raw = T * k / 2; rows >= 512 B are rounded up to an ODD multiple of 128 B.
constexpr uint32_t mg_mxf4_q_row_bytes(uint32_t k, uint32_t terms) noexcept {
    const uint32_t raw = (terms == 1u ? 1u : 2u) * (k / 2u);
    if (raw < 512u) return raw;
    const uint32_t r = (raw + 127u) & ~127u;
    return ((r >> 7) & 1u) != 0u ? r : r + 128u;
}

constexpr MgMxf4Layout mg_nvfp4_prefill_mxf4_layout(uint32_t rows, uint32_t k, uint32_t terms) noexcept {
    MgMxf4Layout l{};
    l.rows         = rows;
    l.k            = k;
    l.terms        = terms == 1u ? 1u : 2u;
    l.rows_padded  = uint32_t(((uint64_t(rows) + kMgMxf4RowAlign - 1u) / kMgMxf4RowAlign) * kMgMxf4RowAlign);
    l.nkt          = k / kMgMxf4KAlign;
    l.q_row_bytes  = mg_mxf4_q_row_bytes(k, l.terms);
    l.q_off        = 0u;
    l.s_off        = mg_mxf4_align256(l.q_off + uint64_t(l.rows_padded) * l.q_row_bytes);
    l.s_term_bytes = uint64_t(l.rows_padded) * 4u;
    l.s_kt_bytes   = uint64_t(l.terms) * l.s_term_bytes;
    l.r_off        = mg_mxf4_align256(l.s_off + uint64_t(l.nkt) * l.s_kt_bytes);
    l.total        = mg_mxf4_align256(l.r_off + uint64_t(l.rows_padded) * 4u);
    return l;
}

// Byte offset (from the scratch base) of the 32 E2M1 bytes of (row, k-tile kt, term t); block b = 4 kt + j of the
// row is the 8 bytes at + j * 8 (low nibble = even k).
constexpr uint64_t mg_mxf4_q_offset(const MgMxf4Layout& l, uint32_t row, uint32_t kt, uint32_t t) noexcept {
    return l.q_off + uint64_t(row) * l.q_row_bytes + (uint64_t(kt) * l.terms + t) * 32u;
}
// Byte offset of the UE4M3 scale word of (row, k-tile kt, term t): byte j = scale code of block 4 kt + j.
constexpr uint64_t mg_mxf4_s_offset(const MgMxf4Layout& l, uint32_t row, uint32_t kt, uint32_t t) noexcept {
    return l.s_off + uint64_t(kt) * l.s_kt_bytes + uint64_t(t) * l.s_term_bytes +
           uint64_t(mg_mxf4_scale_slot(row)) * 4u;
}
// Byte offset of s_row of `row`.
constexpr uint64_t mg_mxf4_r_offset(const MgMxf4Layout& l, uint32_t row) noexcept {
    return l.r_off + uint64_t(row) * 4u;
}

// Scratch bytes for `rows` activation rows of width `k` quantized with `terms` (default: sized for kMgMxf4MaxTerms,
// which fits either T — the T = 1 layout is never larger). Allocate ONCE for (kMgMaxPrefillRows or the chunk size,
// max K of the model: TP=1 19968 / TP=2 9984) and reuse it for every projection.
constexpr uint64_t mg_nvfp4_prefill_mxf4_scratch_bytes(uint32_t rows, uint32_t k,
                                                      uint32_t terms = kMgMxf4MaxTerms) noexcept {
    return mg_nvfp4_prefill_mxf4_layout(rows, k, terms).total;
}

// UE4M3 code (0 or 8..126) -> value (host / test helper; code 0 => 0).
constexpr float mg_mxf4_ue4m3_value(uint32_t c) noexcept { return c == 0u ? 0.0f : mg_e4m3_value(uint8_t(c & 0x7Fu)); }

// Pre-quantized activation rows (device scratch + layout). Produced by mg_nvfp4_prefill_mxf4_quant_rows; consumed by
// any number of mg_nvfp4_prefill_mxf4_gemm calls with w.k == layout.k while the scratch is not overwritten
// (stream-ordered: the quantizer and the GEMMs must run on the same stream or be event-ordered).
struct MgMxf4Rows {
    const uint8_t* scratch = nullptr;  // device, 16 B aligned
    MgMxf4Layout   layout{};
};
static_assert(std::is_trivially_copyable_v<MgMxf4Rows>, "MgMxf4Rows must be trivially copyable");

// ---------------------------------------------------------------------------------------------------------------------
// Predicates (host; never touch the device)
// ---------------------------------------------------------------------------------------------------------------------
// STATOR_NO_MG_MXF4_PREFILL: unset / "" / "0" => enabled, anything else => disabled. Reads the environment: call it
// ONCE at init (never per launch).
bool mg_nvfp4_prefill_mxf4_enabled() noexcept;

// STATOR_NO_MG_PREFILL_FUSED_QUANT: same rule (unset / "" / "0" => fused norm + quant enabled). Call ONCE at init.
bool mg_prefill_fused_quant_enabled() noexcept;

// Current device has native mxf4nvf4 mma.sync (compute capability >= 12.0)? Hardware property, cached per device id.
bool mg_nvfp4_prefill_mxf4_device_ok() noexcept;

// Weight shape / alignment requirements of the MXF4 GEMM: n >= 1 (any n), k % 64 == 0, 64 <= k <= kMgMxf4MaxK,
// w.w 16-byte aligned, w.s_block 4-byte aligned. (Plus the documented UE4M3 scale-code precondition.)
inline bool mg_nvfp4_prefill_mxf4_eligible(const MgNvfp4Weight& w) noexcept {
    const uintptr_t wa = reinterpret_cast<uintptr_t>(w.w);
    const uintptr_t sa = reinterpret_cast<uintptr_t>(w.s_block);
    return w.w != nullptr && w.s_block != nullptr && w.n != 0u && w.k >= kMgMxf4KAlign && w.k % kMgMxf4KAlign == 0u &&
           w.k <= kMgMxf4MaxK && (wa & 15u) == 0u && (sa & 3u) == 0u;
}

// Activation requirements of the quantizer: x 16-byte aligned, ldx (0 => k) >= k and ldx % 8 == 0, k as above.
inline bool mg_nvfp4_prefill_mxf4_x_eligible(const uint16_t* x_bf16, uint32_t k, uint32_t ldx = 0) noexcept {
    const uint32_t  lx = ldx == 0u ? k : ldx;
    const uintptr_t xa = reinterpret_cast<uintptr_t>(x_bf16);
    return x_bf16 != nullptr && k >= kMgMxf4KAlign && k % kMgMxf4KAlign == 0u && k <= kMgMxf4MaxK && lx >= k &&
           lx % 8u == 0u && (xa & 15u) == 0u;
}

// Row-width requirement of the fused norm + quant launchers (A'): 64 <= k <= kMgMxf4MaxNormK, k % 64 == 0.
constexpr bool mg_mxf4_norm_quant_k_ok(uint32_t k) noexcept {
    return k >= kMgMxf4KAlign && k % kMgMxf4KAlign == 0u && k <= kMgMxf4MaxNormK;
}

// Row-width requirement of the fused gate + quant launchers (A''): 64 <= k <= kMgMxf4MaxRegK, k % 64 == 0.
constexpr bool mg_mxf4_glu_quant_k_ok(uint32_t k) noexcept {
    return k >= kMgMxf4KAlign && k % kMgMxf4KAlign == 0u && k <= kMgMxf4MaxRegK;
}
static_assert(mg_mxf4_glu_quant_k_ok(kMgInterSize) && mg_mxf4_glu_quant_k_ok(kMgInterSize / 2u),
              "SwiGLU rows (TP=1 I 19968 / TP=2 I_local 9984) must take the fused 1-pass path");
static_assert(mg_mxf4_glu_quant_k_ok(32u * kMgHeadDim) && mg_mxf4_glu_quant_k_ok(16u * kMgHeadDim),
              "attn-gate rows (TP=1 QD 4096 / TP=2 QD_local 2048) must take the fused 1-pass path");

// ---------------------------------------------------------------------------------------------------------------------
// Launchers (CUDA-Graph capture safe: no allocation, no sync, no host read of device memory; arguments validated on
// the host BEFORE any launch — a rejected call enqueues NOTHING. rows == 0 => Ok no-op.)
// ---------------------------------------------------------------------------------------------------------------------
// Quantize x BF16 [rows, ldx] (ldx == 0 => k) with `terms` (1 | 2) into `scratch` (>= mg_nvfp4_prefill_mxf4_layout(
// rows, k, terms).total bytes, 16 B aligned, must not overlap x) and describe it in *out. ONE kernel launch.
// `rows_zero`: padded rows [rows, rows_zero) are zero-filled (0 => l.rows_padded; otherwise must lie in
// [rows, l.rows_padded]; verify consumers with R <= 64 only read rows < round_up(R, 64)).
//   InvalidArgument: null pointers, rows > kMgMaxPrefillRows, terms not 1 | 2, rows_zero out of range, scratch too
//                    small / misaligned, x overlaps scratch.
//   Unsupported    : !mg_nvfp4_prefill_mxf4_x_eligible(x, k, ldx) or device < sm_120.
Status mg_nvfp4_prefill_mxf4_quant_rows(cudaStream_t stream, const uint16_t* x_bf16, uint32_t rows, uint32_t k,
                                        uint32_t terms, void* scratch, uint64_t scratch_bytes, MgMxf4Rows* out,
                                        uint32_t ldx = 0, uint32_t rows_zero = 0);

// Quantize a strip x_bf16 [strip_rows, ldx] directly into rows [dst_row_off, dst_row_off + strip_rows) of a full
// `total_rows`-row scratch layout (`mg_nvfp4_prefill_mxf4_layout(total_rows, k, terms)`). Requires `dst_row_off % 64
// == 0` (64-row scale-slot alignment) and `dst_row_off + strip_rows <= total_rows`. Zero-fills padded rows
// [total_rows, rz) iff `dst_row_off + strip_rows == total_rows` (final strip). Bitwise identical to quantizing the
// full [total_rows, k] matrix in one call.
Status mg_nvfp4_prefill_mxf4_quant_rows_slice(cudaStream_t stream, const uint16_t* x_bf16, uint32_t strip_rows,
                                              uint32_t dst_row_off, uint32_t total_rows, uint32_t k, uint32_t terms,
                                              void* scratch, uint64_t scratch_bytes, MgMxf4Rows* out, uint32_t ldx = 0,
                                              uint32_t rows_zero = 0);

// out[r * ldo + n] = w.scalar_scale * (x_hat[r] . Wq[n]) for r < a.layout.rows, n < w.n (ldo == 0 => w.n; columns
// [w.n, ldo) are never written). out_dtype BF16 or F32; out aligned to its element size and must not overlap the
// scratch or the weights. tile_cfg: -1 => automatic, 0 / 1 / 2 => force BM 128 / 64 / 32 (bitwise identical
// outputs; tuning / tests). ONE kernel launch.
//   InvalidArgument: null pointers, a.layout inconsistent / a.layout.k != w.k, ldo < w.n, misaligned / overlapping
//                    out, tile_cfg out of range.
//   Unsupported    : !mg_nvfp4_prefill_mxf4_eligible(w), out_dtype not BF16 / F32, device < sm_120.
Status mg_nvfp4_prefill_mxf4_gemm(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w, void* out,
                                  DType out_dtype, uint32_t ldo = 0, int tile_cfg = -1);

// ---- (A') fused norm + quant (ONE launch each; dense rows: x / h / x_bf16_out have row stride k) ----------------------
// RMSNorm(x) -> BF16 -> MXF4 activation rows:
//   xb[r, i]  = x_dtype == BF16 ? x[r, i] : bf16_rne(x[r, i])     (an F32 x — e.g. a TP = 2 FP32 AllReduce sum — is
//                                                                  rounded to BF16 FIRST, == the TP = 1 BF16 output)
//   y[r, i]   = bf16((float(xb) * (1 / sqrt(mean(float(xb)^2) + eps))) * (centered ? (1 + float(w)) : float(w)))
//   *out      = mg_nvfp4_prefill_mxf4_quant_rows(y, rows, k, terms)      (bitwise, incl. padded rows / NaN rows)
//   x_bf16_out (optional, may be nullptr) = y — e.g. for a cuBLASLt fallback consumer or a tap.
// == mg_centered_rmsnorm_exact (centered) / mg_rmsnorm_exact (!centered) of xb, then quant_rows — BITWISE.
//   x BF16 / F32 [rows, k] (4-byte aligned), w_bf16 [k] (any 2-byte alignment), x_bf16_out 16-byte aligned [rows, k].
//   scratch >= mg_nvfp4_prefill_mxf4_layout(rows, k, terms).total, 16 B aligned; scratch / x / x_bf16_out pairwise
//   disjoint.
//   InvalidArgument: null out / x / w / scratch, terms not 1 | 2, rows > kMgMaxPrefillRows, scratch too small /
//                    misaligned, x misaligned, x_bf16_out misaligned, overlaps.
//   Unsupported    : !mg_mxf4_norm_quant_k_ok(k), x_dtype not BF16 / F32, device < sm_120.
Status mg_rmsnorm_mxf4_quant_rows(cudaStream_t stream, const void* x, DType x_dtype, const uint16_t* w_bf16, float eps,
                                  bool centered, uint32_t rows, uint32_t k, uint32_t terms, void* scratch,
                                  uint64_t scratch_bytes, MgMxf4Rows* out, uint16_t* x_bf16_out = nullptr,
                                  uint32_t rows_zero = 0);

// Centered (Gemma-style, 1 + w) input_layernorm / pre_feedforward_layernorm + quant: == mg_centered_rmsnorm_exact(x ->
// x_norm) + mg_nvfp4_prefill_mxf4_quant_rows(x_norm), BITWISE. Replaces the first-layer norm launch of a prefill chunk.
inline Status mg_centered_rmsnorm_mxf4_quant_rows(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16,
                                                  uint32_t rows, uint32_t k, float eps, uint32_t terms, void* scratch,
                                                  uint64_t scratch_bytes, MgMxf4Rows* out,
                                                  uint16_t* x_bf16_out = nullptr, uint32_t rows_zero = 0) {
    return mg_rmsnorm_mxf4_quant_rows(stream, x_bf16, DType::BF16, w_bf16, eps, true, rows, k, terms, scratch,
                                      scratch_bytes, out, x_bf16_out, rows_zero);
}

// Post-sublayer residual + next norm + quant (the prefill twin of mg_centered_rmsnorm_res_add_exact with next_w):
//   n          = bf16(CenteredRMSNorm(o, post_w, post_eps))        (o BF16 or F32 read AS-IS, == the exact launcher)
//   h_inout    = bf16(float(h) + float(n))                          (written back)
//   y          = bf16(next norm of the BF16 h: centered (1 + next_w) when next_centered, else standard (x * next_w),
//                with next_eps)
//   *out       = quant_rows(y, rows, k, terms); x_bf16_out (optional) = y.
// == mg_centered_rmsnorm_res_add_exact(o, o_dtype, post_w, h, rows, k, post_eps, next_w, y, next_eps, next_centered)
// followed by mg_nvfp4_prefill_mxf4_quant_rows(y) — BITWISE (h_inout, y and the scratch).
//   o [rows, k] BF16 / F32 (4-byte aligned), h_inout BF16 [rows, k] (4-byte aligned), post_w / next_w [k]; o, h_inout,
//   x_bf16_out (16-byte aligned) and scratch pairwise disjoint. Padded rows never touch h_inout / x_bf16_out.
//   Errors as mg_rmsnorm_mxf4_quant_rows (null h_inout / post_w / next_w => InvalidArgument).
//   vec_io (BF16 o, o and h 16 B aligned): 16 B coalesced row staging; false = scalar staging. Same bits either way.
//   reg_direct (Round 3, !strict prefill rows > 64, BF16 o, 16 B aligned o & h): register-direct norm+quant with only
//   96 B SMEM (no xs[8192] SMEM sweep; FP32 sumsq in block-local order -> rel_l2 < 1e-4 vs exact, STACK:0 LOCAL:0).
Status mg_post_norm_res_add_norm_mxf4_quant_rows(cudaStream_t stream, const void* o, DType o_dtype,
                                                 const uint16_t* post_w_bf16, uint16_t* h_inout_bf16,
                                                 const uint16_t* next_w_bf16, uint32_t rows, uint32_t k, float post_eps,
                                                 float next_eps, bool next_centered, uint32_t terms, void* scratch,
                                                 uint64_t scratch_bytes, MgMxf4Rows* out,
                                                 uint16_t* x_bf16_out = nullptr, uint32_t rows_zero = 0,
                                                 bool vec_io = true, bool reg_direct = false);

// Alias (same contract) under the "next norm" name used by the wiring plan.
inline Status mg_post_norm_res_add_next_norm_mxf4_quant_rows(cudaStream_t stream, const void* o, DType o_dtype,
                                                             const uint16_t* post_w_bf16, uint16_t* h_inout_bf16,
                                                             const uint16_t* next_w_bf16, uint32_t rows, uint32_t k,
                                                             float post_eps, float next_eps, bool next_centered,
                                                             uint32_t terms, void* scratch, uint64_t scratch_bytes,
                                                             MgMxf4Rows* out, uint16_t* x_bf16_out = nullptr,
                                                             uint32_t rows_zero = 0) {
    return mg_post_norm_res_add_norm_mxf4_quant_rows(stream, o, o_dtype, post_w_bf16, h_inout_bf16, next_w_bf16, rows,
                                                     k, post_eps, next_eps, next_centered, terms, scratch,
                                                     scratch_bytes, out, x_bf16_out, rows_zero);
}

// ---- (A'') fused elementwise gate + quant (ONE launch each; dense rows: inputs / bf16_out row stride k) ------------
// SwiGLU + quant: v[r, c] = bf16((g * (1 / (1 + expf(-g)))) * u), g = float(gate[r, c]), u = float(up[r, c]);
//   *out = mg_nvfp4_prefill_mxf4_quant_rows(v, rows, k, terms); bf16_out (optional, may be nullptr) = v.
//   == mg_swiglu_exact(gate, up -> v) + mg_nvfp4_prefill_mxf4_quant_rows(v) — BITWISE (scratch and bf16_out).
// Attention gate + quant: v[r, c] = bf16(float(attn[r, c]) * (1 / (1 + expf(-float(g[r, c]))))), same contract;
//   == mg_attn_gate_exact(attn, g -> v) + mg_nvfp4_prefill_mxf4_quant_rows(v) — BITWISE.
// Inputs BF16 [rows, k], 16-byte aligned. bf16_out BF16 [rows, k], 16-byte aligned; it may be EXACTLY equal to either
// input (in-place) but must not partially overlap one. scratch >= mg_nvfp4_prefill_mxf4_layout(rows, k, terms).total,
// 16 B aligned, disjoint from both inputs and bf16_out. Padded rows never touch bf16_out. Callers latch
// mg_prefill_fused_quant_enabled() (STATOR_NO_MG_PREFILL_FUSED_QUANT) and fall back to the unfused pair on false or on
// Unsupported (bitwise same results).
//   InvalidArgument: null out / inputs / scratch, terms not 1 | 2, rows > kMgMaxPrefillRows, scratch too small /
//                    misaligned, bf16_out misaligned, scratch overlapping an input / bf16_out, bf16_out partially
//                    overlapping an input.
//   Unsupported    : !mg_mxf4_glu_quant_k_ok(k) (k > kMgMxf4MaxRegK: use the unfused pair => wide quantizer),
//                    inputs not 16-byte aligned, device < sm_120.
Status mg_swiglu_mxf4_quant_rows(cudaStream_t stream, const uint16_t* gate_bf16, const uint16_t* up_bf16, uint32_t rows,
                                 uint32_t k, uint32_t terms, void* scratch, uint64_t scratch_bytes, MgMxf4Rows* out,
                                 uint16_t* bf16_out = nullptr, uint32_t rows_zero = 0);
Status mg_attn_gate_mxf4_quant_rows(cudaStream_t stream, const uint16_t* attn_bf16, const uint16_t* g_bf16,
                                    uint32_t rows, uint32_t k, uint32_t terms, void* scratch, uint64_t scratch_bytes,
                                    MgMxf4Rows* out, uint16_t* bf16_out = nullptr, uint32_t rows_zero = 0);

// Convenience: quant_rows + gemm (2 launches). Prefer quantizing once and calling the GEMM per projection.
Status mg_nvfp4_prefill_mxf4(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                             DType out_dtype, uint32_t rows, uint32_t terms, void* scratch, uint64_t scratch_bytes,
                             uint32_t ldo = 0, uint32_t ldx = 0);

// Fused 4-segment Q / K / V / Gate prefill projection (BF16 out, ONE launch over shared quantized `a`).
// Select-chain over 4 segments (LOCAL:0), 0-bit identical to 4 separate mg_nvfp4_prefill_mxf4_gemm calls.
Status mg_nvfp4_prefill_mxf4_qkvg(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& wq,
                                  const MgNvfp4Weight& wk, const MgNvfp4Weight& wv, const MgNvfp4Weight& wg,
                                  uint16_t* q_out, uint16_t* k_out, uint16_t* v_out, uint16_t* g_out);

// Fused Gate + Up + SwiGLU prefill projection (BF16 out, ONE launch over shared quantized `a`).
// Computes bf16(silu(bf16(gate(a))) * bf16(up(a))) matching mg_exact.cu SwiGLU rounding — 0-bit identical to
// mg_nvfp4_prefill_mxf4_gemm(gate) + mg_nvfp4_prefill_mxf4_gemm(up) + mg_swiglu_exact.
Status mg_nvfp4_prefill_mxf4_gate_up_swiglu(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w_gate,
                                            const MgNvfp4Weight& w_up, uint16_t* out_bf16);

// Round 1 BM128 split-column fused q | k | v | gate (BF16 out, ONE launch over shared quantized `a`): each BM128 CTA
// computes 64 + 64 columns of the pair (q, gate) or (k, v); kGKt = 2 for T = 1 and k % 128 == 0. 0-bit == 4 x
// mg_nvfp4_prefill_mxf4_gemm(BF16). Additionally requires n(q) == n(gate) and n(k) == n(v) (else Unsupported).
Status mg_nvfp4_prefill_mxf4_qkvg_bm128(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& wq,
                                        const MgNvfp4Weight& wk, const MgNvfp4Weight& wv, const MgNvfp4Weight& wg,
                                        uint16_t* q_out, uint16_t* k_out, uint16_t* v_out, uint16_t* g_out);

// Wave 12 BM128 split-column fused Gate + Up + SwiGLU prefill projection (BF16 out, ONE launch over shared quantized
// `a`): splits 64 gate + 64 up columns per BM128 CTA (same 64 FP32 accumulators/thread as plain BM128 GEMM => STACK:0
// LOCAL:0, REG <= 128, kGKt=2 for T=1 when k % 128 == 0). 0-bit identical to mg_nvfp4_prefill_mxf4_gemm(gate) +
// mg_nvfp4_prefill_mxf4_gemm(up) + mg_swiglu_exact (and feeding its output to mg_nvfp4_prefill_mxf4_quant_rows is
// 0-bit identical to unfused gate_up + mg_swiglu_mxf4_quant_rows).
// Optional Round 3 L2 strip-mining slice: computes rows [row_off, row_off + strip_rows) of `a` into `out_bf16` rows
// [0, strip_rows) (`row_off % 128 == 0`, `strip_rows == 0` => `a.layout.rows - row_off`). 0-bit identical per row.
Status mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(cudaStream_t stream, const MgMxf4Rows& a, const MgNvfp4Weight& w_gate,
                                                  const MgNvfp4Weight& w_up, uint16_t* out_bf16, uint32_t row_off = 0,
                                                  uint32_t strip_rows = 0);

// Tile config the automatic selection would pick for (rows, n, terms, out_dtype) on the current device (0 / 1 / 2;
// diagnostics / benches). Returns 1 (BM 64) when the device cannot be queried.
uint32_t mg_nvfp4_prefill_mxf4_auto_tile(uint32_t rows, uint32_t n, uint32_t terms, DType out_dtype) noexcept;

// Cached-descriptor cuBLASLt fallback (same contract / arguments as mg_nvfp4_gemm_prefill in mg_kernels.hpp, plus
// ldx): out = w.scalar_scale * (x @ Wq^T), Wq dequantised EXACTLY to BF16 into w_scratch_bf16 per N tile (n_tile =
// largest multiple of 16 rows fitting w_scratch_bytes, capped at w.n; < 16 rows => InvalidArgument), one cuBLASLt
// BF16 x BF16 -> FP32-compute matmul per tile. x BF16 [t_rows, ldx] (ldx == 0 => w.k, else >= w.k), w.k % 16 == 0,
// out [t_rows, ldo] BF16 / F32. Descriptors + heuristic algo are cached (see (C)); a miss runs the heuristic once,
// "no algorithm" => Unsupported. Weights may carry ANY E4M3 block scale (negative / NaN included).
Status mg_nvfp4_prefill_cublaslt_cached(cudaStream_t stream, void* cublaslt_handle, const uint16_t* x_bf16,
                                        const MgNvfp4Weight& w, void* out, DType out_dtype, uint32_t t_rows,
                                        uint16_t* w_scratch_bf16, uint64_t w_scratch_bytes, void* lt_workspace,
                                        uint64_t lt_workspace_bytes, uint32_t ldo = 0, uint32_t ldx = 0);

// cuBLASLt plan cache counters (monotonic since process start) and current entry count. Any pointer may be null.
void mg_nvfp4_prefill_cublaslt_cache_stats(uint64_t* hits, uint64_t* misses, uint64_t* entries) noexcept;

// Test-only resource audit over every instantiated kernel of mg_prefill_mxf4.cu (2 x 6 register-resident quantizers +
// 2 wide quantizers + 3 x 2 x 2 GEMMs (kGKt=1) + 4 x 2 GEMMs (kGKt=2) + 3 x 2 qkvg + 2 x 2 gate_up_swiglu +
// 3 BM128 split-col gate_up_swiglu (T1 g1/g2, T2 g1) + 3 BM128 split-col qkvg (same) + 1 dequant + 2 x 2 x 2 fused norm + quant +
// 2 ops x 2 T x 6 fused gate + quant + 2 x 2 vectorized res norm + quant + 2 x 2 register-direct res norm + quant = 91):
// max localSizeBytes (must be 0), max numRegs, number of kernels inspected.
inline constexpr uint32_t kMgMxf4NumKernels = 91;
Status mg_prefill_mxf4_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

}  // namespace stator::muse_glimmer::kernels
