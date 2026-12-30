#pragma once

// src/models/nemochonk/kernels/nc_linear.hpp — NemoChonk trunk linear ops, FP8 E4M3FN & INT4-g32 quantize/dequant,
// grouped multi-segment decode GEMV (M <= 16), BF16 residual add, device greedy argmax, and device-side MTP
// draft chaining (sm_121a warp-32 CUDA).
//
// PURE C++20 (ZERO <cuda_runtime.h>, ZERO device code). Kernels live in nc_linear_exact.cu (IEEE-strict TU:
// compiles without fast math, using explicit __f*_rn IEEE intrinsics).
//
// FP8 format: OCP E4M3FN (`cvt.rn.satfinite.e4m3x2.f32` / `cvt.rn.f16x2.e4m3x2` on sm_89+, exact software
// fallback below): 1 sign, 4 exponent (bias 7), 3 mantissa, no infinities, 0x7F / 0xFF = NaN, max finite 448.
// Weights are quantized per output row:
//   scale[n] = amax_n / 448 (F32), q[n, k] = e4m3(clamp(w[n, k] * (448 / amax_n), +-448)) (RNE);
//   amax_n == 0 (or non-finite) -> scale = 0, q = 0. Dequantized value = f32(q) * scale[n].
//
// Conventions: BF16 = raw uint16_t bit patterns (RNE on store, NaN -> quiet NaN); every launcher validates shapes,
// sizes, and alignment on the host and returns Status::Err(InvalidArgument) instead of aborting; zero-size work
// is a no-op returning Status::Ok(). All launchers are CUDA-Graph capturable (fixed grids from host-known shapes,
// no host reads of device data, no allocations, zero host syncs).

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::nemochonk {

// ============================================================================
// 1. Load-time per-row FP8 E4M3FN quantization & BF16 dequant
// ============================================================================
// w_bf16 [rows, cols] -> q_fp8 [rows, cols] U8 + scale_f32 [rows]. cols % 16 == 0; w 16 B, q 16 B, scale 4 B aligned.
Status launch_nc_fp8_quantize_rows(CudaStream& stream, BufferView w_bf16, BufferView q_fp8, BufferView scale_f32,
                                   uint32_t rows, uint32_t cols);

// out_bf16[r, c] = bf16_rne(f32(q[r, c]) * scale[r]). cols % 16 == 0; q / out 16 B, scale 4 B aligned.
Status launch_nc_fp8_dequant_bf16(CudaStream& stream, BufferView q_fp8, BufferView scale_f32, BufferView out_bf16,
                                  uint32_t rows, uint32_t cols);

// ============================================================================
// 1b. Load-time MSE-clipped asymmetric INT4-g32 quantization & BF16 dequant
// ============================================================================
inline constexpr uint32_t kNcInt4GroupSize = 32u;

// Load-time MSE-clipped asymmetric INT4-g32 quantization (tonyd2wild E32 algorithm):
// Per output row, groups of 32 along K (cols % 32 == 0).
// q_int4: packed U8 [rows, cols / 2] (8 x uint4 per uint32 along K, nibble j at bits [4j..4j+3], 16 B aligned).
// meta_u32: U32 [rows, cols / 32] (4 B aligned): low 16 bits = BF16 scale, bits 16..19 = uint4 zero_point [0..15].
// Dequant: w_hat = (float(q) - float(zp)) * f32(scale_bf16).
// w_bf16 16 B aligned, q_int4 16 B aligned, meta_u32 4 B aligned.
Status launch_nc_int4_quantize_g32(CudaStream& stream, BufferView w_bf16, BufferView q_int4, BufferView meta_u32,
                                   uint32_t rows, uint32_t cols);

// out_bf16[r, c] = bf16_rne((float(q) - float(zp)) * scale). cols % 32 == 0; q_int4 / out_bf16 16 B, meta_u32 4 B aligned.
Status launch_nc_int4_dequant_bf16(CudaStream& stream, BufferView q_int4, BufferView meta_u32, BufferView out_bf16,
                                   uint32_t rows, uint32_t cols);

// Wave 10: Direct INT4-g32 -> per-row OCP E4M3FN (`out_fp8 [rows, cols]` U8, 16 B aligned) + F32 row scale
// (`out_scale_f32 [rows]`, 4 B aligned) for cuBLASLt FP8 trunk prefill (half the DRAM traffic of BF16 dequant).
// cols % 32 == 0; q_int4 / out_fp8 16 B aligned, meta_u32 / out_scale_f32 4 B aligned.
Status launch_nc_int4_dequant_fp8(CudaStream& stream, BufferView q_int4, BufferView meta_u32, BufferView out_fp8,
                                  BufferView out_scale_f32, uint32_t rows, uint32_t cols);

// ============================================================================
// 1c. Load-time symmetric 2-bit quantization & MTP draft lm_head screener
// ============================================================================
inline constexpr uint32_t kNcInt2PackCols            = 16u;   // 16 x 2-bit codes per uint32 (64 per uint4 = K/4 B/row)
inline constexpr uint32_t kNcLmHeadScreenMaxCtas     = 128u;
inline constexpr uint32_t kNcLmHeadScreenPerCta      = 4u;
inline constexpr uint32_t kNcLmHeadScreenDefaultCand = 512u;  // kNcLmHeadScreenMaxCtas * kNcLmHeadScreenPerCta

// Per-row symmetric 2-bit quantization to levels {-3, -1, +1, +3} (2-bit code c in {0, 1, 2, 3} -> value 2*c - 3):
//   scale[r] = amax_r / 3.0f (0.0f and all codes 0 if amax_r == 0 or any element is non-finite);
//   v = w / scale: v < -2 -> 0, v < 0 -> 1, v < 2 -> 2, else 3;
//   16 codes packed little-endian (2 bits each) per uint32 into q_int2_u8 [rows, K / 4].
// Requires K % 64 == 0; w_bf16 / q_int2_u8 16 B aligned, scale_f32 4 B aligned. Usable in row strips during load.
Status launch_nc_int2_quantize_rows(CudaStream& stream, BufferView w_bf16, BufferView q_int2_u8, BufferView scale_f32,
                                    uint32_t rows, uint32_t K);

// Fixed deterministic workspace size (bytes, 256 B aligned) for launch_nc_lmhead_screen_int4_draft.
uint64_t nc_lmhead_screen_workspace_bytes(uint32_t max_rows, uint32_t max_ctas = kNcLmHeadScreenMaxCtas) noexcept;

// Fast 2-bit symmetric MTP draft lm_head screener + exact INT4-g32 rescorer (1 <= rows <= 4, V_loc > 0, K % 64 == 0).
// Pass 1 streams q_int2_u8 via __ldcs over a fixed grid of min(128, ceil(V_loc / 256)) CTAs to collect up to 512
// candidate row IDs per batch row; Pass 2 rescores those candidates with exact nc_gemv_int4_accum arithmetic and
// exact nc_argmax_f32 tie-breaking (lowest index wins ties, NaN -> -inf).
// Requires x_bf16 / q_int2_u8 / q_int4_u8 / workspace_u8 16 B aligned; scale_int2_f32 / meta_int4_u32 / out_* 4 B
// aligned; workspace_u8 >= nc_lmhead_screen_workspace_bytes(rows, min(128, ceil(V_loc / 256))).
// Zero host sync, 100% CUDA-Graph capturable.
Status launch_nc_lmhead_screen_int4_draft(CudaStream& stream, BufferView x_bf16, BufferView q_int2_u8,
                                          BufferView scale_int2_f32, BufferView q_int4_u8, BufferView meta_int4_u32,
                                          BufferView workspace_u8, BufferView out_ids_i32, BufferView out_vals_f32,
                                          uint32_t rows, uint32_t V_loc, uint32_t K);

// ============================================================================
// 2. Grouped multi-segment decode GEMV (M <= 16, 0-bit rows-exact)
// ============================================================================
// One launch computes up to kNcGemvMaxSegs independent products over M activation rows:
//   out_s[m, n] = sum_k W_s[n, k] * x_s[m, k] (* scale_s[n] for FP8 weights), FP32 accumulate,
// stored BF16 (RNE) or F32 at out_s + m * ldc_s + n (so a segment can write a column slice of a wider row, e.g.
// q | k | v of a packed qkv). Each segment may bring its own activation x_s [M, K_s] (BF16, row stride K_s);
// otherwise it uses the launch's x / K.
// A row of K_s is owned by L lanes (L = 32 if K_s >= 1536, 16 if K_s >= 512, else 8; a function of K_s only) in
// 16-element chunks c = g, g + L, ... (fixed __fmaf_rn chain), then a fixed xor butterfly over the L lanes: the
// arithmetic of one output element depends neither on M nor on the grouping / tiling, so R = 1 and R = 16 rows
// are bit-identical.
inline constexpr uint32_t kNcGemvMaxRows = 16u;
inline constexpr uint32_t kNcGemvMaxSegs = 10u;

struct NcGemvSeg {
    BufferView w;              // FP8 [N, K] U8 (fp8 = true), INT4-g32 [N, K/2] U8 (int4_g32 = true), or BF16 [N, K]
    BufferView scale;          // F32 [N] (FP8) or meta_u32 U32 [N, K/32] (INT4-g32)
    BufferView out;            // BF16 / F32; must hold (M - 1) * ldc + N elements
    uint32_t   n        = 0;
    uint32_t   ldc      = 0;   // 0 => n
    bool       fp8      = false;
    bool       int4_g32 = false;  // w = q_int4 [N, K/2] U8, scale = meta_u32 [N, K/32] U32; mutually exclusive with fp8
    bool       out_f32  = false;
    BufferView x;              // optional per-segment activation [M, k] (invalid => the launch x)
    uint32_t   k        = 0;   // per-segment K (0 => the launch K); % 16 == 0 (% 32 == 0 when int4_g32)
};

// Requires 1 <= M <= 16, K % 16 == 0 (K % 32 == 0 for INT4-g32), 1 <= nseg <= kNcGemvMaxSegs; x / w 16 B aligned,
// scale 4 B aligned, out 2 B (BF16) / 4 B (F32). The launch x may be invalid when every segment brings its own.
// Segments may mix BF16, FP8, and INT4-g32 formats (partitioned on host into up to 3 homogeneous launches).
// Optional `active_rows_u32` (4 B aligned U32[1] on device): when valid, rows `m >= *active_rows_u32` are skipped on
// device (0-bit identical on surviving rows `0 .. min(M, *active_rows_u32) - 1`, 100% CUDA-Graph capturable).
Status launch_nc_gemv(CudaStream& stream, BufferView x_bf16, uint32_t M, uint32_t K, const NcGemvSeg* segs,
                      uint32_t nseg, BufferView active_rows_u32 = {});

// Programmatic Dependent Launch for the decode GEMV (launch overlap with the preceding rmsnorm; ordering only, 0-bit).
// STATOR_NO_NC_W7_PDL=1 disables. Test override: -1 = env, 0 = off, 1 = on.
bool nc_gemv_pdl_enabled() noexcept;
void nc_set_gemv_pdl_override_for_test(int mode) noexcept;

// Wave 9 decode GEMV knobs (0-bit exact; test overrides: -1 = env/default, 0 = off, 1 = on):
//   STATOR_NC_W9_SPARSE_FFN=1    -> opt-in fused Clamped-ReLU^2 + activation-sparse `shared_w2` / `ffn_w2` GEMV
//                                   (default OFF; STATOR_NO_NC_W9_SPARSE_FFN=1 forces OFF).
//   STATOR_NO_NC_W9_GROUP_GEMV=1 -> disables multi-input `(x, K)` segment grouping across sibling projections
//                                   (default ON).
bool nc_w9_sparse_ffn_enabled() noexcept;
void nc_set_w9_sparse_ffn_override_for_test(int mode) noexcept;
bool nc_w9_group_gemv_enabled() noexcept;
void nc_set_w9_group_gemv_override_for_test(int mode) noexcept;

// Fused Clamped-ReLU^2 + 0-bit rows-exact activation-sparse decode/verify GEMV (1 <= M <= 16, K % 32 == 0):
//   out[m, n] = sum_k W[n, k] * bf16_rne(pow(max(0, clamp_scale * tanhf(f32(x_pre_act[m, k]) / clamp_scale)), 2))
// Evaluates exact IEEE-strict Clamped-ReLU^2 + BF16 RNE once per CTA while staging `x` into SMEM (`kLds = true`) and
// builds a 32-element group non-zero bitmask (`s_nz_mask`, supporting arbitrary K % 32 == 0 incl. K = 4096 / 12288).
// Skipping all-`+0.0f` 32-element groups per lane preserves exact ascending per-lane accumulation order and is 0-bit
// identical across R = 1..16 on all finite weights (BF16 without Inf/NaN, FP8 without 0x7F/0xFF NaN codes, INT4-g32
// with finite BF16 group scales `(meta & 0x7FFF) < 0x7F80`) to running `nc_clamped_relu2_bf16` + `launch_nc_gemv`.
Status launch_nc_gemv_relu2_sparse(CudaStream& stream, BufferView x_pre_act_bf16, uint32_t M, uint32_t K,
                                   float clamp_scale, const NcGemvSeg& seg, BufferView active_rows_u32 = {});

// ============================================================================
// 2b. CUDA-Graph-Safe Speculative Prefix Early-Rejection lm_head Seed Kernel
// ============================================================================
inline constexpr uint32_t kNcEarlyRejectMaxSeeds = 64u;

// Evaluates `draft_ids_i32[0 .. R - 2]` and up to `num_seeds <= 64` seed token IDs (`seed_ids_i32`, plus token 0)
// against `x_bf16[0 .. R - 2, K]` using the EXACT `launch_nc_gemv` row dot arithmetic (INT4-g32 / FP8 / BF16 from
// `lm_seg`), finds the earliest row `m* < R - 1` where any seed token strictly beats `draft_ids_i32[m*]` under
// greedy argmax order (value desc, lowest token ID wins ties, NaN -> -inf), and writes `active_rows = m* + 1`
// (`1 <= active_rows <= R`, or `R` if no draft row is rejected by the seeds) to `out_active_rows_u32` (`U32[1]`).
// Zero host sync, 0 B extra weight VRAM, 100% CUDA-Graph capturable, 100% 0-bit greedy equivalence.
Status launch_nc_lmhead_early_reject_seed(CudaStream& stream, BufferView x_bf16, const NcGemvSeg& lm_seg,
                                          BufferView draft_ids_i32, BufferView seed_ids_i32, uint32_t num_seeds,
                                          BufferView out_active_rows_u32, uint32_t R, uint32_t K);

// Rollback & tuning knobs for the streamed software-pipelined GEMV variant (default on; STATOR_NO_NC_GEMV_W4=1
// switches to the unpipelined legacy variant; 0-bit-diff by construction). Test overrides: -1 = env/default.
bool     nc_gemv_w4_enabled() noexcept;
void     nc_set_gemv_w4_override_for_test(int mode) noexcept;
void     nc_set_gemv_w4_rw_override_for_test(int rw) noexcept;
uint32_t nc_gemv_w4_rows_per_lane(uint32_t M, uint64_t total_rows, bool all_fp8) noexcept;

// ============================================================================
// 3. Residual adds (single-stream MTP layer)
// ============================================================================
// out[i] = bf16_rne(f32(a[i]) + (f32(b[i]) + f32(c[i])))   (c invalid: out[i] = bf16_rne(f32(a[i]) + f32(b[i])))
// FP32, IEEE-strict, element-wise (out may alias a). uint4 path when n % 8 == 0 and every pointer is 16 B aligned.
Status launch_nc_add_bf16(CudaStream& stream, BufferView a_bf16, BufferView b_bf16, BufferView c_bf16,
                          BufferView out_bf16, uint64_t n);

// ============================================================================
// 4. Device greedy argmax
// ============================================================================
// Per row r < rows of logits_f32 [rows, ld] (first `cols` entries): (id, value) of the maximum with NaN treated as
// -inf and the LOWEST index winning ties (an all -inf / NaN row returns id 0, value -inf). out_ids I32 [rows],
// out_vals F32 [rows]. One 512-thread block per row. When optional `active_rows_u32` (U32[1] on device) is valid,
// blocks `r >= *active_rows_u32` early-exit immediately after writing `(0, -inf)`.
Status launch_nc_argmax_f32(CudaStream& stream, BufferView logits_f32, uint32_t rows, uint32_t cols, uint32_t ld,
                            BufferView out_ids_i32, BufferView out_vals_f32, BufferView active_rows_u32 = {});

// ============================================================================
// 5. Device-side MTP draft chaining
// ============================================================================
inline constexpr uint32_t kNcMtpChainMaxSeqs  = 64u;
inline constexpr uint32_t kNcMtpChainMaxRanks = 2u;

// Row-source code of one destination row (I32):
//   code >= 0 -> row `code` of `hn` (trunk forward's normed hidden rows)
//   code <  0 -> row `-code - 1` of `hnext` (previous MTP step's next-depth h)
constexpr int32_t nc_mtp_src_hn(uint32_t row) noexcept { return static_cast<int32_t>(row); }
constexpr int32_t nc_mtp_src_hnext(uint32_t row) noexcept { return -static_cast<int32_t>(row) - 1; }

// dst[t, :] = source row of src_code[t] for t < rows (BF16 [*, dim] rows, bit-exact copy). A code whose row is >=
// the source's row count (hn_rows / hnext_rows; an invalid source view counts as 0 rows) writes a ZERO row.
// dst must not overlap hn / hnext / src_code. Requires dim > 0, rows <= 65536.
Status launch_nc_mtp_gather_h(CudaStream& stream, BufferView hn_bf16, uint32_t hn_rows, BufferView hnext_bf16,
                              uint32_t hnext_rows, BufferView src_code_i32, BufferView dst_bf16, uint32_t rows,
                              uint32_t dim);

// Writes this rank's per-row argmax candidates into the cross-rank exchange buffer xchg F32 [n_ranks][S][2]:
//   xchg[rank][i] = (am_vals[i], float(vocab_begin + am_ids[i])), every other rank's slab = +0.0f.
// One AllReduce (F32 in / out, n_ranks * S * 2 elements) then gives every rank every candidate EXACTLY
// (x + 0 == x; ids < 2^24 are exact in F32). Requires 1 <= S <= 64, rank < n_ranks <= 2, vocab_begin < 2^24.
Status launch_nc_mtp_argmax_pack(CudaStream& stream, BufferView am_ids_i32, BufferView am_vals_f32, uint32_t S,
                                 uint32_t rank, uint32_t n_ranks, uint32_t vocab_begin, BufferView xchg_f32);

// Chain advance between draft depth `depth` and `depth + 1`:
//   gid[i]: merge of xchg[0..n_ranks-1][i] (lower rank wins ties, strict val_r > best) if xchg valid,
//           else vocab_begin + am_ids[i].
//   out_drafts[depth * S + i] = gid[i]                                           (always)
//   if depth + 1 < chain_depth:
//     tok_ids_next[i] = gid[i]
//     last(i)         = depth == 0 ? cu_seqlens[i + 1] - 1 : i  (cu_seqlens invalid at depth 0 => i)
//     tok_pos_next[i] = depth == 0 ? tok_pos[last(i)] + 1 : tok_pos_next[i] + 1
//     hin[i, :]       = hnext[last(i), :]                       (bit-exact BF16 row copy)
// At the final depth (depth == chain_depth - 1), only out_drafts is written.
struct NcMtpChainArgs {
    // Draft-id source.
    BufferView am_ids;                // I32 [S] rank-local argmax ids (single-rank mode)
    uint32_t   vocab_begin  = 0;      // single-rank mode: global id = vocab_begin + am_ids[i]
    BufferView xchg;                  // F32 [n_ranks][S][2] all-reduced candidates (valid => merge mode)
    uint32_t   n_ranks      = 1;      // merge mode: 1..2
    // Outputs / state.
    BufferView out_drafts;            // I32 [chain_depth * S]
    BufferView tok_ids_next;          // I32 [S]   next chained step's token_ids
    BufferView tok_pos;               // I32 [prev_rows] positions of the step just run (depth 0 only)
    BufferView tok_pos_next;          // I32 [S]   next chained step's tok_pos
    BufferView cu_seqlens;            // I32 [S + 1] of the step just run (depth 0 only; invalid => one row per seq)
    BufferView hnext;                 // BF16 [prev_rows, dim]  mtp_hnext of the step just run
    BufferView hin;                   // BF16 [S, dim]          mtp_hin of the next chained step
    uint32_t   S            = 0;      // sequences (1..64)
    uint32_t   dim          = 0;
    uint32_t   prev_rows    = 0;      // rows (T) of the step just run (depth >= 1: S)
    uint32_t   depth        = 0;      // draft depth just produced (0 .. chain_depth - 1)
    uint32_t   chain_depth  = 1;      // total drafts per sequence (>= 1; out_drafts holds chain_depth * S)
};

Status launch_nc_mtp_chain_advance(CudaStream& stream, const NcMtpChainArgs& a);

} // namespace stator::nemochonk
