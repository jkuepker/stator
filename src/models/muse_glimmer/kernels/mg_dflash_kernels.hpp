#pragma once

// src/models/muse_glimmer/kernels/mg_dflash_kernels.hpp — Muse-Glimmer DFlash-2 drafter kernels (sm_121a).
//
// Contract: docs/plans/2026-12-18-muse-glimmer-15-contract.md §5 (Muse-Glimmer-1.5-30B-NVFP4-assistant, W4A16_NVFP4,
// 5 layers, H 6656, I 19968, 32 Q / 8 KV heads, head_dim 128, block 16, non-causal block attention, grouped dynamic conv
// kernel 2 / group 16, candidate selector rank 256 / top-16). Every __global__ kernel carries the `mg_df_` prefix
// (mg_dflash_exact.cu) or `mg_dfm_` prefix (mg_dflash_mma.cu); scripts/check_kernel_prefixes.sh enforces `mg_`.
// SM121 has NO tcgen05 / TMEM: warp-level `mma.sync` only.
//
// Implemented by
//   * mg_dflash_exact.cu (IEEE-strict, NO fast math, explicit __f*_rn intrinsics, libdevice expf / tanhf, register-only
//     per-thread arrays => STACK:0 LOCAL:0, audited by mg_df_kernel_attrs_for_test): tap capture, grouped dynamic conv
//     (+ fused residual add), weighted per-head q/k RMSNorm + NeoX RoPE + KV-ring write, split-KV block attention over the
//     ring, BF16 linear, two-stage top-16 + list merge, candidate selector.
//   * mg_dflash_mma.cu (fast-math TU, CMake filename rule): BF16 W16A16 warp MMA m16n8k16 linear for the drafter's BF16
//     projections (rollback STATOR_NO_MG_DFLASH_MMA=1 => exact CUDA-core linear), and the fused W4A16 drafter kernels:
//     Q | K | V in one launch, gate + up + SwiGLU (rollback STATOR_NO_MG_DFLASH_FUSED=1) and lm_head -> top-16
//     without materialising the logits (rollback STATOR_NO_MG_DF_FUSED_HEAD=1).
//
// Reused from mg_kernels.hpp (NOT re-implemented): mg_rmsnorm_exact (standard x * w RMSNorm — every DFlash-2 norm is
// STANDARD, never 1 + w), mg_nvfp4_gemv_exact (W4A16 rows <= 16), mg_embed_nvfp4_exact (apply_embed_norm = false: the
// RAW target embedding), mg_swiglu_exact, mg_logit_softcap_exact, mg_argmax_exact.
//
// Conventions: identical to mg_kernels.hpp (BF16 = raw uint16 bits, RNE outputs, capture-safe launchers that validate on
// the host before enqueueing anything, rows == 0 => Ok no-op). `d_params` is a DEVICE pointer to a fixed-address
// MgDfStepParamsDev refreshed by ONE tiny async H2D before a graph replay; nullptr => the explicit host arguments are used
// (bitwise identical results for identical values).
//
// PURE C++20 header (no CUDA headers).

#include "mg_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace stator::muse_glimmer::kernels {

// ---------------------------------------------------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgDfMaxBlock      = 16;    // block rows (anchor + 15 masks)
inline constexpr uint32_t kMgDfTopK          = 16;    // top-k of the head / merge / selector candidates
inline constexpr uint32_t kMgDfAttnSplits    = 8;     // fixed split-KV count of the block attention (graph-stable grid)
inline constexpr uint32_t kMgDfTopChunks     = 64;    // stage-1 chunks of the top-16 (scratch [64][rows][16])
inline constexpr uint32_t kMgDfMaxSelRank    = 256;   // selector rank limit
inline constexpr uint32_t kMgDfMaxMergeLists = 64;    // lists of one merge call (stage 2 / TP gather)
inline constexpr uint32_t kMgDfHeadDim       = 128;
inline constexpr uint32_t kMgDfPackInts      = 1u + 2u * kMgDfTopK;  // [nk | ids[16] | probs[16] (float bits)]
inline constexpr uint32_t kMgDfHeadCtas      = 96;    // persistent CTAs of the fused lm_head -> top-16 (2 x 48 GB10 SMs)
static_assert(kMgDfHeadCtas <= 2u * kMgDfMaxMergeLists, "fused head lists merge in <= 2 groups + 1 final merge");

// ---------------------------------------------------------------------------------------------------------------------
// Device step parameters (fixed address; ONE async H2D per propose / graph-captured ingest)
// ---------------------------------------------------------------------------------------------------------------------
struct MgDfStepParamsDev {
    int32_t anchor_pos;               // position of row 0 (block anchor / first ingest row)
    int32_t rows;                     // informational (not read by any kernel)
    int32_t reserved[2];              // zero
    int32_t ids[kMgDfMaxBlock];       // block token ids [anchor, mask x 15] (read by mg_embed_nvfp4_exact)
};
static_assert(sizeof(MgDfStepParamsDev) == 80u, "MgDfStepParamsDev is 80 bytes");
static_assert(offsetof(MgDfStepParamsDev, anchor_pos) == 0u && offsetof(MgDfStepParamsDev, ids) == 16u,
              "MgDfStepParamsDev layout is pinned");
static_assert(std::is_trivially_copyable_v<MgDfStepParamsDev> && std::is_standard_layout_v<MgDfStepParamsDev>,
              "MgDfStepParamsDev must be a POD");

// ---------------------------------------------------------------------------------------------------------------------
// Pure helpers (constexpr: host launchers, device kernels via --expt-relaxed-constexpr, tests)
// ---------------------------------------------------------------------------------------------------------------------
// Lowest context position visible to block row 0: max(0, pos0 - (window - 1)); window 0 => pos0 (block only).
constexpr uint32_t mg_df_ctx_lo(uint32_t pos0, uint32_t window) noexcept {
    return window == 0u ? pos0 : (pos0 > window - 1u ? pos0 - (window - 1u) : 0u);
}
// Visibility of key position kp for block row r (query position pos0 + r):
//   causal     : kp <= q_pos && kp + window > q_pos
//   non-causal : kp >= pos0 (every block key, both directions) || kp + window > q_pos (context inside the window)
constexpr bool mg_df_attn_visible(uint32_t kp, uint32_t pos0, uint32_t r, uint32_t window, bool is_causal) noexcept {
    const uint32_t q_pos = pos0 + r;
    if (is_causal) return kp <= q_pos && uint64_t(kp) + window > q_pos;
    return kp >= pos0 || uint64_t(kp) + window > q_pos;
}
// Split j of the block attention covers keys [lo + j * len, min(lo + (j + 1) * len, end)), len = ceil(tot / splits).
constexpr uint32_t mg_df_attn_split_len(uint32_t tot_keys) noexcept {
    return (tot_keys + kMgDfAttnSplits - 1u) / kMgDfAttnSplits;
}
// partial_f32 bytes of mg_df_block_attn_exact: [q_heads][kMgDfAttnSplits][rows] x (m, l, o[128]).
constexpr uint64_t mg_df_attn_partial_bytes(uint32_t q_heads, uint32_t rows) noexcept {
    return 4ull * q_heads * kMgDfAttnSplits * rows * (2ull + kMgDfHeadDim);
}
// Strict total order of (value, id) candidates: larger value first, exact ties -> smaller id. NaN is sanitised to -inf
// BEFORE comparing (so every candidate is comparable). Shared by the top-16 kernels and the selector.
constexpr bool mg_df_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    return va > vb || (va == vb && ia < ib);
}
// Stage-1 scratch of mg_df_top16_exact (ids I32 + vals F32): kMgDfTopChunks * rows * 16 entries each.
constexpr uint64_t mg_df_top16_scratch_bytes(uint32_t rows) noexcept {
    return 8ull * kMgDfTopChunks * rows * kMgDfTopK;
}
// Scratch of mg_df_lm_head_top16_mma (ids I32 + vals F32): (kMgDfHeadCtas + 2) lists of rows * 16 entries each.
constexpr uint64_t mg_df_lm_head_top16_scratch_bytes(uint32_t rows) noexcept {
    return 8ull * (kMgDfHeadCtas + 2u) * rows * kMgDfTopK;
}

// ---------------------------------------------------------------------------------------------------------------------
// Launchers — mg_dflash_exact.cu
// ---------------------------------------------------------------------------------------------------------------------

// taps[r, tap_idx * hidden + c] = h[r, c] (taps row stride num_taps * hidden; == the drafter fc input column order).
//   hidden % 8 == 0, h / taps 16-byte aligned, rows <= kMgMaxPrefillRows, tap_idx < num_taps.
Status mg_df_capture_tap_exact(cudaStream_t stream, const uint16_t* h_bf16, uint16_t* taps_bf16, uint32_t rows,
                               uint32_t hidden, uint32_t tap_idx, uint32_t num_taps);

// Grouped dynamic causal conv over ONE block (row 0 has no predecessor), G = hidden / conv_g groups:
//   w_tap[t, c] = bf(base[side, tap, c]) + bf(kp[t, (side * conv_k + tap) * G + c / conv_g])        (FP32 add)
//   y[t, c]     = w_0 * x[t, c]  (+ w_1 * x[t - 1, c] when conv_k == 2 and t > 0)                (FP32 mul / add)
//   res_inout == nullptr : out[t, c] = bf16(y)
//   res_inout != nullptr : res_inout[t, c] = bf16(float(res) + float(bf16(y)))   (HF BF16 residual; out unused)
//   x: BF16 or F32 (x_dtype; an F32 x — e.g. the TP = 2 AllReduce sum — is first rounded to BF16, == the TP = 1 BF16
//   sub-layer output). kp [rows, 2 * conv_k * G] BF16 (kernel projection of the PRE-sub-layer normed input), base
//   [2, conv_k, hidden]. x must not alias out / res_inout. conv_k in {1, 2}, side in {0, 1}, hidden % conv_g == 0,
//   rows <= kMgMaxPrefillRows.
Status mg_df_dyn_conv_exact(cudaStream_t stream, const void* x, DType x_dtype, const uint16_t* kp_bf16,
                            const uint16_t* base_bf16, uint16_t* out_bf16, uint16_t* res_inout_bf16, uint32_t rows,
                            uint32_t hidden, uint32_t conv_k, uint32_t conv_g, uint32_t side);

// Weighted per-head RMSNorm (Qwen3 q_norm / k_norm: STANDARD x * w, shared [128] weights) + NeoX RoPE + KV ring write:
//   xn_d = (x_d * (1 / sqrt(mean(x^2) + eps))) * w_d (FP32); ang = float(pos) * inv_freq[d % 64];
//   (s, c) = mg_sincosf_bits_exact(ang); y_d = xn_d c - xn_{d+64} s (d < 64), xn_d c + xn_{d-64} s (d >= 64).
//   Row r (r in [first_row, rows)) has position pos = (d_params ? d_params->anchor_pos : pos0) + r (must be >= 0).
//   q_heads > 0: q_out[r, h * 128 + d] = bf16(y) of q_in. K heads: k_ring[(pos % ring_cap), kvh * 128 + d] = bf16(y);
//   V: v_ring[same] = v_in (raw copy). q_in [rows, q_heads * 128], k_in / v_in [rows, kv_heads * 128]; q_in / q_out /
//   q_norm may be nullptr when q_heads == 0 (context ingest). inv_freq: DEVICE F32 [64] (mg_rope_inv_freq_host).
//   rows - first_row <= ring_cap (no two written rows share a ring slot), rows <= kMgMaxPrefillRows.
Status mg_df_qk_norm_rope_ring_exact(cudaStream_t stream, const uint16_t* q_in_bf16, const uint16_t* k_in_bf16,
                                     const uint16_t* v_in_bf16, const uint16_t* q_norm_bf16,
                                     const uint16_t* k_norm_bf16, const float* inv_freq_f32, uint16_t* q_out_bf16,
                                     uint16_t* k_ring_bf16, uint16_t* v_ring_bf16, uint32_t rows, uint32_t first_row,
                                     uint32_t q_heads, uint32_t kv_heads, uint32_t ring_cap, float eps,
                                     const MgDfStepParamsDev* d_params, int32_t pos0);

// Split-KV GQA block attention over the KV ring (the block's own K / V must already be in the ring):
//   pos0 = d_params ? anchor_pos : anchor_pos arg; keys kp in [mg_df_ctx_lo(pos0, window), pos0 + rows) with
//   mg_df_attn_visible(kp, pos0, r, window, is_causal), read from ring slot kp % ring_cap, kv head h / (q_heads /
//   kv_heads). s = (q . k) (fixed lane order: lane holds dims 4 lane .. 4 lane + 3, fmaf chain, warp xor butterfly) *
//   softmax_scale; online softmax per split (libdevice expf), splits combined in order: out[r, h * 128 + d] = bf16(o / l)
//   (+0.0 when no key is visible). partial_f32 >= mg_df_attn_partial_bytes(q_heads, rows).
//   rows <= kMgDfMaxBlock, window + rows - 1 <= ring_cap, head_dim 128.
Status mg_df_block_attn_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_ring_bf16,
                              const uint16_t* v_ring_bf16, uint16_t* out_bf16, float* partial_f32,
                              uint64_t partial_bytes, uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                              uint32_t ring_cap, uint32_t window, bool is_causal, const MgDfStepParamsDev* d_params,
                              int32_t anchor_pos, float softmax_scale);

// BF16 linear: y[r, n] = sum_k x[r, k] * w[n, k] (FP32 fmaf: lane l takes 8-element chunks l, l + 32, ..., elements in
// order; warp xor butterfly). out BF16 (bf16(y)) or F32 (y) per out_dtype; ldo == 0 => n_rows. rows 1..16,
// k_cols % 8 == 0, x / w 16-byte aligned.
Status mg_df_linear_bf16_exact(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16, void* out,
                               DType out_dtype, uint32_t rows, uint32_t n_rows, uint32_t k_cols, uint32_t ldo = 0);

// Per-row top-16 of F32 logits [rows, ld] (first vocab_local columns) by mg_df_better (NaN -> -inf), DESCENDING:
//   out_ids [rows, 16] = vocab_offset + local id, out_vals [rows, 16] = value (slots beyond the available candidates:
//   id -1, value -inf). Two stages: kMgDfTopChunks chunks (16 selection passes each, register-only) into the scratch,
//   then the stage-2 list merge. scratch >= mg_df_top16_scratch_bytes(rows). rows <= kMgMaxRows.
Status mg_df_top16_exact(cudaStream_t stream, const float* logits_f32, uint32_t rows, uint32_t vocab_local, uint32_t ld,
                         int32_t vocab_offset, void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32,
                         float* out_vals_f32);

// Merge `nlists` candidate lists: list i, row r, slot j at ids[i * list_stride + r * 16 + j] (vals likewise) ->
// per-row top-16 of the union (ids < 0 are absent; NaN -> -inf), same output convention as mg_df_top16_exact.
// nlists 1..kMgDfMaxMergeLists, rows <= kMgMaxRows, list_stride >= rows * 16 (elements).
Status mg_df_top16_merge_exact(cudaStream_t stream, const int32_t* ids_i32, const float* vals_f32, uint32_t nlists,
                               uint64_t list_stride, uint32_t rows, int32_t* out_ids_i32, float* out_vals_f32);

// Pairwise candidate selector (greedy chain, one block):
//   prev_0 = d_params ? d_params->ids[0] : anchor_tok; for s = 0 .. k_draft - 1:
//     ph[i] = bf(pred_cb[prev_s, i]) * hp[s, i]   (0 when prev_s is not in [0, vocab))           i < sel_rank
//     l_j   = softcap(cand_vals[s, j]) + sum_i bf(succ_cb[cand_ids[s, j], i]) * ph[i]          (invalid id => absent)
//            softcap(v) = cap > 0 ? cap * tanhf((v * mult) / cap) : v * mult   (the target's logit transform)
//     pick = argmax_j l_j by mg_df_better (NaN -> -inf); prob_s = 1 / sum_j expf(l_j - l_pick); prev_{s+1} = pick.
//   A step with no valid candidate ends the chain. out_packed [kMgDfPackInts] I32: [0] = chain length nk, [1 + s] = id,
//   [17 + s] = float bits of prob_s; unused slots 0. hp: F32 [k_draft, sel_rank] (mg_df_linear_bf16_exact of the
//   final-normed rows with hidden_projection). cand rows stride 16. k_draft <= 16, sel_rank <= 256.
Status mg_df_candidate_selector_exact(cudaStream_t stream, const float* hp_f32, const uint16_t* pred_cb_bf16,
                                      const uint16_t* succ_cb_bf16, const int32_t* cand_ids_i32,
                                      const float* cand_vals_f32, int32_t anchor_tok, uint32_t k_draft,
                                      uint32_t vocab, uint32_t sel_rank, float mult, float cap,
                                      int32_t* out_packed_i32, const MgDfStepParamsDev* d_params = nullptr);

// Test-only resource audit over EVERY mg_df_* / mg_dfm_* kernel (cudaFuncGetAttributes): max localSizeBytes (must be
// 0), max numRegs, number of kernels inspected.
Status mg_df_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

// ---------------------------------------------------------------------------------------------------------------------
// Launchers — mg_dflash_mma.cu (fast-math TU; NOT bitwise to the GEMV, tolerance-tested)
// ---------------------------------------------------------------------------------------------------------------------
// BF16 W16A16 warp-MMA linear (mma.sync m16n8k16 .bf16 -> FP32; one warp per [16 rows x 8 columns] tile over the full
// K in ascending 16-steps): out[r, n] = sum_k x[r, k] * w[n, k], BF16 (RNE) or F32 per out_dtype, ldo == 0 => n_rows.
// Used for the drafter's BF16 projections (conv kernel projections, selector hidden projection). Deterministic but NOT
// bitwise equal to mg_df_linear_bf16_exact (rollback STATOR_NO_MG_DFLASH_MMA=1 selects the exact linear).
// rows 1..16, k_cols % 16 == 0, x / w 4-byte aligned, out must not alias x.
Status mg_dfm_linear_bf16_mma(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16, void* out,
                              DType out_dtype, uint32_t rows, uint32_t n_rows, uint32_t k_cols, uint32_t ldo = 0);

// Fused drafter Q | K | V NVFP4 projections (ONE launch, shared x): segment i (out_i != nullptr; a nullptr out skips
// the segment, e.g. Q during context ingest) gets out_i[r * w_i.n + n] = BF16 of the W4A16 warp MMA. Every segment uses
// the tiling mg_nvfp4_w4a16_r16_mma would pick for its own N (same K permutation, chunk -> warp map, left-to-right
// intra-CTA K reduction and non-ftz scalar-scale multiply) => BITWISE equal to three mg_nvfp4_w4a16_r16_mma(BF16)
// calls. Zero scratch, register-only fragments, STACK:0 LOCAL:0, NO tcgen05. rows 1..16; all present segments share
// w.k; each must be mg_nvfp4_w4a16_r16_mma_eligible(x, w) (else Unsupported: use the per-projection path); outputs
// must not alias x. Rollback (drafter): STATOR_NO_MG_DFLASH_FUSED=1.
Status mg_df_qkv_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& wq, uint16_t* q_out_bf16,
                           const MgNvfp4Weight& wk, uint16_t* k_out_bf16, const MgNvfp4Weight& wv,
                           uint16_t* v_out_bf16, uint32_t rows);

// Fused drafter gate + up + SwiGLU (ONE launch; every warp streams the gate AND up rows of the same 8 columns with
// shared x fragments, tiling of mg_nvfp4_w4a16_r16_mma for N = wg.n): g = bf16(W4A16(gate)), u = bf16(W4A16(up))
// (BITWISE the unfused BF16 intermediates), out[r * wg.n + n] = bf16((g * (1 / (1 + exp(-g)))) * u) — fast-math
// exp / reciprocal (this TU) => within ~1 BF16 ulp of mg_swiglu_exact, NOT bitwise. No [rows, I] gate / up round
// trip. rows 1..16; wg / wu share [N, K]; both eligible; out must not alias x. Rollback: STATOR_NO_MG_DFLASH_FUSED=1.
Status mg_df_gate_up_swiglu_w4a16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& wg,
                                      const MgNvfp4Weight& wu, uint16_t* out_bf16, uint32_t rows);

// Fused target lm_head shard -> per-row top-16 (the [rows, w.n] F32 logits are NEVER materialised):
//   logits[r, n] = W4A16 warp MMA of x row r with weight row n in the K order of mg_nvfp4_w4a16_mma_kernel<8, 1>
//   (64-column CTA tiles, no K split, non-ftz `mul.rn` by w.scalar_scale) => bitwise the unfused
//   mg_nvfp4_w4a16_r16_mma(F32) logits whenever w.n >= 12288 (every real vocab shard; smaller N picks a K-split tiling
//   there). A persistent grid of min(kMgDfHeadCtas, ceil(w.n / 64)) CTAs keeps a running per-row top-16 in shared
//   memory (FTZ-proof integer sort key: NaN -> -inf, -0 == +0, exact ties -> smaller id) and writes one list per CTA to
//   the scratch; mg_df_top16_merge_exact (<= 64 lists per call, one extra level above 64) merges them. Output ==
//   mg_df_top16_exact over those logits: out_ids [rows, 16] = vocab_offset + n, out_vals [rows, 16] (sanitized value
//   bits), descending; missing slots (-1, -inf). scratch >= mg_df_lm_head_top16_scratch_bytes(rows), 4-byte aligned.
//   rows 1..16, w eligible for mg_nvfp4_w4a16_r16_mma (else Unsupported). Rollback: STATOR_NO_MG_DF_FUSED_HEAD=1.
Status mg_df_lm_head_top16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, uint32_t rows,
                               int32_t vocab_offset, void* scratch, uint64_t scratch_bytes, int32_t* out_ids_i32,
                               float* out_vals_f32);

} // namespace stator::muse_glimmer::kernels
