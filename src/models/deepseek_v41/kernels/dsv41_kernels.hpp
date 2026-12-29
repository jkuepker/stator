#pragma once

// src/models/deepseek_v41/kernels/dsv41_kernels.hpp — Frozen CUDA kernel launch contracts for DeepSeek-V4.1-Flash-1214.
// All __global__ kernels in src/models/deepseek_v41/kernels/ MUST carry the `ds41_` prefix.
// Exact vs fast-math split (AGENTS.md §1.4):
//   - *_exact.cu: IEEE-strict (no --use_fast_math), bit-exact G0 rows-invariant for R = 1..8.
//   - *_mma.cu / *_prefill.cu: sm_121a warp-level MMA prefill kernels (no tcgen05/TMEM).

#include "../dsv41_constants.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::deepseek_v41::kernels {

// ============================================================================
// 1. EXL3 v3 `mul1` Linear & Fused MoE Kernels (ds41_exl3_exact.cu / ds41_exl3_mma.cu)
// ============================================================================

// Input pre-rotation: out_f16[r, :] = FWHT_128(in[r, :] * suh) / sqrt(128) in FP16.
// `in_bf16` is BF16 [rows, K] (or F32 when in_is_f32=true); `out_f16` is F16 [rows, K].
Status exl3_prerotate(CudaStream& stream,
                      const BufferView& in,
                      const BufferView& suh_f16,
                      const BufferView& out_f16,
                      uint32_t rows,
                      uint32_t k,
                      bool in_is_f32 = false);

// Output post-rotation: out[r, :] = FWHT_128(in_f32[r, :]) / sqrt(128) * svh.
// Writes BF16 [rows, N] (or F32 [rows, N] when out_is_f32=true). If `accum` is true, adds to existing `out`.
Status exl3_postrotate(CudaStream& stream,
                       const BufferView& in_f32,
                       const BufferView& svh_f16,
                       const BufferView& out,
                       uint32_t rows,
                       uint32_t n,
                       bool out_is_f32 = false,
                       bool accum = false);

// Full EXL3 v3 mul1 linear: y = x @ W  (x: BF16 [rows, K], y: BF16 or F32 [rows, N]).
// `scratch_f16` >= rows * K * 2 B; `scratch_f32` >= rows * N * 4 B.
// Dispatches to IEEE-strict rows-invariant exact kernel when `rows <= 8 || strict_exact`, else sm_121a MMA prefill.
Status exl3_linear(CudaStream& stream,
                   const BufferView& x_bf16,
                   const Exl3MatrixView& w,
                   const BufferView& y_out,
                   const BufferView& scratch_f16,
                   const BufferView& scratch_f32,
                   uint32_t rows,
                   bool out_is_f32 = false,
                   bool accum = false,
                   bool strict_exact = false);

// Exact 16x16 trellis tile unpacker to F16 [K, N] (primarily for unit tests & golden verification against reference).
Status exl3_unpack_wq_exact(CudaStream& stream,
                            const Exl3MatrixView& w,
                            const BufferView& wq_f16_out);

// Fused routed MoE EXL3 forward for one rank (`K = 5120`, `N_local = 1152`):
//   For each row r in [0, rows) and each slot s in [0, top_k):
//     e = expert_ids[r, s], wt = expert_weights[r, s]
//     g = min(x[r] @ W1[e], 10.0)
//     u = clamp(x[r] @ W3[e], -10.0, 10.0)
//     a = silu(g) * u
//     y_f32[r] += wt * (a @ W2[e])
// If `accum_y` is false, zeroes/overwrites `y_f32`; if true, adds into `y_f32` (e.g., on top of shared expert).
// `scratch` holds per-row pre-rotated/intermediate buffers (caller provides sufficient workspace via exl3_moe_scratch_bytes).
uint64_t exl3_moe_scratch_bytes(uint32_t rows, uint32_t k, uint32_t n_local, uint32_t top_k) noexcept;

Status exl3_moe_routed(CudaStream& stream,
                       const BufferView& x_bf16,          // BF16 [rows, K]
                       const BufferView& expert_ids_i32,  // I32 [rows, top_k]
                       const BufferView& expert_wts_f32,  // F32 [rows, top_k]
                       const Exl3ExpertBankView& w1,
                       const Exl3ExpertBankView& w3,
                       const Exl3ExpertBankView& w2,
                       const BufferView& y_f32,           // F32 [rows, K] (rank partial)
                       const BufferView& scratch,
                       uint32_t rows,
                       uint32_t top_k,
                       float swiglu_limit = kSwigluLimit,
                       bool accum_y = false,
                       bool strict_exact = false);

// Shared expert EXL3 forward (same asymmetric SwiGLU limit=10.0, weight=1.0, adds/writes to y_f32 [rows, K]).
Status exl3_moe_shared(CudaStream& stream,
                       const BufferView& x_bf16,
                       const Exl3MatrixView& w1,
                       const Exl3MatrixView& w3,
                       const Exl3MatrixView& w2,
                       const BufferView& y_f32,
                       const BufferView& scratch,
                       uint32_t rows,
                       float swiglu_limit = kSwigluLimit,
                       bool accum_y = false,
                       bool strict_exact = false);

// Grouped EXL3 linear across `num_groups` (1..8) contiguous slices of row-major input
// `x_bf16 [rows, num_groups, K]` -> `y_bf16 [rows, num_groups, N]` (all groups share K, N, k2, mul1).
// Eliminates group-major transpose copies and runs all groups in one fused launch pair.
Status exl3_grouped_linear(CudaStream& stream,
                           const BufferView& x_bf16,
                           const Exl3MatrixView* ws,
                           uint32_t num_groups,
                           const BufferView& y_bf16,
                           const BufferView& scratch_f16,
                           const BufferView& scratch_f32,
                           uint32_t rows,
                           bool strict_exact);

// ============================================================================
// 2. Single-Pass Delayed 4-Stream mHC & Exact RMSNorm (ds41_mhc_exact.cu)
// ============================================================================

// Exact FP64-accumulation RMSNorm (contract §2.3: q_norm, kv_norm, main_norm, mtp.2.norm).
// `w_f32` is F32 [dim]; `x_bf16` and `y_bf16` are BF16 [rows, dim] (in-place allowed).
Status rmsnorm_fp64_exact(CudaStream& stream,
                          const BufferView& x_bf16,
                          const BufferView& w_f32,
                          const BufferView& y_bf16,
                          uint32_t rows,
                          uint32_t dim,
                          float eps = kRmsNormEps);

// Replicate embedding e[rows, D] -> 4-stream X[rows, 4*D] (BF16).
Status mhc_init_streams(CudaStream& stream,
                        const BufferView& embed_bf16,
                        const BufferView& streams_bf16,
                        uint32_t rows,
                        uint32_t d_model = kHiddenSize);

// Post-only update (used before Engram layers 1 & 14 and at final boundary):
//   branch = bf16(sum_{r=0..tp_world-1} fp32(gathered_partials[r]))
//   X'_j   = bf16(post[j] * branch + sum_i comb[i,j] * X_i)
// Optionally writes DSpark stream mean tap_out = bf16(0.25 * sum_j X'_j) when tap_out.valid().
Status mhc_post_only(CudaStream& stream,
                     const BufferView& streams_bf16,      // BF16 [rows, 4*D] in/out
                     const BufferView& gathered_partials, // BF16 [tp_world, rows, D] (or F32 if partials_f32=true)
                     const BufferView& prev_post_f32,     // F32 [rows, 4]
                     const BufferView& prev_comb_f32,     // F32 [rows, 16]
                     const BufferView& tap_out_bf16,      // optional BF16 [rows, D]
                     uint32_t rows,
                     uint32_t tp_world,
                     bool partials_f32 = false);

// Site-only: collapse streams with prev_pre (or stream 0 if prev_pre is empty), RMSNorm -> u_out,
// and compute next site's (next_pre, next_post, next_comb) via fn/base/scale + 20-step Sinkhorn.
Status mhc_site_only(CudaStream& stream,
                     const BufferView& streams_bf16,   // BF16 [rows, 4*D]
                     const BufferView& prev_pre_f32,   // optional F32 [rows, 4] (empty => stream 0)
                     const BufferView& norm_w_f32,     // F32 [D]
                     const BufferView& fn_f32,         // F32 [24, 4*D]
                     const BufferView& base_f32,       // F32 [24]
                     const BufferView& scale_f32,      // F32 [3]
                     const BufferView& u_out_bf16,     // BF16 [rows, D]
                     const BufferView& next_pre_f32,   // F32 [rows, 4]
                     const BufferView& next_post_f32,  // F32 [rows, 4]
                     const BufferView& next_comb_f32,  // F32 [rows, 16]
                     uint32_t rows,
                     const BufferView& rinv_scratch_f32 = BufferView{});  // see mhc_boundary_fused

// Fused mHC boundary: post_only + optional DSpark tap + site_only in minimal memory passes.
// rinv_scratch_f32 (optional F32 [rows]) selects the Wave 7 prefill path: 256-row slices keep each slice's streams in
// the 24 MiB L2 between the post / collapse kernel and the coefficient projection, which is register-blocked 4 rows x 8
// coefficients and computes the stream RMS once per row. Every output is 0-bit identical to the path without it.
Status mhc_boundary_fused(CudaStream& stream,
                          const BufferView& streams_bf16,
                          const BufferView& gathered_partials,
                          const BufferView& prev_pre_f32,
                          const BufferView& prev_post_f32,
                          const BufferView& prev_comb_f32,
                          const BufferView& norm_w_f32,
                          const BufferView& fn_f32,
                          const BufferView& base_f32,
                          const BufferView& scale_f32,
                          const BufferView& u_out_bf16,
                          const BufferView& next_pre_f32,
                          const BufferView& next_post_f32,
                          const BufferView& next_comb_f32,
                          const BufferView& tap_out_bf16,
                          uint32_t rows,
                          uint32_t tp_world,
                          bool partials_f32 = false,
                          const BufferView& rinv_scratch_f32 = BufferView{});

// Final boundary: post_only + collapse(X', prev_pre) -> hidden_out (pre-norm BF16) + RMSNorm -> normed_out (BF16).
Status mhc_final_boundary(CudaStream& stream,
                          const BufferView& streams_bf16,
                          const BufferView& gathered_partials,
                          const BufferView& prev_pre_f32,
                          const BufferView& prev_post_f32,
                          const BufferView& prev_comb_f32,
                          const BufferView& final_norm_w_f32,
                          const BufferView& hidden_out_bf16,  // BF16 [rows, D] (pre-norm; saved for DSpark conf)
                          const BufferView& normed_out_bf16,  // BF16 [rows, D]
                          uint32_t rows,
                          uint32_t tp_world,
                          bool partials_f32 = false);

// Vectorized IEEE RNE F32 -> BF16 cast (`count` elements; used for BF16 MoE AllGather on TP=2).
Status cast_f32_to_bf16(CudaStream& stream,
                        const BufferView& in_f32,
                        const BufferView& out_bf16,
                        uint64_t count);

// ============================================================================
// 3. MoE Router (`sqrtsoftplus` + `noaux_tc`) (ds41_moe_route_exact.cu)
// ============================================================================

// Computes router logits x @ gate_w^T, stable sqrt(softplus(z)), top-K by (s + bias) tie-broken by lower id,
// and normalized weights * routed_scaling_factor (1.5).
Status moe_route_sqrtsoftplus(CudaStream& stream,
                              const BufferView& x_bf16,         // BF16 [rows, 5120]
                              const BufferView& gate_w_bf16,    // BF16 [E, 5120]
                              const BufferView& gate_bias_f32,  // F32 [E]
                              const BufferView& topk_ids_i32,   // I32 [rows, top_k]
                              const BufferView& topk_wts_f32,   // F32 [rows, top_k]
                              uint32_t rows,
                              uint32_t num_experts,
                              uint32_t top_k,
                              float scaling_factor = kRoutedScaleFactor);

// Wave 7 prefill router: logits through the BF16 tensor-core GEMM into logits_scratch_f32 (F32 [rows, E]), then a
// warp-per-row top-k with the same score / tie-break / FP64 normalisation. NOT rows-exact against the FP32 router
// (GEMM accumulation order), so callers use it for non-strict prefill only. rows <= 8, E > 384 or top_k > 32 forward to
// moe_route_sqrtsoftplus.
Status moe_route_sqrtsoftplus_tc(CudaStream& stream,
                                 const BufferView& x_bf16,
                                 const BufferView& gate_w_bf16,
                                 const BufferView& gate_bias_f32,
                                 const BufferView& logits_scratch_f32,
                                 const BufferView& topk_ids_i32,
                                 const BufferView& topk_wts_f32,
                                 uint32_t rows,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 float scaling_factor = kRoutedScaleFactor);

// Plain F16/BF16 linear y = x @ W^T (W is F16 or BF16 [N, K], x is BF16 [rows, K], y is BF16 or F32 [rows, N]).
// Used for plain-float 1214 tensors: engram.wkv, compressor.{wkv,wgate}, indexer.{wk,weights_proj}.
Status plain_linear(CudaStream& stream,
                    const BufferView& x_bf16,
                    const BufferView& w_mat,     // [N, K] row-major
                    const BufferView& y_out,
                    uint32_t rows,
                    uint32_t k,
                    uint32_t n,
                    bool w_is_f16 = true,
                    bool out_is_f32 = false);

// ============================================================================
// 4. CSA2 Attention, Compressor, RoPE/YaRN & Hierarchical Indexer (ds41_csa2_exact.cu / ds41_csa2_prefill.cu)
// ============================================================================

// Precompute 32 inverse pair frequencies (F32 [32]) on host for plain RoPE (ratio==0) or DeepSeek YaRN (ratio>0).
void compute_rope_inv_freq(bool use_yarn, float out_inv_freq[32]) noexcept;

// Apply GPT-J interleaved RoPE to last 64 dims of `x_bf16` [rows, num_heads, head_dim] in-place at `positions_i32[rows]`.
// `inverse=true` flips sin sign (used on attention output).
Status apply_rope_gptj(CudaStream& stream,
                       const BufferView& x_bf16,
                       const BufferView& inv_freq_f32,  // F32 [32]
                       const BufferView& positions_i32, // I32 [rows]
                       uint32_t rows,
                       uint32_t num_heads,
                       uint32_t head_dim,
                       bool inverse = false);

// Quantize BF16 [rows, 512] -> 584-byte FP8+BF16 KV records written to ring or compressed KV table at `dst_indices_i32[rows]`.
// Applies forward RoPE to last 64 dims at `rope_positions_i32[rows]` before quantizing.
Status kv_rope_and_quantize_584(CudaStream& stream,
                                const BufferView& kv_bf16,            // BF16 [rows, 512]
                                const BufferView& inv_freq_f32,       // F32 [32]
                                const BufferView& rope_positions_i32, // I32 [rows]
                                const BufferView& dst_indices_i32,    // I32 [rows] (slot index; <0 skips write)
                                const BufferView& kv_pool_u8,         // U8 [capacity, 584]
                                uint32_t rows);

// Compressor step for kv_source layers:
//   ratio == 2 (layers 2, 8, 14): 2-way softmax pool with 1-row `carry_f32 [1024]` (`[kv_c | sc_c]`),
//     emits closed groups on odd positions -> comp_norm -> compressed KV (584 B) & index key (BF16 [128]).
//   ratio == 1 (layer 20): every position closes -> comp_norm -> compressed KV (584 B) & index key (BF16 [128]).
Status csa2_compress_and_store(CudaStream& stream,
                               const BufferView& kv_c_f32,        // F32 [rows, 512]
                               const BufferView& sc_c_f32,        // F32 [rows, 512] (empty for ratio==1)
                               const BufferView& carry_f32,       // F32 [1024] in/out (empty for ratio==1)
                               const BufferView& comp_norm_f32,   // F32 [512]
                               const BufferView& idx_wk_f16,      // F16 [128, 512]
                               const BufferView& idx_knorm_f32,   // F32 [128]
                               const BufferView& inv_freq_f32,    // F32 [32] (YaRN)
                               const BufferView& positions_i32,   // I32 [rows]
                               const BufferView& comp_kv_pool_u8, // U8 [max_comp_rows, 584]
                               const BufferView& ikeys_bf16,      // BF16 [max_comp_rows, 128]
                               uint32_t rows,
                               uint32_t compress_ratio);

// Hierarchical Lightning Indexer (`index_source` layers 2,8,14,20,24,28,32,36):
//   - If `reads_cands` is false: scores all visible `j in [0, floor((q+1)/ratio))`.
//   - If `reads_cands` is true (layers 24,28,32,36): scores only positions in `cand_blocks_i32 [rows, 2048]` (each block = 8 pos).
//   - Always writes ascending sorted top-512 positions (-1 padded) into `topk_pos_i32 [rows, 512]`.
//   - If `writes_cands` is true (layer 20): also writes ascending sorted top-2048 block ids (newest block pinned +inf) into `cand_blocks_i32`.
Status csa2_lightning_indexer(CudaStream& stream,
                              const BufferView& q_idx_bf16,      // BF16 [rows, 32, 128] (already RoPE'd)
                              const BufferView& w_idx_bf16,      // BF16 [rows, 32]
                              const BufferView& ikeys_bf16,      // BF16 [max_comp_rows, 128]
                              const BufferView& positions_i32,   // I32 [rows]
                              const BufferView& topk_pos_i32,    // I32 [rows, 512] out
                              const BufferView& cand_blocks_i32, // I32 [rows, 2048] in (reindex) or out (layer 20)
                              const BufferView& scratch_f32,     // workspace for scores
                              uint32_t rows,
                              uint32_t compress_ratio,
                              bool writes_cands,
                              bool reads_cands);

// CSA2 Attention Core (contract §3.5):
//   For each row r at position q and each local head h in [0, local_heads) (32 for TP=2, 64 for TP=1):
//     Attends over selected compressed KV rows (`topk_pos_i32[r, 0..511]`, skipped if `comp_kv_pool_u8` empty)
//     PLUS SWA ring rows in `[swa_lo, swa_hi]` (causal `[max(min_swa_pos, q-127), q]` or DSpark non-causal `[P, P+N-1]`).
//     Applies per-head `attn_sink_f32[h]` AND **inverse RoPE** at `q` on last 64 dims of output!
//   Writes `out_bf16 [rows, local_heads, 512]`.
Status csa2_attention(CudaStream& stream,
                      const BufferView& q_bf16,          // BF16 [rows, local_heads, 512] (already RoPE'd)
                      const BufferView& swa_ring_u8,     // U8 [swa_ring_size, 584]
                      const BufferView& comp_kv_pool_u8, // optional U8 [max_comp_rows, 584]
                      const BufferView& topk_pos_i32,    // optional I32 [rows, 512]
                      const BufferView& attn_sink_f32,   // F32 [local_heads]
                      const BufferView& inv_freq_f32,    // F32 [32]
                      const BufferView& positions_i32,   // I32 [rows]
                      const BufferView& out_bf16,        // BF16 [rows, local_heads, 512]
                      uint32_t rows,
                      uint32_t local_heads,
                      uint32_t swa_ring_size,
                      int32_t  min_swa_pos,              // CED decoder replay lower bound R_0 (0 normally)
                      bool     non_causal_block = false, // true for DSpark 5-token draft block
                      int32_t  block_start_pos  = 0,     // P for DSpark non-causal block
                      uint32_t block_len        = 0,     // N=5 for DSpark non-causal block
                      bool     strict_exact     = false);

// ============================================================================
// 5. Engram Dequant & Gated Stream Fusion (ds41_engram_exact.cu)
// ============================================================================

// Dequantize gathered raw NVMe records `raw_u8 [rows, 24, 264]` -> `out_bf16 [rows, 6144]` (contract §5.3).
Status engram_dequant_rows(CudaStream& stream,
                           const BufferView& raw_u8,
                           const BufferView& out_bf16,
                           uint32_t rows);

// Gated 4-stream fusion in-place on `streams_bf16 [rows, 4*5120]` (contract §5.4):
//   `kv_bf16` is [rows, 5*5120] (`[key_0..key_3 | val]`), `qk_f32` is pre-multiplied [4, 5120],
//   `keep_mask_u8` is optional [rows] (1=text, 0=image; empty => all 1).
Status engram_gated_fuse(CudaStream& stream,
                         const BufferView& streams_bf16,
                         const BufferView& kv_bf16,
                         const BufferView& qk_f32,
                         const BufferView& keep_mask_u8,
                         uint32_t rows);

// ============================================================================
// 6. Embedding, Logit Top-K & DSpark Markov/Confidence Kernels (ds41_dspark_exact.cu)
// ============================================================================

// Vocab-sharded BF16 embedding lookup: if token_id in [vocab_lo, vocab_lo + vocab_count), copies row; else zeroes row.
Status embed_lookup_sharded(CudaStream& stream,
                            const BufferView& token_ids_i32,
                            const BufferView& embed_w_bf16,  // BF16 [vocab_count, D]
                            const BufferView& out_bf16,      // BF16 [rows, D]
                            uint32_t rows,
                            uint32_t d_model,
                            int32_t  vocab_lo,
                            uint32_t vocab_count);

// Local top-K candidate extraction per row from sharded FP32 logits [rows, vocab_local] (desc val, asc global_id).
Status logits_topk_local(CudaStream& stream,
                         const BufferView& logits_f32,     // F32 [rows, vocab_local]
                         const BufferView& out_vals_f32,   // F32 [rows, k]
                         const BufferView& out_ids_i32,    // I32 [rows, k] (global ids = vocab_lo + local)
                         uint32_t rows,
                         uint32_t vocab_local,
                         int32_t  vocab_lo,
                         uint32_t k);

// DSpark sequential Markov + confidence evaluation over gathered top-C candidates (contract §6.3, N=5 draft tokens).
// Runs on device in 1 tiny launch (zero host roundtrips between Markov steps).
Status dspark_markov_draft(CudaStream& stream,
                           const BufferView& cand_ids_i32,     // I32 [block_size, num_cands]
                           const BufferView& cand_logits_f32,  // F32 [block_size, num_cands]
                           const BufferView& hidden_bf16,      // BF16 [block_size, 5120] (pre-norm)
                           const BufferView& markov_w1_bf16,   // BF16 [V, 256]
                           const BufferView& markov_w2_bf16,   // BF16 [V, 256]
                           const BufferView& conf_w_f32,       // F32 [5376]
                           const BufferView& out_draft_ids,    // I32 [block_size]
                           const BufferView& out_confs_f32,    // F32 [block_size]
                           int32_t  anchor_token_id,
                           uint32_t block_size,
                           uint32_t num_cands);

} // namespace stator::deepseek_v41::kernels
