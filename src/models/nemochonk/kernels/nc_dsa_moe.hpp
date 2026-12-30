#pragma once

// src/models/nemochonk/kernels/nc_dsa_moe.hpp — NemoChonk (`nc_*`) DSA sparse-MQA, lightning indexer,
// Clamped ReLU^2, sigmoid top-K router, and OCP MXFP4 (E2M1 + UE8M0 block-32) Shortcut Latent MoE kernels
// for NVIDIA Blackwell (`sm_121a`, zero tcgen05/TMEM).
//
// PURE C++20 header: ZERO <cuda_runtime.h> leakage.
//   * IEEE-strict kernels live in `nc_dsa_moe_exact.cu` (compiled with `--ftz=false --prec-div=true --prec-sqrt=true`).
//   * Fast-math grouped BF16 MMA prefill lives in `nc_prefill_mma.cu` (compiled with `--use_fast_math`).
//
// Conventions (all launchers):
//   * BF16 tensors are raw uint16 bit patterns (IEEE RNE on store, NaN -> quiet NaN). F32 / I32 are native.
//   * Every launcher validates shapes / view sizes / alignment and returns Status::Err(InvalidArgument | Unsupported)
//     instead of aborting. `num_tokens == 0` (or `num_elems == 0`) is a no-op returning Status::Ok().
//   * CudaGraph-safe: zero host reads of device data, zero host sync, zero allocations; grids are sized from
//     host-known upper bounds and kernels early-exit on device (`tok_pos`, `tok_slot`, page-table entries, counts).
//   * Determinism: every output element has a fixed FP32 summation order (no float atomics). `nc_mxfp4_moe_forward`
//     and `nc_mxfp4_moe_small_dedup` are 0-bit identical across all T; `nc_dsa_sparse_mqa_splitk` uses fixed S=16
//     splits across T=1..16 so it is 0-bit rows-exact across T=1..16.
//   * Attention is BF16 x BF16 -> FP32 accumulation (optional per-row FP8 E4M3FN KV is storage-only, dequantized
//     to FP32 on load before any dot product / softmax / PV accumulation).
//   * Paged KV: `tok_slot[t] < 0` or `tok_pos[t] < 0` marks a padding token (skipped / zero output); page-table
//     entries outside `[0, num_pages)` are skipped. `num_pages` is derived from slab view sizes, `num_slots` from
//     `page_table_i32.size / (4 * max_pages_per_slot)`.

#include "stator/cuda_ctx.hpp"

#include <cstdint>

namespace stator::nemochonk {

// ---- Limits enforced by the launchers ---------------------------------------------------------------------------
inline constexpr uint32_t kNcRouterMaxExperts        = 512u;  // router: one warp per token, E / 32 keys per lane
inline constexpr uint32_t kNcRouterMaxTopk           = 32u;   // router: winner k is held by lane k
inline constexpr uint32_t kNcMoeDecodeMaxTokens      = 16u;   // T <= 16 decode threshold
inline constexpr uint32_t kNcMoeMaxDim               = 4096u; // k_in, n_inter_local (F32 smem staging of one input row)
inline constexpr uint32_t kNcIdxMaxHeads             = 8u;    // indexer idx_n_heads
inline constexpr uint32_t kNcIdxMaxHeadDim           = 256u;  // indexer idx_head_dim (multiple of 8)
inline constexpr uint32_t kNcMqaSplitkMaxTokens      = 16u;   // Split-K DSA decode MQA token cap
inline constexpr uint32_t kNcMqaSplitkSplits         = 16u;   // fixed split count across T=1..16 (rows-exact)
inline constexpr uint32_t kNcMoeSmallDedupMinTokens  = 2u;    // small-M deduplicated MXFP4 MoE min tokens
inline constexpr uint32_t kNcMoeSmallDedupMaxTokens  = 32u;   // small-M deduplicated MXFP4 MoE max tokens
inline constexpr uint32_t kNcMoeSmallDedupTileM      = 4u;    // pairs processed per weight-reuse register tile
inline constexpr uint32_t kNcMoeSmallDedupMaxPairs   = 1024u; // T * topk cap for 1-block smem bucketing
inline constexpr uint32_t kNcMoeTileM                = 128u;  // grouped MMA prefill tile height (pairs per tile)

inline constexpr uint64_t nc_moe_align256(uint64_t b) noexcept {
    return (b + 255u) & ~uint64_t(255u);
}

// Exact workspace for the SIMT MoE (`nc_mxfp4_moe_forward` & `nc_mxfp4_moe_small_dedup`):
// F32 stage-1 intermediate `inter[T * topk, n_inter_local]` followed by F32 unweighted stage-2 partials
// `part[T * topk, k_in]`. `k_in` defaults to `kNcMoeMaxDim` for callers sizing scratch before knowing latent width.
inline constexpr uint64_t nc_mxfp4_moe_workspace_bytes(uint32_t num_tokens, uint32_t topk, uint32_t n_inter_local,
                                                       uint32_t k_in = kNcMoeMaxDim) noexcept {
    return uint64_t(num_tokens) * uint64_t(topk) * (uint64_t(n_inter_local) + uint64_t(k_in)) * 4u;
}

// Upper bound on (expert, 32-pair) tiles of P pairs over E experts: sum_e ceil(c_e / 32) <= floor(P / 32) + min(E, P).
inline constexpr uint64_t nc_mxfp4_moe_grouped_max_tiles(uint64_t pairs, uint32_t num_experts) noexcept {
    return pairs / kNcMoeTileM + (pairs < num_experts ? pairs : uint64_t(num_experts));
}

// Exact workspace of `nc_mxfp4_moe_forward_grouped`, every region 256 B aligned:
//   BF16 path: inter BF16 [P, n_inter] | part BF16 [P, k_in] | sorted U32 [P] | pair_pos U32 [P] |
//              cnt U32 [E] | offs U32 [E + 1] | scal U32 [4] | tiles uint2 [max_tiles]
//   Wave 10 E4M3+UE8M0 path (reuses the first region):
//              inter_e4m3 U8 [P, n_inter] | inter_ue8m0 U8 [P, n_inter/32] | x_e4m3 U8 [T, k_in] |
//              x_ue8m0 U8 [T, k_in/32]
// Sized to max(bf16_inter, e4m3_inter_plus_x) so toggling `STATOR_NO_NC_W10_MOE_E4M3_INTER=1` needs no realloc.
inline constexpr uint64_t nc_mxfp4_moe_grouped_e4m3_inter_bytes(uint32_t num_tokens, uint32_t topk,
                                                                uint32_t n_inter_local, uint32_t k_in) noexcept {
    const uint64_t T = uint64_t(num_tokens);
    const uint64_t P = T * topk;
    return nc_moe_align256(P * n_inter_local) + nc_moe_align256(P * (n_inter_local / 32u)) +
           nc_moe_align256(T * k_in) + nc_moe_align256(T * (k_in / 32u));
}

inline constexpr uint64_t nc_mxfp4_moe_grouped_workspace_bytes(uint32_t num_tokens, uint32_t topk,
                                                               uint32_t n_inter_local, uint32_t k_in,
                                                               uint32_t num_experts) noexcept {
    const uint64_t P         = uint64_t(num_tokens) * topk;
    const uint64_t bf16_blk  = nc_moe_align256(P * n_inter_local * 2u);
    const uint64_t e4m3_blk  = nc_mxfp4_moe_grouped_e4m3_inter_bytes(num_tokens, topk, n_inter_local, k_in);
    const uint64_t inter_blk = (bf16_blk >= e4m3_blk) ? bf16_blk : e4m3_blk;
    return inter_blk + nc_moe_align256(P * k_in * 2u) + 2u * nc_moe_align256(P * 4u) +
           nc_moe_align256(uint64_t(num_experts) * 4u) + nc_moe_align256((uint64_t(num_experts) + 1u) * 4u) +
           nc_moe_align256(16u) + nc_moe_align256(nc_mxfp4_moe_grouped_max_tiles(P, num_experts) * 8u);
}

// True iff `nc_mxfp4_moe_forward_grouped` supports this geometry.
inline constexpr bool nc_mxfp4_moe_grouped_supported(uint32_t num_experts, uint32_t k_in,
                                                     uint32_t n_inter_local) noexcept {
    return num_experts >= 1u && num_experts <= kNcRouterMaxExperts && k_in % 128u == 0u && n_inter_local % 128u == 0u &&
           k_in <= kNcMoeMaxDim && n_inter_local <= kNcMoeMaxDim && k_in > 0u && n_inter_local > 0u;
}

// Exact scratch bytes for Split-K DSA decode MQA (`nc_dsa_sparse_mqa_splitk`), every region 256 B aligned:
//   partial_o F32 [T, Hq, S, hd] | partial_m F32 [T, Hq, S] | partial_l F32 [T, Hq, S]   (S = kNcMqaSplitkSplits = 16)
inline constexpr uint64_t nc_dsa_mqa_splitk_scratch_bytes(uint32_t max_tokens, uint32_t hq_local,
                                                          uint32_t hd) noexcept {
    const uint64_t slots = uint64_t(max_tokens) * uint64_t(hq_local) * uint64_t(kNcMqaSplitkSplits);
    return nc_moe_align256(slots * uint64_t(hd) * 4u) + 2u * nc_moe_align256(slots * 4u);
}

// True iff small-M (`2 <= T <= 32`) expert-deduplicated MXFP4 MoE supports this routing geometry.
inline constexpr bool nc_mxfp4_moe_small_dedup_supported(uint32_t num_tokens, uint32_t num_experts,
                                                         uint32_t topk) noexcept {
    return num_tokens >= kNcMoeSmallDedupMinTokens && num_tokens <= kNcMoeSmallDedupMaxTokens && num_experts >= 1u &&
           num_experts <= kNcRouterMaxExperts && topk >= 1u && topk <= kNcRouterMaxTopk &&
           uint64_t(num_tokens) * uint64_t(topk) <= kNcMoeSmallDedupMaxPairs;
}

// Exact metadata scratch bytes for small-M (`2 <= T <= 32`) expert-deduplicated MXFP4 MoE
// (`nc_mxfp4_moe_small_dedup`), 256 B aligned regions (separate from `workspace_f32` which holds inter + part):
//   unique_eid U32 [P] | bucket_off U32 [P] | bucket_cnt U32 [P] | pair_list U32 [P] | d_u_count U32 [4]
inline constexpr uint64_t nc_mxfp4_moe_small_dedup_scratch_bytes(uint32_t max_tokens, uint32_t topk) noexcept {
    const uint64_t P = uint64_t(max_tokens) * uint64_t(topk);
    return 4u * nc_moe_align256(P * 4u) + nc_moe_align256(16u);
}

// Rollback env knobs (latched once on first call; test override wins: -1 = env/default, 0 = off, other = on):
//   STATOR_NO_NC_MQA_SPLITK=1  -> disables split-K decode MQA (falls back to single-pass `nc_dsa_sparse_mqa`)
//   STATOR_NO_NC_MOE_DEDUP=1   -> disables small-M dedup MoE (falls back to `nc_mxfp4_moe_forward`)
//   STATOR_NO_NC_MOE_MXF8F4=1  -> disables native sm_121a `mxf8f6f4` (`e4m3 x e2m1`, `m16n8k32`, `UE8M0`) grouped MoE
//                                 prefill (falls back to BF16 `m16n8k16` grouped MMA)
//   STATOR_NO_NC_SPARSE_W2=1   -> disables exact ReLU^2 activation-sparse Stage-2 W2 zero-block skip
bool nc_mqa_splitk_enabled() noexcept;
void nc_set_mqa_splitk_override_for_test(int mode) noexcept;
bool nc_moe_dedup_enabled() noexcept;
void nc_set_moe_dedup_override_for_test(int mode) noexcept;
bool nc_moe_mxf8f4_enabled() noexcept;
void nc_set_moe_mxf8f4_override_for_test(int mode) noexcept;
bool nc_moe_mxf8f4_device_supported() noexcept;
// Wave 10: pre-quantized E4M3+UE8M0 `moe_z` + Stage-1 direct E4M3+UE8M0 `inter` output (default ON when mxf8f4 is
// active; rollback `STATOR_NO_NC_W10_MOE_E4M3_INTER=1` restores BF16 `inter` + on-the-fly quantization).
bool nc_moe_e4m3_inter_enabled() noexcept;
void nc_set_moe_e4m3_inter_override_for_test(int mode) noexcept;
bool nc_moe_sparse_w2_enabled() noexcept;
void nc_set_moe_sparse_w2_override_for_test(int mode) noexcept;
// Opt-in 4-wide activation-group skip inside Stage-2 W2 (default OFF; 32-wide skip stays default ON; both 0-bit
// identical to dense): STATOR_NC_W7_SPARSE_W2_4W=1 enables; STATOR_NO_NC_W7_SPARSE_W2_4W=1 forces off.
bool nc_moe_sparse_w2_4w_enabled() noexcept;
void nc_set_moe_sparse_w2_4w_override_for_test(int mode) noexcept;

// out[i] = bf16(pow(max(0.0f, clamp_scale * tanhf(f32(in[i]) / clamp_scale)), 2))   (clamp_scale > 0, finite)
Status nc_clamped_relu2_bf16(CudaStream& stream, BufferView in_bf16, BufferView out_bf16, uint64_t num_elems,
                             float clamp_scale);

// Router top-K (NemoChonk: E=512, topk=10, routed_scale=3.16f, bias_on_logits=false).
// scores = sigmoid(logits_f32[t, e]); keys = bias_on_logits ? logits + bias : scores + bias; NaN keys -> +inf;
// order key desc, expert id asc (lower id wins ties); weights = scores[ids] / sum_k(scores[ids]) * routed_scale
// with the sum taken sequentially in k order (k = selection order). Requires 1 <= E <= 512, 1 <= topk <= min(32, E).
Status nc_moe_router_topk(CudaStream& stream, BufferView logits_f32, BufferView biases_f32, BufferView topk_ids_i32,
                          BufferView topk_weights_f32, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                          float routed_scale, bool bias_on_logits);

// OCP MXFP4 E2M1 + UE8M0 block-32 dequant -> F32 [rows, packed_cols * 2]. Low nibble = col 2j, high nibble = col 2j+1.
// LUT {0,0.5,1,1.5,2,3,4,6,-0,-0.5,-1,-1.5,-2,-3,-4,-6}; scale = bit_cast<float>(uint32_t(scales_u8[row, blk]) << 23)
// (literal: u8 = 0 -> 0.0f, u8 = 255 -> +inf, so a 0-nibble in a 255-scaled block yields NaN).
// Requires packed_cols % 16 == 0 (whole 32-element blocks per row), packed 4 B and out 16 B aligned.
Status nc_mxfp4_dequant_to_f32(CudaStream& stream, BufferView packed_u8, BufferView scales_ue8m0_u8, BufferView out_f32,
                               uint64_t rows, uint64_t packed_cols);

// Shortcut Latent MoE on MXFP4 experts (IEEE-strict rows-exact SIMT path).
// x_bf16 [T, k_in] (k_in = 768); w1_packed [E, n_inter_local, k_in/2] U8, w1_scale [E, n_inter_local, k_in/32];
// w2_packed [E, k_in, n_inter_local/2], w2_scale [E, k_in, n_inter_local/32];
// workspace_f32 >= nc_mxfp4_moe_workspace_bytes(T, topk, n_inter_local, k_in) bytes (16 B aligned).
// Stage1: inter[t,k,:] = clamped_relu2(x[t] @ W1[eid]^T, clamp_scale) (kept in F32).
// Stage2: part[t,k,:]  = inter[t,k,:] @ W2[eid]^T (F32).
// Reduce: out[t,:]     = bf16(sum_k topk_weights[t,k] * part[t,k,:]) (k summed in ascending order).
// Pairs whose expert id is outside [0, E) contribute nothing. Requires k_in, n_inter_local multiples of 32 and
// <= kNcMoeMaxDim; packed weights 16 B aligned.
Status nc_mxfp4_moe_forward(CudaStream& stream, BufferView x_bf16, BufferView w1_packed_u8, BufferView w1_scale_u8,
                            BufferView w2_packed_u8, BufferView w2_scale_u8, BufferView topk_ids_i32,
                            BufferView topk_weights_f32, BufferView workspace_f32, BufferView out_bf16,
                            uint32_t num_tokens, uint32_t num_experts, uint32_t topk, uint32_t k_in,
                            uint32_t n_inter_local, float clamp_scale, bool allow_sparse_w2 = true);

// Small-M (`2 <= T <= 32`) expert-deduplicated MXFP4 decode MoE: 0-bit identical to `nc_mxfp4_moe_forward`,
// CudaGraph-capturable (zero host sync). Falls back cleanly to `nc_mxfp4_moe_forward` when disabled by
// `STATOR_NO_NC_MOE_DEDUP=1`, geometry is outside `[2, 32]` / `E > 512` / `T * topk > 1024`, or `!dedup_scratch_u8.valid()`.
Status nc_mxfp4_moe_small_dedup(CudaStream& stream, BufferView x_bf16, BufferView w1_packed_u8, BufferView w1_scale_u8,
                                BufferView w2_packed_u8, BufferView w2_scale_u8, BufferView topk_ids_i32,
                                BufferView topk_weights_f32, BufferView workspace_f32, BufferView dedup_scratch_u8,
                                BufferView out_bf16, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                uint32_t k_in, uint32_t n_inter_local, float clamp_scale, bool allow_sparse_w2 = true);

// Grouped-expert MXFP4 MoE prefill (`nc_prefill_mma.cu`, fast-math TU, zero tcgen05/TMEM).
// On sm_120+ (`sm_121a` GB10), dispatches native block-scaled `mxf8f6f4` (`e4m3 x e2m1`, `m16n8k32`, `UE8M0`)
// when `allow_mxf8f4 && nc_moe_mxf8f4_enabled()`, with instant rollback (`STATOR_NO_NC_MOE_MXF8F4=1` or `< sm_120`)
// to grouped `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. Zero host sync (CudaGraph-capturable).
// workspace_u8 >= nc_mxfp4_moe_grouped_workspace_bytes(T, topk, n_inter_local, k_in, E) (256 B aligned).
// Requires `nc_mxfp4_moe_grouped_supported(E, k_in, n_inter_local)`.
Status nc_mxfp4_moe_forward_grouped(CudaStream& stream, BufferView x_bf16, BufferView w1_packed_u8,
                                    BufferView w1_scale_u8, BufferView w2_packed_u8, BufferView w2_scale_u8,
                                    BufferView topk_ids_i32, BufferView topk_weights_f32, BufferView workspace_u8,
                                    BufferView out_bf16, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                    uint32_t k_in, uint32_t n_inter_local, float clamp_scale,
                                    bool allow_mxf8f4 = true);

// Isolated single-warp micro-kernel probe for Blackwell `sm_121a` native block-scaled MMA:
//   `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0`
// Per case `c < n_cases`:
//   a_frags_u32: [n_cases, 32, 4] U32 (4 registers per lane: standard m16k32 E4M3 layout)
//   b_frags_u32: [n_cases, 32, 2] U32 (2 registers per lane: n8k32 E2M1 in 8-bit [5:2] containers)
//   sa_u32     : [n_cases, 32]    U32 (per-lane UE8M0 scale_a register; byte 0 used for bidA=0, tidA=0)
//   sb_u32     : [n_cases, 32]    U32 (per-lane UE8M0 scale_b register; byte 0 used for bidB=0, tidB=0)
//   c_frags_f32: optional [n_cases, 32, 4] F32 initial accumulator (invalid => 0.0f)
//   d_frags_f32: [n_cases, 32, 4] F32 output accumulator per lane
// Returns Status::Err(ErrorCode::Unsupported) on devices with compute capability < 12.0.
Status nc_mxf8f6f4_mma_probe(CudaStream& stream, BufferView a_frags_u32, BufferView b_frags_u32, BufferView sa_u32,
                             BufferView sb_u32, BufferView c_frags_f32, BufferView d_frags_f32, uint32_t n_cases);

// Runs a one-time non-symmetric `[16, 32] x [8, 32]` micro-oracle verification of `mxf8f6f4` `m16n8k32` (`e4m3 x e2m1`
// with 16 distinct row `UE8M0` scales and 8 distinct col `UE8M0` scales) against exact host FP32 arithmetic.
// Safe to call at engine initialization (outside CUDA Graph capture); returns false on `< sm_120` or any mismatch.
bool nc_verify_mxf8f6f4_device_once(CudaDevice& dev, CudaStream& stream) noexcept;

// Paged DSA KV + indexer K write.
// BF16 mode (scale views invalid): k_slab / v_slab [num_pages][page_tokens][kv_head_dim] BF16 (1 kv head);
//   idx_k_slab [num_pages][page_tokens][idx_head_dim] BF16; page_table_i32 [num_slots][max_pages_per_slot].
// FP8 E4M3FN mode (all three scale views valid): slabs are U8 [num_pages][page_tokens][dim] and each cached row r
//   gets F32 scale[r] = amax(row) / 448; stored byte = e4m3fn(clamp(x * 448 / amax, +-448)) (RNE). Dims % 8 == 0.
Status nc_dsa_kv_cache_write(CudaStream& stream, BufferView k_bf16, BufferView v_bf16, BufferView idx_k_bf16,
                             BufferView k_slab, BufferView v_slab, BufferView idx_k_slab, BufferView page_table_i32,
                             BufferView tok_slot_i32, BufferView tok_pos_i32, uint32_t num_tokens,
                             uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t kv_head_dim,
                             uint32_t idx_head_dim, BufferView k_scale_f32 = {}, BufferView v_scale_f32 = {},
                             BufferView idx_k_scale_f32 = {});

// Lightning indexer over causal positions `[0, tok_pos[t]]`.
// score(t, j) = sum_h (w_idx[t, h] * weights_scale) * max(0, dot(q_idx[t, h], k_cache[slot, j])) (FP32, h ascending).
// Let L = min(tok_pos[t] + 1, scores_stride) (0 for padding):
//   * L <= topk: out[t, i] = (i < L ? i : -1).
//   * else: top `topk` positions by (score desc, pos asc), emitted in ASCENDING position order.
// NaN scores rank below every other score, -0 == +0, invalid page-table entries score -inf.
Status nc_dsa_indexer_topk(CudaStream& stream, BufferView q_idx_bf16, BufferView w_idx_bf16, BufferView idx_k_slab,
                           BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                           BufferView scores_scratch_f32, uint32_t scores_stride, BufferView out_topk_pos_i32,
                           uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                           uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk, float weights_scale,
                           BufferView idx_k_scale_f32 = {}, bool allow_mma = false);

// Sparse / dense BF16 MQA (NoPE). q_bf16 [T, num_q_heads_local * kv_head_dim] BF16.
// Exact dense over `[0, tok_pos[t]]` if `!topk_pos_i32.valid()` or `tok_pos[t] + 1 <= topk`; else sparse gather of
// valid `0 <= j <= tok_pos[t]` from `topk_pos_i32[t, 0..topk-1]`.
// If optional `splitk_scratch_f32` is valid, `1 <= T <= kNcMqaSplitkMaxTokens`, and `nc_mqa_splitk_enabled()`,
// dispatches to `nc_dsa_sparse_mqa_splitk`.
Status nc_dsa_sparse_mqa(CudaStream& stream, BufferView q_bf16, BufferView k_slab, BufferView v_slab,
                         BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                         BufferView topk_pos_i32, BufferView out_bf16, uint32_t num_tokens,
                         uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                         uint32_t kv_head_dim, uint32_t topk, float attn_scale, BufferView k_scale_f32 = {},
                         BufferView v_scale_f32 = {}, BufferView splitk_scratch_f32 = {});

// Split-K DSA decode MQA for `1 <= T <= 16` (BF16 & FP8 E4M3FN KV, dense & sparse).
// Fixed `S = kNcMqaSplitkSplits = 16` splits (independent of T -> 0-bit rows-exact across T = 1..16; CudaGraph-safe).
// Falls back cleanly to single-pass `nc_dsa_sparse_mqa` when disabled, `T > 16`, or `!scratch_f32.valid()`.
Status nc_dsa_sparse_mqa_splitk(CudaStream& stream, BufferView q_bf16, BufferView k_slab, BufferView v_slab,
                                BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                                BufferView topk_pos_i32, BufferView scratch_f32, BufferView out_bf16,
                                uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                uint32_t num_q_heads_local, uint32_t kv_head_dim, uint32_t topk, float attn_scale,
                                BufferView k_scale_f32 = {}, BufferView v_scale_f32 = {});

} // namespace stator::nemochonk
