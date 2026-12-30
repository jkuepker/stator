#pragma once

// src/models/nemochonk/kernels/nc_dsa_gdp_prefill.hpp — High-throughput sm_121a Tensor Core prefill kernels for
// NemoChonk (`nc_*`):
//   1. `nc_dsa_mqa_prefill_mma`        : 1 CTA / query token covering all Hq in {8, 16} heads simultaneously
//                                        (8x less KV DRAM traffic than kHG=2), hardware FP8 E4M3FN->BF16 decode
//                                        (`cvt.rn.f16x2.e4m3x2`), `m16n8k16` BF16 MMA for QK^T and PV, and
//                                        `ex2.approx.ftz.f32` online softmax.
//   2. `nc_gdp_householder_prefill_wy` : Chunkwise WY (BT = 16 -> M = 16 * Hr in {16, 32, 48} micro-steps)
//                                        Tensor Core prefill for rank-Hr Householder Gated Delta Product.
//
// PURE C++20 header: ZERO <cuda_runtime.h> leakage. Implementation lives in `nc_dsa_gdp_prefill.cu` (compiled with
// `--use_fast_math` per `cmake/CudaBlackwell.cmake` `*_prefill.cu` rule; zero tcgen05 / TMEM).
//
// Conventions:
//   * All launchers are CUDA-Graph safe (zero host sync, zero host reads of device memory, zero allocations).
//   * `num_tokens == 0` is a no-op returning `Status::Ok()`.
//   * Unsupported shapes return `Status::Err(ErrorCode::Unsupported, ...)`; invalid buffers/args return
//     `Status::Err(ErrorCode::InvalidArgument, ...)`.

#include "nc_wide_gdp.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::nemochonk {

inline constexpr uint32_t kNcGdpWyChunkTokens    = 16u;
inline constexpr uint32_t kNcGdpWyDefaultMaxSeqs = 64u;

inline constexpr uint64_t nc_prefill_align256(uint64_t b) noexcept {
    return (b + 255u) & ~uint64_t(255u);
}

// =====================================================================================================================
// 1. DSA Sparse / Dense MQA Prefill (Tensor Core m16n8k16 BF16, 1 CTA per query token)
// =====================================================================================================================
// True iff `nc_dsa_mqa_prefill_mma` supports this (num_q_heads, head_dim) geometry.
inline constexpr bool nc_dsa_mqa_prefill_mma_supported(uint32_t num_q_heads, uint32_t head_dim) noexcept {
    return head_dim == 256u && (num_q_heads == 8u || num_q_heads == 16u);
}

// High-throughput MQA prefill attention matching `nc_dsa_sparse_mqa` semantics:
//   * Dense causal over `[0, tok_pos[t]]` when `!topk_pos_i32.valid()` or `tok_pos[t] + 1 <= index_topk`.
//   * Sparse gather of valid `0 <= j <= tok_pos[t]` from `topk_pos_i32[t, 0..index_topk-1]` otherwise.
//   * Padding tokens (`tok_slot[t] < 0`, `tok_slot[t] >= num_slots`, or `tok_pos[t] < 0`) emit exact zero BF16 output.
//   * `kv_fp8 == true` : `k_slab`/`v_slab` are U8 E4M3FN [num_pages, page_tokens, 256] (8 B aligned) with per-row
//                        F32 scales `k_scale_f32`/`v_scale_f32` [num_pages, page_tokens] (4 B aligned).
//   * `kv_fp8 == false`: `k_slab`/`v_slab` are BF16 [num_pages, page_tokens, 256] (16 B aligned); scale views ignored.
Status nc_dsa_mqa_prefill_mma(CudaStream& stream, BufferView q_bf16, BufferView k_slab, BufferView v_slab,
                              BufferView k_scale_f32, BufferView v_scale_f32, BufferView page_table_i32,
                              BufferView tok_slot_i32, BufferView tok_pos_i32, BufferView topk_pos_i32,
                              BufferView out_bf16, uint32_t num_tokens, uint32_t max_pages_per_slot,
                              uint32_t page_tokens, uint32_t num_q_heads, uint32_t head_dim, uint32_t index_topk,
                              float attn_scale, uint32_t num_pages, uint32_t num_slots, bool kv_fp8);

// =====================================================================================================================
// 2. Chunkwise WY Rank-Hr Householder GDP Prefill (BT = 16 -> M = 16 * Hr micro-steps)
// =====================================================================================================================
// True iff `nc_gdp_householder_prefill_wy` supports this geometry (`dk == 128, dv == 64, 1 <= num_householder <= 3`).
inline constexpr bool nc_gdp_prefill_wy_supported(uint32_t dk, uint32_t dv, uint32_t num_householder) noexcept {
    return dk == 128u && dv == 64u && num_householder >= 1u && num_householder <= 3u;
}

// Per-(chunk, head) BF16 slab element count (uint16_t):
//   W[M, 128] | U[M, 64] | K_dec[M, 128] | Q_dec[16, 128] | A_qk[16, M], where M = 16 * Hr.
// For Hr in {1, 2, 3}, the byte sizes are 14,848 / 25,600 / 36,352 B — every submatrix is 256 B aligned.
inline constexpr uint64_t nc_gdp_wy_chunk_u16_elems(uint32_t num_householder) noexcept {
    const uint64_t M = uint64_t(kNcGdpWyChunkTokens) * num_householder;
    return M * 128u + M * 64u + M * 128u + uint64_t(kNcGdpWyChunkTokens) * 128u + uint64_t(kNcGdpWyChunkTokens) * M;
}

inline constexpr uint64_t nc_gdp_wy_workspace_bytes_for_chunks(uint64_t max_chunks, uint32_t seq_cap,
                                                               uint32_t num_heads, uint32_t num_householder) noexcept {
    const uint64_t slab_bytes = nc_prefill_align256(max_chunks * uint64_t(num_heads) *
                                                    nc_gdp_wy_chunk_u16_elems(num_householder) * 2u);
    const uint64_t gend_bytes = nc_prefill_align256(max_chunks * uint64_t(num_heads) * 4u);
    const uint64_t meta_bytes = nc_prefill_align256(max_chunks * 16u);
    const uint64_t seq_bytes  = nc_prefill_align256((uint64_t(seq_cap) + 1u) * 4u);
    const uint64_t cnt_bytes  = 256u;
    return slab_bytes + gend_bytes + meta_bytes + seq_bytes + cnt_bytes;
}

// Exact workspace bytes for `nc_gdp_householder_prefill_wy`, sized for up to `kNcGdpWyDefaultMaxSeqs = 64` ragged
// sequences packing `max_tokens` total tokens (plus headroom for sparse mid-chunk `tok_state_out >= 0` splits).
// Returns 0 when `max_tokens == 0`, `num_heads == 0`, or `!nc_gdp_prefill_wy_supported(dk, dv, num_householder)`.
inline constexpr uint64_t nc_gdp_prefill_wy_workspace_bytes(uint32_t max_tokens, uint32_t num_heads, uint32_t dk,
                                                            uint32_t dv, uint32_t num_householder) noexcept {
    if (max_tokens == 0u || num_heads == 0u || !nc_gdp_prefill_wy_supported(dk, dv, num_householder)) {
        return 0u;
    }
    const uint64_t k          = (max_tokens < kNcGdpWyDefaultMaxSeqs) ? uint64_t(max_tokens)
                                                                      : uint64_t(kNcGdpWyDefaultMaxSeqs);
    const uint64_t max_chunks = (uint64_t(max_tokens) + 15u * k) / 16u;
    return nc_gdp_wy_workspace_bytes_for_chunks(max_chunks, kNcGdpWyDefaultMaxSeqs, num_heads, num_householder);
}

// Chunkwise WY Tensor Core prefill for NemoChonk's rank-Hr Householder GDP recurrence:
//   * Exact same tensor layouts & ragged-batch state semantics as `launch_gdp_householder_step`.
//   * `workspace_u8`: >= `nc_gdp_prefill_wy_workspace_bytes(num_tokens, num_heads, dk, dv, num_householder)` bytes
//     (16 B aligned).
//   * Writes final sequence state whenever `tok_state_out[t1 - 1] >= 0` (and automatically splits chunks to write
//     sparse mid-chunk `tok_state_out[t] >= 0` checkpoints within workspace chunk headroom; for dense per-token
//     state dumps exceeding chunk headroom, call `launch_gdp_householder_step`).
Status nc_gdp_householder_prefill_wy(CudaStream& stream, BufferView q_bf16, BufferView k_bf16, BufferView v_bf16,
                                     BufferView decay_bf16, BufferView beta_bf16, BufferView a_log_f32,
                                     BufferView dt_bias_f32, SlotStateView ssm_state, BufferView cu_seqlens_i32,
                                     BufferView seq_state_in_i32, BufferView tok_state_out_i32,
                                     BufferView workspace_u8, BufferView out_bf16, uint32_t num_tokens,
                                     uint32_t num_seqs, uint32_t num_heads, uint32_t num_householder, uint32_t dk,
                                     uint32_t dv, float l2_eps);

// =====================================================================================================================
// 3. Wave 10: Tensor Core BF16 m16n8k16 DSA Lightning Indexer Scoring (`nc_dsa_idx_scores_mma`)
//    Tiles 16 query tokens x 64 key positions per CTA (16x less `idx_k_slab` DRAM traffic at 4K/16K+).
//    Rollback: `STATOR_NO_NC_W10_IDX_MMA=1` (test override: -1 = env, 0 = off, 1 = on).
// =====================================================================================================================
inline constexpr bool nc_dsa_idx_scores_mma_supported(uint32_t idx_n_heads, uint32_t idx_head_dim) noexcept {
    return idx_n_heads == 4u && idx_head_dim == 128u;
}

bool nc_dsa_idx_mma_enabled() noexcept;
void nc_set_dsa_idx_mma_override_for_test(int mode) noexcept;

Status nc_dsa_idx_scores_mma(CudaStream& stream, BufferView q_idx_bf16, BufferView w_idx_bf16, BufferView idx_k_slab,
                             BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                             BufferView scores_scratch_f32, uint32_t scores_stride, uint32_t num_tokens,
                             uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t idx_n_heads,
                             uint32_t idx_head_dim, uint32_t topk, float weights_scale,
                             BufferView idx_k_scale_f32 = {});

} // namespace stator::nemochonk
