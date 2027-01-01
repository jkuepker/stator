#pragma once

// src/models/muse_glimmer/kernels/mg_tree_attn_exact.hpp — Muse-Glimmer-1.5 tree-masked exact verify attention and
// accepted-path KV compaction for multi-branch DFlash-2 tree speculation (R <= 64, sm_121a).
//
// Implemented by mg_tree_attn_exact.cu: IEEE-strict TU (no (_mma|_prefill|_screen) suffix => --ftz=false
// --prec-div=true --prec-sqrt=true, NO --use_fast_math), explicit __*_rn intrinsics + libdevice expf, NO tcgen05 / TMEM,
// register / shared memory only (STACK:0 LOCAL:0, audited by mg_tree_attn_kernel_attrs_for_test). Every __global__
// kernel carries the `mg_` prefix (scripts/check_kernel_prefixes.sh).
//
// PURE C++20 header (ZERO <cuda_runtime.h>); conventions exactly as mg_kernels.hpp (device pointers, BF16 = raw
// uint16, host validation before any launch, rejected call => nothing enqueued, `rows == 0` => Ok no-op, launch failure
// => CudaError, CUDA-graph capture safe: no allocation / sync / host read of device memory).
//
// -------------------------------------------------------------------------------------------------------------------
// Bitwise contract (G0 / G1 for trees)
// -------------------------------------------------------------------------------------------------------------------
//   Tree row r (0 <= r < n_nodes) is a query at position node_pos[r]; its keys are the history positions p < hist_len
//   (SWA ring slot p % ring_cap / paged pool) and its root-to-r path rows (k_step / v_step row
//   mg_tree_ancestor_at(meta, r, p) for p >= hist_len). The key range is mg_tree_key_range (mg_tree_spec.hpp).
//   The kernels are the mg_attn_decode_kernel / mg_attn_combine_kernel of mg_exact.cu with ONLY the key range and the
//   key-row resolution replaced: same 128-thread blocks, same 32-key tiles starting at the split start, same split-KV
//   schedule (mg_attn_num_splits / mg_attn_split_len of the row's n_keys = hi - lo), same per-tile max / rescale /
//   sequential sums and the same fixed-order dot products. The keys read are the same BF16 bits a sequential decode
//   would read (ring and step buffers are raw BF16 copies of each other) =>
//     mg_swa_attn_tree_exact row r  == BITWISE  the 1-row mg_swa_attn_exact (d_meta == nullptr, pos0 = node_pos[r])
//       run after committing the path rows of depths 0 .. depth(r) - 1 one by one with 1-row mg_swa_kv_write_exact
//       (same window / ring_cap / split mode);
//     mg_full_attn_tree_exact row r == BITWISE  the 1-row mg_full_attn_exact (pos0 = node_pos[r]) run after writing
//       the path rows to positions hist_len .. node_pos[r] with mg_paged_kv_write_exact (same split mode).
//   Split mode: partial_f32 != nullptr (>= mg_attn_partial_bytes(rows, q_heads, 128) bytes) <=> split-KV — must match
//   the mode of the decode / linear-verify path of the same model (the two modes differ in the last bits).
//   Rows r >= n_nodes (and malformed rows: node_pos[r] < hist_len, depth >= 64, hist_len < 0) write +0.0 BF16.
//   A key whose ancestor is missing from ancestor_mask[r] (u64, one bit per node) is masked (never an out-of-bounds
//   read). Every launcher requires d_meta / d_tree 8-byte aligned (MgTreeMetaDev holds u64 masks).
//
// Order per verify step and layer (tree rows never touch a cache before acceptance):
//   SWA  layer: qk_norm_rope (MgStepMetaDev pos[] = node_pos) -> mg_swa_attn_tree_exact -> ... ;
//   Full layer: qk_norm_rope (NoPE)                            -> mg_full_attn_tree_exact -> ... ;
//   (MgStepMetaDev / mg_nvfp4_gemv_exact take <= 16 rows: for R > 16 the row-wise launchers run on 16-row chunks
//   [16 h, min(16 h + 16, R)) with their own MgStepMetaDev — row-wise kernels are rows-exact, so the split does not
//   change any bit.)
//   after mg_tree_accept_greedy + mg_tree_meta_set_commit + H2D: mg_tree_kv_commit_swa_exact /
//   mg_tree_kv_commit_paged_exact on every layer's saved step K / V.

#include "../mg_c2r2_helpers.hpp"
#include "../mg_tree_spec.hpp"
#include "mg_kernels.hpp"

#include <cstdint>

namespace stator::muse_glimmer::kernels {

// Partial workspace of the tree attentions (== mg_attn_partial_bytes(rows, q_heads, 128), rows <= 64).
constexpr uint64_t mg_tree_attn_partial_bytes(uint32_t rows, uint32_t q_heads) noexcept {
    return mg_attn_partial_bytes(rows, q_heads, kMgHeadDim);
}

// Tree-masked sliding-window GQA attention (SWA layers, BF16 KV, head_dim 128):
//   q_bf16 [rows, q_heads * 128] (post QK norm + RoPE at node_pos), k_step / v_step [rows, kv_heads * 128] (tree rows),
//   k_ring / v_ring [ring_cap, kv_heads * 128] holding committed positions [max(0, hist_len - ring_cap), hist_len),
//   out [rows, q_heads * 128]. rows 1..64 (>= n_nodes), ring_cap >= window and > 0 (window 0 => unbounded, ring-
//   limited), d_meta: DEVICE MgTreeMetaDev (required, 8-byte aligned). K / V pointers 4-byte aligned.
//   q_heads / kv_heads <= 16.
// Fused output gate (gate_bf16 != nullptr, BF16 [rows, q_heads * 128], same layout as out; may alias out, must not
//   alias q): out[i] = bf16(float(bf16(o_i)) * (1 / (1 + expf(-float(gate[i]))))) — the attention output is rounded
//   to BF16 FIRST, then gated with IEEE-strict FP32 ops and rounded again: BITWISE identical to the ungated call
//   followed by mg_attn_gate_exact(out, gate, out, rows, q_heads * 128) (padding rows included), in both split modes.
//   gate_bf16 == nullptr => ungated (unchanged behaviour).
Status mg_swa_attn_tree_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                              const uint16_t* v_step_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                              uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                              uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap,
                              uint32_t window, const MgTreeMetaDev* d_meta, float softmax_scale = kMgSoftmaxScale,
                              const uint16_t* gate_bf16 = nullptr);

// Tree-masked full causal GQA attention (Full / NoPE layers): history keys p < hist_len gathered from the paged pool
//   (MgPagedKv, BF16 only; FP4 => Unsupported hook), path keys p >= hist_len from k_step / v_step — the step rows are
//   NOT written to the pool before attention. A path key whose pool slot would be unmapped (page >= max_blocks or a
//   table entry outside [0, num_pages)) is masked exactly like the reference write-then-attend would mask it; keys are
//   limited to p < max_blocks * page_tokens. Other arguments (incl. the optional fused gate_bf16) as
//   mg_swa_attn_tree_exact.
Status mg_full_attn_tree_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                               const uint16_t* v_step_bf16, const MgPagedKv& kv, uint16_t* out_bf16, float* partial_f32,
                               uint64_t partial_bytes, uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                               uint32_t head_dim, const MgTreeMetaDev* d_meta, float softmax_scale = kMgSoftmaxScale,
                               const uint16_t* gate_bf16 = nullptr);

// Single-launch tree QK norm + RoPE over ALL rows 1..64 (replaces the two half-split mg_qk_norm_rope_exact launches on
// 16-row chunks [16 h, min(16 h + 16, R)) with MgStepMetaDev chunk images pos[] = node_pos). Per (row, head)
// EXACTLY mg_qk_norm_rope_exact's math (weightless per-head RMSNorm, q_scale / k_scale, NeoX RoPE via mg_sincosf_bits_exact, ONE BF16 rounding) with
//   pos(r) = r < mg_tree_live_rows(*d_tree, rows) ? d_tree->node_pos[r] : -1, negative => 0 (padding row)
// == the half-meta image the engine uploads (live ? node_pos : -1) => BITWISE identical to the two half calls.
// use_rope == false (Full / NoPE layers): y = normalised * scale; inv_freq / d_tree are not read (may be nullptr).
// q_in [rows, q_heads * 128] -> q_out, k_in [rows, kv_heads * 128] -> k_out (out may alias in). head_dim 128.
// d_tree: DEVICE MgTreeMetaDev (required when use_rope, 8-byte aligned).
Status mg_tree_qk_norm_rope_exact(cudaStream_t stream, const uint16_t* q_in, const uint16_t* k_in, uint16_t* q_out,
                                  uint16_t* k_out, const float* inv_freq, uint32_t rows, uint32_t q_heads,
                                  uint32_t kv_heads, uint32_t head_dim, const MgTreeMetaDev* d_tree, bool use_rope,
                                  float q_scale = kMgQScale, float k_scale = kMgKScale, float eps = kMgRmsEps);

// Accepted-path SWA ring commit (AFTER acceptance): n = clamp(d_meta->n_commit, 0, rows), hist = d_meta->hist_len
//   (< 0 => nothing); for j in [max(0, n - ring_cap), n) with node = commit_nodes[j] in [0, min(n_nodes, rows)):
//   k_ring[(hist + j) % ring_cap, :] = k_step[node, :], v likewise (raw BF16 copy). Other (rejected) tree rows never
//   touch the ring. rows 1..64, ring_cap >= 1, d_meta required (8-byte aligned).
Status mg_tree_kv_commit_swa_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                                   uint16_t* k_ring_bf16, uint16_t* v_ring_bf16, uint32_t rows, uint32_t kv_heads,
                                   uint32_t head_dim, uint32_t ring_cap, const MgTreeMetaDev* d_meta);

// Accepted-path paged commit: for j in [0, n) (n, node as above) writes k_step[node] / v_step[node] to position
//   hist + j (page block_table[(hist + j) / page_tokens], device-guarded like mg_paged_kv_write_exact). BF16 pool only.
Status mg_tree_kv_commit_paged_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                                     const MgPagedKv& kv, uint32_t rows, uint32_t kv_heads, uint32_t head_dim,
                                     const MgTreeMetaDev* d_meta);

// Test-only resource audit over every mg_* kernel in mg_tree_attn_exact.cu (cudaFuncGetAttributes): max
// localSizeBytes (must be 0), max numRegs, number of kernels inspected (6).
Status mg_tree_attn_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

// Test-only resource audit of the Wave D additions (kept separate so the 6-kernel audit above stays pinned):
// mg_tree_qk_norm_rope_kernel + the 4 attention kernels carrying the fused-gate epilogue (5).
inline constexpr uint32_t kMgTreeAttnExtNumKernels = 5;
Status mg_tree_attn_ext_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

// Multi-slot variants (n_slots <= 4, one launch instead of n_slots; rollback STATOR_NO_MG_C2R2_BATCH_Z=1). Step buffers
// are batch-wide bases, slot b owns rows [slots[b].row_off, + rows); slices disjoint and ending at row <= 64. BITWISE
// equal to one solo call per slot on its slice. kv.block_table is ignored (each slot brings its own).
Status mg_tree_qk_norm_rope_exact_batch(cudaStream_t stream, const uint16_t* q_in, const uint16_t* k_in,
                                        uint16_t* q_out, uint16_t* k_out, const float* inv_freq,
                                        const MgBatchTreeSlotDesc* slots, uint32_t n_slots, uint32_t rows,
                                        uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, bool use_rope,
                                        float q_scale = kMgQScale, float k_scale = kMgKScale, float eps = kMgRmsEps);
Status mg_tree_kv_commit_swa_exact_batch(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                                         const MgBatchTreeSlotDesc* slots, uint32_t n_slots, uint32_t rows,
                                         uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap);
Status mg_tree_kv_commit_paged_exact_batch(cudaStream_t stream, const uint16_t* k_step_bf16,
                                           const uint16_t* v_step_bf16, const MgPagedKv& kv,
                                           const MgBatchTreeSlotDesc* slots, uint32_t n_slots, uint32_t rows,
                                           uint32_t kv_heads, uint32_t head_dim);

// Test-only resource audit of the three multi-slot kernels above.
Status mg_tree_batch_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

} // namespace stator::muse_glimmer::kernels
