#pragma once

// src/models/muse_glimmer/kernels/mg_prefill_attn.hpp — GQA-grouped flash prefill attention for Muse-Glimmer-1.5
// (sm_121a, warp-level `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`; NO tcgen05 / TMEM).
//
// Implemented by mg_prefill_attn.cu. NOTE the file name: NAME_WE "mg_prefill_attn" does NOT match the CMake fast-math
// rule `(_mma|_prefill|_screen)$`, so the TU compiles IEEE-strict (--ftz=false --prec-div=true --prec-sqrt=true). The
// kernels use exp2f (libdevice) on log2(e)-prescaled scores and ONE IEEE 1 / l per row; never __expf.
//
// Same math, argument contract and Status codes as mg_prefill_swa_attn / mg_prefill_full_attn (mg_kernels.hpp §4),
// tolerance-checked (NOT bitwise) against them and against mg_swa_attn_exact / mg_full_attn_exact:
//   * SWA : chunk row t (position hist_len + t) attends keys p in [max(0, hist_len + t + 1 - window,
//           hist_len - ring_cap), hist_len + t]; p < hist_len => ring slot p % ring_cap, else k_chunk row p - hist_len.
//   * Full: chunk row t (position pos0 + t) attends keys [0, pos0 + t] through kv.block_table (BF16 pool; a page index
//           >= max_blocks or a table entry outside [0, num_pages) masks the key; FP4 => Unsupported hook).
//   * P is rounded to BF16 for the P @ V MMA (as the legacy kernel); a row with no visible key writes +0.0.
//
// Kernel design (mg_prefill_gqa_attn_kernel<kPaged, kWarps>):
//   * GQA grouping: one CTA serves ONE kv head g and kBM = 16 * kWarps "M rows". M rows are the flattened
//     (position t, grouped head j) pairs f = t * G + j of the G = q_heads / kv_heads q heads that share g, so every
//     K / V tile is loaded ONCE per CTA for all of them. TP=1 (32 / 2) and TP=2 (16 / 1) => G = 16: a 128-row CTA
//     covers 8 positions x 16 heads (every warp = 1 position x 16 heads => causal / window bounds within a few keys).
//     Any G >= 1 works (G = 3, 5, ... pack positions across warp boundaries; masking is per M row).
//   * K / V tiles of kBK = 8 * kWarps keys, cp.async.cg 16-byte zero-fill copies, double-buffered (tile i + 1 lands
//     while tile i is consumed), rows padded to 272 B (conflict-free ldmatrix / cp.async), Q (loaded once into
//     registers) aliases stage 1. S = Q K^T via ldmatrix.x4 B fragments; O += P V via ldmatrix.x4.trans.
//   * Online softmax in FP32 (row stats shared by the 4 lanes of a quad), log2-domain exp2f.
//   * Loop bounds: keys [key_lo(first position of the CTA), last position + 1) only; tiles fully inside every row's
//     window (and, paged, with all pages valid) skip the per-element mask.
//   * The CTA covering the latest positions launches first (causal load balance). STACK:0 LOCAL:0 (audited by
//     mg_prefill_attn_gqa_kernel_attrs_for_test).
//   * kWarps = 8 (128 M rows, 64-key tiles, 69760 B dynamic SMEM) by default; kWarps = 4 (64 M rows, 32-key tiles,
//     34880 B) when the 8-warp grid would have < kMgGqaPrefillSmallGridCtas CTAs (short chunks). The choice is a pure
//     function of (t_rows, q_heads, kv_heads) => results never depend on the device.
//   * Requirements: q, out and every K / V base pointer (k_chunk, v_chunk, k_ring, v_ring / k_pool, v_pool) 16-byte
//     aligned (rows are 256-byte multiples). Otherwise the *_gqa launchers return Unsupported and the *_or_gqa
//     dispatchers use the legacy kernels.
//
// Rollback: STATOR_NO_MG_GQA_PREFILL_ATTN=1 (any value but "" / "0"), read ONCE at engine init via
// mg_gqa_prefill_attn_enabled_from_env(); the hot path passes the cached bool to the *_or_gqa dispatchers.
//
// PURE C++20 header (no CUDA headers) so host-only C++ tests can include it.

#include "mg_kernels.hpp"

#include <cstdint>
#include <cstdlib>

namespace stator::muse_glimmer::kernels {

// Rollback environment flag of the GQA-grouped prefill attention (any value but "" / "0" disables it).
inline constexpr const char* kMgNoGqaPrefillAttnEnv = "STATOR_NO_MG_GQA_PREFILL_ATTN";

// 8-warp grids smaller than this many CTAs use the 4-warp (64 M rows) variant (2 x GB10's 48 SMs).
inline constexpr uint32_t kMgGqaPrefillSmallGridCtas = 96;
// Padded SMEM row (128 BF16 + 16 B) of the Q / K / V / O tiles.
inline constexpr uint32_t kMgGqaPrefillSmemRowBytes = 272;

// Warps per CTA selected for a call (4 or 8): a pure function of the shape.
constexpr uint32_t mg_prefill_gqa_attn_warps(uint32_t t_rows, uint32_t q_heads, uint32_t kv_heads) noexcept {
    if (kv_heads == 0u || q_heads % kv_heads != 0u) return 8u;
    const uint64_t flat = uint64_t(t_rows) * (q_heads / kv_heads);
    const uint64_t ctas = (flat + 127u) / 128u * kv_heads;
    return ctas >= kMgGqaPrefillSmallGridCtas ? 8u : 4u;
}

// Dynamic SMEM of a `warps`-warp CTA: 2 stages x (K + V) x (8 * warps keys) x 272 B + 2 x (8 * warps) validity bytes.
constexpr uint32_t mg_prefill_gqa_attn_smem_bytes(uint32_t warps) noexcept {
    return 4u * 8u * warps * kMgGqaPrefillSmemRowBytes + 16u * warps;
}

// 16-byte alignment predicates of the GQA launchers (independent of shapes).
inline bool mg_prefill_gqa_aligned16(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline bool mg_prefill_swa_attn_gqa_eligible(const uint16_t* q_bf16, const uint16_t* k_chunk_bf16,
                                             const uint16_t* v_chunk_bf16, const uint16_t* k_ring_bf16,
                                             const uint16_t* v_ring_bf16, const uint16_t* out_bf16) noexcept {
    return mg_prefill_gqa_aligned16(q_bf16) && mg_prefill_gqa_aligned16(k_chunk_bf16) &&
           mg_prefill_gqa_aligned16(v_chunk_bf16) && mg_prefill_gqa_aligned16(k_ring_bf16) &&
           mg_prefill_gqa_aligned16(v_ring_bf16) && mg_prefill_gqa_aligned16(out_bf16);
}
inline bool mg_prefill_full_attn_gqa_eligible(const uint16_t* q_bf16, const MgPagedKv& kv,
                                              const uint16_t* out_bf16) noexcept {
    return mg_prefill_gqa_aligned16(q_bf16) && mg_prefill_gqa_aligned16(kv.k_pool) &&
           mg_prefill_gqa_aligned16(kv.v_pool) && mg_prefill_gqa_aligned16(out_bf16);
}

// Engine-init helper: false when STATOR_NO_MG_GQA_PREFILL_ATTN is set to anything but "" / "0". Never call per step.
inline bool mg_gqa_prefill_attn_enabled_from_env() noexcept {
    const char* e = std::getenv(kMgNoGqaPrefillAttnEnv);
    return e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0');
}

// GQA-grouped chunked prefill sliding-window attention. Arguments, limits and Status codes == mg_prefill_swa_attn,
// plus: any pointer not 16-byte aligned => Unsupported (nothing enqueued).
Status mg_prefill_swa_attn_gqa(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_chunk_bf16,
                               const uint16_t* v_chunk_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                               uint16_t* out_bf16, uint32_t t_rows, int32_t hist_len, uint32_t q_heads,
                               uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap,
                               uint32_t window = kMgSlidingWindow, float softmax_scale = kMgSoftmaxScale);

// GQA-grouped chunked prefill full causal attention over the paged pool. Arguments, limits and Status codes ==
// mg_prefill_full_attn, plus: q / out / kv.k_pool / kv.v_pool not 16-byte aligned => Unsupported.
Status mg_prefill_full_attn_gqa(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv, uint16_t* out_bf16,
                                uint32_t t_rows, int32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                                float softmax_scale = kMgSoftmaxScale);

// Dispatchers: use_gqa && *_gqa_eligible(...) => the GQA kernel, else the legacy mg_prefill_{swa,full}_attn.
// use_gqa is computed ONCE at init (mg_gqa_prefill_attn_enabled_from_env()); no getenv in the hot path.
Status mg_prefill_swa_attn_or_gqa(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_chunk_bf16,
                                  const uint16_t* v_chunk_bf16, const uint16_t* k_ring_bf16,
                                  const uint16_t* v_ring_bf16, uint16_t* out_bf16, uint32_t t_rows, int32_t hist_len,
                                  uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap,
                                  bool use_gqa, uint32_t window = kMgSlidingWindow,
                                  float softmax_scale = kMgSoftmaxScale);
Status mg_prefill_full_attn_or_gqa(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv,
                                   uint16_t* out_bf16, uint32_t t_rows, int32_t pos0, uint32_t q_heads,
                                   uint32_t kv_heads, uint32_t head_dim, bool use_gqa,
                                   float softmax_scale = kMgSoftmaxScale);

// Test-only resource audit over the 4 mg_prefill_gqa_attn_kernel<kPaged, kWarps> instantiations
// (cudaFuncGetAttributes): max localSizeBytes (must be 0), max numRegs, number of kernels inspected.
Status mg_prefill_attn_gqa_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs,
                                                 uint32_t* num_kernels);

// =====================================================================================================================
// Wave G12 Lane P2: Fast-math GQA prefill attention + optional fused attn_gate (mg_prefill_attn_mma.cu)
// =====================================================================================================================
// Rollback environment flags (any value but "" / "0" disables).
inline constexpr const char* kMgNoPrefillAttnFastEnv     = "STATOR_NO_MG_G12_PREFILL_ATTN_FAST";
inline constexpr const char* kMgNoPrefillAttnGateFuseEnv = "STATOR_NO_MG_G12_PREFILL_ATTN_GATE_FUSE";

// Engine-init helpers: read once at init, never per step.
inline bool mg_prefill_attn_fast_enabled() noexcept {
    const char* e = std::getenv(kMgNoPrefillAttnFastEnv);
    return e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0');
}
inline bool mg_prefill_attn_gate_fuse_enabled() noexcept {
    const char* e = std::getenv(kMgNoPrefillAttnGateFuseEnv);
    return e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0');
}

// Round 1 KV-reuse variant (mg_prefill_gqa_attn_kvreuse_kernel, 12 warps = 192 M rows per K / V tile; default ON in the
// engine for paged full attention, rollback below). Selected only when its own grid still has >= kMgGqaPrefillSmallGridCtas
// CTAs; shorter chunks keep the 8- / 4-warp kernels. 384 threads/CTA raises the per-thread register ceiling to 168 (vs 128
// at 512 threads), holding STACK:0 LOCAL:0 while keeping kBK=64 0-bit identical to the 8-warp kernel.
inline constexpr const char* kMgNoR1AttnReuseEnv    = "STATOR_NO_MG_R1_ATTN_REUSE";
inline constexpr uint32_t    kMgGqaKvReuseWarps     = 12;
inline constexpr uint32_t    kMgGqaKvReuseSmemBytes = 192u * 256u + 2u * 64u * kMgGqaPrefillSmemRowBytes + 64u;
inline bool mg_prefill_attn_kv_reuse_enabled() noexcept {
    const char* e = std::getenv(kMgNoR1AttnReuseEnv);
    return e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0');
}
constexpr bool mg_prefill_gqa_attn_kv_reuse_selected(uint32_t t_rows, uint32_t q_heads, uint32_t kv_heads) noexcept {
    if (kv_heads == 0u || q_heads % kv_heads != 0u) return false;
    const uint64_t flat = uint64_t(t_rows) * (q_heads / kv_heads);
    return (flat + 191u) / 192u * kv_heads >= kMgGqaPrefillSmallGridCtas;
}

// Fast-math GQA-grouped chunked prefill sliding-window attention with optional fused output gate (BF16).
// Uses SM121 MUFU ex2.approx.ftz.f32 and rcp.approx.ftz.f32; gate_bf16 (if non-null) must be 16-byte aligned and
// must not alias q_bf16. kv_reuse: allow the Round 1 KV-reuse kernel (latched once at engine init).
Status mg_prefill_swa_attn_gqa_mma(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_chunk_bf16,
                                   const uint16_t* v_chunk_bf16, const uint16_t* k_ring_bf16,
                                   const uint16_t* v_ring_bf16, uint16_t* out_bf16, uint32_t chunk_len,
                                   int32_t hist_len, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
                                   uint32_t ring_cap, uint32_t window = kMgSlidingWindow,
                                   float softmax_scale = kMgSoftmaxScale, const uint16_t* gate_bf16 = nullptr,
                                   bool kv_reuse = false,
                                   bool swa_bm192 = false, bool swa_align_tiles = false);

// Fast-math GQA-grouped chunked prefill full causal attention over paged BF16 KV with optional fused output gate.
Status mg_prefill_full_attn_gqa_mma(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv,
                                    uint16_t* out_bf16, uint32_t chunk_len, int32_t pos0, uint32_t num_q_heads,
                                    uint32_t num_kv_heads, uint32_t head_dim, float softmax_scale = kMgSoftmaxScale,
                                    const uint16_t* gate_bf16 = nullptr,
                                    bool kv_reuse = false);

// Test-only resource audit over the 8 mg_prefill_gqa_attn_mma_kernel<kPaged, kWarps, kGated> instantiations
// (cudaFuncGetAttributes): max localSizeBytes (must be 0), max numRegs, number of kernels inspected (8).
Status mg_prefill_attn_gqa_mma_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs,
                                                     uint32_t* num_kernels);
// Same over the 4 mg_prefill_gqa_attn_kvreuse_kernel<kPaged, kGated> instantiations (12 warps = 384 threads/CTA:
// REG <= 168, STACK:0 LOCAL:0).
Status mg_prefill_attn_kvreuse_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs,
                                                     uint32_t* num_kernels);

} // namespace stator::muse_glimmer::kernels
