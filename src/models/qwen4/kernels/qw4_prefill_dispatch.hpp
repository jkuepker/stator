#pragma once

// src/models/qwen4/kernels/qw4_prefill_dispatch.hpp — Qwen4 v0.2.0 SM121 (`sm_121a`) tensor-core PROMPT prefill
// entrypoints (namespace stator::qwen4::prefill). Pure C++20 header (no <cuda_runtime.h>): safe to include from
// host-only translation units such as qwen4_graph.cpp.
//
// Kernels:
//   * qw4_prefill_mma.cu   (fast-math TU): cuBLASLt BF16 GEMM (CUBLAS_COMPUTE_32F, one BF16 rounding),
//     qw4_prefill_hc_write (HcWrite epilogue), qw4_prefill_gemv_rows (bitwise replica of qw4_bf16_gemv for ANY row
//     count in one launch; non-ftz inline PTX), and the expert-grouped FP8_Block128 routed-MoE GEMMs
//     (qw4_prefill_fp8b128_moe_mma, warp-level `mma.sync.m16n8k16` BF16 with FP32 accumulation; no sm_100a-only tensor-memory ops).
//   * qw4_qsa_prefill.cu   (fast-math TU): qw4_qsa_attn_prefill, shared-memory KV-tiled online-softmax (FlashAttention
//     style) gated attention over the paged BF16 KV cache, dense causal or QSA-sparse (sel / sel_count), GQA aware.
//
// Rollback flag (AGENTS.md §5): STATOR_NO_V02_TC_PREFILL = 1 | true | TRUE | True | yes | YES | on | ON disables every
// entrypoint ("0", empty, unset or anything else keeps it enabled). The variable is re-read on every call (one
// getenv, ~20 ns), so runtime setenv / unsetenv in tests is honoured deterministically.
//
// Calling convention (drop-in next to the exact `Qwen4Kernels` dispatchers used by `Qwen4Engine` Prompt passes):
//
//     Status e;
//     if (!prefill::prefill_bf16_gemm(*stream, g, &e)) {   // false => NOT handled
//         if (!e.ok()) return e;                            // hard error (bad arguments / CUDA failure)
//         Q4_TRY(k.bf16_gemv(*stream, g));                  // clean fallback to the exact kernels
//     }
//
//   * `true`  : the op was fully enqueued on `s` (stream ordered, no synchronisation).
//   * `false` with `err` OK (or `err == nullptr`): not taken — disabled by env, rows < 8, unsupported shape /
//     alignment, or no cuBLASLt algorithm. NOTHING caller-visible was written: outputs, `hc_x` and `out` are
//     untouched (scratch views may have been overwritten, the exact fallback rewrites them).
//   * `false` with `err` not OK: invalid arguments (views too small, ...) or a CUDA / cuBLASLt launch error.
//     Every view is validated for the full `rows` BEFORE the first launch, and the in-place HcWrite (`hc_x`) is always
//     the LAST launch, so a fallback can never apply HcWrite twice.
//
// Numerics (fast path, NOT rows-exact / bitwise — Prompt passes only, never decode / verify):
//   * GEMM: y = rA(sum_k W[n, k] x[r, k]) with FP32 accumulation in tensor-core order (cuBLASLt reduction restricted to
//     the FP32 compute type, so there is still exactly one BF16 rounding). HcWrite epilogue is bitwise the exact
//     `qw4_hc_write_elem` applied to the stored BF16 y.
//   * MoE: router logits + shared-expert scalar gate use qw4_prefill_gemv_rows (bitwise == Qwen4Kernels::bf16_gemv),
//     routing uses the exact qw4_moe_route, so expert ids / weights are BITWISE identical to the exact path; experts
//     keep every BF16 rounding point of the contract (g, u, silu, h, Wd.h, * w_k) with tensor-core FP32 accumulation
//     and the FP8_Block128 scale applied per 128-wide K block (acc += S * block_partial); combine (+ fused HcWrite) is
//     the exact qw4_moe_combine.
//   * Attention: FP32 online softmax, fast-math exp2, contract rounding of o and the sigmoid gate.

#include "qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::qwen4::prefill {

inline constexpr uint32_t    kTcMinRows    = 8;                          // fast path only for rows >= 8
inline constexpr const char* kTcDisableEnv = "STATOR_NO_V02_TC_PREFILL"; // rollback flag
inline constexpr const char* kQsaScoreTcDisableEnv = "STATOR_NO_V12_QSA_SCORE_TC"; // v0.12.0 QSA score TC rollback
inline constexpr const char* kGdnChunkTcDisableEnv = "STATOR_NO_V12_GDN_CHUNK_TC"; // v0.12.0 GDN chunk TF32 TC rollback
inline constexpr const char* kGdnBf16DisableEnv     = "STATOR_NO_V15_GDN_BF16";     // v0.15.0 GDN chunk BF16 TC rollback
inline constexpr const char* kQsaUnionDisableEnv    = "STATOR_NO_V16_QSA_UNION";     // v0.16.0 QSA multi-row union sparse rollback
inline constexpr const char* kQsaTailFastDisableEnv = "STATOR_NO_V17_QSA_TAIL_FAST"; // v0.17.0 qw4_qsa_tail_commit last-4 rollback
inline constexpr const char* kQsaRow512DisableEnv   = "STATOR_NO_V17_QSA_ROW512";    // v0.17.0 512-row QSA prefill block rollback
inline constexpr const char* kGdnPrefillV2DisableEnv = "STATOR_NO_V20_GDN_PREFILL_V2"; // v0.20.0 GDN prefill V2 rollback
inline constexpr const char* kQsaTopkV2DisableEnv = "STATOR_NO_V20_QSA_TOPK_V2"; // v0.20.0 QSA top-k V2 rollback
inline constexpr const char* kQsaBr2V3DisableEnv  = "STATOR_NO_V21_QSA_BR2_V3";   // v0.21.0 QSA union BR=2 V3 rollback

// MoE grouped-GEMM tile geometry (qw4_prefill_fp8b128_moe_mma): BM token-pairs x BN outputs per block.
inline constexpr uint32_t kMoeTileM = 64;
inline constexpr uint32_t kMoeTileN = 64;

// Attention prefill tile: Bc keys per shared-memory KV tile, up to kAttnVecs (row, head) query vectors per block.
inline constexpr uint32_t kAttnTileKeys = 32;
inline constexpr uint32_t kAttnVecs     = 16;

// True iff `v` is one of the accepted "disable" spellings (pure function, exposed for tests).
bool env_value_disables(const char* v) noexcept;

// Fast path enabled? Re-reads STATOR_NO_V02_TC_PREFILL on every call (no static caching).
bool tc_prefill_enabled() noexcept;

// v0.12.0 QSA score TC enabled? Re-reads STATOR_NO_V12_QSA_SCORE_TC on every call (never cached).
bool qsa_score_tc_enabled() noexcept;

// v0.12.0 GDN chunk TF32 TC enabled? Re-reads STATOR_NO_V12_GDN_CHUNK_TC on every call (never cached).
bool gdn_chunk_tc_enabled() noexcept;

// v0.15.0 GDN chunk BF16 m16n8k16 TC enabled? Re-reads STATOR_NO_V15_GDN_BF16 on every call (never cached).
bool gdn_bf16_tc_enabled() noexcept;

// v0.16.0 multi-row union sparse QSA prefill enabled? Re-reads STATOR_NO_V16_QSA_UNION on every call.
bool qsa_union_enabled() noexcept;

// v0.17.0 qw4_qsa_tail_commit starts at accepted - 4 (only the last 4 rows survive in the 4-slot ring; bitwise
// identical)? Re-reads STATOR_NO_V17_QSA_TAIL_FAST on every launch (never cached).
bool qsa_tail_fast_enabled() noexcept;

// v0.17.0 QSA sparse prefill steps the r0 loop by kQsaPrefillRowBlock (512) rows instead of kQsaRowBlock (64)?
// Re-reads STATOR_NO_V17_QSA_ROW512 on every call (never cached).
bool qsa_row512_enabled() noexcept;

// v0.20.0 GDN prefill V2 enabled? Re-reads STATOR_NO_V20_GDN_PREFILL_V2 on every call (never cached), so tests can
// toggle it live with setenv / unsetenv in one process. Gates, all at launch time:
//   * qw4_gdn_chunk_{prep,scan}_v20 (BF16 tensor-core chunk prep / scan with a fully BF16-packed `work` slab and a
//     cp.async.cg double-buffered scan) inside prefill_gdn_chunk (V1 = the v0.17 qw4_gdn_chunk_*_bf16_tc pair);
//   * prefill_rmsnorm_gated (qw4_gdn_rmsnorm_gated_v20; 0-bit == Qwen4Kernels::rmsnorm_gated).
bool gdn_prefill_v2_enabled() noexcept;

// v0.20.0 QSA top-k V2 enabled? Re-reads STATOR_NO_V20_QSA_TOPK_V2 on every call (never cached). Gates
// prefill_qsa_topk (qw4_qsa_topk_v20; 0-bit == Qwen4Kernels::qsa_topk).
bool qsa_topk_v2_enabled() noexcept;

// v0.21.0 QSA sparse union BR=2 V3 enabled? Re-reads STATOR_NO_V21_QSA_BR2_V3 on every call (never cached). Gates, per
// prefill_qsa_attn call, qw4_qsa_attn_prefill_sparse_union_br2_v21 inside the v0.16 union BR=2 path (head_dim == 256,
// group == 8, page_tokens % 4 == 0, cp.async path); everything else (and the disabled case) runs the V1 union kernel.
bool qsa_br2_v3_enabled() noexcept;

// Optional scratch for multi-row union sparse QSA prefill (`rows >= 2`, `sel_stride <= 512`, `group == 8`).
// For R rows: `union_groups` [ceil(R/2), 2 (sel_stride + 1)] I32, `union_mask` same shape U8, `union_count`
// [ceil(R/2)] U32. Missing/undersized
// groups/mask/count fall back cleanly to single-row BR=1.
struct QsaUnionScratch {
    BufferView union_groups;
    BufferView union_mask;
    BufferView union_count;
};

// ---------------------------------------------------------------------------------------------------------------
// Dense BF16 projection (same Bf16GemvArgs contract as Qwen4Kernels::bf16_gemv, any rows >= 8):
//   y[r, n] = rA(W[n, :] . x[r, :]) (or FP32 when out_f32), optional fused HcWrite
//   X[r, s * n + j] <- rA(X + rA(y[r, j] * inj[r, s])) on hc_x / hc_inj (hc_row_stride / inj_stride, 0 => dense).
// cuBLASLt (BF16 x BF16 -> BF16 | F32, CUBLAS_COMPUTE_32F, scale CUDA_R_32F); the handle and a fixed per-(device,
// stream) workspace are created lazily once and reused (no per-call allocation after the first call on a stream).
// ---------------------------------------------------------------------------------------------------------------
bool prefill_bf16_gemm(CudaStream& s, const Bf16GemvArgs& a, Status* err = nullptr);

// Pre-allocates the per-stream cuBLASLt workspace + caches the heuristic algorithm BEFORE CUDA Graph capture.
// Enqueues nothing on `s` and touches no caller tensors; returns true when a cuBLASLt plan was cached.
bool prewarm_bf16_gemm(CudaStream& s, const Bf16GemvArgs& a, Status* err = nullptr);

// Single-launch any-rows replica of Qwen4Kernels::bf16_gemv (same lane assignment, fmaf chain, xor tree and fused
// HcWrite, IEEE non-ftz inline PTX): BITWISE identical to the exact dispatcher. Used for the MoE router logits and the
// shared-expert scalar gate (N = 1), and usable for small-N projections where a GEMM tile is wasteful. Honours the env
// flag and rows >= 8 like every other entrypoint.
bool prefill_bf16_gemv_rows(CudaStream& s, const Bf16GemvArgs& a, Status* err = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// Full sparse-MoE block for ANY rows >= 8 (same MoeLayerArgs as Qwen4Kernels::moe_layer, which is limited to 8 rows):
//   router -> exact route -> shared expert (cuBLASLt + exact swiglu) -> expert-grouped FP8_Block128 MMA gate/up/down
//   -> exact combine (+ fused HcWrite when a.hc_fuse).
// SCRATCH SIZING: every MoeLayerArgs scratch view must hold `a.rows` rows (logits [rows, E] BF16, probs [rows, E] F32,
// ids / weights [rows, k], h [rows, k, I], y_experts [rows, k, D], sh_g / sh_u / sh_h [rows, I_s], sh_out [rows, D],
// sh_gate [rows]); union_ids / union_count are unused. The engine's current 8-row (kMoeRowBlock) scratch is too small:
// wiring this in requires sizing them for the pass rows (kMaxPassRows). `group_ws` is a device workspace of at least
// moe_group_ws_bytes(rows, top_k, n_experts) bytes (4-byte aligned) for the expert grouping metadata.
// Requirements for the fast path (else returns false, not handled): D, I, I_s multiples of 128, top_k <= 16,
// n_experts <= 1024, x / sh_h 16-byte aligned, expert weights / scales 4-byte aligned.
// ---------------------------------------------------------------------------------------------------------------
uint64_t moe_group_ws_bytes(uint32_t rows, uint32_t top_k, uint32_t n_experts) noexcept;

bool prefill_moe_layer(const Qwen4Kernels& k, CudaStream& s, const MoeLayerArgs& a, const BufferView& group_ws,
                       Status* err = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// Gated (Q)SA attention prefill for ANY rows >= 8 (same AttnArgs as Qwen4Kernels::attn_ref / attn_decode):
//   dense (a.sparse == false): row r attends causally to positions 0 .. pos0 + r;
//   sparse: row r attends to {4 sel[r][i] + o : i < min(sel_count[r], sel_stride), o < 4} U {4 cg .. t} with
//   cg = (t + 1) / 4 (the exact qw4_visible set). Out-of-range selections (g < 0 or g >= cg) are masked instead of
//   read. A row with an empty visible set writes 0 (the exact kernels produce NaN there).
// out = rA(rA(softmax(q K^T * scale) V) * rA(sigmoid(gate))). head_dim multiple of 32 in [32, 256], heads % hk == 0,
// k_pool / v_pool 16-byte aligned (else not handled).
// ---------------------------------------------------------------------------------------------------------------
bool prefill_qsa_attn(CudaStream& s, const AttnArgs& a, Status* err = nullptr,
                      const QsaUnionScratch* union_sc = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// QSA indexer score prefill (m16n8k16 BF16 Tensor Core) for rows >= 16 and ng >= 16:
//   score[r, g] = sum_{h < n_heads} ReLU(q[r, h] . pool[g]) / sqrt(128) for g < (pos0 + r + 1) / 4, else -inf.
// Returns false (not handled, nothing written) when disabled by STATOR_NO_V02_TC_PREFILL /
// STATOR_NO_V12_QSA_SCORE_TC or when rows < 16 or ng < 16.
// ---------------------------------------------------------------------------------------------------------------
bool prefill_qsa_score(CudaStream& s, const QsaScoreArgs& a, Status* err = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// v0.20.0 fast QSA top-k prefill (0-bit identical to Qwen4Kernels::qsa_topk):
//   Exact top-min(budget_groups, cg) by (score desc, g asc); output ascending group ids in sel[r, 0..cnt-1]
//   and sel_count[r] = min(budget_groups, cg), where cg = (pos0 + r + 1) / QW4_QSA_RATIO.
// Score bits are read as uint32 (never as float), so the fast-math TU can never flush subnormals.
// Returns false (not handled, nothing written) when disabled by STATOR_NO_V02_TC_PREFILL /
// STATOR_NO_V20_QSA_TOPK_V2; invalid views / strides (same checks as Qwen4Kernels::qsa_topk) => false + error.
// ---------------------------------------------------------------------------------------------------------------
bool prefill_qsa_topk(CudaStream& s, const QsaTopkArgs& a, Status* err = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// Gated DeltaNet WY/UT chunked prefill (m16n8k8 TF32 Tensor Core) for n_chunks >= 1:
//   Accelerates L/Aqk/U/W/scan GEMMs in TF32 while keeping cumulative gamma and L forward-sub in FP32.
// Returns false (not handled, nothing written) when disabled by STATOR_NO_V02_TC_PREFILL /
// STATOR_NO_V12_GDN_CHUNK_TC or when n_chunks < 1 or n_chunks > 65535.
// ---------------------------------------------------------------------------------------------------------------
bool prefill_gdn_chunk(CudaStream& s, const GdnChunkArgs& a, Status* err = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// v0.20.0 GDN RMSNormGated prefill (same GatedNormArgs contract as Qwen4Kernels::rmsnorm_gated): 8 (row, head) warps
// per 256-thread block, 16 B x / z / y IO staged through shared memory so every lane keeps the exact baseline element
// ownership (c = lane + 32 k), fmaf chain and xor-tree => output BITWISE identical to Qwen4Kernels::rmsnorm_gated.
// Returns false (not handled, nothing written) when disabled by STATOR_NO_V02_TC_PREFILL / STATOR_NO_V20_GDN_PREFILL_V2,
// or when dim != 128, rows > 65535, any of x / z / y / w is not 16-byte aligned or a row stride is not a multiple of 8.
// ---------------------------------------------------------------------------------------------------------------
bool prefill_rmsnorm_gated(CudaStream& s, const GatedNormArgs& a, Status* err = nullptr);

// Frees the cached cuBLASLt handles / workspaces (optional; call at engine shutdown before the CUDA context dies).
void release_resources() noexcept;

// ===============================================================================================================
// Internal launchers (defined in the .cu files; arguments already validated by qw4_prefill_dispatch.cpp).
// `stream` is a cudaStream_t. Each returns Status::Ok() on a successful enqueue.
// ===============================================================================================================
namespace detail {

// cuBLASLt GEMM. Sets *handled = false (and returns Ok) when no algorithm is available for the shape / alignment.
Status lt_gemm_bf16(void* stream, const uint16_t* x, uint32_t x_stride, const uint16_t* w, void* y, uint32_t y_stride,
                    uint32_t rows, uint32_t n, uint32_t k, bool out_f32, bool* handled);

// Pre-warm only (create handle/workspace and cache heuristic without launching cublasLtMatmul).
Status lt_prewarm_bf16(void* stream, const uint16_t* x, uint32_t x_stride, const uint16_t* w, const void* y,
                       uint32_t y_stride, uint32_t rows, uint32_t n, uint32_t k, bool out_f32, bool* handled);

// X[r, s * n + j] <- rA(X + rA(y[r, j] * inj[r, s])) (bitwise == qw4_hc_write_elem epilogue).
Status launch_prefill_hc_write(void* stream, uint16_t* hc_x, const uint16_t* y, const uint16_t* inj, uint32_t rows,
                               uint32_t n, uint32_t y_stride, uint32_t hc_count, uint32_t hc_row_stride,
                               uint32_t inj_stride);

// Bitwise replica of qw4_bf16_gemv over any rows (one launch, grid.y = ceil(rows / 8)).
Status launch_prefill_gemv_rows(void* stream, const Qw4GemvParams& p, const uint16_t* x, const uint16_t* w, void* y,
                                uint16_t* hc_x, const uint16_t* hc_inj);

// Expert-grouping workspace layout (offsets in uint32 elements). P = rows * top_k token-expert pairs; the tile list
// has at most ceil(P / BM) + min(E, P) entries (each non-empty expert adds at most one partial tile).
struct MoeWsLayout {
    uint64_t counts    = 0; // u32 [E]      pairs per expert
    uint64_t cursor    = 0; // u32 [E]      scatter cursors
    uint64_t offsets   = 0; // u32 [E + 1]  exclusive prefix of counts
    uint64_t n_tiles   = 0; // u32 [1]
    uint64_t tile_e    = 0; // u32 [max_tiles] expert of tile t
    uint64_t tile_m0   = 0; // u32 [max_tiles] first group row of tile t
    uint64_t perm      = 0; // u32 [P]      pair indices grouped by expert
    uint64_t words     = 0; // total u32 words
    uint32_t max_tiles = 0;
};

inline MoeWsLayout moe_ws_layout(uint32_t rows, uint32_t top_k, uint32_t n_experts) noexcept {
    MoeWsLayout l{};
    const uint64_t P  = uint64_t(rows) * top_k;
    const uint64_t mt = (P + kMoeTileM - 1u) / kMoeTileM + (uint64_t(n_experts) < P ? uint64_t(n_experts) : P);
    l.max_tiles = static_cast<uint32_t>(mt);
    l.counts    = 0;
    l.cursor    = l.counts + n_experts;
    l.offsets   = l.cursor + n_experts;
    l.n_tiles   = l.offsets + n_experts + 1u;
    l.tile_e    = l.n_tiles + 1u;
    l.tile_m0   = l.tile_e + mt;
    l.perm      = l.tile_m0 + mt;
    l.words     = l.perm + P;
    return l;
}

// Routed experts, expert-grouped: count / scan / scatter + gate_up MMA + down MMA. Writes h [P, I] and
// y_experts [P, D] (P = rows * top_k, pair p = r * top_k + slot); pairs with an invalid expert id get y = 0.
struct MoeGroupLaunch {
    const uint16_t* x        = nullptr; // BF16 [rows, d_model] (dense)
    const int32_t*  ids      = nullptr; // I32 [rows, top_k]
    const uint16_t* weights  = nullptr; // BF16 [rows, top_k]
    const uint8_t*  w_gate   = nullptr; // U8 [E, I, D]
    const float*    s_gate   = nullptr; // F32 [E, I/128, D/128]
    const uint8_t*  w_up     = nullptr;
    const float*    s_up     = nullptr;
    const uint8_t*  w_down   = nullptr; // U8 [E, D, I]
    const float*    s_down   = nullptr; // F32 [E, D/128, I/128]
    uint16_t*       h        = nullptr; // BF16 [P, I]
    uint16_t*       y        = nullptr; // BF16 [P, D]
    void*           ws       = nullptr; // moe_group_ws_bytes()
    uint32_t        rows     = 0;
    uint32_t        top_k    = 0;
    uint32_t        n_experts = 0;
    uint32_t        d_model  = 0;
    uint32_t        d_ff     = 0;
};
Status launch_prefill_moe_experts(void* stream, const MoeGroupLaunch& m);

// Attention prefill (+ optional v0.16 union-sparse path when union_br != 0).
Status launch_qsa_attn_prefill(void* stream, const Qw4AttnParams& p, const uint16_t* q, const uint16_t* gate,
                               const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                               const int32_t* sel, const uint32_t* sel_count, uint16_t* out,
                               uint32_t union_br = 0u, uint32_t union_stride = 0u,
                               int32_t* union_groups = nullptr, uint8_t* union_mask = nullptr,
                               uint32_t* union_count = nullptr, bool qsa_union_v21 = false);

// Probe localSizeBytes on v0.16 union-sparse QSA kernels (asserts LOCAL: 0 in property tests).
Status qsa_prefill_v16_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);

// v0.20.0 QSA top-k V2 launcher (qw4_qsa_prefill.cu; arguments validated by prefill_qsa_topk). `scores` is the raw
// FP32 score bit pattern (may be nullptr when no row has cg > budget_groups).
Status launch_qsa_topk_v20(void* stream, const Qw4QsaTopkParams& p, const uint32_t* scores, int32_t* sel,
                           uint32_t* sel_count);

// Kernel attributes of the v0.20 QSA kernels (qw4_qsa_topk_v20): max localSizeBytes, max numRegs, max static +
// dynamic SMEM bytes, min resident 256-thread blocks / SM (cudaOccupancyMaxActiveBlocksPerMultiprocessor), and the
// number of kernels probed.
struct QsaV20Attrs {
    uint32_t max_local   = 0;
    uint32_t max_regs    = 0;
    uint32_t max_smem    = 0; // static sharedSizeBytes + dynamic smem bytes used at launch
    uint32_t topk_blocks = 0; // cudaOccupancyMaxActiveBlocksPerMultiprocessor >= 1
    uint32_t n_kernels   = 0;
};
Status qsa_v20_attrs_for_test(QsaV20Attrs* out);

// Host-side qw4_qsa_topk_v20 launch counter (monotonic, process wide) so tests can prove the V2 kernel ran.
uint64_t qsa_topk_v20_launches_for_test() noexcept;

// Kernel attributes of the v0.21 QSA kernels (qw4_qsa_attn_prefill_sparse_union_br2_v21): max localSizeBytes, max
// numRegs, max static SMEM bytes (0 B dynamic at launch), min resident 256-thread blocks / SM and kernels probed.
struct QsaV21Attrs {
    uint32_t max_local = 0;
    uint32_t max_regs  = 0;
    uint32_t max_smem  = 0;
    uint32_t blocks    = 0; // cudaOccupancyMaxActiveBlocksPerMultiprocessor (>= 1; 2 intended by __launch_bounds__)
    uint32_t n_kernels = 0;
};
Status qsa_v21_attrs_for_test(QsaV21Attrs* out);

// Host-side launch counters of the union BR=2 kernels (monotonic, process wide): V3 (qw4_qsa_attn_prefill_sparse_
// union_br2_v21) and V1 (qw4_qsa_attn_prefill_sparse_union_br2<async / sync>), so tests can prove which one ran.
uint64_t qsa_union_v21_launches_for_test() noexcept;
uint64_t qsa_union_v1_launches_for_test() noexcept;

// QSA indexer score TC prefill (qw4_qsa_prefill.cu).
Status launch_qsa_score_tc(void* stream, const Qw4QsaScoreParams& p, const uint16_t* q, const uint16_t* pool,
                           float* scores);

// GDN chunk TF32/BF16 TC prefill (qw4_gdn_prefill.cu).
Status launch_gdn_chunk_tc(void* stream, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                           const float* g, float* work, const float* state_in, float* state_out, uint16_t* out);

// Probe localSizeBytes on v0.15 GDN BF16 TC kernels (asserts LOCAL: 0 in property tests).
Status gdn_v15_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);

// v0.20.0 GDN prefill V2 (qw4_gdn_prefill.cu). Test hook: launches the qw4_gdn_chunk_{prep,scan}_v20 pair directly
// (ignores every env flag) with `pack_u` selecting BF16 (production) or FP32 U. With pack_u == false the V2 pair is
// BITWISE identical (out + state) to the V1 qw4_gdn_chunk_{prep,scan}_bf16_tc<true> pair. `work` must be 16-byte
// aligned (InvalidArgument otherwise).
Status launch_gdn_chunk_v20_for_test(void* stream, const Qw4GdnChunkParams& p, const uint16_t* qkv, const float* beta,
                                     const float* g, float* work, const float* state_in, float* state_out,
                                     uint16_t* out, bool pack_u);

// Kernel attributes of every v0.20 GDN prefill V2 kernel (prep / scan x pack_u): max localSizeBytes, max numRegs,
// max static SMEM bytes, scan / prep resident blocks per SM (cudaOccupancyMaxActiveBlocksPerMultiprocessor, min over
// instantiations), and the number of kernels probed.
struct GdnV20Attrs {
    uint32_t max_local     = 0;
    uint32_t max_regs      = 0;
    uint32_t max_smem      = 0;
    uint32_t scan_smem     = 0;
    uint32_t prep_smem     = 0;
    uint32_t scan_blocks   = 0;
    uint32_t prep_blocks   = 0;
    uint32_t n_kernels     = 0;
};
Status gdn_v20_attrs_for_test(GdnV20Attrs* out);

// v0.20.0 RMSNormGated V2 launcher (qw4_gdn_exact.cu; arguments validated by prefill_rmsnorm_gated).
Status launch_gdn_rmsnorm_gated_v20(void* stream, const Qw4GatedNormParams& p, const uint16_t* x, const uint16_t* z,
                                    const uint16_t* w, uint16_t* y);

// localSizeBytes / numRegs of qw4_gdn_rmsnorm_gated_v20 (qw4_gdn_exact.cu).
Status gdn_exact_v20_attrs_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* n_kernels);

} // namespace detail

} // namespace stator::qwen4::prefill
