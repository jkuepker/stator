#pragma once

// src/models/qwen4/kernels/qw4_graph_ctrl.cuh — Phase 2 (v0.2.0) CUDA-Graph control block, `_ctrl` kernel launchers
// and FP8 HeadScreen declarations for Qwen4.
//
// Safe to include from pure C++20 translation units (no <cuda_runtime.h>; device helpers are guarded by
// `__CUDACC__`) and from `.cu` files.
//
// Device-indirection pattern (AGENTS.md §3.4): every host-varying per-step argument (pos0, rows, sparse flag,
// page-table pointer, token / ping-pong pointers, PLE context) lives in ONE device-resident `Qw4StepCtrl`, refreshed
// by a single tiny async H2D copy before `cudaGraphLaunch`. The `_ctrl` launchers below read those fields ON THE
// DEVICE, so a captured graph is never re-captured as the context grows or the QSA regime toggles. Launch
// dimensions depend ONLY on capture constants (rows, heads, head_dim, score_stride, ...), never on pos0 / sparse;
// blocks / threads beyond the live extent return early (block-uniform, before any barrier).
//
// Bit-exactness: every `_ctrl` kernel is the eager kernel body of qw4_qsa_attn_exact.cu / qw4_norm_hc_exact.cu /
// qw4_ple_exact.cu with its per-step parameters loaded from the ctrl block, so outputs are bitwise identical.

#include "qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace stator::qwen4 {

struct Qw4BatchCtrl; // defined in models/qwen4/qwen4_batch_decode.hpp

// ---------------------------------------------------------------------------------------------------------------
// Qw4StepCtrl
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4CtrlFlagPleFromHistory = 1u; // derive PLE ctx0/ctx1 from token_history[pos0 - 2 .. pos0 - 1]
// Round 2 cursor-free BatchMtp V2: ping-pong cursors of the slot, read on the device by gdn_conv / gdn_recurrent /
// gdn_recurrent_norm_v21 / ple_conv through their cursor_flags argument (== &Qw4StepCtrl::flags).
inline constexpr uint32_t kQw4CtrlFlagGdnCur  = 1u << 4;
inline constexpr uint32_t kQw4CtrlFlagConvCur = 1u << 5;
inline constexpr uint32_t kQw4CtrlFlagPleCur  = 1u << 6;

inline constexpr uint32_t qw4_ctrl_cursor_flags(uint32_t gdn_cur, uint32_t conv_cur, uint32_t ple_cur) noexcept {
    return ((gdn_cur & 1u) != 0u ? kQw4CtrlFlagGdnCur : 0u) | ((conv_cur & 1u) != 0u ? kQw4CtrlFlagConvCur : 0u) |
           ((ple_cur & 1u) != 0u ? kQw4CtrlFlagPleCur : 0u);
}

struct alignas(64) Qw4StepCtrl {
    uint32_t pos0;        // absolute position of row 0 (row r sits at pos0 + r)
    uint32_t rows;        // R = 1..8 active rows in this step
    uint32_t sparse;      // 1: sparse QSA regime ((pos0 + rows) / 4 > budget_groups), 0: dense causal
    uint32_t accepted;    // rows committed to the QSA tail ring (decode: == rows)
    uint32_t step_idx;    // monotonically increasing step counter (diagnostics)
    uint32_t flags;       // kQw4CtrlFlag*
    uint32_t page_tokens; // informational (kernels use the capture-time geometry)
    uint32_t max_pages;   // informational (page-table capacity)
    int32_t  ple_ctx0;    // history token h[pos0 - 2] (EOS before the sequence start)
    int32_t  ple_ctx1;    // history token h[pos0 - 1]
    uint32_t reserved0;
    uint32_t reserved1;
    const int32_t* page_table;    // device page table (null => fall back to the launcher argument)
    const int32_t* token_ids;     // device token ids of this step's rows (null => launcher argument)
    const int32_t* token_history; // device token history (used when kQw4CtrlFlagPleFromHistory is set)
    int32_t*       out_token_ids; // device output token ids
    void*          ping_buf;      // ping-pong buffers (selected per step by the host; kernels may use either)
    void*          pong_buf;
    uint64_t       ping_pong_offset;
    uint64_t       reserved2;
};

static_assert(std::is_trivially_copyable_v<Qw4StepCtrl>, "Qw4StepCtrl must be trivially copyable");
static_assert(std::is_standard_layout_v<Qw4StepCtrl>, "Qw4StepCtrl must be standard layout");
static_assert(alignof(Qw4StepCtrl) == 64, "Qw4StepCtrl is cache-line aligned");
static_assert(sizeof(Qw4StepCtrl) == 128, "Qw4StepCtrl layout");

// The QSA regime is a per-step property: sparse iff the LAST row sees more than `budget_groups` complete groups.
inline bool qw4_step_is_sparse(uint32_t pos0, uint32_t rows, uint32_t budget_groups = kQsaBudgetGroups) noexcept {
    return ((pos0 + rows) / QW4_QSA_RATIO) > budget_groups;
}

inline Qw4StepCtrl qw4_make_step_ctrl(uint32_t pos0, uint32_t rows, uint32_t budget_groups = kQsaBudgetGroups) noexcept {
    Qw4StepCtrl c{};
    c.pos0     = pos0;
    c.rows     = rows;
    c.sparse   = qw4_step_is_sparse(pos0, rows, budget_groups) ? 1u : 0u;
    c.accepted = rows;
    return c;
}

// ---------------------------------------------------------------------------------------------------------------
// `_ctrl` launchers (defined in qw4_decode_graph.cu). `ctrl` is a DEVICE pointer to a Qw4StepCtrl. The eager *Args
// structs are reused; their pos0 / sparse / accepted members are ignored (read from ctrl on the device), and
// `rows` is the capture-time row count (must equal ctrl->rows at launch time).
// ---------------------------------------------------------------------------------------------------------------
Status qw4_rope64_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const RopeArgs& a);
Status qw4_kv_append_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const KvAppendArgs& a);
Status qw4_qsa_compress_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaCompressArgs& a);
Status qw4_qsa_tail_commit_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaTailCommitArgs& a);
// a.score_stride MUST be set (capture-time column capacity >= any cg).
Status qw4_qsa_score_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaScoreArgs& a);
Status qw4_qsa_topk_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaTopkArgs& a);
Status qw4_attn_decode_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const AttnArgs& a);
Status qw4_ple_ids_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const PleIdsArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// Environment toggles (read on EVERY call; never cached, so tests can setenv / unsetenv)
// ---------------------------------------------------------------------------------------------------------------
inline bool qw4_env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}
inline bool head_screen_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V02_HEAD_SCREEN"); }
// v0.7 (A): batched lossless HeadScreen + fused device verdict on greedy MTP verify passes (R = 2..8).
inline bool verify_head_screen_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V07_VERIFY_HEADSCREEN"); }
// v0.7 (B): single-pass NVFP4 lm_head argmax for greedy MTP DRAFT tokens (never used for target tokens).
inline bool nvfp4_draft_head_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V07_NVFP4_DRAFT_HEAD"); }
// v0.7 (C): the trailing j = K MTP KV-completion row runs only when all K drafts are accepted.
inline bool mtp_defer_tail_row_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V07_MTP_DEFER_TAIL"); }
// v0.8: 2-tier NVFP4-first lossless HeadScreen (falls back to FP8 HeadScreen when disabled).
inline bool nvfp4_head_screen_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V08_NVFP4_HEAD_SCREEN"); }
// v0.9: MTP draft-head vocabulary shortlist (rows [0, N) U [V - kDraftShortlistTailRows, V)). Draft tokens only: every
// draft is re-checked by the exact trunk verify pass, so target parity (T = 0 spec_off == spec_mtp) is unaffected.
inline bool draft_shortlist_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V09_DRAFT_SHORTLIST"); }
inline constexpr uint32_t kDraftShortlistDefault = 32768u;
// Always-scanned vocabulary tail: covers Qwen4's special / control tokens at [248044, 248320) (276 rows).
inline constexpr uint32_t kDraftShortlistTailRows = 512u;
// Upper clamp for STATOR_QWEN4_DRAFT_SHORTLIST_N (far above any vocabulary; keeps N + kDraftShortlistTailRows
// overflow-free). Any N with N + kDraftShortlistTailRows >= V degrades to the full-vocabulary scan.
inline constexpr uint32_t kDraftShortlistMaxN = 1u << 24;

// Shortlist size N for qw4_head_screen_draft_nvfp4 (re-read on EVERY call, never cached):
//   * STATOR_NO_V09_DRAFT_SHORTLIST set (rollback)      -> 0u (full vocabulary; the rollback flag always wins);
//   * STATOR_QWEN4_DRAFT_SHORTLIST_N unset / empty      -> kDraftShortlistDefault;
//   * "0"                                               -> 0u (full vocabulary);
//   * plain decimal digits                              -> value, clamped to kDraftShortlistMaxN;
//   * anything else (sign, spaces, hex, trailing junk)  -> ignored (kDraftShortlistDefault).
inline uint32_t draft_shortlist_size() noexcept {
    if (!draft_shortlist_enabled()) {
        return 0u;
    }
    const char* v = std::getenv("STATOR_QWEN4_DRAFT_SHORTLIST_N");
    if (v == nullptr || v[0] == '\0') {
        return kDraftShortlistDefault;
    }
    uint64_t n = 0u;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return kDraftShortlistDefault;
        }
        n = n * 10u + static_cast<uint64_t>(*p - '0');
        if (n > kDraftShortlistMaxN) {
            n = uint64_t(kDraftShortlistMaxN) + 1u; // saturate: no overflow on arbitrarily long digit strings
        }
    }
    return n > kDraftShortlistMaxN ? kDraftShortlistMaxN : static_cast<uint32_t>(n);
}

// ---------------------------------------------------------------------------------------------------------------
// 2-Tier NVFP4-First HeadScreen: exact greedy top-1 over lm_head [V, D] BF16 with NVFP4 Tier-1 + conditional FP8 Tier-2.
//
// Guarantee (zero false negatives): with W_hat = s_row[v] * sb[v, d / 16] * e2m1(code), E = W - W_hat and x the
// hidden state partitioned into 4 block-16-aligned chunks c = 0..3:
//   |exact_fp32(v) - approx(v)| <= sum_c coeff4[v, c] * ||x_c||_2,
//   coeff4[v, c] = nextafterf(float(1.002 * (||E_{v,c}||_2 (1 + g) + 2 g ||W_{v,c}||_2)), +inf),
//   g = 1.01 * (max(D, 32) + 6) * 2^-24,
// (Cauchy-Schwarz per chunk + gamma_n bounds for both FP32 dot products). T is the exact FP32 logit of the
// approximate argmax row, so every row whose upper bound is below T is provably not the argmax.
// Tier 1 (NVFP4, ~286 MB) collects up to kMaxHeadScreenCandidates (4096, v0.9) candidates; if > 4096 (or
// force_fallback), Tier 2 conditionally runs FP8 screening per live slot on the GPU (zero host branch; CUDA-graph
// capturable). Candidates (<= 4096) are re-evaluated with the SAME reduction order as eager qw4_bf16_gemv (out_f32) by
// a grid-stride verify (min(ceil(V / 8), 1024) blocks, one atomicMax per warp); > 4096 after Tier 2 (or non-finite
// T, or STATOR_NO_V02_HEAD_SCREEN) takes the full exact BF16 -> FP32 argmax fallback on the GPU.
// Ties resolve to the lowest token id.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMaxHeadScreenCandidates = 4096;
inline constexpr uint32_t kHeadScreenMaxDim        = 8192;
inline constexpr uint32_t kMaxHeadScreenBatch      = 16; // == kMaxBatchDecode

struct alignas(16) Qw4HeadScreenWork {
    unsigned long long approx_best_key; // packed (order_key(approx), ~row) running max
    unsigned long long best_key;        // packed (order_key(exact logit), ~row) running max
    uint32_t num_cand;                  // TRUE candidate count (may exceed kMaxHeadScreenCandidates)
    uint32_t force_fallback;            // 1: skip screening, run the full exact argmax
    float    x_l2;                      // upper bound of ||x||_2
    float    threshold;                 // T = exact FP32 logit of the approximate argmax row
    int32_t  out_token;
    float    out_logit;
    uint32_t used_fallback;             // 1 when the full exact argmax produced the result
    uint32_t approx_row;
    float    x_l2_chunk[4];             // upper bounds of ||x_c||_2 for c = 0..3
    uint32_t used_tier2;                // 1 when Tier-2 FP8 fallback ran for this slot
    uint32_t tier1_cand_count;          // Tier-1 candidate count (captured before Tier-2 reset)
    uint32_t cand_ids[kMaxHeadScreenCandidates];
};
static_assert(std::is_trivially_copyable_v<Qw4HeadScreenWork>, "Qw4HeadScreenWork must be trivially copyable");
static_assert(std::is_standard_layout_v<Qw4HeadScreenWork>, "Qw4HeadScreenWork must be standard layout");
static_assert(alignof(Qw4HeadScreenWork) == 16, "Qw4HeadScreenWork must be 16-byte aligned");
static_assert((sizeof(Qw4HeadScreenWork) % 16u) == 0u, "Qw4HeadScreenWork size must be a multiple of 16 bytes");
static_assert(offsetof(Qw4HeadScreenWork, x_l2_chunk) == 48u, "Qw4HeadScreenWork::x_l2_chunk offset");
static_assert(offsetof(Qw4HeadScreenWork, used_tier2) == 64u, "Qw4HeadScreenWork::used_tier2 offset");
static_assert(offsetof(Qw4HeadScreenWork, tier1_cand_count) == 68u, "Qw4HeadScreenWork::tier1_cand_count offset");
static_assert(offsetof(Qw4HeadScreenWork, cand_ids) == 72u, "Qw4HeadScreenWork::cand_ids offset");
static_assert(sizeof(Qw4HeadScreenWork) == 72u + 4u * kMaxHeadScreenCandidates + 8u,
              "Qw4HeadScreenWork size (72 B header + cand_ids + 8 B alignas(16) tail pad)");

struct HeadScreenState {
    uint32_t   vocab = 0;
    uint32_t   dim   = 0;
    CudaBuffer w_fp8;        // u8  [V, D]
    CudaBuffer row_scale;    // f32 [V]
    CudaBuffer row_coeff;    // f32 [V]  error-bound coefficient
    CudaBuffer approx;       // f32 [V]  scratch (single-row)
    CudaBuffer work;         // Qw4HeadScreenWork (device, single-row)
    CudaBuffer batch_approx; // f32 [kMaxHeadScreenBatch, V] scratch (batched)
    CudaBuffer batch_work;   // Qw4HeadScreenWork [kMaxHeadScreenBatch] (device, batched)
    // v0.7/v0.8 NVFP4 head (serves both approximate Mode::MtpDraft and lossless Tier-1 screening when built).
    uint32_t   draft_vocab = 0;
    uint32_t   draft_dim   = 0;
    CudaBuffer draft_w_q;        // u8     [V, D / 2]  packed E2M1 codes, element e of a row at nibble e (low nibble first)
    CudaBuffer draft_sb;         // u8     [V, D / 16] E4M3 block scales (one per 16 consecutive elements)
    CudaBuffer draft_s_row;      // f32    [V]         per-row global scale
    CudaBuffer draft_row_coeff4; // float4 [V]         4-chunk FP64 error-bound coefficients (rounded up)
    CudaBuffer draft_partial;    // u64    [kDraftNvfp4PartialSlots + 1]: [0, kDraftNvfp4MaxBlocks) per-block packed
                                 //        (logit key, ~row) maxima, [kDraftNvfp4MaxBlocks, 2x) v0.19 runner-ups,
                                 //        [kDraftNvfp4DoneSlot] v0.20 fused-head done-ticket counter (u32, low half)
    bool valid() const noexcept {
        return vocab != 0 && dim != 0 && w_fp8.valid() && work.valid() && batch_approx.valid() && batch_work.valid();
    }
    bool draft_valid() const noexcept {
        return draft_vocab != 0 && draft_dim != 0 && draft_w_q.valid() && draft_sb.valid() && draft_s_row.valid() &&
               draft_row_coeff4.valid() && draft_partial.valid();
    }
};

// ---------------------------------------------------------------------------------------------------------------
// v0.7 NVFP4 draft head: W ~= s_row[v] * sb[v, d / 16] * e2m1[v, d], s_row = absmax_row / (6 * 448),
// sb = e4m3_satfinite(absmax_block / (6 * s_row)), codes = RNE-to-E2M1(w / (sb * s_row)) (never the -0 nibble 0x8).
// Dequantisation is exact (E2M1 x E4M3 products are exact FP16), accumulation is FP32 in fixed order; the result is an
// APPROXIMATE argmax (quantisation error), so it may only ever select DRAFT tokens: every draft is re-checked by the
// exact trunk verify pass, so target parity (T = 0 spec_off == spec_mtp) is unaffected. Single weight pass:
//   pass (grid <= kDraftNvfp4MaxBlocks x 256, x staged once per block in bank-conflict-free SMEM) -> per-block argmax
//   -> 1-block final argmax into out_token[0]. Zero host branches / syncs: CUDA-graph capturable. Ties / NaN follow the
//   HeadScreen key order (largest logit, then lowest id; NaN ranks as -inf).
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDraftNvfp4MaxBlocks    = 768;
inline constexpr uint32_t kDraftNvfp4PartialSlots = 2u * kDraftNvfp4MaxBlocks; // v0.19: top-1 + runner-up per block
// v0.20 MTP_DRAFT_V2: one extra u64 slot after the partial keys holds the fused head's u32 done-ticket counter (zeroed at
// build time, reset to 0 by the last block of every fused launch). draft_partial is allocated with this many bytes.
inline constexpr uint32_t kDraftNvfp4DoneSlot     = kDraftNvfp4PartialSlots;
inline constexpr uint64_t kDraftNvfp4PartialBytes = uint64_t(kDraftNvfp4PartialSlots + 1u) * 8u;

// ---------------------------------------------------------------------------------------------------------------
// v24 TP = 2 draft head: explicit scan ranges + rank-local top-2 export
// ---------------------------------------------------------------------------------------------------------------
// Scan range of qw4_head_screen_draft_nvfp4 over its (possibly vocab-sharded) V rows, selected by the trailing
// `tail_rows` argument:
//   * tail_rows == kDraftScanLegacyTail (default; every TP = 1 caller): the v0.9 rule on `shortlist_n` alone,
//     i.e. EXACTLY the explicit range (head, tail) = (shortlist_n, shortlist_n > 0 ? kDraftShortlistTailRows : 0).
//   * otherwise EXPLICIT: `shortlist_n` is the HEAD row count and `tail_rows` the TAIL row count. Rows
//     [0, head) U [V - tail, V) are scanned when that is a proper, non-empty subset of [0, V), i.e.
//     (head > 0 || tail > 0) && tail < V && head < V - tail (disjoint by construction); every other combination --
//     (0, 0), or head + tail >= V (overlapping / covering ranges) -- scans the FULL [0, V) exactly once per row (no row
//     is ever visited twice, so the runner-up / margin never sees a duplicate). A head-only (N, 0) or tail-only
//     (0, T) range is expressible because the full-scan fallback is keyed on BOTH counts.
// TP = 2 callers obtain each rank's (head, tail) from tp_draft_scan_range() (qwen4_tp.hpp): the exact intersection
// of the TP = 1 scan set with the rank's vocab shard (always a prefix U suffix of the shard).
inline constexpr uint32_t kDraftScanLegacyTail = 0xFFFFFFFFu;

// Virtual-row geometry of a draft scan (rows visited: idx in [0, n_rows) -> idx < head_n ? idx : tail_base + idx -
// head_n). The full scan is {V, V, 0} (identical kernel arguments to the pre-v24 full-vocabulary launch).
struct Qw4DraftScanPlan {
    uint32_t n_rows;
    uint32_t head_n;
    uint32_t tail_base;
};
inline Qw4DraftScanPlan qw4_draft_scan_plan(uint32_t vocab, uint32_t shortlist_n, uint32_t tail_rows) noexcept {
    const uint32_t head = shortlist_n;
    const uint32_t tail = (tail_rows == kDraftScanLegacyTail) ? (shortlist_n > 0u ? kDraftShortlistTailRows : 0u)
                                                              : tail_rows;
    // Written overflow-free: tail < V first, then head < V - tail (=> head + tail < V).
    const bool partial = (head > 0u || tail > 0u) && tail < vocab && head < vocab - tail;
    if (!partial) {
        return Qw4DraftScanPlan{vocab, vocab, 0u};
    }
    return Qw4DraftScanPlan{head + tail, head, vocab - tail};
}

// Rank-local top-2 record of one draft scan (16 B; `out_top2` of qw4_head_screen_draft_nvfp4, input of
// qw4_tp_draft_top2_allreduce). Logits are CANONICAL HeadScreen-key values (qw4_hs_unpack_logit: NaN -> -inf,
// -0 -> +0), so comparing them in key order across ranks reproduces the TP = 1 key order exactly.
//   v1    : best logit of the scan (largest logit, ties -> lowest row); -inf when no row was scanned.
//   id1   : LOCAL row id of v1 in [0, V); UINT32_MAX when no row was scanned.
//   v2    : logit of the best DISTINCT-row runner-up of the same scan (== v1 when 2+ rows tie for the top: the
//           runner-up of an intra-shard tie has logit v1 => margin 0, as on TP = 1); -inf when < 2 rows were scanned.
//   flags : kQw4DraftTop2HasTop1 (>= 1 row scanned) | kQw4DraftTop2HasRunnerUp (>= 2 rows scanned). The flags (not the
//           -inf sentinels) are authoritative: a scanned NaN / -inf row also carries v = -inf.
inline constexpr uint32_t kQw4DraftTop2HasTop1     = 1u;
inline constexpr uint32_t kQw4DraftTop2HasRunnerUp = 2u;
inline constexpr uint32_t kQw4DraftTop2NoId        = 0xFFFFFFFFu;
struct alignas(16) Qw4DraftTop2 {
    float    v1;
    uint32_t id1;
    float    v2;
    uint32_t flags;
};
static_assert(std::is_trivially_copyable_v<Qw4DraftTop2> && std::is_standard_layout_v<Qw4DraftTop2>,
              "Qw4DraftTop2 is a raw 16 B wire record");
static_assert(sizeof(Qw4DraftTop2) == 16u && alignof(Qw4DraftTop2) == 16u && offsetof(Qw4DraftTop2, v1) == 0u &&
                  offsetof(Qw4DraftTop2, id1) == 4u && offsetof(Qw4DraftTop2, v2) == 8u &&
                  offsetof(Qw4DraftTop2, flags) == 12u,
              "Qw4DraftTop2 wire layout {v1, id1, v2, flags}");

// Requires vocab > 0, dim % 32 == 0, dim <= kHeadScreenMaxDim, lm_head BF16 [V, D] 16-byte aligned. Allocates
// ~V * D * 0.5625 + 4 V bytes into `st` (the FP8 screen members are untouched). Synchronises `s` before returning.
Status head_screen_build_draft_nvfp4(CudaDevice& dev, CudaStream& s, const BufferView& lm_head, uint32_t vocab,
                                     uint32_t dim, HeadScreenState* st);

// Enqueue the NVFP4 draft argmax of ONE row: x BF16 [D] -> out_token I32 [1]. Requires st.draft_valid().
// v0.9 shortlist: when shortlist_n > 0 and shortlist_n + kDraftShortlistTailRows < V, only rows
// [0, shortlist_n) U [V - kDraftShortlistTailRows, V) are scanned (virtual index -> row map, grid
// min(ceil(rows / 8), kDraftNvfp4MaxBlocks)); otherwise (shortlist_n == 0 default, or N too large) the full vocabulary.
// shortlist_n is a record-time host value (frozen into a captured graph); callers typically pass draft_shortlist_size().
// v0.19 MTP_CONF_DEPTH: `out_margin` (optional F32 [1], device-addressable, 4-byte aligned; BufferView{} => the v0.18
//   top-1 kernels, nothing else written) additionally receives logit(top-1) - logit(best DISTINCT-row runner-up) of
//   the same scan (>= 0 for finite logits; +inf when only one row was scanned; NaN possible for non-finite logits).
//   out_token is BITWISE identical with or without it.
// v0.19 MTP_DRAFT_FAST: `fit_grid` clamps the persistent pass grid to the co-resident budget (cached at build-time
//   prewarm; legacy grid when unknown). Token and margin are BITWISE independent of fit_grid.
// v0.20 MTP_DRAFT_V2: `fused` runs pass + final reduction as ONE launch (qw4_head_screen_draft_nvfp4_fused: the last
//   block to finish reduces every block's partial keys; self-resetting done-ticket in draft_partial's tail slot).
//   Token and margin are BITWISE identical to fused = false; falls back to the two-kernel path when draft_partial
//   predates the tail slot (size < kDraftNvfp4PartialBytes).
// All three are record-time host values (frozen into a captured graph: callers fold them into the graph key).
// v24 TP2_HEADSCREEN (both optional; defaults => the pre-v24 launch, bitwise):
//   `out_top2` (optional Qw4DraftTop2, >= 16 B, 16-byte aligned; BufferView{} => nothing written): the scan's
//     rank-local {v1, id1, v2, flags} record (implies the top-2 kernels; out_token / out_margin are BITWISE unchanged).
//   `tail_rows` (record-time host value): kDraftScanLegacyTail (default) keeps the v0.9 shortlist rule; any other value
//     selects the EXPLICIT (head = shortlist_n, tail = tail_rows) range documented at kDraftScanLegacyTail.
Status qw4_head_screen_draft_nvfp4(CudaStream& s, const HeadScreenState& st, const BufferView& x,
                                   const BufferView& out_token, uint32_t shortlist_n = 0u,
                                   const BufferView& out_margin = BufferView{}, bool fit_grid = false,
                                   bool fused = false, const BufferView& out_top2 = BufferView{},
                                   uint32_t tail_rows = kDraftScanLegacyTail);
// Test-only: the pass grid qw4_head_screen_draft_nvfp4 would launch for (shortlist_n, top2, fit_grid, fused,
// tail_rows) on `s`.
Status qw4_head_screen_draft_grid_for_test(const HeadScreenState& st, CudaStream& s, uint32_t shortlist_n, bool top2,
                                           bool fit_grid, uint32_t* grid, bool fused = false,
                                           uint32_t tail_rows = kDraftScanLegacyTail);

// Offline startup quantisation of lm_head (BF16 [V, D], 16-byte aligned, D % 16 == 0, D <= kHeadScreenMaxDim).
// Synchronises `s` before returning.
Status head_screen_build(CudaDevice& dev, CudaStream& s, const BufferView& lm_head, uint32_t vocab, uint32_t dim,
                         HeadScreenState* out);

// Enqueue the full greedy pipeline for ONE row: x BF16 [D] -> out_token I32 [1] (+ optional out_logit F32 [1]).
// With STATOR_NO_V02_HEAD_SCREEN set at record time only the exact fallback is recorded.
Status qw4_head_screen_candidates(CudaStream& s, const HeadScreenState& st, const BufferView& lm_head,
                                  const BufferView& x, const BufferView& out_token,
                                  const BufferView& out_logit = BufferView{});

// Enqueue the batched greedy pipeline for up to `batch_bucket` (1..kMaxHeadScreenBatch) rows:
// x BF16 [batch_bucket, D] -> out_tokens I32 [batch_bucket] (only live slots b < d_ctrl->active_count are touched).
// CUDA-Graph capturable via device-resident `d_ctrl`.
// v24 TP2_HEADSCREEN: `out_logits` (optional F32 [batch_bucket], 4-byte aligned; BufferView{} => the pre-v24 launch,
// nothing else written) receives, for every live slot b, the winning EXACT logit -- the same canonical key value as
// qw4_head_screen_candidates' out_logit (qw4_hs_unpack_logit(best_key): the BF16 -> FP32 exact-GEMV logit of
// out_tokens[b], -0 reported as +0, NaN as -inf). With out_logits valid, DEAD slots b in [active_count, batch_bucket)
// are written too: out_tokens[b] = -1 and out_logits[b] = qNaN (0x7FC00000), i.e. the "no candidate" record of
// qw4_tp_vocab_top1_allreduce mode A, so a capture-time `rows = batch_bucket` all-reduce is deterministic on every
// rank whatever active_count is at replay. out_tokens of live slots is BITWISE unchanged.
Status qw4_head_screen_batch(CudaStream& s, const HeadScreenState& st, const Qw4BatchCtrl* d_ctrl,
                             const BufferView& lm_head, const BufferView& x, uint32_t batch_bucket,
                             const BufferView& out_tokens, const BufferView& out_logits = BufferView{});

// Backward-compatible alias (same pipeline).
inline Status head_screen_greedy(CudaStream& s, const HeadScreenState& st, const BufferView& lm_head,
                                 const BufferView& x, const BufferView& out_token,
                                 const BufferView& out_logit = BufferView{}) {
    return qw4_head_screen_candidates(s, st, lm_head, x, out_token, out_logit);
}

// Copies the device work block to the host and synchronises (tests / diagnostics only).
Status head_screen_read_work(CudaStream& s, const HeadScreenState& st, Qw4HeadScreenWork* out);

namespace detail {
// Strict-IEEE exact stages (compiled in qw4_decode_graph.cu; the screening stages live in qw4_head_screen.cu).
Status head_exact_best_launch(void* raw_stream, const uint16_t* lm_head, const uint16_t* x, Qw4HeadScreenWork* work,
                              uint32_t dim, uint32_t tier2_only = 0u);
Status head_exact_verify_launch(void* raw_stream, const uint16_t* lm_head, const uint16_t* x,
                                Qw4HeadScreenWork* work, uint32_t vocab, uint32_t dim);
Status head_exact_best_batch_launch(void* raw_stream, const Qw4BatchCtrl* d_ctrl, const uint16_t* lm_head,
                                    const uint16_t* x, Qw4HeadScreenWork* work, uint32_t batch_bucket, uint32_t dim,
                                    uint32_t tier2_only = 0u);
Status head_exact_verify_batch_launch(void* raw_stream, const Qw4BatchCtrl* d_ctrl, const uint16_t* lm_head,
                                      const uint16_t* x, Qw4HeadScreenWork* work, uint32_t batch_bucket,
                                      uint32_t vocab, uint32_t dim);
} // namespace detail

} // namespace stator::qwen4

// ---------------------------------------------------------------------------------------------------------------
// Device helpers shared by the two head-screen translation units (integer only: identical under any math flags).
// ---------------------------------------------------------------------------------------------------------------
#if defined(__CUDACC__)
namespace stator::qwen4::detail {

// Monotone FP32 -> u32 key (larger float => larger key). NaN maps to the -inf key; -0 maps to +0.
__device__ __forceinline__ uint32_t qw4_hs_order_key(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u = 0xFF800000u;
    } else if ((u & 0x7FFFFFFFu) == 0u) {
        u = 0u;
    }
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float qw4_hs_key_to_float(uint32_t key) {
    const uint32_t u = (key & 0x80000000u) != 0u ? (key & 0x7FFFFFFFu) : ~key;
    return __uint_as_float(u);
}

// (order key, ~row): atomicMax keeps the largest logit, ties to the LOWEST row.
__device__ __forceinline__ unsigned long long qw4_hs_pack(float logit, uint32_t row) {
    return (static_cast<unsigned long long>(qw4_hs_order_key(logit)) << 32) |
           static_cast<unsigned long long>(0xFFFFFFFFu - row);
}
__device__ __forceinline__ uint32_t qw4_hs_unpack_row(unsigned long long k) {
    return 0xFFFFFFFFu - static_cast<uint32_t>(k & 0xFFFFFFFFull);
}
__device__ __forceinline__ float qw4_hs_unpack_logit(unsigned long long k) {
    return qw4_hs_key_to_float(static_cast<uint32_t>(k >> 32));
}

} // namespace stator::qwen4::detail
#endif
