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
// v0.18: lossless 2-bit coarse pre-screen in front of the Tier-1 NVFP4 pass (c = 1 and batch buckets <= 4). Read on
// every launcher call (record time for captured graphs), like every other HeadScreen flag.
inline bool head_2bit_screen_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V18_HEAD_2BIT"); }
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

// ---------------------------------------------------------------------------------------------------------------
// v0.18 2-bit coarse pre-screen (rollback STATOR_NO_V18_HEAD_2BIT=1; see qw4_head_screen.cu for the proof sketch).
//   W2[v, d] = s_row2[v] * e4m3(sb2[v, d / 32]) * (2 q - 3),  q in 0..3 (2 bits / weight, 32-element groups),
//   coeff2[v, c] bounds |exact_fp32(v) - approx2(v)| per 4-chunk exactly like the NVFP4 coeff4.
// Pipeline (c = 1, or batch buckets <= 4; zero host branches => CUDA-graph capturable):
//   pass0 (2-bit, ~0.29 B / weight) -> exact T2 = exact logit of the 2-bit argmax row -> select: rows with
//   approx2 + coeff2 . ||x_c|| + underflow slack < T2 are provably NOT the argmax (strictly below a real exact logit)
//   and get approx = -FLT_MAX; survivors (union over live slots) are compacted into a list -> NVFP4 pass1 on the
//   survivors only (bitwise == the v0.12 approx for those rows) -> the UNCHANGED exact T / candidates / Tier 2 /
//   exact verify. More than `hs2_cap` survivors => the survivor pass scans the full vocabulary (== v0.12 Tier 1).
// Built by head_screen_build() only when V >= kHs2MinVocab (the extra launches do not pay off on small vocabularies),
// D % 64 == 0 and the footprint stays <= kHs2MaxBytes; otherwise hs2_valid() is false and the v0.17 path runs.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kHs2MinVocab      = 16384u;
inline constexpr uint32_t kHs2MaxSurvivors  = 131072u;
inline constexpr uint32_t kHs2MaxBatch      = 4u;  // batch buckets 2 / 4 (R = 2..4 verify); larger buckets keep v0.17
inline constexpr uint32_t kHs2ListHeader    = 4u;  // u32 [count, pad, pad, pad] then survivor ids
inline constexpr uint64_t kHs2MaxBytes      = 200ull * 1000ull * 1000ull;

// Survivor-list capacity: more than half of the vocabulary surviving makes the compacted pass no cheaper than a scan.
constexpr uint32_t head_screen_2bit_cap(uint32_t vocab) noexcept {
    return (vocab / 2u) < kHs2MaxSurvivors ? (vocab / 2u) : kHs2MaxSurvivors;
}
// Device bytes of the v0.18 2-bit screen: codes [V, D/4] + E4M3 group scales [V, D/32] + s_row2 f32 [V] + coeff2
// float4 [V] + two survivor lists (c = 1 and batched).
constexpr uint64_t head_screen_2bit_bytes(uint32_t vocab, uint32_t dim) noexcept {
    return uint64_t(vocab) * (uint64_t(dim / 4u) + uint64_t(dim / 32u) + 4u + 16u) +
           2u * 4u * (uint64_t(kHs2ListHeader) + head_screen_2bit_cap(vocab));
}
// Qwen4 lm_head geometry (V = 248320, D = 2048): ~149 MB.
static_assert(head_screen_2bit_bytes(248320u, 2048u) < kHs2MaxBytes, "v0.18 2-bit screen must stay below 200 MB");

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
    CudaBuffer draft_partial;    // u64    [kDraftNvfp4MaxBlocks] per-block packed (logit key, ~row) maxima
    // v0.18 2-bit coarse pre-screen (built by head_screen_build when eligible; see kHs2MinVocab).
    uint32_t   hs2_vocab = 0;
    uint32_t   hs2_dim   = 0;
    uint32_t   hs2_cap   = 0;     // survivor-list capacity (head_screen_2bit_cap(V))
    CudaBuffer hs2_q;             // u8     [V, D / 4]  2-bit codes, element e of a 64-chunk: word e / 16, bits 2 (e % 16)
    CudaBuffer hs2_sb;            // u8     [V, D / 32] E4M3 group scales (one per 32 consecutive elements)
    CudaBuffer hs2_s_row;         // f32    [V]         per-row global scale
    CudaBuffer hs2_coeff4;        // float4 [V]         4-chunk FP64 error-bound coefficients (rounded up)
    CudaBuffer hs2_list;          // u32    [kHs2ListHeader + hs2_cap] c = 1 survivor count + ids
    CudaBuffer hs2_list_batch;    // u32    [kHs2ListHeader + hs2_cap] batched (union over live slots)
    bool valid() const noexcept {
        return vocab != 0 && dim != 0 && w_fp8.valid() && work.valid() && batch_approx.valid() && batch_work.valid();
    }
    bool draft_valid() const noexcept {
        return draft_vocab != 0 && draft_dim != 0 && draft_w_q.valid() && draft_sb.valid() && draft_s_row.valid() &&
               draft_row_coeff4.valid() && draft_partial.valid();
    }
    bool hs2_valid() const noexcept {
        return hs2_vocab != 0 && hs2_dim != 0 && hs2_cap != 0 && hs2_q.valid() && hs2_sb.valid() &&
               hs2_s_row.valid() && hs2_coeff4.valid() && hs2_list.valid() && hs2_list_batch.valid();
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
inline constexpr uint32_t kDraftNvfp4MaxBlocks = 768;

// Requires vocab > 0, dim % 32 == 0, dim <= kHeadScreenMaxDim, lm_head BF16 [V, D] 16-byte aligned. Allocates
// ~V * D * 0.5625 + 4 V bytes into `st` (the FP8 screen members are untouched). Synchronises `s` before returning.
Status head_screen_build_draft_nvfp4(CudaDevice& dev, CudaStream& s, const BufferView& lm_head, uint32_t vocab,
                                     uint32_t dim, HeadScreenState* st);

// Enqueue the NVFP4 draft argmax of ONE row: x BF16 [D] -> out_token I32 [1]. Requires st.draft_valid().
// v0.9 shortlist: when shortlist_n > 0 and shortlist_n + kDraftShortlistTailRows < V, only rows
// [0, shortlist_n) U [V - kDraftShortlistTailRows, V) are scanned (virtual index -> row map, grid
// min(ceil(rows / 8), kDraftNvfp4MaxBlocks)); otherwise (shortlist_n == 0 default, or N too large) the full vocabulary.
// shortlist_n is a record-time host value (frozen into a captured graph); callers typically pass draft_shortlist_size().
Status qw4_head_screen_draft_nvfp4(CudaStream& s, const HeadScreenState& st, const BufferView& x,
                                   const BufferView& out_token, uint32_t shortlist_n = 0u);

// Offline startup quantisation of lm_head (BF16 [V, D], 16-byte aligned, D % 16 == 0, D <= kHeadScreenMaxDim).
// v0.18: also builds the 2-bit coarse screen (hs2_*) when V >= kHs2MinVocab, D % 64 == 0 and the footprint is
// <= kHs2MaxBytes (an allocation failure there only leaves hs2_valid() false). Synchronises `s` before returning.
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
Status qw4_head_screen_batch(CudaStream& s, const HeadScreenState& st, const Qw4BatchCtrl* d_ctrl,
                             const BufferView& lm_head, const BufferView& x, uint32_t batch_bucket,
                             const BufferView& out_tokens);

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
