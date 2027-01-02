// src/models/qwen4/qwen4_graph.cpp — Qwen4Engine: forward graph (contract §0–§7), chunked prefill on the absolute
// 64-token grid, R = 1 decode, prefix-cache resume through Qwen4StateCodec, CPU PLE gather, built-in MTP speculative
// decoding (contract §8) and the worker loop. See qwen4_graph.hpp for the design summary.
//
// KERNEL-LANE COUPLING: every kernel dispatch goes through `Kern` (= `Qwen4Kernels`, `kernels/qwen4_kernels.hpp`, kernels
// lane): `k.<op>(CudaStream&, const <Op>Args&)` with the Args structs of that header (field names verified against it).

#include "qwen4_graph.hpp"

#include "qwen4_batch_decode.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_cuda_graph.hpp"
#include "qwen4_dflash.hpp"
#include "qwen4_mtp_opt.hpp"
#include "qwen4_snap_offload.hpp"
#include "qwen4_solospec.hpp"
#include "qwen4_state_codec.hpp"
#include "qwen4_tp.hpp"
#include "qwen4_tree_spec.hpp"
#include "qwen4_weights.hpp"
#include "kernels/qw4_dflash_kernels.hpp"
#include "kernels/qw4_fp8row_dispatch.hpp"
#include "kernels/qw4_nvfp4_dense_dispatch.hpp"
#include "kernels/qw4_nvfp4_dispatch.hpp"
#include "kernels/qw4_prefill_dispatch.hpp"
#include "kernels/qw4_solospec_kernels.hpp"
#include "kernels/qwen4_kernels.hpp" // Bf16GemvArgs, HcReadArgs, MoeLayerArgs, ... + qw4_* dispatchers (kernels lane)

#include "cache/cache_internal.hpp"
#include "cache/kv_admission.hpp"
#include "cache/kv_pool_views.hpp"
#include "format/hash.hpp"
#include "kernels/host_sampling.hpp"

#include "armature/morph_spec.hpp"

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <deque>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// CUDA events for the opt-in DFlash2 phase profiler only (STATOR_DFLASH_PROFILE=1); same guard as qwen4_cuda_graph.cpp.
// Host fallback builds (no CUDA toolkit) time the phases with the host clock instead.
#if !defined(STATOR_HAS_CUDA)
#  if defined(__has_include)
#    if __has_include(<cuda_runtime.h>)
#      define STATOR_HAS_CUDA 1
#    endif
#  endif
#endif
#if !defined(STATOR_HAS_CUDA)
#  define STATOR_HAS_CUDA 0
#endif
#if STATOR_HAS_CUDA
#  include <cuda_runtime.h>
#endif

namespace stator::qwen4 {

const ModelBackend& backend() noexcept; // src/models/qwen4/qwen4_backend.cpp

namespace {

#define Q4_TRY(expr)                      \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

enum class Head : uint8_t { None, Last, All, Logits };     // Logits: mixer + lm_head for every row (<= kLogitRowBlock)
enum class Mode : uint8_t { Prompt, Decode, Verify, MtpDraft, BatchDecode };

// What a Verify pass left on the device besides (possibly) sc.logits. run_pass is the ONLY place that decides; the
// caller branches on this report instead of re-deriving the gates.
struct VerifyOut {
    bool targets = false; // sc.mb_tok[0 .. R - 1] = greedy target of every verify row (sc.logits may be unwritten)
    bool verdict = false; // sc.mtp_verdict[0 .. K + 1] = device greedy verdict (K = R - 1), visible after run_pass
};

struct PassReq {
    SequenceKVState* kv   = nullptr;
    Qwen4SlotState*  st   = nullptr;
    const int32_t*   ids  = nullptr;   // host token ids of the rows (ids[rows] must exist when `next_ids_ok`)
    uint32_t         pos0 = 0;
    uint32_t         rows = 0;
    Mode             mode = Mode::Prompt;
    Head             head = Head::None;
    bool             collect     = false;
    bool             last_prompt = false;  // this pass contains the final prompt row (MTP row for it comes from drafting)
    bool             next_ids_ok = false;  // ids[rows] is a real prompt token (MTP prefill rows need the shifted ids)
    bool             need_logits = true;   // when false on greedy Decode R=1 / Verify, HeadScreen skips writing [R, V] logits
    bool             fuse_verdict = false; // Verify: greedy targets -> sc.mb_tok + device verdict inside the pass (graph)
    bool             capture_dflash_taps = false; // Rank 0 DFlash2: capture AttnNext taps at target_layer_ids + 1
    uint32_t         mid_snap_rows = 0;    // R1 single-pass floor64(P): D2D checkpoint after this many rows (multiple of 64)
    VerifyOut*       verify_out  = nullptr; // Verify: filled by run_pass
    // Position plumbing (default: the trunk position buffer).
    BufferView       pos;
    BufferView       ids_view;             // optional device token ids (skips host->sc.ids copy, e.g. Verify draft_tok)
    uint32_t         pos_stride  = 0;
    // MTP draft rows: committed tail is shadowed by a work copy, raw indexer-k rows are kept for the deferred commit.
    BufferView       tail_override;
    BufferView       krow_keep;
    DebugForwardResult* decisions = nullptr;
    // v23 tree verify (Mode::Verify only; nullptr => the row-order verify): host copy of the canonical TreePlan whose
    // device image is `tree_plan` (rows 0 .. tree_chain - 1 = the main chain in row order, rows >= tree_chain = leaves
    // hanging off the chain). Row r sits at logical position pos0 + depth[r]. The pass also enqueues the tree verdict.
    const TreePlan*  tree        = nullptr;
    BufferView       tree_plan;
    uint32_t         tree_chain  = 0;
    float            tree_temp   = 0.0f;   // > 0: Mode B verdict on the [R, V] logits; else greedy targets
    uint64_t         tree_seed   = 0;
    uint32_t         tree_offset = 0;
};

// Teacher-forced log-softmax row -> top-k entries (+ the actual token when outside the top-k).
std::vector<LogprobEntry> logprob_row(const float* l, uint32_t V, uint32_t top_k, int32_t actual) {
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < V; ++i) mx = std::max(mx, double(l[i]));
    double se = 0.0;
    for (uint32_t i = 0; i < V; ++i) se += std::exp(double(l[i]) - mx);
    const double lse = mx + std::log(se);
    auto better = [&](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); };
    const uint32_t k = std::min(top_k, V);
    std::vector<int32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = static_cast<int32_t>(i);
    if (k > 0) std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
    std::vector<LogprobEntry> out;
    out.reserve(k + 1);
    bool have_actual = false;
    for (uint32_t r = 0; r < k; ++r) {
        out.push_back({idx[r], static_cast<float>(double(l[idx[r]]) - lse), static_cast<int32_t>(r + 1)});
        if (idx[r] == actual) have_actual = true;
    }
    if (!have_actual && actual >= 0 && static_cast<uint32_t>(actual) < V) {
        int32_t rank = 1;
        for (uint32_t i = 0; i < V; ++i) {
            if (better(static_cast<int32_t>(i), actual)) ++rank;
        }
        out.push_back({actual, static_cast<float>(double(l[actual]) - lse), rank});
    }
    return out;
}

// T > 0 distributions sampled on the host: the MTP draft distribution q and the SoloSpec verify target. Same filter
// semantics as the GPU sampler (logit_bias -> top_k -> top_p -> min_p, NaN logits excluded).
using host_sampling::filtered_probs;

// Kernel dispatcher (kernels lane, verified against swarm-qw4-kernels `qwen4_kernels.hpp`): `Qwen4Kernels::<op>(CudaStream&, args)`.
using Kern = Qwen4Kernels;

// v0.22 MTP_PREFILL_KV_ONLY observability (test-only reads via qw4_v22_mtp_prefill_counts_for_test): MTP prefill layer
// runs that took the K/V/QSA-only body vs the full encode_layer fallback (STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1).
std::atomic<uint64_t> g_v22_mtp_prefill_kv_only_calls{0};
std::atomic<uint64_t> g_v22_mtp_prefill_full_calls{0};
std::atomic<uint64_t> g_v22_prompt_lookup_steps{0};
std::atomic<uint64_t> g_v22_prompt_lookup_catchup_rows{0};
// v23 TREE_SPEC observability (test-only reads via qw4_v23_tree_counts_for_test): branched tree verify steps, steps
// whose winning path left the main chain, exact depth-1 top-2 probes, and MTP rows handed to the lookup catch-up.
std::atomic<uint64_t> g_v23_tree_steps{0};
std::atomic<uint64_t> g_v23_tree_off_chain_wins{0};
std::atomic<uint64_t> g_v23_tree_probes{0};
std::atomic<uint64_t> g_v23_tree_catchup_rows{0};

// v24 TP = 2 observability (test-only reads via qw4_v24_tp2_counts_for_test; process-wide, both in-process ranks count).
// Host RECORD-time events: a captured graph replays without touching them, so a counter moving after a live env flip
// proves the step was re-recorded (new graph key), never served by a stale graph.
enum V24TpCounter : uint32_t {
    kV24HcFused = 0,      // tp_allreduce_hc_write via the fused comm->all_reduce_bf16_hc_write
    kV24HcUnfused,        // ... via the all_reduce_bf16 + hc_write fallback (fused returned Unsupported)
    kV24HeadScreen,       // TP greedy target head: sharded HeadScreen (candidates / verify batch) + mode-A top-1
    kV24HeadExact,        // TP greedy target head: v23 exact vocab-parallel lm_head GEMV top-1
    kV24BatchScreen,      // TP BatchDecode head: sharded qw4_head_screen_batch + mode-A top-1
    kV24BatchExact,       // TP BatchDecode head: v23 exact top-1
    kV24DraftNvfp4,       // TP greedy MTP draft head: sharded NVFP4 draft head + draft top-2 all-reduce
    kV24DraftScreen,      // TP greedy MTP draft head: sharded HeadScreen + mode-A top-1
    kV24DraftExact,       // TP greedy MTP draft head: v23 exact top-1
    kV24GraphRecords,     // TP graph recordings (decode / verify / MTP draft / chain / batch), 4 slots indexed by the
                          // key bits (sharded head recorded ? 1 : 0) | (ROCE_FAST ? 2 : 0)
    kV24CounterCount = kV24GraphRecords + 4u,
};
std::atomic<uint64_t> g_v24_tp_counts[kV24CounterCount]{};
void v24_count(uint32_t idx) noexcept { g_v24_tp_counts[idx].fetch_add(1u, std::memory_order_relaxed); }

// STATOR_NO_V24_ROCE_FAST (same parse as the RoCE backend's live gate, re-read on every call): when set the collective
// refuses the fused all_reduce_bf16_hc_write (Unsupported) and runs the v23 single-CTA pipeline. Only consulted on TP = 2
// to key captured graphs (the collective itself decides which kernels a capture records).
bool roce_fast_v24_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V24_ROCE_FAST"); }

// Test-only (STATOR_TEST_V23_TREE_FORCE, re-read per step): "1" branches at depth 1 whenever the draft has a distinct
// runner-up (probability gates bypassed), "2" additionally swaps the top-1 / top-2 tokens so the sibling row carries
// the MTP top-1 (exercises off-chain wins). Verification stays exact, so T = 0 parity must hold in every mode.
uint32_t tree_force_mode_v23() noexcept {
    const char* v = std::getenv("STATOR_TEST_V23_TREE_FORCE");
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0u;
    return v[0] == '2' ? 2u : 1u;
}

// Test-only engine -> Impl registry (Qwen4Engine::impl_ is private; the *_for_test hooks below look engines up here).
// Registered in Qwen4Engine::Qwen4Engine, removed in ~Qwen4Engine.
std::mutex                                                      g_v22_engine_registry_mu;
std::vector<std::pair<const Qwen4Engine*, Qwen4Engine::Impl*>> g_v22_engine_registry;

void v22_register_engine(const Qwen4Engine* e, Qwen4Engine::Impl* impl) {
    std::lock_guard<std::mutex> lk(g_v22_engine_registry_mu);
    for (auto& kv : g_v22_engine_registry) {
        if (kv.first == e) {
            kv.second = impl;
            return;
        }
    }
    g_v22_engine_registry.emplace_back(e, impl);
}

void v22_unregister_engine(const Qwen4Engine* e) noexcept {
    std::lock_guard<std::mutex> lk(g_v22_engine_registry_mu);
    for (size_t i = 0; i < g_v22_engine_registry.size(); ++i) {
        if (g_v22_engine_registry[i].first == e) {
            g_v22_engine_registry[i] = g_v22_engine_registry.back();
            g_v22_engine_registry.pop_back();
            return;
        }
    }
}

Qwen4Engine::Impl* v22_lookup_engine(const Qwen4Engine* e) {
    std::lock_guard<std::mutex> lk(g_v22_engine_registry_mu);
    for (const auto& kv : g_v22_engine_registry) {
        if (kv.first == e) return kv.second;
    }
    return nullptr;
}

// ---- v23 TP = 2 lockstep channel (rank 0 -> rank 1, qwen4_tp.hpp TpStepCommand over CollectiveBackend) ---------------
// Rank 0 owns the scheduler (HTTP queue, admission, sampling, slots) and broadcasts ONE command per top-level scheduler
// action; rank 1 runs the very same Impl functions on mirrored requests. Every value those functions branch on is either
// carried by the command (request payload, latched cancel flags, mtp_eligible, spec_rt) or produced on the device
// identically on both ranks (all-reduced HC streams, vocab-parallel argmax ids, all-gathered full logits, verdicts), so
// both ranks enqueue the same collectives in the same order.
//   kNone           idle heartbeat (rank 0 sends one every kTpHeartbeat while idle; keeps the control timeout away)
//   kStepPrefill    prefill_step(seq_id = slot_id, max_rows = rows); pos0 = prefill cursor (cross-check);
//                   flags kTpFlagFirst => the serialized request follows (tokens[0] = payload bytes)
//   kStepDecode     k_draft = kTpDecodeOne: decode_one(seq_id = tokens[0]) (tokens[1] anchor, tokens[2] seq_len);
//                   k_draft = kTpDecodeBatch: decode_batch(rows candidates: seq ids tokens[0..15], anchors [16..31],
//                   seq_len [32..47]; flags bit i cancel, bit 16 + i mtp_eligible; pos0 = spec_rt)
//   kPromptLogprobs eval_prompt_logprobs (flags 0) or debug_forward (kTpFlagDebug); slot_id = seq id; payload follows
//   kShutdown       rank 0 stop(): rank 1 drains, releases its mirrors and leaves its worker loop (is_ready() = false)
constexpr auto     kTpHeartbeat   = std::chrono::milliseconds(500);
constexpr uint32_t kTpDecodeOne   = 1u;
constexpr uint32_t kTpDecodeBatch = 2u;
constexpr uint32_t kTpFlagFirst   = 1u; // kStepPrefill: first chunk of a request (payload follows)
constexpr uint32_t kTpFlagCancel  = 2u; // kStepPrefill / decode one: latched cancel flag
constexpr uint32_t kTpFlagMtpElig = 4u; // decode one: Active::mtp_eligible
constexpr uint32_t kTpFlagSpecRt  = 8u; // decode one: runtime spec A/B flag
constexpr uint32_t kTpFlagDFlashSuffix = 16u; // kStepVerify: suffix-bypass DFlash2 verify (no GPU draft)
constexpr uint32_t kTpFlagDebug   = 1u; // kPromptLogprobs: debug_forward instead of eval_prompt_logprobs
constexpr uint32_t kTpReqMagic    = 0x51345251u; // "QR4Q"
// Rows of the TP vocab-parallel lm_head scratch: prompt_logprobs blocks, verify R <= 8 and batch decode buckets.
constexpr uint32_t kTpHeadRows = std::max({kLogitRowBlock, kRowsPerStepMax, kMaxBatchDecode});
static_assert(kMaxBatchDecode <= 16u, "decode-batch command packs 16 cancel + 16 mtp_eligible bits into flags");
static_assert(3u * kMaxBatchDecode <= kTpMaxCmdTokens, "decode-batch command carries 3 x 16 ints in tokens[]");
static_assert(kTpHeadRows >= kMaxHeadScreenBatch && kTpHeadRows >= kMaxBatchDecode && kTpHeadRows >= kRowsPerStepMax,
              "v24 mode-A scratch (tp_ids / tp_vals) covers verify R <= 8 and every batch-decode bucket");

// v25 TP = 2 DFlash2 wire proposal (rank 0 -> rank 1 after select_chain, 40 B padding-free POD).
struct TpDFlashWireProposal {
    uint32_t magic;                  // kTpReqMagic
    uint32_t k;                      // 0..kMaxSpecDraft (UINT32_MAX => rank 0 select_chain failed)
    int32_t  ids[kMaxSpecDraft];     // valid [0..k)
    uint32_t pad;                    // 0
};
static_assert(std::is_trivially_copyable_v<TpDFlashWireProposal> && sizeof(TpDFlashWireProposal) == 40,
              "TpDFlashWireProposal is a padding-free 40 B POD struct");

// v25 DFlash2 live rollback flags (re-read per call, never cached).
bool dflash_graphs_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V25_DFLASH_GRAPHS"); }
bool dflash_suffix_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V25_DFLASH_SUFFIX"); }
bool dflash_headscreen_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V25_DFLASH_HEADSCREEN"); }
// v25 Wave 2 (Lane B) live rollback flags (re-read per call, never cached):
//   STATOR_NO_V25_DFLASH_NVFP4_HEAD=1  DFlash2 lm_head top-16 skips the NVFP4_G16 head_screen draft head (FP8 / BF16)
//   STATOR_NO_V25_DFLASH_HEAD_GRAPH=1  DFlash2 head path (TP: broadcast_h + lm_head top-16 + gather / merge) runs
//                                      eagerly and every verify syncs the in-flight async commit (exact Wave 1 flow)
//   STATOR_NO_V25_DFLASH_ADAPTIVE_K=1  fixed k_req = min(cap, spec_k) and the Wave 1 selector cut
bool dflash_nvfp4_head_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V25_DFLASH_NVFP4_HEAD"); }
bool dflash_head_graph_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V25_DFLASH_HEAD_GRAPH"); }
bool dflash_adaptive_k_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V25_DFLASH_ADAPTIVE_K"); }
//   STATOR_NO_V25_DFLASH_REWARD_K=1    restore the {3, 7} probe controller (dflash_adapt_pick_k / dflash_adapt_trim) instead
//                                      of full-depth drafting + reward-optimal verify depth in {1, 2, 3, 5, 7}
bool dflash_reward_k_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V25_DFLASH_REWARD_K"); }

// v25 DFlash2 head graph: GraphKey::step_kind of the captured draft-head pipeline (engine-global df_* scratch only, so
// one graph per (k_req, head mode, TP key bits) serves every slot). 0 decode, 1 verify, 2 MTP draft, 3 batch decode,
// 4 commit_verify, 5 MTP chain, 6 Qwen4DFlashDrafter block (same stream).
constexpr uint8_t kDFlashHeadStepKind = 7u;
static_assert(kDFlashHeadStepKind > 2u && kDFlashHeadStepKind != kBatchDecodeStepKind &&
                  kDFlashHeadStepKind != kMtpChainStepKind && uint32_t(kDFlashHeadStepKind) != kDFlashStepKind,
              "DFlash2 head GraphKey::step_kind must not collide with decode/verify/draft/batch/chain/dflash block");
static_assert(kBatchMtpStepKind > 2u && kBatchMtpStepKind != kBatchDecodeStepKind &&
                  kBatchMtpStepKind != kMtpChainStepKind && uint32_t(kBatchMtpStepKind) != kDFlashStepKind &&
                  kBatchMtpStepKind != kDFlashHeadStepKind,
              "R1 BatchMtp GraphKey::step_kind must not collide with any other step kind");
// DFlash2 lm_head top-16 formats (GraphKey::flags bits 0..1 of the head graph).
constexpr uint8_t kDFlashHeadBf16  = 0u;
constexpr uint8_t kDFlashHeadFp8   = 1u;
constexpr uint8_t kDFlashHeadNvfp4 = 2u;

// v25 Spark adaptive k (per-request controller, rank 0 only; carried to rank 1 by TpStepCommand::k_draft / the wire
// proposal). Two verify buckets only: k in {3, 7} (R_verify in {4, 8}) whenever the step allows k >= 3, so the trunk
// verify / commit_verify CUDA graphs (one per R_verify x cursor state) never thrash across k = 1 / 2 / 4 / 5 / 6.
// Starts optimistic at k = 7; a low acceptance EMA demotes to k = 3, full / strong accepts ramp straight back to 7,
// and a demoted stream probes k = 7 every kDFlashProbeEvery GPU steps.
struct DFlashAdaptState {
    float    acc_ema     = 0.75f; // EMA of accepted / K_draft over GPU-drafted steps
    uint32_t k_target    = 7u;    // current depth target in {3, 7} (clamped to the step's max_k)
    uint32_t steps       = 0u;    // GPU-drafted steps observed
    uint32_t since_probe = 0u;    // GPU steps since the last full-depth probe while demoted
    bool     probing     = false; // the current step is a full-depth probe (permissive selector cut)
};
constexpr uint32_t kDFlashProbeEvery = 12u;

// Rounds a draft depth to the 2-tier verify buckets {3, 7} without ever exceeding `avail` (the number of valid
// candidates / the step cap): avail < 3 => avail (near max_tokens / context end); else raw <= 3 => 3; else 7 when 7
// candidates exist, otherwise 3 (never an odd transient R graph such as k = 5 right at EOS). 0 stays 0.
constexpr uint32_t dflash_bucket_2tier_k(uint32_t raw_k, uint32_t avail) noexcept {
    if (raw_k == 0u || avail == 0u) return 0u;
    if (avail < 3u) return avail;
    if (raw_k <= 3u) return 3u;
    return avail >= 7u ? 7u : 3u;
}

// Choose k_req in {3, 7} (clamped to max_k). max_k < 3 => max_k (nothing to adapt).
inline uint32_t dflash_adapt_pick_k(DFlashAdaptState* s, uint32_t max_k) noexcept {
    s->probing = false;
    if (max_k < 3u) return max_k;
    const uint32_t max_b = max_k >= 7u ? 7u : 3u;
    uint32_t       k     = (s->k_target >= 7u) ? max_b : 3u;
    if (k < max_b) {
        if (++s->since_probe >= kDFlashProbeEvery) {
            s->since_probe = 0u;
            s->probing     = true;
            k              = max_b;
        }
    } else {
        s->since_probe = 0u;
    }
    return k;
}

// Cumulative selector-confidence cut for the current step: permissive on high-acceptance streams (and probes), so a
// k = 7 chain is only trimmed (down to the k = 3 bucket, never below) when its cumulative confidence collapses.
inline float dflash_adapt_conf_cut(const DFlashAdaptState& s) noexcept {
    if (s.probing || s.acc_ema >= 0.55f) return 0.03f;
    if (s.acc_ema >= 0.45f) return 0.08f;
    return 0.18f;
}

// Feed one GPU-drafted verify outcome (K_draft = verified draft length, accepted <= K_draft).
inline void dflash_adapt_update(DFlashAdaptState* s, uint32_t K_draft, uint32_t accepted) noexcept {
    if (K_draft == 0u) return;
    const float r = float(std::min(accepted, K_draft)) / float(K_draft);
    // Responsive EMA; a (rare, near-EOS) K_draft < 3 outcome says little about deeper chains: scale by K_draft / 3.
    const float alpha = 0.35f * std::min(1.0f, float(K_draft) / 3.0f);
    s->acc_ema = (1.0f - alpha) * s->acc_ema + alpha * r;
    s->steps += 1u;
    if ((K_draft >= 3u && accepted == K_draft) || accepted >= 4u) {
        s->k_target    = 7u; // immediate ramp back to the full depth
        s->acc_ema     = std::max(s->acc_ema, 0.65f);
        s->since_probe = 0u;
        return;
    }
    if (s->steps < 2u) return; // cold transient: never demote on the very first step
    s->k_target = (s->acc_ema >= 0.45f) ? 7u : 3u;
}

// v25 opt-in DFlash2 phase profiler (STATOR_DFLASH_PROFILE=1, latched at create()). Zero cost when off: the engine only
// tests one bool. When on, CUDA events are recorded on the engine stream at phase boundaries -- always OUTSIDE graph
// capture (the fused head graph is timed as one launch and attributed to lm_head_top16) -- and resolved at the end of
// every step (one extra event sync: opt-in diagnostics only). wire_bcast is a host-side TCP call (host clock).
class DFlashPhaseProfiler {
public:
    enum Mark : uint32_t {
        kMStart = 0, kMPropose, kMBcastH, kMLmHead, kMGather, kMSelect, kMVerify0, kMVerifyPass1, kMCommit1, kMVerify1,
        kMarkCount
    };
    // verify_and_commit is split into kVerifyPass (trunk verify forward + verdict decode), kCommitVerify and kIngestRows.
    enum Phase : uint32_t {
        kPropose = 0, kBcastH, kLmHead, kGather, kSelect, kWire, kVerifyPass, kCommitVerify, kIngestRows, kPhaseCount
    };

    DFlashPhaseProfiler() = default;
    DFlashPhaseProfiler(const DFlashPhaseProfiler&)            = delete;
    DFlashPhaseProfiler& operator=(const DFlashPhaseProfiler&) = delete;
    ~DFlashPhaseProfiler() { release(); }

    void begin_step() noexcept {
        recorded_  = 0u;
        wire_ms_   = 0.0;
        ver_hit_   = false;
        has_com_   = false;
        com_hit_   = false;
    }
    // Records whether this step's trunk verify pass / commit_verify replayed an already-captured CUDA graph.
    void note_graphs(bool ver_hit, bool has_commit, bool com_hit) noexcept {
        ver_hit_ = ver_hit;
        has_com_ = has_commit;
        com_hit_ = com_hit;
    }
    // Records boundary `m` on `s` (never inside a capture). A failure disables the profiler (never fails the step).
    void mark(CudaStream& s, uint32_t m) noexcept {
        if (broken_ || m >= kMarkCount) return;
#if STATOR_HAS_CUDA
        if (!created_) {
            for (uint32_t i = 0; i < kMarkCount; ++i) {
                if (cudaEventCreate(&ev_[i]) != cudaSuccess) {
                    broken_ = true;
                    release();
                    return;
                }
                n_created_ = i + 1u;
            }
            created_ = true;
        }
        if (cudaEventRecord(ev_[m], static_cast<cudaStream_t>(s.raw_stream())) != cudaSuccess) {
            broken_ = true;
            return;
        }
#else
        (void)s;
        host_[m] = Clock::now();
#endif
        recorded_ |= 1u << m;
    }
    void add_wire_ms(double ms) noexcept { wire_ms_ += ms; }

    // Resolves the step's events (event sync on the verify end mark) and accumulates; logs every kLogEvery steps.
    void end_step(uint32_t rank, uint32_t k_req, uint32_t k_ver, uint32_t accepted, bool head_graph,
                  uint8_t head_mode) noexcept {
        if (broken_) return;
        constexpr uint32_t kNeed = (1u << kMarkCount) - 1u;
        if ((recorded_ & kNeed) != kNeed) return; // an aborted step: nothing accumulated
        float ms[kPhaseCount] = {};
        if (!elapsed(kMStart, kMPropose, &ms[kPropose]) || !elapsed(kMPropose, kMBcastH, &ms[kBcastH]) ||
            !elapsed(kMBcastH, kMLmHead, &ms[kLmHead]) || !elapsed(kMLmHead, kMGather, &ms[kGather]) ||
            !elapsed(kMGather, kMSelect, &ms[kSelect]) || !elapsed(kMVerify0, kMVerifyPass1, &ms[kVerifyPass]) ||
            !elapsed(kMVerifyPass1, kMCommit1, &ms[kCommitVerify]) || !elapsed(kMCommit1, kMVerify1, &ms[kIngestRows])) {
            return;
        }
        ms[kWire] = static_cast<float>(wire_ms_);
        for (uint32_t p = 0; p < kPhaseCount; ++p) sum_ms_[p] += double(ms[p]);
        steps_ += 1u;
        sum_kreq_ += k_req;
        sum_kver_ += k_ver;
        sum_acc_ += accepted;
        graph_steps_ += head_graph ? 1u : 0u;
        verify_graph_steps_ += ver_hit_ ? 1u : 0u;
        commit_steps_ += has_com_ ? 1u : 0u;
        commit_graph_steps_ += (has_com_ && com_hit_) ? 1u : 0u;
        head_mode_ = head_mode;
        if (steps_ >= kLogEvery) flush(rank);
    }

    // Prints the mean per-phase ms since the last log line (no-op when nothing accumulated).
    void flush(uint32_t rank) noexcept {
        if (steps_ == 0u) return;
        const double n = double(steps_);
        static const char* const kNames[kPhaseCount] = {"propose_body", "broadcast_h",  "lm_head_top16",
                                                         "gather_top16", "select_chain", "wire_bcast",
                                                         "verify_pass",  "commit_verify", "ingest_rows"};
        static const char* const kHead[3] = {"bf16", "fp8", "nvfp4"};
        double tot = 0.0;
        for (uint32_t p = 0; p < kPhaseCount; ++p) tot += sum_ms_[p];
        const double vac = sum_ms_[kVerifyPass] + sum_ms_[kCommitVerify] + sum_ms_[kIngestRows]; // aggregate (not re-added)
        const double ver_pct = 100.0 * double(verify_graph_steps_) / n;
        const double com_pct = commit_steps_ != 0u ? 100.0 * double(commit_graph_steps_) / double(commit_steps_) : 0.0;
        std::fprintf(stderr,
                     "[qwen4 dflash profile] rank=%u steps=%llu head=%s head_graph=%llu/%llu "
                     "verify_graphs=%llu/%llu(%.1f%%) commit_graphs=%llu/%llu(%.1f%%) mean_ms: %s=%.4f %s=%.4f "
                     "%s=%.4f %s=%.4f %s=%.4f %s=%.4f %s=%.4f %s=%.4f %s=%.4f verify_and_commit=%.4f total=%.4f | "
                     "k_req=%.2f k_ver=%.2f accepted=%.2f\n",
                     rank, static_cast<unsigned long long>(steps_), kHead[std::min<uint32_t>(head_mode_, 2u)],
                     static_cast<unsigned long long>(graph_steps_), static_cast<unsigned long long>(steps_),
                     static_cast<unsigned long long>(verify_graph_steps_), static_cast<unsigned long long>(steps_), ver_pct,
                     static_cast<unsigned long long>(commit_graph_steps_), static_cast<unsigned long long>(commit_steps_),
                     com_pct, kNames[0], sum_ms_[0] / n, kNames[1], sum_ms_[1] / n, kNames[2], sum_ms_[2] / n, kNames[3],
                     sum_ms_[3] / n, kNames[4], sum_ms_[4] / n, kNames[5], sum_ms_[5] / n, kNames[6], sum_ms_[6] / n,
                     kNames[7], sum_ms_[7] / n, kNames[8], sum_ms_[8] / n, vac / n, tot / n, double(sum_kreq_) / n,
                     double(sum_kver_) / n, double(sum_acc_) / n);
        std::fflush(stderr);
        for (double& v : sum_ms_) v = 0.0;
        steps_ = sum_kreq_ = sum_kver_ = sum_acc_ = graph_steps_ = 0u;
        verify_graph_steps_ = commit_steps_ = commit_graph_steps_ = 0u;
    }

private:
    static constexpr uint64_t kLogEvery = 32u;

    bool elapsed(uint32_t a, uint32_t b, float* out) noexcept {
#if STATOR_HAS_CUDA
        if (cudaEventSynchronize(ev_[b]) != cudaSuccess || cudaEventElapsedTime(out, ev_[a], ev_[b]) != cudaSuccess) {
            broken_ = true;
            return false;
        }
#else
        *out = static_cast<float>(std::chrono::duration<double, std::milli>(host_[b] - host_[a]).count());
#endif
        return true;
    }
    void release() noexcept {
#if STATOR_HAS_CUDA
        for (uint32_t i = 0; i < n_created_; ++i) (void)cudaEventDestroy(ev_[i]);
        n_created_ = 0u;
        created_   = false;
#endif
    }

#if STATOR_HAS_CUDA
    cudaEvent_t ev_[kMarkCount]{};
    uint32_t    n_created_ = 0u;
    bool        created_   = false;
#else
    Clock::time_point host_[kMarkCount]{};
#endif
    bool     broken_      = false;
    uint32_t recorded_    = 0u;
    double   wire_ms_     = 0.0;
    double   sum_ms_[kPhaseCount]{};
    uint64_t steps_       = 0u;
    uint64_t sum_kreq_    = 0u;
    uint64_t sum_kver_    = 0u;
    uint64_t sum_acc_     = 0u;
    uint64_t graph_steps_ = 0u;
    uint64_t verify_graph_steps_ = 0u; // steps whose trunk verify pass replayed a captured graph
    uint64_t commit_steps_       = 0u; // steps that ran commit_verify (k_ver > 0)
    uint64_t commit_graph_steps_ = 0u; // ... of which commit_verify replayed a captured graph
    bool     ver_hit_  = false;        // current step (reset by begin_step)
    bool     has_com_  = false;
    bool     com_hit_  = false;
    uint8_t  head_mode_   = 0u;
};

std::string resolve_dflash_model_path(const std::string& explicit_path, const std::string& model_path) {
    namespace fs = std::filesystem;
    if (!explicit_path.empty()) return explicit_path;
    if (const char* env = std::getenv("STATOR_DFLASH_DIR"); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
    std::error_code ec;
    const fs::path mp(model_path);
    const fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
    for (const fs::path& base : {dir, dir.parent_path()}) {
        if (base.empty()) continue;
        const fs::path cand = base / "Qwen4-35B-A3B-Dflash2";
        if (fs::is_directory(cand, ec)) return cand.string();
    }
    return {};
}

Status parse_dflash_prec(const std::string& s, DFlashPrec* out) {
    std::string v = s;
    if (v.empty()) {
        if (const char* env = std::getenv("STATOR_DFLASH_PREC"); env != nullptr && env[0] != '\0') v = env;
    }
    if (v.empty() || v == "nvfp4" || v == "nvfp4_g16") {
        *out = DFlashPrec::Nvfp4;
        return Status::Ok();
    }
    if (v == "bf16") {
        *out = DFlashPrec::Bf16;
        return Status::Ok();
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "qwen4 dflash: invalid dflash_prec '" + v + "' (expected bf16 or nvfp4)");
}

// v24 TP = 2 graph-key bits (GraphKey::batch_bucket bits 8 / 9; OR-ed in ONLY when tp_size > 1, so every TP = 1 key is
// byte-identical). The decode / verify / MTP draft / chain keys use batch_bucket values < 256 and their flags bytes are
// full; Qwen4CudaGraphRunner never interprets batch_bucket (the batch-decode runner does, so its key carries
// kTpBatchFlagRoceFast in its free flags bit instead).
constexpr uint16_t kTpKeyScreen        = 0x100u; // sharded HeadScreen / NVFP4 draft head recorded (v24 TP2_HEADSCREEN)
constexpr uint16_t kTpKeyRoceFast      = 0x200u; // STATOR_NO_V24_ROCE_FAST unset at record time
constexpr uint16_t kDFlashKeyTaps      = 0x400u; // v25 DFlash2: pass captures AttnNext taps into sc.dflash_taps
constexpr uint8_t  kTpBatchFlagRoceFast = 16u;   // batch-decode GraphKey::flags (bits 1 / 2 / 4 / 8 are taken)

// STATOR_NO_V23_TP2_GRAPHS=1 (live): TP = 2 steps run eagerly (graphs stay on by default: the RoCE collectives are
// CUDA-graph capturable). Never consulted when tp_size == 1.
bool tp2_graphs_disabled() noexcept { return qw4_env_flag_set("STATOR_NO_V23_TP2_GRAPHS"); }

// Serialized GenerationRequest (+ the resolved per-request seed) of a kStepPrefill-first command: header, prompt ids,
// stop ids, logit_bias (id, value) pairs. Plain memcpy of a padding-free POD header.
struct TpReqHeader {
    uint64_t request_id;
    uint64_t seed;      // Active::seed (resolved on rank 0: armature::resolve_request_seed)
    uint64_t sp_seed;   // SamplingParams::seed
    float    temperature, top_p, min_p;
    int32_t  top_k;
    uint32_t max_tokens, min_tokens, has_seed, ignore_eos;
    uint32_t n_prompt, n_stop, n_bias, magic;
};
static_assert(std::is_trivially_copyable_v<TpReqHeader> && sizeof(TpReqHeader) == 72,
              "TpReqHeader is a padding-free 72 B POD header");

std::vector<uint8_t> tp_pack_request(const GenerationRequest& r, uint64_t seed) {
    const SamplingParams& sp = r.sampling;
    TpReqHeader h{};
    h.request_id = r.request_id; h.seed = seed; h.sp_seed = sp.seed;
    h.temperature = sp.temperature; h.top_p = sp.top_p; h.min_p = sp.min_p; h.top_k = sp.top_k;
    h.max_tokens = sp.max_tokens; h.min_tokens = sp.min_tokens; h.has_seed = sp.has_seed ? 1u : 0u;
    h.ignore_eos = sp.ignore_eos ? 1u : 0u;
    h.n_prompt = static_cast<uint32_t>(r.prompt_tokens.size());
    h.n_stop = static_cast<uint32_t>(sp.stop_token_ids.size());
    h.n_bias = static_cast<uint32_t>(sp.logit_bias.size());
    h.magic = kTpReqMagic;
    std::vector<uint8_t> out(sizeof(h) + (size_t(h.n_prompt) + h.n_stop + 2u * size_t(h.n_bias)) * 4u);
    uint8_t* p = out.data();
    std::memcpy(p, &h, sizeof(h));
    p += sizeof(h);
    if (h.n_prompt > 0u) std::memcpy(p, r.prompt_tokens.data(), size_t(h.n_prompt) * 4u);
    p += size_t(h.n_prompt) * 4u;
    if (h.n_stop > 0u) std::memcpy(p, sp.stop_token_ids.data(), size_t(h.n_stop) * 4u);
    p += size_t(h.n_stop) * 4u;
    for (const auto& [id, b] : sp.logit_bias) {
        std::memcpy(p, &id, 4u);
        std::memcpy(p + 4u, &b, 4u);
        p += 8u;
    }
    return out;
}

Status tp_unpack_request(const std::vector<uint8_t>& in, GenerationRequest* r, uint64_t* seed) {
    TpReqHeader h{};
    if (in.size() < sizeof(h)) return Status::Err(ErrorCode::FormatError, "qwen4 tp: short request payload");
    std::memcpy(&h, in.data(), sizeof(h));
    const uint64_t need = sizeof(h) + (uint64_t(h.n_prompt) + h.n_stop + 2u * uint64_t(h.n_bias)) * 4u;
    if (h.magic != kTpReqMagic || need != in.size()) {
        return Status::Err(ErrorCode::FormatError, "qwen4 tp: malformed request payload");
    }
    *r = GenerationRequest{};
    r->request_id = h.request_id;
    SamplingParams& sp = r->sampling;
    sp.temperature = h.temperature; sp.top_p = h.top_p; sp.min_p = h.min_p; sp.top_k = h.top_k;
    sp.seed = h.sp_seed; sp.has_seed = h.has_seed != 0u; sp.max_tokens = h.max_tokens; sp.min_tokens = h.min_tokens;
    sp.ignore_eos = h.ignore_eos != 0u;
    const uint8_t* p = in.data() + sizeof(h);
    r->prompt_tokens.resize(h.n_prompt);
    if (h.n_prompt > 0u) std::memcpy(r->prompt_tokens.data(), p, size_t(h.n_prompt) * 4u);
    p += size_t(h.n_prompt) * 4u;
    sp.stop_token_ids.resize(h.n_stop);
    if (h.n_stop > 0u) std::memcpy(sp.stop_token_ids.data(), p, size_t(h.n_stop) * 4u);
    p += size_t(h.n_stop) * 4u;
    sp.logit_bias.resize(h.n_bias);
    for (auto& [id, b] : sp.logit_bias) {
        std::memcpy(&id, p, 4u);
        std::memcpy(&b, p + 4u, 4u);
        p += 8u;
    }
    *seed = h.seed;
    return Status::Ok();
}

} // namespace

// =============================================================================================================
// Impl
// =============================================================================================================
struct Qwen4Engine::Impl {
    // ---- immutable after create ----------------------------------------------------------------------------
    EngineConfig cfg;
    BundleInfo   info;
    Qwen4Config  mc;        // THIS rank's view (TP = 2: half the GDN / attention heads, d_ff and shared d_ff)
    Qwen4Config  mc_global; // full-model config (config(), fingerprints); == mc when tp_size == 1
    Hash256      build_fp{};
    std::unique_ptr<CudaDevice>       dev;
    std::unique_ptr<CudaStream>       stream;
    // v23 TP: null backend (tp_size == 1: never called) or RoceCollective (tp_size == 2). Declared after dev / stream
    // so it is destroyed first (callers synchronise the stream before; the CUDA context outlives it).
    std::unique_ptr<CollectiveBackend> comm;
    bool                              tp      = false; // cfg.tp_size > 1
    uint32_t                          tp_rank = 0;
    uint32_t                          Vl      = 0;     // this rank's lm_head rows (w->vocab_local; tp_size == 1: V)
    StateIO                           io;
    Kern                              k;
    std::unique_ptr<Qwen4Weights>     w;
    std::unique_ptr<Qwen4StateCodec>  codec;   // must outlive mgr (declared first => destroyed last)
    std::unique_ptr<KVCacheManager>   mgr;
    std::vector<std::unique_ptr<Qwen4SlotState>> states;
    struct SlotLookup {
        PromptLookupDrafter                                drafter;
        std::unique_ptr<armature::cache::MorphSpecDrafter> morph;      // R1 MorphSpecDrafter (null when disabled)
        MtpLookupSyncTracker                               sync;
        CudaBuffer                                         xprev_ring; // [kDefaultMtpCatchupCap, W] BF16 device ring for lazy MTP catch-up
        bool                                               lu_active   = false;
        uint32_t                                           lu_cooldown = 0;
        MorphQueryCooldown                                 morph_cd;   // Round 2 (r2_morph_gate_on)
    };
    std::shared_ptr<const armature::cache::MorphVocabTable> morph_vocab;
    std::shared_ptr<armature::cache::MorphSessionCorpus>    morph_corpus;
    std::vector<SlotLookup> slot_lookup; // one per slot when mtp_on (pre-allocated in create())
    std::vector<uint32_t> free_states;   // indices into `states` not bound to a live slot (exec_mu)
    uint32_t R    = 0;      // pass rows (multiple of 64)
    uint32_t pt   = 0;      // page tokens
    uint32_t Gcap = 0;      // QSA group capacity
    uint32_t qsa_rows = kQsaRowBlock; // v0.17: QSA prefill scratch rows (score/topk/union block cap, >= kQsaRowBlock)
    uint32_t V = 0, D = 0, W = 0, HC = 0;
    uint64_t scratch_bytes = 0;
    bool     mtp_on = false;            // SpecMode::Mtp (or dual_drafter_on) AND the bundle carries mtp.layers.0
    bool     mtp_recover_on = false;    // Wave 12: demoted requests may return to MTP (latched in create())
    // Round 1 latched rollback kill switches (all read ONCE in Qwen4Engine::create()):
    bool     r1_batch_mtp_on         = false; // !STATOR_NO_Q4_R1_BATCH_MTP
    bool     r1_batch_mtp_moe_mma_on = false; // Round 3 default ON when !strict_rows_exact (rollback STATOR_NO_Q4_R1_BATCH_MTP_MOE_MMA=1)
    bool     r1_single_pass_snap_on  = false; // !STATOR_NO_Q4_R1_SINGLE_PASS_SNAP
    bool     r1_morph_spec_on        = false; // !STATOR_NO_Q4_R1_MORPH_SPEC
    // Round 2, latched likewise:
    bool     r2_snap_offload_on      = false; // !STATOR_NO_Q4_R2_SNAP_OFFLOAD
    bool     r2_morph_gate_on        = false; // !STATOR_NO_Q4_R2_MORPH_GATE
    bool     r2_batch_mtp_v2_on      = false; // !STATOR_NO_Q4_R2_BATCH_MTP_V2
    // Round 3, latched likewise:
    bool     r3_busy_tune_on          = true;  // !STATOR_NO_Q4_R3_BUSY_TUNE (no 512 cold throttle, busy_chunk<=R, dflt 1024)
    bool     r3_zero_alloc_planner_on = false; // !STATOR_NO_Q4_R3_ZERO_ALLOC_PLANNER (armature 490ee97 zero-alloc + EMAs)
    uint32_t batch_moe_mma_min_rows = nvfp4::kMmaMinRows; // Wave 12: 4 with STATOR_Q4_W12_MOE_MMA_B4=1 && !strict
    bool     dflash_on = false;         // SpecMode::DFlash requested (v25 external DFlash2 drafter)
    bool     dual_drafter_on = false;   // Wave 7 opt-in STATOR_Q4_DUAL_DRAFTER=1: DFlash2 <-> MTP online bandit
    DFlashPrec dflash_prec = DFlashPrec::Nvfp4;
    std::unique_ptr<Qwen4DFlashDrafter> dflash; // Rank 0 only when dflash_on
    uint32_t dflash_num_taps = 0;       // Rank 0 only: drafter->num_taps()
    std::vector<int8_t> dflash_tap_slot; // Rank 0 only: [mc.num_layers], tap_idx at target_layer_ids[t] + 1, else -1
    bool     dflash_lm_fp8_rejected = false; // fallback latch if qw4_df_lm_head_top16_exact declines FP8_PerRow
    bool     dflash_lm_nvfp4_rejected = false; // fallback latch if qw4_df_lm_head_top16_exact declines NVFP4_G16
    // v25 DFlash2 head graph warm-up state, [k_req][ROCE_FAST key bit][head mode]: 0 cold, 1 eager warm-up done,
    // 2 captured. Advanced identically on both TP ranks (same kStepDraft sequence / env / startup-symmetric head_screen).
    uint8_t  df_head_warm[kMaxSpecDraft + 1u][2][3]{};
    bool     df_head_graph = true;      // TP = 1 only: cleared if head graph capture fails (falls back to eager)
    bool     dflash_prof_on = false;    // STATOR_DFLASH_PROFILE=1 at create() (opt-in phase profiler; latched once)
    DFlashPhaseProfiler df_prof;        // declared after dev / stream => its CUDA events are destroyed first
    uint32_t df_last_accepted = 0;      // accepted drafts of the last dflash_verify_and_commit (profiler)
    bool     solospec_on = false;       // SpecMode::SoloSpec requested AND adapter loaded
    std::unique_ptr<Qwen4SoloSpecAdapter> solospec_adapter;
    uint32_t spec_k = 0;                // drafts per step (1..kMaxSpecDraft)
    std::atomic<bool> spec_rt{true};    // runtime A/B flag (set_runtime_ab_flags)
    Qwen4CudaGraphRunner graph_runner;  // Phase 2 (v0.2.0) CUDA Graph capture/replay (rollback: STATOR_NO_V02_GRAPHS=1)
    Qwen4BatchDecodeRunner batch_runner; // Phase 3 (v0.3.0) batched R=1 decode runner (rollback: STATOR_NO_V03_BATCH_DECODE=1)
    HeadScreenState      head_screen;   // Phase 2 (v0.2.0) FP8 HeadScreen (rollback: STATOR_NO_V02_HEAD_SCREEN=1)
                                        // + v0.7 NVFP4 draft head (rollback: STATOR_NO_V07_NVFP4_DRAFT_HEAD=1)
    // v0.7 (A): Qw4BatchCtrl[kRowsPerStepMax + 1], entry r has active_count = r (read-only after init): the device ctrl of
    // the batched verify HeadScreen (never the batch-decode runner's ctrl, whose active_count changes per step).
    CudaBuffer           verify_hs_ctrl;
    Qwen4MtpOptimizer    mtp_opt;       // Phase 2 (v0.2.0) MTP adaptive depth + device verdict (rollback: STATOR_NO_V02_MTP=1)
    uint64_t             l2_persist_bytes = 0;
    uint32_t             batch_step_seq   = 0;
    bool                 batch_lt_warmed[kMaxBatchDecode + 1]{};
    bool                 batch_fp8_warmed[kMaxBatchDecode + 1]{};
    bool                 async_commit_inflight = false;
    bool                 async_tail_inflight   = false;

    // ---- scratch -------------------------------------------------------------------------------------------
    // `host` buffers are pinned zero-copy (read by the CPU after a stream sync); everything else is device memory.
    struct Scratch {
        CudaBuffer ids, pos, mtp_ids, mtp_pos, draft_tok, mb_tok, feedback;                 // host
        CudaBuffer logits, am_ids, am_vals, draft_logits, draft_probs, ple_host[kPleStagingBuffers];  // host
        CudaBuffer X, normed, hd, ha, hu, inj_raw, x_in, inj, y;
        CudaBuffer hc_rs; // v0.17 HC_DROP_NORMED: F32 [R, HC] per-(row, stream) rsqrt factor (replaces sc.normed traffic)
        CudaBuffer mixed, conv_out, z, ga, gb, beta, g, gout, gnorm, work;
        CudaBuffer qg, q, kk, kn, v, qk, qk_keep, qi, attn_out, scores, sel, sel_count;
        CudaBuffer qsa_ug, qsa_um, qsa_uc;
        CudaBuffer m_logits, m_ids, m_w, m_probs, m_union, m_ucount, m_h, m_ye, m_shg, m_shu, m_shh, m_sho, m_shgate,
                   m_group_ws;
        CudaBuffer m_fp8_x, m_fp8_xs, m_fp8_raw;
        CudaBuffer m_nvfp4_wfp8, m_nvfp4_wrs; // v0.8 NVFP4 dense W4A8: FP8 dequant of one weight + its per-row scales
        // v23 W4A4_DENSE: NVFP4 activation workspace (nvfp4_dense_v23_workspace_bytes; invalid => W4A4 never taken).
        CudaBuffer m_w4a4_ws;
        uint32_t   w4a4_max_k = 0; // widest K the workspace was sized for (0 when m_w4a4_ws is not allocated)
        CudaBuffer ple_e[kPleStagingBuffers], ple_kp, ple_kn, ple_qn, ple_v, ple_g, ple_gn;
        CudaBuffer h, inv_freq;
        CudaBuffer dump;  // lazily allocated: [L, R, W] BF16 (collect_layers)
        // MTP
        CudaBuffer mtp_e, mtp_en, mtp_ehat, mtp_n, mtp_ones, mtp_yprime[2], mtp_krows, mtp_tail_work, mtp_verdict;
        // v0.18: single-graph draft chain's per-step device ctrl block (kMtpChainBlockBytes).
        CudaBuffer mtp_chain_ctrl;
        // v0.19 MTP_CONF_DEPTH: F32 [kMaxSpecDraft] pinned zero-copy; entry j = NVFP4 draft-head margin of draft
        // d_{j+1} (top-1 minus best distinct-row runner-up logit), read on the host after the step's sync.
        CudaBuffer draft_margin;
        // v23 TP = 2 vocab-parallel lm_head (allocated only when tp_size > 1; kTpHeadRows rows max):
        //   tp_lg   F32 [rows, Vl]  this rank's local logits (local GEMV output)
        //   tp_send F32 [rows, V0]  padded all-gather send block      tp_gath F32 [2, rows, V0] gathered blocks
        //   tp_pk   F32 [rows, 2]   packed (max, global id) records   tp_pg   F32 [2, rows, 2]  gathered records
        CudaBuffer tp_lg, tp_send, tp_gath, tp_pk, tp_pg;
        // v24 TP = 2 sharded heads (allocated only when tp_size > 1; never aliasing each other or tp_pk / tp_pg):
        //   tp_ids  I32 [kTpHeadRows]  LOCAL HeadScreen tokens (mode-A input; NVFP4 draft head's local out_token)
        //   tp_vals F32 [kTpHeadRows]  their exact canonical logits (mode-A input)
        //   tp_draft_top2  16 B Qw4DraftTop2 of this rank's draft scan (qw4_tp_draft_top2_allreduce local_top2)
        CudaBuffer tp_ids, tp_vals, tp_draft_top2;
        // v25 DFlash2 scratch (allocated only when dflash_on):
        //   dflash_taps       Rank 0 only: BF16 [R, dflash_num_taps * D] captured AttnNext taps
        //   df_h              BF16 [kMaxSpecDraft, D] DFlash2 final-normed rows (rank 0 output / rank 1 scratch)
        //   df_top_ids/vals   I32 / F32 [kMaxSpecDraft, 16] per-rank lm_head top-16 candidates
        //   df_h_gath         TP = 2: BF16 [2, kMaxSpecDraft, D] all-gather buffer for df_h broadcast
        //   df_top_pack/gath  TP = 2: packed [ids|vals] (<= 896 B/rank) & gathered [2, <= 896 B]
        //   df_top_merged_*   TP = 2: merged global top-16 (I32 / F32 [kMaxSpecDraft, 16]) on rank 0
        //   df_tp_status      TP = 2: pinned mapped 64 B ([0..16) local ok flag, [16..32) peer status D2H)
        CudaBuffer dflash_taps, df_h, df_top_ids, df_top_vals;
        CudaBuffer df_h_gath, df_top_pack, df_top_gath, df_top_merged_ids, df_top_merged_vals, df_tp_status;
    } sc;
    uint32_t ple_stage = 0;
    std::vector<FullLayerKVViews> kvv;   // per KV plane (full layers [+ MTP]), refreshed per pass (no allocation)
    std::vector<uint32_t>         ple_row_ids;
    std::vector<float>            host_q;   // T>0 draft distribution scratch [V]

    // v23 TREE_SPEC scratch: allocated lazily on the first tree-eligible MTP step (OomGuard-checked, tracked like every
    // other scratch buffer, freed with the engine). Engine-global: the worker serialises spec steps (exec_mu) and nothing
    // in it survives a step (plan / verdict are rewritten only after the previous step's work has synchronised).
    struct TreeScratch {
        bool       ready  = false;
        bool       failed = false;      // allocation failed once: tree speculation stays off (linear path only)
        CudaBuffer gdn_s0, gdn_s1;      // F32 [Hv, 128, 128] transient branch states shared by all GDN layers (2 x 2 MiB)
        CudaBuffer plan, verdict;       // pinned zero-copy TreePlan / TreeVerdict (device-visible)
        CudaBuffer h0;                  // BF16 [D] MTP draft row-0 mixer output (depth-1 top-2 probe)
        CudaBuffer ple_ring, ple_junk;  // BF16 [kPleConvLags, W] per-leaf PLE conv ring_in / discarded ring_out
        CudaBuffer qsa_tail, qsa_save;  // BF16 [4, 128] per-leaf indexer tail / [128] saved pool group
        uint64_t   bytes = 0;
    } tree;

    // Round 1 Cross-Slot Batched MTP Verify (c = 2..4) scratch & runner (allocated only when mtp_on && r1_batch_mtp_on).
    struct BatchMtpScratch {
        bool                 ready = false;
        Qwen4BatchMtpRunner  runner;
        CudaBuffer           qk_keep;                         // BF16 [num_full, kBatchMtpMaxTotalRows, (ih+1)*128]
        CudaBuffer           mtp_krows[kBatchMtpMaxSlots];    // BF16 [kRowsPerStepMax, 128] per batch slot
        CudaBuffer           mtp_yprime[kBatchMtpMaxSlots];   // BF16 [W] per batch slot
        CudaBuffer           mtp_tail_work[kBatchMtpMaxSlots];// BF16 [4, 128] per batch slot
        CudaBuffer           draft_tok;                       // pinned I32 [kBatchMtpMaxSlots, kBatchMtpDraftStride] (64B-aligned)
        // Round 2 batched draft forward (r2_batch_mtp_v2_on); draft row i = BatchMtpDraftRows order.
        bool                 v2_ready = false;
        Qwen4BatchMtpRunner  draft_runner;
        CudaBuffer           dr_chain;                        // Qw4StepCtrl [kBatchMtpMaxSlots][kMaxMtpK + 1]
        CudaBuffer           dr_y[2];                         // BF16 [kBatchMtpMaxSlots, W]: Xprev of the next depth
        CudaBuffer           dr_tok;                          // pinned I32 [kMaxMtpK + 1][kBatchMtpMaxSlots]
        BatchMtpProbeGate    probe;
        BatchMtpPlannerState planner;                         // Round 3 zero-alloc armature 490ee97 planner + EMAs
    } bmtp;

    // Round 1 Single-Pass floor64(P) Mid-Chunk Checkpoint + Async Post-Token-0 Prefix Capture.
    struct MidSnapState {
        bool                        ready  = false;
        bool                        failed = false; // OOM-guard declined once => keep split-pass
        std::unique_ptr<CudaStream> snap_stream;
        StateIO                     snap_io{};
        CudaBuffer                  gdn_state;   // F32  [L_gdn, Hv, 128, 128]
        CudaBuffer                  gdn_conv;    // BF16 [L_gdn, 3, C_gdn]
        CudaBuffer                  qsa_tail;    // BF16 [L_kv, 4, 128]
        CudaBuffer                  ple_ring;    // BF16 [9, W]
        CudaBuffer                  pinned_host; // pinned mapped [max snapshot layout bytes]
    } mid_snap;

    struct PendingSnap {
        bool                    active = false;
        SequenceKVState*        kv     = nullptr;
        uint32_t                seq_id = 0;
        uint32_t                cap_at = 0;
        uint64_t                ev     = 0;
        Qwen4StateCodec::Layout layout{};
        std::vector<int32_t>    ids;
    } pending_snap;

    // Round 2 snapshot offload (r2_snap_offload_on). `armed`: mid_snap holds the floor64(P) state of a live request and
    // nothing was staged yet. `snap_slots`: the KV slot an in-flight background job still reads.
    struct ArmedSnap {
        bool                                        active = false;
        SequenceKVState*                            kv     = nullptr;
        uint32_t                                    seq_id = 0;
        uint32_t                                    cap_at = 0;
        std::shared_ptr<const std::vector<int32_t>> ids; // [cap_at]
    } armed_snap;
    std::shared_ptr<const std::vector<int32_t>> inflight_ids; // tokens of the snapshot the background job publishes
    SnapSlotLedger<SequenceKVState>             snap_slots;

    struct DeferredSnapInfo {
        bool     ready  = false;
        uint32_t cap_at = 0;
        bool     mid_ok = false; // true iff mid_snap device buffers hold the floor64(P) state
    };

    // SoloSpec self-speculation scratch (allocated in create() only when solospec_on).
    struct SoloSpecScratch {
        bool       ready = false;
        uint32_t   block_size    = 16;
        uint32_t   tree_nodes    = 16;
        uint32_t   carry_k       = 10;
        uint32_t   draft_experts = 8;
        int32_t    mask_token_id = kSoloSpecMaskTokenId;
        CudaBuffer lora_tmp;                                  // F32  [kSoloSpecMaxBlock, max_rank]
        CudaBuffer gdn_s[kSoloSpecGdnScratchSlots];           // 4 x F32 [Hv, 128, 128] (8 MiB on 35B)
        CudaBuffer gdn_tape32;                                // [num_gdn, 32, trb]
        CudaBuffer gdn_conv_junk;                             // BF16 [3, C] (draft discard)
        CudaBuffer qk_keep32;                                 // BF16 [num_full, 32, (ih+1)*128]
        CudaBuffer ple_ring, ple_junk;                        // BF16 [kPleConvLags, W]
        CudaBuffer qsa_tail, qsa_save;                        // BF16 [4, 128] / [128]
        CudaBuffer plan, draft_plan, verdict, carry;          // pinned zero-copy PODs
        CudaBuffer draft_ids, draft_logp;                     // pinned [32, 20]
        CudaBuffer verify_ids, verify_probs;                  // pinned [32, 16]
    } ss;

    // ---- concurrency ---------------------------------------------------------------------------------------
    struct Active {
        GenerationRequest req;
        TokenCallback     cb;
        uint32_t          seq_id = 0;
        SequenceKVState*  kv = nullptr;
        Qwen4SlotState*   st = nullptr;
        uint32_t          state_idx = UINT32_MAX;
        std::vector<int32_t> toks;
        uint32_t          prompt_len = 0;
        uint32_t          gen = 0;
        uint64_t          seed = 0;
        RequestMetrics    m;
        Clock::time_point t0, t_dec;
        bool              done = false;
        bool              prefilling = false;
        bool              acquired = false;
        uint32_t          prefill_done = 0;
        // v0.8: set to false the first time worker_loop routes this request through the batched R = 1 decode
        // (concurrency >= 2) instead of serial MTP spec_step. decode_batch never writes the MTP KV / QSA plane or
        // spec_xprev, so letting the request return to spec_step would read stale MTP state (KV pages are not zeroed on
        // reuse) and feed junk drafts into the engine-global mtp_opt acceptance tracker. Wave 12: the skipped rows are
        // recorded for catch-up (mtp_shadow_*), so worker_loop sets it back to true once mtp_recover_ready(); STICKY
        // under STATOR_NO_Q4_W12_MTP_RECOVER=1.
        bool                mtp_eligible = true;
        DraftShortlistGuard shortlist_guard;
        // v0.18: per-request K = 2 <-> 3 controller (configured fresh when decode starts; never shared across requests)
        // and the MTP spec-step counter (STATOR_TEST_V18_MTP_K_CYCLE index).
        AdaptiveK3Tracker   k3;
        // v0.19: per-request confidence-gated K = 1..5 controller (rollback STATOR_NO_V19_MTP_CONF_DEPTH => k3).
        AdaptiveConfKTracker confk;
        uint64_t            mtp_steps = 0;
        // v25 Spark adaptive k: per-request DFlash2 depth / selector-cut controller (rank 0 decides; fresh per request).
        DFlashAdaptState    df_adapt;
        // v25 reward-optimal k: per-request confidence calibration (gamma) + the selector confidences of the step that is
        // being verified (df_last_probs[0..df_last_k)); value-initialised fresh for every admitted request.
        dflash_detail::DFlashRewardCalib df_calib{};
        float                            df_last_probs[kMaxSpecDraft]{};
        uint32_t                         df_last_k = 0;
        // Wave 7 opt-in STATOR_Q4_DUAL_DRAFTER=1: per-request DFlash2 <-> MTP online bandit controller.
        Qwen4DualDrafterController       dual_drafter{};
        // v23 TP = 2: cancel flag latched by rank 0 when it issues a command for this request (and carried to rank 1),
        // so both ranks take every cancel decision at the same step; tp_announced = rank 1 already holds the request.
        bool                tp_cancel    = false;
        bool                tp_announced = false;
        SoloSpecCarryBlock  ss_carry{};
    };
    struct Pending {
        GenerationRequest req;
        TokenCallback     cb;
    };
    mutable std::mutex      exec_mu;   // serialises GPU work (worker steps, eval, debug hooks)
    mutable std::mutex      queue_mu;
    std::condition_variable queue_cv;
    std::deque<Pending>     pending;
    std::vector<Active>     active;    // worker thread only
    std::thread             worker;
    bool                    stop_req  = false;
    bool                    snap_done = false; // queue_mu: a background snapshot job finished (reap the parked slot)
    std::atomic<bool>       running{false};
    uint32_t                next_seq_id = 1;

    mutable std::mutex      state_mu;  // metrics + slot status
    PrometheusSnapshot      metrics;
    std::vector<SlotStatus> status;
    std::atomic<uint64_t>   ple_gather_ns{0};

    // ---- v23 TP = 2 lockstep (see kTpHeartbeat); every command is broadcast / executed under exec_mu ---------------
    uint64_t            tp_seq = 0;                 // last command sequence (rank 0: sent, rank 1: received)
    std::atomic<bool>   tp_dead{false};             // rank 0: channel failed or Shutdown sent (no command may follow)
    bool                tp_shutdown_sent = false;   // rank 0
    std::atomic<bool>   tp_ready{false};            // rank 1: follower loop alive (is_ready())
    std::atomic<bool>   tp_stop{false};             // rank 1: local stop() request
    bool                tp_finished = false;        // rank 1: follower loop left (no restart)
    bool                tp_created  = false;        // create() completed (incl. the peer fingerprint exchange)
    std::vector<Active> tp_mirror;                  // rank 1: mirrored requests (follower thread, under exec_mu)

    // Round 2 background snapshot thread. Declared last: its destructor joins before anything the job uses goes away.
    SnapOffloadWorker   snap_worker;

    bool tp_leader() const noexcept { return tp && tp_rank == 0u; }
    bool tp_follower() const noexcept { return tp && tp_rank != 0u; }
    bool dflash_leader() const noexcept { return dflash_on && dflash != nullptr && !tp_follower(); }

    // =========================================================================================================
    // Setup
    // =========================================================================================================
    Status alloc_dev(uint64_t bytes, CudaBuffer* out) {
        Q4_TRY(dev->alloc_device(std::max<uint64_t>(bytes, 256), kSlotAlign, out));
        Q4_TRY(stream->memset_async(out->view(), 0, out->size));
        scratch_bytes += out->size;
        w->track_buffer(out->view());
        return Status::Ok();
    }

    Status alloc_host(uint64_t bytes, CudaBuffer* out) {
        Q4_TRY(dev->alloc_pinned_mapped(std::max<uint64_t>(bytes, 256), out));
        if (out->host_ptr == nullptr) return Status::Err(ErrorCode::BackendError, "qwen4: pinned scratch has no host pointer");
        std::memset(out->host_ptr, 0, static_cast<size_t>(out->size));
        scratch_bytes += out->size;
        w->track_buffer(out->view());
        return Status::Ok();
    }

    Status init_scratch() {
        const uint64_t r = R;
        const uint64_t Hv = mc.lin_v_heads, C = mc.gdn_conv_dim(), Hq = mc.num_heads, Hk = mc.num_kv_heads;
        const uint64_t hd = mc.head_dim, ih = mc.idx_heads, rank = mc.hc_lowrank, E = mc.num_experts;
        const uint64_t K = mc.top_k, Iff = mc.moe_inter, Is = mc.shared_inter;
        const uint64_t M = std::max<uint64_t>(kMoeRowBlock, r), U = kMoeRowBlock;
        const uint64_t Rs = std::max<uint64_t>(kQsaRowBlock, kMaxBatchDecode);
        const uint64_t bg = mc.budget_groups(), qk_w = (ih + 1u) * 128u;
        Q4_TRY(alloc_host((r + 1) * 4, &sc.ids));
        Q4_TRY(alloc_host(3 * r * 4, &sc.pos));
        Q4_TRY(alloc_dev(r * W * 2, &sc.X));
        Q4_TRY(alloc_dev(r * W * 2, &sc.normed));
        Q4_TRY(alloc_dev(r * HC * 4, &sc.hc_rs));
        Q4_TRY(alloc_dev(r * rank * 2, &sc.hd));
        Q4_TRY(alloc_dev(r * rank * 2, &sc.ha));
        Q4_TRY(alloc_dev(r * W * 2, &sc.hu));
        Q4_TRY(alloc_dev(r * HC * 2, &sc.inj_raw));
        Q4_TRY(alloc_dev(r * D * 2, &sc.x_in));
        Q4_TRY(alloc_dev(r * HC * 2, &sc.inj));
        Q4_TRY(alloc_dev(r * D * 2, &sc.y));
        if (mc.num_gdn() > 0) {
            Q4_TRY(alloc_dev(r * C * 2, &sc.mixed));
            Q4_TRY(alloc_dev(r * C * 2, &sc.conv_out));
            Q4_TRY(alloc_dev(r * Hv * 128 * 2, &sc.z));
            Q4_TRY(alloc_dev(r * Hv * 2, &sc.ga));
            Q4_TRY(alloc_dev(r * Hv * 2, &sc.gb));
            Q4_TRY(alloc_dev(r * Hv * 4, &sc.beta));
            Q4_TRY(alloc_dev(r * Hv * 4, &sc.g));
            Q4_TRY(alloc_dev(r * Hv * 128 * 2, &sc.gout));
            Q4_TRY(alloc_dev(r * Hv * 128 * 2, &sc.gnorm));
            Q4_TRY(alloc_dev(gdn_chunk_work_bytes(std::min<uint32_t>(R, kGdnChunkCallTokens), mc.lin_v_heads), &sc.work));
        }
        if (mc.num_full() > 0 || mtp_on) {
            Q4_TRY(alloc_dev(r * 2 * Hq * hd * 2, &sc.qg));
            Q4_TRY(alloc_dev(r * Hq * hd * 2, &sc.q));
            Q4_TRY(alloc_dev(r * Hk * hd * 2, &sc.kk));
            Q4_TRY(alloc_dev(r * Hk * hd * 2, &sc.kn));
            Q4_TRY(alloc_dev(r * Hk * hd * 2, &sc.v));
            Q4_TRY(alloc_dev(r * qk_w * 2, &sc.qk));
            Q4_TRY(alloc_dev(uint64_t(mc.num_full()) * kRowsPerStepMax * qk_w * 2, &sc.qk_keep));
            Q4_TRY(alloc_dev(r * ih * 128 * 2, &sc.qi));
            Q4_TRY(alloc_dev(r * Hq * hd * 2, &sc.attn_out));
            // v0.17: QSA sparse prefill row block kQsaPrefillRowBlock (512), clamped to the pass rows and halved
            // (kept a multiple of kQsaRowBlock, hence even: BR=2 pairs never straddle blocks) until the [rows, Gcap]
            // F32 scores scratch fits kQsaPrefillScoreBudget (e.g. 512 rows @ 32K ctx = 16 MiB; 128K ctx -> 256 rows).
            uint64_t Rq = std::max<uint64_t>(kQsaRowBlock, std::min<uint64_t>(r, kQsaPrefillRowBlock));
            while (Rq > kQsaRowBlock && Rq * uint64_t(Gcap) * 4u > kQsaPrefillScoreBudget) {
                Rq = std::max<uint64_t>(kQsaRowBlock, (Rq / 2u / kQsaRowBlock) * kQsaRowBlock);
            }
            qsa_rows = static_cast<uint32_t>(Rq);
            Rq       = std::max<uint64_t>(Rq, Rs);
            Q4_TRY(alloc_dev(Rq * uint64_t(Gcap) * 4, &sc.scores));
            Q4_TRY(alloc_dev(Rq * bg * 4, &sc.sel));
            Q4_TRY(alloc_dev(Rq * 4, &sc.sel_count));
            Q4_TRY(alloc_dev(Rq * (bg + 1u) * 4u, &sc.qsa_ug));
            Q4_TRY(alloc_dev(Rq * (bg + 1u), &sc.qsa_um));
            Q4_TRY(alloc_dev(Rq * 4u, &sc.qsa_uc));
        }
        Q4_TRY(alloc_dev(M * E * 2, &sc.m_logits));
        Q4_TRY(alloc_dev(M * K * 4, &sc.m_ids));
        Q4_TRY(alloc_dev(M * K * 2, &sc.m_w));
        Q4_TRY(alloc_dev(M * E * 4, &sc.m_probs));
        Q4_TRY(alloc_dev(U * K * 4, &sc.m_union));
        Q4_TRY(alloc_dev(16, &sc.m_ucount));
        Q4_TRY(alloc_dev(M * K * Iff * 2, &sc.m_h));
        Q4_TRY(alloc_dev(M * K * D * 2, &sc.m_ye));
        Q4_TRY(alloc_dev(M * Is * 2, &sc.m_shg));
        Q4_TRY(alloc_dev(M * Is * 2, &sc.m_shu));
        Q4_TRY(alloc_dev(M * Is * 2, &sc.m_shh));
        Q4_TRY(alloc_dev(M * D * 2, &sc.m_sho));
        Q4_TRY(alloc_dev(M * 2, &sc.m_shgate));
        Q4_TRY(alloc_dev(
            std::max(prefill::moe_group_ws_bytes(static_cast<uint32_t>(M), static_cast<uint32_t>(K),
                                                 static_cast<uint32_t>(E)),
                     nvfp4::nvfp4_group_ws_bytes(static_cast<uint32_t>(M), static_cast<uint32_t>(K),
                                                 static_cast<uint32_t>(E))),
            &sc.m_group_ws));
        {
            // `Is` (shared expert, K of sh_down / N of sh_gate+sh_up) joins both maxima: the shared expert's quantised
            // projections share these scratch views. W >= D, so the MTP `fc_hidden` (rows = m * HC, K = N = D) fits too.
            const uint64_t fp8_max_k = std::max<uint64_t>({W, D, rank, Is,
                mc.num_gdn() > 0 ? Hv * 128u : 0u,
                (mc.num_full() > 0 || mtp_on) ? Hq * hd : 0u});
            const uint64_t fp8_max_n = std::max<uint64_t>({W, D, rank, Is,
                mc.num_gdn() > 0 ? C : 0u,
                mc.num_gdn() > 0 ? Hv * 128u : 0u,
                (mc.num_full() > 0 || mtp_on) ? 2u * Hq * hd : 0u,
                (mc.num_full() > 0 || mtp_on) ? qk_w : 0u});
            Q4_TRY(alloc_dev(r * fp8_max_k, &sc.m_fp8_x));
            Q4_TRY(alloc_dev(r * HC * 4u, &sc.m_fp8_xs)); // MTP fc_hidden quantises m * HC rows (<= r * HC)
            Q4_TRY(alloc_dev(r * fp8_max_n * 4u, &sc.m_fp8_raw));
            if (w->has_nvfp4_dense) {
                // W4A8 dequantises ONE projection's weights NVFP4 -> FP8 per launch: N * K bytes + N F32 row scales,
                // sized for the largest dense / shared-expert / HC / MTP-fc projection of this model.
                uint64_t nk_max = std::max<uint64_t>({rank * W, Is * D, uint64_t(D) * D});
                uint64_t n_max  = std::max<uint64_t>({W, D, rank, Is});
                if (mc.num_gdn() > 0) {
                    nk_max = std::max<uint64_t>({nk_max, C * D, Hv * 128u * D, D * Hv * 128u});
                    n_max  = std::max<uint64_t>({n_max, C, Hv * 128u});
                }
                if (mc.num_full() > 0 || mtp_on) {
                    nk_max = std::max<uint64_t>({nk_max, 2u * Hq * hd * D, Hk * hd * D, qk_w * D, D * Hq * hd});
                    n_max  = std::max<uint64_t>({n_max, 2u * Hq * hd, qk_w});
                }
                Q4_TRY(alloc_dev(nk_max, &sc.m_nvfp4_wfp8));
                Q4_TRY(alloc_dev(n_max * 4u, &sc.m_nvfp4_wrs));
                // v23 W4A4_DENSE activation workspace (quantised NVFP4 x of ONE projection / sibling group). fp8_max_k
                // covers every DenseWeight K that reaches gemv() (W, D == PLE embed_dim, rank, Is, Hv * 128, Hq * hd),
                // aligned up to 64 and clamped to the single-pass quantiser limit (a wider K is refused in w4a4_ok).
                // MTP fc_hidden runs m * HC rows (m <= r) at K = D, so it can reach kW4A4MinRows even when r < 512
                // (prefill_chunk as low as 64): that shape is sized independently. Only on devices with native
                // mxf4nvf4 MMA and only when some pass can reach kW4A4MinRows; budget-checked like the tree scratch.
                // The env flags are re-read per call, so the buffer exists whether or not W4A4 is enabled right now.
                const uint64_t ka = (fp8_max_k + nvfp4dense::kV23KAlign - 1u) / nvfp4dense::kV23KAlign *
                                    nvfp4dense::kV23KAlign;
                const uint32_t k4      = static_cast<uint32_t>(std::min<uint64_t>(ka, nvfp4dense::kV23MaxQuantK));
                const bool     w4_main = r >= kW4A4MinRows;                                   // every projection
                const bool     w4_mtp  = mtp_on && r * HC >= kW4A4MinRows && D <= k4;          // MTP fc_hidden only
                if ((w4_main || w4_mtp) && nvfp4dense::nvfp4_dense_v23_device_ok()) {
                    uint64_t ws = 0;
                    if (w4_main) ws = nvfp4dense::nvfp4_dense_v23_workspace_bytes(static_cast<uint32_t>(r), k4);
                    if (w4_mtp) {
                        ws = std::max<uint64_t>(
                            ws, nvfp4dense::nvfp4_dense_v23_workspace_bytes(static_cast<uint32_t>(r * HC), D));
                    }
                    Q4_TRY(OomGuard::check_budget(ws, OomGuard::recommended_os_reserve_bytes(),
                                                  "qwen4 v23 W4A4 dense workspace"));
                    Q4_TRY(alloc_dev(ws, &sc.m_w4a4_ws));
                    // r < 512 => only fc_hidden (K = D) can ever be eligible; w4a4_ok's exact size check guards rows.
                    sc.w4a4_max_k = w4_main ? k4 : D;
                }
            }
        }
        if (mc.ple.present) {
            const uint64_t P = mc.ple.embed_dim;
            for (uint32_t i = 0; i < kPleStagingBuffers; ++i) {
                Q4_TRY(alloc_dev(r * P * 2, &sc.ple_e[i]));
                Q4_TRY(alloc_host(r * P * 2, &sc.ple_host[i]));
            }
            Q4_TRY(alloc_dev(r * W * 2, &sc.ple_kp));
            Q4_TRY(alloc_dev(r * W * 2, &sc.ple_kn));
            Q4_TRY(alloc_dev(r * W * 2, &sc.ple_qn));
            Q4_TRY(alloc_dev(r * D * 2, &sc.ple_v));
            Q4_TRY(alloc_dev(r * W * 2, &sc.ple_g));
            Q4_TRY(alloc_dev(r * W * 2, &sc.ple_gn));
            ple_row_ids.assign(size_t(R) * kPleHeads, 0u);
        }
        Q4_TRY(alloc_dev(r * D * 2, &sc.h));
        Q4_TRY(alloc_host(uint64_t(kLogitRowBlock) * V * 4, &sc.logits));
        if (tp) {
            // Vocab-parallel lm_head scratch (kTpHeadRows covers prompt_logprobs blocks, verify R <= 8, batch <= 16).
            const Qwen4TpLayout& L  = w->tp_layout();
            const uint64_t       hr = kTpHeadRows, v0 = std::max<uint32_t>(L.vocab_split, 1u);
            Q4_TRY(alloc_dev(hr * v0 * 4u, &sc.tp_lg));
            Q4_TRY(alloc_dev(hr * v0 * 4u, &sc.tp_send));
            Q4_TRY(alloc_dev(std::max<uint64_t>(tp_merge_gathered_bytes(L, kTpHeadRows, 4u), 4u), &sc.tp_gath));
            Q4_TRY(alloc_dev(hr * 8u, &sc.tp_pk));
            Q4_TRY(alloc_dev(tp_top1_gathered_bytes(L.tp_size, kTpHeadRows), &sc.tp_pg));
            // v24: mode-A HeadScreen inputs for every head row count (verify R <= 8, batch buckets <= 16) and the
            // 16 B local draft record (alloc_dev: >= 256 B, kSlotAlign-aligned => 16 B aligned, zero-filled).
            Q4_TRY(alloc_dev(hr * 4u, &sc.tp_ids));
            Q4_TRY(alloc_dev(hr * 4u, &sc.tp_vals));
            Q4_TRY(alloc_dev(kTpDraftTop2Bytes, &sc.tp_draft_top2));
        }
        Q4_TRY(alloc_host(64, &sc.am_ids));
        Q4_TRY(alloc_host(64, &sc.am_vals));
        Q4_TRY(alloc_dev(kRotPairs * 4, &sc.inv_freq));
        {
            float inv[kRotPairs];
            rope_inv_freq_fp32(mc.rope_theta, inv); // kernels lane: same expression the rope kernels' tests pin
            Q4_TRY(stream->copy_h2d_async(sc.inv_freq.view(), inv, sizeof(inv)));
            Q4_TRY(stream->synchronize()); // `inv` is stack memory
        }
        kvv.resize(mc.num_full() + (mtp_on ? 1u : 0u));
        if (mtp_on || dflash_on) {
            const uint64_t K1 = std::max<uint64_t>(kRowsPerStepMax + 1u, kMaxHeadScreenBatch + 1u);
            Q4_TRY(alloc_host(K1 * 4, &sc.draft_tok));
            Q4_TRY(alloc_host(K1 * 4, &sc.mb_tok));
            Q4_TRY(alloc_host(sizeof(TokenFeedbackSlot), &sc.feedback));
            Q4_TRY(alloc_host(uint64_t(kRowsPerStepMax) * V * 4, &sc.draft_probs));
            Q4_TRY(alloc_host(uint64_t(kMaxMtpK + 2u) * 4u, &sc.mtp_verdict));
            // v0.7 (A) + R1 BatchMtp: one immutable Qw4BatchCtrl per verify row count r = 0..kMaxHeadScreenBatch
            // (active_count = r), serving both c = 1 verify (R <= 8) and c = 2..4 batched MTP verify (R <= 16).
            {
                std::vector<Qw4BatchCtrl> vc(kMaxHeadScreenBatch + 1u);
                for (uint32_t r_rows = 0; r_rows <= kMaxHeadScreenBatch; ++r_rows) {
                    std::memset(static_cast<void*>(&vc[r_rows]), 0, sizeof(Qw4BatchCtrl));
                    vc[r_rows].active_count = r_rows;
                }
                const uint64_t bytes = uint64_t(vc.size()) * sizeof(Qw4BatchCtrl);
                Q4_TRY(alloc_dev(bytes, &verify_hs_ctrl));
                Q4_TRY(stream->copy_h2d_async(verify_hs_ctrl.view(), vc.data(), bytes));
                Q4_TRY(stream->synchronize()); // `vc` is heap memory freed at scope exit
            }
        }
        if (mtp_on) {
            Q4_TRY(alloc_host(r * 4, &sc.mtp_ids));
            Q4_TRY(alloc_host(3 * r * 4, &sc.mtp_pos));
            Q4_TRY(alloc_host(uint64_t(kRowsPerStepMax) * V * 4, &sc.draft_logits));
            Q4_TRY(alloc_dev(r * D * 2, &sc.mtp_e));
            Q4_TRY(alloc_dev(r * D * 2, &sc.mtp_en));
            Q4_TRY(alloc_dev(r * D * 2, &sc.mtp_ehat));
            Q4_TRY(alloc_dev(r * W * 2, &sc.mtp_n));
            Q4_TRY(alloc_dev(r * HC * 2, &sc.mtp_ones));
            Q4_TRY(alloc_dev(W * 2, &sc.mtp_yprime[0]));
            Q4_TRY(alloc_dev(W * 2, &sc.mtp_yprime[1]));
            Q4_TRY(alloc_dev(uint64_t(kRowsPerStepMax) * 128 * 2, &sc.mtp_krows));
            Q4_TRY(alloc_dev(uint64_t(kQsaRatio) * kQsaDim * 2, &sc.mtp_tail_work));
            Q4_TRY(alloc_dev(kMtpChainBlockBytes, &sc.mtp_chain_ctrl));
            Q4_TRY(alloc_host(uint64_t(kMaxSpecDraft) * sizeof(float), &sc.draft_margin));
            std::memset(sc.draft_margin.host_ptr, 0, size_t(kMaxSpecDraft) * sizeof(float));
            // `mtp_ones` = BF16 1.0 for every (row, stream): HcWrite(X, y, ones) == rA(X + rA(y * 1)) == rA(X + y).
            std::vector<uint16_t> ones(size_t(R) * HC, 0x3F80u);
            Q4_TRY(stream->copy_h2d_async(sc.mtp_ones.view(), ones.data(), ones.size() * 2u));
            Q4_TRY(stream->synchronize()); // `ones` is heap memory freed at scope exit
            host_q.assign(V, 0.0f);
            if (r1_batch_mtp_on && !dflash_on && !solospec_on && !tp) {
                Q4_TRY(bmtp.runner.init(*dev));
                if (mc.num_full() > 0u) {
                    Q4_TRY(alloc_dev(uint64_t(mc.num_full()) * kBatchMtpMaxTotalRows * qk_w * 2u, &bmtp.qk_keep));
                }
                for (uint32_t s = 0u; s < kBatchMtpMaxSlots; ++s) {
                    Q4_TRY(alloc_dev(uint64_t(kRowsPerStepMax) * kQsaDim * 2u, &bmtp.mtp_krows[s]));
                    Q4_TRY(alloc_dev(uint64_t(W) * 2u, &bmtp.mtp_yprime[s]));
                    Q4_TRY(alloc_dev(uint64_t(kQsaRatio) * kQsaDim * 2u, &bmtp.mtp_tail_work[s]));
                }
                Q4_TRY(alloc_host(uint64_t(kBatchMtpMaxSlots) * kBatchMtpDraftStride * 4u, &bmtp.draft_tok));
                if (r2_batch_mtp_v2_on) {
                    Q4_TRY(bmtp.draft_runner.init(*dev));
                    Q4_TRY(alloc_dev(uint64_t(kBatchMtpMaxSlots) * kMtpChainBlockBytes, &bmtp.dr_chain));
                    for (CudaBuffer& y : bmtp.dr_y) Q4_TRY(alloc_dev(uint64_t(kBatchMtpMaxSlots) * W * 2u, &y));
                    Q4_TRY(alloc_host(uint64_t(kMaxMtpK + 1u) * kBatchMtpMaxSlots * 4u, &bmtp.dr_tok));
                    bmtp.v2_ready = true;
                }
                bmtp.ready = true;
            }
        }
        if (dflash_on) {
            const uint64_t df_h_bytes   = uint64_t(kMaxSpecDraft) * D * 2u;
            const uint64_t df_top_bytes = uint64_t(kMaxSpecDraft) * kTpDFlashTopK * 4u;
            Q4_TRY(alloc_dev(df_h_bytes, &sc.df_h));
            Q4_TRY(alloc_dev(df_top_bytes, &sc.df_top_ids));
            Q4_TRY(alloc_dev(df_top_bytes, &sc.df_top_vals));
            if (tp) {
                Q4_TRY(alloc_dev(uint64_t(cfg.tp_size) * df_h_bytes, &sc.df_h_gath));
                Q4_TRY(alloc_dev(tp_dflash_top16_pack_bytes(kMaxSpecDraft), &sc.df_top_pack));
                Q4_TRY(alloc_dev(tp_dflash_top16_gathered_bytes(cfg.tp_size, kMaxSpecDraft), &sc.df_top_gath));
                Q4_TRY(alloc_dev(df_top_bytes, &sc.df_top_merged_ids));
                Q4_TRY(alloc_dev(df_top_bytes, &sc.df_top_merged_vals));
                Q4_TRY(alloc_host(64u, &sc.df_tp_status));
            }
            if (dflash_leader() && dflash_num_taps > 0u) {
                const uint64_t taps_bytes = r * uint64_t(dflash_num_taps) * D * 2u;
                Q4_TRY(OomGuard::check_budget(taps_bytes, OomGuard::recommended_os_reserve_bytes(),
                                              "qwen4 dflash taps scratch"));
                Q4_TRY(alloc_dev(taps_bytes, &sc.dflash_taps));
            }
        }
        if (solospec_on) {
            Q4_TRY(init_solospec_scratch());
        }
        return stream->synchronize();
    }

    Status init_solospec_scratch() {
        const uint32_t Hv   = mc.lin_v_heads;
        const uint32_t Hk   = mc.lin_k_heads;
        const uint32_t C    = mc.gdn_conv_dim();
        const uint32_t ih   = mc.idx_heads;
        const uint32_t qk_w = (ih + 1u) * 128u;
        const uint32_t mr   = std::max<uint32_t>(solospec_adapter ? solospec_adapter->max_rank() : 16u, 16u);
        Q4_TRY(alloc_dev(uint64_t(kSoloSpecMaxBlock) * mr * 4u, &ss.lora_tmp));
        if (mc.num_gdn() > 0) {
            const uint64_t sbytes = uint64_t(Hv) * 128u * 128u * 4u;
            for (uint32_t i = 0; i < kSoloSpecGdnScratchSlots; ++i) {
                Q4_TRY(alloc_dev(sbytes, &ss.gdn_s[i]));
            }
            const uint64_t trb = gdn_tape_row_bytes(Hk, Hv);
            Q4_TRY(alloc_dev(uint64_t(mc.num_gdn()) * kSoloSpecMaxTreeNodes * trb, &ss.gdn_tape32));
            Q4_TRY(alloc_dev(uint64_t(3u) * C * 2u, &ss.gdn_conv_junk));
        }
        if (mc.num_full() > 0) {
            Q4_TRY(alloc_dev(uint64_t(mc.num_full()) * kSoloSpecMaxTreeNodes * qk_w * 2u, &ss.qk_keep32));
            Q4_TRY(alloc_dev(uint64_t(kQsaRatio) * kQsaDim * 2u, &ss.qsa_tail));
            // Up to ceil(32 / 4) + 1 = 9 QSA groups can be closed along a depth-31 off-chain branch.
            Q4_TRY(alloc_dev(uint64_t(kSoloSpecMaxTreeNodes / kQsaRatio + 1u) * kQsaDim * 2u, &ss.qsa_save));
        }
        if (mc.ple.present) {
            Q4_TRY(alloc_dev(uint64_t(kPleConvLags) * W * 2u, &ss.ple_ring));
            Q4_TRY(alloc_dev(uint64_t(kPleConvLags) * W * 2u, &ss.ple_junk));
        }
        Q4_TRY(alloc_host(sizeof(TreePlan32), &ss.plan));
        Q4_TRY(alloc_host(sizeof(TreePlan32), &ss.draft_plan));
        Q4_TRY(alloc_host(sizeof(TreeVerdict32), &ss.verdict));
        Q4_TRY(alloc_host(sizeof(SoloSpecCarryBlock), &ss.carry));
        Q4_TRY(alloc_host(uint64_t(kSoloSpecMaxBlock) * kSoloSpecMaxTopK * 4u, &ss.draft_ids));
        Q4_TRY(alloc_host(uint64_t(kSoloSpecMaxBlock) * kSoloSpecMaxTopK * 4u, &ss.draft_logp));
        Q4_TRY(alloc_host(uint64_t(kSoloSpecMaxTreeNodes) * kSoloSpecMaxCarryK * 4u, &ss.verify_ids));
        Q4_TRY(alloc_host(uint64_t(kSoloSpecMaxTreeNodes) * kSoloSpecMaxCarryK * 4u, &ss.verify_probs));
        if (host_q.empty()) host_q.assign(V, 0.0f);
        ss.ready = true;
        return Status::Ok();
    }

    // =========================================================================================================
    // Encoding helpers
    // =========================================================================================================
    Status commit_wait() {
        const Status st = stream->synchronize();
        if (st.ok()) {
            async_commit_inflight = false;
            async_tail_inflight   = false;
        }
        return st;
    }

    Status sync_async_commit() {
        return async_commit_inflight ? commit_wait() : Status::Ok();
    }

    Status hc_read(const HcWeights& hw, uint64_t row0, uint32_t rows, bool inj, const BufferView& x_in,
                   bool allow_tc = false) {
        if (hc_up_v2_ok(hw.up, rows, allow_tc)) return hc_read_up_v2(hw, row0, rows, inj, x_in, allow_tc); // v0.17
        HcReadArgs a{};
        a.x = sc.X.view(row0 * W * 2);
        a.w_norm = hw.norm; a.w_down = hw.down; a.w_up = hw.up; a.w_inj = hw.inject;
        a.normed = sc.normed.view(); a.d = sc.hd.view(); a.a = sc.ha.view(); a.u = sc.hu.view();
        a.inj_raw = sc.inj_raw.view(); a.x_in = x_in; a.inj = sc.inj.view();
        a.rows = rows; a.d_model = D; a.hc_count = HC; a.rank = mc.hc_lowrank; a.has_inj = inj;
        // The fused BF16 `k.hc_read` reads `w_down` / `w_up` as BF16: any quantised (FP8_PerRow / NVFP4_G16) HC weight
        // must take the split path whose projections go through gemv(DenseWeight).
        const bool fp8_hc = hw.down.is_fp8_row() || hw.up.is_fp8_row() || hw.down.is_nvfp4() || hw.up.is_nvfp4();
        if (fp8_hc || (allow_tc && rows >= prefill::kTcMinRows && prefill::tc_prefill_enabled())) {
            bool down_preq = false;
            // v0.17 HC_DROP_NORMED (STATOR_NO_V17_HC_DROP_NORMED, read ONCE per hc_read so both fused kernels agree):
            // hc_norm_quant_inj writes sc.hc_rs [rows, HC] instead of sc.normed, and `normed_valid` tracks whether
            // sc.normed holds this call's normed. Every BF16-normed reader below first calls ensure_normed(), which
            // materialises it bitwise (hc_normed_from_rs) on demand; the fp8row hw.up + hc_mix epilogue recomputes it.
            const bool drop_normed = allow_tc && rows >= 32u && fp8row::hc_drop_normed_enabled() &&
                                     sc.hc_rs.valid() && sc.hc_rs.size >= uint64_t(rows) * HC * 4u;
            bool       normed_valid = true;
            auto       ensure_normed = [&]() -> Status {
                if (normed_valid) return Status::Ok();
                fp8row::HcNormedFromRsArgs m{};
                m.x = a.x; m.w_norm = hw.norm; m.rs = sc.hc_rs.view(); m.normed = sc.normed.view();
                m.rows = rows; m.d_model = D; m.hc_count = HC;
                Q4_TRY(fp8row::hc_normed_from_rs(*stream, m));
                normed_valid = true;
                return Status::Ok();
            };
            if (allow_tc && rows >= 32u && fp8row::hc_fuse_enabled() &&
                (hw.down.is_fp8_row() || (hw.down.is_nvfp4() && nvfp4::dense_w4a8_enabled()))) {
                fp8row::HcNormQuantInjArgs hnq{};
                hnq.x        = a.x;
                hnq.w_norm   = hw.norm;
                hnq.w_inj    = hw.inject;
                hnq.normed   = sc.normed.view();
                hnq.x_fp8    = sc.m_fp8_x.view();
                hnq.x_scale  = sc.m_fp8_xs.view();
                hnq.inj_raw  = sc.inj_raw.view();
                hnq.rows     = rows;
                hnq.d_model  = D;
                hnq.hc_count = HC;
                hnq.eps      = a.eps;
                hnq.has_inj  = inj;
                hnq.drop_normed = drop_normed;
                hnq.rs          = sc.hc_rs.view();
                Status he;
                down_preq = fp8row::hc_norm_quant_inj(*stream, hnq, &he);
                if (!he.ok()) return he;
                normed_valid = !(down_preq && drop_normed);
            }
            if (!down_preq) {
                RmsNormArgs n{};
                n.x = a.x; n.w = hw.norm; n.y = sc.normed.view(); n.rows = rows; n.n_seg = HC; n.seg_len = D;
                n.w_len = W; n.add_one = true; n.eps = a.eps;
                Q4_TRY(k.rmsnorm(*stream, n));
            }
            bool down_done = false;
            if (!normed_valid) {
                // Tensor-core paths only (prequantised x_fp8 / x_scale; never read BF16 normed). Declined => materialise.
                Q4_TRY(hc_down_prequant_tc(hw.down, rows, &down_done));
                if (!down_done) Q4_TRY(ensure_normed());
            }
            if (!down_done) {
                Q4_TRY(gemv(sc.normed.view(), hw.down, sc.hd.view(), rows, mc.hc_lowrank, W, false, false, allow_tc,
                            down_preq));
            }
            if (inj && !down_preq) {
                Q4_TRY(gemv(sc.normed.view(), hw.inject, sc.inj_raw.view(), rows, HC, W, false, false,
                            allow_tc && rows > 16u));
            }
            Q4_TRY(k.hc_lowrank_act(*stream, a));
            if (hc_up_fuse_ok(hw.up, rows, allow_tc)) {
                Q4_TRY(ensure_normed());
                // v0.11: NVFP4 up GEMV + hc_mix in one launch (no sc.hu round trip), BITWISE == the two calls below.
                HcUpMixNvfp4Args f{};
                f.a = sc.ha.view(); f.w_up = hw.up.w; f.s_block = hw.up.s_block; f.s_tensor = hw.up.s_tensor;
                f.normed = sc.normed.view(); f.x_in = x_in;
                f.rows = rows; f.d_model = D; f.hc_count = HC; f.rank = mc.hc_lowrank; f.tensor_scale = 1.0f;
                return k.hc_up_mix_nvfp4(*stream, f);
            }
            // v23 W4A4 hw.up [W, rank] + fused hc_mix (MixNormed | MixFromRs) on prefill shapes. MixFromRs recomputes
            // normed from x / rs / w_norm in the epilogue, so a dropped sc.normed is NOT materialised here. Declined
            // (false + OK, nothing written) => the FP8 / W4A8 / unfused paths below with all their preconditions.
            if (fp8row::hc_fuse_enabled() && HC == nvfp4dense::kV23HcCount && W == HC * D &&
                w4a4_ok(hw.up, rows, W, mc.hc_lowrank, /*out_f32=*/false, allow_tc)) {
                nvfp4dense::Nvfp4DenseV23Args wa{};
                wa.x = sc.ha.view(); wa.workspace = sc.m_w4a4_ws.view();
                wa.rows = rows; wa.n = W; wa.k = mc.hc_lowrank; wa.tensor_scale = 1.0f;
                wa.hc_mix_fuse = true; wa.hc_mix_out = x_in; wa.hc_mix_d_model = D; wa.hc_mix_count = HC;
                if (normed_valid) {
                    wa.hc_mix_normed = sc.normed.view();
                } else {
                    wa.hc_mix_from_rs = true;
                    wa.hc_mix_x       = a.x;
                    wa.hc_mix_rs      = sc.hc_rs.view();
                    wa.hc_mix_w_norm  = hw.norm;
                }
                Status we;
                if (nvfp4dense::nvfp4_dense_gemm_v23(*stream, hw.up, wa, &we)) return Status::Ok();
                if (!we.ok()) return we;
            }
            if (allow_tc && rows >= 32u && fp8row::hc_fuse_enabled() &&
                (hw.up.is_fp8_row() || (hw.up.is_nvfp4() && nvfp4::dense_w4a8_enabled()))) {
                const bool use_cache = hw.up.is_nvfp4() && nvfp4::dense_fp8_cache_enabled() &&
                                       hw.up.fp8_w.valid() && hw.up.fp8_row_scale.valid() &&
                                       (mc.hc_lowrank % nvfp4::kNvfp4KAlign) == 0u && (W % 16u) == 0u;
                if (hw.up.is_fp8_row() || use_cache) {
                    fp8row::Fp8RowGemvArgs uf{};
                    uf.x              = sc.ha.view();
                    uf.w              = use_cache ? hw.up.fp8_w : hw.up.w;
                    uf.row_scale      = use_cache ? hw.up.fp8_row_scale : hw.up.row_scale;
                    uf.x_fp8          = sc.m_fp8_x.view();
                    uf.x_scale        = sc.m_fp8_xs.view();
                    uf.raw_f32        = sc.m_fp8_raw.view();
                    uf.rows           = rows;
                    uf.n              = W;
                    uf.k              = mc.hc_lowrank;
                    uf.hc_mix_fuse    = true;
                    uf.hc_mix_normed  = sc.normed.view();
                    uf.hc_mix_out     = x_in;
                    uf.hc_mix_d_model = D;
                    uf.hc_mix_count   = HC;
                    if (!normed_valid) {
                        // v0.17 HC_DROP_NORMED: the epilogue recomputes normed bitwise from x + rs + w_norm.
                        uf.hc_mix_from_rs = true;
                        uf.hc_mix_x       = a.x;
                        uf.hc_mix_rs      = sc.hc_rs.view();
                        uf.hc_mix_w_norm  = hw.norm;
                    }
                    Status ue;
                    if (fp8row::fp8row_gemm_mma(*stream, uf, &ue)) return Status::Ok();
                    if (!ue.ok()) return ue;
                } else {
                    Q4_TRY(ensure_normed()); // the NVFP4 W4A8 hc_mix epilogue reads the BF16 normed
                    nvfp4::Nvfp4DenseMmaArgs un{};
                    un.x                   = sc.ha.view();
                    un.w                   = hw.up.w;
                    un.s_block             = hw.up.s_block;
                    un.s_tensor            = hw.up.s_tensor;
                    un.x_fp8               = sc.m_fp8_x.view();
                    un.x_scale             = sc.m_fp8_xs.view();
                    un.raw_f32             = sc.m_fp8_raw.view();
                    un.w_fp8_scratch       = sc.m_nvfp4_wfp8.view();
                    un.w_row_scale_scratch = sc.m_nvfp4_wrs.view();
                    un.rows                = rows;
                    un.n                   = W;
                    un.k                   = mc.hc_lowrank;
                    un.hc_mix_fuse         = true;
                    un.hc_mix_normed       = sc.normed.view();
                    un.hc_mix_out          = x_in;
                    un.hc_mix_d_model      = D;
                    un.hc_mix_count        = HC;
                    Status ue;
                    if (nvfp4::nvfp4_dense_gemm_w4a8(*stream, un, &ue)) return Status::Ok();
                    if (!ue.ok()) return ue;
                }
            }
            Q4_TRY(ensure_normed()); // unfused hc_mix reads the BF16 normed
            Q4_TRY(gemv(sc.ha.view(), hw.up, sc.hu.view(), rows, W, mc.hc_lowrank, false, false, allow_tc));
            return k.hc_mix(*stream, a);
        }
        return k.hc_read(*stream, a);
    }

    // v0.17 HC_DROP_NORMED: hw.down [rank, W] on the tensor-core paths ONLY, from the x_fp8 / x_scale that
    // hc_norm_quant_inj just wrote (prequantized_x: BF16 x is never read). *handled = false with OK means declined
    // with nothing written; the caller then materialises sc.normed and takes the regular gemv.
    Status hc_down_prequant_tc(const DenseWeight& wt, uint32_t rows, bool* handled) {
        *handled = false;
        const uint32_t n = mc.hc_lowrank, kk = W;
        auto try_fp8 = [&](const BufferView& w_fp8, const BufferView& rs) -> Status {
            fp8row::Fp8RowGemvArgs fa{};
            fa.w = w_fp8; fa.row_scale = rs; fa.y = sc.hd.view();
            fa.rows = rows; fa.n = n; fa.k = kk; fa.prequantized_x = true;
            fa.x_fp8 = sc.m_fp8_x.view(); fa.x_scale = sc.m_fp8_xs.view(); fa.raw_f32 = sc.m_fp8_raw.view();
            Status pe;
            *handled = fp8row::fp8row_gemm_mma(*stream, fa, &pe);
            return pe;
        };
        if (wt.is_fp8_row()) {
            return rows >= fp8row::kMmaMinRows ? try_fp8(wt.w, wt.row_scale) : Status::Ok();
        }
        if (!wt.is_nvfp4() || rows < nvfp4::kDenseW4A8MinRows || !nvfp4::dense_w4a8_enabled()) return Status::Ok();
        if (nvfp4::dense_fp8_cache_enabled() && fp8row::tc_fp8_enabled() && wt.fp8_w.valid() &&
            wt.fp8_row_scale.valid() && (kk % nvfp4::kNvfp4KAlign) == 0u && (n % 16u) == 0u) {
            Q4_TRY(try_fp8(wt.fp8_w, wt.fp8_row_scale));
            if (*handled) return Status::Ok();
        }
        nvfp4::Nvfp4DenseMmaArgs na{};
        na.x = sc.normed.view(); // size / shape metadata only: prequantized_x => `x` is not read
        na.w = wt.w; na.s_block = wt.s_block; na.s_tensor = wt.s_tensor; na.y = sc.hd.view();
        na.x_fp8 = sc.m_fp8_x.view(); na.x_scale = sc.m_fp8_xs.view(); na.raw_f32 = sc.m_fp8_raw.view();
        na.w_fp8_scratch = sc.m_nvfp4_wfp8.view(); na.w_row_scale_scratch = sc.m_nvfp4_wrs.view();
        na.rows = rows; na.n = n; na.k = kk; na.tensor_scale = 1.0f; na.prequantized_x = true;
        Status pe;
        *handled = nvfp4::nvfp4_dense_gemm_w4a8(*stream, na, &pe);
        return pe;
    }

    // v0.11 (rollback STATOR_NO_V11_HC_FUSE=1, re-read per call): fused qw4_hc_up_mix_nvfp4 only where the unfused
    // gemv(sc.ha, up) would run nvfp4_gemv_exact on its vec16 path (no W4A8: !(allow_tc && rows >= 32); vec16 on;
    // vec16-aligned weights) with one 32-element chunk per lane (rank in {64, 128, 256, 512}).
    static_assert(nvfp4::detail::nvfp4_v16_lanes(8192u, 64u) == 2u && nvfp4::detail::nvfp4_v16_lanes(8192u, 128u) == 4u &&
                      nvfp4::detail::nvfp4_v16_lanes(8192u, 256u) == 8u &&
                      nvfp4::detail::nvfp4_v16_lanes(8192u, 512u) == 16u,
                  "qw4_hc_up_mix_nvfp4 assumes nvfp4_v16_lanes(n, rank) == rank / 32 (one chunk per lane)");
    bool hc_up_fuse_ok(const DenseWeight& up, uint32_t rows, bool allow_tc) const {
        return up.is_nvfp4() && hc_up_mix_nvfp4_enabled() && nvfp4::vec16_enabled() &&
               !(allow_tc && rows >= nvfp4::kDenseW4A8MinRows) &&
               hc_up_mix_nvfp4_shape_ok(rows, D, HC, mc.hc_lowrank) &&
               (up.w.dev_addr % 16u) == 0u && (up.s_block.dev_addr % 2u) == 0u;
    }

    // v0.17 (rollback STATOR_NO_V17_HC_UP_V2=1, re-read per call): c = 1 decode / verify (rows <= 4) HcRead whose
    // qw4_hc_lowrank_act is folded into the (column, stream)-parallel qw4_hc_up_mix_v2 (-1 launch per HcRead). Only
    // where hc_read would take its split path with down_preq == false and the v0.11 fused tail (an NVFP4 `up` always
    // selects the split path; down_preq needs rows >= 32). Also taken by batched decode buckets of <= 4 rows.
    bool hc_up_v2_ok(const DenseWeight& up, uint32_t rows, bool allow_tc) const {
        return rows <= kHcUpMixRowsPerBlock && hc_up_mix_v2_enabled() && hc_up_fuse_ok(up, rows, allow_tc);
    }

    // Bitwise == hc_read's split path for the same arguments: rmsnorm -> gemv(down) [-> gemv(inject)] ->
    // hc_lowrank_act -> hc_up_mix_nvfp4, with the last two replaced by ONE hc_up_mix_v2 launch.
    Status hc_read_up_v2(const HcWeights& hw, uint64_t row0, uint32_t rows, bool inj, const BufferView& x_in,
                         bool allow_tc) {
        RmsNormArgs n{};
        n.x = sc.X.view(row0 * W * 2); n.w = hw.norm; n.y = sc.normed.view(); n.rows = rows; n.n_seg = HC;
        n.seg_len = D; n.w_len = W; n.add_one = true; n.eps = HcReadArgs{}.eps;
        Q4_TRY(k.rmsnorm(*stream, n));
        Q4_TRY(gemv(sc.normed.view(), hw.down, sc.hd.view(), rows, mc.hc_lowrank, W, false, false, allow_tc, false));
        if (inj) {
            Q4_TRY(gemv(sc.normed.view(), hw.inject, sc.inj_raw.view(), rows, HC, W, false, false,
                        allow_tc && rows > 16u));
        }
        HcReadArgs a{};
        a.d = sc.hd.view(); a.a = sc.ha.view(); a.inj_raw = sc.inj_raw.view(); a.inj = sc.inj.view();
        a.rows = rows; a.d_model = D; a.hc_count = HC; a.rank = mc.hc_lowrank; a.has_inj = inj;
        HcUpMixNvfp4Args f{};
        f.w_up = hw.up.w; f.s_block = hw.up.s_block; f.s_tensor = hw.up.s_tensor;
        f.normed = sc.normed.view(); f.x_in = x_in;
        f.rows = rows; f.d_model = D; f.hc_count = HC; f.rank = mc.hc_lowrank; f.tensor_scale = 1.0f;
        return hc_up_mix_v2(*stream, a, f);
    }

    uint32_t slot_index_of(const Qwen4SlotState* st) const noexcept {
        for (uint32_t i = 0; i < states.size(); ++i) {
            if (states[i].get() == st) return i;
        }
        return 0u;
    }

    Status gemv(const BufferView& x, const BufferView& wt, const BufferView& y, uint32_t rows, uint32_t n, uint32_t kk,
                bool hc_fuse = false, bool out_f32 = false, bool allow_tc = false) {
        Bf16GemvArgs g{};
        g.x = x; g.w = wt; g.y = y; g.rows = rows; g.n = n; g.k = kk; g.out_f32 = out_f32;
        if (hc_fuse) {
            g.hc_fuse = true; g.hc_x = sc.X.view(); g.hc_inj = sc.inj.view(); g.hc_count = HC;
        }
        if (allow_tc && rows >= prefill::kTcMinRows) {
            Status pe;
            if (n <= 64u) {
                if (prefill::tc_prefill_enabled() && prefill::prefill_bf16_gemv_rows(*stream, g, &pe)) {
                    return Status::Ok();
                }
            } else {
                if (prefill::prefill_bf16_gemm(*stream, g, &pe)) return Status::Ok();
            }
            if (!pe.ok()) return pe;
        }
        return k.bf16_gemv(*stream, g);
    }

    // ---- v23 W4A4_DENSE (rollback STATOR_NO_V23_W4A4_DENSE=1, terms STATOR_V23_W4A4_TERMS; both re-read live) ------
    // NVFP4_G16 weights x NVFP4 activations on real prefill shapes only, tried BEFORE the FP8-cache / W4A8 paths.
    static constexpr uint32_t kW4A4MinRows = 512u;
    static constexpr uint32_t kW4A4MinDim  = 256u; // min(n, kk)

    // Shape / env / workspace eligibility (the kernel may still decline on alignment: false + OK => fall through).
    // BF16 output only (!out_f32). Never true for decode / verify / batch decode (rows < 512) or graph-captured passes.
    // The DenseWeight overload of nvfp4_dense_gemm_v23 takes n / k from wt.n_rows / wt.k_cols, so they must equal the
    // caller's (n, kk) exactly (a sharded / mismatched weight never reshapes the GEMM behind the caller's back).
    bool w4a4_ok(const DenseWeight& wt, uint32_t rows, uint32_t n, uint32_t kk, bool out_f32, bool allow_tc) const {
        return allow_tc && !out_f32 && wt.is_nvfp4() && wt.n_rows == n && wt.k_cols == kk && rows >= kW4A4MinRows &&
               std::min(n, kk) >= kW4A4MinDim &&
               kk <= sc.w4a4_max_k && kk <= nvfp4dense::kV23MaxQuantK && sc.m_w4a4_ws.valid() &&
               sc.m_w4a4_ws.size >= nvfp4dense::nvfp4_dense_v23_workspace_bytes(rows, kk) &&
               qw4_env_flag_set("STATOR_V23_W4A4_DENSE") && nvfp4dense::nvfp4_dense_v23_enabled();
    }

    // Activation-reuse token of ONE sibling group whose members all read the SAME untouched BF16 x [rows, kk] in
    // consecutive gemv() calls (nothing writes x or m_w4a4_ws in between). Passing a token to gemv() also asserts that
    // BF16 x is valid even when the FP8 `prequantized_x` hint is set. `terms` is resolved ONCE per group (lazily, at
    // the group's first W4A4 attempt: decode / verify never read the env here), so an STATOR_V23_W4A4_TERMS flip
    // between siblings cannot desynchronise the workspace layout. The workspace is reused (prequantized_x) only after a
    // sibling's nvfp4_dense_gemm_v23 actually SUCCEEDED for exactly (x, rows, kk).
    struct W4a4Group {
        uint32_t terms     = 0; // 0 = not yet resolved
        bool     quantized = false;
        uint64_t x_addr    = 0;
        uint32_t rows      = 0;
        uint32_t kk        = 0;
    };

    // v23 W4A4 attempt for gemv(DenseWeight) (Plain / HcKeepY / HcDropY). *handled = false with OK => nothing written.
    Status gemv_w4a4(const BufferView& x, const DenseWeight& wt, const BufferView& y, uint32_t rows, uint32_t n,
                     uint32_t kk, bool hc_fuse, bool y_discard, W4a4Group* grp, bool* handled) {
        *handled = false;
        nvfp4dense::Nvfp4DenseV23Args a{};
        a.x = x; a.workspace = sc.m_w4a4_ws.view(); a.y = y;
        a.rows = rows; a.n = n; a.k = kk; a.tensor_scale = 1.0f;
        if (hc_fuse) {
            a.hc_fuse = true; a.hc_x = sc.X.view(); a.hc_inj = sc.inj.view(); a.hc_count = HC;
            a.y_discard = y_discard;
        }
        if (grp != nullptr) {
            if (grp->terms == 0u) grp->terms = nvfp4dense::nvfp4_dense_v23_terms(); // always 1 | 2
            a.terms          = grp->terms;
            a.prequantized_x = grp->quantized && grp->x_addr == x.dev_addr && grp->rows == rows && grp->kk == kk;
        }
        Status we;
        *handled = nvfp4dense::nvfp4_dense_gemm_v23(*stream, wt, a, &we);
        if (!we.ok()) return we;
        if (*handled && grp != nullptr) {
            grp->quantized = true; grp->x_addr = x.dev_addr; grp->rows = rows; grp->kk = kk;
        }
        return Status::Ok();
    }

    // y_discard (v0.20 HC_EPI_V2, hc_fuse only): the caller never reads `y` afterwards (Prompt sc.y), so the FP8
    // tensor-core HcWrite epilogue may skip the dead y store (honoured only on that path while
    // STATOR_NO_V20_HC_EPI_V2 is unset) and the v23 W4A4 path runs HcDropY; every other path still writes y.
    // w4a4_grp (v23): sibling-group token (see W4a4Group). Without it, W4A4 is tried only when !prequantized_x (the
    // FP8 prequant hint does not guarantee a valid BF16 x, e.g. GDN out after the y_discard fused norm-quant).
    Status gemv(const BufferView& x, const DenseWeight& wt, const BufferView& y, uint32_t rows, uint32_t n, uint32_t kk,
                bool hc_fuse = false, bool out_f32 = false, bool allow_tc = false, bool prequantized_x = false,
                bool y_discard = false, W4a4Group* w4a4_grp = nullptr) {
        if ((!prequantized_x || w4a4_grp != nullptr) && w4a4_ok(wt, rows, n, kk, out_f32, allow_tc)) {
            bool handled = false;
            Q4_TRY(gemv_w4a4(x, wt, y, rows, n, kk, hc_fuse, y_discard, w4a4_grp, &handled));
            if (handled) return Status::Ok();
        }
        auto try_fp8row = [&](const BufferView& w_fp8, const BufferView& rs) -> Status {
            fp8row::Fp8RowGemvArgs a{};
            a.x = x; a.w = w_fp8; a.row_scale = rs; a.y = y;
            a.rows = rows; a.n = n; a.k = kk; a.out_f32 = out_f32;
            a.prequantized_x = prequantized_x;
            if (hc_fuse) {
                a.hc_fuse = true; a.hc_x = sc.X.view(); a.hc_inj = sc.inj.view(); a.hc_count = HC;
                a.y_discard = y_discard;
            }
            if (allow_tc && rows >= fp8row::kMmaMinRows) {
                a.x_fp8   = sc.m_fp8_x.view();
                a.x_scale = sc.m_fp8_xs.view();
                a.raw_f32 = sc.m_fp8_raw.view();
                Status pe;
                if (fp8row::fp8row_gemm_mma(*stream, a, &pe)) return Status::Ok();
                if (!pe.ok()) return pe;
            }
            return Status::Err(ErrorCode::Unsupported, "fallback");
        };
        if (wt.is_nvfp4()) {
            if (allow_tc && rows >= nvfp4::kDenseW4A8MinRows) {
                if (nvfp4::dense_fp8_cache_enabled() && nvfp4::dense_w4a8_enabled() && fp8row::tc_fp8_enabled() &&
                    wt.fp8_w.valid() && wt.fp8_row_scale.valid() &&
                    (kk % nvfp4::kNvfp4KAlign) == 0u && (n % 16u) == 0u) {
                    Status fs = try_fp8row(wt.fp8_w, wt.fp8_row_scale);
                    if (fs.ok() || fs.code != ErrorCode::Unsupported) return fs;
                }
                // W4A8: NVFP4 weights -> FP8 (+ per-row scales), then the cuBLASLt FP8 GEMM. `false` + OK == declined
                // (env rollback, unsupported shape / alignment, no cuBLASLt plan): nothing was written, fall through to
                // the IEEE-strict rows-exact GEMV below.
                nvfp4::Nvfp4DenseMmaArgs na{};
                na.x = x; na.w = wt.w; na.s_block = wt.s_block; na.s_tensor = wt.s_tensor; na.y = y;
                na.x_fp8 = sc.m_fp8_x.view(); na.x_scale = sc.m_fp8_xs.view(); na.raw_f32 = sc.m_fp8_raw.view();
                na.w_fp8_scratch = sc.m_nvfp4_wfp8.view(); na.w_row_scale_scratch = sc.m_nvfp4_wrs.view();
                na.rows = rows; na.n = n; na.k = kk; na.tensor_scale = 1.0f; na.out_f32 = out_f32;
                na.prequantized_x = prequantized_x;
                if (hc_fuse) {
                    na.hc_fuse = true; na.hc_x = sc.X.view(); na.hc_inj = sc.inj.view(); na.hc_count = HC;
                }
                Status pe;
                if (nvfp4::nvfp4_dense_gemm_w4a8(*stream, na, &pe)) return Status::Ok();
                if (!pe.ok()) return pe;
            }
            nvfp4::Nvfp4GemvArgs ga{};
            ga.x = x; ga.w = wt.w; ga.s_block = wt.s_block; ga.s_tensor = wt.s_tensor; ga.y = y;
            ga.rows = rows; ga.n = n; ga.k = kk; ga.tensor_scale = 1.0f; ga.out_f32 = out_f32;
            if (hc_fuse) {
                ga.hc_fuse = true; ga.hc_x = sc.X.view(); ga.hc_inj = sc.inj.view(); ga.hc_count = HC;
            }
            return nvfp4::nvfp4_gemv_exact(*stream, ga);
        }
        if (!wt.is_fp8_row()) {
            return gemv(x, static_cast<const BufferView&>(wt), y, rows, n, kk, hc_fuse, out_f32, allow_tc);
        }
        {
            Status fs = try_fp8row(wt.w, wt.row_scale);
            if (fs.ok() || fs.code != ErrorCode::Unsupported) return fs;
        }
        fp8row::Fp8RowGemvArgs a{};
        a.x = x; a.w = wt.w; a.row_scale = wt.row_scale; a.y = y;
        a.rows = rows; a.n = n; a.k = kk; a.out_f32 = out_f32;
        return fp8row::fp8row_gemv_exact(*stream, a);
    }

    // =========================================================================================================
    // v23 TP = 2 primitives (never reached when tp_size == 1: the layer bodies select them at compile time)
    // =========================================================================================================
    // CUDA-graph decision of every step kind: cfg.enable_cuda_graphs (--no-cuda-graphs), STATOR_NO_V02_GRAPHS
    // (all TP sizes) or, on TP = 2 only, STATOR_NO_V23_TP2_GRAPHS (both live env reads).
    bool graphs_on() const noexcept {
        return cfg.enable_cuda_graphs && Qwen4CudaGraphRunner::graphs_enabled() && !(tp && tp2_graphs_disabled());
    }

    // Row-parallel projection epilogue: the projection wrote THIS rank's partial y [rows, D] (no fused HcWrite). The
    // in-place AllReduce sums the ranks in a fixed rank-0-first order (bit-identical on both ranks, graph-capturable),
    // then the HcWrite X_s <- rA(X_s + rA(y * inj_s)) applies the reduced y, so all hc streams stay identical across
    // ranks. Rows are independent in both kernels (rows-exact preserved).
    // v24 ROCE_FAST: the pair runs as ONE fused comm->all_reduce_bf16_hc_write (bitwise == all_reduce_bf16 + hc_write,
    // collective.hpp contract). Unsupported (null / non-RoCE backends, STATOR_NO_V24_ROCE_FAST=1 live rollback; refused
    // before anything is rung, so nothing was enqueued) => the v23 unfused pair; any other error fails loudly.
    // y_discard = true audit (every sc.y reference in this file): both callers -- out_proj<true> (GDN out / attention o
    // of trunk, batch-decode and MTP layers) and encode_moe<true>'s moe_done (MoE combine, hc_fuse off on TP) -- write
    // sc.y [rows, D] right before this call, and every other sc.y use is a WRITER (the next projection / MoE combine,
    // or the batch-decode cuBLASLt prewarm's scratch output). Nothing ever reads the reduced y after the HcWrite (the
    // layer dumps / decisions copy sc.X / route ids), so its writeback is dead on every path.
    Status tp_allreduce_hc_write(uint32_t rows) {
        const uint64_t   n = uint64_t(rows) * D;
        const BufferView y = sc.y.view(0, n * 2u);
        CollectiveHcWrite hc{};
        hc.x = sc.X.view(); hc.inj = sc.inj.view(); hc.rows = rows; hc.d_model = D; hc.hc_count = HC;
        hc.x_row_stride = W; hc.y_stride = D; hc.inj_stride = HC; hc.y_discard = true;
        const Status fs = comm->all_reduce_bf16_hc_write(y, hc, *stream);
        if (fs.ok()) {
            v24_count(kV24HcFused);
            return fs;
        }
        if (fs.code != ErrorCode::Unsupported) return fs;
        v24_count(kV24HcUnfused);
        Q4_TRY(comm->all_reduce_bf16(y, static_cast<size_t>(n), *stream));
        HcWriteArgs hw{};
        hw.x = hc.x; hw.y = y; hw.inj = hc.inj; hw.rows = rows; hw.d_model = D; hw.hc_count = HC;
        hw.x_row_stride = W; hw.y_stride = D; hw.inj_stride = HC;
        return k.hc_write(*stream, hw);
    }

    // Out projection of a mixer (GDN out / attention o) into sc.y [rows, D]: TP = 1 keeps the fused HcWrite epilogue
    // (byte-identical to the pre-TP call); TP = 2 writes the plain partial y and reduces it (y is read => no y_discard).
    template <bool TP>
    Status out_proj(const BufferView& x, const DenseWeight& wt, uint32_t rows, uint32_t kk, bool allow_tc,
                    bool prequantized_x, bool y_discard) {
        if constexpr (TP) {
            Q4_TRY(gemv(x, wt, sc.y.view(), rows, D, kk, /*hc_fuse=*/false, false, allow_tc, prequantized_x, false));
            return tp_allreduce_hc_write(rows);
        } else {
            return gemv(x, wt, sc.y.view(), rows, D, kk, /*hc_fuse=*/true, false, allow_tc, prequantized_x, y_discard);
        }
    }

    // Local lm_head GEMV over this rank's vocab rows [vocab_offset, vocab_offset + Vl): h [rows, D] -> sc.tp_lg
    // F32 [rows, Vl]. Each output row is the same dot product as the exact TP = 1 lm_head row of that token id.
    // ALWAYS the IEEE-strict in-house GEMV (never the cuBLASLt tensor-core path, whatever the caller's `tc`): the lm_head
    // is the only rank-ASYMMETRIC projection (rank 0 [rows, V0], rank 1 [rows, V1]), so a library GEMM would pick a
    // different plan / kernel per rank and do first-use plan / kernel setup on one rank while the peer's collective
    // kernel already spins (one shared GPU context in loopback runs: stalled until the RoCE timeout, then the
    // communicator is dead -- the P7 prompt_logprobs failure for 40 / 77-row blocks). The exact GEMV is also rows-exact,
    // so prompt_logprobs blocks, verify rows and R = 1 decode see bit-identical logits for the same hidden row.
    Status tp_lm_head_local(const BufferView& h, uint32_t rows, bool /*tc*/) {
        if (rows == 0u || rows > kTpHeadRows) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: bad head rows");
        if (Vl == 0u) return Status::Ok(); // empty vocab shard: the pack / merge kernels see vocab_local == 0
        return gemv(h, w->lm_head, sc.tp_lg.view(), rows, Vl, D, false, /*out_f32=*/true, /*allow_tc=*/false);
    }

    // Greedy head: exact global argmax (qw4_argmax order: larger wins, lowest id on ties, NaN loses) -> out_ids I32
    // [rows], identical on both ranks. Only (max, id) records cross the link (8 B per row per rank).
    Status tp_head_top1(const BufferView& h, uint32_t rows, const BufferView& out_ids, bool tc) {
        Q4_TRY(tp_lm_head_local(h, rows, tc));
        TpVocabTop1Args a{};
        a.local_logits = sc.tp_lg.view(); a.logit_stride = Vl;
        a.packed = sc.tp_pk.view(); a.gathered = sc.tp_pg.view(); a.out_ids = out_ids; a.rows = rows;
        return qw4_tp_vocab_top1_allreduce(*comm, *stream, w->tp_layout(), a);
    }

    // v24 TP2_HEADSCREEN mode-A merge: the per-rank HeadScreen already left `rows` LOCAL tokens in sc.tp_ids and their
    // exact canonical logits in sc.tp_vals (dead batch slots: (-1, qNaN) => "no candidate"); only (max, id) records
    // cross the link. Same collective (one all-gather of rows x 8 B) as tp_head_top1, so the result is BITWISE the
    // exact vocab-parallel argmax (qwen4_tp.hpp v24 contract) and identical on both ranks.
    Status tp_head_top1_mode_a(uint32_t rows, const BufferView& out_ids) {
        if (rows == 0u || rows > kTpHeadRows) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: bad head rows");
        TpVocabTop1Args a{};
        a.local_logits = BufferView{};
        a.local_ids = sc.tp_ids.view(0, uint64_t(rows) * 4u); a.local_vals = sc.tp_vals.view(0, uint64_t(rows) * 4u);
        a.packed = sc.tp_pk.view(); a.gathered = sc.tp_pg.view(); a.out_ids = out_ids; a.rows = rows;
        return qw4_tp_vocab_top1_allreduce(*comm, *stream, w->tp_layout(), a);
    }

    // v24 TP = 2 single-row sharded HeadScreen greedy head: this rank's exact shard top-1 (lossless screen over its
    // lm_head rows) -> mode-A merge into out_ids [1]. h = the mixer row (sc.h row 0, as the TP = 1 screen reads it).
    Status tp_head_screen_top1(const BufferView& h, const BufferView& out_ids) {
        Q4_TRY(qw4_head_screen_candidates(*stream, head_screen, w->lm_head, h, sc.tp_ids.view(0, 4u),
                                          sc.tp_vals.view(0, 4u)));
        return tp_head_top1_mode_a(1u, out_ids);
    }

    // v24 TP = 2 graph-key bits for one step (0 on TP = 1): `screen` = the step records a sharded HeadScreen / NVFP4 draft
    // head (the caller's per-step decision, NOT a fresh env read), plus the live ROCE_FAST gate.
    uint16_t tp_key_bits(bool screen) const noexcept {
        if (!tp) return 0u;
        return static_cast<uint16_t>((screen ? kTpKeyScreen : 0u) | (roce_fast_v24_enabled() ? kTpKeyRoceFast : 0u));
    }
    // Inside a TP graph-recording lambda: counts the (re-)recording under its key bits (test observability).
    void tp_note_graph_record(uint16_t key_bits) const noexcept {
        if (!tp) return;
        v24_count(kV24GraphRecords + ((key_bits & kTpKeyScreen) != 0u ? 1u : 0u) +
                  ((key_bits & kTpKeyRoceFast) != 0u ? 2u : 0u));
    }

    // Full-vocab head (T > 0 sampling, logit_bias, Mode B verify / drafts, prompt_logprobs, debug logits): rank-ordered
    // all-gather of the local logits -> full F32 [rows, V] (bit-exact merge, identical on both ranks).
    Status tp_head_logits(const BufferView& h, uint32_t rows, const BufferView& full, bool tc) {
        Q4_TRY(tp_lm_head_local(h, rows, tc));
        TpVocabMergeArgs m{};
        m.local_logits = sc.tp_lg.view(); m.local_stride = Vl; m.send = sc.tp_send.view(); m.gathered = sc.tp_gath.view();
        m.full = full; m.full_stride = V; m.rows = rows; m.elem_bytes = 4u;
        return qw4_tp_vocab_allgather_or_merge(*comm, *stream, w->tp_layout(), m);
    }

    // Before the FIRST capture of a graph key on TP = 2: both ranks drain their stream and meet at a host barrier, so
    // no RoCE kernel of either rank is spinning while the other one begins capture / instantiates (one-GPU loopback
    // runs share a context; on two GPUs it is a no-cost first-capture-only rendezvous). The decision is identical on
    // both ranks (same keys in the same order), so the barrier pairs up.
    Status tp_before_capture(const GraphKey& key, bool graphs) {
        if (!tp || !graphs || stream->has_graph(key)) return Status::Ok();
        Q4_TRY(stream->synchronize());
        return comm->barrier();
    }

    Status encode_ple(const PassReq& p, const BufferView& E) {
        const PleWeights& P = w->ple;
        const uint32_t Pd = mc.ple.embed_dim;
        const bool tc = p.mode == Mode::Prompt;
        Q4_TRY(gemv(E, P.key, sc.ple_kp.view(), p.rows, W, Pd, false, false, tc));
        Q4_TRY(gemv(E, P.value, sc.ple_v.view(), p.rows, D, Pd, false, false, tc));
        RmsNormArgs nq{};
        nq.x = sc.X.view(); nq.w = P.norm_query; nq.y = sc.ple_qn.view(); nq.rows = p.rows; nq.n_seg = HC;
        nq.seg_len = D; nq.w_len = W;
        Q4_TRY(k.rmsnorm(*stream, nq));
        RmsNormArgs nk = nq;
        nk.x = sc.ple_kp.view(); nk.w = P.norm_key; nk.y = sc.ple_kn.view();
        Q4_TRY(k.rmsnorm(*stream, nk));
        PleGateArgs ga{};
        ga.k = sc.ple_kn.view(); ga.q = sc.ple_qn.view(); ga.v = sc.ple_v.view(); ga.g = sc.ple_g.view();
        ga.rows = p.rows; ga.hc_count = HC; ga.d_model = D;
        Q4_TRY(k.ple_gate(*stream, ga));
        RmsNormArgs nc = nq;
        nc.x = sc.ple_g.view(); nc.w = P.norm_conv; nc.y = sc.ple_gn.view();
        Q4_TRY(k.rmsnorm(*stream, nc));
        PleConvArgs ca{};
        ca.gn = sc.ple_gn.view(); ca.ring_in = p.st->ple_ring[p.st->ple_cur]; ca.w = P.conv;
        ca.g = sc.ple_g.view(); ca.x = sc.X.view(); ca.ring_out = p.st->ple_ring[p.st->ple_cur ^ 1u];
        ca.rows = p.rows; ca.channels = W;
        if (p.tree == nullptr) {
            if (p.mode == Mode::Prompt && p.mid_snap_rows >= kPleConvLags && mid_snap.ready) {
                const uint64_t rb = uint64_t(W) * 2u;
                Q4_TRY(stream->copy_d2d_async(
                    mid_snap.ple_ring.view(),
                    sc.ple_gn.view(uint64_t(p.mid_snap_rows - kPleConvLags) * rb, uint64_t(kPleConvLags) * rb),
                    uint64_t(kPleConvLags) * rb));
            }
            return k.ple_conv(*stream, ca);
        }
        // v23 tree: the main chain (rows 0 .. tree_chain - 1, row order) is the ordinary causal conv; every leaf r hanging
        // off chain row c = parent[r] (depth d = c + 1 <= 7 < kPleConvLags) convolves over its own root-to-r history:
        // ring_r = last 9 rows of (committed ring ++ gn[0 .. c]) = ring[d .. 8] ++ gn[0 .. d - 1], then the R = 1 conv
        // of row r -- exactly the sequential R = 1 decode ring. Its ring_out is discarded (the commit rebuilds the ring).
        ca.rows = p.tree_chain;
        Q4_TRY(k.ple_conv(*stream, ca));
        const uint64_t rb = uint64_t(W) * 2u;
        const BufferView old_ring = p.st->ple_ring[p.st->ple_cur];
        for (uint32_t r = p.tree_chain; r < p.rows; ++r) {
            const uint32_t d = p.tree->depth[r];
            if (d == 0u || d >= kPleConvLags) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tree: bad leaf depth");
            Q4_TRY(stream->copy_d2d_async(tree.ple_ring.view(), old_ring.slice(uint64_t(d) * rb, uint64_t(kPleConvLags - d) * rb),
                                          uint64_t(kPleConvLags - d) * rb));
            Q4_TRY(stream->copy_d2d_async(tree.ple_ring.view(uint64_t(kPleConvLags - d) * rb), sc.ple_gn.view(), uint64_t(d) * rb));
            PleConvArgs cr = ca;
            cr.gn = sc.ple_gn.view(uint64_t(r) * rb); cr.g = sc.ple_g.view(uint64_t(r) * rb); cr.x = sc.X.view(uint64_t(r) * rb);
            cr.ring_in = tree.ple_ring.view(); cr.ring_out = tree.ple_junk.view(); cr.rows = 1u;
            Q4_TRY(k.ple_conv(*stream, cr));
        }
        return Status::Ok();
    }

    struct SiblingProj {
        const DenseWeight* wt = nullptr;
        BufferView         y{};
        uint32_t           n = 0;
    };

    // True iff x_in [rows, D] may be quantised ONCE to FP8 and shared by all sibling projections `ws`: every sibling is
    // FP8_PerRow / NVFP4_G16 and every one of them is on its tensor-core path for this pass (FP8: rows >= kMmaMinRows and
    // tc_fp8_enabled(); NVFP4: rows >= kDenseW4A8MinRows and dense_w4a8_enabled()). `prequantized_x` is only a hint to the
    // tensor-core kernels; an exact-GEMV fallback always reads the BF16 `x`, so a declined sibling stays correct.
    bool siblings_prequant_ok(bool tc, uint32_t rows, const DenseWeight* const* ws, size_t nw) const {
        if (!tc || !sc.m_fp8_x.valid() || !sc.m_fp8_xs.valid() || sc.m_fp8_x.size < uint64_t(rows) * D ||
            sc.m_fp8_xs.size < uint64_t(rows) * 4u) {
            return false;
        }
        for (size_t i = 0; i < nw; ++i) {
            const DenseWeight* wt = ws[i];
            if (wt->is_nvfp4()) {
                if (rows < nvfp4::kDenseW4A8MinRows || !nvfp4::dense_w4a8_enabled()) return false;
            } else if (wt->is_fp8_row()) {
                if (rows < fp8row::kMmaMinRows || !fp8row::tc_fp8_enabled()) return false;
            } else {
                return false;
            }
        }
        return true;
    }

    // Shared FP8 x_in prequant decision of ONE sibling group (encode_siblings and encode_mtp_layer_kv_only decide it
    // identically). v23: siblings that will try W4A4 (w4a4_ok) quantise NVFP4 activations into m_w4a4_ws instead, so
    // the shared FP8 quantisation only pays off for >= 2 REMAINING siblings, all on their FP8 / W4A8 tensor-core paths.
    // With no W4A4-eligible sibling this is exactly the pre-v23 rule (every group here has 2 or 4 siblings). A W4A4
    // sibling that is declined by the kernel stays correct either way (prequantized_x is only a hint; x_in is intact).
    // *n_w4a4 (optional) = number of W4A4-eligible siblings.
    bool siblings_fp8_prequant_ok(bool tc, uint32_t rows, std::initializer_list<SiblingProj> projs,
                                  size_t* n_w4a4 = nullptr) const {
        const DenseWeight* rest[nvfp4::kNvfp4MultiMaxProj]{};
        size_t nr = 0, nw4 = 0;
        bool   fits = true;
        for (const SiblingProj& sp : projs) {
            if (w4a4_ok(*sp.wt, rows, sp.n, D, /*out_f32=*/false, tc)) {
                ++nw4;
            } else if (nr < nvfp4::kNvfp4MultiMaxProj) {
                rest[nr++] = sp.wt;
            } else {
                fits = false;
            }
        }
        if (n_w4a4 != nullptr) *n_w4a4 = nw4;
        return fits && nr >= 2u && siblings_prequant_ok(tc, rows, rest, nr);
    }

    static bool smalln_pair_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V09_SMALLN_PAIR"); }
    static bool multi_gemv_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V09_MULTI_GEMV"); }
    static bool commit_graph_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V09_COMMIT_GRAPH"); }
    static bool async_commit_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V09_ASYNC_COMMIT"); }
    static bool batch_multi_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V10_BATCH_MULTI"); }
    static bool attn_multi_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V11_ATTN_MULTI"); }
    // v0.12: lossless HeadScreen for the greedy first token of a prompt (final Prompt pass, Head::Last, 1 row) instead of
    // the full BF16 lm_head GEMV + sampler. Read per pass (Prompt passes are never graph-captured).
    static bool prompt_head_screen_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V12_PROMPT_HEADSCREEN"); }
    static bool interleave_enabled() noexcept {
        return qw4_env_flag_set("STATOR_V10_INTERLEAVE") && !qw4_env_flag_set("STATOR_NO_V10_INTERLEAVE");
    }

    // Shared sibling-projection dispatcher (GDN qkv+z, Attn q+k+v+idx_qk) for both eager/graph passes and decode_batch.
    Status encode_siblings(uint32_t rows, bool tc, bool allow_multi, bool allow_nvfp4_multi,
                           std::initializer_list<SiblingProj> projs) {
        if (!allow_multi) {
            W4a4Group w4g{}; // v23: shared x_in => one W4A4 activation quantisation for the group
            for (const SiblingProj& sp : projs) {
                Q4_TRY(gemv(sc.x_in.view(), *sp.wt, sp.y, rows, sp.n, D, false, false, tc, false, false, &w4g));
            }
            return Status::Ok();
        }
        bool all_nvfp4 = true;
        for (const SiblingProj& sp : projs) all_nvfp4 = all_nvfp4 && sp.wt->is_nvfp4();
        bool   prequant_x = false;
        size_t n_w4a4     = 0;
        if (siblings_fp8_prequant_ok(tc, rows, projs, &n_w4a4)) {
            Q4_TRY(fp8row::quantize_bf16_to_fp8_row(*stream, sc.x_in.view(), sc.m_fp8_x.view(), sc.m_fp8_xs.view(),
                                                    rows, D));
            prequant_x = true;
        }
        // The exact multi-GEMV branches below never run while any sibling is W4A4-eligible (n_w4a4 == 0 keeps every
        // pre-v23 decision unchanged; W4A4 needs rows >= 512, so batch decode / verify never get here with n_w4a4 > 0).
        if (allow_nvfp4_multi && n_w4a4 == 0u && !prequant_x && all_nvfp4 && multi_gemv_enabled() &&
            nvfp4::vec16_enabled() && (D % nvfp4::kNvfp4KAlign) == 0u && (sc.x_in.view().dev_addr % 4u) == 0u &&
            projs.size() >= 1u && projs.size() <= nvfp4::kNvfp4MultiMaxProj) {
            nvfp4::Nvfp4MultiGemvArgs ma{};
            ma.x = sc.x_in.view(); ma.rows = rows; ma.k = D;
            for (const SiblingProj& sp : projs) {
                ma.add(sp.wt->w, sp.wt->s_block, sp.wt->s_tensor, sp.y, sp.n);
            }
            return nvfp4::nvfp4_gemv_multi_exact(*stream, ma);
        }
        // v0.11 mixed-quant partition (full attention: NVFP4 {q, k, v} + FP8_PerRow idx_qk): the >= 2 NVFP4 siblings
        // share ONE nvfp4_gemv_multi_exact launch (one x_in read), the rest go through gemv(). Taken only where every
        // NVFP4 sibling's standalone gemv() would run nvfp4_gemv_exact (no W4A8: !(tc && rows >= 32), no prequant_x),
        // so each output is BITWISE identical to the per-sibling loop below. Rollback: STATOR_NO_V11_ATTN_MULTI=1.
        if (allow_nvfp4_multi && !prequant_x && !all_nvfp4 && attn_multi_enabled() && multi_gemv_enabled() &&
            nvfp4::vec16_enabled() && !(tc && rows >= nvfp4::kDenseW4A8MinRows) &&
            (D % nvfp4::kNvfp4KAlign) == 0u && (sc.x_in.view().dev_addr % 4u) == 0u) {
            size_t n_nv = 0;
            for (const SiblingProj& sp : projs) n_nv += sp.wt->is_nvfp4() ? 1u : 0u;
            if (n_nv >= 2u && n_nv <= nvfp4::kNvfp4MultiMaxProj) {
                nvfp4::Nvfp4MultiGemvArgs ma{};
                ma.x = sc.x_in.view(); ma.rows = rows; ma.k = D;
                for (const SiblingProj& sp : projs) {
                    if (sp.wt->is_nvfp4()) ma.add(sp.wt->w, sp.wt->s_block, sp.wt->s_tensor, sp.y, sp.n);
                }
                Q4_TRY(nvfp4::nvfp4_gemv_multi_exact(*stream, ma));
                for (const SiblingProj& sp : projs) {
                    if (!sp.wt->is_nvfp4()) {
                        Q4_TRY(gemv(sc.x_in.view(), *sp.wt, sp.y, rows, sp.n, D, false, false, tc, false));
                    }
                }
                return Status::Ok();
            }
        }
        // v23: every sibling reads the same untouched x_in [rows, D] => ONE W4A4 activation quantisation per group.
        W4a4Group w4g{};
        for (const SiblingProj& sp : projs) {
            Q4_TRY(gemv(sc.x_in.view(), *sp.wt, sp.y, rows, sp.n, D, false, false, tc, prequant_x, false, &w4g));
        }
        return Status::Ok();
    }
    static constexpr uint8_t kCommitVerifyStepKind = 4u;
    static_assert(kCommitVerifyStepKind != kBatchDecodeStepKind,
                  "commit_verify GraphKey::step_kind must not collide with batch_decode");
    static_assert(kCommitVerifyStepKind > 2u,
                  "commit_verify GraphKey::step_kind must not collide with decode/verify/draft");
    static_assert(kDFlashHeadStepKind != kCommitVerifyStepKind,
                  "DFlash2 head GraphKey::step_kind must not collide with commit_verify");

    Status encode_gdn_ba(uint32_t rows, const GdnWeights& G, uint32_t Hv, bool tc) {
        if (tc && rows >= 32u && !qw4_env_flag_set("STATOR_NO_V16_GDN_BA_TC") && (Hv % 16u) == 0u &&
            (D % 16u) == 0u) {
            Bf16GemvArgs gb{};
            gb.x = sc.x_in.view(); gb.w = G.b; gb.y = sc.gb.view(); gb.rows = rows; gb.n = Hv; gb.k = D;
            Bf16GemvArgs ga = gb;
            ga.w = G.a; ga.y = sc.ga.view();
            Status eb, ea;
            const bool hb = prefill::prefill_bf16_gemm(*stream, gb, &eb);
            if (!eb.ok()) return eb;
            if (hb) {
                const bool ha = prefill::prefill_bf16_gemm(*stream, ga, &ea);
                if (!ea.ok()) return ea;
                if (ha) return Status::Ok();
            }
        }
        if (!tc && smalln_pair_enabled() && rows <= QW4_MAX_ROWS && D >= 1024u && (D % 8u) == 0u &&
            Hv >= 1u && Hv <= 512u && (sc.x_in.view().dev_addr % 16u) == 0u &&
            (G.b.dev_addr % 16u) == 0u && (G.a.dev_addr % 16u) == 0u) {
            Bf16GemvPairArgs pa{};
            pa.x = sc.x_in.view(); pa.w0 = G.b; pa.w1 = G.a; pa.y0 = sc.gb.view(); pa.y1 = sc.ga.view();
            pa.rows = rows; pa.n0 = Hv; pa.n1 = Hv; pa.k = D;
            return k.bf16_gemv_pair(*stream, pa);
        }
        Q4_TRY(gemv(sc.x_in.view(), G.b, sc.gb.view(), rows, Hv, D, false, false, tc));
        return gemv(sc.x_in.view(), G.a, sc.ga.view(), rows, Hv, D, false, false, tc);
    }

    template <bool TP>
    Status encode_gdn(const PassReq& p, const LayerWeights& L) {
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim(), rows = p.rows;
        const GdnWeights& G = L.gdn;
        const bool verify = p.mode == Mode::Verify;
        const bool tc = p.mode == Mode::Prompt;
        Q4_TRY(encode_siblings(rows, tc, /*allow_multi=*/true, /*allow_nvfp4_multi=*/!tc,
                               {{&G.qkv, sc.mixed.view(), C}, {&G.z, sc.z.view(), Hv * 128u}}));
        Q4_TRY(encode_gdn_ba(rows, G, Hv, tc));
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        Qwen4SlotState& st = *p.st;
        const bool tree_v = verify && p.tree != nullptr; // v23: every tree node gets a tape row (rows <= kGdnTapeRows)
        const BufferView tape =
            verify ? st.gdn_tape.slice(uint64_t(L.sub) * kGdnTapeRows * trb, uint64_t(tree_v ? rows : rows - 1u) * trb)
                   : BufferView{};
        if (tree_v) return encode_gdn_tree<TP>(p, L, tape, trb);
        GdnConvArgs ca{};
        ca.mixed = sc.mixed.view(); ca.state_in = st.gdn_conv[st.conv_cur].slice(L.sub * cs, cs); ca.w = G.conv;
        ca.y = sc.conv_out.view(); ca.state_out = st.gdn_conv[st.conv_cur ^ 1u].slice(L.sub * cs, cs);
        ca.rows = rows; ca.channels = C;
        if (verify && rows > 1) {
            ca.write_tape = true; ca.tape = tape; ca.tape_row_bytes = trb; ca.tape_mixed_off = gdn_tape_mixed_off(Hk, Hv);
        }
        GdnGatesArgs gg{};
        gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
        gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = rows; gg.hv = Hv;
        Q4_TRY(k.gdn_conv(*stream, ca));
        Q4_TRY(k.gdn_gates(*stream, gg));
        const BufferView S = st.gdn_state[st.gdn_cur].slice(L.sub * ss, ss);
        bool gdn_norm_done = false;
        bool g_prequant_x  = false;
        if (p.mode == Mode::Prompt) {
            const bool do_mid = (p.mid_snap_rows >= kGdnConvLags && p.mid_snap_rows < rows && mid_snap.ready);
            if (do_mid) {
                // Exact post-floor64(P) GDN conv ring: last 3 rows of sc.mixed before mid_snap_rows.
                Q4_TRY(stream->copy_d2d_async(
                    mid_snap.gdn_conv.view(L.sub * cs, cs),
                    sc.mixed.view(uint64_t(p.mid_snap_rows - kGdnConvLags) * C * 2u, cs), cs));
            }
            auto run_gdn_range = [&](uint32_t begin_o, uint32_t end_o) -> Status {
                for (uint32_t o = begin_o; o < end_o; o += kGdnChunkCallTokens) {
                    const uint32_t n = std::min(kGdnChunkCallTokens, end_o - o);
                    GdnChunkArgs ch{};
                    ch.qkv = sc.conv_out.view(uint64_t(o) * C * 2); ch.beta = sc.beta.view(uint64_t(o) * Hv * 4);
                    ch.g = sc.g.view(uint64_t(o) * Hv * 4); ch.work = sc.work.view(); ch.state_in = S; ch.state_out = S;
                    ch.out = sc.gout.view(uint64_t(o) * Hv * 128u * 2); ch.tokens = n; ch.hv = Hv; ch.hk = Hk;
                    Status pe;
                    if (!prefill::prefill_gdn_chunk(*stream, ch, &pe)) {
                        if (!pe.ok()) return pe;
                        Q4_TRY(k.gdn_chunk(*stream, ch));
                    }
                }
                return Status::Ok();
            };
            if (do_mid) {
                Q4_TRY(run_gdn_range(0u, p.mid_snap_rows));
                Q4_TRY(stream->copy_d2d_async(mid_snap.gdn_state.view(L.sub * ss, ss), S, ss));
                Q4_TRY(run_gdn_range(p.mid_snap_rows, rows));
            } else {
                Q4_TRY(run_gdn_range(0u, rows));
            }
            const uint32_t gk = Hv * 128u;
            // v23: when G.out will try W4A4 (HcDropY from the BF16 gnorm), skip the fused FP8 norm-quant: with
            // y_discard it never writes sc.gnorm. The BF16 norm below then feeds W4A4, or W4A8 / exact if declined.
            const bool g_tc_ready =
                !w4a4_ok(G.out, rows, D, gk, /*out_f32=*/false, tc) &&
                rows >= nvfp4::kDenseW4A8MinRows && fp8row::tc_fp8_enabled() &&
                (G.out.is_fp8_row() ||
                 (G.out.is_nvfp4() && nvfp4::dense_w4a8_enabled() &&
                  (G.out.fp8_w.valid() || (sc.m_nvfp4_wfp8.valid() && sc.m_nvfp4_wrs.valid()))));
            if (g_tc_ready && sc.m_fp8_x.valid() && sc.m_fp8_xs.valid() && sc.m_fp8_raw.valid() &&
                sc.m_fp8_x.size >= uint64_t(rows) * gk && sc.m_fp8_xs.size >= uint64_t(rows) * 4u) {
                fp8row::GdnNormQuantArgs nq{};
                nq.x = sc.gout.view(); nq.z = sc.z.view(); nq.w = G.norm; nq.y = sc.gnorm.view();
                nq.x_fp8 = sc.m_fp8_x.view(); nq.x_scale = sc.m_fp8_xs.view();
                nq.rows = rows; nq.heads = Hv; nq.dim = 128u; nq.eps = GatedNormArgs{}.eps;
                nq.y_discard = true;
                Status nqe;
                if (fp8row::gdn_rmsnorm_gated_fp8_v21(*stream, nq, &nqe)) {
                    gdn_norm_done = true;
                    g_prequant_x  = true;
                } else if (!nqe.ok()) {
                    return nqe;
                }
            }
        } else {
            fp8row::GdnRecurrentNormArgs rn{};
            rn.qkv = sc.conv_out.view(); rn.beta = sc.beta.view(); rn.g = sc.g.view(); rn.state_in = S;
            rn.state_out = verify ? st.gdn_state[st.gdn_cur ^ 1u].slice(L.sub * ss, ss) : S;
            rn.z = sc.z.view(); rn.norm_w = G.norm; rn.norm_out = sc.gnorm.view();
            rn.rows = rows; rn.hv = Hv; rn.hk = Hk; rn.norm_eps = GatedNormArgs{}.eps;
            rn.write_raw_out = false;
            if (verify && rows > 1u) {
                rn.write_tape = true; rn.tape = tape; rn.tape_row_bytes = trb;
            }
            Status rne;
            if (fp8row::gdn_recurrent_norm_v21(*stream, rn, &rne)) {
                gdn_norm_done = true;
            } else {
                if (!rne.ok()) return rne;
                GdnRecurrentArgs ra{};
                ra.qkv = sc.conv_out.view(); ra.beta = sc.beta.view(); ra.g = sc.g.view(); ra.state_in = S;
                // Verify never overwrites the committed half: the working state lands in the spare half (flip-or-replay).
                ra.state_out = verify ? st.gdn_state[st.gdn_cur ^ 1u].slice(L.sub * ss, ss) : S;
                ra.out = sc.gout.view(); ra.rows = rows; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
                if (verify && rows > 1u) {
                    ra.write_tape = true; ra.tape = tape; ra.tape_row_bytes = trb;
                }
                Q4_TRY(k.gdn_recurrent(*stream, ra));
            }
        }
        if (!gdn_norm_done) {
            GatedNormArgs gn{};
            gn.x = sc.gout.view(); gn.z = sc.z.view(); gn.w = G.norm; gn.y = sc.gnorm.view(); gn.rows = rows;
            gn.heads = Hv; gn.dim = 128;
            bool norm_done = false;
            if (tc && rows >= 16u) {
                Status pe;
                norm_done = prefill::prefill_rmsnorm_gated(*stream, gn, &pe);
                if (!norm_done && !pe.ok()) return pe;
            }
            if (!norm_done) {
                Q4_TRY(k.rmsnorm_gated(*stream, gn));
            }
        }
        // sc.y is never read after this HcWrite projection: Prompt (tc) lets the FP8 epilogue drop its store (v0.20).
        // TP = 2: partial y (K split over the v heads) -> AllReduce -> HcWrite.
        return out_proj<TP>(sc.gnorm.view(), G.out, rows, Hv * 128u, tc, /*prequantized_x=*/g_prequant_x,
                            /*y_discard=*/tc);
    }

    // v23 tree verify GDN body (after the shared qkv / z / a / b projections of encode_gdn): path-aware conv (no state
    // write; mixed rows -> tape) + gates + DFS tree recurrence (ping read-only, pong <- post-state of plan.keep_node,
    // per-node tape for the commit replay) + the unfused RMSNormGated (0-bit == the fused v21 kernel) + out projection.
    // Row r is 0-bit identical to sequential R = 1 decode along its root-to-r chain.
    template <bool TP>
    Status encode_gdn_tree(const PassReq& p, const LayerWeights& L, const BufferView& tape, uint32_t trb) {
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim(), rows = p.rows;
        const GdnWeights& G = L.gdn;
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        Qwen4SlotState& st = *p.st;
        TreeGdnConvArgs ca{};
        ca.plan = p.tree_plan; ca.mixed = sc.mixed.view(); ca.state_in = st.gdn_conv[st.conv_cur].slice(L.sub * cs, cs);
        ca.w = G.conv; ca.y = sc.conv_out.view(); ca.tape = tape; ca.rows = rows; ca.channels = C;
        ca.write_tape = true; ca.tape_row_bytes = trb; ca.tape_mixed_off = gdn_tape_mixed_off(Hk, Hv);
        Q4_TRY(dispatch_gdn_tree_conv(*stream, ca));
        GdnGatesArgs gg{};
        gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
        gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = rows; gg.hv = Hv;
        Q4_TRY(k.gdn_gates(*stream, gg));
        TreeGdnArgs ra{};
        ra.plan = p.tree_plan; ra.qkv = sc.conv_out.view(); ra.beta = sc.beta.view(); ra.g = sc.g.view();
        ra.state_base = st.gdn_state[st.gdn_cur].slice(L.sub * ss, ss);
        ra.state_out = st.gdn_state[st.gdn_cur ^ 1u].slice(L.sub * ss, ss);
        ra.scratch0 = tree.gdn_s0.view(); ra.scratch1 = tree.gdn_s1.view(); ra.out = sc.gout.view(); ra.tape = tape;
        ra.rows = rows; ra.hv = Hv; ra.hk = Hk; ra.write_out = true; ra.write_tape = true; ra.tape_row_bytes = trb;
        Q4_TRY(dispatch_gdn_tree_recurrent(*stream, ra));
        GatedNormArgs gn{};
        gn.x = sc.gout.view(); gn.z = sc.z.view(); gn.w = G.norm; gn.y = sc.gnorm.view(); gn.rows = rows;
        gn.heads = Hv; gn.dim = 128;
        Q4_TRY(k.rmsnorm_gated(*stream, gn));
        return out_proj<TP>(sc.gnorm.view(), G.out, rows, Hv * 128u, /*allow_tc=*/false, false, /*y_discard=*/false);
    }

    // v23 tree verify attention (encode_attn after q / k / v / indexer projections, norms, compress, RoPE at the
    // per-row tree positions and the R-row kv_append at pool rows pos0 + r). Dense regime: qw4_qsa_tree_attn_exact maps
    // every logical position >= pos0 to the row of its ancestor. Sparse regime: per-row QSA selections -- the chain rows
    // (row order == logical order) take the R-row score / top-k; each leaf r (logical t = pos0 + depth[r]) is scored
    // alone, and when t closes an indexer group (t % 4 == 3) that group's pooled key is temporarily recompressed from
    // the leaf's own history (committed tail + its chain ancestors + row r) and restored afterwards, so every row sees
    // exactly the keys of sequential R = 1 decode along its chain.
    Status encode_attn_tree(const PassReq& p, const LayerWeights& L, const BufferView& k_rows, const BufferView& tail,
                            const FullLayerKVViews& kv) {
        const uint32_t Hq = mc.num_heads, Hk = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t rows = p.rows, f = L.sub, bg = mc.budget_groups(), qk_w = (ih + 1u) * 128u;
        const AttnWeights& A = L.attn;
        Qwen4SlotState& st = *p.st;
        const bool sparse = (p.pos0 + rows) / kQsaRatio > bg;
        if (sparse) {
            const uint32_t nc = p.tree_chain;
            QsaScoreArgs qs{};
            qs.q = sc.qi.view(); qs.pool = st.qsa_keys[f]; qs.scores = sc.scores.view(); qs.rows = nc; qs.pos0 = p.pos0;
            qs.n_heads = ih; qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u; qs.score_stride = Gcap;
            Q4_TRY(k.qsa_score(*stream, qs));
            QsaTopkArgs tk{};
            tk.scores = sc.scores.view(); tk.sel = sc.sel.view(); tk.sel_count = sc.sel_count.view();
            tk.rows = nc; tk.pos0 = p.pos0; tk.budget_groups = bg; tk.score_stride = Gcap; tk.sel_stride = bg;
            Q4_TRY(k.qsa_topk(*stream, tk));
            const uint64_t gbytes = uint64_t(kQsaDim) * 2u;
            for (uint32_t r = nc; r < rows; ++r) {
                const uint32_t d = p.tree->depth[r];
                const uint32_t t = p.pos0 + d;
                const bool     own_group = (t % kQsaRatio) == kQsaRatio - 1u;
                const uint64_t g = t / kQsaRatio;
                if (own_group) {
                    Q4_TRY(stream->copy_d2d_async(tree.qsa_save.view(), st.qsa_keys[f].slice(g * gbytes, gbytes), gbytes));
                    Q4_TRY(stream->copy_d2d_async(tree.qsa_tail.view(), tail, uint64_t(kQsaRatio) * gbytes));
                    QsaTailCommitArgs tca{};
                    tca.k_rows = k_rows; tca.tail = tree.qsa_tail.view(); tca.pos0 = p.pos0; tca.accepted = d;
                    tca.k_stride = qk_w;
                    Q4_TRY(k.qsa_tail_commit(*stream, tca));
                    QsaCompressArgs qc{};
                    qc.k_rows = k_rows.slice(uint64_t(r) * qk_w * 2u, k_rows.size - uint64_t(r) * qk_w * 2u);
                    qc.tail = tree.qsa_tail.view(); qc.w_norm = A.idx_k_norm; qc.inv_freq = sc.inv_freq.view();
                    qc.pool = st.qsa_keys[f]; qc.pos0 = t; qc.rows = 1u; qc.k_stride = qk_w;
                    Q4_TRY(k.qsa_compress(*stream, qc));
                }
                QsaScoreArgs ql = qs;
                ql.q = sc.qi.view(uint64_t(r) * ih * 128u * 2u); ql.scores = sc.scores.view(uint64_t(r) * Gcap * 4u);
                ql.rows = 1u; ql.pos0 = t;
                Q4_TRY(k.qsa_score(*stream, ql));
                QsaTopkArgs tl = tk;
                tl.scores = ql.scores; tl.sel = sc.sel.view(uint64_t(r) * bg * 4u);
                tl.sel_count = sc.sel_count.view(uint64_t(r) * 4u); tl.rows = 1u; tl.pos0 = t;
                Q4_TRY(k.qsa_topk(*stream, tl));
                if (own_group) {
                    Q4_TRY(stream->copy_d2d_async(st.qsa_keys[f].slice(g * gbytes, gbytes), tree.qsa_save.view(), gbytes));
                }
            }
        }
        TreeAttnArgs ta{};
        ta.plan = p.tree_plan; ta.q = sc.q.view(); ta.gate = sc.qg.view(uint64_t(hd) * 2u);
        ta.k_pool = kv.kv_cache_k; ta.v_pool = kv.kv_cache_v; ta.page_table = p.kv->full_page_table_gpu;
        ta.sel = sc.sel.view(); ta.sel_count = sc.sel_count.view(); ta.out = sc.attn_out.view();
        ta.rows = rows; ta.kv_len = p.pos0; ta.heads = Hq; ta.hk = Hk; ta.head_dim = hd; ta.page_tokens = pt;
        ta.q_row_stride = Hq * hd; ta.q_head_stride = hd; ta.g_row_stride = 2u * Hq * hd; ta.g_head_stride = 2u * hd;
        ta.o_row_stride = Hq * hd; ta.o_head_stride = hd; ta.sparse = sparse; ta.sel_stride = bg;
        // The R = 1 decode this must match: the captured graph runs qw4_attn_decode_ctrl{,_vec256,_v2} (== Auto), the
        // eager rollback (--no-cuda-graphs / STATOR_NO_V02_GRAPHS) qw4_attn_decode (== Streams8).
        ta.variant = graphs_on() ? TreeAttnVariant::Auto : TreeAttnVariant::Streams8;
        return dispatch_qsa_tree_attn(*stream, ta);
    }

    template <bool TP>
    Status encode_attn(const PassReq& p, const LayerWeights& L, const Qw4StepCtrl* d_ctrl = nullptr) {
        const uint32_t Hq = mc.num_heads, Hk = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t rows = p.rows, f = L.sub, bg = mc.budget_groups();
        const AttnWeights& A = L.attn;
        const uint32_t qk_w = (ih + 1u) * 128u;
        const bool verify = p.mode == Mode::Verify;
        const bool tc = p.mode == Mode::Prompt;
        // Verify keeps each layer's raw indexer k rows for the deferred (accepted-count) tail commit.
        const BufferView qkbuf = verify ? sc.qk_keep.view(uint64_t(f) * kRowsPerStepMax * qk_w * 2u) : sc.qk.view();
        Q4_TRY(encode_siblings(rows, tc, /*allow_multi=*/true, /*allow_nvfp4_multi=*/!tc,
                               {{&A.q, sc.qg.view(), 2u * Hq * hd},
                                {&A.k, sc.kk.view(), Hk * hd},
                                {&A.v, sc.v.view(), Hk * hd},
                                {&A.idx_qk, qkbuf, qk_w}}));
        RmsNormArgs nq{};
        nq.x = sc.qg.view(); nq.w = A.q_norm; nq.y = sc.q.view(); nq.rows = rows; nq.n_seg = Hq; nq.seg_len = hd;
        nq.x_seg_stride = 2u * hd; nq.x_row_stride = 2u * Hq * hd;
        Q4_TRY(k.rmsnorm(*stream, nq));
        RmsNormArgs nk{};
        nk.x = sc.kk.view(); nk.w = A.k_norm; nk.y = sc.kn.view(); nk.rows = rows; nk.n_seg = Hk; nk.seg_len = hd;
        Q4_TRY(k.rmsnorm(*stream, nk));
        RmsNormArgs ni{};
        ni.x = qkbuf; ni.w = A.idx_q_norm; ni.y = sc.qi.view(); ni.rows = rows; ni.n_seg = ih;
        ni.seg_len = 128; ni.x_row_stride = qk_w;
        Q4_TRY(k.rmsnorm(*stream, ni));
        Qwen4SlotState& st = *p.st;
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2;
        const BufferView tail = p.tail_override.valid() ? p.tail_override : st.qsa_tail.slice(f * tail_bytes, tail_bytes);
        const BufferView k_rows = qkbuf.slice(uint64_t(ih) * 128u * 2u, qkbuf.size - uint64_t(ih) * 128u * 2u);
        QsaCompressArgs qc{};
        qc.k_rows = k_rows; qc.tail = tail; qc.w_norm = A.idx_k_norm; qc.inv_freq = sc.inv_freq.view();
        qc.pool = st.qsa_keys[f]; qc.pos0 = p.pos0; qc.rows = rows; qc.k_stride = qk_w;
        Q4_TRY(d_ctrl ? qw4_qsa_compress_ctrl(*stream, d_ctrl, qc) : k.qsa_compress(*stream, qc));
        RopeArgs ro{};
        ro.positions = p.pos; ro.inv_freq = sc.inv_freq.view(); ro.rows = rows; ro.pos_stride = p.pos_stride;
        ro.sec_h = mc.mrope_section[1]; ro.sec_w = mc.mrope_section[2];
        ro.x = sc.q.view(); ro.y = ro.x; ro.heads = Hq; ro.head_dim = hd;
        Q4_TRY(d_ctrl ? qw4_rope64_ctrl(*stream, d_ctrl, ro) : k.rope64(*stream, ro));
        ro.x = sc.kn.view(); ro.y = ro.x; ro.heads = Hk; ro.head_dim = hd;
        Q4_TRY(d_ctrl ? qw4_rope64_ctrl(*stream, d_ctrl, ro) : k.rope64(*stream, ro));
        ro.x = sc.qi.view(); ro.y = ro.x; ro.heads = ih; ro.head_dim = 128;
        Q4_TRY(d_ctrl ? qw4_rope64_ctrl(*stream, d_ctrl, ro) : k.rope64(*stream, ro));
        if (p.krow_keep.valid()) {
            // MTP draft row: keep the raw indexer k row (1 row) for the accepted-count tail commit after verification.
            Q4_TRY(stream->copy_d2d_async(p.krow_keep, k_rows, uint64_t(kQsaDim) * 2u));
        }
        if (!verify) {
            if (p.mode == Mode::Prompt && p.mid_snap_rows > 0u && p.mid_snap_rows <= rows && mid_snap.ready) {
                QsaTailCommitArgs tcm{};
                tcm.k_rows = k_rows; tcm.tail = mid_snap.qsa_tail.view(f * tail_bytes, tail_bytes);
                tcm.pos0 = p.pos0; tcm.accepted = p.mid_snap_rows; tcm.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit(*stream, tcm));
            }
            QsaTailCommitArgs tca{};
            tca.k_rows = k_rows; tca.tail = tail; tca.pos0 = p.pos0; tca.accepted = rows; tca.k_stride = qk_w;
            Q4_TRY(d_ctrl ? qw4_qsa_tail_commit_ctrl(*stream, d_ctrl, tca) : k.qsa_tail_commit(*stream, tca));
        }
        const FullLayerKVViews& kv = kvv[f];
        KvAppendArgs ka{};
        ka.k = sc.kn.view(); ka.v = sc.v.view(); ka.page_table = p.kv->full_page_table_gpu;
        ka.k_pool = kv.kv_cache_k; ka.v_pool = kv.kv_cache_v; ka.rows = rows; ka.pos0 = p.pos0; ka.hk = Hk;
        ka.head_dim = hd; ka.page_tokens = pt;
        Q4_TRY(d_ctrl ? qw4_kv_append_ctrl(*stream, d_ctrl, ka) : k.kv_append(*stream, ka));
        if (verify && p.tree != nullptr) {
            Q4_TRY(encode_attn_tree(p, L, k_rows, tail, kv));
            return out_proj<TP>(sc.attn_out.view(), A.o, rows, Hq * hd, tc, /*prequantized_x=*/false,
                                /*y_discard=*/tc);
        }

        AttnArgs aa{};
        aa.k_pool = kv.kv_cache_k; aa.v_pool = kv.kv_cache_v; aa.page_table = p.kv->full_page_table_gpu;
        aa.heads = Hq; aa.hk = Hk; aa.head_dim = hd; aa.page_tokens = pt;
        aa.q_row_stride = Hq * hd; aa.q_head_stride = hd; aa.g_row_stride = 2u * Hq * hd; aa.g_head_stride = 2u * hd;
        aa.o_row_stride = Hq * hd; aa.o_head_stride = hd; aa.sel_stride = bg;
        if (d_ctrl != nullptr) {
            QsaScoreArgs qs{};
            qs.q = sc.qi.view(); qs.pool = st.qsa_keys[f]; qs.scores = sc.scores.view();
            qs.rows = rows; qs.pos0 = p.pos0; qs.n_heads = ih;
            qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u; qs.score_stride = Gcap;
            Q4_TRY(qw4_qsa_score_ctrl(*stream, d_ctrl, qs));
            QsaTopkArgs tk{};
            tk.scores = sc.scores.view(); tk.sel = sc.sel.view(); tk.sel_count = sc.sel_count.view();
            tk.rows = rows; tk.pos0 = p.pos0; tk.budget_groups = bg; tk.score_stride = Gcap; tk.sel_stride = bg;
            Q4_TRY(qw4_qsa_topk_ctrl(*stream, d_ctrl, tk));
            aa.q = sc.q.view(); aa.gate = sc.qg.view(uint64_t(hd) * 2u); aa.out = sc.attn_out.view();
            aa.sel = sc.sel.view(); aa.sel_count = sc.sel_count.view();
            aa.rows = rows; aa.pos0 = p.pos0; aa.sparse = true;
            Q4_TRY(qw4_attn_decode_ctrl(*stream, d_ctrl, aa));
        } else {
            const bool     ref     = p.mode == Mode::Prompt;
            const uint32_t cg_last = (p.pos0 + rows) / kQsaRatio;
            if (cg_last <= bg) {
                // Dense regime for every row (cg(t) <= budget groups): plain causal attention.
                aa.q = sc.q.view(); aa.gate = sc.qg.view(uint64_t(hd) * 2u); aa.out = sc.attn_out.view();
                aa.rows = rows; aa.pos0 = p.pos0; aa.sparse = false;
                Status pe;
                if (!(ref && aa.rows >= prefill::kTcMinRows && prefill::prefill_qsa_attn(*stream, aa, &pe))) {
                    if (ref && !pe.ok()) return pe;
                    Q4_TRY(ref ? k.attn_ref(*stream, aa) : k.attn_decode(*stream, aa));
                }
                if (p.decisions != nullptr && f < p.decisions->qsa_count.size()) {
                    p.decisions->qsa_count[f].insert(p.decisions->qsa_count[f].end(), rows, UINT32_MAX);
                    p.decisions->qsa_sel[f].insert(p.decisions->qsa_sel[f].end(), size_t(rows) * bg, -1);
                }
            } else {
                const uint32_t dense_end_pos = bg * kQsaRatio;
                const uint32_t dense_rows =
                    (p.pos0 < dense_end_pos) ? std::min<uint32_t>(rows, dense_end_pos - p.pos0) : 0u;
                if (dense_rows > 0u) {
                    aa.q = sc.q.view(); aa.gate = sc.qg.view(uint64_t(hd) * 2u); aa.out = sc.attn_out.view();
                    aa.rows = dense_rows; aa.pos0 = p.pos0; aa.sparse = false;
                    Status pe;
                    if (!(ref && aa.rows >= prefill::kTcMinRows && prefill::prefill_qsa_attn(*stream, aa, &pe))) {
                        if (ref && !pe.ok()) return pe;
                        Q4_TRY(ref ? k.attn_ref(*stream, aa) : k.attn_decode(*stream, aa));
                    }
                    if (p.decisions != nullptr && f < p.decisions->qsa_count.size()) {
                        p.decisions->qsa_count[f].insert(p.decisions->qsa_count[f].end(), dense_rows, UINT32_MAX);
                        p.decisions->qsa_sel[f].insert(p.decisions->qsa_sel[f].end(), size_t(dense_rows) * bg, -1);
                    }
                }
                // v0.17: 512-row QSA blocks (qsa_rows: scratch-capped); STATOR_NO_V17_QSA_ROW512=1 -> 64 (live).
                const uint32_t row_block = prefill::qsa_row512_enabled() ? qsa_rows : kQsaRowBlock;
                for (uint32_t r0 = dense_rows; r0 < rows; r0 += row_block) {
                    const uint32_t n = std::min(row_block, rows - r0);
                    QsaScoreArgs qs{};
                    qs.q = sc.qi.view(uint64_t(r0) * ih * 128u * 2u); qs.pool = st.qsa_keys[f];
                    qs.scores = sc.scores.view(); qs.rows = n; qs.pos0 = p.pos0 + r0; qs.n_heads = ih;
                    qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u;
                    Status qs_pe;
                    if (!(ref && prefill::prefill_qsa_score(*stream, qs, &qs_pe))) {
                        if (ref && !qs_pe.ok()) return qs_pe;
                        Q4_TRY(k.qsa_score(*stream, qs));
                    }
                    QsaTopkArgs tk{};
                    tk.scores = sc.scores.view(); tk.sel = sc.sel.view(); tk.sel_count = sc.sel_count.view();
                    tk.rows = n; tk.pos0 = p.pos0 + r0; tk.budget_groups = bg; tk.sel_stride = bg;
                    Status tk_pe;
                    if (!(ref && prefill::prefill_qsa_topk(*stream, tk, &tk_pe))) {
                        if (ref && !tk_pe.ok()) return tk_pe;
                        Q4_TRY(k.qsa_topk(*stream, tk));
                    }
                    if (p.decisions != nullptr && f < p.decisions->qsa_count.size()) {
                        std::vector<uint32_t> cnt(n);
                        std::vector<int32_t>  sel(size_t(n) * bg);
                        Q4_TRY(stream->copy_d2h_async(cnt.data(), sc.sel_count.view(), uint64_t(n) * 4u));
                        Q4_TRY(stream->copy_d2h_async(sel.data(), sc.sel.view(), uint64_t(n) * bg * 4u));
                        Q4_TRY(stream->synchronize());
                        p.decisions->qsa_count[f].insert(p.decisions->qsa_count[f].end(), cnt.begin(), cnt.end());
                        p.decisions->qsa_sel[f].insert(p.decisions->qsa_sel[f].end(), sel.begin(), sel.end());
                    }
                    aa.q = sc.q.view(uint64_t(r0) * Hq * hd * 2u);
                    aa.gate = sc.qg.view(uint64_t(r0) * 2u * Hq * hd * 2u + uint64_t(hd) * 2u);
                    aa.out = sc.attn_out.view(uint64_t(r0) * Hq * hd * 2u);
                    aa.sel = sc.sel.view(); aa.sel_count = sc.sel_count.view();
                    aa.rows = n; aa.pos0 = p.pos0 + r0; aa.sparse = true;
                    prefill::QsaUnionScratch usc{sc.qsa_ug.view(), sc.qsa_um.view(), sc.qsa_uc.view()};
                    Status pe;
                    if (!(ref && aa.rows >= prefill::kTcMinRows &&
                          prefill::prefill_qsa_attn(*stream, aa, &pe, &usc))) {
                        if (ref && !pe.ok()) return pe;
                        Q4_TRY(ref ? k.attn_ref(*stream, aa) : k.attn_decode(*stream, aa));
                    }
                }
            }
        }
        // sc.y is never read after this HcWrite projection: Prompt (tc) lets the FP8 epilogue drop its store (v0.20).
        // TP = 2: partial y (K split over this rank's query heads) -> AllReduce -> HcWrite.
        return out_proj<TP>(sc.attn_out.view(), A.o, rows, Hq * hd, tc, /*prequantized_x=*/false, /*y_discard=*/tc);
    }

    // Quantisation companions of a shared-expert projection for Nvfp4MoeLayerArgs: aux1 = FP8 row_scale | NVFP4 s_block,
    // aux2 = NVFP4 s_tensor; both empty for BF16.
    static BufferView dense_aux1(const DenseWeight& d) noexcept {
        return d.is_nvfp4() ? d.s_block : (d.is_fp8_row() ? d.row_scale : BufferView{});
    }
    static BufferView dense_aux2(const DenseWeight& d) noexcept { return d.is_nvfp4() ? d.s_tensor : BufferView{}; }

    static MoeExpertWeights to_kernel_experts(const ExpertStack& e) {
        MoeExpertWeights m{};
        m.w_gate = e.w_gate; m.s_gate = e.s_gate; m.w_up = e.w_up; m.s_up = e.s_up;
        m.w_down = e.w_down; m.s_down = e.s_down;
        m.n_experts = e.n_experts; m.d_model = e.d_model; m.d_ff = e.d_ff;
        return m;
    }

    // TP = 2: every rank runs the replicated router (identical x_in => identical route ids / weights) and its d_ff slice
    // of every selected expert plus its shared-expert slice; the combine writes the plain partial
    // out_r = rA(routed_r + rA(sigmoid(sh_gate_scalar . x)) * shared_r) (the scalar gate is computed redundantly from the
    // replicated weight and applied to this rank's shared partial only, so sum_r out_r == routed + g * shared), then ONE
    // AllReduce [rows, D] + HcWrite after all row blocks (hc_fuse / y_discard off).
    template <bool TP>
    Status encode_moe(const PassReq& p, const LayerWeights& L, uint32_t layer_idx) {
        const MoeWeights& Mw = L.moe;
        const bool        tc = (p.mode == Mode::Prompt || p.mode == Mode::BatchDecode);
        auto moe_done = [&]() -> Status {
            if constexpr (TP) {
                return tp_allreduce_hc_write(p.rows);
            } else {
                return Status::Ok();
            }
        };
        auto copy_router_decisions = [&](uint32_t n) -> Status {
            if (p.decisions != nullptr && layer_idx < p.decisions->router_ids.size()) {
                std::vector<int32_t> rids(size_t(n) * mc.top_k);
                Q4_TRY(stream->copy_d2h_async(rids.data(), sc.m_ids.view(), uint64_t(n) * mc.top_k * 4u));
                Q4_TRY(stream->synchronize());
                p.decisions->router_ids[layer_idx].insert(p.decisions->router_ids[layer_idx].end(),
                                                          rids.begin(), rids.end());
            }
            return Status::Ok();
        };
        if (Mw.experts.is_nvfp4) {
            auto fill_nvfp4 = [&](uint32_t r0, uint32_t n) {
                nvfp4::Nvfp4MoeLayerArgs a{};
                a.x = sc.x_in.view(uint64_t(r0) * D * 2u); a.w_router = Mw.router; a.experts = Mw.experts.nvfp4;
                a.w_sh_gate = Mw.sh_gate.w; a.w_sh_up = Mw.sh_up.w; a.w_sh_down = Mw.sh_down.w;
                a.w_sh_gate_scalar = Mw.sh_gate_scalar; a.shared_ff = mc.shared_inter;
                // Shared-expert quantisation (BF16 => None / empty aux): FP8_PerRow aux1 = row_scale; NVFP4_G16 aux1 = s_block,
                // aux2 = s_tensor. The FP8 / W4A8 scratch is the engine's dense scratch (the MoE pass runs after the
                // attention / GDN projections of the same layer, so it is free).
                a.sh_gate_quant = Mw.sh_gate.quant; a.sh_up_quant = Mw.sh_up.quant; a.sh_down_quant = Mw.sh_down.quant;
                a.sh_gate_aux1 = dense_aux1(Mw.sh_gate); a.sh_gate_aux2 = dense_aux2(Mw.sh_gate);
                a.sh_up_aux1 = dense_aux1(Mw.sh_up); a.sh_up_aux2 = dense_aux2(Mw.sh_up);
                a.sh_down_aux1 = dense_aux1(Mw.sh_down); a.sh_down_aux2 = dense_aux2(Mw.sh_down);
                a.sh_gate_fp8_w = Mw.sh_gate.fp8_w; a.sh_gate_fp8_scale = Mw.sh_gate.fp8_row_scale;
                a.sh_up_fp8_w   = Mw.sh_up.fp8_w;   a.sh_up_fp8_scale   = Mw.sh_up.fp8_row_scale;
                a.sh_down_fp8_w = Mw.sh_down.fp8_w; a.sh_down_fp8_scale = Mw.sh_down.fp8_row_scale;
                a.sh_x_fp8 = sc.m_fp8_x.view(); a.sh_x_scale = sc.m_fp8_xs.view(); a.sh_raw_f32 = sc.m_fp8_raw.view();
                a.sh_w_fp8 = sc.m_nvfp4_wfp8.view(); a.sh_w_row_scale = sc.m_nvfp4_wrs.view();
                a.logits = sc.m_logits.view(); a.ids = sc.m_ids.view(); a.weights = sc.m_w.view();
                a.probs = sc.m_probs.view(); a.union_ids = sc.m_union.view(); a.union_count = sc.m_ucount.view();
                a.h = sc.m_h.view(); a.y_experts = sc.m_ye.view(); a.sh_g = sc.m_shg.view(); a.sh_u = sc.m_shu.view();
                a.sh_h = sc.m_shh.view(); a.sh_out = sc.m_sho.view(); a.sh_gate = sc.m_shgate.view();
                a.out = sc.y.view(uint64_t(r0) * D * 2u); a.hc_x = sc.X.view(uint64_t(r0) * W * 2u);
                a.hc_inj = sc.inj.view(uint64_t(r0) * HC * 2u); a.rows = n; a.top_k = mc.top_k;
                a.hf_bitwise = false; a.hc_fuse = !TP; a.hc_count = HC; a.y_discard = !TP && tc;
                return a;
            };
            // Wave 12: only batched decode may use the opt-in lower minimum; short prompt tails keep the exact path.
            const uint32_t mma_min = p.mode == Mode::BatchDecode ? batch_moe_mma_min_rows : nvfp4::kMmaMinRows;
            if ((p.mode == Mode::Prompt || p.mode == Mode::BatchDecode) && p.rows >= mma_min) {
                nvfp4::Nvfp4MoeLayerArgs af = fill_nvfp4(0, p.rows);
                af.mma_min_rows = mma_min;
                Status ne;
                if (nvfp4::nvfp4_moe_mma(k, *stream, af, sc.m_group_ws.view(), &ne)) {
                    Q4_TRY(copy_router_decisions(p.rows));
                    return moe_done();
                }
                if (!ne.ok()) return ne;
            }
            for (uint32_t r0 = 0; r0 < p.rows; r0 += kMoeRowBlock) {
                const uint32_t n = std::min(kMoeRowBlock, p.rows - r0);
                const nvfp4::Nvfp4MoeLayerArgs a = fill_nvfp4(r0, n);
                Q4_TRY(nvfp4::nvfp4_moe_exact(k, *stream, a));
                Q4_TRY(copy_router_decisions(n));
            }
            return moe_done();
        }
        const MoeExpertWeights experts = to_kernel_experts(Mw.experts);
        auto fill_moe_args = [&](uint32_t r0, uint32_t n) {
            MoeLayerArgs a{};
            a.x = sc.x_in.view(uint64_t(r0) * D * 2u); a.w_router = Mw.router; a.experts = experts;
            // FP8_Block128 routed experts: BF16 shared expert only (qwen4_weights.cpp rejects a quantised shared expert here).
            a.w_sh_gate = Mw.sh_gate.w; a.w_sh_up = Mw.sh_up.w; a.w_sh_down = Mw.sh_down.w;
            a.w_sh_gate_scalar = Mw.sh_gate_scalar; a.shared_ff = mc.shared_inter;
            a.logits = sc.m_logits.view(); a.ids = sc.m_ids.view(); a.weights = sc.m_w.view();
            a.probs = sc.m_probs.view(); a.union_ids = sc.m_union.view(); a.union_count = sc.m_ucount.view();
            a.h = sc.m_h.view(); a.y_experts = sc.m_ye.view(); a.sh_g = sc.m_shg.view(); a.sh_u = sc.m_shu.view();
            a.sh_h = sc.m_shh.view(); a.sh_out = sc.m_sho.view(); a.sh_gate = sc.m_shgate.view();
            a.out = sc.y.view(uint64_t(r0) * D * 2u); a.hc_x = sc.X.view(uint64_t(r0) * W * 2u);
            a.hc_inj = sc.inj.view(uint64_t(r0) * HC * 2u); a.rows = n; a.top_k = mc.top_k;
            a.hf_bitwise = false; a.hc_fuse = !TP; a.hc_count = HC; a.y_discard = !TP && tc;
            return a;
        };
        if ((p.mode == Mode::Prompt || p.mode == Mode::BatchDecode) && p.rows >= prefill::kTcMinRows) {
            const MoeLayerArgs af = fill_moe_args(0, p.rows);
            Status pe;
            if (prefill::prefill_moe_layer(k, *stream, af, sc.m_group_ws.view(), &pe)) {
                Q4_TRY(copy_router_decisions(p.rows));
                return moe_done();
            }
            if (!pe.ok()) return pe;
        }
        for (uint32_t r0 = 0; r0 < p.rows; r0 += kMoeRowBlock) {
            const uint32_t n = std::min(kMoeRowBlock, p.rows - r0);
            const MoeLayerArgs a = fill_moe_args(r0, n);
            Q4_TRY(k.moe_layer(*stream, a));
            Q4_TRY(copy_router_decisions(n));
        }
        return moe_done();
    }

    // One decoder layer body (trunk or MTP): HcRead -> {GDN | attention} -> HcRead -> MoE. TP = 2 adds exactly two
    // AllReduces [rows, D] (after the mixer out projection and after the MoE combine), both selected at compile time.
    template <bool TP>
    Status encode_layer_t(const PassReq& p, const LayerWeights& L, uint32_t layer_idx = UINT32_MAX,
                          const Qw4StepCtrl* d_ctrl = nullptr) {
        const bool tc = p.mode == Mode::Prompt || p.mode == Mode::BatchDecode;
        Q4_TRY(hc_read(L.attn_hc, 0, p.rows, true, sc.x_in.view(), tc));
        if (p.capture_dflash_taps && dflash_leader() && layer_idx < dflash_tap_slot.size()) {
            const int8_t tidx = dflash_tap_slot[layer_idx];
            if (tidx >= 0) {
                Q4_TRY(dflash::qw4_df_capture_tap_exact(*stream, sc.x_in.view(), sc.dflash_taps.view(), p.rows, D,
                                                        static_cast<uint32_t>(tidx), dflash_num_taps));
            }
        }
        Q4_TRY(L.full ? encode_attn<TP>(p, L, d_ctrl) : encode_gdn<TP>(p, L));
        Q4_TRY(hc_read(L.mlp_hc, 0, p.rows, true, sc.x_in.view(), tc));
        return encode_moe<TP>(p, L, layer_idx);
    }

    // Single-layer entry (MTP layer, catch-up): one TP dispatch per call, outside any layer loop.
    Status encode_layer(const PassReq& p, const LayerWeights& L, uint32_t layer_idx = UINT32_MAX,
                        const Qw4StepCtrl* d_ctrl = nullptr) {
        return tp ? encode_layer_t<true>(p, L, layer_idx, d_ctrl) : encode_layer_t<false>(p, L, layer_idx, d_ctrl);
    }

    // CPU n-gram row ids + FP8 dequant from the UNWIRED mmap into the PINNED staging buffer, then H2D into the device
    // E scratch (contract §5.3-§5.4). The GPU never touches the PLE slab.
    Status ple_gather(const PassReq& p, const BufferView& E_dev, const BufferView& stage) {
        const auto t0 = Clock::now();
        if (p.tree == nullptr) {
            Q4_TRY(ple_gather_rows_cpu(w->ple, p.ids, p.rows, p.st->ple_ctx, mc.eos_id, ple_row_ids.data(),
                                       static_cast<uint16_t*>(stage.host_ptr)));
        } else {
            // v23 tree: the chain rows see the ordinary sequential n-gram history; a leaf r under chain row c sees the
            // two tokens before it on its own path: (c >= 1 ? ids[c - 1] : the last committed token, ids[c]).
            Q4_TRY(ple_gather_rows_cpu(w->ple, p.ids, p.tree_chain, p.st->ple_ctx, mc.eos_id, ple_row_ids.data(),
                                       static_cast<uint16_t*>(stage.host_ptr)));
            for (uint32_t r = p.tree_chain; r < p.rows; ++r) {
                const int32_t c = p.tree->parent[r];
                const int32_t ctx[2] = {c >= 1 ? p.ids[c - 1] : p.st->ple_ctx[1], p.ids[c]};
                Q4_TRY(ple_gather_rows_cpu(w->ple, p.ids + r, 1u, ctx, mc.eos_id, ple_row_ids.data(),
                                           static_cast<uint16_t*>(stage.host_ptr) + size_t(r) * mc.ple.embed_dim));
            }
        }
        Q4_TRY(stream->copy_h2d_async(E_dev, stage.host_ptr, uint64_t(p.rows) * mc.ple.embed_dim * 2u));
        ple_gather_ns.fetch_add(static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                                std::memory_order_relaxed);
        return Status::Ok();
    }

    // ---- MTP (contract §8.3) -----------------------------------------------------------------------------------
    // Streams Y_s = rA(rA(W_fh n_s) + ê) for `m` rows into sc.X, where n = global-RMS(xprev) and
    // ê = rA(W_fe RMSNorm_{1+w}(embed[tok])). `xprev` rows are [m, W] BF16 (may alias sc.X: n is computed first).
    Status encode_mtp_fuse(uint32_t m, const BufferView& xprev, const BufferView& tok_ids) {
        const MtpWeights& M = w->mtp;
        EmbedArgs ea{};
        ea.ids = tok_ids; ea.embed = w->embed; ea.x = sc.mtp_e.view(); ea.rows = m; ea.d_model = D; ea.hc_count = 1;
        ea.vocab = V; ea.x_row_stride = D;
        Q4_TRY(k.embed_hc_init(*stream, ea));
        RmsNormArgs ne{};
        ne.x = sc.mtp_e.view(); ne.w = M.pre_fc_norm_embedding; ne.y = sc.mtp_en.view(); ne.rows = m; ne.n_seg = 1;
        ne.seg_len = D; ne.w_len = D;
        Q4_TRY(k.rmsnorm(*stream, ne));
        const bool tc = m >= prefill::kTcMinRows;
        Q4_TRY(gemv(sc.mtp_en.view(), M.fc_embedding, sc.mtp_ehat.view(), m, D, D, false, false, tc));
        RmsNormArgs nh{};
        nh.x = xprev; nh.w = M.pre_fc_norm_hidden; nh.y = sc.mtp_n.view(); nh.rows = m; nh.n_seg = 1; nh.seg_len = W;
        nh.w_len = W; // ONE global RMS over all hc * D (NOT grouped)
        Q4_TRY(k.rmsnorm(*stream, nh));
        // fc_hidden per stream: [m * HC, D] x [D, D]^T -> [m * HC, D] == [m, hc * D].
        Q4_TRY(gemv(sc.mtp_n.view(), M.fc_hidden, sc.X.view(), m * HC, D, D, false, false, tc));
        HcWriteArgs hw{};
        hw.x = sc.X.view(); hw.y = sc.mtp_ehat.view(); hw.inj = sc.mtp_ones.view(); hw.rows = m; hw.d_model = D;
        hw.hc_count = HC; hw.x_row_stride = W; hw.y_stride = D; hw.inj_stride = HC;
        return k.hc_write(*stream, hw);
    }

    // Prefill MTP rows: trunk row p (position p) pairs X_39[p] with token id[p + 1] at MTP position p + 1. Runs after the
    // trunk head ops of the pass (sc.X is reused as the MTP stream buffer).
    Status encode_mtp_prefill(const PassReq& p) {
        const uint32_t m = p.last_prompt ? p.rows - 1u : p.rows;
        if (m == 0) return Status::Ok();
        if (!p.last_prompt && !p.next_ids_ok) return Status::Ok();
        auto* ids = static_cast<int32_t*>(sc.mtp_ids.host_ptr);
        auto* pos = static_cast<int32_t*>(sc.mtp_pos.host_ptr);
        for (uint32_t r = 0; r < m; ++r) {
            ids[r] = p.ids[r + 1u];
            for (uint32_t a = 0; a < 3; ++a) pos[size_t(a) * R + r] = static_cast<int32_t>(p.pos0 + r + 1u);
        }
        Q4_TRY(encode_mtp_fuse(m, sc.X.view(), sc.mtp_ids.view()));
        PassReq mp = p;
        mp.rows = m; mp.pos0 = p.pos0 + 1u; mp.mode = Mode::Prompt; mp.head = Head::None;
        mp.pos = sc.mtp_pos.view(); mp.pos_stride = R; mp.collect = false;
        mp.tail_override = BufferView{}; mp.krow_keep = BufferView{};
        // The MTP plane (f = num_full) is outside every DebugForwardResult decision table: never record for it.
        mp.decisions = nullptr;
        if (mtp_prefill_kv_only_enabled() && w->mtp.layer.full) {
            g_v22_mtp_prefill_kv_only_calls.fetch_add(1u, std::memory_order_relaxed);
            return encode_mtp_layer_kv_only(mp, w->mtp.layer);
        }
        g_v22_mtp_prefill_full_calls.fetch_add(1u, std::memory_order_relaxed);
        return encode_layer(mp, w->mtp.layer);
    }

    // v0.22 MTP_PREFILL_KV_ONLY (rollback STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1, re-read on EVERY prefill pass; Prompt
    // passes are never graph-captured). The MTP prefill layer's output stream (sc.X after encode_layer) is dead:
    // st->spec_xprev is saved from the trunk before encode_mtp_prefill, and decode drafting / prefix snapshots read ONLY
    // the MTP plane's K/V cache pages, st->qsa_keys[num_full] and the qsa_tail slice num_full.
    static bool mtp_prefill_kv_only_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V22_MTP_PREFILL_KV_ONLY"); }

    // Exactly the K / V / indexer-k writes of encode_layer(mp, L) for a Prompt pass (d_ctrl == nullptr, no verify, no
    // tail_override / krow_keep), with the SAME kernel calls on the SAME inputs, so the MTP KV pages, QSA key pool and
    // tail are BITWISE identical to the full layer:
    //   * hc_read(attn_hc) with inj = true (identical call; sc.inj is simply unused afterwards).
    //   * encode_siblings for a Prompt pass has tc == true => allow_nvfp4_multi == false, so both multi-GEMV branches
    //     are dead and it reduces to: prequant = siblings_fp8_prequant_ok(q, k, v, idx_qk) -> one
    //     quantize_bf16_to_fp8_row of sc.x_in, then one gemv per sibling with that prequant flag (+ one v23 W4a4Group).
    //     A prequantised gemv never writes sc.m_fp8_x / sc.m_fp8_xs (fp8row_gemm_mma / nvfp4_dense_gemm_w4a8 only read
    //     them), and the deterministic W4A4 quantiser writes the same m_w4a4_ws bits whichever sibling runs it first,
    //     so dropping A.q changes no input of A.k / A.v / A.idx_qk. A.q stays in the predicate so the branch is decided
    //     identically.
    //   * idx_qk keeps its full [qk_w, D] shape (the cuBLASLt plan is keyed by shape), k_rows = the last 128 columns.
    //   * k_norm -> qsa_compress -> rope64(k) -> qsa_tail_commit -> kv_append, in encode_attn's order.
    // Skipped (results dead): q / q_norm / idx_q_norm / rope(q, qi) / QSA score + topk + attention / o + HcWrite /
    // mlp_hc / MoE.
    Status encode_mtp_layer_kv_only(const PassReq& mp, const LayerWeights& L) {
        if (mp.mode != Mode::Prompt || !L.full) return encode_layer(mp, L);
        const uint32_t Hk = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t rows = mp.rows, f = L.sub;
        const AttnWeights& A = L.attn;
        const uint32_t qk_w = (ih + 1u) * 128u;
        const bool tc = true; // Mode::Prompt (== encode_layer / encode_attn's tc)
        static_assert(nvfp4::kNvfp4MultiMaxProj >= 4u, "encode_siblings sees all four attention siblings");
        Q4_TRY(hc_read(L.attn_hc, 0, rows, /*inj=*/true, sc.x_in.view(), tc));
        // Same predicate (same four siblings, same n) as encode_attn's encode_siblings call. v23 W4A4: the W4A4
        // activation quantiser is deterministic, so A.k quantising x_in itself (A.q dropped) gives the same bits.
        const bool prequant_x = siblings_fp8_prequant_ok(tc, rows,
                                                         {{&A.q, BufferView{}, 2u * mc.num_heads * hd},
                                                          {&A.k, BufferView{}, Hk * hd},
                                                          {&A.v, BufferView{}, Hk * hd},
                                                          {&A.idx_qk, BufferView{}, qk_w}});
        if (prequant_x) {
            Q4_TRY(fp8row::quantize_bf16_to_fp8_row(*stream, sc.x_in.view(), sc.m_fp8_x.view(), sc.m_fp8_xs.view(),
                                                    rows, D));
        }
        const BufferView qkbuf = sc.qk.view();
        W4a4Group w4g{};
        Q4_TRY(gemv(sc.x_in.view(), A.k, sc.kk.view(), rows, Hk * hd, D, false, false, tc, prequant_x, false, &w4g));
        Q4_TRY(gemv(sc.x_in.view(), A.v, sc.v.view(), rows, Hk * hd, D, false, false, tc, prequant_x, false, &w4g));
        Q4_TRY(gemv(sc.x_in.view(), A.idx_qk, qkbuf, rows, qk_w, D, false, false, tc, prequant_x, false, &w4g));
        RmsNormArgs nk{};
        nk.x = sc.kk.view(); nk.w = A.k_norm; nk.y = sc.kn.view(); nk.rows = rows; nk.n_seg = Hk; nk.seg_len = hd;
        Q4_TRY(k.rmsnorm(*stream, nk));
        Qwen4SlotState& st = *mp.st;
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2;
        const BufferView tail = st.qsa_tail.slice(f * tail_bytes, tail_bytes);
        const BufferView k_rows = qkbuf.slice(uint64_t(ih) * 128u * 2u, qkbuf.size - uint64_t(ih) * 128u * 2u);
        QsaCompressArgs qc{};
        qc.k_rows = k_rows; qc.tail = tail; qc.w_norm = A.idx_k_norm; qc.inv_freq = sc.inv_freq.view();
        qc.pool = st.qsa_keys[f]; qc.pos0 = mp.pos0; qc.rows = rows; qc.k_stride = qk_w;
        Q4_TRY(k.qsa_compress(*stream, qc));
        RopeArgs ro{};
        ro.positions = mp.pos; ro.inv_freq = sc.inv_freq.view(); ro.rows = rows; ro.pos_stride = mp.pos_stride;
        ro.sec_h = mc.mrope_section[1]; ro.sec_w = mc.mrope_section[2];
        ro.x = sc.kn.view(); ro.y = ro.x; ro.heads = Hk; ro.head_dim = hd;
        Q4_TRY(k.rope64(*stream, ro));
        if (mp.mid_snap_rows > 0u && mp.mid_snap_rows <= rows && mid_snap.ready) {
            QsaTailCommitArgs tcm{};
            tcm.k_rows = k_rows; tcm.tail = mid_snap.qsa_tail.view(f * tail_bytes, tail_bytes);
            tcm.pos0 = mp.pos0; tcm.accepted = mp.mid_snap_rows; tcm.k_stride = qk_w;
            Q4_TRY(k.qsa_tail_commit(*stream, tcm));
        }
        QsaTailCommitArgs tca{};
        tca.k_rows = k_rows; tca.tail = tail; tca.pos0 = mp.pos0; tca.accepted = rows; tca.k_stride = qk_w;
        Q4_TRY(k.qsa_tail_commit(*stream, tca));
        const FullLayerKVViews& kv = kvv[f];
        KvAppendArgs ka{};
        ka.k = sc.kn.view(); ka.v = sc.v.view(); ka.page_table = mp.kv->full_page_table_gpu;
        ka.k_pool = kv.kv_cache_k; ka.v_pool = kv.kv_cache_v; ka.rows = rows; ka.pos0 = mp.pos0; ka.hk = Hk;
        ka.head_dim = hd; ka.page_tokens = pt;
        return k.kv_append(*stream, ka);
    }

    // ---- sampling plumbing -----------------------------------------------------------------------------------------
    SamplerDispatchParams sampler_params(const BufferView& logits, const BufferView& out_tokens, uint32_t rows,
                                         const SamplingParams& sp, uint64_t seed, uint32_t offset) const {
        SamplerDispatchParams q{};
        q.logits_f32 = logits; q.out_tokens_i32 = out_tokens; q.rows = rows; q.vocab_real = V; q.vocab_stride = V;
        q.temperature = sp.temperature; q.top_p = sp.top_p; q.top_k = sp.top_k; q.min_p = sp.min_p;
        q.logit_softcap = 0.0f; // Qwen4: no final softcap
        q.philox_seed = seed; q.philox_offset = offset;
        return q;
    }

    // Single-row pick of sc.logits row 0 into sc.am_ids[0]: greedy for T == 0, else the shared Mode B sampler with no drafts
    // (an exact sample from the filtered target distribution, Philox4x32-10).
    Status enqueue_pick(const SamplingParams* sp, uint64_t seed, uint32_t pos) {
        SamplingParams greedy;
        const SamplingParams& s = sp != nullptr ? *sp : greedy;
        const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.am_ids.view(), 1, s, seed, pos);
        return s.temperature <= 0.0f ? st_dispatch_sample_greedy(*stream, q) : st_dispatch_sample_mode_b(*stream, q);
    }

    // v0.7 (A): device ctrl of the batched verify HeadScreen for `rows` live rows (1..kRowsPerStepMax).
    const Qw4BatchCtrl* verify_ctrl(uint32_t rows) const noexcept {
        return verify_hs_ctrl.view(uint64_t(rows) * sizeof(Qw4BatchCtrl), sizeof(Qw4BatchCtrl)).dev_ptr<const Qw4BatchCtrl>();
    }

    // `tp_top1` (TP = 2 only): greedy head without [R, V] logits -- the vocab-parallel exact argmax lands in sc.am_ids
    // (Decode / Prompt Head::Last) or sc.mb_tok (Verify targets). Otherwise TP = 2 merges the full [hr, V] logits into
    // sc.logits and runs the unchanged sampler / greedy / verdict kernels on them (identical on both ranks).
    template <bool TP>
    Status record_pass_kernels(const PassReq& p, const BufferView& ple_E, const SamplingParams* sp, uint64_t seed,
                               const Qw4StepCtrl* d_ctrl, bool use_head_screen, bool verify_screen = false,
                               bool fuse_verdict = false, bool tp_top1 = false) {
        const bool host_bias = sp != nullptr && !sp->logit_bias.empty();
        EmbedArgs ea{};
        ea.ids = p.ids_view.valid() ? p.ids_view : sc.ids.view();
        ea.embed = w->embed; ea.x = sc.X.view(); ea.rows = p.rows; ea.d_model = D;
        ea.hc_count = HC; ea.vocab = V;
        Q4_TRY(k.embed_hc_init(*stream, ea));
        const uint64_t layer_dump = uint64_t(R) * W * 2u;
        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            const LayerWeights& L = w->layers[l];
            if (mc.ple.present && l == mc.ple.layer) Q4_TRY(encode_ple(p, ple_E));
            Q4_TRY(encode_layer_t<TP>(p, L, l, d_ctrl));
            if (p.collect) {
                Q4_TRY(stream->copy_d2d_async(sc.dump.view(l * layer_dump), sc.X.view(), uint64_t(p.rows) * W * 2u));
            }
        }
        if (p.head != Head::None) {
            const uint32_t hr = p.head == Head::Last ? 1u : p.rows;
            Q4_TRY(hc_read(w->mixer, p.rows - hr, hr, false, sc.h.view(), p.mode == Mode::Prompt));
            if (p.head == Head::Last || p.head == Head::Logits) {
                if (hr > kLogitRowBlock) return Status::Err(ErrorCode::InvalidArgument, "qwen4: too many logit rows");
                if constexpr (TP) {
                    // v24 TP2_HEADSCREEN: use_screen / verify_screen are only ever set together with tp_top1 (run_pass)
                    // and already fold the live STATOR_NO_V24_TP2_HEADSCREEN / STATOR_NO_V02_HEAD_SCREEN /
                    // STATOR_NO_V07_VERIFY_HEADSCREEN reads of this step (they are graph-key bits).
                    const bool tc_head = p.mode == Mode::Prompt;
                    if (tp_top1) {
                        const BufferView out = p.mode == Mode::Verify ? sc.mb_tok.view(0, uint64_t(hr) * 4u)
                                                                      : sc.am_ids.view(0, uint64_t(hr) * 4u);
                        if (use_head_screen && p.head == Head::Last && hr == 1u) {
                            // Lossless sharded screen of the ONE mixer row (sc.h row 0) -> mode-A merge.
                            v24_count(kV24HeadScreen);
                            Q4_TRY(tp_head_screen_top1(sc.h.view(), out));
                        } else if (verify_screen && p.mode == Mode::Verify) {
                            // Batched lossless sharded screen of all R verify rows (verify_ctrl(hr): active_count = hr,
                            // every slot live) -> per-row local (token, exact logit) -> mode-A merge into sc.mb_tok.
                            v24_count(kV24HeadScreen);
                            Q4_TRY(qw4_head_screen_batch(*stream, head_screen, verify_ctrl(hr), w->lm_head, sc.h.view(),
                                                         hr, sc.tp_ids.view(0, uint64_t(hr) * 4u),
                                                         sc.tp_vals.view(0, uint64_t(hr) * 4u)));
                            Q4_TRY(tp_head_top1_mode_a(hr, out));
                        } else {
                            v24_count(kV24HeadExact);
                            Q4_TRY(tp_head_top1(sc.h.view(), hr, out, tc_head));
                        }
                    } else {
                        Q4_TRY(tp_head_logits(sc.h.view(), hr, sc.logits.view(), tc_head));
                        if (p.head == Head::Last && sp != nullptr && !host_bias) {
                            Q4_TRY(enqueue_pick(sp, seed, p.pos0 + p.rows - 1u));
                        }
                        if (fuse_verdict) {
                            SamplingParams g; // T = 0
                            const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), hr, g, 0, 0);
                            Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                        }
                    }
                } else if (use_head_screen && p.head == Head::Last && hr == 1u) {
                    Q4_TRY(qw4_head_screen_candidates(*stream, head_screen, w->lm_head, sc.h.view(), sc.am_ids.view()));
                } else if (verify_screen) {
                    // v0.7 (A): greedy verify targets of all R rows with the lossless batched HeadScreen (exact top-1 of
                    // the eager BF16 -> FP32 logits, lowest id on ties): no [R, V] logits, ~half the lm_head bytes.
                    // batch_bucket == R exactly => finalize writes sc.mb_tok[0 .. R - 1] only.
                    Q4_TRY(qw4_head_screen_batch(*stream, head_screen, verify_ctrl(hr), w->lm_head, sc.h.view(), hr,
                                                 sc.mb_tok.view()));
                } else {
                    const bool tc_head = p.mode == Mode::Prompt;
                    Q4_TRY(gemv(sc.h.view(), w->lm_head, sc.logits.view(), hr, V, D, false, /*out_f32=*/true, tc_head));
                    if (p.head == Head::Last && sp != nullptr && !host_bias) Q4_TRY(enqueue_pick(sp, seed, p.pos0 + p.rows - 1u));
                    if (fuse_verdict) {
                        SamplingParams g; // T = 0
                        const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), hr, g, 0, 0);
                        Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                    }
                }
                if (fuse_verdict) {
                    // v0.7 (A): verdict[0 .. K + 1] (K = R - 1) lands in pinned sc.mtp_verdict before run_pass's ONE sync.
                    Q4_TRY(dispatch_mtp_verdict_greedy(*stream, sc.mb_tok.view(), sc.draft_tok.view(),
                                                       sc.mtp_verdict.view(), hr - 1u));
                }
                if (p.tree != nullptr && p.mode == Mode::Verify && p.head == Head::Logits) {
                    // v23: tree verdict into pinned tree.verdict before run_pass's ONE sync. T = 0 walks the greedy
                    // targets (the lossless batched HeadScreen's, else the shared greedy sampler over the exact logits);
                    // T > 0 runs Mode B multi-candidate rejection sampling on the [R, V] logits.
                    TreeVerdictArgs va{};
                    va.plan = p.tree_plan; va.logits = sc.logits.view(); va.verdict = tree.verdict.view();
                    va.rows = hr; va.vocab = V; va.logit_stride = V; va.n_seq = 1u; va.softcap = 0.0f;
                    if (p.tree_temp > 0.0f) {
                        va.temperature = p.tree_temp; va.seed = p.tree_seed; va.offset = p.tree_offset;
                    } else {
                        if (!verify_screen) {
                            SamplingParams g; // T = 0
                            const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), hr, g, 0, 0);
                            Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                        }
                        va.target_argmax = sc.mb_tok.view();
                    }
                    Q4_TRY(dispatch_tree_verdict(*stream, va));
                }
            }
        }
        if (mtp_on && p.mode != Mode::Verify && p.st->spec_xprev.valid()) {
            // Pre-mixer stream of the last committed row = Xprev for the first draft; saved BEFORE sc.X is reused below.
            Q4_TRY(stream->copy_d2d_async(p.st->spec_xprev, sc.X.view(uint64_t(p.rows - 1u) * W * 2u), uint64_t(W) * 2u));
            if (p.mode == Mode::Prompt) Q4_TRY(encode_mtp_prefill(p));
        }
        return Status::Ok();
    }

    // One forward pass over `rows` consecutive tokens of one slot (prompt rows, one generated row, or a verify block).
    // `sp != nullptr` + Head::Last additionally picks the next token into *out_tok.
    Status run_pass(PassReq p, const SamplingParams* sp, uint64_t seed, int32_t* out_tok) {
        if (p.rows == 0 || p.rows > R) return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad pass rows");
        if (p.pos0 + p.rows > cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4: context overflow");
        if (p.ids != nullptr) {
            for (uint32_t i = 0; i < p.rows; ++i) {
                if (p.ids[i] < 0 || static_cast<uint32_t>(p.ids[i]) >= V) {
                    return Status::Err(ErrorCode::InvalidArgument, "qwen4: token id outside the model vocabulary");
                }
            }
        }
        const uint32_t cap_rows = p.pos0 + p.rows + (mtp_on ? 1u : 0u); // MTP prefill rows sit one position ahead
        if (p.mode != Mode::Verify) {
            Q4_TRY(sync_async_commit());
            Q4_TRY(mgr->ensure_capacity(*p.kv, std::min(cap_rows, cfg.max_model_len)));
        } else {
            Q4_TRY(sync_async_commit());
        }
        for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *p.kv, f);
        if (!p.ids_view.valid()) {
            if (p.ids == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4: null host token ids");
            std::memcpy(sc.ids.host_ptr, p.ids, size_t(p.rows) * 4u);
        }
        const bool host_bias = sp != nullptr && !sp->logit_bias.empty();
        const bool greedy_pick = (sp == nullptr || sp->temperature <= 0.0f) && !host_bias;
        if (p.tree != nullptr && (p.mode != Mode::Verify || p.rows != uint32_t(p.tree->num_nodes) || p.tree_chain == 0u ||
                                  p.tree_chain > p.rows)) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: tree pass needs Verify rows == plan nodes");
        }
        // v23 tree verify passes are eager: per-row tree positions / leaf QSA selections are recorded with host values.
        const bool df_graph_block = dflash_on && p.mode == Mode::Verify && dflash_graphs_disabled();
        const bool can_graph = p.tree == nullptr && !df_graph_block && (p.mode == Mode::Decode || p.mode == Mode::Verify) &&
                               p.rows <= kRowsPerStepMax &&
                               !p.collect && p.decisions == nullptr && graphs_on() &&
                               (p.mode == Mode::Verify || (p.rows == 1u && p.head == Head::Last && greedy_pick));
        // v24 TP2_HEADSCREEN (live, read ONCE here; key bit): TP = 2 may use the sharded screens only while
        // STATOR_NO_V24_TP2_HEADSCREEN is unset (head_screen is built over the local shard at startup when enabled).
        const bool hs_ok = !tp || tp2_headscreen_v24_enabled();
        // v23 TP = 2 greedy head (the HeadScreen analogue): exact vocab-parallel argmax, no [R, V] logits. Same licence as
        // use_screen / verify_screen (need_logits == false, greedy, no logit_bias); everything else merges full logits.
        const bool verify_logits_head = p.mode == Mode::Verify && p.head == Head::Logits && (mtp_on || dflash_on);
        const bool tp_top1 = tp && p.tree == nullptr && !p.need_logits && greedy_pick &&
                             ((p.head == Head::Last && (p.mode == Mode::Decode || p.mode == Mode::Prompt)) ||
                              (verify_logits_head && p.rows <= kRowsPerStepMax && sc.mb_tok.valid()));
        // Head::Last reads exactly ONE mixer row (hr == 1 for any p.rows), so a greedy Prompt pass that does not need the
        // [1, V] logits (serving prefill only: KL21 / debug_forward / prompt_logprobs keep need_logits = true or use
        // Head::All) takes the same lossless HeadScreen -> sc.am_ids[0] as an R = 1 decode step. T > 0 (greedy_pick
        // false) and logit_bias (host_bias) keep the exact logits + sampler path.
        // TP = 2: a screen is only ever a refinement of tp_top1 (same licence, its exact result merged in mode A).
        const bool use_screen = p.head == Head::Last && !p.need_logits && greedy_pick && !host_bias &&
                                ((p.mode == Mode::Decode && p.rows == 1u) ||
                                 (p.mode == Mode::Prompt && prompt_head_screen_enabled())) &&
                                head_screen.valid() && Qwen4CudaGraphRunner::head_screen_enabled() && hs_ok &&
                                (!tp || tp_top1);
        // v0.7 (A). Verify passes get sp == nullptr, so `greedy_pick` is always true there: the caller's
        // `need_logits = false` (greedy spec step) is what licenses skipping the [R, V] logits (Mode B keeps them).
        const bool df_hs_ok = !dflash_on || !dflash_headscreen_disabled();
        const bool verify_screen = verify_logits_head && !p.need_logits && greedy_pick && p.rows <= kRowsPerStepMax &&
                                   verify_hs_ctrl.valid() && head_screen.valid() &&
                                   Qwen4CudaGraphRunner::head_screen_enabled() && verify_head_screen_enabled() &&
                                   df_hs_ok && hs_ok && (!tp || tp_top1);
        const bool fuse_verdict = verify_logits_head && p.fuse_verdict && !p.need_logits && greedy_pick &&
                                  p.rows >= 1u && p.rows - 1u <= kMaxMtpK;
        if (!can_graph) {
            auto* pos = static_cast<int32_t*>(sc.pos.host_ptr);
            for (uint32_t a = 0; a < 3; ++a) {
                for (uint32_t r = 0; r < p.rows; ++r) {
                    // v23 tree: row r sits at logical position pos0 + depth[r] (RoPE T == H == W for text).
                    const uint32_t off = p.tree != nullptr ? uint32_t(p.tree->depth[r]) : r;
                    pos[size_t(a) * R + r] = static_cast<int32_t>(p.pos0 + off);
                }
            }
            p.pos = sc.pos.view();
            p.pos_stride = R;
        }
        BufferView E{};
        if (mc.ple.present) {
            const uint32_t si = can_graph ? 0u : ple_stage;
            if (!can_graph) ple_stage = (ple_stage + 1u) % kPleStagingBuffers;
            E = sc.ple_e[si].view();
            Q4_TRY(ple_gather(p, E, sc.ple_host[si].view()));
        }

        const auto tg = Clock::now();
        if (can_graph) {
            Qw4StepCtrl ctrl = qw4_make_step_ctrl(p.pos0, p.rows, mc.budget_groups());
            ctrl.page_table = p.kv->full_page_table_gpu.dev_ptr<const int32_t>();
            const uint32_t slot_idx = slot_index_of(p.st);
            // Bits 64 / 128 (v0.7): verify HeadScreen / fused verdict, both read at record time => part of the key.
            // Bit 8 = use_screen || tp_top1 (TP = 2: use_screen implies tp_top1). v24 TP = 2 only: batch_bucket bits 8 / 9
            // (tp_key_bits) carry the sharded-screen choice of this pass (use_screen || verify_screen, i.e. the live
            // STATOR_NO_V24_TP2_HEADSCREEN / STATOR_NO_V02_HEAD_SCREEN reads) and the live STATOR_NO_V24_ROCE_FAST gate.
            const uint8_t flags = static_cast<uint8_t>((p.st->conv_cur & 1u) | ((p.st->ple_cur & 1u) << 1) |
                                                       ((p.st->gdn_cur & 1u) << 2) | ((use_screen || tp_top1) ? 8u : 0u) |
                                                       (p.ids_view.valid() ? 16u : 0u) | (sp != nullptr ? 32u : 0u) |
                                                       (verify_screen ? 64u : 0u) | (fuse_verdict ? 128u : 0u));
            const uint16_t tp_bits = tp_key_bits(use_screen || verify_screen);
            const uint16_t df_bits = p.capture_dflash_taps ? kDFlashKeyTaps : 0u;
            GraphKey key = Qwen4CudaGraphRunner::make_decode_key(static_cast<uint16_t>(p.rows),
                                                                 static_cast<uint16_t>(1u | tp_bits | df_bits),
                                                                 static_cast<uint8_t>(slot_idx & 0xFFu), flags);
            key.step_kind = (p.mode == Mode::Verify) ? 1u : 0u;
            const Qw4StepCtrl* d_ctrl = graph_runner.device_ctrl();
            Q4_TRY(tp_before_capture(key, true));
            Q4_TRY(graph_runner.run_step(*stream, key, ctrl, [&]() {
                tp_note_graph_record(tp_bits);
                return tp ? record_pass_kernels<true>(p, E, sp, seed, d_ctrl, use_screen, verify_screen, fuse_verdict,
                                                      tp_top1)
                          : record_pass_kernels<false>(p, E, sp, seed, d_ctrl, use_screen, verify_screen, fuse_verdict);
            }));
        } else {
            Q4_TRY(tp ? record_pass_kernels<true>(p, E, sp, seed, nullptr, use_screen, verify_screen, fuse_verdict, tp_top1)
                      : record_pass_kernels<false>(p, E, sp, seed, nullptr, use_screen, verify_screen, fuse_verdict));
        }
        Q4_TRY(commit_wait());
        if (p.verify_out != nullptr) {
            p.verify_out->targets = verify_screen || fuse_verdict || (tp_top1 && p.mode == Mode::Verify);
            p.verify_out->verdict = fuse_verdict;
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.gpu_step_seconds_sum += std::chrono::duration<double>(Clock::now() - tg).count();
            metrics.gpu_step_count += 1;
        }
        if (p.mode == Mode::Verify) return Status::Ok(); // the caller commits by flip-or-replay after the verdict

        // Commit the pass: cursors, ring ping-pong, n-gram context.
        p.kv->seq_len = p.pos0 + p.rows;
        if (mc.num_gdn() > 0) p.st->conv_cur ^= 1u;
        if (mc.ple.present) p.st->ple_cur ^= 1u;
        advance_ple_ctx(p.st, p.ids, p.rows);
        if (out_tok != nullptr && p.head == Head::Last && sp != nullptr) {
            if (host_bias) {
                Q4_TRY(pick_with_bias(*sp, seed, p.pos0 + p.rows - 1u, out_tok));
            } else {
                *out_tok = static_cast<const int32_t*>(sc.am_ids.host_ptr)[0];
            }
        }
        return Status::Ok();
    }

    static void advance_ple_ctx(Qwen4SlotState* st, const int32_t* ids, uint32_t rows) {
        if (rows >= 2) {
            st->ple_ctx[0] = ids[rows - 2];
            st->ple_ctx[1] = ids[rows - 1];
        } else {
            st->ple_ctx[0] = st->ple_ctx[1];
            st->ple_ctx[1] = ids[0];
        }
    }

    // logit_bias is applied on the host copy of the (pinned) logits, then the GPU sampler runs on the biased row.
    Status pick_with_bias(const SamplingParams& sp, uint64_t seed, uint32_t pos, int32_t* tok) {
        float* l = static_cast<float*>(sc.logits.host_ptr);
        for (const auto& [id, b] : sp.logit_bias) {
            if (id >= 0 && static_cast<uint32_t>(id) < V) l[id] += b;
        }
        Q4_TRY(enqueue_pick(&sp, seed, pos));
        Q4_TRY(commit_wait());
        *tok = static_cast<const int32_t*>(sc.am_ids.host_ptr)[0];
        return Status::Ok();
    }

    // lm_head over mixer rows [r0, r0 + n) of the last All-head pass -> sc.logits [n, V].
    // TP = 2: local [n, Vl] GEMV + rank-ordered all-gather merge into the full [n, V] (both ranks, same block order).
    Status logits_block(uint32_t r0, uint32_t n) {
        if (tp) {
            Q4_TRY(tp_head_logits(sc.h.view(uint64_t(r0) * D * 2u), n, sc.logits.view(), true));
        } else {
            Q4_TRY(gemv(sc.h.view(uint64_t(r0) * D * 2u), w->lm_head, sc.logits.view(), n, V, D, false, true, true));
        }
        return commit_wait();
    }

    int32_t cpu_argmax(const float* l) const {
        int32_t best = 0;
        for (uint32_t i = 1; i < V; ++i) {
            if (std::isnan(l[best]) || (!std::isnan(l[i]) && l[i] > l[best])) best = static_cast<int32_t>(i);
        }
        return best;
    }

    // Last-row (or single generated row) pass + token pick.
    Status pass_and_pick(PassReq p, const SamplingParams* sp, uint64_t seed, int32_t* tok) {
        p.head = Head::Last;
        SamplingParams greedy; // T = 0 when the caller passes none
        return run_pass(p, sp != nullptr ? sp : &greedy, seed, tok);
    }

    // =========================================================================================================
    // Slots / prompts
    // =========================================================================================================
    Status acquire(uint32_t seq_id, SequenceKVState** kv, Qwen4SlotState** st, uint32_t* idx) {
        reap_parked_slot();
        if (snap_slots.has_parked() && free_states.empty()) {
            snap_worker.wait_idle(); // the only free slot is the one the background job still reads
            reap_parked_slot();
        }
        Q4_TRY(mgr->acquire_slot(seq_id, kv));
        // Family states are handed out from our own free list and returned in release(), so correctness does not depend
        // on whether the manager keeps or clears SequenceKVState::family across slot reuse.
        if (free_states.empty()) {
            mgr->release_slot(seq_id);
            return Status::Err(ErrorCode::Busy, "qwen4: no free family slot state");
        }
        *idx = free_states.back();
        free_states.pop_back();
        *st = states[*idx].get();
        (*kv)->family = *st;
        const Status rs = (*st)->reset(io, mc.eos_id);
        if (!rs.ok()) release(seq_id, *kv, *idx);
        return rs;
    }

    // ---- Round 1 single-pass floor64(P) mid-chunk checkpoint + async post-token-0 capture -------------------
    bool ensure_mid_snap() {
        if (mid_snap.ready) return true;
        if (mid_snap.failed || !r1_single_pass_snap_on || !cfg.enable_prefix_cache || tp) return false;
        const uint64_t gdn_b  = std::max<uint64_t>(gdn_state_bytes(mc), 16u);
        const uint64_t conv_b = std::max<uint64_t>(gdn_conv_bytes(mc), 16u);
        const uint64_t tail_b = std::max<uint64_t>(qsa_tail_bytes(mc.num_full() + (mtp_on ? 1u : 0u)), 16u);
        const uint64_t ple_b  = std::max<uint64_t>(ple_ring_bytes(mc), 16u);
        const uint32_t max_partial_len = (pt > kResumeGranularity) ? (pt - kResumeGranularity) : kResumeGranularity;
        const uint64_t pin_b = Qwen4StateCodec::compute_layout(mc, pt, mtp_on, max_partial_len).total;
        const uint64_t need  = gdn_b + conv_b + tail_b + ple_b + pin_b;
        if (!OomGuard::check_budget(need, OomGuard::recommended_os_reserve_bytes(),
                                    "qwen4 r1 single-pass mid-snap staging").ok()) {
            mid_snap.failed = true;
            return false;
        }
        if (!CudaStream::create(*dev, &mid_snap.snap_stream).ok()) {
            mid_snap.failed = true;
            return false;
        }
        mid_snap.snap_io = make_stream_io(*mid_snap.snap_stream);
        if (!alloc_dev(gdn_b, &mid_snap.gdn_state).ok() || !alloc_dev(conv_b, &mid_snap.gdn_conv).ok() ||
            !alloc_dev(tail_b, &mid_snap.qsa_tail).ok() || !alloc_dev(ple_b, &mid_snap.ple_ring).ok() ||
            !alloc_host(pin_b, &mid_snap.pinned_host).ok() || !stream->synchronize().ok()) {
            mid_snap.failed = true;
            return false;
        }
        mid_snap.ready = true;
        return true;
    }

    Status copy_end_state_to_mid_snap(const Qwen4SlotState* st) {
        if (!mid_snap.ready || st == nullptr) return Status::Ok();
        if (mc.num_gdn() > 0u) {
            Q4_TRY(stream->copy_d2d_async(mid_snap.gdn_state.view(), st->gdn_state[st->gdn_cur], gdn_state_bytes(mc)));
            Q4_TRY(stream->copy_d2d_async(mid_snap.gdn_conv.view(), st->gdn_conv[st->conv_cur], gdn_conv_bytes(mc)));
        }
        const uint64_t tb = qsa_tail_bytes(mc.num_full() + (mtp_on ? 1u : 0u));
        if (tb > 0u) Q4_TRY(stream->copy_d2d_async(mid_snap.qsa_tail.view(), st->qsa_tail, tb));
        if (mc.ple.present) {
            Q4_TRY(stream->copy_d2d_async(mid_snap.ple_ring.view(), st->ple_ring[st->ple_cur], ple_ring_bytes(mc)));
        }
        return stream->synchronize();
    }

    Qwen4StateCodec::MidSnapSource make_mid_snap_source(const SequenceKVState* kv, const int32_t* ids,
                                                        uint32_t cap_at) const noexcept {
        Qwen4StateCodec::MidSnapSource src{};
        src.slot       = kv;
        src.prompt_len = cap_at;
        src.gdn_state  = mid_snap.gdn_state.view();
        src.gdn_conv   = mid_snap.gdn_conv.view();
        src.qsa_tail   = mid_snap.qsa_tail.view();
        src.ple_ring   = mid_snap.ple_ring.view();
        if (cap_at >= 2u && ids != nullptr) {
            src.ple_ctx[0] = ids[cap_at - 2u];
            src.ple_ctx[1] = ids[cap_at - 1u];
        } else {
            src.ple_ctx[0] = mc.eos_id;
            src.ple_ctx[1] = mc.eos_id;
        }
        return src;
    }

    void clear_pending_snap() noexcept {
        pending_snap.active = false;
        pending_snap.ids.clear();
        pending_snap.kv     = nullptr;
        pending_snap.seq_id = 0;
        pending_snap.cap_at = 0;
        pending_snap.ev     = 0;
        if (codec) codec->clear_prebuilt_snapshot();
    }

    // Best-effort flush of any background async prefix-cache snapshot: ALWAYS clears `pending_snap` once it begins
    // flushing (including on wait_event / allocation / capture failure) so a cache error never wedges pending_snap
    // or leaks into another request.
    Status poll_or_flush_pending_snap(bool force_wait) {
        if (!pending_snap.active) return Status::Ok();
        if (!mid_snap.snap_stream) {
            clear_pending_snap();
            return Status::Ok();
        }
        if (!force_wait && mid_snap.snap_stream->completed_event_value() < pending_snap.ev) {
            return Status::Ok(); // still copying asynchronously; zero stall
        }
        Status st = Status::Ok();
        if (force_wait) {
            st = mid_snap.snap_stream->wait_event(pending_snap.ev);
        }
        if (st.ok()) {
            RecurrentStateSnapshot snap;
            st = cache::AlignedBuffer::allocate(pending_snap.layout.total, &snap.payload);
            if (st.ok()) {
                std::memcpy(snap.payload.ptr, mid_snap.pinned_host.host_ptr,
                            static_cast<size_t>(pending_snap.layout.total));
                Qwen4StateCodec::describe_snapshot(pending_snap.layout, pending_snap.cap_at, &snap);
                codec->set_prebuilt_snapshot(pending_snap.kv, pending_snap.cap_at, std::move(snap));
                st = mgr->capture_prompt_snapshot(*pending_snap.kv, *mid_snap.snap_stream, pending_snap.ids.data(),
                                                  pending_snap.cap_at);
            }
        }
        clear_pending_snap();
        if (!st.ok()) snap_worker.note_error(st);
        return st;
    }

    Status start_async_snap(SequenceKVState* kv, uint32_t seq_id, const int32_t* ids, uint32_t cap_at) {
        if (kv == nullptr || ids == nullptr || cap_at == 0u || !mid_snap.ready) return Status::Ok();
        // Best-effort flush of any prior request's pending snapshot; never propagate its error to this request.
        (void)poll_or_flush_pending_snap(/*force_wait=*/true);
        const Qwen4StateCodec::MidSnapSource src = make_mid_snap_source(kv, ids, cap_at);
        Qwen4StateCodec::Layout lay{};
        uint64_t ev = 0u;
        Status   st = codec->mirror_qsa_keys_to_pool_async(mid_snap.snap_io, *kv, cap_at);
        if (st.ok()) {
            st = codec->stage_snapshot_d2h_async(mid_snap.snap_io, *kv, &src, cap_at, mid_snap.pinned_host.host_ptr,
                                                 mid_snap.pinned_host.size, &lay);
        }
        if (st.ok()) st = mid_snap.snap_stream->record_event(&ev);
        if (!st.ok()) {
            (void)mid_snap.snap_stream->synchronize(); // part of the copies may already be enqueued
            snap_worker.note_error(st);
            return st;
        }
        pending_snap.active = true;
        pending_snap.kv     = kv;
        pending_snap.seq_id = seq_id;
        pending_snap.cap_at = cap_at;
        pending_snap.ev     = ev;
        pending_snap.layout = lay;
        pending_snap.ids.assign(ids, ids + cap_at);
        return Status::Ok();
    }

    // ---- Round 2 snapshot offload (all of these run under exec_mu) ------------------------------------------
    bool any_decoding(const Active* except = nullptr) const {
        for (const Active& o : active) {
            if (&o != except && !o.done && !o.prefilling) return true;
        }
        return false;
    }

    void arm_snap(SequenceKVState* kv, uint32_t seq_id, const int32_t* ids, uint32_t cap_at) {
        if (armed_snap.active) snap_worker.note_drop(); // unreachable: snap_before_overwrite() ran before the pass
        armed_snap.active = true;
        armed_snap.kv     = kv;
        armed_snap.seq_id = seq_id;
        armed_snap.cap_at = cap_at;
        armed_snap.ids    = std::make_shared<const std::vector<int32_t>>(ids, ids + cap_at);
    }

    // Stages the armed snapshot's D2H on snap_stream and hands memcpy + hash + radix / SSD insertion to snap_worker.
    // Precondition: the worker is idle. Always disarms; errors are logged once and never reach a request.
    void submit_armed_snap() {
        const ArmedSnap as = std::exchange(armed_snap, ArmedSnap{});
        if (!as.active || !mid_snap.ready || as.kv == nullptr || as.kv->family == nullptr) return;
        reap_parked_slot(); // the previous job may have finished since the last reap
        const Qwen4StateCodec::MidSnapSource src = make_mid_snap_source(as.kv, as.ids->data(), as.cap_at);
        Qwen4StateCodec::Layout lay{};
        uint64_t                ev = 0u;
        Status st = codec->mirror_qsa_keys_to_pool_async(mid_snap.snap_io, *as.kv, as.cap_at);
        if (st.ok()) {
            st = codec->stage_snapshot_d2h_async(mid_snap.snap_io, *as.kv, &src, as.cap_at,
                                                 mid_snap.pinned_host.host_ptr, mid_snap.pinned_host.size, &lay);
        }
        if (st.ok()) st = mid_snap.snap_stream->record_event(&ev);
        if (!st.ok()) {
            (void)mid_snap.snap_stream->synchronize(); // part of the copies may already be enqueued
            snap_worker.note_error(st);
            return;
        }
        // The copies read mid_snap (overwritten by the next prompt) and slot state (reset by the next owner), so let
        // the DMA itself finish here: milliseconds, unlike the host work below.
        st = mid_snap.snap_stream->wait_event(ev);
        if (!st.ok()) {
            (void)mid_snap.snap_stream->synchronize();
            snap_worker.note_error(st);
            return;
        }
        const bool queued = snap_worker.try_submit([this, as, lay]() -> Status {
            RecurrentStateSnapshot snap;
            Q4_TRY(cache::AlignedBuffer::allocate(lay.total, &snap.payload)); // recycled pre-faulted buffer
            std::memcpy(snap.payload.ptr, mid_snap.pinned_host.host_ptr, static_cast<size_t>(lay.total));
            Qwen4StateCodec::describe_snapshot(lay, as.cap_at, &snap);
            codec->set_prebuilt_snapshot(as.kv, as.cap_at, std::move(snap));
            const Status cs = mgr->capture_prompt_snapshot(*as.kv, *mid_snap.snap_stream, as.ids->data(), as.cap_at);
            codec->clear_prebuilt_snapshot();
            return cs;
        });
        if (!queued) {
            snap_worker.note_drop();
            return;
        }
        if (const auto ps = snap_slots.begin(as.kv)) release_now(ps->seq_id, ps->kv, ps->state_idx);
        inflight_ids = as.ids;
    }

    // Publishes (or, if that would stall a decoding request behind a busy worker, drops) the armed snapshot.
    void flush_armed_snap(bool decoding) {
        switch (qwen4_snap_flush_action(armed_snap.active, snap_worker.busy(), decoding)) {
            case SnapFlushAction::None: return;
            case SnapFlushAction::WaitThenSubmit: snap_worker.wait_idle(); [[fallthrough]];
            case SnapFlushAction::Submit: submit_armed_snap(); return;
            case SnapFlushAction::Drop:
                armed_snap = ArmedSnap{};
                snap_worker.note_drop();
                return;
        }
    }

    // Before a prefill pass overwrites the mid_snap device checkpoint.
    void snap_before_overwrite() {
        if (r2_snap_offload_on) flush_armed_snap(any_decoding());
        else (void)poll_or_flush_pending_snap(/*force_wait=*/true);
    }

    // Before the worker itself uses the codec's capture path (it shares the prebuilt-snapshot binding with the job).
    void snap_wait_idle() {
        if (r2_snap_offload_on) snap_worker.wait_idle();
    }

    // Admission: make an earlier prompt's snapshot visible to this lookup ONLY when this prompt shares a resumable
    // prefix with the unpublished snapshot or when no free state slot remains. Otherwise let the background snap_worker
    // finish asynchronously so back-to-back disjoint prompts pay 0 ms TTFT wait.
    void snap_before_lookup(const int32_t* ids, uint32_t n) {
        const bool need_slot = free_states.empty();
        const auto shares    = [&](const std::shared_ptr<const std::vector<int32_t>>& o) {
            return o != nullptr && qwen4_common_prefix(o->data(), o->size(), ids, n, kResumeGranularity) ==
                                       kResumeGranularity;
        };
        if (armed_snap.active && (need_slot || shares(armed_snap.ids))) {
            snap_worker.wait_idle();
            submit_armed_snap();
        }
        if (need_slot || shares(inflight_ids)) snap_worker.wait_idle();
        reap_parked_slot();
    }

    // Completes the release of a finished request once the background job no longer reads its pages.
    void reap_parked_slot() {
        if (!r2_snap_offload_on || snap_worker.busy()) return;
        inflight_ids.reset();
        if (const auto ps = snap_slots.reap()) release_now(ps->seq_id, ps->kv, ps->state_idx);
    }

    // Shutdown: publish what is armed, join the background thread, release the parked slot.
    void snap_drain() {
        if (!r2_snap_offload_on) return;
        flush_armed_snap(/*decoding=*/false);
        snap_worker.stop();
        reap_parked_slot();
    }

    void release_now(uint32_t seq_id, SequenceKVState* kv, uint32_t state_idx) {
        if (kv != nullptr) kv->family = nullptr;
        free_states.push_back(state_idx);
        mgr->release_slot(seq_id);
    }

    void release(uint32_t seq_id, SequenceKVState* kv, uint32_t state_idx) {
        if (r2_snap_offload_on) {
            if (armed_snap.active && armed_snap.seq_id == seq_id) flush_armed_snap(any_decoding());
            reap_parked_slot();
            if (snap_slots.park(seq_id, kv, state_idx)) return; // still being captured: the job's end wakes the loop
            release_now(seq_id, kv, state_idx);
            return;
        }
        if (pending_snap.active && (pending_snap.kv == kv || pending_snap.seq_id == seq_id)) {
            (void)poll_or_flush_pending_snap(/*force_wait=*/true);
        }
        release_now(seq_id, kv, state_idx);
    }

    // Prefix lookup (when enabled) -> resume cursor. State was reset by acquire(); a hit restores it.
    Status lookup(SequenceKVState* kv, const int32_t* ids, uint32_t n, PrefixMatch* m) {
        *m = PrefixMatch{};
        if (!cfg.enable_prefix_cache) return Status::Ok();
        // Best-effort flush so a previous prompt's async snapshot is visible; never fail this request on a cache miss.
        if (r2_snap_offload_on) snap_before_lookup(ids, n);
        else (void)poll_or_flush_pending_snap(/*force_wait=*/true);
        Q4_TRY(mgr->lookup_and_restore(*kv, *stream, ids, n, m));
        std::lock_guard<std::mutex> lk(state_mu);
        metrics.prefix_cache_queries_tot += 1;
        if (m->matched_tokens > 0) metrics.prefix_cache_hits_total += 1;
        return Status::Ok();
    }

    // One trunk prefill chunk starting at *pos_io (<= max_rows <= R) on the 64-token grid.
    // Under R1 single-pass (rollback STATOR_NO_Q4_R1_SINGLE_PASS_SNAP=1), prompts with P % 64 != 0 run [pos..P)
    // in ONE 40-layer pass by checkpointing floor64(P) state into `mid_snap` via D2D (~0.29 ms) and deferring D2H +
    // radix insertion until AFTER token 0 is picked/emitted (when `defer_snap != nullptr`).
    template <class OnRows>
    Status prefill_one_pass(SequenceKVState* kv, Qwen4SlotState* st, const int32_t* ids, uint32_t P, uint32_t* pos_io,
                            uint32_t max_rows, bool capture, bool all_rows, bool collect, const SamplingParams* sp,
                            uint64_t seed, int32_t* tok, OnRows&& on_rows,
                            std::vector<std::vector<uint16_t>>* dumps = nullptr,
                            std::vector<uint16_t>* final_h = nullptr, DebugForwardResult* decisions = nullptr,
                            bool need_logits = true, bool capture_dflash = false,
                            uint32_t dflash_slot = UINT32_MAX, DeferredSnapInfo* defer_snap = nullptr) {
        if (defer_snap != nullptr) *defer_snap = DeferredSnapInfo{};
        uint32_t pos = *pos_io;
        if (pos >= P) return Status::Ok();
        const bool want_capture = capture && cfg.enable_prefix_cache;
        const bool allow_single_pass = want_capture && r1_single_pass_snap_on && !tp && !all_rows && !collect &&
                                       decisions == nullptr && ensure_mid_snap();
        const PrefillPassPlan plan =
            plan_single_pass_prefill(pos, P, max_rows, R, want_capture, allow_single_pass, mid_snap.ready);
        if (plan.rows == 0u) return Status::Ok();
        if (plan.mid_snap_rows > 0u || (plan.end_snap && defer_snap != nullptr && mid_snap.ready)) {
            // Ensure any previous prompt's async D2H has finished before mid_snap buffers are overwritten (best-effort).
            snap_before_overwrite();
        }
        if (plan.mid_snap_rows > 0u) qwen4_r1_note_single_pass_mid_snap();
        const uint32_t end  = plan.end;
        const bool     last = plan.is_last;
        PassReq p{};
        p.kv = kv; p.st = st; p.ids = ids + pos; p.pos0 = pos; p.rows = plan.rows; p.mode = Mode::Prompt;
        p.collect = collect; p.last_prompt = last; p.next_ids_ok = !last; p.decisions = decisions;
        p.capture_dflash_taps = capture_dflash;
        p.mid_snap_rows = plan.mid_snap_rows;
        if (collect && !sc.dump.valid()) Q4_TRY(alloc_dev(uint64_t(mc.num_layers) * R * W * 2u, &sc.dump));
        if (all_rows) {
            p.head = Head::All;
            Q4_TRY(run_pass(p, nullptr, 0, nullptr));
            for (uint32_t r0 = 0; r0 < p.rows; r0 += kLogitRowBlock) {
                const uint32_t n = std::min(kLogitRowBlock, p.rows - r0);
                Q4_TRY(logits_block(r0, n));
                on_rows(pos + r0, n, static_cast<const float*>(sc.logits.host_ptr));
            }
            if (last && tok != nullptr) {
                // Last evaluated block holds the last prompt row at index (rows - 1) % block.
                *tok = cpu_argmax(static_cast<const float*>(sc.logits.host_ptr) +
                                  size_t((p.rows - 1u) % kLogitRowBlock) * V);
            }
        } else if (last) {
            p.need_logits = need_logits; // all_rows / collect callers never reach here with need_logits == false
            Q4_TRY(pass_and_pick(p, sp, seed, tok));
        } else {
            Q4_TRY(run_pass(p, nullptr, 0, nullptr));
        }
        if (capture_dflash && dflash_leader()) {
            const uint32_t slot = (dflash_slot != UINT32_MAX) ? dflash_slot : slot_index_of(st);
            const uint64_t tap_bytes = uint64_t(p.rows) * dflash_num_taps * D * 2u;
            Q4_TRY(dflash->ingest_rows(*stream, slot, sc.dflash_taps.view(0, tap_bytes), pos, p.rows));
        }
        if (collect && dumps != nullptr) {
            const uint64_t lb = uint64_t(p.rows) * W;
            std::vector<uint16_t> tmp(static_cast<size_t>(lb));
            for (uint32_t l = 0; l < mc.num_layers; ++l) {
                Q4_TRY(stream->copy_d2h_async(tmp.data(), sc.dump.view(uint64_t(l) * R * W * 2u), lb * 2u));
                Q4_TRY(stream->synchronize());
                (*dumps)[l].insert((*dumps)[l].end(), tmp.begin(), tmp.end());
            }
            if (final_h != nullptr && all_rows) {
                std::vector<uint16_t> h(size_t(p.rows) * D);
                Q4_TRY(stream->copy_d2h_async(h.data(), sc.h.view(), uint64_t(p.rows) * D * 2u));
                Q4_TRY(stream->synchronize());
                final_h->insert(final_h->end(), h.begin(), h.end());
            }
        }
        if (plan.snap_at != 0u) {
            if (plan.mid_snap_rows > 0u) {
                if (defer_snap != nullptr && (last || r2_snap_offload_on)) {
                    // Serving path: mid_snap already holds exact floor64(P) state; defer D2H + insert until post-tok0.
                    defer_snap->ready  = true;
                    defer_snap->cap_at = plan.snap_at;
                    defer_snap->mid_ok = true;
                } else {
                    // Synchronous path (debug_forward / non-final chunk): capture immediately from mid_snap.
                    const Qwen4StateCodec::MidSnapSource src = make_mid_snap_source(kv, ids, plan.snap_at);
                    Q4_TRY(codec->mirror_qsa_keys_to_pool(io, *kv, plan.snap_at));
                    snap_wait_idle();
                    codec->set_mid_snap_source(&src);
                    const Status cs = mgr->capture_prompt_snapshot(*kv, *stream, ids, plan.snap_at);
                    codec->set_mid_snap_source(nullptr);
                    Q4_TRY(cs);
                }
            } else if (plan.end_snap) {
                if (defer_snap != nullptr && (last || r2_snap_offload_on) && mid_snap.ready) {
                    // P % 64 == 0 serving path: D2D clone into mid_snap (~0.29 ms) so decode can start immediately.
                    Q4_TRY(copy_end_state_to_mid_snap(st));
                    defer_snap->ready  = true;
                    defer_snap->cap_at = plan.snap_at;
                    defer_snap->mid_ok = true;
                } else {
                    snap_wait_idle();
                    Q4_TRY(codec->mirror_qsa_keys_to_pool(io, *kv, plan.snap_at));
                    Q4_TRY(mgr->capture_prompt_snapshot(*kv, *stream, ids, plan.snap_at));
                }
            }
        }
        *pos_io = end;
        return Status::Ok();
    }

    // Prompt rows [start, P): passes of <= R rows on the 64 grid, split at floor64(P) for the snapshot capture.
    // `on_rows(abs_row0, n, logits)` receives every row's logits when `all_rows` (Head::All); otherwise the final
    // pass picks the first generated token into *tok.
    template <class OnRows>
    Status prefill(SequenceKVState* kv, Qwen4SlotState* st, const int32_t* ids, uint32_t P, uint32_t start,
                   bool capture, bool all_rows, bool collect, const SamplingParams* sp, uint64_t seed, int32_t* tok,
                   OnRows&& on_rows, std::vector<std::vector<uint16_t>>* dumps = nullptr,
                   std::vector<uint16_t>* final_h = nullptr, DebugForwardResult* decisions = nullptr) {
        uint32_t pos = start;
        while (pos < P) {
            Q4_TRY(prefill_one_pass(kv, st, ids, P, &pos, R, capture, all_rows, collect, sp, seed, tok,
                                    on_rows, dumps, final_h, decisions));
        }
        return Status::Ok();
    }

    // =========================================================================================================
    // MTP speculative step (contract §8.4)
    // =========================================================================================================
    // Commit the first `n_commit` rows of a verify pass (n_commit = accepted drafts + 1, 1 <= n_commit <= R) by
    // flip-or-replay. All work is stream-ordered (no redundant host sync; finish() / slot reuse synchronises).
    // `xprev_saved`: the caller already enqueued the st->spec_xprev copy of verify row n_commit - 1 (v0.7 (C): it must be
    // taken BEFORE the deferred j = K MTP row, which reuses sc.X).
    // `skip_gdn` (v23 tree): the caller already committed every GDN layer's recurrent state + conv ring into the spare
    // halves (qw4_gdn_tree_commit / conv_commit); only the cursor flips remain.
    Status commit_verify(SequenceKVState* kv, Qwen4SlotState* st, uint32_t R_rows, uint32_t n_commit, uint32_t P_c,
                         const int32_t* committed_ids, bool xprev_saved = false, bool skip_mtp_qsa_tail = false,
                         bool skip_gdn = false) {
        const bool partial = n_commit < R_rows;
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim();
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        const uint32_t ih = mc.idx_heads, qk_w = (ih + 1u) * 128u;
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2;
        const uint32_t gdn_cur_cap = st->gdn_cur & 1u;
        const uint32_t conv_cur_cap = st->conv_cur & 1u;
        const uint32_t ple_cur_cap = st->ple_cur & 1u;

        auto record_commit = [&](const Qw4StepCtrl* d_ctrl) -> Status {
            if (mc.num_gdn() > 0 && partial && !skip_gdn) {
                for (uint32_t g = 0; g < mc.num_gdn(); ++g) {
                    const BufferView tape = st->gdn_tape.slice(uint64_t(g) * kGdnTapeRows * trb, uint64_t(n_commit) * trb);
                    GdnReplayArgs ra{};
                    ra.tape = tape; ra.state_in = st->gdn_state[gdn_cur_cap].slice(g * ss, ss);
                    ra.state_out = st->gdn_state[gdn_cur_cap ^ 1u].slice(g * ss, ss);
                    ra.accepted = n_commit; ra.hv = Hv; ra.hk = Hk; ra.tape_row_bytes = trb;
                    Q4_TRY(k.gdn_replay(*stream, ra));
                    RingCommitArgs rc{};
                    rc.old_state = st->gdn_conv[conv_cur_cap].slice(g * cs, cs);
                    rc.rows = tape; rc.new_state = st->gdn_conv[conv_cur_cap ^ 1u].slice(g * cs, cs);
                    rc.lags = 3; rc.channels = C; rc.accepted = n_commit; rc.src_row_bytes = trb;
                    rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                    Q4_TRY(k.ring_commit(*stream, rc));
                }
            }
            if (mc.ple.present && partial) {
                RingCommitArgs rc{};
                rc.old_state = st->ple_ring[ple_cur_cap]; rc.rows = sc.ple_gn.view();
                rc.new_state = st->ple_ring[ple_cur_cap ^ 1u]; rc.lags = kPleConvLags; rc.channels = W;
                rc.accepted = n_commit; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0;
                Q4_TRY(k.ring_commit(*stream, rc));
            }
            // QSA tails: trunk full layers from the kept per-layer indexer-k rows, MTP from its draft rows.
            for (uint32_t f = 0; f < mc.num_full(); ++f) {
                const BufferView keep = sc.qk_keep.view(uint64_t(f) * kRowsPerStepMax * qk_w * 2u + uint64_t(ih) * 128u * 2u);
                QsaTailCommitArgs tc{};
                tc.k_rows = keep; tc.tail = st->qsa_tail.slice(f * tail_bytes, tail_bytes); tc.pos0 = P_c;
                tc.accepted = n_commit; tc.k_stride = qk_w;
                Q4_TRY(d_ctrl ? qw4_qsa_tail_commit_ctrl(*stream, d_ctrl, tc) : k.qsa_tail_commit(*stream, tc));
            }
            if (!skip_mtp_qsa_tail) {
                QsaTailCommitArgs tc{};
                tc.k_rows = sc.mtp_krows.view(); tc.tail = st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes);
                tc.pos0 = P_c; tc.accepted = n_commit; tc.k_stride = kQsaDim;
                Q4_TRY(d_ctrl ? qw4_qsa_tail_commit_ctrl(*stream, d_ctrl, tc) : k.qsa_tail_commit(*stream, tc));
            }
            // Pre-mixer stream of the last committed row is Xprev for the next draft.
            if (!xprev_saved) {
                Q4_TRY(stream->copy_d2d_async(st->spec_xprev, sc.X.view(uint64_t(n_commit - 1u) * W * 2u), uint64_t(W) * 2u));
            }
            return Status::Ok();
        };

        const bool has_layers = mc.num_gdn() > 0 || mc.ple.present || mc.num_full() > 0;
        const uint32_t slot_idx = slot_index_of(st);
        const bool use_graph = has_layers && slot_idx < 256u && graphs_on() && commit_graph_enabled();
        if (use_graph) {
            Qw4StepCtrl ctrl = qw4_make_step_ctrl(P_c, R_rows, mc.budget_groups());
            ctrl.accepted = n_commit;
            const uint8_t cur_flags = partial
                ? static_cast<uint8_t>(gdn_cur_cap | (conv_cur_cap << 1) | (ple_cur_cap << 2))
                : 0u;
            GraphKey key{};
            key.step_kind = kCommitVerifyStepKind;
            key.rows = static_cast<uint16_t>(n_commit);
            key.batch_bucket = static_cast<uint16_t>(R_rows);
            key.spec_mode = static_cast<uint8_t>(slot_idx & 0xFFu);
            key.flags = static_cast<uint8_t>(cur_flags | (xprev_saved ? 8u : 0u) | (skip_mtp_qsa_tail ? 16u : 0u) |
                                             (skip_gdn ? 32u : 0u));
            const Qw4StepCtrl* d_ctrl = graph_runner.device_ctrl();
            Q4_TRY(tp_before_capture(key, true));
            Q4_TRY(graph_runner.run_step(*stream, key, ctrl, [&]() { return record_commit(d_ctrl); }));
        } else {
            Q4_TRY(record_commit(nullptr));
        }

        if (mc.num_gdn() > 0) {
            st->gdn_cur ^= 1u;   // full accept: the verify pass already wrote the post-R state into the spare half
            st->conv_cur ^= 1u;
        }
        if (mc.ple.present) st->ple_cur ^= 1u;
        for (uint32_t i = 0; i < n_commit; ++i) {
            st->ple_ctx[0] = st->ple_ctx[1];
            st->ple_ctx[1] = committed_ids[i];
        }
        mgr->commit_open(*kv, n_commit);
        kv->seq_len = P_c + n_commit;
        if (async_commit_enabled()) {
            async_commit_inflight = true;
            async_tail_inflight   = xprev_saved;
        } else {
            Q4_TRY(commit_wait());
        }
        return Status::Ok();
    }

    // One MTP draft row (rows = 1) at MTP position pos_p1 = (trunk position p) + 1 for chain step j.
    // `want_logits = false` is the trailing row at position P_c + K: it only completes the MTP KV / QSA state / indexer-k row
    // for the full-acceptance case (n_commit == K + 1), so the MTP plane has no hole before the next step's first row.
    // v0.7 (C): spec_step runs it only after a full-accept verdict (it reads mtp_yprime / draft_tok[K] / mtp_pos[K] /
    // mtp_tail_work / the MTP KV plane, none of which the trunk verify pass touches).
    // Draft-head choice of one chain step (identical for every j < K of a step: the shortlist guard only changes
    // after the verdict). `flags` is the GraphKey::flags encoding shared by the per-step and the chain graphs.
    struct DraftPlan {
        bool     use_nvfp4   = false;
        bool     use_screen  = false;
        bool     want_margin = false; // v0.19 MTP_CONF_DEPTH: NVFP4 draft head also writes sc.draft_margin[j]
        bool     fit_grid    = false; // v0.19 MTP_DRAFT_FAST: NVFP4 draft pass on the co-resident-fit grid
        bool     fused_head  = false; // v0.20 MTP_DRAFT_V2: NVFP4 draft head as ONE launch (pass + fused final)
        uint32_t shortlist_n = 0;
        uint8_t  flags       = 0;
    };
    DraftPlan draft_plan(const Active& a, bool greedy, bool want_logits) const {
        DraftPlan dp;
        // v0.7 (B): greedy drafts take the single-pass NVFP4 lm_head argmax. Draft tokens only steer acceptance (every
        // draft is re-checked by the exact verify pass), so T = 0 target parity is unaffected. T > 0 keeps exact logits.
        // v24 TP2_HEADSCREEN (live, read ONCE per step here): TP = 2 runs the same heads over its lm_head shard (the
        // NVFP4 head merged by the draft top-2 all-reduce => token AND margin BITWISE == TP = 1 on the same h; the screen
        // merged in mode A); STATOR_NO_V24_TP2_HEADSCREEN=1 => use_nvfp4 = use_screen = false: the v23 exact TP head.
        // Every input is identical on both ranks (startup-symmetric head_screen state, same env, the shortlist guard
        // driven by the emitted tokens), so both ranks enqueue the same collectives.
        const bool hs_ok = !tp || tp2_headscreen_v24_enabled();
        dp.use_nvfp4  = greedy && want_logits && head_screen.draft_valid() && nvfp4_draft_head_enabled() && hs_ok;
        dp.use_screen = !dp.use_nvfp4 && greedy && want_logits && head_screen.valid() &&
                        Qwen4CudaGraphRunner::head_screen_enabled() && hs_ok;
        // v0.19 (both live flags, read ONCE per step here and frozen into the graph key bits): margins are pure
        // side outputs and the fit grid is BITWISE neutral, so the draft tokens are identical either way.
        dp.want_margin = dp.use_nvfp4 && sc.draft_margin.valid() && mtp_conf_depth_v19_enabled();
        dp.fit_grid    = dp.use_nvfp4 && mtp_draft_fast_v19_enabled();
        // v0.20 (live flag, read ONCE per step here and frozen into the graph key bit): the fused single-launch head
        // writes BITWISE the same token / margin, so the draft chain is identical either way.
        dp.fused_head  = dp.use_nvfp4 && mtp_draft_v2_v20_enabled();
        const uint32_t shortlist_raw = dp.use_nvfp4 ? a.shortlist_guard.effective_shortlist_n() : 0u;
        dp.shortlist_n = (shortlist_raw > 0u && shortlist_raw + kDraftShortlistTailRows < V) ? shortlist_raw : 0u;
        const uint8_t sl_bits = dp.shortlist_n == 0u ? 0u
                                                     : (dp.shortlist_n == 32768u ? 1u
                                                                                 : (dp.shortlist_n == 65536u ? 2u : 3u));
        dp.flags = static_cast<uint8_t>((dp.use_screen ? 1u : 0u) | (dp.use_nvfp4 ? 2u : 0u) | (sl_bits << 2) |
                                        (dp.want_margin ? kMtpDraftFlagMargin : 0u) |
                                        (dp.fit_grid ? kMtpDraftFlagFitGrid : 0u) |
                                        (dp.fused_head ? kMtpDraftFlagFusedHead : 0u));
        return dp;
    }

    // Enqueue the kernels of MTP row j at position pos_row (token draft_tok[j], position mtp_pos[j], Xprev `xprev`).
    // `probe_h0` (v23 tree, greedy steps only, folded into the graph keys): row j = 0 additionally saves its mixer
    // output h into tree.h0 so the depth-1 top-2 / probabilities can be computed after the chain when confidence is low.
    Status record_mtp_draft(Active& a, uint32_t j, uint32_t pos_row, const BufferView& xprev, const DraftPlan& dp,
                            bool greedy, bool want_logits, const Qw4StepCtrl* d_ctrl, bool probe_h0 = false) {
        Q4_TRY(encode_mtp_fuse(1, xprev, sc.draft_tok.view(uint64_t(j) * 4u)));
        PassReq mp{};
        mp.kv = a.kv; mp.st = a.st; mp.ids = nullptr; mp.pos0 = pos_row; mp.rows = 1; mp.mode = Mode::MtpDraft;
        mp.pos = sc.mtp_pos.view(uint64_t(j) * 12u); mp.pos_stride = 1;
        mp.tail_override = sc.mtp_tail_work.view();
        mp.krow_keep = sc.mtp_krows.view(uint64_t(j) * kQsaDim * 2u, uint64_t(kQsaDim) * 2u);
        Q4_TRY(encode_layer(mp, w->mtp.layer, UINT32_MAX, d_ctrl));
        // Y' (pre-mixer stream) chains into the next step; the mixed h feeds lm_head for the draft logits.
        Q4_TRY(stream->copy_d2d_async(sc.mtp_yprime[j & 1u].view(), sc.X.view(), uint64_t(W) * 2u));
        if (!want_logits) return Status::Ok();
        Q4_TRY(hc_read(w->mtp.mixer, 0, 1, false, sc.h.view()));
        if (probe_h0 && j == 0u && tree.h0.valid()) {
            Q4_TRY(stream->copy_d2d_async(tree.h0.view(), sc.h.view(), uint64_t(D) * 2u));
        }
        // v0.19: margin of draft d_{j+1} -> sc.draft_margin[j] (j < K <= kMaxSpecDraft); BufferView{} => v0.18 kernels.
        const BufferView margin = (dp.use_nvfp4 && dp.want_margin && j < kMaxSpecDraft)
                                      ? sc.draft_margin.view(uint64_t(j) * sizeof(float), sizeof(float))
                                      : BufferView{};
        const BufferView next_tok = sc.draft_tok.view(uint64_t(j + 1u) * 4u, 4u);
        if (tp) {
            // TP = 2 (the TP branch comes FIRST: the TP = 1 heads below would write LOCAL shard ids into draft_tok).
            // dp.use_nvfp4 / dp.use_screen imply greedy && want_logits (draft_plan).
            if (dp.use_nvfp4) {
                // v24: NVFP4 draft head over this rank's share of the TP = 1 scan set (shortlist head / special-token
                // tail split by tp_draft_scan_range; EXPLICIT tail_rows, never the legacy default) -> 16 B local top-2
                // record -> draft top-2 all-reduce => draft token (+ margin) BITWISE the TP = 1 head on the same h,
                // written identically on both ranks (the margin feeds the host's K / K_verify after commit_wait()).
                // A rank whose shard holds no scanned row launches nothing and contributes the "none" record.
                v24_count(kV24DraftNvfp4);
                const TpDraftScan dscan = tp_draft_scan_range(w->tp_layout(), dp.shortlist_n);
                if (!dscan.skip) {
                    Q4_TRY(qw4_head_screen_draft_nvfp4(*stream, head_screen, sc.h.view(), sc.tp_ids.view(0, 4u),
                                                       dscan.head_rows, BufferView{}, dp.fit_grid, dp.fused_head,
                                                       sc.tp_draft_top2.view(0, kTpDraftTop2Bytes), dscan.tail_rows));
                }
                TpDraftTop2Args da{};
                da.local_top2 = dscan.skip ? BufferView{} : sc.tp_draft_top2.view(0, kTpDraftTop2Bytes);
                da.packed = sc.tp_pk.view(); da.gathered = sc.tp_pg.view(); da.out_token = next_tok;
                da.out_margin = margin; da.out_top2 = BufferView{};
                return qw4_tp_draft_top2_allreduce(*comm, *stream, w->tp_layout(), da);
            }
            if (dp.use_screen) {
                v24_count(kV24DraftScreen);
                return tp_head_screen_top1(sc.h.view(), next_tok);
            }
            // v23: greedy => exact vocab-parallel argmax straight into draft_tok[j + 1] (next row's device input, same
            // token as the TP = 1 exact head); T > 0 => merged q logits.
            if (greedy) {
                v24_count(kV24DraftExact);
                return tp_head_top1(sc.h.view(), 1u, next_tok, false);
            }
            return tp_head_logits(sc.h.view(), 1u, sc.draft_logits.view(uint64_t(j) * V * 4u, uint64_t(V) * 4u), false);
        }
        if (dp.use_nvfp4) {
            return qw4_head_screen_draft_nvfp4(*stream, head_screen, sc.h.view(),
                                               sc.draft_tok.view(uint64_t(j + 1u) * 4u), dp.shortlist_n, margin,
                                               dp.fit_grid, dp.fused_head);
        }
        if (dp.use_screen) {
            return qw4_head_screen_candidates(*stream, head_screen, w->lm_head, sc.h.view(),
                                              sc.draft_tok.view(uint64_t(j + 1u) * 4u));
        }
        const BufferView dl = sc.draft_logits.view(uint64_t(j) * V * 4u, uint64_t(V) * 4u);
        Q4_TRY(gemv(sc.h.view(), w->lm_head, dl, 1, V, D, false, /*out_f32=*/true));
        if (greedy) {
            // Greedy draft token stays on the device: it is the next step's embedding input (no host sync in the chain).
            SamplingParams g;
            const SamplerDispatchParams q = sampler_params(dl, sc.draft_tok.view(uint64_t(j + 1u) * 4u), 1, g, 0, 0);
            return st_dispatch_sample_greedy(*stream, q);
        }
        return Status::Ok();
    }

    // `dp` == draft_plan(a, greedy, want_logits), computed ONCE per spec step by the caller (v0.19: the margin /
    // fit-grid flags of every row of a step, and the host's margin-validity decision, come from the same env read).
    Status encode_mtp_draft_step(Active& a, uint32_t j, uint32_t P_c, const SamplingParams& sp, bool want_logits,
                                 const DraftPlan& dp, bool probe_h0 = false) {
        Qwen4SlotState* st = a.st;
        const uint32_t pos_row = P_c + j;
        const BufferView xprev = j == 0 ? st->spec_xprev : sc.mtp_yprime[(j - 1u) & 1u].view();
        const bool greedy = sp.temperature <= 0.0f;
        const bool use_graph = greedy && graphs_on();
        const bool probe = probe_h0 && j == 0u && want_logits;
        if (use_graph) {
            Qw4StepCtrl ctrl = qw4_make_step_ctrl(pos_row, 1u, mc.budget_groups());
            ctrl.page_table = a.kv->full_page_table_gpu.dev_ptr<const int32_t>();
            // v24 TP = 2: dp.flags already carries the NVFP4 / screen head choice; tp_key_bits adds the ROCE_FAST gate
            // (the MTP layer's AllReduce + HcWrite) and the sharded-head bit (batch_bucket bits 8 / 9, TP = 2 only).
            const uint16_t tp_bits = tp_key_bits(dp.use_nvfp4 || dp.use_screen);
            GraphKey key{};
            key.step_kind = 2u; // MtpDraft
            key.rows = static_cast<uint16_t>(j);
            key.batch_bucket = static_cast<uint16_t>((want_logits ? 1u : 0u) | (probe ? 2u : 0u) | tp_bits);
            key.spec_mode = static_cast<uint8_t>(a.state_idx & 0xFFu);
            key.flags = dp.flags;
            const Qw4StepCtrl* d_ctrl = graph_runner.device_ctrl();
            Q4_TRY(tp_before_capture(key, true));
            return graph_runner.run_step(*stream, key, ctrl, [&]() {
                tp_note_graph_record(tp_bits);
                return record_mtp_draft(a, j, pos_row, xprev, dp, greedy, want_logits, d_ctrl, probe);
            });
        }
        return record_mtp_draft(a, j, pos_row, xprev, dp, greedy, want_logits, nullptr, probe);
    }

    // v0.18 (rollback STATOR_NO_V18_MTP_CHAIN_GRAPH=1, re-read per step): greedy prepare_chain + K draft rows (j < K)
    // as ONE CUDA graph keyed (kMtpChainStepKind, K, slot, draft flags). The graph's first kernel expands the runner's
    // base ctrl (P_c, page table, anchor) into per-step ctrls on device; each row then records exactly the kernels /
    // arguments of its per-step draft graph with an identical ctrl => bitwise-identical draft tokens and MTP state.
    // *done = false (nothing enqueued) when not applicable; the caller then runs the per-step path.
    // v0.19 MTP_DRAFT_FAST (`fold_tail`): the per-step mtp_tail_work <- qsa_tail[num_full] refresh (a separate stream
    // memcpy ahead of the graph launch in v0.18) is recorded as the graph's FIRST node instead (same source / size /
    // destination: like spec_xprev, the slot's qsa_tail is a per-slot buffer and spec_mode = slot keys the graph), so
    // the chain is one launch. Without fold_tail the copy is enqueued right before the launch (the v0.18 order).
    // On *done == false NOTHING (not even the tail copy) was enqueued.
    Status encode_mtp_chain_graph(Active& a, uint32_t K, uint32_t P_c, int32_t anchor, const DraftPlan& dp,
                                  bool fold_tail, bool* done, bool probe_h0 = false) {
        *done = false;
        if (K == 0u || K > kMaxMtpK || !mtp_chain_graph_v18_enabled() || !graphs_on() ||
            !mtp_opt.use_device_verdict() || !sc.mtp_chain_ctrl.valid() || a.state_idx >= 256u) {
            return Status::Ok();
        }
        const uint64_t   tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2;
        const BufferView tail_src   = a.st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes);
        if (!fold_tail) {
            Q4_TRY(stream->copy_d2d_async(sc.mtp_tail_work.view(), tail_src, tail_bytes));
        }
        const uint32_t bg = mc.budget_groups();
        Qw4StepCtrl ctrl = qw4_make_step_ctrl(P_c, 1u, bg);
        ctrl.page_table = a.kv->full_page_table_gpu.dev_ptr<const int32_t>();
        ctrl.reserved0 = static_cast<uint32_t>(anchor);
        // v24 TP = 2 only: batch_bucket bits 8 / 9 (sharded draft head, ROCE_FAST), as the per-step draft key.
        const uint16_t tp_bits = tp_key_bits(dp.use_nvfp4 || dp.use_screen);
        GraphKey key{};
        key.step_kind = kMtpChainStepKind;
        key.rows = static_cast<uint16_t>(K);
        key.batch_bucket = static_cast<uint16_t>(1u | (probe_h0 ? 2u : 0u) | tp_bits); // bit 1: v23 depth-1 h0 probe
        key.spec_mode = static_cast<uint8_t>(a.state_idx & 0xFFu);
        key.flags = static_cast<uint8_t>(dp.flags | (fold_tail ? kMtpDraftFlagFoldTail : 0u));
        const Qw4StepCtrl* base = graph_runner.device_ctrl();
        const auto* chain = sc.mtp_chain_ctrl.view().dev_ptr<const Qw4StepCtrl>();
        Q4_TRY(tp_before_capture(key, true));
        Q4_TRY(graph_runner.run_step(*stream, key, ctrl, [&]() -> Status {
            tp_note_graph_record(tp_bits);
            if (fold_tail) {
                Q4_TRY(stream->copy_d2d_async(sc.mtp_tail_work.view(), tail_src, tail_bytes));
            }
            Q4_TRY(dispatch_mtp_chain_ctrl(*stream, base, sc.mtp_chain_ctrl.view(), sc.mtp_pos.view(),
                                           sc.draft_tok.view(), K, bg));
            for (uint32_t j = 0; j < K; ++j) {
                const BufferView xprev = j == 0 ? a.st->spec_xprev : sc.mtp_yprime[(j - 1u) & 1u].view();
                Q4_TRY(record_mtp_draft(a, j, P_c + j, xprev, dp, /*greedy=*/true, /*want_logits=*/true, chain + j,
                                        probe_h0));
            }
            return Status::Ok();
        }));
        *done = true;
        return Status::Ok();
    }
    static_assert(kMtpChainStepKind != kBatchDecodeStepKind && kMtpChainStepKind != kCommitVerifyStepKind &&
                      kMtpChainStepKind > 2u,
                  "MTP chain GraphKey::step_kind must not collide with decode/verify/draft/batch/commit");

    // MTP depth of the next spec step (precedence, all live env reads): STATOR_TEST_V18_MTP_K_CYCLE test hook > fixed
    // v0.1 depth (STATOR_NO_V02_MTP) > STATOR_NO_V18_MTP_ADAPT_K3=1 (engine-global v0.9 tracker) >
    // STATOR_NO_V19_MTP_CONF_DEPTH=1 (v0.18 per-request K3 controller, K <= 3) > v0.19 / v0.20 per-request confidence
    // controller (K <= 7; K <= 5 under STATOR_NO_V20_MTP_K7=1, read live by conf_ceiling()). STATOR_QWEN4_MTP_K =
    // 1..7 / 0 pins / disables through select_k_conf / select_k_k3 too (conf_ceiling() == k3_ceiling() == 0 outside
    // the adaptive mode => select_k). Every K <= kMaxSpecDraft = 7 fits the step buffers (draft_tok / mb_tok
    // kRowsPerStepMax + 1, mtp_pos 3 r, verdict kMaxMtpK + 2, chain ctrl kMaxMtpK + 1, draft_margin kMaxSpecDraft) and
    // the verify graphs key on R = K + 1 <= kRowsPerStepMax.
    uint32_t select_spec_k(const Active& a, uint32_t cap) const {
        const MtpKCycle cyc = parse_mtp_k_cycle(std::getenv("STATOR_TEST_V18_MTP_K_CYCLE"));
        if (cyc.len != 0u) return std::min(cyc.at(a.mtp_steps), cap);
        if (!mtp_opt.is_v02_enabled()) return std::min(spec_k, cap);
        if (!mtp_adapt_k3_v18_enabled()) return mtp_opt.select_k(cap);
        if (mtp_conf_depth_v19_enabled()) return mtp_opt.select_k_conf(cap, a.confk);
        return mtp_opt.select_k_k3(cap, a.k3);
    }

    // v0.22: replay any trunk positions skipped during prompt-lookup steps through mtp.layers.0 so its KV cache
    // and QSA tail catch up before a GPU MTP draft chain runs (uses encode_mtp_fuse + encode_mtp_layer_kv_only).
    Status flush_mtp_catchup(Active& a, SlotLookup& sl) {
        const uint32_t row_bytes = W * 2u;
        const uint32_t cap = sl.sync.capacity();
        const uint32_t max_chunk = std::min<uint32_t>(R, cap);
        while (sl.sync.needs_catchup()) {
            MtpCatchupSpan span{};
            const uint32_t m = sl.sync.consume_mtp_catchup(max_chunk, &span);
            if (m == 0u) break;
            Q4_TRY(sync_async_commit());
            Q4_TRY(mgr->ensure_capacity(*a.kv, std::min(span.end_pos, cfg.max_model_len)));
            for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *a.kv, f);
            const uint32_t slot0 = span.xprev_slots[0];
            const uint32_t n1 = std::min<uint32_t>(m, cap - slot0);
            Q4_TRY(stream->copy_d2d_async(sc.normed.view(), sl.xprev_ring.view(uint64_t(slot0) * row_bytes),
                                          uint64_t(n1) * row_bytes));
            if (n1 < m) {
                const uint32_t n2 = m - n1;
                Q4_TRY(stream->copy_d2d_async(sc.normed.view(uint64_t(n1) * row_bytes), sl.xprev_ring.view(),
                                              uint64_t(n2) * row_bytes));
            }
            auto* ids = static_cast<int32_t*>(sc.mtp_ids.host_ptr);
            auto* pos = static_cast<int32_t*>(sc.mtp_pos.host_ptr);
            for (uint32_t r = 0; r < m; ++r) {
                ids[r] = span.tokens[r];
                for (uint32_t ax = 0; ax < 3u; ++ax) {
                    pos[size_t(ax) * R + r] = static_cast<int32_t>(span.start_pos + r);
                }
            }
            Q4_TRY(encode_mtp_fuse(m, sc.normed.view(), sc.mtp_ids.view()));
            PassReq mp{};
            mp.kv = a.kv; mp.st = a.st; mp.pos0 = span.start_pos; mp.rows = m; mp.mode = Mode::Prompt; mp.head = Head::None;
            mp.pos = sc.mtp_pos.view(); mp.pos_stride = R; mp.collect = false;
            if (mtp_prefill_kv_only_enabled() && w->mtp.layer.full) {
                Q4_TRY(encode_mtp_layer_kv_only(mp, w->mtp.layer));
            } else {
                Q4_TRY(encode_layer(mp, w->mtp.layer));
            }
            g_v22_prompt_lookup_catchup_rows.fetch_add(m, std::memory_order_relaxed);
            Q4_TRY(commit_wait());
        }
        return Status::Ok();
    }

    // =========================================================================================================
    // v23 confidence-adaptive tree speculation (qwen4_tree_spec.hpp; rollback STATOR_NO_V23_TREE_SPEC=1, live)
    // =========================================================================================================
    // A tree step replaces the linear verify of one MTP spec step when the depth-1 draft is uncertain (p1 < 0.80) and
    // its runner-up is strong (p2 >= 0.15): the MTP chain [anchor, d_1 .. d_K] plus the depth-1 sibling (top-2) are
    // verified in ONE R <= kGdnTapeRows row tree pass, the verdict picks the longest accepted root-to-node path, and the
    // trunk / MTP state is committed along that path only. Every other step (prompt-lookup hits, confident chains,
    // TP > 1, max_draft_k < 2, rollback) is the untouched v0.22 linear path.
    static constexpr float kTreeMarginGate = 2.5f; // NVFP4 depth-1 margin above which p2 < 0.15 for sure (+ slack)

    static bool tree_mode_b_ok(const SamplingParams& sp) noexcept {
        // The tree verdict samples softmax(l / T) itself: only unfiltered Mode B targets match the linear sampler's.
        return sp.temperature > 0.0f && std::isfinite(sp.temperature) && sp.top_k <= 0 && sp.top_p >= 1.0f &&
               sp.min_p <= 0.0f && sp.logit_bias.empty();
    }

    // Lazily allocates the tree scratch (first tree-eligible step). OomGuard-checked; buffers are tracked in
    // scratch_bytes / the residency audit like every other scratch buffer and are freed with the engine.
    Status ensure_tree_scratch() {
        if (tree.ready) return Status::Ok();
        const uint64_t ss   = mc.num_gdn() > 0 ? uint64_t(mc.lin_v_heads) * 128u * 128u * 4u : 0u;
        const uint64_t ring = mc.ple.present ? uint64_t(kPleConvLags) * W * 2u : 0u;
        const uint64_t qsa  = uint64_t(kQsaRatio) * kQsaDim * 2u;
        const uint64_t need = 2u * ss + 2u * ring + uint64_t(D) * 2u + qsa + uint64_t(kQsaDim) * 2u +
                              sizeof(TreePlan) + sizeof(TreeVerdict);
        Q4_TRY(OomGuard::check_budget(need, OomGuard::recommended_os_reserve_bytes(), "qwen4 v23 tree scratch"));
        const uint64_t before = scratch_bytes;
        if (ss > 0u) {
            Q4_TRY(alloc_dev(ss, &tree.gdn_s0));
            Q4_TRY(alloc_dev(ss, &tree.gdn_s1));
        }
        if (ring > 0u) {
            Q4_TRY(alloc_dev(ring, &tree.ple_ring));
            Q4_TRY(alloc_dev(ring, &tree.ple_junk));
        }
        Q4_TRY(alloc_dev(uint64_t(D) * 2u, &tree.h0));
        Q4_TRY(alloc_dev(qsa, &tree.qsa_tail));
        Q4_TRY(alloc_dev(uint64_t(kQsaDim) * 2u, &tree.qsa_save));
        Q4_TRY(alloc_host(sizeof(TreePlan), &tree.plan));
        Q4_TRY(alloc_host(sizeof(TreeVerdict), &tree.verdict));
        Q4_TRY(stream->synchronize()); // alloc_dev's zero fills
        tree.bytes = scratch_bytes - before;
        tree.ready = true;
        return Status::Ok();
    }

    // Static gates of a tree-capable MTP step (checked before the draft chain; allocates the scratch on first use).
    // Paired ABBA on GB10 (#536) showed single-Spark tree probing regresses mixed decode (-8%..-16%) vs linear K<=7,
    // so v23 tree speculation is opt-in via STATOR_V23_TREE_SPEC=1 while keeping STATOR_NO_V23_TREE_SPEC=1 live.
    bool tree_step_eligible(const Active& a, const SamplingParams& sp, bool greedy, uint32_t K_draft) {
        if (dual_drafter_on || !qw4_env_flag_set("STATOR_V23_TREE_SPEC") || !tree_spec_v23_enabled() ||
            cfg.tp_size != 1u || cfg.spec.max_draft_k < 2u || K_draft == 0u || tree.failed ||
            a.state_idx >= slot_lookup.size() || !slot_lookup[a.state_idx].sync.can_use_mtp()) {
            return false;
        }
        if (!greedy && !tree_mode_b_ok(sp)) return false;
        if (!tree.ready && !ensure_tree_scratch().ok()) {
            tree.failed = true; // never retried: the linear path is always available
            return false;
        }
        return true;
    }

    // Depth-1 candidates from one draft row: p(tok1) and the best distinct runner-up (lowest id on ties; NaN never wins).
    // `is_prob`: row already holds probabilities (T > 0 q); else F32 logits -> softmax (T = 1 draft confidence).
    bool depth1_top2(const float* row, bool is_prob, int32_t tok1, int32_t* tok2, float* p1, float* p2) const {
        int32_t best = -1;
        float   bv   = 0.0f;
        double  mx   = -std::numeric_limits<double>::infinity();
        for (uint32_t i = 0; i < V; ++i) {
            const float v = row[i];
            if (std::isnan(v)) continue;
            mx = std::max(mx, double(v));
            if (static_cast<int32_t>(i) != tok1 && (best < 0 || v > bv)) {
                best = static_cast<int32_t>(i);
                bv   = v;
            }
        }
        if (best < 0 || std::isnan(row[tok1]) || !std::isfinite(mx)) return false;
        if (is_prob) {
            *p1 = row[tok1];
            *p2 = bv;
        } else {
            double se = 0.0;
            for (uint32_t i = 0; i < V; ++i) {
                if (!std::isnan(row[i])) se += std::exp(double(row[i]) - mx);
            }
            *p1 = static_cast<float>(std::exp(double(row[tok1]) - mx) / se);
            *p2 = static_cast<float>(std::exp(double(bv) - mx) / se);
        }
        *tok2 = best;
        return true;
    }

    // Canonical row layout of a built plan: the main chain (root -> tree_plan_main_leaf) on rows 0 .. n_chain - 1 in
    // depth order, then every other node in builder order. Only leaves hanging directly off the chain are supported
    // (the step branches at depth 1 only). The chain therefore keeps the row-order fast paths (PLE conv / n-grams, QSA
    // compress + tails, KV rows, committed rows) and only the leaves need path-aware treatment.
    static bool tree_canonicalize(const TreePlan& in, TreePlan* out, uint32_t* n_chain) noexcept {
        const int32_t R = in.num_nodes;
        if (R < 2 || R > static_cast<int32_t>(kTreeMaxNodes)) return false;
        int32_t order[kTreeMaxNodes];
        int32_t new_of[kTreeMaxNodes];
        bool    on[kTreeMaxNodes] = {};
        int32_t n = 0, cur = 0;
        order[n++] = 0;
        on[0]      = true;
        for (;;) {
            int32_t next = -1;
            for (int32_t c = cur + 1; c < R; ++c) {
                if (static_cast<int32_t>(in.parent[c]) == cur) {
                    next = c;
                    break;
                }
            }
            if (next < 0) break;
            order[n++] = next;
            on[next]   = true;
            cur        = next;
        }
        const int32_t nc = n;
        for (int32_t r = 1; r < R; ++r) {
            if (!on[r]) order[n++] = r;
        }
        for (int32_t i = 0; i < R; ++i) new_of[order[i]] = i;
        int8_t  par[kTreeMaxNodes];
        int32_t tok[kTreeMaxNodes];
        float   pr[kTreeMaxNodes];
        for (int32_t i = 0; i < R; ++i) {
            const int32_t o = order[i];
            par[i] = i == 0 ? int8_t(-1) : static_cast<int8_t>(new_of[static_cast<int32_t>(in.parent[o])]);
            tok[i] = in.token_ids[o];
            pr[i]  = in.draft_probs[o];
            if (i >= nc && (par[i] < 0 || par[i] >= nc || in.num_children[o] != 0)) return false;
        }
        if (!tree_plan_from_parents(par, static_cast<uint32_t>(R), tok, pr, kTreeKeepAuto, out) ||
            !validate_tree_plan(*out) || out->keep_node != nc - 1) {
            return false;
        }
        *n_chain = static_cast<uint32_t>(nc);
        return true;
    }

    // One tree step after the MTP draft chain ran (draft_tok[1 .. K_draft], margins / q rows on the host). *done = false
    // (nothing enqueued, no state touched) => the caller runs the linear verify unchanged.
    Status tree_spec_step(Active& a, const SamplingParams& sp, bool greedy, uint32_t K_draft, uint32_t K_verify,
                          bool mvalid, uint32_t mmil_draft, bool defer_tail, const DraftPlan& dp_rows,
                          const DraftPlan& dp_tail, uint32_t P_c, int32_t anchor, std::vector<int32_t>* emitted,
                          bool* done) {
        *done = false;
        Qwen4SlotState* st   = a.st;
        SlotLookup&     sl   = slot_lookup[a.state_idx];
        const auto*     dtok = static_cast<const int32_t*>(sc.draft_tok.host_ptr);
        const uint32_t  force = tree_force_mode_v23();
        // Every tree node owns a GDN tape row (commit replay) => R = chain + 1 sibling <= kGdnTapeRows (<= 8 rows).
        const uint32_t K_t   = std::min<uint32_t>(K_verify, kGdnTapeRows - 2u);
        const uint32_t R_max = K_t + 2u;
        static_assert(kGdnTapeRows <= kTreeMaxNodes, "tree rows must fit the per-layer GDN tape and the plan");
        if (K_t == 0u || uint64_t(P_c) + R_max + 1u > cfg.max_model_len || !sl.sync.can_use_mtp() ||
            sl.sync.needs_catchup() || sl.sync.remaining_capacity() < R_max) {
            return Status::Ok();
        }
        const int32_t tok1 = dtok[1];
        if (tok1 < 0 || static_cast<uint32_t>(tok1) >= V) return Status::Ok();

        // ---- depth-1 top-2 + probabilities (draft probabilities only SHAPE the tree: verification is exact) ----------
        int32_t tok2 = -1;
        float   p1 = 0.0f, p2 = 0.0f;
        if (greedy) {
            // Exact draft logits of row 0: already in draft_logits[0] on the exact-GEMV draft head, else from the h0
            // probe the chain saved (one lm_head GEMV, low-confidence steps only). The free NVFP4 margin side output
            // is the pre-filter; without it (head-screen rollbacks) the extra GEMV is never paid on a hunch.
            const bool logits_ready = !dp_rows.use_nvfp4 && !dp_rows.use_screen;
            if (force == 0u) {
                if (mvalid) {
                    const float m0 = static_cast<const float*>(sc.draft_margin.host_ptr)[0];
                    if (!(m0 <= kTreeMarginGate)) return Status::Ok(); // confident depth 1: linear, zero extra work
                } else if (!logits_ready) {
                    return Status::Ok();
                }
            }
            if (!logits_ready) {
                Q4_TRY(gemv(tree.h0.view(), w->lm_head, sc.draft_logits.view(0, uint64_t(V) * 4u), 1, V, D, false,
                            /*out_f32=*/true));
                Q4_TRY(commit_wait());
            }
            g_v23_tree_probes.fetch_add(1u, std::memory_order_relaxed);
            if (!depth1_top2(static_cast<const float*>(sc.draft_logits.host_ptr), false, tok1, &tok2, &p1, &p2)) {
                return Status::Ok();
            }
        } else if (!depth1_top2(static_cast<const float*>(sc.draft_probs.host_ptr), true, tok1, &tok2, &p1, &p2)) {
            return Status::Ok();
        }

        // ---- plan: confidence-adaptive builder (honours STATOR_NO_V23_TREE_SPEC), then canonical row layout -----------
        TreeDraftInput in{};
        in.anchor   = anchor;
        in.n_steps  = K_t;
        in.steps[0] = TreeDraftStep{-1, tok1, p1, tok2, p2};
        for (uint32_t s = 1; s < K_t; ++s) {
            const int32_t t  = dtok[s + 1u];
            float         ps = 1.0f; // greedy chain: depth >= 2 probabilities unknown (never pruned)
            if (!greedy && t >= 0 && static_cast<uint32_t>(t) < V) {
                ps = static_cast<const float*>(sc.draft_probs.host_ptr)[uint64_t(s) * V + uint32_t(t)];
            }
            in.steps[s] = TreeDraftStep{static_cast<int32_t>(2u * (s - 1u)), t, ps, -1, 0.0f};
        }
        TreeBuildOptions bo{};
        bo.max_nodes = R_max;
        if (force != 0u) {
            bo.conf_high = 2.0f; // test hook: branch whenever a distinct runner-up exists
            bo.edge_min  = 0.0f;
        }
        TreePlan built{};
        if (!build_tree_plan(in, bo, &built) || !built.is_branched()) return Status::Ok();
        TreePlan plan{};
        uint32_t n_chain = 0;
        if (!tree_canonicalize(built, &plan, &n_chain)) return Status::Ok();
        const uint32_t R_t = static_cast<uint32_t>(plan.num_nodes);
        if (force == 2u && n_chain >= 2u && n_chain < R_t && plan.parent[n_chain] == 0) {
            std::swap(plan.token_ids[1], plan.token_ids[n_chain]);
            std::swap(plan.draft_probs[1], plan.draft_probs[n_chain]);
        }
        int32_t ids[kTreeMaxNodes];
        for (uint32_t r = 0; r < R_t; ++r) {
            ids[r] = plan.token_ids[r];
            if (ids[r] < 0 || static_cast<uint32_t>(ids[r]) >= V) return Status::Ok();
        }

        // ---- ONE R_t-row tree verify pass (+ verdict) ------------------------------------------------------------------
        Q4_TRY(mgr->ensure_capacity(*a.kv, P_c + R_t)); // nothing in flight (the chain synchronised)
        std::memcpy(tree.plan.host_ptr, &plan, sizeof(TreePlan)); // the single tiny metadata upload (zero-copy)
        Q4_TRY(mgr->open_verify(*a.kv, R_t));
        PassReq p{};
        p.kv = a.kv; p.st = st; p.ids = ids; p.pos0 = P_c; p.rows = R_t; p.mode = Mode::Verify; p.head = Head::Logits;
        p.need_logits = !greedy; p.fuse_verdict = false;
        p.tree = &plan; p.tree_plan = tree.plan.view(); p.tree_chain = n_chain;
        if (!greedy) {
            p.tree_temp = sp.temperature; p.tree_seed = a.seed; p.tree_offset = P_c;
        }
        Q4_TRY(run_pass(p, nullptr, 0, nullptr)); // synchronised: the verdict is visible in pinned tree.verdict

        // ---- verdict ------------------------------------------------------------------------------------------------
        TreeVerdict v{};
        std::memcpy(&v, tree.verdict.host_ptr, sizeof(TreeVerdict));
        const int32_t mi = v.accepted_drafts;
        bool ok = mi >= 0 && mi < static_cast<int32_t>(R_t) && v.emitted_count == mi + 1 && v.node_ids[0] == 0 &&
                  v.win_end_node == v.node_ids[mi < 0 ? 0 : mi] && v.bonus_tok >= 0 && static_cast<uint32_t>(v.bonus_tok) < V;
        const uint32_t m = ok ? static_cast<uint32_t>(mi) : 0u;
        uint32_t path_node[kTreeMaxNodes] = {};
        int32_t  path_tok[kTreeMaxNodes]  = {};
        path_tok[0] = anchor;
        for (uint32_t d = 1; ok && d <= m; ++d) {
            const int32_t nd = v.node_ids[d];
            ok = nd > v.node_ids[d - 1] && nd < static_cast<int32_t>(R_t) &&
                 static_cast<int32_t>(plan.parent[nd]) == v.node_ids[d - 1] && v.tokens[d - 1] == plan.token_ids[nd];
            if (ok) {
                path_node[d] = static_cast<uint32_t>(nd);
                path_tok[d]  = plan.token_ids[nd];
            }
        }
        if (!ok || v.tokens[m] != v.bonus_tok) return Status::Err(ErrorCode::BackendError, "qwen4: malformed tree verdict");
        emitted->assign(v.tokens, v.tokens + m + 1u);
        bool on_chain = true;
        for (uint32_t d = 1; d <= m; ++d) on_chain = on_chain && path_node[d] == d;
        const uint32_t n_commit = m + 1u;

        // MTP rows that ran on the committed tokens: row j (token dtok[j] at P_c + j, Xprev chained from row j - 1) is
        // valid iff path tokens 0 .. j == the draft chain's. The rest of the path goes to the lookup catch-up.
        const uint32_t mtp_ran = defer_tail ? K_draft : K_draft + 1u;
        uint32_t n_mtp = 1u;
        while (n_mtp <= m && n_mtp < mtp_ran && path_tok[n_mtp] == dtok[n_mtp]) ++n_mtp;
        const bool run_tail = defer_tail && n_mtp == K_draft && m == K_draft && path_tok[K_draft] == dtok[K_draft];
        if (run_tail) n_mtp = K_draft + 1u;

        // ---- commit (stream-ordered; one async commit like the linear path) ------------------------------------------
        const uint64_t rb = uint64_t(W) * 2u;
        // 1. reads of the verify pass's pre-mixer rows, before the deferred MTP row reuses sc.X:
        //    catch-up Xprev ring (slot of position p holds X_39[p - 1]) and Xprev of the next draft (last committed row).
        for (uint32_t d = n_mtp; d <= m; ++d) {
            const uint32_t slot = sl.sync.xprev_slot(P_c + d);
            Q4_TRY(stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot) * rb, rb),
                                          sc.X.view(uint64_t(path_node[d - 1u]) * rb, rb), rb));
        }
        Q4_TRY(stream->copy_d2d_async(st->spec_xprev, sc.X.view(uint64_t(path_node[m]) * rb, rb), rb));
        // 2. v0.7 (C) deferred MTP KV-completion row when the whole draft chain was accepted.
        if (run_tail) Q4_TRY(encode_mtp_draft_step(a, K_draft, P_c, sp, /*want_logits=*/false, dp_tail));
        // 3. off-chain winner: move its per-row trunk data onto rows 0 .. m (ascending d never overwrites a later source).
        const uint32_t ih = mc.idx_heads, qk_w = (ih + 1u) * 128u;
        const uint64_t qrb = uint64_t(qk_w) * 2u, tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2u;
        if (!on_chain) {
            for (uint32_t d = 1; d <= m; ++d) {
                const uint32_t src = path_node[d];
                if (src == d) continue;
                if (mc.ple.present) {
                    Q4_TRY(stream->copy_d2d_async(sc.ple_gn.view(uint64_t(d) * rb, rb), sc.ple_gn.view(uint64_t(src) * rb, rb), rb));
                }
                for (uint32_t f = 0; f < mc.num_full(); ++f) {
                    const uint64_t base = uint64_t(f) * kRowsPerStepMax * qrb;
                    Q4_TRY(stream->copy_d2d_async(sc.qk_keep.view(base + d * qrb, qrb), sc.qk_keep.view(base + src * qrb, qrb), qrb));
                }
            }
            bool closes_group = false;
            for (uint32_t d = 0; d <= m; ++d) closes_group = closes_group || ((P_c + d) % kQsaRatio) == kQsaRatio - 1u;
            for (uint32_t l = 0; l < mc.num_layers; ++l) {
                const LayerWeights& L = w->layers[l];
                if (!L.full) continue;
                const uint32_t f = L.sub;
                TreeKvCompactArgs kc{};
                kc.verdict = tree.verdict.view(); kc.k_pool = kvv[f].kv_cache_k; kc.v_pool = kvv[f].kv_cache_v;
                kc.page_table = a.kv->full_page_table_gpu; kc.rows = R_t; kc.kv_len = P_c; kc.hk = mc.num_kv_heads;
                kc.head_dim = mc.head_dim; kc.page_tokens = pt;
                Q4_TRY(dispatch_tree_kv_compact(*stream, kc));
                if (closes_group) {
                    // Indexer groups closed inside the committed path were compressed from row-order rows: redo them
                    // from the compacted path rows on the still-uncommitted tail (== sequential decode's keys).
                    const BufferView keep = sc.qk_keep.view(uint64_t(f) * kRowsPerStepMax * qrb + uint64_t(ih) * 128u * 2u);
                    QsaCompressArgs qc{};
                    qc.k_rows = keep; qc.tail = st->qsa_tail.slice(uint64_t(f) * tail_bytes, tail_bytes);
                    qc.w_norm = L.attn.idx_k_norm; qc.inv_freq = sc.inv_freq.view(); qc.pool = st->qsa_keys[f];
                    qc.pos0 = P_c; qc.rows = n_commit; qc.k_stride = qk_w;
                    Q4_TRY(k.qsa_compress(*stream, qc));
                }
            }
        }
        // 4. GDN: conv ring + recurrent state of the winning chain into the spare halves (commit_verify flips them).
        if (mc.num_gdn() > 0) {
            const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim();
            const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
            const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
            for (uint32_t g = 0; g < mc.num_gdn(); ++g) {
                const BufferView tape = st->gdn_tape.slice(uint64_t(g) * kGdnTapeRows * trb, uint64_t(R_t) * trb);
                TreeGdnConvCommitArgs cc{};
                cc.plan = tree.plan.view(); cc.verdict = tree.verdict.view();
                cc.old_state = st->gdn_conv[st->conv_cur].slice(g * cs, cs); cc.src_rows = tape;
                cc.new_state = st->gdn_conv[st->conv_cur ^ 1u].slice(g * cs, cs); cc.rows = R_t; cc.channels = C;
                cc.src_row_bytes = trb; cc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(dispatch_gdn_tree_conv_commit(*stream, cc));
                if (v.win_end_node != plan.keep_node) { // else pong already holds the winner's post-state
                    TreeGdnCommitArgs gc{};
                    gc.plan = tree.plan.view(); gc.verdict = tree.verdict.view(); gc.tape = tape;
                    gc.state_base = st->gdn_state[st->gdn_cur].slice(g * ss, ss);
                    gc.state_out = st->gdn_state[st->gdn_cur ^ 1u].slice(g * ss, ss);
                    gc.rows = R_t; gc.hv = Hv; gc.hk = Hk; gc.tape_row_bytes = trb;
                    Q4_TRY(dispatch_gdn_tree_commit(*stream, gc));
                }
            }
        }
        // 5. MTP indexer tail: only the MTP rows that ran on committed tokens (the catch-up commits the rest).
        {
            QsaTailCommitArgs mt{};
            mt.k_rows = sc.mtp_krows.view(); mt.tail = st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes);
            mt.pos0 = P_c; mt.accepted = n_mtp; mt.k_stride = kQsaDim;
            Q4_TRY(k.qsa_tail_commit(*stream, mt));
        }
        // 6. trunk commit: PLE ring / trunk QSA tails from the (compacted) rows 0 .. m, cursor flips, n-gram context.
        Q4_TRY(commit_verify(a.kv, st, R_t, n_commit, P_c, path_tok, /*xprev_saved=*/true, /*skip_mtp_qsa_tail=*/true,
                             /*skip_gdn=*/true));
        // 7. MTP <-> trunk sync: MTP valid through P_c + n_mtp - 1, the rest replays before the next MTP draft.
        (void)sl.sync.record_mtp_synced_step(P_c, n_mtp);
        for (uint32_t d = n_mtp; d <= m; ++d) (void)sl.sync.record_committed_token(P_c + d, path_tok[d]);
        const uint32_t n_out = delivered_tokens(a, emitted->data(), static_cast<uint32_t>(emitted->size()));
        const uint32_t m_out = host_sampling::delivered_accepts(m, n_out);
        sl.drafter.append_tokens(emitted->data(), n_out);
        if (r1_morph_spec_on && sl.morph && n_out > 0u) {
            sl.morph->ingest_committed(std::span<const int32_t>(emitted->data(), n_out));
        }

        // ---- controllers / metrics (depth controllers see the MTP chain's own acceptance) ---------------------------
        const uint32_t chain_acc = on_chain ? m : 0u;
        if (mtp_opt.use_device_verdict()) mtp_opt.observe(chain_acc, K_draft);
        if (mtp_adapt_k3_v18_enabled()) a.k3.observe(chain_acc, K_draft);
        a.confk.observe(chain_acc, K_draft, mmil_draft, mvalid);
        record_mtp_conf_trunc_for_test(K_verify, K_draft, chain_acc);
        a.mtp_steps += 1;
        if (greedy && chain_acc < n_chain - 1u) a.shortlist_guard.observe_miss(on_chain ? emitted->back() : path_tok[1]);
        const uint32_t proposed = K_draft + (R_t - n_chain);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_draft_tokens_total += proposed;
            metrics.spec_accepted_total += m_out;
            metrics.spec_drafts_total += 1;
        }
        a.m.spec_proposed += proposed;
        a.m.spec_accepted += m_out;
        a.m.spec_steps += 1;
        g_v23_tree_steps.fetch_add(1u, std::memory_order_relaxed);
        if (!on_chain) g_v23_tree_off_chain_wins.fetch_add(1u, std::memory_order_relaxed);
        g_v23_tree_catchup_rows.fetch_add(n_commit - n_mtp, std::memory_order_relaxed);
        *done = true;
        return Status::Ok();
    }

    // ---- Round 1 MorphSpecDrafter helpers (confidence-gated MTP bypass, ms(R) = 11.2 + 2.15*R) --------------
    std::vector<int32_t> morph_stop_ids_for(const SamplingParams* sp) const {
        std::vector<int32_t> stops;
        if (mc.eos_id >= 0) stops.push_back(mc.eos_id);
        if (mc.im_end_id >= 0 && mc.im_end_id != mc.eos_id) stops.push_back(mc.im_end_id);
        if (sp != nullptr && !sp->ignore_eos) {
            for (int32_t s : sp->stop_token_ids) {
                if (s >= 0 && std::find(stops.begin(), stops.end(), s) == stops.end()) stops.push_back(s);
            }
        }
        return stops;
    }

    void morph_reset_slot(SlotLookup& sl, const Active& a, int32_t first_tok) {
        if (!r1_morph_spec_on || !sl.morph) return;
        sl.morph->reset();
        sl.morph_cd.reset();
        const auto stops = morph_stop_ids_for(&a.req.sampling);
        sl.morph->set_stop_ids(stops);
        sl.morph->ingest_prompt(a.req.prompt_tokens);
        sl.morph->ingest_committed(std::span<const int32_t>(&first_tok, 1u));
    }

    double neural_accept_p(const Active& a) const noexcept { // per-position conditional acceptance
        return mtp_conf_depth_v19_enabled() ? double(a.confk.p_ema_q16()) / double(AdaptiveConfKTracker::kOne)
                                            : double(a.k3.p_ema_q16()) / double(AdaptiveK3Tracker::kOne);
    }

    // Raw MorphSpec query behind the Round 2 cooldown. The caller reports the outcome through morph_cd.observe().
    // `out_probs` (optional) receives per-step conditional probabilities via armature 490ee97 propose_chain_with_probs
    // with zero heap allocations.
    bool morph_query(SlotLookup& sl, uint32_t cap, int32_t* out_toks, uint32_t* out_k, double* out_acc,
                     float* out_probs = nullptr) const {
        *out_k   = 0u;
        *out_acc = 0.0;
        if (!r1_morph_spec_on || !sl.morph || cap == 0u || !sl.sync.can_use_mtp() || !sl.morph_cd.should_query()) {
            return false;
        }
        const uint32_t max_k = std::min<uint32_t>(cap, kMaxSpecDraft);
        *out_k = (out_probs != nullptr)
                     ? sl.morph->propose_chain_with_probs(std::span<int32_t>(out_toks, max_k),
                                                          std::span<float>(out_probs, max_k), out_acc)
                     : sl.morph->propose_chain(std::span<int32_t>(out_toks, max_k), out_acc);
        *out_k = qwen4_truncate_draft_chain(out_toks, *out_k, V, out_acc);
        if (*out_k == 0u || !(*out_acc > 0.0)) {
            *out_k = 0u;
            sl.morph_cd.observe(/*used=*/false);
            return false;
        }
        return true;
    }

    // Round 2/3 gate: one zero-alloc armature cost-model decision using propose_chain_with_probs + live EMAs.
    bool morph_propose_v2(const Active& a, SlotLookup& sl, uint32_t cap, int32_t* out_toks, uint32_t* out_k) const {
        uint32_t k_m = 0u;
        double   acc = 0.0;
        float    probs[kMaxSpecDraft]{};
        *out_k = 0u;
        if (!morph_query(sl, cap, out_toks, &k_m, &acc, r3_zero_alloc_planner_on ? probs : nullptr)) return false;
        const uint32_t k_neural = std::max<uint32_t>(1u, select_spec_k(a, std::min<uint32_t>(cap, kMaxSpecDraft)));
        *out_k = r3_zero_alloc_planner_on
                     ? qwen4_morph_bypass_depth_v3(std::span<const float>(probs, k_m), k_neural, neural_accept_p(a),
                                                   bmtp.planner.verify_curve, bmtp.planner.solo_draft_ema)
                     : qwen4_morph_bypass_depth(k_m, acc, k_neural, neural_accept_p(a));
        *out_k = qwen4_truncate_draft_chain(out_toks, *out_k, V);
        sl.morph_cd.observe(*out_k > 0u);
        return *out_k > 0u;
    }

    // Round 1 gate (rollback STATOR_NO_Q4_R2_MORPH_GATE=1).
    // Proposes a MorphSpec chain ONLY if zero-draft-cost MorphSpec beats neural MTP under ms(R) = 11.2 + 2.15 * R
    // (both MorphSpecDrafter::should_bypass_neural AND linear-chain qwen4_evaluate_morph_bypass must agree so weak
    // chains never replace strong MTP).
    bool morph_propose_gated(const Active& a, SlotLookup& sl, uint32_t cap, int32_t* out_toks, uint32_t* out_k,
                             double* out_exp_acc = nullptr) const {
        *out_k = 0u;
        if (out_exp_acc != nullptr) *out_exp_acc = 0.0;
        if (!r1_morph_spec_on || !sl.morph || cap == 0u || !sl.sync.can_use_mtp()) return false;
        const uint32_t max_k = std::min<uint32_t>(cap, kMaxSpecDraft);
        double morph_exp_acc = 0.0;
        uint32_t k_m = sl.morph->propose_chain(std::span<int32_t>(out_toks, max_k), &morph_exp_acc);
        k_m = qwen4_truncate_draft_chain(out_toks, k_m, V, &morph_exp_acc);
        if (k_m == 0u || !(morph_exp_acc > 0.0)) return false;

        const uint32_t k_neural = std::max<uint32_t>(1u, select_spec_k(a, max_k));
        const double p_neural   = mtp_conf_depth_v19_enabled()
                                      ? double(a.confk.p_ema_q16()) / double(AdaptiveConfKTracker::kOne)
                                      : double(a.k3.p_ema_q16()) / double(AdaptiveK3Tracker::kOne);
        const double neural_exp_acc = qwen4_mtp_expected_accepted(p_neural, k_neural);
        const double neural_draft_ms = kQ4MtpDraftPerStepMs * double(k_neural);

        const MorphBypassDecision dec =
            qwen4_evaluate_morph_bypass(k_m, morph_exp_acc, k_neural, neural_exp_acc, neural_draft_ms);
        if (!dec.bypass) return false;

        armature::cache::TreePlannerConfig pcfg{};
        pcfg.batch_size = 1u;
        pcfg.max_nodes  = max_k;
        pcfg.max_depth  = max_k;
        pcfg.t_draft_ms = 0.0;
        pcfg.t_verify_ms.resize(max_k + 1u);
        for (uint32_t r = 1u; r <= max_k + 1u; ++r) pcfg.t_verify_ms[r - 1u] = qwen4_verify_latency_ms(r);
        armature::cache::TreePlan plan{};
        if (!sl.morph->should_bypass_neural(neural_exp_acc, neural_draft_ms, pcfg, &plan)) return false;

        *out_k = k_m;
        if (out_exp_acc != nullptr) *out_exp_acc = morph_exp_acc;
        return true;
    }

    // MUST be called BEFORE advancing the slot's MorphSpec token ring with `emitted`: observe_verify_greedy reads
    // the context ending at the anchor token, then ingest_committed appends the emitted tokens.
    void morph_observe_greedy(SlotLookup& sl, const int32_t* chain_drafts, uint32_t k_draft,
                              const int32_t* row_targets, uint32_t n_targets, uint32_t accepted,
                              const int32_t* emitted, uint32_t n_emitted, bool from_morph) {
        if (!r1_morph_spec_on || !sl.morph) return;
        if (row_targets != nullptr && n_targets > 0u) {
            const uint64_t mask = (n_targets >= 64u) ? ~0ULL : ((1ULL << n_targets) - 1ULL);
            sl.morph->observe_verify_greedy(
                std::span<const int32_t>(chain_drafts, k_draft),
                std::span<const int32_t>(row_targets, n_targets),
                accepted, mask);
        }
        if (from_morph) sl.morph->record_outcome(k_draft, accepted);
        if (emitted != nullptr && n_emitted > 0u) {
            sl.morph->ingest_committed(std::span<const int32_t>(emitted, n_emitted));
        }
    }

    // Returns the tokens emitted by one speculative step (accepted drafts + bonus) through *emitted.
    Status spec_step(Active& a, std::vector<int32_t>* emitted) {
        const SamplingParams& sp = a.req.sampling;
        const bool greedy = sp.temperature <= 0.0f && sp.logit_bias.empty();
        const uint32_t P_c = a.kv->seq_len;
        const int32_t anchor = a.toks.back();
        const uint32_t room = cfg.max_model_len > P_c + 1u ? cfg.max_model_len - P_c - 1u : 0u;
        // A step emits at most K + 1 tokens: never draft past the remaining token budget (max_tokens == 0 => unlimited).
        const uint32_t budget = remaining_tokens(a);
        const uint32_t cap = std::min({room, kMaxSpecDraft, budget > 0u ? budget - 1u : 0u});
        if (cap == 0u) return Status::Err(ErrorCode::ContextOverflow, "qwen4: no room for a speculative step");
        Qwen4SlotState* st = a.st;
        const bool has_sl = (a.state_idx < slot_lookup.size());
        auto* dtok = static_cast<int32_t*>(sc.draft_tok.host_ptr);

        // ---- 0. R1 MorphSpecDrafter (confidence-gated) or v0.22 prompt-lookup (rollback STATOR_NO_Q4_R1_MORPH_SPEC=1) -
        const bool k_test_hook = parse_mtp_k_cycle(std::getenv("STATOR_TEST_V18_MTP_K_CYCLE")).len != 0u ||
                                 parse_mtp_k_cycle(std::getenv("STATOR_TEST_V21_CONF_TRUNC_K")).len != 0u;
        const char* mg_env = std::getenv("STATOR_V22_LOOKUP_MIN_GRAM");
        const bool  mg_set = (mg_env != nullptr && mg_env[0] != '\0');
        int32_t  lu_toks[kMaxSpecDraft]{};
        uint32_t K_lu = 0u;
        bool     lu_from_morph = false;
        if (greedy && has_sl && !k_test_hook && mtp_opt.enabled() && prompt_lookup_v22_enabled()) {
            SlotLookup& sl = slot_lookup[a.state_idx];
            if (r1_morph_spec_on && sl.morph) {
                lu_from_morph = r2_morph_gate_on ? morph_propose_v2(a, sl, cap, lu_toks, &K_lu)
                                                 : morph_propose_gated(a, sl, cap, lu_toks, &K_lu);
            } else if (sl.lu_cooldown > 0u) {
                --sl.lu_cooldown;
            } else if (sl.sync.can_use_mtp()) {
                // Require 4-gram entry to skip isolated 3-gram punctuation collisions (cooldown 3 steps on <=1 accept);
                // stay at 3-gram while actively copying. Extend period-P suffix loops to fill `cap` drafts (LZ77).
                const uint32_t min_g = mg_set ? prompt_lookup_min_gram_v22() : (sl.lu_active ? 3u : 4u);
                (void)sl.drafter.propose_with(cap, min_g, lu_toks, &K_lu);
                K_lu = qwen4_truncate_draft_chain(lu_toks, K_lu, V);
                if (K_lu > 0u && K_lu < cap) {
                    const uint32_t period = K_lu;
                    for (uint32_t j = period; j < cap; ++j) lu_toks[j] = lu_toks[j - period];
                    K_lu = cap;
                }
            }
            K_lu = qwen4_truncate_draft_chain(lu_toks, K_lu, V);
            if (K_lu > 0u) {
                const uint32_t R_lu = K_lu + 1u;
                if (sl.sync.remaining_capacity() < R_lu) {
                    Q4_TRY(flush_mtp_catchup(a, sl));
                }
                Q4_TRY(sync_async_commit());
                Q4_TRY(mgr->ensure_capacity(*a.kv, P_c + R_lu));
                for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *a.kv, f);
                dtok[0] = anchor;
                for (uint32_t j = 0; j < K_lu; ++j) dtok[j + 1u] = lu_toks[j];

                Q4_TRY(mgr->open_verify(*a.kv, R_lu));
                PassReq p{};
                p.kv = a.kv; p.st = st; p.ids = dtok; p.ids_view = sc.draft_tok.view();
                p.pos0 = P_c; p.rows = R_lu; p.mode = Mode::Verify; p.head = Head::Logits;
                p.capture_dflash_taps = dflash_on;
                VerifyOut vo{};
                p.need_logits  = false;
                p.fuse_verdict = mtp_opt.use_device_verdict();
                p.verify_out   = &vo;
                Q4_TRY(run_pass(p, nullptr, 0, nullptr));

                auto* mb = static_cast<int32_t*>(sc.mb_tok.host_ptr);
                uint32_t accepted = 0u;
                emitted->clear();
                if (mtp_opt.use_device_verdict()) {
                    if (!vo.verdict) {
                        if (!vo.targets) {
                            const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_lu, sp, 0, 0);
                            Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                        }
                        Q4_TRY(dispatch_mtp_verdict_greedy(*stream, sc.mb_tok.view(), sc.draft_tok.view(), sc.mtp_verdict.view(), K_lu));
                        Q4_TRY(commit_wait());
                    }
                    MtpVerdict mv{};
                    Q4_TRY(Qwen4MtpOptimizer::decode_verdict(static_cast<const int32_t*>(sc.mtp_verdict.host_ptr), K_lu, &mv));
                    accepted = mv.accepted_drafts;
                    emitted->assign(mv.tokens, mv.tokens + mv.emitted_count);
                } else {
                    if (!vo.targets) {
                        const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_lu, sp, 0, 0);
                        Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                        Q4_TRY(commit_wait());
                    }
                    while (accepted < K_lu && dtok[accepted + 1u] == mb[accepted]) ++accepted;
                    for (uint32_t i = 0; i < accepted; ++i) emitted->push_back(dtok[i + 1u]);
                    emitted->push_back(mb[accepted]);
                }

                const uint32_t n_commit = accepted + 1u;
                const uint32_t row_bytes = W * 2u;
                if (st->spec_xprev.valid() && sl.sync.can_use_mtp()) {
                    const uint32_t xp_cap = sl.sync.capacity();
                    const uint32_t slot0 = sl.sync.xprev_slot(P_c);
                    Q4_TRY(stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot0) * row_bytes), st->spec_xprev, row_bytes));
                    if (n_commit > 1u) {
                        const uint32_t tail_n = n_commit - 1u;
                        const uint32_t slot1 = sl.sync.xprev_slot(P_c + 1u);
                        const uint32_t c1 = std::min<uint32_t>(tail_n, xp_cap - slot1);
                        Q4_TRY(stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot1) * row_bytes), sc.X.view(),
                                                      uint64_t(c1) * row_bytes));
                        if (c1 < tail_n) {
                            Q4_TRY(stream->copy_d2d_async(sl.xprev_ring.view(), sc.X.view(uint64_t(c1) * row_bytes),
                                                          uint64_t(tail_n - c1) * row_bytes));
                        }
                    }
                    (void)sl.sync.record_committed_tokens(P_c, dtok, n_commit);
                }
                Q4_TRY(commit_verify(a.kv, st, R_lu, n_commit, P_c, dtok, /*xprev_saved=*/false,
                                     /*skip_mtp_qsa_tail=*/true));
                if (dflash_leader()) {
                    const uint64_t tap_bytes = uint64_t(n_commit) * dflash_num_taps * D * 2u;
                    Q4_TRY(dflash->ingest_rows(*stream, a.state_idx, sc.dflash_taps.view(0, tap_bytes), P_c, n_commit));
                }
                const uint32_t n_out   = delivered_tokens(a, emitted->data(), n_commit);
                const uint32_t acc_out = host_sampling::delivered_accepts(accepted, n_out);
                sl.drafter.append_tokens(emitted->data(), n_out);
                morph_observe_greedy(sl, dtok + 1, K_lu, mb, n_out < n_commit ? n_out : R_lu, acc_out, emitted->data(),
                                     n_out, lu_from_morph);
                sl.lu_active = (accepted >= 2u);
                if (!sl.lu_active) sl.lu_cooldown = 3u;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    metrics.spec_draft_tokens_total += K_lu;
                    metrics.spec_accepted_total += acc_out;
                    metrics.spec_drafts_total += 1;
                }
                a.m.spec_proposed += K_lu;
                a.m.spec_accepted += acc_out;
                a.m.spec_steps += 1;
                g_v22_prompt_lookup_steps.fetch_add(1u, std::memory_order_relaxed);
                return Status::Ok();
            }
        }
        if (has_sl && slot_lookup[a.state_idx].sync.needs_catchup()) {
            Q4_TRY(flush_mtp_catchup(a, slot_lookup[a.state_idx]));
        }

        const uint32_t K_draft = select_spec_k(a, cap);
        if (K_draft == 0) return Status::Err(ErrorCode::ContextOverflow, "qwen4: no room for a speculative step");
        const uint32_t R_draft = K_draft + 1u;
        const uint32_t needed_pages = (P_c + R_draft + pt - 1u) / pt;
        if (async_commit_inflight &&
            (a.kv->full_page_ids.size() < needed_pages || P_c <= a.m.cached_tokens)) {
            // Sync before ensure_capacity mutates mapped full_page_table_gpu (allocation / CoW) while in-flight
            // GPU kernels could be reading it; steady-state full-accept steps keep page tables unchanged.
            Q4_TRY(commit_wait());
        }
        Q4_TRY(mgr->ensure_capacity(*a.kv, P_c + R_draft));
        for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *a.kv, f);

        // ---- 1. MTP draft chain -------------------------------------------------------------------------------
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2;
        // ONE draft plan for every logit row of this step (chain graph, per-step graphs, host margin validity).
        const DraftPlan dp_rows = draft_plan(a, greedy, /*want_logits=*/true);
        const DraftPlan dp_tail = draft_plan(a, greedy, /*want_logits=*/false);
        // v0.7 (C): the trailing j = K_draft KV-completion row (want_logits = false) is only needed when all
        // K_draft drafts are accepted; it is deferred to the full-accept branch below (rollback
        // STATOR_NO_V07_MTP_DEFER_TAIL=1).
        const bool defer_tail = mtp_defer_tail_row_enabled();
        // v23: tree-capable step (static gates; lazily allocates the tree scratch). Greedy chains additionally keep draft
        // row 0's mixer output (one 2*D-byte copy node) for the post-chain depth-1 top-2 probe.
        const bool tree_on  = tree_step_eligible(a, sp, greedy, K_draft);
        const bool probe_h0 = tree_on && greedy;
        const Clock::time_point t_draft0 = (greedy && r3_zero_alloc_planner_on) ? Clock::now() : Clock::time_point{};
        bool chain_done = false;
        if (greedy && defer_tail) {
            // v0.18 single-graph chain (enqueues the mtp_tail_work refresh itself: before the launch, or v0.19
            // MTP_DRAFT_FAST inside the graph).
            Q4_TRY(encode_mtp_chain_graph(a, K_draft, P_c, anchor, dp_rows, mtp_draft_fast_v19_enabled(), &chain_done,
                                          probe_h0));
        }
        if (!chain_done) {
            Q4_TRY(stream->copy_d2d_async(sc.mtp_tail_work.view(),
                                          st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes),
                                          tail_bytes));
        }
        if (chain_done) {
            // prepare_chain + rows 0..K_draft-1 ran inside the chain graph.
        } else if (mtp_opt.use_device_verdict()) {
            Q4_TRY(mtp_opt.prepare_chain(*stream, sc.mtp_pos.view(), sc.draft_tok.view(), K_draft, P_c, anchor));
        } else {
            // Host writes to zero-copy mapped sc.draft_tok / sc.mtp_pos must wait for any in-flight async commit /
            // deferred tail MTP row before mutating them.
            Q4_TRY(sync_async_commit());
            auto* mpos = static_cast<int32_t*>(sc.mtp_pos.host_ptr);
            dtok[0] = anchor;
            for (uint32_t j = 0; j <= K_draft; ++j) { // K_draft draft rows + the trailing KV-completion row
                for (uint32_t ax = 0; ax < 3; ++ax) mpos[uint64_t(j) * 3u + ax] = static_cast<int32_t>(P_c + j);
            }
            Q4_TRY(stream->synchronize()); // dtok / mpos host writes are visible before the first kernel
        }
        const uint32_t chain_rows = chain_done ? 0u : (defer_tail ? K_draft : K_draft + 1u);
        for (uint32_t j = 0; j < chain_rows; ++j) {
            Q4_TRY(encode_mtp_draft_step(a, j, P_c, sp, /*want_logits=*/j < K_draft,
                                         j < K_draft ? dp_rows : dp_tail, probe_h0));
            if (!greedy && j < K_draft) {
                // T > 0: sample d_{j+1} from q = filtered softmax(draft logits) on the host (needs the logits now).
                Q4_TRY(commit_wait());
                float* q = static_cast<float*>(sc.draft_probs.host_ptr) + uint64_t(j) * V;
                filtered_probs(static_cast<const float*>(sc.draft_logits.host_ptr) + uint64_t(j) * V, V, sp, q);
                const double u = double(mix64(a.seed ^ (uint64_t(P_c + j) * 0xD1B54A32D192ED03ULL)) >> 11) * (1.0 / 9007199254740992.0);
                double cum = 0.0;
                int32_t pick = 0;
                for (uint32_t i = 0; i < V; ++i) {
                    cum += double(q[i]);
                    pick = static_cast<int32_t>(i);
                    if (cum > u) break;
                }
                dtok[j + 1u] = pick;
            }
        }
        Q4_TRY(commit_wait()); // greedy drafts land in draft_tok[1..K_draft] (+ draft_margin[0..K_draft-1])
        if (greedy && r3_zero_alloc_planner_on && K_draft > 0u) {
            const double d_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_draft0).count();
            bmtp.planner.solo_draft_ema.observe(K_draft, d_ms);
        }

        // v0.21 confidence-gated verify truncation (greedy T = 0 only, zero extra syncs): if the draft chain
        // produced low-margin tail tokens, truncate verify to R_verify = K_verify + 1 rows (1 <= K_verify <= K_draft).
        // v24 TP = 2 rank symmetry: K_verify / R_verify / the next step's K (confk) / the shortlist guard all derive
        // from host reads of draft_tok / draft_margin AFTER the commit_wait() above, and both are written by the SAME
        // reduce of the SAME gathered records on every rank (qw4_tp_draft_top2_allreduce / mode-A top-1; HeadScreen
        // tier-2 / exact fallbacks resolve on the device, nothing host-reads the screens' work blocks), so both ranks
        // pick identical row counts and enqueue identical collectives. dp_rows itself is rank-symmetric (draft_plan).
        const bool mvalid = greedy && dp_rows.want_margin && K_draft <= kMaxSpecDraft;
        const uint32_t mmil_draft =
            mvalid ? mtp_step_margin_milli(static_cast<const float*>(sc.draft_margin.host_ptr), K_draft) : 0u;
        uint32_t K_verify = K_draft;
        if (mvalid && mtp_conf_trunc_v21_enabled()) {
            const MtpKCycle trunc_cyc = parse_mtp_k_cycle(std::getenv("STATOR_TEST_V21_CONF_TRUNC_K"));
            if (trunc_cyc.len != 0u) {
                K_verify = std::min(trunc_cyc.at(a.mtp_steps), K_draft);
            } else {
                K_verify = select_verify_k_conf_trunc(K_draft, static_cast<const float*>(sc.draft_margin.host_ptr));
            }
        }
        const uint32_t R_verify = K_verify + 1u;

        // ---- 1c. v23 confidence-adaptive tree (low depth-1 confidence + strong runner-up => one tree verify) -------
        if (tree_on) {
            bool tree_done = false;
            Q4_TRY(tree_spec_step(a, sp, greedy, K_draft, K_verify, mvalid, mmil_draft, defer_tail, dp_rows, dp_tail, P_c,
                                  anchor, emitted, &tree_done));
            if (tree_done) return Status::Ok();
        }

        // ---- 2. trunk verify: [anchor, d_1..d_{K_verify}] in ONE strict rows-exact pass ----------------------------
        Q4_TRY(mgr->open_verify(*a.kv, R_verify));
        PassReq p{};
        p.kv = a.kv; p.st = st; p.ids = dtok; p.ids_view = sc.draft_tok.view();
        p.pos0 = P_c; p.rows = R_verify; p.mode = Mode::Verify; p.head = Head::Logits;
        p.capture_dflash_taps = dflash_on;
        // v0.7 (A): greedy steps need only the R_verify greedy targets (batched lossless HeadScreen, no [R, V] logits)
        // and, with the v0.2 device verdict, get the verdict from inside the same captured pass (no extra launch / sync).
        VerifyOut vo{};
        p.need_logits  = !greedy;
        p.fuse_verdict = greedy && mtp_opt.use_device_verdict();
        p.verify_out   = &vo;
        const Clock::time_point t_ver0 = (greedy && r3_zero_alloc_planner_on) ? Clock::now() : Clock::time_point{};
        Q4_TRY(run_pass(p, nullptr, 0, nullptr));

        // ---- 3. verdict ---------------------------------------------------------------------------------------------
        auto* mb = static_cast<int32_t*>(sc.mb_tok.host_ptr);
        uint32_t accepted = 0;
        emitted->clear();
        if (greedy && mtp_opt.use_device_verdict()) {
            if (!vo.verdict) {
                // Unfused fallback: greedy targets (unless the pass already produced them) + device verdict, ONE sync.
                if (!vo.targets) {
                    const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_verify, sp, 0, 0);
                    Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                }
                Q4_TRY(dispatch_mtp_verdict_greedy(*stream, sc.mb_tok.view(), sc.draft_tok.view(), sc.mtp_verdict.view(),
                                                   K_verify));
                Q4_TRY(commit_wait());
            }
            if (r3_zero_alloc_planner_on) {
                const double v_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ver0).count();
                bmtp.planner.verify_curve.observe(1u, R_verify, v_ms);
            }
            MtpVerdict mv{};
            Q4_TRY(Qwen4MtpOptimizer::decode_verdict(static_cast<const int32_t*>(sc.mtp_verdict.host_ptr), K_verify, &mv));
            accepted = mv.accepted_drafts;
            emitted->assign(mv.tokens, mv.tokens + mv.emitted_count);
        } else if (greedy) {
            if (!vo.targets) {
                const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_verify, sp, 0, 0);
                Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                Q4_TRY(commit_wait());
            }
            if (r3_zero_alloc_planner_on) {
                const double v_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ver0).count();
                bmtp.planner.verify_curve.observe(1u, R_verify, v_ms);
            }
            while (accepted < K_verify && dtok[accepted + 1u] == mb[accepted]) ++accepted;
            for (uint32_t i = 0; i < accepted; ++i) emitted->push_back(dtok[i + 1u]);
            emitted->push_back(mb[accepted]); // bonus = the target's own pick at the first mismatch (or after the last draft)
        } else {
            for (uint32_t j = 0; j < K_verify; ++j) mb[j] = dtok[j + 1u]; // drafts in (rows 0..K_verify-1); emitted tokens out
            SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_verify, sp, a.seed, P_c);
            q.draft_probs_f32 = sc.draft_probs.view();
            q.out_feedback = sc.feedback.view();
            Q4_TRY(st_dispatch_sample_mode_b(*stream, q));
            Q4_TRY(commit_wait());
            const auto* fb = static_cast<const TokenFeedbackSlot*>(sc.feedback.host_ptr);
            const uint32_t n = fb->num_emitted;
            if (n == 0 || n > R_verify) return Status::Err(ErrorCode::BackendError, "qwen4: Mode B returned a bad emitted count");
            for (uint32_t i = 0; i < n; ++i) emitted->push_back(fb->token_ids[i]);
            accepted = n - 1u;
        }
        if (mtp_opt.use_device_verdict()) mtp_opt.observe(accepted, K_draft);
        if (mtp_adapt_k3_v18_enabled()) a.k3.observe(accepted, K_draft); // per-request K3 controller (MTP steps only)
        // v0.19 / v0.21: feed drafted count K_draft (unverified truncated tail tokens yielded 0 accepts, so truncated
        // K_verify < K_draft never causes false 2 -> 3 promotion and persistent truncation pulls K_draft down).
        a.confk.observe(accepted, K_draft, mmil_draft, mvalid);
        record_mtp_conf_trunc_for_test(K_verify, K_draft, accepted);
        a.mtp_steps += 1;
        if (greedy && accepted < K_verify && !emitted->empty()) {
            a.shortlist_guard.observe_miss(emitted->back());
        }

        // ---- 3b. v0.7 (C): full accept of K_draft => complete the MTP row at P_c + K_draft now ----------------------
        // Identical inputs to the eager-chain version: mtp_yprime[(K_draft - 1) & 1], draft_tok[K_draft],
        // mtp_pos[K_draft], mtp_tail_work and the MTP KV / QSA planes are untouched by the trunk verify pass; it writes
        // mtp_krows[K_draft] for commit_verify. Note: when K_verify < K_draft and accepted == K_verify, draft step
        // j = K_verify ALREADY ran in the draft chain (writing mtp_krows[K_verify] and MTP KV[P_c + K_verify]), so
        // no deferred tail row is needed and commit_verify copies sc.X[K_verify] -> st->spec_xprev.
        bool xprev_saved = false;
        if (defer_tail && accepted == K_draft) {
            Q4_TRY(stream->copy_d2d_async(st->spec_xprev, sc.X.view(uint64_t(K_draft) * W * 2u), uint64_t(W) * 2u));
            xprev_saved = true;
            Q4_TRY(encode_mtp_draft_step(a, K_draft, P_c, sp, /*want_logits=*/false, dp_tail));
        }

        // ---- 4. commit: rows [anchor, d_1..d_accepted] are now part of the sequence ---------------------------------
        Q4_TRY(commit_verify(a.kv, st, R_verify, accepted + 1u, P_c, dtok, xprev_saved));
        if (dflash_leader()) {
            const uint32_t n_commit = accepted + 1u;
            const uint64_t tap_bytes = uint64_t(n_commit) * dflash_num_taps * D * 2u;
            Q4_TRY(dflash->ingest_rows(*stream, a.state_idx, sc.dflash_taps.view(0, tap_bytes), P_c, n_commit));
        }
        const uint32_t n_out   = delivered_tokens(a, emitted->data(), static_cast<uint32_t>(emitted->size()));
        const uint32_t acc_out = host_sampling::delivered_accepts(accepted, n_out);
        if (has_sl) {
            SlotLookup& sl = slot_lookup[a.state_idx];
            if (sl.sync.can_use_mtp()) (void)sl.sync.record_mtp_synced_step(P_c, accepted + 1u);
            sl.drafter.append_tokens(emitted->data(), n_out);
            if (greedy) {
                morph_observe_greedy(sl, dtok + 1, K_verify, mb, n_out <= accepted ? n_out : R_verify, acc_out,
                                     emitted->data(), n_out, /*from_morph=*/false);
            } else if (r1_morph_spec_on && sl.morph && n_out > 0u) {
                sl.morph->ingest_committed(std::span<const int32_t>(emitted->data(), n_out));
            }
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_draft_tokens_total += K_draft;
            metrics.spec_accepted_total += acc_out;
            metrics.spec_drafts_total += 1;
        }
        a.m.spec_proposed += K_draft;
        a.m.spec_accepted += acc_out;
        a.m.spec_steps += 1;
        return Status::Ok();
    }

    // =========================================================================================================
    // v25 DFlash2 speculative decoding (TP = 1 and TP = 2 lockstep)
    // =========================================================================================================
    // Head format the next DFlash2 lm_head top-16 takes (priority NVFP4_G16 head_screen draft head > FP8_PerRow
    // head_screen > BF16 lm_head), from live env reads + the rejection latches. Rank-symmetric on TP = 2: head_screen
    // state is startup-symmetric (tp_check_peer hs_state), env is process-wide, and both equal shards see the kernel
    // accept / reject a format identically (the eager path probes it on BOTH ranks, see dflash_gpu_draft_and_verify).
    // CROSS-LANE CAVEAT: the NVFP4_G16 weight carries the per-row draft_s_row in `row_scale`; that needs the Lane A
    // qw4_df_lm_head_top16_exact. The Wave 1 kernel ACCEPTS NVFP4_G16 and ignores row_scale (unscaled ranking: drafts
    // only, T = 0 parity intact, acceptance degraded), so the rejection latch does NOT fire there: run pre-merge builds
    // with STATOR_NO_V25_DFLASH_NVFP4_HEAD=1.
    uint8_t dflash_head_mode() const noexcept {
        if (head_screen.draft_valid() && head_screen.draft_vocab == Vl && head_screen.draft_dim == D &&
            !dflash_nvfp4_head_disabled() && !dflash_lm_nvfp4_rejected) {
            return kDFlashHeadNvfp4;
        }
        if (head_screen.valid() && !dflash_headscreen_disabled() && Qwen4CudaGraphRunner::head_screen_enabled() &&
            (!tp || tp2_headscreen_v24_enabled()) && !dflash_lm_fp8_rejected && head_screen.vocab == Vl &&
            head_screen.dim == D) {
            return kDFlashHeadFp8;
        }
        return kDFlashHeadBf16;
    }

    DenseWeight dflash_head_weight(uint8_t mode) const noexcept {
        DenseWeight dw{};
        dw.n_rows = Vl;
        dw.k_cols = D;
        if (mode == kDFlashHeadNvfp4) {
            dw.w         = head_screen.draft_w_q.view();
            dw.s_block   = head_screen.draft_sb.view();
            dw.row_scale = head_screen.draft_s_row.view(); // per-row F32 [Vl] global scale
            dw.quant     = QuantKind::NVFP4_G16;
        } else if (mode == kDFlashHeadFp8) {
            dw.w         = head_screen.w_fp8.view();
            dw.row_scale = head_screen.row_scale.view();
            dw.quant     = QuantKind::FP8_PerRow;
        } else {
            dw.w     = w->lm_head;
            dw.quant = QuantKind::None;
        }
        return dw;
    }

    // ONE fixed-format lm_head top-16 (no fallback): the graph-capturable body.
    Status dflash_lm_head_run(const BufferView& h_view, uint32_t rows, uint8_t mode, const BufferView& out_ids,
                              const BufferView& out_vals) {
        if (Vl == 0u) return Status::Ok();
        return dflash::qw4_df_lm_head_top16_exact(*stream, h_view, dflash_head_weight(mode), w->vocab_offset, rows,
                                                  out_ids, out_vals);
    }

    // Eager lm_head top-16 with the format fallback chain: a format the kernel declines (Unsupported /
    // InvalidArgument: validated before anything is launched) is latched off and the next one is tried. (A format the
    // kernel accepts but mis-handles is NOT caught here -- see the dflash_head_mode caveat.)
    Status dflash_lm_head_top16(const BufferView& h_view, uint32_t rows, const BufferView& out_ids,
                                const BufferView& out_vals) {
        if (Vl == 0u) return Status::Ok();
        for (;;) {
            const uint8_t mode = dflash_head_mode();
            const Status  st   = dflash_lm_head_run(h_view, rows, mode, out_ids, out_vals);
            if (st.ok()) return Status::Ok();
            if (mode == kDFlashHeadBf16 || (st.code != ErrorCode::Unsupported && st.code != ErrorCode::InvalidArgument)) {
                return st;
            }
            if (mode == kDFlashHeadNvfp4) {
                dflash_lm_nvfp4_rejected = true;
            } else {
                dflash_lm_fp8_rejected = true;
            }
        }
    }

    // v25 DFlash2 head graph gate (live): every input is rank-symmetric (env, config), never a per-rank latch.
    bool dflash_head_graphs_on() const noexcept {
        return (tp || df_head_graph) && graphs_on() && cfg.enable_cuda_graphs && !dflash_graphs_disabled() &&
               !dflash_head_graph_disabled();
    }

    // This rank's lm_head top-16 output slots for k_req rows: TP = 2 writes straight into the packed gather slots
    // (qw4_tp_dflash_gather_top16 then skips the two pack copies); TP = 1 uses df_top_ids / df_top_vals.
    BufferView dflash_local_ids(uint32_t k_req) const noexcept {
        return tp ? sc.df_top_pack.view(0, uint64_t(k_req) * kTpDFlashTopK * 4u) : sc.df_top_ids.view();
    }
    BufferView dflash_local_vals(uint32_t k_req) const noexcept {
        const uint64_t half = uint64_t(k_req) * kTpDFlashTopK * 4u;
        return tp ? sc.df_top_pack.view(half, half) : sc.df_top_vals.view();
    }

    // The whole draft head for k_req rows with a FIXED format `mode` (captured as ONE graph): TP = 2 broadcast_h ->
    // lm_head top-16 (into the packed slots) -> gather_top16 (packs the live mapped status word) -> rank 0: rank-1
    // status trailer D2H into st_words[4..8) + global top-16 merge. Every address depends only on (k_req, mode) and the
    // engine-global df_* scratch, so the graph serves every slot; captures `this` and values only (host-fallback
    // replays call it again).
    Status dflash_head_record(uint32_t k_req, uint8_t mode, bool merge) {
        BufferView h = sc.df_h.view(0, uint64_t(k_req) * D * 2u);
        if (tp) {
            TpDFlashBroadcastHArgs ba{};
            ba.local_h  = sc.df_h.view();
            ba.gathered = sc.df_h_gath.view();
            ba.rows     = k_req;
            Q4_TRY(qw4_tp_dflash_broadcast_h(*comm, *stream, w->tp_layout(), ba, &h));
        }
        Q4_TRY(dflash_lm_head_run(h, k_req, mode, dflash_local_ids(k_req), dflash_local_vals(k_req)));
        if (!tp) return Status::Ok();
        TpDFlashGatherTop16Args ga{};
        ga.local_ids    = dflash_local_ids(k_req);
        ga.local_vals   = dflash_local_vals(k_req);
        ga.local_status = sc.df_tp_status.view(0, kTpDFlashStatusTrailerBytes);
        ga.packed       = sc.df_top_pack.view();
        ga.gathered     = sc.df_top_gath.view();
        ga.rows         = k_req;
        TpDFlashGatheredTop16 gt{};
        Q4_TRY(qw4_tp_dflash_gather_top16(*comm, *stream, w->tp_layout(), ga, &gt));
        if (dflash_leader()) {
            auto* st_words = static_cast<uint32_t*>(sc.df_tp_status.host_ptr);
            Q4_TRY(stream->copy_d2h_async(st_words + 4, gt.status1, kTpDFlashStatusTrailerBytes));
            if (merge) {
                Q4_TRY(dflash::qw4_df_merge_top16_exact(*stream, gt.ids0, gt.vals0, gt.ids1, gt.vals1, k_req,
                                                        sc.df_top_merged_ids.view(), sc.df_top_merged_vals.view()));
            }
        }
        return Status::Ok();
    }

    // Adaptive-k trim of a full-depth selector chain (select_chain ran with conf_cut = 0): cumulative confidence cut of
    // the request's controller, then rounded to the 2-tier verify buckets {3, 7} using only real candidates (nk).
    static void dflash_adapt_trim(const DFlashAdaptState& s, uint32_t k_req, Qwen4DFlashProposal* prop) noexcept {
        if (prop->k == 0u) return;
        const uint32_t nk  = std::min(prop->k, k_req);
        const uint32_t raw = dflash_detail::adaptive_k(prop->probs, nk, k_req, dflash_adapt_conf_cut(s),
                                                       /*keep_min_one=*/true);
        prop->k = dflash_bucket_2tier_k(raw, nk);
    }

    // v25 reward-optimal k: the full-depth selector chain (drafted at k_req, conf_cut = 0) is trimmed to the verify depth
    // in {1, 2, 3, 5, 7} maximising expected tokens / ms under the request's calibration; the chain's confidences are kept
    // on `a` for dflash_reward_calib_update after the verify. Only real candidates (nk) are ever verified.
    static void dflash_reward_trim(Active& a, uint32_t k_req, Qwen4DFlashProposal* prop) noexcept {
        const uint32_t nk = std::min(prop->k, k_req);
        a.df_last_k       = nk;
        if (nk == 0u) {
            prop->k = 0u;
            return;
        }
        for (uint32_t i = 0; i < nk; ++i) a.df_last_probs[i] = prop->probs[i];
        prop->k = dflash_detail::dflash_reward_verify_k(prop->probs, nk, k_req, a.df_calib.gamma);
    }

    // Adaptive-k dispatch of dflash_gpu_draft_and_verify: reward-optimal trim (default) or the {3, 7} probe controller.
    static void dflash_adaptive_trim(Active& a, uint32_t k_req, Qwen4DFlashProposal* prop) noexcept {
        if (!dflash_reward_k_disabled()) dflash_reward_trim(a, k_req, prop);
        else dflash_adapt_trim(a.df_adapt, k_req, prop);
    }

    // Verify [anchor, draft_ids[0..K_draft-1]] (R = 1 + K_draft) through the exact trunk verify pass, commit the
    // accepted prefix (n_commit = accepted + 1), and ingest rows [0..n_commit) from sc.dflash_taps on rank 0 so
    // dflash->slot_kv_len(slot) == a.kv->seq_len stays strictly synchronized (both GPU-drafted and suffix-bypassed).
    // `prof_marks` (only dflash_gpu_draft_and_verify with STATOR_DFLASH_PROFILE=1, inside a df_prof step bracket) records
    // the verify_pass / commit_verify boundary marks and the graph-replay hits; false => no profiler work at all.
    Status dflash_verify_and_commit(Active& a, const int32_t* draft_ids, uint32_t K_draft, bool from_suffix,
                                    std::vector<int32_t>* emitted, bool prof_marks = false) {
        using Prof = DFlashPhaseProfiler;
        if (K_draft == 0u || K_draft > kMaxSpecDraft) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4 dflash: bad draft count");
        }
        for (uint32_t j = 0; j < K_draft; ++j) {
            if (draft_ids[j] < 0 || static_cast<uint32_t>(draft_ids[j]) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "qwen4 dflash: draft token id out of range");
            }
        }
        const SamplingParams& sp = a.req.sampling;
        const bool greedy = sp.temperature <= 0.0f && sp.logit_bias.empty();
        const uint32_t P_c = a.kv->seq_len;
        const int32_t anchor = a.toks.back();
        const uint32_t R_verify = K_draft + 1u;

        if (dual_drafter_on && a.state_idx < slot_lookup.size() &&
            slot_lookup[a.state_idx].sync.remaining_capacity() < R_verify) {
            Q4_TRY(flush_mtp_catchup(a, slot_lookup[a.state_idx]));
        }

        if (dflash_head_graph_disabled()) {
            Q4_TRY(sync_async_commit()); // Wave 1: unconditional drain of the previous step's async commit
        } else {
            // spec_step's guard: only an allocation / CoW in ensure_capacity may mutate the mapped page table under the
            // in-flight commit_verify / ingest_rows. Nothing else here touches what they read: draft_tok / mb_tok /
            // draft_probs / ple staging were last read by GPU work drained at the previous verify's commit_wait, and
            // every new GPU write below is stream-ordered after them. (Rank 0 GPU-drafted steps: select_chain's stream
            // sync already cleared the in-flight flags.)
            const uint32_t needed_pages = (P_c + R_verify + pt - 1u) / pt;
            if (async_commit_inflight &&
                (a.kv->full_page_ids.size() < needed_pages || P_c <= a.m.cached_tokens)) {
                Q4_TRY(commit_wait());
            }
        }
        Q4_TRY(mgr->ensure_capacity(*a.kv, P_c + R_verify));
        for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *a.kv, f);

        auto* dtok = static_cast<int32_t*>(sc.draft_tok.host_ptr);
        dtok[0] = anchor;
        for (uint32_t j = 0; j < K_draft; ++j) dtok[j + 1u] = draft_ids[j];

        Q4_TRY(mgr->open_verify(*a.kv, R_verify));
        PassReq p{};
        p.kv = a.kv; p.st = a.st; p.ids = dtok; p.ids_view = sc.draft_tok.view();
        p.pos0 = P_c; p.rows = R_verify; p.mode = Mode::Verify; p.head = Head::Logits;
        // Rank-symmetric graph key bit (both ranks hit/miss CudaGraphPool together); only rank 0 captures taps.
        p.capture_dflash_taps = dflash_on;
        VerifyOut vo{};
        p.need_logits  = !greedy;
        p.fuse_verdict = greedy;
        p.verify_out   = &vo;
        const uint64_t rep0 = prof_marks ? graph_runner.graph_replays() : 0u;
        Q4_TRY(run_pass(p, nullptr, 0, nullptr));
        const bool ver_graph_hit = prof_marks && graph_runner.graph_replays() > rep0;

        uint32_t accepted = 0;
        emitted->clear();
        if (greedy) {
            if (vo.verdict) {
                MtpVerdict mv{};
                Q4_TRY(Qwen4MtpOptimizer::decode_verdict(static_cast<const int32_t*>(sc.mtp_verdict.host_ptr), K_draft, &mv));
                accepted = mv.accepted_drafts;
                emitted->assign(mv.tokens, mv.tokens + mv.emitted_count);
            } else {
                if (!vo.targets) {
                    const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_verify, sp, 0, 0);
                    Q4_TRY(st_dispatch_sample_greedy(*stream, q));
                    Q4_TRY(commit_wait());
                }
                const auto* mb = static_cast<const int32_t*>(sc.mb_tok.host_ptr);
                while (accepted < K_draft && dtok[accepted + 1u] == mb[accepted]) ++accepted;
                for (uint32_t i = 0; i < accepted; ++i) emitted->push_back(dtok[i + 1u]);
                emitted->push_back(mb[accepted]);
            }
        } else {
            // Exact Mode B (T > 0) rejection sampling with deterministic one-hot draft distribution q_j = delta_{d_j}.
            auto* mb    = static_cast<int32_t*>(sc.mb_tok.host_ptr);
            auto* q_all = static_cast<float*>(sc.draft_probs.host_ptr);
            for (uint32_t j = 0; j < K_draft; ++j) {
                mb[j] = dtok[j + 1u];
                q_all[uint64_t(j) * V + uint32_t(dtok[j + 1u])] = 1.0f;
            }
            SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_verify, sp, a.seed, P_c);
            q.draft_probs_f32 = sc.draft_probs.view();
            q.out_feedback    = sc.feedback.view();
            const Status ms = st_dispatch_sample_mode_b(*stream, q);
            const Status ws = ms.ok() ? commit_wait() : ms;
            for (uint32_t j = 0; j < K_draft; ++j) {
                q_all[uint64_t(j) * V + uint32_t(dtok[j + 1u])] = 0.0f;
            }
            Q4_TRY(ws);
            const auto* fb = static_cast<const TokenFeedbackSlot*>(sc.feedback.host_ptr);
            const uint32_t n = fb->num_emitted;
            if (n == 0u || n > R_verify) {
                return Status::Err(ErrorCode::BackendError, "qwen4 dflash: Mode B returned a bad emitted count");
            }
            for (uint32_t i = 0; i < n; ++i) emitted->push_back(fb->token_ids[i]);
            accepted = n - 1u;
        }

        const uint32_t n_commit = accepted + 1u;
        uint64_t       rep1     = 0u;
        if (prof_marks) {
            df_prof.mark(*stream, Prof::kMVerifyPass1);
            rep1 = graph_runner.graph_replays();
        }
        if (dual_drafter_on && a.state_idx < slot_lookup.size()) {
            SlotLookup& sl = slot_lookup[a.state_idx];
            if (a.st->spec_xprev.valid() && sl.sync.can_use_mtp()) {
                const uint32_t row_bytes = W * 2u;
                const uint32_t xp_cap = sl.sync.capacity();
                const uint32_t slot0 = sl.sync.xprev_slot(P_c);
                Q4_TRY(stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot0) * row_bytes), a.st->spec_xprev,
                                              row_bytes));
                if (n_commit > 1u) {
                    const uint32_t tail_n = n_commit - 1u;
                    const uint32_t slot1 = sl.sync.xprev_slot(P_c + 1u);
                    const uint32_t c1 = std::min<uint32_t>(tail_n, xp_cap - slot1);
                    Q4_TRY(stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot1) * row_bytes), sc.X.view(),
                                                  uint64_t(c1) * row_bytes));
                    if (c1 < tail_n) {
                        Q4_TRY(stream->copy_d2d_async(sl.xprev_ring.view(), sc.X.view(uint64_t(c1) * row_bytes),
                                                      uint64_t(tail_n - c1) * row_bytes));
                    }
                }
                (void)sl.sync.record_committed_tokens(P_c, dtok, n_commit);
            }
        }
        Q4_TRY(commit_verify(a.kv, a.st, R_verify, n_commit, P_c, dtok,
                             /*xprev_saved=*/!dual_drafter_on, /*skip_mtp_qsa_tail=*/true));
        const uint32_t n_out   = delivered_tokens(a, emitted->data(), static_cast<uint32_t>(emitted->size()));
        const uint32_t acc_out = host_sampling::delivered_accepts(accepted, n_out);
        if (dual_drafter_on && a.state_idx < slot_lookup.size()) {
            slot_lookup[a.state_idx].drafter.append_tokens(emitted->data(), n_out);
        }
        if (prof_marks) {
            df_prof.mark(*stream, Prof::kMCommit1);
            df_prof.note_graphs(ver_graph_hit, /*has_commit=*/true, graph_runner.graph_replays() > rep1);
        }
        if (dflash_leader()) {
            const uint64_t tap_bytes = uint64_t(n_commit) * dflash_num_taps * D * 2u;
            Q4_TRY(dflash->ingest_rows(*stream, a.state_idx, sc.dflash_taps.view(0, tap_bytes), P_c, n_commit));
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_draft_tokens_total += K_draft;
            metrics.spec_accepted_total += acc_out;
            metrics.spec_drafts_total += 1;
            if (from_suffix) {
                metrics.suffix_draft_tokens_tot += K_draft;
                metrics.suffix_accepted_tot += acc_out;
            }
        }
        // Spark adaptive k: only GPU-drafted outcomes describe the drafter (suffix hits are history copies). Rank 0
        // owns the decision; rank 1 receives k_req / the trimmed proposal over the command channel / wire.
        if (!from_suffix && dflash_leader()) {
            if (cfg.spec.adaptive_cut && !dflash_adaptive_k_disabled() && !dflash_reward_k_disabled()) {
                // K_draft <= df_last_k whenever the trim saved this step's confidences (min() only guards a live flag flip).
                dflash_detail::dflash_reward_calib_update(&a.df_calib, a.df_last_probs, std::min(K_draft, a.df_last_k),
                                                          accepted);
            } else {
                dflash_adapt_update(&a.df_adapt, K_draft, accepted);
            }
        }
        df_last_accepted = accepted;
        a.m.spec_proposed += K_draft;
        a.m.spec_accepted += acc_out;
        a.m.spec_steps += 1;
        return Status::Ok();
    }

    // Run GPU DFlash2 proposal (rank 0 body -> TP=2 hidden broadcast -> per-rank lm_head top-16 -> TP=2 gather/merge ->
    // rank 0 select_chain -> TP=2 proposal broadcast) followed by trunk verify, commit, and tap ingest.
    // On TP = 2, once rank 0 has broadcast kStepDraft, NEITHER rank may early-return before completing all three
    // collectives (broadcast_h, gather_top16, broadcast_bytes(&wire)): any rank-0 error is carried in wire.k=UINT32_MAX
    // so both ranks abort the step in lockstep without hanging or desynchronising the control stream.
    // v25 Wave 2 head path: with head graphs on (dflash_head_graphs_on), the first use of a (k_req, ROCE_FAST bit, head
    // format) runs eagerly (settles the format latches, warms lazy kernel setup outside capture), the second captures
    // dflash_head_record as ONE graph (TP = 2: after the tp_before_capture rendezvous) and later uses replay it. The
    // warm-up counters advance identically on both ranks (same kStepDraft k_req sequence, process-wide env, symmetric
    // startup head_screen; the eager step probes the format on BOTH ranks even when rank 0's body failed), so both
    // ranks reach tp_before_capture / capture on the same step. The graph path runs the head even after a rank-0 body
    // failure (df_h is valid scratch; the result is discarded): rank 1 cannot know, and the collectives must pair up.
    Status dflash_gpu_draft_and_verify(Active& a, uint32_t k_req, std::vector<int32_t>* emitted) {
        using Prof = DFlashPhaseProfiler;
        const uint32_t P_c    = a.kv->seq_len;
        const int32_t  anchor = a.toks.back();
        const bool     prof   = dflash_prof_on;
        Status         step_st = Status::Ok();
        if (prof) {
            df_prof.begin_step();
            df_prof.mark(*stream, Prof::kMStart);
        }
        if (dflash_leader()) {
            const uint32_t kv_len = dflash->slot_kv_len(a.state_idx);
            if (kv_len > P_c) step_st = dflash->truncate_slot(a.state_idx, P_c);
            if (step_st.ok()) {
                step_st = dflash->propose_body(*stream, a.state_idx, w->embed, anchor, static_cast<int32_t>(P_c), k_req,
                                               sc.df_h.view());
            }
            if (!tp && !step_st.ok()) return step_st;
        }
        if (prof) df_prof.mark(*stream, Prof::kMPropose);

        // ---- draft head: [TP: broadcast_h] -> lm_head top-16 -> [TP: gather_top16 -> rank 0 status D2H + merge] ----
        const uint8_t hmode = dflash_head_mode();
        const bool    merge = tp && !w->tp_layout().vocab_range_of(1u).empty();
        auto* const   st_words = tp ? static_cast<uint32_t*>(sc.df_tp_status.host_ptr) : nullptr;
        bool          head_graph = false;
        uint8_t*      warm = nullptr;
        if (dflash_head_graphs_on() && k_req <= kMaxSpecDraft) {
            warm = &df_head_warm[k_req][(tp && roce_fast_v24_enabled()) ? 1u : 0u][hmode];
        }
        if (warm != nullptr && *warm >= 1u) {
            // Live status word, packed by the captured gather from mapped memory on every replay (its previous reader,
            // the last step's gather, was drained by that step's verify commit_wait / finish()).
            if (tp) {
                st_words[0] = step_st.ok() ? 1u : 0u;
                st_words[1] = st_words[2] = st_words[3] = 0u;
                st_words[4] = 0u;
            }
            GraphKey key{};
            key.step_kind    = kDFlashHeadStepKind;
            key.rows         = static_cast<uint16_t>(k_req);
            key.batch_bucket = static_cast<uint16_t>(1u | tp_key_bits(hmode != kDFlashHeadBf16));
            key.spec_mode    = 0u;
            key.flags        = static_cast<uint8_t>(hmode | (merge ? 4u : 0u));
            if (prof) df_prof.mark(*stream, Prof::kMBcastH); // fused graph: attributed to lm_head_top16
            if (*warm == 2u && stream->has_graph(key)) {
                Q4_TRY(stream->launch_graph(key));
            } else {
                Q4_TRY(tp_before_capture(key, true));
                const Status cs = stream->capture_and_launch(
                    key, [this, k_req, hmode, merge]() { return dflash_head_record(k_req, hmode, merge); });
                if (!cs.ok()) {
                    if (!tp) {
                        *warm         = 0u;
                        df_head_graph = false; // single-device fallback to eager (like Qwen4DFlashDrafter::propose_body)
                        Q4_TRY(dflash_head_record(k_req, hmode, merge));
                    } else {
                        return cs;
                    }
                } else {
                    *warm      = 2u;
                    head_graph = true;
                }
            }
            if (*warm == 2u) head_graph = true;
            if (prof) {
                df_prof.mark(*stream, Prof::kMLmHead);
                df_prof.mark(*stream, Prof::kMGather);
            }
        } else {
            if (warm != nullptr) *warm = 1u;
            // Eager (exact Wave 1 order): broadcast_h, lm_head top-16 with the format fallback chain, gather + merge.
            BufferView h_for_lm{};
            if (tp) {
                TpDFlashBroadcastHArgs ba{};
                ba.local_h  = sc.df_h.view();
                ba.gathered = sc.df_h_gath.view();
                ba.rows     = k_req;
                Q4_TRY(qw4_tp_dflash_broadcast_h(*comm, *stream, w->tp_layout(), ba, &h_for_lm));
            } else {
                h_for_lm = sc.df_h.view(0, uint64_t(k_req) * D * 2u);
            }
            if (prof) df_prof.mark(*stream, Prof::kMBcastH);
            // TP = 2 runs the head even after a rank-0 body failure so both ranks probe the format latches alike.
            if (step_st.ok() || tp) {
                const Status lm_st = dflash_lm_head_top16(h_for_lm, k_req, dflash_local_ids(k_req),
                                                          dflash_local_vals(k_req));
                if (!lm_st.ok()) {
                    if (!tp) return lm_st;
                    if (step_st.ok()) step_st = lm_st;
                }
            }
            if (prof) df_prof.mark(*stream, Prof::kMLmHead);
            if (tp) {
                st_words[0] = step_st.ok() ? 1u : 0u;
                st_words[1] = st_words[2] = st_words[3] = 0u;
                st_words[4] = 0u;
                TpDFlashGatherTop16Args ga{};
                ga.local_ids    = dflash_local_ids(k_req);
                ga.local_vals   = dflash_local_vals(k_req);
                ga.local_status = sc.df_tp_status.view(0, kTpDFlashStatusTrailerBytes);
                ga.packed       = sc.df_top_pack.view();
                ga.gathered     = sc.df_top_gath.view();
                ga.rows         = k_req;
                TpDFlashGatheredTop16 gt{};
                Q4_TRY(qw4_tp_dflash_gather_top16(*comm, *stream, w->tp_layout(), ga, &gt));
                if (dflash_leader()) {
                    // Stage rank 1's status trailer into pinned host memory before select_chain's stream sync.
                    if (step_st.ok()) {
                        step_st = stream->copy_d2h_async(st_words + 4, gt.status1, kTpDFlashStatusTrailerBytes);
                    }
                    if (step_st.ok() && merge) {
                        step_st = dflash::qw4_df_merge_top16_exact(*stream, gt.ids0, gt.vals0, gt.ids1, gt.vals1, k_req,
                                                                   sc.df_top_merged_ids.view(),
                                                                   sc.df_top_merged_vals.view());
                    }
                }
            }
            if (prof) df_prof.mark(*stream, Prof::kMGather);
        }

        // ---- rank 0 selector (+ Spark adaptive k trim) -> TP = 2 wire proposal -------------------------------------
        Qwen4DFlashProposal prop{};
        const float conf_cut = cfg.spec.adaptive_cut ? 0.0f : cfg.spec.fixed_cut;
        const bool  adaptive = cfg.spec.adaptive_cut && !dflash_adaptive_k_disabled();
        const bool  elide    = !dflash_head_graph_disabled();
        if (tp) {
            TpDFlashWireProposal wire{};
            if (dflash_leader()) {
                const TpDFlashGatheredTop16 gt = tp_dflash_gathered_top16_views(sc.df_top_gath.view(), k_req);
                const BufferView sel_ids  = merge ? sc.df_top_merged_ids.view() : gt.ids0;
                const BufferView sel_vals = merge ? sc.df_top_merged_vals.view() : gt.vals0;
                if (step_st.ok()) {
                    step_st = dflash->select_chain(*stream, sc.df_h.view(), sel_ids, sel_vals, anchor, k_req, conf_cut,
                                                   /*keep_min_one=*/true, &prop);
                    if (step_st.ok() && elide) {
                        // select_chain synchronised the stream: the previous step's async commit / ingest are done.
                        async_commit_inflight = false;
                        async_tail_inflight   = false;
                    }
                }
                if (prof) df_prof.mark(*stream, Prof::kMSelect);
                if (step_st.ok() && st_words[4] == 0u) {
                    step_st = Status::Err(ErrorCode::BackendError, "qwen4 tp dflash: rank 1 lm_head top-16 failed");
                }
                if (step_st.ok() && adaptive) dflash_adaptive_trim(a, k_req, &prop);
                wire.magic = kTpReqMagic;
                if (step_st.ok()) {
                    wire.k = std::min<uint32_t>(prop.k, k_req);
                    for (uint32_t i = 0; i < wire.k; ++i) wire.ids[i] = prop.ids[i];
                } else {
                    wire.k = UINT32_MAX;
                }
            } else if (prof) {
                df_prof.mark(*stream, Prof::kMSelect);
            }
            const auto tw = prof ? Clock::now() : Clock::time_point{};
            Q4_TRY(comm->broadcast_bytes(&wire, sizeof(wire)));
            if (prof) df_prof.add_wire_ms(ms_since(tw));
            if (!step_st.ok()) return step_st;
            if (wire.magic != kTpReqMagic || wire.k == UINT32_MAX || wire.k > k_req) {
                return Status::Err(ErrorCode::BackendError,
                                   "qwen4 tp dflash: draft step failed or malformed wire proposal");
            }
            prop.k = wire.k;
            for (uint32_t i = 0; i < prop.k; ++i) prop.ids[i] = wire.ids[i];
        } else {
            Q4_TRY(dflash->select_chain(*stream, sc.df_h.view(), sc.df_top_ids.view(), sc.df_top_vals.view(), anchor,
                                        k_req, conf_cut, /*keep_min_one=*/true, &prop));
            if (elide) {
                async_commit_inflight = false; // select_chain synchronised the stream
                async_tail_inflight   = false;
            }
            if (prof) df_prof.mark(*stream, Prof::kMSelect);
            prop.k = std::min<uint32_t>(prop.k, k_req);
            if (adaptive) dflash_adaptive_trim(a, k_req, &prop);
        }

        // ---- trunk verify + commit + tap ingest ---------------------------------------------------------------------
        if (prof) df_prof.mark(*stream, Prof::kMVerify0);
        uint32_t accepted = 0u;
        if (prop.k == 0u) {
            PassReq p{};
            p.kv = a.kv; p.st = a.st; p.ids = &a.toks.back(); p.pos0 = P_c; p.rows = 1u; p.mode = Mode::Decode;
            p.need_logits = false;
            p.capture_dflash_taps = dflash_on;
            int32_t        tok  = 0;
            const uint64_t rep0 = prof ? graph_runner.graph_replays() : 0u;
            Q4_TRY(pass_and_pick(p, &a.req.sampling, a.seed, &tok));
            if (prof) {
                // No commit_verify here: both boundary marks are still recorded so every step resolves kNeed.
                df_prof.mark(*stream, Prof::kMVerifyPass1);
                df_prof.mark(*stream, Prof::kMCommit1);
                df_prof.note_graphs(graph_runner.graph_replays() > rep0, /*has_commit=*/false, false);
            }
            if (p.capture_dflash_taps && dflash_leader() && dflash->slot_kv_len(a.state_idx) == P_c) {
                const uint64_t tap_bytes = uint64_t(dflash_num_taps) * D * 2u;
                Q4_TRY(dflash->ingest_rows(*stream, a.state_idx, sc.dflash_taps.view(0, tap_bytes), P_c, 1u));
            }
            emitted->assign(1u, tok);
        } else {
            Q4_TRY(dflash_verify_and_commit(a, prop.ids, prop.k, /*from_suffix=*/false, emitted, /*prof_marks=*/prof));
            accepted = df_last_accepted;
        }
        if (prof) {
            df_prof.mark(*stream, Prof::kMVerify1);
            df_prof.end_step(tp_rank, k_req, prop.k, accepted, head_graph, hmode);
        }
        return Status::Ok();
    }

    // Tokens this request may still emit (UINT32_MAX when max_tokens == 0).
    static uint32_t remaining_tokens(const Active& a) {
        const uint32_t mt = a.req.sampling.max_tokens;
        if (mt == 0) return std::numeric_limits<uint32_t>::max();
        return mt > a.gen ? mt - a.gen : 0u;
    }

    bool dflash_spec_eligible(const Active& a) const {
        if (!dflash_on || !a.mtp_eligible || !spec_rt.load(std::memory_order_relaxed) || a.st == nullptr ||
            !a.req.sampling.logit_bias.empty() || spec_k == 0u) {
            return false;
        }
        if (a.req.sampling.temperature > 0.0f && !cfg.spec.sampled_spec) return false;
        if (dflash_leader() && a.kv != nullptr && dflash->slot_kv_len(a.state_idx) < a.kv->seq_len) return false;
        return true;
    }

    bool mtp_spec_eligible(const Active& a) const {
        if (!mtp_on || !a.mtp_eligible || !spec_rt.load(std::memory_order_relaxed) || a.st == nullptr ||
            !a.req.sampling.logit_bias.empty()) {
            return false;
        }
        const uint32_t k_eff = mtp_opt.is_v02_enabled() ? mtp_opt.max_k() : spec_k;
        return a.st->spec_xprev.valid() && k_eff > 0;
    }

    bool spec_eligible(const Active& a) const {
        if (solospec_on) return solospec_eligible(a);
        if (dual_drafter_on) return dflash_spec_eligible(a) || mtp_spec_eligible(a);
        if (dflash_on) return dflash_spec_eligible(a);
        return mtp_spec_eligible(a);
    }

    bool solospec_eligible(const Active& a) const {
        return solospec_on && ss.ready && solospec_adapter != nullptr && spec_rt.load(std::memory_order_relaxed) &&
               a.st != nullptr && a.kv != nullptr && ss.block_size >= 2u;
    }

    // ---- SoloSpec self-speculation (Two-pass LoRA block-diffusion draft + IEEE-strict TreePlan32 verify) -------
    Status apply_solospec_lora(const SoloSpecLoraProj& lp, const BufferView& x, const BufferView& y, uint32_t rows) {
        if (!lp.valid() || rows == 0u) return Status::Ok();
        SoloSpecLoraAddArgs la{};
        la.x         = x;
        la.a         = lp.a;
        la.b         = lp.b;
        la.tmp       = ss.lora_tmp.view();
        la.y         = y;
        la.row_start = 0u;
        la.row_count = rows;
        la.k_in      = lp.k_in;
        la.rank      = lp.rank;
        la.n_out     = lp.n_out;
        la.scale     = lp.scale;
        return dispatch_solospec_lora_add(*stream, la);
    }

    template <bool TP>
    Status encode_solospec_draft_moe(const LayerWeights& L, uint32_t rows) {
        const MoeWeights& Mw    = L.moe;
        const uint32_t    k_req = ss.draft_experts;
        const bool        use_block =
            solospec_detail::block_moe_enabled() && k_req > 0u && k_req <= mc.top_k && k_req < mc.num_experts &&
            mc.num_experts <= 512u;
        if (!use_block) {
            PassReq fake{};
            fake.rows = rows;
            fake.mode = Mode::Verify;
            return encode_moe<TP>(fake, L, UINT32_MAX);
        }

        // 1. Router logits for ALL draft rows -> block-shared Eq. 9 selection (one shared K_e expert set).
        Bf16GemvArgs rg{};
        rg.x    = sc.x_in.view();
        rg.w    = Mw.router;
        rg.y    = sc.m_logits.view();
        rg.rows = rows;
        rg.n    = mc.num_experts;
        rg.k    = D;
        Q4_TRY(k.bf16_gemv(*stream, rg));

        SoloSpecBlockMoeRouteArgs br{};
        br.logits      = sc.m_logits.view();
        br.ids         = sc.m_ids.view();
        br.weights     = sc.m_w.view();
        br.probs       = sc.m_probs.view();
        br.union_ids   = sc.m_union.view();
        br.union_count = sc.m_ucount.view();
        br.rows        = rows;
        br.n_experts   = mc.num_experts;
        br.k_e         = k_req;
        br.eta         = kSoloSpecBlockMoeEta;
        Q4_TRY(dispatch_solospec_block_moe_route(*stream, br));

        // 2. Run routed + shared experts reusing the SAME shared K_e experts.
        //    For NVFP4 with rows >= kMmaMinRows (8), run ONE single grouped nvfp4_moe_mma pass so all K_e shared
        //    experts are read from DRAM ONCE across all B=8..16 draft rows instead of twice!
        if (Mw.experts.is_nvfp4) {
            auto fill_nv = [&](uint32_t r0, uint32_t n) {
                nvfp4::Nvfp4MoeLayerArgs a{};
                a.x                 = sc.x_in.view(uint64_t(r0) * D * 2u);
                a.w_router          = Mw.router;
                a.experts           = Mw.experts.nvfp4;
                a.w_sh_gate         = Mw.sh_gate.w;
                a.w_sh_up           = Mw.sh_up.w;
                a.w_sh_down         = Mw.sh_down.w;
                a.w_sh_gate_scalar  = Mw.sh_gate_scalar;
                a.shared_ff         = mc.shared_inter;
                a.sh_gate_quant     = Mw.sh_gate.quant;
                a.sh_up_quant       = Mw.sh_up.quant;
                a.sh_down_quant     = Mw.sh_down.quant;
                a.sh_gate_aux1      = dense_aux1(Mw.sh_gate);
                a.sh_gate_aux2      = dense_aux2(Mw.sh_gate);
                a.sh_up_aux1        = dense_aux1(Mw.sh_up);
                a.sh_up_aux2        = dense_aux2(Mw.sh_up);
                a.sh_down_aux1      = dense_aux1(Mw.sh_down);
                a.sh_down_aux2      = dense_aux2(Mw.sh_down);
                a.sh_gate_fp8_w     = Mw.sh_gate.fp8_w;
                a.sh_gate_fp8_scale = Mw.sh_gate.fp8_row_scale;
                a.sh_up_fp8_w       = Mw.sh_up.fp8_w;
                a.sh_up_fp8_scale   = Mw.sh_up.fp8_row_scale;
                a.sh_down_fp8_w     = Mw.sh_down.fp8_w;
                a.sh_down_fp8_scale = Mw.sh_down.fp8_row_scale;
                a.sh_x_fp8          = sc.m_fp8_x.view();
                a.sh_x_scale        = sc.m_fp8_xs.view();
                a.sh_raw_f32        = sc.m_fp8_raw.view();
                a.sh_w_fp8          = sc.m_nvfp4_wfp8.view();
                a.sh_w_row_scale    = sc.m_nvfp4_wrs.view();
                a.logits            = sc.m_logits.view(uint64_t(r0) * mc.num_experts * 2u);
                a.ids               = sc.m_ids.view(uint64_t(r0) * k_req * 4u);
                a.weights           = sc.m_w.view(uint64_t(r0) * k_req * 2u);
                a.probs             = sc.m_probs.view(uint64_t(r0) * mc.num_experts * 4u);
                a.union_ids         = sc.m_union.view();
                a.union_count       = sc.m_ucount.view();
                a.h                 = sc.m_h.view();
                a.y_experts         = sc.m_ye.view();
                a.sh_g              = sc.m_shg.view();
                a.sh_u              = sc.m_shu.view();
                a.sh_h              = sc.m_shh.view();
                a.sh_out            = sc.m_sho.view();
                a.sh_gate           = sc.m_shgate.view();
                a.out               = sc.y.view(uint64_t(r0) * D * 2u);
                a.hc_x              = sc.X.view(uint64_t(r0) * W * 2u);
                a.hc_inj            = sc.inj.view(uint64_t(r0) * HC * 2u);
                a.rows              = n;
                a.top_k             = k_req;
                a.hf_bitwise        = false;
                a.hc_fuse           = !TP;
                a.hc_count          = HC;
                a.y_discard         = !TP;
                a.skip_route        = true;
                return a;
            };
            bool mma_done = false;
            if (rows >= nvfp4::kMmaMinRows) {
                Status ne;
                mma_done = nvfp4::nvfp4_moe_mma(k, *stream, fill_nv(0u, rows), sc.m_group_ws.view(), &ne);
                if (!mma_done && !ne.ok()) return ne;
            }
            if (!mma_done) {
                for (uint32_t r0 = 0; r0 < rows; r0 += kMoeRowBlock) {
                    const uint32_t n = std::min<uint32_t>(kMoeRowBlock, rows - r0);
                    Q4_TRY(nvfp4::nvfp4_moe_exact(k, *stream, fill_nv(r0, n)));
                }
            }
        } else {
            const MoeExpertWeights experts = to_kernel_experts(Mw.experts);
            for (uint32_t r0 = 0; r0 < rows; r0 += kMoeRowBlock) {
                const uint32_t n = std::min<uint32_t>(kMoeRowBlock, rows - r0);
                MoeLayerArgs   a{};
                a.x                = sc.x_in.view(uint64_t(r0) * D * 2u);
                a.w_router         = Mw.router;
                a.experts          = experts;
                a.w_sh_gate        = Mw.sh_gate.w;
                a.w_sh_up          = Mw.sh_up.w;
                a.w_sh_down        = Mw.sh_down.w;
                a.w_sh_gate_scalar = Mw.sh_gate_scalar;
                a.shared_ff        = mc.shared_inter;
                a.logits           = sc.m_logits.view(uint64_t(r0) * mc.num_experts * 2u);
                a.ids              = sc.m_ids.view(uint64_t(r0) * k_req * 4u);
                a.weights          = sc.m_w.view(uint64_t(r0) * k_req * 2u);
                a.probs            = sc.m_probs.view(uint64_t(r0) * mc.num_experts * 4u);
                a.union_ids        = sc.m_union.view();
                a.union_count      = sc.m_ucount.view();
                a.h                = sc.m_h.view();
                a.y_experts        = sc.m_ye.view();
                a.sh_g             = sc.m_shg.view();
                a.sh_u             = sc.m_shu.view();
                a.sh_h             = sc.m_shh.view();
                a.sh_out           = sc.m_sho.view();
                a.sh_gate          = sc.m_shgate.view();
                a.out              = sc.y.view(uint64_t(r0) * D * 2u);
                a.hc_x             = sc.X.view(uint64_t(r0) * W * 2u);
                a.hc_inj           = sc.inj.view(uint64_t(r0) * HC * 2u);
                a.rows             = n;
                a.top_k            = k_req;
                a.hf_bitwise       = false;
                a.hc_fuse          = !TP;
                a.hc_count         = HC;
                a.y_discard        = false;
                a.skip_route       = true;
                Q4_TRY(k.moe_layer(*stream, a));
            }
        }
        if constexpr (TP) {
            return tp_allreduce_hc_write(rows);
        }
        return Status::Ok();
    }

    template <bool TP>
    Status solospec_draft_pass_t(Active& a, uint32_t P_c, uint32_t B, int32_t anchor, uint32_t top_k) {
        Qwen4SlotState& st = *a.st;
        // Prepare carry block: row 0 is ALWAYS exact pending anchor; rows 1..B-1 use carry or mask.
        if (!solospec_detail::carry_enabled()) {
            solospec_detail::carry_reset(&a.ss_carry, B, ss.carry_k, ss.mask_token_id);
        }
        a.ss_carry.block_size          = B;
        a.ss_carry.rows[0].k_valid     = 0u;
        a.ss_carry.rows[0].fallback_id = anchor;
        std::memcpy(ss.carry.host_ptr, &a.ss_carry, sizeof(SoloSpecCarryBlock));

        // Linear TreePlan32 for read-only causal GDN draft pass (keep_node = -1, state_out invalid => zero mutation).
        TreePlan32 dp{};
        solospec_detail::tree32_reset(&dp, anchor);
        dp.num_nodes = static_cast<int32_t>(B);
        for (uint32_t r = 1u; r < B; ++r) {
            dp.parent[r]    = static_cast<int8_t>(r - 1u);
            dp.token_ids[r] = ss.mask_token_id;
        }
        if (!solospec_detail::schedule_tree32_gdn(&dp, kTreeKeepNone)) {
            return Status::Err(ErrorCode::InvalidArgument, "solospec: failed to build draft linear GDN plan");
        }
        std::memcpy(ss.draft_plan.host_ptr, &dp, sizeof(TreePlan32));

        // mRoPE positions P_c + 0..B-1
        auto* pos = static_cast<int32_t*>(sc.pos.host_ptr);
        for (uint32_t ax = 0; ax < 3u; ++ax) {
            for (uint32_t r = 0; r < B; ++r) pos[size_t(ax) * R + r] = static_cast<int32_t>(P_c + r);
        }

        // Exact PLE gather for row 0 ONLY (draft rows 1..B-1 have zero PLE residual, matching training contract).
        BufferView ple_e0{};
        if (mc.ple.present) {
            const uint32_t stage = ple_stage;
            ple_stage ^= 1u;
            Q4_TRY(ple_gather_rows_cpu(w->ple, &anchor, 1u, st.ple_ctx, mc.eos_id, ple_row_ids.data(),
                                       static_cast<uint16_t*>(sc.ple_host[stage].host_ptr)));
            const uint64_t bytes = uint64_t(mc.ple.embed_dim) * 2u;
            Q4_TRY(stream->copy_h2d_async(sc.ple_e[stage].view(0, bytes), sc.ple_host[stage].host_ptr, bytes));
            ple_e0 = sc.ple_e[stage].view(0, bytes);
        }

        SoloSpecSoftEmbedArgs sea{};
        sea.carry    = ss.carry.view();
        sea.embed    = w->embed;
        sea.x        = sc.X.view();
        sea.rows     = B;
        sea.d_model  = D;
        sea.hc_count = HC;
        sea.vocab    = V;
        Q4_TRY(dispatch_solospec_soft_embed_hc_init(*stream, sea));

        const auto&    lora_layers = solospec_adapter->layers();
        const uint32_t Hq = mc.num_heads, Hk = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t bg = mc.budget_groups(), qk_w = (ih + 1u) * 128u;
        const uint32_t Hv = mc.lin_v_heads, Hk_gdn = mc.lin_k_heads, C = mc.gdn_conv_dim();
        const uint64_t cs = uint64_t(3u) * C * 2u, ss_bytes = uint64_t(Hv) * 128u * 128u * 4u;

        const bool draft_tc = B >= prefill::kTcMinRows;
        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            const LayerWeights&      L  = w->layers[l];
            const SoloSpecLayerLora& lo = lora_layers[l];

            if (mc.ple.present && l == mc.ple.layer) {
                // Row 0 exact PLE into sc.X[0] without mutating st.ple_ring (ring_out -> ss.ple_junk).
                const PleWeights& P  = w->ple;
                const uint32_t    Pd = mc.ple.embed_dim;
                Q4_TRY(gemv(ple_e0, P.key, sc.ple_kp.view(), 1u, W, Pd, false, false, false));
                Q4_TRY(gemv(ple_e0, P.value, sc.ple_v.view(), 1u, D, Pd, false, false, false));
                RmsNormArgs nq{};
                nq.x = sc.X.view(); nq.w = P.norm_query; nq.y = sc.ple_qn.view(); nq.rows = 1u; nq.n_seg = HC;
                nq.seg_len = D; nq.w_len = W;
                Q4_TRY(k.rmsnorm(*stream, nq));
                RmsNormArgs nk = nq;
                nk.x = sc.ple_kp.view(); nk.w = P.norm_key; nk.y = sc.ple_kn.view();
                Q4_TRY(k.rmsnorm(*stream, nk));
                PleGateArgs ga{};
                ga.k = sc.ple_kn.view(); ga.q = sc.ple_qn.view(); ga.v = sc.ple_v.view(); ga.g = sc.ple_g.view();
                ga.rows = 1u; ga.hc_count = HC; ga.d_model = D;
                Q4_TRY(k.ple_gate(*stream, ga));
                RmsNormArgs nc = nq;
                nc.x = sc.ple_g.view(); nc.w = P.norm_conv; nc.y = sc.ple_gn.view();
                Q4_TRY(k.rmsnorm(*stream, nc));
                PleConvArgs ca{};
                ca.gn = sc.ple_gn.view(); ca.ring_in = st.ple_ring[st.ple_cur]; ca.w = P.conv;
                ca.g = sc.ple_g.view(); ca.x = sc.X.view(); ca.ring_out = ss.ple_junk.view();
                ca.rows = 1u; ca.channels = W;
                Q4_TRY(k.ple_conv(*stream, ca));
            }

            Q4_TRY(hc_read(L.attn_hc, 0, B, true, sc.x_in.view(), draft_tc));
            if (L.full) {
                const AttnWeights& A = L.attn;
                const uint32_t     f = L.sub;
                Q4_TRY(encode_siblings(B, draft_tc, true, true,
                                       {{&A.q, sc.qg.view(), 2u * Hq * hd},
                                        {&A.k, sc.kk.view(), Hk * hd},
                                        {&A.v, sc.v.view(), Hk * hd},
                                        {&A.idx_qk, sc.qk.view(), qk_w}}));
                Q4_TRY(apply_solospec_lora(lo.q, sc.x_in.view(), sc.qg.view(), B));
                Q4_TRY(apply_solospec_lora(lo.k, sc.x_in.view(), sc.kk.view(), B));
                Q4_TRY(apply_solospec_lora(lo.v, sc.x_in.view(), sc.v.view(), B));

                RmsNormArgs nq{};
                nq.x = sc.qg.view(); nq.w = A.q_norm; nq.y = sc.q.view(); nq.rows = B; nq.n_seg = Hq; nq.seg_len = hd;
                nq.x_seg_stride = 2u * hd; nq.x_row_stride = 2u * Hq * hd;
                Q4_TRY(k.rmsnorm(*stream, nq));
                RmsNormArgs nk{};
                nk.x = sc.kk.view(); nk.w = A.k_norm; nk.y = sc.kn.view(); nk.rows = B; nk.n_seg = Hk; nk.seg_len = hd;
                Q4_TRY(k.rmsnorm(*stream, nk));

                RopeArgs ro{};
                ro.positions = sc.pos.view(); ro.inv_freq = sc.inv_freq.view(); ro.rows = B; ro.pos_stride = R;
                ro.sec_h = mc.mrope_section[1]; ro.sec_w = mc.mrope_section[2];
                ro.x = sc.q.view(); ro.y = ro.x; ro.heads = Hq; ro.head_dim = hd;
                Q4_TRY(k.rope64(*stream, ro));
                ro.x = sc.kn.view(); ro.y = ro.x; ro.heads = Hk; ro.head_dim = hd;
                Q4_TRY(k.rope64(*stream, ro));

                // Write transient draft K/V into [P_c, P_c + B) — verify pass overwrites these slots.
                const FullLayerKVViews& kv = kvv[f];
                KvAppendArgs ka{};
                ka.k = sc.kn.view(); ka.v = sc.v.view(); ka.page_table = a.kv->full_page_table_gpu;
                ka.k_pool = kv.kv_cache_k; ka.v_pool = kv.kv_cache_v; ka.rows = B; ka.pos0 = P_c; ka.hk = Hk;
                ka.head_dim = hd; ka.page_tokens = pt;
                Q4_TRY(k.kv_append(*stream, ka));

                const bool draft_sparse = solospec_detail::sparse_draft_enabled() && (P_c / kQsaRatio) > bg;
                if (draft_sparse) {
                    RmsNormArgs ni{};
                    ni.x = sc.qk.view(); ni.w = A.idx_q_norm; ni.y = sc.qi.view(); ni.rows = B; ni.n_seg = ih;
                    ni.seg_len = 128u; ni.x_row_stride = qk_w;
                    Q4_TRY(k.rmsnorm(*stream, ni));
                    ro.x = sc.qi.view(); ro.y = ro.x; ro.heads = ih; ro.head_dim = 128u;
                    Q4_TRY(k.rope64(*stream, ro));
                    // Score ONLY committed prefix groups [0, P_c / kQsaRatio) for every draft row r in 0..B-1.
                    // Passing pos0 = (P_c / kQsaRatio) * kQsaRatio - 1 with rows = 1 ensures cg == P_c / kQsaRatio,
                    // preventing reads of uninitialized st.qsa_keys slots >= P_c / kQsaRatio.
                    const uint32_t prefix_last = (P_c / kQsaRatio) * kQsaRatio - 1u;
                    for (uint32_t r = 0u; r < B; ++r) {
                        QsaScoreArgs qs{};
                        qs.q = sc.qi.view(uint64_t(r) * ih * 128u * 2u);
                        qs.pool = st.qsa_keys[f];
                        qs.scores = sc.scores.view(uint64_t(r) * Gcap * 4u);
                        qs.rows = 1u;
                        qs.pos0 = prefix_last;
                        qs.n_heads = ih;
                        qs.q_row_stride = ih * 128u;
                        qs.q_head_stride = 128u;
                        qs.score_stride = Gcap;
                        Q4_TRY(k.qsa_score(*stream, qs));
                        QsaTopkArgs tk{};
                        tk.scores = qs.scores;
                        tk.sel = sc.sel.view(uint64_t(r) * bg * 4u);
                        tk.sel_count = sc.sel_count.view(uint64_t(r) * 4u);
                        tk.rows = 1u;
                        tk.pos0 = prefix_last;
                        tk.budget_groups = bg;
                        tk.score_stride = Gcap;
                        tk.sel_stride = bg;
                        Q4_TRY(k.qsa_topk(*stream, tk));
                    }
                }

                SoloSpecBidirAttnArgs ba{};
                ba.q = sc.q.view(); ba.gate = sc.qg.view(uint64_t(hd) * 2u);
                ba.k_pool = kv.kv_cache_k; ba.v_pool = kv.kv_cache_v; ba.page_table = a.kv->full_page_table_gpu;
                ba.sel = sc.sel.view(); ba.sel_count = sc.sel_count.view(); ba.out = sc.attn_out.view();
                ba.rows = B; ba.kv_len = P_c; ba.heads = Hq; ba.hk = Hk; ba.head_dim = hd; ba.page_tokens = pt;
                ba.q_row_stride = Hq * hd; ba.q_head_stride = hd; ba.g_row_stride = 2u * Hq * hd;
                ba.g_head_stride = 2u * hd; ba.o_row_stride = Hq * hd; ba.o_head_stride = hd;
                ba.sparse = draft_sparse; ba.sel_stride = bg;
                Q4_TRY(dispatch_solospec_bidir_attn(*stream, ba));

                // Out projection + row-parallel LoRA folded BEFORE HcWrite / TP AllReduce (0 extra RoCE barriers).
                Q4_TRY(gemv(sc.attn_out.view(), A.o, sc.y.view(), B, D, Hq * hd, /*hc_fuse=*/false, false, draft_tc));
                Q4_TRY(apply_solospec_lora(lo.o, sc.attn_out.view(), sc.y.view(), B));
                if constexpr (TP) {
                    Q4_TRY(tp_allreduce_hc_write(B));
                } else {
                    HcWriteArgs hw{};
                    hw.x = sc.X.view(); hw.y = sc.y.view(); hw.inj = sc.inj.view(); hw.rows = B; hw.d_model = D;
                    hw.hc_count = HC; hw.x_row_stride = W; hw.y_stride = D; hw.inj_stride = HC;
                    Q4_TRY(k.hc_write(*stream, hw));
                }
            } else {
                const GdnWeights& G = L.gdn;
                Q4_TRY(encode_siblings(B, draft_tc, true, true,
                                       {{&G.qkv, sc.mixed.view(), C}, {&G.z, sc.z.view(), Hv * 128u}}));
                Q4_TRY(encode_gdn_ba(B, G, Hv, draft_tc));
                Q4_TRY(apply_solospec_lora(lo.qkv, sc.x_in.view(), sc.mixed.view(), B));
                Q4_TRY(apply_solospec_lora(lo.z, sc.x_in.view(), sc.z.view(), B));

                // Conv reads committed state_in read-only, discards state_out into ss.gdn_conv_junk.
                GdnConvArgs ca{};
                ca.mixed = sc.mixed.view(); ca.state_in = st.gdn_conv[st.conv_cur].slice(L.sub * cs, cs);
                ca.w = G.conv; ca.y = sc.conv_out.view(); ca.state_out = ss.gdn_conv_junk.view();
                ca.rows = B; ca.channels = C;
                Q4_TRY(k.gdn_conv(*stream, ca));

                GdnGatesArgs gg{};
                gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
                gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = B; gg.hv = Hv;
                Q4_TRY(k.gdn_gates(*stream, gg));

                // Read-only causal GDN pass (state_out invalid => committed state untouched).
                SoloSpecTree32GdnArgs ga{};
                ga.plan       = ss.draft_plan.view();
                ga.qkv        = sc.conv_out.view();
                ga.beta       = sc.beta.view();
                ga.g          = sc.g.view();
                ga.state_base = st.gdn_state[st.gdn_cur].slice(L.sub * ss_bytes, ss_bytes);
                ga.state_out  = BufferView{};
                ga.out        = sc.gout.view();
                ga.rows       = B;
                ga.hv         = Hv;
                ga.hk         = Hk_gdn;
                ga.write_out  = true;
                ga.write_tape = false;
                Q4_TRY(dispatch_solospec_tree32_gdn_recurrent_exact(*stream, ga));

                GatedNormArgs gn{};
                gn.x = sc.gout.view(); gn.z = sc.z.view(); gn.w = G.norm; gn.y = sc.gnorm.view();
                gn.rows = B; gn.heads = Hv; gn.dim = 128u;
                Q4_TRY(k.rmsnorm_gated(*stream, gn));

                Q4_TRY(gemv(sc.gnorm.view(), G.out, sc.y.view(), B, D, Hv * 128u, /*hc_fuse=*/false, false, draft_tc));
                Q4_TRY(apply_solospec_lora(lo.out, sc.gnorm.view(), sc.y.view(), B));
                if constexpr (TP) {
                    Q4_TRY(tp_allreduce_hc_write(B));
                } else {
                    HcWriteArgs hw{};
                    hw.x = sc.X.view(); hw.y = sc.y.view(); hw.inj = sc.inj.view(); hw.rows = B; hw.d_model = D;
                    hw.hc_count = HC; hw.x_row_stride = W; hw.y_stride = D; hw.inj_stride = HC;
                    Q4_TRY(k.hc_write(*stream, hw));
                }
            }

            Q4_TRY(hc_read(L.mlp_hc, 0, B, true, sc.x_in.view(), draft_tc));
            Q4_TRY(encode_solospec_draft_moe<TP>(L, B));
        }

        // Draft head -> top-K candidate extraction (rows 0..B-1; rows 0..B-2 predict depths 1..B-1).
        Q4_TRY(hc_read(w->mixer, 0, B, false, sc.h.view(), draft_tc));
        if constexpr (TP) {
            Q4_TRY(tp_head_logits(sc.h.view(), B, sc.logits.view(), draft_tc));
        } else {
            Q4_TRY(gemv(sc.h.view(), w->lm_head, sc.logits.view(), B, V, D, false, /*out_f32=*/true, draft_tc));
        }
        SoloSpecTopKArgs tka{};
        tka.logits       = sc.logits.view();
        tka.out_ids      = ss.draft_ids.view();
        tka.out_logp     = ss.draft_logp.view();
        tka.rows         = B;
        tka.vocab        = V;
        tka.logit_stride = V;
        tka.k            = top_k;
        tka.temperature  = 1.0f;
        Q4_TRY(dispatch_solospec_logits_topk(*stream, tka));
        return stream->synchronize();
    }

    template <bool TP>
    Status solospec_verify_pass_t(Active& a, const TreePlan32& plan, uint32_t chain_len, uint32_t P_c,
                                  const SamplingParams& sp, TreeVerdict32* out_verdict) {
        Qwen4SlotState& st  = *a.st;
        const uint32_t  R_t = static_cast<uint32_t>(plan.num_nodes);
        std::memcpy(ss.plan.host_ptr, &plan, sizeof(TreePlan32));
        std::memcpy(sc.ids.host_ptr, plan.token_ids, size_t(R_t) * 4u);
        auto* pos = static_cast<int32_t*>(sc.pos.host_ptr);
        for (uint32_t ax = 0; ax < 3u; ++ax) {
            for (uint32_t r = 0; r < R_t; ++r) pos[size_t(ax) * R + r] = static_cast<int32_t>(P_c + plan.depth[r]);
        }

        // Exact tree-ancestry PLE gather for every node r in 0..R_t-1 (2-token n-gram history along root-to-r chain).
        BufferView ple_E{};
        if (mc.ple.present) {
            const uint32_t stage  = ple_stage;
            ple_stage ^= 1u;
            const uint32_t Pd     = mc.ple.embed_dim;
            auto*          h_dest = static_cast<uint16_t*>(sc.ple_host[stage].host_ptr);
            for (uint32_t r = 0; r < R_t; ++r) {
                int32_t ctx[2] = {st.ple_ctx[0], st.ple_ctx[1]};
                const int32_t p1 = plan.parent[r];
                if (p1 >= 0) {
                    const int32_t p2 = plan.parent[p1];
                    ctx[0]           = (p2 >= 0) ? plan.token_ids[p2] : st.ple_ctx[1];
                    ctx[1]           = plan.token_ids[p1];
                }
                const int32_t tok = plan.token_ids[r];
                Q4_TRY(ple_gather_rows_cpu(w->ple, &tok, 1u, ctx, mc.eos_id, ple_row_ids.data(),
                                           h_dest + size_t(r) * Pd));
            }
            const uint64_t bytes = uint64_t(R_t) * Pd * 2u;
            Q4_TRY(stream->copy_h2d_async(sc.ple_e[stage].view(0, bytes), sc.ple_host[stage].host_ptr, bytes));
            ple_E = sc.ple_e[stage].view(0, bytes);
        }

        EmbedArgs ea{};
        ea.ids = sc.ids.view(); ea.embed = w->embed; ea.x = sc.X.view(); ea.rows = R_t; ea.d_model = D;
        ea.hc_count = HC; ea.vocab = V;
        Q4_TRY(k.embed_hc_init(*stream, ea));

        const uint32_t Hq = mc.num_heads, Hk = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t bg = mc.budget_groups(), qk_w = (ih + 1u) * 128u;
        const uint32_t Hv = mc.lin_v_heads, Hk_gdn = mc.lin_k_heads, C = mc.gdn_conv_dim();
        const uint64_t cs = uint64_t(3u) * C * 2u, ss_bytes = uint64_t(Hv) * 128u * 128u * 4u;
        const uint32_t trb = gdn_tape_row_bytes(Hk_gdn, Hv);
        const uint64_t rb  = uint64_t(W) * 2u;
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2u;

        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            const LayerWeights& L = w->layers[l];

            if (mc.ple.present && l == mc.ple.layer) {
                const PleWeights& P  = w->ple;
                const uint32_t    Pd = mc.ple.embed_dim;
                Q4_TRY(gemv(ple_E, P.key, sc.ple_kp.view(), R_t, W, Pd, false, false, false));
                Q4_TRY(gemv(ple_E, P.value, sc.ple_v.view(), R_t, D, Pd, false, false, false));
                RmsNormArgs nq{};
                nq.x = sc.X.view(); nq.w = P.norm_query; nq.y = sc.ple_qn.view(); nq.rows = R_t; nq.n_seg = HC;
                nq.seg_len = D; nq.w_len = W;
                Q4_TRY(k.rmsnorm(*stream, nq));
                RmsNormArgs nk = nq;
                nk.x = sc.ple_kp.view(); nk.w = P.norm_key; nk.y = sc.ple_kn.view();
                Q4_TRY(k.rmsnorm(*stream, nk));
                PleGateArgs ga{};
                ga.k = sc.ple_kn.view(); ga.q = sc.ple_qn.view(); ga.v = sc.ple_v.view(); ga.g = sc.ple_g.view();
                ga.rows = R_t; ga.hc_count = HC; ga.d_model = D;
                Q4_TRY(k.ple_gate(*stream, ga));
                RmsNormArgs nc = nq;
                nc.x = sc.ple_g.view(); nc.w = P.norm_conv; nc.y = sc.ple_gn.view();
                Q4_TRY(k.rmsnorm(*stream, nc));
                // Main chain 0..chain_len-1 causal conv.
                PleConvArgs ca{};
                ca.gn = sc.ple_gn.view(); ca.ring_in = st.ple_ring[st.ple_cur]; ca.w = P.conv;
                ca.g = sc.ple_g.view(); ca.x = sc.X.view(); ca.ring_out = st.ple_ring[st.ple_cur ^ 1u];
                ca.rows = chain_len; ca.channels = W;
                Q4_TRY(k.ple_conv(*stream, ca));
                // Off-chain nodes r >= chain_len: reconstruct exact kPleConvLags=9 ring along root-to-parent[r].
                const BufferView old_ring = st.ple_ring[st.ple_cur];
                for (uint32_t r = chain_len; r < R_t; ++r) {
                    const uint32_t d = plan.depth[r];
                    uint32_t       anc[kSoloSpecMaxTreeNodes];
                    uint32_t       na = 0;
                    for (uint32_t i = 0; i < R_t; ++i) {
                        if (((plan.anc_mask[r] >> i) & 1u) != 0u && i != r) anc[na++] = i;
                    }
                    // Last 9 rows of (old_ring[0..8] ++ anc[0..d-1])
                    const uint32_t from_old = (d < kPleConvLags) ? (kPleConvLags - d) : 0u;
                    if (from_old > 0u) {
                        Q4_TRY(stream->copy_d2d_async(ss.ple_ring.view(),
                                                      old_ring.slice(uint64_t(d) * rb, uint64_t(from_old) * rb),
                                                      uint64_t(from_old) * rb));
                    }
                    const uint32_t anc_start = (d > kPleConvLags) ? (d - kPleConvLags) : 0u;
                    for (uint32_t j = 0; j < d - anc_start; ++j) {
                        const uint32_t src_row = anc[anc_start + j];
                        Q4_TRY(stream->copy_d2d_async(ss.ple_ring.view(uint64_t(from_old + j) * rb),
                                                      sc.ple_gn.view(uint64_t(src_row) * rb), rb));
                    }
                    PleConvArgs cr = ca;
                    cr.gn = sc.ple_gn.view(uint64_t(r) * rb); cr.g = sc.ple_g.view(uint64_t(r) * rb);
                    cr.x = sc.X.view(uint64_t(r) * rb); cr.ring_in = ss.ple_ring.view();
                    cr.ring_out = ss.ple_junk.view(); cr.rows = 1u;
                    Q4_TRY(k.ple_conv(*stream, cr));
                }
            }

            Q4_TRY(hc_read(L.attn_hc, 0, R_t, true, sc.x_in.view(), false));
            if (L.full) {
                const AttnWeights& A      = L.attn;
                const uint32_t     f      = L.sub;
                const BufferView   qkbuf  = ss.qk_keep32.view(uint64_t(f) * kSoloSpecMaxTreeNodes * qk_w * 2u);
                const BufferView   k_rows = qkbuf.slice(uint64_t(ih) * 128u * 2u, qkbuf.size - uint64_t(ih) * 128u * 2u);
                const BufferView   tail   = st.qsa_tail.slice(uint64_t(f) * tail_bytes, tail_bytes);
                Q4_TRY(encode_siblings(R_t, false, true, true,
                                       {{&A.q, sc.qg.view(), 2u * Hq * hd},
                                        {&A.k, sc.kk.view(), Hk * hd},
                                        {&A.v, sc.v.view(), Hk * hd},
                                        {&A.idx_qk, qkbuf, qk_w}}));
                RmsNormArgs nq{};
                nq.x = sc.qg.view(); nq.w = A.q_norm; nq.y = sc.q.view(); nq.rows = R_t; nq.n_seg = Hq; nq.seg_len = hd;
                nq.x_seg_stride = 2u * hd; nq.x_row_stride = 2u * Hq * hd;
                Q4_TRY(k.rmsnorm(*stream, nq));
                RmsNormArgs nk{};
                nk.x = sc.kk.view(); nk.w = A.k_norm; nk.y = sc.kn.view(); nk.rows = R_t; nk.n_seg = Hk; nk.seg_len = hd;
                Q4_TRY(k.rmsnorm(*stream, nk));
                RmsNormArgs ni{};
                ni.x = qkbuf; ni.w = A.idx_q_norm; ni.y = sc.qi.view(); ni.rows = R_t; ni.n_seg = ih;
                ni.seg_len = 128u; ni.x_row_stride = qk_w;
                Q4_TRY(k.rmsnorm(*stream, ni));

                QsaCompressArgs qc{};
                qc.k_rows = k_rows; qc.tail = tail; qc.w_norm = A.idx_k_norm; qc.inv_freq = sc.inv_freq.view();
                qc.pool = st.qsa_keys[f]; qc.pos0 = P_c; qc.rows = chain_len; qc.k_stride = qk_w;
                Q4_TRY(k.qsa_compress(*stream, qc));

                RopeArgs ro{};
                ro.positions = sc.pos.view(); ro.inv_freq = sc.inv_freq.view(); ro.rows = R_t; ro.pos_stride = R;
                ro.sec_h = mc.mrope_section[1]; ro.sec_w = mc.mrope_section[2];
                ro.x = sc.q.view(); ro.y = ro.x; ro.heads = Hq; ro.head_dim = hd;
                Q4_TRY(k.rope64(*stream, ro));
                ro.x = sc.kn.view(); ro.y = ro.x; ro.heads = Hk; ro.head_dim = hd;
                Q4_TRY(k.rope64(*stream, ro));
                ro.x = sc.qi.view(); ro.y = ro.x; ro.heads = ih; ro.head_dim = 128u;
                Q4_TRY(k.rope64(*stream, ro));

                const FullLayerKVViews& kv = kvv[f];
                KvAppendArgs ka{};
                ka.k = sc.kn.view(); ka.v = sc.v.view(); ka.page_table = a.kv->full_page_table_gpu;
                ka.k_pool = kv.kv_cache_k; ka.v_pool = kv.kv_cache_v; ka.rows = R_t; ka.pos0 = P_c; ka.hk = Hk;
                ka.head_dim = hd; ka.page_tokens = pt;
                Q4_TRY(k.kv_append(*stream, ka));

                const bool sparse = (P_c + uint32_t(plan.max_depth) + 1u) / kQsaRatio > bg;
                if (sparse) {
                    QsaScoreArgs qs{};
                    qs.q = sc.qi.view(); qs.pool = st.qsa_keys[f]; qs.scores = sc.scores.view(); qs.rows = chain_len;
                    qs.pos0 = P_c; qs.n_heads = ih; qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u;
                    qs.score_stride = Gcap;
                    Q4_TRY(k.qsa_score(*stream, qs));
                    QsaTopkArgs tk{};
                    tk.scores = sc.scores.view(); tk.sel = sc.sel.view(); tk.sel_count = sc.sel_count.view();
                    tk.rows = chain_len; tk.pos0 = P_c; tk.budget_groups = bg; tk.score_stride = Gcap; tk.sel_stride = bg;
                    Q4_TRY(k.qsa_topk(*stream, tk));
                    const uint64_t gbytes = uint64_t(kQsaDim) * 2u;
                    for (uint32_t r = chain_len; r < R_t; ++r) {
                        const uint32_t d = plan.depth[r];
                        const uint32_t t = P_c + d;
                        // Collect exact root-to-r ancestry nodes anc[0..d] (sorted ascending by depth since parent < r).
                        uint32_t anc[kSoloSpecMaxTreeNodes];
                        uint32_t n_anc = 0u;
                        for (uint32_t i = 0; i < R_t; ++i) {
                            if (((plan.anc_mask[r] >> i) & 1u) != 0u) anc[n_anc++] = i;
                        }
                        // Find all closed QSA groups along [P_c .. t] that include at least one off-chain node
                        // (anc[pos - P_c] != pos - P_c). Save & recompress every such group from r's exact ancestry
                        // so multi-level off-chain branches see bit-identical compressed keys to R = 1 decode.
                        const uint64_t g_first = P_c / kQsaRatio;
                        const uint64_t g_last  = (t + 1u) / kQsaRatio; // exclusive: groups < g_last are closed
                        uint64_t       saved_g[kSoloSpecMaxTreeNodes / kQsaRatio + 1u];
                        uint32_t       n_saved = 0u;
                        bool           need_recomp = false;
                        for (uint64_t g_idx = g_first; g_idx < g_last; ++g_idx) {
                            const uint32_t p_lo = std::max<uint32_t>(P_c, static_cast<uint32_t>(g_idx * kQsaRatio));
                            const uint32_t p_hi = static_cast<uint32_t>(g_idx * kQsaRatio + kQsaRatio - 1u);
                            bool           dirty = false;
                            for (uint32_t p_pos = p_lo; p_pos <= p_hi; ++p_pos) {
                                const uint32_t idx_d = p_pos - P_c;
                                if (idx_d < n_anc && anc[idx_d] != idx_d) {
                                    dirty = true;
                                    break;
                                }
                            }
                            if (dirty) {
                                saved_g[n_saved] = g_idx;
                                Q4_TRY(dispatch_solospec_qsa_key_copy_exact(
                                    *stream, ss.qsa_save.view(uint64_t(n_saved) * gbytes, gbytes),
                                    st.qsa_keys[f].slice(g_idx * gbytes, gbytes), kQsaDim));
                                ++n_saved;
                                need_recomp = true;
                            }
                        }
                        if (need_recomp) {
                            Q4_TRY(stream->copy_d2d_async(ss.qsa_tail.view(), tail, tail_bytes));
                            for (uint32_t step_d = 0u; step_d < n_anc; ++step_d) {
                                const uint32_t   nd     = anc[step_d];
                                const uint32_t   p_pos  = P_c + step_d;
                                const BufferView kr_row = k_rows.slice(uint64_t(nd) * qk_w * 2u,
                                                                       k_rows.size - uint64_t(nd) * qk_w * 2u);
                                if ((p_pos % kQsaRatio) == kQsaRatio - 1u) {
                                    QsaCompressArgs qcl{};
                                    qcl.k_rows   = kr_row;
                                    qcl.tail     = ss.qsa_tail.view();
                                    qcl.w_norm   = A.idx_k_norm;
                                    qcl.inv_freq = sc.inv_freq.view();
                                    qcl.pool     = st.qsa_keys[f];
                                    qcl.pos0     = p_pos;
                                    qcl.rows     = 1u;
                                    qcl.k_stride = qk_w;
                                    Q4_TRY(k.qsa_compress(*stream, qcl));
                                }
                                QsaTailCommitArgs tca{};
                                tca.k_rows   = kr_row;
                                tca.tail     = ss.qsa_tail.view();
                                tca.pos0     = p_pos;
                                tca.accepted = 1u;
                                tca.k_stride = qk_w;
                                Q4_TRY(k.qsa_tail_commit(*stream, tca));
                            }
                        }
                        QsaScoreArgs ql = qs;
                        ql.q = sc.qi.view(uint64_t(r) * ih * 128u * 2u);
                        ql.scores = sc.scores.view(uint64_t(r) * Gcap * 4u);
                        ql.rows = 1u; ql.pos0 = t;
                        Q4_TRY(k.qsa_score(*stream, ql));
                        QsaTopkArgs tl = tk;
                        tl.scores = ql.scores; tl.sel = sc.sel.view(uint64_t(r) * bg * 4u);
                        tl.sel_count = sc.sel_count.view(uint64_t(r) * 4u); tl.rows = 1u; tl.pos0 = t;
                        Q4_TRY(k.qsa_topk(*stream, tl));
                        for (uint32_t si = 0u; si < n_saved; ++si) {
                            Q4_TRY(dispatch_solospec_qsa_key_copy_exact(
                                *stream, st.qsa_keys[f].slice(saved_g[si] * gbytes, gbytes),
                                ss.qsa_save.view(uint64_t(si) * gbytes, gbytes), kQsaDim));
                        }
                    }
                }

                SoloSpecTree32AttnArgs ta{};
                ta.plan = ss.plan.view(); ta.q = sc.q.view(); ta.gate = sc.qg.view(uint64_t(hd) * 2u);
                ta.k_pool = kv.kv_cache_k; ta.v_pool = kv.kv_cache_v; ta.page_table = a.kv->full_page_table_gpu;
                ta.sel = sc.sel.view(); ta.sel_count = sc.sel_count.view(); ta.out = sc.attn_out.view();
                ta.rows = R_t; ta.kv_len = P_c; ta.heads = Hq; ta.hk = Hk; ta.head_dim = hd; ta.page_tokens = pt;
                ta.q_row_stride = Hq * hd; ta.q_head_stride = hd; ta.g_row_stride = 2u * Hq * hd;
                ta.g_head_stride = 2u * hd; ta.o_row_stride = Hq * hd; ta.o_head_stride = hd;
                ta.sparse = sparse; ta.sel_stride = bg;
                ta.variant = graphs_on() ? TreeAttnVariant::Auto : TreeAttnVariant::Streams8;
                Q4_TRY(dispatch_solospec_tree32_attn_exact(*stream, ta));
                Q4_TRY(out_proj<TP>(sc.attn_out.view(), A.o, R_t, Hq * hd, false, false, false));
            } else {
                const GdnWeights& G    = L.gdn;
                const BufferView  tape = ss.gdn_tape32.view(uint64_t(L.sub) * kSoloSpecMaxTreeNodes * trb,
                                                           uint64_t(R_t) * trb);
                Q4_TRY(encode_siblings(R_t, false, true, true,
                                       {{&G.qkv, sc.mixed.view(), C}, {&G.z, sc.z.view(), Hv * 128u}}));
                Q4_TRY(encode_gdn_ba(R_t, G, Hv, false));

                SoloSpecTree32GdnConvArgs ca{};
                ca.plan = ss.plan.view(); ca.mixed = sc.mixed.view();
                ca.state_in = st.gdn_conv[st.conv_cur].slice(L.sub * cs, cs); ca.w = G.conv; ca.y = sc.conv_out.view();
                ca.tape = tape; ca.rows = R_t; ca.channels = C; ca.write_tape = true;
                ca.tape_row_bytes = trb; ca.tape_mixed_off = gdn_tape_mixed_off(Hk_gdn, Hv);
                Q4_TRY(dispatch_solospec_tree32_gdn_conv_exact(*stream, ca));

                GdnGatesArgs gg{};
                gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
                gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = R_t; gg.hv = Hv;
                Q4_TRY(k.gdn_gates(*stream, gg));

                SoloSpecTree32GdnArgs ra{};
                ra.plan       = ss.plan.view();
                ra.qkv        = sc.conv_out.view();
                ra.beta       = sc.beta.view();
                ra.g          = sc.g.view();
                ra.state_base = st.gdn_state[st.gdn_cur].slice(L.sub * ss_bytes, ss_bytes);
                ra.state_out  = st.gdn_state[st.gdn_cur ^ 1u].slice(L.sub * ss_bytes, ss_bytes);
                for (uint32_t s = 0; s < kSoloSpecGdnScratchSlots; ++s) ra.scratch[s] = ss.gdn_s[s].view();
                ra.out = sc.gout.view(); ra.tape = tape; ra.rows = R_t; ra.hv = Hv; ra.hk = Hk_gdn;
                ra.write_out = true; ra.write_tape = true; ra.tape_row_bytes = trb;
                Q4_TRY(dispatch_solospec_tree32_gdn_recurrent_exact(*stream, ra));

                GatedNormArgs gn{};
                gn.x = sc.gout.view(); gn.z = sc.z.view(); gn.w = G.norm; gn.y = sc.gnorm.view();
                gn.rows = R_t; gn.heads = Hv; gn.dim = 128u;
                Q4_TRY(k.rmsnorm_gated(*stream, gn));
                Q4_TRY(out_proj<TP>(sc.gnorm.view(), G.out, R_t, Hv * 128u, false, false, false));
            }

            Q4_TRY(hc_read(L.mlp_hc, 0, R_t, true, sc.x_in.view(), false));
            PassReq fake{};
            fake.rows = R_t;
            fake.mode = Mode::Verify;
            Q4_TRY(encode_moe<TP>(fake, L, l));
        }

        // Exact verify logits (LoRA OFF, strict base weights).
        Q4_TRY(hc_read(w->mixer, 0, R_t, false, sc.h.view(), false));
        if constexpr (TP) {
            Q4_TRY(tp_head_logits(sc.h.view(), R_t, sc.logits.view(), false));
        } else {
            Q4_TRY(gemv(sc.h.view(), w->lm_head, sc.logits.view(), R_t, V, D, false, /*out_f32=*/true, false));
        }

        // Export verifier top-k carry distributions for the next draft block.
        if (ss.carry_k > 0u && solospec_detail::carry_enabled()) {
            SoloSpecTopKArgs cka{};
            cka.logits       = sc.logits.view();
            cka.out_ids      = ss.verify_ids.view();
            cka.out_probs    = ss.verify_probs.view();
            cka.rows         = R_t;
            cka.vocab        = V;
            cka.logit_stride = V;
            cka.k            = ss.carry_k;
            cka.temperature  = (sp.temperature > 0.0f) ? sp.temperature : 1.0f;
            Q4_TRY(dispatch_solospec_logits_topk(*stream, cka));
        }

        const bool has_filter =
            !sp.logit_bias.empty() || (sp.temperature > 0.0f && (sp.top_k > 0 || sp.top_p < 1.0f || sp.min_p > 0.0f));
        if (!has_filter) {
            SoloSpecTree32VerdictArgs va{};
            va.plan         = ss.plan.view();
            va.logits       = sc.logits.view();
            va.verdict      = ss.verdict.view();
            va.rows         = R_t;
            va.vocab        = V;
            va.logit_stride = V;
            va.temperature  = sp.temperature;
            va.seed         = a.seed;
            va.pos0         = P_c;
            Q4_TRY(dispatch_solospec_tree32_verdict_exact(*stream, va));
            Q4_TRY(stream->synchronize());
            std::memcpy(out_verdict, ss.verdict.host_ptr, sizeof(TreeVerdict32));
        } else {
            // Host-filtered exact sample-and-match (honors logit_bias / top_k / top_p / min_p).
            Q4_TRY(stream->synchronize());
            const auto* lg = static_cast<const float*>(sc.logits.host_ptr);
            TreeVerdict32 v{};
            v.accepted_drafts = 0;
            v.emitted_count   = 1;
            v.win_end_node    = 0;
            v.bonus_tok       = 0;
            for (uint32_t i = 0; i < kSoloSpecMaxTreeNodes; ++i) {
                v.node_ids[i] = kSoloSpecVerdictPad;
                v.tokens[i]   = kSoloSpecVerdictPad;
            }
            v.node_ids[0] = 0;
            uint32_t       cur = 0u;
            const uint32_t k0  = static_cast<uint32_t>(a.seed & 0xFFFFFFFFull);
            const uint32_t k1  = static_cast<uint32_t>(a.seed >> 32u);
            for (uint32_t depth = 0u; depth < R_t; ++depth) {
                const float* row = lg + size_t(cur) * V;
                int32_t      tok = 0;
                if (sp.temperature <= 0.0f) {
                    const std::vector<float> tmp = host_sampling::biased_logits(row, V, sp);
                    tok = static_cast<int32_t>(host_sampling::greedy_argmax(tmp.data(), V));
                } else {
                    filtered_probs(row, V, sp, host_q.data());
                    float          best = -std::numeric_limits<float>::infinity();
                    const uint32_t pos_d = P_c + plan.depth[cur];
                    for (uint32_t i = 0; i < V; ++i) {
                        if (host_q[i] <= 0.0f) continue;
                        const auto  rnd = solospec_detail::philox4x32_10_host(i, pos_d, 0u, 0x53534847u, k0, k1);
                        const float s   = std::log(host_q[i]) + solospec_detail::gumbel_host(rnd[0]);
                        if (s > best) {
                            best = s;
                            tok  = static_cast<int32_t>(i);
                        }
                    }
                }
                int32_t hit = -1;
                for (uint32_t r = cur + 1u; r < R_t; ++r) {
                    if (int32_t(plan.parent[r]) == int32_t(cur) && plan.token_ids[r] == tok) {
                        hit = int32_t(r);
                        break;
                    }
                }
                if (hit >= 0) {
                    v.tokens[depth]        = tok;
                    v.node_ids[depth + 1u] = hit;
                    v.accepted_drafts      = int32_t(depth + 1u);
                    v.emitted_count        = int32_t(depth + 2u);
                    v.win_end_node         = hit;
                    cur                    = uint32_t(hit);
                } else {
                    v.tokens[depth]   = tok;
                    v.bonus_tok       = tok;
                    v.accepted_drafts = int32_t(depth);
                    v.emitted_count   = int32_t(depth + 1u);
                    v.win_end_node    = int32_t(cur);
                    break;
                }
            }
            std::memcpy(ss.verdict.host_ptr, &v, sizeof(TreeVerdict32));
            *out_verdict = v;
        }
        return Status::Ok();
    }

    Status solospec_step(Active& a, std::vector<int32_t>* emitted) {
        Q4_TRY(sync_async_commit());
        Qwen4SlotState*       st     = a.st;
        const SamplingParams& sp     = a.req.sampling;
        const uint32_t        P_c    = a.kv->seq_len;
        const int32_t         anchor = a.toks.back();
        const uint32_t        rem    = remaining_tokens(a);
        const uint32_t        cap    = (cfg.max_model_len > P_c + 1u) ? (cfg.max_model_len - P_c - 1u) : 0u;
        const uint32_t        B      = std::min<uint32_t>({ss.block_size, kSoloSpecMaxBlock, rem, cap});
        if (B < 2u) {
            return Status::Err(ErrorCode::InvalidArgument, "solospec: insufficient budget for draft block");
        }

        const uint32_t N_cap = std::min<uint32_t>({ss.tree_nodes, B, kSoloSpecMaxTreeNodes});
        const uint32_t top_k = std::min<uint32_t>(8u, V);

        Q4_TRY(mgr->ensure_capacity(*a.kv, P_c + std::max(B, N_cap)));
        for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *a.kv, f);

        // 1. Draft pass (LoRA ON, bidirectional block, read-only GDN/conv/PLE, block-shared MoE).
        Q4_TRY(tp ? solospec_draft_pass_t<true>(a, P_c, B, anchor, top_k)
                  : solospec_draft_pass_t<false>(a, P_c, B, anchor, top_k));

        // 2. Build best-first TreePlan32 from draft top-K (rows 0..B-2 predict depths 1..B-1) + canonicalize.
        solospec_detail::MarginalTreeInput mti{};
        mti.anchor       = anchor;
        mti.depth        = B - 1u;
        mti.top_k        = top_k;
        mti.max_nodes    = N_cap;
        mti.pos_ids      = static_cast<const int32_t*>(ss.draft_ids.host_ptr);
        mti.pos_logp     = static_cast<const float*>(ss.draft_logp.host_ptr);
        mti.temperature  = sp.temperature;
        mti.hedge_weight = cfg.spec.solospec_hedge_weight;
        mti.seed         = a.seed;
        mti.pos0         = P_c;
        mti.force_linear = false;

        TreePlan32 built{};
        TreePlan32 plan{};
        uint32_t   chain_len = 0u;
        if (!solospec_detail::build_solospec_marginal_tree(mti, &built) ||
            !solospec_detail::tree32_canonicalize(built, &plan, &chain_len)) {
            return Status::Err(ErrorCode::InvalidArgument, "solospec: failed to build verify TreePlan32");
        }
        const uint32_t R_t = static_cast<uint32_t>(plan.num_nodes);

        // 3. Verify pass (LoRA OFF, 100% IEEE-strict base weights + exact TreePlan32 kernels).
        Q4_TRY(mgr->open_verify(*a.kv, R_t));
        TreeVerdict32 v{};
        Q4_TRY(tp ? solospec_verify_pass_t<true>(a, plan, chain_len, P_c, sp, &v)
                  : solospec_verify_pass_t<false>(a, plan, chain_len, P_c, sp, &v));

        const int32_t mi = v.accepted_drafts;
        if (mi < 0 || mi >= static_cast<int32_t>(R_t) || v.emitted_count != mi + 1 || v.node_ids[0] != 0 ||
            v.win_end_node != v.node_ids[mi] || v.bonus_tok < 0 || static_cast<uint32_t>(v.bonus_tok) >= V) {
            return Status::Err(ErrorCode::BackendError, "solospec: malformed TreeVerdict32");
        }
        const uint32_t m        = static_cast<uint32_t>(mi);
        const uint32_t n_commit = m + 1u;
        int32_t        path_tok[kSoloSpecMaxTreeNodes]  = {};
        uint32_t       path_node[kSoloSpecMaxTreeNodes] = {};
        path_tok[0] = anchor;
        bool on_chain = true;
        for (uint32_t d = 1u; d <= m; ++d) {
            path_node[d] = static_cast<uint32_t>(v.node_ids[d]);
            path_tok[d]  = plan.token_ids[path_node[d]];
            if (path_node[d] != d) on_chain = false;
        }
        emitted->assign(v.tokens, v.tokens + n_commit);

        // 4. Commit winning chain into committed KV, QSA, GDN, conv, and PLE state.
        const uint64_t rb         = uint64_t(W) * 2u;
        const uint32_t ih         = mc.idx_heads;
        const uint32_t qk_w       = (ih + 1u) * 128u;
        const uint64_t qrb        = uint64_t(qk_w) * 2u;
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2u;
        if (!on_chain) {
            for (uint32_t d = 1u; d <= m; ++d) {
                const uint32_t src = path_node[d];
                if (src == d) continue;
                if (mc.ple.present) {
                    Q4_TRY(stream->copy_d2d_async(sc.ple_gn.view(uint64_t(d) * rb, rb),
                                                  sc.ple_gn.view(uint64_t(src) * rb, rb), rb));
                }
                for (uint32_t f = 0; f < mc.num_full(); ++f) {
                    const uint64_t base = uint64_t(f) * kSoloSpecMaxTreeNodes * qrb;
                    Q4_TRY(stream->copy_d2d_async(ss.qk_keep32.view(base + d * qrb, qrb),
                                                  ss.qk_keep32.view(base + src * qrb, qrb), qrb));
                }
            }
            bool closes_group = false;
            for (uint32_t d = 0; d <= m; ++d) closes_group = closes_group || ((P_c + d) % kQsaRatio) == kQsaRatio - 1u;
            for (uint32_t l = 0; l < mc.num_layers; ++l) {
                const LayerWeights& L = w->layers[l];
                if (!L.full) continue;
                const uint32_t f = L.sub;
                SoloSpecTree32KvCompactArgs kc{};
                kc.verdict = ss.verdict.view(); kc.k_pool = kvv[f].kv_cache_k; kc.v_pool = kvv[f].kv_cache_v;
                kc.page_table = a.kv->full_page_table_gpu; kc.rows = R_t; kc.kv_len = P_c;
                kc.hk = mc.num_kv_heads; kc.head_dim = mc.head_dim; kc.page_tokens = pt;
                Q4_TRY(dispatch_solospec_tree32_kv_compact_exact(*stream, kc));
                if (closes_group) {
                    const BufferView keep =
                        ss.qk_keep32.view(uint64_t(f) * kSoloSpecMaxTreeNodes * qrb + uint64_t(ih) * 128u * 2u);
                    QsaCompressArgs qc{};
                    qc.k_rows = keep; qc.tail = st->qsa_tail.slice(uint64_t(f) * tail_bytes, tail_bytes);
                    qc.w_norm = L.attn.idx_k_norm; qc.inv_freq = sc.inv_freq.view(); qc.pool = st->qsa_keys[f];
                    qc.pos0 = P_c; qc.rows = n_commit; qc.k_stride = qk_w;
                    Q4_TRY(k.qsa_compress(*stream, qc));
                }
            }
        }
        // Commit QSA tails from ss.qk_keep32 (rows 0..m are now compacted in chain order).
        for (uint32_t f = 0; f < mc.num_full(); ++f) {
            const BufferView keep =
                ss.qk_keep32.view(uint64_t(f) * kSoloSpecMaxTreeNodes * qrb + uint64_t(ih) * 128u * 2u);
            QsaTailCommitArgs tca{};
            tca.k_rows = keep; tca.tail = st->qsa_tail.slice(uint64_t(f) * tail_bytes, tail_bytes);
            tca.pos0 = P_c; tca.accepted = n_commit; tca.k_stride = qk_w;
            Q4_TRY(k.qsa_tail_commit(*stream, tca));
        }
        // Commit GDN conv + recurrent state from ss.gdn_tape32.
        if (mc.num_gdn() > 0) {
            const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim();
            const uint64_t cs = uint64_t(3u) * C * 2u, ss_bytes = uint64_t(Hv) * 128u * 128u * 4u;
            const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
            for (uint32_t g = 0; g < mc.num_gdn(); ++g) {
                const BufferView tape =
                    ss.gdn_tape32.view(uint64_t(g) * kSoloSpecMaxTreeNodes * trb, uint64_t(R_t) * trb);
                SoloSpecTree32GdnConvCommitArgs cc{};
                cc.plan = ss.plan.view(); cc.verdict = ss.verdict.view();
                cc.old_state = st->gdn_conv[st->conv_cur].slice(g * cs, cs); cc.src_rows = tape;
                cc.new_state = st->gdn_conv[st->conv_cur ^ 1u].slice(g * cs, cs); cc.rows = R_t; cc.channels = C;
                cc.src_row_bytes = trb; cc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(dispatch_solospec_tree32_gdn_conv_commit_exact(*stream, cc));
                if (v.win_end_node != plan.keep_node) {
                    SoloSpecTree32GdnCommitArgs gc{};
                    gc.plan = ss.plan.view(); gc.verdict = ss.verdict.view(); gc.tape = tape;
                    gc.state_base = st->gdn_state[st->gdn_cur].slice(g * ss_bytes, ss_bytes);
                    gc.state_out  = st->gdn_state[st->gdn_cur ^ 1u].slice(g * ss_bytes, ss_bytes);
                    gc.rows = R_t; gc.hv = Hv; gc.hk = Hk; gc.tape_row_bytes = trb;
                    Q4_TRY(dispatch_solospec_tree32_gdn_commit_exact(*stream, gc));
                }
            }
            st->gdn_cur ^= 1u;
            st->conv_cur ^= 1u;
        }
        // Commit PLE ring from compacted sc.ple_gn[0..m].
        if (mc.ple.present) {
            if (!on_chain || n_commit < chain_len) {
                RingCommitArgs rc{};
                rc.old_state = st->ple_ring[st->ple_cur]; rc.rows = sc.ple_gn.view();
                rc.new_state = st->ple_ring[st->ple_cur ^ 1u]; rc.lags = kPleConvLags; rc.channels = W;
                rc.accepted = n_commit; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0u;
                Q4_TRY(k.ring_commit(*stream, rc));
            }
            st->ple_cur ^= 1u;
            for (uint32_t i = 0; i < n_commit; ++i) {
                st->ple_ctx[0] = st->ple_ctx[1];
                st->ple_ctx[1] = path_tok[i];
            }
        }
        mgr->commit_open(*a.kv, n_commit);
        a.kv->seq_len = P_c + n_commit;
        Q4_TRY(stream->synchronize());

        // 5. Update prediction carry for next block from verifier top-k rejected suffix.
        if (ss.carry_k > 0u && solospec_detail::carry_enabled()) {
            int32_t src_nodes[kSoloSpecMaxBlock];
            solospec_detail::compute_carry_source_nodes(plan, v, ss.block_size, src_nodes);
            solospec_detail::carry_update_from_verify(
                &a.ss_carry, v.bonus_tok, R_t, src_nodes, static_cast<const int32_t*>(ss.verify_ids.host_ptr),
                static_cast<const float*>(ss.verify_probs.host_ptr), ss.carry_k);
        } else {
            solospec_detail::carry_reset(&a.ss_carry, ss.block_size, ss.carry_k, ss.mask_token_id);
        }

        // 6. Telemetry.
        const uint32_t proposed = R_t - 1u;
        const uint32_t m_out    = host_sampling::delivered_accepts(
            m, delivered_tokens(a, emitted->data(), static_cast<uint32_t>(emitted->size())));
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_draft_tokens_total += proposed;
            metrics.spec_accepted_total += m_out;
            metrics.spec_drafts_total += 1;
        }
        a.m.spec_proposed += proposed;
        a.m.spec_accepted += m_out;
        a.m.spec_steps += 1;
        return Status::Ok();
    }

    // v0.8 rollback: STATOR_NO_V08_MTP_AUTO_BATCH=1 keeps every request on serial spec_step at any concurrency.
    // Re-read on every call (never cached).
    static bool mtp_auto_batch_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V08_MTP_AUTO_BATCH"); }

    // =========================================================================================================
    // Worker
    // =========================================================================================================
    static bool cancel_flag_set(const Active& a) noexcept {
        return a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed);
    }
    // Cancel decision of a step. TP = 2: the flag rank 0 latched when it issued this step's command (carried to rank 1),
    // so both ranks finish the request at the same point; TP = 1: the live flag (unchanged).
    bool cancelled(const Active& a) const noexcept { return tp ? a.tp_cancel : cancel_flag_set(a); }

    bool is_stop(int32_t tok, const SamplingParams& sp, uint32_t gen_after) const {
        if (sp.ignore_eos || host_sampling::min_tokens_blocks_stop(gen_after, sp.min_tokens)) return false;
        if (tok == mc.eos_id || (mc.im_end_id >= 0 && tok == mc.im_end_id)) return true;
        for (int32_t s : sp.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    }

    // Tokens of a verified block (not emitted yet) that emit() will deliver before the request finishes.
    uint32_t delivered_tokens(const Active& a, const int32_t* toks, uint32_t n) const {
        const SamplingParams& sp     = a.req.sampling;
        const uint32_t        pos    = a.prompt_len + a.gen;
        const uint32_t        ctx    = cfg.max_model_len > pos ? cfg.max_model_len - pos : 0u;
        const uint32_t        budget = std::max(1u, std::min(remaining_tokens(a), ctx));
        return host_sampling::deliverable_count(toks, n, a.gen, sp.min_tokens, budget, [&](int32_t t) {
            return is_stop(t, sp, std::numeric_limits<uint32_t>::max());
        });
    }

    void set_status(uint32_t idx, bool busy, uint32_t prompt, uint32_t cached, uint32_t decoded) {
        std::lock_guard<std::mutex> lk(state_mu);
        if (idx >= status.size()) return;
        status[idx].is_processing = busy;
        status[idx].prompt_tokens = prompt;
        status[idx].cached_tokens = cached;
        status[idx].decoded_tokens = decoded;
    }

    void finish(Active& a, FinishReason fr, const std::vector<int32_t>& last_tokens, std::string err = {}) {
        if (stream) (void)commit_wait();
        if (dflash_prof_on) df_prof.flush(tp_rank); // per-request summary of the opt-in DFlash2 phase profiler
        if (r1_morph_spec_on && morph_corpus && fr != FinishReason::Error && a.toks.size() >= 16u) {
            morph_corpus->publish_sequence(a.toks);
        }
        a.m.completion_tokens = a.gen;
        a.m.decode_ms = a.gen > 0 ? ms_since(a.t_dec) : 0.0;
        TokenStreamEvent ev;
        ev.token_ids = last_tokens;
        ev.finish_reason = fr;
        ev.metrics = a.m;
        ev.error_message = std::move(err);
        // Round 2: a request that owns the armed snapshot reports completion BEFORE staging it.
        const bool snap_owner = r2_snap_offload_on && a.kv != nullptr && armed_snap.active && armed_snap.seq_id == a.seq_id;
        if (snap_owner && fr == FinishReason::Error) armed_snap = ArmedSnap{};
        const bool cb_first = snap_owner && armed_snap.active;
        if (a.kv != nullptr && !cb_first) release(a.seq_id, a.kv, a.state_idx);
        if (a.state_idx != UINT32_MAX) set_status(a.state_idx, false, 0, 0, 0);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running = metrics.requests_running > 0 ? metrics.requests_running - 1 : 0;
        }
        a.done = true;
        if (a.cb) a.cb(ev);
        if (cb_first) release(a.seq_id, a.kv, a.state_idx);
    }

    // Emit one generated token; returns true when the request finished.
    bool emit(Active& a, int32_t tok) {
        a.toks.push_back(tok);
        a.gen += 1;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.generation_tokens_total += 1;
        }
        set_status(a.state_idx, true, a.prompt_len, a.m.cached_tokens, a.gen);
        FinishReason fr = FinishReason::None;
        if (is_stop(tok, a.req.sampling, a.gen)) fr = FinishReason::Stop;
        else if (cancelled(a)) fr = FinishReason::Cancelled;
        // Counted from this token's own position: kv->seq_len already covers the whole block of a speculative step.
        else if (a.gen >= a.req.sampling.max_tokens || a.prompt_len + a.gen >= cfg.max_model_len) fr = FinishReason::Length;
        if (fr != FinishReason::None) {
            finish(a, fr, {tok});
            return true;
        }
        if (a.cb) {
            TokenStreamEvent ev;
            ev.token_ids = {tok};
            a.cb(ev);
        }
        return false;
    }

    bool admit_begin(Pending&& pd) {
        Active a;
        a.df_calib  = {}; // v25 reward-k: fresh per-request calibration (never shared / carried across requests)
        a.df_last_k = 0;
        a.req = std::move(pd.req);
        a.cb = std::move(pd.cb);
        a.t0 = Clock::now();
        const uint32_t P = static_cast<uint32_t>(a.req.prompt_tokens.size());
        a.prompt_len = P;
        a.m.prompt_tokens = P;
        a.shortlist_guard.reset(draft_shortlist_size(), V, kDraftShortlistTailRows);
        a.seed = armature::resolve_request_seed(a.req.sampling, a.req.request_id);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running += 1;
            metrics.prompt_tokens_total += P;
        }
        if (P == 0 || P + 1u > cfg.max_model_len) {
            finish(a, FinishReason::Error, {}, P == 0 ? "qwen4: empty prompt" : "qwen4: prompt exceeds max_model_len");
            return false;
        }
        if (a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed)) {
            finish(a, FinishReason::Cancelled, {});
            return false;
        }
        if (a.req.sampling.max_tokens == 0u) {
            finish(a, FinishReason::Length, {}); // nothing to generate: no slot, no prefill, no TP command
            return false;
        }
        a.seq_id = next_seq_id++;
        a.prefilling = true;
        a.acquired = false;
        a.prefill_done = 0;
        active.push_back(std::move(a));
        return true;
    }

    void prefill_step(Active& a, uint32_t max_rows) {
        if (a.done || !a.prefilling) return;
        if (tp_leader()) {
            // v23 TP = 2: rank 1 runs this very prefill_step on its mirror (first chunk: the request travels along).
            a.tp_cancel = cancel_flag_set(a);
            TpStepCommand cmd = make_step_command(TpCmdKind::kStepPrefill, 0, a.seq_id, a.prefill_done, nullptr, 0, 0,
                                                  max_rows);
            cmd.flags = (a.tp_announced ? 0u : kTpFlagFirst) | (a.tp_cancel ? kTpFlagCancel : 0u);
            std::vector<uint8_t> payload;
            if (!a.tp_announced) {
                payload       = tp_pack_request(a.req, a.seed);
                cmd.tokens[0] = static_cast<int32_t>(payload.size());
                cmd.n_tokens  = 1u;
            }
            const Status ts = tp_send(cmd, payload);
            if (!ts.ok()) {
                finish(a, FinishReason::Error, {}, ts.message);
                return;
            }
            a.tp_announced = true;
        }
        if (cancelled(a)) {
            finish(a, FinishReason::Cancelled, {});
            return;
        }
        if (!a.acquired) {
            // Flush any previous request's deferred async snapshot BEFORE acquire() increments active_slots_now
            // (prevents hitting kv_pool's >= 4 burst skip one request early and ensures radix hits are visible).
            // Round 2 only waits for it when that cannot stall a decoding request or when this prompt can resume from it.
            if (cfg.enable_prefix_cache) {
                if (r2_snap_offload_on) snap_before_lookup(a.req.prompt_tokens.data(), a.prompt_len);
                else (void)poll_or_flush_pending_snap(/*force_wait=*/true);
            }
            Status st = acquire(a.seq_id, &a.kv, &a.st, &a.state_idx);
            if (!st.ok()) {
                a.kv = nullptr;
                finish(a, FinishReason::Error, {}, st.message);
                return;
            }
            st = sync_async_commit();
            if (!st.ok()) {
                finish(a, FinishReason::Error, {}, st.message);
                return;
            }
            if (dflash_leader()) {
                dflash->reset_slot(a.state_idx);
            }
            PrefixMatch m;
            st = lookup(a.kv, a.req.prompt_tokens.data(), a.prompt_len, &m);
            if (!st.ok()) {
                finish(a, FinishReason::Error, {}, st.message);
                return;
            }
            a.m.cached_tokens = m.matched_tokens;
            a.m.ssd_load_ms = m.ssd_load_ms;
            a.m.ssd_read_bytes = m.ssd_read_bytes;
            set_status(a.state_idx, true, a.prompt_len, m.matched_tokens, 0);
            a.prefill_done = m.matched_tokens;
            a.acquired = true;
        }
        const uint32_t chunk =
            std::clamp<uint32_t>((max_rows / kResumeGranularity) * kResumeGranularity, kResumeGranularity, R);
        int32_t tok = 0;
        DeferredSnapInfo deferred_snap{};
        // Serving prefill only consumes the picked token (never sc.logits): need_logits = false lets a greedy,
        // bias-free final pass use the lossless HeadScreen (v0.12; rollback STATOR_NO_V12_PROMPT_HEADSCREEN=1).
        const Status st = prefill_one_pass(
            a.kv, a.st, a.req.prompt_tokens.data(), a.prompt_len, &a.prefill_done, chunk,
            /*capture=*/true, /*all_rows=*/false, /*collect=*/false, &a.req.sampling, a.seed, &tok,
            [](uint32_t, uint32_t, const float*) {}, /*dumps=*/nullptr, /*final_h=*/nullptr, /*decisions=*/nullptr,
            /*need_logits=*/false, /*capture_dflash=*/dflash_on, /*dflash_slot=*/a.state_idx,
            r1_single_pass_snap_on ? &deferred_snap : nullptr);
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return;
        }
        if (r2_snap_offload_on && deferred_snap.ready && deferred_snap.mid_ok && deferred_snap.cap_at > 0u) {
            arm_snap(a.kv, a.seq_id, a.req.prompt_tokens.data(), deferred_snap.cap_at); // staged by finish()
            deferred_snap = DeferredSnapInfo{};
        }
        if (a.prefill_done < a.prompt_len) return;
        a.prefilling = false;
        bool other_decoding = false;
        for (const Active& other : active) {
            if (&other != &a && !other.done && !other.prefilling) {
                other_decoding = true;
                break;
            }
        }
        if (!other_decoding) mtp_opt.reset();
        // v0.18: per-request K3 controller, fresh for every request regardless of concurrency / admission order.
        a.k3.configure(mtp_opt.k3_ceiling());
        a.confk.configure(mtp_opt.conf_ceiling()); // v0.19: likewise fresh per request
        a.mtp_steps = 0;
        if (solospec_on) {
            solospec_detail::carry_reset(&a.ss_carry, ss.block_size, ss.carry_k, ss.mask_token_id);
        }
        if (mtp_on && a.state_idx < slot_lookup.size()) {
            SlotLookup& sl = slot_lookup[a.state_idx];
            sl.drafter.reset(cfg.max_model_len);
            sl.drafter.seed_prompt(a.req.prompt_tokens.data(), a.prompt_len);
            sl.drafter.append_tokens(&tok, 1u);
            morph_reset_slot(sl, a, tok);
            sl.sync.reset(a.prompt_len);
            sl.lu_active = false;
            sl.lu_cooldown = 0u;
        }
        a.m.prompt_ms = ms_since(a.t0);
        a.t_dec = Clock::now();
        a.toks = a.req.prompt_tokens;
        a.toks.reserve(size_t(a.prompt_len) + std::min<uint32_t>(a.req.sampling.max_tokens, cfg.max_model_len) + 1u);
        const bool have_deferred_snap = deferred_snap.ready && deferred_snap.mid_ok && deferred_snap.cap_at > 0u;
        const FinishReason tok0_fr =
            is_stop(tok, a.req.sampling, 1u)
                ? FinishReason::Stop
                : (cancelled(a)
                       ? FinishReason::Cancelled
                       : ((1u >= a.req.sampling.max_tokens || a.kv->seq_len + 1u >= cfg.max_model_len)
                              ? FinishReason::Length
                              : FinishReason::None));
        if (have_deferred_snap && tok0_fr != FinishReason::None) {
            // Request finishes on token 0 (e.g. max_tokens == 1 / immediate EOS): emit token 0 to the callback FIRST
            // so TTFT never waits for snapshot D2H/hash/capture, then stage + flush before releasing KV pages.
            a.toks.push_back(tok);
            a.gen += 1;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                metrics.generation_tokens_total += 1;
                metrics.requests_running = metrics.requests_running > 0 ? metrics.requests_running - 1 : 0;
            }
            if (dflash_prof_on) df_prof.flush(tp_rank);
            if (r1_morph_spec_on && morph_corpus && a.toks.size() >= 16u) {
                morph_corpus->publish_sequence(a.toks);
            }
            a.m.completion_tokens = a.gen;
            a.m.decode_ms         = ms_since(a.t_dec);
            if (a.state_idx != UINT32_MAX) set_status(a.state_idx, false, 0, 0, 0);
            a.done = true;
            if (a.cb) {
                TokenStreamEvent ev;
                ev.token_ids     = {tok};
                ev.finish_reason = tok0_fr;
                ev.metrics       = a.m;
                a.cb(ev);
            }
            (void)start_async_snap(a.kv, a.seq_id, a.req.prompt_tokens.data(), deferred_snap.cap_at);
            if (a.kv != nullptr) release(a.seq_id, a.kv, a.state_idx);
        } else {
            // Normal streaming request: emit token 0 FIRST, then enqueue non-blocking D2H on snap_stream (best-effort;
            // zero 65 MB memset, zero sync) so decode overlaps cleanly with prefix-cache capture.
            const bool done_now = emit(a, tok);
            if (!done_now && have_deferred_snap) {
                (void)start_async_snap(a.kv, a.seq_id, a.req.prompt_tokens.data(), deferred_snap.cap_at);
            }
        }
    }

    void admit(Pending&& pd) {
        if (!admit_begin(std::move(pd))) return;
        Active& a = active.back();
        while (!a.done && a.prefilling) prefill_step(a, R);
        if (a.done) active.pop_back();
    }

    // ---- Wave 12 MTP shadowing: rows committed without mtp.layers.0 are recorded so the request can return to MTP ----
    // logit_bias requests never speculate (mtp_spec_eligible), so they are not worth recording.
    SlotLookup* mtp_shadow_slot(const Active& a) {
        if (!mtp_recover_on || a.st == nullptr || a.state_idx >= slot_lookup.size() || !a.st->spec_xprev.valid() ||
            !a.req.sampling.logit_bias.empty()) {
            return nullptr;
        }
        SlotLookup& sl = slot_lookup[a.state_idx];
        return sl.sync.can_use_mtp() ? &sl : nullptr;
    }

    // Before a batched step: makes room for one row (replays the ring once every kDefaultMtpCatchupCap steps).
    Status mtp_shadow_reserve(Active& a) {
        SlotLookup* sl = mtp_shadow_slot(a);
        return sl != nullptr && sl->sync.remaining_capacity() == 0u ? flush_mtp_catchup(a, *sl) : Status::Ok();
    }

    // After a batched step committed row `b` (token a.toks.back() at `pos`), while sc.X still holds its pre-mixer stream:
    // ring[pos] = X_39[pos - 1] (the old spec_xprev), then spec_xprev = X_39[pos]. Not called for decode_one fallbacks,
    // which record for themselves.
    Status mtp_shadow_commit_batch_row(Active& a, uint32_t b, uint32_t pos, int32_t picked) {
        SlotLookup* sl = mtp_shadow_slot(a);
        if (sl == nullptr) return Status::Ok();
        const uint64_t row_bytes = uint64_t(W) * 2u;
        uint32_t slot = 0;
        if (!sl->sync.record_committed_token(pos, a.toks.back(), &slot)) return Status::Ok(); // latched: stays demoted
        Q4_TRY(stream->copy_d2d_async(sl->xprev_ring.view(uint64_t(slot) * row_bytes), a.st->spec_xprev, row_bytes));
        Q4_TRY(stream->copy_d2d_async(a.st->spec_xprev, sc.X.view(uint64_t(b) * row_bytes), row_bytes));
        sl->drafter.append_tokens(&picked, 1u);
        morph_observe_greedy(*sl, nullptr, 0u, &picked, 1u, 0u, &picked, 1u, /*from_morph=*/false);
        return Status::Ok();
    }

    void decode_one(Active& a) {
        if (cancelled(a)) {
            finish(a, FinishReason::Cancelled, {});
            return;
        }
        // Only one token left (or no room for a draft): plain R = 1 decode. (DFlash2 spec steps dispatch from
        // decode_one_top / tp_execute so TP = 2 stays strictly lockstep.)
        if (((mtp_on && mtp_spec_eligible(a)) || (solospec_on && solospec_eligible(a))) && remaining_tokens(a) >= 2u &&
            cfg.max_model_len > a.kv->seq_len + 2u) {
            std::vector<int32_t> out;
            Status st = solospec_on ? solospec_step(a, &out) : spec_step(a, &out);
            if (!st.ok()) {
                finish(a, FinishReason::Error, {}, st.message);
                return;
            }
            for (int32_t t : out) {
                if (emit(a, t)) return;
            }
            return;
        }
        const uint32_t pos0 = a.kv->seq_len;
        const int32_t  anchor_tok = a.toks.back();
        // The pass below refreshes spec_xprev itself, so only its old value is saved here.
        const bool shadow_mtp = mtp_shadow_slot(a) != nullptr || (dual_drafter_on && a.state_idx < slot_lookup.size());
        if (shadow_mtp) {
            SlotLookup& sl = slot_lookup[a.state_idx];
            if (sl.sync.remaining_capacity() < 1u) {
                const Status fs = flush_mtp_catchup(a, sl);
                if (!fs.ok()) {
                    finish(a, FinishReason::Error, {}, fs.message);
                    return;
                }
            }
            if (a.st->spec_xprev.valid() && sl.sync.can_use_mtp()) {
                const uint32_t row_bytes = W * 2u;
                const uint32_t slot0 = sl.sync.xprev_slot(pos0);
                const Status cs = stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot0) * row_bytes),
                                                         a.st->spec_xprev, row_bytes);
                if (!cs.ok()) {
                    finish(a, FinishReason::Error, {}, cs.message);
                    return;
                }
                (void)sl.sync.record_committed_token(pos0, anchor_tok);
            }
        }
        PassReq p{};
        p.kv = a.kv; p.st = a.st; p.ids = &a.toks.back(); p.pos0 = pos0; p.rows = 1; p.mode = Mode::Decode;
        p.need_logits = false;
        p.capture_dflash_taps = dflash_on;
        int32_t tok = 0;
        Status st = pass_and_pick(p, &a.req.sampling, a.seed, &tok);
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return;
        }
        if (shadow_mtp) {
            SlotLookup& sl = slot_lookup[a.state_idx];
            sl.drafter.append_tokens(&tok, 1u);
            if (a.req.sampling.temperature <= 0.0f && a.req.sampling.logit_bias.empty()) {
                morph_observe_greedy(sl, nullptr, 0u, &tok, 1u, 0u, &tok, 1u, /*from_morph=*/false);
            } else if (r1_morph_spec_on && sl.morph) {
                sl.morph->ingest_committed(std::span<const int32_t>(&tok, 1u));
            }
        }
        if (p.capture_dflash_taps && dflash_leader() && dflash->slot_kv_len(a.state_idx) == pos0) {
            const uint64_t tap_bytes = uint64_t(dflash_num_taps) * D * 2u;
            st = dflash->ingest_rows(*stream, a.state_idx, sc.dflash_taps.view(0, tap_bytes), pos0, 1u);
            if (!st.ok()) {
                finish(a, FinishReason::Error, {}, st.message);
                return;
            }
        }
        emit(a, tok);
    }

    void decode_batch(std::vector<Active*>& candidates) {
        std::vector<Active*> live;
        live.reserve(candidates.size());
        for (Active* ap : candidates) {
            if (ap->done) continue;
            if (cancelled(*ap)) {
                finish(*ap, FinishReason::Cancelled, {});
                continue;
            }
            live.push_back(ap);
        }
        if (live.empty()) return;
        if (live.size() == 1u) {
            decode_one(*live[0]);
            return;
        }
        // TP = 2 with STATOR_NO_V23_TP2_GRAPHS: the batch runner always captures, so decode serially (eager steps).
        if (Qwen4BatchDecodeRunner::bucket_of(static_cast<uint32_t>(live.size())) == 0u ||
            !Qwen4BatchDecodeRunner::batch_decode_enabled() || (tp && !graphs_on())) {
            for (Active* ap : live) decode_one(*ap);
            return;
        }
        auto fail_all = [&](const Status& st) {
            for (Active* ap : live) {
                if (!ap->done) finish(*ap, FinishReason::Error, {}, st.message);
            }
        };
        if (async_commit_inflight) {
            const Status ws = commit_wait();
            if (!ws.ok()) {
                fail_all(ws);
                return;
            }
        }
        // Capacity is settled before anything is staged: a request that cannot get its page fails alone.
        size_t n_live = 0u;
        for (Active* ap : live) {
            const uint32_t pos = ap->kv->seq_len;
            Status         cs  = Status::Ok();
            if (pos + 1u > cfg.max_model_len) {
                cs = Status::Err(ErrorCode::ContextOverflow, "qwen4: context overflow in decode_batch");
            } else {
                cs = mgr->ensure_capacity(*ap->kv, std::min(pos + 1u + (mtp_on ? 1u : 0u), cfg.max_model_len));
            }
            if (cs.ok()) live[n_live++] = ap;
            else finish(*ap, FinishReason::Error, {}, cs.message);
        }
        live.resize(n_live);
        if (live.empty()) return;
        if (live.size() == 1u) {
            decode_one(*live[0]);
            return;
        }
        const uint32_t B      = static_cast<uint32_t>(live.size());
        const uint16_t bucket = Qwen4BatchDecodeRunner::bucket_of(B);
        for (Active* ap : live) {
            const Status fs = mtp_shadow_reserve(*ap); // uses the shared scratch: before any of this step's staging
            if (!fs.ok()) {
                fail_all(fs);
                return;
            }
        }
        auto* ids_host = static_cast<int32_t*>(sc.ids.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *live[b];
            const int32_t tok_b = a.toks.back();
            ids_host[b] = tok_b;
            if (mc.ple.present) {
                const auto t0 = Clock::now();
                const Status st = ple_gather_rows_cpu(
                    w->ple, &tok_b, 1u, a.st->ple_ctx, mc.eos_id, ple_row_ids.data() + size_t(b) * kPleHeads,
                    static_cast<uint16_t*>(sc.ple_host[0].host_ptr) + size_t(b) * mc.ple.embed_dim);
                ple_gather_ns.fetch_add(
                    static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                    std::memory_order_relaxed);
                if (!st.ok()) {
                    fail_all(st);
                    return;
                }
            }
        }
        for (uint32_t b = B; b < bucket; ++b) ids_host[b] = ids_host[0];
        if (mc.ple.present) {
            const Status hst =
                stream->copy_h2d_async(sc.ple_e[0].view(), sc.ple_host[0].host_ptr, uint64_t(B) * mc.ple.embed_dim * 2u);
            if (!hst.ok()) {
                fail_all(hst);
                return;
            }
        }
        for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *live[0]->kv, f);

        Qw4BatchCtrl ctrl{};
        ctrl.active_count = B;
        ctrl.step_idx = ++batch_step_seq;
        ctrl.num_full_layers = mc.num_full();
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *live[b];
            Qwen4SlotState* st = a.st;
            const uint32_t pos_b = a.kv->seq_len;
            ctrl.pos[b] = pos_b;
            ctrl.sparse[b] = qw4_batch_slot_is_sparse(pos_b, mc.budget_groups()) ? 1u : 0u;
            ctrl.ple_ctx0[b] = st->ple_ctx[0];
            ctrl.ple_ctx1[b] = st->ple_ctx[1];
            ctrl.page_table[b] = a.kv->full_page_table_gpu.dev_ptr<const int32_t>();
            if (mc.num_gdn() > 0) {
                ctrl.gdn_state[b] = st->gdn_state[st->gdn_cur].dev_ptr<float>();
                ctrl.gdn_conv_in[b] = st->gdn_conv[st->conv_cur].dev_ptr<const uint16_t>();
                ctrl.gdn_conv_out[b] = st->gdn_conv[st->conv_cur ^ 1u].dev_ptr<uint16_t>();
            }
            if (mc.ple.present) {
                ctrl.ple_ring_in[b] = st->ple_ring[st->ple_cur].dev_ptr<const uint16_t>();
                ctrl.ple_ring_out[b] = st->ple_ring[st->ple_cur ^ 1u].dev_ptr<uint16_t>();
            }
            if (mc.num_full() > 0) {
                ctrl.qsa_tail_in[b] = st->qsa_tail.dev_ptr<const uint16_t>();
                ctrl.qsa_tail_out[b] = st->qsa_tail.dev_ptr<uint16_t>();
                for (uint32_t f = 0; f < mc.num_full() && f < kMaxBatchFullLayers; ++f) {
                    ctrl.qsa_keys[b][f] = st->qsa_keys[f].dev_ptr<uint16_t>();
                }
            }
        }

        auto prewarm_batch_lt = [&](uint32_t bkt) -> Status {
            if (bkt < prefill::kTcMinRows || bkt > kMaxBatchDecode) {
                return Status::Ok();
            }
            const bool need_bf16 = prefill::tc_prefill_enabled() && !batch_lt_warmed[bkt];
            const bool need_fp8 =
                bkt >= fp8row::kMmaMinRows && fp8row::tc_fp8_enabled() && !batch_fp8_warmed[bkt];
            if (!need_bf16 && !need_fp8) {
                return Status::Ok();
            }
            auto pw = [&](const BufferView& x, const auto& wt, const BufferView& y, uint32_t n, uint32_t kk,
                          bool out_f32 = false) -> Status {
                if constexpr (std::is_same_v<std::decay_t<decltype(wt)>, DenseWeight>) {
                    if (wt.is_nvfp4()) {
                        // NVFP4 never reaches cuBLASLt below kDenseW4A8MinRows (the bucket's exact GEMV is plan-free); at
                        // or above it W4A8 dequantises to FP8 and runs the FP8 GEMM, so warm that plan. Never BF16.
                        if (!need_fp8 || bkt < nvfp4::kDenseW4A8MinRows) return Status::Ok();
                        Status e;
                        (void)fp8row::prewarm_fp8row_gemm(*stream, bkt, n, kk, &e);
                        return e;
                    }
                    if (wt.is_fp8_row()) {
                        if (!need_fp8) return Status::Ok();
                        Status e;
                        (void)fp8row::prewarm_fp8row_gemm(*stream, bkt, n, kk, &e);
                        return e;
                    }
                }
                if (!need_bf16) return Status::Ok();
                Bf16GemvArgs g{};
                g.x = x; g.w = wt; g.y = y; g.rows = bkt; g.n = n; g.k = kk; g.out_f32 = out_f32;
                Status e;
                (void)prefill::prewarm_bf16_gemm(*stream, g, &e);
                return e;
            };
            const uint32_t Hv = mc.lin_v_heads, C = mc.gdn_conv_dim(), Hq = mc.num_heads, Kvh = mc.num_kv_heads;
            const uint32_t hd = mc.head_dim, qk_w = (mc.idx_heads + 1u) * 128u;
            if (mc.ple.present) {
                const uint32_t Pd = mc.ple.embed_dim;
                Q4_TRY(pw(sc.ple_e[0].view(), w->ple.key, sc.ple_kp.view(), W, Pd));
                Q4_TRY(pw(sc.ple_e[0].view(), w->ple.value, sc.ple_v.view(), D, Pd));
            }
            for (uint32_t l = 0; l < mc.num_layers; ++l) {
                const LayerWeights& L = w->layers[l];
                Q4_TRY(pw(sc.normed.view(), L.attn_hc.down, sc.hd.view(), mc.hc_lowrank, W));
                Q4_TRY(pw(sc.ha.view(), L.attn_hc.up, sc.hu.view(), W, mc.hc_lowrank));
                if (!L.full) {
                    Q4_TRY(pw(sc.x_in.view(), L.gdn.qkv, sc.mixed.view(), C, D));
                    Q4_TRY(pw(sc.x_in.view(), L.gdn.z, sc.z.view(), Hv * 128u, D));
                    Q4_TRY(pw(sc.gnorm.view(), L.gdn.out, sc.y.view(), D, Hv * 128u));
                } else {
                    Q4_TRY(pw(sc.x_in.view(), L.attn.q, sc.qg.view(), 2u * Hq * hd, D));
                    Q4_TRY(pw(sc.x_in.view(), L.attn.k, sc.kk.view(), Kvh * hd, D));
                    Q4_TRY(pw(sc.x_in.view(), L.attn.v, sc.v.view(), Kvh * hd, D));
                    Q4_TRY(pw(sc.x_in.view(), L.attn.idx_qk, sc.qk.view(), qk_w, D));
                    Q4_TRY(pw(sc.attn_out.view(), L.attn.o, sc.y.view(), D, Hq * hd));
                }
                Q4_TRY(pw(sc.normed.view(), L.mlp_hc.down, sc.hd.view(), mc.hc_lowrank, W));
                Q4_TRY(pw(sc.ha.view(), L.mlp_hc.up, sc.hu.view(), W, mc.hc_lowrank));
                Q4_TRY(pw(sc.x_in.view(), L.moe.sh_gate, sc.m_shg.view(), mc.shared_inter, D));
                Q4_TRY(pw(sc.x_in.view(), L.moe.sh_up, sc.m_shu.view(), mc.shared_inter, D));
                Q4_TRY(pw(sc.m_shh.view(), L.moe.sh_down, sc.m_sho.view(), D, mc.shared_inter));
            }
            Q4_TRY(pw(sc.normed.view(), w->mixer.down, sc.hd.view(), mc.hc_lowrank, W));
            Q4_TRY(pw(sc.ha.view(), w->mixer.up, sc.hu.view(), W, mc.hc_lowrank));
            // lm_head: TP = 1 only (TP = 2 never runs the vocab-sharded lm_head through cuBLASLt, see tp_lm_head_local).
            if (!tp) Q4_TRY(pw(sc.h.view(), w->lm_head, sc.logits.view(), V, D, true));
            if (need_bf16) batch_lt_warmed[bkt] = true;
            if (need_fp8) batch_fp8_warmed[bkt] = true;
            return Status::Ok();
        };
        if (Qwen4BatchDecodeRunner::batch_decode_enabled() && graphs_on()) {
            const Status pws = prewarm_batch_lt(bucket);
            if (!pws.ok()) {
                fail_all(pws);
                return;
            }
        }

        bool used_rollback = false;
        const bool batch_tc = bucket >= prefill::kTcMinRows;
        // v24 TP2_HEADSCREEN (live, read ONCE per step; flags bit 1): TP = 2 screens its lm_head shard with the batched
        // HeadScreen (device ctrl d_ctrl, dead slots (-1, qNaN)) and merges the bucket rows in mode A. The batch d_ctrl
        // (batch_runner) is never TP-gated.
        const bool use_batch_screen = head_screen.valid() && Qwen4CudaGraphRunner::head_screen_enabled() &&
                                      (!tp || tp2_headscreen_v24_enabled());
        const bool use_fp8_tc = bucket >= fp8row::kMmaMinRows && fp8row::tc_fp8_enabled();
        const bool batch_multi = batch_multi_enabled();
        const bool multi_gemv_nvfp4 = multi_gemv_enabled() && nvfp4::vec16_enabled();
        // TP = 2 only: flags bit 16 = the live ROCE_FAST gate (fused AllReduce + HcWrite / multi-CTA pipeline recorded).
        const bool batch_roce_fast = tp && roce_fast_v24_enabled();
        const uint8_t graph_flags = static_cast<uint8_t>((use_batch_screen ? 1u : 0u) | (use_fp8_tc ? 2u : 0u) |
                                                         (batch_multi ? 4u : 0u) | (multi_gemv_nvfp4 ? 8u : 0u) |
                                                         (batch_roce_fast ? kTpBatchFlagRoceFast : 0u));
        const uint16_t batch_tp_bits = static_cast<uint16_t>((use_batch_screen ? kTpKeyScreen : 0u) |
                                                             (batch_roce_fast ? kTpKeyRoceFast : 0u));
        const Qw4BatchCtrl* d_ctrl = batch_runner.device_ctrl();
        const GraphKey key = Qwen4BatchDecodeRunner::make_key(B, 0u, graph_flags);
        // TP selected ONCE per step (tag type): the layer loop below has no runtime TP branch.
        auto record_batch_impl = [&](auto tp_tag) -> Status {
            constexpr bool TP = decltype(tp_tag)::value;
            EmbedArgs ea{};
            ea.ids = sc.ids.view(); ea.embed = w->embed; ea.x = sc.X.view(); ea.rows = bucket;
            ea.d_model = D; ea.hc_count = HC; ea.vocab = V;
            Q4_TRY(k.embed_hc_init(*stream, ea));
            const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim();
            const uint32_t Hq = mc.num_heads, Kvh = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
            const uint32_t qk_w = (ih + 1u) * 128u, bg = mc.budget_groups();
            for (uint32_t l = 0; l < mc.num_layers; ++l) {
                const LayerWeights& L = w->layers[l];
                if (mc.ple.present && l == mc.ple.layer) {
                    const PleWeights& P = w->ple;
                    const uint32_t Pd = mc.ple.embed_dim;
                    Q4_TRY(gemv(sc.ple_e[0].view(), P.key, sc.ple_kp.view(), bucket, W, Pd, false, false, batch_tc));
                    Q4_TRY(gemv(sc.ple_e[0].view(), P.value, sc.ple_v.view(), bucket, D, Pd, false, false, batch_tc));
                    RmsNormArgs nq{};
                    nq.x = sc.X.view(); nq.w = P.norm_query; nq.y = sc.ple_qn.view(); nq.rows = bucket;
                    nq.n_seg = HC; nq.seg_len = D; nq.w_len = W;
                    Q4_TRY(k.rmsnorm(*stream, nq));
                    RmsNormArgs nk = nq;
                    nk.x = sc.ple_kp.view(); nk.w = P.norm_key; nk.y = sc.ple_kn.view();
                    Q4_TRY(k.rmsnorm(*stream, nk));
                    PleGateArgs ga{};
                    ga.k = sc.ple_kn.view(); ga.q = sc.ple_qn.view(); ga.v = sc.ple_v.view(); ga.g = sc.ple_g.view();
                    ga.rows = bucket; ga.hc_count = HC; ga.d_model = D;
                    Q4_TRY(k.ple_gate(*stream, ga));
                    RmsNormArgs nc = nq;
                    nc.x = sc.ple_g.view(); nc.w = P.norm_conv; nc.y = sc.ple_gn.view();
                    Q4_TRY(k.rmsnorm(*stream, nc));
                    BatchPleConvArgs bpc{};
                    bpc.gn = sc.ple_gn.view(); bpc.w = P.conv; bpc.g = sc.ple_g.view(); bpc.x = sc.X.view();
                    bpc.batch_bucket = bucket; bpc.channels = W;
                    Q4_TRY(qw4_batch_ple_conv(*stream, d_ctrl, bpc));
                }
                Q4_TRY(hc_read(L.attn_hc, 0, bucket, true, sc.x_in.view(), batch_tc));
                if (!L.full) {
                    const GdnWeights& G = L.gdn;
                    Q4_TRY(encode_siblings(bucket, batch_tc, /*allow_multi=*/batch_multi, /*allow_nvfp4_multi=*/true,
                                           {{&G.qkv, sc.mixed.view(), C}, {&G.z, sc.z.view(), Hv * 128u}}));
                    Q4_TRY(encode_gdn_ba(bucket, G, Hv, false));
                    BatchGdnConvArgs bgc{};
                    bgc.mixed = sc.mixed.view(); bgc.w = G.conv; bgc.y = sc.conv_out.view();
                    bgc.batch_bucket = bucket; bgc.gdn_layer_idx = L.sub; bgc.channels = C;
                    Q4_TRY(qw4_batch_gdn_conv(*stream, d_ctrl, bgc));
                    GdnGatesArgs gg{};
                    gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
                    gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = bucket; gg.hv = Hv;
                    Q4_TRY(k.gdn_gates(*stream, gg));
                    BatchGdnRecurrentArgs bgr{};
                    bgr.qkv = sc.conv_out.view(); bgr.beta = sc.beta.view(); bgr.g = sc.g.view();
                    bgr.out = sc.gout.view(); bgr.batch_bucket = bucket; bgr.gdn_layer_idx = L.sub;
                    bgr.hv = Hv; bgr.hk = Hk; bgr.write_out = true;
                    Q4_TRY(qw4_batch_gdn_recurrent(*stream, d_ctrl, bgr));
                    GatedNormArgs gn{};
                    gn.x = sc.gout.view(); gn.z = sc.z.view(); gn.w = G.norm; gn.y = sc.gnorm.view();
                    gn.rows = bucket; gn.heads = Hv; gn.dim = 128;
                    Q4_TRY(k.rmsnorm_gated(*stream, gn));
                    Q4_TRY(this->template out_proj<TP>(sc.gnorm.view(), G.out, bucket, Hv * 128u, batch_tc, false,
                                                       /*y_discard=*/false));
                } else {
                    const uint32_t f = L.sub;
                    const AttnWeights& A = L.attn;
                    Q4_TRY(encode_siblings(bucket, batch_tc, /*allow_multi=*/batch_multi, /*allow_nvfp4_multi=*/true,
                                           {{&A.q, sc.qg.view(), 2u * Hq * hd},
                                            {&A.k, sc.kk.view(), Kvh * hd},
                                            {&A.v, sc.v.view(), Kvh * hd},
                                            {&A.idx_qk, sc.qk.view(), qk_w}}));
                    RmsNormArgs nq{};
                    nq.x = sc.qg.view(); nq.w = A.q_norm; nq.y = sc.q.view(); nq.rows = bucket;
                    nq.n_seg = Hq; nq.seg_len = hd; nq.x_seg_stride = 2u * hd; nq.x_row_stride = 2u * Hq * hd;
                    Q4_TRY(k.rmsnorm(*stream, nq));
                    RmsNormArgs nk{};
                    nk.x = sc.kk.view(); nk.w = A.k_norm; nk.y = sc.kn.view(); nk.rows = bucket;
                    nk.n_seg = Kvh; nk.seg_len = hd;
                    Q4_TRY(k.rmsnorm(*stream, nk));
                    RmsNormArgs ni{};
                    ni.x = sc.qk.view(); ni.w = A.idx_q_norm; ni.y = sc.qi.view(); ni.rows = bucket;
                    ni.n_seg = ih; ni.seg_len = 128; ni.x_row_stride = qk_w;
                    Q4_TRY(k.rmsnorm(*stream, ni));
                    const BufferView k_rows = sc.qk.view(uint64_t(ih) * 128u * 2u, sc.qk.size - uint64_t(ih) * 128u * 2u);
                    BatchQsaCompressArgs bqc{};
                    bqc.k_rows = k_rows; bqc.w_norm = A.idx_k_norm; bqc.inv_freq = sc.inv_freq.view();
                    bqc.batch_bucket = bucket; bqc.full_layer_idx = f; bqc.k_stride = qk_w;
                    Q4_TRY(qw4_batch_qsa_compress(*stream, d_ctrl, bqc));
                    BatchRopeArgs bro{};
                    bro.inv_freq = sc.inv_freq.view(); bro.batch_bucket = bucket;
                    bro.x = sc.q.view(); bro.y = bro.x; bro.heads = Hq; bro.head_dim = hd;
                    Q4_TRY(qw4_batch_rope64(*stream, d_ctrl, bro));
                    bro.x = sc.kn.view(); bro.y = bro.x; bro.heads = Kvh; bro.head_dim = hd;
                    Q4_TRY(qw4_batch_rope64(*stream, d_ctrl, bro));
                    bro.x = sc.qi.view(); bro.y = bro.x; bro.heads = ih; bro.head_dim = 128;
                    Q4_TRY(qw4_batch_rope64(*stream, d_ctrl, bro));
                    BatchQsaTailCommitArgs btc{};
                    btc.k_rows = k_rows; btc.batch_bucket = bucket; btc.full_layer_idx = f; btc.k_stride = qk_w;
                    Q4_TRY(qw4_batch_qsa_tail_commit(*stream, d_ctrl, btc));
                    const FullLayerKVViews& kv = kvv[f];
                    BatchKvAppendArgs bka{};
                    bka.k = sc.kn.view(); bka.v = sc.v.view(); bka.k_pool = kv.kv_cache_k; bka.v_pool = kv.kv_cache_v;
                    bka.batch_bucket = bucket; bka.hk = Kvh; bka.head_dim = hd; bka.page_tokens = pt;
                    Q4_TRY(qw4_batch_kv_append(*stream, d_ctrl, bka));
                    BatchQsaScoreArgs bqs{};
                    bqs.q = sc.qi.view(); bqs.scores = sc.scores.view(); bqs.batch_bucket = bucket;
                    bqs.full_layer_idx = f; bqs.n_heads = ih; bqs.q_row_stride = ih * 128u;
                    bqs.q_head_stride = 128u; bqs.score_stride = Gcap;
                    Q4_TRY(qw4_batch_qsa_score(*stream, d_ctrl, bqs));
                    BatchQsaTopkArgs btk{};
                    btk.scores = sc.scores.view(); btk.sel = sc.sel.view(); btk.sel_count = sc.sel_count.view();
                    btk.batch_bucket = bucket; btk.budget_groups = bg; btk.score_stride = Gcap; btk.sel_stride = bg;
                    Q4_TRY(qw4_batch_qsa_topk(*stream, d_ctrl, btk));
                    BatchAttnDecodeArgs baa{};
                    baa.q = sc.q.view(); baa.gate = sc.qg.view(uint64_t(hd) * 2u); baa.out = sc.attn_out.view();
                    baa.k_pool = kv.kv_cache_k; baa.v_pool = kv.kv_cache_v;
                    baa.sel = sc.sel.view(); baa.sel_count = sc.sel_count.view();
                    baa.batch_bucket = bucket; baa.heads = Hq; baa.hk = Kvh; baa.head_dim = hd; baa.page_tokens = pt;
                    baa.q_row_stride = Hq * hd; baa.q_head_stride = hd;
                    baa.g_row_stride = 2u * Hq * hd; baa.g_head_stride = 2u * hd;
                    baa.o_row_stride = Hq * hd; baa.o_head_stride = hd; baa.sel_stride = bg;
                    Q4_TRY(qw4_batch_attn_decode(*stream, d_ctrl, baa));
                    Q4_TRY(this->template out_proj<TP>(sc.attn_out.view(), A.o, bucket, Hq * hd, batch_tc, false,
                                                       /*y_discard=*/false));
                }
                Q4_TRY(hc_read(L.mlp_hc, 0, bucket, true, sc.x_in.view(), batch_tc));
                PassReq mp{};
                mp.rows = bucket; mp.mode = Mode::BatchDecode;
                Q4_TRY(this->template encode_moe<TP>(mp, L, l));
            }
            Q4_TRY(hc_read(w->mixer, 0, bucket, false, sc.h.view(), batch_tc));
            if constexpr (TP) {
                // Greedy batch only: exact vocab-parallel argmax of every bucket row -> sc.am_ids[0 .. bucket - 1].
                const BufferView out = sc.am_ids.view(0, uint64_t(bucket) * 4u);
                if (use_batch_screen) {
                    // v24: per-rank batched sharded screen (live slots: local token + exact logit; dead slots
                    // (-1, qNaN) so the capture-time rows = bucket merge is deterministic) -> mode-A merge.
                    v24_count(kV24BatchScreen);
                    Q4_TRY(qw4_head_screen_batch(*stream, head_screen, d_ctrl, w->lm_head, sc.h.view(), bucket,
                                                 sc.tp_ids.view(0, uint64_t(bucket) * 4u),
                                                 sc.tp_vals.view(0, uint64_t(bucket) * 4u)));
                    return tp_head_top1_mode_a(bucket, out);
                }
                v24_count(kV24BatchExact);
                return tp_head_top1(sc.h.view(), bucket, out, batch_tc);
            } else {
                if (use_batch_screen) {
                    return qw4_head_screen_batch(*stream, head_screen, d_ctrl, w->lm_head, sc.h.view(), bucket,
                                                 sc.am_ids.view());
                }
                Q4_TRY(gemv(sc.h.view(), w->lm_head, sc.logits.view(), bucket, V, D, false, /*out_f32=*/true, batch_tc));
                SamplingParams g;
                const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.am_ids.view(), bucket, g, 0, 0);
                return st_dispatch_sample_greedy(*stream, q);
            }
        };
        auto record_batch = [&]() -> Status {
            tp_note_graph_record(batch_tp_bits);
            return tp ? record_batch_impl(std::true_type{}) : record_batch_impl(std::false_type{});
        };
        auto rollback_seq = [&]() -> Status {
            used_rollback = true;
            for (Active* ap : live) decode_one(*ap);
            return Status::Ok();
        };

        const auto tg = Clock::now();
        if (tp) {
            const Status bs = tp_before_capture(key, Qwen4BatchDecodeRunner::batch_decode_enabled() && graphs_on());
            if (!bs.ok()) {
                fail_all(bs);
                return;
            }
        }
        const Status st = batch_runner.run_step(*stream, key, ctrl, record_batch, rollback_seq, /*allow_graphs=*/graphs_on());
        if (!st.ok()) {
            fail_all(st);
            return;
        }
        if (used_rollback) return;
        const Status ws = commit_wait();
        if (!ws.ok()) {
            fail_all(ws);
            return;
        }
        const double ver_sec = std::chrono::duration<double>(Clock::now() - tg).count();
        if (r3_zero_alloc_planner_on) {
            bmtp.planner.verify_curve.observe(B, Qwen4BatchDecodeRunner::bucket_of(B), ver_sec * 1000.0);
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.gpu_step_seconds_sum += ver_sec;
            metrics.gpu_step_count += 1;
        }
        const auto* picked = static_cast<const int32_t*>(sc.am_ids.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            const Status ss = mtp_shadow_commit_batch_row(*live[b], b, live[b]->kv->seq_len, picked[b]);
            if (!ss.ok()) {
                fail_all(ss);
                return;
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *live[b];
            a.kv->seq_len += 1u;
            if (mc.num_gdn() > 0) a.st->conv_cur ^= 1u;
            if (mc.ple.present) a.st->ple_cur ^= 1u;
            advance_ple_ctx(a.st, &a.toks.back(), 1u);
            emit(a, picked[b]);
        }
    }

    // =========================================================================================================
    // Round 1 Cross-Slot Batched MTP Verify for c = 2..4 greedy slots (rollback STATOR_NO_Q4_R1_BATCH_MTP=1)
    // =========================================================================================================
    Status commit_batch_mtp_trunk_slot(SequenceKVState* kv, Qwen4SlotState* st, uint32_t row_off, uint32_t R_s,
                                       uint32_t n_commit, uint32_t P_c, const int32_t* committed_ids) {
        const bool     partial = n_commit < R_s;
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim();
        const uint64_t cs = uint64_t(3u) * C * 2u, ss = uint64_t(Hv) * 128u * 128u * 4u;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        const uint32_t ih = mc.idx_heads, qk_w = (ih + 1u) * 128u;
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2u;
        const uint32_t gdn_cur_cap  = st->gdn_cur & 1u;
        const uint32_t conv_cur_cap = st->conv_cur & 1u;
        const uint32_t ple_cur_cap  = st->ple_cur & 1u;

        if (mc.num_gdn() > 0u && partial) {
            for (uint32_t g = 0u; g < mc.num_gdn(); ++g) {
                const BufferView tape = st->gdn_tape.slice(uint64_t(g) * kGdnTapeRows * trb, uint64_t(n_commit) * trb);
                GdnReplayArgs ra{};
                ra.tape = tape; ra.state_in = st->gdn_state[gdn_cur_cap].slice(g * ss, ss);
                ra.state_out = st->gdn_state[gdn_cur_cap ^ 1u].slice(g * ss, ss);
                ra.accepted = n_commit; ra.hv = Hv; ra.hk = Hk; ra.tape_row_bytes = trb;
                Q4_TRY(k.gdn_replay(*stream, ra));
                RingCommitArgs rc{};
                rc.old_state = st->gdn_conv[conv_cur_cap].slice(g * cs, cs);
                rc.rows = tape; rc.new_state = st->gdn_conv[conv_cur_cap ^ 1u].slice(g * cs, cs);
                rc.lags = 3u; rc.channels = C; rc.accepted = n_commit; rc.src_row_bytes = trb;
                rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.ring_commit(*stream, rc));
            }
        }
        if (mc.ple.present && partial) {
            RingCommitArgs rc{};
            rc.old_state = st->ple_ring[ple_cur_cap];
            rc.rows = sc.ple_gn.view(uint64_t(row_off) * W * 2u);
            rc.new_state = st->ple_ring[ple_cur_cap ^ 1u];
            rc.lags = kPleConvLags; rc.channels = W; rc.accepted = n_commit;
            rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0u;
            Q4_TRY(k.ring_commit(*stream, rc));
        }
        for (uint32_t f = 0u; f < mc.num_full(); ++f) {
            const uint64_t base =
                (uint64_t(f) * kBatchMtpMaxTotalRows + uint64_t(row_off)) * qk_w * 2u + uint64_t(ih) * 128u * 2u;
            QsaTailCommitArgs tc{};
            tc.k_rows = bmtp.qk_keep.view(base);
            tc.tail = st->qsa_tail.slice(f * tail_bytes, tail_bytes);
            tc.pos0 = P_c; tc.accepted = n_commit; tc.k_stride = qk_w;
            Q4_TRY(k.qsa_tail_commit(*stream, tc));
        }
        if (mc.num_gdn() > 0u) {
            st->gdn_cur ^= 1u;
            st->conv_cur ^= 1u;
        }
        if (mc.ple.present) st->ple_cur ^= 1u;
        for (uint32_t i = 0u; i < n_commit; ++i) {
            st->ple_ctx[0] = st->ple_ctx[1];
            st->ple_ctx[1] = committed_ids[i];
        }
        mgr->commit_open(*kv, n_commit);
        kv->seq_len = P_c + n_commit;
        return Status::Ok();
    }

    // One slot's contiguous rows [off, off + rows) inside a cross-slot batched full-attention layer.
    struct BatchAttnSeg {
        SequenceKVState*   kv   = nullptr;
        Qwen4SlotState*    st   = nullptr;
        const Qw4StepCtrl* ctrl = nullptr; // device: pos0 / sparse / page table of these rows
        uint32_t           off  = 0;
        uint32_t           rows = 0;
        uint32_t           pos0 = 0;
        BufferView         tail;           // QSA tail ring read by the compressor
        BufferView         krow_keep;      // MTP draft only: receives the raw indexer k row AND commits it into `tail`
    };

    // Full attention over R_total packed rows of several slots: shared projections / norms stream once, everything that
    // depends on a slot's history runs per segment. Kernel for kernel the rows-exact sequence of encode_attn(d_ctrl).
    Status encode_batch_attn(const AttnWeights& A, uint32_t f, const BatchAttnSeg* segs, uint32_t n_segs,
                             uint32_t R_total, const BufferView& qkbuf) {
        const uint32_t Hq = mc.num_heads, Kvh = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t qk_w = (ih + 1u) * 128u, bg = mc.budget_groups();
        Q4_TRY(encode_siblings(R_total, /*tc=*/false, /*allow_multi=*/true, /*allow_nvfp4_multi=*/true,
                               {{&A.q, sc.qg.view(), 2u * Hq * hd},
                                {&A.k, sc.kk.view(), Kvh * hd},
                                {&A.v, sc.v.view(), Kvh * hd},
                                {&A.idx_qk, qkbuf, qk_w}}));
        RmsNormArgs nq{};
        nq.x = sc.qg.view(); nq.w = A.q_norm; nq.y = sc.q.view(); nq.rows = R_total;
        nq.n_seg = Hq; nq.seg_len = hd; nq.x_seg_stride = 2u * hd; nq.x_row_stride = 2u * Hq * hd;
        Q4_TRY(k.rmsnorm(*stream, nq));
        RmsNormArgs nk{};
        nk.x = sc.kk.view(); nk.w = A.k_norm; nk.y = sc.kn.view(); nk.rows = R_total;
        nk.n_seg = Kvh; nk.seg_len = hd;
        Q4_TRY(k.rmsnorm(*stream, nk));
        RmsNormArgs ni{};
        ni.x = qkbuf; ni.w = A.idx_q_norm; ni.y = sc.qi.view(); ni.rows = R_total;
        ni.n_seg = ih; ni.seg_len = 128u; ni.x_row_stride = qk_w;
        Q4_TRY(k.rmsnorm(*stream, ni));
        const FullLayerKVViews& kv = kvv[f];
        for (uint32_t s = 0u; s < n_segs; ++s) {
            const BatchAttnSeg& g     = segs[s];
            const uint64_t      k_off = (uint64_t(g.off) * qk_w + uint64_t(ih) * 128u) * 2u;
            const BufferView    k_rows = qkbuf.slice(k_off, qkbuf.size - k_off);
            QsaCompressArgs qc{};
            qc.k_rows = k_rows; qc.tail = g.tail; qc.w_norm = A.idx_k_norm;
            qc.inv_freq = sc.inv_freq.view(); qc.pool = g.st->qsa_keys[f];
            qc.pos0 = g.pos0; qc.rows = g.rows; qc.k_stride = qk_w;
            Q4_TRY(qw4_qsa_compress_ctrl(*stream, g.ctrl, qc));

            RopeArgs ro{};
            ro.positions = sc.pos.view(); ro.inv_freq = sc.inv_freq.view(); ro.rows = g.rows;
            ro.pos_stride = 1u; ro.sec_h = mc.mrope_section[1]; ro.sec_w = mc.mrope_section[2];
            ro.x = sc.q.view(uint64_t(g.off) * Hq * hd * 2u); ro.y = ro.x; ro.heads = Hq; ro.head_dim = hd;
            Q4_TRY(qw4_rope64_ctrl(*stream, g.ctrl, ro));
            ro.x = sc.kn.view(uint64_t(g.off) * Kvh * hd * 2u); ro.y = ro.x; ro.heads = Kvh; ro.head_dim = hd;
            Q4_TRY(qw4_rope64_ctrl(*stream, g.ctrl, ro));
            ro.x = sc.qi.view(uint64_t(g.off) * ih * 128u * 2u); ro.y = ro.x; ro.heads = ih; ro.head_dim = 128u;
            Q4_TRY(qw4_rope64_ctrl(*stream, g.ctrl, ro));

            if (g.krow_keep.valid()) {
                Q4_TRY(stream->copy_d2d_async(g.krow_keep, k_rows, uint64_t(kQsaDim) * 2u));
                QsaTailCommitArgs tc{};
                tc.k_rows = k_rows; tc.tail = g.tail; tc.pos0 = g.pos0; tc.accepted = g.rows; tc.k_stride = qk_w;
                Q4_TRY(qw4_qsa_tail_commit_ctrl(*stream, g.ctrl, tc));
            }

            KvAppendArgs ka{};
            ka.k = sc.kn.view(uint64_t(g.off) * Kvh * hd * 2u);
            ka.v = sc.v.view(uint64_t(g.off) * Kvh * hd * 2u);
            ka.page_table = g.kv->full_page_table_gpu;
            ka.k_pool = kv.kv_cache_k; ka.v_pool = kv.kv_cache_v;
            ka.rows = g.rows; ka.pos0 = g.pos0; ka.hk = Kvh; ka.head_dim = hd; ka.page_tokens = pt;
            Q4_TRY(qw4_kv_append_ctrl(*stream, g.ctrl, ka));

            QsaScoreArgs qs{};
            qs.q = sc.qi.view(uint64_t(g.off) * ih * 128u * 2u); qs.pool = g.st->qsa_keys[f];
            qs.scores = sc.scores.view(uint64_t(g.off) * Gcap * 4u);
            qs.rows = g.rows; qs.pos0 = g.pos0; qs.n_heads = ih;
            qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u; qs.score_stride = Gcap;
            Q4_TRY(qw4_qsa_score_ctrl(*stream, g.ctrl, qs));

            QsaTopkArgs tk{};
            tk.scores = qs.scores;
            tk.sel = sc.sel.view(uint64_t(g.off) * bg * 4u);
            tk.sel_count = sc.sel_count.view(uint64_t(g.off) * 4u);
            tk.rows = g.rows; tk.pos0 = g.pos0; tk.budget_groups = bg;
            tk.score_stride = Gcap; tk.sel_stride = bg;
            Q4_TRY(qw4_qsa_topk_ctrl(*stream, g.ctrl, tk));

            AttnArgs aa{};
            aa.q = sc.q.view(uint64_t(g.off) * Hq * hd * 2u);
            aa.gate = sc.qg.view(uint64_t(g.off) * 2u * Hq * hd * 2u + uint64_t(hd) * 2u);
            aa.out = sc.attn_out.view(uint64_t(g.off) * Hq * hd * 2u);
            aa.k_pool = kv.kv_cache_k; aa.v_pool = kv.kv_cache_v;
            aa.page_table = g.kv->full_page_table_gpu;
            aa.sel = tk.sel; aa.sel_count = tk.sel_count;
            aa.rows = g.rows; aa.pos0 = g.pos0; aa.heads = Hq; aa.hk = Kvh; aa.head_dim = hd;
            aa.page_tokens = pt; aa.q_row_stride = Hq * hd; aa.q_head_stride = hd;
            aa.g_row_stride = 2u * Hq * hd; aa.g_head_stride = 2u * hd;
            aa.o_row_stride = Hq * hd; aa.o_head_stride = hd; aa.sel_stride = bg; aa.sparse = true;
            Q4_TRY(qw4_attn_decode_ctrl(*stream, g.ctrl, aa));
        }
        return out_proj<false>(sc.attn_out.view(), A.o, R_total, Hq * hd, /*allow_tc=*/false, false, false);
    }

    // Round 2: greedy MTP draft chains of all neural slots as ONE forward of mtp.layers.0 per depth. Row i of depth j
    // belongs to ordered[rows.slot[i]] at position P_c + j and sees exactly the inputs of its serial chain (own Xprev /
    // Y', tail ring, KV pages, ctrl); every shared kernel is rows-exact, so tokens and MTP state equal the serial path.
    // Outputs, by draft row i: bmtp.dr_tok[j][i] (j = 0: anchor), bmtp.mtp_krows[i], bmtp.mtp_tail_work[i],
    // bmtp.mtp_yprime[i] = Y' of its last depth. *done = false (nothing enqueued) => caller drafts serially.
    Status encode_batch_mtp_draft(Active* const* ordered, const BatchMtpLayout& lay, const BatchMtpDraftRows& rows,
                                  bool* done) {
        *done = false;
        const uint32_t      n = rows.n;
        const LayerWeights& L = w->mtp.layer;
        if (!bmtp.v2_ready || n < kBatchMtpMinSlots || rows.k_max == 0u || rows.k_max > kMaxMtpK || !L.full) {
            return Status::Ok();
        }
        DraftPlan         dps[kBatchMtpMaxSlots]{};
        Qw4StepCtrl       ctrls[kBatchMtpMaxSlots]{};
        BatchMtpGraphDesc desc{};
        const uint32_t    bg = mc.budget_groups();
        desc.n_slots = static_cast<uint8_t>(n);
        for (uint32_t i = 0u; i < n; ++i) {
            const Active& a = *ordered[rows.slot[i]];
            dps[i]             = draft_plan(a, /*greedy=*/true, /*want_logits=*/true);
            dps[i].want_margin = false; // the batched path feeds the controllers without margins
            dps[i].flags       = static_cast<uint8_t>(dps[i].flags & ~kMtpDraftFlagMargin);
            ctrls[i]            = qw4_make_step_ctrl(lay.pos0[rows.slot[i]], 1u, bg);
            ctrls[i].page_table = a.kv->full_page_table_gpu.dev_ptr<const int32_t>();
            ctrls[i].reserved0  = static_cast<uint32_t>(a.toks.back());
            desc.slot_idx[i]    = static_cast<uint16_t>(a.state_idx);
            desc.row_count[i]   = static_cast<uint8_t>(rows.k[i]);
            desc.cur_bits[i]    = dps[i].flags;
        }
        for (uint32_t f = 0u; f < kvv.size(); ++f) {
            kvv[f] = get_full_layer_kv_views(*mgr, *ordered[rows.slot[0]]->kv, f);
        }
        const uint64_t row_bytes  = uint64_t(W) * 2u;
        const uint64_t tail_bytes = uint64_t(kQsaRatio) * kQsaDim * 2u;
        const auto     tok_view   = [&](uint32_t j, uint32_t i, uint32_t cnt) {
            return bmtp.dr_tok.view((uint64_t(j) * kBatchMtpMaxSlots + i) * 4u, uint64_t(cnt) * 4u);
        };
        auto record = [&]() -> Status {
            for (uint32_t i = 0u; i < n; ++i) {
                const Qwen4SlotState* st = ordered[rows.slot[i]]->st;
                Q4_TRY(stream->copy_d2d_async(bmtp.mtp_tail_work[i].view(),
                                              st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes),
                                              tail_bytes));
                Q4_TRY(stream->copy_d2d_async(bmtp.dr_y[1].view(uint64_t(i) * row_bytes, row_bytes), st->spec_xprev,
                                              row_bytes));
                Q4_TRY(dispatch_mtp_chain_ctrl(*stream, bmtp.draft_runner.device_ctrl(i),
                                               bmtp.dr_chain.view(uint64_t(i) * kMtpChainBlockBytes, kMtpChainBlockBytes),
                                               sc.mtp_pos.view(), tok_view(0u, i, 1u), rows.k[i], bg));
            }
            const uint32_t f = L.sub;
            for (uint32_t j = 0u; j < rows.k_max; ++j) {
                const uint32_t m = rows.rows_at[j];
                Q4_TRY(encode_mtp_fuse(m, bmtp.dr_y[(j + 1u) & 1u].view(0, uint64_t(m) * row_bytes), tok_view(j, 0u, m)));
                Q4_TRY(hc_read(L.attn_hc, 0, m, true, sc.x_in.view(), /*allow_tc=*/false));
                BatchAttnSeg segs[kBatchMtpMaxSlots]{};
                for (uint32_t i = 0u; i < m; ++i) {
                    const Active& a = *ordered[rows.slot[i]];
                    BatchAttnSeg& g = segs[i];
                    g.kv = a.kv; g.st = a.st; g.off = i; g.rows = 1u; g.pos0 = lay.pos0[rows.slot[i]] + j;
                    g.ctrl = bmtp.dr_chain.view(uint64_t(i) * kMtpChainBlockBytes).dev_ptr<const Qw4StepCtrl>() + j;
                    g.tail = bmtp.mtp_tail_work[i].view();
                    g.krow_keep = bmtp.mtp_krows[i].view(uint64_t(j) * kQsaDim * 2u, uint64_t(kQsaDim) * 2u);
                }
                Q4_TRY(encode_batch_attn(L.attn, f, segs, m, m, sc.qk.view()));
                Q4_TRY(hc_read(L.mlp_hc, 0, m, true, sc.x_in.view(), /*allow_tc=*/false));
                PassReq mp{};
                mp.rows = m; mp.mode = Mode::MtpDraft;
                Q4_TRY(encode_moe<false>(mp, L, UINT32_MAX));
                Q4_TRY(stream->copy_d2d_async(bmtp.dr_y[j & 1u].view(0, uint64_t(m) * row_bytes), sc.X.view(),
                                              uint64_t(m) * row_bytes));
                for (uint32_t i = 0u; i < m; ++i) {
                    if (rows.k[i] != j + 1u) continue; // last depth of this row: keep Y' for the deferred tail row
                    Q4_TRY(stream->copy_d2d_async(bmtp.mtp_yprime[i].view(), sc.X.view(uint64_t(i) * row_bytes),
                                                  row_bytes));
                }
                Q4_TRY(hc_read(w->mtp.mixer, 0, m, false, sc.h.view(), /*allow_tc=*/false));
                // The draft heads are single-row kernels: one launch per slot.
                for (uint32_t i = 0u; i < m; ++i) {
                    const DraftPlan& dp   = dps[i];
                    const BufferView h    = sc.h.view(uint64_t(i) * D * 2u, uint64_t(D) * 2u);
                    const BufferView next = tok_view(j + 1u, i, 1u);
                    if (dp.use_nvfp4) {
                        Q4_TRY(qw4_head_screen_draft_nvfp4(*stream, head_screen, h, next, dp.shortlist_n, BufferView{},
                                                           dp.fit_grid, dp.fused_head));
                    } else if (dp.use_screen) {
                        Q4_TRY(qw4_head_screen_candidates(*stream, head_screen, w->lm_head, h, next));
                    } else {
                        const BufferView dl = sc.draft_logits.view(0, uint64_t(V) * 4u);
                        Q4_TRY(gemv(h, w->lm_head, dl, 1, V, D, false, /*out_f32=*/true));
                        SamplingParams g;
                        Q4_TRY(st_dispatch_sample_greedy(*stream, sampler_params(dl, next, 1, g, 0, 0)));
                    }
                }
            }
            return Status::Ok();
        };
        Q4_TRY(bmtp.draft_runner.run_step(*stream, desc, ctrls, n, record, graphs_on() && mtp_chain_graph_v18_enabled()));
        *done = true;
        return Status::Ok();
    }

    void decode_batch_mtp(std::vector<Active*>& candidates) {
        std::vector<Active*> live;
        live.reserve(candidates.size());
        for (Active* ap : candidates) {
            if (ap->done) continue;
            if (cancelled(*ap)) {
                finish(*ap, FinishReason::Cancelled, {});
                continue;
            }
            live.push_back(ap);
        }
        if (live.empty()) return;
        if (live.size() == 1u) {
            decode_one(*live[0]);
            return;
        }
        if (!bmtp.ready || live.size() > kBatchMtpMaxSlots) {
            decode_batch(live);
            return;
        }
        auto fail_all = [&](const Status& st) {
            for (Active* ap : live) {
                if (!ap->done) finish(*ap, FinishReason::Error, {}, st.message);
            }
        };
        if (const Status ws = sync_async_commit(); !ws.ok()) {
            fail_all(ws);
            return;
        }

        const uint32_t B = static_cast<uint32_t>(live.size());
        const bool     v2 = r2_batch_mtp_v2_on && bmtp.v2_ready;
        const uint32_t neural_k_cap = (B == 2u) ? 5u : kBatchMtpDefaultK;
        BatchMtpSlotSpec specs[kBatchMtpMaxSlots]{};
        bool    orig_morph[kBatchMtpMaxSlots]{};
        double  orig_morph_acc[kBatchMtpMaxSlots]{};
        double  orig_neural_p[kBatchMtpMaxSlots]{};
        int32_t orig_morph_toks[kBatchMtpMaxSlots][kMaxSpecDraft]{};
        float   orig_morph_probs[kBatchMtpMaxSlots][kMaxSpecDraft]{};
        bool    probing = false; // v2: this step overrides a payoff decline to refresh the acceptance EMAs
        uint32_t v2_k[kBatchMtpMaxSlots]{};
        if (v2) {
            BatchMtpSlotInput in[kBatchMtpV2MaxSlots]{};
            static_assert(kBatchMtpV2MaxSlots == kBatchMtpMaxSlots && kBatchMtpV2MaxK <= kBatchMtpDefaultK);
            for (uint32_t i = 0u; i < B; ++i) {
                Active&        a      = *live[i];
                const uint32_t P_c    = a.kv->seq_len;
                const uint32_t room   = cfg.max_model_len > P_c + 1u ? cfg.max_model_len - P_c - 1u : 0u;
                const uint32_t budget = remaining_tokens(a);
                in[i].cap      = std::min({room, spec_k, budget > 0u ? budget - 1u : 0u});
                in[i].neural_p = neural_accept_p(a);
                if (prompt_lookup_v22_enabled() && a.state_idx < slot_lookup.size()) {
                    if (morph_query(slot_lookup[a.state_idx], in[i].cap, orig_morph_toks[i], &in[i].morph_k,
                                    &in[i].morph_expected_acc,
                                    r3_zero_alloc_planner_on ? orig_morph_probs[i] : nullptr) &&
                        r3_zero_alloc_planner_on) {
                        in[i].morph_probs = std::span<const float>(orig_morph_probs[i], in[i].morph_k);
                    }
                }
            }
            const uint32_t    bucket = Qwen4BatchDecodeRunner::bucket_of(B);
            BatchMtpDepthPlan dpl    = r3_zero_alloc_planner_on
                                           ? qwen4_plan_batch_mtp_depths_into(in, B, bucket, &bmtp.planner)
                                           : qwen4_plan_batch_mtp_depths(in, B, bucket);
            for (uint32_t i = 0u; i < B; ++i) {
                if (in[i].morph_k > 0u) {
                    slot_lookup[live[i]->state_idx].morph_cd.observe(dpl.use && dpl.from_morph[i]);
                }
            }
            probing = bmtp.probe.decide(dpl.use);
            if (probing) {
                dpl = qwen4_probe_batch_mtp_depths(in, B);
                qwen4_r2_note_batch_probe();
            }
            if (!dpl.use) {
                decode_batch(live);
                return;
            }
            for (uint32_t i = 0u; i < B; ++i) {
                v2_k[i]           = dpl.k[i];
                orig_morph[i]     = dpl.from_morph[i];
                orig_morph_acc[i] = in[i].morph_expected_acc;
            }
        }
        for (uint32_t i = 0u; i < B; ++i) {
            Active& a = *live[i];
            const uint32_t P_c    = a.kv->seq_len;
            const uint32_t room   = cfg.max_model_len > P_c + 1u ? cfg.max_model_len - P_c - 1u : 0u;
            const uint32_t budget = remaining_tokens(a);
            const uint32_t cap    = std::min({room, spec_k, budget > 0u ? budget - 1u : 0u});
            const double p_ema    = mtp_conf_depth_v19_enabled()
                                        ? double(a.confk.p_ema_q16()) / double(AdaptiveConfKTracker::kOne)
                                        : double(a.k3.p_ema_q16()) / double(AdaptiveK3Tracker::kOne);
            orig_neural_p[i] = p_ema;
            uint32_t k_want  = v2 ? v2_k[i]
                                  : (cap > 0u ? select_spec_k(a, std::min<uint32_t>(cap, neural_k_cap)) : 0u);
            if (!v2 && r1_morph_spec_on && a.state_idx < slot_lookup.size() && prompt_lookup_v22_enabled() && cap > 0u) {
                uint32_t k_m  = 0u;
                double   macc = 0.0;
                if (morph_propose_gated(a, slot_lookup[a.state_idx], cap, orig_morph_toks[i], &k_m, &macc) && k_m > 0u) {
                    orig_morph[i]     = true;
                    orig_morph_acc[i] = macc;
                    k_want            = k_m;
                }
            }
            specs[i].slot_idx = a.state_idx;
            specs[i].pos0     = P_c;
            specs[i].k_draft  = k_want;
            specs[i].gdn_cur  = a.st->gdn_cur & 1u;
            specs[i].conv_cur = a.st->conv_cur & 1u;
            specs[i].ple_cur  = a.st->ple_cur & 1u;
        }
        const BatchMtpLayout lay = plan_batch_mtp_layout(specs, B, kBatchMtpMaxTotalRows);
        if (!lay.valid) {
            decode_batch(live);
            return;
        }

        Active* ordered[kBatchMtpMaxSlots]{};
        bool    used_morph[kBatchMtpMaxSlots]{};
        BatchMtpSlotPayoff payoff_slots[kBatchMtpMaxSlots]{};
        for (uint32_t s = 0u; s < B; ++s) {
            const uint32_t oi = lay.orig_idx[s];
            ordered[s]        = live[oi];
            used_morph[s]     = orig_morph[oi];
            payoff_slots[s].k_draft            = lay.k_draft[s];
            payoff_slots[s].from_morph         = used_morph[s];
            payoff_slots[s].morph_expected_acc = orig_morph_acc[oi];
            payoff_slots[s].neural_p_ema       = orig_neural_p[oi];
        }
        if (!v2) { // v2 decided above on the same latency curve
            const BatchMtpPayoffDecision payoff =
                qwen4_evaluate_batch_mtp_payoff(payoff_slots, B, Qwen4BatchDecodeRunner::bucket_of(B));
            if (!payoff.use_batch_mtp) {
                decode_batch(live);
                return;
            }
        }

        // ---- 1. Race-free phased drafting: 1a) ALL catch-up flushes -> 1b) host MorphSpec fills -> 1c) GPU chains -
        // Ensuring every flush_mtp_catchup completes BEFORE any GPU neural MTP chain starts guarantees host writes
        // into shared pinned sc.mtp_ids / sc.mtp_pos never race with an in-flight MTP chain on another slot.
        auto*          bmtp_dtok_base = static_cast<int32_t*>(bmtp.draft_tok.host_ptr);
        const uint64_t tail_bytes     = uint64_t(kQsaRatio) * kQsaDim * 2u;
        bool           needs_catchup[kBatchMtpMaxSlots]{};
        for (uint32_t s = 0u; s < B; ++s) {
            Active&        a        = *ordered[s];
            SlotLookup&    sl       = slot_lookup[a.state_idx];
            const uint32_t P_c      = lay.pos0[s];
            const uint32_t R_s      = lay.row_count[s];
            const uint32_t cap_rows = std::min(P_c + R_s + 1u, cfg.max_model_len);
            if (const Status es = mgr->ensure_capacity(*a.kv, cap_rows); !es.ok()) {
                decode_batch(live); // nothing is staged yet; one-row steps need fewer pages and fail requests one by one
                return;
            }
            if (used_morph[s] || lay.k_draft[s] == 0u) {
                needs_catchup[s] = sl.sync.remaining_capacity() < R_s;
            } else {
                needs_catchup[s] = sl.sync.needs_catchup();
            }
        }
        const BatchMtpDraftPlan dplan = plan_batch_mtp_draft_phases(B, lay.k_draft, used_morph, needs_catchup);
        bool      any_gpu_draft = false;
        DraftPlan slot_dp_tail[kBatchMtpMaxSlots]{};
        // Draft-output buffer index per batch slot (bmtp.mtp_krows / mtp_yprime / mtp_tail_work): the slot itself on the
        // serial path, the draft row on the batched one (its graph key does not know about non-drafting slots).
        uint32_t                dbuf[kBatchMtpMaxSlots] = {0u, 1u, 2u, 3u};
        const BatchMtpDraftRows drows = plan_batch_mtp_draft_rows(B, lay.k_draft, used_morph);
        bool                    draft_tried = false, draft_batched = false;
        Clock::time_point       t_bdr0{};
        for (uint32_t op_i = 0u; op_i < dplan.count; ++op_i) {
            const BatchMtpDraftOp op  = dplan.ops[op_i];
            const uint32_t        s   = op.slot;
            Active&               a   = *ordered[s];
            SlotLookup&           sl  = slot_lookup[a.state_idx];
            const uint32_t        P_c = lay.pos0[s];
            const uint32_t        K_s = lay.k_draft[s];
            const uint32_t        R_s = lay.row_count[s];
            int32_t*              dtok_s = bmtp_dtok_base + size_t(s) * kBatchMtpDraftStride;

            if (op.kind == BatchMtpDraftOpKind::Catchup) {
                if (const Status fs = flush_mtp_catchup(a, sl); !fs.ok()) {
                    fail_all(fs);
                    return;
                }
            } else if (op.kind == BatchMtpDraftOpKind::MorphFill) {
                dtok_s[0] = a.toks.back();
                const uint32_t oi = lay.orig_idx[s];
                const uint32_t safe_k = qwen4_truncate_draft_chain(orig_morph_toks[oi], K_s, V);
                for (uint32_t j = 0u; j < safe_k; ++j) dtok_s[j + 1u] = orig_morph_toks[oi][j];
                for (uint32_t j = safe_k; j < K_s; ++j) dtok_s[j + 1u] = mc.eos_id;
            } else {
                slot_dp_tail[s] = draft_plan(a, /*greedy=*/true, /*want_logits=*/false);
                if (v2 && !draft_tried) { // the first NeuralDraft op drafts every neural slot (all catch-ups are done)
                    draft_tried = true;
                    if (r3_zero_alloc_planner_on) t_bdr0 = Clock::now();
                    if (const Status bs = encode_batch_mtp_draft(ordered, lay, drows, &draft_batched); !bs.ok()) {
                        fail_all(bs);
                        return;
                    }
                    if (draft_batched) {
                        qwen4_r2_note_batch_draft();
                        for (uint32_t i = 0u; i < drows.n; ++i) dbuf[drows.slot[i]] = i;
                        any_gpu_draft = true;
                    }
                }
                if (draft_batched) continue;
                for (uint32_t f = 0u; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *a.kv, f);
                const DraftPlan dp_rows = draft_plan(a, /*greedy=*/true, /*want_logits=*/true);
                bool chain_done = false;
                if (const Status cs = encode_mtp_chain_graph(a, K_s, P_c, a.toks.back(), dp_rows,
                                                             mtp_draft_fast_v19_enabled(), &chain_done,
                                                             /*probe_h0=*/false);
                    !cs.ok()) {
                    fail_all(cs);
                    return;
                }
                if (!chain_done) {
                    Status ds = stream->copy_d2d_async(
                        sc.mtp_tail_work.view(),
                        a.st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes), tail_bytes);
                    if (ds.ok()) {
                        if (mtp_opt.use_device_verdict()) {
                            ds = mtp_opt.prepare_chain(*stream, sc.mtp_pos.view(), sc.draft_tok.view(), K_s, P_c,
                                                       a.toks.back());
                        } else {
                            ds = stream->synchronize();
                            if (ds.ok()) {
                                auto* mpos = static_cast<int32_t*>(sc.mtp_pos.host_ptr);
                                static_cast<int32_t*>(sc.draft_tok.host_ptr)[0] = a.toks.back();
                                for (uint32_t j = 0u; j <= K_s; ++j) {
                                    for (uint32_t ax = 0u; ax < 3u; ++ax) {
                                        mpos[uint64_t(j) * 3u + ax] = static_cast<int32_t>(P_c + j);
                                    }
                                }
                            }
                        }
                    }
                    for (uint32_t j = 0u; ds.ok() && j < K_s; ++j) {
                        ds = encode_mtp_draft_step(a, j, P_c, a.req.sampling, /*want_logits=*/true, dp_rows, false);
                    }
                    if (!ds.ok()) {
                        fail_all(ds);
                        return;
                    }
                }
                // Snapshot slot s's MTP draft outputs out of shared scratch before slot s + 1 drafts.
                Status sv = stream->copy_d2d_async(bmtp.mtp_krows[s].view(0, uint64_t(K_s) * kQsaDim * 2u),
                                                   sc.mtp_krows.view(0, uint64_t(K_s) * kQsaDim * 2u),
                                                   uint64_t(K_s) * kQsaDim * 2u);
                if (sv.ok()) {
                    sv = stream->copy_d2d_async(bmtp.mtp_yprime[s].view(), sc.mtp_yprime[(K_s - 1u) & 1u].view(),
                                                uint64_t(W) * 2u);
                }
                if (sv.ok()) {
                    sv = stream->copy_d2d_async(bmtp.mtp_tail_work[s].view(), sc.mtp_tail_work.view(), tail_bytes);
                }
                if (sv.ok()) {
                    sv = stream->copy_d2d_async(
                        bmtp.draft_tok.view(uint64_t(s) * kBatchMtpDraftStride * 4u, uint64_t(R_s) * 4u),
                        sc.draft_tok.view(0, uint64_t(R_s) * 4u), uint64_t(R_s) * 4u);
                }
                if (!sv.ok()) {
                    fail_all(sv);
                    return;
                }
                any_gpu_draft = true;
            }
        }
        if (any_gpu_draft) {
            if (const Status ws = commit_wait(); !ws.ok()) {
                fail_all(ws);
                return;
            }
            if (draft_batched && r3_zero_alloc_planner_on && drows.k_max > 0u) {
                const double bd_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_bdr0).count();
                bmtp.planner.batch_draft_ema.observe(drows.k_max, bd_ms);
            }
        }
        if (draft_batched) {
            const auto* dr = static_cast<const int32_t*>(bmtp.dr_tok.host_ptr);
            for (uint32_t i = 0u; i < drows.n; ++i) {
                int32_t* dtok_s = bmtp_dtok_base + size_t(drows.slot[i]) * kBatchMtpDraftStride;
                for (uint32_t j = 0u; j <= drows.k[i]; ++j) dtok_s[j] = dr[size_t(j) * kBatchMtpMaxSlots + i];
            }
        }

        // ---- 2. Pack contiguous per-slot rows + CPU PLE gather + Qw4StepCtrl[B] -----------------------------------
        const uint32_t R_total = lay.total_rows;
        auto* ids_host = static_cast<int32_t*>(sc.ids.host_ptr);
        Qw4StepCtrl ctrls[kBatchMtpMaxSlots]{};
        for (uint32_t s = 0u; s < B; ++s) {
            Active&        a      = *ordered[s];
            const uint32_t off_s  = lay.cu_seqlens[s];
            const uint32_t R_s    = lay.row_count[s];
            const int32_t* dtok_s = bmtp_dtok_base + size_t(s) * kBatchMtpDraftStride;
            if (const Status os = mgr->open_verify(*a.kv, R_s); !os.ok()) {
                fail_all(os);
                return;
            }
            std::memcpy(ids_host + off_s, dtok_s, size_t(R_s) * sizeof(int32_t));
            if (mc.ple.present) {
                const auto t0 = Clock::now();
                const Status ps = ple_gather_rows_cpu(
                    w->ple, dtok_s, R_s, a.st->ple_ctx, mc.eos_id, ple_row_ids.data() + size_t(off_s) * kPleHeads,
                    static_cast<uint16_t*>(sc.ple_host[0].host_ptr) + size_t(off_s) * mc.ple.embed_dim);
                ple_gather_ns.fetch_add(
                    static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                    std::memory_order_relaxed);
                if (!ps.ok()) {
                    fail_all(ps);
                    return;
                }
            }
            ctrls[s] = qw4_make_step_ctrl(lay.pos0[s], R_s, mc.budget_groups());
            ctrls[s].page_table = a.kv->full_page_table_gpu.dev_ptr<const int32_t>();
            if (v2) ctrls[s].flags |= qw4_ctrl_cursor_flags(lay.gdn_cur[s], lay.conv_cur[s], lay.ple_cur[s]);
        }
        if (mc.ple.present) {
            const Status hst = stream->copy_h2d_async(sc.ple_e[0].view(), sc.ple_host[0].host_ptr,
                                                      uint64_t(R_total) * mc.ple.embed_dim * 2u);
            if (!hst.ok()) {
                fail_all(hst);
                return;
            }
        }
        for (uint32_t f = 0u; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *ordered[0]->kv, f);

        // ---- 3. ONE shared 40-layer trunk verify pass over all R_total packed rows (bounded LRU graph cache, cap 32)
        // Default routed MoE uses Mode::Verify (nvfp4_moe_exact_chunked: strictly 0-bit rows-exact vs c = 1 / c = 4
        // spec=off). Opt-in STATOR_Q4_R1_BATCH_MTP_MOE_MMA=1 routes R_total >= 8 through grouped nvfp4_moe_mma.
        const bool use_screen = head_screen.valid() && Qwen4CudaGraphRunner::head_screen_enabled() &&
                                verify_head_screen_enabled();
        const bool use_moe_mma = r1_batch_mtp_moe_mma_on && !cfg.strict_rows_exact && R_total >= nvfp4::kMmaMinRows;
        const uint8_t gflags = static_cast<uint8_t>((use_screen ? 1u : 0u) | (use_moe_mma ? 2u : 0u) |
                                                    ((multi_gemv_enabled() && nvfp4::vec16_enabled()) ? 4u : 0u));
        const BatchMtpGraphDesc gdesc =
            v2 ? make_batch_mtp_graph_desc_v2(lay, gflags) : make_batch_mtp_graph_desc(lay, gflags);
        // v2: the graph binds halves (0 = in, 1 = out) and the kernels swap them from Qw4StepCtrl::flags.
        const auto in_half = [&](uint32_t cur) { return v2 ? 0u : cur; };
        const auto cursor_flags = [&](uint32_t s) -> const uint32_t* {
            return v2 ? &bmtp.runner.device_ctrl(s)->flags : nullptr; // device address, never dereferenced here
        };

        auto record_bmtp = [&]() -> Status {
            EmbedArgs ea{};
            ea.ids = sc.ids.view(); ea.embed = w->embed; ea.x = sc.X.view(); ea.rows = R_total;
            ea.d_model = D; ea.hc_count = HC; ea.vocab = V;
            Q4_TRY(k.embed_hc_init(*stream, ea));

            const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim();
            const uint32_t qk_w = (mc.idx_heads + 1u) * 128u;
            const uint64_t cs = uint64_t(3u) * C * 2u, ss = uint64_t(Hv) * 128u * 128u * 4u;
            const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);

            for (uint32_t l = 0u; l < mc.num_layers; ++l) {
                const LayerWeights& L = w->layers[l];
                if (mc.ple.present && l == mc.ple.layer) {
                    const PleWeights& P = w->ple;
                    const uint32_t Pd = mc.ple.embed_dim;
                    Q4_TRY(gemv(sc.ple_e[0].view(), P.key, sc.ple_kp.view(), R_total, W, Pd, false, false, false));
                    Q4_TRY(gemv(sc.ple_e[0].view(), P.value, sc.ple_v.view(), R_total, D, Pd, false, false, false));
                    RmsNormArgs nq{};
                    nq.x = sc.X.view(); nq.w = P.norm_query; nq.y = sc.ple_qn.view(); nq.rows = R_total;
                    nq.n_seg = HC; nq.seg_len = D; nq.w_len = W;
                    Q4_TRY(k.rmsnorm(*stream, nq));
                    RmsNormArgs nk = nq;
                    nk.x = sc.ple_kp.view(); nk.w = P.norm_key; nk.y = sc.ple_kn.view();
                    Q4_TRY(k.rmsnorm(*stream, nk));
                    PleGateArgs ga{};
                    ga.k = sc.ple_kn.view(); ga.q = sc.ple_qn.view(); ga.v = sc.ple_v.view(); ga.g = sc.ple_g.view();
                    ga.rows = R_total; ga.hc_count = HC; ga.d_model = D;
                    Q4_TRY(k.ple_gate(*stream, ga));
                    RmsNormArgs nc = nq;
                    nc.x = sc.ple_g.view(); nc.w = P.norm_conv; nc.y = sc.ple_gn.view();
                    Q4_TRY(k.rmsnorm(*stream, nc));
                    for (uint32_t s = 0u; s < B; ++s) {
                        const uint32_t  off_s = lay.cu_seqlens[s], R_s = lay.row_count[s];
                        Qwen4SlotState* st_s  = ordered[s]->st;
                        PleConvArgs ca{};
                        ca.gn       = sc.ple_gn.view(uint64_t(off_s) * W * 2u);
                        ca.ring_in  = st_s->ple_ring[in_half(lay.ple_cur[s])];
                        ca.w        = P.conv;
                        ca.g        = sc.ple_g.view(uint64_t(off_s) * W * 2u);
                        ca.x        = sc.X.view(uint64_t(off_s) * W * 2u);
                        ca.ring_out = st_s->ple_ring[in_half(lay.ple_cur[s]) ^ 1u];
                        ca.cursor_flags = cursor_flags(s);
                        ca.cursor_mask  = kQw4CtrlFlagPleCur;
                        ca.rows     = R_s;
                        ca.channels = W;
                        Q4_TRY(k.ple_conv(*stream, ca));
                    }
                }
                Q4_TRY(hc_read(L.attn_hc, 0, R_total, true, sc.x_in.view(), /*allow_tc=*/false));
                if (!L.full) {
                    const GdnWeights& G = L.gdn;
                    Q4_TRY(encode_siblings(R_total, /*tc=*/false, /*allow_multi=*/true, /*allow_nvfp4_multi=*/true,
                                           {{&G.qkv, sc.mixed.view(), C}, {&G.z, sc.z.view(), Hv * 128u}}));
                    Q4_TRY(encode_gdn_ba(R_total, G, Hv, /*tc=*/false));
                    GdnGatesArgs gg{};
                    gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
                    gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = R_total; gg.hv = Hv;
                    Q4_TRY(k.gdn_gates(*stream, gg));
                    for (uint32_t s = 0u; s < B; ++s) {
                        const uint32_t  off_s = lay.cu_seqlens[s], R_s = lay.row_count[s];
                        Qwen4SlotState* st_s  = ordered[s]->st;
                        const BufferView tape =
                            R_s > 1u ? st_s->gdn_tape.slice(uint64_t(L.sub) * kGdnTapeRows * trb,
                                                            uint64_t(R_s - 1u) * trb)
                                     : BufferView{};
                        GdnConvArgs ca{};
                        ca.mixed     = sc.mixed.view(uint64_t(off_s) * C * 2u);
                        ca.state_in  = st_s->gdn_conv[in_half(lay.conv_cur[s])].slice(L.sub * cs, cs);
                        ca.w         = G.conv;
                        ca.y         = sc.conv_out.view(uint64_t(off_s) * C * 2u);
                        ca.state_out = st_s->gdn_conv[in_half(lay.conv_cur[s]) ^ 1u].slice(L.sub * cs, cs);
                        ca.cursor_flags = cursor_flags(s);
                        ca.cursor_mask  = kQw4CtrlFlagConvCur;
                        ca.rows      = R_s;
                        ca.channels  = C;
                        if (R_s > 1u) {
                            ca.write_tape = true; ca.tape = tape; ca.tape_row_bytes = trb;
                            ca.tape_mixed_off = gdn_tape_mixed_off(Hk, Hv);
                        }
                        Q4_TRY(k.gdn_conv(*stream, ca));

                        const BufferView S_in  = st_s->gdn_state[in_half(lay.gdn_cur[s])].slice(L.sub * ss, ss);
                        const BufferView S_out = st_s->gdn_state[in_half(lay.gdn_cur[s]) ^ 1u].slice(L.sub * ss, ss);
                        fp8row::GdnRecurrentNormArgs rn{};
                        rn.qkv = sc.conv_out.view(uint64_t(off_s) * C * 2u);
                        rn.beta = sc.beta.view(uint64_t(off_s) * Hv * 4u);
                        rn.g = sc.g.view(uint64_t(off_s) * Hv * 4u);
                        rn.state_in = S_in; rn.state_out = S_out;
                        rn.z = sc.z.view(uint64_t(off_s) * Hv * 128u * 2u);
                        rn.norm_w = G.norm;
                        rn.norm_out = sc.gnorm.view(uint64_t(off_s) * Hv * 128u * 2u);
                        rn.rows = R_s; rn.hv = Hv; rn.hk = Hk; rn.norm_eps = GatedNormArgs{}.eps;
                        rn.write_raw_out = false;
                        rn.cursor_flags = cursor_flags(s);
                        rn.cursor_mask  = kQw4CtrlFlagGdnCur;
                        if (R_s > 1u) {
                            rn.write_tape = true; rn.tape = tape; rn.tape_row_bytes = trb;
                        }
                        Status rne;
                        if (!fp8row::gdn_recurrent_norm_v21(*stream, rn, &rne)) {
                            if (!rne.ok()) return rne;
                            GdnRecurrentArgs ra{};
                            ra.qkv = rn.qkv; ra.beta = rn.beta; ra.g = rn.g; ra.state_in = S_in; ra.state_out = S_out;
                            ra.out = sc.gout.view(uint64_t(off_s) * Hv * 128u * 2u);
                            ra.rows = R_s; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
                            ra.cursor_flags = rn.cursor_flags; ra.cursor_mask = rn.cursor_mask;
                            if (R_s > 1u) {
                                ra.write_tape = true; ra.tape = tape; ra.tape_row_bytes = trb;
                            }
                            Q4_TRY(k.gdn_recurrent(*stream, ra));
                            GatedNormArgs gn{};
                            gn.x = ra.out; gn.z = rn.z; gn.w = G.norm; gn.y = rn.norm_out;
                            gn.rows = R_s; gn.heads = Hv; gn.dim = 128u;
                            Q4_TRY(k.rmsnorm_gated(*stream, gn));
                        }
                    }
                    Q4_TRY(out_proj<false>(sc.gnorm.view(), G.out, R_total, Hv * 128u, /*allow_tc=*/false, false, false));
                } else {
                    const uint32_t     f     = L.sub;
                    const AttnWeights& A     = L.attn;
                    const BufferView   qkbuf = bmtp.qk_keep.view(uint64_t(f) * kBatchMtpMaxTotalRows * qk_w * 2u);
                    BatchAttnSeg segs[kBatchMtpMaxSlots]{};
                    for (uint32_t s = 0u; s < B; ++s) {
                        BatchAttnSeg& g = segs[s];
                        g.kv = ordered[s]->kv; g.st = ordered[s]->st; g.ctrl = bmtp.runner.device_ctrl(s);
                        g.off = lay.cu_seqlens[s]; g.rows = lay.row_count[s]; g.pos0 = lay.pos0[s];
                        g.tail = g.st->qsa_tail.slice(f * tail_bytes, tail_bytes);
                    }
                    Q4_TRY(encode_batch_attn(A, f, segs, B, R_total, qkbuf));
                }
                Q4_TRY(hc_read(L.mlp_hc, 0, R_total, true, sc.x_in.view(), /*allow_tc=*/false));
                PassReq mp{};
                mp.rows = R_total;
                mp.mode = (L.moe.experts.is_nvfp4 && use_moe_mma) ? Mode::BatchDecode : Mode::Verify;
                Q4_TRY(encode_moe<false>(mp, L, l));
            }
            Q4_TRY(hc_read(w->mixer, 0, R_total, false, sc.h.view(), /*allow_tc=*/false));
            if (use_screen) {
                return qw4_head_screen_batch(*stream, head_screen, verify_ctrl(R_total), w->lm_head, sc.h.view(),
                                             R_total, sc.mb_tok.view());
            }
            Q4_TRY(gemv(sc.h.view(), w->lm_head, sc.logits.view(), R_total, V, D, false, /*out_f32=*/true, false));
            SamplingParams g;
            const SamplerDispatchParams q = sampler_params(sc.logits.view(), sc.mb_tok.view(), R_total, g, 0, 0);
            return st_dispatch_sample_greedy(*stream, q);
        };

        const auto tg = Clock::now();
        if (const Status rs = bmtp.runner.run_step(*stream, gdesc, ctrls, B, record_bmtp, /*allow_graphs=*/graphs_on());
            !rs.ok()) {
            fail_all(rs);
            return;
        }
        qwen4_r1_note_batch_mtp_step();
        if (const Status ws = commit_wait(); !ws.ok()) {
            fail_all(ws);
            return;
        }
        const double ver_sec = std::chrono::duration<double>(Clock::now() - tg).count();
        if (r3_zero_alloc_planner_on) {
            bmtp.planner.verify_curve.observe(B, R_total, ver_sec * 1000.0);
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.gpu_step_seconds_sum += ver_sec;
            metrics.gpu_step_count += 1;
        }

        // ---- 4. Independent per-slot verification & trunk commit (reads sc.X BEFORE deferred MTP tail rows) --------
        const auto* mb = static_cast<const int32_t*>(sc.mb_tok.host_ptr);
        uint32_t accepted_s[kBatchMtpMaxSlots]{};
        uint32_t n_commit_s[kBatchMtpMaxSlots]{};
        int32_t  emitted_s[kBatchMtpMaxSlots][kRowsPerStepMax]{};
        const uint64_t row_bytes = uint64_t(W) * 2u;

        for (uint32_t s = 0u; s < B; ++s) {
            Active&         a      = *ordered[s];
            Qwen4SlotState* st     = a.st;
            SlotLookup&     sl     = slot_lookup[a.state_idx];
            const uint32_t  off_s  = lay.cu_seqlens[s];
            const uint32_t  K_s    = lay.k_draft[s];
            const uint32_t  R_s    = lay.row_count[s];
            const uint32_t  P_c    = lay.pos0[s];
            const int32_t*  dtok_s = bmtp_dtok_base + size_t(s) * kBatchMtpDraftStride;

            n_commit_s[s] = batch_mtp_verify_slot_chain(dtok_s, mb + off_s, K_s, &accepted_s[s], emitted_s[s]);
            const uint32_t nc = n_commit_s[s];
            if ((used_morph[s] || K_s == 0u) && st->spec_xprev.valid() && sl.sync.can_use_mtp()) {
                const uint32_t xp_cap = sl.sync.capacity();
                const uint32_t slot0  = sl.sync.xprev_slot(P_c);
                Status cs = stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot0) * row_bytes), st->spec_xprev,
                                                   row_bytes);
                if (cs.ok() && nc > 1u) {
                    const uint32_t tail_n = nc - 1u;
                    const uint32_t slot1  = sl.sync.xprev_slot(P_c + 1u);
                    const uint32_t c1     = std::min<uint32_t>(tail_n, xp_cap - slot1);
                    cs = stream->copy_d2d_async(sl.xprev_ring.view(uint64_t(slot1) * row_bytes),
                                                sc.X.view(uint64_t(off_s) * row_bytes), uint64_t(c1) * row_bytes);
                    if (cs.ok() && c1 < tail_n) {
                        cs = stream->copy_d2d_async(sl.xprev_ring.view(),
                                                    sc.X.view(uint64_t(off_s + c1) * row_bytes),
                                                    uint64_t(tail_n - c1) * row_bytes);
                    }
                }
                if (!cs.ok()) {
                    fail_all(cs);
                    return;
                }
                (void)sl.sync.record_committed_tokens(P_c, dtok_s, nc);
            }
            if (st->spec_xprev.valid()) {
                if (const Status xs = stream->copy_d2d_async(
                        st->spec_xprev, sc.X.view(uint64_t(off_s + nc - 1u) * row_bytes), row_bytes);
                    !xs.ok()) {
                    fail_all(xs);
                    return;
                }
            }
            if (const Status cs = commit_batch_mtp_trunk_slot(a.kv, st, off_s, R_s, nc, P_c, dtok_s); !cs.ok()) {
                fail_all(cs);
                return;
            }
            const uint32_t n_out   = delivered_tokens(a, emitted_s[s], nc);
            const uint32_t acc_out = host_sampling::delivered_accepts(accepted_s[s], n_out);
            sl.drafter.append_tokens(emitted_s[s], n_out);
            morph_observe_greedy(sl, dtok_s + 1, K_s, mb + off_s, n_out < nc ? n_out : R_s, acc_out, emitted_s[s], n_out,
                                 used_morph[s]);
            if (K_s > 0u) {
                if (!used_morph[s]) {
                    if (mtp_adapt_k3_v18_enabled()) a.k3.observe(accepted_s[s], K_s);
                    a.confk.observe(accepted_s[s], K_s, 0u, /*margin_valid=*/false);
                    a.mtp_steps += 1;
                    if (accepted_s[s] < K_s) a.shortlist_guard.observe_miss(emitted_s[s][accepted_s[s]]);
                } else {
                    g_v22_prompt_lookup_steps.fetch_add(1u, std::memory_order_relaxed);
                }
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    metrics.spec_draft_tokens_total += K_s;
                    metrics.spec_accepted_total += acc_out;
                    metrics.spec_drafts_total += 1;
                }
                a.m.spec_proposed += K_s;
                a.m.spec_accepted += acc_out;
                a.m.spec_steps += 1;
            }
        }

        if (probing) {
            uint32_t acc = 0u, prop = 0u;
            for (uint32_t s = 0u; s < B; ++s) {
                acc += accepted_s[s];
                prop += lay.k_draft[s];
            }
            bmtp.probe.observe_probe(acc, prop);
        }

        // ---- 5. Per-slot MTP QSA tail commit & deferred K_s KV-completion row (safe: all spec_xprev already saved) -
        for (uint32_t s = 0u; s < B; ++s) {
            if (used_morph[s] || lay.k_draft[s] == 0u) continue;
            Active&         a   = *ordered[s];
            Qwen4SlotState* st  = a.st;
            SlotLookup&     sl  = slot_lookup[a.state_idx];
            const uint32_t  K_s = lay.k_draft[s];
            const uint32_t  P_c = lay.pos0[s];
            const uint32_t  nc  = n_commit_s[s];
            Status ms = Status::Ok();
            if (accepted_s[s] == K_s) {
                ms = stream->copy_d2d_async(sc.mtp_yprime[(K_s - 1u) & 1u].view(), bmtp.mtp_yprime[dbuf[s]].view(),
                                            uint64_t(W) * 2u);
                if (ms.ok()) ms = stream->copy_d2d_async(sc.mtp_tail_work.view(), bmtp.mtp_tail_work[dbuf[s]].view(), tail_bytes);
                if (ms.ok()) {
                    ms = stream->copy_d2d_async(sc.mtp_krows.view(0, uint64_t(K_s) * kQsaDim * 2u),
                                                bmtp.mtp_krows[dbuf[s]].view(0, uint64_t(K_s) * kQsaDim * 2u),
                                                uint64_t(K_s) * kQsaDim * 2u);
                }
                if (ms.ok()) ms = dispatch_mtp_write_pos(*stream, sc.mtp_pos.view(), K_s, P_c);
                if (ms.ok()) {
                    ms = stream->copy_d2d_async(
                        sc.draft_tok.view(uint64_t(K_s) * 4u, 4u),
                        bmtp.draft_tok.view(uint64_t(s * kBatchMtpDraftStride + K_s) * 4u, 4u), 4u);
                }
                if (ms.ok()) {
                    ms = encode_mtp_draft_step(a, K_s, P_c, a.req.sampling, /*want_logits=*/false, slot_dp_tail[s]);
                }
                if (ms.ok()) {
                    QsaTailCommitArgs mt{};
                    mt.k_rows   = sc.mtp_krows.view();
                    mt.tail     = st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes);
                    mt.pos0     = P_c;
                    mt.accepted = nc;
                    mt.k_stride = kQsaDim;
                    ms = k.qsa_tail_commit(*stream, mt);
                }
            } else {
                QsaTailCommitArgs mt{};
                mt.k_rows   = bmtp.mtp_krows[dbuf[s]].view();
                mt.tail     = st->qsa_tail.slice(uint64_t(mc.num_full()) * tail_bytes, tail_bytes);
                mt.pos0     = P_c;
                mt.accepted = nc;
                mt.k_stride = kQsaDim;
                ms = k.qsa_tail_commit(*stream, mt);
            }
            if (!ms.ok()) {
                fail_all(ms);
                return;
            }
            if (sl.sync.can_use_mtp()) (void)sl.sync.record_mtp_synced_step(P_c, nc);
        }
        if (async_commit_enabled()) {
            async_commit_inflight = true;
            async_tail_inflight   = true;
        } else if (const Status cw = commit_wait(); !cw.ok()) {
            fail_all(cw);
            return;
        }

        // ---- 6. Emit verified tokens per slot ---------------------------------------------------------------------
        for (uint32_t s = 0u; s < B; ++s) {
            Active& a = *ordered[s];
            for (uint32_t i = 0u; i < n_commit_s[s]; ++i) {
                if (emit(a, emitted_s[s][i])) break;
            }
        }
    }

    // =========================================================================================================
    // Synchronous (exec_mu held) prompt_logprobs / debug_forward bodies: rank 0 runs them for the caller, rank 1 for
    // the matching kPromptLogprobs command (out == nullptr / a discarded result), with the same sequence id.
    // =========================================================================================================
    Status prompt_logprobs_body(uint32_t seq, const std::vector<int32_t>& ids, uint32_t top_k, PromptLogprobsResult* out) {
        Q4_TRY(qwen4_validate_token_ids(ids, V, cfg.max_model_len, "qwen4"));
        const uint32_t P = static_cast<uint32_t>(ids.size());
        SequenceKVState* kv = nullptr;
        Qwen4SlotState* st = nullptr;
        uint32_t idx = 0;
        Q4_TRY(acquire(seq, &kv, &st, &idx));
        if (out != nullptr) {
            out->prompt_token_ids = ids;
            out->rows.assign(P, {});
        }
        Status s = prefill(kv, st, ids.data(), P, 0, /*capture=*/false, /*all_rows=*/true, false, nullptr, 0, nullptr,
                           [&](uint32_t row0, uint32_t n, const float* logits) {
                               if (out == nullptr) return;
                               for (uint32_t r = 0; r < n; ++r) {
                                   const uint32_t j = row0 + r + 1u; // logits of row t predict token t + 1
                                   if (j < P) out->rows[j] = logprob_row(logits + size_t(r) * V, V, top_k, ids[j]);
                               }
                           });
        if (stream) (void)commit_wait();
        release(seq, kv, idx);
        return s;
    }

    Status debug_forward_body(uint32_t seq, const std::vector<int32_t>& ids, const DebugForwardOptions& o,
                              DebugForwardResult* out) {
        *out = DebugForwardResult{};
        Q4_TRY(qwen4_validate_token_ids(ids, V, cfg.max_model_len, "qwen4 debug_forward"));
        const uint32_t P = static_cast<uint32_t>(ids.size());
        SequenceKVState* kv = nullptr;
        Qwen4SlotState* st = nullptr;
        uint32_t idx = 0;
        Q4_TRY(acquire(seq, &kv, &st, &idx));
        Status s = Status::Ok();
        PrefixMatch m;
        if (o.use_prefix_cache) s = lookup(kv, ids.data(), P, &m);
        if (s.ok()) {
            out->cached_tokens = m.matched_tokens;
            out->first_row = m.matched_tokens;
            out->from_ram = m.from_ram;
            out->from_ssd = m.from_ssd;
            if (o.collect_layers) out->layer_x.assign(mc.num_layers, {});
            if (o.collect_decisions) {
                out->qsa_count.assign(mc.num_full(), {});
                out->qsa_sel.assign(mc.num_full(), {});
                out->router_ids.assign(mc.num_layers, {});
            }
            int32_t tok = 0;
            const bool all = o.all_logits || o.collect_layers;
            s = prefill(kv, st, ids.data(), P, m.matched_tokens, o.use_prefix_cache, all, o.collect_layers, nullptr, 0,
                        &tok,
                        [&](uint32_t, uint32_t n, const float* logits) {
                            out->logits.insert(out->logits.end(), logits, logits + size_t(n) * V);
                        },
                        &out->layer_x, &out->final_h, o.collect_decisions ? out : nullptr);
            if (s.ok() && !all) {
                const float* l = static_cast<const float*>(sc.logits.host_ptr);
                out->logits.assign(l, l + V);
            }
            if (s.ok()) out->gen_tokens.push_back(tok);
            for (uint32_t g = 0; s.ok() && g < o.greedy_tokens; ++g) {
                PassReq p{};
                p.kv = kv; p.st = st; p.ids = &out->gen_tokens.back(); p.pos0 = kv->seq_len; p.rows = 1; p.mode = Mode::Decode;
                int32_t nt = 0;
                s = pass_and_pick(p, nullptr, 0, &nt);
                if (!s.ok()) break;
                const float* l = static_cast<const float*>(sc.logits.host_ptr);
                out->gen_logits.insert(out->gen_logits.end(), l, l + V);
                out->gen_tokens.push_back(nt);
            }
            if (s.ok() && o.verify_rows >= 2 && o.verify_rows <= kRowsPerStepMax) {
                // G0 rows-exact hook: R-row strict verify from the committed state (it commits nothing), then the same ids
                // as R sequential R = 1 decode steps; row t of the verify logits must equal decode step t bit for bit.
                const uint32_t Rv = o.verify_rows;
                out->verify_ids.assign(Rv, out->gen_tokens.back());
                for (uint32_t t = 1; t < Rv; ++t) {
                    out->verify_ids[t] =
                        static_cast<int32_t>((uint64_t(t) * 2654435761ULL + P) % std::max<uint32_t>(1u, mc.eos_id));
                }
                const uint32_t pos0 = kv->seq_len;
                s = mgr->open_verify(*kv, Rv);
                if (s.ok()) {
                    for (uint32_t f = 0; f < kvv.size(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *kv, f);
                    PassReq vp{};
                    vp.kv = kv; vp.st = st; vp.ids = out->verify_ids.data(); vp.pos0 = pos0; vp.rows = Rv;
                    vp.mode = Mode::Verify; vp.head = Head::Logits;
                    s = run_pass(vp, nullptr, 0, nullptr);
                }
                if (s.ok()) {
                    const float* l = static_cast<const float*>(sc.logits.host_ptr);
                    out->verify_logits.assign(l, l + size_t(Rv) * V);
                    mgr->truncate(*kv, pos0);
                    kv->seq_len = pos0;
                }
                for (uint32_t t = 0; s.ok() && t < Rv; ++t) {
                    PassReq dp{};
                    dp.kv = kv; dp.st = st; dp.ids = &out->verify_ids[t]; dp.pos0 = kv->seq_len; dp.rows = 1;
                    dp.mode = Mode::Decode;
                    int32_t nt = 0;
                    s = pass_and_pick(dp, nullptr, 0, &nt);
                    if (!s.ok()) break;
                    const float* l = static_cast<const float*>(sc.logits.host_ptr);
                    out->decode_logits.insert(out->decode_logits.end(), l, l + V);
                }
            }
        }
        if (stream) (void)commit_wait();
        release(seq, kv, idx);
        return s;
    }

    // =========================================================================================================
    // v23 TP = 2 lockstep: rank 0 side (every call under exec_mu)
    // =========================================================================================================
    // Broadcasts `cmd` (sequence + checksum sealed) and, when non-empty, `payload` right after it. A failure marks the
    // channel dead: nothing more is sent (rank 1 times out / sees the peer leave and stops being ready).
    // Token arrays of ANY length (prompts, prefill chunks up to kMaxPassRows, prompt_logprobs / debug ids) only ever
    // travel in `payload` (one control-plane broadcast of exactly payload.size() bytes, announced in cmd.tokens[0]);
    // TpStepCommand::tokens[] carries at most 3 x kMaxBatchDecode == 48 <= kTpMaxCmdTokens scalars (static_asserted).
    Status tp_send(TpStepCommand& cmd, const std::vector<uint8_t>& payload = {}) {
        if (tp_dead.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::IoError, "qwen4 tp: lockstep channel to rank 1 is down");
        }
        if (cmd.n_tokens > kTpMaxCmdTokens ||
            (!payload.empty() && (cmd.n_tokens < 1u || payload.size() > size_t(std::numeric_limits<int32_t>::max()) ||
                                  cmd.tokens[0] != static_cast<int32_t>(payload.size())))) {
            // Rejected before anything is sent: the channel stays in sync.
            return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: malformed command / payload size");
        }
        cmd.seq = tp_seq + 1u;
        Status st = broadcast_step_command(*comm, cmd, nullptr);
        if (st.ok() && !payload.empty()) st = comm->broadcast_bytes(const_cast<uint8_t*>(payload.data()), payload.size());
        if (!st.ok()) {
            tp_dead.store(true, std::memory_order_release);
            std::fprintf(stderr, "[qwen4 tp] rank 0: lockstep broadcast failed: %s\n", st.message.c_str());
            return st;
        }
        tp_seq = cmd.seq;
        return Status::Ok();
    }

    // End of create() on both ranks: exchange a fingerprint of everything that shapes the command stream (bundle,
    // scheduler knobs, slot count, KV pages) through one GPU all-gather, so mismatched ranks fail fast and identically
    // instead of desynchronising later. Preceded by a host barrier: the peer is done with its load-time allocations.
    Status tp_check_peer() {
        constexpr uint32_t kN = 17;
        uint32_t fp32 = 0;
        std::memcpy(&fp32, w->model_fp().data(), sizeof(fp32));
        // v24: the sharded HeadScreen / NVFP4 draft head state selects per-head collectives (mode-A top-1 vs draft
        // top-2 records), so it must agree across ranks (built from rank-symmetric inputs; checked here, not assumed).
        // R1: bit 2 = MorphVocabTable loaded (ensures MorphSpec vocab symmetry across ranks).
        const uint32_t hs_state =
            (head_screen.valid() ? 1u : 0u) | (head_screen.draft_valid() ? 2u : 0u) | (morph_vocab ? 4u : 0u);
        // Bits 0..2 = mode (mtp 1, dflash 2, solospec 4). SoloSpec geometry is folded into the disjoint upper bits so
        // mismatched --solospec-* flags across ranks fail fast: block [3,9) tree [9,15) experts [15,23) carry-k [23,28)
        // litetree 28, one-pass 29 (each field masked to its width; zero when SoloSpec is off).
        uint32_t spec_bits = (mtp_on ? 1u : 0u) | (dflash_on ? 2u : 0u) | (solospec_on ? 4u : 0u);
        // Wave 12: bit 30 = MTP recovery (the catch-up replays must run on both ranks or on neither).
        spec_bits |= mtp_recover_on ? (1u << 30) : 0u;
        // Round 1: bit 31 = MorphSpecDrafter bypass (both ranks run identical MorphSpec state when mtp_on).
        spec_bits |= r1_morph_spec_on ? (1u << 31) : 0u;
        if (solospec_on) {
            spec_bits |= (cfg.spec.solospec_block_size & 0x3Fu) << 3;
            spec_bits |= (cfg.spec.solospec_tree_nodes & 0x3Fu) << 9;
            spec_bits |= (cfg.spec.solospec_draft_experts & 0xFFu) << 15;
            spec_bits |= (cfg.spec.solospec_carry_top_k & 0x1Fu) << 23;
            spec_bits |= (cfg.spec.solospec_use_litetree ? 1u : 0u) << 28;
            spec_bits |= (cfg.spec.solospec_one_pass ? 1u : 0u) << 29;
        }
        // "kv pages" must stay LAST (the only entry that may differ, see below).
        const uint32_t mine[kN] = {kTpReqMagic,         V,         D,
                                   mc_global.num_layers, HC,        mc_global.num_full(),
                                   mc_global.num_gdn(),  spec_bits, spec_k,
                                   R,                    pt,        cfg.max_model_len,
                                   static_cast<uint32_t>(states.size()), info.weight_tier, fp32,
                                   hs_state,             mgr->pages_total()};
        static_assert(sizeof(mine) <= uint64_t(kTpHeadRows) * 8u, "fingerprint fits the top-1 record scratch");
        uint32_t both[2 * kN] = {};
        Q4_TRY(stream->copy_h2d_async(sc.tp_pk.view(), mine, sizeof(mine)));
        Q4_TRY(stream->synchronize());
        Q4_TRY(comm->barrier());
        Q4_TRY(comm->all_gather_bf16(sc.tp_pk.view(0, sizeof(mine)), sc.tp_pg.view(0, sizeof(both)), sizeof(mine) / 2u,
                                     *stream));
        Q4_TRY(stream->copy_d2h_async(both, sc.tp_pg.view(), sizeof(both)));
        Q4_TRY(stream->synchronize());
        static const char* const kNames[kN] = {"magic", "vocab", "hidden", "layers", "hc", "full layers", "gdn layers",
                                               "spec mode", "spec k", "pass rows", "page tokens", "max_model_len",
                                               "slots", "weight tier", "model fingerprint",
                                               "v24 head screen state", "kv pages"};
        for (uint32_t i = 0; i < kN; ++i) {
            if (both[i] == both[kN + i]) continue;
            if (i == kN - 1u) {
                // KV pages follow free device memory at startup: a mismatch only matters near pool exhaustion.
                std::fprintf(stderr, "[qwen4 tp] warning: kv pages differ across ranks (%u vs %u)\n", both[i], both[kN + i]);
                continue;
            }
            return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4 tp: ranks disagree on ") + kNames[i] +
                                                               " (" + std::to_string(both[i]) + " vs " +
                                                               std::to_string(both[kN + i]) + ")");
        }
        return Status::Ok();
    }

    // Idle keepalive (rank 0, nothing to do for kTpHeartbeat).
    void tp_heartbeat() {
        if (!tp_leader() || tp_dead.load(std::memory_order_acquire)) return;
        TpStepCommand cmd = make_step_command(TpCmdKind::kNone, 0, 0, 0, nullptr, 0);
        (void)tp_send(cmd);
    }

    // Top-level decode_one of the worker loop (rank 0 tells rank 1 first; internal decode_one calls never broadcast).
    void decode_one_top(Active& a) {
        if (a.done) return;
        if (dflash_on) {
            const bool cxl = tp_leader() ? cancel_flag_set(a) : cancelled(a);
            if (tp_leader()) a.tp_cancel = cxl;
            const bool pick_mtp =
                dual_drafter_on && a.dual_drafter.select() == Qwen4DrafterArm::Mtp && mtp_spec_eligible(a);
            const bool can_df = !cxl && !pick_mtp && dflash_spec_eligible(a) && remaining_tokens(a) >= 2u &&
                                cfg.max_model_len > a.kv->seq_len + 2u;
            if (can_df) {
                const uint32_t P_c    = a.kv->seq_len;
                const int32_t  anchor = a.toks.back();
                const uint32_t room   = cfg.max_model_len > P_c + 1u ? cfg.max_model_len - P_c - 1u : 0u;
                const uint32_t budget = remaining_tokens(a);
                const uint32_t cap    = std::min({room, spec_k, budget > 0u ? budget - 1u : 0u});
                if (cap > 0u) {
                    const bool greedy = a.req.sampling.temperature <= 0.0f && a.req.sampling.logit_bias.empty();
                    Qwen4DFlashProposal sprop{};
                    const bool use_suffix = greedy && cfg.spec.dflash_suffix_bypass && !dflash_suffix_disabled() &&
                                            dflash_leader() && dflash->try_suffix_propose(a.toks, cap, &sprop) &&
                                            sprop.k > 0u;
                    if (use_suffix) {
                        uint32_t k_suf = std::min(sprop.k, cap);
                        // v25: round DOWN (only sprop.k tokens are valid) to the verify buckets so a suffix match never
                        // captures a one-off R graph: {1, 2, 3, 5, 7} (reward-k) or the legacy {3, 7}. Rollbacks:
                        // REWARD_K=1 (legacy buckets), ADAPTIVE_K=1 (no rounding).
                        if (!dflash_adaptive_k_disabled()) {
                            k_suf = !dflash_reward_k_disabled()
                                        ? dflash_detail::dflash_bucket_5tier_down(k_suf)
                                        : (k_suf >= 3u ? (k_suf >= 7u ? 7u : 3u) : k_suf);
                        }
                        const uint32_t r_suf = k_suf + 1u;
                        if (tp_leader()) {
                            int32_t toks[kRowsPerStepMax]{};
                            toks[0] = anchor;
                            for (uint32_t i = 0; i < k_suf; ++i) toks[i + 1u] = sprop.ids[i];
                            TpStepCommand cmd = make_step_command(TpCmdKind::kStepVerify, 0, a.seq_id, P_c, toks,
                                                                  r_suf, k_suf, r_suf);
                            cmd.flags = (a.tp_cancel ? kTpFlagCancel : 0u) | kTpFlagDFlashSuffix;
                            const Status ts = tp_send(cmd);
                            if (!ts.ok()) {
                                finish(a, FinishReason::Error, {}, ts.message);
                                return;
                            }
                        }
                        std::vector<int32_t> out;
                        const Status st = dflash_verify_and_commit(a, sprop.ids, k_suf, /*from_suffix=*/true, &out);
                        if (!st.ok()) {
                            finish(a, FinishReason::Error, {}, st.message);
                            return;
                        }
                        for (int32_t t : out) {
                            if (emit(a, t)) return;
                        }
                        return;
                    }
                    uint32_t k_req = std::min(cap, spec_k);
                    if (dflash_leader() && dflash->config().block_size >= 2u) {
                        k_req = std::min(k_req, dflash->config().block_size - 1u);
                    }
                    // v25 Spark adaptive k (rank 0 decides; rank 1 follows cmd.k_draft). Rollback
                    // STATOR_NO_V25_DFLASH_ADAPTIVE_K=1 or a fixed selector cut keeps the fixed k_req above. With the
                    // reward-optimal k (default) k_req is NOT demoted before drafting: the block + head graphs always run
                    // at the full k_req (zero probe stutter) and dflash_gpu_draft_and_verify trims the verify depth to
                    // {1, 2, 3, 5, 7}. STATOR_NO_V25_DFLASH_REWARD_K=1 restores the {3, 7} probe controller here.
                    if (k_req > 0u && dflash_leader() && cfg.spec.adaptive_cut && !dflash_adaptive_k_disabled() &&
                        dflash_reward_k_disabled()) {
                        k_req = dflash_adapt_pick_k(&a.df_adapt, k_req);
                    }
                    if (k_req > 0u) {
                        if (tp_leader()) {
                            const int32_t t0[1] = {anchor};
                            TpStepCommand cmd = make_step_command(TpCmdKind::kStepDraft, 0, a.seq_id, P_c, t0, 1u,
                                                                  k_req, k_req);
                            cmd.flags = (a.tp_cancel ? kTpFlagCancel : 0u) | (a.mtp_eligible ? kTpFlagMtpElig : 0u) |
                                        (spec_rt.load(std::memory_order_relaxed) ? kTpFlagSpecRt : 0u);
                            const Status ts = tp_send(cmd);
                            if (!ts.ok()) {
                                finish(a, FinishReason::Error, {}, ts.message);
                                return;
                            }
                        }
                        std::vector<int32_t> out;
                        const auto t_df0 = Clock::now();
                        const Status st = dflash_gpu_draft_and_verify(a, k_req, &out);
                        if (!st.ok()) {
                            finish(a, FinishReason::Error, {}, st.message);
                            return;
                        }
                        if (dual_drafter_on) {
                            a.dual_drafter.observe(Qwen4DrafterArm::DFlash, static_cast<uint32_t>(out.size()),
                                                   ms_since(t_df0));
                        }
                        for (int32_t t : out) {
                            if (emit(a, t)) return;
                        }
                        return;
                    }
                }
            }
        }
        const uint32_t gen_before = a.gen;
        const bool     will_mtp =
            dual_drafter_on && a.kv != nullptr && mtp_spec_eligible(a) && remaining_tokens(a) >= 2u &&
            cfg.max_model_len > a.kv->seq_len + 2u;
        const auto t_mtp0 = Clock::now();
        if (tp_leader()) {
            a.tp_cancel = cancel_flag_set(a);
            const int32_t t[3] = {static_cast<int32_t>(a.seq_id), a.toks.empty() ? -1 : a.toks.back(),
                                  static_cast<int32_t>(a.kv != nullptr ? a.kv->seq_len : 0u)};
            TpStepCommand cmd = make_step_command(TpCmdKind::kStepDecode, 0, a.seq_id, 0, t, 3u, kTpDecodeOne, 3u);
            cmd.flags = (a.tp_cancel ? kTpFlagCancel : 0u) | (a.mtp_eligible ? kTpFlagMtpElig : 0u) |
                        (spec_rt.load(std::memory_order_relaxed) ? kTpFlagSpecRt : 0u);
            const Status ts = tp_send(cmd);
            if (!ts.ok()) {
                finish(a, FinishReason::Error, {}, ts.message);
                return;
            }
        }
        decode_one(a);
        if (will_mtp && a.gen > gen_before) {
            a.dual_drafter.observe(Qwen4DrafterArm::Mtp, a.gen - gen_before, ms_since(t_mtp0));
        }
    }

    // Top-level decode_batch of the worker loop.
    void decode_batch_top(std::vector<Active*>& cands) {
        if (tp_leader()) {
            std::vector<Active*> live;
            for (Active* ap : cands) {
                if (!ap->done) live.push_back(ap);
            }
            cands.swap(live);
            if (cands.empty()) return;
            TpStepCommand cmd = make_step_command(TpCmdKind::kStepDecode, 0, 0,
                                                  spec_rt.load(std::memory_order_relaxed) ? 1u : 0u, nullptr, 0,
                                                  kTpDecodeBatch, static_cast<uint32_t>(cands.size()));
            for (uint32_t i = 0; i < cands.size(); ++i) {
                Active& a = *cands[i];
                a.tp_cancel = cancel_flag_set(a);
                cmd.tokens[i] = static_cast<int32_t>(a.seq_id);
                cmd.tokens[kMaxBatchDecode + i] = a.toks.empty() ? -1 : a.toks.back();
                cmd.tokens[2u * kMaxBatchDecode + i] = static_cast<int32_t>(a.kv != nullptr ? a.kv->seq_len : 0u);
                cmd.flags |= (a.tp_cancel ? (1u << i) : 0u) | (a.mtp_eligible ? (1u << (16u + i)) : 0u);
            }
            cmd.n_tokens = 3u * kMaxBatchDecode;
            const Status ts = tp_send(cmd);
            if (!ts.ok()) {
                for (Active* ap : cands) {
                    if (!ap->done) finish(*ap, FinishReason::Error, {}, ts.message);
                }
                return;
            }
        }
        decode_batch(cands);
    }

    // Rank 0 stop(): drain, then tell rank 1 to leave (idempotent; nothing may follow Shutdown).
    void tp_shutdown() {
        if (!tp_leader() || !tp_created || comm == nullptr) return; // a failed create() never joined the group
        std::lock_guard<std::mutex> ex(exec_mu);
        if (tp_shutdown_sent) return;
        tp_shutdown_sent = true;
        if (tp_dead.load(std::memory_order_acquire)) return;
        if (stream) (void)commit_wait(); // every collective of the last step completed (both ranks issued them)
        TpStepCommand cmd = make_step_command(TpCmdKind::kShutdown, 0, 0, 0, nullptr, 0);
        (void)tp_send(cmd);
        tp_dead.store(true, std::memory_order_release);
    }

    // =========================================================================================================
    // v23 TP = 2 lockstep: rank 1 side (follower thread)
    // =========================================================================================================
    Active* tp_find_mirror(uint32_t seq_id) {
        for (Active& a : tp_mirror) {
            if (a.seq_id == seq_id) return &a;
        }
        return nullptr;
    }

    Status tp_recv_payload(int32_t bytes, std::vector<uint8_t>* out) {
        if (bytes <= 0) return Status::Err(ErrorCode::FormatError, "qwen4 tp: empty command payload");
        out->assign(static_cast<size_t>(bytes), 0u);
        return comm->broadcast_bytes(out->data(), out->size());
    }

    static Status tp_desync(const std::string& what) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: rank 1 out of lockstep: " + what);
    }

    // Executes one command (exec_mu held). Any error means the ranks can no longer be kept in lockstep.
    Status tp_execute(const TpStepCommand& cmd) {
        const TpCmdKind kind = static_cast<TpCmdKind>(cmd.cmd_kind);
        if (kind == TpCmdKind::kStepPrefill) {
            Active* a = tp_find_mirror(cmd.slot_id);
            if ((cmd.flags & kTpFlagFirst) != 0u) {
                if (a != nullptr) return tp_desync("request announced twice");
                std::vector<uint8_t> payload;
                Q4_TRY(tp_recv_payload(cmd.n_tokens >= 1u ? cmd.tokens[0] : 0, &payload));
                Active m;
                uint64_t seed = 0;
                Q4_TRY(tp_unpack_request(payload, &m.req, &seed));
                m.t0 = Clock::now();
                m.prompt_len = static_cast<uint32_t>(m.req.prompt_tokens.size());
                m.m.prompt_tokens = m.prompt_len;
                m.shortlist_guard.reset(draft_shortlist_size(), V, kDraftShortlistTailRows);
                m.seed = seed;
                m.seq_id = cmd.slot_id;
                m.prefilling = true;
                m.tp_announced = true;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    metrics.requests_running += 1;
                    metrics.prompt_tokens_total += m.prompt_len;
                }
                tp_mirror.push_back(std::move(m));
                a = &tp_mirror.back();
            } else if (a == nullptr) {
                return tp_desync("prefill of an unknown request " + std::to_string(cmd.slot_id));
            }
            if (a->prefill_done != cmd.pos0) return tp_desync("prefill cursor mismatch");
            a->tp_cancel = (cmd.flags & kTpFlagCancel) != 0u;
            prefill_step(*a, cmd.rows);
        } else if (kind == TpCmdKind::kStepDecode && cmd.k_draft == kTpDecodeOne) {
            Active* a = tp_find_mirror(static_cast<uint32_t>(cmd.tokens[0]));
            if (a == nullptr || a->done || a->prefilling) return tp_desync("decode of an unknown request");
            if (a->toks.back() != cmd.tokens[1] || a->kv == nullptr || a->kv->seq_len != uint32_t(cmd.tokens[2])) {
                return tp_desync("decode anchor / position mismatch");
            }
            a->tp_cancel = (cmd.flags & kTpFlagCancel) != 0u;
            a->mtp_eligible = (cmd.flags & kTpFlagMtpElig) != 0u;
            spec_rt.store((cmd.flags & kTpFlagSpecRt) != 0u, std::memory_order_relaxed);
            decode_one(*a);
        } else if (kind == TpCmdKind::kStepDecode && cmd.k_draft == kTpDecodeBatch) {
            if (cmd.rows == 0u || cmd.rows > kMaxBatchDecode) return tp_desync("bad decode batch size");
            std::vector<Active*> cands;
            for (uint32_t i = 0; i < cmd.rows; ++i) {
                Active* a = tp_find_mirror(static_cast<uint32_t>(cmd.tokens[i]));
                if (a == nullptr || a->done || a->prefilling) return tp_desync("batch decode of an unknown request");
                if (a->toks.back() != cmd.tokens[kMaxBatchDecode + i] || a->kv == nullptr ||
                    a->kv->seq_len != uint32_t(cmd.tokens[2u * kMaxBatchDecode + i])) {
                    return tp_desync("batch decode anchor / position mismatch");
                }
                a->tp_cancel = ((cmd.flags >> i) & 1u) != 0u;
                a->mtp_eligible = ((cmd.flags >> (16u + i)) & 1u) != 0u;
                cands.push_back(a);
            }
            spec_rt.store(cmd.pos0 != 0u, std::memory_order_relaxed);
            decode_batch(cands);
        } else if (kind == TpCmdKind::kStepVerify && dflash_on) {
            Active* a = tp_find_mirror(cmd.slot_id);
            if (a == nullptr || a->done || a->prefilling || a->kv == nullptr) {
                return tp_desync("dflash verify of an unknown request");
            }
            if (cmd.k_draft == 0u || cmd.k_draft > kMaxSpecDraft || cmd.rows != cmd.k_draft + 1u ||
                cmd.n_tokens < cmd.rows) {
                return tp_desync("bad dflash verify dimensions");
            }
            if (a->kv->seq_len != cmd.pos0 || a->toks.back() != cmd.tokens[0]) {
                return tp_desync("dflash verify anchor / position mismatch");
            }
            a->tp_cancel = (cmd.flags & kTpFlagCancel) != 0u;
            std::vector<int32_t> out;
            const Status st = dflash_verify_and_commit(*a, cmd.tokens + 1, cmd.k_draft,
                                                       (cmd.flags & kTpFlagDFlashSuffix) != 0u, &out);
            if (!st.ok()) {
                finish(*a, FinishReason::Error, {}, st.message);
            } else {
                for (int32_t t : out) {
                    if (emit(*a, t)) break;
                }
            }
        } else if (kind == TpCmdKind::kStepDraft && dflash_on) {
            Active* a = tp_find_mirror(cmd.slot_id);
            if (a == nullptr || a->done || a->prefilling || a->kv == nullptr) {
                return tp_desync("dflash draft of an unknown request");
            }
            if (cmd.k_draft == 0u || cmd.k_draft > kMaxSpecDraft || cmd.n_tokens < 1u) {
                return tp_desync("bad dflash draft dimensions");
            }
            if (a->kv->seq_len != cmd.pos0 || a->toks.back() != cmd.tokens[0]) {
                return tp_desync("dflash draft anchor / position mismatch");
            }
            a->tp_cancel = (cmd.flags & kTpFlagCancel) != 0u;
            a->mtp_eligible = (cmd.flags & kTpFlagMtpElig) != 0u;
            spec_rt.store((cmd.flags & kTpFlagSpecRt) != 0u, std::memory_order_relaxed);
            std::vector<int32_t> out;
            const Status st = dflash_gpu_draft_and_verify(*a, cmd.k_draft, &out);
            if (!st.ok()) {
                finish(*a, FinishReason::Error, {}, st.message);
            } else {
                for (int32_t t : out) {
                    if (emit(*a, t)) break;
                }
            }
        } else if (kind == TpCmdKind::kPromptLogprobs) {
            std::vector<uint8_t> payload;
            Q4_TRY(tp_recv_payload(cmd.n_tokens >= 1u ? cmd.tokens[0] : 0, &payload));
            const bool     debug = (cmd.flags & kTpFlagDebug) != 0u;
            const uint64_t head  = debug ? sizeof(DebugForwardOptions) : 0u;
            if (payload.size() < head || ((payload.size() - head) % 4u) != 0u) return tp_desync("bad logprobs payload");
            std::vector<int32_t> ids((payload.size() - head) / 4u);
            if (!ids.empty()) std::memcpy(ids.data(), payload.data() + head, ids.size() * 4u);
            // Deterministic failures (busy slot, bad ids) fail identically on rank 0: not a desync.
            if (debug) {
                DebugForwardOptions o{};
                std::memcpy(&o, payload.data(), sizeof(o));
                DebugForwardResult r;
                (void)debug_forward_body(cmd.slot_id, ids, o, &r);
            } else {
                (void)prompt_logprobs_body(cmd.slot_id, ids, 0u, nullptr);
            }
        } else {
            return tp_desync("unknown command kind " + std::to_string(cmd.cmd_kind));
        }
        tp_mirror.erase(std::remove_if(tp_mirror.begin(), tp_mirror.end(), [](const Active& m) { return m.done; }),
                        tp_mirror.end());
        return Status::Ok();
    }

    // Rank 1 worker: follow rank 0's commands until Shutdown, a channel / lockstep error, or a local stop().
    void tp_worker_loop() {
        bool        clean = false;
        std::string why;
        for (;;) {
            if (tp_stop.load(std::memory_order_acquire)) {
                why = "local stop() before rank 0 shutdown";
                break;
            }
            TpStepCommand cmd{};
            Status st = broadcast_step_command(*comm, cmd, nullptr);
            if (!st.ok()) {
                why = "channel: " + st.message;
                break;
            }
            if (cmd.seq != tp_seq + 1u) {
                why = "command sequence gap (" + std::to_string(tp_seq) + " -> " + std::to_string(cmd.seq) + ")";
                break;
            }
            tp_seq = cmd.seq;
            const TpCmdKind kind = static_cast<TpCmdKind>(cmd.cmd_kind);
            if (kind == TpCmdKind::kShutdown) {
                clean = true;
                break;
            }
            if (kind == TpCmdKind::kNone) continue;
            std::lock_guard<std::mutex> ex(exec_mu);
            st = tp_execute(cmd);
            if (!st.ok()) {
                why = st.message;
                break;
            }
        }
        {
            std::lock_guard<std::mutex> ex(exec_mu);
            if (stream) (void)commit_wait();
            for (Active& a : tp_mirror) {
                if (!a.done) finish(a, FinishReason::Cancelled, {});
            }
            tp_mirror.clear();
        }
        if (!clean) std::fprintf(stderr, "[qwen4 tp] rank %u follower stopped: %s\n", tp_rank, why.c_str());
        tp_ready.store(false, std::memory_order_release);
    }

    // FIFO admission: the queue head waits while its prompt does not fit next to the running requests.
    bool kv_headroom_for(const Pending& pd, const std::vector<Pending>& admit_now) const {
        const uint32_t n_active = static_cast<uint32_t>(active.size() + admit_now.size());
        if (n_active == 0u || mgr == nullptr) return true;
        const bool no_pages = pd.req.sampling.max_tokens == 0u ||
                              (pd.req.cancel_flag && pd.req.cancel_flag->load(std::memory_order_relaxed));
        if (no_pages) return true; // admit_begin() finishes it without a slot
        const uint32_t pt          = kv_pool_geometry(*mgr).page_tokens;
        uint64_t       outstanding = 0u;
        for (const Active& a : active) {
            if (a.done) continue;
            outstanding += cache::kv_outstanding_pages(a.prompt_len, a.kv != nullptr ? a.kv->full_page_ids.size() : 0u, pt);
        }
        for (const Pending& p : admit_now) {
            outstanding += cache::kv_outstanding_pages(static_cast<uint32_t>(p.req.prompt_tokens.size()), 0u, pt);
        }
        const uint64_t need = cache::kv_admission_pages(static_cast<uint32_t>(pd.req.prompt_tokens.size()), n_active,
                                                        outstanding, pt);
        const uint32_t enough = static_cast<uint32_t>(std::min<uint64_t>(need, std::numeric_limits<uint32_t>::max()));
        return cache::kv_admit(n_active, need, cache::kv_pool_obtainable_pages(*mgr, enough));
    }

    void worker_loop() {
        for (;;) {
            std::vector<Pending> admit_now;
            bool                 idle = false;
            {
                std::unique_lock<std::mutex> lk(queue_mu);
                const auto has_work = [&] { return stop_req || snap_done || !pending.empty() || !active.empty(); };
                if (tp_leader()) {
                    idle = !queue_cv.wait_for(lk, kTpHeartbeat, has_work); // TP: keep rank 1's channel alive
                } else {
                    queue_cv.wait(lk, has_work);
                }
                if (stop_req) break;
                snap_done = false;
                const size_t cap = std::min<size_t>(states.size(), kMaxDecodeBatch);
                while (!idle && !pending.empty() && active.size() + admit_now.size() < cap &&
                       kv_headroom_for(pending.front(), admit_now)) {
                    admit_now.push_back(std::move(pending.front()));
                    pending.pop_front();
                }
                std::lock_guard<std::mutex> sl(state_mu);
                metrics.requests_waiting = pending.size();
            }
            std::lock_guard<std::mutex> ex(exec_mu);
            if (r2_snap_offload_on) reap_parked_slot();
            else (void)poll_or_flush_pending_snap(/*force_wait=*/false);
            if (idle) {
                tp_heartbeat();
                continue;
            }
            if (!interleave_enabled()) {
                for (Pending& pd : admit_now) admit(std::move(pd));
            } else {
                for (Pending& pd : admit_now) admit_begin(std::move(pd));
            }

            std::vector<Active*> prefilling_reqs;
            std::vector<Active*> decoding_reqs;
            prefilling_reqs.reserve(active.size());
            decoding_reqs.reserve(active.size());
            for (Active& a : active) {
                if (a.done) continue;
                if (a.prefilling) prefilling_reqs.push_back(&a);
                else decoding_reqs.push_back(&a);
            }

            // FCFS prefill chunk budget: advance head prefilling request(s) up to `pre_budget` tokens so req #0
            // finishes & captures its prefix-cache snapshot while active slots < 4, and bursts of short prompts
            // (< busy_chunk) pack cleanly without firing extra tiny intermediate decode_batch passes.
            std::vector<Active*> live_pre;
            live_pre.reserve(prefilling_reqs.size());
            for (Active* ap : prefilling_reqs) {
                if (!ap->done && !ap->acquired && ap->req.cancel_flag &&
                    ap->req.cancel_flag->load(std::memory_order_relaxed)) {
                    finish(*ap, FinishReason::Cancelled, {});
                    continue;
                }
                if (!ap->done) live_pre.push_back(ap);
            }
            if (!live_pre.empty()) {
                const uint32_t pre_budget = qwen4_prefill_chunk_budget(
                    R, cfg.busy_chunk, static_cast<uint32_t>(decoding_reqs.size()),
                    static_cast<uint32_t>(live_pre.size()), r3_busy_tune_on, kResumeGranularity);
                uint32_t pre_used = 0u;
                for (Active* ap : live_pre) {
                    if (ap->done || !ap->prefilling) continue;
                    const uint32_t done0 = ap->prefill_done;
                    prefill_step(*ap, pre_budget - pre_used);
                    if (ap->done || !ap->prefilling) {
                        pre_used += (ap->prompt_len > done0) ? (ap->prompt_len - done0) : 0u;
                    } else {
                        break; // consumed a full prefill chunk (or split at snapshot boundary)
                    }
                    if (pre_used >= pre_budget) break;
                }
            }

            if (!decoding_reqs.empty()) {
                std::vector<Active*> batch_greedy;
                std::vector<Active*> serial;
                // v0.8: with >= 2 requests that CAN share a batched R = 1 decode (live, greedy, no logit_bias), batched
                // decode beats serial MTP spec_step, so those requests are demoted (mtp_eligible = false: see Active)
                // until one of them is decoding alone again (Wave 12). The count is of batchable decoding requests, not
                // all live ones: decode_batch only ever
                // batches `batch_greedy`, T > 0 / logit_bias requests stay serial, so demoting the lone greedy request
                // next to a T > 0 one would just lose its speculation (batch of 1 == decode_one). c = 1 never demotes.
                // spec -> batch is trunk-safe: decode_batch and commit_verify each leave seq_len, the GDN / conv / PLE
                // cursors, ple_ctx and the trunk QSA tails consistent.
                uint32_t batchable = 0;
                uint32_t live_decoding = 0;
                for (const Active* ap : decoding_reqs) {
                    if (!ap->done) ++live_decoding;
                    if (!ap->done && ap->req.sampling.temperature <= 0.0f && ap->req.sampling.logit_bias.empty()) {
                        ++batchable;
                    }
                }
                const bool try_batch_mtp =
                    r1_batch_mtp_on && mtp_on && !dflash_on && !solospec_on && !tp && bmtp.ready &&
                    spec_rt.load(std::memory_order_relaxed) && batchable >= kBatchMtpMinSlots &&
                    batchable <= kBatchMtpMaxSlots && mtp_auto_batch_enabled();
                std::vector<Active*> batch_mtp_slots;
                if (try_batch_mtp) {
                    for (Active* ap : decoding_reqs) {
                        Active& a = *ap;
                        if (a.done) continue;
                        const bool g = a.req.sampling.temperature <= 0.0f && a.req.sampling.logit_bias.empty();
                        if (g && a.kv != nullptr && a.st != nullptr && a.state_idx < slot_lookup.size() &&
                            slot_lookup[a.state_idx].sync.can_use_mtp() &&
                            slot_lookup[a.state_idx].sync.trunk_pos() == a.kv->seq_len &&
                            cfg.max_model_len > a.kv->seq_len + 1u) {
                            a.mtp_eligible = true;
                            batch_mtp_slots.push_back(&a);
                        } else {
                            serial.push_back(&a);
                        }
                    }
                    if (batch_mtp_slots.size() >= kBatchMtpMinSlots &&
                        batch_mtp_slots.size() <= kBatchMtpMaxSlots) {
                        decode_batch_mtp(batch_mtp_slots);
                        for (Active* ap : serial) {
                            if (!ap->done) decode_one_top(*ap);
                        }
                        active.erase(std::remove_if(active.begin(), active.end(), [](const Active& a) { return a.done; }),
                                     active.end());
                        continue;
                    }
                    batch_mtp_slots.clear();
                    serial.clear();
                }

                const bool auto_batch = !dflash_on && batchable >= 2u && Qwen4BatchDecodeRunner::batch_decode_enabled() &&
                                        mtp_auto_batch_enabled();
                for (Active* ap : decoding_reqs) {
                    Active& a = *ap;
                    if (a.done) continue;
                    if (mtp_recover_on && !a.mtp_eligible && a.kv != nullptr && a.state_idx < slot_lookup.size() &&
                        mtp_recover_ready(slot_lookup[a.state_idx].sync, live_decoding, a.kv->seq_len)) {
                        a.mtp_eligible = true; // spec_step replays the recorded rows before it drafts
                    }
                    if (auto_batch && a.req.sampling.temperature <= 0.0f && a.req.sampling.logit_bias.empty() &&
                        batch_greedy.size() < kMaxBatchDecode) {
                        a.mtp_eligible = false; // lands in batch_greedy below (!use_spec), within the batch capacity
                    }
                    const bool use_spec =
                        spec_eligible(a) && remaining_tokens(a) >= 2u && cfg.max_model_len > a.kv->seq_len + 2u;
                    if (!use_spec && a.req.sampling.temperature <= 0.0f && a.req.sampling.logit_bias.empty() &&
                        batch_greedy.size() < kMaxBatchDecode) {
                        batch_greedy.push_back(&a);
                    } else {
                        serial.push_back(&a);
                    }
                }
                // *_top: TP = 2 rank 0 broadcasts the step (rank 1 replays decode_batch / decode_one on its mirrors).
                if (batch_greedy.size() >= 2u && Qwen4BatchDecodeRunner::batch_decode_enabled()) {
                    decode_batch_top(batch_greedy);
                } else {
                    for (Active* ap : batch_greedy) {
                        if (!ap->done) decode_one_top(*ap);
                    }
                }
                for (Active* ap : serial) {
                    if (!ap->done) decode_one_top(*ap);
                }
            }
            active.erase(std::remove_if(active.begin(), active.end(), [](const Active& a) { return a.done; }),
                         active.end());
        }
        // Shutdown: cancel everything still queued or running.
        std::lock_guard<std::mutex> ex(exec_mu);
        for (Active& a : active) {
            if (!a.done) finish(a, FinishReason::Cancelled, {});
        }
        active.clear();
        std::deque<Pending> left;
        {
            std::lock_guard<std::mutex> lk(queue_mu);
            left.swap(pending);
        }
        for (Pending& pd : left) {
            TokenStreamEvent ev;
            ev.finish_reason = FinishReason::Cancelled;
            if (pd.cb) pd.cb(ev);
        }
    }
};

// =============================================================================================================
// Qwen4Engine
// =============================================================================================================
Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) { v22_register_engine(this, impl_.get()); }

Qwen4Engine::~Qwen4Engine() {
    v22_unregister_engine(this);
    stop();
    if (impl_) {
        (void)impl_->poll_or_flush_pending_snap(/*force_wait=*/true);
        impl_->snap_drain();
    }
    if (impl_) impl_->tp_shutdown(); // TP rank 0 never started (eval-only use): release rank 1 all the same
    if (impl_ && impl_->stream) {
        impl_->bmtp.runner.invalidate(impl_->stream.get());
        impl_->bmtp.draft_runner.invalidate(impl_->stream.get());
        impl_->batch_runner.invalidate(*impl_->stream);
        impl_->graph_runner.invalidate(*impl_->stream);
        (void)reset_l2_persistence(*impl_->stream);
        prefill::release_resources();
        fp8row::release_resources();
    }
}

Status Qwen4Engine::create(const EngineConfig& cfg_in, const BundleInfo& info, std::unique_ptr<Qwen4Engine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "Qwen4Engine::create: null out");
    out->reset();
    if (info.family != ModelFamily::Qwen4 || info.format_version != kFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: engine requires a Qwen4 v2 bundle (STATOR01 / DYNAMO01 v2)");
    }
    if (cfg_in.kv_dtype != KVDtype::BF16) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: engine supports kv_dtype bf16 only");
    }
    if (cfg_in.spec.mode != SpecMode::Off && cfg_in.spec.mode != SpecMode::Mtp &&
        cfg_in.spec.mode != SpecMode::DFlash && cfg_in.spec.mode != SpecMode::SoloSpec) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: spec mode must be off, mtp, dflash, or solospec");
    }
    if (cfg_in.tp_size != 1u && cfg_in.tp_size != kTpMaxSize) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "qwen4: tp_size must be 1 or 2 (got " + std::to_string(cfg_in.tp_size) + ")");
    }
    if (cfg_in.tp_rank >= cfg_in.tp_size) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4: tp_rank " + std::to_string(cfg_in.tp_rank) +
                                                           " must be < tp_size " + std::to_string(cfg_in.tp_size));
    }
    std::unique_ptr<Qwen4Engine> e(new Qwen4Engine());
    Impl& I = *e->impl_;
    I.cfg = cfg_in;
    I.info = info;
    if (I.cfg.model_path.empty()) I.cfg.model_path = info.path;
    I.tp = cfg_in.tp_size > 1u;
    I.tp_rank = cfg_in.tp_rank;
    if (I.tp) {
        // v23 TP = 2 lockstep v1: no prefix cache / SSD snapshots (rank 1 would need bit-identical cache decisions
        // against a half-size per-rank state; every prompt is prefilled cold on both ranks).
        I.cfg.enable_prefix_cache = false;
    }
    Q4_TRY(parse_qwen4_config(info, &I.mc));
    I.mc_global = I.mc;
    // `mc` aliases I.mc: global until the weights are loaded, then this rank's local view (TP = 2).
    const Qwen4Config& mc = I.mc;
    I.dflash_on       = cfg_in.spec.mode == SpecMode::DFlash;
    I.dual_drafter_on = I.dflash_on && mc.mtp_usable() && qwen4_dual_drafter_enabled();
    I.mtp_on          = (cfg_in.spec.mode == SpecMode::Mtp) || I.dual_drafter_on;
    I.solospec_on     = cfg_in.spec.mode == SpecMode::SoloSpec;
    I.mtp_recover_on  = I.mtp_on && !qw4_env_flag_set(kMtpRecoverDisableEnv);
    I.r1_batch_mtp_on          = I.mtp_on && !qw4_env_flag_set(kBatchMtpDisableEnv);
    I.r1_batch_mtp_moe_mma_on  = qwen4_resolve_batch_mtp_moe_mma(
        I.r1_batch_mtp_on, cfg_in.strict_rows_exact, std::getenv(kBatchMtpMoeMmaEnv),
        std::getenv(kBatchMtpMoeMmaDisableEnv));
    I.r1_single_pass_snap_on   = I.cfg.enable_prefix_cache && !I.tp && !qw4_env_flag_set(kSinglePassSnapDisableEnv);
    I.r1_morph_spec_on         = I.mtp_on && !qw4_env_flag_set(kMorphSpecDisableEnv);
    I.r2_snap_offload_on       = I.r1_single_pass_snap_on && !qw4_env_flag_set(kSnapOffloadDisableEnv);
    I.r2_morph_gate_on         = I.r1_morph_spec_on && !qw4_env_flag_set(kMorphGateV2DisableEnv);
    I.r2_batch_mtp_v2_on       = I.r1_batch_mtp_on && !qw4_env_flag_set(kBatchMtpV2DisableEnv);
    I.r3_busy_tune_on          = !qw4_env_flag_set(kBusyTuneDisableEnv);
    I.r3_zero_alloc_planner_on = (I.r2_morph_gate_on || I.r2_batch_mtp_v2_on) &&
                                 !qw4_env_flag_set(kZeroAllocPlannerDisableEnv);
    I.bmtp.planner.init();
    if (I.r2_snap_offload_on) {
        I.snap_worker.set_on_done([impl = &I] {
            {
                std::lock_guard<std::mutex> lk(impl->queue_mu);
                impl->snap_done = true;
            }
            impl->queue_cv.notify_all();
        });
    }
    I.batch_moe_mma_min_rows = (!cfg_in.strict_rows_exact && qw4_env_flag_set(nvfp4::kMoeMmaB4EnableEnv))
                                   ? nvfp4::kMmaMinRowsB4
                                   : nvfp4::kMmaMinRows;
    // v25 opt-in DFlash2 phase profiler: latched ONCE here (the hot path tests one bool; zero cost when unset).
    I.dflash_prof_on = I.dflash_on && qw4_env_flag_set("STATOR_DFLASH_PROFILE");
    if (I.mtp_on && !mc.mtp_usable()) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4: spec mode mtp requires a bundle packed with mtp.layers.0 (not --no-mtp)");
    }
    if (I.solospec_on && cfg_in.spec.solospec_adapter_path.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "qwen4: spec mode solospec requires --solospec-adapter <dir|synthetic>");
    }
    std::string df_path;
    if (I.dflash_on) {
        // DFlash2 KV ring is not snapshotted in Qwen4StateCodec yet; prefill cold to keep the ring hole-free.
        I.cfg.enable_prefix_cache = false;
        Q4_TRY(parse_dflash_prec(I.cfg.spec.dflash_prec, &I.dflash_prec));
        if (!I.tp_follower()) {
            df_path = resolve_dflash_model_path(I.cfg.spec.dflash_model_path, I.cfg.model_path);
            if (df_path.empty()) {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "qwen4: --spec dflash requires --dflash-model <path> (or STATOR_DFLASH_DIR or sibling Qwen4-35B-A3B-Dflash2)");
            }
        }
    }
    I.spec_k = (I.mtp_on || I.dflash_on) ? std::clamp<uint32_t>(cfg_in.spec.max_draft_k, 1u, kMaxSpecDraft) : 0u;
    I.mtp_opt.apply(Qwen4MtpOptimizer::config_from_environment(I.spec_k));
    I.V = mc.vocab; I.D = mc.hidden; I.HC = mc.hc_count; I.W = mc.hc_width();

    Q4_TRY(CudaDevice::create(&I.dev, 0));
    Q4_TRY(CudaStream::create(*I.dev, &I.stream));
    if (!qw4_env_flag_set("STATOR_NO_V15_L2_PERSIST_OFF")) {
        Q4_TRY(reset_l2_persistence(*I.stream));
    }
    I.io = make_stream_io(*I.stream);
    Q4_TRY(I.k.init(*I.dev));

    // v23 TP: the collective comes up first so both ranks rendezvous right away (loopback / 2-rank tests create both
    // engines concurrently); TP = 1 gets the null backend and never calls it.
    if (!I.tp) {
        Q4_TRY(CollectiveBackend::create_null(&I.comm));
    } else {
        RoceConfig rc{};
        rc.rank        = static_cast<int>(I.cfg.tp_rank);
        rc.world_size  = static_cast<int>(I.cfg.tp_size);
        rc.master_addr = I.cfg.tp_master_addr;
        rc.master_port = I.cfg.tp_master_port;
        rc.hca_list    = I.cfg.tp_hca_list;
        rc.loopback    = I.cfg.tp_loopback;
        rc.bind_ip     = I.cfg.roce_bind_ip;
        rc.peer_ip     = I.cfg.roce_peer_ip;
        rc.auth_token  = I.cfg.roce_auth_token;
        Q4_TRY(CollectiveBackend::create_roce(rc, &I.comm));
        if (I.comm == nullptr || I.comm->world_size() != static_cast<int>(I.cfg.tp_size) ||
            I.comm->rank() != static_cast<int>(I.cfg.tp_rank)) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: collective rank / world size mismatch");
        }
    }

    WeightLoadOptions wo{};
    wo.wire_weights_on_start = I.cfg.wire_weights_on_start;
    wo.prefault_unwired = false; // prefault_ple() runs at the end of create(), once the KV pool and scratch exist
    wo.load_mtp = I.mtp_on;
    wo.tp_size = I.cfg.tp_size;
    wo.tp_rank = I.cfg.tp_rank;
    Q4_TRY(Qwen4Weights::load(*I.dev, *I.stream, I.cfg.model_path, mc, wo, &I.w));
    // From here on `mc` (== I.mc) is this rank's view: per-rank GDN states / conv rings, KV heads of the paged pool and
    // the MTP plane, and every head / d_ff dependent scratch use the local counts. Replicated quantities (D, V, hc,
    // indexer, router / experts count, PLE) are unchanged.
    if (I.tp) I.mc = I.w->tp_layout().make_local_config(I.mc_global);
    I.Vl = I.w->vocab_local;
    if (I.Vl == 0u && !I.tp) I.Vl = I.V;

    if (I.solospec_on) {
        if (cfg_in.spec.solospec_adapter_path == "synthetic" || cfg_in.spec.solospec_adapter_path == "__synthetic__") {
            Q4_TRY(Qwen4SoloSpecAdapter::create_synthetic(*I.dev, *I.stream, I.mc_global, /*rank=*/16u, /*alpha=*/32.0f,
                                                          I.cfg.tp_size, I.cfg.tp_rank, /*seed=*/42ull,
                                                          &I.solospec_adapter));
        } else {
            Q4_TRY(Qwen4SoloSpecAdapter::load(*I.dev, *I.stream, cfg_in.spec.solospec_adapter_path, I.mc_global,
                                              I.cfg.tp_size, I.cfg.tp_rank, &I.solospec_adapter));
        }
        I.ss.block_size    = std::clamp<uint32_t>(cfg_in.spec.solospec_block_size, 2u, kSoloSpecMaxBlock);
        I.ss.tree_nodes    = std::clamp<uint32_t>(cfg_in.spec.solospec_tree_nodes, 2u, I.ss.block_size);
        I.ss.carry_k       = std::min<uint32_t>(cfg_in.spec.solospec_carry_top_k, kSoloSpecMaxCarryK);
        I.ss.draft_experts = std::min<uint32_t>(cfg_in.spec.solospec_draft_experts, I.mc.num_experts);
        I.ss.mask_token_id = I.solospec_adapter->config().mask_token_id;
        if (I.ss.mask_token_id < 0 || static_cast<uint32_t>(I.ss.mask_token_id) >= I.V) {
            I.ss.mask_token_id = (I.mc.eos_id >= 0 && static_cast<uint32_t>(I.mc.eos_id) < I.V) ? I.mc.eos_id : 0;
        }
    }

    // Paged KV pool: full-attention layers (+ the MTP layer as one extra plane when speculating).
    KVGeometrySpec gs{};
    gs.num_full_layers = mc.num_full() + (I.mtp_on ? 1u : 0u);
    gs.num_kv_heads = mc.num_kv_heads;
    gs.head_dim = mc.head_dim;
    gs.index_key_dim = kQsaDim;
    gs.index_compress_ratio = kQsaRatio;
    KVPoolGeometry geom{};
    Q4_TRY(KVPoolGeometry::compute(gs, KVDtype::BF16, I.cfg.kv_page_tokens, &geom));
    I.pt = geom.page_tokens;
    if ((I.pt % kResumeGranularity) != 0 && (kResumeGranularity % I.pt) != 0) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4: kv_page_tokens must align with the 64-token grid");
    }
    const uint32_t max_pass_rows =
        qw4_env_flag_set("STATOR_NO_V10_CHUNK2048")
            ? 1024u
            : (qw4_env_flag_set("STATOR_NO_V16_CHUNK4096")
                   ? 2048u
                   : (qw4_env_flag_set("STATOR_NO_V19_CHUNK8192") ? 4096u : kMaxPassRows));
    I.R = std::clamp<uint32_t>((std::min(I.cfg.prefill_chunk, max_pass_rows) / kResumeGranularity) * kResumeGranularity,
                               kResumeGranularity, max_pass_rows);
    I.Gcap = (I.cfg.max_model_len + kQsaRatio - 1u) / kQsaRatio + 1u;

    // Build fingerprint: model identity + every knob that changes resumed numerics (salted with the spec mode / KV planes).
    {
        // Single-shot hash over a flat byte buffer (only format::blake3_hash(ptr, len) is assumed from the format lane).
        std::string buf = "stator.qwen4.build_fp";
        const uint32_t fields[] = {kBuildFingerprintVersion, static_cast<uint32_t>(ModelFamily::Qwen4),
                                   info.format_version, info.weight_tier, static_cast<uint32_t>(KVDtype::BF16),
                                   I.R, I.pt, info.flags, kCodecLayoutVersion, kResumeGranularity,
                                   static_cast<uint32_t>(I.cfg.spec.mode), gs.num_full_layers};
        buf.append(reinterpret_cast<const char*>(fields), sizeof(fields));
        if (I.tp) {
            // TP = 2 per-rank state shapes differ (salted only when tp_size > 1: TP = 1 fingerprints are unchanged).
            const uint32_t tpf[2] = {I.cfg.tp_size, I.cfg.tp_rank};
            buf.append(reinterpret_cast<const char*>(tpf), sizeof(tpf));
        }
        buf.append(reinterpret_cast<const char*>(I.w->model_fp().data()), I.w->model_fp().size());
        buf.append(mc.json_sha);
        I.build_fp = format::blake3_hash(buf.data(), buf.size());
    }
    I.codec = std::make_unique<Qwen4StateCodec>(mc, I.pt, I.mtp_on);
    Q4_TRY(KVCacheManager::create(*I.dev, I.cfg, geom, I.codec.get(), I.build_fp, &I.mgr));
    I.codec->set_manager(I.mgr.get());

    const uint32_t nslots = std::max<uint32_t>(1u, I.cfg.max_num_seqs);
    for (uint32_t i = 0; i < nslots; ++i) {
        std::unique_ptr<Qwen4SlotState> s;
        Q4_TRY(Qwen4SlotState::create(*I.dev, *I.stream, mc, I.cfg.max_model_len, I.mtp_on, &s));
        s->for_each_wired([&](const BufferView& v) { I.w->track_buffer(v); });
        for (const BufferView& kb : s->qsa_keys) I.w->track_buffer(kb);
        I.states.push_back(std::move(s));
    }
    for (uint32_t i = nslots; i-- > 0;) I.free_states.push_back(i); // slot 0 is handed out first
    if (I.mtp_on) {
        if (I.r1_morph_spec_on) {
            // Load tokenizer (optional: synthetic fixtures without tokenizer files fall back to vocab=nullptr).
            std::unique_ptr<Tokenizer> mtok;
            if (!I.cfg.tokenizer_dir.empty()) {
                (void)backend().create_tokenizer(I.cfg.tokenizer_dir, info, &mtok);
            }
            if (!mtok) {
                ModelDefaults defs{};
                if (backend().defaults(info, &defs).ok()) {
                    for (const std::string& cand : defs.tokenizer_dir_candidates) {
                        if (backend().create_tokenizer(cand, info, &mtok).ok() && mtok) break;
                    }
                }
            }
            const auto stops = I.morph_stop_ids_for(nullptr);
            if (mtok && mtok->vocab_size_real() > 0u) {
                if (mtok->vocab_size_real() > I.V) {
                    return Status::Err(ErrorCode::FormatError,
                                       "qwen4: tokenizer vocab_size_real (" +
                                           std::to_string(mtok->vocab_size_real()) + ") exceeds model vocab_size (" +
                                           std::to_string(I.V) + ")");
                }
                I.morph_vocab = armature::cache::MorphVocabTable::from_tokenizer(*mtok, stops);
            }
            I.morph_corpus = std::make_shared<armature::cache::MorphSessionCorpus>(
                armature::cache::MorphSpecConfig::default_preset(), I.morph_vocab);
        }
        const auto slot_mcfg = armature::cache::MorphSpecConfig::compact_slot_preset();
        const auto stops     = I.morph_stop_ids_for(nullptr);
        I.slot_lookup.resize(nslots);
        for (uint32_t i = 0; i < nslots; ++i) {
            I.slot_lookup[i].drafter.init();
            if (I.r1_morph_spec_on) {
                I.slot_lookup[i].morph = std::make_unique<armature::cache::MorphSpecDrafter>(
                    slot_mcfg, stops, I.morph_vocab, I.morph_corpus);
            }
            I.slot_lookup[i].sync.init(kDefaultMtpCatchupCap);
            Q4_TRY(I.alloc_dev(uint64_t(kDefaultMtpCatchupCap) * I.W * 2u, &I.slot_lookup[i].xprev_ring));
        }
    }
    if (I.dflash_on && !I.tp_follower()) {
        const bool df_graphs = I.cfg.enable_cuda_graphs && !dflash_graphs_disabled();
        Q4_TRY(Qwen4DFlashDrafter::create(*I.dev, *I.stream, df_path, I.dflash_prec, nslots, df_graphs, &I.dflash));
        const Qwen4DFlashConfig& df_cfg = I.dflash->config();
        if (df_cfg.hidden_size != I.D) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "qwen4 dflash: hidden_size mismatch (" + std::to_string(df_cfg.hidden_size) +
                                   " != " + std::to_string(I.D) + ")");
        }
        I.dflash_num_taps = I.dflash->num_taps();
        if (I.dflash_num_taps == 0u || df_cfg.target_layer_ids.size() != I.dflash_num_taps) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4 dflash: invalid target_layer_ids / num_taps");
        }
        I.dflash_tap_slot.assign(I.mc.num_layers, int8_t{-1});
        for (uint32_t t = 0; t < I.dflash_num_taps; ++t) {
            const uint32_t cap_layer = df_cfg.target_layer_ids[t] + 1u;
            if (cap_layer >= I.mc.num_layers) {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "qwen4 dflash: target_layer_id + 1 exceeds trunk num_layers");
            }
            I.dflash_tap_slot[cap_layer] = static_cast<int8_t>(t);
        }
    }
    Q4_TRY(I.init_scratch());
    Q4_TRY(I.graph_runner.init(*I.dev));
    Q4_TRY(I.batch_runner.init(*I.dev));
    // TP = 2 (v24 TP2_HEADSCREEN): lm_head is vocab-sharded, so the FP8 / NVFP4 HeadScreen is built over THIS rank's
    // lm_head rows [vocab_offset, vocab_offset + Vl) (local ids; merged across ranks in mode A / by the draft top-2
    // all-reduce). Built only when EVERY rank owns a non-empty shard and STATOR_NO_V24_TP2_HEADSCREEN is unset at startup:
    // both are rank-symmetric (same V / layout / environment), so head_screen.valid() / draft_valid() -- which select
    // DIFFERENT collectives per head -- agree on both ranks (also cross-checked by tp_check_peer). Otherwise head_screen
    // stays invalid and every greedy head takes the v23 exact vocab-parallel argmax (tp_head_top1).
    bool hs_build = !I.tp;
    if (I.tp && I.Vl > 0u && tp2_headscreen_v24_enabled()) {
        const Qwen4TpLayout& L = I.w->tp_layout();
        hs_build = true;
        for (uint32_t r = 0; r < L.tp_size; ++r) hs_build = hs_build && !L.vocab_range_of(r).empty();
    }
    const uint32_t hs_vocab = I.tp ? I.Vl : I.V;
    if (hs_build && (I.D % 16u) == 0u && I.D <= kHeadScreenMaxDim && (I.w->lm_head.dev_addr % 16u) == 0u) {
        Q4_TRY(head_screen_build(*I.dev, *I.stream, I.w->lm_head, hs_vocab, I.D, &I.head_screen));
    }
    // v0.7 (B) / v0.8: NVFP4 head (~0.56 B/weight of lm_head), built whenever the FP8 HeadScreen is valid and D % 32 == 0 and either
    // the v0.8 Tier-1 NVFP4 HeadScreen is enabled (also --spec off / BatchDecode, independent of
    // STATOR_NO_V07_NVFP4_DRAFT_HEAD) or MTP drafting can use it as the v0.7 draft head. Read at startup; the per-step
    // record-time checks still fall back to the FP8 screen. (head_screen.valid() implies D % 16, D <= kHeadScreenMaxDim
    // and a 16 B aligned lm_head.)
    // v25 Wave 2: DFlash2 also builds it as its lm_head top-16 draft head unless STATOR_NO_V25_DFLASH_NVFP4_HEAD=1
    // (so STATOR_NO_V08_NVFP4_HEAD_SCREEN=1 A/B runs keep the DFlash2 NVFP4 head). Rank-symmetric: dflash_on and the
    // process env agree on both ranks, and tp_check_peer cross-checks the resulting hs_state / spec_bits.
    if (I.head_screen.valid() && (I.D % 32u) == 0u &&
        (nvfp4_head_screen_enabled() || (I.mtp_on && nvfp4_draft_head_enabled()) ||
         (I.dflash_on && !dflash_nvfp4_head_disabled()))) {
        Q4_TRY(head_screen_build_draft_nvfp4(*I.dev, *I.stream, I.w->lm_head, hs_vocab, I.D, &I.head_screen));
    }
    Q4_TRY(I.w->build_dense_fp8_cache(*I.dev, *I.stream));
    if (qw4_env_flag_set("STATOR_NO_V15_L2_PERSIST_OFF") && !I.states.empty()) {
        const BufferView l2_buf = !I.states[0]->gdn_state[0].valid()
                                      ? (I.states[0]->qsa_keys.empty() ? BufferView{} : I.states[0]->qsa_keys[0])
                                      : I.states[0]->gdn_state[0];
        if (l2_buf.valid()) {
            Q4_TRY(configure_l2_persistence(*I.dev, *I.stream, l2_buf.dev_ptr<const void>(), l2_buf.size,
                                            &I.l2_persist_bytes));
        }
    }

    I.status.resize(nslots);
    for (uint32_t i = 0; i < nslots; ++i) {
        I.status[i].id = i;
        I.status[i].n_ctx = I.cfg.max_model_len;
    }
    I.metrics.spec_enabled = I.mtp_on || I.dflash_on || I.solospec_on;
    I.metrics.ple_gather_seconds = 0.0;
    // Last, so MemAvailable already reflects the KV pool, slot state and scratch the table has to coexist with.
    I.w->prefault_ple(I.cfg.prefault_unwired);
    if (I.tp) Q4_TRY(I.tp_check_peer());
    I.tp_created = true;
    *out = std::move(e);
    return Status::Ok();
}

Status Qwen4Engine::start() {
    Impl& I = *impl_;
    if (I.running.load()) return Status::Ok();
    if (I.tp_follower()) {
        // v23 TP rank > 0: follow rank 0's lockstep commands on a background thread; returns at once (callers poll
        // is_ready(), which turns false when rank 0 sends Shutdown or the channel fails).
        if (I.tp_finished) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: rank 1 already left the group");
        I.tp_stop.store(false, std::memory_order_release);
        I.tp_ready.store(true, std::memory_order_release);
        I.worker = std::thread([&I] { I.tp_worker_loop(); });
        I.running.store(true);
        return Status::Ok();
    }
    if (I.tp_leader() && I.tp_dead.load(std::memory_order_acquire)) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: the TP group was shut down (restart both ranks)");
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.stop_req = false;
    }
    I.worker = std::thread([&I] { I.worker_loop(); });
    I.running.store(true);
    return Status::Ok();
}

void Qwen4Engine::stop() {
    if (!impl_) return;
    Impl& I = *impl_;
    if (!I.running.load()) return;
    if (I.tp_follower()) {
        // Normally after Shutdown (the loop already left). A local stop before that returns once the next command /
        // heartbeat (<= kTpHeartbeat) arrives, or after the control timeout when rank 0 is gone.
        I.tp_stop.store(true, std::memory_order_release);
        if (I.worker.joinable()) I.worker.join();
        I.tp_finished = true;
        I.running.store(false);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.stop_req = true;
    }
    I.queue_cv.notify_all();
    if (I.worker.joinable()) I.worker.join();
    {
        std::lock_guard<std::mutex> ex(I.exec_mu);
        (void)I.poll_or_flush_pending_snap(/*force_wait=*/true);
        I.snap_drain();
    }
    // TP rank 0: the worker is joined (no command can race), so Shutdown is the last thing rank 1 receives.
    I.tp_shutdown();
    I.running.store(false);
}

bool Qwen4Engine::is_ready() const noexcept {
    if (!impl_ || !impl_->running.load()) return false;
    if (impl_->tp_follower()) return impl_->tp_ready.load(std::memory_order_acquire);
    return !(impl_->tp_leader() && impl_->tp_dead.load(std::memory_order_acquire));
}

Status Qwen4Engine::submit(GenerationRequest req, TokenCallback on_event) {
    Impl& I = *impl_;
    if (I.tp_follower()) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: rank > 0 follows rank 0; submit requests to rank 0");
    }
    if (!I.running.load()) return Status::Err(ErrorCode::InvalidArgument, "qwen4: engine not started");
    if (!req.json_schema.empty()) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: response_format json_schema is not supported");
    }
    if (req.prompt_tokens.empty()) return Status::Err(ErrorCode::InvalidArgument, "qwen4: empty prompt");
    if (req.prompt_tokens.size() + 1u > I.cfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "qwen4: prompt exceeds max_model_len");
    }
    for (int32_t t : req.prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) return Status::Err(ErrorCode::InvalidArgument, "qwen4: token id out of range");
    }
    host_sampling::sanitize_sampling_params(&req.sampling);
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.pending.push_back({std::move(req), std::move(on_event)});
    }
    I.queue_cv.notify_all();
    return Status::Ok();
}

Status Qwen4Engine::eval_prompt_logprobs(const std::vector<int32_t>& ids, uint32_t top_k, PromptLogprobsResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4: null out");
    Impl& I = *impl_;
    Q4_TRY(qwen4_validate_token_ids(ids, I.V, I.cfg.max_model_len, "qwen4"));
    const uint32_t P = static_cast<uint32_t>(ids.size());
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "qwen4 tp: prompt_logprobs runs on rank 0 only");
    const auto t0 = Clock::now();
    std::lock_guard<std::mutex> ex(I.exec_mu);
    const uint32_t seq = 0x80000000u | (I.next_seq_id++ & 0x7FFFFFFFu);
    if (I.tp_leader()) {
        // Rank 1 runs the same cold all-rows prefill (vocab-parallel logits all-gathered on both ranks).
        std::vector<uint8_t> payload(size_t(P) * 4u);
        std::memcpy(payload.data(), ids.data(), payload.size());
        TpStepCommand cmd = make_step_command(TpCmdKind::kPromptLogprobs, 0, seq, 0, nullptr, 0);
        cmd.tokens[0] = static_cast<int32_t>(payload.size());
        cmd.n_tokens  = 1u;
        Q4_TRY(I.tp_send(cmd, payload));
    }
    const Status s = I.prompt_logprobs_body(seq, ids, top_k, out);
    out->eval_ms = ms_since(t0);
    return s;
}

Status Qwen4Engine::set_runtime_ab_flags(bool spec_enabled, bool, float) {
    impl_->spec_rt.store(spec_enabled, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    impl_->metrics.spec_enabled = (impl_->mtp_on || impl_->dflash_on || impl_->solospec_on) && spec_enabled;
    return Status::Ok();
}

armature::RuntimeAbFlags Qwen4Engine::runtime_ab_flags() const {
    armature::RuntimeAbFlags f;
    f.spec_enabled        = impl_->spec_rt.load(std::memory_order_relaxed);
    f.head_screen_enabled = impl_->head_screen.valid() && Qwen4CudaGraphRunner::head_screen_enabled();
    return f;
}

armature::cache::MorphSessionCorpus* Qwen4Engine::morph_corpus() noexcept {
    // TP = 2: an HTTP ingest would reach rank 0's corpus only, so the ranks could draft differently.
    return (impl_ && !impl_->tp) ? impl_->morph_corpus.get() : nullptr;
}

PrometheusSnapshot Qwen4Engine::metrics_snapshot() const {
    const Impl& I = *impl_;
    PrometheusSnapshot s;
    {
        std::lock_guard<std::mutex> lk(I.state_mu);
        s = I.metrics;
    }
    s.spec_enabled = (I.mtp_on || I.dflash_on || I.solospec_on) && I.spec_rt.load(std::memory_order_relaxed);
    s.kv_pages_used = I.mgr->pages_used();
    s.kv_pages_total = I.mgr->pages_total();
    s.ssd_cache_hits_total = I.mgr->ssd_hits_total();
    s.ssd_cache_read_bytes_tot = I.mgr->ssd_read_bytes_total();
    s.ssd_cache_read_secs_tot = I.mgr->ssd_read_seconds_total();
    s.ple_gather_seconds = double(I.ple_gather_ns.load(std::memory_order_relaxed)) * 1e-9;
    return s;
}

std::vector<SlotStatus> Qwen4Engine::slots_status() const {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    return impl_->status;
}

ServerInfo Qwen4Engine::server_info() const {
    const Impl& I = *impl_;
    ServerInfo s;
    s.model_id = I.cfg.served_model_name.empty() ? std::string(I.mc.is_35b ? "qwen4-35b-a3b" : "qwen4")
                                                 : I.cfg.served_model_name;
    s.model_root = I.cfg.model_path;
    s.system_fingerprint = "fp_" + format::hex_encode(I.build_fp).substr(0, 12);
    s.weight_tier = I.w->has_nvfp4_experts ? "bf16+nvfp4_g16" : "bf16+fp8_block128";
    s.draft_tier = I.dual_drafter_on
                       ? "dflash2+mtp"
                       : (I.mtp_on ? "mtp.layers.0"
                                   : (I.dflash_on ? (I.dflash_prec == DFlashPrec::Bf16 ? "dflash2-bf16" : "dflash2-nvfp4")
                                                  : "none"));
    s.kv_dtype = "bf16";
    s.spec_mode = I.dual_drafter_on
                      ? "dual"
                      : (I.mtp_on ? "mtp" : (I.dflash_on ? "dflash" : (I.solospec_on ? "solospec" : "off")));
    s.model_family = "qwen4";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len = I.cfg.max_model_len;
    s.max_num_seqs = static_cast<uint32_t>(I.states.size());
    s.prefill_chunk = I.cfg.prefill_chunk;
    s.busy_chunk = I.cfg.busy_chunk;
    s.spec_max_k = I.spec_k;
    s.ssd_cache_on = !I.cfg.ssd_cache_dir.empty() && I.cfg.enable_prefix_cache;
    s.cuda_graphs_on = I.graphs_on();
    s.tp_size = I.cfg.tp_size;
    return s;
}

Status Qwen4Engine::debug_forward(const std::vector<int32_t>& ids, const DebugForwardOptions& o, DebugForwardResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 debug_forward: bad args");
    Impl& I = *impl_;
    *out = DebugForwardResult{};
    Q4_TRY(qwen4_validate_token_ids(ids, I.V, I.cfg.max_model_len, "qwen4 debug_forward"));
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "qwen4 tp: debug_forward runs on rank 0 only");
    std::lock_guard<std::mutex> ex(I.exec_mu);
    const uint32_t seq = 0x40000000u | (I.next_seq_id++ & 0x3FFFFFFFu);
    if (I.tp_leader()) {
        // Rank 1 replays the same hook (options + ids) and discards its result.
        std::vector<uint8_t> payload(sizeof(DebugForwardOptions) + ids.size() * 4u);
        std::memcpy(payload.data(), &o, sizeof(DebugForwardOptions));
        std::memcpy(payload.data() + sizeof(DebugForwardOptions), ids.data(), ids.size() * 4u);
        TpStepCommand cmd = make_step_command(TpCmdKind::kPromptLogprobs, 0, seq, 0, nullptr, 0);
        cmd.flags     = kTpFlagDebug;
        cmd.tokens[0] = static_cast<int32_t>(payload.size());
        cmd.n_tokens  = 1u;
        Q4_TRY(I.tp_send(cmd, payload));
    }
    return I.debug_forward_body(seq, ids, o, out);
}

ResidencyAudit Qwen4Engine::residency_audit() const { return impl_->w->audit(); }

uint64_t Qwen4Engine::unwired_bytes_overlapping_engine_buffers() const {
    return impl_->w->unwired_bytes_overlapping_engine_buffers();
}

// Full-model config on every rank (TP = 2 ranks run on the local per-rank view internally).
const Qwen4Config& Qwen4Engine::config() const noexcept { return impl_->mc_global; }

EngineMemoryReport Qwen4Engine::memory_report() const noexcept {
    EngineMemoryReport r;
    r.slot_wired_bytes = impl_->states.empty() ? 0 : impl_->states[0]->wired_bytes();
    r.scratch_bytes = impl_->scratch_bytes;
    r.pass_rows = impl_->R;
    r.slots = static_cast<uint32_t>(impl_->states.size());
    r.spec_mtp = impl_->mtp_on;
    r.spec_dflash = impl_->dflash_on;
    r.spec_solospec = impl_->solospec_on;
    r.spec_dual_drafter = impl_->dual_drafter_on;
    return r;
}

// =============================================================================================================
// v0.22 test-only hooks (declared only in tests/property/prop_batch_longctx.cu; no public header change)
// =============================================================================================================
void qw4_v22_mtp_prefill_counts_for_test(uint64_t* kv_only_calls, uint64_t* full_calls) noexcept {
    if (kv_only_calls != nullptr) *kv_only_calls = g_v22_mtp_prefill_kv_only_calls.load(std::memory_order_relaxed);
    if (full_calls != nullptr) *full_calls = g_v22_mtp_prefill_full_calls.load(std::memory_order_relaxed);
}

void qw4_v22_prompt_lookup_counts_for_test(uint64_t* lookup_steps, uint64_t* catchup_rows, bool reset) noexcept {
    if (reset) {
        if (lookup_steps != nullptr) *lookup_steps = g_v22_prompt_lookup_steps.exchange(0u, std::memory_order_relaxed);
        else g_v22_prompt_lookup_steps.store(0u, std::memory_order_relaxed);
        if (catchup_rows != nullptr) {
            *catchup_rows = g_v22_prompt_lookup_catchup_rows.exchange(0u, std::memory_order_relaxed);
        } else {
            g_v22_prompt_lookup_catchup_rows.store(0u, std::memory_order_relaxed);
        }
        return;
    }
    if (lookup_steps != nullptr) *lookup_steps = g_v22_prompt_lookup_steps.load(std::memory_order_relaxed);
    if (catchup_rows != nullptr) *catchup_rows = g_v22_prompt_lookup_catchup_rows.load(std::memory_order_relaxed);
}

// v23 TREE_SPEC test-only counters (declared only in tests/property/prop_mtp_parity.cu; no public header change):
// committed tree steps, steps whose winning path left the main chain, exact depth-1 top-2 probes, and committed rows
// handed to the MTP lookup catch-up. `reset` returns the values and zeroes them atomically per counter.
void qw4_v23_tree_counts_for_test(uint64_t* tree_steps, uint64_t* off_chain_wins, uint64_t* probes,
                                  uint64_t* catchup_rows, bool reset) noexcept {
    auto rd = [reset](std::atomic<uint64_t>& c, uint64_t* out) {
        const uint64_t v = reset ? c.exchange(0u, std::memory_order_relaxed) : c.load(std::memory_order_relaxed);
        if (out != nullptr) *out = v;
    };
    rd(g_v23_tree_steps, tree_steps);
    rd(g_v23_tree_off_chain_wins, off_chain_wins);
    rd(g_v23_tree_probes, probes);
    rd(g_v23_tree_catchup_rows, catchup_rows);
}

// v23 TP (declared only in tests/property/prop_qwen4_tp2.cu; test-only): live bytes of every CudaBuffer still allocated
// through `eng`'s CudaDevice (weights, slot states, KV pool, scratch, TP head scratch). Exact accounting, unlike the
// OS-wide cudaMemGetInfo of a unified-memory GB10.
uint64_t qw4_v23_engine_live_bytes_for_test(const Qwen4Engine& eng) noexcept {
    const Qwen4Engine::Impl* I = v22_lookup_engine(&eng);
    return (I != nullptr && I->dev) ? I->dev->current_allocated_bytes() : 0u;
}

// v24 TP = 2 test-only counters (declared only in tests/property/prop_qwen4_tp2.cu; no public header change): copies
// min(n, counter count) process-wide V24TpCounter values in enum order into out[] (`reset` zeroes each one atomically
// as it is read) and returns the number of counters.
uint32_t qw4_v24_tp2_counts_for_test(uint64_t* out, uint32_t n, bool reset) noexcept {
    for (uint32_t i = 0; i < kV24CounterCount && i < n && out != nullptr; ++i) {
        out[i] = reset ? g_v24_tp_counts[i].exchange(0u, std::memory_order_relaxed)
                       : g_v24_tp_counts[i].load(std::memory_order_relaxed);
    }
    return kV24CounterCount;
}

// v23: lazily allocated tree scratch bytes of `eng` (0 until its first tree-eligible step; test-only).
uint64_t qw4_v23_tree_scratch_bytes_for_test(const Qwen4Engine& eng) noexcept {
    const Qwen4Engine::Impl* I = v22_lookup_engine(&eng);
    return (I != nullptr && I->tree.ready) ? I->tree.bytes : 0u;
}

// Byte images of every piece of MTP state a cold prompt prefill leaves behind (the test declares an identical struct).
struct MtpPrefillStateDumpForTest {
    uint32_t             prompt_len = 0;
    uint32_t             mtp_plane  = 0;   // == num_full(): the MTP KV / QSA plane
    uint32_t             pages      = 0;   // slot KV pages dumped (all pages owned by the slot after prefill)
    int32_t              first_tok  = 0;   // greedy first token of the prompt
    std::vector<uint8_t> mtp_k;             // MTP-plane K pages of the slot (zeroed before prefill)
    std::vector<uint8_t> mtp_v;             // MTP-plane V pages of the slot (zeroed before prefill)
    std::vector<uint8_t> mtp_qsa_keys;      // st->qsa_keys[num_full] (whole buffer, zeroed before prefill)
    std::vector<uint8_t> mtp_qsa_tail;      // st->qsa_tail slice num_full
    std::vector<uint8_t> spec_xprev;        // st->spec_xprev [W] BF16
    std::vector<uint8_t> mtp_pool_idx_keys; // KV-pool index_keys pages of the MTP plane (prefix-cache mirror target)
};

// Cold prompt prefill of `ids` on a free slot (no prefix lookup) in passes of <= max_chunk_rows rows (clamped to the
// engine's pass rows), optionally capturing the floor64(P) prefix snapshot (mirror_qsa_keys_to_pool), then reads back
// the MTP plane state. Every dumped device range is zeroed first, so stale pool / slot contents can never differ.
Status qw4_dump_mtp_prefill_state_for_test(Qwen4Engine& eng, const std::vector<int32_t>& ids, uint32_t max_chunk_rows,
                                           bool capture_prefix, MtpPrefillStateDumpForTest* out) {
    if (out == nullptr || ids.empty()) return Status::Err(ErrorCode::InvalidArgument, "v22 dump: bad args");
    Qwen4Engine::Impl* Ip = v22_lookup_engine(&eng);
    if (Ip == nullptr) return Status::Err(ErrorCode::InvalidArgument, "v22 dump: engine not registered");
    Qwen4Engine::Impl& I = *Ip;
    if (!I.mtp_on) return Status::Err(ErrorCode::Unsupported, "v22 dump: engine needs spec mode mtp");
    if (I.tp) return Status::Err(ErrorCode::Unsupported, "v22 dump: single-rank (tp_size == 1) hook");
    const uint32_t P = static_cast<uint32_t>(ids.size());
    if (uint64_t(P) + 1u > I.cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "v22 dump: prompt too long");
    for (int32_t t : ids) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) return Status::Err(ErrorCode::InvalidArgument, "v22 dump: bad id");
    }
    *out = MtpPrefillStateDumpForTest{};
    std::lock_guard<std::mutex> ex(I.exec_mu);
    const uint32_t seq = 0x20000000u | (I.next_seq_id++ & 0x1FFFFFFFu);
    SequenceKVState* kv = nullptr;
    Qwen4SlotState* st = nullptr;
    uint32_t idx = 0;
    Q4_TRY(I.acquire(seq, &kv, &st, &idx));
    auto body = [&]() -> Status {
        const uint32_t f = I.mc.num_full();
        if (f >= st->qsa_keys.size()) return Status::Err(ErrorCode::InvalidArgument, "v22 dump: slot has no MTP QSA plane");
        Q4_TRY(I.sync_async_commit());
        Q4_TRY(I.mgr->ensure_capacity(*kv, std::min<uint32_t>(P + 1u, I.cfg.max_model_len)));
        const FullLayerKVViews v = get_full_layer_kv_views(*I.mgr, *kv, f);
        // Each pool plane is [pages_total] contiguous per-page slabs (kv_pool.cpp get_full_layer_kv_views).
        const uint64_t npages         = I.mgr->pages_total();
        const uint64_t page_kv_bytes  = uint64_t(I.pt) * I.mc.num_kv_heads * I.mc.head_dim * 2u;
        const uint64_t page_key_bytes = uint64_t(I.pt / kQsaRatio) * kQsaDim * 2u;
        const uint64_t tail_bytes     = uint64_t(kQsaRatio) * kQsaDim * 2u;
        const BufferView tail = st->qsa_tail.slice(uint64_t(f) * tail_bytes, tail_bytes);
        const bool keys_on = v.index_keys.valid();
        if (npages == 0u || v.kv_cache_k.size != npages * page_kv_bytes || v.kv_cache_v.size != npages * page_kv_bytes ||
            (keys_on && v.index_keys.size != npages * page_key_bytes)) {
            return Status::Err(ErrorCode::InvalidArgument, "v22 dump: unexpected KV pool plane layout");
        }
        const std::vector<int32_t> pages = kv->full_page_ids;
        for (int32_t pid : pages) {
            if (pid < 0 || uint64_t(pid + 1) * page_kv_bytes > v.kv_cache_k.size ||
                uint64_t(pid + 1) * page_kv_bytes > v.kv_cache_v.size ||
                (keys_on && uint64_t(pid + 1) * page_key_bytes > v.index_keys.size)) {
                return Status::Err(ErrorCode::InvalidArgument, "v22 dump: page id outside the pool");
            }
            Q4_TRY(I.stream->memset_async(v.kv_cache_k.slice(uint64_t(pid) * page_kv_bytes, page_kv_bytes), 0, page_kv_bytes));
            Q4_TRY(I.stream->memset_async(v.kv_cache_v.slice(uint64_t(pid) * page_kv_bytes, page_kv_bytes), 0, page_kv_bytes));
            if (keys_on) {
                Q4_TRY(I.stream->memset_async(v.index_keys.slice(uint64_t(pid) * page_key_bytes, page_key_bytes), 0,
                                              page_key_bytes));
            }
        }
        Q4_TRY(I.stream->memset_async(st->qsa_keys[f], 0, st->qsa_keys[f].size));
        Q4_TRY(I.stream->memset_async(tail, 0, tail_bytes));
        if (st->spec_xprev.valid()) Q4_TRY(I.stream->memset_async(st->spec_xprev, 0, st->spec_xprev.size));
        Q4_TRY(I.stream->synchronize());

        uint32_t pos = 0;
        int32_t  tok = 0;
        while (pos < P) {
            Q4_TRY(I.prefill_one_pass(kv, st, ids.data(), P, &pos, std::max<uint32_t>(1u, max_chunk_rows),
                                      capture_prefix, /*all_rows=*/false, /*collect=*/false, nullptr, 0, &tok,
                                      [](uint32_t, uint32_t, const float*) {}));
        }
        Q4_TRY(I.commit_wait());
        if (kv->full_page_ids != pages) return Status::Err(ErrorCode::InvalidArgument, "v22 dump: slot pages changed");

        out->prompt_len = P;
        out->mtp_plane  = f;
        out->pages      = static_cast<uint32_t>(pages.size());
        out->first_tok  = tok;
        out->mtp_k.resize(static_cast<size_t>(pages.size() * page_kv_bytes));
        out->mtp_v.resize(static_cast<size_t>(pages.size() * page_kv_bytes));
        if (keys_on) out->mtp_pool_idx_keys.resize(static_cast<size_t>(pages.size() * page_key_bytes));
        for (size_t i = 0; i < pages.size(); ++i) {
            const uint64_t pid = static_cast<uint64_t>(pages[i]);
            Q4_TRY(I.stream->copy_d2h_async(out->mtp_k.data() + i * page_kv_bytes,
                                            v.kv_cache_k.slice(pid * page_kv_bytes, page_kv_bytes), page_kv_bytes));
            Q4_TRY(I.stream->copy_d2h_async(out->mtp_v.data() + i * page_kv_bytes,
                                            v.kv_cache_v.slice(pid * page_kv_bytes, page_kv_bytes), page_kv_bytes));
            if (keys_on) {
                Q4_TRY(I.stream->copy_d2h_async(out->mtp_pool_idx_keys.data() + i * page_key_bytes,
                                                v.index_keys.slice(pid * page_key_bytes, page_key_bytes),
                                                page_key_bytes));
            }
        }
        out->mtp_qsa_keys.resize(static_cast<size_t>(st->qsa_keys[f].size));
        Q4_TRY(I.stream->copy_d2h_async(out->mtp_qsa_keys.data(), st->qsa_keys[f], st->qsa_keys[f].size));
        out->mtp_qsa_tail.resize(static_cast<size_t>(tail_bytes));
        Q4_TRY(I.stream->copy_d2h_async(out->mtp_qsa_tail.data(), tail, tail_bytes));
        if (st->spec_xprev.valid()) {
            out->spec_xprev.resize(static_cast<size_t>(st->spec_xprev.size));
            Q4_TRY(I.stream->copy_d2h_async(out->spec_xprev.data(), st->spec_xprev, st->spec_xprev.size));
        }
        return I.stream->synchronize();
    };
    const Status s = body();
    if (I.stream) (void)I.commit_wait();
    I.release(seq, kv, idx);
    return s;
}

} // namespace stator::qwen4
