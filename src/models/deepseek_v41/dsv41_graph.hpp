#pragma once

// src/models/deepseek_v41/dsv41_graph.hpp — `DeepSeekV41Engine final`: the monomorphic DeepSeek-V4.1-Flash-1214 forward
// graph + scheduler (CUDA). Contract: docs/plans/2026-12-16-deepseek-v41-math-contracts.md.
//
// Forward (§2–§5): embed -> 4 replicated mHC streams -> per layer { [Engram (layers 1, 14): post-only -> gated fusion]
//   -> mHC site/boundary -> CSA2 attention (wq_a/q_norm/wq_b, wkv/kv_norm, RoPE/YaRN, 584 B SWA ring write, ratio-2/1
//   compressor + index keys on kv-source layers, hierarchical lightning indexer, sink attention + inverse RoPE, grouped
//   wo_a + wo_b partial) -> mHC boundary (rank-0-first partial sum) -> MoE (sqrtsoftplus/noaux_tc router, 384 routed
//   top-6 + shared, asymmetric SwiGLU) } -> final boundary -> RMSNorm -> vocab-parallel head.
//
// Prefill (§3.7 CED bounded replay): chunks over [0, n-1) run encoder layers [0, E) + the first decoder layer's mHC site
//   and compressor only, stashing the last min(n-1, 127) rows entering layer E; one decoder replay over [R_0, n-1),
//   R_0 = max(0, n-128), with comp_done and the decoder SWA clamp min_swa_pos = R_0 (collecting DSpark taps); token n-1
//   is the first full R = 1 decode row. Encoder chunks overlapping [R_0, n-1) also compute + stash the DSpark taps of
//   tap layers <= E, restored before the replay (the replay never visits layers < E). The non-CED "full" prefill
//   clamps its decoder SWA window at R_0 as well, so CED == full == token-by-token prefill bit-for-bit for every n
//   (strict_rows_exact). prompt_logprobs runs every prompt row through all layers unclamped instead.
//
// Speculative decoding: SpecMode::DSpark (3-layer mtp.0..2 5-token parallel block drafter + Markov / confidence head),
//   SpecMode::SuffixOnly (prompt + output copy drafting), SpecMode::Off. Verify = one rows-exact pass of 1 + K rows
//   (R <= 8), lossless greedy (T = 0) or Mode B (T > 0, shared Philox sampler); state commit via Dsv41KvState.
//
// TP = 2: pre-sharded per-rank bundles; rank 0 owns the scheduler and broadcasts one compact command per scheduler
//   action (CollectiveBackend::broadcast_bytes); rank 1 runs a headless follower executing identical passes and
//   collectives. All partial sums are AllGathers summed rank-0-first inside the mHC kernels (bit-identical streams).
//
// CUDA graphs: steady-state R = 1 decode and R = 2..8 verify target passes are captured per (slot, R) when
//   cfg.enable_cuda_graphs and STATOR_NO_DS41_CUDA_GRAPHS is unset; every per-step input lives in pinned-mapped
//   metadata buffers written by the host before launch (zero recapture as context grows; a compressed-pool regrowth
//   drops every graph). DSpark draft blocks (mtp.0..2 + head + candidate gather) and DSpark context commits (n <= 8)
//   are captured too (STATOR_NO_DS41_DRAFT_GRAPHS=1 rollback): the draft block's SWA rows sit at fixed slots 0..4 of a
//   dedicated 5-record ring (csa2_attention's by-value block_start_pos = 0), and the Markov kernel (anchor by value)
//   runs eagerly after the replay. Batched decode passes run eagerly.
//
// Batched decode (STATOR_NO_DS41_BATCH_DECODE=1 rollback): 2..4 greedy streams share ONE target pass (R <= 8, per-stream
//   draft budget 8 / B - 1); the KV-state-touching CSA2 steps loop over the streams, everything else runs once.
//
// Profiling: STATOR_DS41_PROFILE=1 prints per-stage ms ([ds41-prof r0]) after every prefill action and every 16 decode
//   steps (stream-synchronised stage timers; disabled inside graph captures; zero work when unset).
//
// Hot path (AGENTS.md §3.1): no virtual calls, no std::function, no heap allocation or string lookups inside a pass.
// Pure C++ header (no <cuda_runtime.h>).

#include "dsv41_config.hpp"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace stator::deepseek_v41 {

// Test-only synchronous generation hook (G1 / CED / parity suites). Runs under the engine's execution lock on a
// dedicated scratch slot; never used by the serving path. On TP = 2 rank 0 broadcasts the call to rank 1.
struct Dsv41DebugOptions {
    bool     ced_prefill    = true;   // CED bounded replay (false: every prompt row through all layers, decoder SWA
                                      // clamped at R_0 = CED-equivalent)
    bool     token_by_token = false;  // every prompt row as its own R = 1 full decode pass (reference path)
    uint32_t prefill_chunk  = 0;      // rows per encoder chunk (0: engine default)
    uint32_t new_tokens     = 1;      // greedy (T = 0) tokens to generate after the prompt (>= 1)
    bool     use_spec       = false;  // generate with the engine's configured spec mode (else plain R = 1 decode)
    bool     keep_logits    = false;  // record the full logits of the first generated token
};

struct Dsv41DebugResult {
    std::vector<int32_t> tokens;        // generated tokens (first = argmax at prompt end)
    std::vector<float>   first_logits;  // [V] logits that produced tokens[0] (keep_logits)
    uint32_t             r0            = 0;
    uint32_t             spec_steps    = 0;
    uint32_t             spec_drafted  = 0;
    uint32_t             spec_accepted = 0;
};

struct Dsv41EngineReport {
    uint32_t slots            = 0;
    uint64_t slot_state_bytes = 0;
    uint64_t scratch_bytes    = 0;
    uint32_t pass_rows        = 0;
    bool     dspark_on        = false;
    bool     suffix_on        = false;
    bool     engram_on        = false;
    bool     cuda_graphs_on   = false;
    uint64_t graph_captures   = 0;
    uint64_t graph_launches   = 0;
    bool     draft_graphs_on  = false;
    bool     batch_decode_on  = false;
    bool     profile_on       = false;
    uint64_t batched_steps    = 0;   // batched multi-stream decode passes
    uint64_t batched_rows     = 0;
    bool     batch_graphs_on  = false;  // Wave 7: B = 2..4 passes use captured graphs
    uint64_t batched_graph_steps = 0;   // batched passes that ran as a graph (capture or replay)
    bool     tc_router_on     = false;
    bool     mhc_l2_on        = false;
    uint64_t kv_regrows       = 0;   // compressed-pool regrowths (each drops the captured graphs)
    uint32_t kv_cap_max       = 0;   // largest compressed-pool capacity (positions) over the slots
};

class DeepSeekV41Engine final : public Engine {
public:
    // Unsupported for anything but a DeepSeekV41 v2 bundle; InvalidArgument on TP / spec / config mismatches.
    static Status create(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<DeepSeekV41Engine>* out);
    ~DeepSeekV41Engine() override;

    ModelFamily family() const noexcept override { return ModelFamily::DeepSeekV41; }
    Status start() override;
    void   stop() override;
    bool   is_ready() const noexcept override;
    Status submit(GenerationRequest req, TokenCallback on_event) override;
    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                PromptLogprobsResult* out) override;
    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override;
    armature::RuntimeAbFlags runtime_ab_flags() const override;
    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    // ---- test hooks -----------------------------------------------------------------------------------------------
    Status             debug_generate(const std::vector<int32_t>& prompt, const Dsv41DebugOptions& opts,
                                      Dsv41DebugResult* out);
    // TP = 1, SpecMode::DSpark only: prefill `prompt` (CED), run one plain decode step, overwrite the TARGET-pass
    // grouped-attention permutation metadata exactly as an R = `prior_rows` target pass leaves it (0 / 1 = untouched),
    // then run ONE DSpark draft block at P = seq_len. The 5 drafts and confidences must not depend on `prior_rows`
    // (regression for review-engine C1: draft blocks use their own constant R = 5 permutations).
    Status             debug_dspark_probe(const std::vector<int32_t>& prompt, uint32_t prior_rows,
                                          std::vector<int32_t>* drafts, std::vector<float>* confs);
    // Same, with the prefill selected by `opts` (ced_prefill / token_by_token / prefill_chunk; other fields ignored).
    // CED and the CED-equivalent full prefill (decoder SWA clamped at R_0) must give 0-bit-identical drafts (review:
    // CED tap poisoning when a DSpark tap layer lies in the encoder).
    Status             debug_dspark_probe(const std::vector<int32_t>& prompt, const Dsv41DebugOptions& opts,
                                          uint32_t prior_rows, std::vector<int32_t>* drafts, std::vector<float>* confs);
    const Dsv41Config& config() const noexcept;
    Dsv41EngineReport  report() const noexcept;

    struct Impl;

private:
    DeepSeekV41Engine();
    std::unique_ptr<Impl> impl_;
};

static_assert(std::is_final_v<DeepSeekV41Engine>, "DeepSeekV41Engine must be final (AGENTS.md §3.1: monomorphic hot path)");

} // namespace stator::deepseek_v41
