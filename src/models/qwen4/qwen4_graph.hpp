#pragma once

// src/models/qwen4/qwen4_graph.hpp — `Qwen4Engine final`: the monomorphic Qwen4 forward graph + scheduler (CUDA).
//
// Forward (contract §0–§7): embed -> 4-stream HC -> [PLE before layer ple_layer's attention HC] ->
//   per layer { HcRead -> GDN (chunked WY/UT for prompt rows, recurrent for generated rows) or gated full
//   attention with the QSA indexer (attn_ref for prompt rows, attn_decode for generated rows) -> HcWrite fused in
//   the out projection -> HcRead -> sparse MoE (8-row blocks, HcWrite fused in combine) } -> final mixer -> lm_head.
// Prompt passes run on the absolute 64-token grid (resume granularity 64); every pass boundary except the prompt
// end is a multiple of 64, and the prompt is split at floor64(P) where the prefix snapshot is captured.
// Decode: B <= 16 slots, one R = 1 step per slot (sequential).
//
// Built-in MTP speculative decoding (`SpecMode::Mtp`, contract §8): the 1-layer `mtp.layers.0` drafts K tokens as a chain
// (own KV plane + QSA state); the trunk verifies [anchor, d_1..d_K] in ONE strict rows-exact pass that records the GDN
// replay tape; the GDN state / conv ring / PLE ring / QSA tails commit by flip-or-replay (`gdn_replay`, `ring_commit`).
//   * T = 0  : accept the longest greedy-matching prefix (G1: output is bit-identical to spec off).
//   * T > 0  : exact rejection sampling via `st_dispatch_sample_mode_b` (Philox4x32-10, residual norm(max(0, p - q))).
//
// External DFlash2 speculative decoding (`SpecMode::DFlash`, v25): a 5-layer block-diffusion drafter (`Qwen4DFlashDrafter`)
// lives on rank 0 only, ingests 5 `AttnNext` trunk taps (`target_layer_ids + 1`), proposes K <= 7 drafts (or bypasses
// via CPU suffix lookup), runs vocab-parallel `lm_head` top-16 (on TP = 2: broadcast `[k, H]` + gather `[k, 16]` over
// RoCEv2, merge + `select_chain` on rank 0), and verifies `[anchor, d_1..d_K]` through the exact trunk verify pass.
//
// v23 tensor parallelism (EngineConfig::tp_size = 1 | 2, qwen4_tp.hpp sharding contract):
//   * TP = 1: null collective, never called; the layer bodies are compiled without any TP branch.
//   * TP = 2: each rank holds its head / d_ff shards (half the GDN / attention heads, KV heads, MoE and shared d_ff) and
//     its lm_head vocab rows. Per layer: the mixer out projection (GDN out / attention o) and the MoE combine write
//     plain partial sums, ONE AllReduce [rows, D] each (RoCE, CUDA-graph capturable), then the HcWrite on the reduced y
//     (all hc streams stay bit-identical across ranks). Greedy heads take the exact vocab-parallel argmax (8 B / row /
//     rank on the link); T > 0, logit_bias, Mode B verify and prompt_logprobs all-gather the full logits.
//   * Rank 0 owns the scheduler and broadcasts one TpStepCommand per scheduler action (prefill chunk, decode one /
//     batch, prompt_logprobs / debug_forward, idle heartbeat, Shutdown); rank 1's start() runs a follower thread that
//     replays the same engine functions on mirrored requests (submit / prompt_logprobs are rank-0 only; is_ready()
//     turns false on rank 1 once rank 0's stop() sent Shutdown). Prefix caching is off on TP = 2.
//   * STATOR_NO_V23_TP2_GRAPHS=1 runs TP = 2 steps eagerly (graphs stay on by default).
//
// Hot-path rules (AGENTS.md §3.1): no virtual calls, std::function, per-layer heap allocation or string lookups
// inside a pass (weights resolved to POD views at load, scratch preallocated, KV views cached per pass). Kernels run
// eagerly on one CudaStream (CUDA Graph capture is a later optimisation; the control-block indirection it needs is not
// yet in place). Pure C++ header (no <cuda_runtime.h>).

#include "qwen4_config.hpp"
#include "qwen4_weights.hpp"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace stator::qwen4 {

// Test-only synchronous forward hook (G1 / parity / resume suites). Runs on the caller thread under the engine's
// execution lock; never used by the serving path.
struct DebugForwardOptions {
    bool     use_prefix_cache = false; // lookup_and_restore before the prompt + capture at floor64(P)
    bool     all_logits       = false; // logits of every evaluated prompt row (else only the last prompt row)
    bool     collect_layers    = false; // per-layer X (after the MoE HcWrite) + final mixer output for prompt rows
    bool     collect_decisions = false; // discrete QSA selections & MoE route ids for prompt rows
    uint32_t greedy_tokens     = 0;     // greedy R = 1 decode steps after the prompt (logits of each recorded)
    uint32_t verify_rows      = 0;     // after the prompt + greedy tokens: R-row strict verify pass over the next
                                       // `verify_rows` greedy tokens (G0: row t must equal the R = 1 decode at pos0 + t)
};

struct DebugForwardResult {
    uint32_t cached_tokens = 0;              // resume cursor from the prefix cache (0 = cold)
    uint32_t first_row     = 0;              // first evaluated prompt row (== cached_tokens)
    bool     from_ram      = false;
    bool     from_ssd      = false;
    std::vector<float>    logits;            // [rows, V] F32 (all_logits) or [1, V] (last prompt row)
    std::vector<std::vector<uint16_t>> layer_x; // [L][rows * hc * D] BF16 (collect_layers)
    std::vector<uint16_t> final_h;           // [rows, D] BF16 (collect_layers)
    std::vector<std::vector<uint32_t>> qsa_count;  // [num_full][rows] UINT32_MAX when dense (collect_decisions)
    std::vector<std::vector<int32_t>>  qsa_sel;    // [num_full][rows * budget_groups] (collect_decisions)
    std::vector<std::vector<int32_t>>  router_ids; // [num_layers][rows * top_k] (collect_decisions)
    std::vector<int32_t>  gen_tokens;        // first token = argmax of the last prompt row, then greedy steps
    std::vector<float>    gen_logits;        // [greedy_tokens, V] logits of each decode step
    // verify_rows > 0: R-row strict verify pass over `verify_ids`; `verify_logits` is [R, V] F32 and
    // `decode_logits` the matching R = 1 decode logits recomputed from the same committed state (G0 rows-exact).
    std::vector<int32_t>  verify_ids;
    std::vector<float>    verify_logits;
    std::vector<float>    decode_logits;
};

struct EngineMemoryReport {
    uint64_t slot_wired_bytes    = 0; // one Qwen4SlotState (wired part)
    uint64_t scratch_bytes       = 0;
    uint32_t pass_rows           = 0;
    uint32_t slots               = 0;
    bool     spec_mtp            = false;
    bool     spec_dflash         = false;
    bool     spec_solospec       = false;
    bool     spec_dual_drafter   = false;
};

class Qwen4Engine final : public Engine {
public:
    // Returns Unsupported for anything but a Qwen4 v2 bundle (e.g. a peeked v0 / v1 header).
    static Status create(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Qwen4Engine>* out);
    ~Qwen4Engine() override;

    ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
    Status start() override;
    void   stop() override;
    bool   is_ready() const noexcept override;
    Status submit(GenerationRequest req, TokenCallback on_event) override;
    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                PromptLogprobsResult* out) override;
    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override;
    armature::RuntimeAbFlags runtime_ab_flags() const override;
    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override;
    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    // ---- test hooks ----------------------------------------------------------------------------------------
    Status             debug_forward(const std::vector<int32_t>& ids, const DebugForwardOptions& opts,
                                     DebugForwardResult* out);
    ResidencyAudit     residency_audit() const;
    uint64_t           unwired_bytes_overlapping_engine_buffers() const;
    const Qwen4Config& config() const noexcept;
    EngineMemoryReport memory_report() const noexcept;

    struct Impl;

private:
    Qwen4Engine();
    std::unique_ptr<Impl> impl_;
};

static_assert(std::is_final_v<Qwen4Engine>, "Qwen4Engine must be final (AGENTS.md §3.1: monomorphic hot path)");

} // namespace stator::qwen4
