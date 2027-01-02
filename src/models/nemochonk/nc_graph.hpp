#pragma once

// src/models/nemochonk/nc_graph.hpp — `NemoChonkEngine final`: monomorphic native CUDA (`sm_121a`) engine for
// `NemoChonk-Nano-95B-A7B-Preview` (3-stream wide residual, 32× rank-3 Householder GDP, 8× sparse DSA MQA,
// 4× Dense FFN, 28× Shortcut Latent MXFP4 MoE, built-in 1-layer MTP depth 1..3, TP=1/2 ConnectX-7 RoCEv2,
// CUDA Graph capture/replay).
// Contract: docs/plans/2026-12-25-nemochonk-95b-stator.md.
// Pure C++20 header (zero <cuda_runtime.h>).

#include "nc_config.hpp"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace stator::nemochonk {

// Test-only synchronous generation hook (parity / rows-exact / TP / MTP suites). Runs under the engine's execution
// lock on a dedicated scratch slot; never used by the serving path. On TP = 2 rank 0 broadcasts the call to rank 1.
struct NcDebugOptions {
    uint32_t token_by_token       = 0;  // 1: every prompt row is its own exact R = 1 pass (reference path)
    uint32_t prefill_chunk        = 0;  // rows per prefill chunk (0: engine default)
    uint32_t new_tokens           = 1;  // greedy (T = 0) tokens generated after the prompt (>= 1)
    uint32_t keep_logits          = 0;  // 1: record the full [V] F32 logits of the first generated token
    uint32_t record_prompt_logits = 0;  // 1: record [P, V] F32 logits of every prompt row
    uint32_t use_spec             = 0;  // 1: generate with built-in MTP speculative decoding
};
static_assert(std::is_trivially_copyable_v<NcDebugOptions>, "NcDebugOptions travels as raw bytes to TP rank 1");

struct NcDebugResult {
    std::vector<int32_t> tokens;         // generated tokens (first = argmax at prompt end)
    std::vector<float>   first_logits;   // [V] F32 logits that produced tokens[0] (keep_logits)
    std::vector<float>   prompt_logits;  // [P, V] F32 logits of every prompt row (record_prompt_logits)
    uint64_t             spec_drafts       = 0;
    uint64_t             spec_draft_tokens = 0;
    uint64_t             spec_accepted     = 0;
};

struct NcEngineReport {
    uint32_t slots            = 0;
    uint64_t weight_bytes     = 0;
    uint64_t state_bytes      = 0;
    uint64_t scratch_bytes    = 0;
    uint32_t max_tokens       = 0;
    bool     mtp_on           = false;
    uint32_t mtp_depth        = 0;
    bool     trunk_fp8        = false;
    uint8_t  trunk_quant_mode = 0;
    bool     cuda_graphs_on   = false;
    uint64_t graph_captures   = 0;
    uint64_t graph_launches   = 0;
};

class NemoChonkEngine final : public Engine {
public:
    static Status create(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<NemoChonkEngine>* out);
    ~NemoChonkEngine() override;

    ModelFamily family() const noexcept override { return ModelFamily::NemoChonk; }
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

    // Test hooks
    Status          debug_generate(const std::vector<int32_t>& prompt, const NcDebugOptions& opts, NcDebugResult* out);
    const NcConfig& config() const noexcept;
    NcEngineReport  report() const noexcept;

    struct Impl;

private:
    NemoChonkEngine();
    std::unique_ptr<Impl> impl_;
};

static_assert(std::is_final_v<NemoChonkEngine>, "NemoChonkEngine must be final (AGENTS.md §3.1)");

} // namespace stator::nemochonk
