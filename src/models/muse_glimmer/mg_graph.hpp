#pragma once

// src/models/muse_glimmer/mg_graph.hpp — `MuseGlimmerEngine final`: the monomorphic Muse-Glimmer-1.5-30B-NVFP4 forward
// graph + scheduler (CUDA). Contract: docs/plans/2026-12-18-muse-glimmer-15-contract.md.
//
// Every device op is a launcher of kernels/mg_kernels.hpp (mg-kernels, read-only), the shared `st_dispatch_sample_*`
// sampler (stator/kernels.hpp), a CollectiveBackend collective, or a CudaStream copy.
//
// Forward (§3), per rank, exact passes R = 1..16 (decode / verify / strict prefill) or prefill chunks (mg_mma path):
//   h = RMSNorm_noscale(dequant(embed[tok]), 1e-5)                                  (target only; DFlash-2: raw embed)
//   per layer l:  x = CRMS(h, input_ln, 1e-5)
//                 Q|G = q_proj|gate_proj(x) [Hq_l*128], K|V = k_proj|v_proj(x) [Hkv_l*128]   (NVFP4 GEMV / GEMM)
//                 Q = RMS_noscale(Q) * 3.87, K = RMS_noscale(K); RoPE(theta 5e5) iff layer_rope_theta[l] > 0
//                 SWA layers: attention over ring history (p < hist) + the step's K/V (p >= hist), window
//                   [pos - 2047, pos]; mg_swa_kv_write_exact commits the step rows to the ring AFTER attention
//                 Full layers: K/V -> per-slot pages of the full-attention pool (token-major page [256, Hkv_l, 128]),
//                   written BEFORE attention over [0, pos]
//                 attn = softmax(Q K^T / sqrt(128)) V (GQA 16:1) * sigmoid(G) -> o_proj partial -> AllReduce (TP=2)
//                 h += CRMS(attn, post_attn_ln, 1e-8); x = CRMS(h, pre_ff_ln, 1e-5)
//                 h += CRMS(down(silu(gate(x)) * up(x)) -> AllReduce (TP=2), post_ff_ln, 1e-8)
//                 tap_slot[l] >= 0: export h (DFlash-2 context, Wave 2)
//   h = RMS(h, norm, 1e-5) (x * w); logits_local = lm_head_local(h) [V/tp];
//   T = 0: argmax on raw logits (softcap is monotonic) merged across ranks by (max, lowest global id);
//   T > 0 / prompt_logprobs: logits = 20 * tanh(logits * 0.19611613513818404 / 20) on the gathered full vocab.
// AllReduces per token: 2 per layer (o_proj, down_proj) + the vocab merge.
//
// Speculative decoding: SpecMode::Off or SpecMode::DFlash (DFlash-2 drafter, mg_dflash.hpp). With DFlash the tap hook
//   exports the post-layer residual of the drafter's target_layer_ids (+ STATOR_MG_DFLASH_TAP_OFFSET) interleaved as
//   [rows, T * D]. One speculative step = drafter propose (k <= 15) -> ONE rows-exact verify pass of R = k + 1 rows
//   whose SWA K / V go to per-layer step buffers (deferred commit: rings untouched) -> greedy acceptance (T = 0) or
//   exact Mode B rejection sampling (T > 0, k <= 7) -> per-token emit with the --spec off stop / cancel / length rules
//   -> commit pass writing ONLY the emitted rows into the SWA rings (mg_swa_kv_write_exact n_commit) -> drafter ingest
//   of those rows' taps. Verify / commit passes are CUDA graphs keyed (step 2 | 3, R, slot), refreshed by one H2D.
//
// CUDA graphs: every exact pass is captured per (slot, R, head kind); positions / extents / token ids live in ONE
//   device MgStepMetaDev + ids block refreshed by a single async H2D before cudaGraphLaunch (zero recapture).
// TP = 2: rank 0 schedules and broadcasts one command per action; rank 1 mirrors every pass. AllReduce (F32) after
//   o_proj and down_proj; the vocab-sharded lm_head merges per-rank argmax records (all_gather) or gathers the full
//   F32 logits for T > 0 / prompt_logprobs (softcap applied on the gathered logits).
//
// Hot path (AGENTS.md §3.1): no virtual calls, no std::function, no heap allocation or string lookups inside a pass.
// Pure C++ header (no <cuda_runtime.h>).

#include "mg_config.hpp"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace stator::muse_glimmer {

// Test-only synchronous generation hook (parity / rows-exact / TP suites). Runs under the engine's execution lock on a
// dedicated scratch slot; never used by the serving path. On TP = 2 rank 0 broadcasts the call to rank 1.
struct MgDebugOptions {
    uint32_t token_by_token       = 0;  // 1: every prompt row is its own exact R = 1 pass (reference path)
    uint32_t prefill_chunk        = 0;  // rows per prefill chunk (0: engine default)
    uint32_t new_tokens           = 1;  // greedy (T = 0) tokens generated after the prompt (>= 1)
    uint32_t keep_logits          = 0;  // 1: record the full softcapped logits of the first generated token
    uint32_t verify_rows          = 0;  // > 0: run the last `verify_rows` (<= 16) prompt rows as ONE exact pass
    uint32_t record_prompt_logits = 0;  // 1 (with token_by_token): softcapped logits of every prompt row
    uint32_t use_spec             = 0;  // 1: generate with DFlash-2 speculative steps (engine in SpecMode::DFlash)
};
static_assert(std::is_trivially_copyable_v<MgDebugOptions>, "MgDebugOptions travels as raw bytes to TP rank 1");

struct MgDebugResult {
    std::vector<int32_t> tokens;         // generated tokens (first = argmax at the prompt end)
    std::vector<float>   first_logits;   // [V] softcapped logits that produced tokens[0] (keep_logits)
    std::vector<float>   verify_logits;  // [verify_rows, V] softcapped logits of the verify pass rows
    std::vector<float>   prompt_logits;  // [P, V] softcapped logits of every prompt row (record_prompt_logits)
    uint64_t             spec_drafts       = 0;  // use_spec: verify passes with >= 1 draft token
    uint64_t             spec_draft_tokens = 0;  // use_spec: draft tokens proposed
    uint64_t             spec_accepted     = 0;  // use_spec: draft tokens accepted
    uint32_t             cached_tokens     = 0;  // prefix-cache tokens restored before prefill
};

struct MgEngineReport {
    uint32_t slots          = 0;
    uint64_t weight_bytes   = 0;
    uint64_t ring_bytes     = 0;  // MgSwaRingPool (all slots)
    uint64_t paged_kv_bytes = 0;  // full-attention pages (all slots)
    uint64_t scratch_bytes  = 0;
    uint32_t max_pass_rows  = 0;
    bool     dflash_on      = false;
    bool     prefix_cache_on = false;
    bool     cuda_graphs_on = false;
    uint64_t graph_captures = 0;
    uint64_t graph_launches = 0;
    uint64_t batch_tree_steps = 0;        // Wave 12 cross-slot batched tree verify steps executed
    uint64_t batch_tree_slots_total = 0;  // total slots verified across batched tree steps
    uint32_t batch_tree_graph_captures = 0;
    bool     r2_batch_sweep_enabled = false;     // Round 2 single-sweep batched DFlash propose active
    uint64_t r2_batch_propose_calls = 0;         // Round 2 multi-slot propose_batch calls executed
    uint64_t r2_batch_propose_sweeps = 0;        // Round 2 single-sweep body_batch executions
    uint64_t r2_batch_ingest_calls = 0;          // Round 2 multi-slot ingest_batch single-sweep calls
    uint64_t r2_in_batch_morph_slots = 0;        // Round 2 MorphSpec/suffix slots verified in-batch inside BatchTree
    uint64_t r2_multi_graft_branches = 0;        // Round 2 multi-graft branches returned by propose_multi_grafts
    uint64_t r2_multi_graft_nodes = 0;           // Round 2 multi-graft nodes placed into adaptive32 trees
    uint64_t r2_busy_chunk_prefills = 0;         // Round 2 prefill passes throttled by busy_chunk
    uint64_t r2_busy_chunk_batched_prefills = 0; // Round 2 throttled prefill passes taking the >16-row batched path
    uint64_t r2_tail128_absorbs = 0;             // Round 2 prefill passes absorbing a 65..128-row prompt tail
    uint64_t c2r2_burst_drain_prefills = 0;      // C2R2 full-chunk prefill passes run while burst peers were decoding
    uint64_t c2r2_async_commits = 0;             // C2R2 batch tree commits overlapped on the aux stream
    uint32_t spec_k         = 0;  // DFlash-2 max draft length (1..15; 0 when off)
    uint64_t dflash_bytes   = 0;  // drafter device bytes (weights + KV rings + workspace)
    uint64_t dflash_graph_captures = 0;
    uint64_t dflash_graph_launches = 0;
};

class MuseGlimmerEngine final : public Engine {
public:
    // Unsupported for anything but a MuseGlimmer v2 bundle; InvalidArgument on TP / spec / config mismatches.
    static Status create(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<MuseGlimmerEngine>* out);
    ~MuseGlimmerEngine() override;

    ModelFamily family() const noexcept override { return ModelFamily::MuseGlimmer; }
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

    // ---- test hooks -----------------------------------------------------------------------------------------------
    Status          debug_generate(const std::vector<int32_t>& prompt, const MgDebugOptions& opts, MgDebugResult* out);
    const MgConfig& config() const noexcept;
    MgEngineReport  report() const noexcept;

    struct Impl;

private:
    MuseGlimmerEngine();
    std::unique_ptr<Impl> impl_;
};

static_assert(std::is_final_v<MuseGlimmerEngine>, "MuseGlimmerEngine must be final (AGENTS.md §3.1: monomorphic hot path)");

} // namespace stator::muse_glimmer
