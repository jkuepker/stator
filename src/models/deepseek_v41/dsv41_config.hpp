#pragma once

// src/models/deepseek_v41/dsv41_config.hpp — DeepSeek-V4.1-Flash-1214 model geometry decoded from the `.stator` v2
// JSON metadata (HF `config.json` fields, either top-level or under `text_config` / `config` / `dims`, plus the
// `tp_rank` / `tp_size` of the pre-sharded per-rank bundle written by the dsv41 packer).
//
// Authoritative spec: docs/plans/2026-12-16-deepseek-v41-math-contracts.md (§0 geometry, §3.1 topology, §3.7 CED).
//
// Every omitted key takes its exact 1214 value. Synthetic test configs may shrink everything the frozen kernels
// (kernels/dsv41_kernels.hpp) do NOT hardcode: layer count / encoder split / per-layer topology lists, attention heads
// (whole groups of 8), q_lora_rank, vocab, routed experts / top-k, moe_intermediate_size, DSpark layer count and noise
// token. Dimensions the kernels hardcode are validated to their 1214 values (hidden 5120, head_dim 512 = 448 + 64,
// o_lora_rank 1024, index heads 32 x 128 / top-512, hc_mult 4, Engram 24 x 256, DSpark block 5 / markov rank 256).
//
// Pure C++ (no CUDA types).

#include "dsv41_constants.hpp"

#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace stator::deepseek_v41 {

inline constexpr uint32_t kDsv41FamilyConfigVersion = 1;
inline constexpr uint32_t kDsv41MaxTpSize           = 2;
inline constexpr uint32_t kDsv41HeadsPerGroup       = kOGroupInDim / kHeadDim;  // 8 heads per wo_a group
inline constexpr uint32_t kDsv41CedKeepMax          = kSlidingWindow - 1u;      // 127 stashed rows entering layer 20
inline constexpr uint32_t kDsv41MaxTopK             = 16;                       // router top-k upper bound (sanity)
inline constexpr uint32_t kDsv41MaxRatio2           = 8;   // ratio-2 kv sources (carry tapes per verify; 1214: 3)
inline constexpr uint32_t kDsv41MaxEngramLayers     = 8;   // Engram layers prefetched per pass (1214: 2)

struct Dsv41Config {
    // ---- trunk ----------------------------------------------------------------------------------------------------
    uint32_t vocab_size          = kVocabSize;
    uint32_t hidden_size         = kHiddenSize;
    uint32_t num_layers          = kNumLayers;
    uint32_t num_encoder_layers  = kNumEncoderLayers;   // CED split: layers [0, E) encoder, [E, L) decoder
    uint32_t num_heads           = kNumHeads;
    uint32_t num_kv_heads        = kNumKvHeads;
    uint32_t head_dim            = kHeadDim;
    uint32_t qk_rope_head_dim    = kRopeDim;
    uint32_t q_lora_rank         = kQLoraRank;
    uint32_t o_lora_rank         = kOLoraRank;
    uint32_t o_groups            = kOGroups;            // num_heads / 8
    uint32_t sliding_window      = kSlidingWindow;
    uint32_t max_position_embeddings = kMaxPositionEmb;
    float    rms_norm_eps        = kRmsNormEps;

    // ---- CSA2 topology (per layer, §3.1) ---------------------------------------------------------------------------
    std::vector<uint32_t> compress_ratios;              // [num_layers] 0 (SWA only), 1 or 2
    std::vector<uint32_t> kv_source_layer_ids;          // layers owning a compressor + compressed KV + index keys
    std::vector<uint32_t> index_source_layer_ids;       // layers running their own lightning indexer
    int32_t               candidate_source_layer_id = static_cast<int32_t>(kCandSourceLayer);  // -1 = none
    uint32_t index_n_heads       = kIndexNumHeads;
    uint32_t index_head_dim      = kIndexHeadDim;
    uint32_t index_topk          = kIndexTopK;

    // ---- mHC --------------------------------------------------------------------------------------------------------
    uint32_t hc_mult             = kHcStreams;
    uint32_t hc_sinkhorn_iters   = kHcSinkhornIters;

    // ---- MoE (§4) ---------------------------------------------------------------------------------------------------
    uint32_t n_routed_experts    = kNumRoutedExperts;
    uint32_t num_experts_per_tok = kTopKExperts;
    uint32_t n_shared_experts    = kNumSharedExperts;
    uint32_t moe_intermediate_size = kMoeInterSize;
    float    routed_scaling_factor = kRoutedScaleFactor;
    float    swiglu_limit        = kSwigluLimit;

    // ---- Engram (§5) ------------------------------------------------------------------------------------------------
    std::vector<uint32_t> engram_layer_ids;             // default {1, 14}
    uint64_t engram_vocab_size   = 16000000;            // prime search base per (layer, order)
    uint32_t engram_max_ngram    = kEngramMaxNgram;
    uint32_t engram_n_heads      = kEngramHeadsPerOrd;
    uint32_t engram_head_dim     = kEngramHeadDim;
    uint32_t engram_compressed_vocab = kEngramCompVocab;
    uint32_t engram_pad_token_id = kEngramPadTokenId;

    // ---- DSpark (§6) ------------------------------------------------------------------------------------------------
    uint32_t dspark_num_layers   = kDsparkNumLayers;    // num_nextn_predict_layers (mtp.0 .. mtp.N-1)
    uint32_t dspark_block_size   = kDsparkBlockSize;
    int32_t  dspark_noise_token_id = kDsparkNoiseTokenId;
    uint32_t dspark_markov_rank  = kDsparkMarkovRank;
    uint32_t dspark_n_routed_experts = kDsparkNumExperts;
    uint32_t dspark_num_experts_per_tok = kDsparkTopK;
    std::vector<uint32_t> dspark_target_layer_ids;      // default {37, 38, 39}

    // ---- tokens -----------------------------------------------------------------------------------------------------
    int32_t bos_token_id   = kBosTokenId;
    int32_t eos_token_id   = kEosTokenId;
    int32_t pad_token_id   = kPadTokenId;
    int32_t image_token_id = kImageTokenId;

    // ---- tensor parallelism (pre-sharded per-rank bundle) -----------------------------------------------------------
    uint32_t tp_size = 1;
    uint32_t tp_rank = 0;

    // ---- derived by finalize_dsv41_config ---------------------------------------------------------------------------
    std::vector<LayerTopology> topo;                    // [num_layers]
    std::vector<int32_t>       kv_source_ratio;         // [kv sources] compress ratio of each kv source
    std::vector<int32_t>       kv_slot_ratio2_index;    // [kv sources] index among ratio-2 kv sources, else -1
    uint32_t num_ratio2_sources = 0;                    // ratio-2 compressor carries (1214: 3 = layers 2, 8, 14)
    bool     is_1214     = false;                       // full 1214 geometry (every contract §0 value)
    std::string json_sha;                               // hex BLAKE3 of the JSON metadata ("" for synthetic configs)

    // ---- per-rank (local) geometry ----------------------------------------------------------------------------------
    uint32_t local_heads() const noexcept { return num_heads / tp_size; }
    uint32_t local_groups() const noexcept { return local_heads() / kDsv41HeadsPerGroup; }
    uint32_t vocab_local() const noexcept { return vocab_size / tp_size; }
    int32_t  vocab_lo() const noexcept { return static_cast<int32_t>(tp_rank * vocab_local()); }
    uint32_t inter_local() const noexcept { return moe_intermediate_size / tp_size; }
    uint32_t engram_cols() const noexcept { return (engram_max_ngram - 1u) * engram_n_heads; }         // 24
    uint32_t engram_cols_local() const noexcept { return engram_cols() / tp_size; }                     // 12 @ TP=2
    uint32_t num_kv_sources() const noexcept { return static_cast<uint32_t>(kv_source_layer_ids.size()); }
    uint32_t num_engram_layers() const noexcept { return static_cast<uint32_t>(engram_layer_ids.size()); }
    bool     ced_enabled() const noexcept { return num_encoder_layers > 0 && num_encoder_layers < num_layers; }
    bool     dspark_present() const noexcept { return dspark_num_layers > 0; }
};

// The exact 1214 configuration (finalized: topology built, every invariant checked).
Dsv41Config make_dsv41_1214_config();

// Builds `topo` / kv-source tables from the lists and validates every kernel / TP invariant (FormatError naming the
// violated rule). Idempotent. Called by both parsers; tests call it on hand-built configs.
Status finalize_dsv41_config(Dsv41Config* c);

// Parse a raw JSON document (bundle metadata or a bare HF config). Keys are looked up under, in order:
// "/text_config/", "/config/text_config/", "/config/", "/hf_config/text_config/", "/hf_config/", "/dims/", "/".
// `tp_rank` / `tp_size` are read from "/tp_rank", "/tp_size", "/tp/rank", "/tp/size" (default 0 / 1).
Status parse_dsv41_config_json(std::string_view json, Dsv41Config* out);

// Parse + validate the v2 bundle JSON metadata of a DeepSeek-V4.1 bundle (family must be DeepSeekV41).
Status parse_dsv41_config(const BundleInfo& info, Dsv41Config* out);

// Cross-check the engine's TP request against the bundle's embedded shard identity (a pre-sharded per-rank bundle
// can only serve the (rank, size) it was cut for). `bundle_tp_size == 1` bundles serve TP = 1 only.
Status check_dsv41_tp(const Dsv41Config& c, uint32_t tp_size, uint32_t tp_rank);

// ---- CED bounded-replay prefill boundary math (contract §3.7) --------------------------------------------------------
struct CedPlan {
    uint32_t n           = 0;  // prompt tokens
    uint32_t prefill_end = 0;  // n - 1 (rows [0, n - 1) are prefilled; token n - 1 is the first decode row)
    uint32_t r0          = 0;  // max(0, n - 128): decoder replay lower bound / decoder SWA clamp
    uint32_t keep        = 0;  // min(n - 1, 127) == prefill_end - r0 stashed rows entering the first decoder layer
};
CedPlan compute_ced_plan(uint32_t n) noexcept;

// Intersection of a prefill chunk [chunk_lo, chunk_hi) with the stash window [r0, prefill_end).
// Returns false (and *len = 0) when they do not overlap; otherwise *src_row = first chunk row, *dst_row = stash row.
bool ced_stash_overlap(const CedPlan& p, uint32_t chunk_lo, uint32_t chunk_hi, uint32_t* src_row, uint32_t* dst_row,
                       uint32_t* len) noexcept;

} // namespace stator::deepseek_v41
