#pragma once

// src/models/muse_glimmer/mg_config.hpp — Muse-Glimmer-1.5 model geometry decoded from the `.stator` v2 JSON metadata
// (HF `config.json` fields either top-level or under `text_config` / `config` / `hf_config` / `dims`), plus the engine's
// runtime tensor-parallel identity (the loader slices a FULL bundle per rank; see mg_weights.hpp).
//
// Authoritative spec: docs/plans/2026-12-18-muse-glimmer-15-contract.md (§1 geometry, §3 math, §4 tokens, §5 taps).
//
// Every omitted key takes its exact Muse-Glimmer-1.5 value. Synthetic test configs may shrink every dimension (layers,
// hidden, heads, head_dim, window, intermediate, vocab) as long as the NVFP4 / TP invariants checked by
// `finalize_mg_config` hold; special token ids must then be set explicitly inside the shrunken vocab
// (`make_mg_synthetic_config` does this).
//
// Pure C++ (no CUDA types).

#include "mg_constants.hpp"

#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace stator::muse_glimmer {

inline constexpr uint32_t kMgFamilyConfigVersion = 1;
inline constexpr uint32_t kMgMaxTpSize           = 2;
inline constexpr uint32_t kMgMaxLayers           = 256;
inline constexpr uint32_t kMgMaxHeadDim          = 256;

// Optional ModelOpt W4A4 activation scales (`input_scale`) of the MLP linears of one layer (0 = absent => W4A16).
struct MgLayerInputScales {
    float gate = 0.0f;
    float up   = 0.0f;
    float down = 0.0f;
};

struct MgConfig {
    // ---- geometry (contract §1) -------------------------------------------------------------------------------------
    uint32_t vocab_size              = muse_glimmer::vocab_size;
    uint32_t hidden_size             = muse_glimmer::hidden_size;
    uint32_t num_layers              = muse_glimmer::num_layers;
    uint32_t num_q_heads             = muse_glimmer::num_q_heads;
    uint32_t num_kv_heads            = muse_glimmer::num_kv_heads;
    uint32_t head_dim                = muse_glimmer::head_dim;
    uint32_t sliding_window          = muse_glimmer::sliding_window;
    uint32_t intermediate_size       = muse_glimmer::intermediate_size;
    uint32_t max_position_embeddings = muse_glimmer::max_position_embeddings;
    bool     tie_word_embeddings     = false;  // must stay false (separate lm_head)

    // ---- numerics (contract §3) -------------------------------------------------------------------------------------
    float rms_norm_eps        = muse_glimmer::rms_norm_eps;
    float post_norm_eps       = muse_glimmer::post_norm_eps;
    float qk_scale_factor     = muse_glimmer::qk_scale_factor;
    float rope_theta          = muse_glimmer::rope_theta;
    float output_multiplier   = muse_glimmer::output_multiplier;
    float final_logit_softcap = muse_glimmer::final_logit_softcap;

    // ---- per-layer topology ([num_layers]; defaults from the l % 4 == 3 rule) -----------------------------------------
    std::vector<uint8_t> layer_is_full;     // 1 = full attention (paged KV), 0 = SWA (ring KV)
    std::vector<float>   layer_rope_theta;  // RoPE theta per layer; 0 = NoPE (default: full layers)

    // ---- DFlash-2 taps (contract §5) ----------------------------------------------------------------------------------
    std::vector<uint32_t> tap_layer_ids;    // default {1, 13, 25, 37, 49} filtered to < num_layers

    // ---- special tokens (contract §4) --------------------------------------------------------------------------------
    int32_t bos_token_id         = muse_glimmer::bos_token_id;
    int32_t eos_token_id         = muse_glimmer::eos_token_id;
    int32_t eom_token_id         = muse_glimmer::eom_token_id;
    int32_t eot_token_id         = muse_glimmer::eot_token_id;
    int32_t pad_token_id         = muse_glimmer::pad_token_id;
    int32_t start_token_id       = muse_glimmer::start_token_id;
    int32_t message_token_id     = muse_glimmer::message_token_id;
    int32_t dflash_mask_token_id = muse_glimmer::dflash_mask_token_id;
    std::vector<int32_t> stop_token_ids;    // default {eos, eot}

    // ---- optional W4A4 activation scales ([num_layers] or empty) --------------------------------------------------------
    std::vector<MgLayerInputScales> input_scales;

    // ---- tensor parallelism --------------------------------------------------------------------------------------------
    uint32_t tp_size        = 1;  // engine runtime TP degree (EngineConfig::tp_size)
    uint32_t tp_rank        = 0;
    uint32_t bundle_tp_size = 1;  // 1 = full bundle (sliced at load); == tp_size => pre-sharded per-rank bundle
    uint32_t bundle_tp_rank = 0;

    // ---- derived by finalize_mg_config ---------------------------------------------------------------------------------
    std::vector<int32_t> swa_index;   // [num_layers] dense SWA ring index, -1 on full layers
    std::vector<int32_t> full_index;  // [num_layers] dense paged-KV plane index, -1 on SWA layers
    std::vector<int32_t> tap_slot;    // [num_layers] DFlash-2 tap slot, -1 otherwise
    uint32_t num_swa_layers  = 0;
    uint32_t num_full_layers = 0;
    bool     is_mg15         = false;  // exact Muse-Glimmer-1.5 geometry
    std::string json_sha;              // hex BLAKE3 of the JSON metadata ("" for synthetic configs)

    // ---- per-rank (local) geometry ------------------------------------------------------------------------------------
    uint32_t q_heads_local() const noexcept { return num_q_heads / tp_size; }
    uint32_t kv_heads_local() const noexcept { return num_kv_heads / tp_size; }
    uint32_t q_dim() const noexcept { return num_q_heads * head_dim; }
    uint32_t kv_dim() const noexcept { return num_kv_heads * head_dim; }
    uint32_t q_dim_local() const noexcept { return q_heads_local() * head_dim; }
    uint32_t kv_dim_local() const noexcept { return kv_heads_local() * head_dim; }
    uint32_t inter_local() const noexcept { return intermediate_size / tp_size; }
    uint32_t vocab_local() const noexcept { return vocab_size / tp_size; }
    uint32_t vocab_lo() const noexcept { return tp_rank * vocab_local(); }
    uint32_t gqa_group() const noexcept { return num_q_heads / num_kv_heads; }
    uint32_t ring_cap() const noexcept { return mg_ring_cap(sliding_window); }
    bool     is_full(uint32_t l) const noexcept { return l < layer_is_full.size() && layer_is_full[l] != 0; }
    bool     uses_rope(uint32_t l) const noexcept { return l < layer_rope_theta.size() && layer_rope_theta[l] > 0.0f; }
    bool     is_stop(int32_t id) const noexcept {
        for (int32_t s : stop_token_ids) {
            if (s == id) return true;
        }
        return false;
    }
    // Slicing degree the weight loader applies (1 for pre-sharded bundles).
    uint32_t load_slice_tp() const noexcept { return bundle_tp_size == 1u ? tp_size : 1u; }
    MgLayerInputScales input_scale(uint32_t l) const noexcept {
        return l < input_scales.size() ? input_scales[l] : MgLayerInputScales{};
    }
};

// Default per-layer lists for `c.num_layers` (topology rule, RoPE thetas, taps, stop ids). Overwrites those lists.
void apply_mg_default_lists(MgConfig* c);

// Builds the derived index maps and validates every NVFP4 / TP / token invariant (FormatError naming the violated
// rule; InvalidArgument for a bad TP request). Idempotent. Called by the parsers and by tests on hand-built configs.
Status finalize_mg_config(MgConfig* c);

// The exact Muse-Glimmer-1.5 configuration (finalized, TP = 1).
MgConfig make_mg15_config();

// Tiny synthetic configuration for CPU / GPU unit and property tests (finalized). `tp_size` 1 or 2. Special token ids
// are remapped to the top of the vocab: bos = V-8, eos = V-7, eom = V-6, eot = V-5, pad = V-4, start = V-3,
// message = V-2, mask = V-1.
struct MgSyntheticSpec {
    uint32_t num_layers        = 8;
    uint32_t hidden_size       = 256;
    uint32_t num_q_heads       = 4;
    uint32_t num_kv_heads      = 2;
    uint32_t head_dim          = 128;
    uint32_t sliding_window    = 64;
    uint32_t intermediate_size = 512;
    uint32_t vocab_size        = 1024;
    uint32_t tp_size           = 1;
    uint32_t tp_rank           = 0;
};
Status make_mg_synthetic_config(const MgSyntheticSpec& s, MgConfig* out);

// Apply the engine's TP request (re-finalizes). A pre-sharded bundle (bundle_tp_size > 1) only serves its own
// (rank, size); a full bundle serves TP 1 or 2.
Status set_mg_tp(MgConfig* c, uint32_t tp_size, uint32_t tp_rank);

// Parse a raw JSON document (bundle metadata or a bare HF config). Keys are looked up under, in order:
// "/text_config/", "/config/text_config/", "/config/", "/hf_config/text_config/", "/hf_config/", "/dims/", "/".
// `input_scales` are read from "/input_scales/<tensor name>" (also "/quant/input_scales/..."), `tp_size` / `tp_rank`
// of a pre-sharded bundle from "/tp_size", "/tp_rank" (or "/tp/size", "/tp/rank").
Status parse_mg_config_json(std::string_view json, MgConfig* out);

// Parse + validate the v2 bundle JSON metadata of a MuseGlimmer bundle (family must be MuseGlimmer).
Status parse_mg_config(const BundleInfo& info, MgConfig* out);

// Canonical (prefix-free) tensor-name stem of a per-layer tensor: "layers.{l}." + `suffix`.
std::string mg_layer_name(uint32_t layer, std::string_view suffix);

} // namespace stator::muse_glimmer
