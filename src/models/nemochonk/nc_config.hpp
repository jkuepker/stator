#pragma once

// src/models/nemochonk/nc_config.hpp — NemoChonk hybrid pattern parser + `.stator` v2 JSON metadata -> NcConfig.
// Pure C++20 (zero CUDA headers).

#include "nc_constants.hpp"

#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace stator::nemochonk {

enum class NcMixerKind : uint8_t { Gdp = 0, Dsa = 1 };
enum class NcFfnKind : uint8_t { None = 0, Dense = 1, Moe = 2 };

struct NcBlockSpec {
    uint32_t    block_idx      = 0;
    uint32_t    mixer_sublayer = 0;
    int32_t     ffn_sublayer   = -1;
    NcMixerKind mixer          = NcMixerKind::Gdp;
    NcFfnKind   ffn            = NcFfnKind::None;
    uint32_t    mixer_ordinal  = 0;  // 0..num_gdp-1 or 0..num_dsa-1
    uint32_t    ffn_ordinal    = 0;  // 0..num_dense-1 or 0..num_moe-1

    constexpr bool is_gdp() const noexcept { return mixer == NcMixerKind::Gdp; }
    constexpr bool is_dsa() const noexcept { return mixer == NcMixerKind::Dsa; }
    constexpr bool has_ffn() const noexcept { return ffn != NcFfnKind::None; }
    constexpr bool is_dense() const noexcept { return ffn == NcFfnKind::Dense; }
    constexpr bool is_moe() const noexcept { return ffn == NcFfnKind::Moe; }
    constexpr int32_t ffn_weight_sublayer() const noexcept {
        if (is_dense()) return ffn_sublayer;
        if (is_moe()) return static_cast<int32_t>(mixer_sublayer);
        return -1;
    }
    constexpr bool operator==(const NcBlockSpec&) const noexcept = default;
};

enum class NcPatternError : uint8_t {
    Ok         = 0,
    Empty      = 1,
    BadChar    = 2,
    LeadingFfn = 3,
    DoubleFfn  = 4,
};

constexpr std::string_view nc_pattern_error_name(NcPatternError e) noexcept {
    switch (e) {
        case NcPatternError::Ok:         return "ok";
        case NcPatternError::Empty:      return "empty pattern";
        case NcPatternError::BadChar:    return "character outside {M,*,-,E}";
        case NcPatternError::LeadingFfn: return "FFN sublayer ('-'/'E') before any mixer";
        case NcPatternError::DoubleFfn:  return "two FFN sublayers attached to one mixer";
    }
    return "unknown";
}

constexpr bool nc_is_mixer_char(char c) noexcept { return c == kSubGdp || c == kSubDsa; }
constexpr bool nc_is_ffn_char(char c) noexcept { return c == kSubDense || c == kSubMoe; }

constexpr NcPatternError nc_check_pattern(std::string_view p, uint32_t* err_pos = nullptr) noexcept {
    if (p.empty()) return NcPatternError::Empty;
    bool have_mixer = false, block_has_ffn = false;
    for (uint32_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        NcPatternError e = NcPatternError::Ok;
        if (nc_is_mixer_char(c)) {
            have_mixer = true;
            block_has_ffn = false;
        } else if (nc_is_ffn_char(c)) {
            if (!have_mixer) e = NcPatternError::LeadingFfn;
            else if (block_has_ffn) e = NcPatternError::DoubleFfn;
            block_has_ffn = true;
        } else {
            e = NcPatternError::BadChar;
        }
        if (e != NcPatternError::Ok) {
            if (err_pos != nullptr) *err_pos = i;
            return e;
        }
    }
    return NcPatternError::Ok;
}

Status parse_nc_pattern(std::string_view pattern, std::vector<NcBlockSpec>* blocks,
                        std::vector<uint32_t>* sublayer_to_block = nullptr);

struct NcConfig {
    // Trunk
    uint32_t    dim                      = kDim;
    uint32_t    vocab_size               = kVocabSize;
    uint32_t    n_layers                 = kNumSublayers;
    std::string hybrid_layer_pattern     = std::string(kNemoChonkHybridPattern);
    float       rms_norm_eps             = kRmsNormEps;
    uint32_t    hidden_dim               = kDenseHiddenDim;
    uint32_t    max_position_embeddings  = kMaxPositionEmbeddings;
    float       tanh_clamp_scale         = kActTanhClampScale;

    // 3-stream wide residual
    uint32_t num_residuals = kNumResiduals;
    float    max_forget    = kWideResidualMaxForget;

    // GDP
    uint32_t gdp_qk_heads     = kGdpQkHeads;
    uint32_t gdp_v_heads      = kGdpVHeads;
    uint32_t gdp_qk_head_dim  = kGdpQkHeadDim;
    uint32_t gdp_v_head_dim   = kGdpVHeadDim;
    uint32_t gdp_conv_kernel  = kGdpConvKernel;
    uint32_t gdp_householder  = kGdpHouseholder;

    // DSA
    uint32_t dsa_heads        = kDsaHeads;
    uint32_t dsa_kv_heads     = kDsaKvHeads;
    uint32_t dsa_head_dim     = kDsaHeadDim;
    uint32_t index_n_heads    = kDsaIndexHeads;
    uint32_t index_head_dim   = kDsaIndexHeadDim;
    uint32_t index_topk       = kDsaIndexTopk;
    float    indexer_norm_eps = kIndexerLnEps;

    // Shortcut Latent MoE
    uint32_t num_experts           = kNumExperts;
    uint32_t moe_topk              = kExpertTopk;
    float    routed_scale          = kRoutedScale;
    uint32_t expert_hidden_dim     = kExpertHiddenDim;
    uint32_t expert_latent_dim     = kExpertLatentDim;
    uint32_t shared_hidden_dim     = kSharedHiddenDim;
    bool     router_bias_on_logits = false;

    // Built-in MTP
    bool     has_mtp      = false;
    uint32_t mtp_depth    = 0;
    uint32_t mtp_n_layers = 0;

    // Bundle sharding metadata (1/0 for unsharded bundle; 2/r for pre-sharded bundle)
    uint32_t bundle_tp_size = 1;
    uint32_t bundle_tp_rank = 0;

    // Active runtime TP (set via set_nc_tp)
    uint32_t tp_size = 1;
    uint32_t tp_rank = 0;

    // Derived block table
    std::vector<NcBlockSpec> blocks;
    std::vector<uint32_t>    sublayer_to_block;
    uint32_t                 num_gdp_blocks   = 0;
    uint32_t                 num_dsa_blocks   = 0;
    uint32_t                 num_moe_blocks   = 0;
    uint32_t                 num_dense_blocks = 0;

    // Local (per-rank) dimensions
    uint32_t vocab_local() const noexcept { return vocab_size / tp_size; }
    uint32_t vocab_begin() const noexcept { return tp_rank * vocab_local(); }
    uint32_t vocab_end() const noexcept { return (tp_rank + 1u) * vocab_local(); }
    uint32_t gdp_heads_local() const noexcept { return gdp_v_heads / tp_size; }
    uint32_t gdp_q_dim_local() const noexcept { return gdp_heads_local() * gdp_qk_head_dim; }
    uint32_t gdp_k_dim_local() const noexcept { return gdp_householder * gdp_q_dim_local(); }
    uint32_t gdp_v_dim_local() const noexcept { return gdp_householder * gdp_heads_local() * gdp_v_head_dim; }
    uint32_t gdp_conv_channels_local() const noexcept {
        return gdp_q_dim_local() + gdp_k_dim_local() + gdp_v_dim_local();
    }
    uint32_t gdp_o_dim_local() const noexcept { return gdp_heads_local() * gdp_v_head_dim; }
    uint32_t dsa_heads_local() const noexcept { return dsa_heads / tp_size; }
    uint32_t hidden_local() const noexcept { return hidden_dim / tp_size; }
    uint32_t expert_hidden_local() const noexcept { return expert_hidden_dim / tp_size; }
    uint32_t shared_hidden_local() const noexcept { return shared_hidden_dim / tp_size; }
};

NcConfig make_nc95b_config();
Status   validate_nc_config(const NcConfig& c);
Status   set_nc_tp(NcConfig* c, uint32_t tp_size, uint32_t tp_rank);
Status   parse_nc_config_json(std::string_view json, NcConfig* out);
Status   parse_nc_config(const BundleInfo& info, NcConfig* out);

KVGeometrySpec nc_kv_geometry_spec(const NcConfig& c) noexcept;
uint64_t       nc_slot_gdp_record_bytes(const NcConfig& c) noexcept;

} // namespace stator::nemochonk
