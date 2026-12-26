// src/models/nemochonk/nc_config.cpp — NemoChonk pattern parser & bundle metadata / params.json -> NcConfig.

#include "nc_config.hpp"

#include "format/json_meta.hpp"

#include <cmath>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>

namespace stator::nemochonk {

namespace {

#define NCC_TRY(expr)               \
    do {                            \
        Status _st = (expr);        \
        if (!_st.ok()) return _st;  \
    } while (0)

#define NCC_REQ(cond, msg)            \
    do {                              \
        if (!(cond)) return ferr(msg); \
    } while (0)

Status ferr(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "nemochonk config: " + msg); }

constexpr const char* kTopPrefixes[] = {"/", "/params/", "/config/"};

std::string locate_in(const format::JsonMeta& m, std::span<const char* const> prefixes,
                      std::initializer_list<std::string_view> keys) {
    for (const char* p : prefixes) {
        for (std::string_view k : keys) {
            std::string ptr = std::string(p) + std::string(k);
            if (m.has(ptr)) return ptr;
        }
    }
    return {};
}

Status opt_u32(const format::JsonMeta& m, std::span<const char* const> prefixes,
               std::initializer_list<std::string_view> keys, uint32_t* out, bool* found = nullptr) {
    const std::string ptr = locate_in(m, prefixes, keys);
    if (ptr.empty()) {
        if (found) *found = false;
        return Status::Ok();
    }
    uint64_t v = 0;
    NCC_TRY(m.get_u64(ptr, &v));
    if (v > 0xFFFFFFFFull) return ferr(ptr + " exceeds uint32");
    *out = static_cast<uint32_t>(v);
    if (found) *found = true;
    return Status::Ok();
}

Status opt_f32(const format::JsonMeta& m, std::span<const char* const> prefixes,
               std::initializer_list<std::string_view> keys, float* out, bool* found = nullptr) {
    const std::string ptr = locate_in(m, prefixes, keys);
    if (ptr.empty()) {
        if (found) *found = false;
        return Status::Ok();
    }
    double v = 0.0;
    NCC_TRY(m.get_double(ptr, &v));
    if (!std::isfinite(v)) return ferr(ptr + " is non-finite");
    *out = static_cast<float>(v);
    if (found) *found = true;
    return Status::Ok();
}

Status opt_bool(const format::JsonMeta& m, std::span<const char* const> prefixes,
                std::initializer_list<std::string_view> keys, bool* out) {
    const std::string ptr = locate_in(m, prefixes, keys);
    if (ptr.empty()) return Status::Ok();
    bool b = false;
    if (m.get_bool(ptr, &b).ok()) {
        *out = b;
        return Status::Ok();
    }
    int64_t iv = 0;
    if (m.get_i64(ptr, &iv).ok()) {
        *out = (iv != 0);
        return Status::Ok();
    }
    return ferr(ptr + " expected bool or int");
}

Status opt_str(const format::JsonMeta& m, std::span<const char* const> prefixes,
               std::initializer_list<std::string_view> keys, std::string* out, bool* found = nullptr) {
    const std::string ptr = locate_in(m, prefixes, keys);
    if (ptr.empty()) {
        if (found) *found = false;
        return Status::Ok();
    }
    NCC_TRY(m.get_string(ptr, out));
    if (found) *found = true;
    return Status::Ok();
}

constexpr uint64_t align256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }

} // namespace

Status parse_nc_pattern(std::string_view pattern, std::vector<NcBlockSpec>* blocks,
                        std::vector<uint32_t>* sublayer_to_block) {
    uint32_t pos = 0;
    const NcPatternError e = nc_check_pattern(pattern, &pos);
    if (e != NcPatternError::Ok) {
        return ferr("hybrid_layer_pattern invalid at sublayer " + std::to_string(pos) + ": " +
                    std::string(nc_pattern_error_name(e)));
    }
    std::vector<NcBlockSpec> b;
    std::vector<uint32_t>    s2b(pattern.size(), 0);
    uint32_t gdp_ord = 0, dsa_ord = 0, dense_ord = 0, moe_ord = 0;
    for (uint32_t i = 0; i < pattern.size(); ++i) {
        if (nc_is_mixer_char(pattern[i])) {
            NcBlockSpec spec{};
            spec.block_idx      = static_cast<uint32_t>(b.size());
            spec.mixer_sublayer = i;
            spec.mixer          = (pattern[i] == kSubDsa) ? NcMixerKind::Dsa : NcMixerKind::Gdp;
            spec.mixer_ordinal  = spec.is_dsa() ? dsa_ord++ : gdp_ord++;
            b.push_back(spec);
        } else {
            NcBlockSpec& spec = b.back();
            spec.ffn_sublayer = static_cast<int32_t>(i);
            spec.ffn          = (pattern[i] == kSubMoe) ? NcFfnKind::Moe : NcFfnKind::Dense;
            spec.ffn_ordinal  = spec.is_moe() ? moe_ord++ : dense_ord++;
        }
        s2b[i] = static_cast<uint32_t>(b.size() - 1u);
    }
    if (blocks) *blocks = std::move(b);
    if (sublayer_to_block) *sublayer_to_block = std::move(s2b);
    return Status::Ok();
}

NcConfig make_nc95b_config() {
    NcConfig c;
    (void)parse_nc_pattern(c.hybrid_layer_pattern, &c.blocks, &c.sublayer_to_block);
    c.num_gdp_blocks   = kNumGdpBlocks;
    c.num_dsa_blocks   = kNumDsaBlocks;
    c.num_moe_blocks   = kNumMoeBlocks;
    c.num_dense_blocks = kNumDenseFfn;
    return c;
}

Status validate_nc_config(const NcConfig& c) {
    NCC_REQ(c.dim > 0 && (c.dim % 16u) == 0u, "dim must be positive multiple of 16");
    NCC_REQ(c.vocab_size > 0, "vocab_size must be positive");
    NCC_REQ(c.n_layers > 0 && c.hybrid_layer_pattern.size() == c.n_layers,
            "hybrid_layer_pattern length must match n_layers");
    NCC_REQ(!c.blocks.empty(), "parsed blocks empty");
    NCC_REQ(c.num_residuals >= 1u && c.num_residuals <= 8u, "num_residuals must be in [1, 8]");
    NCC_REQ(std::isfinite(c.max_forget) && c.max_forget >= 0.0f && c.max_forget <= 1.0f,
            "max_forget must be finite in [0, 1]");
    NCC_REQ(std::isfinite(c.rms_norm_eps) && c.rms_norm_eps > 0.0f, "rms_norm_eps must be positive");
    if (c.num_gdp_blocks > 0u) {
        NCC_REQ(c.gdp_qk_heads > 0 && c.gdp_qk_heads == c.gdp_v_heads, "gdp_qk_heads must equal gdp_v_heads > 0");
        NCC_REQ(c.gdp_qk_head_dim == 128u && c.gdp_v_head_dim == 64u, "GDP requires dk=128, dv=64");
        NCC_REQ(c.gdp_conv_kernel == 4u, "GDP requires conv_kernel=4");
        NCC_REQ(c.gdp_householder >= 1u && c.gdp_householder <= 3u, "GDP requires num_householder in [1, 3]");
    }
    if (c.num_dsa_blocks > 0u || c.has_mtp) {
        NCC_REQ(c.dsa_heads > 0 && c.dsa_kv_heads == 1u, "DSA requires n_heads > 0 and n_kv_heads == 1 (MQA)");
        NCC_REQ(c.dsa_head_dim == 128u || c.dsa_head_dim == 256u, "DSA requires head_dim in {128, 256}");
        NCC_REQ(c.index_n_heads >= 1u && c.index_n_heads <= 8u, "DSA indexer heads must be in [1, 8]");
        NCC_REQ(c.index_head_dim > 0u && (c.index_head_dim % 8u) == 0u && c.index_head_dim <= 256u,
                "DSA indexer head_dim must be multiple of 8 <= 256");
        NCC_REQ(c.index_topk > 0u, "DSA index_topk must be > 0");
        NCC_REQ(std::isfinite(c.indexer_norm_eps) && c.indexer_norm_eps > 0.0f, "indexer_norm_eps must be > 0");
    }
    if (c.num_dense_blocks > 0u) {
        NCC_REQ(c.hidden_dim > 0 && (c.hidden_dim % 16u) == 0u, "dense hidden_dim must be positive multiple of 16");
        NCC_REQ(std::isfinite(c.tanh_clamp_scale) && c.tanh_clamp_scale > 0.0f, "tanh_clamp_scale must be > 0");
    }
    if (c.num_moe_blocks > 0u || c.has_mtp) {
        NCC_REQ(c.num_experts >= 1u && c.num_experts <= 512u, "num_experts must be in [1, 512]");
        NCC_REQ(c.moe_topk >= 1u && c.moe_topk <= 32u && c.moe_topk <= c.num_experts,
                "moe_topk must be in [1, min(32, num_experts)]");
        NCC_REQ(c.expert_latent_dim > 0u && (c.expert_latent_dim % kMxfp4BlockSize) == 0u,
                "expert_latent_dim must be positive multiple of 32");
        NCC_REQ(c.expert_hidden_dim > 0u && (c.expert_hidden_dim % kMxfp4BlockSize) == 0u,
                "expert_hidden_dim must be positive multiple of 32");
        NCC_REQ(c.shared_hidden_dim > 0u && (c.shared_hidden_dim % 16u) == 0u,
                "shared_hidden_dim must be positive multiple of 16");
        NCC_REQ(std::isfinite(c.routed_scale) && c.routed_scale > 0.0f, "routed_scale must be > 0");
        NCC_REQ(std::isfinite(c.tanh_clamp_scale) && c.tanh_clamp_scale > 0.0f, "tanh_clamp_scale must be > 0");
    }
    if (c.tp_size != 1u && c.tp_size != 2u) {
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk: tp_size must be 1 or 2");
    }
    if (c.tp_rank >= c.tp_size) {
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk: tp_rank must be < tp_size");
    }
    if (c.bundle_tp_size > 1u && (c.bundle_tp_size != c.tp_size || c.bundle_tp_rank != c.tp_rank)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "nemochonk: pre-sharded bundle tp (" + std::to_string(c.bundle_tp_size) + "/" +
                               std::to_string(c.bundle_tp_rank) + ") does not match requested tp (" +
                               std::to_string(c.tp_size) + "/" + std::to_string(c.tp_rank) + ")");
    }
    const uint32_t tp = c.tp_size;
    NCC_REQ((c.vocab_size % tp) == 0u, "vocab_size must be divisible by tp_size");
    if (c.num_gdp_blocks > 0u) {
        NCC_REQ((c.gdp_v_heads % tp) == 0u, "gdp_v_heads must be divisible by tp_size");
    }
    if (c.num_dsa_blocks > 0u || c.has_mtp) {
        NCC_REQ((c.dsa_heads % tp) == 0u, "dsa_heads must be divisible by tp_size");
    }
    if (c.num_dense_blocks > 0u) {
        NCC_REQ((c.hidden_dim % (tp * 16u)) == 0u, "hidden_dim / tp_size must be multiple of 16");
    }
    if (c.num_moe_blocks > 0u || c.has_mtp) {
        NCC_REQ((c.expert_hidden_dim % (tp * kMxfp4BlockSize)) == 0u,
                "expert_hidden_dim / tp_size must be multiple of 32 (MXFP4 block size)");
        NCC_REQ((c.shared_hidden_dim % (tp * 16u)) == 0u, "shared_hidden_dim / tp_size must be multiple of 16");
    }
    return Status::Ok();
}

Status set_nc_tp(NcConfig* c, uint32_t tp_size, uint32_t tp_rank) {
    if (c == nullptr) return Status::Err(ErrorCode::InvalidArgument, "set_nc_tp: null config");
    c->tp_size = tp_size;
    c->tp_rank = tp_rank;
    return validate_nc_config(*c);
}

Status parse_nc_config_json(std::string_view json, NcConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_nc_config_json: null out");
    format::JsonMeta m;
    NCC_TRY(format::JsonMeta::parse(json, &m));

    NcConfig c{};
    c.dim                      = 0;
    c.vocab_size               = 0;
    c.n_layers                 = 0;
    c.hybrid_layer_pattern.clear();
    c.rms_norm_eps             = kRmsNormEps;
    c.hidden_dim               = 0;
    c.max_position_embeddings  = kMaxPositionEmbeddings;
    c.tanh_clamp_scale         = 0.0f;
    c.num_residuals            = kNumResiduals;
    c.max_forget               = kWideResidualMaxForget;
    c.gdp_qk_heads             = 0;
    c.gdp_v_heads              = 0;
    c.gdp_qk_head_dim          = 0;
    c.gdp_v_head_dim           = 0;
    c.gdp_conv_kernel          = 0;
    c.gdp_householder          = 0;
    c.dsa_heads                = 0;
    c.dsa_kv_heads             = 0;
    c.dsa_head_dim             = 0;
    c.index_n_heads            = 0;
    c.index_head_dim           = 0;
    c.index_topk               = 0;
    c.indexer_norm_eps         = kIndexerLnEps;
    c.num_experts              = 0;
    c.moe_topk                 = 0;
    c.routed_scale             = 1.0f;
    c.expert_hidden_dim        = 0;
    c.expert_latent_dim        = 0;
    c.shared_hidden_dim        = 0;
    c.router_bias_on_logits    = false;

    bool found = false;
    NCC_TRY(opt_u32(m, kTopPrefixes, {"dim"}, &c.dim, &found));
    NCC_REQ(found, "missing required dim");
    NCC_TRY(opt_u32(m, kTopPrefixes, {"vocab_size"}, &c.vocab_size, &found));
    NCC_REQ(found, "missing required vocab_size");
    NCC_TRY(opt_u32(m, kTopPrefixes, {"n_layers"}, &c.n_layers, &found));
    NCC_REQ(found, "missing required n_layers");
    NCC_TRY(opt_str(m, kTopPrefixes, {"hybrid_layer_pattern"}, &c.hybrid_layer_pattern, &found));
    NCC_REQ(found, "missing required hybrid_layer_pattern");
    NCC_TRY(opt_f32(m, kTopPrefixes, {"rms_norm_eps", "norm_eps"}, &c.rms_norm_eps));
    NCC_TRY(opt_u32(m, kTopPrefixes, {"hidden_dim"}, &c.hidden_dim));
    NCC_TRY(opt_u32(m, kTopPrefixes, {"max_position_embeddings", "max_seq_len"}, &c.max_position_embeddings));
    NCC_TRY(opt_f32(m, kTopPrefixes, {"squared_relu_tanh_clamp_scale"}, &c.tanh_clamp_scale));

    // Wide residual
    constexpr const char* kWrPrefixes[] = {"/residual/wide_residual/", "/params/residual/wide_residual/",
                                           "/wide_residual/", "/params/wide_residual/", "/", "/params/"};
    constexpr const char* kWrRetPrefixes[] = {"/residual/wide_residual/retention/",
                                              "/params/residual/wide_residual/retention/",
                                              "/wide_residual/retention/", "/wide_residual/", "/", "/params/"};
    NCC_TRY(opt_u32(m, kWrPrefixes, {"num_residuals", "wide_residual_num_residuals"}, &c.num_residuals));
    NCC_TRY(opt_f32(m, kWrRetPrefixes, {"max_forget", "wide_residual_max_forget"}, &c.max_forget));

    // GDP
    constexpr const char* kGdpPrefixes[] = {"/gdp/", "/params/gdp/", "/", "/params/"};
    NCC_TRY(opt_u32(m, kGdpPrefixes, {"n_qk_heads", "gdp_qk_heads"}, &c.gdp_qk_heads));
    NCC_TRY(opt_u32(m, kGdpPrefixes, {"n_v_heads", "gdp_v_heads"}, &c.gdp_v_heads));
    NCC_TRY(opt_u32(m, kGdpPrefixes, {"qk_head_dim", "gdp_qk_head_dim"}, &c.gdp_qk_head_dim));
    NCC_TRY(opt_u32(m, kGdpPrefixes, {"v_head_dim", "gdp_v_head_dim"}, &c.gdp_v_head_dim));
    NCC_TRY(opt_u32(m, kGdpPrefixes, {"conv_kernel_size", "gdp_conv_kernel"}, &c.gdp_conv_kernel));
    NCC_TRY(opt_u32(m, kGdpPrefixes, {"num_householder", "gdp_householder"}, &c.gdp_householder));

    // DSA attention (top-level) + indexer (dsa section)
    NCC_TRY(opt_u32(m, kTopPrefixes, {"n_heads", "dsa_heads"}, &c.dsa_heads));
    NCC_TRY(opt_u32(m, kTopPrefixes, {"n_kv_heads", "dsa_kv_heads"}, &c.dsa_kv_heads));
    NCC_TRY(opt_u32(m, kTopPrefixes, {"head_dim", "dsa_head_dim"}, &c.dsa_head_dim));
    constexpr const char* kDsaPrefixes[] = {"/dsa/", "/params/dsa/", "/", "/params/"};
    NCC_TRY(opt_u32(m, kDsaPrefixes, {"n_heads", "index_n_heads"}, &c.index_n_heads));
    NCC_TRY(opt_u32(m, kDsaPrefixes, {"head_dim", "index_head_dim"}, &c.index_head_dim));
    NCC_TRY(opt_u32(m, kDsaPrefixes, {"topk", "index_topk"}, &c.index_topk));
    NCC_TRY(opt_f32(m, kDsaPrefixes, {"norm_eps", "indexer_norm_eps"}, &c.indexer_norm_eps));

    // MoE
    constexpr const char* kMoePrefixes[] = {"/moe/", "/params/moe/", "/", "/params/"};
    NCC_TRY(opt_u32(m, kMoePrefixes, {"num_experts"}, &c.num_experts));
    NCC_TRY(opt_u32(m, kMoePrefixes, {"num_experts_per_tok", "topk", "moe_topk"}, &c.moe_topk));
    NCC_TRY(opt_f32(m, kMoePrefixes, {"routed_scale"}, &c.routed_scale));
    NCC_TRY(opt_u32(m, kMoePrefixes, {"expert_hidden_dim"}, &c.expert_hidden_dim));
    NCC_TRY(opt_u32(m, kMoePrefixes, {"expert_latent_dim"}, &c.expert_latent_dim));
    NCC_TRY(opt_u32(m, kMoePrefixes, {"shared_hidden_dim"}, &c.shared_hidden_dim));
    if (c.shared_hidden_dim == 0u) c.shared_hidden_dim = c.expert_hidden_dim;
    if (c.tanh_clamp_scale <= 0.0f) {
        NCC_TRY(opt_f32(m, kMoePrefixes, {"activation_tanh_clamp_scale", "squared_relu_tanh_clamp_scale"},
                        &c.tanh_clamp_scale));
    }
    std::string rb_space;
    NCC_TRY(opt_str(m, kMoePrefixes, {"router_bias_space"}, &rb_space));
    c.router_bias_on_logits = (rb_space == "logits");

    // MTP
    constexpr const char* kMtpPrefixes[] = {"/mtp/", "/params/mtp/"};
    NCC_TRY(opt_u32(m, kMtpPrefixes, {"depth"}, &c.mtp_depth));
    NCC_TRY(opt_u32(m, kMtpPrefixes, {"n_layers"}, &c.mtp_n_layers));
    if (c.mtp_depth == 0u) NCC_TRY(opt_u32(m, kTopPrefixes, {"mtp_depth"}, &c.mtp_depth));
    NCC_TRY(opt_bool(m, kTopPrefixes, {"has_mtp"}, &c.has_mtp));
    if (c.has_mtp && c.mtp_depth == 0u) c.mtp_depth = kMtpDepth;

    // Bundle TP metadata
    NCC_TRY(opt_u32(m, kTopPrefixes, {"tp_size"}, &c.bundle_tp_size));
    NCC_TRY(opt_u32(m, kTopPrefixes, {"tp_rank"}, &c.bundle_tp_rank));
    if (c.bundle_tp_size == 0u) c.bundle_tp_size = 1u;
    c.tp_size = c.bundle_tp_size;
    c.tp_rank = c.bundle_tp_rank;

    // Pattern -> blocks
    NCC_TRY(parse_nc_pattern(c.hybrid_layer_pattern, &c.blocks, &c.sublayer_to_block));
    c.num_gdp_blocks = c.num_dsa_blocks = c.num_moe_blocks = c.num_dense_blocks = 0;
    for (const NcBlockSpec& b : c.blocks) {
        if (b.is_gdp()) ++c.num_gdp_blocks;
        else ++c.num_dsa_blocks;
        if (b.is_dense()) ++c.num_dense_blocks;
        else if (b.is_moe()) ++c.num_moe_blocks;
    }

    NCC_TRY(validate_nc_config(c));
    *out = std::move(c);
    return Status::Ok();
}

Status parse_nc_config(const BundleInfo& info, NcConfig* out) {
    if (info.family != ModelFamily::NemoChonk) {
        return Status::Err(ErrorCode::InvalidArgument, "parse_nc_config: bundle family is not nemochonk");
    }
    if (info.json_meta.empty()) {
        return ferr("empty json_meta in NemoChonk bundle");
    }
    NcConfig c;
    NCC_TRY(parse_nc_config_json(info.json_meta, &c));
    if (info.draft_tier != 0u) {
        c.has_mtp = true;
        if (c.mtp_depth == 0u) c.mtp_depth = kMtpDepth;
    }
    *out = std::move(c);
    return Status::Ok();
}

KVGeometrySpec nc_kv_geometry_spec(const NcConfig& c) noexcept {
    KVGeometrySpec g{};
    g.num_full_layers      = c.num_dsa_blocks + (c.has_mtp ? 1u : 0u);
    g.num_kv_heads         = c.dsa_kv_heads;
    g.head_dim             = c.dsa_head_dim;
    g.index_key_dim        = c.index_head_dim;
    g.index_compress_ratio = 1u;
    return g;
}

uint64_t nc_slot_gdp_record_bytes(const NcConfig& c) noexcept {
    const uint64_t state_layer =
        align256(uint64_t(c.gdp_heads_local()) * c.gdp_v_head_dim * c.gdp_qk_head_dim * 4u);
    const uint64_t conv_layer =
        align256(uint64_t(c.gdp_conv_kernel > 0 ? c.gdp_conv_kernel - 1u : 0u) * c.gdp_conv_channels_local() * 2u);
    return (state_layer + conv_layer) * c.num_gdp_blocks;
}

} // namespace stator::nemochonk
