// src/models/muse_glimmer/mg_config.cpp — `.stator` v2 JSON metadata / HF config -> MgConfig (+ load-time NVFP4 / TP /
// token invariants and the derived SWA / full-attention / tap index maps).

#include "mg_config.hpp"

#include "format/hash.hpp"       // stator::format::blake3_hash / hex_encode (src/format, format lane)
#include "format/json_meta.hpp"  // stator::format::JsonMeta (src/format, format lane)

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <utility>

namespace stator::muse_glimmer {

namespace {

#define MGC_TRY(expr)                     \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

#define MGC_REQUIRE(cond, msg)            \
    do {                                  \
        if (!(cond)) return fmt_err(msg); \
    } while (0)

Status fmt_err(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "muse_glimmer config: " + msg); }

constexpr const char* kPrefixes[] = {"/text_config/", "/config/text_config/", "/config/", "/hf_config/text_config/",
                                     "/hf_config/", "/dims/", "/"};

// First JSON pointer (over kPrefixes) at which `key` exists; "" when absent everywhere.
std::string locate(const format::JsonMeta& m, std::string_view key) {
    for (const char* p : kPrefixes) {
        std::string ptr = std::string(p) + std::string(key);
        if (m.has(ptr)) return ptr;
    }
    return std::string();
}

std::string locate_any(const format::JsonMeta& m, std::initializer_list<std::string_view> keys) {
    for (std::string_view k : keys) {
        std::string p = locate(m, k);
        if (!p.empty()) return p;
    }
    return std::string();
}

Status read_u32(const format::JsonMeta& m, const std::string& ptr, uint32_t* out) {
    uint64_t v = 0;
    MGC_TRY(m.get_u64(ptr, &v));
    if (v > 0xFFFFFFFFull) return fmt_err(ptr + " out of uint32 range");
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

Status read_i32(const format::JsonMeta& m, const std::string& ptr, int32_t* out) {
    int64_t v = 0;
    MGC_TRY(m.get_i64(ptr, &v));
    if (v < -2147483648ll || v > 2147483647ll) return fmt_err(ptr + " out of int32 range");
    *out = static_cast<int32_t>(v);
    return Status::Ok();
}

// Optional scalar readers over aliases: absent => default kept; present but wrong type / range => FormatError.
Status opt_u32(const format::JsonMeta& m, std::initializer_list<std::string_view> keys, uint32_t* out) {
    const std::string ptr = locate_any(m, keys);
    return ptr.empty() ? Status::Ok() : read_u32(m, ptr, out);
}

Status opt_f32(const format::JsonMeta& m, std::initializer_list<std::string_view> keys, float* out) {
    const std::string ptr = locate_any(m, keys);
    if (ptr.empty()) return Status::Ok();
    double v = 0.0;
    MGC_TRY(m.get_double(ptr, &v));
    *out = static_cast<float>(v);
    return Status::Ok();
}

Status opt_bool(const format::JsonMeta& m, std::string_view key, bool* out) {
    const std::string ptr = locate(m, key);
    return ptr.empty() ? Status::Ok() : m.get_bool(ptr, out);
}

// Token id that may be a scalar or (HF `eos_token_id`) an array: the first element is the id, every element a stop id.
Status opt_token(const format::JsonMeta& m, std::initializer_list<std::string_view> keys, int32_t* out,
                 std::vector<int32_t>* all = nullptr, bool* was_array = nullptr) {
    if (was_array != nullptr) *was_array = false;
    const std::string ptr = locate_any(m, keys);
    if (ptr.empty()) return Status::Ok();
    if (m.has(ptr + "/0")) {
        std::vector<int32_t> ids;
        for (uint32_t i = 0; i < 64u; ++i) {
            const std::string e = ptr + "/" + std::to_string(i);
            if (!m.has(e)) break;
            int32_t v = 0;
            MGC_TRY(read_i32(m, e, &v));
            ids.push_back(v);
        }
        *out = ids.front();
        if (all != nullptr) *all = std::move(ids);
        if (was_array != nullptr) *was_array = true;
        return Status::Ok();
    }
    return read_i32(m, ptr, out);
}

// Optional arrays (absent => *present = false).
template <class T, class ReadFn>
Status opt_array(const format::JsonMeta& m, std::initializer_list<std::string_view> keys, std::vector<T>* out,
                 bool* present, ReadFn&& read_elem) {
    *present = false;
    const std::string ptr = locate_any(m, keys);
    if (ptr.empty()) return Status::Ok();
    std::vector<T> v;
    for (uint32_t i = 0; i < 65536u; ++i) {
        const std::string e = ptr + "/" + std::to_string(i);
        if (!m.has(e)) break;
        T x{};
        MGC_TRY(read_elem(e, &x));
        v.push_back(x);
    }
    *out = std::move(v);
    *present = true;
    return Status::Ok();
}

Status opt_root_u32(const format::JsonMeta& m, std::initializer_list<std::string_view> ptrs, uint32_t* out) {
    for (std::string_view p : ptrs) {
        if (!m.has(p)) continue;
        return read_u32(m, std::string(p), out);
    }
    return Status::Ok();
}

// HF `layer_types` entry -> 1 (full) / 0 (SWA).
Status layer_kind(const std::string& s, uint8_t* out) {
    if (s == "full_attention" || s == "full" || s == "global" || s == "global_attention" || s == "attention") {
        *out = 1;
        return Status::Ok();
    }
    if (s == "sliding_attention" || s == "sliding_window" || s == "sliding" || s == "swa" || s == "local" ||
        s == "local_attention" || s == "chunked_attention") {
        *out = 0;
        return Status::Ok();
    }
    return fmt_err("unknown layer_types entry \"" + s + "\"");
}

// RFC 6901 escaping of one reference token.
std::string json_escape_token(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        if (ch == '~') {
            out += "~0";
        } else if (ch == '/') {
            out += "~1";
        } else {
            out += ch;
        }
    }
    return out;
}

// input_scale of one MLP linear: probes "/input_scales/<name>" for the canonical and HF name spellings.
Status probe_input_scale(const format::JsonMeta& m, uint32_t l, const char* proj, float* out) {
    const std::string stem = mg_layer_name(l, std::string("mlp.") + proj + "_proj");
    const std::string names[] = {stem + ".weight", stem, stem + ".input_scale", "model.language_model." + stem + ".weight",
                                 "model.language_model." + stem, "model.language_model." + stem + ".input_scale",
                                 "model." + stem + ".weight", "model." + stem};
    for (const char* root : {"/input_scales/", "/quant/input_scales/"}) {
        for (const std::string& n : names) {
            const std::string ptr = std::string(root) + json_escape_token(n);
            if (!m.has(ptr)) continue;
            const std::string p0 = m.has(ptr + "/0") ? ptr + "/0" : ptr;  // [1] or scalar
            double v = 0.0;
            MGC_TRY(m.get_double(p0, &v));
            *out = static_cast<float>(v);
            return Status::Ok();
        }
    }
    return Status::Ok();
}

bool strictly_increasing(const std::vector<uint32_t>& v) {
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] <= v[i - 1]) return false;
    }
    return true;
}

bool finite_pos(float x) { return std::isfinite(x) && x > 0.0f; }

} // namespace

std::string mg_layer_name(uint32_t layer, std::string_view suffix) {
    std::string s = "layers." + std::to_string(layer) + ".";
    s.append(suffix.data(), suffix.size());
    return s;
}

void apply_mg_default_lists(MgConfig* c) {
    const uint32_t L = c->num_layers;
    c->layer_is_full.assign(L, 0u);
    c->layer_rope_theta.assign(L, 0.0f);
    for (uint32_t l = 0; l < L; ++l) {
        const bool full = default_is_full_layer(l);
        c->layer_is_full[l] = full ? 1u : 0u;
        c->layer_rope_theta[l] = full ? 0.0f : c->rope_theta;  // NoPE on full layers
    }
    c->tap_layer_ids.clear();
    for (uint32_t t : kTapLayerIds) {
        if (t < L) c->tap_layer_ids.push_back(t);
    }
    c->stop_token_ids = {c->eos_token_id, c->eot_token_id};
}

Status finalize_mg_config(MgConfig* cp) {
    if (cp == nullptr) return Status::Err(ErrorCode::InvalidArgument, "finalize_mg_config: null config");
    MgConfig& c = *cp;

    // ---- trunk geometry --------------------------------------------------------------------------------------------
    MGC_REQUIRE(c.num_layers >= 1u && c.num_layers <= kMgMaxLayers, "num_hidden_layers must be in [1, 256]");
    MGC_REQUIRE(c.vocab_size > 0u, "vocab_size must be > 0");
    MGC_REQUIRE(c.hidden_size > 0u && (c.hidden_size % kNvfp4KAlign) == 0u,
                "hidden_size must be a positive multiple of 64 (NVFP4 K = D for q/k/v/gate/up/mlp gate/up/lm_head)");
    MGC_REQUIRE(c.num_q_heads > 0u && c.num_kv_heads > 0u && (c.num_q_heads % c.num_kv_heads) == 0u,
                "num_attention_heads must be a positive multiple of num_key_value_heads (GQA)");
    MGC_REQUIRE(c.head_dim >= 16u && c.head_dim <= kMgMaxHeadDim && (c.head_dim % kNvfp4Group) == 0u,
                "head_dim must be a multiple of 16 in [16, 256] (NeoX RoPE halves, NVFP4 row groups)");
    MGC_REQUIRE(c.sliding_window >= 1u, "sliding_window must be >= 1");
    MGC_REQUIRE(c.intermediate_size > 0u, "intermediate_size must be > 0");
    MGC_REQUIRE(c.max_position_embeddings >= 1u, "max_position_embeddings must be > 0");
    MGC_REQUIRE(!c.tie_word_embeddings, "tie_word_embeddings must be false (separate NVFP4 lm_head)");

    // ---- numerics ---------------------------------------------------------------------------------------------------
    MGC_REQUIRE(finite_pos(c.rms_norm_eps) && finite_pos(c.post_norm_eps), "norm epsilons must be finite and > 0");
    MGC_REQUIRE(finite_pos(c.qk_scale_factor), "qk_scale_factor must be finite and > 0");
    MGC_REQUIRE(finite_pos(c.output_multiplier), "output_multiplier must be finite and > 0");
    MGC_REQUIRE(std::isfinite(c.final_logit_softcap) && c.final_logit_softcap >= 0.0f,
                "final_logit_softcapping must be finite and >= 0 (0 = off)");
    MGC_REQUIRE(std::isfinite(c.rope_theta) && c.rope_theta >= 0.0f, "rope_theta must be finite and >= 0");

    // ---- tensor parallelism ------------------------------------------------------------------------------------------
    if (c.tp_size != 1u && c.tp_size != kMgMaxTpSize) {
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: tp_size must be 1 or 2");
    }
    if (c.tp_rank >= c.tp_size) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: tp_rank must be < tp_size");
    MGC_REQUIRE(c.bundle_tp_size == 1u || c.bundle_tp_size == kMgMaxTpSize, "bundle tp_size must be 1 or 2");
    MGC_REQUIRE(c.bundle_tp_rank < c.bundle_tp_size, "bundle tp_rank must be < bundle tp_size");
    if (c.bundle_tp_size != 1u && (c.bundle_tp_size != c.tp_size || c.bundle_tp_rank != c.tp_rank)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "muse_glimmer: bundle is pre-sharded for tp_rank " + std::to_string(c.bundle_tp_rank) +
                               " of " + std::to_string(c.bundle_tp_size) + " but the engine requested rank " +
                               std::to_string(c.tp_rank) + " of " + std::to_string(c.tp_size));
    }
    const uint32_t T = c.tp_size;
    MGC_REQUIRE((c.num_q_heads % T) == 0u && (c.num_kv_heads % T) == 0u,
                "num_attention_heads and num_key_value_heads must split evenly across tp_size (whole heads per rank)");
    MGC_REQUIRE((c.q_dim() / T) % kNvfp4KAlign == 0u,
                "num_attention_heads * head_dim / tp_size must be a multiple of 64 (o_proj row-shard K_local)");
    MGC_REQUIRE((c.intermediate_size % T) == 0u && (c.inter_local() % kNvfp4KAlign) == 0u,
                "intermediate_size / tp_size must be a multiple of 64 (mlp down_proj row-shard K_local)");
    MGC_REQUIRE((c.vocab_size % T) == 0u, "vocab_size must split evenly across tp_size (lm_head vocab shard)");

    // ---- per-layer topology ------------------------------------------------------------------------------------------
    MGC_REQUIRE(c.layer_is_full.size() == c.num_layers, "layer_types length != num_hidden_layers");
    MGC_REQUIRE(c.layer_rope_theta.size() == c.num_layers, "layer_rope_theta length != num_hidden_layers");
    c.swa_index.assign(c.num_layers, -1);
    c.full_index.assign(c.num_layers, -1);
    c.num_swa_layers = 0;
    c.num_full_layers = 0;
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        MGC_REQUIRE(std::isfinite(c.layer_rope_theta[l]) && c.layer_rope_theta[l] >= 0.0f,
                    "layer_rope_theta[" + std::to_string(l) + "] must be finite and >= 0 (0 = NoPE)");
        if (c.layer_is_full[l] != 0u) {
            c.layer_is_full[l] = 1u;
            c.full_index[l] = static_cast<int32_t>(c.num_full_layers++);
        } else {
            c.swa_index[l] = static_cast<int32_t>(c.num_swa_layers++);
        }
    }

    // ---- taps ---------------------------------------------------------------------------------------------------------
    MGC_REQUIRE(strictly_increasing(c.tap_layer_ids) && (c.tap_layer_ids.empty() || c.tap_layer_ids.back() < c.num_layers),
                "target_layer_ids must be strictly increasing layer ids");
    c.tap_slot.assign(c.num_layers, -1);
    for (size_t i = 0; i < c.tap_layer_ids.size(); ++i) c.tap_slot[c.tap_layer_ids[i]] = static_cast<int32_t>(i);

    // ---- tokens -------------------------------------------------------------------------------------------------------
    const auto in_vocab = [&](int32_t id) { return id >= 0 && static_cast<uint32_t>(id) < c.vocab_size; };
    MGC_REQUIRE(in_vocab(c.bos_token_id), "bos_token_id out of vocab");
    MGC_REQUIRE(in_vocab(c.eos_token_id), "eos_token_id out of vocab");
    MGC_REQUIRE(in_vocab(c.eom_token_id), "eom_token_id out of vocab");
    MGC_REQUIRE(in_vocab(c.eot_token_id), "eot_token_id out of vocab");
    MGC_REQUIRE(in_vocab(c.pad_token_id), "pad_token_id out of vocab");
    MGC_REQUIRE(in_vocab(c.start_token_id), "start_token_id out of vocab");
    MGC_REQUIRE(in_vocab(c.message_token_id), "message_token_id out of vocab");
    MGC_REQUIRE(in_vocab(c.dflash_mask_token_id), "dflash_mask_token_id out of vocab");
    if (c.stop_token_ids.empty()) c.stop_token_ids = {c.eos_token_id, c.eot_token_id};
    for (int32_t s : c.stop_token_ids) MGC_REQUIRE(in_vocab(s), "stop token id out of vocab");
    MGC_REQUIRE(c.is_stop(c.eos_token_id), "stop_token_ids must contain eos_token_id");

    // ---- input scales -------------------------------------------------------------------------------------------------
    MGC_REQUIRE(c.input_scales.empty() || c.input_scales.size() == c.num_layers,
                "input_scales must be empty or [num_hidden_layers]");
    for (const MgLayerInputScales& s : c.input_scales) {
        MGC_REQUIRE(std::isfinite(s.gate) && std::isfinite(s.up) && std::isfinite(s.down) && s.gate >= 0.0f &&
                        s.up >= 0.0f && s.down >= 0.0f,
                    "input_scale values must be finite and >= 0 (0 = absent)");
    }

    // ---- Muse-Glimmer-1.5 identity ------------------------------------------------------------------------------------
    bool topo15 = c.num_layers == muse_glimmer::num_layers;
    for (uint32_t l = 0; topo15 && l < c.num_layers; ++l) {
        topo15 = (c.layer_is_full[l] != 0u) == default_is_full_layer(l) &&
                 (default_is_full_layer(l) ? c.layer_rope_theta[l] == 0.0f
                                           : c.layer_rope_theta[l] == muse_glimmer::rope_theta);
    }
    const bool geom15 = c.num_layers == muse_glimmer::num_layers && c.vocab_size == muse_glimmer::vocab_size &&
                        c.hidden_size == muse_glimmer::hidden_size && c.num_q_heads == muse_glimmer::num_q_heads &&
                        c.num_kv_heads == muse_glimmer::num_kv_heads && c.head_dim == muse_glimmer::head_dim &&
                        c.sliding_window == muse_glimmer::sliding_window &&
                        c.intermediate_size == muse_glimmer::intermediate_size;
    // A flipped / shifted layer mask would load cleanly and silently swap SWA and full NoPE layers: the 1.5 trunk must
    // follow the contract rule exactly.
    MGC_REQUIRE(!geom15 || topo15,
                "Muse-Glimmer-1.5 layer topology deviates from contract §1 (full NoPE iff l % 4 == 3, RoPE theta "
                "500000 elsewhere): check layer_types / local_layer_mask_u64 polarity");
    c.is_mg15 = geom15 && topo15;
    return Status::Ok();
}

MgConfig make_mg15_config() {
    MgConfig c;
    apply_mg_default_lists(&c);
    const Status st = finalize_mg_config(&c);
    (void)st;  // the contract defaults always validate (asserted by tests/property/prop_mg_engine.cpp)
    return c;
}

Status make_mg_synthetic_config(const MgSyntheticSpec& s, MgConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "make_mg_synthetic_config: null out");
    if (s.vocab_size < 16u) return fmt_err("synthetic vocab_size must be >= 16");
    MgConfig c;
    c.num_layers = s.num_layers;
    c.hidden_size = s.hidden_size;
    c.num_q_heads = s.num_q_heads;
    c.num_kv_heads = s.num_kv_heads;
    c.head_dim = s.head_dim;
    c.sliding_window = s.sliding_window;
    c.intermediate_size = s.intermediate_size;
    c.vocab_size = s.vocab_size;
    c.max_position_embeddings = 65536;
    const int32_t V = static_cast<int32_t>(s.vocab_size);
    c.bos_token_id = V - 8;
    c.eos_token_id = V - 7;
    c.eom_token_id = V - 6;
    c.eot_token_id = V - 5;
    c.pad_token_id = V - 4;
    c.start_token_id = V - 3;
    c.message_token_id = V - 2;
    c.dflash_mask_token_id = V - 1;
    c.tp_size = s.tp_size;
    c.tp_rank = s.tp_rank;
    apply_mg_default_lists(&c);
    MGC_TRY(finalize_mg_config(&c));
    *out = std::move(c);
    return Status::Ok();
}

Status set_mg_tp(MgConfig* c, uint32_t tp_size, uint32_t tp_rank) {
    if (c == nullptr) return Status::Err(ErrorCode::InvalidArgument, "set_mg_tp: null config");
    MgConfig t = *c;
    t.tp_size = tp_size;
    t.tp_rank = tp_rank;
    MGC_TRY(finalize_mg_config(&t));
    *c = std::move(t);
    return Status::Ok();
}

Status parse_mg_config_json(std::string_view json, MgConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_mg_config_json: null out");
    format::JsonMeta m;
    MGC_TRY(format::JsonMeta::parse(json, &m));
    if (!m.is_object("")) return fmt_err("metadata root must be a JSON object");

    MgConfig c;
    MGC_TRY(opt_u32(m, {"vocab_size"}, &c.vocab_size));
    MGC_TRY(opt_u32(m, {"hidden_size"}, &c.hidden_size));
    MGC_TRY(opt_u32(m, {"num_hidden_layers", "num_layers"}, &c.num_layers));
    MGC_TRY(opt_u32(m, {"num_attention_heads", "num_q_heads"}, &c.num_q_heads));
    MGC_TRY(opt_u32(m, {"num_key_value_heads", "num_kv_heads"}, &c.num_kv_heads));
    MGC_TRY(opt_u32(m, {"head_dim"}, &c.head_dim));
    MGC_TRY(opt_u32(m, {"sliding_window"}, &c.sliding_window));
    MGC_TRY(opt_u32(m, {"intermediate_size"}, &c.intermediate_size));
    MGC_TRY(opt_u32(m, {"max_position_embeddings"}, &c.max_position_embeddings));
    MGC_TRY(opt_bool(m, "tie_word_embeddings", &c.tie_word_embeddings));

    MGC_TRY(opt_f32(m, {"rms_norm_eps"}, &c.rms_norm_eps));
    MGC_TRY(opt_f32(m, {"post_norm_eps", "post_norm_epsilon"}, &c.post_norm_eps));
    MGC_TRY(opt_f32(m, {"qk_scale_factor", "query_scale_factor"}, &c.qk_scale_factor));
    MGC_TRY(opt_f32(m, {"rope_theta"}, &c.rope_theta));
    MGC_TRY(opt_f32(m, {"output_multiplier", "logits_multiplier"}, &c.output_multiplier));
    MGC_TRY(opt_f32(m, {"final_logit_softcapping", "final_logit_softcap"}, &c.final_logit_softcap));

    // Special tokens (eos may be an HF list => every element is a stop id).
    std::vector<int32_t> eos_list;
    bool eos_array = false;
    MGC_TRY(opt_token(m, {"bos_token_id"}, &c.bos_token_id));
    MGC_TRY(opt_token(m, {"eos_token_id"}, &c.eos_token_id, &eos_list, &eos_array));
    MGC_TRY(opt_token(m, {"eom_token_id"}, &c.eom_token_id));
    MGC_TRY(opt_token(m, {"eot_token_id"}, &c.eot_token_id));
    MGC_TRY(opt_token(m, {"pad_token_id"}, &c.pad_token_id));
    MGC_TRY(opt_token(m, {"start_token_id"}, &c.start_token_id));
    MGC_TRY(opt_token(m, {"message_token_id"}, &c.message_token_id));
    MGC_TRY(opt_token(m, {"dflash_mask_token_id", "mask_token_id"}, &c.dflash_mask_token_id));

    // Default lists for the parsed layer count, then explicit overrides.
    apply_mg_default_lists(&c);
    if (eos_array) {
        c.stop_token_ids = eos_list;
        if (std::find(eos_list.begin(), eos_list.end(), c.eot_token_id) == eos_list.end()) {
            c.stop_token_ids.push_back(c.eot_token_id);
        }
    }
    {
        // Packer layer mask (bit l = 1 => local / SWA layer, 0 => full NoPE layer); explicit layer_types override it.
        const std::string ptr = locate(m, "local_layer_mask_u64");
        if (!ptr.empty()) {
            uint64_t mask = 0;
            std::string s;
            if (m.get_string(ptr, &s).ok()) {
                char* end = nullptr;
                mask = std::strtoull(s.c_str(), &end, 0);
                MGC_REQUIRE(end != nullptr && *end == '\0' && !s.empty(), "local_layer_mask_u64 string is not a number");
            } else {
                MGC_TRY(m.get_u64(ptr, &mask));
            }
            MGC_REQUIRE(c.num_layers <= 64u, "local_layer_mask_u64 requires num_hidden_layers <= 64");
            MGC_REQUIRE(c.num_layers == 64u || (mask >> c.num_layers) == 0u, "local_layer_mask_u64 has bits >= num_layers");
            for (uint32_t l = 0; l < c.num_layers; ++l) {
                const bool local = ((mask >> l) & 1u) != 0u;
                c.layer_is_full[l] = local ? 0u : 1u;
                c.layer_rope_theta[l] = local ? c.rope_theta : 0.0f;
            }
        }
    }
    {
        bool present = false;
        std::vector<int32_t> stops;
        MGC_TRY(opt_array<int32_t>(m, {"stop_token_ids"}, &stops, &present,
                                   [&](const std::string& e, int32_t* x) { return read_i32(m, e, x); }));
        if (present && !stops.empty()) c.stop_token_ids = std::move(stops);
    }
    {
        bool present = false;
        std::vector<uint8_t> kinds;
        MGC_TRY(opt_array<uint8_t>(m, {"layer_types"}, &kinds, &present, [&](const std::string& e, uint8_t* x) {
            std::string s;
            Status st = m.get_string(e, &s);
            if (!st.ok()) return st;
            return layer_kind(s, x);
        }));
        if (present) {
            c.layer_is_full = std::move(kinds);
            // Re-derive default thetas from the explicit kinds (full => NoPE) unless layer_rope_theta overrides below.
            c.layer_rope_theta.assign(c.layer_is_full.size(), 0.0f);
            for (size_t l = 0; l < c.layer_is_full.size(); ++l) {
                c.layer_rope_theta[l] = c.layer_is_full[l] != 0u ? 0.0f : c.rope_theta;
            }
        }
    }
    {
        bool present = false;
        std::vector<float> thetas;
        MGC_TRY(opt_array<float>(m, {"layer_rope_theta", "layer_rope_thetas"}, &thetas, &present,
                                 [&](const std::string& e, float* x) {
                                     double v = 0.0;
                                     Status st = m.get_double(e, &v);
                                     *x = static_cast<float>(v);
                                     return st;
                                 }));
        if (present) {
            c.layer_rope_theta = std::move(thetas);
        } else {
            // Llama-4 style `no_rope_layers`: 1 = RoPE, 0 = NoPE.
            std::vector<uint32_t> use;
            MGC_TRY(opt_array<uint32_t>(m, {"no_rope_layers"}, &use, &present,
                                        [&](const std::string& e, uint32_t* x) { return read_u32(m, e, x); }));
            if (present) {
                MGC_REQUIRE(use.size() == c.num_layers, "no_rope_layers length != num_hidden_layers");
                for (uint32_t l = 0; l < c.num_layers; ++l) c.layer_rope_theta[l] = use[l] != 0u ? c.rope_theta : 0.0f;
            }
        }
    }
    {
        bool present = false;
        std::vector<uint32_t> taps;
        MGC_TRY(opt_array<uint32_t>(m, {"dflash_target_layer_ids", "target_layer_ids"}, &taps, &present,
                                    [&](const std::string& e, uint32_t* x) { return read_u32(m, e, x); }));
        if (present) c.tap_layer_ids = std::move(taps);
    }

    // Optional W4A4 activation scales.
    {
        std::vector<MgLayerInputScales> sc(c.num_layers);
        bool any = false;
        for (uint32_t l = 0; l < c.num_layers; ++l) {
            MGC_TRY(probe_input_scale(m, l, "gate", &sc[l].gate));
            MGC_TRY(probe_input_scale(m, l, "up", &sc[l].up));
            MGC_TRY(probe_input_scale(m, l, "down", &sc[l].down));
            any = any || sc[l].gate != 0.0f || sc[l].up != 0.0f || sc[l].down != 0.0f;
        }
        if (any) c.input_scales = std::move(sc);
    }

    // Pre-sharded per-rank bundle identity (root only).
    MGC_TRY(opt_root_u32(m, {"/tp_size", "/tp/size", "/tp/tp_size"}, &c.bundle_tp_size));
    MGC_TRY(opt_root_u32(m, {"/tp_rank", "/tp/rank", "/tp/tp_rank"}, &c.bundle_tp_rank));
    if (c.bundle_tp_size > 1u) {
        c.tp_size = c.bundle_tp_size;
        c.tp_rank = c.bundle_tp_rank;
    }

    MGC_TRY(finalize_mg_config(&c));
    *out = std::move(c);
    return Status::Ok();
}

Status parse_mg_config(const BundleInfo& info, MgConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_mg_config: null out");
    if (info.family != ModelFamily::MuseGlimmer) return fmt_err("bundle family is not muse_glimmer");
    if (info.json_meta.empty()) return fmt_err("bundle has no JSON metadata");
    {
        format::JsonMeta m;
        MGC_TRY(format::JsonMeta::parse(info.json_meta, &m));
        if (m.has("/family")) {
            std::string fam;
            MGC_TRY(m.get_string("/family", &fam));
            MGC_REQUIRE(format::model_family_from_name(fam) == ModelFamily::MuseGlimmer,
                        "/family must be \"muse_glimmer\"");
        }
        if (m.has("/family_config_version")) {
            uint64_t v = 0;
            MGC_TRY(m.get_u64("/family_config_version", &v));
            MGC_REQUIRE(v == kMgFamilyConfigVersion, "unsupported /family_config_version");
        }
    }
    MgConfig c;
    MGC_TRY(parse_mg_config_json(info.json_meta, &c));
    c.json_sha = format::hex_encode(format::blake3_hash(info.json_meta.data(), info.json_meta.size()));
    *out = std::move(c);
    return Status::Ok();
}

} // namespace stator::muse_glimmer
