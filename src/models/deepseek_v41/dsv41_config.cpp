// src/models/deepseek_v41/dsv41_config.cpp — `.stator` v2 JSON metadata / HF config -> Dsv41Config (+ load-time
// invariants, config-driven CSA2 topology and CED boundary math).

#include "dsv41_config.hpp"

#include "format/hash.hpp"       // stator::format::blake3_hash / hex_encode (src/format, format lane)
#include "format/json_meta.hpp"  // stator::format::JsonMeta (src/format, format lane)

#include <algorithm>
#include <initializer_list>
#include <string>
#include <utility>

namespace stator::deepseek_v41 {

namespace {

#define DS41C_TRY(expr)                   \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

#define DS41C_REQUIRE(cond, msg)          \
    do {                                  \
        if (!(cond)) return fmt_err(msg); \
    } while (0)

Status fmt_err(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "dsv41 config: " + msg); }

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

// Optional scalar readers: absent => default kept; present but wrong type / range => FormatError.
Status opt_u32(const format::JsonMeta& m, std::string_view key, uint32_t* out) {
    const std::string ptr = locate(m, key);
    if (ptr.empty()) return Status::Ok();
    uint64_t v = 0;
    DS41C_TRY(m.get_u64(ptr, &v));
    if (v > 0xFFFFFFFFull) return fmt_err(std::string(key) + " out of uint32 range");
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

Status opt_u64(const format::JsonMeta& m, std::string_view key, uint64_t* out) {
    const std::string ptr = locate(m, key);
    if (ptr.empty()) return Status::Ok();
    return m.get_u64(ptr, out);
}

Status opt_i32(const format::JsonMeta& m, std::string_view key, int32_t* out) {
    const std::string ptr = locate(m, key);
    if (ptr.empty()) return Status::Ok();
    int64_t v = 0;
    DS41C_TRY(m.get_i64(ptr, &v));
    if (v < -2147483648ll || v > 2147483647ll) return fmt_err(std::string(key) + " out of int32 range");
    *out = static_cast<int32_t>(v);
    return Status::Ok();
}

Status opt_f32(const format::JsonMeta& m, std::string_view key, float* out) {
    const std::string ptr = locate(m, key);
    if (ptr.empty()) return Status::Ok();
    double v = 0.0;
    DS41C_TRY(m.get_double(ptr, &v));
    *out = static_cast<float>(v);
    return Status::Ok();
}

// First of several aliases that exists.
Status opt_u32_any(const format::JsonMeta& m, std::initializer_list<std::string_view> keys, uint32_t* out) {
    for (std::string_view k : keys) {
        if (!locate(m, k).empty()) return opt_u32(m, k, out);
    }
    return Status::Ok();
}

// Optional uint array: absent => *present = false.
Status opt_u32_array(const format::JsonMeta& m, std::string_view key, std::vector<uint32_t>* out, bool* present) {
    *present = false;
    const std::string ptr = locate(m, key);
    if (ptr.empty()) return Status::Ok();
    std::vector<uint32_t> v;
    for (uint32_t i = 0; i < 65536u; ++i) {
        const std::string e = ptr + "/" + std::to_string(i);
        if (!m.has(e)) break;
        uint64_t x = 0;
        DS41C_TRY(m.get_u64(e, &x));
        if (x > 0xFFFFFFFFull) return fmt_err(std::string(key) + " element out of uint32 range");
        v.push_back(static_cast<uint32_t>(x));
    }
    *out = std::move(v);
    *present = true;
    return Status::Ok();
}

// Optional tp identity at "/tp_rank" etc. (root only: the packer embeds it next to the HF config).
Status opt_root_u32(const format::JsonMeta& m, std::initializer_list<std::string_view> ptrs, uint32_t* out) {
    for (std::string_view p : ptrs) {
        if (!m.has(p)) continue;
        uint64_t v = 0;
        DS41C_TRY(m.get_u64(p, &v));
        if (v > 0xFFFFFFFFull) return fmt_err(std::string(p) + " out of uint32 range");
        *out = static_cast<uint32_t>(v);
        return Status::Ok();
    }
    return Status::Ok();
}

bool contains(const std::vector<uint32_t>& v, uint32_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

int32_t index_of(const std::vector<uint32_t>& v, uint32_t x) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] == x) return static_cast<int32_t>(i);
    }
    return -1;
}

bool strictly_increasing(const std::vector<uint32_t>& v) {
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] <= v[i - 1]) return false;
    }
    return true;
}

// Default per-layer lists, filtered to `num_layers` (1214 values when num_layers == 40).
std::vector<uint32_t> filtered(std::initializer_list<uint32_t> ids, uint32_t num_layers) {
    std::vector<uint32_t> out;
    for (uint32_t x : ids) {
        if (x < num_layers) out.push_back(x);
    }
    return out;
}

void apply_list_defaults(Dsv41Config* c, bool have_ratios, bool have_kv, bool have_idx, bool have_eng, bool have_taps) {
    const uint32_t L = c->num_layers;
    if (!have_ratios) {
        c->compress_ratios.assign(L, 0u);
        for (uint32_t l = 0; l < L; ++l) {
            c->compress_ratios[l] = (l < 2u) ? 0u : (l < c->num_encoder_layers ? 2u : 1u);
        }
    }
    if (!have_kv) c->kv_source_layer_ids = filtered({2u, 8u, 14u, 20u}, L);
    if (!have_idx) c->index_source_layer_ids = filtered({2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}, L);
    if (!have_eng) c->engram_layer_ids = filtered({1u, 14u}, L);
    if (!have_taps) {
        c->dspark_target_layer_ids.clear();
        if (L >= 3u) {
            for (uint32_t i = 0; i < 3u; ++i) c->dspark_target_layer_ids.push_back(L - 3u + i);
        }
    }
}

} // namespace

Dsv41Config make_dsv41_1214_config() {
    Dsv41Config c;
    apply_list_defaults(&c, false, false, false, false, false);
    const Status st = finalize_dsv41_config(&c);
    (void)st;  // the 1214 defaults always validate (asserted by tests/deepseek_v41)
    return c;
}

Status finalize_dsv41_config(Dsv41Config* cp) {
    if (cp == nullptr) return Status::Err(ErrorCode::InvalidArgument, "finalize_dsv41_config: null config");
    Dsv41Config& c = *cp;

    // ---- kernel-fixed geometry (kernels/dsv41_kernels.hpp has no parameter for these) ----------------------------------
    DS41C_REQUIRE(c.hidden_size == kHiddenSize, "hidden_size must be 5120 (mHC / router / Engram kernels are fixed)");
    DS41C_REQUIRE(c.head_dim == kHeadDim && c.qk_rope_head_dim == kRopeDim,
                  "head_dim must be 512 with qk_rope_head_dim 64 (CSA2 / 584 B KV record)");
    DS41C_REQUIRE(c.num_kv_heads == kNumKvHeads, "num_key_value_heads must be 1 (shared K = V latent)");
    DS41C_REQUIRE(c.o_lora_rank == kOLoraRank, "o_lora_rank must be 1024");
    DS41C_REQUIRE(c.sliding_window == kSlidingWindow, "sliding_window must be 128");
    DS41C_REQUIRE(c.index_n_heads == kIndexNumHeads && c.index_head_dim == kIndexHeadDim && c.index_topk == kIndexTopK,
                  "indexer must be 32 heads x 128 dims, top-512");
    DS41C_REQUIRE(c.hc_mult == kHcStreams && c.hc_sinkhorn_iters == kHcSinkhornIters,
                  "hc_mult must be 4 and hc_sinkhorn_iters 20");
    DS41C_REQUIRE(c.n_shared_experts == 1u, "exactly one shared expert is supported");
    DS41C_REQUIRE(c.num_layers >= 1u && c.num_layers <= 256u, "num_hidden_layers must be in [1, 256]");
    DS41C_REQUIRE(c.num_encoder_layers <= c.num_layers, "num_encoder_layers must be <= num_hidden_layers");
    DS41C_REQUIRE(c.max_position_embeddings >= 1u, "max_position_embeddings must be > 0");

    // ---- tensor parallelism ------------------------------------------------------------------------------------------
    DS41C_REQUIRE(c.tp_size == 1u || c.tp_size == kDsv41MaxTpSize, "tp_size must be 1 or 2");
    DS41C_REQUIRE(c.tp_rank < c.tp_size, "tp_rank must be < tp_size");
    const uint32_t T = c.tp_size;
    DS41C_REQUIRE(c.num_heads > 0u && (c.num_heads % (kDsv41HeadsPerGroup * T)) == 0u,
                  "num_attention_heads must be a positive multiple of 8 * tp_size (whole wo_a groups per rank)");
    c.o_groups = c.num_heads / kDsv41HeadsPerGroup;
    DS41C_REQUIRE(c.q_lora_rank > 0u && (c.q_lora_rank % kExl3HadamardBlock) == 0u,
                  "q_lora_rank must be a positive multiple of 128");
    DS41C_REQUIRE(c.vocab_size > 0u && (c.vocab_size % (kExl3HadamardBlock * T)) == 0u,
                  "vocab_size must be a multiple of 128 * tp_size (EXL3 head column split)");
    DS41C_REQUIRE(c.moe_intermediate_size > 0u && (c.moe_intermediate_size % (kExl3HadamardBlock * T)) == 0u,
                  "moe_intermediate_size must be a multiple of 128 * tp_size");
    DS41C_REQUIRE(c.n_routed_experts > 0u && c.num_experts_per_tok > 0u &&
                      c.num_experts_per_tok <= std::min(c.n_routed_experts, kDsv41MaxTopK),
                  "num_experts_per_tok must be in [1, min(n_routed_experts, 16)]");
    DS41C_REQUIRE(c.eos_token_id >= 0 && static_cast<uint32_t>(c.eos_token_id) < c.vocab_size, "eos_token_id out of vocab");

    // ---- per-layer lists ---------------------------------------------------------------------------------------------
    DS41C_REQUIRE(c.compress_ratios.size() >= c.num_layers, "compress_ratios shorter than num_hidden_layers");
    c.compress_ratios.resize(c.num_layers);  // HF lists also carry the trailing mtp.* ratios (0)
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        DS41C_REQUIRE(c.compress_ratios[l] <= 2u, "compress_ratios entries must be 0, 1 or 2");
    }
    const auto ids_ok = [&](const std::vector<uint32_t>& v) {
        return strictly_increasing(v) && (v.empty() || v.back() < c.num_layers);
    };
    DS41C_REQUIRE(ids_ok(c.kv_source_layer_ids), "kv_source_layer_ids must be strictly increasing layer ids");
    DS41C_REQUIRE(ids_ok(c.index_source_layer_ids), "index_source_layer_ids must be strictly increasing layer ids");
    DS41C_REQUIRE(ids_ok(c.engram_layer_ids), "engram_layer_ids must be strictly increasing layer ids");
    DS41C_REQUIRE(c.engram_layer_ids.empty() || c.engram_layer_ids.front() >= 1u,
                  "engram layers must be >= 1 (Engram follows the previous layer's FFN post update)");
    DS41C_REQUIRE(c.candidate_source_layer_id < 0 || static_cast<uint32_t>(c.candidate_source_layer_id) < c.num_layers,
                  "candidate_source_layer_id out of range");

    // ---- topology (contract §3.1, config-driven) ------------------------------------------------------------------------
    c.topo.assign(c.num_layers, LayerTopology{});
    c.kv_source_ratio.assign(c.kv_source_layer_ids.size(), 0);
    c.kv_slot_ratio2_index.assign(c.kv_source_layer_ids.size(), -1);
    c.num_ratio2_sources = 0;
    for (size_t k = 0; k < c.kv_source_layer_ids.size(); ++k) {
        const uint32_t src = c.kv_source_layer_ids[k];
        const uint32_t r = c.compress_ratios[src];
        DS41C_REQUIRE(r == 1u || r == 2u, "kv source layer " + std::to_string(src) + " must have compress ratio 1 or 2");
        DS41C_REQUIRE(contains(c.index_source_layer_ids, src),
                      "kv source layer " + std::to_string(src) + " must also be an index source");
        c.kv_source_ratio[k] = static_cast<int32_t>(r);
        if (r == 2u) c.kv_slot_ratio2_index[k] = static_cast<int32_t>(c.num_ratio2_sources++);
    }
    DS41C_REQUIRE(c.num_ratio2_sources <= kDsv41MaxRatio2,
                  "at most " + std::to_string(kDsv41MaxRatio2) + " ratio-2 kv sources (verify carry tape capacity)");
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        LayerTopology t{};
        t.layer_id = l;
        t.is_decoder = l >= c.num_encoder_layers;
        t.compress_ratio = c.compress_ratios[l];
        if (t.compress_ratio == 0u) {
            t.role = LayerAttnRole::Swa;
            DS41C_REQUIRE(!contains(c.kv_source_layer_ids, l) && !contains(c.index_source_layer_ids, l),
                          "SWA-only layer " + std::to_string(l) + " cannot be a kv / index source");
        } else {
            // kv source: the latest kv source <= l with the same ratio, in the same CED section.
            int32_t ks = -1;
            for (uint32_t s : c.kv_source_layer_ids) {
                if (s <= l && c.compress_ratios[s] == t.compress_ratio &&
                    (s >= c.num_encoder_layers) == t.is_decoder) {
                    ks = static_cast<int32_t>(s);
                }
            }
            DS41C_REQUIRE(ks >= 0, "layer " + std::to_string(l) + " (ratio " + std::to_string(t.compress_ratio) +
                                       ") has no preceding kv source of the same ratio in its section");
            t.kv_source = ks;
            t.kv_slot = index_of(c.kv_source_layer_ids, static_cast<uint32_t>(ks));
            if (static_cast<uint32_t>(ks) == l) {
                t.role = LayerAttnRole::Full;
                t.index_source = static_cast<int32_t>(l);
            } else if (contains(c.index_source_layer_ids, l)) {
                t.role = LayerAttnRole::Reindex;
                t.index_source = static_cast<int32_t>(l);
                t.reads_cands = true;
                DS41C_REQUIRE(c.candidate_source_layer_id == ks,
                              "reindex layer " + std::to_string(l) + " requires candidate_source_layer_id == its kv source");
            } else {
                t.role = LayerAttnRole::Reuse;
                int32_t is = -1;
                for (uint32_t s : c.index_source_layer_ids) {
                    if (s <= l && static_cast<int32_t>(s) >= ks) is = static_cast<int32_t>(s);
                }
                DS41C_REQUIRE(is >= 0, "reuse layer " + std::to_string(l) + " has no preceding index source");
                t.index_source = is;
            }
        }
        t.writes_cands = c.candidate_source_layer_id >= 0 && static_cast<uint32_t>(c.candidate_source_layer_id) == l;
        if (t.writes_cands) {
            DS41C_REQUIRE(t.role == LayerAttnRole::Full, "candidate source layer must own its kv source (role full)");
        }
        t.engram_slot = index_of(c.engram_layer_ids, l);
        t.dspark_tap_slot = index_of(c.dspark_target_layer_ids, l);
        c.topo[l] = t;
    }
    for (uint32_t s : c.index_source_layer_ids) {
        DS41C_REQUIRE(c.topo[s].index_source == static_cast<int32_t>(s),
                      "index source layer " + std::to_string(s) + " is neither a kv source nor a reindex layer");
    }
    if (c.ced_enabled()) {
        // The decoder never feeds the encoder; the first decoder layer's compressor (if any) runs in the encoder pass.
        for (uint32_t l = 0; l < c.num_encoder_layers; ++l) {
            DS41C_REQUIRE(c.topo[l].kv_source < static_cast<int32_t>(c.num_encoder_layers),
                          "encoder layer " + std::to_string(l) + " reads a decoder kv source");
        }
    }

    // ---- Engram ------------------------------------------------------------------------------------------------------
    if (!c.engram_layer_ids.empty()) {
        DS41C_REQUIRE(c.engram_max_ngram == kEngramMaxNgram && c.engram_n_heads == kEngramHeadsPerOrd &&
                          c.engram_head_dim == kEngramHeadDim,
                      "Engram must be max_ngram 4, 8 heads, head_dim 256 (engram kernels are fixed)");
        DS41C_REQUIRE(c.engram_cols() % T == 0u, "Engram columns must split evenly across ranks");
        DS41C_REQUIRE(c.engram_compressed_vocab > 0u && c.engram_vocab_size >= 2u, "bad Engram vocab sizes");
        DS41C_REQUIRE(c.engram_pad_token_id < c.vocab_size, "engram_pad_token_id out of vocab");
        DS41C_REQUIRE(c.engram_layer_ids.size() <= kDsv41MaxEngramLayers,
                      "at most " + std::to_string(kDsv41MaxEngramLayers) + " Engram layers (per-pass prefetch slots)");
    }

    // ---- DSpark ------------------------------------------------------------------------------------------------------
    if (c.dspark_num_layers > 0u) {
        DS41C_REQUIRE(c.dspark_num_layers <= 8u, "num_nextn_predict_layers must be <= 8");
        DS41C_REQUIRE(c.dspark_block_size == kDsparkBlockSize, "dspark_block_size must be 5");
        DS41C_REQUIRE(c.dspark_markov_rank == kDsparkMarkovRank, "dspark markov rank must be 256");
        DS41C_REQUIRE(c.dspark_target_layer_ids.size() == 3u && ids_ok(c.dspark_target_layer_ids),
                      "dspark_target_layer_ids must be 3 increasing layer ids (main_proj K = 3 * hidden)");
        DS41C_REQUIRE(c.dspark_noise_token_id >= 0 && static_cast<uint32_t>(c.dspark_noise_token_id) < c.vocab_size,
                      "dspark_noise_token_id out of vocab");
        DS41C_REQUIRE(c.dspark_n_routed_experts > 0u && c.dspark_num_experts_per_tok > 0u &&
                          c.dspark_num_experts_per_tok <= std::min(c.dspark_n_routed_experts, kDsv41MaxTopK),
                      "bad DSpark expert geometry");
    }

    // ---- 1214 identity ----------------------------------------------------------------------------------------------
    c.is_1214 = c.vocab_size == kVocabSize && c.num_layers == kNumLayers && c.num_encoder_layers == kNumEncoderLayers &&
                c.num_heads == kNumHeads && c.q_lora_rank == kQLoraRank && c.n_routed_experts == kNumRoutedExperts &&
                c.num_experts_per_tok == kTopKExperts && c.moe_intermediate_size == kMoeInterSize &&
                c.kv_source_layer_ids == std::vector<uint32_t>{2u, 8u, 14u, 20u} &&
                c.index_source_layer_ids == std::vector<uint32_t>{2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u} &&
                c.candidate_source_layer_id == static_cast<int32_t>(kCandSourceLayer) &&
                c.engram_layer_ids == std::vector<uint32_t>{1u, 14u};
    if (c.is_1214) {
        for (uint32_t l = 0; l < c.num_layers; ++l) {
            const LayerTopology ref = layer_topology(l);
            const LayerTopology& t = c.topo[l];
            DS41C_REQUIRE(t.is_decoder == ref.is_decoder && t.compress_ratio == ref.compress_ratio &&
                              t.role == ref.role && t.kv_source == ref.kv_source && t.kv_slot == ref.kv_slot &&
                              t.index_source == ref.index_source && t.writes_cands == ref.writes_cands &&
                              t.reads_cands == ref.reads_cands && t.engram_slot == ref.engram_slot,
                          "1214 topology of layer " + std::to_string(l) + " deviates from contract §3.1");
        }
    }
    return Status::Ok();
}

Status parse_dsv41_config_json(std::string_view json, Dsv41Config* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_dsv41_config_json: null out");
    format::JsonMeta m;
    DS41C_TRY(format::JsonMeta::parse(json, &m));
    if (!m.is_object("")) return fmt_err("metadata root must be a JSON object");

    Dsv41Config c;
    DS41C_TRY(opt_u32(m, "vocab_size", &c.vocab_size));
    DS41C_TRY(opt_u32(m, "hidden_size", &c.hidden_size));
    DS41C_TRY(opt_u32_any(m, {"num_hidden_layers", "num_layers"}, &c.num_layers));
    // Encoder split: explicit key, else the 1214 value scaled to half of the layers.
    if (!locate(m, "num_encoder_layers").empty()) {
        DS41C_TRY(opt_u32(m, "num_encoder_layers", &c.num_encoder_layers));
    } else if (c.num_layers != kNumLayers) {
        c.num_encoder_layers = c.num_layers / 2u;
    }
    DS41C_TRY(opt_u32(m, "num_attention_heads", &c.num_heads));
    {
        // Optional HF `o_groups`: must agree with heads / 8 (finalize derives o_groups from the head count).
        uint32_t og = 0;
        DS41C_TRY(opt_u32(m, "o_groups", &og));
        DS41C_REQUIRE(og == 0u || og * kDsv41HeadsPerGroup == c.num_heads, "o_groups must equal num_attention_heads / 8");
    }
    DS41C_TRY(opt_u32(m, "num_key_value_heads", &c.num_kv_heads));
    DS41C_TRY(opt_u32(m, "head_dim", &c.head_dim));
    DS41C_TRY(opt_u32(m, "qk_rope_head_dim", &c.qk_rope_head_dim));
    DS41C_TRY(opt_u32(m, "q_lora_rank", &c.q_lora_rank));
    DS41C_TRY(opt_u32(m, "o_lora_rank", &c.o_lora_rank));
    DS41C_TRY(opt_u32(m, "sliding_window", &c.sliding_window));
    DS41C_TRY(opt_u32(m, "max_position_embeddings", &c.max_position_embeddings));
    DS41C_TRY(opt_f32(m, "rms_norm_eps", &c.rms_norm_eps));

    bool have_ratios = false, have_kv = false, have_idx = false, have_eng = false, have_taps = false;
    DS41C_TRY(opt_u32_array(m, "compress_ratios", &c.compress_ratios, &have_ratios));
    DS41C_TRY(opt_u32_array(m, "kv_source_layer_ids", &c.kv_source_layer_ids, &have_kv));
    DS41C_TRY(opt_u32_array(m, "index_source_layer_ids", &c.index_source_layer_ids, &have_idx));
    DS41C_TRY(opt_u32_array(m, "engram_layer_ids", &c.engram_layer_ids, &have_eng));
    {
        bool p1 = false, p2 = false;
        DS41C_TRY(opt_u32_array(m, "dspark_target_layer_ids", &c.dspark_target_layer_ids, &p1));
        if (!p1) DS41C_TRY(opt_u32_array(m, "target_layer_ids", &c.dspark_target_layer_ids, &p2));
        have_taps = p1 || p2;
    }
    {
        // Candidate source: explicit key, else 1214's layer 20 when it exists, else none.
        const std::string ptr = locate(m, "candidate_source_layer_id");
        if (!ptr.empty()) {
            DS41C_TRY(opt_i32(m, "candidate_source_layer_id", &c.candidate_source_layer_id));
        } else if (c.num_layers <= kCandSourceLayer) {
            c.candidate_source_layer_id = -1;
        }
    }
    DS41C_TRY(opt_u32_any(m, {"index_n_heads"}, &c.index_n_heads));
    DS41C_TRY(opt_u32_any(m, {"index_head_dim"}, &c.index_head_dim));
    DS41C_TRY(opt_u32_any(m, {"index_topk"}, &c.index_topk));
    DS41C_TRY(opt_u32(m, "hc_mult", &c.hc_mult));
    DS41C_TRY(opt_u32(m, "hc_sinkhorn_iters", &c.hc_sinkhorn_iters));
    DS41C_TRY(opt_u32(m, "n_routed_experts", &c.n_routed_experts));
    DS41C_TRY(opt_u32(m, "num_experts_per_tok", &c.num_experts_per_tok));
    DS41C_TRY(opt_u32(m, "n_shared_experts", &c.n_shared_experts));
    DS41C_TRY(opt_u32(m, "moe_intermediate_size", &c.moe_intermediate_size));
    DS41C_TRY(opt_f32(m, "routed_scaling_factor", &c.routed_scaling_factor));
    DS41C_TRY(opt_f32(m, "swiglu_limit", &c.swiglu_limit));

    if (!locate(m, "engram_vocab_size").empty()) {
        DS41C_TRY(opt_u64(m, "engram_vocab_size", &c.engram_vocab_size));
    } else {
        DS41C_TRY(opt_u64(m, "engram_vocab", &c.engram_vocab_size));
    }
    DS41C_TRY(opt_u32_any(m, {"engram_max_ngram", "max_ngram"}, &c.engram_max_ngram));
    DS41C_TRY(opt_u32_any(m, {"engram_n_heads", "engram_heads"}, &c.engram_n_heads));
    DS41C_TRY(opt_u32(m, "engram_head_dim", &c.engram_head_dim));
    DS41C_TRY(opt_u32_any(m, {"engram_compressed_vocab", "compressed_vocab"}, &c.engram_compressed_vocab));
    DS41C_TRY(opt_u32_any(m, {"engram_pad_token_id", "engram_pad_id"}, &c.engram_pad_token_id));

    DS41C_TRY(opt_u32_any(m, {"num_nextn_predict_layers", "dspark_num_layers"}, &c.dspark_num_layers));
    DS41C_TRY(opt_u32(m, "dspark_block_size", &c.dspark_block_size));
    if (!locate(m, "dspark_noise_token_id").empty()) {
        DS41C_TRY(opt_i32(m, "dspark_noise_token_id", &c.dspark_noise_token_id));
    } else {
        DS41C_TRY(opt_i32(m, "dspark_noise_id", &c.dspark_noise_token_id));
    }
    DS41C_TRY(opt_u32_any(m, {"dspark_markov_rank", "markov_rank"}, &c.dspark_markov_rank));
    DS41C_TRY(opt_u32(m, "dspark_n_routed_experts", &c.dspark_n_routed_experts));
    DS41C_TRY(opt_u32(m, "dspark_num_experts_per_tok", &c.dspark_num_experts_per_tok));

    DS41C_TRY(opt_i32(m, "bos_token_id", &c.bos_token_id));
    DS41C_TRY(opt_i32(m, "eos_token_id", &c.eos_token_id));
    DS41C_TRY(opt_i32(m, "pad_token_id", &c.pad_token_id));
    DS41C_TRY(opt_i32(m, "image_token_id", &c.image_token_id));

    DS41C_TRY(opt_root_u32(m, {"/tp_size", "/tp/size", "/tp/tp_size"}, &c.tp_size));
    DS41C_TRY(opt_root_u32(m, {"/tp_rank", "/tp/rank", "/tp/tp_rank"}, &c.tp_rank));

    apply_list_defaults(&c, have_ratios, have_kv, have_idx, have_eng, have_taps);
    DS41C_TRY(finalize_dsv41_config(&c));
    *out = std::move(c);
    return Status::Ok();
}

Status parse_dsv41_config(const BundleInfo& info, Dsv41Config* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_dsv41_config: null out");
    if (info.family != ModelFamily::DeepSeekV41) return fmt_err("bundle family is not deepseek_v41");
    if (info.json_meta.empty()) return fmt_err("bundle has no JSON metadata");
    {
        format::JsonMeta m;
        DS41C_TRY(format::JsonMeta::parse(info.json_meta, &m));
        if (m.has("/family")) {
            std::string fam;
            DS41C_TRY(m.get_string("/family", &fam));
            DS41C_REQUIRE(format::model_family_from_name(fam) == ModelFamily::DeepSeekV41,
                          "/family must be \"deepseek_v41\"");
        }
        if (m.has("/family_config_version")) {
            uint64_t v = 0;
            DS41C_TRY(m.get_u64("/family_config_version", &v));
            DS41C_REQUIRE(v == kDsv41FamilyConfigVersion, "unsupported /family_config_version");
        }
    }
    Dsv41Config c;
    DS41C_TRY(parse_dsv41_config_json(info.json_meta, &c));
    c.json_sha = format::hex_encode(format::blake3_hash(info.json_meta.data(), info.json_meta.size()));
    *out = std::move(c);
    return Status::Ok();
}

Status check_dsv41_tp(const Dsv41Config& c, uint32_t tp_size, uint32_t tp_rank) {
    if (tp_size != 1u && tp_size != kDsv41MaxTpSize) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "deepseek_v41: tp_size must be 1 or 2 (got " + std::to_string(tp_size) + ")");
    }
    if (tp_rank >= tp_size) {
        return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: tp_rank " + std::to_string(tp_rank) +
                                                           " must be < tp_size " + std::to_string(tp_size));
    }
    if (c.tp_size != tp_size || c.tp_rank != tp_rank) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "deepseek_v41: bundle is pre-sharded for tp_rank " + std::to_string(c.tp_rank) + " of " +
                               std::to_string(c.tp_size) + " but the engine requested rank " + std::to_string(tp_rank) +
                               " of " + std::to_string(tp_size));
    }
    return Status::Ok();
}

CedPlan compute_ced_plan(uint32_t n) noexcept {
    CedPlan p{};
    p.n = n;
    p.prefill_end = n > 0u ? n - 1u : 0u;
    p.r0 = n > kSlidingWindow ? n - kSlidingWindow : 0u;
    p.keep = p.prefill_end - std::min(p.r0, p.prefill_end);  // == min(n - 1, 127)
    return p;
}

bool ced_stash_overlap(const CedPlan& p, uint32_t chunk_lo, uint32_t chunk_hi, uint32_t* src_row, uint32_t* dst_row,
                       uint32_t* len) noexcept {
    const uint32_t lo = std::max(chunk_lo, p.r0);
    const uint32_t hi = std::min(chunk_hi, p.prefill_end);
    if (src_row != nullptr) *src_row = 0;
    if (dst_row != nullptr) *dst_row = 0;
    if (len != nullptr) *len = 0;
    if (lo >= hi) return false;
    if (src_row != nullptr) *src_row = lo - chunk_lo;
    if (dst_row != nullptr) *dst_row = lo - p.r0;
    if (len != nullptr) *len = hi - lo;
    return true;
}

} // namespace stator::deepseek_v41
