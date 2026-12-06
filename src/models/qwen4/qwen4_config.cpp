// src/models/qwen4/qwen4_config.cpp — `.stator` / `.dynamo` v2 JSON metadata -> Qwen4Config (+ load-time invariants).

#include "qwen4_config.hpp"

#include "qwen4_constants.hpp"

#include "format/hash.hpp"      // stator::format::blake3_hash / hex_encode (src/format, format lane)
#include "format/json_meta.hpp" // stator::format::JsonMeta (src/format, format lane)

#include <cmath>
#include <string>
#include <utility>

namespace stator::qwen4 {

namespace {

Status fmt_err(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "qwen4 config: " + msg); }

#define QW4C_TRY(expr)                    \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

#define QW4C_REQUIRE(cond, msg)           \
    do {                                  \
        if (!(cond)) return fmt_err(msg); \
    } while (0)

Status get_u32(const format::JsonMeta& m, const std::string& ptr, uint32_t* out) {
    uint64_t v = 0;
    QW4C_TRY(m.get_u64(ptr, &v));
    if (v > 0xFFFFFFFFull) return fmt_err(ptr + " out of uint32 range");
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

bool try_i64(const format::JsonMeta& m, const std::string& ptr, int64_t* out) {
    if (!m.has(ptr)) return false;
    return m.get_i64(ptr, out).ok();
}

bool try_u64(const format::JsonMeta& m, const std::string& ptr, uint64_t* out) {
    if (!m.has(ptr)) return false;
    return m.get_u64(ptr, out).ok();
}

bool try_double(const format::JsonMeta& m, const std::string& ptr, double* out) {
    if (!m.has(ptr)) return false;
    return m.get_double(ptr, out).ok();
}

bool is_prime(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v % 2) == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2) {
        if ((v % d) == 0) return false;
    }
    return true;
}

} // namespace

uint64_t splitmix64(uint64_t v) noexcept {
    v = v + kSplitmixGamma;
    v = (v ^ (v >> 30)) * kSplitmixM1;
    v = (v ^ (v >> 27)) * kSplitmixM2;
    return v ^ (v >> 31);
}

Status compute_ple_hash(PleGeometry* g, uint64_t vocab_size) {
    if (g == nullptr || vocab_size == 0) return fmt_err("compute_ple_hash: bad arguments");
    if (g->ngram_size != 3 || g->num_heads != kPleHeads) {
        return fmt_err("PLE kernels require ngram_size 3 and 16 n-gram heads");
    }
    const uint64_t multiplier_max = 0x7FFFFFFFFFFFFFFFull / vocab_size;
    const uint64_t half_bound     = multiplier_max / 2u;
    if (half_bound == 0) return fmt_err("vocab_size too large for int64 n-gram hashing");
    const uint64_t base_seed = g->seed + kPlePrime1 * g->layer_index;
    for (uint32_t i = 0; i < g->ngram_size; ++i) {
        g->multipliers[i] = 2u * (splitmix64(base_seed + kSplitmixGamma * (i + 1u)) % half_bound) + 1u;
    }
    // P_h = n-th prime strictly greater than (base - 1), n = layer_index * num_heads + h + 1.
    const uint64_t skip = uint64_t(g->layer_index) * g->num_heads;
    uint64_t v = g->vocab_base - 1u, found = 0;
    uint32_t h = 0;
    while (h < g->num_heads) {
        ++v;
        if (is_prime(v)) {
            ++found;
            if (found > skip) g->primes[h++] = v;
        }
    }
    uint64_t acc = 0;
    for (uint32_t i = 0; i < g->num_heads; ++i) {
        g->offsets[i] = acc;
        acc += g->primes[i];
    }
    g->total_rows = acc;
    const uint64_t m = g->make_divisible == 0 ? 1u : g->make_divisible;
    g->padded_rows = ((acc + m - 1u) / m) * m;
    if (g->split_parts == 0 || (g->padded_rows % g->split_parts) != 0) {
        return fmt_err("PLE padded rows not divisible by split_ngram_parts");
    }
    if (acc > 0xFFFFFFFFull) return fmt_err("PLE row ids exceed uint32");
    return Status::Ok();
}

Status parse_qwen4_config(const BundleInfo& info, Qwen4Config* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_qwen4_config: null out");
    if (info.family != ModelFamily::Qwen4) return fmt_err("bundle family is not qwen4");
    if (info.json_meta.empty()) return fmt_err("bundle has no JSON metadata");

    format::JsonMeta m;
    QW4C_TRY(format::JsonMeta::parse(info.json_meta, &m));
    Qwen4Config c;

    std::string fam;
    QW4C_TRY(m.get_string("/family", &fam));
    QW4C_REQUIRE(fam == "qwen4", "/family must be \"qwen4\"");
    uint32_t fcv = 0;
    QW4C_TRY(get_u32(m, "/family_config_version", &fcv));
    QW4C_REQUIRE(fcv == kFamilyConfigVersion, "unsupported /family_config_version");

    const std::string d = "/dims/";
    QW4C_TRY(get_u32(m, d + "hidden_size", &c.hidden));
    QW4C_TRY(get_u32(m, d + "vocab_size", &c.vocab));
    QW4C_TRY(get_u32(m, d + "num_hidden_layers", &c.num_layers));
    QW4C_TRY(get_u32(m, d + "hc_count", &c.hc_count));
    QW4C_TRY(get_u32(m, d + "hc_lowrank", &c.hc_lowrank));
    QW4C_TRY(get_u32(m, d + "num_attention_heads", &c.num_heads));
    QW4C_TRY(get_u32(m, d + "num_key_value_heads", &c.num_kv_heads));
    QW4C_TRY(get_u32(m, d + "head_dim", &c.head_dim));
    QW4C_TRY(get_u32(m, d + "linear_num_key_heads", &c.lin_k_heads));
    QW4C_TRY(get_u32(m, d + "linear_num_value_heads", &c.lin_v_heads));
    QW4C_TRY(get_u32(m, d + "linear_key_head_dim", &c.lin_k_dim));
    QW4C_TRY(get_u32(m, d + "linear_value_head_dim", &c.lin_v_dim));
    QW4C_TRY(get_u32(m, d + "linear_conv_kernel_dim", &c.conv_kernel));
    QW4C_TRY(get_u32(m, d + "num_experts", &c.num_experts));
    QW4C_TRY(get_u32(m, d + "num_experts_per_tok", &c.top_k));
    QW4C_TRY(get_u32(m, d + "moe_intermediate_size", &c.moe_inter));
    QW4C_TRY(get_u32(m, d + "shared_expert_intermediate_size", &c.shared_inter));
    QW4C_TRY(get_u32(m, d + "indexer_n_heads", &c.idx_heads));
    QW4C_TRY(get_u32(m, d + "indexer_head_dim", &c.idx_head_dim));
    QW4C_TRY(get_u32(m, d + "indexer_budget", &c.idx_budget));
    QW4C_TRY(get_u32(m, d + "indexer_compress_ratio", &c.idx_ratio));
    uint32_t idx_kv = 0;
    QW4C_TRY(get_u32(m, d + "indexer_kv_heads", &idx_kv));
    QW4C_REQUIRE(idx_kv == 1, "indexer_kv_heads must be 1");

    bool ntp = true;
    if (m.has(d + "norm_topk_prob")) QW4C_TRY(m.get_bool(d + "norm_topk_prob", &ntp));
    c.norm_topk_prob = ntp;
    QW4C_REQUIRE(c.norm_topk_prob, "norm_topk_prob must be true (moe_route renormalises)");

    double eps = 1e-6;
    QW4C_TRY(m.get_double(d + "rms_norm_eps", &eps));
    c.eps = static_cast<float>(eps);
    QW4C_REQUIRE(c.eps == kEpsContract, "rms_norm_eps must be 1e-6 (kernel constant)");

    std::string gate_type;
    QW4C_TRY(m.get_string(d + "output_gate_type", &gate_type));
    QW4C_REQUIRE(gate_type == "sigmoid", "output_gate_type must be \"sigmoid\" (contract §2.2)");
    if (m.has(d + "tie_word_embeddings")) {
        bool tie = false;
        QW4C_TRY(m.get_bool(d + "tie_word_embeddings", &tie));
        QW4C_REQUIRE(!tie, "tie_word_embeddings must be false");
    }

    // Layer schedule.
    QW4C_REQUIRE(c.num_layers > 0 && c.num_layers <= 4096, "num_hidden_layers must be in [1, 4096]");
    c.is_full.assign(c.num_layers, 0);
    c.sub_index.assign(c.num_layers, 0);
    for (uint32_t i = 0; i < c.num_layers; ++i) {
        std::string lt;
        QW4C_TRY(m.get_string(d + "layer_types/" + std::to_string(i), &lt));
        if (lt == "full_attention" || lt == "indexed_attention") {
            c.is_full[i] = 1;
            c.sub_index[i] = static_cast<uint32_t>(c.full_layers.size());
            c.full_layers.push_back(i);
        } else if (lt == "linear_attention") {
            c.sub_index[i] = static_cast<uint32_t>(c.gdn_layers.size());
            c.gdn_layers.push_back(i);
        } else {
            return fmt_err("unknown layer type '" + lt + "'");
        }
    }
    QW4C_REQUIRE(!m.has(d + "layer_types/" + std::to_string(c.num_layers)), "layer_types longer than num_hidden_layers");
    uint32_t fai = 0;
    if (m.has(d + "full_attention_interval") && get_u32(m, d + "full_attention_interval", &fai).ok() && fai > 0) {
        for (uint32_t i = 0; i < c.num_layers; ++i) {
            QW4C_REQUIRE(c.is_full[i] == (((i + 1u) % fai) == 0 ? 1 : 0),
                         "layer_types inconsistent with full_attention_interval");
        }
    }

    // RoPE.
    double prf = 1.0, theta = 10000.0;
    if (!try_double(m, d + "rope_parameters/partial_rotary_factor", &prf)) try_double(m, d + "partial_rotary_factor", &prf);
    if (!try_double(m, d + "rope_parameters/rope_theta", &theta)) try_double(m, d + "rope_theta", &theta);
    c.rotary_dim = static_cast<uint32_t>(std::lround(double(c.head_dim) * prf));
    c.rope_theta = static_cast<float>(theta);
    uint32_t msum = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        uint64_t v = 0;
        if (try_u64(m, d + "rope_parameters/mrope_section/" + std::to_string(i), &v)) {
            c.mrope_section[i] = static_cast<uint32_t>(v);
        }
        msum += c.mrope_section[i];
    }
    QW4C_REQUIRE(msum == c.rotary_dim / 2u, "mrope_section must sum to rotary_dim / 2");

    // Tokens.
    int64_t v64 = -1;
    QW4C_REQUIRE(try_i64(m, d + "eos_token_id", &v64) && v64 >= 0, "dims.eos_token_id missing");
    c.eos_id = static_cast<int32_t>(v64);
    c.bos_id = try_i64(m, d + "bos_token_id", &v64) ? static_cast<int32_t>(v64) : -1;
    c.im_end_id = try_i64(m, "/tokenizer/im_end_id", &v64) ? static_cast<int32_t>(v64) : -1;
    uint64_t tv = 0;
    c.tokenizer_vocab = try_u64(m, "/tokenizer/vocab_size", &tv) ? static_cast<uint32_t>(tv) : c.vocab;
    QW4C_REQUIRE(c.eos_id < static_cast<int32_t>(c.vocab), "eos_token_id out of vocab");

    // MTP.
    uint64_t mtp_layers = 0;
    try_u64(m, d + "mtp_num_hidden_layers", &mtp_layers);
    c.mtp_layers = static_cast<uint32_t>(mtp_layers);
    bool inc = false;
    if (m.has("/mtp/included")) m.get_bool("/mtp/included", &inc);
    c.mtp_included = inc;

    // Kernel geometry (fixed constants shared with src/models/qwen4/kernels).
    QW4C_REQUIRE(c.hidden > 0 && (c.hidden % 128u) == 0, "hidden_size must be a multiple of 128 (FP8_Block128)");
    QW4C_REQUIRE(c.vocab > 0, "vocab_size must be > 0");
    QW4C_REQUIRE(c.hc_count >= 1 && c.hc_count <= 8, "hc_count must be 1..8");
    QW4C_REQUIRE(c.hc_lowrank > 0, "hc_lowrank must be > 0");
    QW4C_REQUIRE(c.lin_k_dim == kGdnHeadDim && c.lin_v_dim == kGdnHeadDim, "GDN key/value head dims must be 128");
    QW4C_REQUIRE(c.lin_k_heads > 0 && c.lin_v_heads >= c.lin_k_heads && (c.lin_v_heads % c.lin_k_heads) == 0,
                 "GDN value heads must be a positive multiple of key heads");
    QW4C_REQUIRE(c.conv_kernel == kGdnConvTaps, "linear_conv_kernel_dim must be 4");
    QW4C_REQUIRE(c.idx_head_dim == kQsaDim && c.idx_ratio == kQsaRatio, "QSA head dim 128 / ratio 4 required");
    QW4C_REQUIRE(c.idx_heads > 0 && c.idx_budget > 0 && (c.idx_budget % c.idx_ratio) == 0, "bad indexer budget");
    QW4C_REQUIRE(c.rotary_dim == kRotDim, "rotary dim (head_dim * partial_rotary_factor) must be 64");
    QW4C_REQUIRE(c.head_dim >= 64 && c.head_dim <= kAttnMaxHeadDim && (c.head_dim % 32u) == 0,
                 "attention head_dim must be a multiple of 32 in [64, 256]");
    QW4C_REQUIRE(c.num_kv_heads > 0 && (c.num_heads % c.num_kv_heads) == 0, "num_heads % num_kv_heads != 0");
    QW4C_REQUIRE(c.num_experts > 0 && c.num_experts <= 1024 && c.top_k > 0 && c.top_k <= 16 && c.top_k <= c.num_experts,
                 "MoE geometry outside kernel limits (E <= 1024, top_k <= 16)");
    QW4C_REQUIRE((c.moe_inter % 128u) == 0, "moe_intermediate_size must be a multiple of 128");
    QW4C_REQUIRE(c.shared_inter > 0 && (c.shared_inter % 8u) == 0, "shared_expert_intermediate_size must be a multiple of 8");
    QW4C_REQUIRE(((c.hidden * c.hc_count) % 8u) == 0 && (c.hc_lowrank % 8u) == 0, "HC widths must be multiples of 8");
    QW4C_REQUIRE(!c.full_layers.empty() || !c.gdn_layers.empty(), "no layers");
    QW4C_REQUIRE(c.mtp_layers <= 1, "at most one MTP layer is supported");

    // PLE.
    if (m.has(d + "ple_layer_ids/0")) {
        PleGeometry& g = c.ple;
        uint32_t lid = 0;
        QW4C_TRY(get_u32(m, d + "ple_layer_ids/0", &lid));
        QW4C_REQUIRE(!m.has(d + "ple_layer_ids/1"), "exactly one PLE layer supported");
        QW4C_REQUIRE(lid >= 1 && lid <= c.num_layers, "ple_layer_ids out of range");
        g.present = true;
        g.layer = lid - 1u;
        g.layer_index = 0;
        QW4C_TRY(get_u32(m, d + "ple_embed_dim", &g.embed_dim));
        QW4C_TRY(get_u32(m, d + "ngram_size", &g.ngram_size));
        QW4C_TRY(get_u32(m, d + "heads_per_ngram", &g.heads_per_ngram));
        QW4C_TRY(get_u32(m, d + "ple_conv_kernel_size", &g.conv_kernel));
        QW4C_TRY(m.get_u64(d + "ngram_vocab_size_base", &g.vocab_base));
        QW4C_TRY(m.get_u64(d + "make_ngram_vocab_size_divisible_by", &g.make_divisible));
        QW4C_TRY(m.get_u64(d + "split_ngram_parts", &g.split_parts));
        QW4C_REQUIRE(g.vocab_base >= 2, "ngram_vocab_size_base must be >= 2");
        g.seed = kDefaultPleSeed;
        uint64_t seed = 0;
        if (try_u64(m, "/ple/seed", &seed) || try_u64(m, d + "seed", &seed)) g.seed = seed;
        g.num_heads = (g.ngram_size - 1u) * g.heads_per_ngram;
        QW4C_REQUIRE(g.num_heads > 0 && (g.embed_dim % g.num_heads) == 0, "ple_embed_dim % n-gram heads != 0");
        g.head_dim = g.embed_dim / g.num_heads;
        QW4C_REQUIRE(g.embed_dim == c.hidden, "ple_embed_dim must equal hidden_size");
        QW4C_REQUIRE(g.conv_kernel == 4 && (g.conv_kernel - 1u) * g.ngram_size == kPleConvLags,
                     "PLE conv must have kernel 4 and dilation 3 (9 lags)");
        QW4C_TRY(compute_ple_hash(&g, c.vocab));
        // Cross-check the packer's "ple" block when present.
        if (m.is_object("/ple")) {
            uint64_t jl = 0;
            if (try_u64(m, "/ple/layer", &jl)) QW4C_REQUIRE(jl == g.layer, "/ple/layer mismatch");
            if (try_u64(m, "/ple/padded_rows", &jl)) QW4C_REQUIRE(jl == g.padded_rows, "/ple/padded_rows mismatch");
            for (uint32_t i = 0; i < g.ngram_size; ++i) {
                if (try_u64(m, "/ple/multipliers/" + std::to_string(i), &jl)) {
                    QW4C_REQUIRE(jl == g.multipliers[i], "/ple/multipliers mismatch vs splitmix64 formula");
                }
            }
            for (uint32_t i = 0; i < g.num_heads; ++i) {
                if (try_u64(m, "/ple/primes/" + std::to_string(i), &jl)) {
                    QW4C_REQUIRE(jl == g.primes[i], "/ple/primes mismatch vs n-th prime formula");
                }
                if (try_u64(m, "/ple/offsets/" + std::to_string(i), &jl)) {
                    QW4C_REQUIRE(jl == g.offsets[i], "/ple/offsets mismatch");
                }
            }
        }
    }

    // 35B contract §1.1.
    c.is_35b = c.vocab == k35bVocab && c.hidden == k35bHidden && c.num_layers == k35bLayers;
    if (c.is_35b) {
        QW4C_REQUIRE(c.num_full() == k35bFullLayers && c.num_heads == k35bHeads && c.num_kv_heads == k35bKvHeads &&
                         c.head_dim == k35bHeadDim && c.lin_k_heads == k35bLinKHeads && c.lin_v_heads == k35bLinVHeads &&
                         c.num_experts == k35bExperts && c.top_k == k35bTopK && c.moe_inter == k35bMoeInter &&
                         c.shared_inter == k35bSharedInter && c.hc_count == k35bHcCount &&
                         c.hc_lowrank == k35bHcLowrank && c.idx_heads == k35bIndexerHeads &&
                         c.idx_budget == k35bIndexerBudget && c.eos_id == k35bEosId && c.rope_theta == kRopeThetaContract,
                     "35B config deviates from contract §1.1");
        for (uint32_t i = 0; i < c.num_full(); ++i) {
            QW4C_REQUIRE(c.full_layers[i] == 4u * i + 3u, "35B full-attention layers must be 3, 7, ..., 39");
        }
        QW4C_REQUIRE(c.ple.present && c.ple.layer == 1 && c.ple.padded_rows == k35bPlePaddedRows &&
                         c.ple.head_dim == kPleHeadDim35b,
                     "35B PLE geometry deviates from contract §5");
        for (uint32_t i = 0; i < 3; ++i) {
            QW4C_REQUIRE(c.ple.multipliers[i] == kPle35b.mult[i], "35B PLE multipliers != contract §5.1");
        }
        for (uint32_t h = 0; h < 16; ++h) {
            QW4C_REQUIRE(c.ple.primes[h] == kPle35b.prime[h] && c.ple.offsets[h] == kPle35b.off[h],
                         "35B PLE primes/offsets != contract §5.1");
        }
        if (c.im_end_id < 0) c.im_end_id = k35bImEndId;
    }

    c.json_sha = format::hex_encode(format::blake3_hash(info.json_meta.data(), info.json_meta.size()));
    *out = std::move(c);
    return Status::Ok();
}

} // namespace stator::qwen4
