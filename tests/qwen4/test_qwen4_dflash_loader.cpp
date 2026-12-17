// tests/qwen4/test_qwen4_dflash_loader.cpp — Qwen4 DFlash2 drafter, fully GPU-free (no weights, no temp files).
//
// Everything goes through the pure `stator::qwen4::dflash_detail` API the drafter itself uses: the config.json parser
// (strings), the safetensors header validator (a synthetic header built in memory, no file), the per-slot KV / ring state
// machine, bucket + adaptive-k / confidence math, window / ring arithmetic and the suffix / prompt-lookup bypass. The JSON
// cases run only when simdjson is built in (`json_meta_backend_available()`); without it they assert the clean
// `Unsupported` failure instead and the rest of the binary still runs.

#include "models/qwen4/qwen4_dflash.hpp"

#include "format/json_meta.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace stator;
using namespace stator::qwen4;
namespace dd = stator::qwen4::dflash_detail;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

#define CHECK_OK(expr)                                                                           \
    do {                                                                                         \
        ++g_checks;                                                                              \
        const Status _s = (expr);                                                                \
        if (!_s.ok()) {                                                                          \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, \
                         _s.message.c_str());                                                    \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_FAIL(expr)                                                                                    \
    do {                                                                                                    \
        ++g_checks;                                                                                         \
        const Status _s = (expr);                                                                           \
        if (_s.ok()) {                                                                                      \
            std::fprintf(stderr, "CHECK_FAIL (expected an error) %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            ++g_failures;                                                                                   \
        }                                                                                                   \
    } while (0)

bool have_json() { return format::json_meta_backend_available(); }

// ---------------------------------------------------------------------------------------------------------------------
// config.json
// ---------------------------------------------------------------------------------------------------------------------
std::string cfg_json(const std::string& top_extra = "", const std::string& df = "\"target_layer_ids\":[19,23,27,31,35]",
                     bool with_df = true) {
    std::string s =
        "{\"hidden_size\":2048,\"num_hidden_layers\":5,\"num_attention_heads\":16,\"num_key_value_heads\":2,"
        "\"head_dim\":128,\"intermediate_size\":6144,\"vocab_size\":248320,\"sliding_window\":2048,"
        "\"rms_norm_eps\":1e-6,\"rope_theta\":10000000.0";
    if (!top_extra.empty()) s += "," + top_extra;
    if (with_df) s += ",\"dflash_config\":{" + df + "}";
    s += "}";
    return s;
}

std::string erase_sub(std::string s, const std::string& sub) {
    const size_t p = s.find(sub);
    if (p != std::string::npos) s.erase(p, sub.size());
    return s;
}

std::string replace_sub(std::string s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    if (p != std::string::npos) s.replace(p, from.size(), to);
    return s;
}

void test_config_struct_defaults() {
    const Qwen4DFlashConfig c;
    CHECK(c.num_layers == 5 && c.hidden_size == 2048 && c.intermediate_size == 6144);
    CHECK(c.num_q_heads == 16 && c.num_kv_heads == 2 && c.head_dim == 128);
    CHECK(c.vocab_size == 248320 && c.block_size == 8 && c.sliding_window == 2048);
    CHECK(c.conv_kernel_size == 2 && c.conv_group_size == 16 && c.selector_rank == 256 && c.selector_top_k == 16);
    CHECK(c.mask_token_id == 248077 && c.is_causal && c.output_multiplier == 1.0f);
    CHECK(c.rope_theta == 1e7f && c.rms_norm_eps == 1e-6f);
    CHECK(c.target_layer_ids.size() == 5 && c.target_layer_ids[0] == 19 && c.target_layer_ids[4] == 35);
    CHECK(kDFlashRingCap == 2048u + 64u && kDFlashRingCap == c.sliding_window + kDFlashRingSlack);
    const Qwen4DFlashProposal p;
    CHECK(p.k == 0 && !p.from_suffix && p.ids[15] == 0 && p.probs[15] == 0.0f);
    static_assert(std::is_final_v<Qwen4DFlashDrafter>);
    static_assert(!std::is_copy_constructible_v<Qwen4DFlashDrafter>);
    static_assert(!std::is_copy_assignable_v<Qwen4DFlashDrafter>);
    static_assert(sizeof(Qwen4DFlashProposal::ids) == 64 && sizeof(Qwen4DFlashProposal::probs) == 64);
}

void test_config_parser() {
    if (!have_json()) {
        Qwen4DFlashConfig c;
        CHECK(dd::parse_config_json(cfg_json(), &c).code == ErrorCode::Unsupported);
        std::fprintf(stderr, "[note] simdjson not built in: config parser cases skipped\n");
        return;
    }
    // defaults of the optional keys + the explicit required ones
    {
        Qwen4DFlashConfig c;
        CHECK_OK(dd::parse_config_json(cfg_json(), &c));
        CHECK(c.num_layers == 5 && c.hidden_size == 2048 && c.num_q_heads == 16 && c.num_kv_heads == 2 && c.head_dim == 128);
        CHECK(c.intermediate_size == 6144 && c.vocab_size == 248320 && c.sliding_window == 2048);
        CHECK(c.block_size == 8 && c.mask_token_id == 248077 && c.conv_kernel_size == 2 && c.conv_group_size == 16);
        CHECK(c.selector_rank == 256 && c.selector_top_k == 16 && c.output_multiplier == 1.0f && c.is_causal);
        CHECK(c.rope_theta == 1e7f && c.rms_norm_eps == 1e-6f);
        CHECK((c.target_layer_ids == std::vector<uint32_t>{19, 23, 27, 31, 35}));
    }
    // dflash_config overrides, top-level fallback, rope_parameters fallback
    {
        Qwen4DFlashConfig c;
        const std::string df =
            "\"block_size\":4,\"mask_token_id\":1234,\"conv_kernel_size\":1,\"selector_rank\":128,\"selector_top_k\":16,"
            "\"output_multiplier\":0.5,\"is_causal\":false,\"target_layer_ids\":[1,2,3]";
        CHECK_OK(dd::parse_config_json(cfg_json("", df), &c));
        CHECK(c.block_size == 4 && c.mask_token_id == 1234 && c.conv_kernel_size == 1 && c.selector_rank == 128);
        CHECK(c.output_multiplier == 0.5f && !c.is_causal);
        CHECK((c.target_layer_ids == std::vector<uint32_t>{1, 2, 3}));

        // top-level fallback for the dflash keys (no dflash_config object at all)
        Qwen4DFlashConfig t;
        CHECK_OK(dd::parse_config_json(cfg_json("\"block_size\":6,\"target_layer_ids\":[7,8],\"causal\":false", "", false), &t));
        CHECK(t.block_size == 6 && t.target_layer_ids.size() == 2 && !t.is_causal);

        // dflash_config wins over the top level for a key present in both
        Qwen4DFlashConfig w;
        CHECK_OK(dd::parse_config_json(cfg_json("\"block_size\":6", "\"block_size\":4,\"target_layer_ids\":[7]"), &w));
        CHECK(w.block_size == 4);

        // is_causal: top level before dflash_config
        Qwen4DFlashConfig k;
        CHECK_OK(dd::parse_config_json(cfg_json("\"is_causal\":true", "\"is_causal\":false,\"target_layer_ids\":[7]"), &k));
        CHECK(k.is_causal);

        // rope_parameters fallback; the flat key wins when both exist
        Qwen4DFlashConfig r;
        const std::string no_theta = erase_sub(cfg_json(), ",\"rope_theta\":10000000.0");
        CHECK_OK(dd::parse_config_json(replace_sub(no_theta, "\"dflash_config\"", "\"rope_parameters\":{\"rope_theta\":500000.0},\"dflash_config\""), &r));
        CHECK(r.rope_theta == 500000.0f);
        Qwen4DFlashConfig r2;
        CHECK_OK(dd::parse_config_json(cfg_json("\"rope_parameters\":{\"rope_theta\":500000.0}"), &r2));
        CHECK(r2.rope_theta == 1e7f);
        // partial_rotary_factor 1.0 is accepted
        Qwen4DFlashConfig p1;
        CHECK_OK(dd::parse_config_json(cfg_json("\"partial_rotary_factor\":1.0"), &p1));
    }
    // failures: *out must stay untouched
    {
        Qwen4DFlashConfig c;
        c.hidden_size = 777;
        const auto fails = [&](const std::string& js) {
            const Status st = dd::parse_config_json(js, &c);
            ++g_checks;
            if (st.ok() || c.hidden_size != 777) {
                std::fprintf(stderr, "CHECK FAILED: config should be rejected and left untouched: %s\n", js.c_str());
                ++g_failures;
            }
        };
        fails("");
        fails("not json");
        fails("[1,2,3]");
        fails("{\"hidden_size\":");
        fails(erase_sub(cfg_json(), "\"hidden_size\":2048,"));             // missing required key
        fails(erase_sub(cfg_json(), "\"vocab_size\":248320,"));
        fails(cfg_json("", "\"block_size\":8"));                          // missing target_layer_ids
        fails(cfg_json("", "\"target_layer_ids\":[]"));                   // empty
        fails(cfg_json("", "\"target_layer_ids\":[19,\"x\"]"));           // non-integer entry
        fails(cfg_json("", "\"target_layer_ids\":[-1]"));                 // negative
        fails(cfg_json("", "\"target_layer_ids\":7"));                    // not an array
        fails(cfg_json("", "\"target_layer_ids\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]"));  // > kDFlashMaxTaps
        fails(replace_sub(cfg_json(), "\"head_dim\":128", "\"head_dim\":64"));
        fails(replace_sub(cfg_json(), "\"head_dim\":128", "\"head_dim\":\"128\""));
        fails(replace_sub(cfg_json(), "\"hidden_size\":2048", "\"hidden_size\":-2048"));
        fails(replace_sub(cfg_json(), "\"hidden_size\":2048", "\"hidden_size\":5000000000"));
        fails(replace_sub(cfg_json(), "\"num_key_value_heads\":2", "\"num_key_value_heads\":3"));   // 16 % 3 != 0
        fails(replace_sub(cfg_json(), "\"num_key_value_heads\":2", "\"num_key_value_heads\":0"));
        fails(replace_sub(cfg_json(), "\"sliding_window\":2048", "\"sliding_window\":2049"));       // + 64 > 2112
        fails(replace_sub(cfg_json(), "\"sliding_window\":2048", "\"sliding_window\":0"));
        fails(replace_sub(cfg_json(), "\"rope_theta\":10000000.0", "\"rope_theta\":1.0"));
        fails(replace_sub(cfg_json(), "\"rms_norm_eps\":1e-6", "\"rms_norm_eps\":0.0"));
        fails(replace_sub(cfg_json(), "\"rms_norm_eps\":1e-6", "\"rms_norm_eps\":\"x\""));
        fails(replace_sub(cfg_json(), "\"num_hidden_layers\":5", "\"num_hidden_layers\":0"));
        fails(replace_sub(cfg_json(), "\"num_hidden_layers\":5", "\"num_hidden_layers\":33"));
        fails(cfg_json("\"partial_rotary_factor\":0.5"));
        fails(cfg_json("\"is_causal\":\"yes\""));                         // present but not a bool
        fails(cfg_json("\"is_causal\":1"));
        fails(cfg_json("", "\"is_causal\":null,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"block_size\":1,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"block_size\":17,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"selector_top_k\":8,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"selector_rank\":0,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"selector_rank\":257,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"selector_rank\":130,\"target_layer_ids\":[1]"));               // % 4 != 0
        fails(cfg_json("", "\"conv_kernel_size\":3,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"conv_group_size\":8,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"mask_token_id\":-5,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"mask_token_id\":248320,\"target_layer_ids\":[1]"));            // == vocab_size
        fails(cfg_json("", "\"output_multiplier\":0.0,\"target_layer_ids\":[1]"));
        fails(cfg_json("", "\"output_multiplier\":\"2\",\"target_layer_ids\":[1]"));
        CHECK_FAIL(dd::parse_config_json(cfg_json(), nullptr));
        CHECK(c.hidden_size == 777);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// safetensors header (synthetic, in memory)
// ---------------------------------------------------------------------------------------------------------------------
struct Ent {
    std::string           name;
    std::string           dtype = "BF16";
    std::vector<uint64_t> shape;
    uint64_t              begin = 0, end = 0;
    std::string           raw_offsets; // non-empty: replaces `"data_offsets":[b,e]` verbatim
    bool                  skip = false;
};

uint64_t numel_of(const std::vector<uint64_t>& s) {
    uint64_t n = 1;
    for (const uint64_t d : s) n *= d;
    return n;
}

std::vector<Ent> make_entries(const Qwen4DFlashConfig& cfg, uint64_t* total, uint64_t extra_vocab_rows = 0) {
    std::vector<Ent> v;
    uint64_t         off = 0;
    for (const dd::StSpec& sp : dd::expected_tensors(cfg)) {
        Ent e;
        e.name = sp.name;
        switch (sp.shape) {
            case dd::StShape::Vector: e.shape = {sp.rows}; break;
            case dd::StShape::Matrix: e.shape = {sp.rows, sp.cols}; break;
            case dd::StShape::MatrixMinRows: e.shape = {sp.rows + extra_vocab_rows, sp.cols}; break;
            case dd::StShape::ConvBase: e.shape = {2, sp.rows, sp.cols}; break;
        }
        e.begin = off;
        e.end   = off + numel_of(e.shape) * 2u;
        off     = e.end;
        v.push_back(std::move(e));
    }
    *total = off;
    return v;
}

std::string serialize(const std::vector<Ent>& es, bool with_metadata = true) {
    std::string s = "{";
    if (with_metadata) s += "\"__metadata__\":{\"format\":\"pt\"},";
    bool first = true;
    for (const Ent& e : es) {
        if (e.skip) continue;
        if (!first) s += ",";
        first = false;
        s += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) s += (i ? "," : "") + std::to_string(e.shape[i]);
        s += "],";
        s += e.raw_offsets.empty() ? "\"data_offsets\":[" + std::to_string(e.begin) + "," + std::to_string(e.end) + "]" : e.raw_offsets;
        s += "}";
    }
    return s + "}";
}

size_t find_ent(const std::vector<Ent>& es, const std::string& name) {
    for (size_t i = 0; i < es.size(); ++i) {
        if (es[i].name == name) return i;
    }
    return es.size();
}

void test_safetensors_header() {
    // prefix parsing runs without JSON
    {
        uint8_t  p[8] = {0x10, 0x01, 0, 0, 0, 0, 0, 0}; // 272, little endian
        uint64_t len  = 0;
        CHECK_OK(dd::parse_st_prefix(p, 1000, &len));
        CHECK(len == 272);
        CHECK_OK(dd::parse_st_prefix(p, 8 + 272, &len));         // header exactly fills the file
        CHECK_FAIL(dd::parse_st_prefix(p, 8 + 271, &len));       // header longer than the file
        CHECK_FAIL(dd::parse_st_prefix(p, 7, &len));             // no room for the prefix
        uint8_t zero[8] = {};
        CHECK_FAIL(dd::parse_st_prefix(zero, 1000, &len));       // empty header
        uint8_t huge[8] = {0, 0, 0, 0, 0x10, 0, 0, 0};           // 2^36
        CHECK_FAIL(dd::parse_st_prefix(huge, ~0ULL, &len));      // > 64 MiB cap
        uint8_t top[8] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
        CHECK_FAIL(dd::parse_st_prefix(top, ~0ULL, &len));       // 2^64 - 1
        CHECK_FAIL(dd::parse_st_prefix(nullptr, 100, &len));
    }

    // the expected tensor list: 6 top-level + 15 per layer, Q before K before V, unique names
    Qwen4DFlashConfig cfg;
    cfg.num_layers = 2;
    {
        const std::vector<dd::StSpec> sp = dd::expected_tensors(cfg);
        CHECK(sp.size() == 6u + 2u * 15u);
        CHECK(sp[0].name == "fc.weight" && sp[0].rows == 2048 && sp[0].cols == 5u * 2048u);
        size_t q = 0, k = 0, v = 0;
        for (size_t i = 0; i < sp.size(); ++i) {
            if (sp[i].name == "layers.0.self_attn.q_proj.weight") q = i;
            if (sp[i].name == "layers.0.self_attn.k_proj.weight") k = i;
            if (sp[i].name == "layers.0.self_attn.v_proj.weight") v = i;
        }
        CHECK(q != 0 && q < k && k < v);
        for (size_t i = 0; i < sp.size(); ++i) {
            for (size_t j = i + 1; j < sp.size(); ++j) CHECK(sp[i].name != sp[j].name);
        }
        const auto find = [&](const char* n) -> const dd::StSpec& {
            for (const dd::StSpec& s : sp) {
                if (s.name == n) return s;
            }
            return sp[0];
        };
        CHECK(find("layers.1.attention_conv.base_kernel").shape == dd::StShape::ConvBase);
        CHECK(find("layers.1.attention_conv.base_kernel").rows == 2 && find("layers.1.attention_conv.base_kernel").cols == 2048);
        CHECK(find("layers.1.mlp_conv.kernel_projection.weight").rows == 2u * 2u * (2048u / 16u));
        CHECK(find("candidate_selector.predecessor_codebook").shape == dd::StShape::MatrixMinRows);
        CHECK(find("layers.0.self_attn.q_proj.weight").rows == 2048 && find("layers.0.self_attn.k_proj.weight").rows == 256);
        CHECK(find("layers.0.mlp.down_proj.weight").rows == 2048 && find("layers.0.mlp.down_proj.weight").cols == 6144);
    }

    if (!have_json()) {
        std::vector<dd::StTensorLoc> locs;
        CHECK(dd::validate_st_header("{}", 100, cfg, &locs).code == ErrorCode::Unsupported);
        std::fprintf(stderr, "[note] simdjson not built in: safetensors header cases skipped\n");
        return;
    }

    uint64_t               total = 0;
    const std::vector<Ent> good  = make_entries(cfg, &total);
    std::vector<dd::StTensorLoc> locs;

    // valid: offsets round-trip, unknown tensors + __metadata__ ignored
    {
        std::vector<Ent> es = good;
        Ent extra;
        extra.name  = "some/odd~tensor.name";
        extra.dtype = "F32";
        extra.shape = {3};
        extra.begin = total;
        extra.end   = total + 12;
        es.push_back(extra);
        CHECK_OK(dd::validate_st_header(serialize(es), total + 12, cfg, &locs));
        CHECK(locs.size() == good.size());
        for (size_t i = 0; i < locs.size(); ++i) CHECK(locs[i].begin == good[i].begin && locs[i].end == good[i].end);
        CHECK(locs[0].load_bytes == 2048ull * 5 * 2048 * 2);
        CHECK_OK(dd::validate_st_header(serialize(good, false), total, cfg, &locs));  // exactly the data size
        CHECK_FAIL(dd::validate_st_header(serialize(good), total - 2, cfg, &locs));   // data section 2 bytes short
        CHECK_FAIL(dd::validate_st_header(serialize(good), total, cfg, nullptr));
    }
    // padded-vocab codebooks: first V rows load, the stored extent is larger
    {
        uint64_t         t2 = 0;
        std::vector<Ent> es = make_entries(cfg, &t2, 64);
        CHECK_OK(dd::validate_st_header(serialize(es), t2, cfg, &locs));
        const size_t pi = find_ent(es, "candidate_selector.predecessor_codebook");
        CHECK(pi < es.size());
        if (pi < es.size()) {
            CHECK(locs[pi].load_bytes == 248320ull * 256 * 2);
            CHECK(locs[pi].end - locs[pi].begin == (248320ull + 64) * 256 * 2);
        }
        // fewer rows than the vocabulary: rejected
        es = make_entries(cfg, &t2, 0);
        es[pi].shape[0] -= 1;
        es[pi].end -= 256 * 2;
        CHECK_FAIL(dd::validate_st_header(serialize(es), t2, cfg, &locs));
    }
    // every required tensor missing / wrong dtype / wrong shape is a hard error
    for (size_t i = 0; i < good.size(); ++i) {
        std::vector<Ent> es = good;
        es[i].skip = true;
        ++g_checks;
        if (dd::validate_st_header(serialize(es), total, cfg, &locs).ok()) {
            std::fprintf(stderr, "CHECK FAILED: missing '%s' accepted\n", good[i].name.c_str());
            ++g_failures;
        }
        for (const char* dt : {"F32", "F16", "bf16", "BF16 ", ""}) {
            es      = good;
            es[i].dtype = dt;
            ++g_checks;
            if (dd::validate_st_header(serialize(es), total, cfg, &locs).ok()) {
                std::fprintf(stderr, "CHECK FAILED: dtype '%s' of '%s' accepted\n", dt, good[i].name.c_str());
                ++g_failures;
            }
        }
        // rank changed with the same byte count (a vector as [1, n], a matrix flattened to [n]) / extra trailing dim
        es = good;
        if (es[i].shape.size() == 1) es[i].shape = {1, es[i].shape[0]};
        else if (es[i].shape.size() == 2) es[i].shape = {es[i].shape[0] * es[i].shape[1]};
        else es[i].shape = {es[i].shape[0] * es[i].shape[1], es[i].shape[2]};
        ++g_checks;
        if (dd::validate_st_header(serialize(es), total, cfg, &locs).ok()) {
            std::fprintf(stderr, "CHECK FAILED: wrong rank of '%s' accepted\n", good[i].name.c_str());
            ++g_failures;
        }
        // transposed / permuted dims with the same element count
        es = good;
        if (es[i].shape.size() == 2 && es[i].shape[0] != es[i].shape[1]) std::swap(es[i].shape[0], es[i].shape[1]);
        else if (es[i].shape.size() == 3) std::swap(es[i].shape[0], es[i].shape[2]);  // [H, Kc, 2]
        else continue;
        ++g_checks;
        if (dd::validate_st_header(serialize(es), total, cfg, &locs).ok()) {
            std::fprintf(stderr, "CHECK FAILED: transposed '%s' accepted\n", good[i].name.c_str());
            ++g_failures;
        }
    }
    // a wrong geometry in the config no longer matches the header
    {
        Qwen4DFlashConfig other = cfg;
        other.target_layer_ids  = {1, 2, 3};  // fc columns 3 * H
        CHECK_FAIL(dd::validate_st_header(serialize(good), total, other, &locs));
        other = cfg;
        other.intermediate_size = 4096;
        CHECK_FAIL(dd::validate_st_header(serialize(good), total, other, &locs));
        other = cfg;
        other.num_layers = 3;  // layer 2's tensors are missing
        CHECK_FAIL(dd::validate_st_header(serialize(good), total, other, &locs));
    }
    // data_offsets: out of bounds / reversed / misaligned / wrong span / overflowing / malformed / overlapping
    {
        const size_t     i  = find_ent(good, "norm.weight");
        const size_t     fi = find_ent(good, "hidden_norm.weight");
        std::vector<Ent> es = good;
        es[i].end += 2;                                          // span != numel * 2
        CHECK_FAIL(dd::validate_st_header(serialize(es), total + 2, cfg, &locs));
        es = good;
        es[i].end -= 2;                                          // span too short
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es = good;
        es[i].begin = es[i].end + 2;                             // begin > end
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es = good;
        es[i].begin = total + 4096;                              // entirely outside the data section
        es[i].end   = es[i].begin + 4096;
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es = good;
        es[i].begin += 1;                                        // odd begin, span preserved
        es[i].end += 1;
        CHECK_FAIL(dd::validate_st_header(serialize(es), total + 2, cfg, &locs));
        es = good;
        es[i].raw_offsets = "\"data_offsets\":[18446744073709551614,18446744073709551615]";  // 2^64 - 2 .. 2^64 - 1
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es[i].raw_offsets = "\"data_offsets\":[0,18446744073709551615]";
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es[i].raw_offsets = "\"data_offsets\":[18446744073709551616,18446744073709551618]";  // beyond u64
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es[i].raw_offsets = "\"data_offsets\":[-2,0]";
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es[i].raw_offsets = "\"data_offsets\":[0]";
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es[i].raw_offsets = "\"data_offsets\":[" + std::to_string(good[i].begin) + "," + std::to_string(good[i].end) + ",0]";
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es[i].raw_offsets = "\"data_offsets\":\"nope\"";
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es[i].raw_offsets = "\"data_offsets\":[0.5,1.5]";
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        es = good;
        es[fi].begin = good[find_ent(good, "fc.weight")].begin + 4;  // overlaps fc.weight
        es[fi].end   = es[fi].begin + 2048u * 2u;
        CHECK_FAIL(dd::validate_st_header(serialize(es), total, cfg, &locs));
        // element-count overflow in a padded codebook (rows >= V passes the shape check, numel * 2 overflows u64)
        es = good;
        const size_t pi = find_ent(es, "candidate_selector.successor_codebook");
        es[pi].shape[0] = 1ULL << 62;
        CHECK_FAIL(dd::validate_st_header(serialize(es), ~0ULL, cfg, &locs));
        es[pi].shape = {1ULL << 63, 256};
        CHECK_FAIL(dd::validate_st_header(serialize(es), ~0ULL, cfg, &locs));
    }
    // malformed JSON / structure
    {
        CHECK_FAIL(dd::validate_st_header("", total, cfg, &locs));
        CHECK_FAIL(dd::validate_st_header("{", total, cfg, &locs));
        CHECK_FAIL(dd::validate_st_header("[]", total, cfg, &locs));
        CHECK_FAIL(dd::validate_st_header("{}", total, cfg, &locs));
        std::string s = serialize(good);
        CHECK_FAIL(dd::validate_st_header(replace_sub(s, "\"fc.weight\":{\"dtype\":\"BF16\"", "\"fc.weight\":{\"dtype\":7"), total, cfg, &locs));
        CHECK_FAIL(dd::validate_st_header(replace_sub(s, "\"dtype\":\"BF16\",\"shape\":[2048,10240]", "\"dtype\":\"BF16\",\"shape\":[2048,-1]"), total, cfg, &locs));
        CHECK_FAIL(dd::validate_st_header(replace_sub(s, "\"shape\":[2048,10240]", "\"shape\":\"x\""), total, cfg, &locs));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// ring / slot state machine / window math
// ---------------------------------------------------------------------------------------------------------------------
void test_ring_and_state() {
    CHECK(dd::ring_slot(0) == 0 && dd::ring_slot(2111) == 2111 && dd::ring_slot(2112) == 0 && dd::ring_slot(2113) == 1);
    CHECK(dd::ring_slot(2112ull * 1000 + 5) == 5 && dd::ring_slot(0xffffffffull) == uint32_t(0xffffffffull % 2112));
    CHECK(dd::window_lo(0, 2048) == 0 && dd::window_lo(2047, 2048) == 0 && dd::window_lo(2048, 2048) == 1 && dd::window_lo(5000, 2048) == 2953);
    CHECK(dd::window_lo(10, 1) == 10 && dd::window_lo(0, 1) == 0);
    CHECK(dd::attn_span(0, 8, 2048) == 8 && dd::attn_span(5000, 8, 2048) == 2055 && dd::attn_span(5000, 16, 2048) == 2063);
    CHECK(dd::ring_lo(0) == 0 && dd::ring_lo(2112) == 0 && dd::ring_lo(2113) == 1 && dd::ring_lo(10000) == 10000 - 2112);
    // ingest_first_row: only rows that survive the ring are computed
    CHECK(dd::ingest_first_row(0, 100) == 0 && dd::ingest_first_row(0, 2112) == 0 && dd::ingest_first_row(0, 2113) == 1);
    CHECK(dd::ingest_first_row(0, 10000) == 10000 - 2112 && dd::ingest_first_row(9000, 1000) == 0);
    CHECK(dd::ingest_first_row(5000, 100) == 0);
    // rows 1..7 style outputs of the split heuristic
    CHECK(dd::choose_attn_splits(100, 8, 2) == 8 && dd::choose_attn_splits(256, 8, 2) == 8);
    CHECK(dd::choose_attn_splits(257, 8, 2) == 12 && dd::choose_attn_splits(1024, 8, 2) == 12);
    CHECK(dd::choose_attn_splits(1025, 8, 2) == 16 && dd::choose_attn_splits(2055, 8, 2) == 16);
    CHECK(dd::choose_attn_splits(100, 0, 2) == 1 && dd::choose_attn_splits(100, 8, 0) == 1);
    CHECK(dd::choose_attn_splits(3, 8, 2) == 3 && dd::choose_attn_splits(1, 8, 2) == 1);   // clamped to tot_k
    CHECK(dd::choose_attn_splits(0, 8, 2) == 8);                                          // tot_k == 0: no clamp

    // the slot machine: ingest / propose / truncate
    dd::SlotKv s;
    constexpr uint32_t W = 2048;
    CHECK(dd::ingest_ok(s, 0, 100, W));
    CHECK(!dd::ingest_ok(s, 1, 10, W));                    // hole: pos0 > kv_len
    dd::ingest_commit(&s, 0, 100);
    CHECK(s.kv_len == 100 && s.lo == 0);
    CHECK(dd::ingest_ok(s, 100, 5, W) && dd::ingest_ok(s, 60, 5, W) && !dd::ingest_ok(s, 101, 5, W));
    const dd::SlotKv big{0x7ffffff0u, 0u};
    CHECK(dd::ingest_ok(big, 0x7ffffff0u, 15, W) && !dd::ingest_ok(big, 0x7ffffff0u, 16, W));   // position overflow (2^31 - 1)
    dd::ingest_commit(&s, 60, 5);                           // re-ingest below kv_len SHORTENS the context
    CHECK(s.kv_len == 65 && s.lo == 0);
    CHECK(dd::propose_ok(s, 65, W) && dd::propose_ok(s, 0, W) && !dd::propose_ok(s, 66, W));
    dd::propose_commit(&s, 50, 8);                          // clamp to anchor; speculative rows [50, 58)
    CHECK(s.kv_len == 50 && s.lo == 0);
    dd::propose_commit(&s, 98, 8);                          // anchor above kv_len is never allowed by propose_ok; kv_len never grows
    CHECK(s.kv_len == 50 && s.lo == 0);
    // truncate: plain clamp while the ring has not wrapped
    CHECK(dd::truncate_kv(&s, 20, 2048) && s.kv_len == 20);
    CHECK(dd::truncate_kv(&s, 9999, 2048) && s.kv_len == 20);   // never grows
    CHECK(dd::truncate_kv(&s, 0, 2048) && s.kv_len == 0);
    // after the ring wrapped a rollback of <= 64 rows is a clamp, a deeper one resets the slot
    dd::SlotKv w;
    dd::ingest_commit(&w, 0, 10000);
    CHECK(w.lo == 10000 - 2112 && w.kv_len == 10000);
    dd::propose_commit(&w, 10000, 8);                       // the block's 8 speculative rows evict 8 more context rows
    CHECK(w.lo == 10008 - 2112 && w.kv_len == 10000);
    dd::SlotKv a = w;
    CHECK(dd::truncate_kv(&a, 9950, 2048) && a.kv_len == 9950 && a.lo == 10008 - 2112);
    a = w;
    CHECK(dd::truncate_kv(&a, 10008 - 65, 2048) && a.kv_len == 10008 - 65);
    a = w;
    CHECK(!dd::truncate_kv(&a, 10008 - 66, 2048) && a.kv_len == 0 && a.lo == 0);   // 1 row beyond the slack
    a = w;
    CHECK(!dd::truncate_kv(&a, 3000, 2048) && a.kv_len == 0);
    // a smaller attention window tolerates deeper rollbacks (window_lo moves up with the anchor, so slack = cap - window + 1)
    a = w;
    CHECK(dd::truncate_kv(&a, 9000, 64) && a.kv_len == 9000);
    // rolling back to 0 on a wrapped ring: window_lo(0) = 0 < lo => reset
    a = w;
    CHECK(!dd::truncate_kv(&a, 0, 2048) && a.kv_len == 0 && a.lo == 0);
    // re-ingest below the committed length on a wrapped ring: refused when the rows below pos0 are gone, fine near the tip
    CHECK(!dd::ingest_ok(w, 9000, 5, W));                   // window [6958, 9005) needs rows < lo = 7896
    CHECK(dd::ingest_ok(w, 9990, 5, W) && dd::ingest_ok(w, 10000, 8, W));
    CHECK(dd::ingest_ok(w, 0, 3000, W));                    // a rewrite from 0 only needs its own rows
    a = w;
    dd::ingest_commit(&a, 0, 3000);
    CHECK(a.kv_len == 3000 && a.lo == 3000 - 2112 && dd::propose_ok(a, 3000, W));
    // slot reuse without reset_slot: a fresh sequence after a long one must not inherit the old ring's eviction state
    dd::SlotKv r;
    dd::ingest_commit(&r, 0, 5000);
    dd::ingest_commit(&r, 0, 10);
    CHECK(r.kv_len == 10 && r.lo == 0 && dd::propose_ok(r, 10, W));
    dd::propose_commit(&r, 10, 8);
    CHECK(r.kv_len == 10 && r.lo == 0 && dd::propose_ok(r, 10, W));
}

// ---------------------------------------------------------------------------------------------------------------------
// bucket math, adaptive k / confidence truncation
// ---------------------------------------------------------------------------------------------------------------------
void test_bucket_and_adaptive_k() {
    const uint32_t expect[17] = {0, 1, 3, 3, 5, 5, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 15};
    for (uint32_t raw = 0; raw <= 16; ++raw) CHECK(dd::bucket_verify_k(raw, 15) == expect[raw]);
    CHECK(dd::bucket_verify_k(8, 7) == 7 && dd::bucket_verify_k(2, 1) == 1 && dd::bucket_verify_k(1, 1) == 1);
    CHECK(dd::bucket_verify_k(5, 0) == 0 && dd::bucket_verify_k(0, 7) == 0 && dd::bucket_verify_k(100, 15) == 15);
    CHECK(dd::bucket_verify_k(4, 4) == 4);                       // clamped bucket 5 -> 4

    const float conf[6] = {0.9f, 0.8f, 0.3f, 0.95f, 0.1f, 0.99f};
    CHECK(dd::conf_truncate(conf, 6, 0.0f, false) == 6);        // cut <= 0 keeps everything
    CHECK(dd::conf_truncate(conf, 6, -1.0f, false) == 6);
    // cumulative chain confidence: cum = 0.9, 0.72, 0.216, 0.2052, 0.02052, 0.0203
    CHECK(dd::conf_truncate(conf, 6, 0.5f, false) == 2);        // first position whose cumulative product is below the cut
    CHECK(dd::conf_truncate(conf, 6, 0.8f, false) == 1);        // 0.72 < 0.8 (a per-step rule would keep 2)
    CHECK(dd::conf_truncate(conf, 6, 0.9f, false) == 1);        // cum[0] == cut is kept (strict <)
    CHECK(dd::conf_truncate(conf, 6, 0.85f, false) == 1);
    CHECK(dd::conf_truncate(conf, 6, 0.21f, false) == 3);
    CHECK(dd::conf_truncate(conf, 6, 0.2f, false) == 4);
    const float conf2[3] = {0.5f, 1.0f, 0.25f};
    CHECK(dd::conf_truncate(conf2, 3, 0.5f, false) == 2);       // 0.5, 0.5 kept (equal), 0.125 cut
    CHECK(dd::conf_truncate(conf, 6, 0.999f, false) == 0);
    CHECK(dd::conf_truncate(conf, 6, 0.999f, true) == 1);       // keep_min_one
    CHECK(dd::conf_truncate(conf, 0, 0.5f, true) == 0);         // nothing to keep
    CHECK(dd::conf_truncate(nullptr, 5, 0.5f, false) == 5);
    CHECK(dd::conf_truncate(nullptr, 5, 0.5f, true) == 5);
    CHECK(dd::conf_truncate(conf, 3, 0.5f, false) == 2);

    CHECK(dd::adaptive_k(conf, 6, 7, 0.5f, false) == 2);
    CHECK(dd::adaptive_k(conf, 6, 1, 0.5f, false) == 1);        // capped by k_max first
    CHECK(dd::adaptive_k(conf, 6, 0, 0.5f, true) == 0);         // k_max 0: nothing, even with keep_min_one
    CHECK(dd::adaptive_k(conf, 6, 3, 0.0f, false) == 3);
    CHECK(dd::adaptive_k(conf, 2, 7, 0.0f, false) == 2);        // capped by n
    CHECK(dd::adaptive_k(conf, 6, 7, 0.999f, true) == 1);
}

// ---------------------------------------------------------------------------------------------------------------------
// suffix / prompt-lookup bypass
// ---------------------------------------------------------------------------------------------------------------------
std::vector<int32_t> cat(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> r;
    for (const auto& p : parts) r.insert(r.end(), p.begin(), p.end());
    return r;
}

void test_suffix() {
    CHECK(!dd::env_flag_disables(nullptr) && !dd::env_flag_disables("") && !dd::env_flag_disables("0"));
    CHECK(dd::env_flag_disables("1") && dd::env_flag_disables("yes") && dd::env_flag_disables("00"));

    const std::vector<int32_t> P = {10, 11, 12, 13, 14, 15};
    int32_t                    out[16];
    const auto look = [&](const std::vector<int32_t>& h, uint32_t k_max, uint32_t block, bool en = true, size_t win = dd::kSuffixScanWindow) {
        std::memset(out, 0, sizeof(out));
        return dd::suffix_lookup(std::span<const int32_t>(h.data(), h.size()), k_max, block, en, out, win);
    };

    // hit: the continuation of the earlier occurrence
    {
        const std::vector<int32_t> h = cat({P, {20, 21, 22, 23, 24}, {99, 98}, P});
        // a bare 6-gram match (match_len == 6): at most 6 tokens are drafted ("up to min(k, match_len)")
        auto r = look(h, 100, 8);
        CHECK(r.n == 6 && r.match_end == 5 && r.match_len == 6);
        const int32_t want[6] = {20, 21, 22, 23, 24, 99};
        CHECK(std::memcmp(out, want, sizeof(want)) == 0);
        r = look(h, 3, 8);
        CHECK(r.n == 3 && out[0] == 20 && out[2] == 22);                // k_max boundary
        r = look(h, 7, 8);
        CHECK(r.n == 6);
        r = look(h, 100, 4);
        CHECK(r.n == 3);                                                // smaller blocks
        r = look(h, 100, 2);
        CHECK(r.n == 1 && out[0] == 20);
        r = look(h, 100, 16);
        CHECK(r.n == 6);                                                // still bounded by match_len
        r = look(h, 0, 8);
        CHECK(r.n == 0);                                                // k_max 0
        r = look(h, 7, 1);
        CHECK(r.n == 0);                                                // block_size < 2
        r = look(h, 7, 8, /*enabled=*/false);
        CHECK(r.n == 0);                                                // STATOR_NO_V25_DFLASH_SUFFIX
        CHECK(dd::suffix_lookup(std::span<const int32_t>(h.data(), h.size()), 7, 8, true, nullptr).n == 0);
    }
    // a long common suffix (match_len 20, 50 tokens of continuation): the caps are k_max, block_size - 1 and 15
    {
        std::vector<int32_t> R, C;
        for (int32_t i = 0; i < 20; ++i) R.push_back(100 + i);
        for (int32_t i = 0; i < 30; ++i) C.push_back(200 + i);
        const std::vector<int32_t> h = cat({R, C, R});
        auto r = look(h, 100, 8);
        CHECK(r.n == 7 && r.match_end == 19 && r.match_len == 20);      // capped by block_size - 1 = 7
        CHECK(out[0] == 200 && out[6] == 206);
        r = look(h, 3, 8);
        CHECK(r.n == 3 && out[2] == 202);                               // k_max boundary
        r = look(h, 7, 8);
        CHECK(r.n == 7);
        r = look(h, 8, 8);
        CHECK(r.n == 7);                                                // never above block_size - 1
        r = look(h, 100, 4);
        CHECK(r.n == 3);
        r = look(h, 100, 2);
        CHECK(r.n == 1 && out[0] == 200);
        r = look(h, 100, 16);
        CHECK(r.n == 15 && out[14] == 214);                             // block_size 16 => 15 (ids[16] caps)
        r = look(h, 1, 8);
        CHECK(r.n == 1);
        CHECK(look(h, 0, 8).n == 0 && look(h, 7, 1).n == 0 && look(h, 7, 8, false).n == 0);
    }
    // misses
    {
        CHECK(look({}, 7, 8).n == 0);
        CHECK(look({1, 2, 3, 4, 5, 6}, 7, 8).n == 0);                     // history == the suffix only: no EARLIER occurrence
        CHECK(look({1, 2, 3, 4, 5, 6, 7}, 7, 8).n == 0);
        CHECK(look(cat({P, {1, 2, 3}, {10, 11, 12, 13, 14, 16}}), 7, 8).n == 0);   // 5 of 6 tokens match: no hit
        CHECK(look(cat({{99, 11, 12, 13, 14, 15}, {7, 7}, P}), 7, 8).n == 0);      // earlier occurrence differs in its first token
    }
    // the MOST RECENT occurrence decides
    {
        const std::vector<int32_t> h = cat({P, {1, 2}, {5}, P, {3, 4}, {6}, P});
        const auto r = look(h, 7, 8);
        CHECK(r.n >= 2 && out[0] == 3 && out[1] == 4 && r.match_end == 6 + 3 + 5);  // second occurrence (ends at 14)
    }
    // no extrapolation past the real history: a period-6 history proposes at most the 6 tokens that exist
    {
        const std::vector<int32_t> h = cat({P, P});
        auto r = look(h, 7, 8);
        CHECK(r.n == 6 && r.match_end == 5 && r.match_len == 6);
        CHECK(std::memcmp(out, P.data(), sizeof(int32_t) * 6) == 0);
        // catch-up: accept the 3 proposed tokens, query again -> the pattern is still matched
        std::vector<int32_t> h2 = h;
        h2.insert(h2.end(), P.begin(), P.begin() + 3);
        r = look(h2, 7, 8);
        CHECK(r.n >= 1 && r.match_end >= 8 && out[0] == 13);                 // continues the period (13, 14, 15, ...)
        // a longer periodic history: match_len extends backwards (bounded)
        std::vector<int32_t> h3;
        for (int rep = 0; rep < 30; ++rep) h3.insert(h3.end(), P.begin(), P.end());
        r = look(h3, 7, 8);
        CHECK(r.n == 6 && r.match_len == dd::kSuffixMaxMatch && r.match_end == h3.size() - 1 - 6);
    }
    // window bounds the scan to occurrences ending in the last `window` tokens
    {
        std::vector<int32_t> h = cat({P, {1, 2, 3}});
        for (int i = 0; i < 100; ++i) h.push_back(1000 + i);
        h.insert(h.end(), P.begin(), P.end());
        CHECK(look(h, 7, 8, true, 0).n == 6 && out[0] == 1 && out[1] == 2 && out[2] == 3);   // unlimited: found (match_len 6)
        CHECK(look(h, 7, 8, true, 4096).n == 6);
        CHECK(look(h, 7, 8, true, 50).n == 0);                // the occurrence ends ~109 tokens back
        CHECK(look(h, 7, 8, true, 200).n == 6);
        CHECK(look(h, 7, 8, true, 108).n == 0 && look(h, 7, 8, true, 109).n == 6);   // exact boundary: e = N - 1 - window
    }
    // negative / large ids are plain values (no sentinel)
    {
        const std::vector<int32_t> N = {-1, 2147483647, 0, -2147483647 - 1, 5, 6};
        const std::vector<int32_t> h = cat({N, {42}, N});
        const auto r = look(h, 7, 8);
        CHECK(r.n == 6 && out[0] == 42 && out[1] == -1 && out[2] == 2147483647 && out[4] == -2147483647 - 1);   // avail 7, match_len 6
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// strong suffix gate (STATOR_NO_V25_DFLASH_SUFFIX_GATE) + adaptive-k gate state
// ---------------------------------------------------------------------------------------------------------------------
struct GateEnvGuard {
    std::string saved;
    bool        had = false;
    GateEnvGuard() {
        const char* v = std::getenv(kDFlashNoSuffixGateEnv);
        had           = v != nullptr;
        if (had) saved = v;
    }
    ~GateEnvGuard() {
        if (had) ::setenv(kDFlashNoSuffixGateEnv, saved.c_str(), 1);
        else ::unsetenv(kDFlashNoSuffixGateEnv);
    }
};

static_assert(dd::df_gate_choose_k(dd::DfGateState{}, 7) == 7 && dd::df_gate_choose_k(dd::DfGateState{}, 0) == 0);
static_assert(dd::df_gate_choose_k(dd::DfGateState{0.0f, 0, 0}, 7) == 1 && dd::df_gate_choose_k(dd::DfGateState{0.3f, 0, 0}, 7) == 3);
static_assert(dd::df_gate_choose_k(dd::DfGateState{0.5f, 0, 0}, 7) == 5 && dd::df_gate_choose_k(dd::DfGateState{0.5f, 0, 0}, 4) == 4);
static_assert(dd::df_gate_choose_k(dd::DfGateState{0.0f, 8, 0}, 7, 8) == 7 && dd::df_gate_choose_k(dd::DfGateState{0.0f, 7, 0}, 7, 8) == 1);
static_assert(dd::df_gate_update(dd::DfGateState{}, 0, 0) == dd::DfGateState{});
static_assert(dd::df_gate_update(dd::DfGateState{0.0f, 0, 0}, 7, 7).full_streak == 1 && dd::df_gate_update(dd::DfGateState{0.0f, 0, 0}, 7, 7).steps == 1);
static_assert(dd::df_gate_update(dd::DfGateState{0.5f, 3, 2}, 99, 4).ema_accept_rate > 0.5f);
static_assert(dd::df_gate_update(dd::DfGateState{0.5f, 3, 2}, 1, 4).full_streak == 0);
// v25 reward-k: the strong-suffix gate is relaxed to match_len >= 3 AND n >= min(cap, 3).
static_assert(dd::kSuffixStrongMinMatch == 3u && dd::kSuffixStrongMinCont == 3u);
static_assert(dd::suffix_gate_accepts({7, 0, 6}, 7, 8) && dd::suffix_gate_accepts({3, 0, 6}, 7, 8) && !dd::suffix_gate_accepts({2, 0, 6}, 7, 8) &&
              dd::suffix_gate_accepts({2, 0, 6}, 7, 8, false));
static_assert(dd::suffix_gate_accepts({3, 0, 6}, 3, 8) && !dd::suffix_gate_accepts({2, 0, 6}, 3, 8) && dd::suffix_gate_accepts({1, 0, 6}, 1, 8));
static_assert(!dd::suffix_gate_accepts({4, 0, 2}, 7, 8) && dd::suffix_gate_accepts({4, 0, 3}, 7, 8) && dd::suffix_gate_accepts({4, 0, 4}, 7, 8) &&
              !dd::suffix_gate_accepts({8, 0, 9}, 7, 8, false));
static_assert(!dd::suffix_gate_accepts({0, 0, 9}, 7, 8, false) && !dd::suffix_gate_accepts({1, 0, 9}, 0, 8, false) && !dd::suffix_gate_accepts({1, 0, 9}, 7, 1, false));

void test_suffix_gate_and_df_gate() {
    GateEnvGuard guard;
    // env semantics
    ::unsetenv(kDFlashNoSuffixGateEnv);
    CHECK(dd::suffix_gate_enabled());
    ::setenv(kDFlashNoSuffixGateEnv, "", 1);
    CHECK(dd::suffix_gate_enabled());
    ::setenv(kDFlashNoSuffixGateEnv, "0", 1);
    CHECK(dd::suffix_gate_enabled());
    ::setenv(kDFlashNoSuffixGateEnv, "1", 1);
    CHECK(!dd::suffix_gate_enabled());
    ::setenv(kDFlashNoSuffixGateEnv, "yes", 1);
    CHECK(!dd::suffix_gate_enabled());
    ::unsetenv(kDFlashNoSuffixGateEnv);

    const auto S = [](const std::vector<int32_t>& h) { return std::span<const int32_t>(h.data(), h.size()); };

    // the 12-token phrase x3 + 8-gram case of prop_qwen4_dflash_parity: hit, k = 7, ids[0] = phrase[8]
    {
        const std::vector<int32_t> phrase = {101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212};
        std::vector<int32_t>       h;
        for (int r = 0; r < 3; ++r) h.insert(h.end(), phrase.begin(), phrase.end());
        h.insert(h.end(), phrase.begin(), phrase.begin() + 8);
        for (const bool gate : {true, false}) {
            Qwen4DFlashProposal p{};
            CHECK(dd::suffix_propose(S(h), 7, 8, true, gate, &p));
            CHECK(p.from_suffix && p.k == 7 && p.ids[0] == 909 && p.ids[6] == 303 && p.ids[7] == 0 && p.probs[0] == 1.0f && p.probs[7] == 0.0f);
        }
        int32_t out[16] = {};
        const auto r = dd::suffix_lookup(S(h), 7, 8, true, out, dd::kSuffixScanWindow, true);
        CHECK(r.n == 7 && r.match_end == 31 && out[0] == 909);
    }
    // period-1 run x^7: the only earlier occurrence has avail == 1 -> gated: decline (DFlash2 k = 7 runs); ungated: 1 token
    {
        const std::vector<int32_t> h(7, 5);
        Qwen4DFlashProposal        p{};
        p.k = 99;
        CHECK(!dd::suffix_propose(S(h), 7, 8, true, true, &p));
        CHECK(p.k == 0 && !p.from_suffix && p.ids[0] == 0 && p.probs[0] == 0.0f);
        CHECK(dd::suffix_propose(S(h), 7, 8, true, false, &p) && p.k == 1 && p.ids[0] == 5 && p.from_suffix);
        int32_t out[16] = {};
        out[0]          = 123;
        CHECK(dd::suffix_lookup(S(h), 7, 8, true, out, dd::kSuffixScanWindow, true).n == 0 && out[0] == 123); // out untouched on decline
        CHECK(dd::suffix_lookup(S(h), 7, 8, true, out, dd::kSuffixScanWindow, false).n == 1);
    }
    // avail == 2 (the P P overlap ... a period-3 run): the most recent occurrence decides, older ones are never substituted
    {
        // period-2 run: the most recent earlier occurrence ends 2 tokens before the end (avail == 2); the older one (avail 4)
        // is never substituted
        const std::vector<int32_t> h = {9, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2};
        Qwen4DFlashProposal        p{};
        CHECK(!dd::suffix_propose(S(h), 7, 8, true, true, &p) && p.k == 0);
        CHECK(dd::suffix_propose(S(h), 7, 8, true, false, &p) && p.k == 2 && p.ids[0] == 1 && p.ids[1] == 2);
        // cap 2 (k_max 2): n == cap == 2 is a strong hit even though 2 < 3
        CHECK(dd::suffix_propose(S(h), 2, 8, true, true, &p) && p.k == 2 && p.ids[1] == 2);
        CHECK(!dd::suffix_propose(S(h), 3, 8, true, true, &p)); // cap 3 -> needs 3, has 2
    }
    // v25 reward-k relaxed gate: a period-3 run (most recent earlier occurrence has avail == 3) now bypasses with k = 3,
    // a period-2 run (avail == 2) still never does (needs min(cap, 3) = 3 continuation tokens)
    {
        const std::vector<int32_t> h = {9, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3};
        Qwen4DFlashProposal        p{};
        CHECK(dd::suffix_propose(S(h), 7, 8, true, true, &p) && p.k == 3 && p.from_suffix);
        CHECK(p.ids[0] == 1 && p.ids[1] == 2 && p.ids[2] == 3 && p.ids[3] == 0);
    }
    // suffix disabled / bad args
    {
        std::vector<int32_t> h(30, 0);
        for (size_t i = 0; i < h.size(); ++i) h[i] = int32_t(i % 12);
        Qwen4DFlashProposal p{};
        CHECK(dd::suffix_propose(S(h), 7, 8, true, true, &p) && p.k == 7);
        CHECK(!dd::suffix_propose(S(h), 7, 8, false, true, &p) && p.k == 0);
        CHECK(!dd::suffix_propose(S(h), 0, 8, true, true, &p) && !dd::suffix_propose(S(h), 7, 1, true, false, &p));
        CHECK(!dd::suffix_propose(S(h), 7, 8, true, true, nullptr));
    }

    // DfGateState
    {
        dd::DfGateState st;
        CHECK(st.ema_accept_rate == dd::kDfGateInitRate && st.steps == 0 && st.full_streak == 0);
        CHECK(dd::df_gate_choose_k(st, 7) == 7);
        for (int i = 0; i < 40; ++i) dd::df_gate_update(&st, 0, 7);
        CHECK(st.ema_accept_rate >= 0.0f && st.ema_accept_rate < 0.01f && st.steps == 40 && st.full_streak == 0);
        CHECK(dd::df_gate_choose_k(st, 7) == 1 && dd::df_gate_choose_k(st, 1) == 1);
        st = dd::df_gate_update(st, 7, 7); // a single full accept ramps straight back to k_max
        CHECK(st.full_streak == 1 && dd::df_gate_choose_k(st, 7) == 7);
        dd::DfGateState s2;
        s2 = dd::df_gate_update(s2, 3, 4, 0.5f);
        CHECK(s2.ema_accept_rate == 0.75f && s2.steps == 1);
        CHECK(dd::df_gate_update(s2, 5, 0) == s2); // proposed == 0: no-op
        CHECK(dd::df_gate_conf_cut(dd::DfGateState{0.0f, 0, 0}) == 0.35f && dd::df_gate_conf_cut(dd::DfGateState{1.0f, 0, 0}) == 0.0f);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// v25 reward-optimal verify depth: dflash_reward_verify_k / dflash_reward_calib_update / dflash_bucket_5tier_down
// ---------------------------------------------------------------------------------------------------------------------
static_assert(std::is_trivially_copyable_v<dd::DFlashRewardCalib>);
static_assert(dd::DFlashRewardCalib{}.pred_ema == 2.0f && dd::DFlashRewardCalib{}.real_ema == 1.9f && dd::DFlashRewardCalib{}.gamma == 0.95f &&
              dd::DFlashRewardCalib{}.steps == 0u && dd::DFlashRewardCalib{} == dd::DFlashRewardCalib{});
static_assert(dd::kDFlashRewardBaseMs == 11.2f && dd::kDFlashRewardRowMs == 2.15f);
static_assert(dd::kDFlashRewardBuckets[0] == 1u && dd::kDFlashRewardBuckets[1] == 2u && dd::kDFlashRewardBuckets[2] == 3u &&
              dd::kDFlashRewardBuckets[3] == 5u && dd::kDFlashRewardBuckets[4] == 7u);
static_assert(dd::dflash_bucket_5tier_down(0) == 0 && dd::dflash_bucket_5tier_down(1) == 1 && dd::dflash_bucket_5tier_down(2) == 2 &&
              dd::dflash_bucket_5tier_down(3) == 3 && dd::dflash_bucket_5tier_down(4) == 3 && dd::dflash_bucket_5tier_down(5) == 5 &&
              dd::dflash_bucket_5tier_down(6) == 5 && dd::dflash_bucket_5tier_down(7) == 7 && dd::dflash_bucket_5tier_down(100) == 7);
static_assert(dd::dflash_reward_verify_k(nullptr, 0, 7, 1.0f) == 0 && dd::dflash_reward_verify_k(nullptr, 7, 0, 1.0f) == 0 &&
              dd::dflash_reward_verify_k(nullptr, 7, 7, 1.0f) == 1);

void test_reward_k() {
    const float ones[7] = {1, 1, 1, 1, 1, 1, 1};
    const float zeros[7] = {};
    const float p6[7]   = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
    const float p9[7]   = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    // certain drafts verify the full depth, hopeless drafts the minimum, mid confidence an interior bucket
    CHECK(dd::dflash_reward_verify_k(ones, 7, 7, 1.0f) == 7);
    CHECK(dd::dflash_reward_verify_k(p9, 7, 7, 1.0f) == 7);
    CHECK(dd::dflash_reward_verify_k(p6, 7, 7, 1.0f) == 2);
    CHECK(dd::dflash_reward_verify_k(zeros, 7, 7, 1.0f) == 1);
    // capped at min(nk, avail) and rounded DOWN into the buckets
    CHECK(dd::dflash_reward_verify_k(ones, 7, 6, 1.0f) == 5 && dd::dflash_reward_verify_k(ones, 7, 4, 1.0f) == 3);
    CHECK(dd::dflash_reward_verify_k(ones, 2, 7, 1.0f) == 2 && dd::dflash_reward_verify_k(ones, 1, 7, 1.0f) == 1);
    CHECK(dd::dflash_reward_verify_k(ones, 0, 7, 1.0f) == 0 && dd::dflash_reward_verify_k(ones, 7, 0, 1.0f) == 0);
    // null probs / NaN / negative / inf inputs are safe (read as zero confidence, or saturate at 1)
    const float nanp[7] = {std::numeric_limits<float>::quiet_NaN(), 1, 1, 1, 1, 1, 1};
    const float negp[7] = {-1, -1, -1, -1, -1, -1, -1};
    const float infp[7] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), 1, 1, 1, 1, 1};
    CHECK(dd::dflash_reward_verify_k(nullptr, 7, 7, 1.0f) == 1 && dd::dflash_reward_verify_k(nanp, 7, 7, 1.0f) == 1);
    CHECK(dd::dflash_reward_verify_k(negp, 7, 7, 1.0f) == 1);
    CHECK(dd::dflash_reward_verify_k(infp, 7, 7, 1.0f) == 7);
    CHECK(dd::dflash_reward_verify_k(ones, 7, 7, std::numeric_limits<float>::quiet_NaN()) == 1);
    CHECK(dd::dflash_reward_verify_k(ones, 7, 7, -2.0f) == 1);
    CHECK(dd::dflash_reward_verify_k(infp, 7, 7, 0.0f) == 1); // inf * 0 must not become NaN
    // gamma scales confidences: low calibration shortens, high calibration (clamped per row at 1) lengthens
    CHECK(dd::dflash_reward_verify_k(p9, 7, 7, 0.55f) <= dd::dflash_reward_verify_k(p9, 7, 7, 1.0f));
    CHECK(dd::dflash_reward_verify_k(p6, 7, 7, 1.15f) >= dd::dflash_reward_verify_k(p6, 7, 7, 1.0f));
    // ties keep the smaller b: with zero row cost and zero confidence every bucket scores identically
    CHECK(dd::dflash_reward_verify_k(zeros, 7, 7, 1.0f, 10.0f, 0.0f) == 1);
    CHECK(dd::dflash_reward_verify_k(ones, 7, 7, 1.0f, 10.0f, 0.0f) == 7); // free rows: deepest wins
    // calibration
    {
        dd::DFlashRewardCalib c;
        dd::dflash_reward_calib_update(nullptr, ones, 3, 3); // no crash
        const dd::DFlashRewardCalib before = c;
        dd::dflash_reward_calib_update(&c, ones, 0, 0); // K_draft == 0: no-op
        CHECK(c == before);
        dd::dflash_reward_calib_update(&c, nullptr, 3, 3); // null probs = zero predicted, 3 real
        CHECK(c.steps == 1 && std::fabs(c.pred_ema - 1.6f) < 1e-6f && std::fabs(c.real_ema - 2.12f) < 1e-5f);
        CHECK(std::fabs(c.gamma - std::sqrt(2.37f / 1.85f)) < 1e-5f);
        dd::DFlashRewardCalib d = before;
        dd::dflash_reward_calib_update(&d, nullptr, 3, 99); // accepted clamps to K_draft
        CHECK(d == c);
        // systematic over-confidence (probs 1, nothing accepted) drives gamma to the 0.55 floor; under-confidence to 1.15
        dd::DFlashRewardCalib lo, hi;
        for (int i = 0; i < 200; ++i) {
            dd::dflash_reward_calib_update(&lo, ones, 7, 0);
            dd::dflash_reward_calib_update(&hi, zeros, 7, 7);
            CHECK(lo.gamma >= 0.55f && lo.gamma <= 1.15f && hi.gamma >= 0.55f && hi.gamma <= 1.15f);
        }
        CHECK(lo.gamma == 0.55f && hi.gamma == 1.15f && lo.steps == 200u);
    }
}

} // namespace

int main() {
    test_config_struct_defaults();
    test_config_parser();
    test_safetensors_header();
    test_ring_and_state();
    test_bucket_and_adaptive_k();
    test_suffix();
    test_suffix_gate_and_df_gate();
    test_reward_k();
    std::printf("test_qwen4_dflash_loader: %d checks, %d failures (json backend: %s)\n", g_checks, g_failures,
                have_json() ? "yes" : "no");
    return g_failures == 0 ? 0 : 1;
}
