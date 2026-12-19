// tests/property/prop_mg_dflash.cpp — deterministic-seed GPU-free property tests of the Muse-Glimmer DFlash-2 host logic
// (src/models/muse_glimmer/mg_dflash.hpp `mg_df_detail`): exactly the functions MgDFlashDrafter and MuseGlimmerEngine
// call, so these properties cover the production speculative-step bookkeeping.
//
//   D1  contract: 153 expected tensors (8 top-level + 29 per layer x 5), unique names, NVFP4 byte shapes, tap mapping
//       (offset 0 == the Qwen4 convention: capture after layer `id`), STATOR_MG_DFLASH_TAP_OFFSET parser, k clamp 1..15.
//   D2  config.json parsing (when the simdjson backend is built in): the real assistant config, defaults, rejections.
//   D3  safetensors header validation: synthetic multi-file headers with the "model." prefix, scalar [] / [1] tensor
//       scales, minimum-row codebooks; rejection of wrong dtype / shape / span / overlap / duplicate / missing tensors.
//   P1  k clamp: clamp_spec_k / step_k_cap stay in range, never exceed remaining - 1, monotone.
//   P2  KV ring state machine vs a physical model of the 2112-slot ring (tags per slot) under random ingest / propose /
//       truncate / skip_to sequences: every claimed-intact position really holds its own data, propose_ok implies the
//       whole attention window of the block is resident, ingest refusals are exactly the unsafe cases.
//   P3  T = 0 parity on a tiny deterministic "model": greedy generation with --spec off vs the speculative loop
//       (step_k_cap -> adversarial / partially correct / suffix drafts -> accept_len -> emit_block) over random prompts,
//       rejections, stop-in-block, min_tokens, ignore_eos, max_tokens and max_model_len => identical token streams,
//       identical finish reasons, and the committed length always equals prompt + emitted - 1.
//   P4  suffix bypass: proposals are real history continuations of the most recent strong match, gated (match >= 3,
//       continuation >= min(cap, 3)), never longer than the cap, never when disabled.
//
// Replay a failure with the printed `STATOR_PROP_SEED=<seed> STATOR_PROP_TRIALS=<n>`.

#include "prop_runner.hpp"

#include "models/muse_glimmer/mg_dflash.hpp"

#include "format/json_meta.hpp"

#include "stator/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace prop = stator::prop;
namespace mg   = stator::muse_glimmer;
namespace dd   = stator::muse_glimmer::mg_df_detail;
using stator::Status;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

#define PFAIL(...)                                  \
    do {                                            \
        char _b[320];                               \
        std::snprintf(_b, sizeof(_b), __VA_ARGS__); \
        *why = _b;                                  \
        return false;                               \
    } while (0)

// =====================================================================================================================
// D1 contract
// =====================================================================================================================
void test_contract() {
    const mg::MgDFlashConfig c;
    const std::vector<dd::StSpec> sp = dd::expected_tensors(c, 202048u);
    CHECK(sp.size() == 153u);
    std::set<std::string> names;
    uint32_t n_u8 = 0, n_f8 = 0, n_f32 = 0, n_bf16 = 0;
    for (const dd::StSpec& s : sp) {
        names.insert(s.name);
        if (s.dtype == dd::StDtype::U8) ++n_u8;
        if (s.dtype == dd::StDtype::F8E4M3) ++n_f8;
        if (s.dtype == dd::StDtype::F32) ++n_f32;
        if (s.dtype == dd::StDtype::BF16) ++n_bf16;
    }
    CHECK(names.size() == sp.size());
    CHECK(n_u8 == 36u && n_f8 == 36u && n_f32 == 36u);  // fc + 7 linears x 5 layers
    CHECK(n_bf16 == 153u - 108u);
    for (const dd::StSpec& s : sp) {
        if (s.name == "fc.weight") CHECK(s.dims[0] == 6656u && s.dims[1] == 5u * 6656u / 2u);
        if (s.name == "fc.weight_scale") CHECK(s.dims[0] == 6656u && s.dims[1] == 5u * 6656u / 16u);
        if (s.name == "layers.0.self_attn.k_proj.weight") CHECK(s.dims[0] == 1024u && s.dims[1] == 3328u);
        if (s.name == "layers.4.mlp.down_proj.weight_scale") CHECK(s.dims[0] == 6656u && s.dims[1] == 19968u / 16u);
        if (s.name == "layers.2.attention_conv.kernel_projection.weight") CHECK(s.dims[0] == 1664u && s.dims[1] == 6656u);
        if (s.name == "layers.2.mlp_conv.base_kernel") CHECK(s.rank == 3u && s.dims[0] == 2u && s.dims[1] == 2u && s.dims[2] == 6656u);
        if (s.name == "candidate_selector.successor_codebook") CHECK(s.min_rows && s.dims[0] == 202048u && s.dims[1] == 256u);
        if (s.name == "layers.1.self_attn.q_norm.weight") CHECK(s.dims[0] == 128u);
        if (s.name == "fc.weight_scale_2") CHECK(s.rank == 0u && s.dtype == dd::StDtype::F32);
    }

    // Tap mapping: offset 0 == Qwen4 (output of layer id), offset -1 == output of layer id - 1.
    uint32_t l = 99;
    CHECK(dd::tap_capture_layer(1u, 0, 52u, &l) && l == 1u);
    CHECK(dd::tap_capture_layer(49u, 0, 52u, &l) && l == 49u);
    CHECK(dd::tap_capture_layer(1u, -1, 52u, &l) && l == 0u);
    CHECK(!dd::tap_capture_layer(0u, -1, 52u, &l));
    CHECK(!dd::tap_capture_layer(51u, 1, 52u, &l));
    bool ok = false;
    CHECK(dd::parse_tap_offset(nullptr, &ok) == 0 && ok);
    CHECK(dd::parse_tap_offset("", &ok) == 0 && ok);
    CHECK(dd::parse_tap_offset("-1", &ok) == -1 && ok);
    CHECK(dd::parse_tap_offset("+1", &ok) == 1 && ok);
    CHECK(dd::parse_tap_offset("0", &ok) == 0 && ok);
    (void)dd::parse_tap_offset("x", &ok);
    CHECK(!ok);
    (void)dd::parse_tap_offset("-", &ok);
    CHECK(!ok);
    (void)dd::parse_tap_offset("9", &ok);
    CHECK(!ok);
    (void)dd::parse_tap_offset("1e3", &ok);
    CHECK(!ok);

    CHECK(dd::clamp_spec_k(0u) == 15u);
    CHECK(dd::clamp_spec_k(1u) == 1u);
    CHECK(dd::clamp_spec_k(15u) == 15u);
    CHECK(dd::clamp_spec_k(16u) == 15u);
    CHECK(dd::clamp_spec_k(100u) == 15u);
    CHECK(dd::clamp_spec_k(9u, 8u) == 7u);
    CHECK(dd::clamp_spec_k(3u, 1u) == 0u);
    CHECK(dd::step_k_cap(15u, 0u) == 0u && dd::step_k_cap(15u, 1u) == 0u && dd::step_k_cap(15u, 2u) == 1u);
    CHECK(dd::step_k_cap(15u, 1000u) == 15u && dd::step_k_cap(40u, 1000u) == 15u);
    CHECK(mg::kMgDfRingCap == 2112u && mg::kMgDfMaxK == 15u);
}

// =====================================================================================================================
// D2 config.json
// =====================================================================================================================
const char* kAssistantConfig = R"({
  "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 6656, "num_hidden_layers": 5,
  "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 19968,
  "rms_norm_eps": 1e-05, "rope_theta": 500000.0, "sliding_window": 2048, "is_causal": false, "vocab_size": 202048,
  "quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16},
  "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49],
                    "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16}
})";

void test_config_json() {
    if (!stator::format::json_meta_backend_available()) {
        std::printf("[prop] SKIP config.json / safetensors header checks (no simdjson backend)\n");
        return;
    }
    mg::MgDFlashConfig c;
    const Status st = dd::parse_config_json(kAssistantConfig, &c);
    CHECK(st.ok());
    if (!st.ok()) std::fprintf(stderr, "  parse: %s\n", st.message.c_str());
    CHECK(c.num_layers == 5u && c.hidden_size == 6656u && c.num_q_heads == 32u && c.num_kv_heads == 8u);
    CHECK(c.intermediate_size == 19968u && c.block_size == 16u && c.mask_token_id == 201818);
    CHECK(c.target_layer_ids == std::vector<uint32_t>({1u, 13u, 25u, 37u, 49u}));
    CHECK(!c.is_causal && c.sliding_window == 2048u && c.rope_theta == 500000.0f && c.rms_norm_eps == 1e-5f);
    CHECK(c.selector_rank == 256u && c.selector_top_k == 16u && c.conv_kernel_size == 2u && c.conv_group_size == 16u);

    const auto rejects = [](std::string j) {
        mg::MgDFlashConfig o;
        return !dd::parse_config_json(j, &o).ok();
    };
    std::string bad = kAssistantConfig;
    CHECK(rejects(std::string(R"({"hidden_size": 6656})")));
    {
        std::string j = bad;
        j.replace(j.find("\"qwen3\""), 7, "\"llama\"");
        CHECK(rejects(j));
    }
    {
        std::string j = bad;
        j.replace(j.find("\"block_size\": 16"), 16, "\"block_size\": 17");
        CHECK(rejects(j));
    }
    {
        std::string j = bad;
        j.replace(j.find("\"head_dim\": 128"), 15, "\"head_dim\": 64");
        CHECK(rejects(j));
    }
    {
        std::string j = bad;
        j.replace(j.find("\"is_causal\": false"), 18, "\"is_causal\": 0");
        CHECK(rejects(j));
    }
    {
        std::string j = bad;
        j.replace(j.find("\"selector_top_k\": 16"), 20, "\"selector_top_k\": 8");
        CHECK(rejects(j));
    }
    {
        std::string j = bad;
        j.replace(j.find("[1, 13, 25, 37, 49]"), 19, "[]");
        CHECK(rejects(j));
    }
}

// =====================================================================================================================
// D3 safetensors headers
// =====================================================================================================================
std::string st_dtype_json(dd::StDtype d) { return dd::st_dtype_name(d); }

// Builds per-file JSON headers for `specs` (round-robin over `files`), optionally with the "model." prefix and
// scalars as [] or [1]. Offsets are contiguous inside each file. `mutate(i, &dtype, &shape, &b, &e)` may break entry i.
struct HdrOpts {
    uint32_t files     = 1;
    bool     prefix    = false;
    bool     scalar_1  = false;
    int64_t  bad_index = -1;
    int      bad_kind  = 0;  // 1 dtype, 2 shape, 3 span, 4 overlap, 5 duplicate (also in the next file), 6 missing
};
void build_headers(const std::vector<dd::StSpec>& specs, const HdrOpts& o, std::vector<std::string>* hdrs,
                   std::vector<uint64_t>* data_bytes) {
    hdrs->assign(o.files, "{");
    data_bytes->assign(o.files, 0u);
    std::vector<uint64_t> off(o.files, 0u);
    std::vector<bool>     first(o.files, true);
    for (size_t i = 0; i < specs.size(); ++i) {
        const dd::StSpec& s = specs[i];
        const uint32_t    f = uint32_t(i % o.files);
        const bool        bad = int64_t(i) == o.bad_index;
        if (bad && o.bad_kind == 6) continue;
        uint64_t numel = 1;
        std::string shape = "[";
        const uint32_t rank = s.rank == 0u ? (o.scalar_1 ? 1u : 0u) : s.rank;
        for (uint32_t d = 0; d < rank; ++d) {
            uint64_t v = s.rank == 0u ? 1u : s.dims[d];
            if (s.min_rows && d == 0u) v += 7u;  // padded codebook
            if (bad && o.bad_kind == 2 && d == rank - 1u) v += 1u;
            numel *= v;
            shape += (d ? "," : "") + std::to_string(v);
        }
        if (bad && o.bad_kind == 2 && rank == 0u) {
            shape += "2";
            numel = 2u;
        }
        shape += "]";
        std::string dt = st_dtype_json(s.dtype);
        if (bad && o.bad_kind == 1) dt = s.dtype == dd::StDtype::BF16 ? "F16" : "BF16";
        uint64_t nbytes = numel * dd::st_dtype_bytes(s.dtype);
        uint64_t b = off[f], e = b + nbytes;
        if (bad && o.bad_kind == 3) e += 2u;
        if (bad && o.bad_kind == 4 && b >= 2u) {
            b -= 2u;
            e -= 2u;
        }
        off[f] = std::max(off[f], e);
        const std::string name = (o.prefix ? "model." : "") + s.name;
        std::string& h = (*hdrs)[f];
        if (!first[f]) h += ",";
        first[f] = false;
        h += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(b) +
             "," + std::to_string(e) + "]}";
        if (bad && o.bad_kind == 5) {
            const uint32_t f2 = (f + 1u) % o.files;
            std::string&   h2 = (*hdrs)[f2];
            if (!first[f2]) h2 += ",";
            first[f2] = false;
            h2 += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":" + shape + ",\"data_offsets\":[" +
                  std::to_string(off[f2]) + "," + std::to_string(off[f2] + nbytes) + "]}";
            off[f2] += nbytes;
        }
    }
    for (uint32_t f = 0; f < o.files; ++f) {
        std::string& h = (*hdrs)[f];
        if (!first[f]) h += ",";
        h += "\"__metadata__\":{\"format\":\"pt\"},\"unrelated.input_scale\":{\"dtype\":\"F32\",\"shape\":[],"
             "\"data_offsets\":[" + std::to_string(off[f]) + "," + std::to_string(off[f] + 4u) + "]}}";
        (*data_bytes)[f] = off[f] + 4u;
    }
}

struct StInput {
    mg::MgDFlashConfig cfg;
    HdrOpts            o;
};

bool prop_st(const StInput& in, std::string* why) {
    const std::vector<dd::StSpec> specs = dd::expected_tensors(in.cfg, 64u);
    std::vector<std::string>      hdrs;
    std::vector<uint64_t>         db;
    build_headers(specs, in.o, &hdrs, &db);
    std::vector<uint64_t> doff(hdrs.size());
    for (size_t i = 0; i < doff.size(); ++i) doff[i] = 1000u * (i + 1u);
    std::vector<dd::StLoc> locs;
    const Status st = dd::validate_st_headers(hdrs, doff, db, specs, &locs);
    const bool   expect_ok = in.o.bad_kind == 0 ||
                           // a span / overlap break of a zero-offset first tensor is not expressible => still valid
                           (in.o.bad_kind == 4 && in.o.bad_index < int64_t(in.o.files));
    if (st.ok() != expect_ok) PFAIL("validate -> %s (%s), expected %s", st.ok() ? "ok" : "error", st.message.c_str(),
                                    expect_ok ? "ok" : "error");
    if (!st.ok()) return true;
    if (locs.size() != specs.size()) PFAIL("locs %zu != specs %zu", locs.size(), specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        if (locs[i].file != uint32_t(i % in.o.files)) PFAIL("tensor %zu in file %u", i, locs[i].file);
        if (locs[i].begin < doff[locs[i].file]) PFAIL("tensor %zu begin below the data section", i);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < specs[i].rank; ++d) numel *= (specs[i].min_rows && d == 0u) ? specs[i].dims[d] + 7u : specs[i].dims[d];
        if (locs[i].bytes != numel * dd::st_dtype_bytes(specs[i].dtype)) PFAIL("tensor %zu bytes %llu", i, (unsigned long long)locs[i].bytes);
    }
    return true;
}

// =====================================================================================================================
// P1 k clamp
// =====================================================================================================================
struct KInput {
    uint32_t req = 0, block = 16, remaining = 0;
};
bool prop_k(const KInput& in, std::string* why) {
    const uint32_t k = dd::clamp_spec_k(in.req, in.block);
    const uint32_t hi = std::min<uint32_t>(15u, in.block > 1u ? in.block - 1u : 0u);
    if (k > hi) PFAIL("clamp %u > %u", k, hi);
    if (hi > 0u && k == 0u) PFAIL("clamp 0 with hi %u", hi);
    if (in.req >= 1u && in.req <= hi && k != in.req) PFAIL("in-range request %u changed to %u", in.req, k);
    const uint32_t c = dd::step_k_cap(k, in.remaining);
    if (c > k) PFAIL("step cap %u > k %u", c, k);
    if (in.remaining >= 1u && c > in.remaining - 1u) PFAIL("step cap %u > remaining - 1", c);
    if (in.remaining <= 1u && c != 0u) PFAIL("step cap %u with remaining %u", c, in.remaining);
    if (dd::step_k_cap(k, in.remaining + 1u) < c) PFAIL("step cap not monotone in remaining");
    if (k >= 1u && in.remaining >= 2u && c == 0u) PFAIL("zero cap with room");
    return true;
}

// =====================================================================================================================
// P2 ring state machine vs a physical ring
// =====================================================================================================================
struct RingOp {
    uint8_t  kind = 0;  // 0 ingest, 1 propose, 2 truncate, 3 skip_to, 4 prefill append
    uint32_t a = 0, b = 0;
};
struct RingInput {
    uint32_t            window = 2048;
    std::vector<RingOp> ops;
};

bool prop_ring(const RingInput& in, std::string* why) {
    constexpr uint32_t cap = mg::kMgDfRingCap;
    const uint32_t     W   = in.window;
    std::vector<int64_t> tag(cap, -1);  // position held by each ring slot (the latest write)
    std::vector<uint32_t> ver(cap, 0);  // "version" of the data: ingest writes canonical data, propose speculative
    std::vector<uint8_t>  spec(cap, 0);
    dd::SlotKv s{};
    const auto intact = [&](uint32_t p) { return tag[p % cap] == int64_t(p) && spec[p % cap] == 0u; };
    for (size_t i = 0; i < in.ops.size(); ++i) {
        const RingOp& op = in.ops[i];
        if (op.kind == 0) {
            const uint32_t pos0 = std::min(op.a, s.kv_len), n = op.b;
            const bool ok = dd::ingest_ok(s, pos0, n, W);
            // Physical truth: after the write, [max(pos0+n-cap, ...)...] — the ingest is SAFE iff every position of the
            // window before pos0 + n that is NOT rewritten by this ingest is intact before it.
            const uint32_t end = pos0 + n;
            const uint32_t wlo = dd::window_lo(end, W);
            bool safe = true;
            for (uint32_t p = wlo; p < pos0; ++p) {
                // rewritten by this ingest iff some q in [pos0, end) has q % cap == p % cap and q > p
                const bool clobbered = end > p + cap;
                if (!intact(p) || clobbered) safe = false;
            }
            if (ok && !safe) PFAIL("op %zu: ingest(%u, %u) accepted but window before pos0 not intact", i, pos0, n);
            if (!ok) continue;
            const uint32_t first = dd::ingest_first_row(pos0, n);
            for (uint32_t r = first; r < n; ++r) {
                tag[(pos0 + r) % cap] = int64_t(pos0 + r);
                spec[(pos0 + r) % cap] = 0u;
                ++ver[(pos0 + r) % cap];
            }
            dd::ingest_commit(&s, pos0, n);
        } else if (op.kind == 1) {
            const uint32_t anchor = std::min(op.a, s.kv_len);
            if (!dd::propose_ok(s, anchor, W)) continue;
            for (uint32_t p = dd::window_lo(anchor, W); p < anchor; ++p) {
                if (!intact(p)) PFAIL("op %zu: propose_ok at %u but context position %u lost", i, anchor, p);
            }
            for (uint32_t r = 0; r < mg::kMgDfMaxBlock; ++r) {
                tag[(anchor + r) % cap] = int64_t(anchor + r);
                spec[(anchor + r) % cap] = 1u;  // speculative block rows are never valid context
            }
            // The block's own window must not have been clobbered by its own writes (window - 1 + block <= cap).
            for (uint32_t p = dd::window_lo(anchor, W); p < anchor; ++p) {
                if (!intact(p)) PFAIL("op %zu: block at %u clobbered its own context %u", i, anchor, p);
            }
            dd::propose_commit(&s, anchor, mg::kMgDfMaxBlock);
        } else if (op.kind == 2) {
            (void)dd::truncate_kv(&s, op.a, W);
        } else if (op.kind == 4) {
            // Prefill append (no window policy): only the [lo, kv_len) invariant below must survive.
            const uint32_t pos0 = s.kv_len, n = op.b;
            if (!dd::ingest_append_ok(s, pos0, n)) PFAIL("op %zu: contiguous append refused", i);
            const uint32_t first = dd::ingest_first_row(pos0, n);
            for (uint32_t r = first; r < n; ++r) {
                tag[(pos0 + r) % cap]  = int64_t(pos0 + r);
                spec[(pos0 + r) % cap] = 0u;
                ++ver[(pos0 + r) % cap];
            }
            dd::ingest_commit(&s, pos0, n);
            if (dd::ingest_append_ok(s, s.kv_len + 1u, 1u)) PFAIL("op %zu: append accepted a hole", i);
        } else {
            const uint32_t pos = s.kv_len + op.a;
            if (!dd::skip_to(&s, pos)) PFAIL("op %zu: forward skip refused", i);
        }
        if (s.lo > s.kv_len) PFAIL("op %zu: lo %u > kv_len %u", i, s.lo, s.kv_len);
        for (uint32_t p = s.lo; p < s.kv_len; ++p) {
            if (!intact(p)) PFAIL("op %zu (kind %u): position %u claimed intact but slot holds %lld%s", i, op.kind, p,
                                  (long long)tag[p % cap], spec[p % cap] ? " (speculative)" : "");
        }
    }
    return true;
}

// =====================================================================================================================
// P3 T = 0 parity: speculative loop vs plain greedy loop on a tiny deterministic model
// =====================================================================================================================
enum class Fin : uint8_t { None, Stop, Length, Cancelled };

struct ParityInput {
    std::vector<int32_t> prompt;
    uint32_t vocab = 12, eos = 10, eot = 11;
    uint32_t max_tokens = 40, min_tokens = 0, max_model_len = 128, spec_k = 15;
    bool     ignore_eos = false;
    int32_t  user_stop = -1;
    uint64_t model_seed = 1, draft_seed = 2;
    uint32_t draft_quality = 50;  // % chance each draft token is correct
};

// Toy target: next token = hash(last two tokens, length, seed) — deterministic, history dependent, emits stops.
int32_t toy_next(const std::vector<int32_t>& h, const ParityInput& in) {
    uint64_t x = in.model_seed * 0x9E3779B97F4A7C15ULL + h.size() * 0xBF58476D1CE4E5B9ULL;
    if (!h.empty()) x ^= uint64_t(uint32_t(h.back())) * 0x94D049BB133111EBULL;
    if (h.size() >= 2u) x ^= uint64_t(uint32_t(h[h.size() - 2u])) << 17;
    prop::SplitMix64 sm(x);
    const uint64_t r = sm.next();
    // stop tokens are rare-ish (~1/24 each) so blocks routinely straddle them
    if (r % 24u == 0u) return int32_t(in.eos);
    if (r % 24u == 1u) return int32_t(in.eot);
    return int32_t((r >> 8) % (in.vocab - 2u));
}

struct GenState {
    std::vector<int32_t> toks;
    uint32_t prompt_len = 0, gen = 0, seq = 0;  // seq = committed target positions
    Fin      fin = Fin::None;
};

// The engine's emit() rules (mg_graph.cpp): push, gen++, stop / cancel / length.
bool emit_rule(GenState& g, const ParityInput& in, int32_t tok) {
    g.toks.push_back(tok);
    g.gen += 1u;
    const bool stop_tok = (!in.ignore_eos && (tok == int32_t(in.eos) || tok == int32_t(in.eot))) || tok == in.user_stop;
    const uint32_t by_tokens = in.max_tokens > g.gen ? in.max_tokens - g.gen : 0u;
    const uint32_t by_ctx    = in.max_model_len > g.seq + 1u ? in.max_model_len - g.seq - 1u : 0u;
    if (g.gen >= in.min_tokens && stop_tok) {
        g.fin = Fin::Stop;
        return true;
    }
    if (std::min(by_tokens, by_ctx) == 0u) {
        g.fin = Fin::Length;
        return true;
    }
    return false;
}
uint32_t remaining(const GenState& g, const ParityInput& in) {
    const uint32_t by_tokens = in.max_tokens > g.gen ? in.max_tokens - g.gen : 0u;
    const uint32_t by_ctx    = in.max_model_len > g.seq + 1u ? in.max_model_len - g.seq - 1u : 0u;
    return std::min(by_tokens, by_ctx);
}

GenState run_plain(const ParityInput& in) {
    GenState g;
    g.toks = in.prompt;
    g.prompt_len = uint32_t(in.prompt.size());
    g.seq = g.prompt_len - 1u;  // the last prompt token is the first decode row
    for (uint32_t guard = 0; guard < 100000u; ++guard) {
        if (remaining(g, in) == 0u) {
            g.fin = Fin::Length;
            break;
        }
        const int32_t t = toy_next(g.toks, in);
        g.seq += 1u;
        if (emit_rule(g, in, t)) break;
    }
    return g;
}

GenState run_spec(const ParityInput& in, uint64_t* steps, uint64_t* accepted, std::string* err) {
    GenState g;
    g.toks = in.prompt;
    g.prompt_len = uint32_t(in.prompt.size());
    g.seq = g.prompt_len - 1u;
    prop::Rng dr(in.draft_seed);
    const uint32_t spec_k = dd::clamp_spec_k(in.spec_k);
    for (uint32_t guard = 0; guard < 100000u; ++guard) {
        const uint32_t rem = remaining(g, in);
        if (rem == 0u) {
            g.fin = Fin::Length;
            break;
        }
        const uint32_t kcap = dd::step_k_cap(spec_k, rem);
        // Draft: suffix (gated) or a noisy "neural" chain conditioned on the true continuation.
        int32_t  draft[16] = {};
        uint32_t k = 0;
        mg::MgDFlashProposal sp;
        if (kcap > 0u && dd::suffix_propose(std::span<const int32_t>(g.toks), kcap, 16u, true, &sp)) {
            k = sp.k;
            for (uint32_t i = 0; i < k; ++i) draft[i] = sp.ids[i];
        } else if (kcap > 0u) {
            k = 1u + uint32_t(dr.below(kcap));
            std::vector<int32_t> h = g.toks;
            for (uint32_t i = 0; i < k; ++i) {
                const int32_t truth = toy_next(h, in);
                draft[i] = dr.below(100u) < in.draft_quality ? truth : int32_t(dr.below(in.vocab));
                h.push_back(draft[i]);
            }
        }
        if (k > kcap) {
            *err = "draft longer than the cap";
            return g;
        }
        // Verify rows 0..k: target token after [toks, draft[0..i)) (rows-exact: == a plain decode on that prefix).
        int32_t target[16] = {};
        {
            std::vector<int32_t> h = g.toks;
            for (uint32_t i = 0; i <= k; ++i) {
                target[i] = toy_next(h, in);
                if (i < k) h.push_back(draft[i]);
            }
        }
        const uint32_t n_acc = dd::accept_len(draft, k, target);
        if (n_acc > k) {
            *err = "accept_len > k";
            return g;
        }
        if (k > 0u) {
            ++*steps;
            *accepted += n_acc;
        }
        const uint32_t seq0 = g.seq;
        const uint32_t emitted = dd::emit_block(target, n_acc, [&](int32_t t) {
            g.seq += 1u;
            return emit_rule(g, in, t);
        });
        if (emitted == 0u || emitted > n_acc + 1u) {
            *err = "emit_block count out of range";
            return g;
        }
        if (g.fin == Fin::None && (emitted != n_acc + 1u || g.seq != seq0 + n_acc + 1u)) {
            *err = "unfinished step did not commit exactly n_acc + 1 rows";
            return g;
        }
        if (g.fin != Fin::None) break;
    }
    return g;
}

bool prop_parity(const ParityInput& in, std::string* why) {
    const GenState a = run_plain(in);
    uint64_t steps = 0, acc = 0;
    std::string err;
    const GenState b = run_spec(in, &steps, &acc, &err);
    if (!err.empty()) PFAIL("%s", err.c_str());
    if (a.fin != b.fin) PFAIL("finish reason %d (plain) vs %d (spec)", int(a.fin), int(b.fin));
    if (a.toks != b.toks) {
        size_t i = 0;
        while (i < a.toks.size() && i < b.toks.size() && a.toks[i] == b.toks[i]) ++i;
        PFAIL("token streams differ at %zu (plain len %zu, spec len %zu)", i, a.toks.size(), b.toks.size());
    }
    if (a.seq != b.seq || a.gen != b.gen) PFAIL("committed %u/%u vs %u/%u", a.seq, a.gen, b.seq, b.gen);
    if (b.seq + 1u != uint32_t(b.toks.size())) PFAIL("committed length %u != tokens %zu - 1", b.seq, b.toks.size());
    return true;
}

// =====================================================================================================================
// P4 suffix bypass
// =====================================================================================================================
struct SufInput {
    std::vector<int32_t> hist;
    uint32_t k_max = 15;
    bool     enabled = true;
};
bool prop_suffix(const SufInput& in, std::string* why) {
    int32_t ids[16] = {};
    const dd::SuffixMatch m = dd::suffix_lookup(std::span<const int32_t>(in.hist), in.k_max, 16u, in.enabled, ids);
    mg::MgDFlashProposal p;
    const bool hit = dd::suffix_propose(std::span<const int32_t>(in.hist), in.k_max, 16u, in.enabled, &p);
    if (!in.enabled && (hit || m.n != 0u)) PFAIL("disabled bypass proposed");
    if (!hit) {
        if (p.k != 0u) PFAIL("miss with k %u", p.k);
        return true;
    }
    const uint32_t cap = dd::suffix_cap(in.k_max, 16u);
    if (p.k == 0u || p.k > cap) PFAIL("k %u outside [1, %u]", p.k, cap);
    if (m.match_len < dd::kSuffixStrongMinMatch || p.k < std::min(cap, dd::kSuffixStrongMinCont)) PFAIL("gate violated");
    const size_t N = in.hist.size();
    if (m.match_end + 1u + p.k > N - 1u + 1u) PFAIL("continuation beyond history");
    for (uint32_t i = 0; i < p.k; ++i) {
        if (p.ids[i] != in.hist[m.match_end + 1u + i]) PFAIL("proposal %u is not the history continuation", i);
        if (p.probs[i] != 1.0f) PFAIL("suffix prob != 1");
    }
    for (uint32_t j = 0; j < dd::kSuffixMinMatch; ++j) {
        if (in.hist[m.match_end - j] != in.hist[N - 1u - j]) PFAIL("match does not end on the current suffix");
    }
    // Most recent occurrence: no later e' in (match_end, N - 1) also matches the last kSuffixMinMatch tokens.
    for (size_t e = m.match_end + 1u; e + 1u < N; ++e) {
        if (e + 1u < dd::kSuffixMinMatch) continue;
        bool eq = true;
        for (uint32_t j = 0; j < dd::kSuffixMinMatch && eq; ++j) eq = in.hist[e - j] == in.hist[N - 1u - j];
        if (eq) PFAIL("a more recent occurrence at %zu was skipped", e);
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 300);
    prop::print_banner("prop_mg_dflash", cfg);

    test_contract();
    test_config_json();

    bool ok = true;
    if (stator::format::json_meta_backend_available()) {
        ok &= prop::check<StInput>(
            "mg dflash safetensors: multi-file / prefix / scalar headers validate, broken ones are rejected", cfg,
            [](prop::Rng& r) {
                StInput in;
                in.cfg.num_layers = 1u + uint32_t(r.below(3));
                in.cfg.hidden_size = 64u;
                in.cfg.intermediate_size = 128u;
                in.cfg.num_q_heads = 2u;
                in.cfg.num_kv_heads = 1u + uint32_t(r.below(2));
                in.cfg.vocab_size = 64u;
                in.cfg.selector_rank = 32u;
                in.cfg.target_layer_ids.assign(1u + r.below(3), 0u);
                in.o.files = 1u + uint32_t(r.below(3));
                in.o.prefix = r.below(2) != 0u;
                in.o.scalar_1 = r.below(2) != 0u;
                if (r.below(3) == 0u) {
                    const auto n = dd::expected_tensors(in.cfg, 64u).size();
                    in.o.bad_index = int64_t(r.below(n));
                    in.o.bad_kind = 1 + int(r.below(6));
                    if (in.o.bad_kind == 5 && in.o.files < 2u) in.o.files = 2u;
                }
                return in;
            },
            prop_st,
            [](const StInput& in) {
                char b[160];
                std::snprintf(b, sizeof(b), "L=%u kv=%u taps=%zu files=%u prefix=%d s1=%d bad=%lld kind=%d",
                              in.cfg.num_layers, in.cfg.num_kv_heads, in.cfg.target_layer_ids.size(), in.o.files,
                              int(in.o.prefix), int(in.o.scalar_1), (long long)in.o.bad_index, in.o.bad_kind);
                return std::string(b);
            });
    }

    ok &= prop::check<KInput>(
        "mg dflash k clamp: 1..15, <= remaining - 1, monotone", cfg,
        [](prop::Rng& r) {
            KInput in;
            in.req = r.below(4u) == 0u ? uint32_t(r.below(64u)) : uint32_t(r.below(18u));
            in.block = r.below(4u) == 0u ? 1u + uint32_t(r.below(20u)) : 16u;
            in.remaining = r.below(3u) == 0u ? uint32_t(r.below(4u)) : uint32_t(r.below(100000u));
            return in;
        },
        prop_k,
        [](const KInput& in) {
            char b[96];
            std::snprintf(b, sizeof(b), "req=%u block=%u remaining=%u", in.req, in.block, in.remaining);
            return std::string(b);
        });

    ok &= prop::check<RingInput>(
        "mg dflash ring: claimed-intact rows are physically intact; propose windows resident; rollback safe", cfg,
        [](prop::Rng& r) {
            RingInput in;
            const uint32_t ws[] = {2048u, 2048u, 1u, 16u, 1000u, 2097u};
            in.window = ws[r.below(6)];
            const uint32_t nops = 4u + uint32_t(r.below(60));
            for (uint32_t i = 0; i < nops; ++i) {
                RingOp op;
                op.kind = uint8_t(r.below(10) < 5 ? 0 : (r.below(3) == 0 ? (r.below(2) ? 2 : 3) : 1));
                if (op.kind == 0 && r.below(4) == 0) op.kind = 4;  // prefill append after skip / anywhere
                if (op.kind == 4) {
                    op.b = 1u + uint32_t(r.below(r.below(3) == 0 ? 3000 : 16));
                } else if (op.kind == 0) {
                    // mostly append (a = huge => clamped to kv_len), sometimes re-ingest after rollback
                    op.a = r.below(4) == 0 ? uint32_t(r.below(6000)) : 0xFFFFFFFFu;
                    op.b = r.below(5) == 0 ? 1u + uint32_t(r.below(5000)) : 1u + uint32_t(r.below(16));
                } else if (op.kind == 1) {
                    op.a = 0xFFFFFFFFu;
                } else if (op.kind == 2) {
                    op.a = uint32_t(r.below(8000));
                } else {
                    op.a = uint32_t(r.below(3000));
                }
                in.ops.push_back(op);
            }
            return in;
        },
        prop_ring,
        [](const RingInput& in) {
            std::string s = "window=" + std::to_string(in.window) + " ops=";
            for (const RingOp& op : in.ops) s += std::to_string(op.kind) + ":" + std::to_string(op.a) + "/" + std::to_string(op.b) + " ";
            return s;
        });

    ok &= prop::check<ParityInput>(
        "mg dflash T=0 parity: spec loop == plain greedy (rejections, stop-in-block, max_tokens, max_model_len)", cfg,
        [](prop::Rng& r) {
            ParityInput in;
            in.vocab = 6u + uint32_t(r.below(20));
            in.eos = in.vocab - 2u;
            in.eot = in.vocab - 1u;
            const uint32_t P = 1u + uint32_t(r.below(40));
            for (uint32_t i = 0; i < P; ++i) {
                // repetitive prompts make the suffix bypass fire
                in.prompt.push_back(r.below(3) == 0 && i >= 6u ? in.prompt[i - 6u] : int32_t(r.below(in.vocab - 2u)));
            }
            in.max_tokens = uint32_t(r.below(120));
            in.min_tokens = r.below(4) == 0 ? uint32_t(r.below(20)) : 0u;
            in.max_model_len = P + 1u + uint32_t(r.below(150));
            in.spec_k = r.below(4) == 0 ? uint32_t(r.below(20)) : 15u;
            in.ignore_eos = r.below(5) == 0;
            in.user_stop = r.below(4) == 0 ? int32_t(r.below(in.vocab)) : -1;
            in.model_seed = r.next_u64();
            in.draft_seed = r.next_u64();
            const uint32_t q[] = {0u, 30u, 70u, 95u, 100u};
            in.draft_quality = q[r.below(5)];
            return in;
        },
        prop_parity,
        [](const ParityInput& in) {
            char b[256];
            std::snprintf(b, sizeof(b), "P=%zu V=%u max_tokens=%u min=%u max_len=%u k=%u ignore_eos=%d stop=%d q=%u",
                          in.prompt.size(), in.vocab, in.max_tokens, in.min_tokens, in.max_model_len, in.spec_k,
                          int(in.ignore_eos), in.user_stop, in.draft_quality);
            return std::string(b);
        });

    ok &= prop::check<SufInput>(
        "mg dflash suffix: real continuations of the most recent strong match, gated, capped", cfg,
        [](prop::Rng& r) {
            SufInput in;
            const uint32_t n = uint32_t(r.below(300));
            const uint32_t alpha = 2u + uint32_t(r.below(6));
            for (uint32_t i = 0; i < n; ++i) {
                const bool rep = i >= 8u && r.below(3) != 0u;
                in.hist.push_back(rep ? in.hist[i - 1u - uint32_t(r.below(std::min<uint32_t>(i, 40u)))] : int32_t(r.below(alpha)));
            }
            in.k_max = uint32_t(r.below(18));
            in.enabled = r.below(8) != 0u;
            return in;
        },
        prop_suffix,
        [](const SufInput& in) {
            return "n=" + std::to_string(in.hist.size()) + " k_max=" + std::to_string(in.k_max) +
                   " enabled=" + std::to_string(int(in.enabled));
        });

    std::printf("[prop] prop_mg_dflash: %d checks, %d failures\n", g_checks, g_fail);
    return (ok && g_fail == 0) ? 0 : 1;
}
