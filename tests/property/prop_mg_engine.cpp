// tests/property/prop_mg_engine.cpp — deterministic seeded host-only property tests for the Muse-Glimmer engine lane
// (`src/models/muse_glimmer/`: mg_constants / mg_config / mg_kv_state / mg_weights). GPU-free.
//
//   D1  contract constants + the exact Muse-Glimmer-1.5 config (13 full NoPE layers 3, 7, ..., 51; 39 SWA RoPE layers;
//       taps {1, 13, 25, 37, 49}; stop ids {200001, 200008}), TP = 2 local geometry (16 Q / 1 KV head, o_proj K_local
//       2048, down K_local 9984, vocab [0, 101024) / [101024, 202048)), KV geometry spec, per-slot ring bytes and the
//       ~15.6 GB TP = 1 weight slab.
//   D2  HF-style JSON metadata parsing (layer_types, eos list, input_scales, taps, pre-sharded identity) when the
//       simdjson backend is available.
//   P1  random synthetic configs: finalize accepts EXACTLY the NVFP4 / TP-shardable geometries; index maps are dense.
//   P2  SWA ring cursor vs a physical model of the mg-kernels ring protocol (ring_cap == window, history read from the
//       ring, step rows from the step buffer, mg_swa_kv_write_exact commits only accepted rows): every pass finds its
//       committed history resident, verify never damages the ring, and `truncate` reporting "intact" is always SAFE.
//   P3  NVFP4 TP slicer: the rank shards of [n, k] tile the full tensor exactly (bytes and dequantised values).
//   P4  O_DIRECT bundle reader round-trip: a synthetic STATOR01 v2 bundle mixing all three scale layouts (aux scales +
//       scalar_scale, aux scales|pad16|F32 trailer, companion .weight_scale / .weight_scale_2 tensors under the
//       `model.language_model.` prefix) read per rank (TP = 1, 2) == the host slicer.
//   P5  snapshot codec host round-trip (SWA windows + partial full-attention page) into a different slot / page set,
//       and rejection of mismatched snapshots.
//
// Replay a failure with the printed `STATOR_PROP_SEED=<seed> STATOR_PROP_TRIALS=<n>`.

#include "prop_runner.hpp"

#include "models/muse_glimmer/mg_config.hpp"
#include "models/muse_glimmer/mg_constants.hpp"
#include "models/muse_glimmer/mg_kv_state.hpp"
#include "models/muse_glimmer/mg_weights.hpp"

#include "format/json_meta.hpp"

#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace prop = stator::prop;
namespace mg   = stator::muse_glimmer;
using stator::BufferView;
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

#define CHECK_OK(expr)                                                                                       \
    do {                                                                                                     \
        ++g_checks;                                                                                          \
        const Status _s = (expr);                                                                            \
        if (!_s.ok()) {                                                                                      \
            ++g_fail;                                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, _s.message.c_str()); \
        }                                                                                                    \
    } while (0)

#define PFAIL(...)                                  \
    do {                                            \
        char _b[320];                               \
        std::snprintf(_b, sizeof(_b), __VA_ARGS__); \
        *why = _b;                                  \
        return false;                               \
    } while (0)

BufferView host_view(std::vector<uint8_t>& v) {
    BufferView b{};
    b.size     = v.size();
    b.host_ptr = v.data();
    b.dev_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(v.data()));
    return b;
}

// =====================================================================================================================
// D1: contract constants / exact config
// =====================================================================================================================
void test_contract_config() {
    using namespace mg;
    CHECK(output_multiplier == 0.19611613513818404f);
    CHECK(std::fabs(double(output_multiplier) - 1.0 / std::sqrt(6656.0 / 256.0)) < 1e-7);
    CHECK(final_logit_softcap == 20.0f && qk_scale_factor == 3.87f && rope_theta == 500000.0f);
    CHECK(rms_norm_eps == 1e-5f && post_norm_eps == 1e-8f);
    CHECK(bos_token_id == 200000 && eos_token_id == 200001 && eom_token_id == 200007 && eot_token_id == 200008);
    CHECK(pad_token_id == 200018 && start_token_id == 200022 && message_token_id == 200023);
    CHECK(dflash_mask_token_id == 201818 && kMaxVerifyRows == 16u && kv_page_tokens == 256u);

    MgConfig c = make_mg15_config();
    CHECK(c.is_mg15);
    CHECK(c.num_full_layers == 13u && c.num_swa_layers == 39u);
    uint32_t full_seen = 0;
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const bool full = (l % 4u) == 3u;
        CHECK(c.is_full(l) == full);
        CHECK(c.uses_rope(l) == !full);
        CHECK(full ? c.layer_rope_theta[l] == 0.0f : c.layer_rope_theta[l] == 500000.0f);
        CHECK(full ? c.full_index[l] == static_cast<int32_t>(full_seen) : c.full_index[l] == -1);
        CHECK(full ? c.swa_index[l] == -1 : c.swa_index[l] == static_cast<int32_t>(default_swa_index(l)));
        if (full) ++full_seen;
    }
    CHECK(c.full_index[51] == 12 && c.swa_index[50] == 38);
    CHECK((c.tap_layer_ids == std::vector<uint32_t>{1u, 13u, 25u, 37u, 49u}));
    CHECK(c.tap_slot[1] == 0 && c.tap_slot[49] == 4 && c.tap_slot[2] == -1);
    CHECK((c.stop_token_ids == std::vector<int32_t>{200001, 200008}) && c.is_stop(200008) && !c.is_stop(200007));
    CHECK(c.ring_cap() == 2048u && c.vocab_local() == 202048u && c.q_dim() == 4096u && c.kv_dim() == 256u);

    const stator::KVGeometrySpec s1 = mg_kv_geometry_spec(c);
    CHECK(s1.num_full_layers == 13u && s1.num_kv_heads == 2u && s1.head_dim == 128u && s1.hot_tail_tokens == 0u);
    CHECK(mg_slot_state_bytes(c) == 39ull * 2u * 2048u * 2u * 128u * 2u);
    const uint64_t w1 = mg_weights_device_bytes(c);
    CHECK(w1 > 15000000000ull && w1 < 16500000000ull);  // contract: ~15.6 GB text-only

    // TP = 2.
    for (uint32_t rank = 0; rank < 2u; ++rank) {
        MgConfig t = c;
        CHECK_OK(set_mg_tp(&t, 2u, rank));
        CHECK(t.q_heads_local() == 16u && t.kv_heads_local() == 1u && t.q_dim_local() == 2048u);
        CHECK(t.kv_dim_local() == 128u && t.inter_local() == 9984u && t.vocab_local() == 101024u);
        CHECK(t.vocab_lo() == rank * 101024u);
        const stator::KVGeometrySpec s2 = mg_kv_geometry_spec(t);
        CHECK(s2.num_full_layers == 13u && s2.num_kv_heads == 1u && s2.head_dim == 128u);
        const uint64_t w2 = mg_weights_device_bytes(t);
        CHECK(w2 > w1 / 2u && w2 < w1);  // replicated embed + half of everything else
        CHECK(mg_slot_state_bytes(t) == mg_slot_state_bytes(c) / 2u);
        // Shard ranges of the contract tensors.
        const MgShardRange q = mg_shard_range(MgShard::Rows, 4096, 6656, 2, rank);
        CHECK(q.row0 == rank * 2048u && q.rows == 2048u && q.cols == 6656u);
        const MgShardRange o = mg_shard_range(MgShard::Cols, 6656, 4096, 2, rank);
        CHECK(o.col0 == rank * 2048u && o.cols == 2048u && o.rows == 6656u);
        CHECK(nvfp4_row_bytes(o.cols) == 1024u && nvfp4_scale_row_bytes(o.cols) == 128u);
        const MgShardRange d = mg_shard_range(MgShard::Cols, 6656, 19968, 2, rank);
        CHECK(d.col0 == rank * 9984u && d.cols == 9984u);
        CHECK(nvfp4_row_bytes(d.cols) == 4992u && nvfp4_scale_row_bytes(d.cols) == 624u);
        const MgShardRange v = mg_shard_range(MgShard::Vocab, 202048, 6656, 2, rank);
        CHECK(v.row0 == rank * 101024u && v.rows == 101024u);
        CHECK(mg_check_shardable(MgShard::Cols, 6656, 19968, 2).ok());
    }
    {
        MgConfig t = c;
        CHECK(!set_mg_tp(&t, 3u, 0u).ok());
        CHECK(!set_mg_tp(&t, 2u, 2u).ok());
        CHECK(t.tp_size == 1u);  // failed requests leave the config untouched
    }
    {
        MgConfig t = c;  // an eos outside a shrunken vocab must be rejected (synthetic builders remap ids)
        t.vocab_size = 1024;
        CHECK(!finalize_mg_config(&t).ok());
    }
    {
        MgConfig t = c;
        t.tie_word_embeddings = true;
        CHECK(!finalize_mg_config(&t).ok());
    }
    {
        // Flipped layer-mask polarity on the 1.5 trunk (SWA <-> full) must be rejected, not silently served.
        MgConfig t = c;
        for (uint32_t l = 0; l < t.num_layers; ++l) {
            t.layer_is_full[l] = t.layer_is_full[l] != 0u ? 0u : 1u;
            t.layer_rope_theta[l] = t.layer_is_full[l] != 0u ? 0.0f : 500000.0f;
        }
        CHECK(!finalize_mg_config(&t).ok());
        MgConfig u = c;
        u.layer_rope_theta[3] = 500000.0f;  // RoPE on a full layer
        CHECK(!finalize_mg_config(&u).ok());
    }
    // E2M1 / E4M3 decoding.
    CHECK(mg_e2m1_value(0x7) == 6.0f && mg_e2m1_value(0xF) == -6.0f && mg_e2m1_value(0x1) == 0.5f);
    CHECK(mg_e4m3_to_f32(0x38) == 1.0f && mg_e4m3_to_f32(0x08) == 0.015625f && mg_e4m3_to_f32(0xB8) == -1.0f);
    CHECK(mg_e4m3_to_f32(0x7E) == 448.0f && mg_e4m3_to_f32(0x01) == 0.001953125f && std::isnan(mg_e4m3_to_f32(0x7F)));
}

// =====================================================================================================================
// D2: JSON metadata parsing
// =====================================================================================================================
void test_json_parse() {
    if (!stator::format::json_meta_backend_available()) {
        std::printf("[prop] SKIP mg json parse (no simdjson backend)\n");
        return;
    }
    const std::string json = R"({
      "schema": "stator.bundle/v2", "family": "muse_glimmer", "family_config_version": 1,
      "tokenizer": {"kind": "muse_glimmer_hf_json"},
      "text_config": {
        "vocab_size": 1024, "hidden_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 128, "sliding_window": 64, "intermediate_size": 512,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        "rope_theta": 10000.0, "post_norm_eps": 1e-8, "qk_scale_factor": 2.5, "final_logit_softcapping": 30.0,
        "output_multiplier": 0.25, "bos_token_id": 1000, "eos_token_id": [1001, 1008], "eom_token_id": 1007,
        "eot_token_id": 1008, "pad_token_id": 1018, "start_token_id": 1022, "message_token_id": 1023,
        "dflash_mask_token_id": 1010, "target_layer_ids": [1, 3]
      },
      "input_scales": {"layers.2.mlp.down_proj.weight": 0.125,
                       "model.language_model.layers.0.mlp.gate_proj.input_scale": [0.5]}
    })";
    mg::MgConfig c;
    CHECK_OK(mg::parse_mg_config_json(json, &c));
    CHECK(c.num_layers == 4u && c.hidden_size == 256u && c.vocab_size == 1024u && !c.is_mg15);
    CHECK((c.layer_is_full == std::vector<uint8_t>{0u, 1u, 0u, 1u}));
    CHECK(c.layer_rope_theta.size() == 4u && c.layer_rope_theta[0] == 10000.0f && c.layer_rope_theta[1] == 0.0f);
    CHECK(c.num_full_layers == 2u && c.num_swa_layers == 2u && c.full_index[3] == 1 && c.swa_index[2] == 1);
    CHECK(c.qk_scale_factor == 2.5f && c.final_logit_softcap == 30.0f && c.output_multiplier == 0.25f);
    CHECK(c.eos_token_id == 1001 && (c.stop_token_ids == std::vector<int32_t>{1001, 1008}));
    CHECK((c.tap_layer_ids == std::vector<uint32_t>{1u, 3u}) && c.tap_slot[3] == 1);
    CHECK(c.input_scales.size() == 4u && c.input_scale(2).down == 0.125f && c.input_scale(0).gate == 0.5f);
    CHECK(c.input_scale(1).up == 0.0f);

    // Pre-sharded identity: rank 1 of 2 only serves (2, 1).
    const std::string sharded = R"({"tp_size": 2, "tp_rank": 1, "text_config": {"vocab_size": 1024,
      "hidden_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
      "head_dim": 128, "sliding_window": 64, "intermediate_size": 512, "bos_token_id": 1000, "eos_token_id": 1001,
      "eom_token_id": 1007, "eot_token_id": 1008, "pad_token_id": 1018, "start_token_id": 1022,
      "message_token_id": 1023, "dflash_mask_token_id": 1010}})";
    mg::MgConfig s;
    CHECK_OK(mg::parse_mg_config_json(sharded, &s));
    CHECK(s.bundle_tp_size == 2u && s.tp_size == 2u && s.tp_rank == 1u && s.load_slice_tp() == 1u);
    mg::MgConfig s1 = s;
    CHECK(!mg::set_mg_tp(&s1, 2u, 0u).ok());
    CHECK(!mg::set_mg_tp(&s1, 1u, 0u).ok());
    CHECK(mg::set_mg_tp(&s1, 2u, 1u).ok());

    // Packer layer mask (bit = local / SWA): 0b0110 => layers 1, 2 SWA; 0, 3 full NoPE.
    const std::string masked = R"({"text_config": {"vocab_size": 1024, "hidden_size": 256, "num_hidden_layers": 4,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128, "sliding_window": 64,
      "intermediate_size": 512, "bos_token_id": 1000, "eos_token_id": 1001, "eom_token_id": 1007,
      "eot_token_id": 1008, "pad_token_id": 1018, "start_token_id": 1022, "message_token_id": 1023,
      "dflash_mask_token_id": 1010}, "local_layer_mask_u64": 6})";
    mg::MgConfig mk;
    CHECK_OK(mg::parse_mg_config_json(masked, &mk));
    CHECK((mk.layer_is_full == std::vector<uint8_t>{1u, 0u, 0u, 1u}) && mk.uses_rope(1) && !mk.uses_rope(0));
    mg::MgConfig mbad;
    CHECK(!mg::parse_mg_config_json(R"({"num_hidden_layers": 2, "local_layer_mask_u64": 4})", &mbad).ok());

    // Bad layer_types entry.
    mg::MgConfig bad;
    CHECK(!mg::parse_mg_config_json(R"({"num_hidden_layers": 1, "layer_types": ["mystery"]})", &bad).ok());
}

// =====================================================================================================================
// P1: random synthetic configs
// =====================================================================================================================
struct CfgInput {
    mg::MgSyntheticSpec s;
};

bool prop_config(const CfgInput& in, std::string* why) {
    const mg::MgSyntheticSpec& s = in.s;
    const uint32_t T = s.tp_size;
    const bool expect = (s.num_q_heads % T) == 0u && (s.num_kv_heads % T) == 0u &&
                        ((s.num_q_heads * s.head_dim / T) % 64u) == 0u && ((s.num_q_heads * s.head_dim) % T) == 0u &&
                        (s.intermediate_size % T) == 0u && ((s.intermediate_size / T) % 64u) == 0u &&
                        (s.vocab_size % T) == 0u;
    mg::MgConfig c;
    const Status st = mg::make_mg_synthetic_config(s, &c);
    if (st.ok() != expect) PFAIL("finalize returned %s, expected %s (%s)", st.ok() ? "ok" : "error",
                                 expect ? "ok" : "error", st.message.c_str());
    if (!st.ok()) return true;
    if (c.num_full_layers != s.num_layers / 4u || c.num_swa_layers != s.num_layers - s.num_layers / 4u) {
        PFAIL("layer split %u full / %u swa", c.num_full_layers, c.num_swa_layers);
    }
    int32_t nf = 0, ns = 0;
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const bool full = c.is_full(l);
        if (full != mg::default_is_full_layer(l)) PFAIL("layer %u kind", l);
        if (full && (c.full_index[l] != nf++ || c.swa_index[l] != -1)) PFAIL("full index of layer %u", l);
        if (!full && (c.swa_index[l] != ns++ || c.full_index[l] != -1)) PFAIL("swa index of layer %u", l);
        if (!full && int32_t(mg::default_swa_index(l)) != c.swa_index[l]) PFAIL("default_swa_index(%u)", l);
        if (full && int32_t(mg::default_full_index(l)) != c.full_index[l]) PFAIL("default_full_index(%u)", l);
    }
    for (uint32_t t : c.tap_layer_ids) {
        if (t >= c.num_layers || c.tap_slot[t] < 0) PFAIL("tap %u", t);
    }
    if (c.kv_heads_local() * T != c.num_kv_heads || c.inter_local() * T != c.intermediate_size) PFAIL("local geometry");
    if (c.ring_cap() != c.sliding_window) PFAIL("ring cap != window");
    // Token ids live inside the vocab.
    if (c.dflash_mask_token_id != int32_t(c.vocab_size) - 1 || !c.is_stop(c.eos_token_id)) PFAIL("special ids");
    return true;
}

// =====================================================================================================================
// P2: SWA ring cursor vs physical ring
// =====================================================================================================================
struct RingInput {
    uint64_t seed   = 1;
    uint32_t window = 8;
    uint32_t ops    = 100;
};

bool prop_ring(const RingInput& in, std::string* why) {
    prop::Rng rng(in.seed);
    const uint32_t W = in.window, cap = mg::mg_ring_cap(W);
    std::vector<int64_t> ring(cap, -1);
    mg::MgSeqCursor cur;
    uint32_t seq = 0;
    // Committed history keys [max(lo(q), hist - cap), hist) of a query at q >= hist resident in the physical ring?
    // (mg_swa_attn_exact: p < hist from the ring, p >= hist from the step buffer.)
    auto history_ok = [&](uint32_t q, uint32_t hist) {
        uint32_t lo = mg::mg_window_lo(q, W);
        if (hist > cap) lo = std::max(lo, hist - cap);
        for (uint32_t x = lo; x < hist; ++x) {
            if (ring[x % cap] != int64_t(x)) return false;
        }
        return true;
    };
    // mg_swa_kv_write_exact: rows [max(0, n - cap), n) of a step at `base`.
    auto commit = [&](uint32_t base, uint32_t n) {
        for (uint32_t r = n > cap ? n - cap : 0u; r < n; ++r) ring[(base + r) % cap] = int64_t(base + r);
    };
    for (uint32_t op = 0; op < in.ops; ++op) {
        if (!history_ok(seq, seq)) PFAIL("op %u: window of seq %u not resident before a pass", op, seq);
        const uint64_t kind = rng.below(3);
        if (kind == 0) {
            // Prefill chunk / decode: may exceed the ring (rows that a later row overwrites are skipped).
            // Row t's ring range [max(lo(seq + t), seq - cap), seq) shrinks with t: rows 0 and n - 1 bound them all.
            const uint32_t n = 1u + uint32_t(rng.below(uint64_t(3u) * cap));
            if (!history_ok(seq, seq) || !history_ok(seq + n - 1u, seq)) PFAIL("op %u: %u-row chunk lacks history", op, n);
            commit(seq, n);
            cur.advance(n);
            seq += n;
        } else if (kind == 1) {
            const uint32_t R = 1u + uint32_t(rng.below(mg::kMaxVerifyRows));
            const uint32_t hi_before = cur.hi_written;
            if (!cur.open_verify(R).ok()) PFAIL("op %u: open_verify(%u) failed", op, R);
            if (cur.open_verify(1).ok()) PFAIL("op %u: nested open_verify accepted", op);
            const uint32_t p0 = seq;
            if (!history_ok(p0, p0) || !history_ok(p0 + R - 1u, p0)) PFAIL("op %u: verify R=%u lacks history", op, R);
            if (cur.hi_written != hi_before) PFAIL("op %u: open_verify touched the ring cursor", op);
            const uint32_t n = 1u + uint32_t(rng.below(R));
            if (cur.commit_open(R + 1u).ok()) PFAIL("op %u: over-commit accepted", op);
            if (!cur.commit_open(n).ok()) PFAIL("op %u: commit %u of %u failed", op, n, R);
            commit(p0, n);  // only accepted rows reach the ring
            seq = p0 + n;
            if (!mg::mg_ring_intact(seq, cur.ring_lo, cur.hi_written, W, cap)) {
                PFAIL("op %u: verify (R %u, commit %u) left a non-intact ring", op, R, n);
            }
        } else {
            const uint32_t back = uint32_t(rng.below(uint64_t(std::min<uint32_t>(seq, 3u * W)) + 1u));
            const uint32_t new_len = seq - back;
            const bool ok = cur.truncate(new_len, W, cap);
            seq = new_len;
            const bool phys = history_ok(new_len, new_len);
            if (ok && !phys) PFAIL("op %u: truncate to %u reported intact but the ring lost the window", op, new_len);
            if (!ok) {
                const uint32_t lo = mg::mg_window_lo(new_len, W);
                for (uint32_t x = lo; x < new_len; ++x) ring[x % cap] = int64_t(x);  // engine rebuild
                cur.restored(new_len, new_len - lo);
            }
        }
        if (cur.seq_len != seq || cur.hi_written < seq || cur.ring_lo > seq) {
            PFAIL("op %u: cursor (seq %u, lo %u, hi %u) vs model seq %u", op, cur.seq_len, cur.ring_lo, cur.hi_written,
                  seq);
        }
    }
    return true;
}

// =====================================================================================================================
// P3: NVFP4 slicer
// =====================================================================================================================
struct ShardInput {
    uint64_t    seed = 1;
    uint32_t    n = 2, k = 32, tp = 2;
    mg::MgShard shard = mg::MgShard::Rows;
};

mg::MgHostNvfp4 random_nvfp4(prop::Rng& rng, uint32_t n, uint32_t k) {
    mg::MgHostNvfp4 t;
    t.n = n;
    t.k = k;
    t.data = rng.bytes(mg::nvfp4_data_bytes(n, k));
    t.scales.resize(mg::nvfp4_scale_bytes(n, k));
    for (uint8_t& b : t.scales) b = static_cast<uint8_t>(0x08u + rng.below(0x30u));  // finite normal E4M3
    t.scale2 = 0.25f + float(rng.below(8)) * 0.125f;
    return t;
}

bool prop_shard(const ShardInput& in, std::string* why) {
    prop::Rng rng(in.seed);
    const mg::MgHostNvfp4 full = random_nvfp4(rng, in.n, in.k);
    if (!mg::mg_check_shardable(in.shard, in.n, in.k, in.tp).ok()) PFAIL("generator produced an unshardable shape");
    std::vector<float> ref;
    mg::mg_dequant_nvfp4_host(full, &ref);
    std::vector<uint8_t> data(full.data.size(), 0xEEu), scales(full.scales.size(), 0xEEu);
    for (uint32_t r = 0; r < in.tp; ++r) {
        const mg::MgShardRange sr = mg::mg_shard_range(in.shard, in.n, in.k, in.tp, r);
        mg::MgHostNvfp4 loc;
        const Status st = mg::mg_slice_nvfp4_host(full, sr, &loc);
        if (!st.ok()) PFAIL("slice rank %u: %s", r, st.message.c_str());
        if (!loc.consistent() || loc.scale2 != full.scale2) PFAIL("rank %u shard inconsistent", r);
        std::vector<float> d;
        mg::mg_dequant_nvfp4_host(loc, &d);
        for (uint64_t i = 0; i < sr.rows; ++i) {
            for (uint64_t j = 0; j < sr.cols; ++j) {
                const float a = d[i * sr.cols + j], b = ref[(sr.row0 + i) * in.k + sr.col0 + j];
                if (std::memcmp(&a, &b, sizeof(float)) != 0) PFAIL("rank %u value (%llu, %llu)", r,
                                                                   (unsigned long long)i, (unsigned long long)j);
            }
            // Scatter back into the reconstruction.
            std::memcpy(&data[(sr.row0 + i) * (in.k / 2u) + sr.col0 / 2u], &loc.data[i * (sr.cols / 2u)], sr.cols / 2u);
            std::memcpy(&scales[(sr.row0 + i) * (in.k / 16u) + sr.col0 / 16u], &loc.scales[i * (sr.cols / 16u)],
                        sr.cols / 16u);
        }
        if (in.shard == mg::MgShard::Replicated) break;  // every rank holds the whole tensor
    }
    if (data != full.data || scales != full.scales) PFAIL("rank shards do not tile the full tensor");
    return true;
}

// =====================================================================================================================
// P4: bundle reader round-trip
// =====================================================================================================================
struct BundleTensor {
    std::string          name;
    stator::DType        dtype = stator::DType::U8;
    uint16_t             quant = 0;
    uint8_t              ndim  = 2;
    uint64_t             shape[4] = {0, 0, 0, 0};
    std::vector<uint8_t> data;
    std::vector<uint8_t> aux;
    float                scalar_scale = 0.0f;
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

bool write_bundle(const std::string& path, const std::vector<BundleTensor>& ts) {
    using namespace stator;
    std::vector<StatorTensorDesc> descs(ts.size());
    std::vector<uint8_t> slab;
    auto place = [&](const std::vector<uint8_t>& bytes) {
        const uint64_t off = align_up(slab.size(), kTensorAlign);
        slab.resize(off + bytes.size(), 0u);
        std::memcpy(slab.data() + off, bytes.data(), bytes.size());
        return off;
    };
    for (size_t i = 0; i < ts.size(); ++i) {
        StatorTensorDesc& d = descs[i];
        std::memset(&d, 0, sizeof(d));
        std::memcpy(d.name, ts[i].name.data(), std::min<size_t>(ts[i].name.size(), sizeof(d.name) - 1u));
        d.dtype = static_cast<uint16_t>(ts[i].dtype);
        d.quant_kind = ts[i].quant;
        d.ndim = ts[i].ndim;
        d.group_size = ts[i].quant != 0u ? 16u : 0u;
        for (int j = 0; j < 4; ++j) d.shape[j] = ts[i].shape[j];
        d.data_offset = place(ts[i].data);
        d.byte_length = ts[i].data.size();
        if (!ts[i].aux.empty()) {
            d.aux_offset = place(ts[i].aux);
            d.aux_bytes = ts[i].aux.size();
        }
        d.scalar_scale = ts[i].scalar_scale;
    }
    const std::string json = R"({"schema":"stator.bundle/v2","family":"muse_glimmer","family_config_version":1,)"
                             R"("tokenizer":{"kind":"muse_glimmer_hf_json"}})";
    StatorHeader h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, kStatorMagic, sizeof(h.magic));
    h.format_version = kFormatVersionV2;
    h.header_size = static_cast<uint32_t>(kHeaderBytes);
    h.model_family = static_cast<uint16_t>(ModelFamily::MuseGlimmer);
    h.num_tensors = static_cast<uint32_t>(ts.size());
    h.tensor_desc_size = static_cast<uint32_t>(kTensorDescBytes);
    h.table_offset = kHeaderBytes;
    h.table_bytes = descs.size() * kTensorDescBytes;
    h.json_meta_offset = h.table_offset + h.table_bytes;
    h.json_meta_bytes = json.size();
    h.data_offset = align_up(h.json_meta_offset + h.json_meta_bytes, kPageAlign);
    h.data_bytes = align_up(std::max<uint64_t>(slab.size(), 1u), kPageAlign);
    h.total_file_bytes = h.data_offset + h.data_bytes;
    h.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::MuseGlimmerHfJson);
    slab.resize(h.data_bytes, 0u);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    std::vector<uint8_t> file(h.total_file_bytes, 0u);
    std::memcpy(file.data(), &h, sizeof(h));
    std::memcpy(file.data() + h.table_offset, descs.data(), h.table_bytes);
    std::memcpy(file.data() + h.json_meta_offset, json.data(), json.size());
    std::memcpy(file.data() + h.data_offset, slab.data(), slab.size());
    f.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return static_cast<bool>(f);
}

std::vector<uint8_t> f32_bytes(float v) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    return b;
}

// Encode one NVFP4 tensor in layout `variant` (0: FP4 dtype + aux scales + scalar_scale; 3: U8 logical [N, K] + aux
// scales + scalar_scale == the mg-packer layout; 1: U8 packed [N, K/2] + aux scales|pad|F32;
// 2: U8 + companion tensors under the HF prefix).
void encode_nvfp4(const std::string& stem, const mg::MgHostNvfp4& t, uint32_t variant, std::vector<BundleTensor>* out) {
    BundleTensor m;
    m.quant = static_cast<uint16_t>(stator::QuantKind::NVFP4_G16);
    m.data = t.data;
    m.shape[0] = t.n;
    if (variant == 0u || variant == 3u) {
        // 0: FP4_E2M1_PACKED, 3: U8 (the mg-packer layout) — both with the LOGICAL shape (N, K).
        m.name = stem + ".weight";
        m.dtype = variant == 0u ? stator::DType::FP4_E2M1_PACKED : stator::DType::U8;
        m.shape[1] = t.k;
        m.aux = t.scales;
        m.scalar_scale = t.scale2;
        out->push_back(std::move(m));
    } else if (variant == 1u) {
        m.name = stem + ".weight";
        m.dtype = stator::DType::U8;
        m.shape[1] = t.k / 2u;
        m.aux = t.scales;
        m.aux.resize(align_up(t.scales.size(), 16u), 0u);
        const std::vector<uint8_t> s2 = f32_bytes(t.scale2);
        m.aux.insert(m.aux.end(), s2.begin(), s2.end());
        out->push_back(std::move(m));
    } else {
        const std::string hf = "model.language_model." + stem;
        m.name = hf + ".weight";
        m.dtype = stator::DType::U8;
        m.shape[1] = t.k / 2u;
        m.quant = 0;
        out->push_back(std::move(m));
        BundleTensor s;
        s.name = hf + ".weight_scale";
        s.dtype = stator::DType::FP8_E4M3;
        s.shape[0] = t.n;
        s.shape[1] = t.k / 16u;
        s.data = t.scales;
        out->push_back(std::move(s));
        BundleTensor s2;
        s2.name = hf + ".weight_scale_2";
        s2.dtype = stator::DType::F32;
        s2.ndim = 1;
        s2.shape[0] = 1;
        s2.data = f32_bytes(t.scale2);
        out->push_back(std::move(s2));
        if (t.input_scale != 0.0f) {
            BundleTensor is;
            is.name = hf + ".input_scale";
            is.dtype = stator::DType::F32;
            is.ndim = 0;
            is.data = f32_bytes(t.input_scale);
            out->push_back(std::move(is));
        }
    }
}

struct NvItem {
    std::string            stem;
    mg::MgShard            shard;
    const mg::MgHostNvfp4* t;
};

void test_bundle_roundtrip(uint64_t seed) {
    namespace fs = std::filesystem;
    mg::MgSyntheticSpec spec;
    spec.num_layers = 4;
    spec.hidden_size = 64;
    spec.num_q_heads = 4;
    spec.num_kv_heads = 2;
    spec.head_dim = 32;
    spec.sliding_window = 8;
    spec.intermediate_size = 128;
    spec.vocab_size = 64;
    mg::MgConfig c;
    CHECK_OK(mg::make_mg_synthetic_config(spec, &c));
    mg::MgHostWeights hw;
    CHECK_OK(mg::make_mg_synthetic_host_weights(c, seed, &hw));
    if (g_fail != 0) return;
    // W4A4 activation scales: only the companion-tensor layout (variant 2) carries them in the bundle.
    for (mg::MgHostLayer& L : hw.layers) L.mlp_down.input_scale = 0.75f;

    std::vector<NvItem> items = {{"embed_tokens", mg::MgShard::Replicated, &hw.embed},
                                 {"lm_head", mg::MgShard::Vocab, &hw.lm_head}};
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        mg::MgHostLayer& L = hw.layers[l];
        const std::string p = mg::mg_layer_name(l, "");
        items.push_back({p + "self_attn.q_proj", mg::MgShard::Rows, &L.q});
        items.push_back({p + "self_attn.k_proj", mg::MgShard::Rows, &L.k});
        items.push_back({p + "self_attn.v_proj", mg::MgShard::Rows, &L.v});
        items.push_back({p + "self_attn.gate_proj", mg::MgShard::Rows, &L.gate});
        items.push_back({p + "self_attn.o_proj", mg::MgShard::Cols, &L.o});
        items.push_back({p + "mlp.gate_proj", mg::MgShard::Rows, &L.mlp_gate});
        items.push_back({p + "mlp.up_proj", mg::MgShard::Rows, &L.mlp_up});
        items.push_back({p + "mlp.down_proj", mg::MgShard::Cols, &L.mlp_down});
    }
    std::vector<BundleTensor> ts;
    for (size_t i = 0; i < items.size(); ++i) encode_nvfp4(items[i].stem, *items[i].t, uint32_t(i % 4u), &ts);
    // Norms: BF16 canonical names, plus one F32 final norm under the HF prefix.
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const mg::MgHostLayer& L = hw.layers[l];
        const std::pair<const char*, const std::vector<uint16_t>*> ns[] = {
            {"input_layernorm", &L.input_norm}, {"post_attention_layernorm", &L.post_attn_norm},
            {"pre_feedforward_layernorm", &L.pre_ff_norm}, {"post_feedforward_layernorm", &L.post_ff_norm}};
        for (const auto& nn : ns) {
            BundleTensor b;
            b.name = mg::mg_layer_name(l, nn.first) + ".weight";
            b.dtype = stator::DType::BF16;
            b.ndim = 1;
            b.shape[0] = nn.second->size();
            b.data.resize(nn.second->size() * 2u);
            std::memcpy(b.data.data(), nn.second->data(), b.data.size());
            ts.push_back(std::move(b));
        }
    }
    {
        BundleTensor b;
        b.name = "model.language_model.norm.weight";
        b.dtype = stator::DType::F32;
        b.ndim = 1;
        b.shape[0] = hw.final_norm.size();
        for (uint16_t h : hw.final_norm) {
            const uint32_t bits = uint32_t(h) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            const std::vector<uint8_t> fb = f32_bytes(f);
            b.data.insert(b.data.end(), fb.begin(), fb.end());
        }
        ts.push_back(std::move(b));
    }

    std::error_code ec;
    const fs::path dir = fs::current_path(ec) / "mg_prop_fixture";
    fs::create_directories(dir, ec);
    const std::string path = (dir / "tiny_mg.stator").string();
    CHECK(write_bundle(path, ts));
    if (g_fail != 0) return;

    for (bool direct : {true, false}) {
        std::unique_ptr<mg::MgBundleReader> r;
        CHECK_OK(mg::MgBundleReader::open(path, direct, &r));
        if (!r) return;
        CHECK(r->info().family == stator::ModelFamily::MuseGlimmer);
        for (uint32_t tp = 1; tp <= 2u; ++tp) {
            for (uint32_t rank = 0; rank < tp; ++rank) {
                for (size_t ii = 0; ii < items.size(); ++ii) {
                    const NvItem& it = items[ii];
                    mg::MgNvfp4Source src;
                    const Status rs = mg::mg_resolve_nvfp4(*r, it.stem, &src);
                    CHECK_OK(rs);
                    if (!rs.ok()) continue;
                    CHECK(src.n == it.t->n && src.k == it.t->k && src.scale2 == it.t->scale2);
                    CHECK(src.input_scale == ((ii % 4u) == 2u ? it.t->input_scale : 0.0f));
                    const mg::MgShardRange sr = mg::mg_shard_range(it.shard, it.t->n, it.t->k, tp, rank);
                    mg::MgHostNvfp4 got, want;
                    // Tiny chunk size forces multi-chunk column gathers.
                    CHECK_OK(mg::mg_read_nvfp4_local(*r, src, sr, &got, 64u));
                    CHECK_OK(mg::mg_slice_nvfp4_host(*it.t, sr, &want));
                    CHECK(got.n == want.n && got.k == want.k && got.data == want.data && got.scales == want.scales);
                    CHECK(got.scale2 == want.scale2);
                }
            }
        }
        std::vector<uint16_t> norm;
        CHECK_OK(mg::mg_read_norm(*r, "layers.3.pre_feedforward_layernorm", c.hidden_size, &norm));
        CHECK(norm == hw.layers[3].pre_ff_norm);
        CHECK_OK(mg::mg_read_norm(*r, "norm", c.hidden_size, &norm));
        CHECK(norm == hw.final_norm);  // F32 holding exact BF16 values converts back bit-exactly
        CHECK(!mg::mg_read_norm(*r, "layers.9.input_layernorm", c.hidden_size, &norm).ok());
        CHECK(r->stats().bytes_read > 0u);
    }
    fs::remove_all(dir, ec);
}

// =====================================================================================================================
// P5: snapshot codec round-trip
// =====================================================================================================================
struct FakePool {
    std::vector<std::vector<uint8_t>> k, v;  // [full layer] -> [pages * page_tokens * row_bytes]
};

stator::FullLayerKVViews fake_views(void* ctx, const stator::SequenceKVState&, uint32_t layer) {
    auto* p = static_cast<FakePool*>(ctx);
    stator::FullLayerKVViews v{};
    if (layer < p->k.size()) {
        v.kv_cache_k = host_view(p->k[layer]);
        v.kv_cache_v = host_view(p->v[layer]);
    }
    return v;
}

uint8_t pattern(uint32_t layer, uint32_t kv, uint32_t pos, uint64_t byte) {
    return static_cast<uint8_t>((layer * 131u) ^ (kv * 71u) ^ (pos * 13u) ^ static_cast<uint32_t>(byte * 7u) ^ 0x5Au);
}

struct CodecInput {
    uint64_t seed = 1;
    uint32_t n    = 1;
};

bool prop_codec(const CodecInput& in, std::string* why) {
    mg::MgSyntheticSpec spec;
    spec.num_layers = 8;
    spec.hidden_size = 64;
    spec.num_q_heads = 4;
    spec.num_kv_heads = 2;
    spec.head_dim = 32;
    spec.sliding_window = 8;
    spec.intermediate_size = 128;
    spec.vocab_size = 64;
    mg::MgConfig c;
    if (!mg::make_mg_synthetic_config(spec, &c).ok()) PFAIL("config");
    const uint32_t pt = 16, pages = 8, N = in.n;
    std::unique_ptr<mg::MgSwaRingPool> pool;
    if (!mg::MgSwaRingPool::create_host(c, 2, &pool).ok()) PFAIL("ring pool");
    mg::MgSlotState a, b;
    if (!mg::MgSlotState::bind(*pool, 0, &a).ok() || !mg::MgSlotState::bind(*pool, 1, &b).ok()) PFAIL("bind");
    const mg::MgSwaGeometry g = a.geo;
    const uint64_t rb = g.row_bytes();
    FakePool fp;
    prop::Rng rng(in.seed);
    for (uint32_t f = 0; f < c.num_full_layers; ++f) {
        fp.k.push_back(rng.bytes(pages * pt * rb));
        fp.v.push_back(rng.bytes(pages * pt * rb));
    }
    stator::SequenceKVState sa, sb;
    sa.family = &a;
    sb.family = &b;
    sa.full_page_ids = {3, 5, 1, 0};
    sb.full_page_ids = {6, 2, 7, 4};
    // Prefill N positions into slot a (rings + pool pages).
    for (uint32_t pos = 0; pos < N; ++pos) {
        for (uint32_t s = 0; s < g.num_swa; ++s) {
            for (uint32_t kv = 0; kv < 2u; ++kv) {
                uint8_t* row = static_cast<uint8_t*>(a.plane(s, kv).host_ptr) + uint64_t(pos % g.ring_cap) * rb;
                for (uint64_t i = 0; i < rb; ++i) row[i] = pattern(s, kv, pos, i);
            }
        }
        for (uint32_t f = 0; f < c.num_full_layers; ++f) {
            const uint64_t off = (uint64_t(sa.full_page_ids[pos / pt]) * pt + pos % pt) * rb;
            for (uint64_t i = 0; i < rb; ++i) {
                fp.k[f][off + i] = pattern(100u + f, 0, pos, i);
                fp.v[f][off + i] = pattern(100u + f, 1, pos, i);
            }
        }
    }
    a.cursor.advance(N);
    mg::MgStateCodec codec(c, pt);
    codec.set_pool_views(&fake_views, &fp);
    const mg::MgStateIO io = mg::mg_make_host_io();
    stator::RecurrentStateSnapshot snap;
    Status st = codec.capture_io(io, sa, N, &snap);
    if (!st.ok()) PFAIL("capture(%u): %s", N, st.message.c_str());
    if (snap.payload_bytes() > codec.snapshot_bytes(sa, N) || snap.prompt_len != N) PFAIL("snapshot size / prompt_len");
    if (codec.capture_io(io, sa, N + 1u, &snap).ok()) PFAIL("capture beyond committed tokens accepted");
    // Negative restores never mutate.
    if (codec.restore_io(io, sb, snap, N + 1u).ok()) PFAIL("restore with resume_len != prompt_len accepted");
    {
        stator::RecurrentStateSnapshot bad;
        bad.family = snap.family;
        bad.layout_version = snap.layout_version;
        bad.prompt_len = snap.prompt_len;
        bad.num_sections = snap.num_sections;
        bad.sections = snap.sections;
        bad.sections[0].tag ^= 1u;
        if (codec.restore_io(io, sb, bad, N).ok()) PFAIL("restore with a bad section tag accepted");
    }
    st = codec.restore_io(io, sb, snap, N);
    if (!st.ok()) PFAIL("restore(%u): %s", N, st.message.c_str());
    const uint32_t w = std::min(N, c.sliding_window);
    if (b.cursor.seq_len != N || b.cursor.ring_lo != N - w || b.cursor.hi_written != N) PFAIL("restored cursor");
    for (uint32_t pos = N - w; pos < N; ++pos) {
        for (uint32_t s = 0; s < g.num_swa; ++s) {
            for (uint32_t kv = 0; kv < 2u; ++kv) {
                const uint8_t* row = static_cast<const uint8_t*>(b.plane(s, kv).host_ptr) + uint64_t(pos % g.ring_cap) * rb;
                for (uint64_t i = 0; i < rb; ++i) {
                    if (row[i] != pattern(s, kv, pos, i)) PFAIL("ring layer %u kv %u pos %u byte %llu", s, kv, pos,
                                                                (unsigned long long)i);
                }
            }
        }
    }
    const uint32_t base = N - N % pt;
    for (uint32_t pos = base; pos < N; ++pos) {
        for (uint32_t f = 0; f < c.num_full_layers; ++f) {
            const uint64_t off = (uint64_t(sb.full_page_ids[pos / pt]) * pt + pos % pt) * rb;
            for (uint64_t i = 0; i < rb; ++i) {
                if (fp.k[f][off + i] != pattern(100u + f, 0, pos, i) || fp.v[f][off + i] != pattern(100u + f, 1, pos, i)) {
                    PFAIL("partial page layer %u pos %u", f, pos);
                }
            }
        }
    }
    // The verify cursor of the restored slot can continue immediately.
    if (!mg::mg_ring_intact(N, b.cursor.ring_lo, b.cursor.hi_written, c.sliding_window, g.ring_cap)) {
        PFAIL("restored ring not intact");
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 300);
    prop::print_banner("prop_mg_engine", cfg);

    test_contract_config();
    test_json_parse();

    bool ok = true;
    ok &= prop::check<CfgInput>(
        "mg config: finalize accepts exactly the shardable geometries", cfg,
        [](prop::Rng& r) {
            CfgInput in;
            mg::MgSyntheticSpec& s = in.s;
            s.num_layers = 1u + uint32_t(r.below(12));
            s.hidden_size = 64u * (1u + uint32_t(r.below(4)));
            const uint32_t kvh[] = {1u, 2u, 4u};
            s.num_kv_heads = kvh[r.below(3)];
            s.num_q_heads = s.num_kv_heads * kvh[r.below(3)];
            const uint32_t dh[] = {16u, 32u, 64u, 128u};
            s.head_dim = dh[r.below(4)];
            s.sliding_window = 1u + uint32_t(r.below(300));
            s.intermediate_size = 16u * (1u + uint32_t(r.below(40)));
            s.vocab_size = 16u + uint32_t(r.below(4096));
            s.tp_size = 1u + uint32_t(r.below(2));
            s.tp_rank = uint32_t(r.below(s.tp_size));
            return in;
        },
        prop_config,
        [](const CfgInput& in) {
            const mg::MgSyntheticSpec& s = in.s;
            char b[256];
            std::snprintf(b, sizeof(b), "L=%u D=%u Hq=%u Hkv=%u Dh=%u W=%u I=%u V=%u tp=%u/%u", s.num_layers,
                          s.hidden_size, s.num_q_heads, s.num_kv_heads, s.head_dim, s.sliding_window,
                          s.intermediate_size, s.vocab_size, s.tp_rank, s.tp_size);
            return std::string(b);
        });

    ok &= prop::check<RingInput>(
        "mg ring: passes never alias, verify rollback intact, truncate SAFE", cfg,
        [](prop::Rng& r) {
            RingInput in;
            in.seed = r.next_u64();
            const uint32_t ws[] = {1u, 2u, 7u, 16u, 63u, 64u, 65u, 200u, 2048u};
            in.window = r.chance(1, 2) ? ws[r.below(9)] : 1u + uint32_t(r.below(300));
            in.ops = in.window > 256u ? 40u : 50u + uint32_t(r.below(250));  // window checks are O(W) per row
            return in;
        },
        prop_ring,
        [](const RingInput& in) {
            return "seed=" + prop::hex64(in.seed) + " W=" + std::to_string(in.window) + " ops=" + std::to_string(in.ops);
        });

    ok &= prop::check<ShardInput>(
        "mg nvfp4: rank shards tile the full tensor", cfg,
        [](prop::Rng& r) {
            ShardInput in;
            in.seed = r.next_u64();
            in.tp = 1u + uint32_t(r.below(2));
            in.n = in.tp * (1u + uint32_t(r.below(24)));
            in.k = 16u * in.tp * (1u + uint32_t(r.below(12)));
            const mg::MgShard ss[] = {mg::MgShard::Replicated, mg::MgShard::Rows, mg::MgShard::Cols, mg::MgShard::Vocab};
            in.shard = ss[r.below(4)];
            return in;
        },
        prop_shard,
        [](const ShardInput& in) {
            return "n=" + std::to_string(in.n) + " k=" + std::to_string(in.k) + " tp=" + std::to_string(in.tp) +
                   " shard=" + std::to_string(int(in.shard));
        });

    ok &= prop::check<CodecInput>(
        "mg codec: SWA window + partial page snapshot round-trip", cfg,
        [](prop::Rng& r) {
            CodecInput in;
            in.seed = r.next_u64();
            in.n = 1u + uint32_t(r.below(63));  // <= 4 pages of 16 tokens
            return in;
        },
        prop_codec,
        [](const CodecInput& in) { return "seed=" + prop::hex64(in.seed) + " N=" + std::to_string(in.n); });

    test_bundle_roundtrip(cfg.seed);

    ok = ok && g_fail == 0;
    std::printf("[prop] prop_mg_engine: %d deterministic checks, %d failed -> %s\n", g_checks, g_fail,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
