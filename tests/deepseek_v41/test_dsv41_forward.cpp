// tests/deepseek_v41/test_dsv41_forward.cpp — DeepSeek-V4.1-Flash-1214 config / CED / Engram / KV-transaction / forward /
// spec-parity / TP=2 / backend suite.
//
// Exit codes: 0 = pass, 1 = fail. Host sections ALWAYS run (no CUDA needed); the GPU sections are skipped (exit 0 when
// every host check passed) when no CUDA device is present. `--gpu` runs the real-bundle variant (STATOR_DSV41_BUNDLE,
// optional STATOR_DSV41_ENGRAM) instead of the synthetic tiny fixture.
//
// Host sections:
//   1. config:   1214 defaults (topology == layer_topology(l) for l = 0..39), `text_config` wrapper + TP=2 local
//                geometry, tiny synthetic config, invalid-config rejection, bundle shard identity (check_dsv41_tp),
//                backend defaults / KV geometry / tokenizer failure path.
//   2. ced:      bounded-replay boundary math (n <= 128, n == 129, n > 128) and stash coverage for arbitrary chunkings.
//   3. engram:   primes / offsets / multipliers golden values (contract §5.2), floored modulo vs __int128 reference,
//                rolling-XOR hash vs an independent reference (DEAD lookback, negative rolling values), lookback
//                invariance, DSENGR01 / DSV1EN41 codecs, file-backed TP=1 / TP=1-from-split / TP=2 shard consistency
//                (rank0 ++ rank1 == TP=1 bit-for-bit), async prefetch == synchronous gather, synthetic / disabled stores.
//   4. kv:       randomized Dsv41SeqCursor transaction property test vs a linear reference (open_verify / partial
//                commit_open / truncate / failure paths), ratio-2 carry plan vs a linear carry model, dspark_ready.
// GPU sections (synthetic tiny STATOR01 v2 bundles written by this test under ./dsv41_test_fixture):
//   5. fixture:  6-layer (3 encoder + 3 decoder) kernel-compatible model (D = 5120) + mtp.0..2, TP=1 and TP=2 shards.
//   6. engine:   CED == token-by-token (n <= 128, bitwise logits), CED chunk invariance (n = 200, R_0 = 72), G1 spec
//                parity (Off == SuffixOnly == DSpark, graphs on == off), serving API smoke, TP=2 loopback lockstep.

#include "models/deepseek_v41/dsv41_config.hpp"
#include "models/deepseek_v41/dsv41_constants.hpp"
#include "models/deepseek_v41/dsv41_engram_store.hpp"
#include "models/deepseek_v41/dsv41_graph.hpp"
#include "models/deepseek_v41/dsv41_kv_state.hpp"

#include "format/bundle_mmap.hpp" // peek_bundle_info (the family test target links stator_model_deepseek_v41 only)

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace stator::deepseek_v41 {
const ModelBackend& backend() noexcept; // src/models/deepseek_v41/dsv41_backend.cpp
}

namespace fs = std::filesystem;
using namespace stator;
using namespace stator::deepseek_v41;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        ++g_checks;                                                                       \
        const Status _s = (expr);                                                         \
        if (!_s.ok()) {                                                                   \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                         _s.message.c_str());                                             \
        }                                                                                 \
    } while (0)

using i128 = __int128;

// ---------------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------------
uint64_t fnv1a(std::string_view s) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (const char ch : s) {
        h ^= static_cast<uint8_t>(ch);
        h *= 0x100000001B3ULL;
    }
    return h;
}

bool vec_eq(const std::vector<uint32_t>& v, std::initializer_list<uint32_t> l) {
    return v.size() == l.size() && std::equal(v.begin(), v.end(), l.begin());
}

bool topo_eq(const LayerTopology& a, const LayerTopology& b) {
    return a.layer_id == b.layer_id && a.is_decoder == b.is_decoder && a.compress_ratio == b.compress_ratio &&
           a.role == b.role && a.kv_source == b.kv_source && a.kv_slot == b.kv_slot &&
           a.index_source == b.index_source && a.writes_cands == b.writes_cands && a.reads_cands == b.reads_cands &&
           a.engram_slot == b.engram_slot && a.dspark_tap_slot == b.dspark_tap_slot;
}

double unif(std::mt19937_64& rng) { // [-1, 1)
    return static_cast<double>(rng() >> 11) * 0x1.0p-53 * 2.0 - 1.0;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// IEEE binary16, round-to-nearest-even.
uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax   = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u : 0u));
    if (ax >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);  // >= 65520 rounds to inf
    const uint32_t e = ax >> 23;
    if (e < 113u) {                                                      // half subnormal (or zero)
        float v = 0.0f;
        std::memcpy(&v, &ax, 4);
        const float m = std::nearbyint(v * 16777216.0f);                 // exact scaling by 2^24, RNE
        return static_cast<uint16_t>(sign | static_cast<uint32_t>(m));
    }
    uint32_t h = ((e - 112u) << 10) | ((ax >> 13) & 0x3FFu);
    const uint32_t rem = ax & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(sign | h);
}

bool all_finite(const std::vector<float>& v) {
    for (const float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

constexpr uint32_t kTinyVocab = 1024;

bool tokens_in_range(const std::vector<int32_t>& t) {
    for (const int32_t x : t) {
        if (x < 0 || static_cast<uint32_t>(x) >= kTinyVocab) return false;
    }
    return true;
}

std::vector<int32_t> rand_prompt(uint64_t seed, uint32_t n) {
    std::mt19937_64 rng(seed);
    std::vector<int32_t> p(n);
    for (auto& t : p) t = static_cast<int32_t>(3u + rng() % 997u);  // [3, 1000): never the noise token 1000
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tiny synthetic config (shared by the config section, the Engram store section and the GPU fixture)
// ---------------------------------------------------------------------------------------------------------------------
std::string tiny_text_config(bool engram) {
    std::string s =
        R"({"vocab_size":1024,"hidden_size":5120,"num_hidden_layers":6,"num_encoder_layers":3,)"
        R"("num_attention_heads":16,"q_lora_rank":256,"compress_ratios":[0,0,2,1,1,1],)"
        R"("kv_source_layer_ids":[2,3],"index_source_layer_ids":[2,3,5],"candidate_source_layer_id":3,)"
        R"("n_routed_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":256,"engram_layer_ids":[)";
    s += engram ? "1" : "";
    // Tap layers {1, E = 3, L - 1 = 5}: slot 0 lies in the CED ENCODER (regression: CED tap poisoning), slot 1 is the
    // first decoder layer's entry tap (produced by the encoder tail), slot 2 a decoder tap.
    s += R"(],"num_nextn_predict_layers":3,"dspark_target_layer_ids":[1,3,5],"dspark_n_routed_experts":4,)"
         R"("dspark_num_experts_per_tok":2,"dspark_noise_token_id":1000,"eos_token_id":1})";
    return s;
}

std::string bundle_json(bool engram, uint32_t tp, uint32_t rank) {
    return std::string(R"({"schema":"stator.bundle/v2","family":"deepseek_v41","family_config_version":1,)"
                       R"("tokenizer":{"kind":"deepseek_v41_hf_json"},"tp_size":)") +
           std::to_string(tp) + R"(,"tp_rank":)" + std::to_string(rank) + R"(,"text_config":)" +
           tiny_text_config(engram) + "}";
}

// =====================================================================================================================
// 1. Config
// =====================================================================================================================
void check_1214(const Dsv41Config& c, const char* what) {
    std::printf("  1214 defaults (%s)\n", what);
    CHECK(c.is_1214);
    CHECK(c.num_layers == 40 && c.num_encoder_layers == 20 && c.vocab_size == 129280 && c.hidden_size == 5120);
    CHECK(c.num_heads == 64 && c.head_dim == 512 && c.q_lora_rank == 1280 && c.o_lora_rank == 1024);
    CHECK(vec_eq(c.kv_source_layer_ids, {2, 8, 14, 20}));
    CHECK(vec_eq(c.index_source_layer_ids, {2, 8, 14, 20, 24, 28, 32, 36}));
    CHECK(vec_eq(c.engram_layer_ids, {1, 14}));
    CHECK(vec_eq(c.dspark_target_layer_ids, {37, 38, 39}));
    CHECK(c.num_ratio2_sources == 3);
    CHECK(c.n_routed_experts == 384 && c.num_experts_per_tok == 6 && c.moe_intermediate_size == 2304);
    CHECK(c.dspark_num_layers == 3 && c.dspark_n_routed_experts == 128 && c.dspark_num_experts_per_tok == 3);
    CHECK(c.dspark_noise_token_id == 128799 && c.dspark_block_size == 5);
    CHECK(c.tp_size == 1 && c.tp_rank == 0 && c.ced_enabled() && c.dspark_present());
    CHECK(c.engram_cols() == 24 && c.local_heads() == 64 && c.local_groups() == 8);
    CHECK(c.topo.size() == 40);
    if (c.topo.size() == 40) {
        uint32_t bad = 0;
        for (uint32_t l = 0; l < 40; ++l) {
            if (!topo_eq(c.topo[l], layer_topology(l))) {
                if (bad++ < 4) std::fprintf(stderr, "  topology mismatch at layer %u\n", l);
            }
        }
        CHECK(bad == 0);
    }
}

void test_backend_host(const fs::path& fixture_dir) {
    std::printf("  backend defaults / kv geometry / tokenizer\n");
    const ModelBackend& be = stator::deepseek_v41::backend();
    CHECK(be.family() == ModelFamily::DeepSeekV41);
    CHECK(be.family_name() == "deepseek_v41");
    BundleInfo bi;
    bi.path           = (fixture_dir / "absent_bundle.stator").string();
    bi.family         = ModelFamily::DeepSeekV41;
    bi.format_version = kFormatVersionV2;
    bi.tokenizer_kind = TokenizerKind::DeepSeekV41HfJson;
    bi.json_meta      = bundle_json(false, 1, 0);
    ModelDefaults d;
    CHECK_OK(be.defaults(bi, &d));
    CHECK(d.served_model_name == "DeepSeek-V4.1-Flash-1214");
    CHECK(d.default_spec == SpecMode::DSpark);
    CHECK(d.default_kv_dtype == KVDtype::FP8_E4M3);
    CHECK(d.default_max_model_len == 1048576u);
    CHECK(d.default_prefill_chunk == 4096u);
    const uint32_t need = (1u << static_cast<uint32_t>(SpecMode::Off)) |
                          (1u << static_cast<uint32_t>(SpecMode::SuffixOnly)) |
                          (1u << static_cast<uint32_t>(SpecMode::DSpark));
    CHECK((d.supported_spec_mask & need) == need);
    CHECK(d.max_model_len_cap >= d.default_max_model_len);

    EngineConfig ec;
    ec.spec.mode = SpecMode::DSpark;
    KVGeometrySpec ks;
    CHECK_OK(be.kv_geometry_spec(bi, ec, &ks));
    CHECK(ks.head_dim == 512 && ks.num_kv_heads == 1);

    std::unique_ptr<Tokenizer> tok;
    const Status ts = be.create_tokenizer((fixture_dir / "no_such_tokenizer_dir").string(), bi, &tok);
    CHECK(!ts.ok());  // IoError (missing dir) or Unsupported (tokenizer lane not merged yet): both are failures
}

void test_config(const fs::path& fixture_dir) {
    std::printf("[1] config\n");
    Dsv41Config c;
    CHECK_OK(parse_dsv41_config_json("{}", &c));
    check_1214(c, "parse {}");
    const Dsv41Config m = make_dsv41_1214_config();
    check_1214(m, "make_dsv41_1214_config");

    // (b) text_config wrapper + TP=2 rank 1 local geometry.
    std::printf("  text_config wrapper + TP=2 rank 1\n");
    Dsv41Config t;
    CHECK_OK(parse_dsv41_config_json(R"({"text_config": {"num_hidden_layers": 40}, "tp_size": 2, "tp_rank": 1})", &t));
    CHECK(t.tp_size == 2 && t.tp_rank == 1 && t.num_layers == 40);
    CHECK(t.local_heads() == 32 && t.local_groups() == 4);
    CHECK(t.vocab_local() == 64640 && t.vocab_lo() == 64640);
    CHECK(t.inter_local() == 1152 && t.engram_cols_local() == 12);

    // (c) tiny synthetic config.
    std::printf("  tiny synthetic config\n");
    Dsv41Config y;
    CHECK_OK(parse_dsv41_config_json(bundle_json(false, 1, 0), &y));
    CHECK(!y.is_1214 && y.num_layers == 6 && y.num_encoder_layers == 3 && y.ced_enabled());
    CHECK(y.vocab_size == kTinyVocab && y.num_heads == 16 && y.local_groups() == 2 && y.q_lora_rank == 256);
    CHECK(y.n_routed_experts == 8 && y.num_experts_per_tok == 2 && y.moe_intermediate_size == 256);
    CHECK(y.engram_layer_ids.empty() && y.num_ratio2_sources == 1 && y.num_kv_sources() == 2);
    CHECK(y.dspark_num_layers == 3 && y.dspark_n_routed_experts == 4 && y.dspark_num_experts_per_tok == 2);
    CHECK(y.dspark_noise_token_id == 1000 && y.eos_token_id == 1);
    CHECK(y.topo.size() == 6);
    if (y.topo.size() == 6) {
        CHECK(y.topo[0].role == LayerAttnRole::Swa && y.topo[1].role == LayerAttnRole::Swa);
        CHECK(y.topo[0].compress_ratio == 0 && y.topo[0].kv_source == -1 && !y.topo[0].is_decoder);
        CHECK(y.topo[2].role == LayerAttnRole::Full && y.topo[2].compress_ratio == 2 && y.topo[2].kv_slot == 0 &&
              y.topo[2].kv_source == 2 && y.topo[2].index_source == 2 && !y.topo[2].is_decoder);
        CHECK(y.topo[3].role == LayerAttnRole::Full && y.topo[3].compress_ratio == 1 && y.topo[3].kv_slot == 1 &&
              y.topo[3].writes_cands && y.topo[3].is_decoder);
        CHECK(y.topo[4].role == LayerAttnRole::Reuse && y.topo[4].kv_source == 3 && y.topo[4].index_source == 3);
        CHECK(y.topo[5].role == LayerAttnRole::Reindex && y.topo[5].kv_source == 3 && y.topo[5].index_source == 5 &&
              y.topo[5].reads_cands);
        CHECK(y.topo[1].dspark_tap_slot == 0 && y.topo[3].dspark_tap_slot == 1 && y.topo[5].dspark_tap_slot == 2);
        CHECK(y.topo[4].dspark_tap_slot == -1 && y.dspark_target_layer_ids[0] < y.num_encoder_layers);
        CHECK(y.topo[1].engram_slot == -1);
    }
    Dsv41Config ye;
    CHECK_OK(parse_dsv41_config_json(bundle_json(true, 1, 0), &ye));
    CHECK(vec_eq(ye.engram_layer_ids, {1}) && ye.topo.size() == 6 && ye.topo[1].engram_slot == 0);
    Dsv41Config y2;
    CHECK_OK(parse_dsv41_config_json(bundle_json(false, 2, 1), &y2));
    CHECK(y2.tp_size == 2 && y2.tp_rank == 1 && y2.local_heads() == 8 && y2.local_groups() == 1 &&
          y2.vocab_local() == 512 && y2.inter_local() == 128);

    // (d) rejections.
    std::printf("  invalid configs rejected\n");
    const char* const bad[] = {
        R"({"hidden_size": 4096})",
        R"({"tp_size": 3})",
        R"({"tp_size": 2, "tp_rank": 2})",
        R"({"num_attention_heads": 12})",
        R"({"kv_source_layer_ids": [2, 8, 14, 40]})",
        R"({"compress_ratios": [0, 0, 2]})",
        R"({"vocab_size": 1000, "tp_size": 2})",
        // review-engine m5: more ratio-2 kv sources than the verify carry tape holds (kDsv41MaxRatio2 = 8).
        R"({"num_hidden_layers": 12, "num_encoder_layers": 12, "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2],)"
        R"( "kv_source_layer_ids": [2,3,4,5,6,7,8,9,10], "index_source_layer_ids": [2,3,4,5,6,7,8,9,10],)"
        R"( "candidate_source_layer_id": -1, "engram_layer_ids": [1], "dspark_target_layer_ids": [9,10,11]})",
        // review-engine m4: more Engram layers than per-pass prefetch slots / gather jobs (8).
        R"({"engram_layer_ids": [1,2,3,4,5,6,7,8,9]})",
        R"({"o_groups": 7})",
    };
    for (const char* j : bad) {
        Dsv41Config b;
        const Status s = parse_dsv41_config_json(j, &b);
        if (s.ok()) std::fprintf(stderr, "  unexpectedly accepted: %s\n", j);
        CHECK(!s.ok());
    }
    {
        // Positive control at the bound: exactly kDsv41MaxRatio2 ratio-2 sources is accepted.
        Dsv41Config b;
        CHECK_OK(parse_dsv41_config_json(
            R"({"num_hidden_layers": 12, "num_encoder_layers": 12, "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2],)"
            R"( "kv_source_layer_ids": [2,3,4,5,6,7,8,9], "index_source_layer_ids": [2,3,4,5,6,7,8,9],)"
            R"( "candidate_source_layer_id": -1, "engram_layer_ids": [1], "dspark_target_layer_ids": [9,10,11]})",
            &b));
        CHECK(b.num_ratio2_sources == kDsv41MaxRatio2 && !b.ced_enabled());
    }

    // (e) shard identity.
    std::printf("  check_dsv41_tp\n");
    CHECK_OK(check_dsv41_tp(t, 2, 1));
    CHECK(!check_dsv41_tp(t, 2, 0).ok());
    CHECK(!check_dsv41_tp(t, 1, 0).ok());
    CHECK_OK(check_dsv41_tp(c, 1, 0));

    test_backend_host(fixture_dir);
}

// =====================================================================================================================
// 2. CED boundary math
// =====================================================================================================================
void test_ced() {
    std::printf("[2] ced\n");
    const uint32_t ns[] = {1, 2, 50, 127, 128, 129, 130, 300, 5000};
    std::mt19937_64 rng(42);
    for (const uint32_t n : ns) {
        const CedPlan p = compute_ced_plan(n);
        const uint32_t want_r0   = n > 128u ? n - 128u : 0u;
        const uint32_t want_keep = std::min<uint32_t>(n - 1u, 127u);
        CHECK(p.n == n && p.prefill_end == n - 1u && p.r0 == want_r0 && p.keep == want_keep);
        CHECK(p.keep == p.prefill_end - p.r0);
        if (n <= 128u) CHECK(p.r0 == 0);

        // Stash coverage for fixed + random chunkings of [0, n - 1).
        std::vector<uint32_t> sizes = {1, 7, 64, 128, 4096, 0 /* random */};
        for (const uint32_t cs : sizes) {
            std::vector<uint8_t> cover(p.keep, 0);
            bool ok = true;
            uint32_t lo = 0;
            while (lo < p.prefill_end) {
                const uint32_t step = cs != 0 ? cs : static_cast<uint32_t>(1u + rng() % 200u);
                const uint32_t hi = std::min<uint32_t>(lo + step, p.prefill_end);
                uint32_t src = 0, dst = 0, len = 0;
                const bool hit = ced_stash_overlap(p, lo, hi, &src, &dst, &len);
                if (!hit) {
                    ok = ok && len == 0;
                } else {
                    ok = ok && len > 0 && src + lo == p.r0 + dst && dst + len <= p.keep && src + len <= hi - lo;
                    for (uint32_t i = 0; ok && i < len; ++i) {
                        ok = cover[dst + i] == 0;
                        cover[dst + i] = 1;
                    }
                }
                lo = hi;
            }
            for (const uint8_t v : cover) ok = ok && v == 1;
            if (!ok) std::fprintf(stderr, "  ced stash coverage failed n=%u chunk=%u\n", n, cs);
            CHECK(ok);
        }
    }
}

// =====================================================================================================================
// 3. Engram
// =====================================================================================================================
int64_t ref_floor_mod(int64_t v, int64_t p) {
    i128 r = static_cast<i128>(v) % static_cast<i128>(p);
    if (r < 0) r += p;
    return static_cast<int64_t>(r);
}

// Independent transcription of the contract §5.2 Python algorithm (unsigned wrap + __int128 floor-mod).
void ref_hash(const EngramHashParams& p, int64_t pad_c, const std::vector<int64_t>& lbv, const std::vector<int64_t>& cur,
              std::vector<int64_t>* out, bool* saw_negative) {
    std::vector<int64_t> src = lbv;
    src.insert(src.end(), cur.begin(), cur.end());
    const int64_t base = static_cast<int64_t>(lbv.size());
    out->assign(cur.size() * kEngramTotalCols, 0);
    for (size_t t = 0; t < cur.size(); ++t) {
        const int64_t idx = base + static_cast<int64_t>(t);
        bool blocked = false;
        uint64_t rolling = 0;
        for (int64_t s = 0; s < 4; ++s) {
            const int64_t j = idx - s;
            if (j < 0 || src[static_cast<size_t>(j)] == kEngramDead) blocked = true;
            const int64_t val = blocked ? pad_c : src[static_cast<size_t>(j)];
            rolling ^= static_cast<uint64_t>(val) * static_cast<uint64_t>(p.multipliers[static_cast<size_t>(s)]);
            if (s > 0) {
                const int64_t r = static_cast<int64_t>(rolling);
                if (r < 0 && saw_negative != nullptr) *saw_negative = true;
                for (uint32_t h = 0; h < 8; ++h) {
                    const size_t c = static_cast<size_t>(s - 1) * 8u + h;
                    (*out)[t * kEngramTotalCols + c] = ref_floor_mod(r, p.primes[c]) + p.offsets[c];
                }
            }
        }
    }
}

EngramLookback make_lb(const std::vector<int64_t>& v) {
    EngramLookback lb;
    lb.clear();
    for (const int64_t c : v) lb.push(c);
    return lb;
}

std::vector<EngramHashParams> params_1214() {
    std::vector<EngramHashParams> pv;
    engram_compute_primes(std::vector<uint32_t>{1, 14}, 16000000ULL, &pv);
    if (pv.size() == 2) {
        pv[0].layer_id = 1;
        pv[1].layer_id = 14;
        (void)engram_1214_multipliers(1, &pv[0].multipliers);
        (void)engram_1214_multipliers(14, &pv[1].multipliers);
    }
    return pv;
}

bool write_bytes(const fs::path& p, const uint8_t* data, size_t n) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    return f.good();
}

bool write_shard(const fs::path& p, uint32_t layer, uint64_t lo, uint64_t hi, uint64_t total, uint64_t seed) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    EngramShardHeader h;
    h.layer_id = layer;
    h.lo = lo;
    h.hi = hi;
    h.total = total;
    h.row_bytes = kEngramRowBytes;
    std::vector<uint8_t> hdr(kEngramHeaderBytes, 0);
    serialize_engram_shard_header(h, hdr.data());
    f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::vector<uint8_t> buf;
    buf.reserve(4096u * kEngramRowBytes);
    uint8_t rec[kEngramRowBytes];
    for (uint64_t r = lo; r < hi; ++r) {
        engram_synthetic_record(seed, layer, r, rec);
        buf.insert(buf.end(), rec, rec + kEngramRowBytes);
        if (buf.size() >= 4096u * kEngramRowBytes) {
            f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    if (!buf.empty()) f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return f.good();
}

void test_engram_pure() {
    std::printf("[3] engram (hash / codecs)\n");
    // (a) primes / offsets.
    const std::vector<EngramHashParams> pv = params_1214();
    CHECK(pv.size() == 2);
    if (pv.size() != 2) return;
    CHECK(pv[0].primes[0] == 16000057 && pv[0].primes[23] == 16000463);
    CHECK(pv[1].primes[0] == 16000477 && pv[1].primes[23] == 16000889);
    CHECK(pv[0].total_rows == 384006168ULL && pv[1].total_rows == 384016682ULL);
    CHECK(pv[0].offsets[12] == 192001740 && pv[1].offsets[12] == 192007016);
    {
        bool ok = true;
        std::vector<int64_t> seen;
        for (const auto& p : pv) {
            int64_t acc = 0;
            for (uint32_t c = 0; c < kEngramTotalCols; ++c) {
                ok = ok && engram_is_prime(static_cast<uint64_t>(p.primes[c])) && p.offsets[c] == acc;
                acc += p.primes[c];
                seen.push_back(p.primes[c]);
            }
        }
        std::sort(seen.begin(), seen.end());
        ok = ok && std::adjacent_find(seen.begin(), seen.end()) == seen.end();
        CHECK(ok);
    }

    // (b) 1214 multipliers.
    std::array<int64_t, kEngramMaxNgram> m{};
    CHECK(engram_1214_multipliers(1, &m));
    CHECK(m[0] == 76632096046245LL && m[1] == 4839876093313LL && m[2] == 35959672319349LL && m[3] == 73987337458391LL);
    CHECK(engram_1214_multipliers(14, &m));
    CHECK(m[0] == 67716810739261LL && m[1] == 51510806800915LL && m[2] == 30921347202721LL && m[3] == 82619226485591LL);
    CHECK(!engram_1214_multipliers(2, &m));
    {
        const std::array<int64_t, kEngramMaxNgram> sm = engram_synthetic_multipliers(3, 700);
        bool odd = true;
        for (const int64_t v : sm) odd = odd && (v & 1) == 1 && v > 0;
        CHECK(odd);
    }

    // (c) floored modulo.
    CHECK(engram_floor_mod(-7, 5) == 3 && engram_floor_mod(7, 5) == 2 && engram_floor_mod(0, 5) == 0);
    {
        const int64_t p = 16000057;
        const int64_t r = engram_floor_mod(std::numeric_limits<int64_t>::min(), p);
        CHECK(r >= 0 && r < p && r == ref_floor_mod(std::numeric_limits<int64_t>::min(), p));
        std::mt19937_64 rng(7);
        uint32_t bad = 0;
        for (int i = 0; i < 10000; ++i) {
            const int64_t v  = static_cast<int64_t>(rng());
            const int64_t pr = pv[i & 1].primes[static_cast<size_t>(i % 24)];
            if (engram_floor_mod(v, pr) != ref_floor_mod(v, pr)) ++bad;
        }
        CHECK(bad == 0);
    }

    // (d) hash vs reference (DEAD tokens, lookbacks 0..3).
    {
        std::mt19937_64 rng(99);
        uint32_t bad = 0, range_bad = 0;
        for (int trial = 0; trial < 400; ++trial) {
            const EngramHashParams& p = pv[static_cast<size_t>(trial & 1)];
            auto rc = [&]() -> int64_t {
                return (rng() % 10u == 0u) ? kEngramDead : static_cast<int64_t>(rng() % 99092u);
            };
            std::vector<int64_t> lbv(static_cast<size_t>(trial % 4));
            for (auto& v : lbv) v = rc();
            std::vector<int64_t> cur(1u + rng() % 12u);
            for (auto& v : cur) v = rc();
            std::vector<int64_t> got(cur.size() * kEngramTotalCols, -5), want;
            engram_hash_rows(p, 2, make_lb(lbv), cur.data(), static_cast<uint32_t>(cur.size()), got.data());
            ref_hash(p, 2, lbv, cur, &want, nullptr);
            if (got != want) ++bad;
            for (const int64_t r : got) {
                if (r < 0 || static_cast<uint64_t>(r) >= p.total_rows) ++range_bad;
            }
        }
        CHECK(bad == 0);
        CHECK(range_bad == 0);
    }

    // (e) lookback invariance (both 1214 layers, real multipliers).
    {
        std::mt19937_64 rng(5);
        for (const EngramHashParams& p : pv) {
            std::vector<int64_t> ids(8);
            for (auto& v : ids) v = static_cast<int64_t>(rng() % 99092u);
            std::vector<int64_t> full(8u * kEngramTotalCols), a(4u * kEngramTotalCols), b(4u * kEngramTotalCols);
            EngramLookback empty;
            empty.clear();
            engram_hash_rows(p, 2, empty, ids.data(), 8, full.data());
            engram_hash_rows(p, 2, empty, ids.data(), 4, a.data());
            const EngramLookback lb = make_lb(std::vector<int64_t>(ids.begin(), ids.begin() + 4));
            CHECK(lb.count == 3);
            engram_hash_rows(p, 2, lb, ids.data() + 4, 4, b.data());
            a.insert(a.end(), b.begin(), b.end());
            CHECK(a == full);
        }
    }

    // (f) negative rolling values (out-of-vocab-sized ids force int64 wrap) still hash into [offset, offset + prime).
    {
        std::mt19937_64 rng(31337);
        bool saw = false, match = true, range_ok = true;
        for (int trial = 0; trial < 1000 && !saw; ++trial) {
            std::vector<int64_t> cur(6);
            for (auto& v : cur) v = static_cast<int64_t>(rng() >> 2);
            std::vector<int64_t> got(cur.size() * kEngramTotalCols), want;
            engram_hash_rows(pv[0], 2, make_lb({}), cur.data(), static_cast<uint32_t>(cur.size()), got.data());
            ref_hash(pv[0], 2, {}, cur, &want, &saw);
            match = match && got == want;
            for (size_t i = 0; i < got.size(); ++i) {
                const size_t c = i % kEngramTotalCols;
                range_ok = range_ok && got[i] >= pv[0].offsets[c] && got[i] < pv[0].offsets[c] + pv[0].primes[c];
            }
        }
        CHECK(saw);
        CHECK(match);
        CHECK(range_ok);
    }

    // (g) DSENGR01 token map codec.
    {
        EngramTokenMap tm;
        tm.raw_vocab = 129280;
        tm.compressed_vocab = 99092;
        tm.pad = 2;
        tm.max_ngram = 4;
        tm.n_heads = 8;
        for (uint32_t i = 0; i < 32; ++i) {
            tm.tokenizer_sha256[i] = static_cast<uint8_t>(i * 7u + 1u);
            tm.config_sha256[i] = static_cast<uint8_t>(255u - i);
        }
        tm.layers = pv;
        tm.token_map.resize(tm.raw_vocab);
        for (uint32_t i = 0; i < tm.raw_vocab; ++i) tm.token_map[i] = i % tm.compressed_vocab;
        CHECK(engram_token_map_bytes(129280, 2) == 517680ULL);
        const std::vector<uint8_t> bytes = serialize_engram_token_map(tm);
        CHECK(bytes.size() == 517680u);
        EngramTokenMap back;
        CHECK_OK(parse_engram_token_map(bytes.data(), bytes.size(), &back));
        CHECK(back.raw_vocab == tm.raw_vocab && back.compressed_vocab == tm.compressed_vocab && back.pad == tm.pad &&
              back.max_ngram == 4 && back.n_heads == 8);
        CHECK(back.tokenizer_sha256 == tm.tokenizer_sha256 && back.config_sha256 == tm.config_sha256);
        CHECK(back.token_map == tm.token_map);
        CHECK(back.layers.size() == 2);
        if (back.layers.size() == 2) {
            for (size_t l = 0; l < 2; ++l) {
                CHECK(back.layers[l].layer_id == tm.layers[l].layer_id);
                CHECK(back.layers[l].total_rows == tm.layers[l].total_rows);
                CHECK(back.layers[l].multipliers == tm.layers[l].multipliers);
                CHECK(back.layers[l].primes == tm.layers[l].primes && back.layers[l].offsets == tm.layers[l].offsets);
            }
        }
        std::vector<uint8_t> bad = bytes;
        bad[0] ^= 0x01u;
        EngramTokenMap junk;
        CHECK(!parse_engram_token_map(bad.data(), bad.size(), &junk).ok());
        CHECK(!parse_engram_token_map(bytes.data(), bytes.size() - 1u, &junk).ok());
    }

    // (h) DSV1EN41 shard header codec.
    {
        EngramShardHeader h;
        h.layer_id = 14;
        h.lo = 5;
        h.hi = 99;
        h.total = 384016682ULL;
        h.row_bytes = kEngramRowBytes;
        std::vector<uint8_t> buf(kEngramHeaderBytes, 0xEE);
        serialize_engram_shard_header(h, buf.data());
        EngramShardHeader g;
        CHECK_OK(parse_engram_shard_header(buf.data(), &g));
        CHECK(g.magic == kEngramShardMagic && g.layer_id == 14 && g.lo == 5 && g.hi == 99 &&
              g.total == 384016682ULL && g.row_bytes == kEngramRowBytes);
        bool zero_tail = true;
        for (size_t i = kEngramShardHeaderUsed; i < buf.size(); ++i) zero_tail = zero_tail && buf[i] == 0;
        CHECK(zero_tail);
        CHECK(std::memcmp(buf.data(), "DSV1EN41", 8) == 0);
        buf[0] ^= 0x01u;
        CHECK(!parse_engram_shard_header(buf.data(), &g).ok());
    }
}

void test_engram_store(const fs::path& fixture_dir) {
    std::printf("[3] engram (file-backed / TP split / async / synthetic)\n");
    Dsv41Config ec;
    const Status ps = parse_dsv41_config_json(bundle_json(true, 1, 0), &ec);
    CHECK_OK(ps);
    if (!ps.ok()) return;
    ec.engram_vocab_size = 1000;
    ec.engram_compressed_vocab = 700;
    CHECK_OK(finalize_dsv41_config(&ec));

    std::vector<EngramHashParams> pv;
    engram_compute_primes(std::vector<uint32_t>{1}, 1000, &pv);
    CHECK(pv.size() == 1);
    if (pv.size() != 1) return;
    pv[0].layer_id = 1;
    pv[0].multipliers = engram_synthetic_multipliers(1, 700);
    const uint64_t total = pv[0].total_rows;
    const uint64_t split = static_cast<uint64_t>(pv[0].offsets[12]);

    EngramTokenMap tm;
    tm.raw_vocab = kTinyVocab;
    tm.compressed_vocab = 700;
    tm.pad = 2;
    tm.max_ngram = 4;
    tm.n_heads = 8;
    tm.layers = pv;
    tm.token_map.resize(kTinyVocab);
    for (uint32_t i = 0; i < kTinyVocab; ++i) tm.token_map[i] = i % 700u;
    const std::vector<uint8_t> map_bytes = serialize_engram_token_map(tm);

    const uint64_t kSeed = 77;
    const fs::path d_tp1 = fixture_dir / "engram_tp1";
    const fs::path d_split = fixture_dir / "engram_split";
    std::error_code ec_fs;
    fs::create_directories(d_tp1, ec_fs);
    fs::create_directories(d_split, ec_fs);
    CHECK(write_bytes(d_tp1 / kEngramTokenMapFile, map_bytes.data(), map_bytes.size()));
    CHECK(write_bytes(d_split / kEngramTokenMapFile, map_bytes.data(), map_bytes.size()));
    CHECK(write_shard(d_tp1 / engram_shard_file_name(1, 0, 1), 1, 0, total, total, kSeed));
    CHECK(write_shard(d_split / engram_shard_file_name(1, 0, 2), 1, 0, split, total, kSeed));
    CHECK(write_shard(d_split / engram_shard_file_name(1, 1, 2), 1, split, total, total, kSeed));

    auto open_store = [&](const fs::path& dir, uint32_t tp, uint32_t rank, std::unique_ptr<Dsv41EngramStore>* out) {
        Dsv41Config c = ec;
        c.tp_size = tp;
        c.tp_rank = rank;
        const Status fs_st = finalize_dsv41_config(&c);
        if (!fs_st.ok()) return fs_st;
        Dsv41EngramStore::Options o;
        o.engram_path = dir.string();
        o.tp_rank = rank;
        o.tp_size = tp;
        o.io_threads = 2;
        o.max_rows = 128;
        return Dsv41EngramStore::open(c, o, out);
    };
    std::unique_ptr<Dsv41EngramStore> s1, s1s, r0, r1;
    CHECK_OK(open_store(d_tp1, 1, 0, &s1));
    CHECK_OK(open_store(d_split, 1, 0, &s1s));
    CHECK_OK(open_store(d_split, 2, 0, &r0));
    CHECK_OK(open_store(d_split, 2, 1, &r1));
    if (!s1 || !s1s || !r0 || !r1) return;
    CHECK(s1->enabled() && s1s->enabled() && r0->enabled() && r1->enabled());
    CHECK(s1->local_cols() == 24 && s1s->local_cols() == 24 && r0->local_cols() == 12 && r1->local_cols() == 12);
    CHECK(r0->col_lo() == 0 && r1->col_lo() == 12 && r0->local_row_bytes() == 3168u);
    CHECK(s1->num_layers() == 1 && s1->pad_compressed() == 2);

    constexpr uint32_t n = 37;
    std::vector<int32_t> ids(n);
    std::mt19937_64 rng(2024);
    for (auto& t : ids) t = static_cast<int32_t>(rng() % kTinyVocab);
    EngramLookback empty;
    empty.clear();
    std::vector<int64_t> rows(n * kEngramTotalCols), rows_b(rows.size()), rows_c(rows.size()), rows_d(rows.size());
    s1->hash(0, empty, ids.data(), n, rows.data());
    s1s->hash(0, empty, ids.data(), n, rows_b.data());
    r0->hash(0, empty, ids.data(), n, rows_c.data());
    r1->hash(0, empty, ids.data(), n, rows_d.data());
    CHECK(rows == rows_b && rows == rows_c && rows == rows_d);
    {
        std::vector<int64_t> cur(n), want;
        for (uint32_t t = 0; t < n; ++t) cur[t] = s1->compress(ids[t]);
        bool cmap = true;
        for (uint32_t t = 0; t < n; ++t) cmap = cmap && cur[t] == static_cast<int64_t>(static_cast<uint32_t>(ids[t]) % 700u);
        CHECK(cmap);
        ref_hash(pv[0], 2, {}, cur, &want, nullptr);
        CHECK(rows == want);
        CHECK(s1->compress(-1) == kEngramDead && s1->compress(static_cast<int32_t>(kTinyVocab)) == kEngramDead);
    }

    const size_t rb = kEngramRowBytes;
    std::vector<uint8_t> g1(n * 24u * rb), g1s(g1.size()), g0r(n * 12u * rb), g1r(g0r.size());
    CHECK_OK(s1->gather_local(0, rows.data(), n, g1.data()));
    CHECK_OK(s1s->gather_local(0, rows.data(), n, g1s.data()));
    CHECK_OK(r0->gather_local(0, rows.data(), n, g0r.data()));
    CHECK_OK(r1->gather_local(0, rows.data(), n, g1r.data()));
    CHECK(g1 == g1s);
    {
        bool split_ok = true, rec_ok = true;
        uint8_t rec[kEngramRowBytes];
        for (uint32_t t = 0; t < n; ++t) {
            split_ok = split_ok && std::memcmp(g1.data() + t * 24u * rb, g0r.data() + t * 12u * rb, 12u * rb) == 0;
            split_ok = split_ok &&
                       std::memcmp(g1.data() + t * 24u * rb + 12u * rb, g1r.data() + t * 12u * rb, 12u * rb) == 0;
            for (uint32_t c = 0; c < 24; ++c) {
                engram_synthetic_record(kSeed, 1, static_cast<uint64_t>(rows[t * 24u + c]), rec);
                rec_ok = rec_ok && std::memcmp(g1.data() + (t * 24u + c) * rb, rec, rb) == 0;
            }
        }
        CHECK(split_ok);
        CHECK(rec_ok);
    }

    // Async: two back-to-back jobs (second one continues from a lookback) == synchronous gather.
    {
        constexpr uint32_t na = 20, nb = n - na;
        std::vector<uint8_t> da(na * 12u * rb, 0), db(nb * 12u * rb, 0);
        std::vector<int64_t> head_c(na);
        for (uint32_t t = 0; t < na; ++t) head_c[t] = r0->compress(ids[t]);
        const EngramLookback lb_b = make_lb(head_c);
        uint64_t ta = 0, tb = 0;
        CHECK_OK(r0->prefetch(0, empty, ids.data(), na, da.data(), &ta));
        CHECK_OK(r0->prefetch(0, lb_b, ids.data() + na, nb, db.data(), &tb));
        CHECK(ta > 0 && tb > 0 && ta != tb);
        CHECK_OK(r0->wait(ta));
        CHECK_OK(r0->wait(tb));
        CHECK(std::memcmp(da.data(), g0r.data(), da.size()) == 0);
        CHECK(std::memcmp(db.data(), g0r.data() + na * 12u * rb, db.size()) == 0);
        CHECK(r0->gather_seconds() >= 0.0);
    }

    // Wave 1 cold-NVMe path: prefill-sized gathers (>= 32 rows) deduplicate identical global rows and pread each unique
    // 264 B record once (no mmap page faults); they must be bit-identical, row by row, to n = 1 gathers (mmap path) --
    // TP = 1 from both shard layouts and TP = 2 on both ranks, with heavy duplicate N-grams.
    {
        constexpr uint32_t nb = 96;
        std::vector<int32_t> bid(nb);
        const int32_t pat[6] = {5, 17, 5, 17, 99, 3};
        for (uint32_t t = 0; t < nb; ++t) {
            bid[t] = t < 72u ? pat[t % 6u] : static_cast<int32_t>(rng() % kTinyVocab);
        }
        Dsv41EngramStore* stores[4] = {s1.get(), s1s.get(), r0.get(), r1.get()};
        for (Dsv41EngramStore* st : stores) {
            CHECK(st->io_threads() >= kEngramFileThreads && st->io_threads() <= kEngramMaxThreads);
            const uint32_t lc = st->local_cols();
            std::vector<int64_t> br(size_t(nb) * kEngramTotalCols);
            st->hash(0, empty, bid.data(), nb, br.data());
            std::vector<uint8_t> bulk(size_t(nb) * lc * rb, 0), one(size_t(lc) * rb, 0), async(bulk.size(), 0);
            CHECK_OK(st->gather_local(0, br.data(), nb, bulk.data()));  // pread + dedup
            bool rows_ok = true;
            for (uint32_t t = 0; t < nb; ++t) {
                const Status s = st->gather_local(0, br.data() + size_t(t) * kEngramTotalCols, 1, one.data());  // mmap
                rows_ok = rows_ok && s.ok() && std::memcmp(one.data(), bulk.data() + size_t(t) * lc * rb, one.size()) == 0;
            }
            CHECK(rows_ok);
            const EngramGatherStats before = st->gather_stats();
            uint64_t tk = 0;
            CHECK_OK(st->prefetch(0, empty, bid.data(), nb, async.data(), &tk));
            CHECK_OK(st->wait(tk));
            CHECK(async == bulk);
            const EngramGatherStats after = st->gather_stats();
            CHECK(after.pread_records > before.pread_records && after.dedup_saved > before.dedup_saved);
            CHECK(after.pread_records - before.pread_records < uint64_t(nb) * lc);  // duplicates read once
        }
        // Decode-sized jobs keep the mmap path.
        {
            const EngramGatherStats before = r0->gather_stats();
            std::vector<uint8_t> small(4u * 12u * rb);
            uint64_t tk = 0;
            CHECK_OK(r0->prefetch(0, empty, bid.data(), 4, small.data(), &tk));
            CHECK_OK(r0->wait(tk));
            const EngramGatherStats after = r0->gather_stats();
            CHECK(after.mmap_records == before.mmap_records + 4u * 12u && after.pread_records == before.pread_records);
        }
    }

    // Batched decode: a multi-segment job hashes every segment with ITS OWN lookback (no cross-stream N-grams) and
    // equals separate single-stream jobs concatenated.
    {
        const uint32_t na = 3, nb2 = 4;  // stream b = ids[33 .. 37)
        std::vector<int64_t> hist_b = {r0->compress(ids[30]), r0->compress(ids[31]), r0->compress(ids[32])};
        EngramSegment seg[2]{};
        seg[0].lb = empty;
        seg[0].ids = ids.data();
        seg[0].n = na;
        seg[1].lb = make_lb(hist_b);
        seg[1].ids = ids.data() + 33;
        seg[1].n = nb2;
        std::vector<uint8_t> joint((na + nb2) * 12u * rb, 0), sa(na * 12u * rb, 0), sb(nb2 * 12u * rb, 0);
        uint64_t tj = 0, t1 = 0, t2 = 0;
        CHECK_OK(r0->prefetch_segments(0, seg, 2, joint.data(), &tj));
        CHECK_OK(r0->prefetch(0, empty, ids.data(), na, sa.data(), &t1));
        CHECK_OK(r0->prefetch(0, seg[1].lb, ids.data() + 33, nb2, sb.data(), &t2));
        CHECK_OK(r0->wait(tj));
        CHECK_OK(r0->wait(t1));
        CHECK_OK(r0->wait(t2));
        CHECK(std::memcmp(joint.data(), sa.data(), sa.size()) == 0);
        CHECK(std::memcmp(joint.data() + sa.size(), sb.data(), sb.size()) == 0);
        // Stream b's rows equal the corresponding rows of the full-sequence gather (its lookback = ids[30..33)).
        CHECK(std::memcmp(sb.data(), g0r.data() + 33u * 12u * rb, sb.size()) == 0);
    }

    // Synthetic store (no files) and a disabled store.
    {
        Dsv41EngramStore::Options o;
        o.synthetic = true;
        o.synthetic_seed = 5;
        o.io_threads = 1;
        o.max_rows = 16;
        std::unique_ptr<Dsv41EngramStore> sy;
        CHECK_OK(Dsv41EngramStore::open(ec, o, &sy));
        if (sy) {
            CHECK(sy->enabled() && sy->synthetic() && sy->local_cols() == 24);
            std::vector<int64_t> sr(10u * kEngramTotalCols);
            sy->hash(0, empty, ids.data(), 10, sr.data());
            std::vector<uint8_t> sg(10u * 24u * rb);
            CHECK_OK(sy->gather_local(0, sr.data(), 10, sg.data()));
            bool ok = true;
            uint8_t rec[kEngramRowBytes];
            for (uint32_t i = 0; i < 10u * 24u; ++i) {
                ok = ok && sr[i] >= 0 && static_cast<uint64_t>(sr[i]) < sy->params(0).total_rows;
                engram_synthetic_record(5, sy->params(0).layer_id, static_cast<uint64_t>(sr[i]), rec);
                ok = ok && std::memcmp(sg.data() + i * rb, rec, rb) == 0;
            }
            CHECK(ok);
        }
        Dsv41EngramStore::Options od;
        std::unique_ptr<Dsv41EngramStore> dis;
        CHECK_OK(Dsv41EngramStore::open(ec, od, &dis));
        CHECK(dis != nullptr && !dis->enabled());
    }
}

// =====================================================================================================================
// 4. KV cursor transaction property test
// =====================================================================================================================
// csa2_compress_and_store leaves carry = [kv_c | sc_c] of the LAST processed row (any parity): the linear carry after
// processing positions [0, end) is the row of position end - 1 (floor_value when nothing was processed).
int64_t last_row_below(int64_t end, int64_t floor_value) { return end > 0 ? end - 1 : floor_value; }

// review-engine M2: KV slot planning never treats a measurable zero headroom as "unbounded".
void test_plan_slots() {
    std::printf("[4b] kv slot budget\n");
    const uint64_t S = 1ull << 20;  // 1 MiB per slot
    // meminfo readable: effective budget decides; zero / sub-slot headroom => 0 (does not fit).
    CHECK(dsv41_slots_for_budget(true, 0, 0, S, 4) == 0u);
    CHECK(dsv41_slots_for_budget(true, 0, S - 1u, S, 4) == 0u);
    CHECK(dsv41_slots_for_budget(true, 0, 3u * S, S, 8) == 3u);
    CHECK(dsv41_slots_for_budget(true, 0, 100u * S, S, 8) == 8u);
    CHECK(dsv41_slots_for_budget(true, 5u * S, 5u * S, S, 8) == 5u);
    CHECK(dsv41_slots_for_budget(true, 0, 100u * S, S, 0) == 1u);  // requested 0 => 1
    // meminfo unreadable: unbounded only without an explicit budget; an explicit budget still caps.
    CHECK(dsv41_slots_for_budget(false, 0, 0, S, 6) == 6u);
    CHECK(dsv41_slots_for_budget(false, 2u * S, 2u * S, S, 6) == 2u);
    CHECK(dsv41_slots_for_budget(false, S - 1u, S - 1u, S, 6) == 0u);
    CHECK(dsv41_slots_for_budget(true, 0, 100u * S, 0, 4) == 0u);  // degenerate slot size
    // Randomized: never more than requested, never more than the budget allows, monotone in the budget.
    std::mt19937_64 rng(77);
    uint32_t bad = 0;
    for (int it = 0; it < 4000; ++it) {
        const uint64_t slot = 1u + rng() % (64u << 20);
        const uint64_t eff = rng() % (1ull << 34);
        const uint32_t want = static_cast<uint32_t>(rng() % 20u);
        const uint32_t n = dsv41_slots_for_budget(true, 0, eff, slot, want);
        const uint32_t n2 = dsv41_slots_for_budget(true, 0, eff + slot, slot, want);
        if (n > std::max<uint32_t>(1u, want) || uint64_t(n) * slot > eff || n2 < n) ++bad;
    }
    CHECK(bad == 0u);

    // Wave 1 on-demand KV pools: slots are sized at min(max_model_len, 65536) positions and grow by doubling.
    {
        const Dsv41Config c = make_dsv41_1214_config();
        CHECK(dsv41_initial_kv_cap(1048576u) == 65536u && dsv41_initial_kv_cap(2048u) == 2048u);
        const uint64_t b1m = dsv41_slot_state_bytes(c, 1048576u, true);
        CHECK(b1m == dsv41_slot_state_bytes(c, 65536u, true));
        CHECK(b1m < (200ull << 20));                  // ~150 MiB per 1M-context slot at creation
        CHECK(4u * b1m < (1ull << 30));               // --kv-budget-gb 4 plans 4 slots @ 1M context
        CHECK(dsv41_pool_bytes(c, 131072u) > dsv41_pool_bytes(c, 65536u));
        CHECK(dsv41_grow_cap(65536u, 65536u, 1u << 20) == 65536u);
        CHECK(dsv41_grow_cap(65536u, 65537u, 1u << 20) == 131072u);
        CHECK(dsv41_grow_cap(65536u, 700000u, 1000000u) == 1000000u);  // clamped to max_model_len
        CHECK(dsv41_grow_cap(65536u, (1u << 20) + 1u, 1u << 20) == 0u);
        std::mt19937_64 grng(91);
        uint32_t gbad = 0;
        for (int it = 0; it < 2000; ++it) {
            const uint32_t mx = 1u + static_cast<uint32_t>(grng() % (1u << 21));
            const uint32_t cur = 1u + static_cast<uint32_t>(grng() % mx);
            const uint32_t need = 1u + static_cast<uint32_t>(grng() % (mx + 8u));
            const uint32_t g = dsv41_grow_cap(cur, need, mx);
            const bool ok = need > mx ? g == 0u : (g >= need && g <= mx && g >= cur && (need <= cur ? g == cur : true));
            if (!ok) ++gbad;
        }
        CHECK(gbad == 0u);
    }

    // dsv41_plan_slots end to end (host-fallback or real device): explicit budgets are enforced.
    std::unique_ptr<CudaDevice> dev;
    if (CudaDevice::create(&dev).ok() && dev) {
        uint32_t n = 0;
        const Status ok3 = dsv41_plan_slots(*dev, 3u * S, S, 8, &n);
        if (ok3.ok()) CHECK(n >= 1u && n <= 3u);  // <= 3 (less only if MemAvailable itself is that low)
        uint32_t m = 99;
        const Status small = dsv41_plan_slots(*dev, S - 1u, S, 8, &m);
        CHECK(!small.ok() && small.code == ErrorCode::OutOfMemory);
        uint32_t z = 0;
        CHECK(!dsv41_plan_slots(*dev, 0, 0, 1, &z).ok());
    }
}

void test_kv_cursor() {
    std::printf("[4] kv cursor transactions\n");
    std::mt19937_64 rng(1234);
    Dsv41SeqCursor cur;
    cur.reset();
    std::vector<int64_t> ref;
    uint32_t bad = 0;
    auto expect = [&](bool c, int it, const char* what) {
        if (!c && bad++ < 6) std::fprintf(stderr, "  kv property failed at iteration %d: %s\n", it, what);
    };
    auto rc = [&]() -> int64_t { return (rng() % 10u == 0u) ? kEngramDead : static_cast<int64_t>(rng() % 99092u); };
    auto expected_lb = [&]() {
        const size_t s = ref.size() > 3u ? ref.size() - 3u : 0u;
        return make_lb(std::vector<int64_t>(ref.begin() + static_cast<std::ptrdiff_t>(s), ref.end()));
    };
    for (int it = 0; it < 2000; ++it) {
        const uint32_t op = static_cast<uint32_t>(rng() % 4u);
        if (op == 0) {
            const uint32_t k = 1u + static_cast<uint32_t>(rng() % 9u);
            std::vector<int64_t> c(k);
            for (auto& v : c) v = rc();
            cur.advance(k, c.data());
            ref.insert(ref.end(), c.begin(), c.end());
        } else if (op == 1) {
            const uint32_t R = 1u + static_cast<uint32_t>(rng() % 8u);
            const uint32_t nc = 1u + static_cast<uint32_t>(rng() % R);
            std::vector<int64_t> c(R + 1u);
            for (auto& v : c) v = rc();
            expect(!cur.open, it, "cursor open before verify");
            expect(cur.open_verify(R).ok(), it, "open_verify");
            expect(cur.open && cur.open_pos0 == ref.size() && cur.open_rows == R, it, "open fields");
            expect(!cur.open_verify(R).ok(), it, "double open_verify accepted");
            expect(!cur.commit_open(0, c.data()).ok(), it, "commit_open(0) accepted");
            expect(!cur.commit_open(R + 1u, c.data()).ok(), it, "commit_open(R + 1) accepted");
            expect(cur.open && cur.seq_len == ref.size(), it, "failed commit mutated the cursor");
            expect(cur.commit_open(nc, c.data()).ok(), it, "commit_open");
            expect(!cur.open, it, "still open after commit");
            ref.insert(ref.end(), c.begin(), c.begin() + nc);
        } else if (op == 2) {
            const int64_t dummy[1] = {5};
            expect(!cur.commit_open(1, dummy).ok(), it, "commit_open without open_verify accepted");
            expect(!cur.open_verify(0).ok(), it, "open_verify(0) accepted");
            expect(!cur.open_verify(kMaxTokensPerStep + 1u).ok(), it, "open_verify(9) accepted");
            expect(!cur.open, it, "failed open_verify left the cursor open");
        } else {
            const uint32_t nl = static_cast<uint32_t>(rng() % (ref.size() + 1u));
            cur.truncate(nl, ref.data());
            ref.resize(nl);
        }
        expect(cur.seq_len == ref.size(), it, "seq_len");
        const EngramLookback want = expected_lb();
        expect(cur.lookback.count == std::min<size_t>(3u, ref.size()), it, "lookback count");
        expect(cur.lookback == want, it, "lookback ids");
        if (ref.size() > 4096u) {  // keep the history bounded
            cur.truncate(64, ref.data());
            ref.resize(64);
        }
    }
    CHECK(bad == 0);

    // Ratio-2 carry plan vs the linear carry model (carry = last processed row, csa2_compress_and_store semantics).
    {
        uint32_t plan_bad = 0;
        for (uint32_t pos0 = 0; pos0 <= 40; ++pos0) {
            for (uint32_t R = 1; R <= 8; ++R) {
                const int64_t pre  = last_row_below(pos0, -1);
                const int64_t post = last_row_below(pos0 + R, pre);
                for (uint32_t nc = 1; nc <= R; ++nc) {
                    const CarryPlan pl = dsv41_carry_plan(pos0, nc);
                    int64_t got = post;
                    if (pl.source == CarrySource::Tape) {
                        if (pl.tape_row >= nc) ++plan_bad;
                        got = static_cast<int64_t>(pos0 + pl.tape_row);
                    } else if (pl.source == CarrySource::Backup) {
                        got = pre;
                    }
                    const int64_t want = last_row_below(pos0 + nc, pre);
                    if (got != want) {
                        if (plan_bad++ < 4) {
                            std::fprintf(stderr, "  carry plan mismatch pos0=%u R=%u n=%u\n", pos0, R, nc);
                        }
                    }
                }
            }
        }
        CHECK(plan_bad == 0);
    }

    // dspark_ready: complete context [max(p - 128, 0), p).
    {
        Dsv41SeqCursor c;
        c.reset();
        uint32_t rb = 0;
        for (int i = 0; i < 2000; ++i) {
            c.ds_ctx_lo = static_cast<uint32_t>(rng() % 300u);
            c.ds_ctx_hi = c.ds_ctx_lo + static_cast<uint32_t>(rng() % 200u);
            const uint32_t p = (rng() & 1u) != 0u ? c.ds_ctx_hi : static_cast<uint32_t>(rng() % 500u);
            const uint32_t need_lo = p > 128u ? p - 128u : 0u;
            const bool want = c.ds_ctx_hi == p && c.ds_ctx_lo <= need_lo;
            if (c.dspark_ready(p) != want) ++rb;
        }
        CHECK(rb == 0);
    }
}

// =====================================================================================================================
// 5. Synthetic tiny STATOR01 v2 bundle writer
// =====================================================================================================================
// Mirrors tools/packers/deepseek_v41/pack_dsv41.py: EXL3 linear `<base>` = `<base>.{trellis,suh,svh,mul1}` (trellis
// QuantKind::EXL3_V3_MUL1 with group_size = k2, mul1 I32 [1] = 0x83DCD12D), routed experts stacked as
// `<P>ffn.experts.w{1,2,3}.{trellis [E, kt, nt, 8*k2], suh [E, K], svh [E, N], mul1 [1]}`, `wo_a.slice.{g}` with the
// global group id (rank r owns g in [r*G/tp, (r+1)*G/tp)), plain tensors in checkpoint dtypes, mtp.* flagged.
enum class Fill : uint8_t { RandI16, SignF16, AroundF32, AroundBF16, UniF16, UniBF16, UniF32, Mul1, Zero };
enum class Split : uint8_t { None, Col, Row };

struct Spec {
    std::string           name;
    DType                 dt = DType::F32;
    std::vector<uint64_t> shape;
    int                   axis = -1;        // TP split axis (-1 = replicated)
    int                   owner = -1;       // wo_a group id (rank-owned when >= 0)
    int                   owner_groups = 0;
    Fill                  fill = Fill::Zero;
    float                 a = 0.0f;
    float                 b = 0.0f;
    uint16_t              exl3_k2 = 0;      // > 0: EXL3 trellis (quant_kind EXL3_V3_MUL1, group_size = k2)
};

uint64_t numel(const std::vector<uint64_t>& s) {
    uint64_t n = 1;
    for (const uint64_t d : s) n *= d;
    return n;
}

size_t dt_size(DType d) {
    switch (d) {
        case DType::F32:
        case DType::I32: return 4;
        case DType::BF16:
        case DType::F16:
        case DType::I16: return 2;
        default: return 1;
    }
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

void add(std::vector<Spec>& v, std::string name, DType dt, std::vector<uint64_t> shape, Fill f, float a = 0.0f,
         float b = 0.0f, int axis = -1) {
    Spec s;
    s.name = std::move(name);
    s.dt = dt;
    s.shape = std::move(shape);
    s.fill = f;
    s.a = a;
    s.b = b;
    s.axis = axis;
    v.push_back(std::move(s));
}

void add_exl3(std::vector<Spec>& v, const std::string& base, uint64_t K, uint64_t N, uint64_t k2, Split sp,
              int owner = -1, int groups = 0) {
    add(v, base + ".trellis", DType::I16, {K / 16u, N / 16u, 8u * k2}, Fill::RandI16, 0.0f, 0.0f,
        sp == Split::Col ? 1 : (sp == Split::Row ? 0 : -1));
    v.back().exl3_k2 = static_cast<uint16_t>(k2);
    add(v, base + ".suh", DType::F16, {K}, Fill::SignF16, 0.05f, 0.0f, sp == Split::Row ? 0 : -1);
    add(v, base + ".svh", DType::F16, {N}, Fill::SignF16, 0.05f, 0.0f, sp == Split::Col ? 0 : -1);
    add(v, base + ".mul1", DType::I32, {1}, Fill::Mul1);
    for (size_t i = v.size() - 4u; i < v.size(); ++i) {
        v[i].owner = owner;
        v[i].owner_groups = groups;
    }
}

void add_bank(std::vector<Spec>& v, const std::string& base, uint64_t E, uint64_t K, uint64_t N, uint64_t k2, Split sp) {
    add(v, base + ".trellis", DType::I16, {E, K / 16u, N / 16u, 8u * k2}, Fill::RandI16, 0.0f, 0.0f,
        sp == Split::Col ? 2 : (sp == Split::Row ? 1 : -1));
    v.back().exl3_k2 = static_cast<uint16_t>(k2);
    add(v, base + ".suh", DType::F16, {E, K}, Fill::SignF16, 0.05f, 0.0f, sp == Split::Row ? 1 : -1);
    add(v, base + ".svh", DType::F16, {E, N}, Fill::SignF16, 0.05f, 0.0f, sp == Split::Col ? 1 : -1);
    add(v, base + ".mul1", DType::I32, {1}, Fill::Mul1);
}

constexpr uint64_t kD = 5120;

void add_layer(std::vector<Spec>& v, const std::string& P, uint64_t H, uint64_t Q, uint32_t ratio, bool kv_src,
               bool idx_src, uint64_t E, uint64_t I, uint64_t k2a, uint64_t k2e, uint64_t k2s) {
    const uint64_t G = H / 8u;
    add(v, P + "attn_norm.weight", DType::BF16, {kD}, Fill::AroundBF16, 1.0f, 0.1f);
    add(v, P + "ffn_norm.weight", DType::BF16, {kD}, Fill::AroundBF16, 1.0f, 0.1f);
    for (const char* site : {"attn", "ffn"}) {
        const std::string hp = P + "hc_" + site;
        add(v, hp + "_fn", DType::F32, {24, 4u * kD}, Fill::UniF32, 1.7e-3f);
        add(v, hp + "_base", DType::F32, {24}, Fill::UniF32, 0.1f);
        add(v, hp + "_scale", DType::F32, {3}, Fill::AroundF32, 1.0f, 0.0f);
    }
    add_exl3(v, P + "attn.wq_a", kD, Q, k2a, Split::None);
    add_exl3(v, P + "attn.wq_b", Q, H * 512u, k2a, Split::Col);
    add_exl3(v, P + "attn.wkv", kD, 512, k2a, Split::None);
    for (uint64_t g = 0; g < G; ++g) {
        add_exl3(v, P + "attn.wo_a.slice." + std::to_string(g), 4096, 1024, k2a, Split::None, static_cast<int>(g),
                 static_cast<int>(G));
    }
    add_exl3(v, P + "attn.wo_b", G * 1024u, kD, k2a, Split::Row);
    add(v, P + "attn.q_norm.weight", DType::BF16, {Q}, Fill::AroundBF16, 1.0f, 0.1f);
    add(v, P + "attn.kv_norm.weight", DType::BF16, {512}, Fill::AroundBF16, 1.0f, 0.1f);
    add(v, P + "attn.attn_sink", DType::F32, {H}, Fill::Zero, 0.0f, 0.0f, 0);
    if (kv_src) {
        add(v, P + "attn.compressor.wkv.weight", DType::F16, {512, kD}, Fill::UniF16, 0.017f);
        if (ratio == 2) add(v, P + "attn.compressor.wgate.weight", DType::F16, {512, kD}, Fill::UniF16, 0.017f);
        add(v, P + "attn.compressor.norm.weight", DType::F32, {512}, Fill::AroundF32, 1.0f, 0.1f);
        add(v, P + "attn.indexer.wk.weight", DType::F16, {128, 512}, Fill::UniF16, 0.087f);
        add(v, P + "attn.indexer.k_norm.weight", DType::F32, {128}, Fill::AroundF32, 1.0f, 0.1f);
    }
    if (idx_src) {
        add_exl3(v, P + "attn.indexer.wq_b", Q, 4096, 12, Split::None);
        add(v, P + "attn.indexer.weights_proj.weight", DType::F16, {32, kD}, Fill::UniF16, 0.035f);
    }
    add(v, P + "ffn.gate.weight", DType::F16, {E, kD}, Fill::UniF16, 0.035f);
    add(v, P + "ffn.gate.bias", DType::F16, {E}, Fill::Zero);
    add_bank(v, P + "ffn.experts.w1", E, kD, I, k2e, Split::Col);
    add_bank(v, P + "ffn.experts.w3", E, kD, I, k2e, Split::Col);
    add_bank(v, P + "ffn.experts.w2", E, I, kD, k2e, Split::Row);
    add_exl3(v, P + "ffn.shared_experts.w1", kD, I, k2s, Split::Col);
    add_exl3(v, P + "ffn.shared_experts.w3", kD, I, k2s, Split::Col);
    add_exl3(v, P + "ffn.shared_experts.w2", I, kD, k2s, Split::Row);
}

std::vector<Spec> tiny_specs(bool engram) {
    std::vector<Spec> v;
    const uint64_t V = kTinyVocab, H = 16, Q = 256, I = 256;
    add(v, "embed.weight", DType::BF16, {V, kD}, Fill::UniBF16, 1.7f, 0.0f, 0);
    add_exl3(v, "head", kD, V, 12, Split::Col);
    add(v, "norm.weight", DType::BF16, {kD}, Fill::AroundBF16, 1.0f, 0.1f);
    const uint32_t ratios[6] = {0, 0, 2, 1, 1, 1};
    for (uint32_t L = 0; L < 6; ++L) {
        const std::string P = "layers." + std::to_string(L) + ".";
        add_layer(v, P, H, Q, ratios[L], L == 2 || L == 3, L == 2 || L == 3 || L == 5, 8, I, 10, 5, 10);
        if (engram && L == 1) {
            add(v, P + "engram.wkv.weight", DType::F16, {5u * kD, 6144}, Fill::UniF16, 0.01f);
            add(v, P + "engram.q_weight", DType::BF16, {4, kD}, Fill::UniBF16, 1.0f);
            add(v, P + "engram.k_weight", DType::BF16, {4, kD}, Fill::UniBF16, 1.0f);
        }
    }
    for (uint32_t b = 0; b < 3; ++b) {
        add_layer(v, "mtp." + std::to_string(b) + ".", H, Q, 0, false, false, 4, I, 6, 6, 6);
    }
    add_exl3(v, "mtp.0.main_proj", 3u * kD, kD, 6, Split::None);
    add(v, "mtp.0.main_norm.weight", DType::BF16, {kD}, Fill::AroundBF16, 1.0f, 0.1f);
    add(v, "mtp.2.norm.weight", DType::BF16, {kD}, Fill::AroundBF16, 1.0f, 0.1f);
    add(v, "mtp.2.markov_head.markov_w1.weight", DType::BF16, {V, 256}, Fill::UniBF16, 0.035f);
    add(v, "mtp.2.markov_head.markov_w2.weight", DType::F16, {V, 256}, Fill::UniF16, 0.035f);
    add(v, "mtp.2.confidence_head.proj.weight", DType::F16, {1, kD + 256u}, Fill::UniF16, 0.017f);
    return v;
}

std::vector<uint8_t> gen_full(const Spec& s) {
    const uint64_t n = numel(s.shape);
    const size_t es = dt_size(s.dt);
    std::vector<uint8_t> out(static_cast<size_t>(n) * es, 0);
    std::mt19937_64 rng(fnv1a(s.name) ^ 0x9E3779B97F4A7C15ULL);
    uint8_t* p = out.data();
    switch (s.fill) {
        case Fill::RandI16:
            for (uint64_t i = 0; i < n; i += 4) {
                const uint64_t r = rng();
                const uint64_t cnt = std::min<uint64_t>(4, n - i);
                std::memcpy(p + i * 2u, &r, static_cast<size_t>(cnt) * 2u);
            }
            break;
        case Fill::SignF16: {
            const uint16_t pos = f32_to_f16(s.a);
            const uint16_t neg = static_cast<uint16_t>(pos | 0x8000u);
            for (uint64_t i = 0; i < n; ++i) {
                const uint16_t h = (rng() & 1u) != 0u ? pos : neg;
                std::memcpy(p + i * 2u, &h, 2);
            }
            break;
        }
        case Fill::AroundF32:
            for (uint64_t i = 0; i < n; ++i) {
                const float f = s.a + s.b * static_cast<float>(unif(rng));
                std::memcpy(p + i * 4u, &f, 4);
            }
            break;
        case Fill::AroundBF16:
            for (uint64_t i = 0; i < n; ++i) {
                const uint16_t h = f32_to_bf16(s.a + s.b * static_cast<float>(unif(rng)));
                std::memcpy(p + i * 2u, &h, 2);
            }
            break;
        case Fill::Mul1:
            for (uint64_t i = 0; i < n; ++i) {
                const uint32_t m = kExl3Mul1Const;
                std::memcpy(p + i * 4u, &m, 4);
            }
            break;
        case Fill::UniF16:
            for (uint64_t i = 0; i < n; ++i) {
                const uint16_t h = f32_to_f16(s.a * static_cast<float>(unif(rng)));
                std::memcpy(p + i * 2u, &h, 2);
            }
            break;
        case Fill::UniBF16:
            for (uint64_t i = 0; i < n; ++i) {
                const uint16_t h = f32_to_bf16(s.a * static_cast<float>(unif(rng)));
                std::memcpy(p + i * 2u, &h, 2);
            }
            break;
        case Fill::UniF32:
            for (uint64_t i = 0; i < n; ++i) {
                const float f = s.a * static_cast<float>(unif(rng));
                std::memcpy(p + i * 4u, &f, 4);
            }
            break;
        case Fill::Zero:
            break;
    }
    return out;
}

std::vector<uint8_t> slice_axis(const std::vector<uint8_t>& full, const std::vector<uint64_t>& shape, size_t es,
                                int axis, uint32_t tp, uint32_t r) {
    uint64_t outer = 1, inner = es;
    for (int i = 0; i < axis; ++i) outer *= shape[static_cast<size_t>(i)];
    for (size_t i = static_cast<size_t>(axis) + 1u; i < shape.size(); ++i) inner *= shape[i];
    const uint64_t mid = shape[static_cast<size_t>(axis)];
    const uint64_t part = mid / tp;
    std::vector<uint8_t> out(static_cast<size_t>(outer * part * inner));
    for (uint64_t o = 0; o < outer; ++o) {
        std::memcpy(out.data() + o * part * inner, full.data() + o * mid * inner + uint64_t(r) * part * inner,
                    static_cast<size_t>(part * inner));
    }
    return out;
}

bool owned(const Spec& s, uint32_t tp, uint32_t rank) {
    if (tp <= 1u || s.owner < 0) return true;
    const int per = s.owner_groups / static_cast<int>(tp);
    return per > 0 && s.owner / per == static_cast<int>(rank);
}

bool write_bundle(const fs::path& path, const std::vector<Spec>& specs, uint32_t tp, uint32_t rank,
                  const std::string& json) {
    struct Planned {
        size_t                idx = 0;
        std::vector<uint64_t> shape;
        uint64_t              off = 0;
        uint64_t              bytes = 0;
    };
    std::vector<Planned> plan;
    uint64_t cur = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const Spec& s = specs[i];
        if (!owned(s, tp, rank)) continue;
        Planned pl;
        pl.idx = i;
        pl.shape = s.shape;
        if (tp > 1u && s.axis >= 0) pl.shape[static_cast<size_t>(s.axis)] /= tp;
        pl.bytes = numel(pl.shape) * dt_size(s.dt);
        pl.off = align_up(cur, kTensorAlign);
        cur = pl.off + pl.bytes;
        plan.push_back(std::move(pl));
    }
    const uint64_t table_bytes = uint64_t(plan.size()) * kTensorDescBytes;
    const uint64_t json_off    = kHeaderBytes + table_bytes;
    const uint64_t data_off    = align_up(json_off + json.size(), kPageAlign);
    const uint64_t data_bytes  = align_up(cur, kPageAlign);
    const uint64_t total       = data_off + data_bytes;

    StatorHeader h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, kStatorMagic, sizeof(kStatorMagic));
    h.format_version   = kFormatVersionV2;
    h.header_size      = static_cast<uint32_t>(kHeaderBytes);
    h.model_family     = static_cast<uint16_t>(ModelFamily::DeepSeekV41);
    h.num_tensors      = static_cast<uint32_t>(plan.size());
    h.tensor_desc_size = static_cast<uint32_t>(kTensorDescBytes);
    h.table_offset     = kHeaderBytes;
    h.table_bytes      = table_bytes;
    h.json_meta_offset = json_off;
    h.json_meta_bytes  = json.size();
    h.data_offset      = data_off;
    h.data_bytes       = data_bytes;
    h.total_file_bytes = total;
    for (uint32_t i = 0; i < 32; ++i) h.model_fp_blake3[i] = static_cast<uint8_t>(0xA5u ^ (i * 13u) ^ tp);
    h.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::DeepSeekV41HfJson);

    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(&h), sizeof(h));
        for (const Planned& pl : plan) {
            const Spec& s = specs[pl.idx];
            StatorTensorDesc d;
            std::memset(&d, 0, sizeof(d));
            std::memcpy(d.name, s.name.data(), std::min<size_t>(s.name.size(), kNameMax - 1u));
            d.dtype = static_cast<uint16_t>(s.dt);
            d.quant_kind = static_cast<uint16_t>(s.exl3_k2 > 0u ? QuantKind::EXL3_V3_MUL1 : QuantKind::None);
            d.group_size = s.exl3_k2;
            d.tensor_flags = s.name.rfind("mtp.", 0) == 0 ? static_cast<uint32_t>(kTensorMtpModule) : 0u;
            d.ndim = static_cast<uint8_t>(pl.shape.size());
            for (size_t k = 0; k < pl.shape.size() && k < 4u; ++k) d.shape[k] = pl.shape[k];
            d.data_offset = pl.off;
            d.byte_length = pl.bytes;
            d.scalar_scale = 1.0f;
            f.write(reinterpret_cast<const char*>(&d), sizeof(d));
        }
        f.write(json.data(), static_cast<std::streamsize>(json.size()));
        for (const Planned& pl : plan) {
            const Spec& s = specs[pl.idx];
            std::vector<uint8_t> full = gen_full(s);
            const std::vector<uint8_t> data =
                (tp > 1u && s.axis >= 0) ? slice_axis(full, s.shape, dt_size(s.dt), s.axis, tp, rank) : std::move(full);
            if (data.size() != pl.bytes) return false;
            f.seekp(static_cast<std::streamoff>(data_off + pl.off));
            f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        }
        if (data_off + cur < total) {
            f.seekp(static_cast<std::streamoff>(total - 1u));
            const char z = 0;
            f.write(&z, 1);
        }
        f.close();
        if (f.fail()) return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    return !ec;
}

std::string read_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s;
}

// Builds (or reuses) the tiny fixture. Base: tiny_tp1 + tiny_tp2_r{0,1}; engram variant: tiny_engram_tp1.
bool ensure_fixture(const fs::path& dir, bool engram) {
    const std::string stamp = std::string("dsv41-tiny-v3-enc-tap-") + (engram ? "engram-" : "base-") +
                              std::to_string(fnv1a(bundle_json(engram, 1, 0)));
    const fs::path stamp_file = dir / (engram ? "STAMP_engram" : "STAMP_base");
    std::vector<fs::path> files;
    if (engram) {
        files.push_back(dir / "tiny_engram_tp1.stator");
    } else {
        files.push_back(dir / "tiny_tp1.stator");
        files.push_back(dir / "tiny_tp2_r0.stator");
        files.push_back(dir / "tiny_tp2_r1.stator");
    }
    bool reuse = fs::exists(stamp_file) && read_text(stamp_file) == stamp;
    for (const auto& f : files) reuse = reuse && fs::exists(f);
    if (reuse) {
        std::printf("  [fixture] reusing %s (%s)\n", dir.string().c_str(), engram ? "engram" : "base");
        return true;
    }
    std::printf("  [fixture] writing tiny bundles under %s (%s)\n", dir.string().c_str(), engram ? "engram" : "base");
    const std::vector<Spec> specs = tiny_specs(engram);
    if (engram) {
        if (!write_bundle(files[0], specs, 1, 0, bundle_json(true, 1, 0))) return false;
    } else {
        if (!write_bundle(files[0], specs, 1, 0, bundle_json(false, 1, 0))) return false;
        if (!write_bundle(files[1], specs, 2, 0, bundle_json(false, 2, 0))) return false;
        if (!write_bundle(files[2], specs, 2, 1, bundle_json(false, 2, 1))) return false;
    }
    std::ofstream s(stamp_file, std::ios::trunc);
    s << stamp;
    return s.good();
}

// =====================================================================================================================
// 6. Engine
// =====================================================================================================================
EngineConfig engine_cfg(const fs::path& bundle, SpecMode m, bool graphs, const std::string& engram) {
    EngineConfig c;
    c.model_path = bundle.string();
    c.family = ModelFamily::DeepSeekV41;
    c.max_model_len = 2048;
    c.max_num_seqs = 1;
    c.prefill_chunk = 64;
    c.busy_chunk = 64;
    c.kv_budget_bytes = 4ULL << 30;
    c.kv_dtype = KVDtype::FP8_E4M3;
    c.strict_rows_exact = true;
    c.enable_cuda_graphs = graphs;
    c.enable_prefix_cache = false;
    c.spec.mode = m;
    c.spec.max_draft_k = 5;
    c.engram_path = engram;
    return c;
}

Status open_engine(const EngineConfig& c, std::unique_ptr<DeepSeekV41Engine>* e) {
    BundleInfo info;
    const Status s = peek_bundle_info(c.model_path, &info);
    if (!s.ok()) return s;
    return DeepSeekV41Engine::create(c, info, e);
}

bool same_logits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void test_ced_parity(const fs::path& bundle, const std::string& engram) {
    std::printf("[6a] CED == token-by-token (n = 40)\n");
    std::unique_ptr<DeepSeekV41Engine> e;
    CHECK_OK(open_engine(engine_cfg(bundle, SpecMode::Off, false, engram), &e));
    if (!e) return;
    const std::vector<int32_t> p = rand_prompt(11, 40);
    Dsv41DebugOptions oc;
    oc.ced_prefill = true;
    oc.new_tokens = 8;
    oc.keep_logits = true;
    Dsv41DebugOptions ot = oc;
    ot.token_by_token = true;
    Dsv41DebugResult rc, rt;
    CHECK_OK(e->debug_generate(p, oc, &rc));
    CHECK_OK(e->debug_generate(p, ot, &rt));
    CHECK(rc.tokens.size() == 8 && rc.tokens == rt.tokens && tokens_in_range(rc.tokens));
    CHECK(rc.first_logits.size() == kTinyVocab && same_logits(rc.first_logits, rt.first_logits));
    CHECK(all_finite(rc.first_logits));
    CHECK(rc.r0 == 0);

    std::printf("[6b] CED chunk invariance (n = 200, R_0 = 72)\n");
    const std::vector<int32_t> p2 = rand_prompt(12, 200);
    // 8 / 9 straddle plain_linear's GEMV (rows <= 8) / tiled-GEMM (rows > 8) switch: with strict_rows_exact the engine
    // must slice every plain_linear into <= 8-row calls so all chunkings are bit-identical (GB10 regression).
    const uint32_t chunks[5] = {64, 199, 1, 8, 9};
    std::vector<Dsv41DebugResult> rs(5);
    for (size_t i = 0; i < 5; ++i) {
        Dsv41DebugOptions o;
        o.ced_prefill = true;
        o.prefill_chunk = chunks[i];
        o.new_tokens = 6;
        o.keep_logits = true;
        CHECK_OK(e->debug_generate(p2, o, &rs[i]));
        CHECK(rs[i].r0 == 72);
        CHECK(rs[i].tokens.size() == 6 && tokens_in_range(rs[i].tokens) && all_finite(rs[i].first_logits));
    }
    for (size_t i = 1; i < 5; ++i) {
        if (!same_logits(rs[0].first_logits, rs[i].first_logits)) {
            std::fprintf(stderr, "  CED logits differ: chunk %u vs %u\n", chunks[0], chunks[i]);
        }
        CHECK(rs[0].tokens == rs[i].tokens);
        CHECK(same_logits(rs[0].first_logits, rs[i].first_logits));
    }
    // Wave 1: the non-CED full prefill clamps its decoder SWA window at R_0, so it (and token-by-token) == CED too.
    for (const bool tbt : {false, true}) {
        Dsv41DebugOptions o;
        o.ced_prefill = false;
        o.token_by_token = tbt;
        o.prefill_chunk = 64;
        o.new_tokens = 6;
        o.keep_logits = true;
        Dsv41DebugResult r;
        CHECK_OK(e->debug_generate(p2, o, &r));
        CHECK(r.r0 == 72 && r.tokens == rs[0].tokens && same_logits(rs[0].first_logits, r.first_logits));
    }
}

void test_spec_parity(const fs::path& bundle, const std::string& engram, bool all_modes) {
    std::printf("[6c] G1 spec parity (T = 0)\n");
    const std::vector<int32_t> pr = rand_prompt(13, 48);
    std::vector<int32_t> pat = rand_prompt(14, 16), rep;
    for (int i = 0; i < 6; ++i) rep.insert(rep.end(), pat.begin(), pat.end());

    struct Run {
        SpecMode    mode;
        bool        graphs;
        const char* name;
    };
    std::vector<Run> runs = {{SpecMode::Off, false, "off"}, {SpecMode::DSpark, false, "dspark"}};
    if (all_modes) {
        runs.push_back({SpecMode::SuffixOnly, false, "suffix"});
        runs.push_back({SpecMode::Off, true, "off+graphs"});
        runs.push_back({SpecMode::DSpark, true, "dspark+graphs"});
    }
    std::vector<int32_t> ref_r, ref_p;
    for (size_t i = 0; i < runs.size(); ++i) {
        std::unique_ptr<DeepSeekV41Engine> e;
        CHECK_OK(open_engine(engine_cfg(bundle, runs[i].mode, runs[i].graphs, engram), &e));
        if (!e) continue;
        // Random synthetic weights put the DSpark confidences near sigmoid(0) = 0.5: force the cut to 0 so every
        // eligible step drafts (exactness never depends on the cut).
        if (runs[i].mode == SpecMode::DSpark) CHECK_OK(e->set_runtime_ab_flags(true, true, 0.0f));
        Dsv41DebugOptions o;
        o.use_spec = true;
        o.new_tokens = 32;
        Dsv41DebugResult a, b;
        CHECK_OK(e->debug_generate(pr, o, &a));
        CHECK_OK(e->debug_generate(rep, o, &b));
        CHECK(a.tokens.size() == 32 && b.tokens.size() == 32 && tokens_in_range(a.tokens) && tokens_in_range(b.tokens));
        std::printf("  %-14s steps=%u drafted=%u accepted=%u (repetitive: steps=%u drafted=%u accepted=%u)\n",
                    runs[i].name, a.spec_steps, a.spec_drafted, a.spec_accepted, b.spec_steps, b.spec_drafted,
                    b.spec_accepted);
        if (i == 0) {
            ref_r = a.tokens;
            ref_p = b.tokens;
        } else {
            if (a.tokens != ref_r || b.tokens != ref_p) std::fprintf(stderr, "  G1 mismatch for %s\n", runs[i].name);
            CHECK(a.tokens == ref_r);
            CHECK(b.tokens == ref_p);
        }
        CHECK(b.spec_accepted <= b.spec_drafted && a.spec_accepted <= a.spec_drafted);
        if (runs[i].mode == SpecMode::SuffixOnly) CHECK(b.spec_drafted > 0);
        if (runs[i].mode == SpecMode::DSpark) {
            CHECK(a.spec_steps > 0 && b.spec_steps > 0);
            CHECK(e->report().dspark_on);
        }
        if (runs[i].mode == SpecMode::Off) CHECK(a.spec_drafted == 0 && b.spec_drafted == 0);
    }
}

// review-engine C1 regression: a DSpark draft block (R = 5) must use its own grouped-attention permutations, never the
// ones the previous TARGET pass left in the per-pass metadata. The tiny model has G = 2 groups at TP = 1 (non-direct
// path), so before the fix the drafts below changed with the prior pass's row count (CED replay R = 127, verify R = 6).
void test_dspark_probe(const fs::path& bundle) {
    std::printf("[6c'] DSpark draft invariance to the prior target pass's row count (C1)\n");
    std::unique_ptr<DeepSeekV41Engine> e;
    CHECK_OK(open_engine(engine_cfg(bundle, SpecMode::DSpark, false, ""), &e));
    if (!e) return;
    CHECK(e->config().local_groups() > 1u);
    const uint32_t prompt_lens[2] = {40, 200};  // n > 128 exercises the CED replay pass (R = 127) first
    const uint32_t priors[4] = {0, 6, 127, 2};
    for (const uint32_t n : prompt_lens) {
        const std::vector<int32_t> p = rand_prompt(31 + n, n);
        std::vector<int32_t> ref_d;
        std::vector<float>   ref_c;
        for (size_t i = 0; i < 4; ++i) {
            std::vector<int32_t> d;
            std::vector<float>   c;
            CHECK_OK(e->debug_dspark_probe(p, priors[i], &d, &c));
            CHECK(d.size() == 5u && c.size() == 5u && tokens_in_range(d) && all_finite(c));
            if (i == 0) {
                ref_d = d;
                ref_c = c;
                continue;
            }
            const bool same_d = d == ref_d;
            const bool same_c = c.size() == ref_c.size() && !c.empty() &&
                                std::memcmp(c.data(), ref_c.data(), c.size() * sizeof(float)) == 0;
            if (!same_d || !same_c) {
                std::fprintf(stderr, "  DSpark draft depends on prior target rows (n = %u, prior R = %u)\n", n,
                             priors[i]);
            }
            CHECK(same_d && same_c);
        }
    }
}

void test_serving(const fs::path& bundle) {
    std::printf("[6d] serving API smoke\n");
    std::unique_ptr<DeepSeekV41Engine> e;
    CHECK_OK(open_engine(engine_cfg(bundle, SpecMode::Off, false, ""), &e));
    if (!e) return;
    const std::vector<int32_t> p = rand_prompt(11, 40);
    Dsv41DebugOptions o;
    o.new_tokens = 6;
    Dsv41DebugResult ref;
    CHECK_OK(e->debug_generate(p, o, &ref));
    CHECK_OK(e->start());
    CHECK(e->is_ready());

    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    FinishReason fr = FinishReason::None;
    std::vector<int32_t> got;
    TokenCallback cb = [&](const TokenStreamEvent& ev) {
        std::lock_guard<std::mutex> lk(mu);
        got.insert(got.end(), ev.token_ids.begin(), ev.token_ids.end());
        if (ev.finish_reason != FinishReason::None) {
            fr = ev.finish_reason;
            done = true;
        }
        cv.notify_all();
    };
    GenerationRequest req;
    req.request_id = 1;
    req.prompt_tokens = p;
    req.sampling.temperature = 0.0f;
    req.sampling.max_tokens = 6;
    req.sampling.ignore_eos = true;
    CHECK_OK(e->submit(std::move(req), cb));
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::seconds(120), [&] { return done; });
        CHECK(done && fr == FinishReason::Length);
        CHECK(got == ref.tokens);
    }
    PromptLogprobsResult lp;
    CHECK_OK(e->eval_prompt_logprobs(p, 3, &lp));
    CHECK(lp.prompt_token_ids.size() == p.size() && lp.rows.size() == p.size());
    const PrometheusSnapshot ms = e->metrics_snapshot();
    CHECK(ms.generation_tokens_total >= 6 && ms.prompt_tokens_total >= p.size());
    CHECK(!e->slots_status().empty());
    const ServerInfo si = e->server_info();
    CHECK(si.model_family == "deepseek_v41" && si.tp_size == 1 && si.max_model_len == 2048);
    CHECK(e->config().num_layers == 6);
    e->stop();
    CHECK(!e->is_ready());
}

// 0 = ran, 77 = skipped (no loopback collective in this build).
// Greedy TP = 2 loopback pair: 12 tokens (+ the first decode row's full logits) on rank 0. `strict` = strict_rows_exact
// (false activates the Wave 2B BF16 MoE all-gather unless STATOR_NO_DS41_BF16_MOE_AG=1 is set when the pair is created).
int tp2_pair_ex(const fs::path& dir, SpecMode m, uint16_t port, bool strict, Dsv41DebugResult* res) {
    EngineConfig c0 = engine_cfg(dir / "tiny_tp2_r0.stator", m, false, "");
    EngineConfig c1 = engine_cfg(dir / "tiny_tp2_r1.stator", m, false, "");
    for (EngineConfig* c : {&c0, &c1}) {
        c->tp_size = 2;
        c->tp_loopback = true;
        c->tp_master_addr = "127.0.0.1";
        c->tp_master_port = port;
        c->strict_rows_exact = strict;
    }
    c0.tp_rank = 0;
    c1.tp_rank = 1;
    std::unique_ptr<DeepSeekV41Engine> e0, e1;
    Status s1;
    std::thread t([&] { s1 = open_engine(c1, &e1); });
    const Status s0 = open_engine(c0, &e0);
    t.join();
    if (s0.code == ErrorCode::Unsupported || s1.code == ErrorCode::Unsupported) {
        std::printf("  SKIP: TP=2 loopback unsupported in this build (%s)\n",
                    (s0.code == ErrorCode::Unsupported ? s0 : s1).message.c_str());
        e0.reset();
        e1.reset();
        return 77;
    }
    CHECK_OK(s0);
    CHECK_OK(s1);
    if (e0 && e1) {
        CHECK_OK(e1->start());
        // Rank 0's spec knobs (cut override) travel to rank 1 inside the Debug / Decode commands.
        if (m == SpecMode::DSpark) CHECK_OK(e0->set_runtime_ab_flags(true, true, 0.0f));
        Dsv41DebugOptions o;
        o.use_spec = true;
        o.new_tokens = 12;
        o.keep_logits = true;
        Dsv41DebugResult r;
        CHECK_OK(e0->debug_generate(rand_prompt(21, 40), o, &r));
        CHECK(r.tokens.size() == 12 && tokens_in_range(r.tokens) && all_finite(r.first_logits));
        *res = r;
        CHECK(e0->server_info().tp_size == 2);
    }
    e0.reset();  // rank 0 first: its destructor sends Shutdown to the follower
    e1.reset();
    return 0;
}

int tp2_pair(const fs::path& dir, SpecMode m, uint16_t port, std::vector<int32_t>* toks) {
    Dsv41DebugResult r;
    const int rc = tp2_pair_ex(dir, m, port, true, &r);
    *toks = r.tokens;
    return rc;
}

// Sets (value != nullptr) or unsets an environment variable for the scope (engines read rollback flags at create()).
struct ScopedEnv {
    std::string name;
    bool        had = false;
    std::string old;
    ScopedEnv(const char* n, const char* value) : name(n) {
        if (const char* o = std::getenv(n); o != nullptr) {
            had = true;
            old = o;
        }
        if (value != nullptr) {
            ::setenv(n, value, 1);
        } else {
            ::unsetenv(n);
        }
    }
    ~ScopedEnv() {
        if (had) {
            ::setenv(name.c_str(), old.c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

// Cosine similarity of two logit rows (double accumulation).
double logit_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return -2.0;
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += double(a[i]) * double(b[i]);
        aa += double(a[i]) * double(a[i]);
        bb += double(b[i]) * double(b[i]);
    }
    return (aa > 0.0 && bb > 0.0) ? ab / std::sqrt(aa * bb) : -2.0;
}

// =====================================================================================================================
// 8. Wave 2B / 2C
// =====================================================================================================================
// Runs the TP = 1 probes of one engine configuration (grouped wo_a toggled by the caller's environment).
struct WoaRun {
    Dsv41DebugResult     strict40, strict200, dspark, loose200;
    std::vector<int32_t> drafts;
    std::vector<float>   confs;
};

void run_woa_probes(const fs::path& bundle, WoaRun* out) {
    std::unique_ptr<DeepSeekV41Engine> e;
    {
        CHECK_OK(open_engine(engine_cfg(bundle, SpecMode::DSpark, false, ""), &e));
        if (!e) return;
        CHECK(e->config().local_groups() > 1u);  // the fused grouped path needs Gl > 1
        CHECK_OK(e->set_runtime_ab_flags(true, true, 0.0f));
        Dsv41DebugOptions o;
        o.new_tokens = 8;
        o.keep_logits = true;
        CHECK_OK(e->debug_generate(rand_prompt(801, 40), o, &out->strict40));    // R = 1 decode, CED n <= 128
        o.prefill_chunk = 64;
        CHECK_OK(e->debug_generate(rand_prompt(802, 200), o, &out->strict200));  // strict multi-row prefill + replay
        Dsv41DebugOptions sp;
        sp.use_spec = true;
        sp.new_tokens = 24;
        CHECK_OK(e->debug_generate(rand_prompt(803, 48), sp, &out->dspark));    // ds_draft R = 5 + R <= 6 verify
        CHECK_OK(e->debug_dspark_probe(rand_prompt(804, 160), 0, &out->drafts, &out->confs));
        e.reset();
    }
    EngineConfig loose = engine_cfg(bundle, SpecMode::Off, false, "");
    loose.strict_rows_exact = false;  // non-strict prefill: MMA / fused prefill paths
    CHECK_OK(open_engine(loose, &e));
    if (!e) return;
    Dsv41DebugOptions o;
    o.new_tokens = 8;
    o.keep_logits = true;
    o.prefill_chunk = 64;
    CHECK_OK(e->debug_generate(rand_prompt(802, 200), o, &out->loose200));
}

void test_grouped_woa(const fs::path& bundle) {
    std::printf("[8a] Wave 2C fused grouped wo_a == per-group fallback (TP=1, Gl = 2)\n");
    WoaRun on, off;
    {
        const ScopedEnv env("STATOR_NO_DS41_GROUPED_WOA", nullptr);
        run_woa_probes(bundle, &on);
    }
    {
        const ScopedEnv env("STATOR_NO_DS41_GROUPED_WOA", "1");
        run_woa_probes(bundle, &off);
    }
    // Rows-exact paths: 0-bit identical tokens AND logits.
    CHECK(!on.strict40.tokens.empty() && on.strict40.tokens == off.strict40.tokens);
    CHECK(same_logits(on.strict40.first_logits, off.strict40.first_logits));
    CHECK(!on.strict200.tokens.empty() && on.strict200.tokens == off.strict200.tokens);
    CHECK(same_logits(on.strict200.first_logits, off.strict200.first_logits));
    // DSpark: draft block (R = 5) + verify (R <= 6) bit-identical, incl. the raw confidences.
    CHECK(!on.dspark.tokens.empty() && on.dspark.tokens == off.dspark.tokens);
    CHECK(on.dspark.spec_drafted == off.dspark.spec_drafted && on.dspark.spec_accepted == off.dspark.spec_accepted);
    CHECK(on.drafts.size() == 5u && on.drafts == off.drafts);
    CHECK(on.confs.size() == off.confs.size() && !on.confs.empty() &&
          std::memcmp(on.confs.data(), off.confs.data(), on.confs.size() * sizeof(float)) == 0);
    // Non-strict prefill (n = 200): identical tokens; logits identical or within MMA re-association noise.
    CHECK(!on.loose200.tokens.empty() && on.loose200.tokens == off.loose200.tokens);
    const double cs = logit_cosine(on.loose200.first_logits, off.loose200.first_logits);
    std::printf("  non-strict n=200: bitwise=%d cosine=%.9f\n",
                same_logits(on.loose200.first_logits, off.loose200.first_logits) ? 1 : 0, cs);
    CHECK(cs > 0.99999);
}

void test_bf16_moe_ag(const fs::path& dir) {
    std::printf("[8b] Wave 2B BF16 MoE all-gather (TP=2 loopback)\n");
    Dsv41DebugResult off_b, dsp_b, off_f, strict_a, strict_b;
    {
        const ScopedEnv env("STATOR_NO_DS41_BF16_MOE_AG", nullptr);
        // strict_rows_exact = false => bf16_moe_ag ACTIVE on both ranks (backbone + mtp.0..2 MoE gathers).
        if (tp2_pair_ex(dir, SpecMode::Off, 29881, false, &off_b) == 77) return;
        if (tp2_pair_ex(dir, SpecMode::DSpark, 29882, false, &dsp_b) == 77) return;
        // strict_rows_exact = true never activates it: bitwise equal to the explicit rollback below.
        if (tp2_pair_ex(dir, SpecMode::Off, 29883, true, &strict_a) == 77) return;
    }
    {
        const ScopedEnv env("STATOR_NO_DS41_BF16_MOE_AG", "1");
        if (tp2_pair_ex(dir, SpecMode::Off, 29884, false, &off_f) == 77) return;
        if (tp2_pair_ex(dir, SpecMode::Off, 29885, true, &strict_b) == 77) return;
    }
    // G1 with the BF16 gather active: spec on == spec off, 0-bit tokens.
    CHECK(!off_b.tokens.empty() && off_b.tokens == dsp_b.tokens);
    // BF16 vs F32 partials: close logits, mostly-agreeing greedy tokens (BF16 rounding of the partials may flip a
    // near-tie later in the sequence on random synthetic weights; the first token must agree).
    const double cs = logit_cosine(off_b.first_logits, off_f.first_logits);
    uint32_t agree = 0;
    for (size_t i = 0; i < std::min(off_b.tokens.size(), off_f.tokens.size()); ++i) {
        if (off_b.tokens[i] != off_f.tokens[i]) break;
        ++agree;
    }
    std::printf("  bf16 vs f32 partials: cosine=%.7f agreeing prefix=%u/12\n", cs, agree);
    CHECK(cs > 0.999);
    CHECK(agree >= 1u);
    // strict_rows_exact keeps F32 partials regardless of the rollback flag (bit-identical). NOTE: TP = 2 is not
    // bit-identical to TP = 1 by contract (row-split w2 / wo_b partial sums re-associate), so the invariant asserted is
    // flag-independence of the strict path.
    CHECK(!strict_a.tokens.empty() && strict_a.tokens == strict_b.tokens);
    CHECK(same_logits(strict_a.first_logits, strict_b.first_logits));
}

void test_tp2(const fs::path& dir) {
    std::printf("[6e] TP=2 loopback lockstep\n");
    std::vector<int32_t> off, dsp;
    if (tp2_pair(dir, SpecMode::Off, 29871, &off) == 77) return;
    if (tp2_pair(dir, SpecMode::DSpark, 29872, &dsp) == 77) return;
    CHECK(!off.empty() && off == dsp);
}

// =====================================================================================================================
// 7. Wave 1 regressions / properties
// =====================================================================================================================
// CED tap poisoning (CRITICAL): DSpark tap slot 0 of the fixture lies in the ENCODER (layer 1 < E = 3). CED prefill +
// ds_draft must give 0-bit-identical (drafts, confidences) to the CED-equivalent full prefill (+ token-by-token) for
// prompts longer than 128 (the replay tail [R_0, n - 1) never visits layers < E) under several chunkings.
void test_ced_dspark_taps(const fs::path& bundle) {
    std::printf("[7a] CED + DSpark encoder-tap property (n > 128)\n");
    std::unique_ptr<DeepSeekV41Engine> e;
    CHECK_OK(open_engine(engine_cfg(bundle, SpecMode::DSpark, false, ""), &e));
    if (!e) return;
    CHECK(e->config().dspark_target_layer_ids[0] < e->config().num_encoder_layers);
    const uint32_t lens[4] = {129, 160, 200, 300};
    for (const uint32_t n : lens) {
        const std::vector<int32_t> p = rand_prompt(500 + n, n);
        Dsv41DebugOptions full;
        full.ced_prefill = false;
        full.prefill_chunk = 64;
        std::vector<int32_t> ref_d;
        std::vector<float> ref_c;
        CHECK_OK(e->debug_dspark_probe(p, full, 0, &ref_d, &ref_c));
        CHECK(ref_d.size() == 5u && tokens_in_range(ref_d) && all_finite(ref_c));
        std::vector<Dsv41DebugOptions> variants;
        for (const uint32_t ch : {64u, 199u, 37u, 9u}) {
            Dsv41DebugOptions o;
            o.ced_prefill = true;
            o.prefill_chunk = ch;
            variants.push_back(o);
        }
        if (n == 129u) {
            Dsv41DebugOptions t;
            t.token_by_token = true;
            variants.push_back(t);
        }
        for (const Dsv41DebugOptions& o : variants) {
            std::vector<int32_t> d;
            std::vector<float> c;
            CHECK_OK(e->debug_dspark_probe(p, o, 0, &d, &c));
            const bool same = d == ref_d && c.size() == ref_c.size() && !c.empty() &&
                              std::memcmp(c.data(), ref_c.data(), c.size() * sizeof(float)) == 0;
            if (!same) {
                std::fprintf(stderr, "  DSpark drafts after CED (chunk %u, tbt %d) != full prefill (n = %u)\n",
                             o.prefill_chunk, o.token_by_token ? 1 : 0, n);
            }
            CHECK(same);
        }
    }
}

// On-demand compressed-KV pools: growth preserves every existing row and respects max_model_len.
void test_kv_growth() {
    std::printf("[7b] Dsv41KvState::ensure_capacity growth + data preservation\n");
    Dsv41Config c;
    CHECK_OK(parse_dsv41_config_json(bundle_json(false, 1, 0), &c));
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> st;
    if (!CudaDevice::create(&dev).ok() || !dev || !CudaStream::create(*dev, &st).ok() || !st) {
        CHECK(false);
        return;
    }
    const uint32_t max_len = 1u << 18;
    std::unique_ptr<Dsv41KvState> kv;
    CHECK_OK(Dsv41KvState::create(*dev, *st, c, max_len, true, &kv));
    if (!kv) return;
    CHECK(kv->capacity() == 65536u && kv->max_len() == max_len);
    CHECK(kv->pool_bytes() == dsv41_pool_bytes(c, 65536u));
    const uint32_t rows0 = kv->comp_rows(0);
    std::vector<uint8_t> pat(size_t(rows0) * kKvRecordBytes), ipat(size_t(rows0) * kIndexHeadDim * 2u);
    std::mt19937_64 rng(4242);
    for (auto& b : pat) b = static_cast<uint8_t>(rng());
    for (auto& b : ipat) b = static_cast<uint8_t>(rng());
    CHECK_OK(st->copy_h2d_async(kv->comp_pool(0), pat.data(), pat.size()));
    CHECK_OK(st->copy_h2d_async(kv->ikeys(0), ipat.data(), ipat.size()));
    CHECK_OK(st->synchronize());
    std::vector<uint8_t> back(pat.size()), iback(ipat.size());
    auto intact = [&]() {
        bool ok = st->copy_d2h_async(back.data(), kv->comp_pool(0), back.size()).ok() &&
                  st->copy_d2h_async(iback.data(), kv->ikeys(0), iback.size()).ok() && st->synchronize().ok();
        return ok && back == pat && iback == ipat;
    };
    bool re = true;
    CHECK_OK(kv->ensure_capacity(*dev, *st, 60000u, &re));
    CHECK(!re && kv->capacity() == 65536u);

    // Explicit --kv-budget-gb headroom: growth needing more than `max_extra_bytes` fails with OutOfMemory BEFORE the
    // live state is touched (exact boundary: delta - 1 refused, delta accepted further below).
    const uint64_t delta = dsv41_pool_bytes(c, 131072u) - dsv41_pool_bytes(c, 65536u);
    const Status capped = kv->ensure_capacity(*dev, *st, 70000u, &re, delta - 1u);
    CHECK(!capped.ok() && capped.code == ErrorCode::OutOfMemory && !re);
    CHECK(capped.message.find("--kv-budget-gb") != std::string::npos);
    CHECK(kv->capacity() == 65536u && kv->comp_rows(0) == rows0 && kv->pool_bytes() == dsv41_pool_bytes(c, 65536u));
    CHECK(intact());

    // Two-phase growth (TP = 2 consensus): prepare + abort leaves everything untouched; prepare + commit grows.
    Dsv41PoolGrowth g;
    CHECK_OK(kv->prepare_growth(*dev, *st, 70000u, UINT64_MAX, &g));
    CHECK(g.cap == 131072u && g.delta == delta && kv->capacity() == 65536u);
    kv->abort_growth(*st, &g);
    CHECK(g.cap == 0u && kv->capacity() == 65536u && intact());
    CHECK_OK(kv->prepare_growth(*dev, *st, 1000u, UINT64_MAX, &g));
    CHECK(g.cap == 0u);  // nothing needed

    CHECK_OK(kv->ensure_capacity(*dev, *st, 70000u, &re, delta));
    CHECK(re && kv->capacity() == 131072u && kv->comp_rows(0) > rows0);
    CHECK(kv->pool_bytes() == dsv41_pool_bytes(c, 131072u));
    CHECK(intact());  // every existing row preserved
    CHECK_OK(kv->ensure_capacity(*dev, *st, max_len, &re));
    CHECK(re && kv->capacity() == max_len && intact());
    CHECK_OK(kv->ensure_capacity(*dev, *st, max_len, &re));
    CHECK(!re);
    const Status over = kv->ensure_capacity(*dev, *st, max_len + 1u, &re);
    CHECK(!over.ok() && over.code == ErrorCode::ContextOverflow && !re && kv->capacity() == max_len);
    CHECK(kv->stash_enc_tap(0).valid() && kv->stash_enc_tap(2).valid() && !kv->stash_enc_tap(3).valid());
}

struct ReqOut {
    std::vector<int32_t> toks;
    bool                 done = false;
    FinishReason         fr = FinishReason::None;
};

// Runs `prompts` through Engine::submit (T = 0, ignore_eos, max_tokens each): concurrently (all submitted at once) or
// serially (one request at a time).
std::vector<std::vector<int32_t>> run_requests(Engine& e, const std::vector<std::vector<int32_t>>& prompts,
                                               uint32_t max_tokens, bool concurrent) {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<ReqOut> outs(prompts.size());
    auto wait_for = [&](size_t i) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::seconds(300), [&] { return outs[i].done; });
    };
    for (size_t i = 0; i < prompts.size(); ++i) {
        GenerationRequest req;
        req.request_id = 100u + i;
        req.prompt_tokens = prompts[i];
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = max_tokens;
        req.sampling.ignore_eos = true;
        TokenCallback cb = [&mu, &cv, &outs, i](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(mu);
            outs[i].toks.insert(outs[i].toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                outs[i].fr = ev.finish_reason;
                outs[i].done = true;
            }
            cv.notify_all();
        };
        CHECK_OK(e.submit(std::move(req), cb));
        if (!concurrent) wait_for(i);
    }
    for (size_t i = 0; i < prompts.size(); ++i) wait_for(i);
    std::vector<std::vector<int32_t>> r;
    for (size_t i = 0; i < outs.size(); ++i) {
        CHECK(outs[i].done && outs[i].fr == FinishReason::Length);
        r.push_back(outs[i].toks);
    }
    return r;
}

std::vector<std::vector<int32_t>> batch_prompts(uint32_t B) {
    const uint32_t lens[4] = {40, 23, 57, 31};
    std::vector<std::vector<int32_t>> p;
    for (uint32_t i = 0; i < B; ++i) p.push_back(rand_prompt(700 + i, lens[i]));
    return p;
}

// Batched multi-stream decode (B = 2, 4): every request's tokens are 0-bit identical to isolated serial execution.
void test_batched_decode(const fs::path& bundle, SpecMode m) {
    std::printf("[7c] batched decode == serial (%s)\n", m == SpecMode::DSpark ? "dspark" : "off");
    EngineConfig c = engine_cfg(bundle, m, false, "");
    c.max_num_seqs = 4;
    std::unique_ptr<DeepSeekV41Engine> e;
    CHECK_OK(open_engine(c, &e));
    if (!e) return;
    CHECK(e->report().slots >= 4u && e->report().batch_decode_on);
    if (m == SpecMode::DSpark) CHECK_OK(e->set_runtime_ab_flags(true, true, 0.0f));
    CHECK_OK(e->start());
    for (const uint32_t B : {2u, 4u}) {
        const auto prompts = batch_prompts(B);
        const auto serial = run_requests(*e, prompts, 16, false);
        const uint64_t before = e->report().batched_steps;
        const auto conc = run_requests(*e, prompts, 16, true);
        const uint64_t batched = e->report().batched_steps - before;
        std::printf("  B=%u batched_steps=%llu\n", B, static_cast<unsigned long long>(batched));
        CHECK(batched > 0u);
        for (uint32_t i = 0; i < B; ++i) {
            if (serial[i] != conc[i]) std::fprintf(stderr, "  batched decode mismatch: B=%u request %u\n", B, i);
            CHECK(serial[i].size() == 16u && serial[i] == conc[i]);
        }
    }
    e->stop();
}

// Wave 7: captured B = 2..4 decode passes. Tokens are 0-bit identical to isolated serial decode and to the eager
// batched rollback (STATOR_NO_DSV41_W7_BATCH_DEC=1); repeated batch shapes really run as graphs.
void test_w7_batch_graphs(const fs::path& bundle, SpecMode m) {
    std::printf("[7e] Wave 7 batched decode graphs == serial == eager (%s)\n", m == SpecMode::DSpark ? "dspark" : "off");
    std::vector<std::vector<std::vector<int32_t>>> tokens[2];
    for (const bool rollback : {false, true}) {
        const ScopedEnv env("STATOR_NO_DSV41_W7_BATCH_DEC", rollback ? "1" : nullptr);
        EngineConfig c = engine_cfg(bundle, m, true, "");
        c.max_num_seqs = 4;
        std::unique_ptr<DeepSeekV41Engine> e;
        CHECK_OK(open_engine(c, &e));
        if (!e) return;
        CHECK(e->report().slots >= 4u && e->report().batch_graphs_on == !rollback);
        if (m == SpecMode::DSpark) CHECK_OK(e->set_runtime_ab_flags(true, true, 0.0f));
        CHECK_OK(e->start());
        for (const uint32_t B : {2u, 3u, 4u}) {
            const auto prompts = batch_prompts(B);
            const auto serial = run_requests(*e, prompts, 24, false);
            const Dsv41EngineReport r0 = e->report();
            const auto conc = run_requests(*e, prompts, 24, true);
            const Dsv41EngineReport r1 = e->report();
            std::printf("  B=%u rollback=%d batched_steps=%llu graph_steps=%llu\n", B, rollback ? 1 : 0,
                        static_cast<unsigned long long>(r1.batched_steps - r0.batched_steps),
                        static_cast<unsigned long long>(r1.batched_graph_steps - r0.batched_graph_steps));
            CHECK(r1.batched_steps > r0.batched_steps);
            // Spec off: every full batch has the same shape, so all but its first sighting replay a graph.
            if (rollback) {
                CHECK(r1.batched_graph_steps == 0u);
            } else if (m == SpecMode::Off) {
                CHECK(r1.batched_graph_steps > r0.batched_graph_steps);
            }
            for (uint32_t i = 0; i < B; ++i) CHECK(serial[i].size() == 24u && serial[i] == conc[i]);
            tokens[rollback ? 1 : 0].push_back(conc);
        }
        e->stop();
    }
    CHECK(tokens[0] == tokens[1]);
}

// Wave 7 prefill paths end to end (n = 200, 64-row chunks). Sliced mHC: 0-bit identical logits on strict and non-strict
// prefill. Tensor-core router: off under strict_rows_exact; otherwise the same tokens up to GEMM re-association noise.
void test_w7_prefill(const fs::path& bundle) {
    std::printf("[8c] Wave 7 prefill: sliced mHC (0-bit) and tensor-core router\n");
    const auto run = [&](bool strict, const char* no_mhc, const char* no_tc, Dsv41DebugResult* out) {
        const ScopedEnv e1("STATOR_NO_DSV41_W7_MHC_L2", no_mhc);
        const ScopedEnv e2("STATOR_NO_DSV41_W7_TC_ROUTER", no_tc);
        EngineConfig c = engine_cfg(bundle, SpecMode::Off, false, "");
        c.strict_rows_exact = strict;
        std::unique_ptr<DeepSeekV41Engine> e;
        CHECK_OK(open_engine(c, &e));
        if (!e) return;
        CHECK(e->report().mhc_l2_on == (no_mhc == nullptr));
        CHECK(e->report().tc_router_on == (!strict && no_tc == nullptr));
        Dsv41DebugOptions o;
        o.new_tokens = 8;
        o.keep_logits = true;
        o.prefill_chunk = 64;
        CHECK_OK(e->debug_generate(rand_prompt(805, 200), o, out));
    };
    for (const bool strict : {true, false}) {
        Dsv41DebugResult on, off;
        run(strict, nullptr, "1", &on);
        run(strict, "1", "1", &off);
        CHECK(!on.tokens.empty() && on.tokens == off.tokens);
        CHECK(same_logits(on.first_logits, off.first_logits));
    }
    Dsv41DebugResult tc, simt;
    run(false, nullptr, nullptr, &tc);
    run(false, nullptr, "1", &simt);
    const double cs = logit_cosine(tc.first_logits, simt.first_logits);
    std::printf("  tensor-core router vs FP32 router: cosine=%.9f\n", cs);
    CHECK(!tc.tokens.empty() && cs > 0.9999);
}

// Same on a TP = 2 loopback pair (DecodeBatch lockstep command).
void test_batched_decode_tp2(const fs::path& dir, SpecMode m, uint16_t port) {
    std::printf("[7d] TP=2 batched decode == serial (%s)\n", m == SpecMode::DSpark ? "dspark" : "off");
    EngineConfig c0 = engine_cfg(dir / "tiny_tp2_r0.stator", m, false, "");
    EngineConfig c1 = engine_cfg(dir / "tiny_tp2_r1.stator", m, false, "");
    for (EngineConfig* c : {&c0, &c1}) {
        c->tp_size = 2;
        c->tp_loopback = true;
        c->tp_master_addr = "127.0.0.1";
        c->tp_master_port = port;
        c->max_num_seqs = 4;
    }
    c0.tp_rank = 0;
    c1.tp_rank = 1;
    std::unique_ptr<DeepSeekV41Engine> e0, e1;
    Status s1;
    std::thread t([&] { s1 = open_engine(c1, &e1); });
    const Status s0 = open_engine(c0, &e0);
    t.join();
    if (s0.code == ErrorCode::Unsupported || s1.code == ErrorCode::Unsupported) {
        std::printf("  SKIP: TP=2 loopback unsupported in this build\n");
        return;
    }
    CHECK_OK(s0);
    CHECK_OK(s1);
    if (e0 && e1) {
        CHECK_OK(e1->start());
        if (m == SpecMode::DSpark) CHECK_OK(e0->set_runtime_ab_flags(true, true, 0.0f));
        CHECK_OK(e0->start());
        for (const uint32_t B : {2u, 4u}) {
            const auto prompts = batch_prompts(B);
            const auto serial = run_requests(*e0, prompts, 12, false);
            const uint64_t before = e0->report().batched_steps;
            const auto conc = run_requests(*e0, prompts, 12, true);
            CHECK(e0->report().batched_steps > before);
            for (uint32_t i = 0; i < B; ++i) CHECK(serial[i].size() == 12u && serial[i] == conc[i]);
        }
        CHECK(e1->is_ready());
        e0->stop();  // sends Shutdown to the follower
    }
    e0.reset();
    e1.reset();
}

int run_real_bundle() {
    std::printf("[gpu] real-bundle variant\n");
    const char* b = std::getenv("STATOR_DSV41_BUNDLE");
    if (b == nullptr || !fs::exists(b)) {
        std::printf("SKIP: STATOR_DSV41_BUNDLE not set / missing\n");
        return 0;
    }
    const char* eg = std::getenv("STATOR_DSV41_ENGRAM");
    EngineConfig c = engine_cfg(b, SpecMode::Off, false, eg != nullptr ? std::string(eg) : std::string());
    c.max_model_len = 4096;
    c.kv_budget_bytes = 8ULL << 30;
    std::unique_ptr<DeepSeekV41Engine> e;
    CHECK_OK(open_engine(c, &e));
    if (!e) return 0;
    Dsv41DebugOptions o;
    o.new_tokens = 4;
    Dsv41DebugResult r;
    CHECK_OK(e->debug_generate({0, 100, 200, 300, 400}, o, &r));
    const uint32_t V = e->config().vocab_size;
    bool ok = r.tokens.size() == 4;
    for (const int32_t t : r.tokens) ok = ok && t >= 0 && static_cast<uint32_t>(t) < V;
    CHECK(ok);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    // Both TP = 2 loopback ranks run in THIS process on ONE GPU: a rank's RoCE collective kernel spins on the device
    // until its peer posts the same sequence. With CUDA lazy module loading (default LAZY), the peer's FIRST launch of a
    // not-yet-loaded kernel can block behind that spinning kernel, and the pair deadlocks into the 60 s op timeout.
    // Load every module eagerly (must be set before the first CUDA call; an explicit user setting wins).
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    bool gpu_mode = false;
    for (int i = 1; i < argc; ++i) gpu_mode = gpu_mode || std::strcmp(argv[i], "--gpu") == 0;

    const fs::path fixture_dir = fs::current_path() / "dsv41_test_fixture";
    std::error_code ec;
    fs::create_directories(fixture_dir, ec);

    // ---- host sections (always) ----
    test_config(fixture_dir);
    test_ced();
    test_engram_pure();
    test_engram_store(fixture_dir);
    test_kv_cursor();
    test_plan_slots();

    std::unique_ptr<CudaDevice> dev;
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0) {
        std::printf("SKIP: no CUDA device (GPU sections)\n");
        std::printf("test_dsv41_forward: %d checks, %d failed\n", g_checks, g_fail);
        return g_fail != 0 ? 1 : 0;
    }
    dev.reset();

    if (gpu_mode) {
        run_real_bundle();
    } else {
        std::printf("[5] tiny fixture\n");
        const bool fx = ensure_fixture(fixture_dir, false);
        CHECK(fx);
        if (fx) {
            const fs::path tp1 = fixture_dir / "tiny_tp1.stator";
            test_ced_parity(tp1, "");
            test_spec_parity(tp1, "", true);
            test_dspark_probe(tp1);
            test_serving(tp1);
            test_tp2(fixture_dir);
            test_ced_dspark_taps(tp1);
            test_kv_growth();
            test_batched_decode(tp1, SpecMode::Off);
            test_batched_decode(tp1, SpecMode::DSpark);
            test_batched_decode_tp2(fixture_dir, SpecMode::Off, 29873);
            test_batched_decode_tp2(fixture_dir, SpecMode::DSpark, 29874);
            test_w7_batch_graphs(tp1, SpecMode::Off);
            test_w7_batch_graphs(tp1, SpecMode::DSpark);
            test_w7_prefill(tp1);
            test_grouped_woa(tp1);
            test_bf16_moe_ag(fixture_dir);
        }
        const char* e2e = std::getenv("STATOR_DSV41_TEST_ENGRAM_E2E");
        if (e2e != nullptr && e2e[0] == '1') {
            const bool fe = ensure_fixture(fixture_dir, true);
            CHECK(fe);
            if (fe) {
                const fs::path eb = fixture_dir / "tiny_engram_tp1.stator";
                test_ced_parity(eb, "synthetic:7");
                test_spec_parity(eb, "synthetic:7", false);
            }
        } else {
            std::printf("  (Engram end-to-end fixture skipped; set STATOR_DSV41_TEST_ENGRAM_E2E=1)\n");
        }
    }

    std::printf("test_dsv41_forward: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
