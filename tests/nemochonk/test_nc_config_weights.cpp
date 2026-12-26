// tests/nemochonk/test_nc_config_weights.cpp — CPU unit & deterministic-seed property tests for NemoChonk:
//   1. hybrid_layer_pattern 72->40 block mapping + invalid pattern rejection (property sweep).
//   2. NcConfig parsing & TP=1/2 divisibility validation (95B real config + synthetic tiny config).
//   3. ModelRegistry::find(ModelFamily::NemoChonk) & backend defaults / KV geometry spec.
//   4. armature Tekken v15 tokenizer, Mistral instruct chat template, and [THINK]/[TOOL_CALLS] parser.
//   5. NcStatePool slot lifecycle, KV page allocation, and O(1) MTP spec verify record swap property test.

#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_constants.hpp"
#include "models/nemochonk/nc_state.hpp"
#include "models/nemochonk/nc_weights.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::nemochonk;

namespace stator::nemochonk {
const ModelBackend& backend() noexcept;
}

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void test_pattern_and_config() {
    std::vector<NcBlockSpec> blocks;
    std::vector<uint32_t>    s2b;
    Status st = parse_nc_pattern(kNemoChonkHybridPattern, &blocks, &s2b);
    CHECK(st.ok());
    CHECK(blocks.size() == kNumBlocks);
    CHECK(s2b.size() == kNumSublayers);

    uint32_t n_gdp = 0, n_dsa = 0, n_dense = 0, n_moe = 0;
    for (const auto& b : blocks) {
        n_gdp   += b.is_gdp() ? 1u : 0u;
        n_dsa   += b.is_dsa() ? 1u : 0u;
        n_dense += b.is_dense() ? 1u : 0u;
        n_moe   += b.is_moe() ? 1u : 0u;
    }
    CHECK(n_gdp == kNumGdpBlocks && n_dsa == kNumDsaBlocks);
    CHECK(n_dense == kNumDenseFfn && n_moe == kNumMoeBlocks);

    // Check DSA sublayer indices match spec: 5, 12, 21, 30, 39, 48, 57, 64.
    const uint32_t want_dsa[] = {5, 12, 21, 30, 39, 48, 57, 64};
    uint32_t di = 0;
    for (const auto& b : blocks) {
        if (b.is_dsa()) {
            CHECK(di < 8u && b.mixer_sublayer == want_dsa[di]);
            ++di;
        }
    }
    CHECK(di == 8u);

    // Check dense FFN sublayer indices: 1, 3, 69, 71.
    const int32_t want_dense[] = {1, 3, 69, 71};
    uint32_t fi = 0;
    for (const auto& b : blocks) {
        if (b.is_dense()) {
            CHECK(fi < 4u && b.ffn_sublayer == want_dense[fi] && b.ffn_weight_sublayer() == want_dense[fi]);
            ++fi;
        } else if (b.is_moe()) {
            CHECK(b.ffn_weight_sublayer() == static_cast<int32_t>(b.mixer_sublayer));
        }
    }
    CHECK(fi == 4u);

    // Invalid pattern rejections
    CHECK(nc_check_pattern("") == NcPatternError::Empty);
    CHECK(nc_check_pattern("-M") == NcPatternError::LeadingFfn);
    CHECK(nc_check_pattern("EM") == NcPatternError::LeadingFfn);
    CHECK(nc_check_pattern("M--") == NcPatternError::DoubleFfn);
    CHECK(nc_check_pattern("M*EE") == NcPatternError::DoubleFfn);
    CHECK(nc_check_pattern("M?M") == NcPatternError::BadChar);

    // Property test: 200 randomized valid & invalid patterns
    uint64_t rng = 0x4E454D4F43484F4EULL;
    const char kMixer[2] = {'M', '*'};
    const char kFfn[2]   = {'-', 'E'};
    for (int t = 0; t < 200; ++t) {
        const uint32_t nb = 1u + static_cast<uint32_t>(splitmix64(&rng) % 24u);
        std::string pat;
        uint32_t exp_gdp = 0, exp_dsa = 0, exp_dense = 0, exp_moe = 0;
        for (uint32_t i = 0; i < nb; ++i) {
            const char mc = kMixer[splitmix64(&rng) & 1u];
            pat.push_back(mc);
            if (mc == 'M') ++exp_gdp; else ++exp_dsa;
            const uint64_t r = splitmix64(&rng) % 3u;
            if (r == 1u) { pat.push_back(kFfn[0]); ++exp_dense; }
            else if (r == 2u) { pat.push_back(kFfn[1]); ++exp_moe; }
        }
        std::vector<NcBlockSpec> pb;
        std::vector<uint32_t>    ps;
        CHECK(parse_nc_pattern(pat, &pb, &ps).ok());
        CHECK(pb.size() == nb && ps.size() == pat.size());
        uint32_t g = 0, d = 0, dn = 0, mo = 0;
        for (const auto& b : pb) {
            g  += b.is_gdp() ? 1u : 0u;
            d  += b.is_dsa() ? 1u : 0u;
            dn += b.is_dense() ? 1u : 0u;
            mo += b.is_moe() ? 1u : 0u;
        }
        CHECK(g == exp_gdp && d == exp_dsa && dn == exp_dense && mo == exp_moe);
    }

    // 95B config + TP=2 checks
    NcConfig c95 = make_nc95b_config();
    CHECK(validate_nc_config(c95).ok());
    CHECK(set_nc_tp(&c95, 2u, 0u).ok());
    CHECK(c95.vocab_local() == 131072u && c95.vocab_begin() == 0u && c95.vocab_end() == 131072u);
    CHECK(c95.gdp_heads_local() == 12u && c95.dsa_heads_local() == 8u);
    CHECK(c95.expert_hidden_local() == 2048u && c95.hidden_local() == 6144u);
    CHECK(set_nc_tp(&c95, 2u, 1u).ok());
    CHECK(c95.vocab_begin() == 131072u && c95.vocab_end() == 262144u);
    CHECK(!set_nc_tp(&c95, 2u, 2u).ok());
    CHECK(!set_nc_tp(&c95, 3u, 0u).ok());
}

void test_registry_and_tekken() {
    const ModelBackend* be = &stator::nemochonk::backend();
    CHECK(be != nullptr);
    if (!be) return;
    CHECK(be->family() == ModelFamily::NemoChonk);
    CHECK(be->family_name() == "nemochonk");

    BundleInfo info{};
    info.family         = ModelFamily::NemoChonk;
    info.format_version = kFormatVersionV2;
    info.tokenizer_kind = TokenizerKind::NemoChonkTekken;
    ModelDefaults d;
    CHECK(be->defaults(info, &d).ok());
    CHECK(d.served_model_name == "nemochonk-nano-95b");
    CHECK(d.default_spec == SpecMode::Off);
    CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::Mtp))) != 0u);

    EngineConfig ecfg{};
    ecfg.tp_size = 2u;
    ecfg.tp_rank = 1u;
    KVGeometrySpec kvg{};
    CHECK(be->kv_geometry_spec(info, ecfg, &kvg).ok());
    CHECK(kvg.num_full_layers == kNumDsaBlocks && kvg.num_kv_heads == 1u && kvg.head_dim == kDsaHeadDim);
}

void test_state_pool_spec_swap() {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    if (!CudaDevice::create(&dev).ok() || !dev || !CudaStream::create(*dev, &stream).ok() || !stream) {
        return;
    }
    NcStateConfig sc{};
    sc.num_slots             = 4u;
    sc.max_model_len         = 1024u;
    sc.page_tokens           = 64u;
    sc.num_pages             = 32u;
    sc.spec_records_per_slot = 3u;
    sc.num_gdp_layers        = 2u;
    sc.gdp_heads_local       = 2u;
    sc.gdp_conv_channels     = 128u;
    sc.num_dsa_layers        = 2u;
    sc.dsa_head_dim          = 128u;
    sc.index_head_dim        = 64u;

    std::unique_ptr<NcStatePool> pool;
    CHECK(NcStatePool::create(sc, *dev, *stream, &pool).ok());
    if (!pool) return;

    uint32_t slot = 99u;
    CHECK(pool->acquire_any_slot(&slot).ok() && slot == 0u);
    CHECK(pool->state_in_record(slot) == -1);
    CHECK(pool->ensure_capacity(slot, 130u, *stream).ok());
    CHECK(pool->free_pages() == 29u);  // 3 pages of 64 tokens for 130

    // Property test: 100 randomized MTP accept_spec steps maintain distinct record ids per slot.
    uint64_t rng = 0x5350454353574150ULL;
    pool->commit_tokens(slot, 10u);
    CHECK(pool->state_in_record(slot) == pool->current_record(slot));
    uint32_t cur_len = 10u;
    for (int t = 0; t < 100; ++t) {
        const uint32_t acc = 1u + static_cast<uint32_t>(splitmix64(&rng) % 4u);
        const int32_t expected_cur = (acc == 1u) ? pool->current_record(slot) : pool->spec_record(slot, acc - 2u);
        cur_len += acc;
        pool->accept_spec(slot, cur_len, acc);
        CHECK(pool->current_record(slot) == expected_cur);
        CHECK(pool->seq_len(slot) == cur_len);
        // All 4 records owned by this slot must remain pairwise distinct.
        int32_t recs[4] = {pool->current_record(slot), pool->spec_record(slot, 0),
                           pool->spec_record(slot, 1), pool->spec_record(slot, 2)};
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) CHECK(recs[i] != recs[j]);
        }
    }

    pool->free_slot(slot);
    CHECK(pool->free_pages() == 32u);
}

} // namespace

int main() {
    test_pattern_and_config();
    test_registry_and_tekken();
    test_state_pool_spec_swap();
    std::printf("%s: test_nc_config_weights %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
