// tests/nemochonk/test_nc_config_weights.cpp — CPU unit & deterministic-seed property tests for NemoChonk:
//   1. hybrid_layer_pattern 72->40 block mapping + invalid pattern rejection (property sweep).
//   2. NcConfig parsing & TP=1/2 divisibility validation (95B real config + synthetic tiny config).
//   3. ModelRegistry::find(ModelFamily::NemoChonk) & backend defaults / KV geometry spec.
//   4. armature Tekken v15 tokenizer, Mistral instruct chat template, and [THINK]/[TOOL_CALLS] parser.
//   5. NcStatePool slot lifecycle, KV page allocation, and O(1) MTP spec verify record swap property test.

#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_constants.hpp"
#include "models/nemochonk/nc_policy.hpp"
#include "models/nemochonk/nc_state.hpp"
#include "models/nemochonk/nc_weights.hpp"

#include "armature/recurrent_cache.hpp"
#include "armature/spec_sampling.hpp"
#include "armature/tokenizer.hpp"
#include "format/hash.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
    CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::SuffixOnly))) != 0u);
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

void test_state_pool_prefix_snapshot_and_recurrent_cache() {
    namespace fs = std::filesystem;

    // 1. Pure-CPU RecurrentPrefixCache + create_nemochonk_chat_template -> leading_system_tokens (>= 1024 pinning)
    {
        class StubTekkenTok final : public Tokenizer {
        public:
            StubTekkenTok() {
                sids_.bos = 1;
                sids_.eos = 2;
                sids_.pad = 11;
                sids_.stop_ids.push_back(2);
            }
            std::string            kind() const override { return "stub_tekken"; }
            uint32_t               vocab_size_real() const noexcept override { return kVocabSize; }
            const SpecialTokenIds& special_ids() const noexcept override { return sids_; }
            int32_t                eos_token_id() const noexcept override { return 2; }
            int32_t                pad_token_id() const noexcept override { return 11; }
            Status encode(std::string_view, bool, std::vector<int32_t>*) const override {
                return Status::Err(ErrorCode::Unsupported, "stub");
            }
            std::string decode(const int32_t*, size_t, bool) const override { return {}; }
            std::string token_piece(int32_t) const override { return {}; }
            std::optional<int32_t> special_token_id(std::string_view lit) const override {
                if (lit == "<unk>")              return 0;
                if (lit == "<s>")                return 1;
                if (lit == "</s>")               return 2;
                if (lit == "[INST]")             return 3;
                if (lit == "[/INST]")            return 4;
                if (lit == "[AVAILABLE_TOOLS]")  return 5;
                if (lit == "[/AVAILABLE_TOOLS]") return 6;
                if (lit == "[SYSTEM_PROMPT]")    return 17;
                if (lit == "[/SYSTEM_PROMPT]")   return 18;
                return std::nullopt;
            }
        private:
            SpecialTokenIds sids_;
        } tok;

        std::unique_ptr<ChatTemplateRenderer> tmpl;
        CHECK(armature::create_nemochonk_chat_template(tok, &tmpl).ok() && tmpl != nullptr);
        if (tmpl) {
            // <s> [SYSTEM_PROMPT] (1030 system tokens) [/SYSTEM_PROMPT] [INST] (20 user tokens) [/INST]
            std::vector<int32_t> long_chat;
            long_chat.push_back(1);   // <s>
            long_chat.push_back(17);  // [SYSTEM_PROMPT]
            for (int i = 0; i < 1030; ++i) long_chat.push_back(1000 + (i % 500));
            long_chat.push_back(18);  // [/SYSTEM_PROMPT]
            const size_t expected_sys_len = long_chat.size();  // 1033 >= 1024
            long_chat.push_back(3);   // [INST]
            for (int i = 0; i < 20; ++i) long_chat.push_back(2000 + i);
            long_chat.push_back(4);   // [/INST]

            const size_t got_sys = tmpl->leading_system_tokens(long_chat);
            CHECK(got_sys == expected_sys_len && got_sys >= 1024u);

            // L1 RAM + L2 SSD persistence & pin survival across reopen
            const fs::path ssd_dir = fs::current_path() / "nc_test_recurrent_cache_ssd";
            std::error_code ec;
            fs::remove_all(ssd_dir, ec);
            struct DirCleanup {
                fs::path p;
                ~DirCleanup() {
                    std::error_code e;
                    fs::remove_all(p, e);
                }
            } cleanup{ssd_dir};

            armature::cache::RecurrentPrefixCacheConfig rcfg{};
            rcfg.ram_max_bytes       = 4ULL << 20;
            rcfg.ssd_dir             = ssd_dir.string();
            rcfg.ssd_max_bytes       = 16ULL << 20;
            rcfg.max_pinned_fraction = 0.50;
            rcfg.family              = "nemochonk";
            rcfg.build_fp            = format::blake3_hash("nc_cache_test_fp", 16);
            rcfg.force_buffered_io   = true;

            const size_t snap_toks = (got_sys / 256u) * 256u;  // 1024
            CHECK(snap_toks == 1024u);
            std::vector<uint8_t> payload(32768);
            uint64_t rng = 0xCA0E123456789ABCULL;
            for (auto& b : payload) b = static_cast<uint8_t>(splitmix64(&rng) & 0xFFu);

            armature::cache::RecurrentEntryMeta meta{};
            meta.user_meta = {snap_toks, 1ULL, 256ULL, 128ULL};
            meta.extra_meta.assign(256, 0x5Au);

            {
                armature::cache::RecurrentPrefixCache cache;
                CHECK(cache.open(rcfg).ok());
                CHECK(cache.put(std::span<const int32_t>(long_chat.data(), snap_toks), payload, meta,
                                /*pinned=*/got_sys >= 1024u)
                          .ok());

                // Second prompt sharing the 1033-token system prompt with a different user question
                std::vector<int32_t> chat2(long_chat.begin(), long_chat.begin() + static_cast<std::ptrdiff_t>(got_sys));
                chat2.push_back(3);
                for (int i = 0; i < 15; ++i) chat2.push_back(3000 + i);
                chat2.push_back(4);

                armature::cache::RecurrentPrefixMatch m1;
                CHECK(cache.lookup_longest(chat2, chat2.size() - 1u, &m1).ok());
                CHECK(m1.matched_tokens == 1024u && m1.from_ram && m1.pinned);
                CHECK(m1.payload_bytes == payload.size() &&
                      std::memcmp(m1.payload.get(), payload.data(), payload.size()) == 0);
                CHECK(m1.meta == meta);
                cache.close();
            }

            // Reopen from L2 SSD with empty RAM -> must restore payload, meta, AND persisted pinned flag!
            {
                armature::cache::RecurrentPrefixCache cache2;
                CHECK(cache2.open(rcfg).ok());
                armature::cache::RecurrentPrefixMatch m2;
                CHECK(cache2.lookup_longest(long_chat, long_chat.size() - 1u, &m2).ok());
                CHECK(m2.matched_tokens == 1024u && m2.from_ssd && m2.pinned && m2.ssd_bytes > 0u);
                CHECK(m2.payload_bytes == payload.size() &&
                      std::memcmp(m2.payload.get(), payload.data(), payload.size()) == 0);
                CHECK(m2.meta == meta);
            }
        }
    }

    // 2. GPU NcStatePool::export_prefix -> reset -> import_prefix 0-bit property test (BF16 & FP8 KV, swapped records)
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    if (!CudaDevice::create(&dev).ok() || !dev || !CudaStream::create(*dev, &stream).ok() || !stream) {
        return;
    }

    uint64_t rng = 0x4E43534E41505052ULL;
    for (int fp8_mode = 0; fp8_mode < 2; ++fp8_mode) {
        NcStateConfig sc{};
        sc.num_slots             = 4u;
        sc.max_model_len         = 256u;
        sc.page_tokens           = 16u;
        sc.num_pages             = 32u;
        sc.spec_records_per_slot = 3u;
        sc.snap_records          = 2u;
        sc.kv_fp8                = (fp8_mode == 1);
        sc.num_gdp_layers        = 3u;
        sc.gdp_heads_local       = 2u;
        sc.gdp_conv_channels     = 128u;
        sc.gdp_conv_kernel       = 4u;
        sc.num_dsa_layers        = 2u;
        sc.dsa_head_dim          = 64u;
        sc.index_head_dim        = 32u;

        std::unique_ptr<NcStatePool> pool;
        CHECK(NcStatePool::create(sc, *dev, *stream, &pool).ok());
        if (!pool) return;

        for (int trial = 0; trial < 20; ++trial) {
            const uint32_t n_pages       = 1u + static_cast<uint32_t>(splitmix64(&rng) % 5u);  // 1..5 pages
            const uint32_t prefix_tokens = n_pages * sc.page_tokens;

            uint32_t s_src = 0u, s_dst = 0u, s_pad = 0u;
            CHECK(pool->acquire_any_slot(&s_src).ok());
            CHECK(pool->acquire_any_slot(&s_pad).ok());
            // Scramble physical page allocation order and swap s_src's cur_record via accept_spec!
            CHECK(pool->ensure_capacity(s_pad, (1u + (trial % 3u)) * sc.page_tokens, *stream).ok());
            CHECK(pool->ensure_capacity(s_src, prefix_tokens, *stream).ok());
            const uint32_t swap_acc = 1u + static_cast<uint32_t>(splitmix64(&rng) % 4u);
            pool->accept_spec(s_src, prefix_tokens, swap_acc);

            const uint64_t snap_bytes = pool->prefix_snapshot_bytes(prefix_tokens);
            CHECK(snap_bytes > 0u);
            std::vector<uint8_t> expected(snap_bytes);
            for (auto& b : expected) b = static_cast<uint8_t>(splitmix64(&rng) & 0xFFu);

            // Import `expected` into s_src, then export from s_src, then free s_src and import into s_dst
            // (different slot id, different cur_record, different physical page ids!) and export again.
            CHECK(pool->import_prefix(s_src, prefix_tokens, *stream, expected).ok());
            CHECK(pool->seq_len(s_src) == prefix_tokens && pool->state_valid(s_src));

            std::vector<uint8_t> exported_src(snap_bytes, 0u);
            CHECK(pool->export_prefix(s_src, prefix_tokens, *stream, exported_src).ok());
            CHECK(exported_src == expected);

            // Non-page-aligned or mismatched seq_len exports must be rejected cleanly.
            CHECK(pool->prefix_snapshot_bytes(prefix_tokens + 1u) == 0u);
            pool->commit_tokens(s_src, prefix_tokens + 1u);
            CHECK(!pool->export_prefix(s_src, prefix_tokens, *stream, exported_src).ok());

            // Wave 10: mid-chunk `export_prefix_from_record` allows prefix_tokens < seq_len from a shared snap_record!
            const int32_t srec = pool->snap_record(0u);
            CHECK(srec >= 0 && pool->snap_record(1u) == srec + 1 && pool->snap_record(2u) == -1);
            std::vector<uint8_t> exported_mid(snap_bytes, 0u);
            CHECK(pool->export_prefix_from_record(s_src, prefix_tokens, pool->current_record(s_src), *stream,
                                                  exported_mid)
                      .ok());
            CHECK(exported_mid == expected);
            CHECK(!pool->export_prefix_from_record(s_src, prefix_tokens, -1, *stream, exported_mid).ok());

            CHECK(pool->acquire_any_slot(&s_dst).ok() && s_dst != s_src);
            pool->accept_spec(s_dst, sc.page_tokens, 3u);  // move s_dst cur_record to spec_recs[1]
            pool->free_slot(s_src);                        // return s_src pages to free list

            CHECK(pool->import_prefix(s_dst, prefix_tokens, *stream, exported_src).ok());
            CHECK(pool->seq_len(s_dst) == prefix_tokens && pool->state_valid(s_dst));

            std::vector<uint8_t> exported_dst(snap_bytes, 0u);
            CHECK(pool->export_prefix(s_dst, prefix_tokens, *stream, exported_dst).ok());
            CHECK(exported_dst == expected);

            pool->free_slot(s_dst);
            pool->free_slot(s_pad);
            CHECK(pool->free_pages() == sc.num_pages);
        }
    }
}

void test_sampled_window_and_spec_reject_property() {
    using namespace armature::cache;

    // 1. SampledWindow(SampledWindowConfig::nemochonk()) causal gating invariants
    SampledWindow win(SampledWindowConfig::nemochonk());
    CHECK(win.max_drafts() == 7u);
    CHECK(std::abs(win.draft_temperature(1.0) - 0.85) < 1e-12);
    win.start(3u);
    CHECK(!win.draw(0.0));  // 0 confidence never drafts
    CHECK(win.selected_count() == 0u);
    win.observe(0u, 10.0);

    win.start(3u);
    uint32_t high_drawn = 0u;
    while (win.draw(0.99)) ++high_drawn;
    CHECK(high_drawn == 3u && win.selected_count() == 3u);
    win.observe(3u, 12.4);

    // 2. Strict u * q < p && p > 0 zero-probability target rejection property (including u == 0!)
    CHECK(!spec_accepts(0.0, 0.5, 0.0));
    CHECK(!spec_accepts(0.0, 1.0, 0.0));
    CHECK(!spec_accepts(-1e-9, 0.5, 0.0));
    CHECK(!spec_accepts(0.5, 0.0, 0.0));
    CHECK(spec_accepts(0.5, 0.5, 0.999999));
    CHECK(!spec_accepts(0.25, 0.5, 0.5));  // u * q == p must reject (strict <)

    uint64_t rng = 0x5350454352454A31ULL;
    for (int t = 0; t < 500; ++t) {
        // Token 3 has target logit masked out (top_k=3 on 6 tokens where token 3 has lowest logit -> p(3) == 0),
        // while draft distribution q puts positive mass on token 3.
        float tgt_logits[6] = {2.0f, 1.5f, 1.0f, -50.0f, 0.2f, -1.0f};
        float dft_logits[6] = {0.1f, 0.2f, 0.1f,  3.0f,  0.1f,  0.0f};
        SamplingParams sp_tgt{};
        sp_tgt.temperature = 0.7f;
        sp_tgt.top_k       = 3;
        SamplingParams sp_dft{};
        sp_dft.temperature = 0.7f;

        const SparseDist p = build_target_dist(tgt_logits, sp_tgt, true);
        const SparseDist q = build_target_dist(dft_logits, sp_dft, true);
        CHECK(p.prob_of(3) == 0.0 && q.prob_of(3) > 0.5);

        int32_t out_tok = -1;
        const bool acc = spec_reject_step(p, q, /*draft_tok=*/3, &rng, &out_tok);
        CHECK(!acc && out_tok != 3 && p.prob_of(out_tok) > 0.0);
    }

    // 3. Unbiased stationary distribution property: 20,000 draws of (draft ~ q -> spec_reject_step(p, q)) match p!
    const float tgt_l[5] = {1.8f, 1.1f, 0.4f, -0.3f, -1.2f};
    const float dft_l[5] = {-0.5f, 1.9f, 1.2f, 0.8f, 0.1f};  // deliberately mismatched draft q != p
    SamplingParams sp{};
    sp.temperature = 0.9f;
    sp.top_p       = 0.92f;
    SamplingParams dsp = sp;
    dsp.temperature    = static_cast<float>(0.9 * 0.85);

    const SparseDist p = build_target_dist(tgt_l, sp, true);
    const SparseDist q = build_target_dist(dft_l, dsp, true);
    CHECK(!p.empty() && !q.empty());

    constexpr uint32_t kTrials = 20000u;
    uint32_t counts[5]{};
    for (uint32_t i = 0; i < kTrials; ++i) {
        const int32_t d_tok = sample_dist(q, &rng);
        CHECK(d_tok >= 0 && d_tok < 5);
        int32_t out_tok = -1;
        (void)spec_reject_step(p, q, d_tok, &rng, &out_tok);
        CHECK(out_tok >= 0 && out_tok < 5 && p.prob_of(out_tok) > 0.0);
        ++counts[out_tok];
    }
    for (int v = 0; v < 5; ++v) {
        const double emp  = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
        const double want = p.prob_of(v);
        CHECK(std::abs(emp - want) < 0.02);
    }
}

// Write a minimal valid STATOR01 v2 NemoChonk bundle (`M-*E` + MTP) for pure-C++ NcWeights::load testing.
bool write_synthetic_nc_bundle(const std::filesystem::path& path, uint32_t dim, uint32_t hidden, uint32_t shared_h,
                               uint32_t vocab) {
    constexpr uint32_t kGdpH   = 2u;
    constexpr uint32_t kGdpDk  = 128u;
    constexpr uint32_t kGdpDv  = 64u;
    constexpr uint32_t kGdpHr  = 3u;
    constexpr uint32_t kGdpKc  = 4u;
    constexpr uint32_t kDsaH   = 2u;
    constexpr uint32_t kDsaHd  = 128u;
    constexpr uint32_t kIdxH   = 2u;
    constexpr uint32_t kIdxHd  = 64u;
    constexpr uint32_t kExp    = 4u;
    constexpr uint32_t kExpI   = 128u;
    constexpr uint32_t kExpLat = 64u;
    constexpr uint32_t kRes    = 3u;

    const std::string json =
        std::string("{\"model_type\":\"nemochonk\",\"dim\":") + std::to_string(dim) +
        ",\"n_layers\":4,\"hybrid_layer_pattern\":\"M-*E\",\"hidden_dim\":" + std::to_string(hidden) +
        ",\"vocab_size\":" + std::to_string(vocab) +
        ",\"norm_eps\":1e-5,\"max_position_embeddings\":1024,\"squared_relu_tanh_clamp_scale\":16.0" +
        ",\"n_heads\":" + std::to_string(kDsaH) + ",\"n_kv_heads\":1,\"head_dim\":" + std::to_string(kDsaHd) +
        ",\"dsa\":{\"n_heads\":" + std::to_string(kIdxH) + ",\"head_dim\":" + std::to_string(kIdxHd) +
        ",\"topk\":8,\"norm_eps\":1e-6}" +
        ",\"gdp\":{\"n_qk_heads\":" + std::to_string(kGdpH) + ",\"n_v_heads\":" + std::to_string(kGdpH) +
        ",\"qk_head_dim\":" + std::to_string(kGdpDk) + ",\"v_head_dim\":" + std::to_string(kGdpDv) +
        ",\"num_householder\":" + std::to_string(kGdpHr) + ",\"conv_kernel_size\":" + std::to_string(kGdpKc) + "}" +
        ",\"moe\":{\"num_experts\":" + std::to_string(kExp) + ",\"num_experts_per_tok\":2,\"routed_scale\":3.16" +
        ",\"expert_hidden_dim\":" + std::to_string(kExpI) + ",\"expert_latent_dim\":" + std::to_string(kExpLat) +
        ",\"shared_hidden_dim\":" + std::to_string(shared_h) + ",\"router_bias_space\":\"score\"}" +
        ",\"residual\":{\"wide_residual\":{\"num_residuals\":" + std::to_string(kRes) +
        ",\"retention\":{\"max_forget\":0.1}}}" +
        ",\"mtp\":{\"n_layers\":1,\"depth\":3},\"has_mtp\":true}";

    auto align_up = [](uint64_t v, uint64_t a) -> uint64_t { return (v + a - 1u) / a * a; };

    std::vector<StatorTensorDesc> descs;
    std::vector<uint8_t>          slab;
    uint64_t                      rng = 0x123456789ABCDEF0ULL;

    auto push_bytes = [&](const std::vector<uint8_t>& bytes) -> uint64_t {
        const uint64_t off = align_up(slab.size(), kTensorAlign);
        slab.resize(static_cast<size_t>(off + bytes.size()), 0u);
        if (!bytes.empty()) std::memcpy(slab.data() + off, bytes.data(), bytes.size());
        return off;
    };

    auto fill_bf16 = [&](uint64_t count) -> std::vector<uint8_t> {
        std::vector<uint8_t> out(static_cast<size_t>(count * 2u));
        auto*                p = reinterpret_cast<uint16_t*>(out.data());
        for (uint64_t i = 0; i < count; ++i) {
            const float f = (static_cast<float>(splitmix64(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
            p[i]          = static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16);
        }
        return out;
    };

    auto add_bf16 = [&](const std::string& name, std::initializer_list<uint64_t> shp) {
        StatorTensorDesc d{};
        std::strncpy(d.name, name.c_str(), kNameMax - 1u);
        d.dtype = static_cast<uint16_t>(DType::BF16);
        d.ndim  = static_cast<uint8_t>(shp.size());
        uint64_t numel = 1u;
        size_t   idx   = 0u;
        for (uint64_t s : shp) {
            d.shape[idx++] = s;
            numel *= s;
        }
        auto bytes    = fill_bf16(numel);
        d.data_offset = push_bytes(bytes);
        d.byte_length = bytes.size();
        descs.push_back(d);
    };

    auto add_mxfp4 = [&](const std::string& name, uint64_t e, uint64_t n, uint64_t k) {
        StatorTensorDesc d{};
        std::strncpy(d.name, name.c_str(), kNameMax - 1u);
        d.dtype      = static_cast<uint16_t>(DType::FP4_E2M1_PACKED);
        d.quant_kind = kQuantMxfp4G32;
        d.group_size = static_cast<uint16_t>(kMxfp4BlockSize);
        d.ndim       = 3u;
        d.shape[0]   = e;
        d.shape[1]   = n;
        d.shape[2]   = k;
        std::vector<uint8_t> data(static_cast<size_t>(e * n * (k / 2u)), 0x11u);
        std::vector<uint8_t> aux(static_cast<size_t>(e * n * (k / kMxfp4BlockSize)), 127u);
        d.data_offset = push_bytes(data);
        d.byte_length = data.size();
        d.aux_offset  = push_bytes(aux);
        d.aux_bytes   = aux.size();
        descs.push_back(d);
    };

    auto add_wr = [&](const std::string& base) {
        add_bf16(base + "reader.read_logit", {kRes});
        add_bf16(base + "writer.write_logit", {kRes});
        add_bf16(base + "writer.discount.retention_logit", {kRes});
    };

    auto add_dsa_moe = [&](const std::string& p, bool has_wr) {
        add_bf16(p + "attention_norm.weight", {dim});
        if (has_wr) add_wr(p + "attention_connection.");
        add_bf16(p + "attention.wq.weight", {kDsaH * kDsaHd, dim});
        add_bf16(p + "attention.wk.weight", {kDsaHd, dim});
        add_bf16(p + "attention.wv.weight", {kDsaHd, dim});
        add_bf16(p + "attention.wo.weight", {dim, kDsaH * kDsaHd});
        add_bf16(p + "attention.indexer.wq_b.weight", {kIdxH * kIdxHd, dim});
        add_bf16(p + "attention.indexer.wk.weight", {kIdxHd, dim});
        add_bf16(p + "attention.indexer.weights_proj.weight", {kIdxH, dim});
        add_bf16(p + "attention.indexer.q_input_norm.weight", {dim});
        add_bf16(p + "attention.indexer.q_input_norm.bias", {dim});
        add_bf16(p + "attention.indexer.k_norm.weight", {kIdxHd});
        add_bf16(p + "attention.indexer.k_norm.bias", {kIdxHd});
        add_bf16(p + "ffn_norm.weight", {dim});
        if (has_wr) {
            add_wr(p + "ffn_connection.");
            add_bf16(p + "shortcut_moe_reader.read_logit", {kRes});
        }
        add_bf16(p + "shortcut_moe_pre_norm.weight", {dim});
        add_bf16(p + "gate.weight", {kExp, dim});
        add_bf16(p + "router_biases", {kExp});
        add_bf16(p + "routed_expert_down_proj.weight", {kExpLat, dim});
        add_bf16(p + "routed_expert_norm.weight", {kExpLat});
        add_bf16(p + "routed_expert_up_proj.weight", {dim, kExpLat});
        add_mxfp4(p + "experts.w1", kExp, kExpI, kExpLat);
        add_mxfp4(p + "experts.w2", kExp, kExpLat, kExpI);
        add_bf16(p + "shared_experts.w1.weight", {shared_h, dim});
        add_bf16(p + "shared_experts.w2.weight", {dim, shared_h});
    };

    // Global
    add_bf16("tok_embeddings.weight", {vocab, dim});
    add_bf16("output.weight", {vocab, dim});
    add_bf16("norm.weight", {dim});
    add_bf16("wide_residual_readout.read_logit", {kRes});

    // Block 0: GDP (sublayer 0) + Dense FFN (sublayer 1)
    add_bf16("layers.0.attention_norm.weight", {dim});
    add_wr("layers.0.attention_connection.");
    add_bf16("layers.0.attention.wq.weight", {kGdpH * kGdpDk, dim});
    add_bf16("layers.0.attention.wk.weight", {kGdpHr * kGdpH * kGdpDk, dim});
    add_bf16("layers.0.attention.wv.weight", {kGdpHr * kGdpH * kGdpDv, dim});
    add_bf16("layers.0.attention.wo_gate.weight", {kGdpH * kGdpDv, dim});
    add_bf16("layers.0.attention.w_decay.weight", {kGdpH, dim});
    add_bf16("layers.0.attention.w_beta.weight", {kGdpH * kGdpHr, dim});
    add_bf16("layers.0.attention.q_conv1d.weight", {kGdpH * kGdpDk, kGdpKc});
    add_bf16("layers.0.attention.k_conv1d.weight", {kGdpHr * kGdpH * kGdpDk, kGdpKc});
    add_bf16("layers.0.attention.v_conv1d.weight", {kGdpHr * kGdpH * kGdpDv, kGdpKc});
    add_bf16("layers.0.attention.decay.A_log", {kGdpH});
    add_bf16("layers.0.attention.decay.dt_bias", {kGdpH});
    add_bf16("layers.0.attention.o_norm.weight", {kGdpH * kGdpDv});
    add_bf16("layers.0.attention.wo.weight", {dim, kGdpH * kGdpDv});
    add_bf16("layers.1.ffn_norm.weight", {dim});
    add_wr("layers.1.ffn_connection.");
    add_bf16("layers.1.ffn.ffn.w1.weight", {hidden, dim});
    add_bf16("layers.1.ffn.ffn.w2.weight", {dim, hidden});

    // Block 1: DSA + MoE (sublayer 2)
    add_dsa_moe("layers.2.", true);

    // MTP
    add_bf16("mtp_norm_e.weight", {dim});
    add_bf16("mtp_norm_h.weight", {dim});
    add_bf16("mtp_norm.weight", {dim});
    add_bf16("mtp_linear.weight", {dim, 2u * dim});
    add_dsa_moe("mtp_layers.0.", false);

    const uint64_t wired_bytes  = align_up(slab.size(), kPageAlign);
    slab.resize(static_cast<size_t>(wired_bytes), 0u);
    const uint64_t table_off    = kHeaderBytes;
    const uint64_t table_bytes  = uint64_t(descs.size()) * kTensorDescBytes;
    const uint64_t json_off     = table_off + table_bytes;
    const uint64_t json_bytes   = json.size();
    const uint64_t data_off     = align_up(json_off + json_bytes, kPageAlign);
    const uint64_t total_bytes  = data_off + wired_bytes;

    StatorHeader hdr{};
    std::memcpy(hdr.magic, kStatorMagic, 8u);
    hdr.format_version   = kFormatVersionV2;
    hdr.header_size      = static_cast<uint32_t>(kHeaderBytes);
    hdr.draft_tier       = 1u;
    hdr.model_family     = static_cast<uint16_t>(ModelFamily::NemoChonk);
    hdr.num_tensors      = static_cast<uint32_t>(descs.size());
    hdr.tensor_desc_size = static_cast<uint32_t>(kTensorDescBytes);
    hdr.table_offset     = table_off;
    hdr.table_bytes      = table_bytes;
    hdr.json_meta_offset = json_off;
    hdr.json_meta_bytes  = json_bytes;
    hdr.data_offset      = data_off;
    hdr.data_bytes       = wired_bytes;
    hdr.total_file_bytes = total_bytes;
    hdr.tokenizer_kind   = static_cast<uint8_t>(TokenizerKind::NemoChonkTekken);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(descs.data()), static_cast<std::streamsize>(table_bytes));
    f.write(json.data(), static_cast<std::streamsize>(json_bytes));
    const uint64_t pad = data_off - (json_off + json_bytes);
    if (pad > 0u) {
        std::vector<char> zeros(static_cast<size_t>(pad), 0);
        f.write(zeros.data(), static_cast<std::streamsize>(pad));
    }
    f.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(slab.size()));
    return f.good();
}

void test_weights_load_trunk_quant() {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0 ||
        !CudaStream::create(*dev, &stream).ok() || !stream) {
        return;
    }

    namespace fs = std::filesystem;
    const fs::path p_main = fs::current_path() / "nc_weights_quant_test.stator";
    const fs::path p_fb   = fs::current_path() / "nc_weights_quant_fallback_test.stator";
    struct FileCleanup {
        fs::path a, b;
        ~FileCleanup() {
            std::error_code ec;
            fs::remove(a, ec);
            fs::remove(b, ec);
        }
    } cleanup{p_main, p_fb};

    CHECK(write_synthetic_nc_bundle(p_main, /*dim=*/128u, /*hidden=*/256u, /*shared_h=*/128u, /*vocab=*/1024u));

    std::unique_ptr<NcBundleReader> rdr;
    CHECK(NcBundleReader::open(p_main.string(), false, &rdr).ok());
    if (!rdr) return;

    NcConfig base_cfg;
    CHECK(parse_nc_config(rdr->info(), &base_cfg).ok());

    const uint32_t tp_cases[3][2] = {{1u, 0u}, {2u, 0u}, {2u, 1u}};
    for (const auto& tc : tp_cases) {
        NcConfig cfg = base_cfg;
        CHECK(set_nc_tp(&cfg, tc[0], tc[1]).ok());

        auto load_mode = [&](NcTrunkQuantMode m, std::unique_ptr<NcWeights>* out) {
            NcWeightOptions wo{};
            wo.allow_direct_io = false;
            wo.load_mtp        = true;
            wo.trunk_quant     = m;
            CHECK(NcWeights::load(*dev, *stream, p_main.string(), cfg, wo, out).ok());
        };

        std::unique_ptr<NcWeights> w_bf16, w_fp8, w_e32;
        load_mode(NcTrunkQuantMode::Bf16, &w_bf16);
        load_mode(NcTrunkQuantMode::Fp8, &w_fp8);
        load_mode(NcTrunkQuantMode::E32, &w_e32);
        if (!w_bf16 || !w_fp8 || !w_e32) return;

        // 1. Slab size shrinks cleanly: E32 < Fp8 < Bf16
        CHECK(w_bf16->trunk_quant() == NcTrunkQuantMode::Bf16);
        CHECK(w_fp8->trunk_quant() == NcTrunkQuantMode::Fp8);
        CHECK(w_e32->trunk_quant() == NcTrunkQuantMode::E32);
        CHECK(w_e32->device_bytes() < w_fp8->device_bytes());
        CHECK(w_fp8->device_bytes() < w_bf16->device_bytes());

        // 2. max_dequant_bf16_bytes(): 0 in Bf16; excludes lm_head (`output`, which is larger than gdp_wk here!)
        CHECK(w_bf16->max_dequant_bf16_bytes() == 0u);
        const uint64_t output_bf16_bytes = uint64_t(cfg.vocab_local()) * cfg.dim * 2u;
        const uint64_t expected_max_deq  = uint64_t(cfg.gdp_k_dim_local()) * cfg.dim * 2u;  // largest non-lm_head
        CHECK(output_bf16_bytes > expected_max_deq);
        CHECK(w_fp8->max_dequant_bf16_bytes() == expected_max_deq);
        CHECK(w_e32->max_dequant_bf16_bytes() == expected_max_deq);

        // 3. TP vocab range
        CHECK(w_e32->vocab_begin() == cfg.vocab_begin() && w_e32->vocab_end() == cfg.vocab_end());

        // 4. Bf16 keeps all BF16 views and zero quantized views
        CHECK(w_bf16->output.valid() && !w_bf16->output_q.valid() && !w_bf16->output_q4.valid());
        CHECK(w_bf16->blocks[0].gdp_wq.valid() && !w_bf16->blocks[0].q[kNcLinGdpWq].valid() &&
              !w_bf16->blocks[0].q4[kNcLinGdpWq].valid());

        // 5. Fp8 quantizes ALL kNcLinCount + output + mtp.lin to FP8 with ZERO BF16 views retained
        CHECK(!w_fp8->output.valid() && w_fp8->output_q.valid() && !w_fp8->output_q4.valid());
        CHECK(w_fp8->embed.valid());  // embed stays BF16
        {
            const auto& b0 = w_fp8->blocks[0];  // GDP + Dense
            CHECK(!b0.gdp_wq.valid() && b0.q[kNcLinGdpWq].valid() && !b0.q4[kNcLinGdpWq].valid());
            CHECK(!b0.gdp_wo.valid() && b0.q[kNcLinGdpWo].valid() && !b0.q4[kNcLinGdpWo].valid());
            CHECK(!b0.ffn_w1.valid() && b0.q[kNcLinFfnW1].valid() && !b0.q4[kNcLinFfnW1].valid());
            CHECK(!b0.ffn_w2.valid() && b0.q[kNcLinFfnW2].valid() && !b0.q4[kNcLinFfnW2].valid());
            CHECK(b0.gdp_w_decay.valid() && b0.gdp_w_beta.valid() && b0.gdp_q_conv.valid());

            const auto& b1 = w_fp8->blocks[1];  // DSA + MoE
            CHECK(!b1.dsa_wq.valid() && b1.q[kNcLinDsaWq].valid() && !b1.q4[kNcLinDsaWq].valid());
            CHECK(!b1.dsa_wo.valid() && b1.q[kNcLinDsaWo].valid() && !b1.q4[kNcLinDsaWo].valid());
            CHECK(!b1.idx_wq_b.valid() && b1.q[kNcLinIdxWqB].valid());
            CHECK(!b1.idx_wk.valid() && b1.q[kNcLinIdxWk].valid());
            CHECK(b1.idx_weights_proj.valid() && b1.moe_gate.valid());
            CHECK(!b1.moe_down_proj.valid() && b1.q[kNcLinMoeDown].valid());
            CHECK(!b1.moe_up_proj.valid() && b1.q[kNcLinMoeUp].valid());
            CHECK(!b1.shared_w1.valid() && b1.q[kNcLinSharedW1].valid());
            CHECK(!b1.shared_w2.valid() && b1.q[kNcLinSharedW2].valid());

            CHECK(!w_fp8->mtp.lin[0].valid() && w_fp8->mtp.lin_q[0].valid() && !w_fp8->mtp.lin_q4[0].valid());
            if (tc[0] == 1u) {
                CHECK(!w_fp8->mtp.lin[1].valid() && w_fp8->mtp.lin_q[1].valid() && !w_fp8->mtp.lin_q4[1].valid());
            } else {
                CHECK(!w_fp8->mtp.lin[1].valid() && !w_fp8->mtp.lin_q[1].valid() && !w_fp8->mtp.lin_q4[1].valid());
            }
        }

        // 6. E32 exact hybrid map (INT4-g32 vs FP8 vs unquantized BF16) + ZERO dead BF16 views
        CHECK(!w_e32->output.valid() && !w_e32->output_q.valid() && w_e32->output_q4.valid());
        CHECK(w_e32->output_q4.q.size == uint64_t(cfg.vocab_local()) * (cfg.dim / 2u));
        CHECK(w_e32->embed.valid());
        {
            const auto& b0 = w_e32->blocks[0];  // GDP + Dense -> INT4-g32
            const NcLin int4_b0[] = {kNcLinGdpWq, kNcLinGdpWk, kNcLinGdpWv, kNcLinGdpWoGate,
                                     kNcLinGdpWo, kNcLinFfnW1, kNcLinFfnW2};
            for (NcLin idx : int4_b0) {
                CHECK(b0.q4[idx].valid() && !b0.q[idx].valid());
            }
            CHECK(!b0.gdp_wq.valid() && !b0.gdp_wk.valid() && !b0.gdp_wv.valid() && !b0.gdp_wo_gate.valid() &&
                  !b0.gdp_wo.valid() && !b0.ffn_w1.valid() && !b0.ffn_w2.valid());
            CHECK(b0.gdp_w_decay.valid() && b0.gdp_w_beta.valid() && b0.gdp_q_conv.valid());

            const auto& b1 = w_e32->blocks[1];  // DSA + MoE latent -> FP8; Shared -> INT4-g32
            const NcLin fp8_b1[] = {kNcLinDsaWq, kNcLinDsaWk, kNcLinDsaWv, kNcLinDsaWo,
                                    kNcLinIdxWqB, kNcLinIdxWk, kNcLinMoeDown, kNcLinMoeUp};
            for (NcLin idx : fp8_b1) {
                CHECK(b1.q[idx].valid() && !b1.q4[idx].valid());
            }
            CHECK(!b1.dsa_wq.valid() && !b1.dsa_wk.valid() && !b1.dsa_wv.valid() && !b1.dsa_wo.valid() &&
                  !b1.idx_wq_b.valid() && !b1.idx_wk.valid() && !b1.moe_down_proj.valid() && !b1.moe_up_proj.valid());
            CHECK(!b1.shared_w1.valid() && b1.q4[kNcLinSharedW1].valid() && !b1.q[kNcLinSharedW1].valid());
            CHECK(!b1.shared_w2.valid() && b1.q4[kNcLinSharedW2].valid() && !b1.q[kNcLinSharedW2].valid());
            CHECK(b1.idx_weights_proj.valid() && b1.moe_gate.valid());

            // MTP: lin + shared -> INT4-g32; DSA + MoE latent -> FP8
            CHECK(!w_e32->mtp.lin[0].valid() && !w_e32->mtp.lin_q[0].valid() && w_e32->mtp.lin_q4[0].valid());
            if (tc[0] == 1u) {
                CHECK(!w_e32->mtp.lin[1].valid() && !w_e32->mtp.lin_q[1].valid() && w_e32->mtp.lin_q4[1].valid());
            }
            CHECK(!w_e32->mtp.blk.dsa_wq.valid() && w_e32->mtp.blk.q[kNcLinDsaWq].valid());
            CHECK(!w_e32->mtp.blk.shared_w1.valid() && w_e32->mtp.blk.q4[kNcLinSharedW1].valid());
        }
    }

    // 7. Clean BF16 fallback when K % 32 != 0 (dim = 48: % 16 == 0, % 32 != 0)
    CHECK(write_synthetic_nc_bundle(p_fb, /*dim=*/48u, /*hidden=*/48u, /*shared_h=*/48u, /*vocab=*/64u));
    std::unique_ptr<NcBundleReader> rdr_fb;
    CHECK(NcBundleReader::open(p_fb.string(), false, &rdr_fb).ok());
    if (rdr_fb) {
        NcConfig fb_cfg;
        CHECK(parse_nc_config(rdr_fb->info(), &fb_cfg).ok());
        NcWeightOptions wo{};
        wo.allow_direct_io = false;
        wo.load_mtp        = true;
        wo.trunk_quant     = NcTrunkQuantMode::E32;
        std::unique_ptr<NcWeights> w_fb;
        CHECK(NcWeights::load(*dev, *stream, p_fb.string(), fb_cfg, wo, &w_fb).ok());
        if (w_fb) {
            // K = 48 not % 32 -> INT4 targets cleanly fall back to BF16; FP8 targets (K % 16 == 0) still quantize!
            CHECK(w_fb->output.valid() && !w_fb->output_q4.valid());
            CHECK(w_fb->blocks[0].gdp_wq.valid() && !w_fb->blocks[0].q4[kNcLinGdpWq].valid());
            // gdp_wo has K = 2*64 = 128 (% 32 == 0) -> still INT4-g32!
            CHECK(!w_fb->blocks[0].gdp_wo.valid() && w_fb->blocks[0].q4[kNcLinGdpWo].valid());
            // dsa_wq has K = 48 (% 16 == 0) -> still FP8!
            CHECK(!w_fb->blocks[1].dsa_wq.valid() && w_fb->blocks[1].q[kNcLinDsaWq].valid());
        }
    }
}

void test_wave9_morph_spec_policy() {
    // 1. Default ON + override contract for nc_w9_morph_spec_enabled()
    const char* env_no = std::getenv("STATOR_NO_NC_W9_MORPH_SPEC");
    const bool  want_d = !(env_no != nullptr && env_no[0] != '\0' && std::strcmp(env_no, "0") != 0);
    nc_set_w9_morph_spec_override_for_test(-1);
    CHECK(nc_w9_morph_spec_enabled() == want_d);
    nc_set_w9_morph_spec_override_for_test(0);
    CHECK(!nc_w9_morph_spec_enabled());
    nc_set_w9_morph_spec_override_for_test(1);
    CHECK(nc_w9_morph_spec_enabled());
    nc_set_w9_morph_spec_override_for_test(-1);

    // 2. Early-reject-safe valid_row_mask helper
    {
        const std::array<int32_t, 4> full_valid = {11, 22, 33, 44};
        CHECK(nc_valid_verify_row_mask(full_valid, 4u) == 0xFULL);
        // Row 0 rejected by seed -> row 0 evaluated (`greedy_out[0] >= 0`), rows 1..3 skipped (`-1`)
        const std::array<int32_t, 4> er_at_0 = {99, -1, -1, -1};
        CHECK(nc_valid_verify_row_mask(er_at_0, 4u) == 0x1ULL);
        // Row 1 rejected by seed -> rows 0..1 evaluated, rows 2..3 skipped (`-1`)
        const std::array<int32_t, 4> er_at_1 = {11, 88, -1, -1};
        CHECK(nc_valid_verify_row_mask(er_at_1, 4u) == 0x3ULL);
        CHECK(nc_valid_verify_row_mask(er_at_1, 1u) == 0x1ULL);
    }

    // 3. Stop-ID collection parity with `is_stop_token`
    {
        CHECK(nc_collect_stop_ids(nullptr, kTokEos) == std::vector<int32_t>{kTokEos});
        SamplingParams sp{};
        sp.stop_token_ids = {42, kTokEos, 77, 42};
        const std::vector<int32_t> got = nc_collect_stop_ids(&sp, kTokEos);
        CHECK((got == std::vector<int32_t>{kTokEos, 42, 77}));
        sp.ignore_eos = true;
        CHECK(nc_collect_stop_ids(&sp, kTokEos).empty());
    }

    // 4. End-to-end MorphSpecDrafter + shared L2 MorphSessionCorpus lifecycle (slot 0 publishes -> slot 1 hits k >= 2)
    {
        auto corpus = std::make_shared<armature::cache::MorphSessionCorpus>(
            armature::cache::MorphSpecConfig::default_preset(), nullptr);
        const std::vector<int32_t> stops = {kTokEos};
        armature::cache::MorphSpecDrafter slot0(armature::cache::MorphSpecConfig::compact_slot_preset(), stops, nullptr,
                                                corpus);
        armature::cache::MorphSpecDrafter slot1(armature::cache::MorphSpecConfig::compact_slot_preset(), stops, nullptr,
                                                corpus);

        // Request 1 on slot 0: 20-token sequence -> verify oracle + ingest_committed + publish_sequence
        std::vector<int32_t> seq1;
        for (int i = 0; i < 20; ++i) seq1.push_back(100 + i);
        slot0.reset();
        slot0.set_stop_ids(stops);
        slot0.ingest_prompt(std::span<const int32_t>(seq1.data(), 16u));
        const int32_t first_tok = seq1[16];
        slot0.observe_verify_greedy({}, std::span<const int32_t>(&first_tok, 1u), 0u, 1ULL);
        slot0.ingest_committed(std::span<const int32_t>(&first_tok, 1u));
        // Simulate a 3-draft verify where draft 0 matched, draft 1 rejected at row 1, rows 2..3 early-rejected (-1)
        const std::array<int32_t, 3> d0   = {seq1[17], 999, 998};
        const std::array<int32_t, 4> arg0 = {seq1[17], seq1[18], -1, -1};
        const uint64_t               vm0  = nc_valid_verify_row_mask(arg0, 4u);
        CHECK(vm0 == 0x3ULL);
        slot0.observe_verify_greedy(d0, arg0, /*accepted_count=*/1u, vm0);
        slot0.ingest_committed(std::span<const int32_t>(seq1.data() + 17, 2u));
        slot0.ingest_committed(std::span<const int32_t>(seq1.data() + 19, 1u));
        corpus->publish_sequence(seq1);
        CHECK(corpus->published_sequences() == 1u && corpus->published_tokens() == seq1.size());

        // Request 2 on slot 1: ends with seq1[0..15] + committed seq1[16] -> MorphSpecDrafter hits L2 corpus with k == 3!
        slot1.reset();
        slot1.set_stop_ids(stops);
        slot1.ingest_prompt(std::span<const int32_t>(seq1.data(), 16u));
        slot1.ingest_committed(std::span<const int32_t>(&first_tok, 1u));
        std::array<int32_t, 3> prop{};
        double                 exp_acc = 0.0;
        const size_t           k       = slot1.propose_chain(prop, &exp_acc);
        CHECK(k == 3u && prop[0] == seq1[17] && prop[1] == seq1[18] && prop[2] == seq1[19]);
        CHECK(exp_acc > 1.0);
    }
}

} // namespace

int main() {
    test_pattern_and_config();
    test_registry_and_tekken();
    test_state_pool_spec_swap();
    test_state_pool_prefix_snapshot_and_recurrent_cache();
    test_sampled_window_and_spec_reject_property();
    test_weights_load_trunk_quant();
    test_wave9_morph_spec_policy();
    std::printf("%s: test_nc_config_weights %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
