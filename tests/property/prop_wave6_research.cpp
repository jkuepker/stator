// tests/property/prop_wave6_research.cpp — Host-only property + benchmark suite for the Wave 6 `armature` research
// primitives and the NemoChonk host policies (`nc_policy.hpp`):
//   1. CertHeadIndex: certified argmax == brute force (0 diffs), prune ratio + latency printed.
//   2. spec_early_reject_rows: greedy verification over the active rows == over all rows.
//   3. TokenRecyclerDrafter / HybridRecyclerDrafter: proposals are bounded and stop-free; acceptance printed.
//   4. WhtQjlSketch: recall@2048 printed and checked.
//   5. IncrementalChatCache: 0-bit parity with encode_chat over growing multi-turn chats.
//   6. NemoChonk think guard, short-chat snapshot guard and adaptive MTP depth.

#include "models/nemochonk/nc_policy.hpp"
#include "prop_runner.hpp"

#include "armature/cert_head.hpp"
#include "armature/recurrent_cache.hpp"
#include "armature/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ac   = armature::cache;
namespace nc   = stator::nemochonk;
namespace prop = stator::prop;
using Clock    = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

float unit_float(prop::Rng& rng) {
    return static_cast<float>(rng.next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

struct Seeded {
    uint64_t seed = 0;
};
Seeded      gen_seed(prop::Rng& rng) { return Seeded{rng.next_u64()}; }
std::string show_seed(const Seeded& s) { return prop::hex64(s.seed); }

// Rows concentrated on a shared low-rank subspace (like a trained lm_head), plus small noise.
std::vector<float> structured_matrix(prop::Rng& rng, uint32_t rows, uint32_t D, uint32_t rank) {
    std::vector<float> basis(size_t(rank) * D), w(size_t(rows) * D);
    for (float& b : basis) b = unit_float(rng);
    for (uint32_t r = 0; r < rows; ++r) {
        const float scale = 0.05f + std::fabs(unit_float(rng) * unit_float(rng) * unit_float(rng));
        for (uint32_t k = 0; k < rank; ++k) {
            const float c = unit_float(rng) * scale;
            for (uint32_t d = 0; d < D; ++d) w[size_t(r) * D + d] += c * basis[size_t(k) * D + d];
        }
        for (uint32_t d = 0; d < D; ++d) w[size_t(r) * D + d] += 0.01f * scale * unit_float(rng);
    }
    return w;
}

bool prop_cert_head(const Seeded& s, std::string* why) {
    prop::Rng                rng(s.seed);
    const uint32_t           V = 64u + static_cast<uint32_t>(rng.below(1024));
    const uint32_t           D = 128u * (1u + static_cast<uint32_t>(rng.below(3)));
    const std::vector<float> w = structured_matrix(rng, V, D, 8);
    ac::CertHeadIndex        idx;
    if (!idx.build_f32(w, V, D).ok()) return *why = "build failed", false;
    std::vector<float> x(D);
    for (uint32_t q = 0; q < 4; ++q) {
        const uint32_t near_row = static_cast<uint32_t>(rng.below(V));
        for (uint32_t d = 0; d < D; ++d) x[d] = w[size_t(near_row) * D + d] + ((q & 1u) ? 0.2f : 0.002f) * unit_float(rng);
        const int32_t want = ac::CertHeadIndex::brute_force_argmax_f32(x, w, V, D);
        const int32_t got  = idx.certified_argmax_f32(x, w);
        if (got != want) return *why = "winner " + std::to_string(got) + " != " + std::to_string(want), false;
    }
    return true;
}

bool prop_early_reject(const Seeded& s, std::string* why) {
    prop::Rng      rng(s.seed);
    const uint32_t V = 8u + static_cast<uint32_t>(rng.below(120));
    const uint32_t R = 1u + static_cast<uint32_t>(rng.below(4));
    const uint32_t K = R - 1u;
    // Coarse integer scores force exact ties (lowest id must win).
    std::vector<float> scores(size_t(R) * V);
    for (float& v : scores) v = static_cast<float>(rng.below(6));
    auto argmax = [&](uint32_t row) {
        const float* p = scores.data() + size_t(row) * V;
        return static_cast<int32_t>(std::max_element(p, p + V) - p);
    };
    std::vector<int32_t> drafts(K), seeds;
    for (uint32_t m = 0; m < K; ++m) {
        drafts[m] = rng.below(2) ? argmax(m) : static_cast<int32_t>(rng.below(V));
    }
    for (uint32_t i = 0, n = static_cast<uint32_t>(rng.below(8)); i < n; ++i) {
        seeds.push_back(static_cast<int32_t>(rng.below(V)));
    }
    const uint32_t active = ac::spec_early_reject_rows(
        R, drafts, seeds, [&](uint32_t row, int32_t v) { return scores[size_t(row) * V + size_t(v)]; });
    if (active == 0u || active > R) return *why = "active_rows out of range", false;
    auto accepted = [&](uint32_t rows) {
        std::vector<int32_t> out;
        for (uint32_t j = 0; j < rows; ++j) {
            out.push_back(argmax(j));
            if (j >= K || out.back() != drafts[j]) break;
        }
        return out;
    };
    if (accepted(active) != accepted(R)) return *why = "greedy acceptance differs when rows are skipped", false;
    return true;
}

bool prop_recycler(const Seeded& s, std::string* why) {
    prop::Rng            rng(s.seed);
    const uint32_t       V = 4u + static_cast<uint32_t>(rng.below(60));
    const int32_t        stop_tok = 2;
    const int32_t        stops[1] = {stop_tok};
    ac::TokenRecyclerDrafter rec({}, stops);
    auto                 hybrid = nc::nc_make_drafter(true, ac::ContextCopyConfig{}, stops);
    for (uint32_t step = 0; step < 64; ++step) {
        int32_t toks[4];
        for (int32_t& t : toks) t = static_cast<int32_t>(rng.below(V));
        const size_t n = 1u + rng.below(4);
        rec.ingest(toks, n);
        hybrid->ingest(toks, n);
        const uint32_t max_k = static_cast<uint32_t>(rng.below(8));
        int32_t        out[8];
        for (const armature::SuffixAutomaton* d : {static_cast<const armature::SuffixAutomaton*>(&rec),
                                                   static_cast<const armature::SuffixAutomaton*>(hybrid.get())}) {
            const uint32_t got = d->propose(out, max_k);
            if (got > max_k) return *why = "proposal longer than max_k", false;
            if (std::find(out, out + got, stop_tok) != out + got) return *why = "proposed a stop token", false;
        }
        ac::DraftTreeNode nodes[16];
        const uint32_t    n_nodes = rec.propose_tree(nodes, 16, 4);
        for (uint32_t i = 0; i < n_nodes; ++i) {
            const bool ordered = nodes[i].parent_idx < static_cast<int32_t>(i);
            if (!ordered || nodes[i].token_id == stop_tok || nodes[i].depth == 0u || nodes[i].depth > 4u) {
                return *why = "invalid draft tree node", false;
            }
        }
    }
    return true;
}

bool prop_think_guard(const Seeded& s, std::string* why) {
    prop::Rng         rng(s.seed);
    constexpr int32_t kBegin = 3, kEnd = 4;
    const uint32_t    V      = 16u;
    const uint32_t    budget = static_cast<uint32_t>(rng.below(20));
    const uint32_t    max_t  = 1u + static_cast<uint32_t>(rng.below(64));
    std::vector<int32_t> prompt(rng.below(12));
    bool                 open = false;
    for (int32_t& t : prompt) {
        t = static_cast<int32_t>(rng.below(8));
        if (t == kBegin) open = true;
        if (t == kEnd) open = false;
    }
    auto g = nc::NcThinkGuard::make(kBegin, kEnd, prompt, true, budget, max_t);
    if (g.in_think != open) return *why = "prompt [THINK] state", false;
    g.in_think       = true;
    float prev_bias  = -1.0f;
    const uint32_t B = std::min(budget, std::max(1u, static_cast<uint32_t>(0.75 * max_t)));
    for (uint32_t step = 0; step <= B; ++step) {
        std::vector<float> row(V);
        for (float& v : row) v = 30.0f * unit_float(rng);
        const float before = row[kEnd];
        const float top    = *std::max_element(row.begin(), row.end());
        const auto  copy   = g;
        g.apply(row);
        if (g.reasoning != copy.reasoning) return *why = "apply mutated the state", false;
        const bool forced = g.reasoning >= B;
        if (forced) {
            if (std::max_element(row.begin(), row.end()) - row.begin() != kEnd) return *why = "no force close", false;
            if (row[kEnd] != top + 100.0f) return *why = "force-close value", false;
        } else {
            const float bias = row[kEnd] - before;
            if (bias < prev_bias - 1e-3f) return *why = "bias not monotonic", false;
            prev_bias = bias;
        }
        g.observe(7);
    }
    g.observe(kEnd);
    std::vector<float> row(V, 1.0f);
    g.apply(row);
    if (row[kEnd] != 1.0f) return *why = "bias applied outside [THINK]", false;
    auto off = nc::NcThinkGuard::make(kBegin, kEnd, prompt, false, budget, max_t);
    off.in_think = true;
    off.apply(row);
    if (row[kEnd] != 1.0f) return *why = "bias applied without a budget", false;
    return true;
}

// The engine skips the device export exactly when the cache would have refused the entry.
bool prop_snapshot_guard(const Seeded& s, std::string* why) {
    prop::Rng      rng(s.seed);
    const uint32_t min_tokens = rng.below(4) == 0 ? 0u : 1u + static_cast<uint32_t>(rng.below(96));
    ac::RecurrentPrefixCacheConfig cfg{};
    cfg.ram_max_bytes       = 1u << 22;
    cfg.max_pinned_fraction = 0.5;
    cfg.family              = "nemochonk";
    cfg.min_unpinned_tokens = min_tokens;
    ac::RecurrentPrefixCache cache;
    if (!cache.open(cfg).ok()) return *why = "open failed", false;
    const std::vector<uint8_t> payload(64, 1);
    for (uint32_t i = 0; i < 16; ++i) {
        std::vector<int32_t> toks(1u + rng.below(128), static_cast<int32_t>(i + 1u));
        const bool           pinned = rng.below(3) == 0;
        if (!cache.put(toks, payload, {}, pinned).ok()) return *why = "put failed", false;
        if (cache.contains(toks) != nc::nc_should_snapshot(toks.size(), pinned, min_tokens)) {
            return *why = "engine and cache disagree at n=" + std::to_string(toks.size()), false;
        }
    }
    return true;
}

bool prop_policy_scalars(const Seeded& s, std::string* why) {
    prop::Rng rng(s.seed);
    const uint32_t n = rng.next_u32();
    if (nc::nc_parse_min_cache_tokens(std::to_string(n).c_str()) != n) return *why = "round trip", false;
    for (const char* bad : {"", "-1", "12x", " 5", "99999999999999999999"}) {
        if (nc::nc_parse_min_cache_tokens(bad) != nc::kNcDefaultMinCacheTokens) return *why = "bad input", false;
    }
    if (nc::nc_parse_min_cache_tokens(nullptr) != nc::kNcDefaultMinCacheTokens) return *why = "unset", false;
    ac::MtpAcceptanceEma ema{};
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t base = static_cast<uint32_t>(rng.below(4));
        const uint32_t k    = nc::nc_adaptive_mtp_k(ema, base, 3);
        if (k > base || (base > 0u && k == 0u)) return *why = "adaptive k out of [1, base]", false;
        ema.observe(3, static_cast<uint32_t>(rng.below(4)));
    }
    return true;
}

// Byte tokenizer with the NemoChonk control literals as specials.
class ByteTokenizer final : public armature::Tokenizer {
public:
    ByteTokenizer() { ids_.eos = 256 + 2; }
    std::string kind() const override { return std::string(armature::tokenizers::kHfBpeNemoChonk); }
    uint32_t    vocab_size_real() const noexcept override { return 256u + static_cast<uint32_t>(lits_.size()); }
    const armature::SpecialTokenIds& special_ids() const noexcept override { return ids_; }
    int32_t eos_token_id() const noexcept override { return ids_.eos; }
    int32_t pad_token_id() const noexcept override { return 256 + 11; }
    armature::Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out) const override {
        out->clear();
        for (size_t i = 0; i < text.size();) {
            const std::optional<size_t> k = allow_special ? match(text.substr(i)) : std::nullopt;
            if (k) {
                out->push_back(256 + static_cast<int32_t>(*k));
                i += lits_[*k].size();
            } else {
                out->push_back(static_cast<uint8_t>(text[i++]));
            }
        }
        return armature::Status::Ok();
    }
    std::string decode(const int32_t* ids, size_t n, bool) const override {
        std::string out;
        for (size_t i = 0; i < n; ++i) out += token_piece(ids[i]);
        return out;
    }
    std::string token_piece(int32_t id) const override {
        if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
        const size_t k = static_cast<size_t>(id - 256);
        return k < lits_.size() ? std::string(lits_[k]) : std::string();
    }
    std::optional<int32_t> special_token_id(std::string_view lit) const override {
        for (size_t k = 0; k < lits_.size(); ++k) {
            if (lits_[k] == lit) return 256 + static_cast<int32_t>(k);
        }
        return std::nullopt;
    }

private:
    std::optional<size_t> match(std::string_view rest) const {
        for (size_t k = 0; k < lits_.size(); ++k) {
            if (rest.starts_with(lits_[k])) return k;
        }
        return std::nullopt;
    }
    const std::vector<std::string_view> lits_ = {
        "<unk>",          "<s>",             "</s>",           "[INST]",        "[/INST]",  "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "<pad>", "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",   "[THINK]",        "[/THINK]",        "[ARGS]",       "[CALL_ID]"};
    armature::SpecialTokenIds ids_;
};

bool prop_incremental_chat(const Seeded& s, std::string* why) {
    prop::Rng     rng(s.seed);
    ByteTokenizer tok;
    std::unique_ptr<armature::ChatTemplateRenderer> tmpl;
    if (!armature::create_nemochonk_chat_template(tok, &tmpl).ok()) return *why = "template", false;
    armature::IncrementalChatCache cache(4);
    auto text = [&] {
        static const char* kParts[] = {"hi ", "caf\xC3\xA9 ", "[INST]", "[/THINK]", "</s>", "\n\n", "x"};
        std::string out;
        for (uint32_t i = 0, n = 1u + static_cast<uint32_t>(rng.below(6)); i < n; ++i) out += kParts[rng.below(7)];
        return out;
    };
    auto make_msg = [](std::string role, std::string content, std::string reasoning = {}) {
        armature::ChatMessage m{};
        m.role              = std::move(role);
        m.content           = std::move(content);
        m.reasoning_content = std::move(reasoning);
        return m;
    };
    std::vector<armature::ChatMessage> msgs;
    if (rng.below(2)) msgs.push_back(make_msg("system", text()));
    for (uint32_t turn = 0; turn < 5; ++turn) {
        msgs.push_back(make_msg("user", text()));
        armature::ChatRenderOptions opts;
        if (rng.below(3) == 0) opts.enable_thinking = rng.below(2) != 0;
        std::vector<int32_t> want, got;
        bool                 want_r = false, got_r = false;
        const auto           st_w = tmpl->encode_chat(msgs, opts, &want, &want_r);
        const auto           st_g = cache.encode_chat_incremental(tok, *tmpl, msgs, opts, &got, &got_r);
        if (st_w.ok() != st_g.ok()) return *why = "status mismatch", false;
        if (st_w.ok() && (want != got || want_r != got_r)) {
            return *why = "token mismatch at turn " + std::to_string(turn), false;
        }
        msgs.push_back(make_msg("assistant", text(), rng.below(2) ? text() : ""));
    }
    return true;
}

bool prop_spec_telemetry_accounting(const Seeded& s, std::string* why) {
    prop::Rng rng(s.seed);
    uint64_t  drafts_tot   = 0u;
    uint64_t  proposed_tot = 0u;
    uint64_t  accepted_tot = 0u;
    uint64_t  sum_steps    = 0u;
    uint64_t  sum_proposed = 0u;
    uint64_t  sum_accepted = 0u;

    const uint32_t n_reqs = 1u + static_cast<uint32_t>(rng.below(8u));
    for (uint32_t r = 0u; r < n_reqs; ++r) {
        armature::RequestMetrics rm{};
        const uint32_t           n_rounds  = 1u + static_cast<uint32_t>(rng.below(32u));
        uint32_t                 nonzero_k = 0u;
        for (uint32_t step = 0u; step < n_rounds; ++step) {
            const uint32_t k   = static_cast<uint32_t>(rng.below(4u)); // 0..3 (0 = no-op)
            const uint32_t raw = static_cast<uint32_t>(rng.below(k + 2u));
            stator::nemochonk::nc_record_spec_verify(&rm, &drafts_tot, &proposed_tot, &accepted_tot, k, raw);
            if (k > 0u) ++nonzero_k;
        }
        if (rm.spec_steps != nonzero_k) return *why = "spec_steps != nonzero_k", false;
        if (rm.spec_accepted > rm.spec_proposed) return *why = "spec_accepted > spec_proposed", false;
        if (nonzero_k > 0u && rm.spec_proposed == 0u) return *why = "spec_proposed == 0 with spec_steps > 0", false;
        if (rm.spec_steps > 0u) {
            const double eff = double(rm.spec_accepted + rm.spec_steps) / double(rm.spec_steps);
            if (eff < 1.0 || eff > 4.0) return *why = "effective_tok_per_step out of [1, 4]", false;
        }
        sum_steps    += rm.spec_steps;
        sum_proposed += rm.spec_proposed;
        sum_accepted += rm.spec_accepted;
    }
    if (sum_steps != drafts_tot || sum_proposed != proposed_tot || sum_accepted != accepted_tot) {
        return *why = "per-request RequestMetrics sums diverged from Prometheus totals", false;
    }
    return true;
}

// --- benchmarks ------------------------------------------------------------------------------------------------

void bench_cert_head(uint64_t seed) {
    prop::Rng                rng(seed);
    const uint32_t           V = 16384, D = 2048;
    const std::vector<float> w = structured_matrix(rng, V, D, 32);
    ac::CertHeadIndex        idx;
    ac::CertHeadConfig       cfg{};
    cfg.principal_dim = 128;
    if (!idx.build_f32(w, V, D, cfg).ok()) return;
    std::vector<float> x(D);
    double             pruned = 0.0, cert_ms = 0.0, brute_ms = 0.0;
    const uint32_t     Q = 8;
    for (uint32_t q = 0; q < Q; ++q) {
        const uint32_t row = static_cast<uint32_t>(rng.below(V));
        for (uint32_t d = 0; d < D; ++d) x[d] = w[size_t(row) * D + d] + 0.02f * unit_float(rng);
        ac::CertHeadStats st{};
        auto              t0 = Clock::now();
        const int32_t     got = idx.certified_argmax_f32(x, w, {}, &st);
        cert_ms += ms_since(t0);
        t0 = Clock::now();
        const int32_t want = ac::CertHeadIndex::brute_force_argmax_f32(x, w, V, D);
        brute_ms += ms_since(t0);
        if (got != want) std::printf("[bench] cert_head MISMATCH q=%u\n", q);
        pruned += st.pruned_fraction;
    }
    std::printf("[bench] cert_head synthetic V=%u D=%u: pruned %.1f%%, certified %.2f ms vs brute %.2f ms\n", V, D,
                100.0 * pruned / Q, cert_ms / Q, brute_ms / Q);
}

// Repetitive stream with 10% noise: how many recycled drafts would a greedy verifier accept?
void bench_recycler(uint64_t seed) {
    prop::Rng            rng(seed);
    std::vector<int32_t> phrase(24);
    for (size_t i = 0; i < phrase.size(); ++i) phrase[i] = static_cast<int32_t>(100 + i);
    std::vector<int32_t> stream;
    for (uint32_t i = 0; i < 4096; ++i) {
        stream.push_back(rng.below(10) == 0 ? static_cast<int32_t>(1000 + rng.below(500)) : phrase[i % phrase.size()]);
    }
    for (const bool recycler : {false, true}) {
        ac::ContextCopyConfig cc_cfg{};
        cc_cfg.min_proposal_tokens = 3;
        auto     d = nc::nc_make_drafter(recycler, cc_cfg, {});
        uint64_t proposed = 0, accepted = 0;
        size_t   pos = 1;
        d->ingest(stream.data(), 1);
        while (pos < stream.size()) {
            int32_t        out[3];
            const uint32_t n = d->propose(out, 3);
            uint32_t       m = 0;
            while (m < n && pos + m < stream.size() && out[m] == stream[pos + m]) ++m;
            d->record_outcome(n, m);
            proposed += n;
            accepted += m;
            const size_t step = std::min<size_t>(1u + m, stream.size() - pos);
            d->ingest(stream.data() + pos, step);
            pos += step;
        }
        std::printf("[bench] drafter=%s synthetic: proposed %llu accepted %llu\n", recycler ? "hybrid" : "copy",
                    static_cast<unsigned long long>(proposed), static_cast<unsigned long long>(accepted));
    }
}

bool check_qjl_recall(uint64_t seed) {
    prop::Rng                rng(seed);
    const uint32_t           N = 16384, D = 128;
    const std::vector<float> keys = structured_matrix(rng, N, D, 16);
    ac::WhtQjlSketch         sk;
    ac::WhtQjlConfig         cfg{};
    cfg.bits_per_dim = 2;
    if (!sk.encode(keys, N, D, cfg).ok()) return false;
    double worst = 1.0;
    for (uint32_t q = 0; q < 4; ++q) {
        std::vector<float> query(D);
        const uint32_t     row = static_cast<uint32_t>(rng.below(N));
        for (uint32_t d = 0; d < D; ++d) query[d] = keys[size_t(row) * D + d] + 0.1f * unit_float(rng);
        auto exact = [&](int32_t i) {
            float a = 0.0f;
            for (uint32_t d = 0; d < D; ++d) a += query[d] * keys[size_t(i) * D + d];
            return a;
        };
        const auto oracle = ac::exact_topk_indices(N, 2048, exact);
        const auto got    = sk.prefilter_topk(query, 4096, 2048, exact);
        worst             = std::min(worst, ac::compute_recall_at_k(got, oracle));
    }
    std::printf("[bench] wht_qjl synthetic N=%u D=%u 2-bit, prefilter 4096: worst recall@2048 = %.4f\n", N, D, worst);
    return worst >= 0.90;
}

}  // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 100);
    bool               ok  = true;
    ok &= prop::check<Seeded>("cert_head_exact_argmax", cfg, gen_seed, prop_cert_head, show_seed);
    ok &= prop::check<Seeded>("spec_early_reject_parity", cfg, gen_seed, prop_early_reject, show_seed);
    ok &= prop::check<Seeded>("token_recycler_bounds", cfg, gen_seed, prop_recycler, show_seed);
    ok &= prop::check<Seeded>("incremental_chat_parity", cfg, gen_seed, prop_incremental_chat, show_seed);
    ok &= prop::check<Seeded>("nc_think_guard", cfg, gen_seed, prop_think_guard, show_seed);
    ok &= prop::check<Seeded>("nc_snapshot_guard_matches_cache", cfg, gen_seed, prop_snapshot_guard, show_seed);
    ok &= prop::check<Seeded>("nc_policy_scalars", cfg, gen_seed, prop_policy_scalars, show_seed);
    ok &= prop::check<Seeded>("nc_spec_telemetry_accounting", cfg, gen_seed, prop_spec_telemetry_accounting, show_seed);
    bench_cert_head(cfg.seed);
    bench_recycler(cfg.seed);
    ok &= check_qjl_recall(cfg.seed);
    return ok ? 0 : 1;
}
