// tests/property/prop_wave11_subframe.cpp — Wave 11 `armature` adoption, pure CPU (no GPU):
//   * unified request seed resolution,
//   * zero-allocation `TargetDistScratch` reuse,
//   * NemoChonk sampled verify: default path identical to the allocating reference, keyed Gumbel-Max drafts are
//     compare-only, and `spec=off == spec=on` at T > 0,
//   * `kl_eval` smoke check.

#include "models/nemochonk/nc_sampled_verify.hpp"
#include "prop_runner.hpp"

#include "armature/kl_eval.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

// ---- heap allocation counter ------------------------------------------------------------------------
namespace {
std::atomic<uint64_t> g_allocs{0};
}

[[gnu::noinline]] void* operator new(std::size_t n) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n != 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using armature::SamplingParams;
using armature::cache::SparseDist;
using stator::nemochonk::NcDistScratch;
using stator::nemochonk::NcDraftLaw;
using stator::prop::Rng;

constexpr uint32_t kVocab = 64;
constexpr uint32_t kMaxK  = 7;

struct Case {
    uint64_t       seed = 0;
    SamplingParams sp;
    bool           zero_top_p = true;
};

Case gen_case(Rng& r) {
    Case c;
    c.seed           = r.next_u64();
    c.sp.temperature = 0.25f + 0.05f * static_cast<float>(r.below(40));
    c.sp.top_k       = r.chance(1, 2) ? static_cast<int32_t>(r.range(1, kVocab)) : 0;
    c.sp.top_p       = r.chance(1, 2) ? 0.5f + 0.01f * static_cast<float>(r.below(50)) : 1.0f;
    c.sp.min_p       = r.chance(1, 4) ? 0.05f : 0.0f;
    if (r.chance(1, 4)) c.sp.logit_bias.emplace_back(static_cast<int32_t>(r.below(kVocab)), 2.0f);
    c.zero_top_p = r.chance(1, 2);
    return c;
}

std::string show_case(const Case& c) {
    return "seed=" + stator::prop::hex64(c.seed) + " T=" + std::to_string(c.sp.temperature) +
           " top_k=" + std::to_string(c.sp.top_k) + " top_p=" + std::to_string(c.sp.top_p) +
           " min_p=" + std::to_string(c.sp.min_p);
}

// A toy model: the logits emitting position `n` are a pure function of the `n` preceding tokens.
void model_logits(std::span<const int32_t> history, std::vector<float>& out) {
    uint64_t h = 0x5757ULL;
    for (int32_t t : history) h = armature::splitmix64_mix(h ^ static_cast<uint64_t>(t + 1));
    out.resize(kVocab);
    for (uint32_t v = 0; v < kVocab; ++v) {
        const uint64_t z = armature::splitmix64_mix(h + v * 0x9E3779B97F4A7C15ULL);
        out[v]           = static_cast<float>(z % 1024u) / 256.0f;
    }
}

bool same_dist(const SparseDist& a, const SparseDist& b) {
    if (a.entries.size() != b.entries.size()) return false;
    for (size_t i = 0; i < a.entries.size(); ++i) {
        if (a.entries[i].id != b.entries[i].id || a.entries[i].prob != b.entries[i].prob) return false;
    }
    return true;
}

// ---- properties -------------------------------------------------------------------------------------
bool prop_seed_resolution(const Case& c, std::string* why) {
    SamplingParams sp = c.sp;
    sp.has_seed       = true;
    for (uint64_t s : {uint64_t{0}, c.seed, UINT64_MAX}) {
        sp.seed = s;
        if (armature::resolve_request_seed(sp, c.seed) != s) {
            *why = "explicit seed not preserved";
            return false;
        }
    }
    sp.has_seed = false;
    std::unordered_set<uint64_t> seen;
    for (uint64_t id = 0; id < 512; ++id) {
        const uint64_t got = armature::resolve_request_seed(sp, id);
        if (got != armature::resolve_request_seed(sp, id) || !seen.insert(got).second) {
            *why = "unseeded ids must resolve stably and distinctly";
            return false;
        }
    }
    if (armature::resolve_request_seed(sp, 7, c.seed) == armature::resolve_request_seed(sp, 7, c.seed + 1)) {
        *why = "process entropy must change the unseeded seed";
        return false;
    }
    return true;
}

bool prop_scratch_reuse(const Case& c, std::string* why) {
    Rng                r(c.seed);
    NcDistScratch      s;
    std::vector<float> logits(kVocab);
    s.build.reserve(kVocab);
    s.p.entries.reserve(kVocab);
    for (int it = 0; it < 8; ++it) {
        for (float& v : logits) v = static_cast<float>(r.below(512)) / 64.0f;
        const SparseDist ref = armature::cache::build_target_dist(std::span<const float>(logits), c.sp, c.zero_top_p);
        const uint64_t   before = g_allocs.load();
        armature::cache::build_target_dist_into(logits.data(), logits.size(), c.sp, s.build, s.p, c.zero_top_p);
        if (g_allocs.load() != before) {
            *why = "build_target_dist_into allocated";
            return false;
        }
        if (!same_dist(ref, s.p)) {
            *why = "scratch build differs from build_target_dist";
            return false;
        }
    }
    return true;
}

// The default (independent) law must reproduce the pre-Wave-11 loop token for token and RNG step for RNG step.
bool prop_independent_matches_reference(const Case& c, std::string* why) {
    Rng            r(c.seed);
    const uint32_t K          = static_cast<uint32_t>(r.range(1, kMaxK));
    SamplingParams draft_sp   = c.sp;
    draft_sp.temperature      = c.sp.temperature * 0.85f;
    uint64_t       rng_new    = c.seed;
    uint64_t       rng_ref    = c.seed;
    NcDistScratch  s;
    NcDraftLaw     law;
    std::vector<SparseDist>         q_ref;
    std::vector<int32_t>            drafts;
    std::vector<std::vector<float>> rows(K + 1u);
    std::vector<float>              logits;
    std::vector<int32_t>            history{1, 2, 3};

    for (int round = 0; round < 4; ++round) {  // reuses `law` entries across rounds
        law.begin(false);
        q_ref.clear();
        drafts.clear();
        std::vector<int32_t> h = history;
        for (uint32_t d = 0; d < K; ++d) {
            model_logits(h, rows[d]);
            // Drafter sees a perturbed model so that rejections happen.
            logits = rows[d];
            logits[r.below(kVocab)] += 3.0f;
            const int32_t got = stator::nemochonk::nc_propose_draft(logits, draft_sp, c.zero_top_p, &rng_new,
                                                                    h.size(), s, law);
            q_ref.push_back(armature::cache::build_target_dist(std::span<const float>(logits), draft_sp, c.zero_top_p));
            const int32_t want = armature::cache::sample_dist(q_ref.back(), &rng_ref);
            if (got != want) {
                *why = "draft proposal differs";
                return false;
            }
            drafts.push_back(got);
            h.push_back(got);
        }
        model_logits(h, rows[K]);

        int32_t  ref[kMaxK + 1] = {};
        uint32_t m_ref          = 0;
        for (uint32_t j = 0; j < K; ++j) {
            const SparseDist p = armature::cache::build_target_dist(std::span<const float>(rows[j]), c.sp, c.zero_top_p);
            const bool       ok = armature::cache::spec_reject_step(p, q_ref[j], drafts[j], &rng_ref, &ref[j]);
            if (!ok) break;
            ++m_ref;
        }
        if (m_ref == K) {
            const SparseDist p = armature::cache::build_target_dist(std::span<const float>(rows[K]), c.sp, c.zero_top_p);
            ref[K]             = armature::cache::sample_dist(p, &rng_ref);
        }

        int32_t        got[kMaxK + 1] = {};
        const uint32_t m              = stator::nemochonk::nc_verify_sampled(
            std::span<const int32_t>(drafts), law, c.sp, c.zero_top_p, /*keyed=*/false, &rng_new, history.size(), s,
            got, [&](uint32_t j) { return std::span<const float>(rows[j]); }, [](int32_t) {});
        if (m != m_ref || !std::equal(got, got + m + 1, ref) || rng_new != rng_ref) {
            *why = "verify differs from reference";
            return false;
        }
        history.insert(history.end(), got, got + m + 1);
    }
    return true;
}

// Keyed drafts are compare-only: `spec_reject_step` advances the RNG state, which here must stay the seed.
// spec=off (one token at a time) and spec=on (arbitrary depth, arbitrary drafts) emit identical streams.
bool prop_keyed_parity(const Case& c, std::string* why) {
    constexpr size_t kTokens = 48;
    Rng              r(c.seed);
    NcDistScratch    s;
    std::vector<float>   logits;
    uint64_t             rng = c.seed;
    std::vector<int32_t> off{5, 9};
    while (off.size() < kTokens) {
        model_logits(off, logits);
        off.push_back(stator::nemochonk::nc_sample_target(logits, c.sp, /*keyed=*/true, &rng, off.size(), s));
    }

    NcDraftLaw           law;
    std::vector<int32_t> on{5, 9};
    while (on.size() < kTokens) {
        const uint32_t K = static_cast<uint32_t>(r.below(kMaxK + 1u));
        law.begin(true);
        std::vector<int32_t> drafts;
        std::vector<int32_t> h = on;
        for (uint32_t d = 0; d < K; ++d) {
            model_logits(h, logits);
            int32_t tok = stator::nemochonk::nc_propose_draft(logits, c.sp, c.zero_top_p, &rng, h.size(), s, law);
            if (r.chance(1, 4)) tok = static_cast<int32_t>(r.below(kVocab));  // bad drafter
            drafts.push_back(tok);
            h.push_back(tok);
        }
        if (law.count != 0u) {
            *why = "coupled drafts must not record q";
            return false;
        }

        std::vector<std::vector<float>> rows(K + 1u);
        h = on;
        for (uint32_t j = 0; j <= K; ++j) {
            model_logits(h, rows[j]);
            if (j < K) h.push_back(drafts[j]);
        }
        // The guardrail holds from either side: the process flag or the law's coupling tag alone suffices.
        const bool     flag = r.chance(1, 2);
        int32_t        emitted[kMaxK + 1] = {};
        const uint32_t m                  = stator::nemochonk::nc_verify_sampled(
            std::span<const int32_t>(drafts), law, c.sp, /*zero_top_p_keeps_one=*/true, flag, &rng, on.size(), s,
            emitted, [&](uint32_t j) { return std::span<const float>(rows[j]); }, [](int32_t) {});

        std::vector<SparseDist> dists;
        for (const auto& row : rows) {
            dists.push_back(armature::cache::build_target_dist(std::span<const float>(row), c.sp, true));
        }
        const auto ref = armature::cache::spec_verify_chain_keyed(drafts, dists, c.seed, on.size());
        if (ref.accepted != m || ref.emitted.size() != size_t(m) + 1u ||
            !std::equal(ref.emitted.begin(), ref.emitted.end(), emitted)) {
            *why = "lazy verify differs from spec_verify_chain_keyed";
            return false;
        }
        on.insert(on.end(), emitted, emitted + m + 1);
    }
    if (rng != c.seed) {
        *why = "keyed path advanced the RNG: spec_reject_step or sample_dist was reached";
        return false;
    }
    if (!std::equal(off.begin(), off.end(), on.begin())) {
        *why = "spec=off != spec=on";
        return false;
    }
    return true;
}

bool prop_verify_steady_state_allocs(const Case& c, std::string* why) {
    for (const bool keyed : {false, true}) {
        NcDistScratch      s;
        NcDraftLaw         law;
        std::vector<float> row;
        model_logits(std::span<const int32_t>(), row);
        int32_t  drafts[kMaxK]  = {};
        int32_t  out[kMaxK + 1] = {};
        uint64_t rng            = c.seed;
        uint64_t before         = 0;
        for (int round = 0; round < 3; ++round) {
            if (round == 1) before = g_allocs.load();
            rng = c.seed;  // identical rounds: warmup sizes every buffer
            law.begin(keyed);
            for (uint32_t d = 0; d < kMaxK; ++d) {
                drafts[d] = stator::nemochonk::nc_propose_draft(row, c.sp, c.zero_top_p, &rng, d, s, law);
            }
            (void)stator::nemochonk::nc_verify_sampled(
                std::span<const int32_t>(drafts), law, c.sp, c.zero_top_p, keyed, &rng, 0u, s, out,
                [&](uint32_t) { return std::span<const float>(row); }, [](int32_t) {});
        }
        if (g_allocs.load() != before) {
            *why = keyed ? "keyed round allocated after warmup" : "independent round allocated after warmup";
            return false;
        }
    }
    return true;
}

bool kl_eval_smoke() {
    armature::TopKLogprobRow a;
    a.entries = {{1, std::log(0.7)}, {2, std::log(0.2)}};
    armature::TopKLogprobRow b;
    b.entries = {{1, std::log(0.2)}, {2, std::log(0.7)}};
    const std::vector<armature::TopKLogprobRow> ref{a};
    const std::vector<armature::TopKLogprobRow> other{b};
    const auto same = armature::eval_topk_kl(ref, ref);
    const auto diff = armature::eval_topk_kl(ref, other);
    const bool ok   = same.ok() && std::abs(same.mean_kl) < 1e-9 && same.top1_matches == 1u && diff.ok() &&
                    diff.mean_kl > 0.1 && diff.top1_matches == 0u;
    std::printf("[prop] %s kl_eval smoke\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const auto cfg = stator::prop::config_from_args(argc, argv, 100);
    stator::prop::print_banner("wave11_subframe", cfg);
    bool       ok  = kl_eval_smoke();
    const auto run = [&](const char* name, bool (*prop)(const Case&, std::string*)) {
        ok = stator::prop::check<Case>(name, cfg, gen_case, prop, show_case) && ok;
    };
    run("seed_resolution", prop_seed_resolution);
    run("target_dist_scratch_reuse", prop_scratch_reuse);
    run("independent_verify_matches_reference", prop_independent_matches_reference);
    run("keyed_compare_only_parity", prop_keyed_parity);
    run("verify_steady_state_allocs", prop_verify_steady_state_allocs);
    return ok ? 0 : 1;
}
