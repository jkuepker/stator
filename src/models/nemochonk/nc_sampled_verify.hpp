#pragma once

// src/models/nemochonk/nc_sampled_verify.hpp — host-side T > 0 draft proposal + verification (pure C++20).
//
// Two sampling laws, never mixed within a request:
//   * Independent (default): drafts are drawn from `q` with the request's stateful RNG and verified by exact
//     rejection sampling (`spec_reject_step`).
//   * Keyed Gumbel-Max (`STATOR_SPEC_GUMBEL_KEYED=1`): every draw, draft or target, is a pure function of
//     (seed, position of the emitted token). Such drafts are coupled to the target draw and are COMPARE-ONLY:
//     they never reach `spec_reject_step`. `*rng_state` holds the request seed and is never advanced.
//
// All distributions are built into reusable buffers: no steady-state heap allocation.

#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace stator::nemochonk {

struct NcDistScratch {
    armature::cache::TargetDistScratch build;
    armature::cache::SparseDist        p;
};

// Draft distributions of one speculative round. `q` is only ever grown so entry capacity is reused; `count`
// is the number of live entries. `coupled` marks Gumbel-keyed drafts, which carry no `q`.
struct NcDraftLaw {
    std::vector<armature::cache::SparseDist> q;
    uint32_t                                 count   = 0;
    bool                                     coupled = false;

    void begin(bool gumbel_keyed) noexcept {
        count   = 0;
        coupled = gumbel_keyed;
    }
    void clear() noexcept { count = 0; }
};

// One draw from an already-built distribution for the token emitted at sequence position `pos`.
inline int32_t nc_draw(const armature::cache::SparseDist& d, bool keyed, uint64_t* rng_state, uint64_t pos) noexcept {
    const int32_t tok = keyed ? armature::cache::sample_dist_keyed(d, *rng_state, pos)
                              : armature::cache::sample_dist(d, rng_state);
    return tok >= 0 ? tok : 0;
}

// Plain T > 0 sample of one logits row.
inline int32_t nc_sample_target(std::span<const float> logits, const armature::SamplingParams& sp, bool keyed,
                                uint64_t* rng_state, uint64_t pos, NcDistScratch& s) {
    armature::cache::build_target_dist_into(logits.data(), logits.size(), sp, s.build, s.p,
                                            /*zero_top_p_keeps_one=*/true);
    return nc_draw(s.p, keyed, rng_state, pos);
}

// Proposes the draft token for position `pos` under `law` (set up by `law.begin`).
inline int32_t nc_propose_draft(std::span<const float> logits, const armature::SamplingParams& draft_sp,
                                bool zero_top_p_keeps_one, uint64_t* rng_state, uint64_t pos, NcDistScratch& s,
                                NcDraftLaw& law) {
    if (!law.coupled && law.q.size() <= law.count) law.q.emplace_back();
    armature::cache::SparseDist& d = law.coupled ? s.p : law.q[law.count];
    armature::cache::build_target_dist_into(logits.data(), logits.size(), draft_sp, s.build, d, zero_top_p_keeps_one);
    const int32_t tok = nc_draw(d, law.coupled, rng_state, pos);
    if (d.entries.empty()) d.entries.push_back(armature::cache::ProbEntry{tok, 1.0});
    if (!law.coupled) ++law.count;
    return tok;
}

// Verifies `drafts` lazily, one row at a time, stopping at the first mismatch. `row(j)` returns the (already
// guarded) logits that emit the token at position `first_pos + j`; `observe(tok)` is called for every accepted
// or replacement token before the next row is requested. `emitted` must hold `drafts.size() + 1` tokens.
// Returns the number of accepted drafts `m`; `emitted[0 .. m]` are valid.
// Compare-only whenever `keyed` or `law.coupled`; otherwise drafts without a recorded `q` are discarded.
template <class RowFn, class ObserveFn>
uint32_t nc_verify_sampled(std::span<const int32_t> drafts, const NcDraftLaw& law, const armature::SamplingParams& sp,
                           bool zero_top_p_keeps_one, bool keyed, uint64_t* rng_state, uint64_t first_pos,
                           NcDistScratch& s, int32_t* emitted, RowFn&& row, ObserveFn&& observe) {
    const bool     compare_only = keyed || law.coupled;
    const uint32_t K            = static_cast<uint32_t>(drafts.size());
    const uint32_t usable       = compare_only ? K : std::min<uint32_t>(K, law.count);
    const auto     build        = [&](uint32_t j) {
        const std::span<const float> logits = row(j);
        armature::cache::build_target_dist_into(logits.data(), logits.size(), sp, s.build, s.p,
                                                zero_top_p_keeps_one);
    };
    for (uint32_t j = 0; j < usable; ++j) {
        build(j);
        int32_t tok      = 0;
        bool    accepted = false;
        if (compare_only) {
            tok      = nc_draw(s.p, /*keyed=*/true, rng_state, first_pos + j);
            accepted = (tok == drafts[j]);
        } else {
            accepted = armature::cache::spec_reject_step(s.p, law.q[j], drafts[j], rng_state, &tok);
        }
        emitted[j] = tok;
        observe(tok);
        if (!accepted) return j;
    }
    build(usable);
    emitted[usable] = nc_draw(s.p, compare_only, rng_state, first_pos + usable);
    return usable;
}

} // namespace stator::nemochonk
