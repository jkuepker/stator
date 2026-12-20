#pragma once

// src/cache/suffix_automaton.hpp — Forwards to `armature::cache::create_suffix_automaton`.

#include "armature/cache.hpp"
#include "stator/engine.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace stator::cache {

inline std::unique_ptr<SuffixAutomaton> create_suffix_automaton(uint32_t min_ngram,
                                                                uint32_t confident_match,
                                                                uint32_t max_copy_k,
                                                                uint32_t cooldown_steps,
                                                                std::vector<int32_t> stop_token_ids) {
    return armature::cache::create_suffix_automaton(
        min_ngram, confident_match, max_copy_k, cooldown_steps, std::move(stop_token_ids));
}

} // namespace stator::cache
