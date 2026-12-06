// src/cache/suffix_automaton.cpp — Stage-0 <5 us Online Suffix Automaton Prompt-Lookup Drafter
// Implements `stator::SuffixAutomaton` from include/stator/engine.hpp (family-agnostic token-history drafter).
// Zero GPU overhead; cascades into the family's learned drafter on miss or hysteresis cooldown.

#include "suffix_automaton.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace stator {

namespace {

class SuffixAutomatonImpl final : public SuffixAutomaton {
public:
    SuffixAutomatonImpl(uint32_t min_ngram,
                        uint32_t confident_match,
                        uint32_t max_copy_k,
                        uint32_t cooldown_steps,
                        std::vector<int32_t> stop_token_ids)
        : min_ngram_(std::max<uint32_t>(1u, min_ngram)),
          confident_match_(std::max(min_ngram_, confident_match)),
          max_copy_k_(std::max<uint32_t>(1u, max_copy_k)),
          cooldown_steps_(cooldown_steps),
          stop_token_ids_(std::move(stop_token_ids)) {
        reset();
    }

    void reset() override {
        tokens_.clear();
        states_.clear();
        states_.reserve(1024);
        State root{};
        root.len        = 0;
        root.link       = -1;
        root.latest_end = -1;
        root.match_len  = 0;
        root.match_end  = -1;
        states_.push_back(std::move(root));
        last_                     = 0;
        consecutive_full_rejects_ = 0;
        cooldown_remaining_       = 0;
        hysteresis_bonus_         = 0;
    }

    void ingest(const int32_t* tokens, size_t count) override {
        if (!tokens || count == 0) return;
        tokens_.reserve(tokens_.size() + count);
        states_.reserve(states_.size() + count * 2);
        for (size_t i = 0; i < count; ++i) {
            extend(tokens[i]);
        }
    }

    uint32_t propose(int32_t* out_draft_ids, uint32_t max_k) const override {
        if (!out_draft_ids || max_k == 0 || tokens_.empty()) return 0;

        const State& st = states_[static_cast<size_t>(last_)];
        const uint32_t mlen = st.match_len;
        const int64_t  mend = st.match_end;
        if (mend < 0) return 0;

        if (cooldown_remaining_ > 0 && mlen < confident_match_) {
            return 0;
        }
        const uint32_t req_min = min_ngram_ + hysteresis_bonus_;
        if (mlen < req_min) {
            return 0;
        }

        const size_t start = static_cast<size_t>(mend) + 1;
        if (start >= tokens_.size()) {
            return 0;
        }

        uint32_t limit = std::min({max_k, max_copy_k_,
                                   static_cast<uint32_t>(tokens_.size() - start)});
        if (mlen < confident_match_) {
            limit = std::min(limit, std::max<uint32_t>(4u, mlen));
        }

        uint32_t emitted = 0;
        for (uint32_t i = 0; i < limit; ++i) {
            const int32_t tok = tokens_[start + i];
            // Always truncate strictly before a family stop / EOS token.
            if (std::find(stop_token_ids_.begin(), stop_token_ids_.end(), tok) != stop_token_ids_.end()) {
                break;
            }
            out_draft_ids[emitted++] = tok;
        }
        return emitted;
    }

    void record_outcome(uint32_t proposed, uint32_t accepted) override {
        if (proposed == 0) {
            if (cooldown_remaining_ > 0) {
                --cooldown_remaining_;
            }
            return;
        }

        if (accepted == 0) {
            ++consecutive_full_rejects_;
            if (consecutive_full_rejects_ >= 2) {
                cooldown_remaining_ = cooldown_steps_;
                hysteresis_bonus_   = std::min<uint32_t>(hysteresis_bonus_ + 2u, 6u);
            }
        } else {
            consecutive_full_rejects_ = 0;
            cooldown_remaining_       = 0;
            hysteresis_bonus_         = 0;
        }
    }

private:
    struct State {
        uint32_t len        = 0;
        int32_t  link       = -1;
        int64_t  latest_end = -1; // Most recent position where this equivalence class ended
        uint32_t match_len  = 0;  // Longest earlier suffix length at creation of this state
        int64_t  match_end  = -1; // Earlier ending index (< pos) for that longest suffix

        // Small-buffer optimization: most SAM states have <= 2 outgoing transitions.
        // Open-addressed power-of-2 flat hash table for overflow transitions (O(1) lookup).
        static constexpr int32_t kEmptyKey = std::numeric_limits<int32_t>::min();
        struct Entry {
            int32_t key = kEmptyKey;
            int32_t val = -1;
        };
        uint8_t  inline_count   = 0;
        uint32_t overflow_count = 0;
        std::array<std::pair<int32_t, int32_t>, 2> inline_next{};
        std::vector<Entry>                         overflow_ht;

        static inline uint32_t hash_key(int32_t c) noexcept {
            return static_cast<uint32_t>(c) * 2654435761u;
        }

        void rehash_overflow(size_t new_cap) {
            std::vector<Entry> fresh(new_cap);
            const uint32_t mask = static_cast<uint32_t>(new_cap - 1u);
            for (const auto& e : overflow_ht) {
                if (e.key == kEmptyKey) continue;
                uint32_t idx = hash_key(e.key) & mask;
                while (fresh[idx].key != kEmptyKey) {
                    idx = (idx + 1u) & mask;
                }
                fresh[idx] = e;
            }
            overflow_ht.swap(fresh);
        }

        int32_t find_next(int32_t c) const noexcept {
            for (uint8_t i = 0; i < inline_count; ++i) {
                if (inline_next[i].first == c) return inline_next[i].second;
            }
            const size_t cap = overflow_ht.size();
            if (cap == 0u) return -1;
            const uint32_t mask = static_cast<uint32_t>(cap - 1u);
            uint32_t idx = hash_key(c) & mask;
            while (true) {
                const Entry& e = overflow_ht[idx];
                if (e.key == c) return e.val;
                if (e.key == kEmptyKey) return -1;
                idx = (idx + 1u) & mask;
            }
        }

        void set_next(int32_t c, int32_t target) {
            for (uint8_t i = 0; i < inline_count; ++i) {
                if (inline_next[i].first == c) {
                    inline_next[i].second = target;
                    return;
                }
            }
            if (inline_count < 2 && overflow_ht.empty()) {
                inline_next[inline_count++] = {c, target};
                return;
            }
            if (overflow_ht.empty()) {
                overflow_ht.resize(8u);
            } else if ((static_cast<size_t>(overflow_count) + 1u) * 10u >= overflow_ht.size() * 7u) {
                rehash_overflow(overflow_ht.size() * 2u);
            }
            const uint32_t mask = static_cast<uint32_t>(overflow_ht.size() - 1u);
            uint32_t idx = hash_key(c) & mask;
            while (true) {
                Entry& e = overflow_ht[idx];
                if (e.key == c) {
                    e.val = target;
                    return;
                }
                if (e.key == kEmptyKey) {
                    e.key = c;
                    e.val = target;
                    ++overflow_count;
                    return;
                }
                idx = (idx + 1u) & mask;
            }
        }
    };

    void extend(int32_t c) {
        const int64_t pos = static_cast<int64_t>(tokens_.size());
        tokens_.push_back(c);

        const int32_t cur = static_cast<int32_t>(states_.size());
        State cur_st{};
        cur_st.len        = states_[static_cast<size_t>(last_)].len + 1u;
        cur_st.link       = 0;
        cur_st.latest_end = pos;
        cur_st.match_len  = 0;
        cur_st.match_end  = -1;
        states_.push_back(std::move(cur_st));

        int32_t p = last_;
        while (p != -1 && states_[static_cast<size_t>(p)].find_next(c) == -1) {
            states_[static_cast<size_t>(p)].set_next(c, cur);
            p = states_[static_cast<size_t>(p)].link;
        }

        if (p == -1) {
            states_[static_cast<size_t>(cur)].link      = 0;
            states_[static_cast<size_t>(cur)].match_len = 0;
            states_[static_cast<size_t>(cur)].match_end = -1;
        } else {
            const int32_t q = states_[static_cast<size_t>(p)].find_next(c);
            if (states_[static_cast<size_t>(p)].len + 1u == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(cur)].link      = q;
                states_[static_cast<size_t>(cur)].match_len = states_[static_cast<size_t>(q)].len;
                states_[static_cast<size_t>(cur)].match_end = states_[static_cast<size_t>(q)].latest_end;
                states_[static_cast<size_t>(q)].latest_end  = pos;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                State cl = states_[static_cast<size_t>(q)];
                cl.len = states_[static_cast<size_t>(p)].len + 1u;
                const int64_t prev_end = cl.latest_end;
                cl.latest_end = pos;
                states_.push_back(std::move(cl));

                while (p != -1 && states_[static_cast<size_t>(p)].find_next(c) == q) {
                    states_[static_cast<size_t>(p)].set_next(c, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link        = clone;
                states_[static_cast<size_t>(cur)].link      = clone;
                states_[static_cast<size_t>(cur)].match_len = states_[static_cast<size_t>(clone)].len;
                states_[static_cast<size_t>(cur)].match_end = prev_end;
            }
        }

        last_ = cur;
    }

    uint32_t min_ngram_;
    uint32_t confident_match_;
    uint32_t max_copy_k_;
    uint32_t cooldown_steps_;
    std::vector<int32_t> stop_token_ids_;

    std::vector<int32_t> tokens_;
    std::vector<State>   states_;
    int32_t              last_                     = 0;
    uint32_t             consecutive_full_rejects_ = 0;
    uint32_t             cooldown_remaining_       = 0;
    uint32_t             hysteresis_bonus_         = 0;
};

} // namespace

std::unique_ptr<SuffixAutomaton> SuffixAutomaton::create(uint32_t min_ngram,
                                                         uint32_t confident_match,
                                                         uint32_t max_copy_k,
                                                         uint32_t cooldown_steps) {
    return cache::create_suffix_automaton(min_ngram, confident_match, max_copy_k, cooldown_steps, {});
}

namespace cache {

std::unique_ptr<SuffixAutomaton> create_suffix_automaton(uint32_t min_ngram,
                                                         uint32_t confident_match,
                                                         uint32_t max_copy_k,
                                                         uint32_t cooldown_steps,
                                                         std::vector<int32_t> stop_token_ids) {
    return std::make_unique<SuffixAutomatonImpl>(min_ngram, confident_match, max_copy_k, cooldown_steps,
                                                 std::move(stop_token_ids));
}

} // namespace cache

} // namespace stator
