#pragma once

// src/cache/kv_admission.hpp — Page-headroom admission rule for schedulers on a paged KV pool (pure C++20, header-only).
// A request admitted without room for its prompt would run the pool dry and fail requests that are already decoding, so
// it waits in the queue instead while any other request is running.

#include <cstdint>

namespace stator::cache {

constexpr uint64_t kv_pages_for(uint64_t tokens, uint32_t page_tokens) noexcept {
    return page_tokens == 0u ? 0u : (tokens + page_tokens - 1u) / page_tokens;
}

// Pages an admitted request still has to allocate before its first generated token is committed.
constexpr uint64_t kv_outstanding_pages(uint32_t prompt_len, uint64_t held_pages, uint32_t page_tokens) noexcept {
    const uint64_t want = kv_pages_for(uint64_t(prompt_len) + 1u, page_tokens);
    return want > held_pages ? want - held_pages : 0u;
}

// Obtainable pages required to admit `prompt_len` next to `n_active` requests: its prompt and first token, what the
// admitted requests have yet to allocate (`outstanding`), and one growth page per request including the new one.
// Cached prefixes are not credited (the lookup happens later), so the rule errs towards waiting.
constexpr uint64_t kv_admission_pages(uint32_t prompt_len, uint32_t n_active, uint64_t outstanding,
                                      uint32_t page_tokens) noexcept {
    return kv_outstanding_pages(prompt_len, 0u, page_tokens) + outstanding + uint64_t(n_active) + 1u;
}

// A request that would run alone is always admitted: waiting cannot free more pages for it.
constexpr bool kv_admit(uint32_t n_active, uint64_t required_pages, uint64_t obtainable_pages) noexcept {
    return n_active == 0u || required_pages <= obtainable_pages;
}

}  // namespace stator::cache
