#pragma once

// src/cache/blake3.hpp — Forwards BLAKE3 core to `armature` (`third_party/armature/src/cache/blake3.hpp`)
// while preserving Stator's cache-key helper functions.

#include "stator/kv_cache.hpp"
#include "../../third_party/armature/src/cache/blake3.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace stator::cache {

using Blake3Hasher = armature::cache::detail::Blake3Hasher;
using armature::cache::blake3_hash;
using armature::cache::hash_to_hex;

// Leaf entry key. MUST equal the key `armature::cache::RadixPrefixTree` derives internally for
// `insert_leaf_snapshot` (page-chain hashes are owned by armature and never recomputed in stator).
inline Hash256 compute_leaf_tail_hash(const int32_t* token_ids,
                                      uint32_t prompt_len,
                                      const Hash256& build_fp) noexcept {
    return armature::cache::hash_leaf_entry(build_fp, token_ids, prompt_len);
}

inline bool hex_to_hash(std::string_view hex, Hash256* out) noexcept {
    if (hex.size() != 64 || out == nullptr) return false;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nibble(hex[i * 2]);
        const int lo = nibble(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        (*out)[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

} // namespace stator::cache
