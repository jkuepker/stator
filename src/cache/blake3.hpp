#pragma once

// src/cache/blake3.hpp — Forwards BLAKE3 core to public `armature/hash.hpp` & `armature/cache.hpp`
// while preserving Stator's cache-key helper functions.

#include "stator/kv_cache.hpp"
#include "armature/hash.hpp"

#include <cstdint>
#include <string_view>

namespace stator::cache {

using Blake3Hasher = armature::hash::Blake3Hasher;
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
    return out != nullptr && armature::hash::from_hex(hex, *out);
}

} // namespace stator::cache
