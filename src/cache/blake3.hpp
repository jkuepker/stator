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

inline Hash256 blake3_ssd_payload_checksum(const void* data, uint64_t len) noexcept {
    constexpr uint64_t kSamplePerPage = 256;
    if (len <= kSsdFileAlign) {
        return blake3_hash(data, static_cast<size_t>(len));
    }
    Blake3Hasher h;
    const uint32_t len32 = static_cast<uint32_t>(len);
    h.update(&len32, sizeof(len32));
    const auto* base = static_cast<const uint8_t*>(data);
    for (uint64_t off = 0; off < len; off += kSsdFileAlign) {
        const uint64_t take = (len - off < kSamplePerPage) ? (len - off) : kSamplePerPage;
        h.update(base + off, static_cast<size_t>(take));
    }
    return h.finalize();
}

inline Hash256 compute_page_hash(const Hash256& parent_hash,
                                 const int32_t* page_tokens,
                                 uint32_t page_token_count,
                                 const Hash256& build_fp) noexcept {
    Blake3Hasher h;
    h.update(parent_hash.data(), parent_hash.size());
    h.update(page_tokens, static_cast<size_t>(page_token_count) * sizeof(int32_t));
    h.update(build_fp.data(), build_fp.size());
    return h.finalize();
}

inline Hash256 compute_leaf_tail_hash(const int32_t* token_ids,
                                      uint32_t prompt_len,
                                      const Hash256& build_fp) noexcept {
    Blake3Hasher h;
    h.update(token_ids, static_cast<size_t>(prompt_len) * sizeof(int32_t));
    h.update(build_fp.data(), build_fp.size());
    return h.finalize();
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
