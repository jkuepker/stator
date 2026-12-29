// src/format/hash.cpp — Forwards BLAKE3-256, XXH64, and hex encoding to `armature::hash`.

#include "format/hash.hpp"

#include <span>

namespace stator::format {

Hash256 blake3_hash(const void* data, size_t len) noexcept {
    return armature::hash::blake3_256(data, len);
}

uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed) noexcept {
    return armature::hash::xxh64(data, len, seed);
}

std::string hex_encode(const uint8_t* data, size_t len) {
    return armature::hash::to_hex_lower(
        data != nullptr ? std::span<const uint8_t>(data, len) : std::span<const uint8_t>());
}

std::string hex_encode(const Hash256& h) {
    return armature::hash::to_hex_lower(h);
}

} // namespace stator::format
