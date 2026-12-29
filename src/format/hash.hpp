#pragma once

// src/format/hash.hpp — Thin wrapper forwarding BLAKE3-256, XXH64, and lowercase hex encoding
// for `.stator` / `.dynamo` bundles to `armature/hash.hpp`.

#include "stator/types.hpp"  // Hash256
#include "armature/hash.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace stator::format {

using Blake3Hasher = armature::hash::Blake3Hasher;

// One-shot BLAKE3-256 of `data[0..len)` (len == 0 allowed; `data` may then be nullptr).
Hash256 blake3_hash(const void* data, size_t len) noexcept;

// Incremental XXH64; digest() == xxh64_hash(concatenated input, seed) for any split of the input.
class Xxh64Hasher {
public:
    explicit Xxh64Hasher(uint64_t seed = 0) noexcept : impl_(seed) {}

    void     reset(uint64_t seed = 0) noexcept { impl_.reset(seed); }
    void     update(const void* data, size_t len) noexcept { impl_.update(data, len); }
    uint64_t digest() const noexcept { return impl_.finalize(); }

private:
    armature::hash::Xxh64Hasher impl_;
};

// Standard XXH64 (`seed` defaults to 0, as used for StatorTensorDesc::checksum_xxh64).
uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed = 0) noexcept;

// Lowercase hex encoding ("0123456789abcdef"), 2 characters per byte.
std::string hex_encode(const uint8_t* data, size_t len);
std::string hex_encode(const Hash256& h);

} // namespace stator::format
