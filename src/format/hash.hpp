#pragma once

// src/format/hash.hpp — Self-contained, spec-exact BLAKE3-256 and XXH64 for `.stator` / `.dynamo` bundles
// (StatorHeader::model_fp_blake3, StatorTensorDesc::checksum_xxh64) plus lowercase hex encoding.
//
// Family-agnostic (AGENTS.md §3.3). Ported from dynamo `src/format/hash.{hpp,cpp}`; no external BLAKE3 /
// xxhash dependency is linked, so these are always available (STATOR_HAS_BLAKE3 is not required).

#include "stator/types.hpp"  // Hash256

#include <cstddef>
#include <cstdint>
#include <string>

namespace stator::format {

// Incremental BLAKE3-256 (unkeyed hash mode, 32-byte output). `update` may be called any number of times.
class Blake3Hasher {
public:
    Blake3Hasher() noexcept;

    void    reset() noexcept;
    void    update(const void* data, size_t len) noexcept;
    Hash256 finalize() const noexcept;

private:
    void push_chunk_cv(const uint32_t cv[8]) noexcept;

    uint32_t cv_stack_[54][8]{};      // 2^54 chunks max (BLAKE3 reference bound)
    uint8_t  cv_stack_len_      = 0;
    uint32_t chunk_cv_[8]{};          // chaining value of the current chunk
    uint64_t chunk_counter_     = 0;
    uint8_t  block_[64]{};            // pending (not yet compressed) block bytes
    uint8_t  block_len_         = 0;
    uint8_t  blocks_compressed_ = 0;  // blocks of the current chunk already compressed
};

// One-shot BLAKE3-256 of `data[0..len)` (len == 0 allowed; `data` may then be nullptr).
Hash256 blake3_hash(const void* data, size_t len) noexcept;

// Incremental XXH64; digest() == xxh64_hash(concatenated input, seed) for any split of the input.
class Xxh64Hasher {
public:
    explicit Xxh64Hasher(uint64_t seed = 0) noexcept { reset(seed); }

    void     reset(uint64_t seed = 0) noexcept;
    void     update(const void* data, size_t len) noexcept;
    uint64_t digest() const noexcept;

private:
    uint64_t seed_      = 0;
    uint64_t v_[4]      = {};
    uint8_t  buf_[32]   = {};
    uint8_t  buf_len_   = 0;
    uint64_t total_len_ = 0;
};

// Standard XXH64 (`seed` defaults to 0, as used for StatorTensorDesc::checksum_xxh64).
uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed = 0) noexcept;

// Lowercase hex encoding ("0123456789abcdef"), 2 characters per byte.
std::string hex_encode(const uint8_t* data, size_t len);
std::string hex_encode(const Hash256& h);

} // namespace stator::format
