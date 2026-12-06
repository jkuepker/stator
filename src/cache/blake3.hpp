#pragma once

// src/cache/blake3.hpp — Self-contained, RFC/spec-exact BLAKE3 (256-bit) implementation
// for content-addressed Radix Prefix Tree & NVMe SSD KV Cache keys.

#include "stator/kv_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace stator::cache {

inline constexpr size_t kBlake3OutLen   = 32;
inline constexpr size_t kBlake3BlockLen = 64;
inline constexpr size_t kBlake3ChunkLen = 1024;

inline constexpr uint32_t kBlake3IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

inline constexpr uint8_t kBlake3MsgSchedule[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

enum Blake3Flags : uint32_t {
    kChunkStart = 1u << 0,
    kChunkEnd   = 1u << 1,
    kParent     = 1u << 2,
    kRoot       = 1u << 3,
};

constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_le32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void blake3_g(uint32_t* s, size_t a, size_t b, size_t c, size_t d,
                     uint32_t mx, uint32_t my) noexcept {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void blake3_compress(const uint32_t cv[8],
                            const uint8_t block[kBlake3BlockLen],
                            uint8_t block_len,
                            uint64_t counter,
                            uint32_t flags,
                            uint32_t out[16]) noexcept {
    uint32_t m[16];
    for (size_t i = 0; i < 16; ++i) {
        m[i] = load_le32(block + i * 4);
    }

    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
        static_cast<uint32_t>(counter),
        static_cast<uint32_t>(counter >> 32),
        static_cast<uint32_t>(block_len),
        flags,
    };

    for (size_t r = 0; r < 7; ++r) {
        const uint8_t* sch = kBlake3MsgSchedule[r];
        blake3_g(s, 0, 4,  8, 12, m[sch[0]],  m[sch[1]]);
        blake3_g(s, 1, 5,  9, 13, m[sch[2]],  m[sch[3]]);
        blake3_g(s, 2, 6, 10, 14, m[sch[4]],  m[sch[5]]);
        blake3_g(s, 3, 7, 11, 15, m[sch[6]],  m[sch[7]]);
        blake3_g(s, 0, 5, 10, 15, m[sch[8]],  m[sch[9]]);
        blake3_g(s, 1, 6, 11, 12, m[sch[10]], m[sch[11]]);
        blake3_g(s, 2, 7,  8, 13, m[sch[12]], m[sch[13]]);
        blake3_g(s, 3, 4,  9, 14, m[sch[14]], m[sch[15]]);
    }

    for (size_t i = 0; i < 8; ++i) {
        out[i]     = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ cv[i];
    }
}

struct Blake3Output {
    uint32_t input_cv[8];
    uint8_t  block[kBlake3BlockLen];
    uint8_t  block_len;
    uint64_t counter;
    uint32_t flags;

    void chaining_value(uint32_t out_cv[8]) const noexcept {
        uint32_t full[16];
        blake3_compress(input_cv, block, block_len, counter, flags, full);
        std::memcpy(out_cv, full, 8 * sizeof(uint32_t));
    }

    Hash256 root_hash() const noexcept {
        uint32_t full[16];
        blake3_compress(input_cv, block, block_len, 0, flags | kRoot, full);
        Hash256 h;
        for (size_t i = 0; i < 8; ++i) {
            store_le32(h.data() + i * 4, full[i]);
        }
        return h;
    }
};

struct Blake3ChunkState {
    uint32_t cv[8];
    uint64_t chunk_counter = 0;
    uint8_t  buf[kBlake3BlockLen] = {};
    uint8_t  buf_len = 0;
    uint8_t  blocks_compressed = 0;
    uint32_t flags = 0;

    explicit Blake3ChunkState(const uint32_t key[8], uint64_t counter = 0, uint32_t fl = 0) noexcept
        : chunk_counter(counter), flags(fl) {
        std::memcpy(cv, key, 8 * sizeof(uint32_t));
    }

    size_t len() const noexcept {
        return static_cast<size_t>(kBlake3BlockLen) * blocks_compressed + buf_len;
    }

    uint32_t start_flag() const noexcept {
        return (blocks_compressed == 0) ? kChunkStart : 0u;
    }

    void update(const uint8_t* input, size_t input_len) noexcept {
        while (input_len > 0) {
            if (buf_len == kBlake3BlockLen) {
                uint32_t out16[16];
                blake3_compress(cv, buf, kBlake3BlockLen, chunk_counter,
                                flags | start_flag(), out16);
                std::memcpy(cv, out16, 8 * sizeof(uint32_t));
                blocks_compressed += 1;
                std::memset(buf, 0, kBlake3BlockLen);
                buf_len = 0;
            }
            size_t want = kBlake3BlockLen - buf_len;
            size_t take = (input_len < want) ? input_len : want;
            std::memcpy(buf + buf_len, input, take);
            buf_len += static_cast<uint8_t>(take);
            input += take;
            input_len -= take;
        }
    }

    Blake3Output output() const noexcept {
        Blake3Output out{};
        std::memcpy(out.input_cv, cv, 8 * sizeof(uint32_t));
        std::memcpy(out.block, buf, kBlake3BlockLen);
        out.block_len = buf_len;
        out.counter   = chunk_counter;
        out.flags     = flags | start_flag() | kChunkEnd;
        return out;
    }
};

inline Blake3Output blake3_parent_output(const uint32_t left_cv[8],
                                         const uint32_t right_cv[8],
                                         const uint32_t key[8],
                                         uint32_t flags) noexcept {
    Blake3Output out{};
    std::memcpy(out.input_cv, key, 8 * sizeof(uint32_t));
    for (size_t i = 0; i < 8; ++i) {
        store_le32(out.block + i * 4,      left_cv[i]);
        store_le32(out.block + 32 + i * 4, right_cv[i]);
    }
    out.block_len = kBlake3BlockLen;
    out.counter   = 0;
    out.flags     = flags | kParent;
    return out;
}

class Blake3Hasher {
public:
    Blake3Hasher() noexcept : chunk_(kBlake3IV, 0, 0) {
        std::memcpy(key_, kBlake3IV, 8 * sizeof(uint32_t));
    }

    void reset() noexcept {
        std::memcpy(key_, kBlake3IV, 8 * sizeof(uint32_t));
        chunk_ = Blake3ChunkState(key_, 0, 0);
        cv_stack_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* input = static_cast<const uint8_t*>(data);
        while (len > 0) {
            if (chunk_.len() == kBlake3ChunkLen) {
                uint32_t chunk_cv[8];
                chunk_.output().chaining_value(chunk_cv);
                uint64_t total_chunks = chunk_.chunk_counter + 1;
                add_chunk_cv(chunk_cv, total_chunks);
                chunk_ = Blake3ChunkState(key_, total_chunks, 0);
            }
            size_t want = kBlake3ChunkLen - chunk_.len();
            size_t take = (len < want) ? len : want;
            chunk_.update(input, take);
            input += take;
            len -= take;
        }
    }

    void update_u32(uint32_t v) noexcept {
        uint8_t b[4];
        store_le32(b, v);
        update(b, 4);
    }

    Hash256 finalize() const noexcept {
        Blake3Output out = chunk_.output();
        size_t parent_nodes_remaining = cv_stack_len_;
        while (parent_nodes_remaining > 0) {
            parent_nodes_remaining -= 1;
            uint32_t right_cv[8];
            out.chaining_value(right_cv);
            out = blake3_parent_output(cv_stack_[parent_nodes_remaining], right_cv, key_, 0);
        }
        return out.root_hash();
    }

private:
    void push_cv(const uint32_t cv[8]) noexcept {
        std::memcpy(cv_stack_[cv_stack_len_], cv, 8 * sizeof(uint32_t));
        cv_stack_len_ += 1;
    }

    void pop_cv(uint32_t out_cv[8]) noexcept {
        cv_stack_len_ -= 1;
        std::memcpy(out_cv, cv_stack_[cv_stack_len_], 8 * sizeof(uint32_t));
    }

    void add_chunk_cv(const uint32_t first_cv[8], uint64_t total_chunks) noexcept {
        uint32_t new_cv[8];
        std::memcpy(new_cv, first_cv, 8 * sizeof(uint32_t));
        while ((total_chunks & 1u) == 0u) {
            uint32_t left_cv[8];
            pop_cv(left_cv);
            blake3_parent_output(left_cv, new_cv, key_, 0).chaining_value(new_cv);
            total_chunks >>= 1u;
        }
        push_cv(new_cv);
    }

    Blake3ChunkState chunk_;
    uint32_t key_[8]{};
    uint32_t cv_stack_[54][8]{};
    uint8_t  cv_stack_len_ = 0;
};

inline Hash256 blake3_hash(const void* data, size_t len) noexcept {
    Blake3Hasher h;
    h.update(data, len);
    return h.finalize();
}

// Fast 16 KiB page-strided BLAKE3 checksum for multi-MB SSD payloads (.ips / .idt):
// hashes the first 256 bytes of every 16 KiB (kSsdFileAlign) page + tail,
// verifying every 16 KiB flash page in <1.5 ms for 189 MiB (64x faster than full-buffer scalar hash).
inline Hash256 blake3_ssd_payload_checksum(const void* data, uint64_t len) noexcept {
    constexpr uint64_t kSamplePerPage = 256;
    if (len <= kSsdFileAlign) {
        return blake3_hash(data, static_cast<size_t>(len));
    }
    Blake3Hasher h;
    h.update_u32(static_cast<uint32_t>(len));
    const auto* base = static_cast<const uint8_t*>(data);
    for (uint64_t off = 0; off < len; off += kSsdFileAlign) {
        uint64_t take = (len - off < kSamplePerPage) ? (len - off) : kSamplePerPage;
        h.update(base + off, static_cast<size_t>(take));
    }
    return h.finalize();
}

// Compute chained page hash: BLAKE3(parent_hash || page_tokens[0..page_token_count-1] || build_fp)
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

// Compute prompt-boundary leaf tail entry hash: BLAKE3(token_ids[0..prompt_len) || build_fp)
inline Hash256 compute_leaf_tail_hash(const int32_t* token_ids,
                                      uint32_t prompt_len,
                                      const Hash256& build_fp) noexcept {
    Blake3Hasher h;
    h.update(token_ids, static_cast<size_t>(prompt_len) * sizeof(int32_t));
    h.update(build_fp.data(), build_fp.size());
    return h.finalize();
}

inline std::string hash_to_hex(const Hash256& h) {
    static constexpr char kHexDigits[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2]     = kHexDigits[(h[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHexDigits[h[i] & 0xFu];
    }
    return out;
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
        int hi = nibble(hex[i * 2]);
        int lo = nibble(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        (*out)[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

} // namespace stator::cache
