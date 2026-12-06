// src/format/hash.cpp — Self-contained BLAKE3-256 (incremental Merkle tree) and standard XXH64.

#include "format/hash.hpp"

#include <cstring>

namespace stator::format {

namespace {

// ---------------------------------------------------------------------------------------------
// BLAKE3
// ---------------------------------------------------------------------------------------------
inline constexpr uint32_t kIV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

inline constexpr uint8_t kMsgSchedule[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

inline constexpr uint32_t kChunkStart = 1u << 0;
inline constexpr uint32_t kChunkEnd   = 1u << 1;
inline constexpr uint32_t kParent     = 1u << 2;
inline constexpr uint32_t kRoot       = 1u << 3;
inline constexpr size_t   kBlockLen   = 64;
inline constexpr size_t   kChunkLen   = 1024;

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void g(uint32_t* s, size_t a, size_t b, size_t c, size_t d, uint32_t mx, uint32_t my) noexcept {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

void compress(const uint32_t cv[8], const uint8_t block[kBlockLen], uint32_t block_len,
              uint64_t counter, uint32_t flags, uint32_t out[16]) noexcept {
    uint32_t m[16];
    for (size_t i = 0; i < 16; ++i) {
        m[i] = load_le32(block + i * 4);
    }
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        kIV[0], kIV[1], kIV[2], kIV[3],
        static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
        block_len, flags,
    };
    for (size_t r = 0; r < 7; ++r) {
        const uint8_t* sch = kMsgSchedule[r];
        g(s, 0, 4,  8, 12, m[sch[0]],  m[sch[1]]);
        g(s, 1, 5,  9, 13, m[sch[2]],  m[sch[3]]);
        g(s, 2, 6, 10, 14, m[sch[4]],  m[sch[5]]);
        g(s, 3, 7, 11, 15, m[sch[6]],  m[sch[7]]);
        g(s, 0, 5, 10, 15, m[sch[8]],  m[sch[9]]);
        g(s, 1, 6, 11, 12, m[sch[10]], m[sch[11]]);
        g(s, 2, 7,  8, 13, m[sch[12]], m[sch[13]]);
        g(s, 3, 4,  9, 14, m[sch[14]], m[sch[15]]);
    }
    for (size_t i = 0; i < 8; ++i) {
        out[i]     = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ cv[i];
    }
}

// A not-yet-compressed node (chunk tail or parent) whose flags are finalized only at the root.
struct Output {
    uint32_t cv[8];
    uint8_t  block[kBlockLen];
    uint32_t block_len;
    uint64_t counter;
    uint32_t flags;

    void chaining_value(uint32_t out_cv[8]) const noexcept {
        uint32_t full[16];
        compress(cv, block, block_len, counter, flags, full);
        std::memcpy(out_cv, full, 8 * sizeof(uint32_t));
    }

    Hash256 root_hash() const noexcept {
        uint32_t full[16];
        compress(cv, block, block_len, 0, flags | kRoot, full);
        Hash256 h{};
        for (size_t i = 0; i < 8; ++i) {
            store_le32(h.data() + i * 4, full[i]);
        }
        return h;
    }
};

Output parent_output(const uint32_t left[8], const uint32_t right[8]) noexcept {
    Output o{};
    std::memcpy(o.cv, kIV, sizeof(o.cv));
    for (size_t i = 0; i < 8; ++i) {
        store_le32(o.block + i * 4, left[i]);
        store_le32(o.block + 32 + i * 4, right[i]);
    }
    o.block_len = static_cast<uint32_t>(kBlockLen);
    o.counter   = 0;
    o.flags     = kParent;
    return o;
}

// ---------------------------------------------------------------------------------------------
// XXH64
// ---------------------------------------------------------------------------------------------
inline constexpr uint64_t kP1 = 11400714785074694791ULL;
inline constexpr uint64_t kP2 = 14029467366897019727ULL;
inline constexpr uint64_t kP3 = 1609587929392839161ULL;
inline constexpr uint64_t kP4 = 9650029242287828579ULL;
inline constexpr uint64_t kP5 = 2870177450012600261ULL;

inline uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | static_cast<uint64_t>(p[i]);
    }
    return v;
}

inline uint64_t xxh_round(uint64_t acc, uint64_t input) noexcept {
    acc += input * kP2;
    acc = rotl64(acc, 31);
    return acc * kP1;
}

inline uint64_t xxh_merge(uint64_t acc, uint64_t val) noexcept {
    acc ^= xxh_round(0, val);
    return acc * kP1 + kP4;
}

// Merge the four stripe accumulators (inputs >= 32 bytes).
inline uint64_t xxh_converge(const uint64_t v[4]) noexcept {
    uint64_t h64 = rotl64(v[0], 1) + rotl64(v[1], 7) + rotl64(v[2], 12) + rotl64(v[3], 18);
    h64 = xxh_merge(h64, v[0]);
    h64 = xxh_merge(h64, v[1]);
    h64 = xxh_merge(h64, v[2]);
    h64 = xxh_merge(h64, v[3]);
    return h64;
}

// Consume the < 32 byte tail and apply the avalanche. `h64` already includes the total length.
uint64_t xxh_finalize(uint64_t h64, const uint8_t* p, size_t len) noexcept {
    while (len >= 8) {  // length-based (never forms `nullptr + n`)
        h64 ^= xxh_round(0, load_le64(p));
        h64 = rotl64(h64, 27) * kP1 + kP4;
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        h64 ^= static_cast<uint64_t>(load_le32(p)) * kP1;
        h64 = rotl64(h64, 23) * kP2 + kP3;
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        h64 ^= static_cast<uint64_t>(*p++) * kP5;
        h64 = rotl64(h64, 11) * kP1;
        --len;
    }
    h64 ^= h64 >> 33;
    h64 *= kP2;
    h64 ^= h64 >> 29;
    h64 *= kP3;
    h64 ^= h64 >> 32;
    return h64;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Blake3Hasher
// ---------------------------------------------------------------------------------------------
Blake3Hasher::Blake3Hasher() noexcept {
    reset();
}

void Blake3Hasher::reset() noexcept {
    std::memcpy(chunk_cv_, kIV, sizeof(chunk_cv_));
    std::memset(block_, 0, sizeof(block_));
    chunk_counter_     = 0;
    block_len_         = 0;
    blocks_compressed_ = 0;
    cv_stack_len_      = 0;
}

void Blake3Hasher::push_chunk_cv(const uint32_t cv[8]) noexcept {
    uint32_t new_cv[8];
    std::memcpy(new_cv, cv, sizeof(new_cv));
    uint64_t total_chunks = chunk_counter_ + 1;  // chunks completed so far, including this one
    while ((total_chunks & 1ULL) == 0ULL) {
        cv_stack_len_ -= 1;
        parent_output(cv_stack_[cv_stack_len_], new_cv).chaining_value(new_cv);
        total_chunks >>= 1;
    }
    std::memcpy(cv_stack_[cv_stack_len_], new_cv, sizeof(new_cv));
    cv_stack_len_ += 1;
}

void Blake3Hasher::update(const void* data, size_t len) noexcept {
    const auto* in = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const size_t chunk_bytes = static_cast<size_t>(blocks_compressed_) * kBlockLen + block_len_;
        if (chunk_bytes == kChunkLen) {
            // Current chunk is full and more input follows: finalize it as a non-root chunk.
            uint32_t full[16];
            const uint32_t fl = (blocks_compressed_ == 0 ? kChunkStart : 0u) | kChunkEnd;
            compress(chunk_cv_, block_, block_len_, chunk_counter_, fl, full);
            push_chunk_cv(full);
            chunk_counter_ += 1;
            std::memcpy(chunk_cv_, kIV, sizeof(chunk_cv_));
            std::memset(block_, 0, sizeof(block_));
            block_len_         = 0;
            blocks_compressed_ = 0;
        }
        if (block_len_ == kBlockLen) {
            // Block is full and more input follows: compress it into the chunk chaining value.
            uint32_t full[16];
            const uint32_t fl = (blocks_compressed_ == 0) ? kChunkStart : 0u;
            compress(chunk_cv_, block_, static_cast<uint32_t>(kBlockLen), chunk_counter_, fl, full);
            std::memcpy(chunk_cv_, full, sizeof(chunk_cv_));
            blocks_compressed_ += 1;
            std::memset(block_, 0, sizeof(block_));
            block_len_ = 0;
        }
        const size_t want = kBlockLen - block_len_;
        const size_t take = (len < want) ? len : want;
        std::memcpy(block_ + block_len_, in, take);
        block_len_ = static_cast<uint8_t>(block_len_ + take);
        in  += take;
        len -= take;
    }
}

Hash256 Blake3Hasher::finalize() const noexcept {
    Output out{};
    std::memcpy(out.cv, chunk_cv_, sizeof(out.cv));
    std::memcpy(out.block, block_, sizeof(out.block));
    out.block_len = block_len_;
    out.counter   = chunk_counter_;
    out.flags     = (blocks_compressed_ == 0 ? kChunkStart : 0u) | kChunkEnd;
    for (size_t i = cv_stack_len_; i > 0; --i) {
        uint32_t right[8];
        out.chaining_value(right);
        out = parent_output(cv_stack_[i - 1], right);
    }
    return out.root_hash();
}

Hash256 blake3_hash(const void* data, size_t len) noexcept {
    Blake3Hasher h;
    if (data != nullptr && len > 0) {
        h.update(data, len);
    }
    return h.finalize();
}

// ---------------------------------------------------------------------------------------------
// XXH64
// ---------------------------------------------------------------------------------------------
void Xxh64Hasher::reset(uint64_t seed) noexcept {
    seed_      = seed;
    v_[0]      = seed + kP1 + kP2;
    v_[1]      = seed + kP2;
    v_[2]      = seed;
    v_[3]      = seed - kP1;
    buf_len_   = 0;
    total_len_ = 0;
    std::memset(buf_, 0, sizeof(buf_));
}

void Xxh64Hasher::update(const void* data, size_t len) noexcept {
    if (data == nullptr || len == 0) return;
    const auto* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + len;
    total_len_ += static_cast<uint64_t>(len);

    if (static_cast<size_t>(buf_len_) + len < 32) {
        std::memcpy(buf_ + buf_len_, p, len);
        buf_len_ = static_cast<uint8_t>(buf_len_ + len);
        return;
    }
    if (buf_len_ > 0) {
        const size_t fill = 32 - buf_len_;
        std::memcpy(buf_ + buf_len_, p, fill);
        for (size_t i = 0; i < 4; ++i) v_[i] = xxh_round(v_[i], load_le64(buf_ + i * 8));
        p += fill;
        buf_len_ = 0;
    }
    while (p + 32 <= end) {
        for (size_t i = 0; i < 4; ++i) v_[i] = xxh_round(v_[i], load_le64(p + i * 8));
        p += 32;
    }
    if (p < end) {
        std::memcpy(buf_, p, static_cast<size_t>(end - p));
        buf_len_ = static_cast<uint8_t>(end - p);
    }
}

uint64_t Xxh64Hasher::digest() const noexcept {
    uint64_t h64 = (total_len_ >= 32) ? xxh_converge(v_) : seed_ + kP5;
    h64 += total_len_;
    return xxh_finalize(h64, buf_, buf_len_);
}

uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    if (p == nullptr) len = 0;
    const uint8_t* const end = p + len;
    uint64_t h64 = 0;

    if (len >= 32) {
        const uint8_t* const limit = end - 32;
        uint64_t v[4] = {seed + kP1 + kP2, seed + kP2, seed, seed - kP1};
        do {
            for (size_t i = 0; i < 4; ++i) {
                v[i] = xxh_round(v[i], load_le64(p));
                p += 8;
            }
        } while (p <= limit);
        h64 = xxh_converge(v);
    } else {
        h64 = seed + kP5;
    }
    h64 += static_cast<uint64_t>(len);
    return xxh_finalize(h64, p, static_cast<size_t>(end - p));
}

// ---------------------------------------------------------------------------------------------
// Hex
// ---------------------------------------------------------------------------------------------
std::string hex_encode(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(len * 2, '0');
    for (size_t i = 0; i < len; ++i) {
        out[i * 2]     = kHex[(data[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = kHex[data[i] & 0x0Fu];
    }
    return out;
}

std::string hex_encode(const Hash256& h) {
    return hex_encode(h.data(), h.size());
}

} // namespace stator::format
