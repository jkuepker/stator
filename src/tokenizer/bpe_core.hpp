#pragma once

// src/tokenizer/bpe_core.hpp — Family-agnostic byte-level BPE core (roadmap §7.2 "Shared core").
//
// Inline-key rank-merge BPE carried verbatim from v0.15 / v0.18.0 `tiktoken.cpp` (~100 Mtok/s):
//   - Rank == token id (tiktoken convention): every non-special, non-empty id is a mergeable rank.
//   - Open-addressing flat hash table keyed by the packed little-endian bytes for 3..8-byte tokens
//     (inline key: no arena compare), FNV/SplitMix hash + arena compare for longer tokens, and direct
//     256 / 65536-entry tables for 1- and 2-byte tokens.
//   - Tight stack-allocated linear rank-merge for pieces <= 128 bytes; O(N log N) linked-list + min-heap
//     merge for longer pieces (leftmost tie-break == tiktoken).
//   - Longest-first special-literal matcher (bucketed by first byte) for `allow_special = true`.
//
// FAMILY ISOLATION (AGENTS.md §2.3): this file carries ZERO model-family constants. Vocab sizes, special
// ids and pre-tokenizer choice are supplied by the family loader (e.g. `tiktoken_loader.cpp`).
// Pure C++20, simdjson-free (included by tests and family backends).

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stator::bpe {

// Hand-written pre-tokenizer: returns the end byte offset of the next piece starting at `pos`
// (always > pos when pos < text.size()). No regex engine in the hot path.
using PretokenizeFn = size_t (*)(std::string_view text, size_t pos) noexcept;

// o200k-style pre-tokenizer (exact HF `tokenizer.json` Split regex), implemented in `pretok_o200k.cpp`.
size_t o200k_next_pretoken_end(std::string_view text, size_t pos) noexcept;

// Decode one UTF-8 scalar value at `pos`, returning its byte length (1..4) in `*out_len`.
// Invalid sequences consume 1 byte and return the sentinel 0xFFFFFFFF.
inline uint32_t decode_utf8(std::string_view s, size_t pos, size_t* out_len) noexcept {
    const size_t n = s.size();
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        *out_len = 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *out_len = 2;
                return cp;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                *out_len = 3;
                return cp;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                          ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *out_len = 4;
                return cp;
            }
        }
    }
    *out_len = 1;
    return 0xFFFFFFFFu;
}

// Standard base64 decoder for tiktoken `<base64> <rank>` lines. Returns false on invalid characters.
bool decode_base64(std::string_view in, std::string* out);

// Invert the GPT-2 ByteLevel unicode mapping of a `tokenizer.json` vocab symbol into raw bytes.
bool unmap_gpt2_byte_level(std::string_view utf8_sym, std::string* out);

class BpeCore {
public:
    struct Slice {
        uint32_t offset = 0;
        uint32_t len    = 0;
    };

    // ---- Construction (loader side) ------------------------------------------------------------
    void  clear();
    void  reserve_arena(size_t bytes) { byte_arena_.reserve(bytes); }
    Slice append_to_arena(std::string_view bytes);
    // (Re)size the id space to `vocab_size`; every id starts empty and non-special.
    void  resize_vocab(uint32_t vocab_size);
    void  set_token(int32_t id, Slice s);
    void  set_special(int32_t id, bool special);
    // Build the BPE rank hash tables (every non-special, non-empty id) and the special-literal matcher
    // from `special_str_to_id`. Must be called once after all tokens/specials are set.
    void  build(const std::unordered_map<std::string, int32_t>& special_str_to_id);

    // ---- Queries -------------------------------------------------------------------------------
    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(slices_.size()); }
    uint32_t num_bpe_tokens() const noexcept { return num_bpe_tokens_; }
    bool     has_specials() const noexcept { return !specials_sorted_.empty(); }

    bool is_special(int32_t id) const noexcept {
        return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[static_cast<size_t>(id)] != 0;
    }
    std::string_view raw_token_bytes(int32_t id) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= slices_.size()) return {};
        const Slice& sl = slices_[static_cast<size_t>(id)];
        return std::string_view(byte_arena_.data() + sl.offset, sl.len);
    }
    std::optional<int32_t> special_id(std::string_view literal) const;

    // ---- Encode / decode -----------------------------------------------------------------------
    // tiktoken `encode_ordinary`: special literals in `text` are plain BPE. Appends to `out_ids`.
    void encode_ordinary(std::string_view text, PretokenizeFn pretok, std::vector<int32_t>* out_ids) const;
    // Recognizes special literals (longest match first) as their ids; BPE in between. Appends.
    void encode_with_specials(std::string_view text, PretokenizeFn pretok, std::vector<int32_t>* out_ids) const;
    // Rank-merge BPE of one pre-tokenized piece. Appends.
    void encode_piece(std::string_view piece, std::vector<int32_t>* out_ids) const;
    // Concatenate raw token bytes (unknown ids dropped; specials dropped if `skip_special`).
    std::string decode(const int32_t* ids, size_t count, bool skip_special) const;

    // Exact rank of a byte string (-1 if absent / special).
    int32_t rank_of(std::string_view bytes) const noexcept;

private:
    struct HashSlot {
        uint64_t hash           = 0;
        int32_t  id             = -1; // -1 = empty
        uint32_t offset_and_len = 0;  // (offset << 8) | min(len, 255)
    };
    struct SpecialEntry {
        std::string text;
        int32_t     id = -1;
    };

    int32_t lookup_bpe(const char* data, size_t len) const noexcept;
    void    encode_piece_small(std::string_view piece, std::vector<int32_t>* out_ids) const;
    void    encode_piece_large(std::string_view piece, std::vector<int32_t>* out_ids) const;

    uint32_t num_bpe_tokens_ = 0;

    std::string              byte_arena_;
    std::vector<Slice>       slices_;
    std::vector<uint8_t>     is_special_;
    std::vector<HashSlot>    bpe_table_;
    size_t                   hash_mask_ = 0;
    std::array<int32_t, 256> single_byte_id_{};
    std::array<int32_t, 65536> pair_byte_id_{}; // owners heap-allocate BpeCore (256 KiB table)

    std::unordered_map<std::string, int32_t>   special_str_to_id_;
    std::vector<SpecialEntry>                  specials_sorted_;
    std::array<bool, 256>                      special_first_byte_{};
    std::array<std::vector<SpecialEntry>, 256> specials_by_first_{};
};

} // namespace stator::bpe
