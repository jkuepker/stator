// src/tokenizer/bpe_core.cpp — Family-agnostic inline-key rank-merge byte-level BPE (v0.15 / v0.18.0 path).
//
// Moved verbatim from v0.18.0 `src/tokenizer/tiktoken.cpp` (hash tables, small/large merge loops, special
// matcher, decode). Zero model-family constants: the vocab layout comes from the family loader.

#include "bpe_core.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <functional>
#include <queue>
#include <utility>

namespace stator::bpe {
namespace {

inline uint64_t pack_le8(const char* data, size_t len) noexcept {
    uint64_t v = 0;
    if (len == 8) {
        std::memcpy(&v, data, 8);
    } else if (len >= 4) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, data, 4);
        std::memcpy(&hi, data + len - 4, 4);
        v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << ((len - 4) * 8));
    } else {
        v = static_cast<uint64_t>(static_cast<uint8_t>(data[0])) |
            (static_cast<uint64_t>(static_cast<uint8_t>(data[1])) << 8) |
            (static_cast<uint64_t>(static_cast<uint8_t>(data[2])) << 16);
    }
    return v;
}

inline uint64_t hash_packed_le8(uint64_t packed, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL) ^ packed;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

inline uint64_t hash_bytes(const char* data, size_t len) noexcept {
    if (len >= 3 && len <= 8) {
        return hash_packed_le8(pack_le8(data, len), len);
    }
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(data[i]);
        h *= 1099511628211ULL;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

// GPT-2 ByteLevel unicode-to-byte inverse table (used when loading `tokenizer.json`).
const std::array<int16_t, 512>& gpt2_unicode_to_byte() {
    static const std::array<int16_t, 512> kMap = []() {
        std::array<int16_t, 512> m{};
        m.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            if (direct[static_cast<size_t>(b)]) {
                m[static_cast<size_t>(b)] = static_cast<int16_t>(b);
            } else {
                m[static_cast<size_t>(extra++)] = static_cast<int16_t>(b);
            }
        }
        return m;
    }();
    return kMap;
}

} // namespace

bool decode_base64(std::string_view in, std::string* out) {
    static constexpr std::array<int8_t, 256> kTable = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    out->clear();
    out->reserve((in.size() * 3) / 4);
    uint32_t accum = 0;
    int bits = 0;
    for (char ch : in) {
        if (ch == '=') break;
        int8_t v = kTable[static_cast<uint8_t>(ch)];
        if (v < 0) return false;
        accum = (accum << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out->push_back(static_cast<char>((accum >> bits) & 0xFFu));
        }
    }
    return true;
}

bool unmap_gpt2_byte_level(std::string_view utf8_sym, std::string* out) {
    const auto& u2b = gpt2_unicode_to_byte();
    out->clear();
    out->reserve(utf8_sym.size());
    size_t pos = 0;
    while (pos < utf8_sym.size()) {
        size_t len = 0;
        uint32_t cp = decode_utf8(utf8_sym, pos, &len);
        if (cp >= u2b.size() || u2b[cp] < 0) return false;
        out->push_back(static_cast<char>(u2b[cp]));
        pos += len;
    }
    return true;
}

// ============================================================================
// Construction
// ============================================================================
void BpeCore::clear() {
    num_bpe_tokens_ = 0;
    byte_arena_.clear();
    slices_.clear();
    is_special_.clear();
    bpe_table_.clear();
    hash_mask_ = 0;
    single_byte_id_.fill(-1);
    pair_byte_id_.fill(-1);
    special_str_to_id_.clear();
    specials_sorted_.clear();
    special_first_byte_.fill(false);
    for (auto& b : specials_by_first_) b.clear();
}

BpeCore::Slice BpeCore::append_to_arena(std::string_view bytes) {
    const uint32_t off = static_cast<uint32_t>(byte_arena_.size());
    byte_arena_.append(bytes);
    return Slice{off, static_cast<uint32_t>(bytes.size())};
}

void BpeCore::resize_vocab(uint32_t vocab_size) {
    slices_.assign(vocab_size, Slice{0, 0});
    is_special_.assign(vocab_size, 0);
}

void BpeCore::set_token(int32_t id, Slice s) {
    if (id < 0 || static_cast<size_t>(id) >= slices_.size()) return;
    slices_[static_cast<size_t>(id)] = s;
}

void BpeCore::set_special(int32_t id, bool special) {
    if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return;
    is_special_[static_cast<size_t>(id)] = special ? 1 : 0;
}

void BpeCore::build(const std::unordered_map<std::string, int32_t>& special_str_to_id) {
    // ---- BPE rank hash table (v0.18.0 build_bpe_hash_table) ----
    const uint32_t vocab = vocab_size();
    uint32_t bpe_count = 0;
    for (uint32_t id = 0; id < vocab; ++id) {
        if (!is_special_[id] && slices_[id].len > 0) {
            ++bpe_count;
        }
    }
    num_bpe_tokens_ = bpe_count;

    // Power-of-two capacity with load factor <= 0.45 for near-zero probing.
    size_t cap = 1024;
    while (cap < static_cast<size_t>(bpe_count) * 5 / 2) {
        cap <<= 1;
    }
    hash_mask_ = cap - 1;
    bpe_table_.assign(cap, HashSlot{0, -1, 0});
    single_byte_id_.fill(-1);
    pair_byte_id_.fill(-1);

    for (uint32_t id = 0; id < vocab; ++id) {
        if (is_special_[id]) continue;
        const Slice& sl = slices_[id];
        if (sl.len == 0) continue;
        const char* ptr = byte_arena_.data() + sl.offset;
        if (sl.len == 1) {
            single_byte_id_[static_cast<uint8_t>(ptr[0])] = static_cast<int32_t>(id);
            continue;
        }
        if (sl.len == 2) {
            const uint32_t pair_idx =
                (static_cast<uint32_t>(static_cast<uint8_t>(ptr[0])) << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(ptr[1]));
            pair_byte_id_[pair_idx] = static_cast<int32_t>(id);
            continue;
        }
        const uint64_t stored_key = (sl.len <= 8u) ? pack_le8(ptr, sl.len) : hash_bytes(ptr, sl.len);
        const uint64_t h          = (sl.len <= 8u) ? hash_packed_le8(stored_key, sl.len) : stored_key;
        size_t slot = static_cast<size_t>(h) & hash_mask_;
        while (bpe_table_[slot].id >= 0) {
            slot = (slot + 1) & hash_mask_;
        }
        const uint32_t packed_ol = (sl.offset < (1u << 24) && sl.len < 255u)
                                       ? ((sl.offset << 8) | sl.len)
                                       : 255u;
        bpe_table_[slot] = {stored_key, static_cast<int32_t>(id), packed_ol};
    }

    // ---- Special-literal matcher (v0.18.0 build_special_matcher) ----
    special_str_to_id_ = special_str_to_id;
    special_first_byte_.fill(false);
    for (auto& b : specials_by_first_) b.clear();
    specials_sorted_.clear();
    for (const auto& [str, id] : special_str_to_id_) {
        if (str.empty()) continue;
        specials_sorted_.push_back({str, id});
    }
    std::sort(specials_sorted_.begin(), specials_sorted_.end(),
              [](const SpecialEntry& a, const SpecialEntry& b) {
                  if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
                  return a.id < b.id;
              });
    for (const auto& sp : specials_sorted_) {
        uint8_t first = static_cast<uint8_t>(sp.text[0]);
        special_first_byte_[first] = true;
        specials_by_first_[first].push_back(sp);
    }
}

std::optional<int32_t> BpeCore::special_id(std::string_view literal) const {
    if (auto it = special_str_to_id_.find(std::string(literal)); it != special_str_to_id_.end()) {
        return it->second;
    }
    return std::nullopt;
}

// ============================================================================
// Encode / decode
// ============================================================================
void BpeCore::encode_ordinary(std::string_view text, PretokenizeFn pretok, std::vector<int32_t>* out_ids) const {
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        size_t end = pretok(text, pos);
        encode_piece(text.substr(pos, end - pos), out_ids);
        pos = end;
    }
}

void BpeCore::encode_with_specials(std::string_view text, PretokenizeFn pretok,
                                   std::vector<int32_t>* out_ids) const {
    if (specials_sorted_.empty()) {
        encode_ordinary(text, pretok, out_ids);
        return;
    }
    size_t seg_start = 0;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const uint8_t b = static_cast<uint8_t>(text[i]);
        if (special_first_byte_[b]) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            const auto& bucket = specials_by_first_[b];
            for (const auto& sp : bucket) {
                if (sp.text.size() <= n - i &&
                    std::memcmp(text.data() + i, sp.text.data(), sp.text.size()) == 0) {
                    matched_id = sp.id;
                    matched_len = sp.text.size();
                    break; // sorted longest-first
                }
            }
            if (matched_id >= 0) {
                if (i > seg_start) {
                    encode_ordinary(text.substr(seg_start, i - seg_start), pretok, out_ids);
                }
                out_ids->push_back(matched_id);
                i += matched_len;
                seg_start = i;
                continue;
            }
        }
        ++i;
    }
    if (seg_start < n) {
        encode_ordinary(text.substr(seg_start, n - seg_start), pretok, out_ids);
    }
}

std::string BpeCore::decode(const int32_t* ids, size_t count, bool skip_special) const {
    if (!ids || count == 0) return {};
    std::string out;
    out.reserve(count * 4);
    for (size_t i = 0; i < count; ++i) {
        int32_t id = ids[i];
        if (id < 0 || static_cast<size_t>(id) >= slices_.size()) continue;
        if (skip_special && is_special_[static_cast<size_t>(id)]) continue;
        const Slice& sl = slices_[static_cast<size_t>(id)];
        out.append(byte_arena_.data() + sl.offset, sl.len);
    }
    return out;
}

// Precondition: build() has run (bpe_table_ non-empty); len >= 1.
inline int32_t BpeCore::lookup_bpe(const char* data, size_t len) const noexcept {
    if (len == 1) {
        return single_byte_id_[static_cast<uint8_t>(data[0])];
    }
    if (len == 2) {
        const uint32_t pair_idx =
            (static_cast<uint32_t>(static_cast<uint8_t>(data[0])) << 8) |
            static_cast<uint32_t>(static_cast<uint8_t>(data[1]));
        return pair_byte_id_[pair_idx];
    }
    if (len <= 8) {
        const uint64_t pk = pack_le8(data, len);
        const uint64_t h  = hash_packed_le8(pk, len);
        size_t slot = static_cast<size_t>(h) & hash_mask_;
        while (true) {
            const HashSlot& hs = bpe_table_[slot];
            if (hs.id < 0) return -1;
            if ((hs.offset_and_len & 0xFFu) == len && hs.hash == pk) {
                return hs.id;
            }
            slot = (slot + 1) & hash_mask_;
        }
    }
    uint64_t h = hash_bytes(data, len);
    size_t slot = static_cast<size_t>(h) & hash_mask_;
    const char* arena_base = byte_arena_.data();
    while (true) {
        const HashSlot& hs = bpe_table_[slot];
        if (hs.id < 0) return -1;
        if (hs.hash == h) {
            const uint32_t sl_len = hs.offset_and_len & 0xFFu;
            const uint32_t sl_off = hs.offset_and_len >> 8;
            if (sl_len < 255u) {
                if (sl_len == len && std::memcmp(arena_base + sl_off, data, len) == 0) {
                    return hs.id;
                }
            } else {
                const Slice& sl = slices_[static_cast<size_t>(hs.id)];
                if (sl.len == len && std::memcmp(arena_base + sl.offset, data, len) == 0) {
                    return hs.id;
                }
            }
        }
        slot = (slot + 1) & hash_mask_;
    }
}

int32_t BpeCore::rank_of(std::string_view bytes) const noexcept {
    if (bytes.empty() || bpe_table_.empty()) return -1;
    return lookup_bpe(bytes.data(), bytes.size());
}

void BpeCore::encode_piece(std::string_view piece, std::vector<int32_t>* out_ids) const {
    if (piece.empty()) return;
    // Fast path: whole piece is already a single token (hits ~85%+ of real text).
    int32_t direct = lookup_bpe(piece.data(), piece.size());
    if (direct >= 0) {
        out_ids->push_back(direct);
        return;
    }
    if (piece.size() == 1) {
        // Unreachable if vocab contains all 256 single bytes, but defensive.
        return;
    }
    if (piece.size() <= 128) {
        encode_piece_small(piece, out_ids);
    } else {
        encode_piece_large(piece, out_ids);
    }
}

// Tight stack-allocated tiktoken byte-pair merge for pieces <= 128 bytes.
void BpeCore::encode_piece_small(std::string_view piece, std::vector<int32_t>* out_ids) const {
    const size_t n = piece.size();
    struct Part {
        uint16_t start;
        int32_t  rank;
    };
    Part parts[130];
    size_t len = n + 1;
    for (size_t i = 0; i < n - 1; ++i) {
        int32_t r = lookup_bpe(piece.data() + i, 2);
        parts[i] = {static_cast<uint16_t>(i), r >= 0 ? r : INT32_MAX};
    }
    parts[n - 1] = {static_cast<uint16_t>(n - 1), INT32_MAX};
    parts[n]     = {static_cast<uint16_t>(n), INT32_MAX};

    while (len > 2) {
        int32_t min_rank = INT32_MAX;
        size_t min_idx = 0;
        for (size_t i = 0; i < len - 2; ++i) {
            if (parts[i].rank < min_rank) {
                min_rank = parts[i].rank;
                min_idx = i;
            }
        }
        if (min_rank == INT32_MAX) break;

        // Merge parts[min_idx] and parts[min_idx + 1] by removing boundary parts[min_idx + 1].
        for (size_t i = min_idx + 1; i + 1 < len; ++i) {
            parts[i] = parts[i + 1];
        }
        --len;

        // Recompute merge rank at min_idx (with new neighbor min_idx + 1).
        if (min_idx + 2 < len) {
            size_t span_start = parts[min_idx].start;
            size_t span_end   = parts[min_idx + 2].start;
            int32_t r = lookup_bpe(piece.data() + span_start, span_end - span_start);
            parts[min_idx].rank = r >= 0 ? r : INT32_MAX;
        } else {
            parts[min_idx].rank = INT32_MAX;
        }
        // Recompute merge rank at min_idx - 1 (with newly merged min_idx).
        if (min_idx > 0) {
            size_t span_start = parts[min_idx - 1].start;
            size_t span_end   = parts[min_idx + 1].start;
            int32_t r = lookup_bpe(piece.data() + span_start, span_end - span_start);
            parts[min_idx - 1].rank = r >= 0 ? r : INT32_MAX;
        }
    }

    for (size_t i = 0; i + 1 < len; ++i) {
        int32_t id = lookup_bpe(piece.data() + parts[i].start,
                                parts[i + 1].start - parts[i].start);
        if (id >= 0) out_ids->push_back(id);
    }
}

// O(N log N) doubly-linked list + min-heap tiktoken BPE for very long pieces (> 128 bytes).
void BpeCore::encode_piece_large(std::string_view piece, std::vector<int32_t>* out_ids) const {
    const size_t n = piece.size();
    struct Node {
        uint32_t start = 0;
        uint32_t end   = 0;
        int32_t  prev  = -1;
        int32_t  next  = -1;
        bool     alive = true;
    };
    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i] = {
            static_cast<uint32_t>(i),
            static_cast<uint32_t>(i + 1),
            i > 0 ? static_cast<int32_t>(i - 1) : -1,
            i + 1 < n ? static_cast<int32_t>(i + 1) : -1,
            true,
        };
    }

    struct Cand {
        int32_t  rank;
        uint32_t left_start;
        int32_t  left_idx;
        int32_t  right_idx;
        uint32_t merged_end;
        bool operator>(const Cand& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return left_start > o.left_start; // leftmost tie-break
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto push_pair = [&](int32_t li, int32_t ri) {
        if (li < 0 || ri < 0) return;
        uint32_t st = nodes[static_cast<size_t>(li)].start;
        uint32_t en = nodes[static_cast<size_t>(ri)].end;
        int32_t r = lookup_bpe(piece.data() + st, en - st);
        if (r >= 0) {
            pq.push({r, st, li, ri, en});
        }
    };

    for (size_t i = 0; i + 1 < n; ++i) {
        push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
    }

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        Node& left = nodes[static_cast<size_t>(c.left_idx)];
        Node& right = nodes[static_cast<size_t>(c.right_idx)];
        if (!left.alive || !right.alive || left.next != c.right_idx || right.end != c.merged_end) {
            continue;
        }
        // Merge right into left.
        left.end = right.end;
        left.next = right.next;
        right.alive = false;
        if (right.next >= 0) {
            nodes[static_cast<size_t>(right.next)].prev = c.left_idx;
        }
        push_pair(left.prev, c.left_idx);
        push_pair(c.left_idx, left.next);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
        const Node& nd = nodes[static_cast<size_t>(cur)];
        int32_t id = lookup_bpe(piece.data() + nd.start, nd.end - nd.start);
        if (id >= 0) out_ids->push_back(id);
    }
}

} // namespace stator::bpe
