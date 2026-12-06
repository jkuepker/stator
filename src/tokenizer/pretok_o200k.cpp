// src/tokenizer/pretok_o200k.cpp — Hand-written o200k pre-tokenizer (no regex engine in the hot path).
//
// Moved verbatim from v0.18.0 `src/tokenizer/tiktoken.cpp` (`next_pretoken_end`, `match_contraction`).
// Exact scanner for the o200k `tokenizer.json` Split regex:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Family-agnostic: used by any tokenizer backend whose pre-tokenizer is o200k.

#include "bpe_core.hpp"
#include "unicode_tables.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace stator::bpe {
namespace {

// Match case-insensitive contraction `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at byte offset `pos`.
// Includes Unicode simple case folding for 's' -> U+017F (LATIN SMALL LETTER LONG S).
inline size_t match_contraction(std::string_view s, size_t pos) noexcept {
    if (pos >= s.size() || s[pos] != '\'') return 0;
    size_t p1 = pos + 1;
    if (p1 >= s.size()) return 0;
    size_t l1 = 0;
    uint32_t c1 = decode_utf8(s, p1, &l1);
    if (c1 == 's' || c1 == 'S' || c1 == 0x017Fu ||
        c1 == 't' || c1 == 'T' ||
        c1 == 'm' || c1 == 'M' ||
        c1 == 'd' || c1 == 'D') {
        return 1 + l1;
    }
    size_t p2 = p1 + l1;
    if (p2 < s.size()) {
        size_t l2 = 0;
        uint32_t c2 = decode_utf8(s, p2, &l2);
        if (((c1 == 'r' || c1 == 'R') && (c2 == 'e' || c2 == 'E')) ||
            ((c1 == 'v' || c1 == 'V') && (c2 == 'e' || c2 == 'E')) ||
            ((c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L'))) {
            return 1 + l1 + l2;
        }
    }
    return 0;
}

} // namespace

// Exact o200k-style pretokenizer regex scanner (matches tokenizer.json Split regex 100%).
// Returns end byte offset of next piece starting at `pos` (always > pos when pos < s.size()).
size_t o200k_next_pretoken_end(std::string_view s, size_t pos) noexcept {
    using namespace stator::detail;
    const size_t n = s.size();
    if (pos >= n) return pos;

    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    // Fast path for pure-ASCII words (with or without leading ASCII non-letter/non-digit prefix):
    // covers >85% of English, code, and localeval text with zero UTF-8 decoding overhead.
    if (b0 < 0x80u) {
        const uint8_t c0 = kAsciiCat[b0];
        const bool pfx = (b0 != '\r' && b0 != '\n' && ((c0 & (kCatLetter | kCatNumber)) == 0));
        const size_t p = (pfx && pos + 1 < n) ? (pos + 1) : pos;
        const uint8_t bp = static_cast<uint8_t>(s[p]);
        if (bp >= 'a' && bp <= 'z') {
            size_t cur = p + 1;
            while (cur < n) {
                const uint8_t ch = static_cast<uint8_t>(s[cur]);
                if (ch >= 'a' && ch <= 'z') {
                    ++cur;
                } else {
                    break;
                }
            }
            if (cur == n || static_cast<uint8_t>(s[cur]) < 0x80u) {
                if (cur < n && s[cur] == '\'') {
                    cur += match_contraction(s, cur);
                }
                return cur;
            }
        } else if (bp >= 'A' && bp <= 'Z') {
            size_t cur = p + 1;
            while (cur < n) {
                const uint8_t ch = static_cast<uint8_t>(s[cur]);
                if (ch >= 'A' && ch <= 'Z') {
                    ++cur;
                } else {
                    break;
                }
            }
            if (cur < n && static_cast<uint8_t>(s[cur]) >= 0x80u) {
                // Fall through to full Unicode scanner when multi-byte UTF-8 follows U+
            } else {
                while (cur < n) {
                    const uint8_t ch = static_cast<uint8_t>(s[cur]);
                    if (ch >= 'a' && ch <= 'z') {
                        ++cur;
                    } else {
                        break;
                    }
                }
                if (cur == n || static_cast<uint8_t>(s[cur]) < 0x80u) {
                    if (cur < n && s[cur] == '\'') {
                        cur += match_contraction(s, cur);
                    }
                    return cur;
                }
            }
        } else if ((c0 & kCatNumber) != 0) {
            // Branch 3 ASCII digit fast path: \p{N}{1,3}
            size_t cur = pos + 1;
            if (cur < n && static_cast<uint8_t>(s[cur]) >= '0' && static_cast<uint8_t>(s[cur]) <= '9') {
                ++cur;
                if (cur < n && static_cast<uint8_t>(s[cur]) >= '0' && static_cast<uint8_t>(s[cur]) <= '9') {
                    return cur + 1;
                }
            }
            if (cur == n || static_cast<uint8_t>(s[cur]) < 0x80u) {
                return cur;
            }
        }
    }

    auto is_prefix_a = [](uint32_t cp, uint8_t cat) noexcept -> bool {
        return cp != '\r' && cp != '\n' && ((cat & (kCatLetter | kCatNumber)) == 0);
    };

    size_t l0 = 0;
    uint32_t cp0 = decode_utf8(s, pos, &l0);
    uint8_t cat0 = unicode_category(cp0);

    // Helper for Branch 1 body: U* L+ contraction? starting at `p`.
    // Returns end offset > p on match, or 0 on failure.
    auto try_branch1_body = [&](size_t p) noexcept -> size_t {
        if (p >= n) return 0;
        size_t cur = p;
        size_t last_l_end = 0;
        // Greedily consume U* while tracking rightmost char inside U* that is also in L.
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatUpperMark) == 0) break;
            cur += cl;
            if ((cat & kCatLowerMark) != 0) {
                last_l_end = cur;
            }
        }
        const size_t u_end = cur;
        // Greedily consume L* after u_end.
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatLowerMark) == 0) break;
            cur += cl;
        }
        size_t end = 0;
        if (cur > u_end) {
            end = cur;
        } else if (last_l_end > 0) {
            // Backtrack U* to the rightmost character that belongs to L (Lm|Lo|M).
            end = last_l_end;
        } else {
            return 0;
        }
        end += match_contraction(s, end);
        return end;
    };

    // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
    if (is_prefix_a(cp0, cat0)) {
        if (size_t e = try_branch1_body(pos + l0); e > 0) return e;
    }
    if (size_t e = try_branch1_body(pos); e > 0) return e;

    // Helper for Branch 2 body: U+ L* contraction? starting at `p`.
    auto try_branch2_body = [&](size_t p) noexcept -> size_t {
        if (p >= n) return 0;
        size_t cur = p;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatUpperMark) == 0) break;
            cur += cl;
        }
        if (cur == p) return 0;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatLowerMark) == 0) break;
            cur += cl;
        }
        cur += match_contraction(s, cur);
        return cur;
    };

    // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
    if (is_prefix_a(cp0, cat0)) {
        if (size_t e = try_branch2_body(pos + l0); e > 0) return e;
    }
    if (size_t e = try_branch2_body(pos); e > 0) return e;

    // Branch 3: \p{N}{1,3}
    if ((cat0 & kCatNumber) != 0) {
        size_t cur = pos + l0;
        for (int k = 1; k < 3 && cur < n; ++k) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            if ((unicode_category(cp) & kCatNumber) == 0) break;
            cur += cl;
        }
        return cur;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
        size_t p = pos;
        if (cp0 == ' ') {
            p = pos + 1;
        }
        size_t cur = p;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & (kCatSpace | kCatLetter | kCatNumber)) != 0) break;
            cur += cl;
        }
        if (cur > p) {
            while (cur < n && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) {
                ++cur;
            }
            return cur;
        }
    }

    // Branches 5, 6, 7 all start with \s (or [\r\n], which is a subset of \s).
    if ((cat0 & kCatSpace) != 0) {
        size_t cur = pos;
        size_t prev_cur = pos;
        size_t last_nl_end = 0;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatSpace) == 0) break;
            prev_cur = cur;
            cur += cl;
            if (cp == '\r' || cp == '\n') {
                last_nl_end = cur;
            }
        }
        // Branch 5: \s*[\r\n]+
        if (last_nl_end > 0) {
            return last_nl_end;
        }
        // Branch 6: \s+(?!\S)
        if (cur == n) {
            return cur;
        }
        if (prev_cur > pos) {
            return prev_cur;
        }
        // Branch 7: \s+
        return cur;
    }

    // Fallback (unreachable for valid categories, guarantees progress).
    return pos + l0;
}

} // namespace stator::bpe
