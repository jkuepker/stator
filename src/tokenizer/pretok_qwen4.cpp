// src/tokenizer/pretok_qwen4.cpp — Hand-written Qwen4 pre-tokenizer (no regex engine in the hot path).
//
// Exact leftmost-alternation (Perl / fancy-regex / onig) scanner for the Qwen4 split regex
// (`tokenization_qwen4.py` `pat_str` == `tokenizer-compat/tokenizer.json` Split pattern, contract §9.1):
//
//   B1 (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   B2 [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+        letters INCLUDE combining marks \p{M}
//   B3 \p{N}                                  single digit / number char
//   B4  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   B5 \s*[\r\n]+
//   B6 \s+(?!\S)
//   B7 \s+
//
// Unicode classes come from the shared `unicode_tables.hpp` (\s == White_Space). The tables carry
// Letter / Number / Space bits plus the o200k Upper/Lower "+Mark" bits; combining marks are exactly the code points
// with a Mark bit and no Letter bit, so [\p{L}\p{M}] == (Letter | UpperMark | LowerMark).
// Invalid UTF-8 bytes are scanned one byte at a time as category-less "punctuation".

#include "qwen4_specials.hpp"
#include "bpe_core.hpp"
#include "unicode_tables.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace stator::bpe {
namespace {

using detail::kAsciiCat;
using detail::kCatLetter;
using detail::kCatLowerMark;
using detail::kCatNumber;
using detail::kCatSpace;
using detail::kCatUpperMark;
using detail::unicode_category;

constexpr uint8_t kLetterOrMark = kCatLetter | kCatUpperMark | kCatLowerMark;  // [\p{L}\p{M}]

inline uint8_t category_at(std::string_view s, size_t pos, size_t* len, uint32_t* cp) noexcept {
    const uint8_t b = static_cast<uint8_t>(s[pos]);
    if (b < 0x80u) {
        *len = 1;
        *cp = b;
        return kAsciiCat[b];
    }
    *cp = decode_utf8(s, pos, len);
    return unicode_category(*cp);
}

// B1: case-insensitive contraction at `pos` (s[pos] == '\''). Unicode simple case folding maps 's' <-> U+017F
// (LATIN SMALL LETTER LONG S) as in every leftmost-alternation engine; no other contraction letter has a fold.
inline size_t match_contraction(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos + 1 >= n) return 0;
    size_t l1 = 0;
    const uint32_t c1 = decode_utf8(s, pos + 1, &l1);
    if (c1 == 's' || c1 == 'S' || c1 == 0x017Fu || c1 == 't' || c1 == 'T' || c1 == 'm' || c1 == 'M' ||
        c1 == 'd' || c1 == 'D') {
        return 1 + l1;
    }
    const size_t p2 = pos + 1 + l1;
    if (p2 < n) {
        const uint8_t c2 = static_cast<uint8_t>(s[p2]);
        const bool e2 = (c2 == 'e' || c2 == 'E');
        if (((c1 == 'r' || c1 == 'R') && e2) || ((c1 == 'v' || c1 == 'V') && e2) ||
            ((c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L'))) {
            return 2 + l1;
        }
    }
    return 0;
}

// Greedy [\p{L}\p{M}]* from `p`; returns the end offset (== p if none).
inline size_t scan_letters_marks(std::string_view s, size_t p) noexcept {
    const size_t n = s.size();
    while (p < n) {
        const uint8_t b = static_cast<uint8_t>(s[p]);
        if (b < 0x80u) {
            if ((kAsciiCat[b] & kCatLetter) == 0) break;
            ++p;
            continue;
        }
        size_t l = 0;
        uint32_t cp = 0;
        if ((category_at(s, p, &l, &cp) & kLetterOrMark) == 0) break;
        p += l;
    }
    return p;
}

// Greedy [^\s\p{L}\p{M}\p{N}]* from `p`; returns the end offset (== p if none).
inline size_t scan_punct(std::string_view s, size_t p) noexcept {
    const size_t n = s.size();
    while (p < n) {
        size_t l = 0;
        uint32_t cp = 0;
        if ((category_at(s, p, &l, &cp) & (kCatSpace | kLetterOrMark | kCatNumber)) != 0) break;
        p += l;
    }
    return p;
}

} // namespace

size_t qwen4_next_pretoken_end(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos >= n) return pos;

    // B1: contractions win over everything else at this position ("'self" -> "'s" + "elf").
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 == '\'') {
        if (size_t m = match_contraction(s, pos); m > 0) return pos + m;
    }

    size_t l0 = 0;
    uint32_t cp0 = 0;
    const uint8_t cat0 = category_at(s, pos, &l0, &cp0);

    // B2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ (optional prefix tried first, greedy).
    if (cp0 != '\r' && cp0 != '\n' && (cat0 & (kCatLetter | kCatNumber)) == 0) {
        const size_t e = scan_letters_marks(s, pos + l0);
        if (e > pos + l0) return e;
    }
    if ((cat0 & kLetterOrMark) != 0) {
        return scan_letters_marks(s, pos + l0);
    }

    // B3: a single \p{N}.
    if ((cat0 & kCatNumber) != 0) return pos + l0;

    // B4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    {
        const size_t p = (cp0 == ' ') ? pos + 1 : pos;
        size_t cur = scan_punct(s, p);
        if (cur > p) {
            while (cur < n && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
            return cur;
        }
    }

    // B5 / B6 / B7 all start with \s.
    if ((cat0 & kCatSpace) != 0) {
        size_t cur = pos;
        size_t prev = pos;
        size_t last_nl_end = 0;
        while (cur < n) {
            size_t l = 0;
            uint32_t cp = 0;
            if ((category_at(s, cur, &l, &cp) & kCatSpace) == 0) break;
            prev = cur;
            cur += l;
            if (cp == '\r' || cp == '\n') last_nl_end = cur;
        }
        if (last_nl_end > 0) return last_nl_end;  // B5: \s*[\r\n]+ (backtrack to the last newline)
        if (cur == n) return cur;                 // B6: whitespace run reaching end of text
        if (prev > pos) return prev;              // B6: leave the last space for the next token
        return cur;                               // B7
    }

    // Unreachable for well-formed categories; guarantees progress.
    return pos + l0;
}

} // namespace stator::bpe
