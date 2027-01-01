// tests/property/prop_nc_token_bounds.cpp — Targeted regression + deterministic-seed randomized property tests
// for Round 5 hardening:
//   1. `nc_validate_prompt_tokens` (OOB negative / >= vocab_size IDs, zero vocab, exact-max vs strict-< max_len).
//   2. `stator::cli` strict numeric & float parsers (`parse_u32`, `parse_u64`, `parse_gib_bytes` << 30 overflow,
//      `parse_f32_finite`, `parse_spec_cut` NaN/Inf/bounds, `parse_port`, `split_host_port`,
//      `parse_f64_finite`, `parse_gib_f64_bytes`, `parse_token_id`, `parse_u32_list`, `parse_token_id_list`,
//      `parse_json_u64`).
//   3. Muse-Glimmer MG15 prefix offload policies (`mg_parse_prefix_min_tokens`,
//      `mg_should_split_first_tok_for_cache`, `mg_should_capture_prefix`, `mg_prefix_overlaps_inflight`,
//      and `MgSnapWorker` async commit + bad_alloc error absorption).
//
// Pure C++20 host test (zero CUDA runtime dependency; runs on macOS and Linux).

#include "models/muse_glimmer/mg_snap_offload.hpp"
#include "models/nemochonk/nc_policy.hpp"
#include "prop_runner.hpp"
#include "server/cli_parse.hpp"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace stator;
using namespace stator::nemochonk;
using namespace stator::muse_glimmer;
using namespace stator::cli;
using prop::Rng;

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

// =====================================================================================================================
// 1. Targeted regression tests
// =====================================================================================================================
void test_targeted_nc_validation() {
    const std::vector<int32_t> empty{};
    CHECK(nc_validate_prompt_tokens(empty, 131072u, 64u, false).code == ErrorCode::InvalidArgument);
    CHECK(nc_validate_prompt_tokens(empty, 131072u, 64u, true).code == ErrorCode::InvalidArgument);

    const std::vector<int32_t> ok_edges{0, 1, 131071};
    CHECK(nc_validate_prompt_tokens(ok_edges, 131072u, 64u, false).ok());
    CHECK(nc_validate_prompt_tokens(ok_edges, 131072u, 64u, true).ok());

    // Exact max_len boundary: rejected for submit/generate (!allow_exact_max), allowed for prompt_logprobs.
    const std::vector<int32_t> exact_max(16u, 7);
    CHECK(nc_validate_prompt_tokens(exact_max, 1000u, 16u, false).code == ErrorCode::ContextOverflow);
    CHECK(nc_validate_prompt_tokens(exact_max, 1000u, 16u, true).ok());

    // Over max_len: rejected in both modes.
    const std::vector<int32_t> over_max(17u, 7);
    CHECK(nc_validate_prompt_tokens(over_max, 1000u, 16u, false).code == ErrorCode::ContextOverflow);
    CHECK(nc_validate_prompt_tokens(over_max, 1000u, 16u, true).code == ErrorCode::ContextOverflow);

    // max_len == 0: always ContextOverflow for non-empty prompts.
    const std::vector<int32_t> one{0};
    CHECK(nc_validate_prompt_tokens(one, 1000u, 0u, false).code == ErrorCode::ContextOverflow);
    CHECK(nc_validate_prompt_tokens(one, 1000u, 0u, true).code == ErrorCode::ContextOverflow);

    // Negative / OOB / extreme token IDs.
    CHECK(nc_validate_prompt_tokens(std::vector<int32_t>{-1}, 1000u, 16u, true).code == ErrorCode::InvalidArgument);
    CHECK(nc_validate_prompt_tokens(std::vector<int32_t>{0, INT32_MIN, 1}, 1000u, 16u, true).code ==
          ErrorCode::InvalidArgument);
    CHECK(nc_validate_prompt_tokens(std::vector<int32_t>{0, 1000}, 1000u, 16u, true).code == ErrorCode::InvalidArgument);
    CHECK(nc_validate_prompt_tokens(std::vector<int32_t>{INT32_MAX}, 1000u, 16u, true).code ==
          ErrorCode::InvalidArgument);

    // Zero vocab -> FormatError.
    CHECK(nc_validate_prompt_tokens(one, 0u, 16u, true).code == ErrorCode::FormatError);
}

void test_targeted_cli_parsers() {
    uint32_t u32 = 0u;
    CHECK(parse_u32("0", &u32) && u32 == 0u);
    CHECK(parse_u32("4294967295", &u32) && u32 == UINT32_MAX);
    CHECK(!parse_u32("", &u32));
    CHECK(!parse_u32("-1", &u32));
    CHECK(!parse_u32("-0", &u32));
    CHECK(!parse_u32("+1", &u32));
    CHECK(!parse_u32(" 1", &u32));
    CHECK(!parse_u32("1 ", &u32));
    CHECK(!parse_u32("123abc", &u32));
    CHECK(!parse_u32("4294967296", &u32));
    CHECK(!parse_u32("0x10", &u32));

    uint64_t u64 = 0u;
    CHECK(parse_u64("0", &u64) && u64 == 0u);
    CHECK(parse_u64("18446744073709551615", &u64) && u64 == UINT64_MAX);
    CHECK(!parse_u64("-1", &u64));
    CHECK(!parse_u64("-18446744073709551615", &u64));
    CHECK(!parse_u64("18446744073709551616", &u64));
    CHECK(!parse_u64("64gb", &u64));
    CHECK(!parse_u64(" 64", &u64));

    // GiB << 30 overflow guard.
    uint64_t bytes = 0u;
    CHECK(parse_gib_bytes("0", &bytes) && bytes == 0u);
    CHECK(parse_gib_bytes("64", &bytes) && bytes == (64ULL << 30));
    CHECK(parse_gib_bytes(std::to_string(kMaxGibCount), &bytes) && bytes == (kMaxGibCount << 30));
    CHECK(!parse_gib_bytes(std::to_string(kMaxGibCount + 1ULL), &bytes));
    CHECK(!parse_gib_bytes("18446744073709551615", &bytes));
    CHECK(!parse_gib_bytes("-1", &bytes));
    CHECK(!parse_gib_bytes("8abc", &bytes));

    // Finite float & --spec-cut NaN / Inf / range checks.
    float f = 0.0f;
    CHECK(parse_f32_finite("0.5", &f) && f == 0.5f);
    CHECK(!parse_f32_finite("nan", &f));
    CHECK(!parse_f32_finite("NaN", &f));
    CHECK(!parse_f32_finite("-nan", &f));
    CHECK(!parse_f32_finite("inf", &f));
    CHECK(!parse_f32_finite("-inf", &f));
    CHECK(!parse_f32_finite("infinity", &f));
    CHECK(!parse_f32_finite("0.5abc", &f));
    CHECK(!parse_f32_finite(" 0.5", &f));
    CHECK(!parse_f32_finite("0.5 ", &f));
    CHECK(!parse_f32_finite("1e50", &f));

    bool  adaptive = false;
    float fixed    = -1.0f;
    CHECK(parse_spec_cut("adaptive", &adaptive, &fixed) && adaptive);
    CHECK(parse_spec_cut("0.0", &adaptive, &fixed) && !adaptive && fixed == 0.0f);
    CHECK(parse_spec_cut("1.0", &adaptive, &fixed) && !adaptive && fixed == 1.0f);
    CHECK(parse_spec_cut("0.35", &adaptive, &fixed) && !adaptive && std::fabs(fixed - 0.35f) < 1e-6f);
    CHECK(!parse_spec_cut("nan", &adaptive, &fixed));
    CHECK(!parse_spec_cut("-nan", &adaptive, &fixed));
    CHECK(!parse_spec_cut("inf", &adaptive, &fixed));
    CHECK(!parse_spec_cut("-0.01", &adaptive, &fixed));
    CHECK(!parse_spec_cut("1.01", &adaptive, &fixed));
    CHECK(!parse_spec_cut("0.5junk", &adaptive, &fixed));

    uint16_t port = 0u;
    CHECK(parse_port("1", &port) && port == 1u);
    CHECK(parse_port("65535", &port) && port == 65535u);
    CHECK(!parse_port("0", &port));
    CHECK(!parse_port("65536", &port));
    CHECK(!parse_port("-1", &port));
}

// Texts no strict float parser may accept.
const std::vector<std::string> kBadFloats = {
    "",      " ",      " 1",        "1 ",       "\t1",     "1\n",  "1.5abc", "1,5",  "1.2.3",  "nan",  "NaN",
    "-nan",  "nan(1)", "inf",       "-inf",     "Infinity", "0x10", "0x1p3",  "0X1.8P1", "-0x1", "+1",   "+-1",
    "--1",   "-",      ".",         "e5",       "1e",       "1e+",  "1e400",  "-1e400", "1e-400",
    std::string("1\0", 2), std::string("\0001", 2), std::string("1\0002", 3)};

void test_targeted_bench_cli_parsers() {
    double d = -7.0;
    float  f = -7.0f;
    uint64_t b = 77u;
    for (const std::string& s : kBadFloats) {
        CHECK(!parse_f64_finite(s, &d) && d == -7.0);
        CHECK(!parse_f32_finite(s, &f) && f == -7.0f);
        CHECK(!parse_gib_f64_bytes(s, &b) && b == 77u);
    }
    CHECK(!parse_f64_finite("1", nullptr));
    CHECK(parse_f64_finite("0", &d) && d == 0.0);
    CHECK(parse_f64_finite("-2.5", &d) && d == -2.5);
    CHECK(parse_f64_finite(".5", &d) && d == 0.5);
    CHECK(parse_f64_finite("1e3", &d) && d == 1000.0);
    CHECK(parse_f64_finite("1.5E-1", &d) && d == 0.15);
    CHECK(parse_f64_finite("1e50", &d) && d == 1e50);  // beyond float, fine for double

    // Fractional GiB: sign, overflow and collapse-to-zero guards.
    CHECK(!parse_gib_f64_bytes("1", nullptr));
    CHECK(parse_gib_f64_bytes("0", &b) && b == 0u);
    CHECK(parse_gib_f64_bytes("14", &b) && b == (14ULL << 30));
    CHECK(parse_gib_f64_bytes("0.5", &b) && b == (1ULL << 29));
    CHECK(parse_gib_f64_bytes("17179869183", &b) && b == (kMaxGibCount << 30));
    b = 77u;
    for (const char* s : {"17179869184", "1e300", "-1", "-0", "-0.5", "-1e-9", "1e-12"}) {
        CHECK(!parse_gib_f64_bytes(s, &b) && b == 77u);
    }

    int32_t id = -7;
    CHECK(parse_token_id("0", &id) && id == 0);
    CHECK(parse_token_id("2147483647", &id) && id == INT32_MAX);
    CHECK(!parse_token_id("1", nullptr));
    id = -7;
    for (const char* s : {"2147483648", "4294967295", "4294967296", "-1", "+1", "", " 1", "1x"}) {
        CHECK(!parse_token_id(s, &id) && id == -7);
    }

    std::vector<uint32_t> u;
    std::vector<int32_t>  ids;
    CHECK(!parse_u32_list("1", nullptr) && !parse_token_id_list("1", nullptr));
    CHECK(parse_u32_list("7", &u) && u == std::vector<uint32_t>{7u});
    CHECK(parse_u32_list("128,1024,4294967295", &u) && u == (std::vector<uint32_t>{128u, 1024u, UINT32_MAX}));
    CHECK(parse_token_id_list("0,2147483647", &ids) && ids == (std::vector<int32_t>{0, INT32_MAX}));
    const std::vector<uint32_t> u_before   = u;
    const std::vector<int32_t>  ids_before = ids;
    for (const std::string& s :
         {std::string(""), std::string(","), std::string(",1"), std::string("1,"), std::string("1,,2"),
          std::string("1, 2"), std::string("1 ,2"), std::string("-1,2"), std::string("1,+2"), std::string("1,2x"),
          std::string("1;2"), std::string("1.5,2"), std::string("0x10"), std::string("1,4294967296"),
          std::string("1\0,2", 4), std::string("1,2\0", 4)}) {
        CHECK(!parse_u32_list(s, &u) && u == u_before);
        CHECK(!parse_token_id_list(s, &ids) && ids == ids_before);
    }
    CHECK(!parse_token_id_list("1,2147483648", &ids) && ids == ids_before);

    // Safetensors `data_offsets` fields: JSON whitespace is fine, everything else is not.
    uint64_t j = 77u;
    CHECK(!parse_json_u64("1", nullptr));
    CHECK(parse_json_u64("0", &j) && j == 0u);
    CHECK(parse_json_u64(" \t\r\n18446744073709551615 ", &j) && j == UINT64_MAX);
    j = 77u;
    for (const std::string& s : {std::string(""), std::string("  "), std::string("-1"), std::string("1 2"),
                                 std::string("1]"), std::string("\v1"), std::string("1.0"),
                                 std::string("18446744073709551616"), std::string("1\0", 2)}) {
        CHECK(!parse_json_u64(s, &j) && j == 77u);
    }
}

void test_targeted_mg_prefix_offload() {
    // min_unpinned_tokens env parser.
    CHECK(mg_parse_prefix_min_tokens(nullptr) == kMgDefaultPrefixMinTokens);
    CHECK(mg_parse_prefix_min_tokens("") == kMgDefaultPrefixMinTokens);
    CHECK(mg_parse_prefix_min_tokens("-1") == kMgDefaultPrefixMinTokens);
    CHECK(mg_parse_prefix_min_tokens("64abc") == kMgDefaultPrefixMinTokens);
    CHECK(mg_parse_prefix_min_tokens("0") == 0u);
    CHECK(mg_parse_prefix_min_tokens("64") == 64u);
    CHECK(mg_parse_prefix_min_tokens("512") == 512u);

    // W12_PREFILL_FIRST_TOK=1 split policy.
    CHECK(!mg_should_split_first_tok_for_cache(false, true, true, 1024u, 512u));
    CHECK(!mg_should_split_first_tok_for_cache(true, false, true, 1024u, 512u));
    CHECK(!mg_should_split_first_tok_for_cache(true, true, false, 1024u, 512u));
    CHECK(!mg_should_split_first_tok_for_cache(true, true, true, 1u, 0u));
    CHECK(!mg_should_split_first_tok_for_cache(true, true, true, 512u, 512u));  // P-1 = 511 < 512
    CHECK(mg_should_split_first_tok_for_cache(true, true, true, 513u, 512u));   // P-1 = 512 >= 512
    CHECK(mg_should_split_first_tok_for_cache(true, true, true, 300u, 64u));

    // Capture floor gate.
    CHECK(!mg_should_capture_prefix(true, true, 511u, 0u, 512u));
    CHECK(mg_should_capture_prefix(true, true, 512u, 0u, 512u));
    CHECK(!mg_should_capture_prefix(true, true, 512u, 512u, 512u));
    CHECK(mg_should_capture_prefix(true, true, 10u, 0u, 0u));

    // In-flight overlap detection.
    const std::vector<int32_t> pfx{10, 20, 30, 40};
    const std::vector<int32_t> same_ext{10, 20, 30, 40, 50};
    const std::vector<int32_t> disjoint{10, 20, 99, 40, 50};
    CHECK(mg_prefix_overlaps_inflight(same_ext, 4u, pfx));
    CHECK(!mg_prefix_overlaps_inflight(same_ext, 3u, pfx));   // max_match < inflight.size()
    CHECK(!mg_prefix_overlaps_inflight(disjoint, 4u, pfx));   // disjoint prompt pays 0 ms wait

    // MgSnapWorker: async commit, busy rejection (drop), and std::bad_alloc graceful absorption.
    MgSnapWorker w;
    std::atomic<int> ran{0};
    CHECK(w.try_submit([&]() -> Status {
        ran.fetch_add(1);
        return Status::Ok();
    }));
    w.wait_idle();
    CHECK(ran.load() == 1);
    CHECK(w.completed() == 1u && w.errors() == 0u);

    CHECK(w.try_submit([]() -> Status { throw std::bad_alloc(); }));
    w.wait_idle();
    CHECK(w.errors() == 1u && w.completed() == 1u);
    w.stop();
}

// =====================================================================================================================
// 2. Deterministic-seed randomized property tests (1,000+ trials)
// =====================================================================================================================
void prop_fuzz_nc_validate(uint64_t seed) {
    Rng      r(seed);
    uint32_t ok_cnt = 0u, oob_cnt = 0u, overflow_cnt = 0u, empty_cnt = 0u;
    for (uint32_t t = 0u; t < 1000u; ++t) {
        const uint32_t V       = (t % 50u == 0u) ? 0u : (1u + static_cast<uint32_t>(r.below(262144u)));
        const uint32_t max_len = static_cast<uint32_t>(r.below(128u));
        const bool     exact   = r.chance(1, 2);
        uint32_t       len     = 0u;
        switch (t % 6u) {
            case 0u: len = 0u; break;
            case 1u: len = max_len; break;
            case 2u: len = max_len + 1u; break;
            case 3u: len = (max_len > 0u) ? (max_len - 1u) : 0u; break;
            default: len = 1u + static_cast<uint32_t>(r.below(std::max<uint32_t>(1u, max_len + 4u))); break;
        }
        std::vector<int32_t> toks(len);
        bool                 has_oob = false;
        for (uint32_t i = 0u; i < len; ++i) {
            if (V == 0u || r.chance(1, 16)) {
                if (r.chance(1, 3)) {
                    toks[i] = r.chance(1, 4) ? INT32_MIN : (-1 - static_cast<int32_t>(r.below(10000u)));
                } else {
                    toks[i] = r.chance(1, 4) ? INT32_MAX : static_cast<int32_t>(V + r.below(10000u));
                }
                has_oob = true;
            } else {
                toks[i] = static_cast<int32_t>(r.below(V));
            }
        }
        const Status st = nc_validate_prompt_tokens(toks, V, max_len, exact, "fuzz");
        if (V == 0u) {
            CHECK(st.code == ErrorCode::FormatError);
        } else if (len == 0u) {
            CHECK(st.code == ErrorCode::InvalidArgument);
            ++empty_cnt;
        } else if (exact ? (len > max_len) : (len >= max_len)) {
            CHECK(st.code == ErrorCode::ContextOverflow);
            ++overflow_cnt;
        } else if (has_oob) {
            CHECK(st.code == ErrorCode::InvalidArgument);
            ++oob_cnt;
        } else {
            CHECK(st.ok());
            ++ok_cnt;
        }
    }
    CHECK(ok_cnt > 100u && oob_cnt > 50u && overflow_cnt > 100u && empty_cnt > 50u);
}

void prop_fuzz_cli_parsers(uint64_t seed) {
    Rng r(seed ^ 0xC119A45EULL);
    for (uint32_t t = 0u; t < 1000u; ++t) {
        // Valid u32 / u64 round-trip.
        const uint32_t v32 = r.next_u32();
        uint32_t       g32 = 0u;
        CHECK(parse_u32(std::to_string(v32), &g32) && g32 == v32);

        // Negative wraparound or trailing junk must ALWAYS fail.
        CHECK(!parse_u32("-" + std::to_string(1u + (v32 % 1000000u)), &g32));
        CHECK(!parse_u32(std::to_string(v32) + "x", &g32));

        const uint64_t v64 = r.next_u64();
        uint64_t       g64 = 0u;
        CHECK(parse_u64(std::to_string(v64), &g64) && g64 == v64);
        CHECK(!parse_u64("-" + std::to_string(1ULL + (v64 % 1000000ULL)), &g64));
        CHECK(!parse_u64(std::to_string(v64) + "G", &g64));

        // GiB << 30 exact overflow boundary check.
        const uint64_t gb  = r.chance(1, 2) ? (r.next_u64() % (kMaxGibCount + 1ULL))
                                            : (kMaxGibCount + 1ULL + (r.next_u64() % 1000000ULL));
        uint64_t       out = 0u;
        const bool     ok  = parse_gib_bytes(std::to_string(gb), &out);
        CHECK(ok == (gb <= kMaxGibCount));
        if (ok) CHECK((out >> 30) == gb);

        // spec-cut float in [0, 1] vs out-of-range.
        const uint32_t bps = static_cast<uint32_t>(r.below(20001u));  // 0.0000 .. 2.0000
        char           buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", double(bps) / 10000.0);
        bool  ad = true;
        float fx = -1.0f;
        const bool cut_ok = parse_spec_cut(buf, &ad, &fx);
        CHECK(cut_ok == (bps <= 10000u));
        if (cut_ok) CHECK(!ad && std::isfinite(fx) && fx >= 0.0f && fx <= 1.0f);
    }
}

void prop_fuzz_bench_cli_parsers(uint64_t seed) {
    Rng r(seed ^ 0xBE7C4C11ULL);
    // Inserting any of these anywhere in a valid number must invalidate it (',' is exercised separately for lists).
    const std::string_view poison(" \t\n\v\f\rxXpPnNiIgG_;:\0", 20);
    auto corrupt = [&](std::string s) {
        s.insert(static_cast<size_t>(r.below(s.size() + 1u)), 1u, poison[static_cast<size_t>(r.below(poison.size()))]);
        return s;
    };
    char buf[64];
    for (uint32_t t = 0u; t < 1000u; ++t) {
        // f64: %.17g round-trips bit-exactly; corruption, '+' and hex spellings fail and leave the output untouched.
        const double mant = static_cast<double>(r.next_u64() >> 11) / 9007199254740992.0;
        const double v    = std::ldexp(r.chance(1, 2) ? mant : -mant, static_cast<int>(r.below(1800u)) - 900);
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        double d = 0.0;
        CHECK(parse_f64_finite(buf, &d) && d == v);
        d = -7.0;
        CHECK(!parse_f64_finite(corrupt(buf), &d) && d == -7.0);
        CHECK(!parse_f64_finite("+" + std::string(buf), &d) && d == -7.0);
        std::snprintf(buf, sizeof(buf), "%a", v);
        CHECK(!parse_f64_finite(buf, &d) && d == -7.0);
        CHECK(!parse_f64_finite("1e" + std::to_string(309u + r.below(100000u)), &d) && d == -7.0);

        // f32 shares the grammar.
        const float vf = std::ldexp(static_cast<float>(mant), static_cast<int>(r.below(180u)) - 90);
        float       f  = 0.0f;
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(vf));
        CHECK(parse_f32_finite(buf, &f) && f == vf);
        CHECK(!parse_f32_finite(corrupt(buf), &f) && f == vf);

        // GiB: agrees with the integer parser on whole values (both sides of the 2^64 edge), exact on /1024 fractions.
        const uint64_t gib = r.chance(1, 2) ? r.below(kMaxGibCount + 1ULL) : (kMaxGibCount - 8u + r.below(17u));
        uint64_t       bi = 0u, bf = 0u;
        const bool     ok = parse_gib_bytes(std::to_string(gib), &bi);
        CHECK(parse_gib_f64_bytes(std::to_string(gib), &bf) == ok && bf == bi);
        const uint64_t k = r.below(1u << 20);
        std::snprintf(buf, sizeof(buf), "%.10f", static_cast<double>(k) / 1024.0);
        CHECK(parse_gib_f64_bytes(buf, &bf) && bf == (k << 20));
        bf = 77u;
        CHECK(!parse_gib_f64_bytes("-" + std::string(buf), &bf) && bf == 77u);
        CHECK(!parse_gib_f64_bytes(corrupt(buf), &bf) && bf == 77u);

        // Lists: round-trip, then one corrupted / emptied / signed / overflowing item poisons the whole list.
        const size_t             n = 1u + static_cast<size_t>(r.below(8u));
        std::vector<uint32_t>    want_u(n), got_u;
        std::vector<int32_t>     want_i(n), got_i;
        std::vector<std::string> su(n), si(n);
        for (size_t i = 0; i < n; ++i) {
            want_u[i] = r.next_u32();
            want_i[i] = static_cast<int32_t>(r.next_u32() >> 1);
            su[i]     = std::to_string(want_u[i]);
            si[i]     = std::to_string(want_i[i]);
        }
        auto join = [](const std::vector<std::string>& items) {
            std::string s;
            for (size_t i = 0; i < items.size(); ++i) s += (i > 0u ? "," : "") + items[i];
            return s;
        };
        CHECK(parse_u32_list(join(su), &got_u) && got_u == want_u);
        CHECK(parse_token_id_list(join(si), &got_i) && got_i == want_i);
        // A full-range u32 list is a valid token-id list iff every item fits int32.
        bool fits = true;
        for (const uint32_t x : want_u) fits = fits && x <= static_cast<uint32_t>(INT32_MAX);
        std::vector<int32_t> tmp;
        CHECK(parse_token_id_list(join(su), &tmp) == fits);

        const size_t at = static_cast<size_t>(r.below(n));
        auto         spoil = [&](const std::string& item) -> std::string {
            switch (r.below(5u)) {
                case 0u: return "";
                case 1u: return "-" + item;
                case 2u: return "+" + item;
                case 3u: return std::to_string((1ULL << 32) + r.next_u32());
                default: return corrupt(item);
            }
        };
        su[at] = spoil(su[at]);
        si[at] = spoil(si[at]);
        CHECK(!parse_u32_list(join(su), &got_u) && got_u == want_u);
        CHECK(!parse_token_id_list(join(si), &got_i) && got_i == want_i);

        // JSON integers: whitespace padding is transparent, signs and overflow are not.
        const uint64_t    v64 = r.next_u64();
        const std::string pad(static_cast<size_t>(r.below(4u)), " \t\n\r"[r.below(4u)]);
        uint64_t          j = 0u;
        CHECK(parse_json_u64(pad + std::to_string(v64) + pad, &j) && j == v64);
        CHECK(!parse_json_u64(pad + "-" + std::to_string(v64), &j) && j == v64);
        CHECK(!parse_json_u64(std::to_string(v64) + "00000000000000000000", &j) == (v64 != 0u));
    }
}

void prop_fuzz_mg_prefix_policy(uint64_t seed) {
    Rng r(seed ^ 0xA515CAFEULL);
    for (uint32_t t = 0u; t < 1000u; ++t) {
        const uint32_t P       = static_cast<uint32_t>(r.below(2048u));
        const uint32_t min_tok = static_cast<uint32_t>(r.below(1024u));
        const bool     w12     = r.chance(1, 2);
        const bool     pc_on   = r.chance(4, 5);
        const bool     allow   = r.chance(4, 5);

        const bool split = mg_should_split_first_tok_for_cache(w12, pc_on, allow, P, min_tok);
        const uint32_t prefill_end = (w12 && !split) ? P : (P > 0u ? P - 1u : 0u);
        const uint32_t max_match   = (P > 0u) ? std::min<uint32_t>(P - 1u, prefill_end) : 0u;
        // Core invariant: whenever prefix caching is enabled and P - 1 qualifies under min_tok,
        // prefill_end == P - 1 == max_match so capture and repeat lookup ALWAYS agree on key length!
        if (pc_on && allow && P >= 2u && (min_tok == 0u || P - 1u >= min_tok)) {
            CHECK(prefill_end == P - 1u);
            CHECK(max_match == prefill_end);
            CHECK(mg_should_capture_prefix(pc_on, allow, prefill_end, 0u, min_tok));
        }

        // Overlap check consistency.
        const uint32_t n_in = 1u + static_cast<uint32_t>(r.below(64u));
        const uint32_t n_if = static_cast<uint32_t>(r.below(64u));
        std::vector<int32_t> inc(n_in), inf(n_if);
        for (uint32_t i = 0u; i < n_in; ++i) inc[i] = static_cast<int32_t>(r.below(8u));
        if (n_if > 0u && n_if <= n_in && r.chance(1, 2)) {
            for (uint32_t i = 0u; i < n_if; ++i) inf[i] = inc[i];
            if (r.chance(1, 3)) inf[r.below(n_if)] ^= 1;
        } else {
            for (uint32_t i = 0u; i < n_if; ++i) inf[i] = static_cast<int32_t>(r.below(8u));
        }
        const uint32_t mm   = static_cast<uint32_t>(r.below(n_in + 1u));
        bool           want = (n_if > 0u && n_if <= mm && n_if <= n_in);
        for (uint32_t i = 0u; want && i < n_if; ++i) {
            if (inc[i] != inf[i]) want = false;
        }
        CHECK(mg_prefix_overlaps_inflight(inc, mm, inf) == want);
    }
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv);
    test_targeted_nc_validation();
    test_targeted_cli_parsers();
    test_targeted_bench_cli_parsers();
    test_targeted_mg_prefix_offload();
    prop_fuzz_nc_validate(cfg.seed);
    prop_fuzz_cli_parsers(cfg.seed);
    prop_fuzz_bench_cli_parsers(cfg.seed);
    prop_fuzz_mg_prefix_policy(cfg.seed);
    std::printf("prop_nc_token_bounds: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
