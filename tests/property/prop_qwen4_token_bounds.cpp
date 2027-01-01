// tests/property/prop_qwen4_token_bounds.cpp — Targeted regression + deterministic randomized property tests
// for Round 4 Qwen4 token-ID vocab bounds hardening:
//   1. `qwen4_validate_token_ids` (boundary prompt lengths, negative / >= vocab_size IDs, zero vocab).
//   2. `qwen4_truncate_draft_chain` (MorphSpec / prompt-lookup OOB truncation & expected_acc clamping).
//   3. `ple_gather_rows_cpu` & `ple_gather_rows_scalar_cpu` defense-in-depth OOB token zero-fill, no table OOB read,
//      canary integrity, and bitwise equivalence across single- and multi-threaded paths.
//
// Pure C++20 host test (zero CUDA runtime dependency).

#include "models/qwen4/qwen4_ple_gather.hpp"
#include "prop_runner.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace stator;
using namespace stator::qwen4;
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
void test_targeted_regressions() {
    // 1a. qwen4_validate_token_ids boundary conditions
    {
        const std::vector<int32_t> empty{};
        CHECK(qwen4_validate_token_ids(empty, 1000u, 16u, "test").code == ErrorCode::InvalidArgument);

        const std::vector<int32_t> exact_max(16u, 0);
        CHECK(qwen4_validate_token_ids(exact_max, 1000u, 16u, "test").ok());

        const std::vector<int32_t> over_max(17u, 0);
        CHECK(qwen4_validate_token_ids(over_max, 1000u, 16u, "test").code == ErrorCode::ContextOverflow);

        const std::vector<int32_t> edges{0, 1, 999};
        CHECK(qwen4_validate_token_ids(edges, 1000u, 16u, "test").ok());

        const std::vector<int32_t> neg_one{0, -1, 5};
        CHECK(qwen4_validate_token_ids(neg_one, 1000u, 16u, "test").code == ErrorCode::InvalidArgument);

        const std::vector<int32_t> neg_min{INT32_MIN};
        CHECK(qwen4_validate_token_ids(neg_min, 1000u, 16u, "test").code == ErrorCode::InvalidArgument);

        const std::vector<int32_t> eq_v{0, 1000};
        CHECK(qwen4_validate_token_ids(eq_v, 1000u, 16u, "test").code == ErrorCode::InvalidArgument);

        const std::vector<int32_t> max_i32{INT32_MAX};
        CHECK(qwen4_validate_token_ids(max_i32, 1000u, 16u, "test").code == ErrorCode::InvalidArgument);

        CHECK(qwen4_validate_token_ids(edges, 0u, 16u, "test").code == ErrorCode::FormatError);
    }

    // 1b. qwen4_truncate_draft_chain edge cases
    {
        double acc = 4.5;
        const int32_t all_good[5] = {0, 1, 50, 99, 999};
        CHECK(qwen4_truncate_draft_chain(all_good, 5u, 1000u, &acc) == 5u);
        CHECK(acc == 4.5);

        acc = 4.5;
        const int32_t bad_mid[5] = {10, 20, 1000, 30, 40};
        CHECK(qwen4_truncate_draft_chain(bad_mid, 5u, 1000u, &acc) == 2u);
        CHECK(acc == 2.0);

        acc = 1.5;
        const int32_t bad_first[3] = {-1, 2, 3};
        CHECK(qwen4_truncate_draft_chain(bad_first, 3u, 1000u, &acc) == 0u);
        CHECK(acc == 0.0);

        acc = 3.0;
        CHECK(qwen4_truncate_draft_chain(nullptr, 3u, 1000u, &acc) == 0u);
        CHECK(acc == 0.0);

        acc = 3.0;
        CHECK(qwen4_truncate_draft_chain(all_good, 5u, 0u, &acc) == 0u);
        CHECK(acc == 0.0);
    }

    // 1c. ple_gather_rows_cpu defense-in-depth on OOB tokens (both small & parallel paths)
    {
        PleWeights p{};
        p.consts = kPle35b;
        uint32_t off = 0u;
        for (uint32_t h = 0u; h < kPleHeads; ++h) {
            p.consts.prime[h] = 17u + h;
            p.consts.off[h]   = off;
            off += p.consts.prime[h];
        }
        std::vector<uint8_t> table(size_t(off) * 16u, 0x38u);  // non-zero E4M3 value (1.0)
        p.present    = true;
        p.table      = table.data();
        p.table_rows = off;
        p.head_dim   = 16u;
        p.num_heads  = kPleHeads;
        p.embed_dim  = kPleHeads * 16u;
        p.vocab_size = 500u;
        p.scale      = kPleScalarScaleContract;

        const int32_t ctx[2] = {0, 0};
        // Mix valid and OOB tokens across > kPleParallelMinRows (96 rows) so helper threads execute too.
        const uint32_t rows = 96u;
        std::vector<int32_t> ids(rows, 42);
        ids[0]  = -1;
        ids[1]  = 500;
        ids[31] = INT32_MIN;
        ids[64] = INT32_MAX;
        ids[95] = 501;

        std::vector<uint32_t> r_sc(size_t(rows) * kPleHeads, 0xDEADu);
        std::vector<uint32_t> r_ba(size_t(rows) * kPleHeads, 0xDEADu);
        constexpr uint16_t    kCanary = 0xBEEFu;
        std::vector<uint16_t> out_sc(size_t(rows) * p.embed_dim + 32u, kCanary);
        std::vector<uint16_t> out_ba(size_t(rows) * p.embed_dim + 32u, kCanary);

        CHECK(ple_gather_rows_scalar_cpu(p, ids.data(), rows, ctx, kPleEosContract, r_sc.data(), out_sc.data()).ok());
        CHECK(ple_gather_rows_cpu(p, ids.data(), rows, ctx, kPleEosContract, r_ba.data(), out_ba.data()).ok());
        CHECK(r_sc == r_ba);
        CHECK(out_sc == out_ba);

        // OOB rows must be all-zero; valid rows must be non-zero (since table=0x38 -> 1.0 * scale != 0).
        for (uint32_t r = 0u; r < rows; ++r) {
            const bool oob = !ple_token_in_bounds(ids[r], p.vocab_size);
            bool any_nz = false;
            for (uint32_t d = 0u; d < p.embed_dim; ++d) {
                if (out_ba[size_t(r) * p.embed_dim + d] != 0u) any_nz = true;
            }
            if (oob) {
                CHECK(!any_nz);
                for (uint32_t h = 0u; h < kPleHeads; ++h) CHECK(r_ba[size_t(r) * kPleHeads + h] == 0u);
            } else {
                CHECK(any_nz);
            }
        }
        // Guard canary intact.
        for (size_t i = size_t(rows) * p.embed_dim; i < out_ba.size(); ++i) CHECK(out_ba[i] == kCanary);

        // Null pointer & bad prime checks return clean errors.
        CHECK(!ple_gather_rows_cpu(p, nullptr, 4u, ctx, 0, r_ba.data(), out_ba.data()).ok());
        CHECK(ple_gather_rows_cpu(p, nullptr, 0u, nullptr, 0, nullptr, nullptr).ok());
        PleWeights bad_prime = p;
        bad_prime.consts.prime[3] = 0u;
        CHECK(!ple_gather_rows_cpu(bad_prime, ids.data(), 4u, ctx, 0, r_ba.data(), out_ba.data()).ok());
    }
}

// =====================================================================================================================
// 2. Randomized property: prompt validation & draft-chain truncation
// =====================================================================================================================
void prop_validate_and_truncate(const prop::Config& cfg) {
    Rng r(prop::trial_seed(cfg.seed, 1u));

    for (uint32_t t = 0u; t < 300u; ++t) {
        const uint32_t V       = 1u + static_cast<uint32_t>(r.below(250000u));
        const uint32_t max_len = 1u + static_cast<uint32_t>(r.below(128u));
        uint32_t       len     = 0u;
        switch (t % 5u) {
            case 0u: len = 0u; break;
            case 1u: len = max_len; break;
            case 2u: len = max_len + 1u; break;
            default: len = 1u + static_cast<uint32_t>(r.below(max_len)); break;
        }
        std::vector<int32_t> ids(len);
        bool has_oob = false;
        for (uint32_t i = 0u; i < len; ++i) {
            if (r.chance(1, 20)) {
                ids[i]  = r.chance(1, 2) ? -1 - static_cast<int32_t>(r.below(1000u))
                                         : static_cast<int32_t>(V + r.below(1000u));
                has_oob = true;
            } else {
                ids[i] = static_cast<int32_t>(r.below(V));
            }
        }
        const Status st = qwen4_validate_token_ids(ids, V, max_len, "prop");
        if (len == 0u) {
            CHECK(st.code == ErrorCode::InvalidArgument);
        } else if (len > max_len) {
            CHECK(st.code == ErrorCode::ContextOverflow);
        } else if (has_oob) {
            CHECK(st.code == ErrorCode::InvalidArgument);
        } else {
            CHECK(st.ok());
        }
    }

    for (uint32_t t = 0u; t < 500u; ++t) {
        const uint32_t V = 1u + static_cast<uint32_t>(r.below(250000u));
        const uint32_t k = static_cast<uint32_t>(r.below(32u));
        std::vector<int32_t> chain(k);
        uint32_t expected_first_oob = k;
        for (uint32_t i = 0u; i < k; ++i) {
            if (r.chance(1, 5)) {
                chain[i] = r.chance(1, 2) ? -1 - static_cast<int32_t>(r.below(500u))
                                          : static_cast<int32_t>(V + r.below(500u));
                if (expected_first_oob == k) expected_first_oob = i;
            } else {
                chain[i] = static_cast<int32_t>(r.below(V));
            }
        }
        const double orig_acc = static_cast<double>(r.below(k + 5u)) * 0.75;
        double       acc      = orig_acc;
        const uint32_t got    = qwen4_truncate_draft_chain(chain.data(), k, V, &acc);
        CHECK(got == expected_first_oob);
        for (uint32_t i = 0u; i < got; ++i) {
            CHECK(chain[i] >= 0 && static_cast<uint32_t>(chain[i]) < V);
        }
        if (got < k) {
            CHECK(acc <= static_cast<double>(got));
        } else if (k > 0u) {
            CHECK(acc == orig_acc);
        }
    }
}

// =====================================================================================================================
// 3. Randomized property: PLE gather OOB safety & scalar/batched bitwise parity
// =====================================================================================================================
struct PleOobCase {
    uint64_t seed       = 0;
    uint32_t rows       = 0;
    uint32_t head_dim   = 16;
    uint32_t vocab_size = 1024;
    bool     truncated  = false;
};

PleOobCase gen_ple_oob(Rng& r) {
    static const std::vector<uint32_t> kRows = {0, 1, 2, 15, 31, 32, 33, 63, 64, 65, 96, 128, 192};
    PleOobCase c;
    c.seed       = r.next_u64();
    c.rows       = r.chance(1, 2) ? r.pick(kRows) : static_cast<uint32_t>(r.below(200u));
    c.head_dim   = r.chance(1, 2) ? 16u : (1u + static_cast<uint32_t>(r.below(64u)));
    c.vocab_size = 16u + static_cast<uint32_t>(r.below(50000u));
    c.truncated  = r.chance(1, 12);
    return c;
}

bool check_ple_oob(const PleOobCase& c, std::string* why) {
    constexpr size_t   kGuard  = 32;
    constexpr uint16_t kCanary = 0x5A3Cu;
    Rng r(c.seed);

    PleWeights p{};
    p.consts = kPle35b;
    uint32_t off = 0u;
    for (uint32_t h = 0u; h < kPleHeads; ++h) {
        p.consts.prime[h] = static_cast<uint32_t>(r.range(1, 128));
        p.consts.off[h]   = off;
        off += p.consts.prime[h];
    }
    std::vector<uint8_t> table = r.bytes(size_t(off) * c.head_dim);
    p.present    = true;
    p.table      = table.data();
    p.table_rows = c.truncated ? (off / 2u) : off;
    p.head_dim   = c.head_dim;
    p.num_heads  = kPleHeads;
    p.embed_dim  = kPleHeads * c.head_dim;
    p.vocab_size = c.vocab_size;
    p.scale      = kPleScalarScaleContract;

    int32_t ctx[2] = {static_cast<int32_t>(r.below(c.vocab_size)), static_cast<int32_t>(r.below(c.vocab_size))};
    if (r.chance(1, 8)) ctx[0] = -1;
    if (r.chance(1, 8)) ctx[1] = static_cast<int32_t>(c.vocab_size + 5u);

    std::vector<int32_t> ids(c.rows);
    for (uint32_t i = 0u; i < c.rows; ++i) {
        if (r.chance(1, 4)) {
            ids[i] = r.chance(1, 2) ? -1 - static_cast<int32_t>(r.below(100000u))
                                    : static_cast<int32_t>(c.vocab_size + r.below(100000u));
        } else {
            ids[i] = static_cast<int32_t>(r.below(c.vocab_size));
        }
    }

    const size_t n = size_t(c.rows) * p.embed_dim;
    std::vector<uint32_t> r_sc(size_t(c.rows) * kPleHeads + 1u, 0x7777u);
    std::vector<uint32_t> r_ba(r_sc.size(), 0x7777u);
    std::vector<uint16_t> out_sc(n + kGuard, kCanary);
    std::vector<uint16_t> out_ba(n + kGuard, kCanary);

    const Status s_sc = ple_gather_rows_scalar_cpu(p, ids.data(), c.rows, ctx, kPleEosContract, r_sc.data(), out_sc.data());
    const Status s_ba = ple_gather_rows_cpu(p, ids.data(), c.rows, ctx, kPleEosContract, r_ba.data(), out_ba.data());

    if (s_sc.code != s_ba.code) {
        *why = "status code mismatch: " + s_sc.message + " vs " + s_ba.message;
        return false;
    }
    for (size_t i = n; i < n + kGuard; ++i) {
        if (out_sc[i] != kCanary || out_ba[i] != kCanary) {
            *why = "canary overwritten past end of output";
            return false;
        }
    }
    if (!s_sc.ok()) return true;
    if (r_sc != r_ba) {
        *why = "row_scratch mismatch between scalar and batched gather";
        return false;
    }
    if (out_sc != out_ba) {
        *why = "output mismatch between scalar and batched gather";
        return false;
    }
    for (uint32_t row = 0u; row < c.rows; ++row) {
        if (!ple_token_in_bounds(ids[row], p.vocab_size)) {
            for (uint32_t d = 0u; d < p.embed_dim; ++d) {
                if (out_ba[size_t(row) * p.embed_dim + d] != 0u) {
                    *why = "OOB row was not zero-filled";
                    return false;
                }
            }
            for (uint32_t h = 0u; h < kPleHeads; ++h) {
                if (r_ba[size_t(row) * kPleHeads + h] != 0u) {
                    *why = "OOB row_scratch was not zero-filled";
                    return false;
                }
            }
        }
    }
    return true;
}

std::string show_ple_oob(const PleOobCase& c) {
    return "seed=" + prop::hex64(c.seed) + " rows=" + std::to_string(c.rows) +
           " hd=" + std::to_string(c.head_dim) + " V=" + std::to_string(c.vocab_size) +
           " trunc=" + std::to_string(c.truncated);
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv);
    test_targeted_regressions();
    prop_validate_and_truncate(cfg);

    prop::Config pcfg = cfg;
    if (pcfg.trials < 200u) pcfg.trials = 200u;
    const bool ple_ok =
        prop::check<PleOobCase>("PLE gather OOB zero-fill & scalar==batched parity", pcfg, gen_ple_oob, check_ple_oob,
                                show_ple_oob);
    if (!ple_ok) ++g_fail;

    std::printf("prop_qwen4_token_bounds: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
