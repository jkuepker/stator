// tests/muse_glimmer/prop_mg_c2r1.cpp — host property tests (fixed seed) of the Campaign 2 Round 1 helpers:
//   * SWA KV reuse: on the absolute 64-key grid every query row sees the same visible-key tiles under kBM = 128 and
//     kBM = 192 CTA grouping, and every visible key is inside the CTA's loaded range.
//   * DFlash tap clip: simulated multi-chunk prefill; every tap row the drafter ingest reads was written.

#include "models/muse_glimmer/mg_c2r1_helpers.hpp"

#include <cstdio>
#include <random>
#include <utility>
#include <vector>

using namespace stator::muse_glimmer;

namespace {

int g_checks = 0, g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(c)) {                                                           \
            ++g_fail;                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

using Rng = std::mt19937_64;
uint32_t below(Rng& r, uint32_t n) { return static_cast<uint32_t>(r() % n); }

// Non-empty [first, last] visible key ranges of each 64-key tile for flat row f, as the reversed CTA grid sees them.
std::vector<std::pair<int32_t, int32_t>> row_tiles(uint32_t f, uint32_t n_flat, uint32_t bm, uint32_t g, int32_t hist,
                                                   uint32_t cap, uint32_t window, uint32_t mask) {
    const uint32_t f0    = f / bm * bm;
    const uint32_t f_end = f0 + bm < n_flat ? f0 + bm : n_flat;
    const int32_t  first = hist + int32_t(f0 / g), last = hist + int32_t((f_end - 1u) / g);
    const int32_t  qp = hist + int32_t(f / g);
    const int32_t  cta_lo = mg_c2r1_swa_key_lo(first, hist, cap, window);
    const int32_t  lo     = mg_c2r1_swa_key_lo(qp, hist, cap, window);
    CHECK(lo >= cta_lo && qp <= last);  // every visible key of the row is loaded
    std::vector<std::pair<int32_t, int32_t>> out;
    for (int32_t t0 = mg_c2r1_tile_anchor(cta_lo, mask); t0 <= last; t0 += 64) {
        const int32_t a = t0 > lo ? t0 : lo, b = t0 + 63 < qp ? t0 + 63 : qp;
        if (a <= b) out.emplace_back(a, b);
    }
    return out;
}

void prop_swa_tiles() {
    Rng rng(0xC2B192);
    CHECK(mg_c2r1_tile_anchor(0, 63u) == 0 && mg_c2r1_tile_anchor(63, 63u) == 0 && mg_c2r1_tile_anchor(64, 63u) == 64);
    CHECK(mg_c2r1_tile_anchor(1234, 0u) == 1234);
    CHECK(mg_c2r1_swa_key_lo(100, 0, 2112u, 2048u) == 0 && mg_c2r1_swa_key_lo(5000, 5000, 2112u, 2048u) == 2953);
    uint32_t unaligned_differs = 0u;
    for (uint32_t trial = 0; trial < 3000u; ++trial) {
        const uint32_t g = (trial & 1u) ? 16u : 8u, window = 2048u, cap = 2048u + 4160u;
        const uint32_t T = 1u + below(rng, 4160u), n_flat = T * g;
        const int32_t  hist = (trial % 3u) == 0u ? 0 : int32_t(below(rng, 20000u));
        const uint32_t f = below(rng, n_flat);
        const auto a8    = row_tiles(f, n_flat, 128u, g, hist, cap, window, 63u);
        const auto a12   = row_tiles(f, n_flat, 192u, g, hist, cap, window, 63u);
        CHECK(a8 == a12);
        // Window not moved yet: the aligned grid IS the legacy grid, so the rollback is bit-identical there.
        const auto legacy = row_tiles(f, n_flat, 128u, g, hist, cap, window, 0u);
        if (uint64_t(hist) + T <= window) CHECK(legacy == a12);
        if (legacy != a12) ++unaligned_differs;
    }
    CHECK(unaligned_differs > 0u);  // the anchoring is not vacuous once the window slides
}

void prop_tap_clip() {
    Rng rng(0xC27A9);
    CHECK(mg_c2r1_tap_first_row(0u, UINT32_MAX) == 0u && mg_c2r1_tap_first_row(100u, 50u) == 0u);
    CHECK(mg_c2r1_tap_first_row(4096u, 6145u) == 2049u);
    CHECK(mg_c2r1_tap_span(0u, 100u, 200u).rows == 0u && mg_c2r1_tap_span(64u, 64u, 100u).r0 == 100u);
    CHECK(mg_c2r1_tap_span(64u, 64u, 100u).rows == 28u && mg_c2r1_tap_span(64u, 64u, 0u).rows == 64u);
    for (uint32_t trial = 0; trial < 2000u; ++trial) {
        const uint32_t end = 1u + below(rng, 30000u), window = 2048u, chunk = 17u + below(rng, 4096u);
        const uint32_t df_lo = end > window - 1u ? end - (window - 1u) : 0u;
        uint32_t       p = below(rng, end), ingested = p > df_lo ? p : df_lo;
        while (p < end) {
            const uint32_t n     = end - p < chunk ? end - p : chunk;
            const uint32_t first = mg_c2r1_tap_first_row(p, df_lo);
            std::vector<uint8_t> written(n, 0u);
            const uint32_t mb0 = below(rng, n + 1u);  // TP = 2 two-microbatch split
            const uint32_t r0s[2] = {0u, mb0}, ns[2] = {mb0, n - mb0};
            for (int b = 0; b < 2; ++b) {
                const MgTapSpan s = mg_c2r1_tap_span(r0s[b], ns[b], first);
                CHECK(s.r0 + s.rows <= r0s[b] + ns[b]);
                for (uint32_t i = 0; i < s.rows; ++i) ++written[s.r0 + i];
            }
            const uint32_t a = p > df_lo ? p : df_lo;  // == df_ingest_prefill
            for (uint32_t i = 0; i < n; ++i) CHECK(written[i] == (p + i >= a ? 1u : 0u));
            if (a < p + n) {
                CHECK(a == ingested);
                ingested = p + n;
            }
            p += n;
        }
        CHECK(ingested == end);
    }
}

void test_env_rule() {
    CHECK(!mg_c2r1_killed(nullptr) && !mg_c2r1_killed("") && !mg_c2r1_killed("0"));
    CHECK(mg_c2r1_killed("1") && mg_c2r1_killed("00") && mg_c2r1_killed("true"));
}

}  // namespace

int main() {
    prop_swa_tiles();
    prop_tap_clip();
    test_env_rule();
    std::printf("prop_mg_c2r1: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
