// tests/property/prop_qwen4_dflash_ring.cpp — deterministic seeded property tests for the Qwen4 DFlash2 drafter's KV ring,
// rollback clamp, adaptive-k math and suffix lookup. GPU-free: every property drives the SAME pure functions the drafter
// runs (`stator::qwen4::dflash_detail`), against an independent model.
//
//   P1  ring wraparound (`pos % 2112`) == an infinite LINEAR KV reference, over randomised ingest / re-ingest / propose
//       (speculative block rows) / truncate / reset sequences of > 10000 positions; the ingest row-skipping optimisation
//       leaves the ring bit-identical to writing every row; every accept decision (`ingest_ok`, `propose_ok`,
//       `truncate_kv`) is SAFE (accepted => the attention window really is intact in the ring) and, whenever the model's
//       intact-region bound is exact, NECESSARY (rejected / reset => the window really would be corrupt).
//   P2  `truncate_kv` clamp invariants: never grows, exactly "window resident", monotone in `new_len`, idempotent, never
//       resets a fresh / unwrapped slot, and a rollback within the ring slack (65 - B rows) never resets.
//   P3  the block attention span (<= window - 1 + B <= 2112) never aliases in the ring and the block's own speculative
//       writes only evict positions outside the window.
//   P4  `ingest_first_row` computes exactly min(n, pos0 + n, cap) rows, all the ones that survive in the ring.
//   P5  adaptive-k monotonicity (conf_cut up => k down, k_max up => k up) + bucket math bounds / monotonicity.
//   P6  suffix lookup == a brute-force reference; invariants (<= min(k_max, block - 1), most recent occurrence, never
//       extrapolated, disabled => miss) and the catch-up property (accepting the proposed tokens keeps the match alive).
//
// Replay a failure with the printed `STATOR_PROP_SEED=<seed> STATOR_PROP_TRIALS=<n>`. Default 1000 trials per property.

#include "prop_runner.hpp"

#include "models/qwen4/qwen4_dflash.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace prop = stator::prop;
namespace dd   = stator::qwen4::dflash_detail;
using stator::qwen4::kDFlashRingCap;
using stator::qwen4::kDFlashRingSlack;

namespace {

constexpr uint32_t kCap          = kDFlashRingCap;
constexpr uint32_t kMaxPositions = 60000;

uint64_t enc(uint32_t version, uint32_t pos) { return (uint64_t(version) << 32) | (uint64_t(pos) + 1u); }

#define SIM_FAIL(...)                               \
    do {                                            \
        char _b[256];                               \
        std::snprintf(_b, sizeof(_b), __VA_ARGS__); \
        *why = _b;                                  \
        return false;                               \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// P1: ring vs linear model
// ---------------------------------------------------------------------------------------------------------------------
struct SimInput {
    uint64_t seed        = 1;
    uint32_t ops         = 60;
    uint32_t window      = 2048;
    uint32_t block       = 8;
    bool     small_steps = false; // long-haul flavour: verify-sized ingests, shallow rewinds only (walks far past 10000 positions)
};

struct Model {
    uint32_t              window, block;
    dd::SlotKv            st;
    std::vector<uint64_t> ring;      // what the drafter keeps (ingest skips rows later rows of the same ingest overwrite)
    std::vector<uint64_t> ring_full; // reference ring: EVERY row of every ingest written, ascending
    std::vector<uint32_t> lin;       // the infinite linear buffer: version of the last write of position p (0 = never)
    uint32_t              ver     = 0;
    uint32_t              max_pos = 0;

    Model(uint32_t w, uint32_t b) : window(w), block(b), ring(kCap, 0), ring_full(kCap, 0) {}

    void clear() {
        st = dd::SlotKv{};
        std::fill(ring.begin(), ring.end(), 0);
        std::fill(ring_full.begin(), ring_full.end(), 0);
        lin.clear();
    }
};

void apply_write(std::vector<uint64_t>& ring, std::vector<uint64_t>* ring_full, std::vector<uint32_t>& lin, uint32_t pos0,
                 uint32_t n, uint32_t first, uint32_t version) {
    if (lin.size() < size_t(pos0) + n) lin.resize(size_t(pos0) + n, 0u);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t p = pos0 + i;
        lin[p]           = version;
        if (ring_full != nullptr) (*ring_full)[dd::ring_slot(p)] = enc(version, p);
        if (i >= first) ring[dd::ring_slot(p)] = enc(version, p);
    }
}

bool intact(const std::vector<uint64_t>& ring, const std::vector<uint32_t>& lin, uint32_t p) {
    return p < lin.size() && lin[p] != 0u && ring[dd::ring_slot(p)] == enc(lin[p], p);
}

// Every position the block attention at `anchor` reads as CONTEXT ([window_lo, anchor)) must hold exactly the linear
// buffer's latest value.
bool window_ok(const std::vector<uint64_t>& ring, const std::vector<uint32_t>& lin, uint32_t anchor, uint32_t window) {
    for (uint32_t p = dd::window_lo(anchor, window); p < anchor; ++p) {
        if (!intact(ring, lin, p)) return false;
    }
    return true;
}

// The model's own intact-region bound: the smallest L such that every position in [L, kv_len) is intact.
uint32_t true_lo(const Model& m) {
    uint32_t L = m.st.kv_len;
    while (L > 0u && intact(m.ring, m.lin, L - 1u)) --L;
    return L;
}

uint32_t pick_ingest_len(prop::Rng& rng, bool small_steps) {
    const uint64_t r = rng.below(100);
    if (small_steps) return uint32_t(rng.range(1, 9));
    if (r < 70) return uint32_t(rng.range(1, 16));
    if (r < 90) return uint32_t(rng.range(17, 300));
    if (r < 98) return uint32_t(rng.range(301, 3000));
    return uint32_t(rng.range(3001, 12000));
}

bool run_model(const SimInput& in, std::string* why, uint32_t* max_pos_out = nullptr) {
    prop::Rng  rng(in.seed);
    Model      m(in.window, in.block);
    const bool calm = in.small_steps;
    // op mix (percent): ingest | propose | truncate | reset | refusals
    const uint64_t t_ingest = calm ? 55 : 45, t_prop = calm ? 95 : 80, t_trunc = calm ? 99 : 95, t_reset = calm ? 99 : 97;
    for (uint32_t op = 0; op < in.ops; ++op) {
        const uint64_t r  = rng.below(100);
        const uint32_t kv = m.st.kv_len;
        if (r < t_ingest) {
            // ---- ingest (usually at kv_len; sometimes a shallow / deep re-ingest below it) ----
            uint32_t       pos0 = kv;
            const uint64_t m2   = rng.below(100);
            if (m2 < (calm ? 10u : 20u)) pos0 = kv - uint32_t(rng.below(std::min<uint32_t>(kv, calm ? 8u : 100u) + 1u));
            else if (!calm && m2 < 25) pos0 = uint32_t(rng.below(uint64_t(kv) + 1u));
            uint32_t n = pick_ingest_len(rng, calm);
            if (pos0 >= kMaxPositions) continue;
            n = std::min<uint32_t>(n, kMaxPositions - pos0);
            const uint32_t first = dd::ingest_first_row(pos0, n);
            if (first >= n || n - first > kCap) SIM_FAIL("ingest_first_row(%u,%u)=%u out of range", pos0, n, first);
            const uint32_t kv_new = pos0 + n;
            if (!dd::ingest_ok(m.st, pos0, n, m.window)) {
                // necessity (rigorous when the pre-state bound is exact and the old rows below pos0 matter): the write
                // would really corrupt the window of the new length
                if (m.st.lo == true_lo(m) && pos0 >= m.st.lo) {
                    std::vector<uint64_t> ring_c = m.ring;
                    std::vector<uint32_t> lin_c  = m.lin;
                    apply_write(ring_c, nullptr, lin_c, pos0, n, first, m.ver + 1u);
                    if (window_ok(ring_c, lin_c, kv_new, m.window))
                        SIM_FAIL("ingest_ok rejected a SAFE ingest (pos0=%u n=%u kv=%u lo=%u)", pos0, n, kv, m.st.lo);
                }
                continue;
            }
            apply_write(m.ring, &m.ring_full, m.lin, pos0, n, first, ++m.ver);
            dd::ingest_commit(&m.st, pos0, n);
            m.max_pos = std::max(m.max_pos, kv_new);
            if (m.st.kv_len != kv_new) SIM_FAIL("ingest_commit kv_len=%u != %u", m.st.kv_len, kv_new);
            if (m.ring != m.ring_full) SIM_FAIL("row skipping changed the ring (pos0=%u n=%u first=%u)", pos0, n, first);
            if (!window_ok(m.ring, m.lin, m.st.kv_len, m.window))
                SIM_FAIL("ingest_ok accepted an UNSAFE ingest (pos0=%u n=%u kv=%u lo=%u)", pos0, n, kv, m.st.lo);
            if (m.st.lo < true_lo(m)) SIM_FAIL("ingest claims intact rows below the true bound (lo=%u true=%u)", m.st.lo, true_lo(m));
        } else if (r < t_prop) {
            // ---- propose at anchor <= kv_len: the block writes speculative rows [anchor, anchor + block) ----
            const uint32_t anchor = kv - uint32_t(rng.below(std::min<uint32_t>(kv, calm ? 2u : 4u) + 1u));
            if (!dd::propose_ok(m.st, anchor, m.window)) {
                if (anchor >= 1u && anchor >= m.st.lo && m.st.lo == true_lo(m) && window_ok(m.ring, m.lin, anchor, m.window))
                    SIM_FAIL("propose_ok rejected an intact window (anchor=%u kv=%u lo=%u)", anchor, kv, m.st.lo);
                continue;
            }
            if (!window_ok(m.ring, m.lin, anchor, m.window))
                SIM_FAIL("propose_ok accepted a corrupt window (anchor=%u kv=%u lo=%u)", anchor, kv, m.st.lo);
            if (anchor + in.block > kMaxPositions) continue;
            apply_write(m.ring, &m.ring_full, m.lin, anchor, in.block, 0u, ++m.ver);
            dd::propose_commit(&m.st, anchor, in.block);
            m.max_pos = std::max(m.max_pos, anchor + in.block);
            if (m.st.kv_len != anchor) SIM_FAIL("propose_commit kv_len=%u != anchor %u", m.st.kv_len, anchor);
            if (dd::attn_span(anchor, in.block, m.window) > kCap) SIM_FAIL("attention span %u exceeds the ring", dd::attn_span(anchor, in.block, m.window));
            // the context window stays intact after the block's own writes, and the whole attended span reads current data
            if (!window_ok(m.ring, m.lin, anchor, m.window)) SIM_FAIL("block writes corrupted the context window (anchor=%u)", anchor);
            for (uint32_t p = dd::window_lo(anchor, m.window); p < anchor + in.block; ++p) {
                if (m.ring[dd::ring_slot(p)] != enc(m.lin[p], p)) SIM_FAIL("attended position %u not resident (anchor=%u)", p, anchor);
            }
            if (m.st.lo < true_lo(m)) SIM_FAIL("propose claims intact rows below the true bound (lo=%u true=%u)", m.st.lo, true_lo(m));
        } else if (r < t_trunc) {
            // ---- truncate / rollback ----
            const uint64_t m3 = rng.below(100);
            uint32_t       new_len;
            if (calm) new_len = kv - uint32_t(rng.below(std::min<uint32_t>(kv, 8u) + 1u));
            else if (m3 < 70) new_len = kv - uint32_t(rng.below(std::min<uint32_t>(kv, 100) + 1u));
            else if (m3 < 90) new_len = uint32_t(rng.below(uint64_t(kv) + 1u));
            else new_len = kv + uint32_t(rng.below(50));
            const dd::SlotKv old   = m.st;
            const bool       exact = (old.lo == true_lo(m));
            const bool       ok    = dd::truncate_kv(&m.st, new_len, m.window);
            const uint32_t   want  = std::min(old.kv_len, new_len);
            if (m.st.kv_len > want) SIM_FAIL("truncate grew kv_len (%u -> %u, new %u)", old.kv_len, m.st.kv_len, new_len);
            if (ok) {
                if (m.st.kv_len != want || m.st.lo != old.lo) SIM_FAIL("clamp changed kv_len/lo unexpectedly");
                if (!window_ok(m.ring, m.lin, m.st.kv_len, m.window))
                    SIM_FAIL("truncate_kv accepted a clamp with a corrupt window (kv=%u new=%u lo=%u)", old.kv_len, new_len, old.lo);
            } else {
                if (m.st.kv_len != 0u || m.st.lo != 0u) SIM_FAIL("failed clamp must reset the slot");
                // necessity (rigorous when the bound is exact and the lost boundary row lo - 1 lies inside the window)
                if (exact && want >= old.lo && want >= 1u && window_ok(m.ring, m.lin, want, m.window))
                    SIM_FAIL("truncate_kv reset although the window was intact (kv=%u new=%u lo=%u)", old.kv_len, new_len, old.lo);
                m.clear();
            }
        } else if (r < t_reset) {
            m.clear(); // reset_slot
        } else {
            // ---- an anchor ABOVE kv_len / an ingest past it must be refused ----
            if (dd::propose_ok(m.st, kv + 1u, m.window)) SIM_FAIL("propose_ok accepted anchor %u > kv_len %u", kv + 1u, kv);
            if (dd::ingest_ok(m.st, kv + 1u, 1u, m.window)) SIM_FAIL("ingest_ok accepted a hole at %u (kv_len %u)", kv + 1u, kv);
        }
    }
    if (max_pos_out != nullptr) *max_pos_out = m.max_pos;
    return true;
}

SimInput gen_sim(prop::Rng& r) {
    SimInput in;
    in.seed = r.next_u64();
    in.ops  = uint32_t(r.range(20, 120));
    static const uint32_t kWindows[] = {2048, 2048, 2048, 1024, 64, 2, 1, 2000};
    in.window = kWindows[r.below(8)];
    in.block  = r.chance(6, 10) ? 8u : uint32_t(r.range(2, 16));
    return in;
}

std::vector<SimInput> shrink_sim(const SimInput& in) {
    std::vector<SimInput> c;
    for (const uint32_t ops : {in.ops / 2, in.ops - 1}) {
        if (ops >= 1 && ops < in.ops) {
            SimInput s = in;
            s.ops      = ops;
            c.push_back(s);
        }
    }
    return c;
}

std::string show_sim(const SimInput& in) {
    char b[160];
    std::snprintf(b, sizeof(b), "{seed=%llu ops=%u window=%u block=%u small=%d}", static_cast<unsigned long long>(in.seed), in.ops,
                  in.window, in.block, in.small_steps ? 1 : 0);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// P2: truncate_kv invariants on random states
// ---------------------------------------------------------------------------------------------------------------------
struct TruncInput {
    uint32_t kv, lo, new_len, new_len2, window, block;
    bool     tip; // lo = the bound a propose of `block` rows leaves behind (ring_lo(kv + block))
};

TruncInput gen_trunc(prop::Rng& r) {
    TruncInput t{};
    t.kv = r.chance(1, 3) ? uint32_t(r.range(0, 2112)) : uint32_t(r.range(0, 60000));
    static const uint32_t kWindows[] = {2048, 2048, 1024, 64, 2, 1};
    t.window = kWindows[r.below(6)];
    t.block  = uint32_t(r.range(1, 16));
    t.tip    = r.chance(1, 2);
    t.lo     = t.tip ? dd::ring_lo(t.kv + t.block) : uint32_t(r.below(uint64_t(t.kv) + 1u));
    t.new_len  = r.chance(1, 2) ? t.kv - uint32_t(r.below(std::min<uint32_t>(t.kv, 120) + 1u)) : uint32_t(r.below(uint64_t(t.kv) + 60u));
    t.new_len2 = uint32_t(r.below(uint64_t(t.kv) + 60u));
    return t;
}

bool check_trunc(const TruncInput& t, std::string* why) {
    const dd::SlotKv s0{t.kv, t.lo};
    dd::SlotKv       a    = s0;
    const bool       ok   = dd::truncate_kv(&a, t.new_len, t.window);
    const uint32_t   want = std::min(t.kv, t.new_len);
    if (a.kv_len > want) SIM_FAIL("grew: %u > min(%u, %u)", a.kv_len, t.kv, t.new_len);
    if (ok != dd::window_resident(t.lo, want, t.window)) SIM_FAIL("ok != window_resident");
    if (ok && (a.kv_len != want || a.lo != t.lo)) SIM_FAIL("ok clamp must be exactly min and keep lo");
    if (!ok && (a.kv_len != 0u || a.lo != 0u)) SIM_FAIL("failed clamp must reset");
    // a slot whose ring never evicted anything (lo == 0) is a pure clamp
    if (t.lo == 0u && !ok) SIM_FAIL("reset on a slot that never lost a row");
    // a rollback within the slack never resets: lo = ring_lo(kv + B) tolerates 65 - B rows even for the largest window
    if (t.tip && t.window <= kCap - kDFlashRingSlack && t.new_len <= t.kv && t.kv - t.new_len + t.block <= kDFlashRingSlack + 1u && !ok)
        SIM_FAIL("reset although the rollback (%u rows, block %u) is within the slack", t.kv - t.new_len, t.block);
    // idempotent
    dd::SlotKv b = a;
    (void)dd::truncate_kv(&b, t.new_len, t.window);
    if (b.kv_len != a.kv_len || b.lo != a.lo) SIM_FAIL("not idempotent");
    // monotone: a larger new_len never yields a smaller kv_len from the SAME state
    const uint32_t lo_n = std::min(t.new_len, t.new_len2), hi_n = std::max(t.new_len, t.new_len2);
    dd::SlotKv     x = s0, y = s0;
    (void)dd::truncate_kv(&x, lo_n, t.window);
    (void)dd::truncate_kv(&y, hi_n, t.window);
    if (x.kv_len > y.kv_len) SIM_FAIL("not monotone: new_len %u -> %u but %u -> %u", lo_n, x.kv_len, hi_n, y.kv_len);
    return true;
}

std::string show_trunc(const TruncInput& t) {
    char b[200];
    std::snprintf(b, sizeof(b), "{kv=%u lo=%u new_len=%u new_len2=%u window=%u block=%u tip=%d}", t.kv, t.lo, t.new_len, t.new_len2,
                  t.window, t.block, t.tip ? 1 : 0);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// P3: attention span / aliasing; P4: ingest_first_row
// ---------------------------------------------------------------------------------------------------------------------
struct SpanInput {
    uint32_t anchor, window, block;
};

SpanInput gen_span(prop::Rng& r) {
    SpanInput s{};
    const uint32_t base = uint32_t(r.below(30)) * kCap;
    s.anchor = base + uint32_t(r.below(2) ? r.below(80) : r.range(kCap - 80, kCap + 80)); // around multiples of the ring size
    if (r.chance(1, 4)) s.anchor = uint32_t(r.below(1u << 24));
    static const uint32_t kWindows[] = {2048, 2048, 2047, 1024, 100, 2, 1};
    s.window = kWindows[r.below(7)];
    s.block  = uint32_t(r.range(1, r.chance(1, 5) ? kDFlashRingSlack : 16));
    return s;
}

bool check_span(const SpanInput& s, std::string* why) {
    const uint32_t lo   = dd::window_lo(s.anchor, s.window);
    const uint32_t span = dd::attn_span(s.anchor, s.block, s.window);
    if (span > s.window - 1u + s.block) SIM_FAIL("span %u > window - 1 + B", span);
    if (span > kCap) SIM_FAIL("span %u exceeds the ring (%u)", span, kCap);
    std::vector<uint8_t> seen(kCap, 0);
    for (uint32_t p = lo; p < s.anchor + s.block; ++p) {
        uint8_t& v = seen[dd::ring_slot(p)];
        if (v != 0u) SIM_FAIL("position %u aliases inside the attended span", p);
        v = 1u;
    }
    // the block's own writes evict positions p - cap, which must lie below the window
    for (uint32_t p = s.anchor; p < s.anchor + s.block; ++p) {
        if (p >= kCap && p - kCap >= lo) SIM_FAIL("block write at %u evicts in-window position %u", p, p - kCap);
    }
    // a block written right after a clean ingest up to `anchor` leaves the window resident
    dd::SlotKv st;
    dd::ingest_commit(&st, 0, s.anchor);
    dd::propose_commit(&st, s.anchor, s.block);
    if (!dd::propose_ok(st, s.anchor, s.window)) SIM_FAIL("window not resident right after the block write");
    if (dd::ring_slot(uint64_t(s.anchor) + kCap) != dd::ring_slot(s.anchor)) SIM_FAIL("ring slot not periodic");
    return true;
}

std::string show_span(const SpanInput& s) {
    char b[96];
    std::snprintf(b, sizeof(b), "{anchor=%u window=%u block=%u}", s.anchor, s.window, s.block);
    return b;
}

struct FirstRowInput {
    uint32_t pos0, n;
};

FirstRowInput gen_first_row(prop::Rng& r) {
    FirstRowInput f{};
    f.pos0 = uint32_t(prop::log_uniform_u64(r, 1u << 20));
    f.n    = uint32_t(r.below(4) == 0 ? r.range(1, 100000) : prop::log_uniform_u64(r, 6000)) + 1u;
    return f;
}

bool check_first_row(const FirstRowInput& f, std::string* why) {
    const uint32_t first = dd::ingest_first_row(f.pos0, f.n);
    const uint64_t end   = uint64_t(f.pos0) + f.n;
    if (first >= f.n) SIM_FAIL("first %u >= n %u", first, f.n);
    const uint64_t computed = f.n - first;
    if (computed != std::min<uint64_t>({uint64_t(f.n), end, uint64_t(kCap)}))
        SIM_FAIL("computed rows %llu", static_cast<unsigned long long>(computed));
    // every skipped row is overwritten by a later row of the same ingest (same slot, higher position)
    if (first > 0u) {
        const uint64_t p = uint64_t(f.pos0) + first - 1u;
        if (p + kCap >= end) SIM_FAIL("skipped row %llu survives in the ring", static_cast<unsigned long long>(p));
    }
    return true;
}

std::string show_first_row(const FirstRowInput& f) {
    char b[64];
    std::snprintf(b, sizeof(b), "{pos0=%u n=%u}", f.pos0, f.n);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// P5: adaptive-k monotonicity, bucket math
// ---------------------------------------------------------------------------------------------------------------------
struct KInput {
    float    conf[16];
    uint32_t n, kmax1, kmax2;
    float    cut1, cut2;
    bool     keep;
    uint32_t raw1, raw2;
};

KInput gen_k(prop::Rng& r) {
    KInput k{};
    static const float kEdge[] = {0.0f, 1.0f, 0.5f, 0.25f, 0.999f, 1e-6f};
    for (float& c : k.conf) c = r.chance(1, 4) ? kEdge[r.below(6)] : float(r.below(1000001)) / 1e6f;
    k.n     = uint32_t(r.range(0, 16));
    k.kmax1 = uint32_t(r.range(0, 17));
    k.kmax2 = uint32_t(r.range(0, 17));
    k.cut1  = r.chance(1, 5) ? kEdge[r.below(6)] : float(r.below(1100000)) / 1e6f - 0.05f;
    k.cut2  = r.chance(1, 5) ? kEdge[r.below(6)] : float(r.below(1100000)) / 1e6f - 0.05f;
    k.keep  = r.chance(1, 2);
    k.raw1  = uint32_t(r.range(0, 20));
    k.raw2  = uint32_t(r.range(0, 20));
    return k;
}

bool check_k(const KInput& k, std::string* why) {
    const float    c_lo = std::min(k.cut1, k.cut2), c_hi = std::max(k.cut1, k.cut2);
    const uint32_t m_lo = std::min(k.kmax1, k.kmax2), m_hi = std::max(k.kmax1, k.kmax2);
    // conf_cut_1 <= conf_cut_2 => k_1 >= k_2
    for (const uint32_t km : {m_lo, m_hi}) {
        if (dd::adaptive_k(k.conf, k.n, km, c_lo, k.keep) < dd::adaptive_k(k.conf, k.n, km, c_hi, k.keep))
            SIM_FAIL("k not antitone in conf_cut (cut %g vs %g, kmax %u)", double(c_lo), double(c_hi), km);
    }
    // k_max_1 <= k_max_2 => k_1 <= k_2
    for (const float c : {c_lo, c_hi}) {
        if (dd::adaptive_k(k.conf, k.n, m_lo, c, k.keep) > dd::adaptive_k(k.conf, k.n, m_hi, c, k.keep))
            SIM_FAIL("k not monotone in k_max (kmax %u vs %u, cut %g)", m_lo, m_hi, double(c));
    }
    // independent reference: cap first, cut at the first position whose CUMULATIVE confidence product is below the cut,
    // keep >= 1 when asked
    const uint32_t cap = std::min(k.n, k.kmax1);
    uint32_t       f   = cap;
    if (k.cut1 > 0.0f) {
        float cum = 1.0f;
        for (uint32_t i = 0; i < cap; ++i) {
            cum *= k.conf[i];
            if (cum < k.cut1) {
                f = i;
                break;
            }
        }
    }
    const uint32_t want = (k.keep && cap >= 1u && f == 0u) ? 1u : f;
    const uint32_t kk   = dd::adaptive_k(k.conf, k.n, k.kmax1, k.cut1, k.keep);
    if (kk != want) SIM_FAIL("adaptive_k %u != reference %u", kk, want);
    if (kk > cap) SIM_FAIL("k %u > min(n=%u, kmax=%u)", kk, k.n, k.kmax1);
    // buckets: in {0,1,3,5,7,11,15}, <= k_max, >= raw when not clamped, monotone in raw
    const uint32_t kmx = k.kmax1 > 15u ? 15u : k.kmax1;
    const uint32_t b1  = dd::bucket_verify_k(k.raw1, k.kmax1), b2 = dd::bucket_verify_k(k.raw2, k.kmax1);
    if (b1 > k.kmax1) SIM_FAIL("bucket %u > k_max %u", b1, k.kmax1);
    if (k.raw1 == 0u && b1 != 0u) SIM_FAIL("bucket(0) != 0");
    if (k.raw1 >= 1u && k.raw1 <= kmx && b1 < k.raw1) SIM_FAIL("bucket %u < raw %u", b1, k.raw1);
    if (k.raw1 <= k.raw2 ? b1 > b2 : b2 > b1) SIM_FAIL("bucket not monotone in raw (%u -> %u, %u -> %u)", k.raw1, b1, k.raw2, b2);
    if (k.kmax1 >= 15u && b1 != 0u) {
        static const uint32_t kB[] = {1, 3, 5, 7, 11, 15};
        if (std::find(std::begin(kB), std::end(kB), b1) == std::end(kB)) SIM_FAIL("bucket %u not in the table", b1);
    }
    return true;
}

std::string show_k(const KInput& k) {
    char b[200];
    std::snprintf(b, sizeof(b), "{n=%u kmax=(%u,%u) cut=(%g,%g) keep=%d raw=(%u,%u) conf0=%g conf1=%g}", k.n, k.kmax1, k.kmax2,
                  double(k.cut1), double(k.cut2), k.keep ? 1 : 0, k.raw1, k.raw2, double(k.conf[0]), double(k.conf[1]));
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// P6: suffix lookup vs brute force
// ---------------------------------------------------------------------------------------------------------------------
struct SfxInput {
    uint64_t seed;
    uint32_t len, alphabet, k_max, block;
    bool     enabled;
    uint32_t window;
};

std::vector<int32_t> sfx_history(const SfxInput& in) {
    prop::Rng            r(in.seed);
    std::vector<int32_t> h;
    h.reserve(in.len);
    while (h.size() < in.len) {
        if (h.size() > 12 && r.chance(1, 4)) { // copy a random earlier span (induces repeats)
            const size_t   from = size_t(r.below(h.size() - 6));
            const uint32_t cnt  = uint32_t(r.range(3, 30));
            for (uint32_t i = 0; i < cnt && h.size() < in.len && from + i < h.size(); ++i) {
                const int32_t v = h[from + i];
                h.push_back(v);
            }
        } else {
            h.push_back(int32_t(r.below(in.alphabet)) - int32_t(in.alphabet / 2));
        }
    }
    return h;
}

struct RefMatch {
    uint32_t n = 0, end = 0, len = 0;
};

RefMatch ref_lookup(const std::vector<int32_t>& h, uint32_t k_max, uint32_t block, bool enabled, size_t window) {
    RefMatch     r;
    const size_t N = h.size();
    if (!enabled || k_max == 0 || block < 2 || N < 7) return r;
    for (size_t e = N - 2; e >= 5; --e) {
        if (window != 0 && N > window + 6 && e < N - 1 - window) break;
        bool eq = true;
        for (size_t j = 0; j < 6 && eq; ++j) eq = (h[e - j] == h[N - 1 - j]);
        if (eq) {
            size_t L = 6;
            while (L < 64 && L <= e && h[e - L] == h[N - 1 - L]) ++L;
            const uint32_t cap = std::min({k_max, block - 1u, 15u});
            r.n                = uint32_t(std::min<size_t>({size_t(cap), N - 1 - e, L}));
            r.end              = uint32_t(e);
            r.len              = uint32_t(L);
            return r;
        }
        if (e == 5) break;
    }
    return r;
}

SfxInput gen_sfx(prop::Rng& r) {
    SfxInput s{};
    s.seed     = r.next_u64();
    s.len      = uint32_t(r.range(0, r.chance(1, 8) ? 9000 : 200));
    s.alphabet = uint32_t(r.range(1, 6)) * (r.chance(1, 3) ? 4u : 1u);
    s.k_max    = uint32_t(r.range(0, 20));
    s.block    = uint32_t(r.range(1, 16));
    s.enabled  = !r.chance(1, 10);
    static const uint32_t kWin[] = {0, 4096, 4096, 50, 7, 200};
    s.window   = kWin[r.below(6)];
    return s;
}

bool check_sfx(const SfxInput& in, std::string* why) {
    const std::vector<int32_t> h = sfx_history(in);
    int32_t                    out[16] = {};
    const dd::SuffixMatch      got = dd::suffix_lookup(std::span<const int32_t>(h.data(), h.size()), in.k_max, in.block, in.enabled, out, in.window);
    const RefMatch             ref = ref_lookup(h, in.k_max, in.block, in.enabled, in.window);
    if (got.n != ref.n) SIM_FAIL("n %u != reference %u (len %zu)", got.n, ref.n, h.size());
    if (got.n == 0u) return true;
    if (got.match_end != ref.end || got.match_len != ref.len)
        SIM_FAIL("match (%u,%u) != reference (%u,%u)", got.match_end, got.match_len, ref.end, ref.len);
    if (got.n > in.k_max || got.n > in.block - 1u || got.n > 15u) SIM_FAIL("n %u over the caps", got.n);
    if (got.match_len < dd::kSuffixMinMatch || got.match_len > dd::kSuffixMaxMatch) SIM_FAIL("match_len %u out of range", got.match_len);
    if (size_t(got.match_end) + got.n > h.size() - 1u) SIM_FAIL("proposal extrapolates past the history");
    for (uint32_t i = 0; i < got.n; ++i) {
        if (out[i] != h[got.match_end + 1u + i]) SIM_FAIL("token %u is not the continuation", i);
    }
    for (uint32_t j = 0; j < dd::kSuffixMinMatch; ++j) {
        if (h[got.match_end - j] != h[h.size() - 1 - j]) SIM_FAIL("matched occurrence differs from the suffix at %u", j);
    }
    // most recent: no later occurrence in (match_end, N - 2]
    for (size_t e = size_t(got.match_end) + 1u; e + 1u < h.size(); ++e) {
        bool eq = true;
        for (size_t j = 0; j < dd::kSuffixMinMatch && eq; ++j) eq = (h[e - j] == h[h.size() - 1 - j]);
        if (eq) SIM_FAIL("a more recent occurrence ends at %zu", e);
    }
    // catch-up: accept every proposed token, query again -> the pattern is still matched at or after the old continuation
    std::vector<int32_t> h2 = h;
    h2.insert(h2.end(), out, out + got.n);
    int32_t               out2[16] = {};
    const dd::SuffixMatch g2 = dd::suffix_lookup(std::span<const int32_t>(h2.data(), h2.size()), in.k_max, in.block, in.enabled, out2, in.window);
    if (g2.n == 0u) SIM_FAIL("catch-up lost the match after accepting %u tokens", got.n);
    if (g2.match_end < got.match_end + got.n) SIM_FAIL("catch-up match_end %u < %u", g2.match_end, got.match_end + got.n);
    // disabled => always a miss
    if (dd::suffix_lookup(std::span<const int32_t>(h.data(), h.size()), in.k_max, in.block, false, out).n != 0u) SIM_FAIL("disabled lookup hit");
    return true;
}

std::string show_sfx(const SfxInput& s) {
    char b[160];
    std::snprintf(b, sizeof(b), "{seed=%llu len=%u alphabet=%u k_max=%u block=%u enabled=%d window=%u}", static_cast<unsigned long long>(s.seed),
                  s.len, s.alphabet, s.k_max, s.block, s.enabled ? 1 : 0, s.window);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// P7: strong suffix gate + suffix_propose (STATOR_NO_V25_DFLASH_SUFFIX_GATE)
// ---------------------------------------------------------------------------------------------------------------------
struct GateEnvGuard {
    std::string saved;
    bool        had = false;
    GateEnvGuard() {
        const char* v = std::getenv(stator::qwen4::kDFlashNoSuffixGateEnv);
        had           = v != nullptr;
        if (had) saved = v;
    }
    ~GateEnvGuard() {
        if (had) ::setenv(stator::qwen4::kDFlashNoSuffixGateEnv, saved.c_str(), 1);
        else ::unsetenv(stator::qwen4::kDFlashNoSuffixGateEnv);
    }
};

bool check_gate(const SfxInput& in, std::string* why) {
    const std::vector<int32_t> h = sfx_history(in);
    const std::span<const int32_t> hs(h.data(), h.size());
    int32_t                    out[16] = {};
    const dd::SuffixMatch      ung     = dd::suffix_lookup(hs, in.k_max, in.block, in.enabled, out, in.window); // ungated
    const uint32_t             cap     = dd::suffix_cap(in.k_max, in.block);
    const uint32_t             need    = std::min<uint32_t>(cap, dd::kSuffixStrongMinCont);
    const bool                 strong  = ung.n >= 1u && ung.n >= need && ung.match_len >= dd::kSuffixStrongMinMatch;

    for (const bool gate : {true, false}) {
        stator::qwen4::Qwen4DFlashProposal p;
        p.k = 77; // must be reset
        const bool hit = dd::suffix_propose(hs, in.k_max, in.block, in.enabled, gate, &p, in.window);
        const bool want = ung.n >= 1u && (!gate || strong);
        if (hit != want) SIM_FAIL("gate=%d hit=%d want=%d (n=%u len=%u cap=%u)", gate ? 1 : 0, hit ? 1 : 0, want ? 1 : 0, ung.n, ung.match_len, cap);
        if (!hit) {
            if (p.k != 0u || p.from_suffix) SIM_FAIL("miss left k=%u from_suffix=%d", p.k, p.from_suffix ? 1 : 0);
            for (uint32_t i = 0; i < 16u; ++i)
                if (p.ids[i] != 0 || p.probs[i] != 0.0f) SIM_FAIL("miss left data at %u", i);
            continue;
        }
        if (!p.from_suffix || p.k != ung.n || p.k < 1u || p.k > cap || p.k > 15u) SIM_FAIL("hit k=%u (n=%u cap=%u)", p.k, ung.n, cap);
        if (gate && (p.k < need || ung.match_len < dd::kSuffixStrongMinMatch)) SIM_FAIL("gated hit is weak (k=%u need=%u)", p.k, need);
        if (size_t(ung.match_end) + p.k > h.size() - 1u) SIM_FAIL("out-of-history proposal");
        for (uint32_t i = 0; i < 16u; ++i) {
            if (i < p.k) {
                if (p.ids[i] != h[ung.match_end + 1u + i] || p.probs[i] != 1.0f) SIM_FAIL("token %u mismatch", i);
            } else if (p.ids[i] != 0 || p.probs[i] != 0.0f) {
                SIM_FAIL("tail %u not zero", i);
            }
        }
    }
    // Live env toggle STATOR_NO_V25_DFLASH_SUFFIX_GATE=1 restores ungated behavior, unset / "0" enables strong gate.
    {
        GateEnvGuard eg;
        ::unsetenv(stator::qwen4::kDFlashNoSuffixGateEnv);
        if (!dd::suffix_gate_enabled()) SIM_FAIL("unset env should enable gate");
        stator::qwen4::Qwen4DFlashProposal pg, pu;
        const bool hit_on = dd::suffix_propose(hs, in.k_max, in.block, in.enabled, dd::suffix_gate_enabled(), &pg, in.window);
        if (hit_on != (ung.n >= 1u && strong)) SIM_FAIL("live gated hit mismatch");
        ::setenv(stator::qwen4::kDFlashNoSuffixGateEnv, "0", 1);
        if (!dd::suffix_gate_enabled()) SIM_FAIL("'0' env should enable gate");
        ::setenv(stator::qwen4::kDFlashNoSuffixGateEnv, "1", 1);
        if (dd::suffix_gate_enabled()) SIM_FAIL("'1' env should disable gate");
        const bool hit_off = dd::suffix_propose(hs, in.k_max, in.block, in.enabled, dd::suffix_gate_enabled(), &pu, in.window);
        if (hit_off != (ung.n >= 1u) || (hit_off && pu.k != ung.n)) SIM_FAIL("rollback env did not restore ungated behavior");
    }
    // suffix_lookup(require_strong): same as the ungated lookup when strong, otherwise a clean miss with `out` untouched
    int32_t      o2[16];
    for (int32_t& v : o2) v = -12345;
    const dd::SuffixMatch g = dd::suffix_lookup(hs, in.k_max, in.block, in.enabled, o2, in.window, true);
    if (strong) {
        if (g.n != ung.n || g.match_end != ung.match_end || g.match_len != ung.match_len) SIM_FAIL("strong lookup differs from ungated");
        for (uint32_t i = 0; i < g.n; ++i)
            if (o2[i] != out[i]) SIM_FAIL("strong token %u differs", i);
    } else {
        if (g.n != 0u) SIM_FAIL("weak match (n=%u) not declined", ung.n);
        for (const int32_t v : o2)
            if (v != -12345) SIM_FAIL("declined lookup wrote to out");
    }
    // suffix_gate_accepts agrees with the lookup-level decision
    if (dd::suffix_gate_accepts(ung, in.k_max, in.block, true) != strong) SIM_FAIL("suffix_gate_accepts disagrees");
    if (dd::suffix_gate_accepts(ung, in.k_max, in.block, false) != (ung.n >= 1u)) SIM_FAIL("ungated accept disagrees");
    return true;
}

// Short continuations (period 1..3 runs) are declined when gated if shorter than min(cap, kSuffixStrongMinCont = 3) and
// accepted when ungated.
struct RunInput {
    uint64_t seed;
    uint32_t period, reps, k_max;
};
RunInput gen_run(prop::Rng& r) {
    RunInput x{};
    x.seed   = r.next_u64();
    x.period = uint32_t(r.range(1, 3));
    x.reps   = uint32_t(r.range(7, 12));
    x.k_max  = uint32_t(r.range(1, 15));
    return x;
}
bool check_run(const RunInput& in, std::string* why) {
    prop::Rng            r(in.seed);
    std::vector<int32_t> h = {-1}; // unique prefix
    std::vector<int32_t> motif;
    for (uint32_t i = 0; i < in.period; ++i) motif.push_back(int32_t(r.below(1000))); // may coincide; only the period bound <= 3 matters
    for (uint32_t i = 0; i < in.reps * in.period; ++i) h.push_back(motif[i % in.period]);
    const std::span<const int32_t> hs(h.data(), h.size());
    stator::qwen4::Qwen4DFlashProposal gp, up;
    const bool ghit = dd::suffix_propose(hs, in.k_max, 8, true, true, &gp);
    const bool uhit = dd::suffix_propose(hs, in.k_max, 8, true, false, &up);
    if (!uhit || up.k < 1u || up.k > in.period || up.k > dd::suffix_cap(in.k_max, 8))
        SIM_FAIL("ungated period-%u run expected 1..%u tokens, got hit=%d k=%u", in.period, in.period, uhit ? 1 : 0, up.k);
    const uint32_t need = std::min<uint32_t>(dd::suffix_cap(in.k_max, 8), dd::kSuffixStrongMinCont);
    // a continuation shorter than min(cap, kSuffixStrongMinCont) (period 1..2 runs for cap >= 3) never bypasses the gate
    if (up.k < need && ghit)
        SIM_FAIL("period-%u run (avail=%u) bypassed gate when cap=%u needs %u (k=%u)", in.period, up.k, dd::suffix_cap(in.k_max, 8), need, gp.k);
    if (ghit && gp.k < need) SIM_FAIL("gated hit with k=%u < need %u", gp.k, need);
    if (ghit && gp.k != up.k) SIM_FAIL("gated hit k=%u != ungated k=%u", gp.k, up.k);
    return true;
}
std::string show_run(const RunInput& x) {
    char b[100];
    std::snprintf(b, sizeof(b), "{seed=%llu period=%u reps=%u k_max=%u}", static_cast<unsigned long long>(x.seed), x.period, x.reps, x.k_max);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// P8: DfGateState bounds / monotonicity / EMA convergence
// ---------------------------------------------------------------------------------------------------------------------
struct GateInput {
    uint64_t seed;
};
GateInput gen_gate(prop::Rng& r) { return GateInput{r.next_u64()}; }
std::string show_gate(const GateInput& g) {
    char b[48];
    std::snprintf(b, sizeof(b), "{seed=%llu}", static_cast<unsigned long long>(g.seed));
    return b;
}
float rand_rate(prop::Rng& r) {
    static const float kEdge[] = {0.0f, 1.0f, -0.5f, 2.0f, 0.18f, 0.40f, 0.62f, 0.75f};
    if (r.chance(1, 3)) return kEdge[r.below(8)];
    return float(r.below(10001)) / 10000.0f;
}
dd::DfGateState rand_state(prop::Rng& r) {
    dd::DfGateState s;
    s.ema_accept_rate = rand_rate(r);
    s.steps           = uint32_t(r.below(40));
    s.full_streak     = uint32_t(r.below(4));
    return s;
}

bool check_gate_state(const GateInput& in, std::string* why) {
    prop::Rng                r(in.seed);
    static const uint32_t    kProbe[] = {0, 1, 4, 8, 16};
    for (int it = 0; it < 24; ++it) {
        const dd::DfGateState s  = rand_state(r);
        const uint32_t        km = uint32_t(r.range(1, 15));
        const uint32_t        pi = kProbe[r.below(5)];
        const uint32_t        k  = dd::df_gate_choose_k(s, km, pi);
        if (k < 1u || k > km) SIM_FAIL("k=%u outside [1,%u]", k, km);
        if (dd::df_gate_choose_k(s, 0, pi) != 0u) SIM_FAIL("k_max 0 -> nonzero");
        // monotone in ema
        dd::DfGateState hi = s;
        hi.ema_accept_rate = std::max(s.ema_accept_rate, rand_rate(r));
        if (dd::df_gate_choose_k(hi, km, pi) < k) SIM_FAIL("not monotone in ema (%g -> %g)", double(s.ema_accept_rate), double(hi.ema_accept_rate));
        // monotone in k_max
        const uint32_t km2 = uint32_t(r.range(km, 15));
        if (dd::df_gate_choose_k(s, km2, pi) < k) SIM_FAIL("not monotone in k_max (%u -> %u)", km, km2);
        // monotone in full_streak
        dd::DfGateState fs = s;
        fs.full_streak += 1u;
        if (dd::df_gate_choose_k(fs, km, pi) < k) SIM_FAIL("not monotone in full_streak");
        // conf cut non-increasing in ema
        if (dd::df_gate_conf_cut(hi) > dd::df_gate_conf_cut(s)) SIM_FAIL("conf_cut not antitone");
        // update: proposed == 0 is a no-op; monotone in accepted
        const uint32_t acc0 = uint32_t(r.below(20));
        if (!(dd::df_gate_update(s, acc0, 0) == s)) SIM_FAIL("proposed == 0 changed the state");
        const uint32_t prop_n = uint32_t(r.range(1, 15));
        const uint32_t a1 = uint32_t(r.below(prop_n + 1)), a2 = uint32_t(r.range(a1, prop_n));
        const float    alpha = 0.05f + 0.9f * float(r.below(1001)) / 1000.0f;
        const dd::DfGateState u1 = dd::df_gate_update(s, a1, prop_n, alpha), u2 = dd::df_gate_update(s, a2, prop_n, alpha);
        if (u1.ema_accept_rate > u2.ema_accept_rate || u1.full_streak > u2.full_streak || u1.steps != u2.steps || u1.steps != s.steps + 1u)
            SIM_FAIL("update not monotone in accepted (%u <= %u of %u)", a1, a2, prop_n);
        if (u1.ema_accept_rate < 0.0f || u2.ema_accept_rate > 1.0f) SIM_FAIL("ema left [0,1]");
        if (dd::df_gate_choose_k(u1, km, pi) > dd::df_gate_choose_k(u2, km, pi)) SIM_FAIL("choose_k not monotone after update");
    }
    // convergence under a constant ratio
    {
        const uint32_t  p     = uint32_t(r.range(1, 15));
        const uint32_t  a     = uint32_t(r.below(p + 1));
        const float     rate  = float(a) / float(p);
        const float     alpha = 0.1f + 0.8f * float(r.below(1001)) / 1000.0f;
        dd::DfGateState s;
        s.ema_accept_rate = float(r.below(1001)) / 1000.0f;
        float prev        = s.ema_accept_rate;
        for (int i = 0; i < 300; ++i) {
            dd::df_gate_update(&s, a, p, alpha);
            const float e = s.ema_accept_rate;
            if (e < 0.0f || e > 1.0f) SIM_FAIL("ema %g left [0,1]", double(e));
            const bool toward = prev <= rate ? (e >= prev && e <= rate) : (e <= prev && e >= rate);
            if (!toward) SIM_FAIL("ema %g -> %g not monotone toward %g", double(prev), double(e), double(rate));
            prev = e;
        }
        if (std::fabs(s.ema_accept_rate - rate) >= 1e-3f) SIM_FAIL("no convergence: %g vs %g", double(s.ema_accept_rate), double(rate));
        if (a == 0u && dd::df_gate_choose_k(s, 7) != 1u) SIM_FAIL("0/%u acceptance did not throttle to k=1", p);
        if (a == p && dd::df_gate_choose_k(s, 7) != 7u) SIM_FAIL("full acceptance did not reach k_max");
    }
    // 7/7 ramps to k_max immediately, even from the throttled floor
    {
        dd::DfGateState s;
        s.ema_accept_rate = 0.0f;
        if (dd::df_gate_choose_k(dd::df_gate_update(s, 7, 7), 7) != 7u) SIM_FAIL("7/7 did not ramp to 7");
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// P9: v25 reward-optimal verify depth (dflash_reward_verify_k), calibration (dflash_reward_calib_update) and
//     dflash_bucket_5tier_down
// ---------------------------------------------------------------------------------------------------------------------
bool is_reward_bucket(uint32_t k) { return k == 0u || k == 1u || k == 2u || k == 3u || k == 5u || k == 7u; }

// Independent double-precision reference of S(b) = E(b) / (t_base + t_row * b) (same input sanitisation, no early exits).
double ref_score(const float* probs, uint32_t b, float gamma, double t_base, double t_row) {
    const auto fin = [](double x) { return !(x > 0.0) ? 0.0 : (x > 1.0e6 ? 1.0e6 : x); };
    double     cum = 1.0, e = 1.0;
    for (uint32_t j = 0; j < b; ++j) {
        double f = fin(double(gamma)) * (probs != nullptr ? fin(double(probs[j])) : 0.0);
        f        = f > 1.0 ? 1.0 : f;
        cum *= f;
        e += cum;
    }
    return e / (t_base + t_row * double(b));
}

float rand_unit(prop::Rng& r) { return float(r.below(10001)) / 10000.0f; }
float rand_edge_prob(prop::Rng& r) {
    static const float kE[] = {std::numeric_limits<float>::quiet_NaN(), -1.0f, -0.0f, 0.0f, 1.0f, 2.5f,
                               std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), 1.0e-30f};
    return r.chance(1, 4) ? kE[r.below(9)] : rand_unit(r);
}

bool check_reward_k(const GateInput& in, std::string* why) {
    prop::Rng r(in.seed);
    for (int it = 0; it < 32; ++it) {
        float probs[8]; // [7] stays as a guard value: the function must read only probs[0..min(nk, 7))
        for (uint32_t i = 0; i < 7u; ++i) probs[i] = rand_edge_prob(r);
        probs[7]          = std::numeric_limits<float>::quiet_NaN();
        const uint32_t nk = uint32_t(r.range(0, 8)), avail = uint32_t(r.range(0, 9));
        const float    gamma = r.chance(1, 5) ? rand_edge_prob(r) : 0.55f + 0.6f * rand_unit(r);
        const float*   pp    = r.chance(1, 12) ? nullptr : probs;
        const uint32_t m     = std::min(nk, avail);
        const uint32_t k     = dd::dflash_reward_verify_k(pp, nk, avail, gamma);
        if (!is_reward_bucket(k)) SIM_FAIL("k=%u outside {0,1,2,3,5,7}", k);
        if (k > m || (k == 0u) != (m == 0u)) SIM_FAIL("k=%u vs min(nk=%u, avail=%u)", k, nk, avail);
        if (dd::dflash_reward_verify_k(pp, nk, avail, gamma) != k) SIM_FAIL("not deterministic");
        if (m == 0u) continue;
        // optimality vs brute force over the buckets <= m (relative tolerance: float vs double, near ties)
        double best = -1.0;
        for (const uint32_t b : {1u, 2u, 3u, 5u, 7u})
            if (b <= m) best = std::max(best, ref_score(pp, b, gamma, double(dd::kDFlashRewardBaseMs), double(dd::kDFlashRewardRowMs)));
        const double got = ref_score(pp, k, gamma, double(dd::kDFlashRewardBaseMs), double(dd::kDFlashRewardRowMs));
        if (got < best * (1.0 - 1e-4)) SIM_FAIL("k=%u S=%.9g < best %.9g (nk=%u avail=%u gamma=%g)", k, got, best, nk, avail, double(gamma));
        // more candidates (larger avail / nk) never shrink the chosen depth: candidate sets are nested and scores identical
        const uint32_t k_av = dd::dflash_reward_verify_k(pp, nk, avail + uint32_t(r.range(0, 4)), gamma);
        const uint32_t k_nk = dd::dflash_reward_verify_k(pp, nk + uint32_t(r.range(0, 4)), avail, gamma);
        if (k_av < k || k_nk < k) SIM_FAIL("not monotone in avail / nk (k=%u avail->%u nk->%u)", k, k_av, k_nk);
        // strict '>' tie-break: free rows and zero confidence tie every bucket -> smallest
        const float zeros[7] = {};
        if (dd::dflash_reward_verify_k(zeros, nk, avail, 1.0f, 10.0f, 0.0f) != 1u) SIM_FAIL("tie did not keep the smallest bucket");
    }
    // monotonicity (no clamp active: probs and gamma in [0, 1]); a flip is only excused when the two choices score within
    // float noise of each other
    for (int it = 0; it < 32; ++it) {
        float          probs[7];
        for (float& p : probs) p = rand_unit(r);
        const uint32_t nk = uint32_t(r.range(1, 7));
        const float    g1 = 0.3f + 0.7f * rand_unit(r);
        const float    g2 = g1 + (1.0f - g1) * rand_unit(r);
        const auto     check_pair = [&](const float* pa, float ga, const float* pb, float gb, const char* what) -> bool {
            const uint32_t ka = dd::dflash_reward_verify_k(pa, nk, nk, ga), kb = dd::dflash_reward_verify_k(pb, nk, nk, gb);
            if (kb >= ka) return true;
            const double sa = ref_score(pb, ka, gb, double(dd::kDFlashRewardBaseMs), double(dd::kDFlashRewardRowMs)),
                         sb = ref_score(pb, kb, gb, double(dd::kDFlashRewardBaseMs), double(dd::kDFlashRewardRowMs));
            return sa >= sb * (1.0 - 1e-5); // ka scores (nearly) as well as kb under the raised input: a float-noise tie
        };
        if (!check_pair(probs, g1, probs, g2, "gamma")) SIM_FAIL("not monotone in gamma (%g -> %g)", double(g1), double(g2));
        float scaled[7];
        const float s = 0.3f + 0.7f * rand_unit(r);
        for (uint32_t i = 0; i < 7u; ++i) scaled[i] = probs[i] * s; // probs * s <= probs: raise from scaled back to probs
        if (!check_pair(scaled, g1, probs, g1, "probs")) SIM_FAIL("not monotone in uniformly scaled probs (s=%g)", double(s));
        float p0up[7];
        std::copy(probs, probs + 7, p0up);
        p0up[0] = probs[0] + (1.0f - probs[0]) * rand_unit(r); // raising only the first confidence scales every cum_j
        if (!check_pair(probs, g1, p0up, g1, "p0")) SIM_FAIL("not monotone in p0 (%g -> %g)", double(probs[0]), double(p0up[0]));
    }
    return true;
}

bool check_reward_calib(const GateInput& in, std::string* why) {
    prop::Rng r(in.seed);
    // random trajectory: gamma always inside [0.55, 1.15] and the EMAs stay finite, whatever the inputs
    {
        dd::DFlashRewardCalib c;
        uint32_t              expect_steps = 0;
        for (int step = 0; step < 60; ++step) {
            float probs[7];
            for (float& p : probs) p = rand_edge_prob(r);
            const uint32_t K   = uint32_t(r.range(0, 7));
            const uint32_t acc = uint32_t(r.range(0, 10));
            const bool     np  = r.chance(1, 10);
            const dd::DFlashRewardCalib before = c;
            dd::dflash_reward_calib_update(&c, np ? nullptr : probs, K, acc);
            if (K == 0u) {
                if (!(c == before)) SIM_FAIL("K_draft == 0 changed the calibration");
                continue;
            }
            ++expect_steps;
            if (c.steps != expect_steps) SIM_FAIL("steps %u != %u", c.steps, expect_steps);
            if (!std::isfinite(c.pred_ema) || !std::isfinite(c.real_ema) || c.pred_ema < 0.0f || c.real_ema < 0.0f)
                SIM_FAIL("ema left finite / non-negative (pred=%g real=%g)", double(c.pred_ema), double(c.real_ema));
            if (!(c.gamma >= 0.55f && c.gamma <= 1.15f)) SIM_FAIL("gamma %g outside [0.55, 1.15]", double(c.gamma));
            if (c.real_ema > float(std::max(before.real_ema, float(std::min(acc, K)))) + 1e-5f)
                SIM_FAIL("real_ema overshot (%g)", double(c.real_ema));
        }
        dd::dflash_reward_calib_update(nullptr, nullptr, 3, 3); // null calibration is a no-op
    }
    // systematic over-confidence (high confidences, nothing accepted): gamma never rises and reaches the floor
    {
        dd::DFlashRewardCalib c;
        float                 probs[7];
        for (float& p : probs) p = 0.8f + 0.2f * rand_unit(r);
        float prev = c.gamma;
        for (int i = 0; i < 80; ++i) {
            dd::dflash_reward_calib_update(&c, probs, 7, 0);
            if (c.gamma > prev + 1e-6f) SIM_FAIL("over-confidence: gamma rose %g -> %g", double(prev), double(c.gamma));
            prev = c.gamma;
        }
        if (c.gamma != 0.55f) SIM_FAIL("over-confidence: gamma %g did not reach the 0.55 floor", double(c.gamma));
    }
    // systematic under-confidence (low confidences, everything accepted): gamma never falls and reaches the ceiling
    {
        dd::DFlashRewardCalib c;
        float                 probs[7];
        for (float& p : probs) p = 0.3f * rand_unit(r);
        float prev = c.gamma;
        for (int i = 0; i < 80; ++i) {
            dd::dflash_reward_calib_update(&c, probs, 7, 7);
            if (c.gamma < prev - 1e-6f) SIM_FAIL("under-confidence: gamma fell %g -> %g", double(prev), double(c.gamma));
            prev = c.gamma;
        }
        if (c.gamma != 1.15f) SIM_FAIL("under-confidence: gamma %g did not reach the 1.15 ceiling", double(c.gamma));
    }
    // calibrated stream (accepted == round(predicted)) stays strictly inside the clamp
    {
        dd::DFlashRewardCalib c;
        const float           p = 0.4f + 0.4f * rand_unit(r);
        float                 probs[7];
        for (float& v : probs) v = p;
        for (int i = 0; i < 80; ++i) dd::dflash_reward_calib_update(&c, probs, 7, 2);
        if (!(c.gamma >= 0.55f && c.gamma <= 1.15f)) SIM_FAIL("calibrated stream gamma %g", double(c.gamma));
    }
    return true;
}

bool check_bucket_5tier(const GateInput& in, std::string* why) {
    prop::Rng r(in.seed);
    uint32_t  prev = 0;
    for (uint32_t k = 0; k <= 40u; ++k) {
        const uint32_t d = dd::dflash_bucket_5tier_down(k);
        if (!is_reward_bucket(d) || d > k || (d == 0u) != (k == 0u)) SIM_FAIL("down(%u) = %u", k, d);
        uint32_t want = 0;
        for (const uint32_t b : {1u, 2u, 3u, 5u, 7u})
            if (b <= k) want = b;
        if (d != want) SIM_FAIL("down(%u) = %u != brute force %u", k, d, want);
        if (dd::dflash_bucket_5tier_down(d) != d) SIM_FAIL("not idempotent at %u", k);
        if (d < prev) SIM_FAIL("not monotone at %u", k);
        prev = d;
    }
    const uint32_t k = uint32_t(r.next_u32());
    if (dd::dflash_bucket_5tier_down(k) != (k == 0u ? 0u : 7u) && k >= 7u) SIM_FAIL("huge k %u not capped at 7", k);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 1000);
    prop::print_banner("prop_qwen4_dflash_ring", cfg);
    bool ok = true;

    ok &= prop::check<SimInput>(
        "ring == linear reference (ingest / re-ingest / propose / truncate / reset)", cfg, gen_sim,
        [](const SimInput& in, std::string* why) { return run_model(in, why); }, shrink_sim, show_sim);

    // Long haul: verify-sized ingests walk far past 10000 positions (the ring wraps many times), window 2048.
    {
        SimInput in;
        in.small_steps = true;
        in.window      = 2048;
        in.block       = 8;
        in.ops         = 16000;
        uint32_t       reached = 0;
        const uint32_t runs    = std::min<uint32_t>(cfg.trials, 4);
        bool           lh_ok   = true;
        for (uint32_t i = 0; i < runs && lh_ok; ++i) {
            in.seed = prop::trial_seed(cfg.seed ^ 0x10A6ULL, i);
            std::string why;
            uint32_t    mp = 0;
            if (!run_model(in, &why, &mp)) {
                std::fprintf(stderr, "[PROP FAIL] long haul %s: %s\n", show_sim(in).c_str(), why.c_str());
                lh_ok = false;
            }
            reached = std::max(reached, mp);
        }
        if (lh_ok && reached < 10000u) {
            std::fprintf(stderr, "[PROP FAIL] long haul reached only %u positions (< 10000)\n", reached);
            lh_ok = false;
        }
        if (lh_ok) std::printf("[prop] PASS ring long haul (%u runs, max position %u)\n", runs, reached);
        ok &= lh_ok;
    }

    ok &= prop::check<TruncInput>("truncate_kv: clamp invariants (never grows, monotone, idempotent, slack)", cfg, gen_trunc, check_trunc, show_trunc);
    ok &= prop::check<SpanInput>("attention span never aliases; block writes evict only out-of-window rows", cfg, gen_span, check_span, show_span);
    ok &= prop::check<FirstRowInput>("ingest_first_row skips exactly the rows overwritten later", cfg, gen_first_row, check_first_row, show_first_row);
    ok &= prop::check<KInput>("adaptive-k monotonicity + bucket math", cfg, gen_k, check_k, show_k);
    ok &= prop::check<SfxInput>("suffix lookup == brute force; catch-up keeps the match", cfg, gen_sfx, check_sfx, show_sfx);
    ok &= prop::check<SfxInput>("P7 strong suffix gate: weak matches declined, strong match == ungated, suffix_propose bounds", cfg, gen_sfx, check_gate, show_sfx);
    ok &= prop::check<RunInput>("P7b short (< min(cap, 3)) period runs never bypass when gated", cfg, gen_run, check_run, show_run);
    ok &= prop::check<GateInput>("P8 DfGateState: bounds, monotonicity, EMA convergence", cfg, gen_gate, check_gate_state, show_gate);

    ok &= prop::check<GateInput>("P9a reward-k: buckets, caps, brute-force optimality, monotonicity, NaN / null safety", cfg, gen_gate, check_reward_k, show_gate);
    ok &= prop::check<GateInput>("P9b reward calibration: gamma in [0.55, 1.15], over / under-confidence convergence", cfg, gen_gate, check_reward_calib, show_gate);
    ok &= prop::check<GateInput>("P9c dflash_bucket_5tier_down: largest bucket <= k, idempotent, monotone", cfg, gen_gate, check_bucket_5tier, show_gate);

    std::printf("[prop] prop_qwen4_dflash_ring: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
