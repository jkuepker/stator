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
#include <cstdint>
#include <cstdio>
#include <iterator>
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

    std::printf("[prop] prop_qwen4_dflash_ring: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
