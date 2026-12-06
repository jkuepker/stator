// tests/qwen4/test_qwen4_state.cpp — Qwen4StateCodec + Qwen4SlotState, fully GPU-free.
//
// Everything runs through the codec's `StateIO` table bound to host memory (`make_host_io()`) and a host-backed fake
// KV pool injected with `set_pool_views`, so the layout, 16 KiB section table, 64-token grid rules, partial-page KV /
// QSA-key capture, pool mirroring, restore validation and `align_resume_len_bitwise` are all exercised on any machine
// (no `SKIP_RETURN_CODE 77` path). The CUDA-stream binding of `StateIO` is a thin forwarder covered by the --gpu forward
// test. Property-style sweeps use a deterministic seed (printed on failure).

#include "models/qwen4/qwen4_config.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_state_codec.hpp"

#include "stator/kv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::qwen4;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

#define CHECK_OK(expr)                                                                           \
    do {                                                                                         \
        ++g_checks;                                                                              \
        const Status _s = (expr);                                                                \
        if (!_s.ok()) {                                                                          \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, \
                         _s.message.c_str());                                                    \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_FAIL(expr)                                                                          \
    do {                                                                                          \
        ++g_checks;                                                                               \
        const Status _s = (expr);                                                                 \
        if (_s.ok()) {                                                                            \
            std::fprintf(stderr, "CHECK_FAIL (expected an error) %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            ++g_failures;                                                                         \
        }                                                                                         \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>(next() % n); }
};

void fill_random(const BufferView& v, Rng* r) {
    auto* p = static_cast<uint8_t*>(v.host_ptr);
    for (uint64_t i = 0; i < v.size; ++i) p[i] = static_cast<uint8_t>(r->next() >> 24);
}

bool same_bytes(const BufferView& a, const BufferView& b, uint64_t bytes) {
    return a.host_ptr != nullptr && b.host_ptr != nullptr && a.size >= bytes && b.size >= bytes &&
           std::memcmp(a.host_ptr, b.host_ptr, static_cast<size_t>(bytes)) == 0;
}

bool all_zero(const BufferView& v, uint64_t bytes) {
    const auto* p = static_cast<const uint8_t*>(v.host_ptr);
    for (uint64_t i = 0; i < bytes; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// Configs (no JSON needed: Qwen4Config is a plain struct)
// ---------------------------------------------------------------------------------------------------------
Qwen4Config make_cfg(uint32_t layers, uint32_t full_every, uint32_t hidden, uint32_t hk, uint32_t hv, bool ple) {
    Qwen4Config c;
    c.hidden = hidden;
    c.vocab = 640;
    c.num_layers = layers;
    c.hc_count = 4;
    c.hc_lowrank = 8;
    c.num_heads = 4;
    c.num_kv_heads = 2;
    c.head_dim = 64;
    c.rotary_dim = 64;
    c.idx_heads = 4;
    c.idx_head_dim = kQsaDim;
    c.idx_budget = 8;
    c.idx_ratio = kQsaRatio;
    c.lin_k_heads = hk;
    c.lin_v_heads = hv;
    c.lin_k_dim = kGdnHeadDim;
    c.lin_v_dim = kGdnHeadDim;
    c.conv_kernel = kGdnConvTaps;
    c.num_experts = 8;
    c.top_k = 2;
    c.moe_inter = 128;
    c.shared_inter = 128;
    c.eos_id = 273;
    c.im_end_id = 275;
    c.is_full.assign(layers, 0);
    c.sub_index.assign(layers, 0);
    for (uint32_t i = 0; i < layers; ++i) {
        if (((i + 1u) % full_every) == 0) {
            c.is_full[i] = 1;
            c.sub_index[i] = static_cast<uint32_t>(c.full_layers.size());
            c.full_layers.push_back(i);
        } else {
            c.sub_index[i] = static_cast<uint32_t>(c.gdn_layers.size());
            c.gdn_layers.push_back(i);
        }
    }
    c.ple.present = ple;
    c.ple.embed_dim = hidden;
    return c;
}

Qwen4Config tiny_cfg() { return make_cfg(4, 4, 128, 2, 4, true); }
Qwen4Config cfg_35b() { return make_cfg(40, 4, 2048, 16, 32, true); }

// ---------------------------------------------------------------------------------------------------------
// Fake host-backed KV pool: physical planes match `qw4_kv_addr` in `qw4_qsa_attn_exact.cu`:
//   K/V [num_pages, page_tokens, Hk, Dh] BF16, index keys [num_pages, page_tokens / 4, 128] BF16.
// ---------------------------------------------------------------------------------------------------------
struct FakePool {
    uint32_t layers = 0, pages = 0, pt = 0, hk = 0, dh = 0;
    std::vector<std::vector<uint8_t>> k, v, idx;

    FakePool(uint32_t l, uint32_t n_pages, uint32_t page_tokens, uint32_t kv_heads, uint32_t head_dim)
        : layers(l), pages(n_pages), pt(page_tokens), hk(kv_heads), dh(head_dim) {
        const uint64_t plane = uint64_t(pages) * hk * pt * dh * 2u;
        const uint64_t iplane = uint64_t(pages) * (pt / kQsaRatio) * kQsaDim * 2u;
        k.assign(layers, std::vector<uint8_t>(static_cast<size_t>(plane), 0));
        v.assign(layers, std::vector<uint8_t>(static_cast<size_t>(plane), 0));
        idx.assign(layers, std::vector<uint8_t>(static_cast<size_t>(iplane), 0));
    }
    static BufferView view_of(std::vector<uint8_t>& b) {
        return BufferView{nullptr, 0, b.size(), b.data(), static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b.data()))};
    }
    static FullLayerKVViews fetch(void* ctx, const SequenceKVState&, uint32_t layer) {
        auto* self = static_cast<FakePool*>(ctx);
        FullLayerKVViews out;
        if (layer >= self->layers) return out;
        out.kv_cache_k = view_of(self->k[layer]);
        out.kv_cache_v = view_of(self->v[layer]);
        out.index_keys = view_of(self->idx[layer]);
        return out;
    }
    uint64_t page_bytes() const { return uint64_t(hk) * pt * dh * 2u; }
};

struct Rig {
    Qwen4Config cfg;
    uint32_t    pt = 128;
    bool        mtp = false;
    std::unique_ptr<Qwen4SlotState> st;
    SequenceKVState slot;
    FakePool pool;
    Qwen4StateCodec codec;

    Rig(const Qwen4Config& c, uint32_t page_tokens, bool with_mtp, uint32_t max_len)
        : cfg(c), pt(page_tokens), mtp(with_mtp),
          pool(c.num_full() + (with_mtp ? 1u : 0u), 16, page_tokens, c.num_kv_heads, c.head_dim),
          codec(c, page_tokens, with_mtp) {
        CHECK_OK(Qwen4SlotState::create_host(cfg, max_len, mtp, &st));
        slot.family = st.get();
        codec.set_pool_views(&FakePool::fetch, &pool);
    }
};

// Page ids: a deterministic shuffle of 0..15 (distinct, in range).
std::vector<int32_t> page_ids(uint32_t n, Rng* r) {
    std::vector<int32_t> all(16);
    std::iota(all.begin(), all.end(), 0);
    for (uint32_t i = 15; i > 0; --i) std::swap(all[i], all[r->below(i + 1)]);
    all.resize(n);
    return all;
}

// ---------------------------------------------------------------------------------------------------------
// 1. layout (pure function properties)
// ---------------------------------------------------------------------------------------------------------
void test_layout() {
    std::printf("[TEST] 1. snapshot layout: 16 KiB sections, partial-page geometry, size monotonicity\n");
    const Qwen4Config cfgs[2] = {tiny_cfg(), make_cfg(8, 4, 256, 2, 4, false)};
    for (const Qwen4Config& c : cfgs) {
        for (bool mtp : {false, true}) {
            for (uint32_t pt : {64u, 128u, 256u}) {
                uint64_t prev_total = 0;
                for (uint32_t n = 0; n <= 1024; n += 64) {
                    const auto L = Qwen4StateCodec::compute_layout(c, pt, mtp, n);
                    CHECK(L.base == (n / pt) * pt && L.partial_rows == n - L.base);
                    CHECK(L.partial_groups == (n - L.base) / kQsaRatio);
                    uint64_t end = 0;
                    bool ok = true;
                    for (uint32_t i = 0; i < kNumSnapshotSections; ++i) {
                        ok = ok && (L.off[i] % kSsdFileAlign) == 0 && L.off[i] >= end;
                        end = L.off[i] + L.size_of(i);
                    }
                    CHECK(ok);
                    CHECK(L.total >= end && (L.total % kSsdFileAlign) == 0);
                    CHECK(L.gdn_state == gdn_state_bytes(c) && L.gdn_conv == gdn_conv_bytes(c));
                    CHECK(L.ple == (c.ple.present ? ple_ring_bytes(c) + 8u : 0u));
                    const uint64_t kvl = c.num_full() + (mtp ? 1u : 0u);
                    CHECK(L.pkv == kvl * (2u * L.partial_rows * (uint64_t(c.num_kv_heads) * c.head_dim * 2u) +
                                          uint64_t(L.partial_groups) * kQsaDim * 2u));
                    CHECK(L.qsa_tail == kvl * 4u * kQsaDim * 2u);
                    // Between two page boundaries the partial section only grows.
                    if (L.partial_rows != 0) CHECK(L.total >= prev_total);
                    prev_total = L.total;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 2. per-slot wired state on the 35B geometry (contract §1.5 / roadmap §8.1)
// ---------------------------------------------------------------------------------------------------------
void test_slot_budget() {
    std::printf("[TEST] 2. 35B per-slot wired state fits the 135 MiB budget\n");
    const Qwen4Config c = cfg_35b();
    CHECK(c.num_full() == 10 && c.num_gdn() == 30 && c.gdn_conv_dim() == 8192);
    std::unique_ptr<Qwen4SlotState> s, m;
    CHECK_OK(Qwen4SlotState::create_host(c, 4096, false, &s));
    CHECK_OK(Qwen4SlotState::create_host(c, 4096, true, &m));
    const uint64_t expect = 2ULL * 30 * 32 * 128 * 128 * 4 + 2ULL * 30 * 3 * 8192 * 2 + 7ULL * 30 * 28928 +
                            2ULL * 9 * 8192 * 2 + 10ULL * 4 * 128 * 2;
    if (s && m) {
        CHECK(s->wired_bytes() == expect);
        CHECK(s->wired_bytes() <= kLegacyPerSlotWiredBudget && s->wired_bytes() >= 120ULL * 1024 * 1024);
        // MTP adds one tail layer (1 KiB) and the 8192-wide pre-mixer stream (16 KiB).
        CHECK(m->wired_bytes() == expect + 4ULL * 128 * 2 + 4ULL * 2048 * 2);
        CHECK(m->num_kv_layers == 11 && s->num_kv_layers == 10 && m->qsa_keys.size() == 11);
        CHECK(s->qsa_groups_cap == (4096 + 3) / 4 + 1);
        std::printf("  [35b] per-slot wired state %.2f MiB (budget 135 MiB)\n", double(s->wired_bytes()) / 1048576.0);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 3. capture -> restore roundtrip (recurrent state, partial page KV, QSA keys, PLE ctx) with pool sharing
// ---------------------------------------------------------------------------------------------------------
void roundtrip_case(uint64_t seed, const Qwen4Config& c, uint32_t pt, bool mtp, uint32_t prompt_len) {
    Rng rng(seed);
    const uint32_t max_len = 2048;
    Rig a(c, pt, mtp, max_len), b(c, pt, mtp, max_len);
    const uint32_t kvl = a.st->num_kv_layers;
    const uint32_t n_pages = (prompt_len + pt - 1) / pt;
    const std::vector<int32_t> ids = page_ids(std::max<uint32_t>(n_pages, 1u), &rng);
    a.slot.full_page_ids = ids;
    b.slot.full_page_ids = ids;
    a.slot.seq_len = prompt_len;

    // Distinct ping-pong cursors on both sides: the codec must follow `*_cur`, not assume half 0.
    a.st->gdn_cur = 1;
    a.st->conv_cur = 1;
    a.st->ple_cur = 1;
    b.st->gdn_cur = 0;
    b.st->conv_cur = 1;
    b.st->ple_cur = 0;
    for (uint32_t i = 0; i < 2; ++i) {
        fill_random(a.st->gdn_state[i], &rng);
        fill_random(a.st->gdn_conv[i], &rng);
        fill_random(a.st->ple_ring[i], &rng);
    }
    fill_random(a.st->qsa_tail, &rng);
    a.st->ple_ctx[0] = static_cast<int32_t>(rng.below(640));
    a.st->ple_ctx[1] = static_cast<int32_t>(rng.below(640));
    for (uint32_t f = 0; f < kvl; ++f) {
        const uint64_t groups = prompt_len / kQsaRatio;
        const BufferView keys = a.st->qsa_keys[f].slice(0, groups * kQsaDim * 2u);
        if (groups > 0) fill_random(keys, &rng);
        // Partial page of the pool holds the freshest KV rows `[0, rows)` in `[page, slot, Hk, Dh]` order.
        if (prompt_len % pt != 0 || n_pages > 0) {
            const uint32_t last = n_pages - 1u;
            const uint64_t rows = prompt_len - last * pt;
            const uint64_t row_bytes = uint64_t(c.num_kv_heads) * c.head_dim * 2u;
            for (std::vector<uint8_t>* plane : {&a.pool.k[f], &a.pool.v[f]}) {
                const uint64_t off = uint64_t(ids[last]) * a.pool.page_bytes();
                for (uint64_t i = 0; i < rows * row_bytes; ++i) (*plane)[off + i] = static_cast<uint8_t>(rng.next() >> 20);
            }
        }
    }
    const StateIO io = make_host_io();

    // Full pages are mirrored into the pool index plane before radix insertion; the pool is then shared (B sees A's).
    CHECK_OK(a.codec.mirror_qsa_keys_to_pool(io, a.slot, prompt_len));
    b.pool.idx = a.pool.idx;

    RecurrentStateSnapshot snap;
    CHECK_OK(a.codec.capture_io(io, a.slot, prompt_len, &snap));
    CHECK(snap.family == ModelFamily::Qwen4 && snap.layout_version == kCodecLayoutVersion);
    CHECK(snap.prompt_len == prompt_len && snap.num_sections == kNumSnapshotSections);
    CHECK(snap.payload.size == a.codec.snapshot_bytes(a.slot, prompt_len));
    CHECK(snap.sections[0].tag == kTagGdnState && snap.sections[4].tag == kTagPartialKv);

    CHECK_OK(b.codec.restore_io(io, b.slot, snap, prompt_len));

    const uint64_t gs = gdn_state_bytes(c), gc = gdn_conv_bytes(c), pr = ple_ring_bytes(c);
    CHECK(same_bytes(a.st->gdn_state[a.st->gdn_cur], b.st->gdn_state[b.st->gdn_cur], gs));
    CHECK(same_bytes(a.st->gdn_conv[a.st->conv_cur], b.st->gdn_conv[b.st->conv_cur], gc));
    CHECK(same_bytes(a.st->qsa_tail, b.st->qsa_tail, qsa_tail_bytes(kvl)));
    if (c.ple.present) {
        CHECK(same_bytes(a.st->ple_ring[a.st->ple_cur], b.st->ple_ring[b.st->ple_cur], pr));
        CHECK(a.st->ple_ctx[0] == b.st->ple_ctx[0] && a.st->ple_ctx[1] == b.st->ple_ctx[1]);
    }
    // The non-current halves are untouched (still zero in B).
    CHECK(all_zero(b.st->gdn_state[b.st->gdn_cur ^ 1u], gs));
    CHECK(all_zero(b.st->gdn_conv[b.st->conv_cur ^ 1u], gc));
    const uint64_t groups = prompt_len / kQsaRatio;
    for (uint32_t f = 0; f < kvl; ++f) {
        CHECK(same_bytes(a.st->qsa_keys[f], b.st->qsa_keys[f], groups * kQsaDim * 2u));
        const uint32_t last = n_pages - 1u;
        const uint64_t rows = prompt_len - last * pt;
        const uint64_t base_pages = prompt_len / pt;
        if (rows < pt && base_pages < n_pages) {
            // Partial page: contiguous [0, rows) x [Hk, Dh] rows restored; trailing slots [rows, pt) stay zero.
            const uint64_t off = uint64_t(ids[last]) * a.pool.page_bytes();
            const uint64_t run = rows * uint64_t(c.num_kv_heads) * c.head_dim * 2u;
            CHECK(std::memcmp(&a.pool.k[f][off], &b.pool.k[f][off], static_cast<size_t>(run)) == 0);
            CHECK(std::memcmp(&a.pool.v[f][off], &b.pool.v[f][off], static_cast<size_t>(run)) == 0);
            bool tail_zero = true;
            for (uint64_t i = run; i < a.pool.page_bytes(); ++i) {
                tail_zero = tail_zero && b.pool.k[f][off + i] == 0 && b.pool.v[f][off + i] == 0;
            }
            CHECK(tail_zero);
        }
    }
}

void test_roundtrip() {
    std::printf("[TEST] 3. capture -> restore roundtrip (fake pool, ping-pong cursors, partial pages, MTP layer)\n");
    const Qwen4Config tiny = tiny_cfg();
    roundtrip_case(1, tiny, 128, false, 320); // 2 full pages + 64 partial rows
    roundtrip_case(2, tiny, 128, true, 320);  // + MTP KV layer
    roundtrip_case(3, tiny, 256, false, 192); // no full page, 192 partial rows
    roundtrip_case(4, tiny, 64, false, 256);  // page == grid: nothing partial
    roundtrip_case(5, tiny, 128, true, 128);  // exactly one page
    // Deterministic-seed sweep.
    Rng sweep(0xC0FFEE);
    const uint32_t pts[3] = {64, 128, 256};
    for (uint32_t i = 0; i < 24; ++i) {
        const uint32_t pt = pts[sweep.below(3)];
        const uint32_t n = 64u * (1u + sweep.below(12));
        roundtrip_case(100 + i, i % 2 ? tiny : make_cfg(8, 4, 128, 2, 4, i % 3 != 0), pt, (i % 4) < 2, n);
    }
    // Property test: elements written via exact `qw4_kv_addr` addressing ((page * pt + slot) * Hk + kvh) * Dh + d
    // round-trip bit-identically through `capture_io` -> `restore_io` and keep trailing page slots zeroed.
    Rng prop_rng(0xC0DEC45EULL);
    for (int trial = 0; trial < 24; ++trial) {
        const uint32_t pt = 64u << prop_rng.below(3);
        const uint32_t hk = 1u + prop_rng.below(4);
        const Qwen4Config rc = make_cfg(4, 4, 128, hk, hk * 2u, (trial & 1) != 0);
        const uint32_t plen = 64u * (1u + prop_rng.below(10));
        const uint32_t n_pages = (plen + pt - 1u) / pt;
        const bool mtp = (trial & 2) != 0;
        Rig a(rc, pt, mtp, 1024), b(rc, pt, mtp, 1024);
        const auto ids = page_ids(n_pages, &prop_rng);
        a.slot.full_page_ids = ids;
        b.slot.full_page_ids = ids;
        a.slot.seq_len = plen;
        const uint32_t base = (plen / pt) * pt;
        const uint32_t kvl = a.st->num_kv_layers;
        for (uint32_t f = 0; f < kvl; ++f) {
            for (uint32_t pos = base; pos < plen; ++pos) {
                const uint64_t page = static_cast<uint64_t>(ids[pos / pt]);
                const uint64_t slot = pos % pt;
                for (uint32_t kvh = 0; kvh < rc.num_kv_heads; ++kvh) {
                    const uint64_t elem_off = ((page * pt + slot) * rc.num_kv_heads + kvh) * rc.head_dim;
                    for (uint32_t d = 0; d < rc.head_dim; ++d) {
                        const uint16_t kv = static_cast<uint16_t>(prop_rng.next() & 0xFFFFu);
                        const uint16_t vv = static_cast<uint16_t>(prop_rng.next() & 0xFFFFu);
                        std::memcpy(&a.pool.k[f][(elem_off + d) * 2u], &kv, 2);
                        std::memcpy(&a.pool.v[f][(elem_off + d) * 2u], &vv, 2);
                    }
                }
            }
        }
        const StateIO host_io = make_host_io();
        CHECK_OK(a.codec.mirror_qsa_keys_to_pool(host_io, a.slot, plen));
        b.pool.idx = a.pool.idx;
        RecurrentStateSnapshot snap;
        CHECK_OK(a.codec.capture_io(host_io, a.slot, plen, &snap));
        CHECK_OK(b.codec.restore_io(host_io, b.slot, snap, plen));
        for (uint32_t f = 0; f < kvl; ++f) {
            for (uint32_t pos = base; pos < plen; ++pos) {
                const uint64_t page = static_cast<uint64_t>(ids[pos / pt]);
                const uint64_t slot = pos % pt;
                for (uint32_t kvh = 0; kvh < rc.num_kv_heads; ++kvh) {
                    const uint64_t byte_off = (((page * pt + slot) * rc.num_kv_heads + kvh) * rc.head_dim) * 2u;
                    const uint64_t row_bytes = uint64_t(rc.head_dim) * 2u;
                    CHECK(std::memcmp(&a.pool.k[f][byte_off], &b.pool.k[f][byte_off], row_bytes) == 0);
                    CHECK(std::memcmp(&a.pool.v[f][byte_off], &b.pool.v[f][byte_off], row_bytes) == 0);
                }
            }
            if (plen % pt != 0) {
                const uint32_t tail_page = static_cast<uint32_t>(ids[base / pt]);
                const uint64_t run = uint64_t(plen - base) * rc.num_kv_heads * rc.head_dim * 2u;
                const uint64_t poff = uint64_t(tail_page) * a.pool.page_bytes();
                for (uint64_t i = run; i < a.pool.page_bytes(); ++i) {
                    CHECK(b.pool.k[f][poff + i] == 0 && b.pool.v[f][poff + i] == 0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 4. corruption / mismatch rejection (nothing may be mutated before validation passes)
// ---------------------------------------------------------------------------------------------------------
void test_rejection() {
    std::printf("[TEST] 4. corrupted / mismatched snapshots are rejected without touching the slot\n");
    const Qwen4Config c = tiny_cfg();
    Rng rng(77);
    const uint32_t pt = 128, n = 320;
    Rig a(c, pt, false, 2048);
    a.slot.full_page_ids = page_ids(3, &rng);
    a.slot.seq_len = n;
    fill_random(a.st->gdn_state[0], &rng);
    const StateIO io = make_host_io();
    RecurrentStateSnapshot good;
    CHECK_OK(a.codec.capture_io(io, a.slot, n, &good));

    auto copy_snap = [&](RecurrentStateSnapshot* dst) {
        CHECK_OK(cache::AlignedBuffer::allocate(good.payload.size, &dst->payload));
        std::memcpy(dst->payload.ptr, good.payload.ptr, static_cast<size_t>(good.payload.size));
        dst->entry_hash = good.entry_hash;
        dst->build_fp = good.build_fp;
        dst->prompt_len = good.prompt_len;
        dst->family = good.family;
        dst->layout_version = good.layout_version;
        dst->num_sections = good.num_sections;
        dst->sections = good.sections;
    };
    auto fresh_target = [&](Rig& r) {
        r.slot.full_page_ids = a.slot.full_page_ids;
        r.pool.idx = a.pool.idx;
    };
    auto expect_reject = [&](const RecurrentStateSnapshot& s, uint32_t resume, const char* what) {
        Rig b(c, pt, false, 2048);
        fresh_target(b);
        const Status st = b.codec.restore_io(io, b.slot, s, resume);
        if (st.ok()) std::fprintf(stderr, "  expected rejection: %s\n", what);
        CHECK(!st.ok());
        CHECK(all_zero(b.st->gdn_state[0], gdn_state_bytes(c))); // untouched
        CHECK(all_zero(b.st->qsa_tail, qsa_tail_bytes(1)));
    };

    {   // sanity: the unmodified snapshot restores
        Rig b(c, pt, false, 2048);
        fresh_target(b);
        CHECK_OK(b.codec.restore_io(io, b.slot, good, n));
    }
    expect_reject(good, n - 64, "resume_len != snapshot prompt_len (Qwen4 resumes only exactly at the snapshot)");
    expect_reject(good, n + 64, "resume beyond snapshot");
    expect_reject(good, 0, "zero resume");
    {   // off the 64-token grid (snapshot claims an off-grid length)
        RecurrentStateSnapshot s;
        copy_snap(&s);
        s.prompt_len = n + 1;
        expect_reject(s, n + 1, "off-grid prompt_len");
    }
    {
        RecurrentStateSnapshot s;
        copy_snap(&s);
        s.family = ModelFamily::Inkling2;
        expect_reject(s, n, "foreign family");
        s.family = ModelFamily::Qwen4;
        s.layout_version = static_cast<uint16_t>(kCodecLayoutVersion + 1);
        expect_reject(s, n, "foreign layout version");
    }
    for (uint32_t i = 0; i < kNumSnapshotSections; ++i) {
        RecurrentStateSnapshot s;
        copy_snap(&s);
        s.sections[i].tag ^= 0x5Au;
        expect_reject(s, n, "bad tag");
        copy_snap(&s);
        s.sections[i].bytes += 16;
        expect_reject(s, n, "section size mismatch");
        copy_snap(&s);
        s.sections[i].offset += 1;
        expect_reject(s, n, "section offset moved / unaligned");
        copy_snap(&s);
        s.sections[i].offset = ~uint64_t(0) - 7;  // offset + bytes overflows uint64_t
        expect_reject(s, n, "overflowing section offset");
    }
    {
        RecurrentStateSnapshot s;
        copy_snap(&s);
        s.num_sections = kNumSnapshotSections - 1;
        expect_reject(s, n, "section count");
        RecurrentStateSnapshot empty;
        empty.family = ModelFamily::Qwen4;
        empty.layout_version = kCodecLayoutVersion;
        empty.prompt_len = n;
        empty.num_sections = kNumSnapshotSections;
        expect_reject(empty, n, "missing payload");
    }
    {   // payload truncated below the layout total
        RecurrentStateSnapshot s;
        copy_snap(&s);
        s.payload.size = s.payload.size - kSsdFileAlign;
        expect_reject(s, n, "truncated payload");
    }
    {   // geometry changed (different number of GDN value heads): sizes no longer match
        const Qwen4Config other = make_cfg(4, 4, 128, 2, 8, true);
        Rig b(other, pt, false, 2048);
        b.slot.full_page_ids = a.slot.full_page_ids;
        b.pool.idx = a.pool.idx;
        CHECK_FAIL(b.codec.restore_io(io, b.slot, good, n));
    }
    {   // MTP codec vs non-MTP snapshot: KV-layer count differs
        Rig b(c, pt, true, 2048);
        b.slot.full_page_ids = a.slot.full_page_ids;
        CHECK_FAIL(b.codec.restore_io(io, b.slot, good, n));
    }
    {   // capture-side guards
        RecurrentStateSnapshot s;
        CHECK_FAIL(a.codec.capture_io(io, a.slot, n + 1, &s));          // off the 64 grid
        CHECK_FAIL(a.codec.capture_io(io, a.slot, n + 64, &s));         // beyond committed tokens
        CHECK_FAIL(a.codec.capture_io(io, a.slot, n, nullptr));
        SequenceKVState unbound;
        CHECK_FAIL(a.codec.capture_io(io, unbound, n, &s));             // slot has no family state
        Qwen4StateCodec no_pool(c, pt, false);                          // partial page but no pool bound
        CHECK_FAIL(no_pool.capture_io(io, a.slot, n, &s));
    }
    {   // mirror guards: bad page id
        Rig b(c, pt, false, 2048);
        b.slot.full_page_ids = {-1, 0, 1};
        CHECK_FAIL(b.codec.mirror_qsa_keys_to_pool(io, b.slot, n));
        b.slot.full_page_ids = {99, 0, 1};
        CHECK_FAIL(b.codec.mirror_qsa_keys_to_pool(io, b.slot, n));
    }
}

// ---------------------------------------------------------------------------------------------------------
// 5. grid / resume rules (codec identity + align_resume_len_bitwise properties)
// ---------------------------------------------------------------------------------------------------------
void test_grid_rules() {
    std::printf("[TEST] 5. 64-token chunk-grid resume rules (align_resume_len_bitwise, codec identity)\n");
    const Qwen4Config c = tiny_cfg();
    Qwen4StateCodec codec(c, 256, false);
    CHECK(codec.family() == ModelFamily::Qwen4);
    CHECK(codec.layout_version() == kCodecLayoutVersion);
    CHECK(codec.resume_granularity() == 64 && codec.max_resume_backoff() == 0 && codec.min_pass_rows() == 0);
    CHECK(codec.is_snapshot_boundary(c.eos_id) && codec.is_snapshot_boundary(c.im_end_id));
    CHECK(!codec.is_snapshot_boundary(0) && !codec.is_snapshot_boundary(-1) && !codec.is_snapshot_boundary(c.eos_id + 1));

    // Hand-checked cases (snapshot at 320).
    CHECK(align_resume_len_bitwise(390, 320, 320, 0, 0) == 320);
    CHECK(align_resume_len_bitwise(320, 320, 320, 0, 0) == 0); // candidate == prompt_len clamps to 319 => off the snapshot
    CHECK(align_resume_len_bitwise(390, 256, 320, 0, 0) == 0);                  // no backoff allowed: must be exact
    CHECK(align_resume_len_bitwise(390, 384, 320, 0, 0) == 0);                  // beyond the snapshot
    CHECK(align_resume_len_bitwise(0, 320, 320, 0, 0) == 0);
    CHECK(align_resume_len_bitwise(390, 0, 320, 0, 0) == 0);

    // Property sweep with the codec's own parameters.
    Rng rng(0xA11C);
    for (uint32_t i = 0; i < 2000; ++i) {
        const uint32_t prompt = 1u + rng.below(4096);
        const uint32_t snap = 64u * rng.below(65);        // 0..4096, multiple of 64 (0 = no snapshot)
        const uint32_t cand = rng.below(2) ? snap : rng.below(4200);
        const uint32_t r = align_resume_len_bitwise(prompt, cand, snap, codec.max_resume_backoff(), codec.min_pass_rows());
        CHECK(r < prompt || r == 0);
        if (r != 0 && snap > 0) CHECK(r == snap && (r % 64) == 0);
        if (snap > 0 && cand == snap && snap < prompt) CHECK(r == snap);
        if (cand == 0) CHECK(r == 0);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 6. reset + create_host shapes
// ---------------------------------------------------------------------------------------------------------
void test_reset() {
    std::printf("[TEST] 6. slot reset zeroes recurrent state and restores [EOS, EOS] n-gram context\n");
    const Qwen4Config c = tiny_cfg();
    Rng rng(5);
    std::unique_ptr<Qwen4SlotState> s;
    CHECK_OK(Qwen4SlotState::create_host(c, 512, true, &s));
    if (!s) return;
    CHECK(s->ple_ctx[0] == c.eos_id && s->ple_ctx[1] == c.eos_id);
    for (uint32_t i = 0; i < 2; ++i) {
        fill_random(s->gdn_state[i], &rng);
        fill_random(s->gdn_conv[i], &rng);
        fill_random(s->ple_ring[i], &rng);
    }
    fill_random(s->qsa_tail, &rng);
    s->gdn_cur = s->conv_cur = s->ple_cur = 1;
    s->ple_ctx[0] = 1;
    s->ple_ctx[1] = 2;
    CHECK_OK(s->reset(make_host_io(), c.eos_id));
    CHECK(s->gdn_cur == 0 && s->conv_cur == 0 && s->ple_cur == 0);
    CHECK(s->ple_ctx[0] == c.eos_id && s->ple_ctx[1] == c.eos_id);
    for (uint32_t i = 0; i < 2; ++i) {
        CHECK(all_zero(s->gdn_state[i], s->gdn_state[i].size));
        CHECK(all_zero(s->gdn_conv[i], s->gdn_conv[i].size));
        CHECK(all_zero(s->ple_ring[i], s->ple_ring[i].size));
    }
    CHECK(all_zero(s->qsa_tail, s->qsa_tail.size));
    CHECK(s->spec_xprev.valid() && s->qsa_keys.size() == c.num_full() + 1u);
    CHECK(s->gdn_tape.size == gdn_tape_bytes(c));
}

} // namespace

int main() {
    test_layout();
    test_slot_budget();
    test_roundtrip();
    test_rejection();
    test_grid_rules();
    test_reset();
    std::printf("%s: qwen4_state %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
