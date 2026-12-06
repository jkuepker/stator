// tests/property/prop_batch_longctx.cu -- Phase 3 (v0.3.0) randomized property suite for batched R = 1 decode with
// long-context QSA (positions up to 131071, Gcap = 32769).
//
//   P1  full batched step == B sequential single-sequence eager steps, 0-bit diff on every output / state buffer, for
//       random B in 1..16 (all five buckets, non-power-of-two B included) with MIXED per-slot positions in one batch:
//       dense short (0..200, incomplete first groups), the dense -> sparse transitions (2040..2059 for 512 groups,
//       8184..8203 for 2048 groups), group completion (pos % 4 == 3), KV page boundaries, and 32K..131071.
//   P2  zero recapture: across arbitrary position jumps, per-slot dense <-> sparse flips and intra-bucket batch-size
//       changes, graph_captures == distinct buckets seen and captures + replays == trials.
//   P3  OOB / inactive-slot invariance: for B < bucket(B) the inactive slots [B, bucket) (null pointers in the ctrl
//       block, poisoned positions) and the 256 B guard bands around every buffer stay bit-identical.
//   P4  STATOR_NO_V03_BATCH_DECODE toggled randomly per step: rollback keeps 0-bit parity, never captures, and the
//       cached graphs resume replaying (no recapture) as soon as the variable is cleared.
//
// Harness: see tests/qwen4/test_qwen4_batch_decode.cu (same fixture; every slot owns one private KV write page, all
// other virtual pages alias read-only history pages, so 128K contexts cost ~35 MB of KV).
//
// Usage: prop_batch_longctx [--seed N] [--trials N]     Exit code: 0 = pass, 1 = failure, 77 = no CUDA device.

#include "prop_runner.hpp"

#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"
#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::qwen4;

namespace {

#define TRY_ST(expr)                        \
    do {                                    \
        const ::stator::Status _s = (expr); \
        if (!_s.ok()) return _s;            \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0 ? 0u : static_cast<uint32_t>(next() % n); }
    float    uni() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f; } // [-1, 1)
};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void fill_bf16(uint16_t* p, size_t n, Rng& rng, float scale) {
    for (size_t i = 0; i < n; ++i) p[i] = f2bf(rng.uni() * scale);
}

void fill_f32(float* p, size_t n, Rng& rng, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = lo + (hi - lo) * (0.5f * (rng.uni() + 1.0f));
}

constexpr uint64_t kGuard = 256;

struct Buf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    uint8_t*   host() const { return static_cast<uint8_t*>(cb.host_ptr) + kGuard; }
    template <class T>
    T* as() const {
        return reinterpret_cast<T*>(host());
    }
    template <class T>
    T* dev() const {
        return reinterpret_cast<T*>(static_cast<uintptr_t>(cb.dev_addr + kGuard));
    }
    BufferView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const {
        return cb.view(kGuard + off, len == UINT64_MAX ? bytes - off : len);
    }
    bool guards_ok() const {
        const uint8_t* base = static_cast<const uint8_t*>(cb.host_ptr);
        for (uint64_t i = 0; i < kGuard; ++i) {
            if (base[i] != 0xCD || base[kGuard + bytes + i] != 0xCD) return false;
        }
        return true;
    }
};

Buf alloc(CudaDevice& dev, uint64_t bytes) {
    Buf b;
    b.bytes         = bytes;
    const Status st = dev.alloc_managed(bytes + 2 * kGuard, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_managed(%llu) failed: %s\n", static_cast<unsigned long long>(bytes), st.message.c_str());
        std::exit(1);
    }
    std::memset(b.cb.host_ptr, 0, static_cast<size_t>(bytes + 2 * kGuard));
    std::memset(b.cb.host_ptr, 0xCD, kGuard);
    std::memset(static_cast<uint8_t*>(b.cb.host_ptr) + kGuard + bytes, 0xCD, kGuard);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// Geometry (reduced shapes; the kernels are shape-generic)
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kHq = 4, kHk = 2, kHd = 64, kPT = 64, kIH = 4, kQD = 128; // attention + indexer
constexpr uint32_t kGdnHv = 4, kGdnHk = 2;
constexpr uint32_t kGdnC  = (2 * kGdnHk + kGdnHv) * 128; // 1024 conv channels == qkv width
constexpr uint32_t kCp    = 512;                         // PLE channels
constexpr uint32_t kLg    = 2;                           // GDN layers
constexpr uint32_t kSlots = kMaxBatchDecode;
constexpr uint32_t kHist  = 1024;                        // read-only history pages
constexpr uint32_t kVocab = 64, kDm = 128, kHc = 4;      // dense leg
constexpr uint32_t kDW    = kHc * kDm;                   // 512

enum class Kind { Bf16, F32Beta, F32G, F32State, Out, Fixed };

struct Slot {
    Buf              gdn_state, conv_in, conv_out, ple_in, ple_out, tail_in, tail_out, pt;
    std::vector<Buf> keys;
};

struct Side {
    std::vector<Slot> slot;
    Buf               kpool, vpool;
    Buf               gn, gv, hx, pleo;
    Buf               mixed, convy, qkv, beta, gg, gout;
    Buf               q, gate, kn, v, krow, qi, aout;
    Buf               scores, sel, selc;
};

using RowBufPtr = Buf Side::*;
using SlotBufPtr = Buf Slot::*;

struct RowDesc {
    const char* name;
    RowBufPtr   buf;
    uint64_t    row_bytes;
    uint32_t    layers;
    Kind        kind;
    float       scale;
};

struct SlotDesc {
    const char* name;
    SlotBufPtr  buf;
    Kind        kind;
    float       scale;
};

const std::vector<SlotDesc>& slot_descs() {
    static const std::vector<SlotDesc> d = {
        {"gdn_state", &Slot::gdn_state, Kind::F32State, 0.2f}, {"conv_in", &Slot::conv_in, Kind::Bf16, 1.0f},
        {"conv_out", &Slot::conv_out, Kind::Out, 0.0f},        {"ple_in", &Slot::ple_in, Kind::Bf16, 1.0f},
        {"ple_out", &Slot::ple_out, Kind::Out, 0.0f},          {"tail_in", &Slot::tail_in, Kind::Bf16, 1.0f},
        {"tail_out", &Slot::tail_out, Kind::Out, 0.0f},        {"page_table", &Slot::pt, Kind::Fixed, 0.0f},
    };
    return d;
}

struct Fix {
    CudaDevice&            dev;
    Qwen4Kernels           k;
    Qwen4BatchDecodeRunner runner;
    uint32_t               Lf = 1, max_ctx = 0, gcap = 0, pages = 0, budget = 512;
    bool                   dense = false;
    uint8_t                key_flags = 0;
    uint32_t               step = 0;
    Side                   E, G;
    std::vector<RowDesc>   descs;
    Buf                    wnorm, invf, wple, wconv, posE;
    Buf                    emb, dwn, dwg, eids, dids, ex, en, dx, dn; // dense leg
    std::vector<uint16_t>  key_tpl, m_wk, m_wv;
    std::unique_ptr<CudaStream> stream; // declared last: destroyed first (cached graphs never outlive the buffers)

    Fix(CudaDevice& d, uint32_t Lf_, uint32_t max_ctx_, uint32_t budget_, bool dense_, uint64_t seed)
        : dev(d), Lf(Lf_), max_ctx(max_ctx_), gcap(max_ctx_ / 4 + 1), pages(max_ctx_ / kPT), budget(budget_), dense(dense_) {
        key_flags = static_cast<uint8_t>((dense ? 1 : 0) | (Lf << 1));
        Status st = CudaStream::create(dev, &stream);
        if (!st.ok()) { std::fprintf(stderr, "stream: %s\n", st.message.c_str()); std::exit(1); }
        st = k.init(dev);
        if (!st.ok()) { std::fprintf(stderr, "kernels: %s\n", st.message.c_str()); std::exit(1); }
        st = runner.init(dev);
        if (!st.ok()) { std::fprintf(stderr, "runner: %s\n", st.message.c_str()); std::exit(1); }

        const uint64_t R2 = kSlots;
        descs = {
            {"gn", &Side::gn, kCp * 2ull, 1, Kind::Bf16, 1.0f},
            {"g", &Side::gv, kCp * 2ull, 1, Kind::Bf16, 1.0f},
            {"x", &Side::hx, kCp * 2ull, 1, Kind::Bf16, 1.0f},
            {"ple_out", &Side::pleo, kCp * 2ull, 1, Kind::Out, 0.0f},
            {"mixed", &Side::mixed, kGdnC * 2ull, kLg, Kind::Bf16, 1.0f},
            {"conv_y", &Side::convy, kGdnC * 2ull, kLg, Kind::Out, 0.0f},
            {"qkv", &Side::qkv, kGdnC * 2ull, kLg, Kind::Bf16, 1.0f},
            {"beta", &Side::beta, kGdnHv * 4ull, kLg, Kind::F32Beta, 0.0f},
            {"gdn_g", &Side::gg, kGdnHv * 4ull, kLg, Kind::F32G, 0.0f},
            {"gdn_out", &Side::gout, kGdnHv * 128ull * 2ull, kLg, Kind::Out, 0.0f},
            {"q", &Side::q, kHq * kHd * 2ull, Lf, Kind::Bf16, 1.0f},
            {"gate", &Side::gate, kHq * kHd * 2ull, Lf, Kind::Bf16, 2.0f},
            {"kn", &Side::kn, kHk * kHd * 2ull, Lf, Kind::Bf16, 1.0f},
            {"v", &Side::v, kHk * kHd * 2ull, Lf, Kind::Bf16, 1.0f},
            {"krow", &Side::krow, kQD * 2ull, Lf, Kind::Bf16, 1.0f},
            {"qi", &Side::qi, kIH * kQD * 2ull, Lf, Kind::Bf16, 1.0f},
            {"attn_out", &Side::aout, kHq * kHd * 2ull, Lf, Kind::Out, 0.0f},
            {"scores", &Side::scores, gcap * 4ull, 1, Kind::Out, 0.0f},
            {"sel", &Side::sel, budget * 4ull, 1, Kind::Out, 0.0f},
            {"sel_count", &Side::selc, 4ull, 1, Kind::Out, 0.0f},
        };
        wnorm = alloc(dev, kQD * 2);
        invf  = alloc(dev, 32 * 4);
        wple  = alloc(dev, kCp * 8ull);
        wconv = alloc(dev, kGdnC * 8ull);
        posE  = alloc(dev, kSlots * 16ull);
        emb   = alloc(dev, kVocab * kDm * 2ull);
        dwn   = alloc(dev, kDW * 2ull);
        dwg   = alloc(dev, kGdnC * kDW * 2ull);
        eids  = alloc(dev, R2 * 4);
        dids  = alloc(dev, R2 * 4);
        ex    = alloc(dev, R2 * kDW * 2);
        en    = alloc(dev, R2 * kDW * 2);
        dx    = alloc(dev, R2 * kDW * 2);
        dn    = alloc(dev, R2 * kDW * 2);
        Rng rng(seed);
        fill_bf16(wnorm.as<uint16_t>(), kQD, rng, 0.5f);
        rope_inv_freq_fp32(kRopeTheta, invf.as<float>());
        fill_bf16(wple.as<uint16_t>(), kCp * 4ull, rng, 0.5f);
        fill_bf16(wconv.as<uint16_t>(), kGdnC * 4ull, rng, 0.5f);
        fill_bf16(emb.as<uint16_t>(), kVocab * kDm, rng, 1.0f);
        fill_bf16(dwn.as<uint16_t>(), kDW, rng, 0.5f);
        fill_bf16(dwg.as<uint16_t>(), static_cast<size_t>(kGdnC) * kDW, rng, 0.1f);

        for (Side* S : {&E, &G}) alloc_side(*S);

        // Master data: history KV pages + write pages, per-slot salted landmark keys.
        const size_t page_elems = static_cast<size_t>(kPT) * kHk * kHd;
        fill_bf16(E.kpool.as<uint16_t>(), page_elems * (kHist + kSlots), rng, 1.0f);
        fill_bf16(E.vpool.as<uint16_t>(), page_elems * (kHist + kSlots), rng, 1.0f);
        std::memcpy(G.kpool.host(), E.kpool.host(), static_cast<size_t>(E.kpool.bytes));
        std::memcpy(G.vpool.host(), E.vpool.host(), static_cast<size_t>(E.vpool.bytes));
        m_wk.assign(E.kpool.as<uint16_t>() + page_elems * kHist, E.kpool.as<uint16_t>() + page_elems * (kHist + kSlots));
        m_wv.assign(E.vpool.as<uint16_t>() + page_elems * kHist, E.vpool.as<uint16_t>() + page_elems * (kHist + kSlots));
        key_tpl.resize(static_cast<size_t>(gcap) * kQD);
        fill_bf16(key_tpl.data(), key_tpl.size(), rng, 1.0f);
        for (uint32_t b = 0; b < kSlots; ++b) {
            for (uint32_t f = 0; f < Lf; ++f) {
                const uint16_t salt = static_cast<uint16_t>(((b * 16u + f + 1u) * 37u) & 0x7Fu);
                uint16_t*      dst  = E.slot[b].keys[f].as<uint16_t>();
                for (size_t i = 0; i < key_tpl.size(); ++i) dst[i] = static_cast<uint16_t>(key_tpl[i] ^ salt);
                std::memcpy(G.slot[b].keys[f].host(), dst, static_cast<size_t>(E.slot[b].keys[f].bytes));
            }
        }
    }

    void alloc_side(Side& S) {
        S.slot.resize(kSlots);
        for (uint32_t b = 0; b < kSlots; ++b) {
            Slot& sl     = S.slot[b];
            sl.gdn_state = alloc(dev, uint64_t(kLg) * kGdnHv * 16384 * 4);
            sl.conv_in   = alloc(dev, uint64_t(kLg) * 3 * kGdnC * 2);
            sl.conv_out  = alloc(dev, uint64_t(kLg) * 3 * kGdnC * 2);
            sl.ple_in    = alloc(dev, 9ull * kCp * 2);
            sl.ple_out   = alloc(dev, 9ull * kCp * 2);
            sl.tail_in   = alloc(dev, uint64_t(Lf) * 4 * kQD * 2);
            sl.tail_out  = alloc(dev, uint64_t(Lf) * 4 * kQD * 2);
            sl.pt        = alloc(dev, uint64_t(pages) * 4);
            for (uint32_t f = 0; f < Lf; ++f) sl.keys.push_back(alloc(dev, uint64_t(gcap) * kQD * 2));
        }
        const uint64_t pool_bytes = uint64_t(kHist + kSlots) * kPT * kHk * kHd * 2;
        S.kpool                   = alloc(dev, pool_bytes);
        S.vpool                   = alloc(dev, pool_bytes);
        for (const RowDesc& d : descs) S.*(d.buf) = alloc(dev, uint64_t(d.layers) * kSlots * d.row_bytes);
    }

    bool side_guards_ok(const Side& S) const {
        bool ok = S.kpool.guards_ok() && S.vpool.guards_ok();
        for (const RowDesc& d : descs) ok = (S.*(d.buf)).guards_ok() && ok;
        for (const Slot& sl : S.slot) {
            for (const SlotDesc& sd : slot_descs()) ok = (sl.*(sd.buf)).guards_ok() && ok;
            for (const Buf& kb : sl.keys) ok = kb.guards_ok() && ok;
        }
        return ok;
    }
};

uint32_t hist_page(uint32_t b, uint32_t p) {
    uint64_t h = (uint64_t(p) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(b + 1) * 0xC2B2AE3D27D4EB4FULL);
    h ^= h >> 29;
    return static_cast<uint32_t>(h % kHist);
}

// ---------------------------------------------------------------------------------------------------------------------
// Dense leg (shared-weight ops at rows = R): embed_hc_init -> rmsnorm -> bf16_gemv (writes the layer-0 GDN input)
// ---------------------------------------------------------------------------------------------------------------------
Status dense_leg(Fix& F, const BufferView& ids, const BufferView& x, const BufferView& nrm, const BufferView& y,
                 uint32_t rows) {
    CudaStream& s = *F.stream;
    EmbedArgs   e{};
    e.ids = ids; e.embed = F.emb.view(); e.x = x; e.rows = rows; e.d_model = kDm; e.hc_count = kHc; e.vocab = kVocab;
    TRY_ST(F.k.embed_hc_init(s, e));
    RmsNormArgs n{};
    n.x = x; n.w = F.dwn.view(); n.y = nrm; n.rows = rows; n.n_seg = 1; n.seg_len = kDW;
    TRY_ST(F.k.rmsnorm(s, n));
    Bf16GemvArgs g{};
    g.x = nrm; g.w = F.dwg.view(); g.y = y; g.rows = rows; g.n = kGdnC; g.k = kDW; g.x_stride = kDW; g.y_stride = kGdnC;
    return F.k.bf16_gemv(s, g);
}

// ---------------------------------------------------------------------------------------------------------------------
// Eager reference: ONE sequence (slot b of side S), rows = 1 launches of the v0.2 Qwen4Kernels
// ---------------------------------------------------------------------------------------------------------------------
Status eager_seq(Fix& F, Side& S, uint32_t b, uint32_t pos, bool sep_tail) {
    CudaStream&   s  = *F.stream;
    Qwen4Kernels& k  = F.k;
    Slot&         sl = S.slot[b];
    auto          row = [&](const Buf& buf, uint32_t layer, uint64_t rb) {
        return buf.view((uint64_t(layer) * kSlots + b) * rb, rb);
    };
    if (F.dense) {
        TRY_ST(dense_leg(F, F.eids.view(uint64_t(b) * 4, 4), F.ex.view(uint64_t(b) * kDW * 2, kDW * 2ull),
                         F.en.view(uint64_t(b) * kDW * 2, kDW * 2ull), row(S.mixed, 0, kGdnC * 2ull), 1));
    }
    {
        PleConvArgs a{};
        a.gn = row(S.gn, 0, kCp * 2ull); a.ring_in = sl.ple_in.view(); a.w = F.wple.view(); a.g = row(S.gv, 0, kCp * 2ull);
        a.x = row(S.hx, 0, kCp * 2ull); a.ple_out = row(S.pleo, 0, kCp * 2ull); a.ring_out = sl.ple_out.view();
        a.rows = 1; a.channels = kCp; a.write_ple = true;
        TRY_ST(k.ple_conv(s, a));
    }
    for (uint32_t l = 0; l < kLg; ++l) {
        GdnConvArgs c{};
        c.mixed = row(S.mixed, l, kGdnC * 2ull);
        c.state_in  = sl.conv_in.view(uint64_t(l) * 3 * kGdnC * 2, 3ull * kGdnC * 2);
        c.state_out = sl.conv_out.view(uint64_t(l) * 3 * kGdnC * 2, 3ull * kGdnC * 2);
        c.w = F.wconv.view(); c.y = row(S.convy, l, kGdnC * 2ull); c.rows = 1; c.channels = kGdnC;
        TRY_ST(k.gdn_conv(s, c));
        GdnRecurrentArgs r{};
        const BufferView st = sl.gdn_state.view(uint64_t(l) * kGdnHv * 16384 * 4, uint64_t(kGdnHv) * 16384 * 4);
        r.qkv = row(S.qkv, l, kGdnC * 2ull); r.beta = row(S.beta, l, kGdnHv * 4ull); r.g = row(S.gg, l, kGdnHv * 4ull);
        r.state_in = st; r.state_out = st; r.out = row(S.gout, l, kGdnHv * 128ull * 2);
        r.rows = 1; r.hv = kGdnHv; r.hk = kGdnHk; r.write_out = true;
        TRY_ST(k.gdn_recurrent(s, r));
    }
    const BufferView posv = F.posE.view(uint64_t(b) * 16, 12);
    auto             rope = [&](const BufferView& x, uint32_t heads, uint32_t hd) {
        RopeArgs a{};
        a.x = x; a.y = x; a.positions = posv; a.inv_freq = F.invf.view(); a.rows = 1; a.heads = heads; a.head_dim = hd;
        a.pos_stride = 1;
        return k.rope64(s, a);
    };
    const bool sparse = qw4_batch_slot_is_sparse(pos, F.budget);
    for (uint32_t f = 0; f < F.Lf; ++f) {
        QsaCompressArgs ca{};
        ca.k_rows = row(S.krow, f, kQD * 2ull); ca.tail = sl.tail_in.view(uint64_t(f) * 4 * kQD * 2, 4ull * kQD * 2);
        ca.w_norm = F.wnorm.view(); ca.inv_freq = F.invf.view(); ca.pool = sl.keys[f].view(); ca.pos0 = pos; ca.rows = 1;
        ca.k_stride = kQD;
        TRY_ST(k.qsa_compress(s, ca));
        TRY_ST(rope(row(S.q, f, kHq * kHd * 2ull), kHq, kHd));
        TRY_ST(rope(row(S.kn, f, kHk * kHd * 2ull), kHk, kHd));
        TRY_ST(rope(row(S.qi, f, kIH * kQD * 2ull), kIH, kQD));
        if (sep_tail) {
            TRY_ST(s.copy_d2d_async(sl.tail_out.view(uint64_t(f) * 4 * kQD * 2, 4ull * kQD * 2),
                                    sl.tail_in.view(uint64_t(f) * 4 * kQD * 2, 4ull * kQD * 2), 4ull * kQD * 2));
        }
        QsaTailCommitArgs ta{};
        ta.k_rows = row(S.krow, f, kQD * 2ull);
        ta.tail = (sep_tail ? sl.tail_out : sl.tail_in).view(uint64_t(f) * 4 * kQD * 2, 4ull * kQD * 2);
        ta.pos0 = pos; ta.accepted = 1; ta.k_stride = kQD;
        TRY_ST(k.qsa_tail_commit(s, ta));
        KvAppendArgs ka{};
        ka.k = row(S.kn, f, kHk * kHd * 2ull); ka.v = row(S.v, f, kHk * kHd * 2ull); ka.page_table = sl.pt.view();
        ka.k_pool = S.kpool.view(); ka.v_pool = S.vpool.view(); ka.rows = 1; ka.pos0 = pos; ka.hk = kHk; ka.head_dim = kHd;
        ka.page_tokens = kPT;
        TRY_ST(k.kv_append(s, ka));
        const BufferView selv = row(S.sel, 0, F.budget * 4ull);
        const BufferView selc = S.selc.view(uint64_t(b) * 4, 4);
        if (sparse) {
            QsaScoreArgs sa{};
            sa.q = row(S.qi, f, kIH * kQD * 2ull); sa.pool = sl.keys[f].view(); sa.scores = row(S.scores, 0, F.gcap * 4ull);
            sa.rows = 1; sa.pos0 = pos; sa.n_heads = kIH; sa.q_row_stride = kIH * kQD; sa.q_head_stride = kQD;
            sa.score_stride = F.gcap;
            TRY_ST(k.qsa_score(s, sa));
            QsaTopkArgs pa{};
            pa.scores = row(S.scores, 0, F.gcap * 4ull); pa.sel = selv; pa.sel_count = selc; pa.rows = 1; pa.pos0 = pos;
            pa.budget_groups = F.budget; pa.score_stride = F.gcap; pa.sel_stride = F.budget;
            TRY_ST(k.qsa_topk(s, pa));
        }
        AttnArgs aa{};
        aa.q = row(S.q, f, kHq * kHd * 2ull); aa.gate = row(S.gate, f, kHq * kHd * 2ull); aa.k_pool = S.kpool.view();
        aa.v_pool = S.vpool.view(); aa.page_table = sl.pt.view(); aa.sel = selv; aa.sel_count = selc;
        aa.out = row(S.aout, f, kHq * kHd * 2ull); aa.rows = 1; aa.pos0 = pos; aa.heads = kHq; aa.hk = kHk;
        aa.head_dim = kHd; aa.page_tokens = kPT; aa.q_row_stride = kHq * kHd; aa.q_head_stride = kHd;
        aa.g_row_stride = kHq * kHd; aa.g_head_stride = kHd; aa.o_row_stride = kHq * kHd; aa.o_head_stride = kHd;
        aa.sparse = sparse; aa.sel_stride = F.budget;
        TRY_ST(k.attn_decode(s, aa));
    }
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------------------
// Batched step: ONE sequence of launches for all slots of the bucket (captured into a CUDA Graph by the runner)
// ---------------------------------------------------------------------------------------------------------------------
Status record_batch(Fix& F, Side& S, const Qw4BatchCtrl* dc, uint32_t bk) {
    CudaStream& s    = *F.stream;
    auto        full = [&](const Buf& buf, uint32_t layer, uint64_t rb) {
        return buf.view(uint64_t(layer) * kSlots * rb, uint64_t(kSlots) * rb);
    };
    if (F.dense) {
        TRY_ST(dense_leg(F, F.dids.view(0, uint64_t(bk) * 4), F.dx.view(0, uint64_t(bk) * kDW * 2),
                         F.dn.view(0, uint64_t(bk) * kDW * 2), S.mixed.view(0, uint64_t(bk) * kGdnC * 2), bk));
    }
    {
        BatchPleConvArgs a{};
        a.gn = full(S.gn, 0, kCp * 2ull); a.w = F.wple.view(); a.g = full(S.gv, 0, kCp * 2ull);
        a.x = full(S.hx, 0, kCp * 2ull); a.ple_out = full(S.pleo, 0, kCp * 2ull); a.batch_bucket = bk; a.channels = kCp;
        a.write_ple = true;
        TRY_ST(qw4_batch_ple_conv(s, dc, a));
    }
    for (uint32_t l = 0; l < kLg; ++l) {
        BatchGdnConvArgs c{};
        c.mixed = full(S.mixed, l, kGdnC * 2ull); c.w = F.wconv.view(); c.y = full(S.convy, l, kGdnC * 2ull);
        c.batch_bucket = bk; c.gdn_layer_idx = l; c.channels = kGdnC;
        TRY_ST(qw4_batch_gdn_conv(s, dc, c));
        BatchGdnRecurrentArgs r{};
        r.qkv = full(S.qkv, l, kGdnC * 2ull); r.beta = full(S.beta, l, kGdnHv * 4ull); r.g = full(S.gg, l, kGdnHv * 4ull);
        r.out = full(S.gout, l, kGdnHv * 128ull * 2); r.batch_bucket = bk; r.gdn_layer_idx = l; r.hv = kGdnHv;
        r.hk = kGdnHk; r.write_out = true;
        TRY_ST(qw4_batch_gdn_recurrent(s, dc, r));
    }
    auto rope = [&](const BufferView& x, uint32_t heads, uint32_t hd) {
        BatchRopeArgs a{};
        a.x = x; a.inv_freq = F.invf.view(); a.y = x; a.batch_bucket = bk; a.heads = heads; a.head_dim = hd;
        return qw4_batch_rope64(s, dc, a);
    };
    for (uint32_t f = 0; f < F.Lf; ++f) {
        BatchQsaCompressArgs ca{};
        ca.k_rows = full(S.krow, f, kQD * 2ull); ca.w_norm = F.wnorm.view(); ca.inv_freq = F.invf.view();
        ca.batch_bucket = bk; ca.full_layer_idx = f; ca.k_stride = kQD;
        TRY_ST(qw4_batch_qsa_compress(s, dc, ca));
        TRY_ST(rope(full(S.q, f, kHq * kHd * 2ull), kHq, kHd));
        TRY_ST(rope(full(S.kn, f, kHk * kHd * 2ull), kHk, kHd));
        TRY_ST(rope(full(S.qi, f, kIH * kQD * 2ull), kIH, kQD));
        BatchQsaTailCommitArgs ta{};
        ta.k_rows = full(S.krow, f, kQD * 2ull); ta.batch_bucket = bk; ta.full_layer_idx = f; ta.k_stride = kQD;
        TRY_ST(qw4_batch_qsa_tail_commit(s, dc, ta));
        BatchKvAppendArgs ka{};
        ka.k = full(S.kn, f, kHk * kHd * 2ull); ka.v = full(S.v, f, kHk * kHd * 2ull); ka.k_pool = S.kpool.view();
        ka.v_pool = S.vpool.view(); ka.batch_bucket = bk; ka.hk = kHk; ka.head_dim = kHd; ka.page_tokens = kPT;
        TRY_ST(qw4_batch_kv_append(s, dc, ka));
        BatchQsaScoreArgs sa{};
        sa.q = full(S.qi, f, kIH * kQD * 2ull); sa.scores = S.scores.view(); sa.batch_bucket = bk; sa.full_layer_idx = f;
        sa.n_heads = kIH; sa.q_row_stride = kIH * kQD; sa.q_head_stride = kQD; sa.score_stride = F.gcap;
        TRY_ST(qw4_batch_qsa_score(s, dc, sa));
        BatchQsaTopkArgs pa{};
        pa.scores = S.scores.view(); pa.sel = S.sel.view(); pa.sel_count = S.selc.view(); pa.batch_bucket = bk;
        pa.budget_groups = F.budget; pa.score_stride = F.gcap; pa.sel_stride = F.budget;
        TRY_ST(qw4_batch_qsa_topk(s, dc, pa));
        BatchAttnDecodeArgs aa{};
        aa.q = full(S.q, f, kHq * kHd * 2ull); aa.gate = full(S.gate, f, kHq * kHd * 2ull); aa.k_pool = S.kpool.view();
        aa.v_pool = S.vpool.view(); aa.sel = S.sel.view(); aa.sel_count = S.selc.view();
        aa.out = full(S.aout, f, kHq * kHd * 2ull); aa.batch_bucket = bk; aa.heads = kHq; aa.hk = kHk; aa.head_dim = kHd;
        aa.page_tokens = kPT; aa.q_row_stride = kHq * kHd; aa.q_head_stride = kHd; aa.g_row_stride = kHq * kHd;
        aa.g_head_stride = kHd; aa.o_row_stride = kHq * kHd; aa.o_head_stride = kHd; aa.sel_stride = F.budget;
        TRY_ST(qw4_batch_attn_decode(s, dc, aa));
    }
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------------------
// One trial
// ---------------------------------------------------------------------------------------------------------------------
struct Trial {
    uint32_t                      B = 1;
    std::array<uint32_t, kSlots> pos{};
    bool                          sep_tail     = false;
    bool                          use_fallback = false; // pass a sequential-eager rollback function to run_step
};

struct Result {
    bool        ran         = true;
    bool        active_ok   = true;
    bool        inactive_ok = true;
    bool        guards_ok   = true;
    std::string err;
    std::string first;
    bool        ok() const { return ran && active_ok && inactive_ok && guards_ok; }
    std::string why() const {
        if (!ran) return err;
        return first + (guards_ok ? "" : " [guard band corrupted]") + (inactive_ok ? "" : " [inactive slot touched]");
    }
};

void note(Result* r, bool equal, bool active, const std::string& what) {
    if (equal) return;
    if (active) r->active_ok = false; else r->inactive_ok = false;
    if (r->first.empty()) r->first = what;
}

Qw4BatchCtrl make_ctrl(Fix& F, const Trial& t) {
    Qw4BatchCtrl c{};
    c.active_count    = t.B;
    c.num_full_layers = F.Lf;
    c.step_idx        = ++F.step;
    for (uint32_t b = 0; b < kSlots; ++b) {
        if (b >= t.B) { // inactive: poisoned position, null pointers (any dereference would fault)
            c.pos[b]    = 0xFFFFFFFFu;
            c.sparse[b] = 1u;
            continue;
        }
        Slot& sl         = F.G.slot[b];
        c.pos[b]         = t.pos[b];
        c.sparse[b]      = qw4_batch_slot_is_sparse(t.pos[b], F.budget) ? 1u : 0u;
        c.page_table[b]  = sl.pt.dev<const int32_t>();
        c.gdn_state[b]   = sl.gdn_state.dev<float>();
        c.gdn_conv_in[b] = sl.conv_in.dev<const uint16_t>();
        c.gdn_conv_out[b] = sl.conv_out.dev<uint16_t>();
        c.ple_ring_in[b]  = sl.ple_in.dev<const uint16_t>();
        c.ple_ring_out[b] = sl.ple_out.dev<uint16_t>();
        c.qsa_tail_in[b]  = sl.tail_in.dev<const uint16_t>();
        c.qsa_tail_out[b] = t.sep_tail ? sl.tail_out.dev<uint16_t>() : sl.tail_in.dev<uint16_t>();
        for (uint32_t f = 0; f < F.Lf; ++f) c.qsa_keys[b][f] = sl.keys[f].dev<uint16_t>();
    }
    return c;
}

void randomize_and_mirror(Fix& F, Rng& rng) {
    auto init = [&](Buf& b, Kind kind, float scale) {
        switch (kind) {
            case Kind::Bf16:     fill_bf16(b.as<uint16_t>(), static_cast<size_t>(b.bytes / 2), rng, scale); break;
            case Kind::F32Beta:  fill_f32(b.as<float>(), static_cast<size_t>(b.bytes / 4), rng, 0.05f, 0.95f); break;
            case Kind::F32G:     fill_f32(b.as<float>(), static_cast<size_t>(b.bytes / 4), rng, -2.0f, -0.01f); break;
            case Kind::F32State: fill_f32(b.as<float>(), static_cast<size_t>(b.bytes / 4), rng, -scale, scale); break;
            case Kind::Out:      std::memset(b.host(), 0x5A, static_cast<size_t>(b.bytes)); break;
            case Kind::Fixed:    break;
        }
    };
    for (const RowDesc& d : F.descs) init(F.E.*(d.buf), d.kind, d.scale);
    for (Slot& sl : F.E.slot) {
        for (const SlotDesc& sd : slot_descs()) init(sl.*(sd.buf), sd.kind, sd.scale);
    }
    for (const RowDesc& d : F.descs) std::memcpy((F.G.*(d.buf)).host(), (F.E.*(d.buf)).host(), static_cast<size_t>((F.E.*(d.buf)).bytes));
    for (uint32_t b = 0; b < kSlots; ++b) {
        for (const SlotDesc& sd : slot_descs()) {
            std::memcpy((F.G.slot[b].*(sd.buf)).host(), (F.E.slot[b].*(sd.buf)).host(),
                        static_cast<size_t>((F.E.slot[b].*(sd.buf)).bytes));
        }
    }
}

Result run_trial(Fix& F, Rng& rng, const Trial& t) {
    Result res;
    CudaStream& s = *F.stream;
    Status      st = s.synchronize();
    if (!st.ok()) { res.ran = false; res.err = "pre-sync: " + st.message; return res; }

    randomize_and_mirror(F, rng);
    // dense-leg token ids (padded rows = 0), identical for both sides
    int32_t ids[kSlots];
    for (uint32_t b = 0; b < kSlots; ++b) ids[b] = (b < t.B) ? static_cast<int32_t>(rng.below(kVocab)) : 0;
    std::memcpy(F.eids.host(), ids, sizeof(ids));
    std::memcpy(F.dids.host(), ids, sizeof(ids));
    // page tables + restore of the private write pages / compress rows from the masters
    const size_t page_elems = static_cast<size_t>(kPT) * kHk * kHd;
    std::vector<int32_t> pt(F.pages);
    for (uint32_t b = 0; b < kSlots; ++b) {
        const uint32_t pos = (b < t.B) ? t.pos[b] : 0u;
        for (uint32_t p = 0; p < F.pages; ++p) pt[p] = static_cast<int32_t>(hist_page(b, p));
        pt[pos / kPT] = static_cast<int32_t>(kHist + b);
        std::memcpy(F.E.slot[b].pt.host(), pt.data(), pt.size() * 4);
        std::memcpy(F.G.slot[b].pt.host(), pt.data(), pt.size() * 4);
        int32_t* pp = F.posE.as<int32_t>() + b * 4;
        pp[0] = pp[1] = pp[2] = static_cast<int32_t>(pos);
    }
    for (Side* S : {&F.E, &F.G}) {
        std::memcpy(S->kpool.as<uint16_t>() + page_elems * kHist, F.m_wk.data(), F.m_wk.size() * 2);
        std::memcpy(S->vpool.as<uint16_t>() + page_elems * kHist, F.m_wv.data(), F.m_wv.size() * 2);
    }
    for (uint32_t b = 0; b < t.B; ++b) {
        if ((t.pos[b] % 4u) != 3u) continue;
        const uint32_t g = t.pos[b] / 4u;
        for (uint32_t f = 0; f < F.Lf; ++f) {
            const uint16_t salt = static_cast<uint16_t>(((b * 16u + f + 1u) * 37u) & 0x7Fu);
            for (Side* S : {&F.E, &F.G}) {
                uint16_t* dst = S->slot[b].keys[f].as<uint16_t>() + static_cast<size_t>(g) * kQD;
                for (uint32_t d = 0; d < kQD; ++d) dst[d] = static_cast<uint16_t>(F.key_tpl[static_cast<size_t>(g) * kQD + d] ^ salt);
            }
        }
    }

    // E: B sequential single-sequence eager runs.
    for (uint32_t b = 0; b < t.B && st.ok(); ++b) st = eager_seq(F, F.E, b, t.pos[b], t.sep_tail);
    if (st.ok()) st = s.synchronize();
    if (!st.ok()) { res.ran = false; res.err = "eager: " + st.message; return res; }

    // G: batched step through the runner (graph path, or the env rollback).
    const Qw4BatchCtrl ctrl = make_ctrl(F, t);
    const uint32_t     bk   = Qwen4BatchDecodeRunner::bucket_of(t.B);
    const GraphKey     key  = Qwen4BatchDecodeRunner::make_key(t.B, 0, F.key_flags);
    std::function<Status()> rollback;
    if (t.use_fallback) {
        rollback = [&]() {
            for (uint32_t b = 0; b < t.B; ++b) TRY_ST(eager_seq(F, F.G, b, t.pos[b], t.sep_tail));
            return Status::Ok();
        };
    }
    st = F.runner.run_step(s, key, ctrl, [&F, bk]() { return record_batch(F, F.G, F.runner.device_ctrl(), bk); }, rollback);
    if (st.ok()) st = s.synchronize();
    if (!st.ok()) { res.ran = false; res.err = "batched: " + st.message; return res; }

    // Dense-leg padded rows [B, bucket) of the layer-0 gemv output are written by the rows = bucket graph only.
    if (F.dense) {
        const size_t rb = static_cast<size_t>(kGdnC) * 2;
        std::memcpy(F.G.mixed.host() + t.B * rb, F.E.mixed.host() + t.B * rb, (kSlots - t.B) * rb);
    }

    // Compare everything (active rows / slots vs inactive rows / slots are classified separately).
    for (const RowDesc& d : F.descs) {
        const Buf& eb = F.E.*(d.buf);
        const Buf& gb = F.G.*(d.buf);
        for (uint32_t l = 0; l < d.layers; ++l) {
            for (uint32_t r = 0; r < kSlots; ++r) {
                const size_t off = static_cast<size_t>((static_cast<uint64_t>(l) * kSlots + r) * d.row_bytes);
                note(&res, std::memcmp(eb.host() + off, gb.host() + off, static_cast<size_t>(d.row_bytes)) == 0, r < t.B,
                     std::string(d.name) + " layer " + std::to_string(l) + " row " + std::to_string(r));
            }
        }
    }
    for (uint32_t b = 0; b < kSlots; ++b) {
        for (const SlotDesc& sd : slot_descs()) {
            const Buf& eb = F.E.slot[b].*(sd.buf);
            const Buf& gb = F.G.slot[b].*(sd.buf);
            note(&res, std::memcmp(eb.host(), gb.host(), static_cast<size_t>(eb.bytes)) == 0, b < t.B,
                 std::string(sd.name) + " slot " + std::to_string(b));
        }
        for (uint32_t f = 0; f < F.Lf; ++f) {
            const Buf& eb = F.E.slot[b].keys[f];
            const Buf& gb = F.G.slot[b].keys[f];
            note(&res, std::memcmp(eb.host(), gb.host(), static_cast<size_t>(eb.bytes)) == 0, b < t.B,
                 "qsa_keys slot " + std::to_string(b) + " layer " + std::to_string(f));
        }
    }
    const size_t page_bytes = page_elems * 2;
    note(&res, std::memcmp(F.E.kpool.host(), F.G.kpool.host(), page_bytes * kHist) == 0, false, "k_pool history pages");
    note(&res, std::memcmp(F.E.vpool.host(), F.G.vpool.host(), page_bytes * kHist) == 0, false, "v_pool history pages");
    for (uint32_t b = 0; b < kSlots; ++b) {
        const size_t off = page_bytes * (kHist + b);
        note(&res, std::memcmp(F.E.kpool.host() + off, F.G.kpool.host() + off, page_bytes) == 0, b < t.B,
             "k_pool write page " + std::to_string(b));
        note(&res, std::memcmp(F.E.vpool.host() + off, F.G.vpool.host() + off, page_bytes) == 0, b < t.B,
             "v_pool write page " + std::to_string(b));
    }
    res.guards_ok = F.side_guards_ok(F.E) && F.side_guards_ok(F.G);
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------------------------------------------------
struct In {
    uint32_t                      fix = 0; // 0: budget 512 (8K ctx), 1: budget 2048 (8K ctx), 2: budget 512 (128K ctx)
    uint32_t                      B   = 1;
    std::array<uint32_t, kSlots> pos{};
    bool                          sep_tail = false;
    uint32_t                      env_mode = 0; // P4: 0 unset, 1 "0", 2 "", 3 "1", 4 "yes"
    bool                          fallback = false;
    uint64_t                      seed     = 0;
};

uint32_t draw_pos(stator::prop::Rng& r, uint32_t fix, uint32_t max_ctx) {
    uint32_t p = 0;
    switch (r.below(fix == 2 ? 8 : 7)) {
        case 0: p = static_cast<uint32_t>(r.below(201)); break;                  // dense short
        case 1: p = static_cast<uint32_t>(r.below(8)); break;                    // incomplete first groups
        case 2: p = 2040u + static_cast<uint32_t>(r.below(20)); break;           // 512-group dense -> sparse edge
        case 3: p = 8184u + static_cast<uint32_t>(r.below(20)); break;           // 2048-group dense -> sparse edge
        case 4: p = static_cast<uint32_t>(r.below(2000)) * 4u + 3u; break;       // group completion (pos % 4 == 3)
        case 5: p = kPT * (1u + static_cast<uint32_t>(r.below(100))) - static_cast<uint32_t>(r.below(2)); break; // page edge
        case 6: p = static_cast<uint32_t>(r.below(4)) * 2048u + 2047u + static_cast<uint32_t>(r.below(3)); break;
        default: // long context 32K .. 131071
            p = r.chance(1, 4) ? 131071u - static_cast<uint32_t>(r.below(8))
                               : 32768u + static_cast<uint32_t>(r.below(131072u - 32768u));
            break;
    }
    return std::min(p, max_ctx - 1u);
}

uint32_t max_ctx_of(uint32_t fix) { return fix == 2 ? 131072u : 8448u; }

In gen_in(stator::prop::Rng& r, bool inactive_only) {
    In in;
    const uint32_t pick = static_cast<uint32_t>(r.below(10));
    in.fix              = pick < 4 ? 0u : (pick < 7 ? 1u : 2u);
    if (inactive_only) {
        static const uint32_t kBs[] = {3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
        in.B                        = kBs[r.below(11)];
    } else {
        in.B = 1u + static_cast<uint32_t>(r.below(16));
    }
    for (uint32_t b = 0; b < kSlots; ++b) in.pos[b] = draw_pos(r, in.fix, max_ctx_of(in.fix));
    in.sep_tail = r.chance(1, 2);
    in.env_mode = static_cast<uint32_t>(r.below(5));
    in.fallback = r.chance(1, 2);
    in.seed     = r.next_u64();
    return in;
}

std::string show_in(const In& in) {
    std::string s = "fix=" + std::to_string(in.fix) + " B=" + std::to_string(in.B) + " sep_tail=" + std::to_string(in.sep_tail) +
                    " env_mode=" + std::to_string(in.env_mode) + " fallback=" + std::to_string(in.fallback) + " pos=[";
    for (uint32_t b = 0; b < in.B; ++b) s += (b ? "," : "") + std::to_string(in.pos[b]);
    return s + "] seed=" + stator::prop::hex64(in.seed);
}

Trial to_trial(const In& in) {
    Trial t;
    t.B            = in.B;
    t.pos          = in.pos;
    t.sep_tail     = in.sep_tail;
    t.use_fallback = in.fallback;
    return t;
}

// ---------------------------------------------------------------------------------------------------------------------
// P1 + P3: parity (all kernels, mixed regimes, long context) and inactive-slot / canary invariance
// ---------------------------------------------------------------------------------------------------------------------
bool prop_parity(const char* name, const stator::prop::Config& cfg, Fix* fixes[3], bool inactive_only) {
    auto gen  = [inactive_only](stator::prop::Rng& r) { return gen_in(r, inactive_only); };
    auto prop = [&](const In& in, std::string* why) {
        Rng          rng(in.seed);
        const Result r = run_trial(*fixes[in.fix], rng, to_trial(in));
        if (!r.ok()) { *why = r.why(); return false; }
        return true;
    };
    return stator::prop::check<In>(name, cfg, gen, prop, show_in);
}

// ---------------------------------------------------------------------------------------------------------------------
// P2: zero recapture
// ---------------------------------------------------------------------------------------------------------------------
bool prop_zero_recapture(CudaDevice& dev, const stator::prop::Config& cfg) {
    Fix                F(dev, 1, 8448, 512, false, 0xC0DE0002ULL);
    std::set<uint16_t> buckets;
    uint64_t           trials = 0;
    stator::prop::Config c2 = cfg;
    c2.trials               = std::max<uint32_t>(cfg.trials * 3u, 100u); // hundreds of position / B / regime jumps
    auto gen  = [](stator::prop::Rng& r) { In in = gen_in(r, false); in.fix = 0; for (uint32_t b = 0; b < kSlots; ++b) in.pos[b] = draw_pos(r, 0, 8448); return in; };
    auto prop = [&](const In& in, std::string* why) {
        Rng          rng(in.seed);
        const Result r = run_trial(F, rng, to_trial(in));
        ++trials;
        buckets.insert(Qwen4BatchDecodeRunner::bucket_of(in.B));
        if (!r.ok()) { *why = r.why(); return false; }
        if (F.runner.graph_captures() != buckets.size() || F.runner.graph_captures() + F.runner.graph_replays() != trials) {
            *why = "recapture: captures=" + std::to_string(F.runner.graph_captures()) + " replays=" + std::to_string(F.runner.graph_replays()) +
                   " buckets=" + std::to_string(buckets.size()) + " trials=" + std::to_string(trials);
            return false;
        }
        return true;
    };
    return stator::prop::check<In>("zero recapture: captures == distinct buckets, captures + replays == trials", c2, gen, prop, show_in);
}

// ---------------------------------------------------------------------------------------------------------------------
// P4: STATOR_NO_V03_BATCH_DECODE toggled per step
// ---------------------------------------------------------------------------------------------------------------------
bool prop_rollback_toggle(CudaDevice& dev, const stator::prop::Config& cfg) {
    Fix                F(dev, 1, 8448, 512, false, 0xC0DE0004ULL);
    std::set<uint16_t> captured; // buckets run while the batched path was enabled
    uint64_t           trials = 0, rollbacks = 0;
    auto gen  = [](stator::prop::Rng& r) { In in = gen_in(r, false); in.fix = 0; for (uint32_t b = 0; b < kSlots; ++b) in.pos[b] = draw_pos(r, 0, 8448); return in; };
    auto prop = [&](const In& in, std::string* why) {
        static const char* kVals[] = {nullptr, "0", "", "1", "yes"};
        const char*        val     = kVals[in.env_mode];
        if (val == nullptr) unsetenv("STATOR_NO_V03_BATCH_DECODE"); else setenv("STATOR_NO_V03_BATCH_DECODE", val, 1);
        const bool disabled = (in.env_mode == 3 || in.env_mode == 4);
        if (Qwen4BatchDecodeRunner::batch_decode_enabled() == disabled) { *why = "batch_decode_enabled() disagrees with the env"; unsetenv("STATOR_NO_V03_BATCH_DECODE"); return false; }
        Rng          rng(in.seed);
        const Result r = run_trial(F, rng, to_trial(in));
        unsetenv("STATOR_NO_V03_BATCH_DECODE");
        ++trials;
        if (disabled) ++rollbacks; else captured.insert(Qwen4BatchDecodeRunner::bucket_of(in.B));
        if (!r.ok()) { *why = r.why(); return false; }
        if (F.runner.graph_captures() != captured.size() || F.runner.rollback_steps() != rollbacks ||
            F.runner.graph_captures() + F.runner.graph_replays() + F.runner.rollback_steps() != trials) {
            *why = "counters: captures=" + std::to_string(F.runner.graph_captures()) + " replays=" + std::to_string(F.runner.graph_replays()) +
                   " rollbacks=" + std::to_string(F.runner.rollback_steps()) + " expected captures=" + std::to_string(captured.size()) +
                   " rollbacks=" + std::to_string(rollbacks) + " trials=" + std::to_string(trials);
            return false;
        }
        return true;
    };
    const bool ok = stator::prop::check<In>("STATOR_NO_V03_BATCH_DECODE toggled per step: parity, no capture while off, graphs resume", cfg, gen, prop, show_in);
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// P5 (AGENTS.md §1.6 bug-fix property test): multi-step ping-pong sequence (4..8 consecutive steps swapping
// qsa_tail_in/out, gdn_conv_in/out, ple_ring_in/out across pos % 4 == 3 group completion & page/regime boundaries)
// ---------------------------------------------------------------------------------------------------------------------
struct PingPongIn {
    uint32_t                      B     = 1;
    uint32_t                      steps = 4;
    std::array<uint32_t, kSlots> pos0{};
    uint64_t                      seed  = 0;
};

bool prop_multistep_pingpong(CudaDevice& dev, const stator::prop::Config& cfg) {
    Fix                  F(dev, 2, 8448, 512, false, 0xC0DE0005ULL);
    const size_t         page_elems = static_cast<size_t>(kPT) * kHk * kHd;
    const size_t         page_bytes = page_elems * 2;
    // Allocate 2 private write pages per slot so multi-step progression across a 64-token page boundary never aliases!
    Rng init_rng(0x55AA1234ULL);
    F.E.kpool = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    F.E.vpool = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    F.G.kpool = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    F.G.vpool = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    fill_bf16(F.E.kpool.as<uint16_t>(), page_elems * (kHist + 2 * kSlots), init_rng, 1.0f);
    fill_bf16(F.E.vpool.as<uint16_t>(), page_elems * (kHist + 2 * kSlots), init_rng, 1.0f);
    std::memcpy(F.G.kpool.host(), F.E.kpool.host(), static_cast<size_t>(F.E.kpool.bytes));
    std::memcpy(F.G.vpool.host(), F.E.vpool.host(), static_cast<size_t>(F.E.vpool.bytes));
    std::vector<uint16_t> wk_master(F.E.kpool.as<uint16_t>() + page_elems * kHist,
                                    F.E.kpool.as<uint16_t>() + page_elems * (kHist + 2 * kSlots));
    std::vector<uint16_t> wv_master(F.E.vpool.as<uint16_t>() + page_elems * kHist,
                                    F.E.vpool.as<uint16_t>() + page_elems * (kHist + 2 * kSlots));

    std::set<uint16_t> buckets;
    uint64_t           total_steps = 0;

    auto gen = [](stator::prop::Rng& r) {
        PingPongIn in;
        in.B     = 1u + static_cast<uint32_t>(r.below(16));
        in.steps = 4u + static_cast<uint32_t>(r.below(5)); // 4..8 consecutive steps (always crosses pos % 4 == 3!)
        for (uint32_t b = 0; b < kSlots; ++b) {
            in.pos0[b] = std::min(draw_pos(r, 0, 8448), 8448u - in.steps - 1u);
        }
        in.seed = r.next_u64();
        return in;
    };
    auto show = [](const PingPongIn& in) {
        std::string s = "B=" + std::to_string(in.B) + " steps=" + std::to_string(in.steps) + " pos0=[";
        for (uint32_t b = 0; b < in.B; ++b) s += (b ? "," : "") + std::to_string(in.pos0[b]);
        return s + "] seed=" + stator::prop::hex64(in.seed);
    };
    auto prop = [&](const PingPongIn& in, std::string* why) {
        CudaStream& s  = *F.stream;
        Status      st = s.synchronize();
        if (!st.ok()) { *why = "pre-sync: " + st.message; return false; }

        Rng rng(in.seed);
        randomize_and_mirror(F, rng);
        for (Side* S : {&F.E, &F.G}) {
            std::memcpy(S->kpool.as<uint16_t>() + page_elems * kHist, wk_master.data(), wk_master.size() * 2);
            std::memcpy(S->vpool.as<uint16_t>() + page_elems * kHist, wv_master.data(), wv_master.size() * 2);
        }
        std::vector<int32_t> pt(F.pages);
        for (uint32_t b = 0; b < in.B; ++b) {
            for (uint32_t p = 0; p < F.pages; ++p) pt[p] = static_cast<int32_t>(hist_page(b, p));
            const uint32_t p0 = in.pos0[b] / kPT;
            pt[p0]            = static_cast<int32_t>(kHist + 2 * b);
            if (p0 + 1 < F.pages) pt[p0 + 1] = static_cast<int32_t>(kHist + 2 * b + 1);
            std::memcpy(F.E.slot[b].pt.host(), pt.data(), pt.size() * 4);
            std::memcpy(F.G.slot[b].pt.host(), pt.data(), pt.size() * 4);
            // Restore landmark groups that may complete across steps
            for (uint32_t step_i = 0; step_i < in.steps; ++step_i) {
                const uint32_t pos = in.pos0[b] + step_i;
                if ((pos % 4u) != 3u) continue;
                const uint32_t g = pos / 4u;
                for (uint32_t f = 0; f < F.Lf; ++f) {
                    const uint16_t salt = static_cast<uint16_t>(((b * 16u + f + 1u) * 37u) & 0x7Fu);
                    for (Side* S : {&F.E, &F.G}) {
                        uint16_t* dst = S->slot[b].keys[f].as<uint16_t>() + static_cast<size_t>(g) * kQD;
                        for (uint32_t d = 0; d < kQD; ++d) dst[d] = static_cast<uint16_t>(F.key_tpl[static_cast<size_t>(g) * kQD + d] ^ salt);
                    }
                }
            }
        }

        const uint32_t bk  = Qwen4BatchDecodeRunner::bucket_of(in.B);
        const GraphKey key = Qwen4BatchDecodeRunner::make_key(in.B, 0, F.key_flags);
        buckets.insert(bk);

        for (uint32_t step_i = 0; step_i < in.steps; ++step_i) {
            const uint32_t parity = step_i & 1u;
            for (const RowDesc& d : F.descs) {
                Buf& eb = F.E.*(d.buf);
                if (d.kind == Kind::Bf16) fill_bf16(eb.as<uint16_t>(), static_cast<size_t>(eb.bytes / 2), rng, d.scale);
                else if (d.kind == Kind::F32Beta) fill_f32(eb.as<float>(), static_cast<size_t>(eb.bytes / 4), rng, 0.05f, 0.95f);
                else if (d.kind == Kind::F32G) fill_f32(eb.as<float>(), static_cast<size_t>(eb.bytes / 4), rng, -2.0f, -0.01f);
                else if (d.kind == Kind::Out) std::memset(eb.host(), 0x5A, static_cast<size_t>(eb.bytes));
                std::memcpy((F.G.*(d.buf)).host(), eb.host(), static_cast<size_t>(eb.bytes));
            }
            // Poison destination ping-pong buffers before each step so stale/unwritten ring slots fail immediately
            for (uint32_t b = 0; b < in.B; ++b) {
                Slot& se = F.E.slot[b];
                Slot& sg = F.G.slot[b];
                for (Buf* bp : {parity ? &se.conv_in : &se.conv_out, parity ? &sg.conv_in : &sg.conv_out,
                                parity ? &se.ple_in : &se.ple_out,   parity ? &sg.ple_in : &sg.ple_out,
                                parity ? &se.tail_in : &se.tail_out, parity ? &sg.tail_in : &sg.tail_out}) {
                    std::memset(bp->host(), static_cast<int>(0xB0u + step_i), static_cast<size_t>(bp->bytes));
                }
            }

            // E: sequential eager single-sequence runs
            for (uint32_t b = 0; b < in.B && st.ok(); ++b) {
                const uint32_t pos = in.pos0[b] + step_i;
                int32_t*       pp  = F.posE.as<int32_t>() + b * 4;
                pp[0] = pp[1] = pp[2] = static_cast<int32_t>(pos);
                Slot& sl = F.E.slot[b];
                if (parity) {
                    std::swap(sl.conv_in, sl.conv_out);
                    std::swap(sl.ple_in, sl.ple_out);
                    std::swap(sl.tail_in, sl.tail_out);
                }
                st = eager_seq(F, F.E, b, pos, /*sep_tail=*/true);
                if (parity) {
                    std::swap(sl.conv_in, sl.conv_out);
                    std::swap(sl.ple_in, sl.ple_out);
                    std::swap(sl.tail_in, sl.tail_out);
                }
            }
            if (st.ok()) st = s.synchronize();
            if (!st.ok()) { *why = "eager step " + std::to_string(step_i) + ": " + st.message; return false; }

            // G: batched graph step with swapped ping-pong pointers in Qw4BatchCtrl
            Qw4BatchCtrl ctrl{};
            ctrl.active_count    = in.B;
            ctrl.num_full_layers = F.Lf;
            ctrl.step_idx        = ++F.step;
            for (uint32_t b = 0; b < kSlots; ++b) {
                if (b >= in.B) { ctrl.pos[b] = 0xFFFFFFFFu; ctrl.sparse[b] = 1u; continue; }
                Slot&          sl  = F.G.slot[b];
                const uint32_t pos = in.pos0[b] + step_i;
                ctrl.pos[b]          = pos;
                ctrl.sparse[b]       = qw4_batch_slot_is_sparse(pos, F.budget) ? 1u : 0u;
                ctrl.page_table[b]   = sl.pt.dev<const int32_t>();
                ctrl.gdn_state[b]    = sl.gdn_state.dev<float>();
                ctrl.gdn_conv_in[b]  = (parity ? sl.conv_out : sl.conv_in).dev<const uint16_t>();
                ctrl.gdn_conv_out[b] = (parity ? sl.conv_in : sl.conv_out).dev<uint16_t>();
                ctrl.ple_ring_in[b]  = (parity ? sl.ple_out : sl.ple_in).dev<const uint16_t>();
                ctrl.ple_ring_out[b] = (parity ? sl.ple_in : sl.ple_out).dev<uint16_t>();
                ctrl.qsa_tail_in[b]  = (parity ? sl.tail_out : sl.tail_in).dev<const uint16_t>();
                ctrl.qsa_tail_out[b] = (parity ? sl.tail_in : sl.tail_out).dev<uint16_t>();
                for (uint32_t f = 0; f < F.Lf; ++f) ctrl.qsa_keys[b][f] = sl.keys[f].dev<uint16_t>();
            }
            st = F.runner.run_step(s, key, ctrl, [&F, bk]() { return record_batch(F, F.G, F.runner.device_ctrl(), bk); });
            if (st.ok()) st = s.synchronize();
            if (!st.ok()) { *why = "batched step " + std::to_string(step_i) + ": " + st.message; return false; }
            ++total_steps;
        }

        // Assert 0-bit diff across all outputs, ping-pong rings, GDN state, QSA landmark pools, and KV pages
        for (const RowDesc& d : F.descs) {
            const Buf& eb = F.E.*(d.buf);
            const Buf& gb = F.G.*(d.buf);
            for (uint32_t l = 0; l < d.layers; ++l) {
                for (uint32_t b = 0; b < in.B; ++b) {
                    const size_t off = static_cast<size_t>((static_cast<uint64_t>(l) * kSlots + b) * d.row_bytes);
                    if (std::memcmp(eb.host() + off, gb.host() + off, static_cast<size_t>(d.row_bytes)) != 0) {
                        *why = std::string(d.name) + " mismatch at slot " + std::to_string(b);
                        return false;
                    }
                }
            }
        }
        for (uint32_t b = 0; b < in.B; ++b) {
            for (const SlotDesc& sd : slot_descs()) {
                const Buf& eb = F.E.slot[b].*(sd.buf);
                const Buf& gb = F.G.slot[b].*(sd.buf);
                if (std::memcmp(eb.host(), gb.host(), static_cast<size_t>(eb.bytes)) != 0) {
                    *why = std::string(sd.name) + " mismatch at slot " + std::to_string(b);
                    return false;
                }
            }
            for (uint32_t f = 0; f < F.Lf; ++f) {
                if (std::memcmp(F.E.slot[b].keys[f].host(), F.G.slot[b].keys[f].host(),
                                static_cast<size_t>(F.E.slot[b].keys[f].bytes)) != 0) {
                    *why = "qsa_keys mismatch at slot " + std::to_string(b) + " layer " + std::to_string(f);
                    return false;
                }
            }
        }
        if (std::memcmp(F.E.kpool.host(), F.G.kpool.host(), static_cast<size_t>(F.E.kpool.bytes)) != 0 ||
            std::memcmp(F.E.vpool.host(), F.G.vpool.host(), static_cast<size_t>(F.E.vpool.bytes)) != 0) {
            *why = "KV pool mismatch";
            return false;
        }
        if (!F.side_guards_ok(F.E) || !F.side_guards_ok(F.G)) {
            *why = "guard band corrupted";
            return false;
        }
        if (F.runner.graph_captures() != buckets.size() ||
            F.runner.graph_captures() + F.runner.graph_replays() != total_steps) {
            *why = "recapture detected during ping-pong pointer swaps";
            return false;
        }
        return true;
    };
    return stator::prop::check<PingPongIn>("multi-step ping-pong (qsa_tail / conv / ple) across pos % 4 == 3 == eager (0-bit, 0 recapture)", cfg, gen, prop, show);
}

} // namespace

int main(int argc, char** argv) {
    const stator::prop::Config cfg = stator::prop::config_from_args(argc, argv, 40);
    stator::prop::print_banner("prop_batch_longctx", cfg);

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices)\n", pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess", n_dev);
        (void)cudaGetLastError();
        return 77;
    }
    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
        (void)cudaGetLastError();
        return 77;
    }
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");

    bool ok = true;
    {
        // Fixtures live for P1 / P3 only (~0.4 GB total: the 128K fixture is the largest at one full layer).
        Fix  f0(*dev, 2, 8448, 512, true, 0xC0DE0010ULL);
        Fix  f1(*dev, 2, 8448, 2048, false, 0xC0DE0011ULL);
        Fix  f2(*dev, 1, 131072, 512, false, 0xC0DE0012ULL);
        Fix* fixes[3] = {&f0, &f1, &f2};
        ok = prop_parity("batched step == B sequential eager steps (0-bit, mixed regimes, 128K ctx)", cfg, fixes, false) && ok;
        ok = prop_parity("inactive slots [B, bucket) + guard bands untouched", cfg, fixes, true) && ok;
    }
    ok = prop_zero_recapture(*dev, cfg) && ok;
    ok = prop_rollback_toggle(*dev, cfg) && ok;
    ok = prop_multistep_pingpong(*dev, cfg) && ok;
    std::printf("\n%s\n", ok ? "ALL PROPERTIES PASS" : "PROPERTY FAILURES");
    return ok ? 0 : 1;
}
