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

#include "format/bundle_mmap.hpp"
#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"
#include "models/qwen4/kernels/qw4_nvfp4_dispatch.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/model_registry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

// v0.17 test-only hooks (defined in qw4_head_screen.cu; declared only here, no public header change).
namespace stator::qwen4 {
Status head_screen_v17_b16_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t* max_threads);
// v0.18 test-only hook: max localSizeBytes / numRegs over every v0.18 2-bit HeadScreen kernel instantiation.
Status head_screen_v18_2bit_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs);
} // namespace stator::qwen4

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

// ---------------------------------------------------------------------------------------------------------------------
// P6: float2 __ldcs/__stcs qw4_batch_gdn_recurrent + uint4 qw4_batch_kv_append (aligned & unaligned) == R=1 eager
// ---------------------------------------------------------------------------------------------------------------------
struct VecBatchIn {
    uint32_t                      B            = 1;
    uint32_t                      hv           = 32;
    uint32_t                      hk           = 16;
    uint32_t                      kv_hk        = 2;
    uint32_t                      head_dim     = 256;
    uint32_t                      page_tokens  = 64;
    bool                          write_out    = true;
    bool                          unaligned_st = false;
    bool                          odd_stride   = false;
    bool                          unaligned_kv = false;
    std::array<uint32_t, kSlots>  pos{};
    uint64_t                      seed         = 0;
};

bool prop_vec_gdn_kv_batch(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
    if (!CudaStream::create(dev, &stream).ok() || !k.init(dev).ok()) {
        std::fprintf(stderr, "prop_vec_gdn_kv_batch: init failed\n");
        return false;
    }

    constexpr uint32_t kMaxHv    = 32;
    constexpr uint32_t kMaxHk    = 16;
    constexpr uint32_t kMaxQkvW  = (2 * kMaxHk + kMaxHv) * 128 + 16; // room for odd stride padding
    constexpr uint32_t kMaxOutW  = kMaxHv * 128 + 16;
    constexpr uint32_t kMaxKvHk  = 4;
    constexpr uint32_t kMaxKvHd  = 256;
    constexpr uint32_t kMaxKvPT  = 64;
    constexpr uint32_t kMaxPages = 32; // >= kSlots + spare

    // Reusable managed buffers (zero per-trial cudaMalloc overhead).
    Buf ctrl_buf = alloc(dev, sizeof(Qw4BatchCtrl));
    Buf qkv      = alloc(dev, uint64_t(kSlots) * kMaxQkvW * 2u + 16u);
    Buf beta     = alloc(dev, uint64_t(kSlots) * kMaxHv * 4u);
    Buf gg       = alloc(dev, uint64_t(kSlots) * kMaxHv * 4u);
    Buf out_e    = alloc(dev, uint64_t(kSlots) * kMaxOutW * 2u + 16u);
    Buf out_b    = alloc(dev, uint64_t(kSlots) * kMaxOutW * 2u + 16u);

    std::vector<Buf> st_e, st_b, pt_b;
    st_e.reserve(kSlots);
    st_b.reserve(kSlots);
    pt_b.reserve(kSlots);
    for (uint32_t b = 0; b < kSlots; ++b) {
        st_e.push_back(alloc(dev, uint64_t(kMaxHv) * 16384u * 4u + 16u));
        st_b.push_back(alloc(dev, uint64_t(kMaxHv) * 16384u * 4u + 16u));
        pt_b.push_back(alloc(dev, uint64_t(kMaxPages) * 4u));
    }

    const uint64_t kv_row_max  = uint64_t(kMaxKvHk) * kMaxKvHd + 16u;
    const uint64_t kv_pool_max = uint64_t(kMaxPages) * kMaxKvPT * kMaxKvHk * kMaxKvHd * 2u + 32u;
    Buf            kv_k        = alloc(dev, uint64_t(kSlots) * kv_row_max * 2u + 32u);
    Buf            kv_v        = alloc(dev, uint64_t(kSlots) * kv_row_max * 2u + 32u);
    Buf            kpool_e     = alloc(dev, kv_pool_max);
    Buf            vpool_e     = alloc(dev, kv_pool_max);
    Buf            kpool_b     = alloc(dev, kv_pool_max);
    Buf            vpool_b     = alloc(dev, kv_pool_max);

    auto gen = [](stator::prop::Rng& r) {
        static constexpr uint32_t kHvs[]  = {4, 8, 16, 32};
        static constexpr uint32_t kHds[]  = {64, 128, 256, 68};
        static constexpr uint32_t kPts[]  = {16, 64};
        VecBatchIn                in;
        in.B            = 1u + static_cast<uint32_t>(r.below(16));
        in.hv           = kHvs[r.below(4)];
        in.hk           = (in.hv == 4u) ? 2u : (r.chance(1, 2) ? in.hv / 2u : in.hv / 4u);
        in.kv_hk        = r.chance(3, 4) ? 2u : 4u;
        in.head_dim     = r.chance(4, 5) ? kHds[r.below(3)] : kHds[3];
        in.page_tokens  = kPts[r.below(2)];
        in.write_out    = r.chance(4, 5);
        in.unaligned_st = r.chance(1, 5);
        in.odd_stride   = r.chance(1, 4);
        in.unaligned_kv = r.chance(1, 4);
        for (uint32_t b = 0; b < kSlots; ++b) {
            in.pos[b] = static_cast<uint32_t>(r.below(in.page_tokens * 8u));
        }
        in.seed = r.next_u64();
        return in;
    };
    auto show = [](const VecBatchIn& in) {
        return "B=" + std::to_string(in.B) + " hv=" + std::to_string(in.hv) + " hk=" + std::to_string(in.hk) +
               " kv_hk=" + std::to_string(in.kv_hk) + " hd=" + std::to_string(in.head_dim) +
               " write_out=" + std::to_string(in.write_out) + " unaligned_st=" + std::to_string(in.unaligned_st) +
               " odd_stride=" + std::to_string(in.odd_stride) + " unaligned_kv=" + std::to_string(in.unaligned_kv) +
               " seed=" + stator::prop::hex64(in.seed);
    };
    auto prop = [&](const VecBatchIn& in, std::string* why) {
        Rng            rng(in.seed);
        const uint32_t bk         = Qwen4BatchDecodeRunner::bucket_of(in.B);
        const uint32_t qkv_w      = (2u * in.hk + in.hv) * 128u;
        const uint32_t qkv_stride = qkv_w + (in.odd_stride ? 1u : 0u);
        const uint32_t out_w      = in.hv * 128u;
        const uint32_t out_stride = out_w + (in.odd_stride ? 1u : 0u);
        const uint64_t st_off     = in.unaligned_st ? 4u : 0u; // 4B shift tests non-8B-aligned state fallback
        const uint64_t st_bytes   = uint64_t(in.hv) * 16384u * 4u;

        fill_bf16(qkv.as<uint16_t>(), static_cast<size_t>(kSlots) * qkv_stride, rng, 1.5f);
        fill_f32(beta.as<float>(), static_cast<size_t>(kSlots) * in.hv, rng, 0.05f, 0.95f);
        fill_f32(gg.as<float>(), static_cast<size_t>(kSlots) * in.hv, rng, -2.0f, -0.01f);
        std::memset(out_e.host(), 0x5A, static_cast<size_t>(out_e.bytes));
        std::memset(out_b.host(), 0x5A, static_cast<size_t>(out_b.bytes));

        for (uint32_t b = 0; b < kSlots; ++b) {
            fill_f32(reinterpret_cast<float*>(st_e[b].host() + st_off), static_cast<size_t>(st_bytes / 4u), rng, -0.5f,
                     0.5f);
            std::memcpy(st_b[b].host(), st_e[b].host(), static_cast<size_t>(st_e[b].bytes));
        }

        // KV append setup: each active slot b writes to its own private page (kMaxPages - 1 - b) so slots never collide.
        const uint64_t kv_w       = uint64_t(in.kv_hk) * in.head_dim;
        const uint32_t k_stride   = static_cast<uint32_t>(kv_w) + (in.unaligned_kv ? 1u : 0u);
        const uint32_t v_stride   = static_cast<uint32_t>(kv_w) + (in.unaligned_kv ? 3u : 0u);
        const uint64_t kv_ptr_off = in.unaligned_kv ? 2u : 0u;
        const uint64_t page_bytes = uint64_t(in.page_tokens) * kv_w * 2u;
        const uint64_t pool_used  = uint64_t(kMaxPages) * page_bytes;
        fill_bf16(reinterpret_cast<uint16_t*>(kv_k.host() + kv_ptr_off), static_cast<size_t>(kSlots) * k_stride, rng,
                  2.0f);
        fill_bf16(reinterpret_cast<uint16_t*>(kv_v.host() + kv_ptr_off), static_cast<size_t>(kSlots) * v_stride, rng,
                  2.0f);
        std::memset(kpool_e.host(), 0x3C, static_cast<size_t>(kpool_e.bytes));
        std::memset(vpool_e.host(), 0x3C, static_cast<size_t>(vpool_e.bytes));
        std::memcpy(kpool_b.host(), kpool_e.host(), static_cast<size_t>(kpool_e.bytes));
        std::memcpy(vpool_b.host(), vpool_e.host(), static_cast<size_t>(vpool_e.bytes));

        Qw4BatchCtrl ctrl{};
        ctrl.active_count    = in.B;
        ctrl.num_full_layers = 1;
        for (uint32_t b = 0; b < kSlots; ++b) {
            if (b >= in.B) {
                ctrl.pos[b]    = 0xFFFFFFFFu;
                ctrl.sparse[b] = 1u;
                continue;
            }
            int32_t* pt = pt_b[b].as<int32_t>();
            for (uint32_t p = 0; p < kMaxPages; ++p) pt[p] = static_cast<int32_t>(p % 8u);
            pt[in.pos[b] / in.page_tokens] = static_cast<int32_t>(kMaxPages - 1u - b);
            ctrl.pos[b]                    = in.pos[b];
            ctrl.page_table[b]             = pt_b[b].dev<const int32_t>();
            ctrl.gdn_state[b]              = reinterpret_cast<float*>(st_b[b].dev<uint8_t>() + st_off);
        }
        std::memcpy(ctrl_buf.host(), &ctrl, sizeof(ctrl));

        // Eager R=1 sequential runs.
        Status st = Status::Ok();
        for (uint32_t b = 0; b < in.B && st.ok(); ++b) {
            GdnRecurrentArgs ga{};
            ga.qkv        = qkv.view(uint64_t(b) * qkv_stride * 2u, uint64_t(qkv_w) * 2u);
            ga.beta       = beta.view(uint64_t(b) * in.hv * 4u, uint64_t(in.hv) * 4u);
            ga.g          = gg.view(uint64_t(b) * in.hv * 4u, uint64_t(in.hv) * 4u);
            ga.state_in   = st_e[b].view(st_off, st_bytes);
            ga.state_out  = st_e[b].view(st_off, st_bytes);
            ga.out        = out_e.view(uint64_t(b) * out_stride * 2u, uint64_t(out_w) * 2u);
            ga.rows       = 1;
            ga.hv         = in.hv;
            ga.hk         = in.hk;
            ga.qkv_stride = qkv_w;
            ga.write_out  = in.write_out;
            st            = k.gdn_recurrent(*stream, ga);
            if (!st.ok()) break;

            KvAppendArgs ka{};
            ka.k            = kv_k.view(kv_ptr_off + uint64_t(b) * k_stride * 2u, kv_w * 2u);
            ka.v            = kv_v.view(kv_ptr_off + uint64_t(b) * v_stride * 2u, kv_w * 2u);
            ka.page_table   = pt_b[b].view();
            ka.k_pool       = kpool_e.view(kv_ptr_off, pool_used);
            ka.v_pool       = vpool_e.view(kv_ptr_off, pool_used);
            ka.rows         = 1;
            ka.pos0         = in.pos[b];
            ka.hk           = in.kv_hk;
            ka.head_dim     = in.head_dim;
            ka.page_tokens  = in.page_tokens;
            ka.k_row_stride = static_cast<uint32_t>(kv_w);
            ka.v_row_stride = static_cast<uint32_t>(kv_w);
            st              = k.kv_append(*stream, ka);
        }
        if (st.ok()) {
            BatchGdnRecurrentArgs bga{};
            bga.qkv          = qkv.view();
            bga.beta         = beta.view();
            bga.g            = gg.view();
            bga.out          = out_b.view();
            bga.batch_bucket = bk;
            bga.gdn_layer_idx = 0;
            bga.hv           = in.hv;
            bga.hk           = in.hk;
            bga.qkv_stride   = qkv_stride;
            bga.beta_stride  = in.hv;
            bga.g_stride     = in.hv;
            bga.out_stride   = out_stride;
            bga.write_out    = in.write_out;
            st               = qw4_batch_gdn_recurrent(*stream, ctrl_buf.dev<const Qw4BatchCtrl>(), bga);
        }
        if (st.ok()) {
            BatchKvAppendArgs bka{};
            bka.k            = kv_k.view(kv_ptr_off);
            bka.v            = kv_v.view(kv_ptr_off);
            bka.k_pool       = kpool_b.view(kv_ptr_off, pool_used);
            bka.v_pool       = vpool_b.view(kv_ptr_off, pool_used);
            bka.batch_bucket = bk;
            bka.hk           = in.kv_hk;
            bka.head_dim     = in.head_dim;
            bka.page_tokens  = in.page_tokens;
            bka.k_row_stride = k_stride;
            bka.v_row_stride = v_stride;
            st               = qw4_batch_kv_append(*stream, ctrl_buf.dev<const Qw4BatchCtrl>(), bka);
        }
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) { *why = "cuda: " + st.message; return false; }

        if (std::memcmp(out_e.host(), out_b.host(), static_cast<size_t>(out_e.bytes)) != 0) {
            *why = "qw4_batch_gdn_recurrent out != eager (0-bit diff failed)";
            return false;
        }
        for (uint32_t b = 0; b < kSlots; ++b) {
            if (std::memcmp(st_e[b].host(), st_b[b].host(), static_cast<size_t>(st_e[b].bytes)) != 0) {
                *why = "qw4_batch_gdn_recurrent state mismatch at slot " + std::to_string(b);
                return false;
            }
        }
        if (std::memcmp(kpool_e.host(), kpool_b.host(), static_cast<size_t>(kpool_e.bytes)) != 0 ||
            std::memcmp(vpool_e.host(), vpool_b.host(), static_cast<size_t>(vpool_e.bytes)) != 0) {
            *why = "qw4_batch_kv_append pool != eager (0-bit diff failed)";
            return false;
        }
        bool guards = ctrl_buf.guards_ok() && qkv.guards_ok() && beta.guards_ok() && gg.guards_ok() &&
                      out_e.guards_ok() && out_b.guards_ok() && kv_k.guards_ok() && kv_v.guards_ok() &&
                      kpool_e.guards_ok() && vpool_e.guards_ok() && kpool_b.guards_ok() && vpool_b.guards_ok();
        for (uint32_t b = 0; b < kSlots; ++b) {
            guards = guards && st_e[b].guards_ok() && st_b[b].guards_ok() && pt_b[b].guards_ok();
        }
        if (!guards) { *why = "guard band corrupted"; return false; }
        return true;
    };
    return stator::prop::check<VecBatchIn>(
        "float2 __ldcs/__stcs qw4_batch_gdn_recurrent + uint4 qw4_batch_kv_append (B=1..16, Hd<=256) == eager (0-bit)",
        cfg, gen, prop, show);
}

// ---------------------------------------------------------------------------------------------------------------------
// P7: qw4_kv_append (rows = 1..1024) vectorized (uint4) vs scalar (+2B fallback) + host oracle parity
// ---------------------------------------------------------------------------------------------------------------------
struct KvPrefillIn {
    uint32_t rows        = 1;
    uint32_t pos0        = 0;
    uint32_t hk          = 2;
    uint32_t head_dim    = 256;
    uint32_t page_tokens = 64;
    uint32_t k_pad       = 0; // multiple of 8 for aligned path
    uint32_t v_pad       = 0;
    uint64_t seed        = 0;
};

bool prop_vec_kv_append_prefill(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
    if (!CudaStream::create(dev, &stream).ok() || !k.init(dev).ok()) {
        std::fprintf(stderr, "prop_vec_kv_append_prefill: init failed\n");
        return false;
    }
    constexpr uint32_t kMaxRows  = 1024;
    constexpr uint32_t kMaxHk    = 4;
    constexpr uint32_t kMaxHd    = 256;
    constexpr uint32_t kMaxPad   = 16;
    constexpr uint32_t kMaxPages = 96; // covers pos0 + 1024 even at page_tokens = 16
    constexpr uint32_t kMaxPT    = 64;

    const uint64_t kv_src_bytes = uint64_t(kMaxRows) * (kMaxHk * kMaxHd + kMaxPad) * 2u + 32u;
    const uint64_t pool_bytes   = uint64_t(kMaxPages) * kMaxPT * kMaxHk * kMaxHd * 2u + 32u;
    Buf            k_al         = alloc(dev, kv_src_bytes);
    Buf            v_al         = alloc(dev, kv_src_bytes);
    Buf            k_un         = alloc(dev, kv_src_bytes);
    Buf            v_un         = alloc(dev, kv_src_bytes);
    Buf            kpool_vec    = alloc(dev, pool_bytes);
    Buf            vpool_vec    = alloc(dev, pool_bytes);
    Buf            kpool_scl    = alloc(dev, pool_bytes);
    Buf            vpool_scl    = alloc(dev, pool_bytes);
    Buf            pt_buf       = alloc(dev, uint64_t(kMaxPages) * 4u);

    auto gen = [](stator::prop::Rng& r) {
        static constexpr uint32_t kEdgeRows[] = {1, 2, 3, 7, 8, 15, 16, 33, 64, 127, 256, 513, 1024};
        static constexpr uint32_t kHks[]      = {1, 2, 4};
        static constexpr uint32_t kHds[]      = {64, 128, 256};
        static constexpr uint32_t kPts[]      = {16, 64};
        KvPrefillIn               in;
        in.rows        = r.chance(1, 2) ? kEdgeRows[r.below(13)] : (1u + static_cast<uint32_t>(r.below(1024)));
        in.hk          = kHks[r.below(3)];
        in.head_dim    = kHds[r.below(3)];
        in.page_tokens = kPts[r.below(2)];
        const uint32_t max_pos0 = (kMaxPages * in.page_tokens > in.rows) ? (kMaxPages * in.page_tokens - in.rows) : 0u;
        in.pos0        = static_cast<uint32_t>(r.below(std::min<uint32_t>(max_pos0, 256u) + 1u));
        in.k_pad       = r.chance(1, 2) ? 0u : 8u;
        in.v_pad       = r.chance(1, 2) ? 0u : 16u;
        in.seed        = r.next_u64();
        return in;
    };
    auto show = [](const KvPrefillIn& in) {
        return "rows=" + std::to_string(in.rows) + " pos0=" + std::to_string(in.pos0) +
               " hk=" + std::to_string(in.hk) + " hd=" + std::to_string(in.head_dim) +
               " pt=" + std::to_string(in.page_tokens) + " k_pad=" + std::to_string(in.k_pad) +
               " v_pad=" + std::to_string(in.v_pad) + " seed=" + stator::prop::hex64(in.seed);
    };
    auto prop = [&](const KvPrefillIn& in, std::string* why) {
        Rng            rng(in.seed);
        const uint32_t w        = in.hk * in.head_dim;
        const uint32_t ks       = w + in.k_pad;
        const uint32_t vs       = w + in.v_pad;
        const uint32_t n_pages  = (in.pos0 + in.rows + in.page_tokens - 1u) / in.page_tokens;
        const uint64_t used_pl  = uint64_t(n_pages) * in.page_tokens * w * 2u;

        // Permuted page table [0..n_pages-1] so physical pages are shuffled.
        std::vector<int32_t> perm(n_pages);
        for (uint32_t p = 0; p < n_pages; ++p) perm[p] = static_cast<int32_t>(p);
        for (uint32_t p = n_pages; p > 1u; --p) std::swap(perm[p - 1u], perm[rng.below(p)]);
        std::memcpy(pt_buf.host(), perm.data(), perm.size() * 4u);

        const size_t k_elems = static_cast<size_t>(in.rows) * ks;
        const size_t v_elems = static_cast<size_t>(in.rows) * vs;
        fill_bf16(k_al.as<uint16_t>(), k_elems, rng, 2.0f);
        fill_bf16(v_al.as<uint16_t>(), v_elems, rng, 2.0f);
        // Copy identical K/V to +2B-shifted views so launch_kv_append takes the scalar fallback path.
        std::memcpy(k_un.host() + 2u, k_al.host(), k_elems * 2u);
        std::memcpy(v_un.host() + 2u, v_al.host(), v_elems * 2u);

        std::memset(kpool_vec.host(), 0x6B, static_cast<size_t>(used_pl + 16u));
        std::memset(vpool_vec.host(), 0x7D, static_cast<size_t>(used_pl + 16u));
        std::memset(kpool_scl.host() + 2u, 0x6B, static_cast<size_t>(used_pl));
        std::memset(vpool_scl.host() + 2u, 0x7D, static_cast<size_t>(used_pl));

        KvAppendArgs avec{};
        avec.k            = k_al.view(0, uint64_t(k_elems) * 2u);
        avec.v            = v_al.view(0, uint64_t(v_elems) * 2u);
        avec.page_table   = pt_buf.view(0, uint64_t(n_pages) * 4u);
        avec.k_pool       = kpool_vec.view(0, used_pl);
        avec.v_pool       = vpool_vec.view(0, used_pl);
        avec.rows         = in.rows;
        avec.pos0         = in.pos0;
        avec.hk           = in.hk;
        avec.head_dim     = in.head_dim;
        avec.page_tokens  = in.page_tokens;
        avec.k_row_stride = ks;
        avec.v_row_stride = vs;

        KvAppendArgs ascl = avec;
        ascl.k            = k_un.view(2u, uint64_t(k_elems) * 2u);
        ascl.v            = v_un.view(2u, uint64_t(v_elems) * 2u);
        ascl.k_pool       = kpool_scl.view(2u, used_pl);
        ascl.v_pool       = vpool_scl.view(2u, used_pl);

        Status st = k.kv_append(*stream, avec);
        if (st.ok()) st = k.kv_append(*stream, ascl);
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) { *why = "cuda: " + st.message; return false; }

        if (std::memcmp(kpool_vec.host(), kpool_scl.host() + 2u, static_cast<size_t>(used_pl)) != 0 ||
            std::memcmp(vpool_vec.host(), vpool_scl.host() + 2u, static_cast<size_t>(used_pl)) != 0) {
            *why = "qw4_kv_append vectorized != scalar fallback";
            return false;
        }
        // Independent host oracle verification of every written row.
        for (uint32_t r = 0; r < in.rows; ++r) {
            const uint32_t pos  = in.pos0 + r;
            const uint64_t page = static_cast<uint64_t>(static_cast<uint32_t>(perm[pos / in.page_tokens]));
            const uint64_t slot = static_cast<uint64_t>(pos % in.page_tokens);
            const uint64_t off  = (page * in.page_tokens + slot) * w * 2u;
            if (std::memcmp(kpool_vec.host() + off, k_al.host() + uint64_t(r) * ks * 2u, uint64_t(w) * 2u) != 0 ||
                std::memcmp(vpool_vec.host() + off, v_al.host() + uint64_t(r) * vs * 2u, uint64_t(w) * 2u) != 0) {
                *why = "qw4_kv_append host oracle mismatch at row " + std::to_string(r);
                return false;
            }
        }
        if (!k_al.guards_ok() || !v_al.guards_ok() || !k_un.guards_ok() || !v_un.guards_ok() ||
            !kpool_vec.guards_ok() || !vpool_vec.guards_ok() || !kpool_scl.guards_ok() || !vpool_scl.guards_ok()) {
            *why = "guard band corrupted";
            return false;
        }
        return true;
    };
    return stator::prop::check<KvPrefillIn>(
        "qw4_kv_append (rows=1..1024): uint4 vectorized == scalar fallback == host oracle (0-bit)", cfg, gen, prop,
        show);
}

// ---------------------------------------------------------------------------------------------------------------------
// P8: qw4_rmsnorm (L in {128, 256, 2048, 8192} + intermediates, rows = 1..256): single-read & vec2048 == CPU twin,
//     aligned == unaligned fallback, out-of-place == in-place, rows-exact (0-bit diff)
// ---------------------------------------------------------------------------------------------------------------------
float host_bf2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float host_tree32(const float* v) {
    float a[32];
    float b[32] = {};
    std::memcpy(a, v, sizeof(a));
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ off];
        std::memcpy(a, b, sizeof(a));
    }
    return a[0];
}

float host_twin_sumsq256(const uint16_t* x, uint32_t L) {
    float part[256] = {};
    for (uint32_t c = 0; c < L; ++c) {
        const float v = host_bf2f(x[c]);
        part[c % 256u] = std::fma(v, v, part[c % 256u]);
    }
    float s = host_tree32(part);
    for (int sg = 1; sg < 8; ++sg) s += host_tree32(part + 32 * sg);
    return s;
}

struct RmsNormIn {
    uint32_t rows         = 1;
    uint32_t n_seg        = 1;
    uint32_t seg_len      = 2048;
    uint32_t x_seg_stride = 2048;
    bool     grouped_w    = true;
    bool     add_one      = true;
    uint64_t seed         = 0;
};

bool prop_rmsnorm_vec_single_read(CudaDevice& dev, const stator::prop::Config& cfg) {
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
    if (!CudaStream::create(dev, &stream).ok() || !k.init(dev).ok()) {
        std::fprintf(stderr, "prop_rmsnorm_vec_single_read: init failed\n");
        return false;
    }
    // Max working set per trial: 256 rows * 8192 elems * 2B = 4 MiB.
    constexpr uint64_t kMaxElems = 256ull * 8192ull;
    Buf                x_al      = alloc(dev, kMaxElems * 2u + 32u);
    Buf                w_al      = alloc(dev, 8192ull * 2u + 32u);
    Buf                y_al      = alloc(dev, kMaxElems * 2u + 32u);
    Buf                x_un      = alloc(dev, kMaxElems * 2u + 32u);
    Buf                w_un      = alloc(dev, 8192ull * 2u + 32u);
    Buf                y_un      = alloc(dev, kMaxElems * 2u + 32u);
    Buf                y_ip      = alloc(dev, kMaxElems * 2u + 32u);
    Buf                y_one     = alloc(dev, 8192ull * 2u + 32u);

    auto gen = [](stator::prop::Rng& r) {
        static constexpr uint32_t kLens[] = {128, 256, 2048, 8192, 384, 4096};
        static constexpr uint32_t kRows[] = {1, 2, 7, 8, 16, 64, 128, 256};
        RmsNormIn                 in;
        const uint32_t            pick = static_cast<uint32_t>(r.below(10));
        in.seg_len = (pick < 8u) ? kLens[pick & 3u] : kLens[4u + (pick & 1u)]; // heavy weight on {128, 256, 2048, 8192}
        in.rows    = r.chance(1, 2) ? kRows[r.below(8)] : (1u + static_cast<uint32_t>(r.below(256)));
        if (in.seg_len == 8192u) {
            in.n_seg        = 1u;
            in.x_seg_stride = 8192u;
        } else if (in.seg_len == 4096u) {
            in.n_seg        = 1u + static_cast<uint32_t>(r.below(2));
            in.x_seg_stride = 4096u;
        } else if (in.seg_len == 2048u) {
            in.n_seg        = r.chance(1, 2) ? 4u : 1u;
            in.x_seg_stride = 2048u;
        } else if (in.seg_len == 256u) {
            in.n_seg        = r.chance(1, 2) ? 16u : 2u;
            in.x_seg_stride = (in.n_seg == 16u && r.chance(1, 2)) ? 512u : 256u; // mirrors QG-interleaved q_norm
        } else {
            in.n_seg        = 1u + static_cast<uint32_t>(r.below(4));
            in.x_seg_stride = in.seg_len;
        }
        in.grouped_w = r.chance(1, 2) && (in.n_seg * in.seg_len <= 8192u);
        in.add_one   = r.chance(3, 4);
        in.seed      = r.next_u64();
        return in;
    };
    auto show = [](const RmsNormIn& in) {
        return "rows=" + std::to_string(in.rows) + " n_seg=" + std::to_string(in.n_seg) +
               " L=" + std::to_string(in.seg_len) + " xss=" + std::to_string(in.x_seg_stride) +
               " grouped_w=" + std::to_string(in.grouped_w) + " add_one=" + std::to_string(in.add_one) +
               " seed=" + stator::prop::hex64(in.seed);
    };
    auto prop = [&](const RmsNormIn& in, std::string* why) {
        Rng            rng(in.seed);
        const uint32_t xrs = in.n_seg * in.x_seg_stride;
        const uint32_t yrs = in.n_seg * in.seg_len;
        const uint32_t wl  = in.grouped_w ? (in.n_seg * in.seg_len) : in.seg_len;
        const uint64_t xb  = uint64_t(in.rows) * xrs * 2u;
        const uint64_t yb  = uint64_t(in.rows) * yrs * 2u;
        const uint64_t wb  = uint64_t(wl) * 2u;

        fill_bf16(x_al.as<uint16_t>(), static_cast<size_t>(in.rows) * xrs, rng, 3.0f);
        // Include an all-zero row when rows >= 2 to guard against 0/0 / rsqrt edge cases.
        if (in.rows >= 2u) {
            std::memset(x_al.host() + uint64_t(xrs) * 2u, 0, uint64_t(xrs) * 2u);
        }
        fill_bf16(w_al.as<uint16_t>(), wl, rng, 1.5f);

        std::memcpy(x_un.host() + 2u, x_al.host(), static_cast<size_t>(xb));
        std::memcpy(w_un.host() + 2u, w_al.host(), static_cast<size_t>(wb));
        std::memset(y_al.host(), 0x5A, static_cast<size_t>(yb));
        std::memset(y_un.host() + 2u, 0x5A, static_cast<size_t>(yb));
        if (in.x_seg_stride == in.seg_len) {
            std::memcpy(y_ip.host(), x_al.host(), static_cast<size_t>(xb));
        }

        RmsNormArgs a_al{};
        a_al.x            = x_al.view(0, xb);
        a_al.w            = w_al.view(0, wb);
        a_al.y            = y_al.view(0, yb);
        a_al.rows         = in.rows;
        a_al.n_seg        = in.n_seg;
        a_al.seg_len      = in.seg_len;
        a_al.x_row_stride = xrs;
        a_al.x_seg_stride = in.x_seg_stride;
        a_al.y_row_stride = yrs;
        a_al.y_seg_stride = in.seg_len;
        a_al.w_len        = wl;
        a_al.add_one      = in.add_one;

        RmsNormArgs a_un = a_al;
        a_un.x           = x_un.view(2u, xb);
        a_un.w           = w_un.view(2u, wb);
        a_un.y           = y_un.view(2u, yb);

        const uint32_t probe_row = static_cast<uint32_t>(rng.below(in.rows));
        RmsNormArgs    a_one     = a_al;
        a_one.x                  = x_al.view(uint64_t(probe_row) * xrs * 2u, uint64_t(xrs) * 2u);
        a_one.y                  = y_one.view(0, uint64_t(yrs) * 2u);
        a_one.rows               = 1;

        Status st = k.rmsnorm(*stream, a_al);
        if (st.ok()) st = k.rmsnorm(*stream, a_un);
        if (st.ok() && in.x_seg_stride == in.seg_len) {
            RmsNormArgs a_ip = a_al;
            a_ip.x           = y_ip.view(0, xb);
            a_ip.y           = y_ip.view(0, xb);
            st               = k.rmsnorm(*stream, a_ip);
        }
        if (st.ok()) st = k.rmsnorm(*stream, a_one);
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) { *why = "cuda: " + st.message; return false; }

        if (std::memcmp(y_al.host(), y_un.host() + 2u, static_cast<size_t>(yb)) != 0) {
            *why = "qw4_rmsnorm aligned != unaligned fallback (0-bit diff failed)";
            return false;
        }
        if (in.x_seg_stride == in.seg_len &&
            std::memcmp(y_al.host(), y_ip.host(), static_cast<size_t>(yb)) != 0) {
            *why = "qw4_rmsnorm in-place (x == y) != out-of-place (0-bit diff failed)";
            return false;
        }
        if (std::memcmp(y_one.host(), y_al.host() + uint64_t(probe_row) * yrs * 2u, uint64_t(yrs) * 2u) != 0) {
            *why = "qw4_rmsnorm rows-exact failed at row " + std::to_string(probe_row);
            return false;
        }

        // Verify probe_row (and zero row 1 when rows >= 2) bit-for-bit against the exact CPU twin_sumsq256 oracle.
        const uint16_t* xh = x_al.as<uint16_t>();
        const uint16_t* wh = w_al.as<uint16_t>();
        const uint16_t* yh = y_al.as<uint16_t>();
        const uint32_t  wsegs = std::max<uint32_t>(wl / in.seg_len, 1u);
        std::vector<uint32_t> check_rows = {0u, probe_row};
        if (in.rows >= 2u) check_rows.push_back(1u);
        for (const uint32_t r : check_rows) {
            for (uint32_t j = 0; j < in.n_seg; ++j) {
                const uint16_t* xs   = xh + static_cast<size_t>(r) * xrs + static_cast<size_t>(j) * in.x_seg_stride;
                const uint16_t* ws   = wh + static_cast<size_t>(j % wsegs) * in.seg_len;
                const uint16_t* ys   = yh + static_cast<size_t>(r) * yrs + static_cast<size_t>(j) * in.seg_len;
                const float     tot  = host_twin_sumsq256(xs, in.seg_len);
                const float     mean = tot / static_cast<float>(in.seg_len);
                const float     rs32 = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean + kRmsEps)));
                size_t          ulp1 = 0;
                for (uint32_t c = 0; c < in.seg_len; ++c) {
                    const float    v    = host_bf2f(xs[c]);
                    const float    wv   = host_bf2f(ws[c]);
                    const float    g    = in.add_one ? (1.0f + wv) : wv;
                    const uint16_t want = f2bf((v * rs32) * g);
                    if (ys[c] != want) {
                        // GPU rsqrtf vs CPU 1/sqrt(double) can differ by 1 FP32 ULP (at most 1 BF16 ULP at a midpoint).
                        auto ord = [](uint16_t u) -> int { return (u & 0x8000u) ? -int(u & 0x7FFFu) : int(u); };
                        const int ulp = std::abs(ord(ys[c]) - ord(want));
                        if (ulp > 1 || (ys[c] & 0x7FFFu) > 0x7F80u) {
                            *why = "qw4_rmsnorm != CPU twin (>1 ULP) at row=" + std::to_string(r) +
                                   " seg=" + std::to_string(j) + " c=" + std::to_string(c);
                            return false;
                        }
                        ++ulp1;
                    }
                }
                if (ulp1 * 1000u > std::max<size_t>(in.seg_len, 1000u)) {
                    *why = "qw4_rmsnorm CPU twin 1-ULP rate too high: " + std::to_string(ulp1) + "/" +
                           std::to_string(in.seg_len);
                    return false;
                }
            }
        }
        if (!x_al.guards_ok() || !w_al.guards_ok() || !y_al.guards_ok() || !x_un.guards_ok() || !w_un.guards_ok() ||
            !y_un.guards_ok() || !y_ip.guards_ok() || !y_one.guards_ok()) {
            *why = "guard band corrupted";
            return false;
        }
        return true;
    };
    return stator::prop::check<RmsNormIn>(
        "qw4_rmsnorm (L in {128,256,2048,8192}, rows=1..256): single-read/vec2048 == fallback == in-place == CPU twin",
        cfg, gen, prop, show);
}

// ---------------------------------------------------------------------------------------------------------------------
// v1.0 Qwen4Engine property suite:
//   P9  interleaved chunked prefill-decode parity across c = 1, 2, 4, 8 vs default FIFO
//   P10 mid-prefill cancellation safety + prefix-cache reuse parity
//   P11 decode_batch sibling multi-GEMV / prequant parity vs STATOR_NO_V10_BATCH_MULTI=1 (NVFP4 + FP8_PerRow c=16)
//   P12 kMaxPassRows=2048 parity vs STATOR_NO_V10_CHUNK2048=1 + backend defaults check
// ---------------------------------------------------------------------------------------------------------------------
static_assert(kMaxPassRows == 4096, "kMaxPassRows must be 4096");

struct EnvGuard {
    EnvGuard(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        apply(value);
    }
    ~EnvGuard() { apply(had_ ? old_.c_str() : nullptr); }
    EnvGuard(const EnvGuard&)            = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    void apply(const char* v) {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        if (v != nullptr) {
            ::setenv(name_.c_str(), v, 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    std::string name_;
    bool        had_ = false;
    std::string old_;
};

struct TempFileGuard {
    explicit TempFileGuard(std::string p) : path(std::move(p)) {}
    TempFileGuard(const TempFileGuard&)            = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

struct StreamCollector {
    std::mutex              m;
    std::condition_variable cv;
    std::vector<int32_t>    toks;
    FinishReason            fr      = FinishReason::None;
    RequestMetrics          metrics = {};
    bool                    done    = false;
    std::string             err;

    TokenCallback cb() {
        return [this](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(m);
            toks.insert(toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                fr      = ev.finish_reason;
                metrics = ev.metrics;
                err     = ev.error_message;
                done    = true;
            }
            cv.notify_all();
        };
    }
    bool wait_done(int seconds) {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(seconds), [&] { return done; });
    }
    bool wait_tokens(size_t n, int seconds) {
        std::unique_lock<std::mutex> lk(m);
        cv.wait_for(lk, std::chrono::seconds(seconds), [&] { return toks.size() >= n || done; });
        return toks.size() >= n;
    }
};

constexpr uint64_t synth_align_up(uint64_t v, uint64_t a) { return ((v + a - 1ull) / a) * a; }

bool write_synth_qwen4_bundle(const std::string& path, QuantKind dense_quant, uint64_t seed,
                             bool include_mtp = false) {
    constexpr uint32_t V = 256, D = 128, L = 2, HC = 4, Rank = 64, W = HC * D;
    constexpr uint32_t Hq = 4, Hk = 2, Hd = 256, LinK = 2, LinV = 4, C = (2 * LinK + LinV) * 128;
    constexpr uint32_t Ih = 2, Qd = 128, QkW = (Ih + 1) * Qd, E = 4, Iff = 128, Is = 128;

    Rng rng(seed);
    std::vector<StatorTensorDesc> descs;
    std::vector<uint8_t>          wired;

    auto push_bytes = [&](size_t n_bytes) -> uint64_t {
        const uint64_t off = synth_align_up(wired.size(), kTensorAlign);
        wired.resize(static_cast<size_t>(off + n_bytes), 0);
        return off;
    };
    auto add_bf16 = [&](const std::string& name, uint8_t ndim, uint64_t d0, uint64_t d1, float scale, float bias) {
        const uint64_t elems = (ndim == 1) ? d0 : (d0 * d1);
        const uint64_t off   = push_bytes(static_cast<size_t>(elems * 2ull));
        uint16_t*      dst   = reinterpret_cast<uint16_t*>(wired.data() + off);
        for (uint64_t i = 0; i < elems; ++i) dst[i] = f2bf(bias + rng.uni() * scale);
        StatorTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        d.dtype        = static_cast<uint16_t>(DType::BF16);
        d.quant_kind   = static_cast<uint16_t>(QuantKind::None);
        d.ndim         = ndim;
        d.shape[0]     = d0;
        d.shape[1]     = (ndim > 1) ? d1 : 0;
        d.data_offset  = off;
        d.byte_length  = elems * 2ull;
        d.scalar_scale = 1.0f;
        descs.push_back(d);
    };
    auto add_dense = [&](const std::string& name, uint32_t n, uint32_t k) {
        if (dense_quant == QuantKind::None) {
            add_bf16(name, 2, n, k, 0.05f, 0.0f);
            return;
        }
        if (dense_quant == QuantKind::FP8_PerRow) {
            const uint64_t data_bytes = uint64_t(n) * k;
            const uint64_t aux_bytes  = uint64_t(n) * 4ull;
            const uint64_t off        = push_bytes(static_cast<size_t>(data_bytes));
            for (uint64_t i = 0; i < data_bytes; ++i) {
                const uint8_t sign = static_cast<uint8_t>((rng.next() & 1ull) << 7);
                wired[off + i]     = static_cast<uint8_t>(sign | (0x20u + rng.below(24)));
            }
            const uint64_t aoff = push_bytes(static_cast<size_t>(aux_bytes));
            float*         rs   = reinterpret_cast<float*>(wired.data() + aoff);
            for (uint32_t i = 0; i < n; ++i) rs[i] = 0.03f + 0.02f * (0.5f * (rng.uni() + 1.0f));
            StatorTensorDesc d{};
            std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
            d.dtype        = static_cast<uint16_t>(DType::FP8_E4M3);
            d.quant_kind   = static_cast<uint16_t>(QuantKind::FP8_PerRow);
            d.ndim         = 2;
            d.shape[0]     = n;
            d.shape[1]     = k;
            d.data_offset  = off;
            d.byte_length  = data_bytes;
            d.aux_offset   = aoff;
            d.aux_bytes    = aux_bytes;
            d.scalar_scale = 1.0f;
            descs.push_back(d);
            return;
        }
        // QuantKind::NVFP4_G16
        const uint64_t data_bytes = nvfp4::Nvfp4ExpertWeights::data_bytes(1u, n, k);
        const uint64_t bs_bytes   = nvfp4::Nvfp4ExpertWeights::block_scale_bytes(1u, n, k);
        const uint64_t aux_bytes  = nvfp4::Nvfp4ExpertWeights::total_aux_bytes(1u, n, k);
        const uint64_t off        = push_bytes(static_cast<size_t>(data_bytes));
        for (uint64_t i = 0; i < data_bytes; ++i) wired[off + i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        const uint64_t aoff = push_bytes(static_cast<size_t>(aux_bytes));
        for (uint64_t i = 0; i < bs_bytes; ++i) wired[aoff + i] = static_cast<uint8_t>(0x2Cu + rng.below(16));
        const uint64_t tsoff = nvfp4::Nvfp4ExpertWeights::tensor_scale_offset(1u, n, k);
        const float    ts    = 0.04f;
        std::memcpy(wired.data() + aoff + tsoff, &ts, sizeof(float));
        StatorTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        d.dtype        = static_cast<uint16_t>(DType::FP4_E2M1_PACKED);
        d.quant_kind   = static_cast<uint16_t>(QuantKind::NVFP4_G16);
        d.group_size   = 16;
        d.ndim         = 2;
        d.shape[0]     = n;
        d.shape[1]     = k;
        d.data_offset  = off;
        d.byte_length  = data_bytes;
        d.aux_offset   = aoff;
        d.aux_bytes    = aux_bytes;
        d.scalar_scale = 1.0f;
        descs.push_back(d);
    };
    auto add_nvfp4_experts = [&](const std::string& mp, const char* suffix, uint32_t n, uint32_t k) {
        const uint64_t data_bytes = nvfp4::Nvfp4ExpertWeights::data_bytes(E, n, k);
        const uint64_t bs_bytes   = nvfp4::Nvfp4ExpertWeights::block_scale_bytes(E, n, k);
        const uint64_t aux_bytes  = nvfp4::Nvfp4ExpertWeights::total_aux_bytes(E, n, k);
        const uint64_t off        = push_bytes(static_cast<size_t>(data_bytes));
        for (uint64_t i = 0; i < data_bytes; ++i) wired[off + i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        const uint64_t aoff = push_bytes(static_cast<size_t>(aux_bytes));
        for (uint64_t i = 0; i < bs_bytes; ++i) wired[aoff + i] = static_cast<uint8_t>(0x2Cu + rng.below(16));
        const uint64_t tsoff = nvfp4::Nvfp4ExpertWeights::tensor_scale_offset(E, n, k);
        float*         ts    = reinterpret_cast<float*>(wired.data() + aoff + tsoff);
        for (uint32_t e = 0; e < E; ++e) ts[e] = 0.04f;
        StatorTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%sexperts.%s.nvfp4", mp.c_str(), suffix);
        d.dtype        = static_cast<uint16_t>(DType::FP4_E2M1_PACKED);
        d.quant_kind   = static_cast<uint16_t>(QuantKind::NVFP4_G16);
        d.group_size   = 16;
        d.ndim         = 3;
        d.shape[0]     = E;
        d.shape[1]     = n;
        d.shape[2]     = k;
        d.data_offset  = off;
        d.byte_length  = data_bytes;
        d.aux_offset   = aoff;
        d.aux_bytes    = aux_bytes;
        d.scalar_scale = 1.0f;
        descs.push_back(d);
    };
    auto add_hc = [&](const std::string& p, bool inject) {
        add_bf16(p + "hc_norm.weight", 1, W, 0, 0.05f, 0.0f);
        add_dense(p + "input_mix_weight_down.weight", Rank, W);
        add_dense(p + "input_mix_weight_up.weight", W, Rank);
        if (inject) add_bf16(p + "block_inject_weight.weight", 2, HC, W, 0.05f, 0.0f);
    };
    auto add_mlp = [&](const std::string& mp) {
        add_bf16(mp + "gate.weight", 2, E, D, 0.1f, 0.0f);
        add_dense(mp + "shared_expert.gate_proj.weight", Is, D);
        add_dense(mp + "shared_expert.up_proj.weight", Is, D);
        add_dense(mp + "shared_expert.down_proj.weight", D, Is);
        add_bf16(mp + "shared_expert_gate.weight", 1, D, 0, 0.05f, 0.0f);
        add_nvfp4_experts(mp, "gate_proj", Iff, D);
        add_nvfp4_experts(mp, "up_proj", Iff, D);
        add_nvfp4_experts(mp, "down_proj", D, Iff);
    };
    auto add_full_layer = [&](const std::string& lp) {
        add_hc(lp + "attn_hyper_connection.", true);
        add_hc(lp + "mlp_hyper_connection.", true);
        const std::string ap = lp + "self_attn.";
        add_dense(ap + "q_proj.weight", 2u * Hq * Hd, D);
        add_dense(ap + "k_proj.weight", Hk * Hd, D);
        add_dense(ap + "v_proj.weight", Hk * Hd, D);
        add_dense(ap + "o_proj.weight", D, Hq * Hd);
        add_bf16(ap + "q_norm.weight", 1, Hd, 0, 0.05f, 0.5f);
        add_bf16(ap + "k_norm.weight", 1, Hd, 0, 0.05f, 0.5f);
        add_dense(ap + "indexer.index_qk_proj.weight", QkW, D);
        add_bf16(ap + "indexer.q_layernorm.weight", 1, Qd, 0, 0.05f, 0.5f);
        add_bf16(ap + "indexer.k_layernorm.weight", 1, Qd, 0, 0.05f, 0.5f);
        add_mlp(lp + "mlp.");
    };

    add_bf16("model.language_model.embed_tokens.weight", 2, V, D, 0.25f, 0.0f);
    add_bf16("lm_head.weight", 2, V, D, 0.25f, 0.0f);
    add_hc("model.language_model.hyper_connection_mixer.", false);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        if (l == 0) {
            add_hc(lp + "attn_hyper_connection.", true);
            add_hc(lp + "mlp_hyper_connection.", true);
            const std::string gp = lp + "linear_attn.";
            add_dense(gp + "in_proj_qkv.weight", C, D);
            add_dense(gp + "in_proj_z.weight", LinV * 128u, D);
            add_bf16(gp + "in_proj_b.weight", 2, LinV, D, 0.05f, 0.0f);
            add_bf16(gp + "in_proj_a.weight", 2, LinV, D, 0.05f, 0.0f);
            add_bf16(gp + "conv1d.weight", 2, C, 4, 0.05f, 0.0f);
            add_bf16(gp + "A_log", 1, LinV, 0, 0.2f, -1.0f);
            add_bf16(gp + "dt_bias", 1, LinV, 0, 0.1f, 0.0f);
            add_bf16(gp + "norm.weight", 1, 128, 0, 0.05f, 0.5f);
            add_dense(gp + "out_proj.weight", D, LinV * 128u);
            add_mlp(lp + "mlp.");
        } else {
            add_full_layer(lp);
        }
    }
    if (include_mtp) {
        add_dense("mtp.fc_embedding.weight", D, D);
        add_dense("mtp.fc_hidden.weight", D, D);
        add_bf16("mtp.pre_fc_norm_embedding.weight", 1, D, 0, 0.05f, 0.0f);
        add_bf16("mtp.pre_fc_norm_hidden.weight", 1, W, 0, 0.05f, 0.0f);
        add_hc("mtp.hyper_connection_mixer.", false);
        add_full_layer("mtp.layers.0.");
    }

    const std::string json =
        std::string(
            R"({"schema":"stator.bundle/v2","family":"qwen4","family_config_version":1,)"
            R"("dims":{"hidden_size":128,"vocab_size":256,"num_hidden_layers":2,"hc_count":4,"hc_lowrank":64,)"
            R"("num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,)"
            R"("linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":128,)"
            R"("linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
            R"("num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":128,)"
            R"("shared_expert_intermediate_size":128,"indexer_n_heads":2,"indexer_head_dim":128,)"
            R"("indexer_kv_heads":1,"indexer_budget":16,"indexer_compress_ratio":4,)"
            R"("norm_topk_prob":true,"rms_norm_eps":1e-6,"output_gate_type":"sigmoid","tie_word_embeddings":false,)"
            R"("full_attention_interval":2,"layer_types":["linear_attention","full_attention"],)"
            R"("rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":10000000.0,"mrope_section":[11,11,10]},)"
            R"("eos_token_id":250,"bos_token_id":1,"mtp_num_hidden_layers":)") +
        (include_mtp ? "1" : "0") +
        R"(},"tokenizer":{"kind":"qwen4_tiktoken","vocab_size":256},"mtp":{"included":)" +
        (include_mtp ? "true" : "false") + R"(}})";

    StatorHeader hdr{};
    std::memcpy(hdr.magic, kStatorMagic, sizeof(hdr.magic));
    hdr.format_version   = kFormatVersionV2;
    hdr.header_size      = kHeaderBytes;
    hdr.weight_tier      = static_cast<uint8_t>(dense_quant == QuantKind::NVFP4_G16 ? 1 : 0);
    hdr.model_family     = static_cast<uint16_t>(ModelFamily::Qwen4);
    hdr.tokenizer_kind   = static_cast<uint8_t>(TokenizerKind::Qwen4Tiktoken);
    hdr.num_tensors      = static_cast<uint32_t>(descs.size());
    hdr.tensor_desc_size = kTensorDescBytes;
    hdr.table_offset     = kHeaderBytes;
    hdr.table_bytes      = descs.size() * sizeof(StatorTensorDesc);
    hdr.json_meta_offset = hdr.table_offset + hdr.table_bytes;
    hdr.json_meta_bytes  = json.size();
    hdr.data_offset      = synth_align_up(hdr.json_meta_offset + hdr.json_meta_bytes, kPageAlign);
    wired.resize(static_cast<size_t>(synth_align_up(std::max<size_t>(wired.size(), 1), kPageAlign)), 0);
    hdr.data_bytes       = wired.size();
    hdr.total_file_bytes = hdr.data_offset + hdr.data_bytes;
    for (size_t i = 0; i < 32; ++i) hdr.model_fp_blake3[i] = static_cast<uint8_t>(0x41 + ((seed + i) & 0x3Fu));

    std::vector<uint8_t> file(static_cast<size_t>(hdr.total_file_bytes), 0);
    std::memcpy(file.data(), &hdr, sizeof(hdr));
    std::memcpy(file.data() + hdr.table_offset, descs.data(), descs.size() * sizeof(StatorTensorDesc));
    std::memcpy(file.data() + hdr.json_meta_offset, json.data(), json.size());
    std::memcpy(file.data() + hdr.data_offset, wired.data(), wired.size());
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os.good()) return false;
    os.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return os.good();
}

Status open_synth_engine(const std::string& bundle, uint32_t prefill_chunk, bool prefix_cache,
                         std::unique_ptr<Qwen4Engine>* out, SpecMode spec_mode = SpecMode::Off) {
    EngineConfig cfg;
    cfg.model_path          = bundle;
    cfg.family              = ModelFamily::Qwen4;
    cfg.max_model_len       = 4096;
    cfg.max_num_seqs        = 16;
    cfg.prefill_chunk       = prefill_chunk;
    cfg.busy_chunk          = 256;
    cfg.kv_page_tokens      = 256;
    cfg.ram_cache_max_bytes = 64ULL << 20;
    cfg.enable_prefix_cache = prefix_cache;
    cfg.spec.mode           = spec_mode;
    cfg.spec.max_draft_k    = 3;
    BundleInfo info;
    Status st = peek_bundle_info(bundle, &info);
    if (!st.ok()) return st;
    st = Qwen4Engine::create(cfg, info, out);
    if (!st.ok()) return st;
    return (*out)->start();
}

std::vector<int32_t> make_prompt(uint32_t len, Rng& rng, uint32_t vocab = 256, int32_t eos = 250) {
    std::vector<int32_t> p(len);
    for (uint32_t i = 0; i < len; ++i) {
        int32_t t = static_cast<int32_t>(rng.below(vocab));
        if (t == eos) t = (t + 1) % static_cast<int32_t>(vocab);
        p[i] = t;
    }
    return p;
}

struct EngineWave {
    std::vector<std::vector<int32_t>> toks;
    std::vector<FinishReason>         frs;
    std::vector<RequestMetrics>       metrics;
    bool                              all_finished = true;
};

EngineWave run_engine_wave(Engine& e, const std::vector<std::vector<int32_t>>& prompts,
                           const std::vector<uint32_t>& max_toks) {
    EngineWave w;
    const size_t n = prompts.size();
    std::vector<std::unique_ptr<StreamCollector>> cols(n);
    for (size_t i = 0; i < n; ++i) cols[i] = std::make_unique<StreamCollector>();
    for (size_t i = 0; i < n; ++i) {
        GenerationRequest req;
        req.request_id           = 10000u + i;
        req.prompt_tokens        = prompts[i];
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens  = max_toks[i];
        req.sampling.ignore_eos  = true;
        const Status st          = e.submit(std::move(req), cols[i]->cb());
        if (!st.ok()) w.all_finished = false;
    }
    for (size_t i = 0; i < n; ++i) {
        const bool ok = cols[i]->wait_done(120);
        w.all_finished = w.all_finished && ok;
        std::lock_guard<std::mutex> lk(cols[i]->m);
        w.toks.push_back(cols[i]->toks);
        w.frs.push_back(cols[i]->fr);
        w.metrics.push_back(cols[i]->metrics);
    }
    return w;
}

bool waves_equal(const EngineWave& a, const EngineWave& b, const std::vector<uint32_t>& max_toks) {
    if (!a.all_finished || !b.all_finished || a.toks.size() != max_toks.size() || a.toks.size() != b.toks.size()) {
        return false;
    }
    for (size_t i = 0; i < a.toks.size(); ++i) {
        if (a.frs[i] != FinishReason::Length || b.frs[i] != FinishReason::Length) return false;
        if (a.toks[i].size() != max_toks[i] || a.toks[i] != b.toks[i]) return false;
    }
    return true;
}

void wait_engine_idle(Engine& e) {
    for (int i = 0; i < 200; ++i) {
        if (e.metrics_snapshot().requests_running == 0u) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool prop_v10_interleave_and_batch(const stator::prop::Config& cfg) {
    const std::string base =
        "prop_batch_longctx_synth_" + std::to_string(static_cast<unsigned long>(::getpid()));
    TempFileGuard nvfp4_guard{base + "_nvfp4.stator"};
    TempFileGuard fp8_guard{base + "_fp8.stator"};
    TempFileGuard mtp_guard{base + "_nvfp4_mtp.stator"};
    if (!write_synth_qwen4_bundle(nvfp4_guard.path, QuantKind::NVFP4_G16, 0xA11CE001ULL) ||
        !write_synth_qwen4_bundle(fp8_guard.path, QuantKind::FP8_PerRow, 0xA11CE002ULL) ||
        !write_synth_qwen4_bundle(mtp_guard.path, QuantKind::NVFP4_G16, 0xA11CE003ULL, /*include_mtp=*/true)) {
        std::fprintf(stderr, "FAIL: could not write synthetic Qwen4 v2 bundles\n");
        return false;
    }

    bool all_ok = true;
    auto check_cond = [&](bool cond, const char* msg) {
        if (cond) {
            std::printf("[PASS] %s\n", msg);
        } else {
            std::printf("[FAIL] %s\n", msg);
            all_ok = false;
        }
    };

    // ---- 1. kMaxPassRows=4096 defaults & engine parity vs STATOR_NO_V16_CHUNK4096 / STATOR_NO_V10_CHUNK2048 -----
    {
        BundleInfo info;
        const Status ps = peek_bundle_info(nvfp4_guard.path, &info);
        const ModelBackend* bk = ModelRegistry::find(ModelFamily::Qwen4);
        ModelDefaults d_on{}, d_2k{}, d_off{};
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", nullptr);
            if (ps.ok() && bk != nullptr) (void)bk->defaults(info, &d_on);
        }
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", "1");
            if (ps.ok() && bk != nullptr) (void)bk->defaults(info, &d_2k);
        }
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", "1");
            if (ps.ok() && bk != nullptr) (void)bk->defaults(info, &d_off);
        }
        check_cond(d_on.default_prefill_chunk == 4096u && d_2k.default_prefill_chunk == 2048u &&
                       d_off.default_prefill_chunk == 1024u,
                   "v1.6 defaults: default_prefill_chunk == 4096 (no-4k == 2048, no-2k == 1024)");

        Rng rng(0xBADC0FFEULL);
        const std::vector<std::vector<int32_t>> p_chunk = {
            make_prompt(1100, rng),
            make_prompt(2100, rng),
            make_prompt(300, rng),
            make_prompt(65, rng),
        };
        const std::vector<uint32_t> mt_c1 = {16};
        const std::vector<uint32_t> mt_c4 = {16, 16, 16, 16};
        EngineWave w4096_1, w2048_1, w2048_4, w1024_1, w1024_4;
        uint32_t   pr_4k = 0, pr_on = 0, pr_off = 0;
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", nullptr);
            std::unique_ptr<Qwen4Engine> e;
            const Status st = open_synth_engine(nvfp4_guard.path, 4096, false, &e);
            if (st.ok() && e) {
                pr_4k   = e->memory_report().pass_rows;
                w4096_1 = run_engine_wave(*e, {p_chunk[1]}, mt_c1);
                e->stop();
            }
        }
        {
            EnvGuard g("STATOR_NO_V10_CHUNK2048", nullptr);
            std::unique_ptr<Qwen4Engine> e;
            const Status st = open_synth_engine(nvfp4_guard.path, 2048, false, &e);
            if (st.ok() && e) {
                pr_on   = e->memory_report().pass_rows;
                w2048_1 = run_engine_wave(*e, {p_chunk[1]}, mt_c1);
                w2048_4 = run_engine_wave(*e, p_chunk, mt_c4);
                e->stop();
            }
        }
        {
            EnvGuard g("STATOR_NO_V10_CHUNK2048", "1");
            std::unique_ptr<Qwen4Engine> e;
            const Status st = open_synth_engine(nvfp4_guard.path, 2048, false, &e);
            if (st.ok() && e) {
                pr_off  = e->memory_report().pass_rows;
                w1024_1 = run_engine_wave(*e, {p_chunk[1]}, mt_c1);
                w1024_4 = run_engine_wave(*e, p_chunk, mt_c4);
                e->stop();
            }
        }
        check_cond(pr_4k == 4096u && pr_on == 2048u && pr_off == 1024u,
                   "v1.6 chunk4096: engine pass_rows == 4096 vs STATOR_NO_V16_CHUNK4096=1 -> 2048 vs V10 -> 1024");
        check_cond(waves_equal(w4096_1, w2048_1, mt_c1) && waves_equal(w2048_1, w1024_1, mt_c1) &&
                       waves_equal(w2048_4, w1024_4, mt_c4),
                   "v1.6 chunk4096: T=0 token parity across 4096 / 2048 / 1024");
    }

    // ---- 2. Interleaved prefill-decode parity (c = 1, 2, 4, 8), cancellation safety, prefix cache & batch multi ----
    {
        std::unique_ptr<Qwen4Engine> eng;
        const Status st = open_synth_engine(nvfp4_guard.path, 2048, true, &eng);
        check_cond(st.ok() && eng != nullptr, "v1.0 open NVFP4 synth Qwen4Engine");
        if (st.ok() && eng) {
            // 2a. c = 1, 2, 4, 8 interleaved (STATOR_V10_INTERLEAVE=1) parity vs default FIFO
            const uint32_t n_trials = std::max<uint32_t>(4u, std::min<uint32_t>(cfg.trials, 12u));
            const uint32_t cs[4]    = {1u, 2u, 4u, 8u};
            bool           il_ok    = true;
            for (uint32_t t = 0; t < n_trials && il_ok; ++t) {
                Rng            rng(cfg.seed ^ (0x9E3779B97F4A7C15ULL * (t + 1u)));
                const uint32_t c = cs[t % 4u];
                static constexpr uint32_t kLens[] = {17, 64, 65, 193, 320, 600, 1100};
                std::vector<std::vector<int32_t>> ps(c);
                std::vector<uint32_t>             mts(c, 16u);
                for (uint32_t i = 0; i < c; ++i) {
                    const uint32_t len = (i == 0 && c >= 2) ? 1100u : kLens[rng.below(7)];
                    ps[i]              = make_prompt(len, rng);
                }
                EngineWave w_on, w_off;
                {
                    wait_engine_idle(*eng);
                    EnvGuard g("STATOR_V10_INTERLEAVE", "1");
                    w_on = run_engine_wave(*eng, ps, mts);
                }
                {
                    wait_engine_idle(*eng);
                    EnvGuard g("STATOR_V10_INTERLEAVE", nullptr);
                    w_off = run_engine_wave(*eng, ps, mts);
                }
                if (!waves_equal(w_on, w_off, mts)) il_ok = false;
            }
            check_cond(il_ok, "v1.0 interleave: T=0 token parity across c=1,2,4,8 vs default FIFO");

            // 2b. Mid-prefill cancellation safety (prefix_cache=false so kv_pages_used must return to 0)
            {
                std::unique_ptr<Qwen4Engine> eng_nopc;
                const Status nst = open_synth_engine(nvfp4_guard.path, 2048, false, &eng_nopc);
                bool cancel_ok = nst.ok() && eng_nopc != nullptr;
                if (cancel_ok) {
                    EnvGuard g("STATOR_V10_INTERLEAVE", "1");
                    Rng      rng(0xCA11CE11ULL);
                    const auto p_short0 = make_prompt(33, rng);
                    const auto p_long1  = make_prompt(1200, rng);
                    const auto p_long2  = make_prompt(1200, rng);
                    const auto p_short3 = make_prompt(193, rng);

                    const EngineWave ref_w = run_engine_wave(*eng_nopc, {p_short0, p_short3}, {16u, 16u});
                    auto c1 = std::make_shared<std::atomic<bool>>(false);
                    auto c2 = std::make_shared<std::atomic<bool>>(false);
                    StreamCollector col0, col1, col2, col3;

                    auto submit_one = [&](uint64_t id, const std::vector<int32_t>& p, uint32_t mt,
                                          std::shared_ptr<std::atomic<bool>> cf, StreamCollector& col) {
                        GenerationRequest req;
                        req.request_id           = id;
                        req.prompt_tokens        = p;
                        req.sampling.temperature = 0.0f;
                        req.sampling.max_tokens  = mt;
                        req.sampling.ignore_eos  = true;
                        req.cancel_flag          = std::move(cf);
                        return eng_nopc->submit(std::move(req), col.cb()).ok();
                    };
                    bool sub_ok = true;
                    sub_ok = sub_ok && submit_one(20001, p_short0, 16, nullptr, col0);
                    sub_ok = sub_ok && submit_one(20002, p_long1, 16, c1, col1);
                    sub_ok = sub_ok && submit_one(20003, p_long2, 16, c2, col2);
                    sub_ok = sub_ok && submit_one(20004, p_short3, 16, nullptr, col3);
                    // Wait until short request 0 emits token 0, then cancel long requests 1 & 2 mid-prefill/queued.
                    (void)col0.wait_tokens(1, 30);
                    c1->store(true, std::memory_order_relaxed);
                    c2->store(true, std::memory_order_relaxed);
                    const bool done_ok =
                        col0.wait_done(60) && col1.wait_done(60) && col2.wait_done(60) && col3.wait_done(60);
                    wait_engine_idle(*eng_nopc);
                    const PrometheusSnapshot snap = eng_nopc->metrics_snapshot();
                    cancel_ok = sub_ok && done_ok && col0.fr == FinishReason::Length &&
                                col3.fr == FinishReason::Length && col0.toks == ref_w.toks[0] &&
                                col3.toks == ref_w.toks[1] &&
                                (col1.fr == FinishReason::Cancelled || col1.fr == FinishReason::Length) &&
                                (col2.fr == FinishReason::Cancelled || col2.fr == FinishReason::Length) &&
                                snap.requests_running == 0u && snap.kv_pages_used == 0u;
                    eng_nopc->stop();
                }
                check_cond(cancel_ok, "v1.0 interleave: mid-prefill cancellation releases slots/KV & keeps survivors exact");
            }

            // 2c. Prefix-cache reuse parity (both pre-warmed and cold concurrent burst)
            {
                Rng  rng(0xBEEFCAFEULL);
                auto shared_pref = make_prompt(256, rng);
                auto p0          = shared_pref;
                auto p1          = shared_pref;
                // Keep s0 < 64 so floor64(256 + |s0|) == 256 and warming with p0 captures a leaf snapshot at 256.
                auto s0          = make_prompt(23, rng);
                auto s1          = make_prompt(140, rng);
                p0.insert(p0.end(), s0.begin(), s0.end());
                p1.insert(p1.end(), s1.begin(), s1.end());
                auto p2 = make_prompt(300, rng);
                auto p3 = make_prompt(95, rng);

                // Warm prefix cache with p0 (captures snapshot at floor64(323) = 320, covering 256).
                const EngineWave warm = run_engine_wave(*eng, {p0}, {8u});
                const std::vector<std::vector<int32_t>> batch = {p0, p1, p2, p3};
                const std::vector<uint32_t>             mts   = {16u, 16u, 16u, 16u};
                EngineWave w_on, w_off;
                {
                    wait_engine_idle(*eng);
                    EnvGuard g("STATOR_V10_INTERLEAVE", "1");
                    w_on = run_engine_wave(*eng, batch, mts);
                }
                {
                    wait_engine_idle(*eng);
                    EnvGuard g("STATOR_V10_INTERLEAVE", nullptr);
                    w_off = run_engine_wave(*eng, batch, mts);
                }
                const bool cache_hit_ok = warm.all_finished && w_on.metrics[0].cached_tokens >= 256u &&
                                          w_on.metrics[1].cached_tokens >= 256u;
                check_cond(cache_hit_ok && waves_equal(w_on, w_off, mts),
                           "v1.0 interleave: prefix-cache reuse hits >= 256 & matches STATOR_NO_V10_INTERLEAVE=1");

                // Cold simultaneous c=4 burst sharing a 512-token prefix: FCFS + deferred acquire/lookup captures
                // snapshot on req 0 while active slots < 4 so reqs 1..3 hit the cache in the same burst.
                std::unique_ptr<Qwen4Engine> eng_burst;
                const Status bst = open_synth_engine(nvfp4_guard.path, 2048, true, &eng_burst);
                bool burst_ok = bst.ok() && eng_burst != nullptr;
                if (burst_ok) {
                    auto burst_pref = make_prompt(512, rng);
                    std::vector<std::vector<int32_t>> bp(4, burst_pref);
                    for (uint32_t i = 0; i < 4u; ++i) {
                        auto suf = make_prompt(24u + i * 13u, rng);
                        bp[i].insert(bp[i].end(), suf.begin(), suf.end());
                    }
                    EngineWave bw_on, bw_off;
                    {
                        EnvGuard g("STATOR_V10_INTERLEAVE", "1");
                        bw_on = run_engine_wave(*eng_burst, bp, mts);
                    }
                    {
                        wait_engine_idle(*eng_burst);
                        EnvGuard g("STATOR_V10_INTERLEAVE", nullptr);
                        bw_off = run_engine_wave(*eng_burst, bp, mts);
                    }
                    const bool hits = bw_on.metrics[0].cached_tokens == 0u &&
                                      bw_on.metrics[1].cached_tokens >= 512u &&
                                      bw_on.metrics[2].cached_tokens >= 512u &&
                                      bw_on.metrics[3].cached_tokens >= 512u;
                    burst_ok = hits && waves_equal(bw_on, bw_off, mts);
                    eng_burst->stop();
                }
                check_cond(burst_ok, "v1.0 interleave: cold c=4 burst hits req 0's 512-tok snapshot & matches rollback");
            }

            // 2d. decode_batch sibling NVFP4 multi-GEMV parity vs STATOR_NO_V10_BATCH_MULTI=1 (c = 2, 4, 8, 16)
            {
                bool multi_nvfp4_ok = true;
                for (uint32_t c : {2u, 4u, 8u, 16u}) {
                    Rng rng(0x51B11700ULL + c);
                    std::vector<std::vector<int32_t>> ps(c);
                    std::vector<uint32_t>             mts(c, 12u);
                    for (uint32_t i = 0; i < c; ++i) ps[i] = make_prompt(16u + (i * 7u) % 48u, rng);
                    EngineWave w_on, w_off, w_re;
                    {
                        wait_engine_idle(*eng);
                        EnvGuard g("STATOR_NO_V10_BATCH_MULTI", nullptr);
                        w_on = run_engine_wave(*eng, ps, mts);
                    }
                    {
                        wait_engine_idle(*eng);
                        EnvGuard g("STATOR_NO_V10_BATCH_MULTI", "1");
                        w_off = run_engine_wave(*eng, ps, mts);
                    }
                    {
                        wait_engine_idle(*eng);
                        EnvGuard g("STATOR_NO_V10_BATCH_MULTI", nullptr);
                        w_re = run_engine_wave(*eng, ps, mts);
                    }
                    if (!waves_equal(w_on, w_off, mts) || !waves_equal(w_on, w_re, mts)) {
                        multi_nvfp4_ok = false;
                    }
                }
                check_cond(multi_nvfp4_ok,
                           "v1.0 batch_multi (NVFP4 c=2,4,8,16): T=0 parity vs STATOR_NO_V10_BATCH_MULTI=1 + graph toggle");
            }
            eng->stop();
        }
    }

    // ---- 3. decode_batch sibling FP8_PerRow prequantize parity (bucket = 16, c = 16) -------------------------------
    {
        std::unique_ptr<Qwen4Engine> eng_fp8;
        const Status st = open_synth_engine(fp8_guard.path, 2048, false, &eng_fp8);
        check_cond(st.ok() && eng_fp8 != nullptr, "v1.0 open FP8_PerRow synth Qwen4Engine");
        if (st.ok() && eng_fp8) {
            Rng rng(0xF98B47C4ULL);
            std::vector<std::vector<int32_t>> ps(16);
            std::vector<uint32_t>             mts(16, 12u);
            for (uint32_t i = 0; i < 16u; ++i) ps[i] = make_prompt(16u + (i * 5u) % 32u, rng);
            EngineWave w_on, w_off;
            {
                EnvGuard g("STATOR_NO_V10_BATCH_MULTI", nullptr);
                w_on = run_engine_wave(*eng_fp8, ps, mts);
            }
            {
                wait_engine_idle(*eng_fp8);
                EnvGuard g("STATOR_NO_V10_BATCH_MULTI", "1");
                w_off = run_engine_wave(*eng_fp8, ps, mts);
            }
            check_cond(waves_equal(w_on, w_off, mts),
                       "v1.0 batch_multi (FP8_PerRow c=16 prequantized_x): T=0 parity vs STATOR_NO_V10_BATCH_MULTI=1");
            eng_fp8->stop();
        }
    }

    // ---- 4. MTP + interleaved chunked prefill-decode parity (SpecMode::Mtp, AsyncCommit + chunk boundary) ---------
    {
        std::unique_ptr<Qwen4Engine> eng_mtp;
        // prefix_cache=false ensures p_long (1100 tokens) always executes multi-chunk (256-row) prefill while req0
        // is actively running MTP spec_step + AsyncCommit.
        const Status st = open_synth_engine(mtp_guard.path, 2048, false, &eng_mtp, SpecMode::Mtp);
        check_cond(st.ok() && eng_mtp != nullptr, "v1.0 open MTP synth Qwen4Engine");
        if (st.ok() && eng_mtp) {
            Rng rng(0x47504970ULL);
            const auto p_short = make_prompt(33, rng);
            const auto p_long  = make_prompt(1100, rng);
            const std::vector<uint32_t> mts_2 = {24u, 16u};

            // Reference with default FIFO (interleave off)
            EngineWave w_ref_1, w_ref_2;
            {
                EnvGuard g("STATOR_V10_INTERLEAVE", nullptr);
                w_ref_1 = run_engine_wave(*eng_mtp, {p_short}, {24u});
                w_ref_2 = run_engine_wave(*eng_mtp, {p_short, p_long}, mts_2);
            }

            // Interleaved ON: staggered c=2 (MTP spec_step + AsyncCommit running on req0 when req1 prefills 1100
            // tokens in 256-row chunks) + simultaneous c=2 + follow-up c=1 (mtp_opt.reset() check).
            bool mtp_ok = w_ref_1.all_finished && w_ref_2.all_finished && w_ref_1.metrics[0].spec_proposed > 0u;
            {
                wait_engine_idle(*eng_mtp);
                EnvGuard g("STATOR_V10_INTERLEAVE", "1");
                StreamCollector col0, col1;
                GenerationRequest r0, r1;
                r0.request_id = 30001; r0.prompt_tokens = p_short;
                r0.sampling.temperature = 0.0f; r0.sampling.max_tokens = 24u; r0.sampling.ignore_eos = true;
                r1.request_id = 30002; r1.prompt_tokens = p_long;
                r1.sampling.temperature = 0.0f; r1.sampling.max_tokens = 16u; r1.sampling.ignore_eos = true;
                bool sub = eng_mtp->submit(std::move(r0), col0.cb()).ok();
                (void)col0.wait_tokens(3, 30);
                sub = sub && eng_mtp->submit(std::move(r1), col1.cb()).ok();
                const bool done = col0.wait_done(120) && col1.wait_done(120);
                mtp_ok = mtp_ok && sub && done && col0.fr == FinishReason::Length &&
                         col1.fr == FinishReason::Length && col0.toks == w_ref_1.toks[0] &&
                         col1.toks == w_ref_2.toks[1];

                const EngineWave w_sim   = run_engine_wave(*eng_mtp, {p_short, p_long}, mts_2);
                const EngineWave w_after = run_engine_wave(*eng_mtp, {p_short}, {24u});
                mtp_ok = mtp_ok && waves_equal(w_sim, w_ref_2, mts_2) && waves_equal(w_after, w_ref_1, {24u}) &&
                         w_after.metrics[0].spec_proposed > 0u;
            }
            check_cond(mtp_ok,
                       "v1.0 interleave + SpecMode::Mtp (staggered AsyncCommit + c=2 + follow-up c=1): T=0 parity");
            eng_mtp->stop();
        }
    }
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// P17 (v0.17): bucket-16 batch kernels vs their rollbacks / 1-row references (all comparisons BITWISE)
//   P17a HeadScreen B=16 (STATOR_NO_V17_HS_B16 unset vs =1): approx / out_token / out_logit for active_count 9..16 (eager
//        + graph replays that change active_count under a frozen capture), adversarial ties + subnormals.
//   P17c localSizeBytes == 0 (spill-free) for the v0.17 kernels via the test-only hooks.
// ---------------------------------------------------------------------------------------------------------------------
uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

struct HsB16In {
    uint32_t V, D;
    uint64_t seed;
};

struct HsB16Res {
    uint32_t              A = 0;
    int32_t               tok[kMaxBatchDecode]   = {};
    uint32_t              logit[kMaxBatchDecode] = {}; // bits
    std::vector<uint32_t> approx;                      // [A, V] bits
};

bool prop_v17_headscreen_b16(CudaDevice& dev, const stator::prop::Config& cfg) {
    auto gen = [](stator::prop::Rng& r) {
        static constexpr uint32_t kV[] = {4099u, 6001u, 8205u};
        static constexpr uint32_t kD[] = {256u, 512u, 2048u};
        HsB16In                   in;
        in.V    = kV[r.below(3)];
        in.D    = kD[r.below(3)];
        in.seed = r.next_u64();
        return in;
    };
    auto show = [](const HsB16In& in) {
        return "V=" + std::to_string(in.V) + " D=" + std::to_string(in.D) + " seed=" + stator::prop::hex64(in.seed);
    };
    static uint32_t trial_ctr = 0; // unique GraphKey per trial
    auto prop = [&](const HsB16In& in, std::string* why) {
        constexpr uint32_t          kB = kMaxBatchDecode; // 16
        const uint32_t              V = in.V, D = in.D;
        Rng                         rng(in.seed);
        std::unique_ptr<CudaStream> sp;
        if (!CudaStream::create(dev, &sp).ok()) { *why = "stream create"; return false; }
        CudaStream& s    = *sp;
        Buf         bw   = alloc(dev, uint64_t(V) * D * 2u);
        Buf         bx   = alloc(dev, uint64_t(kB) * D * 2u);
        Buf         ot   = alloc(dev, 4);
        Buf         ol   = alloc(dev, 4);
        Buf         obt  = alloc(dev, uint64_t(kB) * 4u);
        Buf         ctrl = alloc(dev, sizeof(Qw4BatchCtrl));

        // Weights: random normal rows + adversarial rows (exact duplicates = exact ties, subnormal-heavy rows).
        uint16_t* w = bw.as<uint16_t>();
        fill_bf16(w, size_t(V) * D, rng, 1.0f);
        auto sub = [&](uint16_t* row, uint32_t pct) {
            for (uint32_t d = 0; d < D; ++d) {
                if (rng.below(100) < pct) row[d] = static_cast<uint16_t>((rng.below(2) << 15) | (1u + rng.below(127)));
            }
        };
        const uint32_t dup_src = rng.below(V);
        const uint32_t dups[]  = {V - 1u, V / 2u, 17u, 5u, 3u};
        for (uint32_t j = 0; j < 40u; ++j) sub(w + size_t(rng.below(V)) * D, 60u + rng.below(41));
        for (uint32_t id : dups) {
            if (id != dup_src) std::memcpy(w + size_t(id) * D, w + size_t(dup_src) * D, size_t(D) * 2u);
        }

        // x per slot: 0 random, 1 == tie row (duplicates win, lowest id), 2 subnormal mix, 3 all zero (every logit 0),
        // 4 sparse-normal + subnormal.
        auto make_x = [&]() {
            for (uint32_t b = 0; b < kB; ++b) {
                uint16_t*      x = bx.as<uint16_t>() + size_t(b) * D;
                const uint32_t kind = rng.below(5);
                if (kind == 0) {
                    fill_bf16(x, D, rng, 2.0f);
                } else if (kind == 1) {
                    std::memcpy(x, w + size_t(dup_src) * D, size_t(D) * 2u);
                } else if (kind == 2) {
                    fill_bf16(x, D, rng, 1.0f);
                    sub(x, 80u);
                } else if (kind == 3) {
                    std::memset(x, 0, size_t(D) * 2u);
                } else {
                    std::memset(x, 0, size_t(D) * 2u);
                    for (uint32_t d = 0; d < D; ++d) if (rng.below(8) == 0) x[d] = f2bf(rng.uni());
                    sub(x, 50u);
                }
            }
        };
        make_x();

        HeadScreenState st;
        Status          r = head_screen_build(dev, s, bw.view(), V, D, &st);
        if (r.ok()) r = head_screen_build_draft_nvfp4(dev, s, bw.view(), V, D, &st);
        if (!r.ok()) { *why = "harness build: " + r.message; return false; }

        const Qw4BatchCtrl* d_ctrl = ctrl.view().dev_ptr<const Qw4BatchCtrl>();
        auto set_active = [&](uint32_t A) {
            std::memset(ctrl.host(), 0, sizeof(Qw4BatchCtrl));
            ctrl.as<Qw4BatchCtrl>()->active_count = A;
        };
        constexpr int32_t kCanary = 0x5A5A5A5A;
        auto read_res = [&](uint32_t A, HsB16Res* out) -> Status {
            out->A = A;
            std::vector<Qw4HeadScreenWork> wk(A);
            const uint64_t                 wb = uint64_t(A) * sizeof(Qw4HeadScreenWork);
            TRY_ST(s.copy_d2h_async(wk.data(), st.batch_work.view(0, wb), wb));
            out->approx.assign(size_t(A) * V, 0u);
            TRY_ST(s.copy_d2h_async(out->approx.data(), st.batch_approx.view(0, uint64_t(A) * V * 4u), uint64_t(A) * V * 4u));
            TRY_ST(s.synchronize());
            for (uint32_t b = 0; b < A; ++b) {
                out->tok[b]   = obt.as<int32_t>()[b];
                out->logit[b] = f32_bits(wk[b].out_logit);
            }
            return Status::Ok();
        };
        auto reset_out = [&]() { for (uint32_t b = 0; b < kB; ++b) obt.as<int32_t>()[b] = kCanary; };
        auto run_eager = [&](uint32_t A, HsB16Res* out) -> Status {
            set_active(A);
            reset_out();
            TRY_ST(qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), kB, obt.view()));
            TRY_ST(s.synchronize());
            return read_res(A, out);
        };
        auto cmp = [&](const HsB16Res& a, const HsB16Res& b, const char* tag, std::string* w2) -> bool {
            for (uint32_t i = 0; i < a.A; ++i) {
                if (a.tok[i] != b.tok[i] || a.logit[i] != b.logit[i]) {
                    *w2 = std::string(tag) + ": A=" + std::to_string(a.A) + " slot " + std::to_string(i) + " token " +
                          std::to_string(a.tok[i]) + " vs " + std::to_string(b.tok[i]) + " logit bits " +
                          (a.logit[i] == b.logit[i] ? "equal" : "differ");
                    return false;
                }
            }
            if (a.approx != b.approx) {
                size_t j = 0;
                while (j < a.approx.size() && a.approx[j] == b.approx[j]) ++j;
                *w2 = std::string(tag) + ": A=" + std::to_string(a.A) + " approx bits differ at row " +
                      std::to_string(j / V) + " col " + std::to_string(j % V);
                return false;
            }
            return true;
        };
        auto canaries_ok = [&](uint32_t A) {
            for (uint32_t b = A; b < kB; ++b) if (obt.as<int32_t>()[b] != kCanary) return false;
            return true;
        };
        // Single-row exact HeadScreen (lossless top-1 reference for token / logit).
        auto single = [&](uint32_t b, int32_t* tok, uint32_t* lg) -> Status {
            TRY_ST(qw4_head_screen_candidates(s, st, bw.view(), bx.view(uint64_t(b) * D * 2u, uint64_t(D) * 2u), ot.view(),
                                              ol.view()));
            TRY_ST(s.synchronize());
            *tok = *ot.as<int32_t>();
            *lg  = f32_bits(*ol.as<float>());
            return Status::Ok();
        };

        // ---- eager: ON vs OFF for active_count 9..16 ----
        for (uint32_t A : {16u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 12u}) {
            HsB16Res on, off;
            { EnvGuard g("STATOR_NO_V17_HS_B16", nullptr); r = run_eager(A, &on); }
            if (!r.ok()) { *why = "eager ON: " + r.message; return false; }
            if (!canaries_ok(A)) { *why = "ON wrote out_tokens[b >= active_count], A=" + std::to_string(A); return false; }
            { EnvGuard g("STATOR_NO_V17_HS_B16", "1"); r = run_eager(A, &off); }
            if (!r.ok()) { *why = "eager OFF: " + r.message; return false; }
            if (!canaries_ok(A)) { *why = "OFF wrote out_tokens[b >= active_count], A=" + std::to_string(A); return false; }
            if (!cmp(on, off, "eager ON vs OFF", why)) return false;
            for (uint32_t b = 0; b < A; b += 3u) { // spot-check vs the single-row lossless pipeline
                int32_t  t1 = 0;
                uint32_t l1 = 0;
                r           = single(b, &t1, &l1);
                if (!r.ok()) { *why = "single: " + r.message; return false; }
                if (t1 != on.tok[b] || l1 != on.logit[b]) {
                    *why = "ON != single-row HeadScreen, A=" + std::to_string(A) + " slot " + std::to_string(b);
                    return false;
                }
            }
            if (A == 12u) make_x(); // the second A=12 runs on fresh activations
        }

        // ---- graph: capture ONCE at active_count = 16 (env frozen at record time), replay with changing active_count ----
        GraphKey kon{}, koff{};
        kon.step_kind = koff.step_kind = 2u;
        kon.batch_bucket = koff.batch_bucket = 16u;
        kon.spec_mode = koff.spec_mode = 0x17u;
        kon.rows = koff.rows = static_cast<uint16_t>(1u + (trial_ctr++ & 0x7FFu));
        kon.flags            = 1u;
        koff.flags           = 2u;
        auto record = [&]() -> Status { return qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), kB, obt.view()); };
        set_active(16u);
        reset_out();
        { EnvGuard g("STATOR_NO_V17_HS_B16", nullptr); r = s.capture_and_launch(kon, record); }
        if (r.ok()) r = s.synchronize();
        if (r.ok()) {
            reset_out();
            EnvGuard g("STATOR_NO_V17_HS_B16", "1");
            r = s.capture_and_launch(koff, record);
        }
        if (r.ok()) r = s.synchronize();
        if (!r.ok()) { *why = "graph capture: " + r.message; return false; }
        static constexpr uint32_t kSeq[] = {16, 9, 13, 16, 10, 15, 11, 12, 14, 9, 16};
        for (uint32_t A : kSeq) {
            make_x();
            HsB16Res ref, gon, goff;
            { EnvGuard g("STATOR_NO_V17_HS_B16", "1"); r = run_eager(A, &ref); }
            if (!r.ok()) { *why = "graph ref: " + r.message; return false; }
            set_active(A);
            reset_out();
            r = s.launch_graph(kon);
            if (r.ok()) r = s.synchronize();
            if (r.ok()) r = read_res(A, &gon);
            if (!r.ok()) { *why = "graph ON replay: " + r.message; return false; }
            if (!canaries_ok(A)) { *why = "graph ON replay wrote past active_count, A=" + std::to_string(A); return false; }
            set_active(A);
            reset_out();
            r = s.launch_graph(koff);
            if (r.ok()) r = s.synchronize();
            if (r.ok()) r = read_res(A, &goff);
            if (!r.ok()) { *why = "graph OFF replay: " + r.message; return false; }
            if (!cmp(gon, ref, "graph-ON replay vs eager OFF", why)) return false;
            if (!cmp(goff, ref, "graph-OFF replay vs eager OFF", why)) return false;
        }
        if (!bw.guards_ok() || !bx.guards_ok() || !obt.guards_ok()) { *why = "guard band corrupted"; return false; }
        return true;
    };
    stator::prop::Config c = cfg;
    c.trials               = std::min<uint32_t>(std::max<uint32_t>(cfg.trials / 8u, 3u), 8u);
    return stator::prop::check<HsB16In>(
        "P17 HeadScreen B=16 (STATOR_NO_V17_HS_B16 off/on): approx + top-1 bitwise, active_count 9..16, graph replays, "
        "ties + subnormals",
        c, gen, prop, show);
}

bool prop_v17_local_bytes() {
    uint32_t lb = 0xFFFFFFFFu, regs = 0, mt = 0;
    Status   r  = head_screen_v17_b16_attrs_for_test(&lb, &regs, &mt);
    bool     ok = true;
    if (!r.ok()) {
        std::printf("  FAIL head_screen_v17_b16_attrs_for_test: %s\n", r.message.c_str());
        ok = false;
    } else {
        std::printf("  HeadScreen b16_v17: localSizeBytes=%u numRegs=%u maxThreads=%u\n", lb, regs, mt);
        if (lb != 0u) { std::printf("  FAIL HeadScreen b16_v17 localSizeBytes=%u (expected 0)\n", lb); ok = false; }
        if (mt == 0u) { std::printf("  FAIL maxThreadsPerBlock == 0\n"); ok = false; }
    }
    std::printf("%s P17 localSizeBytes == 0 (spill-free v0.17 kernels)\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// P18 (v0.18): lossless 2-bit coarse HeadScreen pre-screen vs its rollback (STATOR_NO_V18_HEAD_2BIT=1) and the
// full-vocabulary exact oracle (STATOR_NO_V02_HEAD_SCREEN=1: every row through the same exact reduction, so token AND
// logit must match BITWISE).
//   P18a static: build eligibility (V >= kHs2MinVocab, D % 64 == 0), device footprint == head_screen_2bit_bytes and
//        < 200 MB at the Qwen4 lm_head shape, localSizeBytes == 0 for every v0.18 kernel instantiation.
//   P18b live env matrix: unset / "0" / "" keep v0.18 on; "1" / "00" / "yes" disable it (re-read per launcher call).
//   P18c R = 1 (qw4_head_screen_candidates) and batched buckets 1..4 (R = 2..4 verify, every active_count) + bucket 8
//        (control: never v0.18). Ties (duplicate rows => lowest id), subnormal weights / activations, all-zero rows,
//        all-zero x (every row survives => list overflow => full-scan branch), huge x (exact logits overflow, ||x||
//        non-finite => full exact fallback). Path evidence from the survivor list, poisoned with a sentinel before every
//        launch: ON writes a count (peaked x => 0 < count <= cap, zero x => count > cap); rollback / oracle / bucket 8
//        never touch it. Tier-1 approx: survivors bitwise == rollback, pruned rows exactly -FLT_MAX, #survivors == count.
//   P18d CUDA graphs: ON / OFF captured once (env frozen at record time) and replayed under the OPPOSITE env value
//        with changing active_count and alternating peaked / zero / mixed x (a stale survivor count would be caught).
//   Canaries past active_count and 256 B guard bands on every harness buffer.
// ---------------------------------------------------------------------------------------------------------------------
constexpr const char* kEnvV18     = "STATOR_NO_V18_HEAD_2BIT";
constexpr uint32_t    kHs2Sentinel = 0xDEADBEEFu;
constexpr uint32_t    kNegFltMax   = 0xFF7FFFFFu; // -FLT_MAX: the pruned-row approx written by the v0.18 select pass

float bf2f_host(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool prop_v18_static(CudaDevice& dev) {
    bool ok   = true;
    auto fail = [&](const std::string& m) {
        std::printf("  FAIL %s\n", m.c_str());
        ok = false;
    };
    const uint64_t qwen_bytes = head_screen_2bit_bytes(248320u, 2048u);
    std::printf("  v0.18 2-bit screen footprint at V=248320 D=2048: %.2f MB (cap %u survivors)\n",
                double(qwen_bytes) / 1.0e6, head_screen_2bit_cap(248320u));
    if (!(qwen_bytes < 200ull * 1000ull * 1000ull)) fail("2-bit footprint >= 200 MB");

    uint32_t lb = 0xFFFFFFFFu, regs = 0u;
    Status   r  = head_screen_v18_2bit_attrs_for_test(&lb, &regs);
    if (!r.ok()) {
        fail("head_screen_v18_2bit_attrs_for_test: " + r.message);
    } else {
        std::printf("  HeadScreen v18 kernels: max localSizeBytes=%u max numRegs=%u\n", lb, regs);
        if (lb != 0u) fail("v0.18 kernel localSizeBytes=" + std::to_string(lb) + " (expected 0)");
        if (regs == 0u || regs > 255u) fail("v0.18 kernel numRegs=" + std::to_string(regs));
    }

    std::unique_ptr<CudaStream> sp;
    if (!CudaStream::create(dev, &sp).ok()) {
        fail("stream create");
    } else {
        struct Shape {
            uint32_t V, D;
            bool     expect;
        };
        static constexpr Shape kShapes[] = {
            {4099u, 256u, false}, {16383u, 256u, false}, {16384u, 96u, false}, {16384u, 256u, true}, {20483u, 2048u, true}};
        for (const Shape& sh : kShapes) {
            const std::string tag = "V=" + std::to_string(sh.V) + " D=" + std::to_string(sh.D);
            Buf               bw  = alloc(dev, uint64_t(sh.V) * sh.D * 2u);
            Rng               rng(0x18000000ull + sh.V * 31ull + sh.D);
            fill_bf16(bw.as<uint16_t>(), size_t(sh.V) * sh.D, rng, 1.0f);
            HeadScreenState st;
            r = head_screen_build(dev, *sp, bw.view(), sh.V, sh.D, &st);
            if (!r.ok()) {
                fail(tag + " head_screen_build: " + r.message);
                continue;
            }
            if (st.hs2_valid() != sh.expect) fail(tag + " hs2_valid() != expected eligibility");
            if (sh.expect && st.hs2_valid()) {
                const uint64_t got  = st.hs2_q.size + st.hs2_sb.size + st.hs2_s_row.size + st.hs2_coeff4.size +
                                     st.hs2_list.size + st.hs2_list_batch.size;
                const uint64_t want = head_screen_2bit_bytes(sh.V, sh.D);
                if (got < want || got > want + 6u * 256u) {
                    fail(tag + " 2-bit buffers " + std::to_string(got) + " B != head_screen_2bit_bytes " +
                         std::to_string(want) + " B");
                }
                if (st.hs2_cap != head_screen_2bit_cap(sh.V) || st.hs2_vocab != sh.V || st.hs2_dim != sh.D) {
                    fail(tag + " hs2_cap / hs2_vocab / hs2_dim mismatch");
                }
            }
            if (!bw.guards_ok()) fail(tag + " guard band corrupted");
        }
    }
    std::printf("%s P18a v0.18 2-bit screen: eligibility, footprint < 200 MB, localSizeBytes == 0\n", ok ? "PASS" : "FAIL");
    return ok;
}

struct Hs2In {
    uint32_t V, D;
    uint64_t seed;
};

enum Hs2XKind : uint32_t { kXPeak = 0, kXTie, kXRand, kXZero, kXSubn, kXHuge, kXPeakSub, kXKinds };

const char* hs2_kind_name(uint32_t k) {
    static const char* const kNames[] = {"peak", "tie", "rand", "zero", "subnormal", "huge", "peak+subnormal"};
    return k < kXKinds ? kNames[k] : "?";
}
bool hs2_kind_peaked(uint32_t k) { return k == kXPeak || k == kXTie || k == kXPeakSub; }

struct Hs2C1 {
    int32_t               tok           = 0;
    uint32_t              logit         = 0; // bits
    uint32_t              count         = 0; // survivor-list header (kHs2Sentinel = untouched)
    uint32_t              used_tier2    = 0;
    uint32_t              used_fallback = 0;
    std::vector<uint32_t> approx; // [V] bits
};

struct Hs2Batch {
    uint32_t              A     = 0;
    uint32_t              count = 0;
    int32_t               tok[kMaxBatchDecode]           = {};
    uint32_t              logit[kMaxBatchDecode]         = {};
    uint32_t              used_tier2[kMaxBatchDecode]    = {};
    uint32_t              used_fallback[kMaxBatchDecode] = {};
    std::vector<uint32_t> approx; // [A, V] bits
};

bool prop_v18_head_2bit(CudaDevice& dev, const stator::prop::Config& cfg) {
    auto gen = [](stator::prop::Rng& r) {
        static constexpr uint32_t kV[] = {16384u, 16411u, 20483u};
        static constexpr uint32_t kD[] = {256u, 512u, 2048u};
        Hs2In                     in;
        in.V    = kV[r.below(3)];
        in.D    = kD[r.below(3)];
        in.seed = r.next_u64();
        return in;
    };
    auto show = [](const Hs2In& in) {
        return "V=" + std::to_string(in.V) + " D=" + std::to_string(in.D) + " seed=" + stator::prop::hex64(in.seed);
    };
    static uint32_t trial_ctr = 0; // unique GraphKey per trial
    auto prop = [&](const Hs2In& in, std::string* why) {
        constexpr uint32_t          kBmax   = 8u; // buckets 1..4 (v0.18) + 8 (control)
        constexpr int32_t           kCanary = 0x5A5A5A5A;
        const uint32_t              V = in.V, D = in.D;
        Rng                         rng(in.seed);
        std::unique_ptr<CudaStream> sp;
        if (!CudaStream::create(dev, &sp).ok()) { *why = "stream create"; return false; }
        CudaStream& s    = *sp;
        Buf         bw   = alloc(dev, uint64_t(V) * D * 2u);
        Buf         bx   = alloc(dev, uint64_t(kBmax) * D * 2u);
        Buf         ot   = alloc(dev, 4);
        Buf         ol   = alloc(dev, 4);
        Buf         obt  = alloc(dev, uint64_t(kBmax) * 4u);
        Buf         ctrl = alloc(dev, sizeof(Qw4BatchCtrl));

        // ---- weights: random rows + subnormal-heavy rows + all-zero rows + exact duplicates (ties, lowest id) ----
        uint16_t* w = bw.as<uint16_t>();
        fill_bf16(w, size_t(V) * D, rng, 1.0f);
        auto sub = [&](uint16_t* row, uint32_t pct) {
            for (uint32_t d = 0; d < D; ++d) {
                if (rng.below(100) < pct) row[d] = static_cast<uint16_t>((rng.below(2) << 15) | (1u + rng.below(127)));
            }
        };
        std::vector<uint8_t> dirty(V, 0u); // subnormal-heavy / zero rows: never a peak or tie source
        for (uint32_t j = 0; j < 64u; ++j) {
            const uint32_t id = rng.below(V);
            sub(w + size_t(id) * D, 60u + rng.below(41));
            dirty[id] = 1u;
        }
        for (uint32_t id : {V - 2u, V / 3u + 1u, 9u}) {
            std::memset(w + size_t(id) * D, 0, size_t(D) * 2u);
            dirty[id] = 1u;
        }
        auto clean_row = [&]() {
            uint32_t id = rng.below(V);
            while (dirty[id] != 0u) id = rng.below(V);
            return id;
        };
        uint32_t dup_src = 32u + rng.below(V / 3u - 32u);
        while (dirty[dup_src] != 0u) dup_src = 32u + rng.below(V / 3u - 32u);
        const uint32_t dups[] = {V - 1u, V / 2u, 17u, 5u, 3u};
        for (uint32_t id : dups) {
            std::memcpy(w + size_t(id) * D, w + size_t(dup_src) * D, size_t(D) * 2u);
            dirty[id] = 0u;
        }
        const int32_t tie_tok = 3; // lowest id of the duplicate group {dup_src, V-1, V/2, 17, 5, 3} (dup_src >= 32)

        // ---- activations: mode < kXKinds forces one kind for every slot, else a random kind per slot ----
        uint32_t kinds[kBmax] = {};
        auto     make_x       = [&](uint32_t mode) {
            for (uint32_t b = 0; b < kBmax; ++b) {
                uint16_t*      x    = bx.as<uint16_t>() + size_t(b) * D;
                const uint32_t kind = mode < kXKinds ? mode : rng.below(kXKinds);
                kinds[b]            = kind;
                if (kind == kXPeak || kind == kXPeakSub) {
                    const uint16_t* wk = w + size_t(clean_row()) * D;
                    for (uint32_t d = 0; d < D; ++d) x[d] = f2bf(bf2f_host(wk[d]) * 2.0f + 0.05f * rng.uni());
                    if (kind == kXPeakSub) sub(x, 30u);
                } else if (kind == kXTie) {
                    std::memcpy(x, w + size_t(dup_src) * D, size_t(D) * 2u);
                } else if (kind == kXRand) {
                    fill_bf16(x, D, rng, 2.0f);
                } else if (kind == kXZero) {
                    std::memset(x, 0, size_t(D) * 2u);
                } else if (kind == kXSubn) {
                    fill_bf16(x, D, rng, 1.0f);
                    sub(x, 80u);
                } else { // kXHuge: |x| in [1e38, 3e38) => ||x_c|| overflows FP32, exact logits overflow
                    for (uint32_t d = 0; d < D; ++d) {
                        const float mag = 1.0e38f + 1.0e38f * (rng.uni() + 1.0f);
                        x[d]            = f2bf(rng.below(4) == 0u ? -mag : mag);
                    }
                }
            }
        };

        HeadScreenState st;
        Status          r = head_screen_build(dev, s, bw.view(), V, D, &st);
        if (r.ok()) r = head_screen_build_draft_nvfp4(dev, s, bw.view(), V, D, &st);
        if (!r.ok()) { *why = "harness build: " + r.message; return false; }
        if (!st.hs2_valid()) { *why = "2-bit screen not built for an eligible shape"; return false; }
        const uint32_t cap = st.hs2_cap;

        const Qw4BatchCtrl* d_ctrl = ctrl.view().dev_ptr<const Qw4BatchCtrl>();
        auto set_active = [&](uint32_t A) {
            std::memset(ctrl.host(), 0, sizeof(Qw4BatchCtrl));
            ctrl.as<Qw4BatchCtrl>()->active_count = A;
        };
        auto reset_out = [&]() {
            for (uint32_t b = 0; b < kBmax; ++b) obt.as<int32_t>()[b] = kCanary;
            *ot.as<int32_t>() = kCanary;
        };
        static const uint32_t kSentinelWord = kHs2Sentinel;
        auto poison = [&](const CudaBuffer& list) -> Status {
            TRY_ST(s.copy_h2d_async(list.view(0, 4), &kSentinelWord, 4));
            return s.synchronize();
        };
        auto canaries_ok = [&](uint32_t A) {
            for (uint32_t b = A; b < kBmax; ++b) if (obt.as<int32_t>()[b] != kCanary) return false;
            return true;
        };

        // ---- c = 1: launch + read back ----
        auto launch_c1 = [&](uint32_t b) -> Status {
            return qw4_head_screen_candidates(s, st, bw.view(), bx.view(uint64_t(b) * D * 2u, uint64_t(D) * 2u),
                                              ot.view(), ol.view());
        };
        auto read_c1 = [&](Hs2C1* o) -> Status {
            Qw4HeadScreenWork wk{};
            o->approx.assign(V, 0u);
            TRY_ST(s.copy_d2h_async(&wk, st.work.view(0, sizeof(wk)), sizeof(wk)));
            TRY_ST(s.copy_d2h_async(&o->count, st.hs2_list.view(0, 4), 4));
            TRY_ST(s.copy_d2h_async(o->approx.data(), st.approx.view(0, uint64_t(V) * 4u), uint64_t(V) * 4u));
            TRY_ST(s.synchronize());
            o->tok           = *ot.as<int32_t>();
            o->logit         = f32_bits(*ol.as<float>());
            o->used_tier2    = wk.used_tier2;
            o->used_fallback = wk.used_fallback;
            return Status::Ok();
        };
        auto run_c1 = [&](uint32_t b, Hs2C1* o) -> Status {
            TRY_ST(poison(st.hs2_list));
            reset_out();
            TRY_ST(launch_c1(b));
            TRY_ST(s.synchronize());
            return read_c1(o);
        };
        // Full-vocabulary exact oracle for slots [0, n) (the screen is off => no v0.18 launch => sentinel kept).
        Hs2C1 oracle[kBmax];
        auto  run_oracles = [&](uint32_t n, std::string* w2) -> bool {
            EnvGuard g("STATOR_NO_V02_HEAD_SCREEN", "1");
            for (uint32_t b = 0; b < n; ++b) {
                const Status rr = run_c1(b, &oracle[b]);
                if (!rr.ok()) { *w2 = "oracle: " + rr.message; return false; }
                if (oracle[b].count != kHs2Sentinel) { *w2 = "oracle run touched the 2-bit survivor list"; return false; }
                if (kinds[b] == kXTie && oracle[b].tok != tie_tok) {
                    *w2 = "tie slot " + std::to_string(b) + ": oracle token " + std::to_string(oracle[b].tok) +
                          " != lowest duplicate id " + std::to_string(tie_tok);
                    return false;
                }
            }
            return true;
        };

        // Tier-1 approx invariants of one ON slot vs its rollback: survivors bitwise equal, pruned rows exactly -FLT_MAX
        // (only legal when the compacted list was used, count <= cap). Returns the number of non-pruned rows.
        auto approx_ok = [&](const uint32_t* on, const uint32_t* off, uint32_t count, uint64_t* n_surv) {
            uint64_t n = 0;
            for (uint32_t v = 0; v < V; ++v) {
                if (on[v] != kNegFltMax) {
                    if (on[v] != off[v]) return false;
                    ++n;
                } else if (off[v] != kNegFltMax && count > cap) {
                    return false;
                }
            }
            *n_surv = n;
            return true;
        };
        // Survivor-count evidence of the v0.18 path for the given live kinds.
        auto count_ok = [&](uint32_t count, const uint32_t* ks, uint32_t n, std::string* w2) {
            if (count == kHs2Sentinel) { *w2 = "v0.18 ON did not write the survivor list"; return false; }
            bool all_peaked = true, all_zero = true;
            for (uint32_t b = 0; b < n; ++b) {
                all_peaked = all_peaked && hs2_kind_peaked(ks[b]);
                all_zero   = all_zero && ks[b] == kXZero;
            }
            if (all_peaked && !(count > 0u && count <= cap)) {
                *w2 = "peaked x: survivor count " + std::to_string(count) + " not in (0, cap=" + std::to_string(cap) + "]";
                return false;
            }
            if (all_zero && !(count > cap)) {
                *w2 = "zero x: survivor count " + std::to_string(count) + " <= cap (expected list overflow)";
                return false;
            }
            return true;
        };
        uint64_t approx_checked = 0, compact_seen = 0, overflow_seen = 0;

        auto check_c1 = [&](const Hs2C1& on, const Hs2C1* off, uint32_t b, const std::string& tag, std::string* w2) {
            const std::string t = tag + " slot " + std::to_string(b) + " (" + hs2_kind_name(kinds[b]) + ")";
            if (on.tok != oracle[b].tok || on.logit != oracle[b].logit) {
                *w2 = t + ": ON token " + std::to_string(on.tok) + " vs oracle " + std::to_string(oracle[b].tok) +
                      (on.logit == oracle[b].logit ? " (logit bits equal)" : " (logit bits differ)");
                return false;
            }
            if (!count_ok(on.count, &kinds[b], 1u, w2)) { *w2 = t + ": " + *w2; return false; }
            if (kinds[b] == kXHuge && on.used_fallback != 1u) { *w2 = t + ": huge x did not take the exact fallback"; return false; }
            if (on.count <= cap) ++compact_seen; else ++overflow_seen;
            if (off != nullptr) {
                if (off->tok != oracle[b].tok || off->logit != oracle[b].logit) { *w2 = t + ": rollback != oracle"; return false; }
                if (off->count != kHs2Sentinel) { *w2 = t + ": rollback touched the survivor list"; return false; }
                if (on.used_tier2 == 0u && off->used_tier2 == 0u) {
                    uint64_t n = 0;
                    if (!approx_ok(on.approx.data(), off->approx.data(), on.count, &n)) {
                        *w2 = t + ": Tier-1 approx: survivor != rollback bits or illegal -FLT_MAX";
                        return false;
                    }
                    if (on.count <= cap && n != on.count) {
                        *w2 = t + ": " + std::to_string(n) + " non-pruned rows != survivor count " + std::to_string(on.count);
                        return false;
                    }
                    ++approx_checked;
                }
            }
            return true;
        };

        // ---- batched: launch + read back ----
        auto launch_batch = [&](uint32_t bucket) -> Status {
            return qw4_head_screen_batch(s, st, d_ctrl, bw.view(), bx.view(), bucket, obt.view());
        };
        auto read_batch = [&](uint32_t A, Hs2Batch* o) -> Status {
            o->A = A;
            std::vector<Qw4HeadScreenWork> wk(A);
            const uint64_t                 wb = uint64_t(A) * sizeof(Qw4HeadScreenWork);
            o->approx.assign(size_t(A) * V, 0u);
            TRY_ST(s.copy_d2h_async(wk.data(), st.batch_work.view(0, wb), wb));
            TRY_ST(s.copy_d2h_async(&o->count, st.hs2_list_batch.view(0, 4), 4));
            TRY_ST(s.copy_d2h_async(o->approx.data(), st.batch_approx.view(0, uint64_t(A) * V * 4u), uint64_t(A) * V * 4u));
            TRY_ST(s.synchronize());
            for (uint32_t b = 0; b < A; ++b) {
                o->tok[b]           = obt.as<int32_t>()[b];
                o->logit[b]         = f32_bits(wk[b].out_logit);
                o->used_tier2[b]    = wk[b].used_tier2;
                o->used_fallback[b] = wk[b].used_fallback;
            }
            return Status::Ok();
        };
        auto run_batch = [&](uint32_t bucket, uint32_t A, Hs2Batch* o) -> Status {
            TRY_ST(poison(st.hs2_list_batch));
            set_active(A);
            reset_out();
            TRY_ST(launch_batch(bucket));
            TRY_ST(s.synchronize());
            return read_batch(A, o);
        };
        auto check_batch = [&](const Hs2Batch& on, const Hs2Batch* off, uint32_t bucket, const std::string& tag,
                               std::string* w2) {
            const uint32_t    A = on.A;
            const std::string t = tag + " bucket " + std::to_string(bucket) + " A=" + std::to_string(A);
            if (!canaries_ok(A)) { *w2 = t + ": out_tokens written past active_count"; return false; }
            for (uint32_t b = 0; b < A; ++b) {
                if (on.tok[b] != oracle[b].tok || on.logit[b] != oracle[b].logit) {
                    *w2 = t + " slot " + std::to_string(b) + " (" + hs2_kind_name(kinds[b]) + "): ON token " +
                          std::to_string(on.tok[b]) + " vs oracle " + std::to_string(oracle[b].tok) +
                          (on.logit[b] == oracle[b].logit ? " (logit bits equal)" : " (logit bits differ)");
                    return false;
                }
                if (kinds[b] == kXHuge && on.used_fallback[b] != 1u) {
                    *w2 = t + " slot " + std::to_string(b) + ": huge x did not take the exact fallback";
                    return false;
                }
            }
            if (bucket > kHs2MaxBatch) {
                if (on.count != kHs2Sentinel) { *w2 = t + ": bucket > 4 ran the v0.18 screen"; return false; }
            } else {
                if (!count_ok(on.count, kinds, A, w2)) { *w2 = t + ": " + *w2; return false; }
                if (on.count <= cap) ++compact_seen; else ++overflow_seen;
            }
            if (off == nullptr) return true;
            for (uint32_t b = 0; b < A; ++b) {
                if (off->tok[b] != oracle[b].tok || off->logit[b] != oracle[b].logit) {
                    *w2 = t + " slot " + std::to_string(b) + ": rollback != oracle";
                    return false;
                }
            }
            if (off->count != kHs2Sentinel) { *w2 = t + ": rollback touched the survivor list"; return false; }
            bool any_t2 = false;
            for (uint32_t b = 0; b < A; ++b) any_t2 = any_t2 || on.used_tier2[b] != 0u || off->used_tier2[b] != 0u;
            if (bucket <= kHs2MaxBatch && !any_t2) {
                for (uint32_t b = 0; b < A; ++b) {
                    uint64_t n = 0;
                    if (!approx_ok(on.approx.data() + size_t(b) * V, off->approx.data() + size_t(b) * V, on.count, &n)) {
                        *w2 = t + " slot " + std::to_string(b) + ": Tier-1 approx: survivor != rollback or illegal -FLT_MAX";
                        return false;
                    }
                    if (on.count <= cap && n != on.count) { // union list: every live slot scores exactly the survivors
                        *w2 = t + " slot " + std::to_string(b) + ": " + std::to_string(n) +
                              " non-pruned rows != union survivor count " + std::to_string(on.count);
                        return false;
                    }
                }
                ++approx_checked;
            } else if (bucket > kHs2MaxBatch && on.approx != off->approx) {
                *w2 = t + ": control bucket approx differs from rollback";
                return false;
            }
            return true;
        };

        // ================= P18b: live env matrix (R = 1, slot 0) =================
        make_x(kXPeak);
        if (!run_oracles(kBmax, why)) return false;
        {
            struct EnvCase {
                const char* val;
                bool        on;
            };
            static constexpr EnvCase kCases[] = {{nullptr, true}, {"0", true}, {"", true},
                                                 {"1", false},    {"00", false}, {"yes", false}};
            for (const EnvCase& ec : kCases) {
                const std::string tag = std::string("env ") + kEnvV18 + "=" + (ec.val ? "\"" + std::string(ec.val) + "\"" : "<unset>");
                EnvGuard          g(kEnvV18, ec.val);
                if (head_2bit_screen_enabled() != ec.on) { *why = tag + ": head_2bit_screen_enabled() disagrees"; return false; }
                Hs2C1 res;
                r = run_c1(0, &res);
                if (!r.ok()) { *why = tag + ": " + r.message; return false; }
                if (res.tok != oracle[0].tok || res.logit != oracle[0].logit) { *why = tag + ": token != oracle"; return false; }
                if ((res.count != kHs2Sentinel) != ec.on) {
                    *why = tag + (ec.on ? ": v0.18 path did not run" : ": rollback still ran the v0.18 path");
                    return false;
                }
            }
        }

        // ================= P18c: eager R = 1 + batched buckets 1..4 (+ 8) =================
        static constexpr uint32_t kModes[] = {kXKinds /* mixed */, kXPeak, kXKinds, kXZero, kXHuge, kXTie, kXSubn,
                                              kXPeakSub};
        for (const uint32_t mode : kModes) {
            make_x(mode);
            if (!run_oracles(kBmax, why)) return false;
            const std::string mtag = std::string("x=") + (mode < kXKinds ? hs2_kind_name(mode) : "mixed");
            for (uint32_t b = 0; b < kBmax; b += (mode < kXKinds ? 4u : 1u)) {
                Hs2C1 on, off;
                { EnvGuard g(kEnvV18, nullptr); r = run_c1(b, &on); }
                if (!r.ok()) { *why = "c=1 ON: " + r.message; return false; }
                { EnvGuard g(kEnvV18, "1"); r = run_c1(b, &off); }
                if (!r.ok()) { *why = "c=1 OFF: " + r.message; return false; }
                if (!check_c1(on, &off, b, "eager c=1 " + mtag, why)) return false;
            }
            struct BA {
                uint32_t bucket, A;
            };
            static constexpr BA kRuns[] = {{1, 1}, {2, 1}, {2, 2}, {3, 1}, {3, 2}, {3, 3}, {4, 1},
                                           {4, 2}, {4, 3}, {4, 4}, {8, 5}, {8, 8}};
            for (const BA& ba : kRuns) {
                Hs2Batch on, off;
                { EnvGuard g(kEnvV18, nullptr); r = run_batch(ba.bucket, ba.A, &on); }
                if (!r.ok()) { *why = "batch ON: " + r.message; return false; }
                if (!canaries_ok(ba.A)) { *why = "batch ON wrote out_tokens past active_count"; return false; }
                { EnvGuard g(kEnvV18, "1"); r = run_batch(ba.bucket, ba.A, &off); }
                if (!r.ok()) { *why = "batch OFF: " + r.message; return false; }
                if (!check_batch(on, &off, ba.bucket, "eager " + mtag, why)) return false;
            }
        }

        // ================= P18d: CUDA graphs (env frozen at record time, replayed under the opposite value) ===========
        GraphKey kb_on{}, kb_off{}, k1_on{}, k1_off{};
        const uint16_t uniq = static_cast<uint16_t>(1u + (trial_ctr++ & 0x7FFu));
        for (GraphKey* k : {&kb_on, &kb_off, &k1_on, &k1_off}) {
            k->step_kind = 2u;
            k->spec_mode = 0x18u;
            k->rows      = uniq;
        }
        kb_on.batch_bucket = kb_off.batch_bucket = 4u;
        k1_on.batch_bucket = k1_off.batch_bucket = 1u;
        kb_on.flags = 1u; kb_off.flags = 2u; k1_on.flags = 3u; k1_off.flags = 4u;
        auto rec_b = [&]() -> Status { return launch_batch(4u); };
        auto rec_1 = [&]() -> Status { return launch_c1(0u); };
        make_x(kXPeak);
        set_active(4u);
        reset_out();
        { EnvGuard g(kEnvV18, nullptr); r = s.capture_and_launch(kb_on, rec_b); }
        if (r.ok()) r = s.synchronize();
        if (r.ok()) { EnvGuard g(kEnvV18, "1"); r = s.capture_and_launch(kb_off, rec_b); }
        if (r.ok()) r = s.synchronize();
        if (r.ok()) { EnvGuard g(kEnvV18, nullptr); r = s.capture_and_launch(k1_on, rec_1); }
        if (r.ok()) r = s.synchronize();
        if (r.ok()) { EnvGuard g(kEnvV18, "1"); r = s.capture_and_launch(k1_off, rec_1); }
        if (r.ok()) r = s.synchronize();
        if (!r.ok()) { *why = "graph capture: " + r.message; return false; }

        struct Step {
            uint32_t A, mode;
        };
        static constexpr Step kSeq[] = {{4, kXPeak}, {1, kXZero}, {3, kXKinds}, {2, kXPeak}, {4, kXZero},
                                        {1, kXKinds}, {3, kXPeakSub}, {4, kXTie}, {2, kXHuge}, {4, kXPeak}};
        for (const Step& stp : kSeq) {
            make_x(stp.mode);
            if (!run_oracles(4u, why)) return false;
            const std::string gtag = std::string("graph x=") + (stp.mode < kXKinds ? hs2_kind_name(stp.mode) : "mixed");
            auto replay_b = [&](const GraphKey& k, Hs2Batch* o) -> Status {
                TRY_ST(poison(st.hs2_list_batch));
                set_active(stp.A);
                reset_out();
                TRY_ST(s.launch_graph(k));
                TRY_ST(s.synchronize());
                return read_batch(stp.A, o);
            };
            auto replay_1 = [&](const GraphKey& k, Hs2C1* o) -> Status {
                TRY_ST(poison(st.hs2_list));
                reset_out();
                TRY_ST(s.launch_graph(k));
                TRY_ST(s.synchronize());
                return read_c1(o);
            };
            Hs2Batch gon, goff;
            Hs2C1    g1on, g1off;
            { EnvGuard g(kEnvV18, "1"); r = replay_b(kb_on, &gon); } // ON graph under the rollback env
            if (r.ok() && !canaries_ok(stp.A)) { *why = gtag + ": ON replay wrote out_tokens past active_count"; return false; }
            if (r.ok()) { EnvGuard g(kEnvV18, nullptr); r = replay_b(kb_off, &goff); } // OFF graph with env cleared
            if (r.ok()) { EnvGuard g(kEnvV18, "1"); r = replay_1(k1_on, &g1on); }
            if (r.ok()) { EnvGuard g(kEnvV18, nullptr); r = replay_1(k1_off, &g1off); }
            if (!r.ok()) { *why = gtag + " replay: " + r.message; return false; }
            if (!check_batch(gon, &goff, 4u, gtag + " ON/OFF", why)) return false;
            if (!check_c1(g1on, &g1off, 0u, gtag + " c=1 ON/OFF", why)) return false;
        }

        if (approx_checked == 0u) { *why = "no Tier-1 approx comparison ran (Tier 2 everywhere?)"; return false; }
        if (compact_seen == 0u || overflow_seen == 0u) {
            *why = "survivor-list branches not both exercised (compact " + std::to_string(compact_seen) + ", overflow " +
                   std::to_string(overflow_seen) + ")";
            return false;
        }
        if (!bw.guards_ok() || !bx.guards_ok() || !obt.guards_ok() || !ot.guards_ok() || !ol.guards_ok() ||
            !ctrl.guards_ok()) {
            *why = "guard band corrupted";
            return false;
        }
        return true;
    };
    stator::prop::Config c = cfg;
    c.trials               = std::min<uint32_t>(std::max<uint32_t>(cfg.trials / 10u, 2u), 4u);
    return stator::prop::check<Hs2In>(
        "P18 v0.18 2-bit HeadScreen (STATOR_NO_V18_HEAD_2BIT live): 0-bit token/logit == rollback == exact oracle, "
        "R=1 + buckets 1..4 (+8 control), ties, subnormals, list overflow, huge-x fallback, graph replays, canaries",
        c, gen, prop, show);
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
    // P18: a stray HeadScreen rollback in the runner env would silently turn the v0.18 ON path into an older path.
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    unsetenv("STATOR_NO_V08_NVFP4_HEAD_SCREEN");
    unsetenv("STATOR_NO_V12_HEADSCREEN_FAST");
    unsetenv("STATOR_NO_V18_HEAD_2BIT");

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
    ok = prop_vec_gdn_kv_batch(*dev, cfg) && ok;
    ok = prop_vec_kv_append_prefill(*dev, cfg) && ok;
    ok = prop_rmsnorm_vec_single_read(*dev, cfg) && ok;
    ok = prop_v10_interleave_and_batch(cfg) && ok;
    ok = prop_v17_local_bytes() && ok;
    ok = prop_v17_headscreen_b16(*dev, cfg) && ok;
    ok = prop_v18_static(*dev) && ok;
    ok = prop_v18_head_2bit(*dev, cfg) && ok;
    std::printf("\n%s\n", ok ? "ALL PROPERTIES PASS" : "PROPERTY FAILURES");
    return ok ? 0 : 1;
}
