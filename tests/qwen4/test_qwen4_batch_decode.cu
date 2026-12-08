// tests/qwen4/test_qwen4_batch_decode.cu -- Phase 3 (v0.3.0) unit tests: Qw4BatchCtrl layout, Qwen4BatchDecodeRunner
// (staging ring, env rollback, capture / replay) and the ten qw4_batch_* kernels (+ the dense embed / rmsnorm / gemv
// leg at rows = bucket) against B sequential single-sequence (rows = 1) eager Qwen4Kernels runs: 0-bit diff on every
// output and state buffer, mixed dense / sparse QSA regimes inside one batch, positions up to 131071 (Gcap = 32769).
//
// Harness: every buffer is cudaMallocManaged with 256 B 0xCD guard bands (OOB canaries) around the payload. Two
// identical "sides" are built per fixture: E (eager reference, one rows = 1 launch sequence per active slot) and G
// (the batched graph path). Inactive slots (b >= B) get null pointers in the ctrl block, so any stray dereference
// faults; E never touches them either, so whole-buffer equality also proves inactive-slot invariance.
//
// KV memory trick: every slot owns ONE private write page (kHist + b) restored from a master copy before each trial;
// all other virtual pages of its (up to 2048-entry) page table map pseudo-randomly onto read-only history pages. So a
// 128K-token context costs ~35 MB of KV instead of 16 sequences x 32 MB.
//
// Usage: test_qwen4_batch_decode        Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"
#include "models/qwen4/kernels/qw4_nvfp4_dispatch.hpp"
#include "models/qwen4/kernels/qw4_prefill_dispatch.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::qwen4;

namespace stator::qwen4 {
Status qw4_batch_gdn_v13_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels);
} // namespace stator::qwen4

namespace {

int g_checks   = 0;
int g_failures = 0;

bool check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    return ok;
}

bool check_ok(const Status& st, const std::string& what) {
    return check(st.ok(), st.ok() ? what : what + " -> " + st.message);
}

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
// 1. Layout + helpers
// ---------------------------------------------------------------------------------------------------------------------
void test_static_and_helpers() {
    std::printf("\n[Qw4BatchCtrl layout + helpers]\n");
    check(sizeof(Qw4BatchCtrl) == 3392 && alignof(Qw4BatchCtrl) == 64 && (sizeof(Qw4BatchCtrl) % 64) == 0,
          "Qw4BatchCtrl is 3392 B (53 cache lines), 64 B aligned");
    check(offsetof(Qw4BatchCtrl, pos) == 16 && offsetof(Qw4BatchCtrl, sparse) == 80 &&
              offsetof(Qw4BatchCtrl, page_table) == 272 && offsetof(Qw4BatchCtrl, qsa_keys) == 1296,
          "Qw4BatchCtrl key field offsets");
    check(kMaxBatchDecode == 16 && kMaxBatchFullLayers == 16 && kBatchDecodeStepKind == 3, "constants");
    bool ok = batch_bucket_of(0) == 1 && batch_bucket_of(1) == 1 && batch_bucket_of(2) == 2 && batch_bucket_of(3) == 4 &&
              batch_bucket_of(4) == 4 && batch_bucket_of(16) == 16 && batch_bucket_of(17) == 0;
    for (uint32_t b = 5; b <= 8; ++b) ok = ok && batch_bucket_of(b) == 8;
    for (uint32_t b = 9; b <= 16; ++b) ok = ok && batch_bucket_of(b) == 16;
    check(ok, "batch_bucket_of(0..17) == {1,1,2,4,4,8x4,16x8,0}");
    bool rok = Qwen4BatchDecodeRunner::bucket_of(0) == 0 && Qwen4BatchDecodeRunner::bucket_of(17) == 0 &&
               Qwen4BatchDecodeRunner::bucket_of(1) == 1 && Qwen4BatchDecodeRunner::bucket_of(16) == 16;
    for (uint32_t b = 1; b <= 16; ++b) rok = rok && Qwen4BatchDecodeRunner::bucket_of(b) == batch_bucket_of(b);
    check(rok, "Qwen4BatchDecodeRunner::bucket_of: 0 for 0 / >16, else batch_bucket_of");
    const GraphKey k5 = Qwen4BatchDecodeRunner::make_key(5, 2, 9);
    check(k5.step_kind == 3 && k5.rows == 1 && k5.batch_bucket == 8 && k5.spec_mode == 2 && k5.flags == 9,
          "make_key(5): step_kind 3, rows 1, bucket 8");
    bool sp = true;
    for (uint32_t budget : {8u, 512u, 2048u}) {
        for (uint32_t pos = 0; pos < 9000; ++pos) sp = sp && (qw4_batch_slot_is_sparse(pos, budget) == qw4_step_is_sparse(pos, 1, budget));
    }
    check(sp, "qw4_batch_slot_is_sparse == qw4_step_is_sparse(pos, 1, budget)");
    check(!qw4_batch_slot_is_sparse(2050) && qw4_batch_slot_is_sparse(2051) && !qw4_batch_slot_is_sparse(8194, 2048) &&
              qw4_batch_slot_is_sparse(8195, 2048),
          "sparse boundaries: 512 groups -> pos 2051, 2048 groups -> pos 8195");
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Runner lifecycle + staging ring
// ---------------------------------------------------------------------------------------------------------------------
void test_runner_lifecycle(CudaDevice& dev) {
    std::printf("\n[runner lifecycle]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "CudaStream::create");
    Qwen4BatchDecodeRunner runner;
    Qw4BatchCtrl           c{};
    c.active_count = 1;
    check(!runner.update_ctrl_async(*stream, c).ok(), "update_ctrl_async before init is rejected");
    check_ok(runner.init(dev), "runner.init");
    check(runner.device_ctrl() != nullptr && (reinterpret_cast<uintptr_t>(runner.device_ctrl()) % 64) == 0 && runner.ctrl_view().valid(),
          "device ctrl block is valid and 64 B aligned");
    c.active_count = 0;
    check(!runner.update_ctrl_async(*stream, c).ok(), "active_count 0 is rejected");
    c.active_count = 17;
    check(!runner.update_ctrl_async(*stream, c).ok(), "active_count 17 is rejected");
    c.active_count    = 4;
    c.num_full_layers = 17;
    check(!runner.update_ctrl_async(*stream, c).ok(), "num_full_layers 17 is rejected");
    c.num_full_layers = 10;

    const std::function<Status()> noop = []() { return Status::Ok(); };
    check(!runner.run_step(*stream, Qwen4BatchDecodeRunner::make_key(4), c, std::function<Status()>{}).ok(), "empty record function is rejected");
    check(!runner.run_step(*stream, GraphKey{0, 1, 4, 0, 0}, c, noop).ok(), "key.step_kind != 3 is rejected");
    check(!runner.run_step(*stream, GraphKey{3, 2, 4, 0, 0}, c, noop).ok(), "key.rows != 1 is rejected");
    check(!runner.run_step(*stream, GraphKey{3, 1, 3, 0, 0}, c, noop).ok(), "key.batch_bucket 3 is rejected");
    c.active_count = 5;
    check(!runner.run_step(*stream, Qwen4BatchDecodeRunner::make_key(4), c, noop).ok(), "active_count 5 > bucket 4 is rejected");
    check(runner.graph_captures() == 0 && runner.graph_replays() == 0 && runner.eager_steps() == 0, "rejected steps count nothing");

    // H2D readback.
    Qw4BatchCtrl probe{};
    probe.active_count = 7; probe.step_idx = 77; probe.num_full_layers = 10;
    for (uint32_t b = 0; b < kSlots; ++b) { probe.pos[b] = 131071u - b; probe.sparse[b] = b & 1u; probe.ple_ctx0[b] = int32_t(b) - 3; }
    probe.page_table[3] = reinterpret_cast<const int32_t*>(uintptr_t(0x1000));
    probe.qsa_keys[15][15] = reinterpret_cast<uint16_t*>(uintptr_t(0x2000));
    check_ok(runner.update_ctrl_async(*stream, probe), "update_ctrl_async");
    Qw4BatchCtrl back{};
    check_ok(stream->copy_d2h_async(&back, runner.ctrl_view(), sizeof(Qw4BatchCtrl)), "copy ctrl back");
    check_ok(stream->synchronize(), "sync");
    check(std::memcmp(&back, &probe, sizeof(Qw4BatchCtrl)) == 0, "device ctrl == host ctrl (bitwise)");

    // 8-slot staging ring: 72 back-to-back updates, NO host sync, each snapshotted on the stream right after its H2D.
    // Snapshots are device -> managed D2D copies, so the host never blocks inside the loop.
    constexpr uint32_t kN = 72;
    constexpr uint64_t kSz = sizeof(Qw4BatchCtrl);
    Buf                snap = alloc(dev, kN * kSz);
    bool               enq_ok = true;
    for (uint32_t i = 0; i < kN; ++i) {
        Qw4BatchCtrl x{};
        x.active_count = 1 + (i % 16);
        x.step_idx     = i;
        x.pos[0]       = 100000u + i;
        enq_ok         = enq_ok && runner.update_ctrl_async(*stream, x).ok();
        enq_ok         = enq_ok && stream->copy_d2d_async(snap.view(i * kSz, kSz), runner.ctrl_view(), kSz).ok();
    }
    check(enq_ok, "72 unsynchronised ctrl updates enqueued");
    check_ok(stream->synchronize(), "sync");
    const Qw4BatchCtrl* snaps = snap.as<Qw4BatchCtrl>();
    bool                ring_ok = true;
    for (uint32_t i = 0; i < kN; ++i) ring_ok = ring_ok && snaps[i].step_idx == i && snaps[i].pos[0] == 100000u + i && snaps[i].active_count == 1 + (i % 16);
    check(ring_ok, "staging ring (8 slots) is event-fenced: no slot clobbered before its H2D ran");
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Env rollback (re-read on every call, never cached)
// ---------------------------------------------------------------------------------------------------------------------
void test_env_rollback(CudaDevice& dev) {
    std::printf("\n[STATOR_NO_V03_BATCH_DECODE rollback]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "CudaStream::create");
    Qwen4BatchDecodeRunner runner;
    check_ok(runner.init(dev), "runner.init");
    Buf scratch = alloc(dev, 256);

    check(Qwen4BatchDecodeRunner::batch_decode_enabled() && Qwen4BatchDecodeRunner::graphs_enabled(), "env unset => enabled");
    setenv("STATOR_NO_V03_BATCH_DECODE", "0", 1);
    check(Qwen4BatchDecodeRunner::batch_decode_enabled(), "=0 => enabled");
    setenv("STATOR_NO_V03_BATCH_DECODE", "", 1);
    check(Qwen4BatchDecodeRunner::batch_decode_enabled(), "='' => enabled");
    setenv("STATOR_NO_V03_BATCH_DECODE", "1", 1);
    check(!Qwen4BatchDecodeRunner::batch_decode_enabled() && !Qwen4BatchDecodeRunner::graphs_enabled(), "=1 => disabled (not cached)");
    setenv("STATOR_NO_V03_BATCH_DECODE", "yes", 1);
    check(!Qwen4BatchDecodeRunner::batch_decode_enabled(), "=yes => disabled");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    check(Qwen4BatchDecodeRunner::batch_decode_enabled(), "unset again => enabled (re-read per call)");
    setenv("STATOR_NO_V02_GRAPHS", "1", 1);
    check(Qwen4BatchDecodeRunner::batch_decode_enabled() && !Qwen4BatchDecodeRunner::graphs_enabled(), "V02_GRAPHS=1 => graphs off, batch decode still on");
    unsetenv("STATOR_NO_V02_GRAPHS");

    Qw4BatchCtrl c{};
    c.active_count    = 3;
    c.num_full_layers = 2;
    const GraphKey key = Qwen4BatchDecodeRunner::make_key(3, 0, 7);
    int            rec = 0, fb = 0;
    const std::function<Status()> record = [&]() { ++rec; return stream->memset_async(scratch.view(0, 16), 0, 16); };
    const std::function<Status()> fallback = [&]() { ++fb; return Status::Ok(); };

    for (uint32_t i = 0; i < 3; ++i) {
        c.pos[0] = i;
        check_ok(runner.run_step(*stream, key, c, record, fallback), "run_step (enabled)");
    }
    check(runner.graph_captures() == 1 && runner.graph_replays() == 2 && runner.eager_steps() == 0 && rec == 1 && fb == 0,
          "enabled: 1 capture + 2 replays, fallback unused");

    setenv("STATOR_NO_V03_BATCH_DECODE", "1", 1);
    for (uint32_t i = 0; i < 4; ++i) check_ok(runner.run_step(*stream, key, c, record, fallback), "run_step (rollback + fallback)");
    check(fb == 4 && rec == 1 && runner.eager_steps() == 4 && runner.rollback_steps() == 4 && runner.graph_captures() == 1 &&
              runner.graph_replays() == 2,
          "rollback: fallback runs, no replay, no new capture");
    for (uint32_t i = 0; i < 2; ++i) check_ok(runner.run_step(*stream, key, c, record), "run_step (rollback, no fallback)");
    check(rec == 3 && runner.eager_steps() == 6 && runner.rollback_steps() == 6 && runner.graph_captures() == 1,
          "rollback without fallback: record fn runs eagerly");
    // Rollback also applies to a bucket that was never captured.
    Qw4BatchCtrl c9{};
    c9.active_count = 9;
    check_ok(runner.run_step(*stream, Qwen4BatchDecodeRunner::make_key(9), c9, record, fallback), "rollback on an uncaptured bucket");
    check(runner.graph_captures() == 1 && runner.rollback_steps() == 7, "no capture while rolled back");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");

    for (uint32_t i = 0; i < 3; ++i) check_ok(runner.run_step(*stream, key, c, record, fallback), "run_step (resumed)");
    check(runner.graph_captures() == 1 && runner.graph_replays() == 5 && fb == 5, "resumed: cached graph replays, 0 recapture");

    setenv("STATOR_NO_V02_GRAPHS", "1", 1);
    check_ok(runner.run_step(*stream, key, c, record, fallback), "run_step (V02 graphs off)");
    unsetenv("STATOR_NO_V02_GRAPHS");
    check(runner.eager_steps() == 8 && runner.rollback_steps() == 7 && runner.graph_replays() == 5 && rec == 4 && fb == 5,
          "V02_GRAPHS=1: eager record fn (not a rollback), no replay");
    check_ok(stream->synchronize(), "sync");
    runner.invalidate(*stream);
    check_ok(runner.run_step(*stream, key, c, record, fallback), "run_step after invalidate (recaptures)");
    check(runner.graph_captures() == 2, "invalidate drops the cached graph");
    check_ok(stream->synchronize(), "sync");
}

// ---------------------------------------------------------------------------------------------------------------------
// 3b. Shared-weight hc_read + moe_layer over rows = batch_bucket (including B = 16 -> two 8-row slices) == B eager R=1
// ---------------------------------------------------------------------------------------------------------------------
void test_shared_hc_and_moe(CudaDevice& dev) {
    std::printf("\n[shared-weight hc_read + moe_layer over rows = batch_bucket]\n");
    std::unique_ptr<CudaStream> sp;
    check_ok(CudaStream::create(dev, &sp), "CudaStream::create");
    CudaStream&  s = *sp;
    Qwen4Kernels k;
    check_ok(k.init(dev), "k.init");

    constexpr uint32_t D = 128, E = 16, K = 4, I = 128, Is = 128, HC = 4, Rank = 32, W = HC * D, Rmax = 16;
    Rng                rng(0x90E1234ULL);

    // Weights
    Buf w_norm   = alloc(dev, W * 2);
    Buf w_down   = alloc(dev, Rank * W * 2);
    Buf w_up     = alloc(dev, W * Rank * 2);
    Buf w_inj    = alloc(dev, HC * W * 2);
    Buf w_router = alloc(dev, E * D * 2);
    Buf w_gate   = alloc(dev, E * I * D);
    Buf s_gate   = alloc(dev, E * (I / 128) * (D / 128) * 4);
    Buf w_eup    = alloc(dev, E * I * D);
    Buf s_eup    = alloc(dev, E * (I / 128) * (D / 128) * 4);
    Buf w_edown  = alloc(dev, E * D * I);
    Buf s_edown  = alloc(dev, E * (D / 128) * (I / 128) * 4);
    Buf w_shg    = alloc(dev, Is * D * 2);
    Buf w_shu    = alloc(dev, Is * D * 2);
    Buf w_shd    = alloc(dev, D * Is * 2);
    Buf w_shgs   = alloc(dev, D * 2);

    fill_bf16(w_norm.as<uint16_t>(), W, rng, 0.3f);
    fill_bf16(w_down.as<uint16_t>(), Rank * W, rng, 0.2f);
    fill_bf16(w_up.as<uint16_t>(), W * Rank, rng, 0.2f);
    fill_bf16(w_inj.as<uint16_t>(), HC * W, rng, 0.2f);
    fill_bf16(w_router.as<uint16_t>(), E * D, rng, 0.5f);
    for (Buf* wb : {&w_gate, &w_eup, &w_edown}) {
        uint8_t* p = wb->host();
        for (size_t i = 0; i < wb->bytes; ++i) {
            const uint8_t code = static_cast<uint8_t>(rng.below(256));
            p[i]               = ((code & 0x7Fu) == 0x7Fu) ? 0x38u : code; // avoid E4M3 NaN (0x7F / 0xFF)
        }
    }
    for (Buf* sb : {&s_gate, &s_eup, &s_edown}) fill_f32(sb->as<float>(), sb->bytes / 4, rng, 0.01f, 0.05f);
    fill_bf16(w_shg.as<uint16_t>(), Is * D, rng, 0.2f);
    fill_bf16(w_shu.as<uint16_t>(), Is * D, rng, 0.2f);
    fill_bf16(w_shd.as<uint16_t>(), D * Is, rng, 0.2f);
    fill_bf16(w_shgs.as<uint16_t>(), D, rng, 0.2f);

    MoeExpertWeights ew{};
    ew.w_gate = w_gate.view(); ew.s_gate = s_gate.view();
    ew.w_up = w_eup.view(); ew.s_up = s_eup.view();
    ew.w_down = w_edown.view(); ew.s_down = s_edown.view();
    ew.n_experts = E; ew.d_model = D; ew.d_ff = I;

    // Activations & scratch (two sides: E_hc vs B_hc)
    Buf x_e = alloc(dev, Rmax * W * 2), x_b = alloc(dev, Rmax * W * 2);
    Buf normed = alloc(dev, Rmax * W * 2), hd = alloc(dev, Rmax * Rank * 2), ha = alloc(dev, Rmax * Rank * 2);
    Buf hu = alloc(dev, Rmax * W * 2), inj_raw = alloc(dev, Rmax * HC * 2);
    Buf xin_e = alloc(dev, Rmax * D * 2), xin_b = alloc(dev, Rmax * D * 2);
    Buf inj_e = alloc(dev, Rmax * HC * 2), inj_b = alloc(dev, Rmax * HC * 2);
    Buf out_e = alloc(dev, Rmax * D * 2), out_b = alloc(dev, Rmax * D * 2);

    Buf logits = alloc(dev, 8 * E * 2), ids = alloc(dev, 8 * K * 4), weights = alloc(dev, 8 * K * 2);
    Buf probs = alloc(dev, 8 * E * 4), uids = alloc(dev, 8 * K * 4), ucnt = alloc(dev, 16);
    Buf mh = alloc(dev, 8 * K * I * 2), mye = alloc(dev, 8 * K * D * 2);
    Buf shg = alloc(dev, 8 * Is * 2), shu = alloc(dev, 8 * Is * 2), shh = alloc(dev, 8 * Is * 2);
    Buf sho = alloc(dev, 8 * D * 2), shgate = alloc(dev, 8 * 2);

    auto run_hc = [&](const BufferView& x, const BufferView& xin, const BufferView& inj, uint32_t rows) {
        HcReadArgs h{};
        h.x = x; h.w_norm = w_norm.view(); h.w_down = w_down.view(); h.w_up = w_up.view(); h.w_inj = w_inj.view();
        h.normed = normed.view(); h.d = hd.view(); h.a = ha.view(); h.u = hu.view(); h.inj_raw = inj_raw.view();
        h.x_in = xin; h.inj = inj; h.rows = rows; h.d_model = D; h.hc_count = HC; h.rank = Rank; h.has_inj = true;
        return k.hc_read(s, h);
    };
    auto run_moe = [&](const BufferView& xin, const BufferView& out, const BufferView& hcx, const BufferView& hcinj,
                       uint32_t rows) {
        for (uint32_t r0 = 0; r0 < rows; r0 += 8u) {
            const uint32_t rr = std::min<uint32_t>(8u, rows - r0);
            MoeLayerArgs m{};
            m.x = xin.slice(uint64_t(r0) * D * 2, uint64_t(rr) * D * 2);
            m.w_router = w_router.view(); m.experts = ew;
            m.w_sh_gate = w_shg.view(); m.w_sh_up = w_shu.view(); m.w_sh_down = w_shd.view();
            m.w_sh_gate_scalar = w_shgs.view(); m.shared_ff = Is;
            m.logits = logits.view(); m.ids = ids.view(); m.weights = weights.view(); m.probs = probs.view();
            m.union_ids = uids.view(); m.union_count = ucnt.view(); m.h = mh.view(); m.y_experts = mye.view();
            m.sh_g = shg.view(); m.sh_u = shu.view(); m.sh_h = shh.view(); m.sh_out = sho.view(); m.sh_gate = shgate.view();
            m.out = out.slice(uint64_t(r0) * D * 2, uint64_t(rr) * D * 2);
            m.hc_x = hcx.slice(uint64_t(r0) * W * 2, uint64_t(rr) * W * 2);
            m.hc_inj = hcinj.slice(uint64_t(r0) * HC * 2, uint64_t(rr) * HC * 2);
            m.rows = rr; m.top_k = K; m.hc_fuse = true; m.hc_count = HC;
            TRY_ST(k.moe_layer(s, m));
        }
        return Status::Ok();
    };

    bool all_ok = true;
    for (uint32_t B : {1u, 3u, 5u, 8u, 11u, 16u}) {
        const uint32_t bk = Qwen4BatchDecodeRunner::bucket_of(B);
        fill_bf16(x_e.as<uint16_t>(), Rmax * W, rng, 0.8f);
        std::memcpy(x_b.host(), x_e.host(), static_cast<size_t>(x_e.bytes));
        Status st;
        for (uint32_t b = 0; b < B && st.ok(); ++b) {
            st = run_hc(x_e.view(uint64_t(b) * W * 2, W * 2), xin_e.view(uint64_t(b) * D * 2, D * 2),
                        inj_e.view(uint64_t(b) * HC * 2, HC * 2), 1);
            if (st.ok()) {
                st = run_moe(xin_e.view(uint64_t(b) * D * 2, D * 2), out_e.view(uint64_t(b) * D * 2, D * 2),
                             x_e.view(uint64_t(b) * W * 2, W * 2), inj_e.view(uint64_t(b) * HC * 2, HC * 2), 1);
            }
        }
        if (st.ok()) st = run_hc(x_b.view(0, uint64_t(bk) * W * 2), xin_b.view(0, uint64_t(bk) * D * 2),
                                 inj_b.view(0, uint64_t(bk) * HC * 2), bk);
        if (st.ok()) st = run_moe(xin_b.view(0, uint64_t(bk) * D * 2), out_b.view(0, uint64_t(bk) * D * 2),
                                  x_b.view(0, uint64_t(bk) * W * 2), inj_b.view(0, uint64_t(bk) * HC * 2), bk);
        if (st.ok()) st = s.synchronize();
        all_ok = all_ok && st.ok() &&
                 std::memcmp(xin_e.host(), xin_b.host(), static_cast<size_t>(B) * D * 2) == 0 &&
                 std::memcmp(inj_e.host(), inj_b.host(), static_cast<size_t>(B) * HC * 2) == 0 &&
                 std::memcmp(out_e.host(), out_b.host(), static_cast<size_t>(B) * D * 2) == 0 &&
                 std::memcmp(x_e.host(), x_b.host(), static_cast<size_t>(B) * W * 2) == 0 &&
                 x_b.guards_ok() && out_b.guards_ok();
    }
    check(all_ok, "hc_read + moe_layer (hc_fuse) over rows = bucket (B in {1,3,5,8,11,16}) == B sequential R=1 runs (0-bit diff)");
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Kernel parity suites
// ---------------------------------------------------------------------------------------------------------------------
struct Suite {
    uint32_t           trials = 0, failed = 0, mixed_trials = 0;
    std::set<uint16_t> buckets;
    std::string        first_fail;
};

void run_suite(Fix& F, Suite* su, Rng& rng, const std::vector<uint32_t>& P, const std::vector<uint32_t>& Bs,
               uint32_t rotations, bool alt_fallback) {
    for (uint32_t B : Bs) {
        for (uint32_t rot = 0; rot < rotations; ++rot) {
            Trial t;
            t.B        = B;
            t.sep_tail = (rot & 1u) != 0u;
            uint32_t sp = 0;
            for (uint32_t b = 0; b < B; ++b) {
                t.pos[b] = P[(static_cast<size_t>(b) * 5 + rot * 3 + B) % P.size()];
                if (qw4_batch_slot_is_sparse(t.pos[b], F.budget)) ++sp;
            }
            t.use_fallback = alt_fallback && (rot == 1);
            const Result r = run_trial(F, rng, t);
            ++su->trials;
            su->buckets.insert(Qwen4BatchDecodeRunner::bucket_of(B));
            if (sp > 0 && sp < B) ++su->mixed_trials;
            if (!r.ok()) {
                ++su->failed;
                if (su->first_fail.empty()) {
                    su->first_fail = "B=" + std::to_string(B) + " rot=" + std::to_string(rot) + " " + (r.ran ? r.first : r.err) +
                                     (r.guards_ok ? "" : " [guard band corrupted]") + (r.inactive_ok ? "" : " [inactive slot touched]");
                }
            }
        }
    }
}

void report_suite(const char* label, const Suite& su, const Fix& F) {
    check(su.failed == 0, std::string(label) + ": 0-bit diff vs sequential eager on " + std::to_string(su.trials) + " trials" +
                              (su.failed == 0 ? "" : " (first failure: " + su.first_fail + ")"));
    check(su.mixed_trials > 0, std::string(label) + ": " + std::to_string(su.mixed_trials) + " trials mix dense and sparse slots in one batch");
    check(F.runner.graph_captures() == su.buckets.size(),
          std::string(label) + ": graph_captures == " + std::to_string(su.buckets.size()) + " (one per bucket), got " +
              std::to_string(F.runner.graph_captures()));
    check(F.runner.graph_captures() + F.runner.graph_replays() + F.runner.rollback_steps() == su.trials,
          std::string(label) + ": captures + replays (+ rollbacks) == trials (0 recapture across pos jumps / regime flips / B changes)");
}

void test_kernel_suites(CudaDevice& dev) {
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    // (a) budget 512 (default): dense -> sparse at pos 2051; two full layers + dense leg; positions up to 8447.
    {
        std::printf("\n[batched kernels, budget_groups=512, 2 GDN + 2 full layers, dense leg, max_ctx=8448]\n");
        Fix   F(dev, 2, 8448, 512, true, 0xB10C0001ULL);
        Rng   rng(0x1234ULL);
        Suite su;
        const std::vector<uint32_t> P = {0,    1,    2,    3,    4,    7,    63,   64,   65,   200,  2043, 2044, 2046, 2047, 2048,
                                         2049, 2050, 2051, 2052, 2055, 2059, 4095, 4096, 5000, 8188, 8191, 8192, 8195, 8199, 8447};
        run_suite(F, &su, rng, P, {1, 2, 3, 4, 5, 8, 9, 13, 16}, 4, true);
        report_suite("budget 512", su, F);
        check(su.buckets.size() == 5, "budget 512: all five buckets {1,2,4,8,16} exercised");
    }
    // (b) budget 2048 (8K): dense up to pos 8194, sparse from 8195; page / landmark boundaries.
    {
        std::printf("\n[batched kernels, budget_groups=2048, 8188..8200 boundary, max_ctx=8448]\n");
        Fix   F(dev, 2, 8448, 2048, false, 0xB10C0002ULL);
        Rng   rng(0x2345ULL);
        Suite su;
        const std::vector<uint32_t> P = {8187, 8188, 8189, 8190, 8191, 8192, 8193, 8194, 8195, 8196, 8197, 8198,
                                         8199, 8200, 8255, 8256, 8447, 2050, 2051, 100,  63,   64,   3,    0};
        run_suite(F, &su, rng, P, {1, 2, 3, 5, 7, 8, 11, 16}, 3, false);
        report_suite("budget 2048", su, F);
    }
    // (c) long context: positions 32K .. 131071 (Gcap = 32769 landmark groups), one full layer.
    {
        std::printf("\n[batched kernels, budget_groups=512, long context to 131071 (Gcap=32769)]\n");
        Fix   F(dev, 1, 131072, 512, false, 0xB10C0003ULL);
        Rng   rng(0x3456ULL);
        Suite su;
        const std::vector<uint32_t> P = {32767, 32768, 32771,  32772,  65535,  65536,  98303,  98304,  131063, 131067, 131068,
                                         131069, 131070, 131071, 4095,  2051,   2050,   17,     3,      0,      100000, 77777};
        run_suite(F, &su, rng, P, {1, 2, 4, 6, 8, 12, 16}, 3, false);
        report_suite("long ctx", su, F);
        const std::vector<uint32_t> Pmax = {131071};
        Suite                       su2;
        const uint64_t              before = F.runner.graph_captures();
        run_suite(F, &su2, rng, Pmax, {16, 9}, 1, false);
        check(su2.failed == 0 && F.runner.graph_captures() == before, "long ctx: 16 / 9 slots all at pos 131071, 0-bit diff, no recapture" + (su2.failed == 0 ? std::string() : " (" + su2.first_fail + ")"));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. Zero recapture + canaries (explicit): B changes inside one bucket, regime flips per slot, guard bands
// ---------------------------------------------------------------------------------------------------------------------
void test_zero_recapture_and_canaries(CudaDevice& dev) {
    std::printf("\n[zero recapture + canaries]\n");
    Fix F(dev, 1, 8448, 512, false, 0xB10C0004ULL);
    Rng rng(0x4567ULL);
    uint32_t trials = 0, fails = 0, inactive_bad = 0, guard_bad = 0;
    std::set<uint16_t> buckets;
    const std::vector<uint32_t> bs = {1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 9, 11, 13, 16, 3, 1, 5};
    for (uint32_t i = 0; i < bs.size(); ++i) {
        Trial t;
        t.B = bs[i];
        for (uint32_t b = 0; b < t.B; ++b) {
            static const uint32_t kPos[] = {0, 2046, 2047, 2048, 2051, 2052, 3, 200, 8188, 8447, 2050, 4095};
            t.pos[b] = kPos[(b + i) % 12];
        }
        t.sep_tail = (i % 3) == 0;
        const Result r = run_trial(F, rng, t);
        ++trials;
        buckets.insert(Qwen4BatchDecodeRunner::bucket_of(t.B));
        if (!r.ok()) ++fails;
        if (!r.inactive_ok) ++inactive_bad;
        if (!r.guards_ok) ++guard_bad;
    }
    check(fails == 0, "all " + std::to_string(trials) + " trials: 0-bit diff");
    check(inactive_bad == 0, "inactive slots / rows [B, bucket) are bit-identical to their sentinels (never touched)");
    check(guard_bad == 0, "256 B 0xCD guard bands around every buffer intact");
    check(F.runner.graph_captures() == buckets.size() && buckets.size() == 5 &&
              F.runner.graph_captures() + F.runner.graph_replays() == trials,
          "graph_captures == 5 (one per bucket), captures + replays == trials");
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. Multi-step ping-pong sequence test (regression for qsa_tail_in != qsa_tail_out across pos % 4 == 3 completion)
// ---------------------------------------------------------------------------------------------------------------------
void test_multistep_pingpong(CudaDevice& dev) {
    std::printf("\n[multi-step ping-pong sequence (qsa_tail_in <-> qsa_tail_out, conv_in <-> conv_out, ple_in <-> ple_out)]\n");
    Fix      F(dev, 2, 8448, 512, false, 0xB10C0006ULL);
    Rng      rng(0x6789ULL);
    uint32_t B = 7; // non-power-of-two inside bucket 8
    // Starting positions covering dense, 512-group boundary (2049->2054), and sparse (4096->4101), all crossing pos % 4 == 3!
    std::array<uint32_t, kSlots> pos0 = {0, 1, 2048, 2049, 2050, 4096, 8189};

    Status st = F.stream->synchronize();
    check_ok(st, "pre-sync");
    randomize_and_mirror(F, rng);

    const size_t         page_elems = static_cast<size_t>(kPT) * kHk * kHd;
    const size_t         page_bytes = page_elems * 2;
    std::vector<int32_t> pt(F.pages);
    // Give each slot 2 consecutive private write pages so crossing a 64-token page boundary across 6 steps never collides!
    Buf kpool_e = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    Buf vpool_e = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    Buf kpool_g = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    Buf vpool_g = alloc(dev, uint64_t(kHist + 2 * kSlots) * page_bytes);
    fill_bf16(kpool_e.as<uint16_t>(), page_elems * (kHist + 2 * kSlots), rng, 1.0f);
    fill_bf16(vpool_e.as<uint16_t>(), page_elems * (kHist + 2 * kSlots), rng, 1.0f);
    std::memcpy(kpool_g.host(), kpool_e.host(), static_cast<size_t>(kpool_e.bytes));
    std::memcpy(vpool_g.host(), vpool_e.host(), static_cast<size_t>(vpool_e.bytes));
    F.E.kpool = std::move(kpool_e);
    F.E.vpool = std::move(vpool_e);
    F.G.kpool = std::move(kpool_g);
    F.G.vpool = std::move(vpool_g);

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t p = 0; p < F.pages; ++p) pt[p] = static_cast<int32_t>(hist_page(b, p));
        const uint32_t p0 = pos0[b] / kPT;
        pt[p0]            = static_cast<int32_t>(kHist + 2 * b);
        if (p0 + 1 < F.pages) pt[p0 + 1] = static_cast<int32_t>(kHist + 2 * b + 1);
        std::memcpy(F.E.slot[b].pt.host(), pt.data(), pt.size() * 4);
        std::memcpy(F.G.slot[b].pt.host(), pt.data(), pt.size() * 4);
    }

    constexpr uint32_t kSteps = 6; // >= 4 steps guarantees every slot crosses pos % 4 == 3 at least once!
    const uint32_t     bk     = Qwen4BatchDecodeRunner::bucket_of(B);
    const GraphKey     key    = Qwen4BatchDecodeRunner::make_key(B, 0, F.key_flags);
    bool               all_ok = true;

    for (uint32_t step_i = 0; step_i < kSteps && all_ok; ++step_i) {
        const uint32_t parity = step_i & 1u;
        // Fresh per-step activations (WITHOUT resetting slot recurrent / conv / PLE / QSA tail / landmark key state!)
        for (const RowDesc& d : F.descs) {
            Buf& eb = F.E.*(d.buf);
            if (d.kind == Kind::Bf16) fill_bf16(eb.as<uint16_t>(), static_cast<size_t>(eb.bytes / 2), rng, d.scale);
            else if (d.kind == Kind::F32Beta) fill_f32(eb.as<float>(), static_cast<size_t>(eb.bytes / 4), rng, 0.05f, 0.95f);
            else if (d.kind == Kind::F32G) fill_f32(eb.as<float>(), static_cast<size_t>(eb.bytes / 4), rng, -2.0f, -0.01f);
            else if (d.kind == Kind::Out) std::memset(eb.host(), 0x5A, static_cast<size_t>(eb.bytes));
            std::memcpy((F.G.*(d.buf)).host(), eb.host(), static_cast<size_t>(eb.bytes));
        }
        // Poison the destination ping-pong buffers before each step so unwritten slots cannot hide!
        for (uint32_t b = 0; b < B; ++b) {
            Slot& se = F.E.slot[b];
            Slot& sg = F.G.slot[b];
            Buf&  ec_out = parity ? se.conv_in : se.conv_out;
            Buf&  gc_out = parity ? sg.conv_in : sg.conv_out;
            Buf&  ep_out = parity ? se.ple_in : se.ple_out;
            Buf&  gp_out = parity ? sg.ple_in : sg.ple_out;
            Buf&  et_out = parity ? se.tail_in : se.tail_out;
            Buf&  gt_out = parity ? sg.tail_in : sg.tail_out;
            for (Buf* bp : {&ec_out, &gc_out, &ep_out, &gp_out, &et_out, &gt_out}) {
                std::memset(bp->host(), static_cast<int>(0xA0u + step_i), static_cast<size_t>(bp->bytes));
            }
        }

        // E: sequential eager single-sequence step using swapped ping-pong buffers when parity == 1
        for (uint32_t b = 0; b < B && st.ok(); ++b) {
            const uint32_t pos = pos0[b] + step_i;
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
        if (st.ok()) st = F.stream->synchronize();
        if (!st.ok()) { all_ok = false; break; }

        // G: batched step via ONE captured graph (pointers swap in Qw4BatchCtrl every step -> 0 recapture!)
        Qw4BatchCtrl ctrl{};
        ctrl.active_count    = B;
        ctrl.num_full_layers = F.Lf;
        ctrl.step_idx        = ++F.step;
        for (uint32_t b = 0; b < kSlots; ++b) {
            if (b >= B) { ctrl.pos[b] = 0xFFFFFFFFu; ctrl.sparse[b] = 1u; continue; }
            Slot&          sl  = F.G.slot[b];
            const uint32_t pos = pos0[b] + step_i;
            ctrl.pos[b]         = pos;
            ctrl.sparse[b]      = qw4_batch_slot_is_sparse(pos, F.budget) ? 1u : 0u;
            ctrl.page_table[b]  = sl.pt.dev<const int32_t>();
            ctrl.gdn_state[b]   = sl.gdn_state.dev<float>();
            ctrl.gdn_conv_in[b]  = (parity ? sl.conv_out : sl.conv_in).dev<const uint16_t>();
            ctrl.gdn_conv_out[b] = (parity ? sl.conv_in : sl.conv_out).dev<uint16_t>();
            ctrl.ple_ring_in[b]  = (parity ? sl.ple_out : sl.ple_in).dev<const uint16_t>();
            ctrl.ple_ring_out[b] = (parity ? sl.ple_in : sl.ple_out).dev<uint16_t>();
            ctrl.qsa_tail_in[b]  = (parity ? sl.tail_out : sl.tail_in).dev<const uint16_t>();
            ctrl.qsa_tail_out[b] = (parity ? sl.tail_in : sl.tail_out).dev<uint16_t>();
            for (uint32_t f = 0; f < F.Lf; ++f) ctrl.qsa_keys[b][f] = sl.keys[f].dev<uint16_t>();
        }
        st = F.runner.run_step(*F.stream, key, ctrl, [&F, bk]() { return record_batch(F, F.G, F.runner.device_ctrl(), bk); });
        if (st.ok()) st = F.stream->synchronize();
        if (!st.ok()) { all_ok = false; break; }

        // Verify 0-bit diff on active outputs, ping-pong rings, GDN state, KV pool, and QSA landmark keys after EVERY step!
        for (const RowDesc& d : F.descs) {
            const Buf& eb = F.E.*(d.buf);
            const Buf& gb = F.G.*(d.buf);
            for (uint32_t l = 0; l < d.layers; ++l) {
                for (uint32_t b = 0; b < B; ++b) {
                    const size_t off = static_cast<size_t>((static_cast<uint64_t>(l) * kSlots + b) * d.row_bytes);
                    all_ok = all_ok && std::memcmp(eb.host() + off, gb.host() + off, static_cast<size_t>(d.row_bytes)) == 0;
                }
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (const SlotDesc& sd : slot_descs()) {
                const Buf& eb = F.E.slot[b].*(sd.buf);
                const Buf& gb = F.G.slot[b].*(sd.buf);
                all_ok = all_ok && std::memcmp(eb.host(), gb.host(), static_cast<size_t>(eb.bytes)) == 0;
            }
            for (uint32_t f = 0; f < F.Lf; ++f) {
                all_ok = all_ok && std::memcmp(F.E.slot[b].keys[f].host(), F.G.slot[b].keys[f].host(),
                                               static_cast<size_t>(F.E.slot[b].keys[f].bytes)) == 0;
            }
        }
        all_ok = all_ok && std::memcmp(F.E.kpool.host(), F.G.kpool.host(), static_cast<size_t>(F.E.kpool.bytes)) == 0;
        all_ok = all_ok && std::memcmp(F.E.vpool.host(), F.G.vpool.host(), static_cast<size_t>(F.E.vpool.bytes)) == 0;
        all_ok = all_ok && F.side_guards_ok(F.E) && F.side_guards_ok(F.G);
    }
    check(all_ok, "6 consecutive ping-pong steps (crossing pos % 4 == 3 & dense->sparse): 0-bit diff on qsa_keys, qsa_tail, conv, PLE, GDN, KV, attn_out");
    check(F.runner.graph_captures() == 1 && F.runner.graph_replays() == kSteps - 1,
          "ping-pong pointer swap in Qw4BatchCtrl: 1 capture, 5 replays (0 recapture)");
}

// ---------------------------------------------------------------------------------------------------------------------
// 8. Prewarmed cuBLASLt BF16 GEMM (+ HcWrite) & NVFP4 MMA inside Qwen4BatchDecodeRunner CUDA Graph capture
// ---------------------------------------------------------------------------------------------------------------------
void test_batch_tc_and_nvfp4_mma_graph(CudaDevice& dev) {
    std::printf("\n[batch cuBLASLt prewarm + NVFP4 MMA graph capture]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    unsetenv("STATOR_NO_V02_TC_PREFILL");
    unsetenv("STATOR_NO_V03_NVFP4_MMA");
    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "CudaStream::create");
    Qwen4Kernels k;
    check_ok(k.init(dev), "Qwen4Kernels::init");
    Qwen4BatchDecodeRunner runner;
    check_ok(runner.init(dev), "runner.init");

    constexpr uint32_t B = 8u, D = 128u, N = 128u, Hc = 4u, E = 8u, I = 128u, Is = 64u, TopK = 4u;
    Rng                rng(0x70412345ull);
    Buf x      = alloc(dev, uint64_t(B) * D * 2u);
    Buf w      = alloc(dev, uint64_t(N) * D * 2u);
    Buf y      = alloc(dev, uint64_t(B) * N * 2u);
    Buf y_ref  = alloc(dev, uint64_t(B) * N * 2u);
    Buf hcx    = alloc(dev, uint64_t(B) * Hc * N * 2u);
    Buf inj    = alloc(dev, uint64_t(B) * Hc * 2u);
    fill_bf16(x.as<uint16_t>(), size_t(B) * D, rng, 0.25f);
    fill_bf16(w.as<uint16_t>(), size_t(N) * D, rng, 0.125f);
    fill_bf16(hcx.as<uint16_t>(), size_t(B) * Hc * N, rng, 0.25f);
    fill_bf16(inj.as<uint16_t>(), size_t(B) * Hc, rng, 0.5f);

    Bf16GemvArgs g{};
    g.x = x.view(); g.w = w.view(); g.y = y.view(); g.hc_x = hcx.view(); g.hc_inj = inj.view();
    g.rows = B; g.n = N; g.k = D; g.hc_fuse = true; g.hc_count = Hc;
    Status pw_err;
    check(prefill::prewarm_bf16_gemm(*stream, g, &pw_err) && pw_err.ok(), "prewarm_bf16_gemm caches heuristic outside capture");

    // Zero-initialized valid NVFP4 weights -> fast grouping + BM=32/64 mma.sync capture test.
    Buf wg = alloc(dev, uint64_t(E) * I * (D / 2u));
    Buf wu = alloc(dev, uint64_t(E) * I * (D / 2u));
    Buf wd = alloc(dev, uint64_t(E) * D * (I / 2u));
    Buf ag = alloc(dev, nvfp4::Nvfp4ExpertWeights::total_aux_bytes(E, I, D));
    Buf au = alloc(dev, nvfp4::Nvfp4ExpertWeights::total_aux_bytes(E, I, D));
    Buf ad = alloc(dev, nvfp4::Nvfp4ExpertWeights::total_aux_bytes(E, D, I));
    Buf wr = alloc(dev, uint64_t(E) * D * 2u), wsg = alloc(dev, uint64_t(Is) * D * 2u);
    Buf wsu = alloc(dev, uint64_t(Is) * D * 2u), wsd = alloc(dev, uint64_t(D) * Is * 2u);
    Buf wss = alloc(dev, uint64_t(D) * 2u);
    Buf m_lg = alloc(dev, uint64_t(B) * E * 2u), m_id = alloc(dev, uint64_t(B) * TopK * 4u);
    Buf m_wt = alloc(dev, uint64_t(B) * TopK * 2u), m_pr = alloc(dev, uint64_t(B) * E * 4u);
    Buf m_un = alloc(dev, uint64_t(B) * TopK * 4u), m_uc = alloc(dev, 16u);
    Buf m_h = alloc(dev, uint64_t(B) * TopK * I * 2u), m_ye = alloc(dev, uint64_t(B) * TopK * D * 2u);
    Buf m_sg = alloc(dev, uint64_t(B) * Is * 2u), m_su = alloc(dev, uint64_t(B) * Is * 2u);
    Buf m_sh = alloc(dev, uint64_t(B) * Is * 2u), m_so = alloc(dev, uint64_t(B) * D * 2u);
    Buf m_sgt = alloc(dev, uint64_t(B) * 2u), m_out = alloc(dev, uint64_t(B) * D * 2u);
    Buf g_ws = alloc(dev, nvfp4::nvfp4_group_ws_bytes(B, TopK, E));

    nvfp4::Nvfp4ExpertWeights ew{};
    check_ok(nvfp4::Nvfp4ExpertWeights::bind_stacked(wg.view(), ag.view(), wu.view(), au.view(), wd.view(), ad.view(),
                                                     E, D, I, &ew),
             "bind_stacked NVFP4");
    Bf16GemvArgs shg{x.view(), wsg.view(), m_sg.view(), {}, {}, B, Is, D, 0, 0, false, false, 4, 0, 0};
    Bf16GemvArgs shu{x.view(), wsu.view(), m_su.view(), {}, {}, B, Is, D, 0, 0, false, false, 4, 0, 0};
    Bf16GemvArgs shd{m_sh.view(), wsd.view(), m_so.view(), {}, {}, B, D, Is, 0, 0, false, false, 4, 0, 0};
    check(prefill::prewarm_bf16_gemm(*stream, shg) && prefill::prewarm_bf16_gemm(*stream, shu) &&
              prefill::prewarm_bf16_gemm(*stream, shd),
          "prewarm shared expert GEMMs");

    nvfp4::Nvfp4MoeLayerArgs ma{};
    ma.x = x.view(); ma.w_router = wr.view(); ma.experts = ew; ma.w_sh_gate = wsg.view(); ma.w_sh_up = wsu.view();
    ma.w_sh_down = wsd.view(); ma.w_sh_gate_scalar = wss.view(); ma.shared_ff = Is;
    ma.logits = m_lg.view(); ma.ids = m_id.view(); ma.weights = m_wt.view(); ma.probs = m_pr.view();
    ma.union_ids = m_un.view(); ma.union_count = m_uc.view(); ma.h = m_h.view(); ma.y_experts = m_ye.view();
    ma.sh_g = m_sg.view(); ma.sh_u = m_su.view(); ma.sh_h = m_sh.view(); ma.sh_out = m_so.view();
    ma.sh_gate = m_sgt.view(); ma.out = m_out.view(); ma.hc_x = hcx.view(); ma.hc_inj = inj.view();
    ma.rows = B; ma.top_k = TopK; ma.hc_fuse = true; ma.hc_count = Hc;

    // Eager TC reference for GEMM leg before graph capture.
    Bf16GemvArgs g_ref = g;
    g_ref.hc_fuse = false;
    g_ref.y = y_ref.view();
    Status e_tc;
    check(prefill::prefill_bf16_gemm(*stream, g_ref, &e_tc) && e_tc.ok(), "eager prefill_bf16_gemm");
    check_ok(stream->synchronize(), "sync eager ref");

    const GraphKey key = Qwen4BatchDecodeRunner::make_key(B, 0, 1);
    Qw4BatchCtrl   c{};
    c.active_count = B;
    c.num_full_layers = 1;
    int rb = 0;
    auto rec = [&]() -> Status {
        Status pe;
        if (!prefill::prefill_bf16_gemm(*stream, g, &pe)) {
            return pe.ok() ? Status::Err(ErrorCode::Unsupported, "gemm not handled") : pe;
        }
        Status ne;
        if (!nvfp4::nvfp4_moe_mma(k, *stream, ma, g_ws.view(), &ne)) {
            return ne.ok() ? Status::Err(ErrorCode::Unsupported, "nvfp4_moe_mma not handled") : ne;
        }
        return Status::Ok();
    };
    auto fb = [&]() -> Status { ++rb; return Status::Ok(); };
    for (uint32_t s = 0; s < 4u; ++s) {
        c.step_idx = s;
        check_ok(runner.run_step(*stream, key, c, rec, fb), "batch TC+NVFP4 graph step");
    }
    check_ok(stream->synchronize(), "sync batch TC+NVFP4 steps");
    check(rb == 0 && runner.rollback_steps() == 0 && runner.graph_captures() == 1 && runner.graph_replays() == 3,
          "cuBLASLt + NVFP4 MMA captured cleanly: 1 capture, 3 replays, 0 rollbacks");
    check(std::memcmp(y.host(), y_ref.host(), static_cast<size_t>(B) * N * 2u) == 0,
          "captured cuBLASLt y matches eager cuBLASLt bitwise");
}

// ---------------------------------------------------------------------------------------------------------------------
// 9. Regression: bucket=16 (B in {9, 12, 16}) decode_batch + lm_head + st_dispatch_sample_greedy inside
//    Qwen4BatchDecodeRunner CUDA Graph capture & replay == B sequential R=1 decode (0-bit diff on logits & tokens).
// ---------------------------------------------------------------------------------------------------------------------
void test_bucket16_greedy_sampler_graph(CudaDevice& dev) {
    std::printf("\n[regression: bucket=16 (B in {9,12,16}) decode_batch + st_dispatch_sample_greedy graph capture/replay]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");

    constexpr uint32_t kLmK           = kHq * kHd; // 256 (% 8 == 0, 16 B aligned)
    constexpr uint32_t kLmVocabReal   = 1003u;
    constexpr uint32_t kLmVocabPadded = 1024u;
    constexpr uint32_t kBucket16      = 16u;
    constexpr float    kPadInf        = std::numeric_limits<float>::infinity();

    Fix F(dev, /*Lf_=*/2u, /*max_ctx_=*/8448u, /*budget_=*/512u, /*dense_=*/true, /*seed=*/0xC16B1601ULL);
    Rng rng(0xC16B1602ULL);

    Buf w_lm     = alloc(dev, uint64_t(kLmVocabReal) * kLmK * 2u);
    Buf logits_e = alloc(dev, uint64_t(kSlots) * kLmVocabPadded * 4u);
    Buf logits_g = alloc(dev, uint64_t(kSlots) * kLmVocabPadded * 4u);
    Buf toks_e   = alloc(dev, uint64_t(kSlots) * 4u);
    Buf toks_g   = alloc(dev, uint64_t(kSlots) * 4u);
    fill_bf16(w_lm.as<uint16_t>(), static_cast<size_t>(kLmVocabReal) * kLmK, rng, 0.5f);

    const uint32_t last_f   = F.Lf - 1u;
    const uint64_t aout_off = uint64_t(last_f) * kSlots * kLmK * 2u;

    auto lm_head_and_greedy = [&](const BufferView& aout_rows, const BufferView& logits_rows,
                                  const BufferView& tok_rows, uint32_t rows) -> Status {
        Bf16GemvArgs lm{};
        lm.x        = aout_rows;
        lm.w        = w_lm.view();
        lm.y        = logits_rows;
        lm.rows     = rows;
        lm.n        = kLmVocabReal;
        lm.k        = kLmK;
        lm.x_stride = kLmK;
        lm.y_stride = kLmVocabPadded;
        lm.out_f32  = true;
        TRY_ST(F.k.bf16_gemv(*F.stream, lm));

        SamplerDispatchParams sp{};
        sp.logits_f32     = logits_rows;
        sp.out_tokens_i32 = tok_rows;
        sp.rows           = rows;
        sp.vocab_real     = kLmVocabReal;
        sp.vocab_stride   = kLmVocabPadded;
        return st_dispatch_sample_greedy(*F.stream, sp);
    };

    const std::vector<uint32_t> kPos = {0u,    3u,    63u,   64u,   2047u, 2048u, 2050u,
                                        2051u, 2055u, 4095u, 4096u, 8191u, 8195u, 8447u};
    const uint32_t              kBs[]     = {9u, 12u, 16u};
    constexpr uint32_t          kRepsPerB = 2u;

    uint32_t          trials     = 0u;
    uint32_t          tok_mism   = 0u;
    uint32_t          logit_mism = 0u;
    uint32_t          range_bad  = 0u;
    uint32_t          guard_bad  = 0u;
    uint32_t          rb_calls   = 0u;
    std::set<int32_t> unique_toks;
    std::string       first_err;

    const size_t         page_elems = static_cast<size_t>(kPT) * kHk * kHd;
    std::vector<int32_t> pt(F.pages);

    for (const uint32_t B : kBs) {
        check(Qwen4BatchDecodeRunner::bucket_of(B) == kBucket16, "bucket_of(" + std::to_string(B) + ") == 16");
        for (uint32_t rep = 0u; rep < kRepsPerB; ++rep) {
            Trial t;
            t.B        = B;
            t.sep_tail = (rep & 1u) != 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                t.pos[b] = kPos[(static_cast<size_t>(b) * 3u + rep * 5u + B) % kPos.size()];
            }

            Status st = F.stream->synchronize();
            if (!st.ok()) { first_err = "pre-sync: " + st.message; break; }

            randomize_and_mirror(F, rng);
            int32_t ids[kSlots];
            for (uint32_t b = 0u; b < kSlots; ++b) ids[b] = (b < B) ? static_cast<int32_t>(rng.below(kVocab)) : 0;
            std::memcpy(F.eids.host(), ids, sizeof(ids));
            std::memcpy(F.dids.host(), ids, sizeof(ids));

            for (uint32_t b = 0u; b < kSlots; ++b) {
                const uint32_t pos = (b < B) ? t.pos[b] : 0u;
                for (uint32_t p = 0u; p < F.pages; ++p) pt[p] = static_cast<int32_t>(hist_page(b, p));
                pt[pos / kPT] = static_cast<int32_t>(kHist + b);
                std::memcpy(F.E.slot[b].pt.host(), pt.data(), pt.size() * 4u);
                std::memcpy(F.G.slot[b].pt.host(), pt.data(), pt.size() * 4u);
                int32_t* pp = F.posE.as<int32_t>() + b * 4u;
                pp[0] = pp[1] = pp[2] = static_cast<int32_t>(pos);
            }
            for (Side* S : {&F.E, &F.G}) {
                std::memcpy(S->kpool.as<uint16_t>() + page_elems * kHist, F.m_wk.data(), F.m_wk.size() * 2u);
                std::memcpy(S->vpool.as<uint16_t>() + page_elems * kHist, F.m_wv.data(), F.m_wv.size() * 2u);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                if ((t.pos[b] % 4u) != 3u) continue;
                const uint32_t g = t.pos[b] / 4u;
                for (uint32_t f = 0u; f < F.Lf; ++f) {
                    const uint16_t salt = static_cast<uint16_t>(((b * 16u + f + 1u) * 37u) & 0x7Fu);
                    for (Side* S : {&F.E, &F.G}) {
                        uint16_t* dst = S->slot[b].keys[f].as<uint16_t>() + static_cast<size_t>(g) * kQD;
                        for (uint32_t d = 0u; d < kQD; ++d) {
                            dst[d] = static_cast<uint16_t>(F.key_tpl[static_cast<size_t>(g) * kQD + d] ^ salt);
                        }
                    }
                }
            }
            // Poison logits padding [kLmVocabReal, kLmVocabPadded) with +inf and output tokens with -99.
            for (Buf* lb : {&logits_e, &logits_g}) {
                float* lp = lb->as<float>();
                for (uint32_t r = 0u; r < kSlots; ++r) {
                    for (uint32_t c = 0u; c < kLmVocabPadded; ++c) {
                        lp[static_cast<size_t>(r) * kLmVocabPadded + c] = (c < kLmVocabReal) ? -1234.0f : kPadInf;
                    }
                }
            }
            for (uint32_t b = 0u; b < kSlots; ++b) {
                toks_e.as<int32_t>()[b] = -99;
                toks_g.as<int32_t>()[b] = -99;
            }

            // Side E: B sequential R = 1 eager decodes + lm_head + greedy sampler.
            for (uint32_t b = 0u; b < B && st.ok(); ++b) {
                st = eager_seq(F, F.E, b, t.pos[b], t.sep_tail);
                if (st.ok()) {
                    st = lm_head_and_greedy(
                        F.E.aout.view(aout_off + uint64_t(b) * kLmK * 2u, uint64_t(kLmK) * 2u),
                        logits_e.view(uint64_t(b) * kLmVocabPadded * 4u, uint64_t(kLmVocabPadded) * 4u),
                        toks_e.view(uint64_t(b) * 4u, 4u), 1u);
                }
            }
            if (st.ok()) st = F.stream->synchronize();
            if (!st.ok()) { first_err = "eager B=" + std::to_string(B) + ": " + st.message; break; }

            // Side G: single bucket=16 CUDA Graph step (decode_batch + lm_head + st_dispatch_sample_greedy(rows=16)).
            const Qw4BatchCtrl ctrl = make_ctrl(F, t);
            const GraphKey     key  = Qwen4BatchDecodeRunner::make_key(B, 0u, static_cast<uint8_t>(F.key_flags | 0x40u));
            auto rec = [&]() -> Status {
                TRY_ST(record_batch(F, F.G, F.runner.device_ctrl(), kBucket16));
                return lm_head_and_greedy(
                    F.G.aout.view(aout_off, uint64_t(kBucket16) * kLmK * 2u),
                    logits_g.view(0, uint64_t(kBucket16) * kLmVocabPadded * 4u),
                    toks_g.view(0, uint64_t(kBucket16) * 4u), kBucket16);
            };
            auto fb = [&]() -> Status { ++rb_calls; return Status::Ok(); };
            st = F.runner.run_step(*F.stream, key, ctrl, rec, fb);
            if (st.ok()) st = F.stream->synchronize();
            if (!st.ok()) { first_err = "batched B=" + std::to_string(B) + ": " + st.message; break; }

            ++trials;
            const int32_t* te = toks_e.as<int32_t>();
            const int32_t* tg = toks_g.as<int32_t>();
            for (uint32_t b = 0u; b < B; ++b) {
                if (tg[b] < 0 || static_cast<uint32_t>(tg[b]) >= kLmVocabReal) {
                    ++range_bad;
                }
                unique_toks.insert(tg[b]);
                if (tg[b] != te[b]) {
                    ++tok_mism;
                    if (first_err.empty()) {
                        first_err = "B=" + std::to_string(B) + " rep=" + std::to_string(rep) +
                                    " slot=" + std::to_string(b) + " got=" + std::to_string(tg[b]) +
                                    " want=" + std::to_string(te[b]);
                    }
                }
                const size_t loff = static_cast<size_t>(b) * kLmVocabPadded * 4u;
                if (std::memcmp(logits_e.host() + loff, logits_g.host() + loff,
                                static_cast<size_t>(kLmVocabReal) * 4u) != 0) {
                    ++logit_mism;
                    if (first_err.empty()) {
                        first_err = "logit diff at B=" + std::to_string(B) + " rep=" + std::to_string(rep) +
                                    " slot=" + std::to_string(b);
                    }
                }
            }
            if (!F.side_guards_ok(F.E) || !F.side_guards_ok(F.G) || !w_lm.guards_ok() ||
                !logits_e.guards_ok() || !logits_g.guards_ok() || !toks_e.guards_ok() || !toks_g.guards_ok()) {
                ++guard_bad;
            }
        }
    }

    const uint32_t expected_trials = 3u * kRepsPerB;
    check(trials == expected_trials && first_err.empty(),
          "bucket=16 (B in {9,12,16}) decode_batch + st_dispatch_sample_greedy ran all " +
              std::to_string(expected_trials) + " trials without error" +
              (first_err.empty() ? std::string() : " (" + first_err + ")"));
    check(tok_mism == 0u && logit_mism == 0u,
          "bucket=16 (B in {9,12,16}): 0-bit diff on F32 logits and greedy tokens vs B=1 sequential decode");
    check(range_bad == 0u && unique_toks.size() > 1u,
          "bucket=16: all tokens in [0, vocab_real) (padding +inf ignored) and non-trivial (" +
              std::to_string(unique_toks.size()) + " distinct ids)");
    check(guard_bad == 0u, "bucket=16: all 256 B guard bands intact");
    check(rb_calls == 0u && F.runner.rollback_steps() == 0u && F.runner.graph_captures() == 1u &&
              F.runner.graph_replays() == expected_trials - 1u,
          "bucket=16: 1 CUDA Graph capture, " + std::to_string(expected_trials - 1u) +
              " replays across B in {9,12,16}, 0 rollbacks");
}

// ---------------------------------------------------------------------------------------------------------------------
// 10. Batch FP8 HeadScreen: qw4_head_screen_batch (buckets 2, 4, 8, 16, partial active_count, non-8 V,
//     candidate-overflow fallback, STATOR_NO_V02_HEAD_SCREEN=1 fallback) inside Qwen4BatchDecodeRunner graph == eager.
// ---------------------------------------------------------------------------------------------------------------------
void test_batch_headscreen_exact_and_graph(CudaDevice& dev) {
    std::printf("\n[regression: qw4_head_screen_batch (buckets 2/4/8/16, partial B, overflow, no-screen fallback)]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");

    constexpr uint32_t V = 1003u; // non-8 aligned
    constexpr uint32_t D = 256u;  // % 16 == 0
    Rng rng(0xB47C45E1ULL);

    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "create stream for batch HeadScreen");
    Qwen4Kernels k;
    check_ok(k.init(dev), "k.init");

    Buf lm_head = alloc(dev, uint64_t(V) * D * 2u);
    Buf x       = alloc(dev, uint64_t(kMaxBatchDecode) * D * 2u);
    Buf logits  = alloc(dev, uint64_t(kMaxBatchDecode) * V * 4u);
    Buf tok_ref = alloc(dev, uint64_t(kMaxBatchDecode) * 4u);
    Buf tok_hs  = alloc(dev, uint64_t(kMaxBatchDecode) * 4u);

    fill_bf16(lm_head.as<uint16_t>(), static_cast<size_t>(V) * D, rng, 0.5f);
    // Inject an exact-tie pair on rows 17 and 501 (lowest row 17 must win)
    std::memcpy(lm_head.as<uint16_t>() + 501u * D, lm_head.as<uint16_t>() + 17u * D, D * 2u);

    HeadScreenState hs;
    check_ok(head_screen_build(dev, *stream, lm_head.view(), V, D, &hs), "head_screen_build(V=1003, D=256)");

    Qwen4BatchDecodeRunner runner;
    check_ok(runner.init(dev), "runner.init");

    const uint32_t kTestBs[] = {1u, 2u, 3u, 4u, 5u, 8u, 11u, 16u};
    uint32_t       mismatches = 0u;
    uint32_t       guard_bad  = 0u;
    uint32_t       trials     = 0u;

    for (const uint32_t noscreen : {0u, 1u}) {
        if (noscreen != 0u) setenv("STATOR_NO_V02_HEAD_SCREEN", "1", 1);
        else unsetenv("STATOR_NO_V02_HEAD_SCREEN");

        for (const uint32_t overflow_zero_x : {0u, 1u}) {
            for (const uint32_t B : kTestBs) {
                const uint16_t bucket = Qwen4BatchDecodeRunner::bucket_of(B);
                const uint16_t bkt    = bucket == 1u ? 2u : bucket; // qw4_head_screen_batch supports 1..16 (graph uses >=2)
                for (uint32_t b = 0u; b < bkt; ++b) {
                    uint16_t* xb = x.as<uint16_t>() + static_cast<size_t>(b) * D;
                    if (b < B) {
                        if (overflow_zero_x != 0u && (b & 1u) == 0u) {
                            std::memset(xb, 0, D * 2u); // forces all V rows to score 0 => num_cand > 64 overflow
                        } else {
                            fill_bf16(xb, D, rng, 0.7f);
                        }
                    } else {
                        fill_bf16(xb, D, rng, 1.5f); // inactive rows must be ignored
                    }
                    tok_ref.as<int32_t>()[b] = -123;
                    tok_hs.as<int32_t>()[b]  = -456;
                }

                // Sequential IEEE-strict greedy reference
                for (uint32_t b = 0u; b < B; ++b) {
                    Bf16GemvArgs ga{};
                    ga.x       = x.view(uint64_t(b) * D * 2u, uint64_t(D) * 2u);
                    ga.w       = lm_head.view();
                    ga.y       = logits.view(uint64_t(b) * V * 4u, uint64_t(V) * 4u);
                    ga.rows    = 1u;
                    ga.n       = V;
                    ga.k       = D;
                    ga.out_f32 = true;
                    check_ok(k.bf16_gemv(*stream, ga), "ref bf16_gemv");
                    SamplerDispatchParams sp{};
                    sp.logits_f32     = ga.y;
                    sp.out_tokens_i32 = tok_ref.view(uint64_t(b) * 4u, 4u);
                    sp.rows           = 1u;
                    sp.vocab_real     = V;
                    sp.vocab_stride   = V;
                    check_ok(st_dispatch_sample_greedy(*stream, sp), "ref greedy");
                }
                check_ok(stream->synchronize(), "sync batch HeadScreen ref");

                Qw4BatchCtrl ctrl{};
                ctrl.active_count = B;
                ctrl.step_idx     = trials;
                const uint8_t flags = static_cast<uint8_t>(noscreen ? 0x10u : 0x20u);
                const GraphKey key{kBatchDecodeStepKind, 1u, bkt, 0u, flags};
                auto rec = [&]() -> Status {
                    return qw4_head_screen_batch(*stream, hs, runner.device_ctrl(), lm_head.view(),
                                                 x.view(0, uint64_t(bkt) * D * 2u), bkt,
                                                 tok_hs.view(0, uint64_t(bkt) * 4u));
                };
                check_ok(runner.run_step(*stream, key, ctrl, rec), "runner.run_step batch HeadScreen");
                check_ok(stream->synchronize(), "sync batch HeadScreen");

                ++trials;
                for (uint32_t b = 0u; b < B; ++b) {
                    if (tok_hs.as<int32_t>()[b] != tok_ref.as<int32_t>()[b]) {
                        ++mismatches;
                    }
                }
                for (uint32_t b = B; b < bkt; ++b) {
                    if (tok_hs.as<int32_t>()[b] != -456) ++guard_bad; // inactive slot must stay untouched
                }
                if (!x.guards_ok() || !tok_hs.guards_ok()) ++guard_bad;
            }
        }
    }
    unsetenv("STATOR_NO_V02_HEAD_SCREEN");
    check(mismatches == 0u, "qw4_head_screen_batch: 0 token mismatches across " + std::to_string(trials) +
                                " trials (buckets 2/4/8/16, partial B, overflow, no-screen fallback)");
    check(guard_bad == 0u, "qw4_head_screen_batch: inactive slots and 256 B guard bands untouched");
    check(runner.graph_captures() == 8u && runner.graph_replays() == trials - 8u,
          "qw4_head_screen_batch: captured 4 buckets x 2 modes (8 graphs) and replayed remaining trials");
}

// ---------------------------------------------------------------------------------------------------------------------
// 11. v0.11.0 256-thread GDN recurrent parity + STATOR_NO_V11_GDN_FAST=1 dynamic rollback (B = 1..16)
// ---------------------------------------------------------------------------------------------------------------------
void test_gdn_v11_fast_and_rollback(CudaDevice& dev) {
    std::printf("\n[v0.11.0 256T GDN recurrent == eager == replay + STATOR_NO_V11_GDN_FAST=1 rollback (B=1..16)]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    unsetenv("STATOR_NO_V11_GDN_FAST");

    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "create stream for GDN v0.11.0 test");
    Qwen4Kernels k;
    check_ok(k.init(dev), "k.init");
    Qwen4BatchDecodeRunner runner;
    check_ok(runner.init(dev), "runner.init");

    constexpr uint32_t kHv = 4u, kHk = 2u;
    constexpr uint32_t kQkvW  = (2u * kHk + kHv) * QW4_GDN_DK;
    constexpr uint32_t kQkvSt = kQkvW + 3u; // odd stride exercises unaligned BF16 pairs
    constexpr uint32_t kOutW  = kHv * QW4_GDN_DV;
    constexpr uint32_t kOutSt = kOutW + 1u;
    constexpr uint64_t kStFloats = uint64_t(kHv) * QW4_GDN_DK * QW4_GDN_DV;
    constexpr uint64_t kStBytes  = kStFloats * 4u;

    Rng rng(0x1100C0DEULL);
    Buf qkv   = alloc(dev, uint64_t(kSlots) * kQkvSt * 2u + 8u);
    Buf beta  = alloc(dev, uint64_t(kSlots) * kHv * 4u);
    Buf gg    = alloc(dev, uint64_t(kSlots) * kHv * 4u);
    Buf out_e   = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 8u);
    Buf out_b   = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 8u);
    Buf out_256 = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 8u);
    std::vector<Buf> st_e, st_b, st_init, st_256;
    for (uint32_t b = 0; b < kSlots; ++b) {
        st_e.push_back(alloc(dev, kStBytes + 8u));
        st_b.push_back(alloc(dev, kStBytes + 8u));
        st_init.push_back(alloc(dev, kStBytes + 8u));
        st_256.push_back(alloc(dev, kStBytes + 8u));
    }

    const uint32_t kBs[] = {1u, 2u, 3u, 5u, 8u, 9u, 13u, 16u};
    uint32_t       mism_256 = 0u, mism_128 = 0u, inactive_bad = 0u, guard_bad = 0u, tol_bad = 0u, run_err = 0u;
    uint32_t       trials = 0u;

    for (const uint32_t B : kBs) {
        const uint16_t bk     = Qwen4BatchDecodeRunner::bucket_of(B);
        const uint64_t st_off = (B == 3u || B == 13u) ? 4u : 0u; // test both 8B-aligned and 4B-unaligned state
        fill_bf16(qkv.as<uint16_t>(), size_t(kSlots) * kQkvSt, rng, 1.2f);
        fill_f32(beta.as<float>(), size_t(kSlots) * kHv, rng, 0.05f, 0.95f);
        fill_f32(gg.as<float>(), size_t(kSlots) * kHv, rng, -2.0f, -0.01f);
        for (uint32_t b = 0; b < kSlots; ++b) {
            fill_f32(reinterpret_cast<float*>(st_init[b].host() + st_off), size_t(kStFloats), rng, -0.4f, 0.4f);
        }

        // Run both fast (256T) and rollback (128T) via runner CUDA Graphs + eager R=1 reference.
        for (const bool rollback : {false, true}) {
            if (rollback) setenv("STATOR_NO_V11_GDN_FAST", "1", 1);
            else unsetenv("STATOR_NO_V11_GDN_FAST");

            for (uint32_t b = 0; b < kSlots; ++b) {
                std::memcpy(st_e[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
                std::memcpy(st_b[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
            }
            std::memset(out_e.host(), 0x5A, size_t(out_e.bytes));
            std::memset(out_b.host(), 0x5A, size_t(out_b.bytes));

            Status st = Status::Ok();
            for (uint32_t b = 0; b < B && st.ok(); ++b) {
                GdnRecurrentArgs ga{};
                ga.qkv        = qkv.view(uint64_t(b) * kQkvSt * 2u, uint64_t(kQkvW) * 2u);
                ga.beta       = beta.view(uint64_t(b) * kHv * 4u, uint64_t(kHv) * 4u);
                ga.g          = gg.view(uint64_t(b) * kHv * 4u, uint64_t(kHv) * 4u);
                ga.state_in   = st_e[b].view(st_off, kStBytes);
                ga.state_out  = st_e[b].view(st_off, kStBytes);
                ga.out        = out_e.view(uint64_t(b) * kOutSt * 2u, uint64_t(kOutW) * 2u);
                ga.rows       = 1u;
                ga.hv         = kHv;
                ga.hk         = kHk;
                ga.qkv_stride = kQkvW;
                ga.write_out  = true;
                st            = k.gdn_recurrent(*stream, ga);
            }
            if (st.ok()) st = stream->synchronize();
            if (!st.ok()) ++run_err;

            Qw4BatchCtrl ctrl{};
            ctrl.active_count    = B;
            ctrl.num_full_layers = 1u;
            ctrl.step_idx        = ++trials;
            for (uint32_t b = 0; b < B; ++b) {
                ctrl.gdn_state[b] = reinterpret_cast<float*>(st_b[b].dev<uint8_t>() + st_off);
            }
            const GraphKey key{kBatchDecodeStepKind, 1u, bk, 0u, static_cast<uint8_t>(rollback ? 0x31u : 0x30u)};
            auto           rec = [&]() -> Status {
                BatchGdnRecurrentArgs bga{};
                bga.qkv           = qkv.view();
                bga.beta          = beta.view();
                bga.g             = gg.view();
                bga.out           = out_b.view();
                bga.batch_bucket  = bk;
                bga.gdn_layer_idx = 0u;
                bga.hv            = kHv;
                bga.hk            = kHk;
                bga.qkv_stride    = kQkvSt;
                bga.beta_stride   = kHv;
                bga.g_stride      = kHv;
                bga.out_stride    = kOutSt;
                bga.write_out     = true;
                return qw4_batch_gdn_recurrent(*stream, runner.device_ctrl(), bga);
            };
            st = runner.run_step(*stream, key, ctrl, rec);
            if (st.ok()) st = stream->synchronize();
            if (!st.ok()) ++run_err;

            for (uint32_t b = 0; b < B; ++b) {
                const bool oeq = std::memcmp(out_e.host() + uint64_t(b) * kOutSt * 2u,
                                             out_b.host() + uint64_t(b) * kOutSt * 2u, size_t(kOutW) * 2u) == 0;
                const bool seq = std::memcmp(st_e[b].host() + st_off, st_b[b].host() + st_off, size_t(kStBytes)) == 0;
                if (!oeq || !seq) {
                    if (rollback) ++mism_128;
                    else ++mism_256;
                }
            }
            for (uint32_t b = B; b < bk; ++b) {
                if (std::memcmp(st_b[b].host(), st_init[b].host(), size_t(st_b[b].bytes)) != 0) ++inactive_bad;
                for (uint32_t i = 0; i < kOutW * 2u; ++i) {
                    if (out_b.host()[uint64_t(b) * kOutSt * 2u + i] != 0x5A) {
                        ++inactive_bad;
                        break;
                    }
                }
            }
            if (!rollback) {
                std::memcpy(out_256.host(), out_b.host(), size_t(out_b.bytes));
                for (uint32_t b = 0; b < B; ++b) {
                    std::memcpy(st_256[b].host(), st_b[b].host(), size_t(st_b[b].bytes));
                }
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    const float* f256 = reinterpret_cast<const float*>(st_256[b].host() + st_off);
                    const float* f128 = reinterpret_cast<const float*>(st_b[b].host() + st_off);
                    for (uint64_t i = 0; i < kStFloats; ++i) {
                        if (std::fabs(f256[i] - f128[i]) > 1e-5f) {
                            ++tol_bad;
                            break;
                        }
                    }
                    const uint16_t* o256 = out_256.as<uint16_t>() + uint64_t(b) * kOutSt;
                    const uint16_t* o128 = out_b.as<uint16_t>() + uint64_t(b) * kOutSt;
                    auto            bf2f = [](uint16_t h) {
                        float    f = 0.0f;
                        uint32_t u = uint32_t(h) << 16;
                        std::memcpy(&f, &u, 4);
                        return f;
                    };
                    for (uint32_t i = 0; i < kOutW; ++i) {
                        if (std::fabs(bf2f(o256[i]) - bf2f(o128[i])) > 1e-2f) {
                            ++tol_bad;
                            break;
                        }
                    }
                }
            }
            if (!qkv.guards_ok() || !out_e.guards_ok() || !out_b.guards_ok()) ++guard_bad;
            for (uint32_t b = 0; b < kSlots; ++b) {
                if (!st_e[b].guards_ok() || !st_b[b].guards_ok()) ++guard_bad;
            }
        }
    }
    unsetenv("STATOR_NO_V11_GDN_FAST");
    check(run_err == 0u, "qw4_batch_gdn_recurrent v0.11.0 trials executed cleanly");
    check(mism_256 == 0u && mism_128 == 0u,
          "qw4_batch_gdn_recurrent == R=1 eager (0-bit diff) in both 256T fast and 128T rollback across B=1..16");
    check(tol_bad == 0u, "256T fast vs 128T rollback within FP32 <= 1e-5 / BF16 <= 1e-2 across B=1..16");
    check(inactive_bad == 0u && guard_bad == 0u, "inactive slots and 256 B guard bands untouched");
}

// ---------------------------------------------------------------------------------------------------------------------
// 12. v0.12.0 float4 4-column batch GDN recurrent 0-bit parity vs STATOR_NO_V12_BATCH_GDN_F4=1 (B = 4, 8, 16)
// ---------------------------------------------------------------------------------------------------------------------
void test_gdn_v12_f4_parity(CudaDevice& dev) {
    std::printf("\n[v0.12.0 float4 batch GDN recurrent == STATOR_NO_V12_BATCH_GDN_F4=1 (0-bit, B=4/8/16)]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    unsetenv("STATOR_NO_V11_GDN_FAST");
    unsetenv("STATOR_NO_V12_BATCH_GDN_F4");
    setenv("STATOR_NO_V13_BATCH_GDN_OCC", "1", 1);

    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "create stream for GDN v0.12.0 float4 test");
    Qwen4BatchDecodeRunner runner;
    check_ok(runner.init(dev), "runner.init");

    constexpr uint32_t kHv       = 4u;
    constexpr uint32_t kHk       = 2u;
    constexpr uint32_t kQkvW     = (2u * kHk + kHv) * QW4_GDN_DK;
    constexpr uint32_t kQkvSt    = kQkvW + 3u;
    constexpr uint32_t kOutW     = kHv * QW4_GDN_DV;
    constexpr uint32_t kOutSt    = kOutW + 2u;
    constexpr uint64_t kStFloats = uint64_t(kHv) * QW4_GDN_DK * QW4_GDN_DV;
    constexpr uint64_t kStBytes  = kStFloats * 4u;

    Rng rng(0x1200F4B4ULL);
    Buf qkv     = alloc(dev, uint64_t(kSlots) * kQkvSt * 2u + 16u);
    Buf beta    = alloc(dev, uint64_t(kSlots) * kHv * 4u);
    Buf gg      = alloc(dev, uint64_t(kSlots) * kHv * 4u);
    Buf out_f4  = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 16u);
    Buf out_f2  = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 16u);
    std::vector<Buf> st_f4, st_f2, st_init;
    for (uint32_t b = 0u; b < kSlots; ++b) {
        st_f4.push_back(alloc(dev, kStBytes + 16u));
        st_f2.push_back(alloc(dev, kStBytes + 16u));
        st_init.push_back(alloc(dev, kStBytes + 16u));
    }

    const uint32_t kBs[]    = {4u, 8u, 16u};
    const uint64_t kStOff[] = {0u, 8u, 4u}; // 16B, 8B, and 4B state alignment
    uint32_t       diffs = 0u, inactive_bad = 0u, guard_bad = 0u, run_err = 0u, trials = 0u;

    for (const uint32_t B : kBs) {
        for (const uint64_t st_off : kStOff) {
            const uint16_t bk = Qwen4BatchDecodeRunner::bucket_of(B);
            fill_bf16(qkv.as<uint16_t>(), size_t(kSlots) * kQkvSt, rng, 1.2f);
            fill_f32(beta.as<float>(), size_t(kSlots) * kHv, rng, 0.05f, 0.95f);
            fill_f32(gg.as<float>(), size_t(kSlots) * kHv, rng, -2.0f, -0.01f);
            for (uint32_t b = 0u; b < kSlots; ++b) {
                fill_f32(reinterpret_cast<float*>(st_init[b].host() + st_off), size_t(kStFloats), rng, -0.4f, 0.4f);
                std::memcpy(st_f4[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
                std::memcpy(st_f2[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
            }
            std::memset(out_f4.host(), 0x5A, size_t(out_f4.bytes));
            std::memset(out_f2.host(), 0x5A, size_t(out_f2.bytes));

            auto run_mode = [&](bool disable_f4, uint8_t key_flag, const Buf& oo, std::vector<Buf>& so) {
                if (disable_f4) setenv("STATOR_NO_V12_BATCH_GDN_F4", "1", 1);
                else unsetenv("STATOR_NO_V12_BATCH_GDN_F4");

                Qw4BatchCtrl ctrl{};
                ctrl.active_count    = B;
                ctrl.num_full_layers = 1u;
                ctrl.step_idx        = ++trials;
                for (uint32_t b = 0u; b < B; ++b) {
                    ctrl.gdn_state[b] = reinterpret_cast<float*>(so[b].dev<uint8_t>() + st_off);
                }
                const GraphKey key{kBatchDecodeStepKind, 1u, bk, 0u, key_flag};
                auto           rec = [&]() -> Status {
                    BatchGdnRecurrentArgs bga{};
                    bga.qkv           = qkv.view();
                    bga.beta          = beta.view();
                    bga.g             = gg.view();
                    bga.out           = oo.view();
                    bga.batch_bucket  = bk;
                    bga.gdn_layer_idx = 0u;
                    bga.hv            = kHv;
                    bga.hk            = kHk;
                    bga.qkv_stride    = kQkvSt;
                    bga.beta_stride   = kHv;
                    bga.g_stride      = kHv;
                    bga.out_stride    = kOutSt;
                    bga.write_out     = true;
                    return qw4_batch_gdn_recurrent(*stream, runner.device_ctrl(), bga);
                };
                Status st = runner.run_step(*stream, key, ctrl, rec);
                if (st.ok()) st = stream->synchronize();
                if (!st.ok()) ++run_err;
            };

            run_mode(false, 0x40u, out_f4, st_f4);
            run_mode(true, 0x41u, out_f2, st_f2);
            // Re-run float4 path to verify dynamic env toggle back on.
            for (uint32_t b = 0u; b < B; ++b) {
                std::memcpy(st_f4[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
            }
            std::memset(out_f4.host(), 0x5A, size_t(out_f4.bytes));
            run_mode(false, 0x40u, out_f4, st_f4);

            for (uint32_t b = 0u; b < B; ++b) {
                if (std::memcmp(out_f4.host() + uint64_t(b) * kOutSt * 2u,
                                out_f2.host() + uint64_t(b) * kOutSt * 2u, size_t(kOutW) * 2u) != 0 ||
                    std::memcmp(st_f4[b].host() + st_off, st_f2[b].host() + st_off, size_t(kStBytes)) != 0) {
                    ++diffs;
                }
            }
            for (uint32_t b = B; b < bk; ++b) {
                if (std::memcmp(st_f4[b].host(), st_init[b].host(), size_t(st_f4[b].bytes)) != 0) ++inactive_bad;
                for (uint32_t i = 0u; i < kOutW * 2u; ++i) {
                    if (out_f4.host()[uint64_t(b) * kOutSt * 2u + i] != 0x5A) {
                        ++inactive_bad;
                        break;
                    }
                }
            }
            if (!qkv.guards_ok() || !out_f4.guards_ok() || !out_f2.guards_ok()) ++guard_bad;
            for (uint32_t b = 0u; b < kSlots; ++b) {
                if (!st_f4[b].guards_ok() || !st_f2[b].guards_ok()) ++guard_bad;
            }
        }
    }
    unsetenv("STATOR_NO_V12_BATCH_GDN_F4");
    unsetenv("STATOR_NO_V13_BATCH_GDN_OCC");
    check(run_err == 0u, "qw4_batch_gdn_recurrent float4 trials executed cleanly");
    check(diffs == 0u,
          "qw4_batch_gdn_recurrent float4 == STATOR_NO_V12_BATCH_GDN_F4=1 (0-bit diff on out and state across B={4,8,16}, 16B/8B/4B state align)");
    check(inactive_bad == 0u && guard_bad == 0u, "float4 inactive slots and 256 B guard bands untouched");
}

// ---------------------------------------------------------------------------------------------------------------------
// 13. v0.13.0 512-thread high-occupancy batch GDN recurrent (STATOR_NO_V13_BATCH_GDN_OCC):
//     * localSizeBytes == 0 across all batch GDN recurrent kernels
//     * 0-bit exact parity ON vs OFF AND vs serial R=1 qw4_gdn_recurrent<8> across B=1..16, Hv=32, Hk=16
//     * 16B/8B/4B state alignment, odd strides, edge values (subnormals, -0, zeros), write_out={true,false},
//       masked inactive slots untouched, live env toggle, and CUDA graph capture/replay with dynamic active_count.
// ---------------------------------------------------------------------------------------------------------------------
void test_gdn_v13_occ_parity(CudaDevice& dev) {
    std::printf("\n[v0.13.0 512T batch GDN recurrent (STATOR_NO_V13_BATCH_GDN_OCC) == OFF == serial <8> (0-bit)]\n");
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");
    unsetenv("STATOR_NO_V11_GDN_FAST");
    unsetenv("STATOR_NO_V12_BATCH_GDN_F4");
    unsetenv("STATOR_NO_V13_BATCH_GDN_OCC");

    uint32_t     mx_local = 0u, n_kern = 0u;
    const Status ls = qw4_batch_gdn_v13_local_bytes_for_test(&mx_local, &n_kern);
    check(ls.ok() && n_kern == 4u && mx_local == 0u,
          "v0.13.0 batch GDN recurrent kernels localSizeBytes == 0");

    std::unique_ptr<CudaStream> stream;
    check_ok(CudaStream::create(dev, &stream), "create stream for GDN v0.13.0 occ test");
    Qwen4Kernels k;
    check_ok(k.init(dev), "k.init");
    Qwen4BatchDecodeRunner runner;
    check_ok(runner.init(dev), "runner.init");

    constexpr uint32_t kHv       = 32u;
    constexpr uint32_t kHk       = 16u;
    constexpr uint32_t kQkvW     = (2u * kHk + kHv) * QW4_GDN_DK; // 8192
    constexpr uint32_t kQkvSt    = kQkvW + 3u;
    constexpr uint32_t kOutW     = kHv * QW4_GDN_DV; // 4096
    constexpr uint32_t kOutSt    = kOutW + 3u;
    constexpr uint64_t kStFloats = uint64_t(kHv) * QW4_GDN_DK * QW4_GDN_DV;
    constexpr uint64_t kStBytes  = kStFloats * 4u;

    Rng rng(0x13006D40ULL);
    Buf qkv     = alloc(dev, uint64_t(kSlots) * kQkvSt * 2u + 16u);
    Buf beta    = alloc(dev, uint64_t(kSlots) * kHv * 4u);
    Buf gg      = alloc(dev, uint64_t(kSlots) * kHv * 4u);
    Buf out_occ = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 16u);
    Buf out_off = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 16u);
    Buf out_ser = alloc(dev, uint64_t(kSlots) * kOutSt * 2u + 16u);
    std::vector<Buf> st_occ, st_off, st_init;
    for (uint32_t b = 0u; b < kSlots; ++b) {
        st_occ.push_back(alloc(dev, kStBytes + 16u));
        st_off.push_back(alloc(dev, kStBytes + 16u));
        st_init.push_back(alloc(dev, kStBytes + 16u));
    }

    auto rand_bf16_edge = [&](uint16_t* dst, size_t n, uint32_t mode) {
        for (size_t i = 0; i < n; ++i) {
            if (mode == 0u) {
                dst[i] = f2bf(rng.uni() * 1.2f);
            } else if ((i % 17u) == 0u) {
                dst[i] = 0x8000u; // -0
            } else if ((i % 19u) == 0u) {
                dst[i] = uint16_t((rng.next() & 1u ? 0x8000u : 0u) | (1u + (rng.next() % 127u))); // subnormal
            } else if ((i % 23u) == 0u) {
                dst[i] = 0u;
            } else {
                dst[i] = f2bf(rng.uni() * 0.9f);
            }
        }
    };

    const uint32_t kBs[]      = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 12u, 13u, 16u};
    const uint64_t kStOffs[]  = {0u, 8u, 4u}; // 16B, 8B, 4B alignment
    uint32_t       diff_off   = 0u, diff_ser = 0u, inactive_bad = 0u, guard_bad = 0u, run_err = 0u, trials = 0u;
    uint32_t       toggle_bad = 0u;

    for (size_t bi = 0; bi < sizeof(kBs) / sizeof(kBs[0]); ++bi) {
        const uint32_t B         = kBs[bi];
        const uint16_t bk        = Qwen4BatchDecodeRunner::bucket_of(B);
        const uint64_t st_off_b  = kStOffs[bi % 3u];
        const uint32_t edge_mode = (bi % 2u);
        const bool     write_out = (B != 7u); // exercise write_out = false on B = 7

        rand_bf16_edge(qkv.as<uint16_t>(), size_t(kSlots) * kQkvSt, edge_mode);
        fill_f32(beta.as<float>(), size_t(kSlots) * kHv, rng, edge_mode ? 0.0f : 0.05f, 0.95f);
        fill_f32(gg.as<float>(), size_t(kSlots) * kHv, rng, -3.0f, edge_mode ? 0.0f : -0.01f);
        for (uint32_t b = 0u; b < kSlots; ++b) {
            float* sp = reinterpret_cast<float*>(st_init[b].host() + st_off_b);
            fill_f32(sp, size_t(kStFloats), rng, -0.4f, 0.4f);
            if (edge_mode) {
                for (size_t i = 0; i < kStFloats; i += 257u) {
                    uint32_t sub = (i & 1u ? 0x80000000u : 0u) | uint32_t(1u + (i % 1023u));
                    std::memcpy(&sp[i], &sub, 4u); // FP32 subnormal in state
                }
            }
            std::memcpy(st_occ[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
            std::memcpy(st_off[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
        }
        std::memset(out_occ.host(), 0x5A, size_t(out_occ.bytes));
        std::memset(out_off.host(), 0x5A, size_t(out_off.bytes));
        std::memset(out_ser.host(), 0x5A, size_t(out_ser.bytes));

        auto run_batched = [&](const char* occ_env, uint8_t key_flag, const Buf& oo, std::vector<Buf>& so) {
            if (occ_env != nullptr) setenv("STATOR_NO_V13_BATCH_GDN_OCC", occ_env, 1);
            else unsetenv("STATOR_NO_V13_BATCH_GDN_OCC");

            Qw4BatchCtrl ctrl{};
            ctrl.active_count    = B;
            ctrl.num_full_layers = 1u;
            ctrl.step_idx        = ++trials;
            for (uint32_t b = 0u; b < B; ++b) {
                ctrl.gdn_state[b] = reinterpret_cast<float*>(so[b].dev<uint8_t>() + st_off_b);
            }
            // Inactive slots b >= B deliberately keep nullptr gdn_state[b] (masked).
            const GraphKey key{kBatchDecodeStepKind, 1u, bk, 0u, key_flag};
            auto           rec = [&]() -> Status {
                BatchGdnRecurrentArgs bga{};
                bga.qkv           = qkv.view();
                bga.beta          = beta.view();
                bga.g             = gg.view();
                bga.out           = write_out ? oo.view() : BufferView{};
                bga.batch_bucket  = bk;
                bga.gdn_layer_idx = 0u;
                bga.hv            = kHv;
                bga.hk            = kHk;
                bga.qkv_stride    = kQkvSt;
                bga.beta_stride   = kHv;
                bga.g_stride      = kHv;
                bga.out_stride    = kOutSt;
                bga.write_out     = write_out;
                return qw4_batch_gdn_recurrent(*stream, runner.device_ctrl(), bga);
            };
            Status st = runner.run_step(*stream, key, ctrl, rec);
            if (st.ok()) st = stream->synchronize();
            if (!st.ok()) ++run_err;
        };

        run_batched(nullptr, write_out ? 0x50u : 0x52u, out_occ, st_occ);
        run_batched("1", write_out ? 0x51u : 0x53u, out_off, st_off);

        // Compare ON vs OFF (0-bit identical).
        for (uint32_t b = 0u; b < B; ++b) {
            if (write_out && std::memcmp(out_occ.host() + uint64_t(b) * kOutSt * 2u,
                                         out_off.host() + uint64_t(b) * kOutSt * 2u, size_t(kOutW) * 2u) != 0) {
                ++diff_off;
            }
            if (std::memcmp(st_occ[b].host() + st_off_b, st_off[b].host() + st_off_b, size_t(kStBytes)) != 0) {
                ++diff_off;
            }
        }

        // Serial R=1 qw4_gdn_recurrent<8> comparison (reuses st_off as state_in/state_out after checking vs st_occ).
        for (uint32_t b = 0u; b < B; ++b) {
            std::memcpy(st_off[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
        }
        Status st = Status::Ok();
        for (uint32_t b = 0u; b < B && st.ok(); ++b) {
            GdnRecurrentArgs ga{};
            ga.qkv        = qkv.view(uint64_t(b) * kQkvSt * 2u, uint64_t(kQkvW) * 2u);
            ga.beta       = beta.view(uint64_t(b) * kHv * 4u, uint64_t(kHv) * 4u);
            ga.g          = gg.view(uint64_t(b) * kHv * 4u, uint64_t(kHv) * 4u);
            ga.state_in   = st_off[b].view(st_off_b, kStBytes);
            ga.state_out  = st_off[b].view(st_off_b, kStBytes);
            ga.out        = write_out ? out_ser.view(uint64_t(b) * kOutSt * 2u, uint64_t(kOutW) * 2u) : BufferView{};
            ga.rows       = 1u;
            ga.hv         = kHv;
            ga.hk         = kHk;
            ga.qkv_stride = kQkvW;
            ga.write_out  = write_out;
            st            = k.gdn_recurrent(*stream, ga);
        }
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) ++run_err;

        for (uint32_t b = 0u; b < B; ++b) {
            if (write_out && std::memcmp(out_occ.host() + uint64_t(b) * kOutSt * 2u,
                                         out_ser.host() + uint64_t(b) * kOutSt * 2u, size_t(kOutW) * 2u) != 0) {
                ++diff_ser;
            }
            if (std::memcmp(st_occ[b].host() + st_off_b, st_off[b].host() + st_off_b, size_t(kStBytes)) != 0) {
                ++diff_ser;
            }
        }

        // Inactive slots (b >= B) and write_out == false outputs must be completely untouched.
        for (uint32_t b = B; b < bk; ++b) {
            if (std::memcmp(st_occ[b].host(), st_init[b].host(), size_t(st_occ[b].bytes)) != 0) ++inactive_bad;
            for (uint32_t i = 0u; i < kOutW * 2u; ++i) {
                if (out_occ.host()[uint64_t(b) * kOutSt * 2u + i] != 0x5A) {
                    ++inactive_bad;
                    break;
                }
            }
        }
        if (!write_out) {
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t i = 0u; i < kOutW * 2u; ++i) {
                    if (out_occ.host()[uint64_t(b) * kOutSt * 2u + i] != 0x5A) {
                        ++inactive_bad;
                        break;
                    }
                }
            }
        }

        // Verify uncached env spellings on B = 8 (toggle off -> on -> off -> on without re-using same GraphKey).
        if (B == 8u) {
            const char* const env_vals[] = {"0", "false", "true", "on", nullptr};
            for (const char* v : env_vals) {
                for (uint32_t b = 0u; b < B; ++b) {
                    std::memcpy(st_off[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
                }
                std::memset(out_off.host(), 0x5A, size_t(out_off.bytes));
                run_batched(v, static_cast<uint8_t>(0x60u + (trials & 0x0Fu)), out_off, st_off);
                for (uint32_t b = 0u; b < B; ++b) {
                    if (std::memcmp(out_occ.host() + uint64_t(b) * kOutSt * 2u,
                                    out_off.host() + uint64_t(b) * kOutSt * 2u, size_t(kOutW) * 2u) != 0 ||
                        std::memcmp(st_occ[b].host() + st_off_b, st_off[b].host() + st_off_b, size_t(kStBytes)) != 0) {
                        ++toggle_bad;
                    }
                }
            }
        }

        if (!qkv.guards_ok() || !out_occ.guards_ok() || !out_off.guards_ok() || !out_ser.guards_ok()) ++guard_bad;
        for (uint32_t b = 0u; b < kSlots; ++b) {
            if (!st_occ[b].guards_ok() || !st_off[b].guards_ok()) ++guard_bad;
        }
    }

    // Dynamic active_count replay of ONE captured bucket-16 graph (16 -> 9 -> 3 -> 1) vs serial <8>.
    uint32_t replay_bad = 0u;
    unsetenv("STATOR_NO_V13_BATCH_GDN_OCC");
    for (const uint32_t rb : {16u, 9u, 3u, 1u}) {
        rand_bf16_edge(qkv.as<uint16_t>(), size_t(kSlots) * kQkvSt, 0u);
        fill_f32(beta.as<float>(), size_t(kSlots) * kHv, rng, 0.05f, 0.95f);
        fill_f32(gg.as<float>(), size_t(kSlots) * kHv, rng, -2.0f, -0.01f);
        for (uint32_t b = 0u; b < kSlots; ++b) {
            fill_f32(reinterpret_cast<float*>(st_init[b].host()), size_t(kStFloats), rng, -0.4f, 0.4f);
            std::memcpy(st_occ[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
            std::memcpy(st_off[b].host(), st_init[b].host(), size_t(st_init[b].bytes));
        }
        std::memset(out_occ.host(), 0x5A, size_t(out_occ.bytes));
        std::memset(out_ser.host(), 0x5A, size_t(out_ser.bytes));

        Qw4BatchCtrl ctrl{};
        ctrl.active_count    = rb;
        ctrl.num_full_layers = 1u;
        ctrl.step_idx        = ++trials;
        for (uint32_t b = 0u; b < rb; ++b) {
            ctrl.gdn_state[b] = st_occ[b].as<float>();
        }
        const GraphKey key{kBatchDecodeStepKind, 1u, 16u, 0u, 0x70u};
        auto           rec = [&]() -> Status {
            BatchGdnRecurrentArgs bga{};
            bga.qkv           = qkv.view();
            bga.beta          = beta.view();
            bga.g             = gg.view();
            bga.out           = out_occ.view();
            bga.batch_bucket  = 16u;
            bga.gdn_layer_idx = 0u;
            bga.hv            = kHv;
            bga.hk            = kHk;
            bga.qkv_stride    = kQkvSt;
            bga.beta_stride   = kHv;
            bga.g_stride      = kHv;
            bga.out_stride    = kOutSt;
            bga.write_out     = true;
            return qw4_batch_gdn_recurrent(*stream, runner.device_ctrl(), bga);
        };
        Status st = runner.run_step(*stream, key, ctrl, rec);
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) ++run_err;

        for (uint32_t b = 0u; b < rb && st.ok(); ++b) {
            GdnRecurrentArgs ga{};
            ga.qkv        = qkv.view(uint64_t(b) * kQkvSt * 2u, uint64_t(kQkvW) * 2u);
            ga.beta       = beta.view(uint64_t(b) * kHv * 4u, uint64_t(kHv) * 4u);
            ga.g          = gg.view(uint64_t(b) * kHv * 4u, uint64_t(kHv) * 4u);
            ga.state_in   = st_off[b].view(0u, kStBytes);
            ga.state_out  = st_off[b].view(0u, kStBytes);
            ga.out        = out_ser.view(uint64_t(b) * kOutSt * 2u, uint64_t(kOutW) * 2u);
            ga.rows       = 1u;
            ga.hv         = kHv;
            ga.hk         = kHk;
            ga.qkv_stride = kQkvW;
            ga.write_out  = true;
            st            = k.gdn_recurrent(*stream, ga);
        }
        if (st.ok()) st = stream->synchronize();
        if (!st.ok()) ++run_err;

        for (uint32_t b = 0u; b < rb; ++b) {
            if (std::memcmp(out_occ.host() + uint64_t(b) * kOutSt * 2u,
                            out_ser.host() + uint64_t(b) * kOutSt * 2u, size_t(kOutW) * 2u) != 0 ||
                std::memcmp(st_occ[b].host(), st_off[b].host(), size_t(kStBytes)) != 0) {
                ++replay_bad;
            }
        }
        for (uint32_t b = rb; b < 16u; ++b) {
            if (std::memcmp(st_occ[b].host(), st_init[b].host(), size_t(st_occ[b].bytes)) != 0) ++inactive_bad;
        }
    }

    unsetenv("STATOR_NO_V13_BATCH_GDN_OCC");
    check(run_err == 0u, "qw4_batch_gdn_recurrent v0.13.0 occ trials executed cleanly");
    check(diff_off == 0u && diff_ser == 0u && toggle_bad == 0u && replay_bad == 0u,
          "qw4_batch_gdn_recurrent_f4_occ == STATOR_NO_V13_BATCH_GDN_OCC=1 == serial <8> (0-bit out+state across B=1..16, Hv=32, Hk=16, 16B/8B/4B align, edges, graph replay)");
    check(inactive_bad == 0u && guard_bad == 0u, "v0.13.0 occ inactive slots, write_out=false, and 256 B guard bands untouched");
}

} // namespace

int main() {
    std::printf("=== stator Qwen4 batched decode unit suite (tests/qwen4/test_qwen4_batch_decode) ===\n");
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
    std::printf("Device: %s (sm_%d%d)\n", dev->caps().name.c_str(), dev->caps().sm_major, dev->caps().sm_minor);
    unsetenv("STATOR_NO_V03_BATCH_DECODE");
    unsetenv("STATOR_NO_V02_GRAPHS");

    test_static_and_helpers();
    test_runner_lifecycle(*dev);
    test_env_rollback(*dev);
    test_shared_hc_and_moe(*dev);
    test_kernel_suites(*dev);
    test_zero_recapture_and_canaries(*dev);
    test_multistep_pingpong(*dev);
    test_batch_tc_and_nvfp4_mma_graph(*dev);
    test_bucket16_greedy_sampler_graph(*dev);
    test_batch_headscreen_exact_and_graph(*dev);
    test_gdn_v11_fast_and_rollback(*dev);
    test_gdn_v12_f4_parity(*dev);
    test_gdn_v13_occ_parity(*dev);

    std::printf("\n%d checks, %d failures\n%s\n", g_checks, g_failures, g_failures == 0 ? "ALL PASS" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
