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
//   P20 (v0.20) batched decode vs the c = 1 GRAPH decode kernels (qw4_*_ctrl, rows = 1, the engine's real c = 1 path):
//       a) attention + QSA score / top-k at real geometry (head_dim 256, hq 16 / 4 / 6, hk 2; plus the generic
//          head_dim 128 path), B = 1..16 alternating within one trial, dense / sparse / long positions, 0-bit, with
//          STATOR_NO_V20_BATCH_DECODE_V2 and STATOR_NO_V18_QSA_ATTN_V2 toggled per step (launch counters prove the
//          path switched) -- regression for the spec-off c = 4 / alternating c = 1 <-> c = 2 / c = 4 divergence
//          (8- vs 16-stream head_dim-256 attention);
//       b) LOCAL 0 / REG <= 128 for the v0.20 kernels;
//       c) engine level (synthetic head_dim-256 bundle): spec-off c = 4, c = 3 and alternating c = 1 <-> c = 2 / c = 4
//          greedy tokens == each request's own c = 1 run (V20 on and off), and spec-mtp alternating c = 1 MTP <->
//          c = 2 / c = 4 == spec-off c = 1.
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

// v0.22 test-only hooks (defined in qwen4_graph.cpp / qwen4_weights.cpp; declared only here, no public header change).
void qw4_v22_mtp_prefill_counts_for_test(uint64_t* kv_only_calls, uint64_t* full_calls) noexcept;

// Byte images of every piece of MTP state a cold prompt prefill leaves behind (the test declares an identical struct).
struct MtpPrefillStateDumpForTest {
    uint32_t             prompt_len = 0;
    uint32_t             mtp_plane  = 0;   // == num_full(): the MTP KV / QSA plane
    uint32_t             pages      = 0;   // slot KV pages dumped (all pages owned by the slot after prefill)
    int32_t              first_tok  = 0;   // greedy first token of the prompt
    std::vector<uint8_t> mtp_k;             // MTP-plane K pages of the slot (zeroed before prefill)
    std::vector<uint8_t> mtp_v;             // MTP-plane V pages of the slot (zeroed before prefill)
    std::vector<uint8_t> mtp_qsa_keys;      // st->qsa_keys[num_full] (whole buffer, zeroed before prefill)
    std::vector<uint8_t> mtp_qsa_tail;      // st->qsa_tail slice num_full
    std::vector<uint8_t> spec_xprev;        // st->spec_xprev [W] BF16
    std::vector<uint8_t> mtp_pool_idx_keys; // KV-pool index_keys pages of the MTP plane (prefix-cache mirror target)
};

Status qw4_dump_mtp_prefill_state_for_test(Qwen4Engine& eng, const std::vector<int32_t>& ids, uint32_t max_chunk_rows,
                                           bool capture_prefix, MtpPrefillStateDumpForTest* out);
Status qw4_build_dense_fp8_cache_for_test(Qwen4Weights* w, CudaDevice& device, CudaStream& stream,
                                          uint64_t mem_avail_override_bytes, uint64_t* planned_bytes,
                                          uint32_t* planned_tensors);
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
//   P12 kMaxPassRows=8192 parity vs STATOR_NO_V19_CHUNK8192=1 / STATOR_NO_V16_CHUNK4096=1 / V10 + backend defaults
// ---------------------------------------------------------------------------------------------------------------------
static_assert(kMaxPassRows == 8192, "kMaxPassRows must be 8192");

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
                         std::unique_ptr<Qwen4Engine>* out, SpecMode spec_mode = SpecMode::Off,
                         uint32_t max_model_len = 4096) {
    EngineConfig cfg;
    cfg.model_path          = bundle;
    cfg.family              = ModelFamily::Qwen4;
    cfg.max_model_len       = max_model_len;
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

    // ---- 1. kMaxPassRows=8192 defaults & engine parity vs STATOR_NO_V19_CHUNK8192 / _CHUNK4096 / _CHUNK2048 ------
    {
        BundleInfo info;
        const Status ps = peek_bundle_info(nvfp4_guard.path, &info);
        const ModelBackend* bk = ModelRegistry::find(ModelFamily::Qwen4);
        ModelDefaults d_8k{}, d_4k{}, d_2k{}, d_off{};
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", nullptr);
            EnvGuard g3("STATOR_NO_V19_CHUNK8192", nullptr);
            if (ps.ok() && bk != nullptr) (void)bk->defaults(info, &d_8k);
        }
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", nullptr);
            EnvGuard g3("STATOR_NO_V19_CHUNK8192", "1");
            if (ps.ok() && bk != nullptr) (void)bk->defaults(info, &d_4k);
        }
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", "1");
            EnvGuard g3("STATOR_NO_V19_CHUNK8192", nullptr);
            if (ps.ok() && bk != nullptr) (void)bk->defaults(info, &d_2k);
        }
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", "1");
            if (ps.ok() && bk != nullptr) (void)bk->defaults(info, &d_off);
        }
        check_cond(d_8k.default_prefill_chunk == 8192u && d_4k.default_prefill_chunk == 4096u &&
                       d_2k.default_prefill_chunk == 2048u && d_off.default_prefill_chunk == 1024u,
                   "v1.9 defaults: default_prefill_chunk == 8192 (no-8k == 4096, no-4k == 2048, no-2k == 1024)");

        Rng rng(0xBADC0FFEULL);
        const std::vector<std::vector<int32_t>> p_chunk = {
            make_prompt(1100, rng),
            make_prompt(2100, rng),
            make_prompt(300, rng),
            make_prompt(65, rng),
        };
        const std::vector<int32_t> p_4500 = make_prompt(4500, rng);
        const std::vector<uint32_t> mt_c1 = {16};
        const std::vector<uint32_t> mt_c4 = {16, 16, 16, 16};
        EngineWave w8192_1, w8192_long, w4096_1, w4096_long, w2048_1, w2048_4, w1024_1, w1024_4;
        uint32_t   pr_8k = 0, pr_4k = 0, pr_on = 0, pr_off = 0;
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", nullptr);
            EnvGuard g3("STATOR_NO_V19_CHUNK8192", nullptr);
            std::unique_ptr<Qwen4Engine> e;
            const Status st = open_synth_engine(nvfp4_guard.path, 8192, false, &e, SpecMode::Off, 8192);
            if (st.ok() && e) {
                pr_8k      = e->memory_report().pass_rows;
                w8192_1    = run_engine_wave(*e, {p_chunk[1]}, mt_c1);
                w8192_long = run_engine_wave(*e, {p_4500}, mt_c1);
                e->stop();
            }
        }
        {
            EnvGuard g1("STATOR_NO_V10_CHUNK2048", nullptr);
            EnvGuard g2("STATOR_NO_V16_CHUNK4096", nullptr);
            EnvGuard g3("STATOR_NO_V19_CHUNK8192", "1");
            std::unique_ptr<Qwen4Engine> e;
            const Status st = open_synth_engine(nvfp4_guard.path, 8192, false, &e, SpecMode::Off, 8192);
            if (st.ok() && e) {
                pr_4k      = e->memory_report().pass_rows;
                w4096_1    = run_engine_wave(*e, {p_chunk[1]}, mt_c1);
                w4096_long = run_engine_wave(*e, {p_4500}, mt_c1);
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
        check_cond(pr_8k == 8192u && pr_4k == 4096u && pr_on == 2048u && pr_off == 1024u,
                   "v1.9 chunk8192: engine pass_rows == 8192 vs STATOR_NO_V19_CHUNK8192=1 -> 4096 vs V16 -> 2048 vs V10 -> 1024");
        check_cond(waves_equal(w8192_long, w4096_long, mt_c1) && waves_equal(w8192_1, w4096_1, mt_c1) &&
                       waves_equal(w4096_1, w2048_1, mt_c1) && waves_equal(w2048_1, w1024_1, mt_c1) &&
                       waves_equal(w2048_4, w1024_4, mt_c4),
                   "v1.9 chunk8192: T=0 token parity across 8192 (1-pass vs 2-pass 4500t) / 4096 / 2048 / 1024");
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

// =====================================================================================================================
// v0.20 -- batch decode (c >= 2) vs the c = 1 GRAPH decode kernels, and STATOR_NO_V20_BATCH_DECODE_V2 ON vs OFF.
//
// Regression for the spec-off c = 4 / alternating c = 1 <-> c = 2 / c = 4 divergence (prop_mtp_parity section 5): the
// batched head_dim-256 attention ran 8 position streams while the c = 1 graph decode kernel qw4_attn_decode_ctrl
// (vec256 / v18 v2) runs 16, so outputs differed bitwise whenever a sequence saw > 8 positions. P1 above compares the
// batch kernels against the EAGER kernels at head_dim 64 and could not see it; the properties below use the engine's
// real oracle (qw4_*_ctrl with a per-slot Qw4StepCtrl, rows = 1) at real attention geometry.
// =====================================================================================================================
void set_env_flag(const char* name, bool set) {
    if (set) {
        ::setenv(name, "1", 1);
    } else {
        ::unsetenv(name);
    }
}

struct V20Geo {
    uint32_t hq, hk, hd;
    const char* name;
};

constexpr uint32_t kV20PT     = 64;    // KV page tokens
constexpr uint32_t kV20Ctx    = 4096;  // max context per slot
constexpr uint32_t kV20Pages  = kV20Ctx / kV20PT;
constexpr uint32_t kV20Pool   = 160;   // physical KV pages (shared by all slots; page tables alias randomly)
constexpr uint32_t kV20Gcap   = kV20Ctx / 4 + 1;
constexpr uint32_t kV20Budget = 64;    // budget groups: sparse once (pos + 1) / 4 > 64
constexpr uint32_t kV20IH     = 4;     // indexer heads

struct V20Fix {
    CudaDevice&                 dev;
    V20Geo                      g;
    Buf                         kpool, vpool, pts, keys, q, qg, qi;
    Buf                         sc_r, sel_r, cnt_r, out_r; // c = 1 reference (per-slot rows)
    Buf                         sc_b, sel_b, cnt_b, out_b; // batched
    Buf                         sctrl, bctrl;
    std::unique_ptr<CudaStream> stream;

    V20Fix(CudaDevice& d, V20Geo geo, uint64_t seed) : dev(d), g(geo) {
        Status st = CudaStream::create(dev, &stream);
        if (!st.ok()) { std::fprintf(stderr, "stream: %s\n", st.message.c_str()); std::exit(1); }
        const uint64_t page_bytes = uint64_t(kV20PT) * g.hk * g.hd * 2u;
        kpool = alloc(dev, page_bytes * kV20Pool);
        vpool = alloc(dev, page_bytes * kV20Pool);
        pts   = alloc(dev, uint64_t(kSlots) * kV20Pages * 4u);
        keys  = alloc(dev, uint64_t(kSlots) * (uint64_t(kV20Gcap) * kQD + 8u) * 2u); // +16 B per slot: misaligned pools
        q     = alloc(dev, uint64_t(kSlots) * g.hq * g.hd * 2u);
        qg    = alloc(dev, uint64_t(kSlots) * 2u * g.hq * g.hd * 2u);
        qi    = alloc(dev, uint64_t(kSlots) * kV20IH * kQD * 2u);
        for (Buf* b : {&sc_r, &sc_b}) *b = alloc(dev, uint64_t(kSlots) * kV20Gcap * 4u);
        for (Buf* b : {&sel_r, &sel_b}) *b = alloc(dev, uint64_t(kSlots) * kV20Budget * 4u);
        for (Buf* b : {&cnt_r, &cnt_b}) *b = alloc(dev, uint64_t(kSlots) * 4u);
        for (Buf* b : {&out_r, &out_b}) *b = alloc(dev, uint64_t(kSlots) * g.hq * g.hd * 2u);
        sctrl = alloc(dev, uint64_t(kSlots) * sizeof(Qw4StepCtrl));
        bctrl = alloc(dev, sizeof(Qw4BatchCtrl));
        Rng rng(seed);
        fill_bf16(kpool.as<uint16_t>(), static_cast<size_t>(kpool.bytes / 2), rng, 1.0f);
        fill_bf16(vpool.as<uint16_t>(), static_cast<size_t>(vpool.bytes / 2), rng, 1.0f);
        fill_bf16(keys.as<uint16_t>(), static_cast<size_t>(keys.bytes / 2), rng, 1.0f);
    }
    uint64_t key_off_elems(uint32_t b) const { // slots with b % 3 == 2 get an 8 B (not 16 B) aligned key pool
        return uint64_t(b) * (uint64_t(kV20Gcap) * kQD + 8u) + ((b % 3u) == 2u ? 4u : 0u);
    }
    bool guards_ok() const {
        bool ok = true;
        for (const Buf* b : {&kpool, &vpool, &pts, &keys, &q, &qg, &qi, &sc_r, &sel_r, &cnt_r, &out_r, &sc_b, &sel_b,
                             &cnt_b, &out_b, &sctrl, &bctrl}) {
            ok = b->guards_ok() && ok;
        }
        return ok;
    }
};

struct V20Step {
    uint32_t                     B = 1;
    std::array<uint32_t, kSlots> pos{};
    bool                         v20_off = false; // STATOR_NO_V20_BATCH_DECODE_V2=1
    bool                         v18_off = false; // STATOR_NO_V18_QSA_ATTN_V2=1 (c = 1 reference picks vec256)
};

struct V20In {
    uint32_t             geo = 0;
    std::vector<V20Step> steps; // alternating batch sizes / env settings
    uint64_t             seed = 0;
};

// One step: c = 1 reference per slot (ctrl kernels, rows = 1) vs ONE batched launch sequence; 0-bit compare.
bool v20_run_step(V20Fix& F, Rng& rng, const V20Step& t, std::string* why) {
    CudaStream& s  = *F.stream;
    Status      st = s.synchronize();
    if (!st.ok()) { *why = "pre-sync: " + st.message; return false; }
    set_env_flag("STATOR_NO_V20_BATCH_DECODE_V2", t.v20_off);
    set_env_flag("STATOR_NO_V18_QSA_ATTN_V2", t.v18_off);
    qw4_batch_decode_v2_refresh_env();
    if (qw4_batch_decode_v2_enabled() == t.v20_off) { *why = "cached V20 flag did not follow the env"; return false; }

    const uint32_t hq = F.g.hq, hk = F.g.hk, hd = F.g.hd;
    fill_bf16(F.q.as<uint16_t>(), static_cast<size_t>(F.q.bytes / 2), rng, 1.0f);
    fill_bf16(F.qg.as<uint16_t>(), static_cast<size_t>(F.qg.bytes / 2), rng, 2.0f);
    fill_bf16(F.qi.as<uint16_t>(), static_cast<size_t>(F.qi.bytes / 2), rng, 1.0f);
    for (const Buf* b : {&F.sc_r, &F.sel_r, &F.cnt_r, &F.out_r, &F.sc_b, &F.sel_b, &F.cnt_b, &F.out_b}) {
        std::memset(b->host(), 0x5A, static_cast<size_t>(b->bytes));
    }
    int32_t* pt = F.pts.as<int32_t>();
    for (uint32_t i = 0; i < kSlots * kV20Pages; ++i) pt[i] = static_cast<int32_t>(rng.below(kV20Pool));

    Qw4BatchCtrl bc{};
    bc.active_count    = t.B;
    bc.num_full_layers = 1;
    for (uint32_t b = 0; b < kSlots; ++b) {
        if (b >= t.B) {
            bc.pos[b]    = 0xFFFFFFFFu; // poisoned: any dereference of an inactive slot would fault / differ
            bc.sparse[b] = 1u;
            continue;
        }
        const int32_t* pt_dev = F.pts.dev<const int32_t>() + uint64_t(b) * kV20Pages;
        Qw4StepCtrl    c      = qw4_make_step_ctrl(t.pos[b], 1u, kV20Budget);
        c.page_table          = pt_dev;
        std::memcpy(F.sctrl.host() + uint64_t(b) * sizeof(Qw4StepCtrl), &c, sizeof(c));
        bc.pos[b]          = t.pos[b];
        bc.sparse[b]       = qw4_batch_slot_is_sparse(t.pos[b], kV20Budget) ? 1u : 0u;
        bc.page_table[b]   = pt_dev;
        bc.qsa_keys[b][0]  = F.keys.dev<uint16_t>() + F.key_off_elems(b);
        if ((bc.sparse[b] != 0u) != (c.sparse != 0u)) { *why = "regime predicates disagree"; return false; }
    }
    std::memcpy(F.bctrl.host(), &bc, sizeof(bc));

    const uint64_t qrow = uint64_t(hq) * hd * 2u, qgrow = 2u * qrow, qirow = uint64_t(kV20IH) * kQD * 2u;
    // ---- c = 1 reference: exactly what decode_one's captured graph runs (encode_attn with d_ctrl) ----------------
    for (uint32_t b = 0; b < t.B; ++b) {
        const Qw4StepCtrl* dc = reinterpret_cast<const Qw4StepCtrl*>(F.sctrl.dev<uint8_t>() + uint64_t(b) * sizeof(Qw4StepCtrl));
        const BufferView keys_b = F.keys.view(F.key_off_elems(b) * 2u, uint64_t(kV20Gcap) * kQD * 2u);
        const BufferView sel_b  = F.sel_r.view(uint64_t(b) * kV20Budget * 4u, kV20Budget * 4u);
        const BufferView cnt_b  = F.cnt_r.view(uint64_t(b) * 4u, 4u);
        const BufferView sc_b   = F.sc_r.view(uint64_t(b) * kV20Gcap * 4u, kV20Gcap * 4u);
        QsaScoreArgs qs{};
        qs.q = F.qi.view(b * qirow, qirow); qs.pool = keys_b; qs.scores = sc_b; qs.rows = 1; qs.pos0 = t.pos[b];
        qs.n_heads = kV20IH; qs.q_row_stride = kV20IH * kQD; qs.q_head_stride = kQD; qs.score_stride = kV20Gcap;
        st = qw4_qsa_score_ctrl(s, dc, qs);
        QsaTopkArgs tk{};
        tk.scores = sc_b; tk.sel = sel_b; tk.sel_count = cnt_b; tk.rows = 1; tk.pos0 = t.pos[b];
        tk.budget_groups = kV20Budget; tk.score_stride = kV20Gcap; tk.sel_stride = kV20Budget;
        if (st.ok()) st = qw4_qsa_topk_ctrl(s, dc, tk);
        AttnArgs aa{};
        aa.q = F.q.view(b * qrow, qrow); aa.gate = F.qg.view(b * qgrow + uint64_t(hd) * 2u, qgrow - uint64_t(hd) * 2u);
        aa.out = F.out_r.view(b * qrow, qrow); aa.k_pool = F.kpool.view(); aa.v_pool = F.vpool.view();
        aa.page_table = F.pts.view(uint64_t(b) * kV20Pages * 4u, kV20Pages * 4u); aa.sel = sel_b; aa.sel_count = cnt_b;
        aa.rows = 1; aa.pos0 = t.pos[b]; aa.heads = hq; aa.hk = hk; aa.head_dim = hd; aa.page_tokens = kV20PT;
        aa.q_row_stride = hq * hd; aa.q_head_stride = hd; aa.g_row_stride = 2u * hq * hd; aa.g_head_stride = 2u * hd;
        aa.o_row_stride = hq * hd; aa.o_head_stride = hd; aa.sel_stride = kV20Budget; aa.sparse = true;
        if (st.ok()) st = qw4_attn_decode_ctrl(s, dc, aa);
        if (!st.ok()) { *why = "c=1 ref: " + st.message; return false; }
    }
    // ---- batched: one launch per kernel for the whole bucket ------------------------------------------------------
    const uint32_t             bk  = Qwen4BatchDecodeRunner::bucket_of(t.B);
    const Qw4BatchCtrl*        dbc = F.bctrl.dev<const Qw4BatchCtrl>();
    const Qw4BatchV20Counters  c0  = qw4_batch_v20_counters_for_test();
    BatchQsaScoreArgs bs{};
    bs.q = F.qi.view(); bs.scores = F.sc_b.view(); bs.batch_bucket = bk; bs.full_layer_idx = 0; bs.n_heads = kV20IH;
    bs.q_row_stride = kV20IH * kQD; bs.q_head_stride = kQD; bs.score_stride = kV20Gcap;
    st = qw4_batch_qsa_score(s, dbc, bs);
    BatchQsaTopkArgs bt{};
    bt.scores = F.sc_b.view(); bt.sel = F.sel_b.view(); bt.sel_count = F.cnt_b.view(); bt.batch_bucket = bk;
    bt.budget_groups = kV20Budget; bt.score_stride = kV20Gcap; bt.sel_stride = kV20Budget;
    if (st.ok()) st = qw4_batch_qsa_topk(s, dbc, bt);
    BatchAttnDecodeArgs ba{};
    ba.q = F.q.view(); ba.gate = F.qg.view(uint64_t(hd) * 2u); ba.out = F.out_b.view(); ba.k_pool = F.kpool.view();
    ba.v_pool = F.vpool.view(); ba.sel = F.sel_b.view(); ba.sel_count = F.cnt_b.view(); ba.batch_bucket = bk;
    ba.heads = hq; ba.hk = hk; ba.head_dim = hd; ba.page_tokens = kV20PT; ba.q_row_stride = hq * hd;
    ba.q_head_stride = hd; ba.g_row_stride = 2u * hq * hd; ba.g_head_stride = 2u * hd; ba.o_row_stride = hq * hd;
    ba.o_head_stride = hd; ba.sel_stride = kV20Budget;
    if (st.ok()) st = qw4_batch_attn_decode(s, dbc, ba);
    if (st.ok()) st = s.synchronize();
    if (!st.ok()) { *why = "batched: " + st.message; return false; }

    // ---- path observability: the live toggle switched the kernels -------------------------------------------------
    const Qw4BatchV20Counters c1 = qw4_batch_v20_counters_for_test();
    const bool vec_geo = hd == 256u && ((hq / hk) % 2u) == 0u;
    if (t.v20_off) {
        if (c1.attn_v2 != c0.attn_v2 || c1.score_v2 != c0.score_v2 || c1.score_v1 != c0.score_v1 + 1u) {
            *why = "STATOR_NO_V20_BATCH_DECODE_V2=1 still launched a v0.20 kernel"; return false;
        }
    } else if (c1.score_v2 != c0.score_v2 + 1u || (vec_geo && c1.attn_v2 != c0.attn_v2 + 1u)) {
        *why = "v0.20 kernels did not run with the rollback clear"; return false;
    }
    if (hd == 256u && !vec_geo && c1.attn_vec256 != c0.attn_vec256 + 1u) {
        *why = "odd GQA group: expected the 16-stream vec256 kernel"; return false;
    }

    // ---- 0-bit compare: every active slot == its c = 1 reference; inactive rows untouched -------------------------
    for (uint32_t b = 0; b < kSlots; ++b) {
        const bool active = b < t.B;
        if (std::memcmp(F.out_r.host() + b * qrow, F.out_b.host() + b * qrow, static_cast<size_t>(qrow)) != 0) {
            if (active) {
                *why = std::string(F.g.name) + ": attn_out slot " + std::to_string(b) + " pos " + std::to_string(t.pos[b]) +
                       " B=" + std::to_string(t.B) + " differs from the c=1 graph kernel";
                return false;
            }
            for (uint64_t i = 0; i < qrow; ++i) {
                if (F.out_b.host()[b * qrow + i] != 0x5A) { *why = "inactive attn_out row " + std::to_string(b) + " written"; return false; }
            }
        }
        if (!active || !qw4_batch_slot_is_sparse(t.pos[b], kV20Budget)) continue;
        const uint32_t cg = (t.pos[b] + 1u) / 4u;
        if (std::memcmp(F.sc_r.host() + uint64_t(b) * kV20Gcap * 4u, F.sc_b.host() + uint64_t(b) * kV20Gcap * 4u, size_t(cg) * 4u) != 0) {
            *why = "qsa scores slot " + std::to_string(b) + " differ"; return false;
        }
        const uint32_t nr = F.cnt_r.as<uint32_t>()[b], nb = F.cnt_b.as<uint32_t>()[b];
        if (nr != nb || nr > kV20Budget ||
            std::memcmp(F.sel_r.host() + uint64_t(b) * kV20Budget * 4u, F.sel_b.host() + uint64_t(b) * kV20Budget * 4u, size_t(nr) * 4u) != 0) {
            *why = "qsa selection slot " + std::to_string(b) + " differs"; return false;
        }
    }
    if (!F.guards_ok()) { *why = "guard band corrupted"; return false; }
    return true;
}

uint32_t v20_draw_pos(stator::prop::Rng& r) {
    switch (r.below(6)) {
        case 0: return static_cast<uint32_t>(r.below(17));                                     // nvis <= 17
        case 1: return 17u + static_cast<uint32_t>(r.below(240));                              // dense, nvis > 16
        case 2: return kV20Budget * 4u - 4u + static_cast<uint32_t>(r.below(12));             // dense -> sparse edge
        case 3: return kV20PT * (1u + static_cast<uint32_t>(r.below(kV20Pages - 1u))) - static_cast<uint32_t>(r.below(2));
        case 4: return static_cast<uint32_t>(r.below(1000)) * 4u + 3u;                          // group completion
        default: return kV20Ctx - 1u - static_cast<uint32_t>(r.below(64));                     // long, sparse
    }
}

bool prop_v20_batch_vs_c1(CudaDevice& dev, const stator::prop::Config& cfg) {
    static const V20Geo kGeos[] = {
        {16, 2, 256, "Qwen4 hq16/hk2/hd256 (v2 pair)"},
        {4, 2, 256, "synth hq4/hk2/hd256 (v2 pair)"},
        {6, 2, 256, "hq6/hk2/hd256 (odd GQA group: vec256 only)"},
        {8, 2, 128, "hq8/hk2/hd128 (generic 8-warp)"},
    };
    std::vector<std::unique_ptr<V20Fix>> fixes;
    for (uint32_t i = 0; i < 4; ++i) fixes.push_back(std::make_unique<V20Fix>(dev, kGeos[i], 0xC0DE2000ULL + i));
    const char* old_v20 = std::getenv("STATOR_NO_V20_BATCH_DECODE_V2");
    const char* old_v18 = std::getenv("STATOR_NO_V18_QSA_ATTN_V2");
    const std::string sv20 = old_v20 ? old_v20 : "", sv18 = old_v18 ? old_v18 : "";
    const bool had20 = old_v20 != nullptr, had18 = old_v18 != nullptr;

    auto gen = [](stator::prop::Rng& r) {
        static const uint32_t kBs[] = {1, 2, 4, 8, 16, 3, 5, 7, 12, 15};
        V20In in;
        in.geo = static_cast<uint32_t>(r.below(4));
        const uint32_t n = 2u + static_cast<uint32_t>(r.below(4)); // 2..5 alternating steps
        for (uint32_t i = 0; i < n; ++i) {
            V20Step s;
            s.B       = (i % 2u == 0u) ? kBs[r.below(10)] : (r.chance(1, 2) ? 1u : kBs[r.below(10)]); // c=1 <-> c>=2
            s.v20_off = r.chance(1, 2);
            s.v18_off = r.chance(1, 3);
            for (uint32_t b = 0; b < kSlots; ++b) s.pos[b] = v20_draw_pos(r);
            in.steps.push_back(s);
        }
        in.seed = r.next_u64();
        return in;
    };
    auto show = [](const V20In& in) {
        std::string s = "geo=" + std::to_string(in.geo) + " steps=[";
        for (const V20Step& t : in.steps) {
            s += "{B=" + std::to_string(t.B) + " v20_off=" + std::to_string(t.v20_off) + " v18_off=" + std::to_string(t.v18_off) + " pos=";
            for (uint32_t b = 0; b < t.B; ++b) s += (b ? "," : "") + std::to_string(t.pos[b]);
            s += "}";
        }
        return s + "] seed=" + stator::prop::hex64(in.seed);
    };
    auto prop = [&](const V20In& in, std::string* why) {
        Rng rng(in.seed);
        for (const V20Step& t : in.steps) {
            if (!v20_run_step(*fixes[in.geo], rng, t, why)) return false;
        }
        return true;
    };
    stator::prop::Config c = cfg;
    c.trials               = std::max<uint32_t>(cfg.trials, 24u);
    const bool ok = stator::prop::check<V20In>(
        "P20a batch attention / QSA score+topk == c=1 graph kernels (qw4_*_ctrl), 0-bit, B=1..16 alternating, "
        "dense+sparse, V20 on/off x V18 on/off, 4 geometries", c, gen, prop, show);
    if (had20) ::setenv("STATOR_NO_V20_BATCH_DECODE_V2", sv20.c_str(), 1); else ::unsetenv("STATOR_NO_V20_BATCH_DECODE_V2");
    if (had18) ::setenv("STATOR_NO_V18_QSA_ATTN_V2", sv18.c_str(), 1); else ::unsetenv("STATOR_NO_V18_QSA_ATTN_V2");
    qw4_batch_decode_v2_refresh_env();
    return ok;
}

bool prop_v20_func_attrs() {
    uint32_t     lb = 0xFFFFFFFFu, regs = 0, n = 0;
    const Status st = qw4_batch_v20_func_attrs_for_test(&lb, &regs, &n);
    const bool   ok = st.ok() && n == 3u && lb == 0u && regs > 0u && regs <= 128u;
    std::printf("%s P20b v0.20 batch kernels (attn vec256-16, attn v2, score v2): kernels=%u max localSizeBytes=%u "
                "max numRegs=%u (LOCAL 0, REG <= 128)%s%s\n",
                ok ? "PASS" : "FAIL", n, lb, regs, st.ok() ? "" : " err=", st.ok() ? "" : st.message.c_str());
    return ok;
}

// Engine level on the synthetic v2 bundle (head_dim 256, hq 4 / hk 2 -> the v2 / vec256 paths, QSA budget 16 groups ->
// sparse past 64 positions): spec off c = 4 / c = 3 together and alternating c = 1 <-> c = 2 / c = 4 waves must be
// token-for-token identical to each request's own c = 1 greedy run, with STATOR_NO_V20_BATCH_DECODE_V2 clear and set;
// with spec mtp, alternating c = 1 MTP <-> c = 2 / c = 4 batch decode must match the spec-off c = 1 references.
bool prefix_matches(const EngineWave& w, const std::vector<std::vector<int32_t>>& ref, const std::vector<uint32_t>& mts) {
    if (!w.all_finished || w.toks.size() != mts.size()) return false;
    for (size_t i = 0; i < mts.size(); ++i) {
        if (w.frs[i] != FinishReason::Length || w.toks[i].size() != mts[i] || ref[i].size() < mts[i]) return false;
        if (!std::equal(w.toks[i].begin(), w.toks[i].end(), ref[i].begin())) return false;
    }
    return true;
}

bool prop_v20_engine_c1_vs_batch(const stator::prop::Config& cfg) {
    const std::string path =
        "prop_batch_longctx_v20_" + std::to_string(static_cast<unsigned long>(::getpid())) + "_mtp.stator";
    TempFileGuard guard{path};
    if (!write_synth_qwen4_bundle(guard.path, QuantKind::NVFP4_G16, 0xA11CE020ULL, /*include_mtp=*/true)) {
        std::printf("FAIL P20c: could not write the synthetic Qwen4 bundle\n");
        return false;
    }
    bool all_ok = true;
    auto check_cond = [&](bool cond, const char* msg) {
        std::printf("%s %s\n", cond ? "[PASS]" : "[FAIL]", msg);
        all_ok = all_ok && cond;
    };
    Rng                               rng(cfg.seed ^ 0x5EED20ULL);
    static constexpr uint32_t         kLens[] = {5, 17, 48, 70, 3, 29, 66, 90, 131, 9, 40, 77, 120, 200, 23, 61};
    std::vector<std::vector<int32_t>> prompts;
    for (uint32_t len : kLens) prompts.push_back(make_prompt(len, rng));
    constexpr uint32_t                kLong = 40, kShort = 24;
    std::vector<std::vector<int32_t>> ref(prompts.size());

    using Idx = std::vector<size_t>;
    auto sub = [&](const Idx& idx, std::vector<std::vector<int32_t>>* ps,
                   std::vector<std::vector<int32_t>>* rs, std::vector<uint32_t>* mts, uint32_t first_mt) {
        for (size_t i : idx) {
            ps->push_back(prompts[i]);
            rs->push_back(ref[i]);
            mts->push_back(mts->empty() ? first_mt : kShort);
        }
    };
    {
        std::unique_ptr<Qwen4Engine> e;
        const Status st = open_synth_engine(guard.path, 64, false, &e, SpecMode::Off, 1024);
        check_cond(st.ok() && e != nullptr, "P20c open spec-off synth Qwen4Engine (MTP bundle)");
        if (!st.ok() || !e) return false;
        bool ref_ok = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            wait_engine_idle(*e);
            const EngineWave w = run_engine_wave(*e, {prompts[i]}, {kLong});
            ref_ok = ref_ok && w.all_finished && w.frs[0] == FinishReason::Length && w.toks[0].size() == kLong;
            ref[i] = w.toks[0];
        }
        check_cond(ref_ok, "P20c spec-off c=1 references (16 prompts x 40 greedy tokens)");
        for (const bool v20_off : {false, true}) {
            EnvGuard g("STATOR_NO_V20_BATCH_DECODE_V2", v20_off ? "1" : nullptr);
            bool     ok = true;
            {   // c = 4 together (prompt lengths 5 / 17 / 48 / 70: dense, nvis > 16, sparse crossings)
                std::vector<std::vector<int32_t>> ps, rs;
                std::vector<uint32_t>             mts;
                sub({0, 1, 2, 3}, &ps, &rs, &mts, kLong);
                wait_engine_idle(*e);
                ok = ok && prefix_matches(run_engine_wave(*e, ps, mts), rs, mts);
            }
            {   // alternating c = 1 <-> c = 2 <-> c = 1 <-> c = 4
                const std::vector<Idx> waves = {Idx{0}, Idx{0, 1}, Idx{2}, Idx{4, 5, 6, 7}, Idx{3}, Idx{8, 9}};
                for (const Idx& idx : waves) {
                    std::vector<std::vector<int32_t>> ps, rs;
                    std::vector<uint32_t>             mts;
                    sub(idx, &ps, &rs, &mts, kShort);
                    wait_engine_idle(*e);
                    ok = ok && prefix_matches(run_engine_wave(*e, ps, mts), rs, mts);
                }
            }
            {   // c = 3 (bucket 4 with an inactive padded slot) on the longer prompts (sparse QSA regime)
                // NOTE: buckets >= 8 intentionally route the shared GEMMs / MoE through the tensor-core prefill paths
                // (prefill::kTcMinRows = 8, NOT rows-exact by contract), so c >= 5 is not asserted bitwise against c = 1.
                std::vector<std::vector<int32_t>> ps, rs;
                std::vector<uint32_t>             mts;
                sub({13, 8, 12}, &ps, &rs, &mts, kLong);
                wait_engine_idle(*e);
                ok = ok && prefix_matches(run_engine_wave(*e, ps, mts), rs, mts);
            }
            check_cond(ok, v20_off ? "P20c STATOR_NO_V20_BATCH_DECODE_V2=1: spec-off c=4 / alternating c=1<->c=2/c=4 / c=3 "
                                     "== own c=1 references"
                                   : "P20c V20 default: spec-off c=4 / alternating c=1<->c=2/c=4 / c=3 == own c=1 references");
        }
        e->stop();
    }
    {
        std::unique_ptr<Qwen4Engine> e;
        const Status st = open_synth_engine(guard.path, 64, false, &e, SpecMode::Mtp, 1024);
        if (!st.ok() || !e) {
            std::printf("  SKIP P20c spec-mtp leg: engine unavailable (%s)\n", st.message.c_str());
            return all_ok;
        }
        bool ok = true;
        const std::vector<Idx> waves = {Idx{0}, Idx{0, 1}, Idx{0}, Idx{0, 1, 2, 3}, Idx{3}, Idx{12, 13}};
        for (const Idx& idx : waves) {
            std::vector<std::vector<int32_t>> ps, rs;
            std::vector<uint32_t>             mts;
            sub(idx, &ps, &rs, &mts, kShort);
            wait_engine_idle(*e);
            ok = ok && prefix_matches(run_engine_wave(*e, ps, mts), rs, mts);
        }
        check_cond(ok, "P20c spec mtp: alternating c=1 MTP <-> c=2/c=4 batch decode == spec-off c=1 references");
        e->stop();
    }
    return all_ok;
}

// =====================================================================================================================
// v0.22 -- MTP_PREFILL_KV_ONLY (rollback STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1) + MTP dense FP8 startup cache.
//   P22a live env toggle switches the MTP prefill layer between the K/V/QSA-only body and the full encode_layer
//        fallback on the SAME running engine (path counters, both directions, exact per-pass counts).
//   P22b 0-bit identity of every MTP state byte a cold prefill leaves (MTP-plane K/V pages, QSA key pool + tail,
//        spec_xprev, mirrored prefix-cache index keys, first token): NVFP4 (+ / - dense FP8 cache), FP8_PerRow, BF16;
//        P = 1 .. 350, 64 / 128 / 256-row chunks, prefix capture on / off.
//   P22c T = 0 greedy token parity: spec mtp (kv_only and rollback) == spec off, multi-chunk prompts + prefix-cache
//        hit resumed into MTP speculative decode.
//   P22d build_dense_fp8_cache covers the mtp.* projections and honours the 16 GiB OomGuard headroom exactly.
// =====================================================================================================================
constexpr const char* kV22Env = "STATOR_NO_V22_MTP_PREFILL_KV_ONLY";

struct V22Counts {
    uint64_t kv   = 0;
    uint64_t full = 0;
};

V22Counts v22_counts() {
    V22Counts c;
    qw4_v22_mtp_prefill_counts_for_test(&c.kv, &c.full);
    return c;
}

bool v22_nonzero(const std::vector<uint8_t>& b) {
    return std::any_of(b.begin(), b.end(), [](uint8_t x) { return x != 0u; });
}

// Empty when equal, else a description of the first difference.
std::string v22_diff(const char* what, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) {
        return std::string(what) + ": size " + std::to_string(a.size()) + " != " + std::to_string(b.size());
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return std::string(what) + ": first difference at byte " + std::to_string(i);
    }
    return std::string();
}

struct V22In {
    uint32_t P          = 1;
    uint32_t chunk      = 64;
    bool     capture    = false;
    bool     full_first = false;
    uint64_t seed       = 0;
};

std::string v22_show(const V22In& in) {
    return "P=" + std::to_string(in.P) + " chunk=" + std::to_string(in.chunk) + " capture=" + std::to_string(in.capture) +
           " full_first=" + std::to_string(in.full_first) + " seed=" + stator::prop::hex64(in.seed);
}

// One cold-prefill dump per mode on the SAME engine (env toggled live between them) + path-counter proof + 0-bit
// comparison of every MTP state buffer.
bool v22_dump_pair(Qwen4Engine& e, const V22In& in, std::string* why) {
    Rng                        rng(in.seed);
    const std::vector<int32_t> ids = make_prompt(in.P, rng);
    MtpPrefillStateDumpForTest a, b; // a: kv_only (default), b: STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1
    V22Counts                  da, db;
    auto run = [&](bool full, MtpPrefillStateDumpForTest* out, V22Counts* delta) -> bool {
        if (full) {
            ::setenv(kV22Env, "1", 1);
        } else {
            ::unsetenv(kV22Env);
        }
        const V22Counts c0 = v22_counts();
        const Status    st = qw4_dump_mtp_prefill_state_for_test(e, ids, in.chunk, in.capture, out);
        const V22Counts c1 = v22_counts();
        ::unsetenv(kV22Env);
        if (!st.ok()) {
            *why = std::string(full ? "rollback" : "kv_only") + " dump failed: " + st.message;
            return false;
        }
        delta->kv   = c1.kv - c0.kv;
        delta->full = c1.full - c0.full;
        return true;
    };
    if (in.full_first) {
        if (!run(true, &b, &db) || !run(false, &a, &da)) return false;
    } else {
        if (!run(false, &a, &da) || !run(true, &b, &db)) return false;
    }
    // P22a: the live flag picks the path, and both modes run the MTP layer on exactly the same passes.
    if (da.full != 0u || db.kv != 0u) {
        *why = "live toggle did not switch the MTP prefill path (kv_only run: full+=" + std::to_string(da.full) +
               ", rollback run: kv_only+=" + std::to_string(db.kv) + ")";
        return false;
    }
    const bool runs_ok = in.P >= 2u ? (da.kv > 0u && db.full == da.kv) : (da.kv == 0u && db.full == 0u);
    if (!runs_ok) {
        *why = "MTP prefill layer runs: kv_only=" + std::to_string(da.kv) + " rollback=" + std::to_string(db.full);
        return false;
    }
    // P22b: 0-bit identity of every MTP state byte.
    if (a.pages != b.pages || a.mtp_plane != b.mtp_plane || a.prompt_len != in.P || b.prompt_len != in.P) {
        *why = "dump geometry differs";
        return false;
    }
    const std::string d = v22_diff("MTP K pages", a.mtp_k, b.mtp_k) + v22_diff("MTP V pages", a.mtp_v, b.mtp_v) +
                          v22_diff("MTP QSA keys", a.mtp_qsa_keys, b.mtp_qsa_keys) +
                          v22_diff("MTP QSA tail", a.mtp_qsa_tail, b.mtp_qsa_tail) +
                          v22_diff("spec_xprev", a.spec_xprev, b.spec_xprev) +
                          v22_diff("mirrored pool index keys", a.mtp_pool_idx_keys, b.mtp_pool_idx_keys);
    if (!d.empty()) {
        *why = d;
        return false;
    }
    if (a.first_tok != b.first_tok) {
        *why = "first token " + std::to_string(a.first_tok) + " != " + std::to_string(b.first_tok);
        return false;
    }
    // Non-vacuity: the compared buffers really hold the prefill's writes.
    if (!v22_nonzero(a.spec_xprev)) {
        *why = "spec_xprev is all zero";
        return false;
    }
    if (in.P >= 2u && (!v22_nonzero(a.mtp_k) || !v22_nonzero(a.mtp_v) ||
                       !(v22_nonzero(a.mtp_qsa_keys) || v22_nonzero(a.mtp_qsa_tail)))) {
        *why = "MTP K / V / QSA state not written by the prefill";
        return false;
    }
    if (in.P == 1u && (v22_nonzero(a.mtp_k) || v22_nonzero(a.mtp_v))) {
        *why = "P == 1 wrote MTP K / V rows";
        return false;
    }
    if (in.capture && in.P >= 256u && !v22_nonzero(a.mtp_pool_idx_keys)) {
        *why = "prefix capture did not mirror the MTP QSA keys into the pool";
        return false;
    }
    return true;
}

struct V22Tier {
    QuantKind   quant;
    bool        no_fp8_cache;
    const char* name;
};

bool prop_v22_mtp_prefill_state_parity(const stator::prop::Config& cfg) {
    static const V22Tier kTiers[] = {
        {QuantKind::NVFP4_G16, false, "NVFP4 + dense FP8 cache"},
        {QuantKind::NVFP4_G16, true, "NVFP4 (STATOR_NO_V16_DENSE_FP8_CACHE=1: W4A8)"},
        {QuantKind::FP8_PerRow, false, "FP8_PerRow"},
        {QuantKind::None, false, "BF16"},
    };
    // Deterministic edge cases: m = 0, exact (< 32 rows) GEMVs, >= 32-row tensor-core paths, the 64 grid / QSA dense ->
    // sparse boundary (budget 16 groups = 64 tokens), multi-chunk prompts across the 256-token KV page.
    static const V22In kEdges[] = {
        {1, 64, false, false, 0x2201}, {2, 64, true, true, 0x2202},     {3, 256, false, false, 0x2203},
        {31, 64, false, true, 0x2204}, {32, 256, true, false, 0x2205},  {33, 64, false, false, 0x2206},
        {63, 128, true, true, 0x2207}, {64, 64, true, false, 0x2208},   {65, 64, false, true, 0x2209},
        {129, 64, true, false, 0x220A}, {257, 128, true, true, 0x220B}, {350, 64, true, false, 0x220C},
        {300, 256, false, true, 0x220D}, {256, 256, true, false, 0x220E},
    };
    const char* old_env = std::getenv(kV22Env);
    const std::string old_val = old_env ? old_env : "";
    const bool had_env = old_env != nullptr;
    bool all_ok = true;
    for (uint32_t t = 0; t < 4u; ++t) {
        const V22Tier& tier = kTiers[t];
        const std::string path = "prop_batch_longctx_v22_" + std::to_string(static_cast<unsigned long>(::getpid())) +
                                 "_" + std::to_string(t) + "_mtp.stator";
        TempFileGuard guard{path};
        if (!write_synth_qwen4_bundle(guard.path, tier.quant, 0xA11CE022ULL + t, /*include_mtp=*/true)) {
            std::printf("FAIL P22b [%s]: could not write the synthetic Qwen4 bundle\n", tier.name);
            all_ok = false;
            continue;
        }
        EnvGuard cache_guard("STATOR_NO_V16_DENSE_FP8_CACHE", tier.no_fp8_cache ? "1" : nullptr);
        ::unsetenv(kV22Env);
        std::unique_ptr<Qwen4Engine> e;
        const Status st = open_synth_engine(guard.path, 256, /*prefix_cache=*/true, &e, SpecMode::Mtp, 1024);
        if (!st.ok() || !e) {
            std::printf("FAIL P22b [%s]: open spec-mtp synth engine: %s\n", tier.name, st.message.c_str());
            all_ok = false;
            continue;
        }
        bool edges_ok = true;
        std::string why;
        for (const V22In& in : kEdges) {
            if (!v22_dump_pair(*e, in, &why)) {
                std::printf("[FAIL] P22a/b [%s] edge %s: %s\n", tier.name, v22_show(in).c_str(), why.c_str());
                edges_ok = false;
                break;
            }
        }
        std::printf("%s P22a/b [%s] deterministic edges (P = 1 .. 350, chunks 64/128/256, capture on/off)\n",
                    edges_ok ? "[PASS]" : "[FAIL]", tier.name);
        all_ok = all_ok && edges_ok;

        auto gen = [](stator::prop::Rng& r) {
            static const uint32_t kChunks[] = {64u, 128u, 256u};
            V22In in;
            switch (r.below(4)) {
                case 0: in.P = 1u + static_cast<uint32_t>(r.below(31)); break;   // exact GEMV rows
                case 1: in.P = 32u + static_cast<uint32_t>(r.below(40)); break;  // tensor-core rows, grid edge
                case 2: in.P = 120u + static_cast<uint32_t>(r.below(150)); break; // multi-chunk, sparse QSA
                default: in.P = 250u + static_cast<uint32_t>(r.below(101)); break; // KV page crossing
            }
            in.chunk      = kChunks[r.below(3)];
            in.capture    = r.chance(1, 2);
            in.full_first = r.chance(1, 2);
            in.seed       = r.next_u64();
            return in;
        };
        auto prop = [&](const V22In& in, std::string* w) { return v22_dump_pair(*e, in, w); };
        stator::prop::Config c = cfg;
        c.trials               = std::max<uint32_t>(8u, cfg.trials / 4u);
        c.seed                 = cfg.seed ^ (0x22B0ULL + t);
        const std::string name = std::string("P22a/b [") + tier.name +
                                 "] MTP prefill state kv_only == STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1 (0-bit, live toggle)";
        auto show = [](const V22In& in) { return v22_show(in); };
        all_ok = stator::prop::check<V22In>(name.c_str(), c, gen, prop, show) && all_ok;
        e->stop();
    }
    if (had_env) {
        ::setenv(kV22Env, old_val.c_str(), 1);
    } else {
        ::unsetenv(kV22Env);
    }
    return all_ok;
}

bool prop_v22_engine_token_parity(const stator::prop::Config& cfg) {
    const std::string path =
        "prop_batch_longctx_v22_tok_" + std::to_string(static_cast<unsigned long>(::getpid())) + "_mtp.stator";
    TempFileGuard guard{path};
    if (!write_synth_qwen4_bundle(guard.path, QuantKind::NVFP4_G16, 0xA11CE122ULL, /*include_mtp=*/true)) {
        std::printf("FAIL P22c: could not write the synthetic Qwen4 bundle\n");
        return false;
    }
    bool all_ok = true;
    auto check_cond = [&](bool cond, const std::string& msg) {
        std::printf("%s %s\n", cond ? "[PASS]" : "[FAIL]", msg.c_str());
        all_ok = all_ok && cond;
    };
    EnvGuard clear(kV22Env, nullptr);
    Rng rng(cfg.seed ^ 0x5EED22ULL);
    static constexpr uint32_t kLens[] = {300, 450, 600, 17, 70, 131};
    std::vector<std::vector<int32_t>> prompts[2]; // one disjoint prompt set per mode (cold runs + prefix hits)
    for (uint32_t m = 0; m < 2u; ++m) {
        for (uint32_t len : kLens) prompts[m].push_back(make_prompt(len, rng));
    }
    constexpr uint32_t kToks = 24;
    std::vector<std::vector<int32_t>> ref[2];
    {
        std::unique_ptr<Qwen4Engine> e;
        const Status st = open_synth_engine(guard.path, 64, false, &e, SpecMode::Off, 1024);
        check_cond(st.ok() && e != nullptr, "P22c open spec-off synth Qwen4Engine (MTP bundle)");
        if (!st.ok() || !e) return false;
        bool ok = true;
        for (uint32_t m = 0; m < 2u; ++m) {
            for (const std::vector<int32_t>& p : prompts[m]) {
                wait_engine_idle(*e);
                const EngineWave w = run_engine_wave(*e, {p}, {kToks});
                ok = ok && w.all_finished && w.frs[0] == FinishReason::Length && w.toks[0].size() == kToks;
                ref[m].push_back(w.toks[0]);
            }
        }
        check_cond(ok, "P22c spec-off references (12 prompts x 24 greedy tokens, 64-row prefill chunks)");
        e->stop();
    }
    std::unique_ptr<Qwen4Engine> e;
    const Status st = open_synth_engine(guard.path, 64, /*prefix_cache=*/true, &e, SpecMode::Mtp, 1024);
    check_cond(st.ok() && e != nullptr, "P22c open spec-mtp synth Qwen4Engine (prefix cache on)");
    if (!st.ok() || !e) return false;
    for (uint32_t m = 0; m < 2u; ++m) {
        const bool rollback = m == 1u;
        EnvGuard   g(kV22Env, rollback ? "1" : nullptr);
        const V22Counts c0 = v22_counts();
        bool     cold_ok = true, hit_ok = true;
        uint64_t proposed = 0, cached = 0;
        for (size_t i = 0; i < prompts[m].size(); ++i) {
            for (uint32_t rep = 0; rep < 2u; ++rep) { // rep 0: cold prefill (+ capture), rep 1: prefix-cache hit
                wait_engine_idle(*e);
                const EngineWave w = run_engine_wave(*e, {prompts[m][i]}, {kToks});
                const bool same = w.all_finished && w.frs[0] == FinishReason::Length && w.toks[0] == ref[m][i];
                if (rep == 0u) {
                    cold_ok = cold_ok && same;
                } else {
                    hit_ok = hit_ok && same;
                    cached += w.metrics.empty() ? 0u : w.metrics[0].cached_tokens;
                }
                proposed += w.metrics.empty() ? 0u : w.metrics[0].spec_proposed;
            }
        }
        const V22Counts c1 = v22_counts();
        const bool path_ok = rollback ? (c1.full > c0.full && c1.kv == c0.kv) : (c1.kv > c0.kv && c1.full == c0.full);
        const std::string tag = rollback ? "STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1" : "kv_only default";
        check_cond(cold_ok, "P22c " + tag + ": spec mtp cold prefill (multi-chunk) == spec-off tokens (T=0)");
        check_cond(hit_ok && cached > 0u, "P22c " + tag + ": prefix-cache hit resumed into MTP decode == spec-off tokens "
                                         "(cached tokens " + std::to_string(cached) + ")");
        check_cond(proposed > 0u, "P22c " + tag + ": MTP drafted (spec_proposed " + std::to_string(proposed) + ")");
        check_cond(path_ok, "P22c " + tag + ": MTP prefill took the expected path");
    }
    e->stop();
    return all_ok;
}

bool prop_v22_dense_fp8_cache_mtp(CudaDevice& dev) {
    const std::string path =
        "prop_batch_longctx_v22_w_" + std::to_string(static_cast<unsigned long>(::getpid())) + "_mtp.stator";
    TempFileGuard guard{path};
    if (!write_synth_qwen4_bundle(guard.path, QuantKind::NVFP4_G16, 0xA11CE222ULL, /*include_mtp=*/true)) {
        std::printf("FAIL P22d: could not write the synthetic Qwen4 bundle\n");
        return false;
    }
    bool all_ok = true;
    auto check_cond = [&](bool cond, const std::string& msg) {
        std::printf("%s %s\n", cond ? "[PASS]" : "[FAIL]", msg.c_str());
        all_ok = all_ok && cond;
    };
    EnvGuard no_disable("STATOR_NO_V16_DENSE_FP8_CACHE", nullptr);
    std::unique_ptr<CudaStream> stream;
    BundleInfo                  info;
    Qwen4Config                 mc;
    Status st = CudaStream::create(dev, &stream);
    if (st.ok()) st = peek_bundle_info(guard.path, &info);
    if (st.ok()) st = parse_qwen4_config(info, &mc);
    check_cond(st.ok(), "P22d stream + synthetic MTP bundle config" + (st.ok() ? std::string() : ": " + st.message));
    if (!st.ok()) return false;

    constexpr uint64_t kHeadroom = 16ULL << 30;
    constexpr uint64_t kHuge     = 1ULL << 62;
    struct Build {
        std::unique_ptr<Qwen4Weights> w;
        uint64_t                      planned = 0;
        uint32_t                      tensors = 0;
        Status                        st;
    };
    auto load_and_build = [&](bool load_mtp, uint64_t avail) {
        Build b;
        WeightLoadOptions o;
        o.load_mtp = load_mtp;
        b.st = Qwen4Weights::load(dev, *stream, guard.path, mc, o, &b.w);
        if (b.st.ok()) b.st = qw4_build_dense_fp8_cache_for_test(b.w.get(), dev, *stream, avail, &b.planned, &b.tensors);
        return b;
    };
    auto mtp_core = [](const Qwen4Weights& w) {
        return std::vector<const DenseWeight*>{&w.mtp.fc_embedding,       &w.mtp.fc_hidden,    &w.mtp.layer.attn_hc.down,
                                               &w.mtp.layer.attn_hc.up,   &w.mtp.layer.attn.k, &w.mtp.layer.attn.v,
                                               &w.mtp.layer.attn.idx_qk};
    };
    auto mtp_fallback = [](const Qwen4Weights& w) {
        return std::vector<const DenseWeight*>{&w.mtp.layer.attn.q,       &w.mtp.layer.attn.o,
                                               &w.mtp.layer.mlp_hc.down,  &w.mtp.layer.mlp_hc.up,
                                               &w.mtp.layer.moe.sh_gate,  &w.mtp.layer.moe.sh_up,
                                               &w.mtp.layer.moe.sh_down};
    };
    auto cached = [](const DenseWeight* d) { return d->fp8_w.valid() && d->fp8_row_scale.valid(); };
    auto none_cached = [&](const Qwen4Weights& w) {
        for (const LayerWeights& L : w.layers) {
            for (const DenseWeight* d : {&L.attn_hc.down, &L.attn_hc.up, &L.mlp_hc.down, &L.mlp_hc.up,
                                         &L.moe.sh_gate, &L.moe.sh_up, &L.moe.sh_down}) {
                if (d->fp8_w.valid() || d->fp8_row_scale.valid()) return false;
            }
        }
        for (const DenseWeight* d : mtp_core(w)) {
            if (d->fp8_w.valid() || d->fp8_row_scale.valid()) return false;
        }
        return true;
    };

    // Trunk-only reference (no mtp.* loaded): the MTP entries are what the full build adds on top.
    uint64_t trunk_bytes = 0;
    uint32_t trunk_tensors = 0;
    {
        EnvGuard  g(kV22Env, nullptr);
        Build     b = load_and_build(false, kHuge);
        const bool ok = b.st.ok() && b.w && b.w->dense_fp8_cache_bytes() > 0u && b.w->dense_fp8_cache_bytes() == b.planned;
        trunk_bytes   = b.planned;
        trunk_tensors = b.tensors;
        check_cond(ok, "P22d trunk-only cache built (" + std::to_string(trunk_tensors) + " tensors, " +
                           std::to_string(trunk_bytes) + " B)" + (b.st.ok() ? std::string() : ": " + b.st.message));
    }
    uint64_t total = 0;
    {
        EnvGuard   g(kV22Env, nullptr);
        Build      b  = load_and_build(true, kHuge);
        bool       ok = b.st.ok() && b.w != nullptr;
        if (ok) {
            total = b.planned;
            ok    = b.w->dense_fp8_cache_bytes() == total && total > trunk_bytes && b.tensors == trunk_tensors + 7u;
            for (const DenseWeight* d : mtp_core(*b.w)) ok = ok && cached(d);
            for (const DenseWeight* d : mtp_fallback(*b.w)) ok = ok && !d->fp8_w.valid() && !d->fp8_row_scale.valid();
            ok = ok && b.w->unwired_bytes_overlapping_engine_buffers() == 0u;
        }
        check_cond(ok, "P22d kv_only default: cache adds mtp.{fc_embedding, fc_hidden, attn_hc.{down,up}, attn.{k,v,idx_qk}} "
                       "only (" + std::to_string(b.tensors) + " tensors, " + std::to_string(total) + " B), audit clean");
    }
    {
        EnvGuard g(kV22Env, "1");
        Build    b  = load_and_build(true, kHuge);
        bool     ok = b.st.ok() && b.w != nullptr;
        if (ok) {
            ok = b.w->dense_fp8_cache_bytes() == b.planned && b.planned > total && b.tensors == trunk_tensors + 14u;
            for (const DenseWeight* d : mtp_core(*b.w)) ok = ok && cached(d);
            for (const DenseWeight* d : mtp_fallback(*b.w)) ok = ok && cached(d);
        }
        check_cond(ok, "P22d STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1 at build: also caches mtp.attn.{q,o}, mlp_hc, shared expert ("
                           + std::to_string(b.tensors) + " tensors)");
    }
    if (total == 0u) return false;
    {
        EnvGuard g(kV22Env, nullptr);
        bool     ok = true;
        for (const uint64_t avail : {uint64_t(0), uint64_t(1), uint64_t(8ULL << 30), kHeadroom, kHeadroom + total - 1u}) {
            Build b = load_and_build(true, avail);
            ok = ok && b.st.ok() && b.w && b.w->dense_fp8_cache_bytes() == 0u && b.planned == total && none_cached(*b.w);
        }
        check_cond(ok, "P22d MemAvailable < cache + 16 GiB (0, 1 B, 8 GiB, 16 GiB, 16 GiB + cache - 1 B): skipped, nothing cached");
    }
    {
        EnvGuard g(kV22Env, nullptr);
        Build    b  = load_and_build(true, kHeadroom + total);
        bool     ok = b.st.ok() && b.w && b.w->dense_fp8_cache_bytes() == total;
        if (ok) {
            for (const DenseWeight* d : mtp_core(*b.w)) ok = ok && cached(d);
        }
        check_cond(ok, "P22d MemAvailable == cache + 16 GiB exactly: built, mtp.* cached");
    }
    return all_ok;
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
    ok = prop_vec_gdn_kv_batch(*dev, cfg) && ok;
    ok = prop_vec_kv_append_prefill(*dev, cfg) && ok;
    ok = prop_rmsnorm_vec_single_read(*dev, cfg) && ok;
    ok = prop_v10_interleave_and_batch(cfg) && ok;
    ok = prop_v17_local_bytes() && ok;
    ok = prop_v17_headscreen_b16(*dev, cfg) && ok;
    ok = prop_v20_func_attrs() && ok;
    ok = prop_v20_batch_vs_c1(*dev, cfg) && ok;
    ok = prop_v20_engine_c1_vs_batch(cfg) && ok;
    ok = prop_v22_dense_fp8_cache_mtp(*dev) && ok;
    ok = prop_v22_mtp_prefill_state_parity(cfg) && ok;
    ok = prop_v22_engine_token_parity(cfg) && ok;
    std::printf("\n%s\n", ok ? "ALL PROPERTIES PASS" : "PROPERTY FAILURES");
    return ok ? 0 : 1;
}
