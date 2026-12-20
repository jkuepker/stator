// tests/property/prop_qwen4_kernels.cu — randomized property suite for the Qwen4 IEEE-strict CUDA kernels
// (`stator::qwen4::Qwen4Kernels`, sm_121a) and the family-agnostic greedy / Mode B samplers.
//
// Properties (every one is a bitwise memcmp or an exact / statistically bounded oracle):
//   1. Rows-exact (contract §0.4, AGENTS.md §4): for every kernel family, the per-row output of an R-row launch is
//      bitwise identical to the same row of the R = 8 launch, for every R = 1..8 (random order), and rows >= R are
//      never written. Strides whose default depends on R are pinned; in-place buffers are restored between runs.
//      Covered: bf16_gemv (BF16 / F32 / fused HcWrite), fp8b128_gemv, moe_layer (router, route, union, FP8 experts,
//      swiglu, shared expert, combine incl. hf_bitwise + hc_fuse), rmsnorm, rmsnorm_gated, hc_read (rmsnorm grouped,
//      lowrank_act, hc_mix), hc_write, embed_hc_init, rope64 (incl. in place), gdn_conv (+ tape), gdn_gates,
//      gdn_recurrent (+ tape, + aliased state), qsa_compress, qsa_score, qsa_topk, kv_append + attn_decode (dense /
//      sparse) + attn_ref, ple_ngram_ids, ple_gather, ple_layer (ple_gate + ple_conv), argmax, sample,
//      st_dispatch_sample_greedy, and spec_verify_mode_b (per-sequence exact in n_seq).
//   2. GDN: gdn_replay(tape, a) state == gdn_recurrent(rows = a) state bitwise; gdn_chunk causal prefix exactness;
//      ring_commit and qsa_tail_commit against exact host oracles.
//   3. Exhaustive 256-code E4M3 decode through qw4_ple_gather (scale 1 and the PLE scalar scale: both products are
//      exact in FP32, so the host RNE oracle is bitwise); FP8_Block128 invariants (uniform 2^e scale => output
//      exactly 2^e y; perturbing one scale block only changes its 128-row output band; BF16 store == RNE(F32)).
//   4. Mode B zero bias (qw4_spec_verify_mode_b and st_dispatch_sample_mode_b): the first emitted token ~ p_0 and
//      the bonus ~ p_1 (chi^2 at alpha ~ 1e-6 via Wilson-Hilferty + total-variation bound), acceptance rate ==
//      sum min(p, q), a p = 0 token is never emitted; q == p (uniform logits, power-of-two vocab) accepts every draft.
//      Regression: a draft with p(d) = 0 (logit -inf / NaN) and q(d) in {0, -1, NaN} is always rejected at a random
//      row j (earlier drafts accepted) and resampled from p_j > 0 tokens only, in both Mode B implementations.
//   5. Philox4x32-10: Random123 KAT on the host implementation, GPU qw4_philox_fill == host for random counters.
//
// Seed: SplitMix64, default fixed; override with `--seed <u64>` / `--seed=<u64>` or STATOR_PROP_SEED (0x.. ok). The
// seed is printed at start-up and next to every failure. All random draws are derived from raw SplitMix64 bits (no
// std:: distributions), so a seed reproduces bit-identically across standard libraries.
//
// Exit code: 0 = all pass, 1 = failure (CPU or GPU), 77 = no CUDA device (pure-CPU checks still run first), 2 = usage.

#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/kernels/qw4_common.cuh"
#include "models/qwen4/kernels/qw4_fp8row_dispatch.hpp"
#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"
#include "models/qwen4/kernels/qw4_prefill_dispatch.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using stator::BufferView;
using stator::CudaBuffer;
using stator::CudaDevice;
using stator::CudaStream;
using stator::SamplerDispatchParams;
using stator::Status;
using namespace stator::qwen4;

namespace q4d = stator::qwen4::detail;

// Test-only hook defined in src/models/qwen4/kernels/qw4_decode_graph.cu (v0.18 kernels' cudaFuncGetAttributes).
namespace stator::qwen4::detail {
cudaError_t qw4_v18_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n);
void        qw4_v18_launch_counts_for_test(uint64_t* score_multi, uint64_t* attn_v2);
} // namespace stator::qwen4::detail

namespace {

constexpr uint32_t kR         = QW4_MAX_ROWS;
constexpr uint8_t  kSentinel  = 0xA5u;
constexpr uint64_t kDefaultSeed = 0x5EED0F57A70A2026ULL;
constexpr float    kInf       = std::numeric_limits<float>::infinity();

// =================================================================================================================
// Reporting
// =================================================================================================================
uint64_t g_seed     = kDefaultSeed;
int      g_checks   = 0;
int      g_failures = 0;

__attribute__((format(printf, 2, 3))) bool check(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    if (!ok) {
        std::printf("   (reproduce: --seed 0x%016" PRIx64 ")", g_seed);
    }
    std::printf("\n");
    return ok;
}

__attribute__((format(printf, 1, 2))) std::string fmt(const char* f, ...) {
    char    buf[320];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

void print_summary() {
    std::printf("\n=== prop_qwen4_kernels: %d checks, %d failures (seed 0x%016" PRIx64 ") ===\n", g_checks, g_failures,
                g_seed);
}

// =================================================================================================================
// SplitMix64 (all randomness derives from raw bits: reproducible across standard libraries)
// =================================================================================================================
struct SplitMix64 {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return uint32_t(next() >> 32); }
    uint32_t below(uint32_t n) { return uint32_t((uint64_t(u32()) * n) >> 32); } // n > 0
    double   unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); } // [0, 1)
};

SplitMix64 g_rng;

float uni(float lo, float hi) {
    return lo + (hi - lo) * float(g_rng.unit());
}

// =================================================================================================================
// Host numerics
// =================================================================================================================
uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float bitsf(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE RNE FP32 -> BF16 (NaN quietened), identical to qw4_f2bf.
uint16_t f2bf(float f) {
    uint32_t u = fbits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf2f(uint16_t h) {
    return bitsf(uint32_t(h) << 16);
}

bool bf_isnan(uint16_t h) {
    return (h & 0x7F80u) == 0x7F80u && (h & 0x007Fu) != 0u;
}

// Independent E4M3 (OCP FP8, bias 7, no inf, S.1111.111 = NaN) reference.
float e4m3_ref(uint32_t c) {
    const uint32_t e   = (c >> 3) & 15u;
    const uint32_t m   = c & 7u;
    const bool     neg = (c & 0x80u) != 0u;
    if (e == 15u && m == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const double mag = (e == 0u) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + double(m) / 8.0, int(e) - 7);
    return neg ? -float(mag) : float(mag);
}

std::vector<uint16_t> rbf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) {
        x = f2bf(uni(lo, hi));
    }
    return v;
}

std::vector<float> rf32(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) {
        x = uni(lo, hi);
    }
    return v;
}

// Moderate E4M3 codes (|v| <= 3.75, incl. subnormals and both zeros; never NaN).
std::vector<uint8_t> re4m3(size_t n) {
    std::vector<uint8_t> v(n);
    for (uint8_t& c : v) {
        const uint32_t e = g_rng.below(9u), m = g_rng.below(8u), sg = g_rng.below(2u);
        c = uint8_t((sg << 7) | (e << 3) | m);
    }
    return v;
}

std::vector<float> rope_inv_freq() {
    std::vector<float> v(QW4_ROT_PAIRS);
    rope_inv_freq_fp32(kRopeTheta, v.data());
    return v;
}

// =================================================================================================================
// GPU harness (managed buffers; every frame is synchronised before the host touches a buffer)
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
};

Gpu* g_gpu = nullptr;

[[noreturn]] void fatal(const char* what, const char* msg) {
    ++g_failures;
    std::fprintf(stderr, "FATAL: %s: %s (seed 0x%016" PRIx64 ") -- aborting (CUDA context errors are sticky)\n",
                 what, msg, g_seed);
    std::printf("  [FAIL] FATAL: %s: %s\n", what, msg);
    print_summary();
    std::fflush(stdout);
    std::exit(1);
}

struct Buf {
    CudaBuffer cb;
    uint8_t*   h() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T>
    T* as() const {
        return static_cast<T*>(cb.host_ptr);
    }
    BufferView view() const { return cb.view(); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(off, len); }
    uint64_t   bytes() const { return cb.size; }
};

Buf make_buf(uint64_t bytes) {
    Buf          b;
    const Status st = g_gpu->dev->alloc_managed(std::max<uint64_t>(bytes, 16), 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        fatal("alloc_managed", st.message.c_str());
    }
    std::memset(b.cb.host_ptr, 0, size_t(b.cb.size));
    return b;
}

template <typename T>
Buf buf_from(const std::vector<T>& v) {
    Buf b = make_buf(uint64_t(v.size()) * sizeof(T));
    std::memcpy(b.h(), v.data(), v.size() * sizeof(T));
    return b;
}

std::vector<uint8_t> image(const Buf& b) {
    return std::vector<uint8_t>(b.h(), b.h() + b.bytes());
}

void load(const Buf& b, const std::vector<uint8_t>& img) {
    std::memcpy(b.h(), img.data(), img.size());
}

std::vector<uint8_t> sentinel_image(const Buf& b) {
    return std::vector<uint8_t>(size_t(b.bytes()), kSentinel);
}

template <typename F>
Status frame(F&& enc) {
    CudaStream&       s   = *g_gpu->stream;
    const Status      est = enc(s);
    const Status      sst = s.synchronize();
    const cudaError_t ce  = cudaGetLastError();
    if (ce != cudaSuccess) {
        fatal(cudaGetErrorName(ce), cudaGetErrorString(ce));
    }
    if (!sst.ok()) {
        fatal("CudaStream::synchronize", sst.message.c_str());
    }
    return est;
}

const Qwen4Kernels& K() {
    return g_gpu->k;
}

#define PROP_TRY(expr)                        \
    do {                                      \
        const ::stator::Status _ps = (expr);  \
        if (!_ps.ok()) {                      \
            return _ps;                       \
        }                                     \
    } while (0)

// Runs `enc` in one frame; reports (and returns false) on a dispatcher error.
template <typename F>
bool run_ok(const char* what, F&& enc) {
    const Status st = frame(std::forward<F>(enc));
    if (!st.ok()) {
        check(false, "%s: dispatch failed: %s", what, st.message.c_str());
        return false;
    }
    return true;
}

// =================================================================================================================
// Rows-exact harness
// =================================================================================================================
using BytesFn = std::function<uint64_t(uint32_t, uint32_t)>; // (R, unit) -> compared bytes; 0: unit not produced
using RunFn   = std::function<Status(CudaStream&, uint32_t)>;

struct Out {
    const Buf*           buf = nullptr;
    std::vector<uint8_t> init;       // contents restored before every run (sentinel or pristine in-place data)
    uint64_t             stride = 0; // bytes between units
    uint64_t             off    = 0; // byte offset of the compared region inside a unit
    uint32_t             units  = 0;
    BytesFn              bytes;
};

struct Reset {
    const Buf*           buf = nullptr;
    std::vector<uint8_t> init;
};

Out unit_out(const Buf& b, bool keep, uint64_t stride, uint64_t off, uint32_t units, BytesFn bytes) {
    Out o;
    o.buf    = &b;
    o.init   = keep ? image(b) : sentinel_image(b);
    o.stride = stride;
    o.off    = off;
    o.units  = units;
    o.bytes  = std::move(bytes);
    return o;
}

Out row_out(const Buf& b, uint64_t row_stride, uint64_t row_bytes, bool keep = false) {
    return unit_out(b, keep, row_stride, 0, kR,
                    [row_bytes](uint32_t R, uint32_t u) -> uint64_t { return u < R ? row_bytes : 0; });
}

Reset keep_reset(const Buf& b) {
    return Reset{&b, image(b)};
}

Reset sentinel_reset(const Buf& b) {
    return Reset{&b, sentinel_image(b)};
}

// For every R = 1..8 (random order, R = 8 repeated): restore, run, and require produced units bitwise equal to the
// first R = 8 run and unproduced units untouched. Also rejects a vacuous pass (a produced unit left at its initial
// contents by the R = 8 run).
void rows_exact(const std::string& name, const std::vector<Out>& outs, const std::vector<Reset>& resets,
                const RunFn& run) {
    auto prep = [&]() {
        for (const Out& o : outs) {
            load(*o.buf, o.init);
        }
        for (const Reset& r : resets) {
            load(*r.buf, r.init);
        }
    };
    prep();
    Status st = frame([&](CudaStream& cs) { return run(cs, kR); });
    if (!st.ok()) {
        check(false, "%s: R = %u dispatch failed: %s", name.c_str(), kR, st.message.c_str());
        return;
    }
    std::vector<std::vector<uint8_t>> ref;
    size_t                            produced = 0, unwritten = 0, geometry = 0;
    for (const Out& o : outs) {
        ref.push_back(image(*o.buf));
        for (uint32_t u = 0; u < o.units; ++u) {
            const uint64_t b   = o.bytes(kR, u);
            const uint64_t pos = uint64_t(u) * o.stride + o.off;
            if (b == 0) {
                continue;
            }
            if (pos + b > o.init.size()) {
                ++geometry;
                continue;
            }
            ++produced;
            if (std::memcmp(ref.back().data() + pos, o.init.data() + pos, size_t(b)) == 0) {
                ++unwritten;
            }
        }
    }
    std::array<uint32_t, kR> order{};
    for (uint32_t i = 0; i < kR; ++i) {
        order[i] = i + 1u;
    }
    for (uint32_t i = kR - 1u; i > 0u; --i) {
        std::swap(order[i], order[g_rng.below(i + 1u)]);
    }
    size_t      bad = 0, stray = 0;
    std::string first;
    for (const uint32_t R : order) {
        prep();
        st = frame([&](CudaStream& cs) { return run(cs, R); });
        if (!st.ok()) {
            check(false, "%s: R = %u dispatch failed: %s", name.c_str(), R, st.message.c_str());
            return;
        }
        for (size_t j = 0; j < outs.size(); ++j) {
            const Out&     o   = outs[j];
            const uint8_t* cur = o.buf->h();
            for (uint32_t u = 0; u < o.units; ++u) {
                const uint64_t b    = o.bytes(R, u);
                const bool     prod = b > 0;
                const uint64_t n    = prod ? b : o.bytes(kR, u);
                const uint64_t pos  = uint64_t(u) * o.stride + o.off;
                if (n == 0 || pos + n > o.init.size()) {
                    continue;
                }
                const uint8_t* want = prod ? ref[j].data() + pos : o.init.data() + pos;
                if (std::memcmp(cur + pos, want, size_t(n)) != 0) {
                    if (prod) {
                        ++bad;
                    } else {
                        ++stray;
                    }
                    if (first.empty()) {
                        first = fmt("; first: output %zu, R = %u, unit %u %s", j, R, u,
                                    prod ? "differs from R = 8" : "written although outside R");
                    }
                }
            }
        }
    }
    check(produced > 0 && geometry == 0 && unwritten == 0 && bad == 0 && stray == 0,
          "%s: rows-exact R = 1..8 (%zu units; %zu differ, %zu stray writes, %zu unwritten at R = 8, %zu geometry)%s",
          name.c_str(), produced, bad, stray, unwritten, geometry, first.c_str());
}

// =================================================================================================================
// 0. Pure-CPU checks (run before the device probe)
// =================================================================================================================
void cpu_philox_kat() {
    section("Philox4x32-10 host implementation: Random123 known-answer vectors");
    const uint4 k0 = q4d::qw4_philox4x32_10(make_uint4(0u, 0u, 0u, 0u), make_uint2(0u, 0u));
    const uint4 k1 = q4d::qw4_philox4x32_10(make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu),
                                            make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu));
    const uint4 k2 = q4d::qw4_philox4x32_10(make_uint4(0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u),
                                            make_uint2(0xA4093822u, 0x299F31D0u));
    const bool ok0 = k0.x == 0x6627E8D5u && k0.y == 0xE169C58Du && k0.z == 0xBC57AC4Cu && k0.w == 0x9B00DBD8u;
    const bool ok1 = k1.x == 0x408F276Du && k1.y == 0x41C83B0Eu && k1.z == 0xA20BC7C6u && k1.w == 0x6D5451FDu;
    const bool ok2 = k2.x == 0xD16CFE09u && k2.y == 0x94FDCCEBu && k2.z == 0x5001E420u && k2.w == 0x24126EA1u;
    check(ok0 && ok1 && ok2, "qw4_philox4x32_10 (host) matches the 3 Random123 KAT vectors (%d%d%d)", int(ok0),
          int(ok1), int(ok2));
}

void cpu_u01() {
    section("qw4_u01: exact 23-bit interior lattice (2k + 1) 2^-24, strictly inside (0, 1)");
    const float lo = q4d::qw4_u01(0u);
    const float hi = q4d::qw4_u01(0xFFFFFFFFu);
    size_t      bad = 0;
    for (int i = 0; i < 200000; ++i) {
        const float  u = q4d::qw4_u01(g_rng.u32());
        const double s = double(u) * 16777216.0;
        if (!(u > 0.0f && u < 1.0f) || s != std::floor(s) || std::fmod(s, 2.0) != 1.0) {
            ++bad;
        }
    }
    check(lo == std::ldexp(1.0f, -24) && hi == 1.0f - std::ldexp(1.0f, -24) && bad == 0,
          "u01(0) = 2^-24 (%a), u01(~0) = 1 - 2^-24 (%a), 200000 random draws on the lattice (%zu bad)", double(lo),
          double(hi), bad);
}

void cpu_e4m3_bf16_ref() {
    section("Host oracles: E4M3 reference decode and BF16 RNE");
    const bool spot = e4m3_ref(0x38u) == 1.0f && e4m3_ref(0x7Eu) == 448.0f && e4m3_ref(0xFEu) == -448.0f &&
                      e4m3_ref(0x01u) == std::ldexp(1.0f, -9) && e4m3_ref(0x08u) == std::ldexp(1.0f, -6) &&
                      e4m3_ref(0x00u) == 0.0f && !std::signbit(e4m3_ref(0x00u)) && std::signbit(e4m3_ref(0x80u)) &&
                      std::isnan(e4m3_ref(0x7Fu)) && std::isnan(e4m3_ref(0xFFu));
    size_t mono = 0;
    for (uint32_t c = 1; c < 0x7Fu; ++c) {
        mono += !(e4m3_ref(c) > e4m3_ref(c - 1u)) || e4m3_ref(c | 0x80u) != -e4m3_ref(c);
    }
    check(spot && mono == 0, "E4M3 oracle: 1.0, +-448, 2^-9, 2^-6, +-0, NaN codes; strictly monotone, odd (%zu bad)",
          mono);
    const bool rne = f2bf(1.0f + std::ldexp(1.0f, -8)) == 0x3F80u &&      // tie -> even
                     f2bf(1.0f + 3.0f * std::ldexp(1.0f, -8)) == 0x3F82u && // tie -> even (up)
                     f2bf(bitsf(0x3F808001u)) == 0x3F81u &&                 // above tie -> up
                     bf_isnan(f2bf(bitsf(0x7F800001u))) && f2bf(kInf) == 0x7F80u;
    size_t rt = 0;
    for (int i = 0; i < 4096; ++i) {
        const uint16_t h = uint16_t(g_rng.u32());
        rt += !bf_isnan(h) && f2bf(bf2f(h)) != h;
    }
    check(rne && rt == 0, "BF16 RNE: ties-to-even, above-tie rounds up, NaN quietened, round trip (%zu bad)", rt);
}

void cpu_ple_ids() {
    section("ple_ngram_row_ids_cpu: every row id lies in its head's shard [off_h, off_h + P_h)");
    std::vector<int32_t> ids(512);
    for (int32_t& t : ids) {
        t = g_rng.below(4u) == 0u ? kPleEosId : int32_t(g_rng.below(248320u));
    }
    const int32_t         ctx[2] = {kPleEosId, int32_t(g_rng.below(248320u))};
    std::vector<uint32_t> out(ids.size() * QW4_PLE_HEADS);
    ple_ngram_row_ids_cpu(ids.data(), uint32_t(ids.size()), ctx, kPleEosId, kPleHash, out.data());
    size_t bad = 0;
    for (size_t r = 0; r < ids.size(); ++r) {
        for (uint32_t hh = 0; hh < QW4_PLE_HEADS; ++hh) {
            const uint32_t v = out[r * QW4_PLE_HEADS + hh];
            bad += v < kPleHash.off[hh] || v >= kPleHash.off[hh] + kPleHash.prime[hh];
        }
    }
    check(bad == 0, "512 random rows x 16 heads in range (%zu bad)", bad);
}

// =================================================================================================================
// 1. Philox / E4M3 / FP8_Block128
// =================================================================================================================
void prop_philox_fill() {
    section("qw4_philox_fill: GPU == host Philox4x32-10 for random keys / counters");
    const uint32_t count = 1024u + g_rng.below(4096u);
    const uint64_t key   = g_rng.next();
    const uint32_t x0 = g_rng.u32(), cy = g_rng.u32(), cz = g_rng.u32(), cw = g_rng.u32();
    const Buf      out = make_buf(uint64_t(count) * 16u);
    if (!run_ok("philox_fill", [&](CudaStream& cs) {
            PhiloxArgs a{};
            a.out    = out.view();
            a.count  = count;
            a.key    = key;
            a.ctr_x0 = x0;
            a.ctr_y  = cy;
            a.ctr_z  = cz;
            a.ctr_w  = cw;
            return K().philox_fill(cs, a);
        })) {
        return;
    }
    size_t       bad = 0;
    const uint4* g   = out.as<uint4>();
    for (uint32_t i = 0; i < count; ++i) {
        const uint4 h = q4d::qw4_philox4x32_10(make_uint4(x0 + i, cy, cz, cw), make_uint2(uint32_t(key), uint32_t(key >> 32)));
        bad += g[i].x != h.x || g[i].y != h.y || g[i].z != h.z || g[i].w != h.w;
    }
    check(bad == 0, "%u counters (%zu mismatches)", count, bad);
}

void prop_e4m3_exhaustive() {
    section("Exhaustive E4M3 decode (256 codes) via qw4_ple_gather, scale 1 and the PLE scalar scale");
    std::vector<uint8_t> codes(256);
    for (uint32_t c = 0; c < 256u; ++c) {
        codes[c] = uint8_t(c);
    }
    const Buf table = buf_from(codes);
    const Buf rid   = buf_from(std::vector<uint32_t>{0u});
    const Buf e     = make_buf(256u * 2u);
    for (const float scale : {1.0f, kPleScalarScale}) {
        std::memset(e.h(), 0x5A, size_t(e.bytes())); // 0x5A5A: finite BF16 no E4M3 code maps to (0xFFFF would be NaN)
        if (!run_ok("ple_gather", [&](CudaStream& cs) {
                PleGatherArgs a{};
                a.table    = table.view();
                a.row_ids  = rid.view();
                a.e        = e.view();
                a.rows     = 1;
                a.n_heads  = 1;
                a.head_dim = 256;
                a.scale    = scale;
                return K().ple_gather(cs, a);
            })) {
            return;
        }
        size_t          bad = 0;
        const uint16_t* g   = e.as<uint16_t>();
        for (uint32_t c = 0; c < 256u; ++c) {
            const float ref = e4m3_ref(c);
            if (std::isnan(ref)) {
                bad += !bf_isnan(g[c]);
            } else {
                bad += g[c] != f2bf(ref * scale); // the FP32 product is exact (<= 9 significant bits)
            }
        }
        check(bad == 0, "scale %a: 254 finite codes bitwise (incl. -0 -> 0x8000, subnormals), 2 NaN codes (%zu bad)",
              double(scale), bad);
    }
}

size_t rne_mismatches(const Buf& y16, const Buf& y32, size_t count) {
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        bad += y16.as<uint16_t>()[i] != f2bf(y32.as<float>()[i]);
    }
    return bad;
}

void prop_fp8b128() {
    section("fp8b128_gemv: rows-exact, BF16 == RNE(F32), FP8_Block128 scale invariants");
    const uint32_t nb = 2u + g_rng.below(2u), kb = 2u + g_rng.below(2u);
    const uint32_t n = 128u * nb, k = 128u * kb;
    const Buf      x  = buf_from(rbf16(size_t(kR) * k, -1.0f, 1.0f));
    const Buf      wq = buf_from(re4m3(size_t(n) * k));
    std::vector<float> sc(size_t(nb) * kb);
    for (float& v : sc) {
        v = std::ldexp(1.0f + float(g_rng.unit()), -int(1u + g_rng.below(4u)));
    }
    const Buf sbuf = buf_from(sc);
    const Buf y16  = make_buf(uint64_t(kR) * n * 2u);
    const Buf y32  = make_buf(uint64_t(kR) * n * 4u);
    auto      args = [&](uint32_t R, bool f32) {
        Fp8GemvArgs a{};
        a.x       = x.view();
        a.w       = wq.view();
        a.scale   = sbuf.view();
        a.y       = f32 ? y32.view() : y16.view();
        a.rows    = R;
        a.n       = n;
        a.k       = k;
        a.out_f32 = f32;
        return a;
    };
    for (const bool f32 : {false, true}) {
        const uint64_t eb = f32 ? 4u : 2u;
        rows_exact(fmt("fp8b128_gemv[n=%u k=%u%s]", n, k, f32 ? " out_f32" : ""),
                   {row_out(f32 ? y32 : y16, n * eb, n * eb)}, {},
                   [&](CudaStream& cs, uint32_t R) { return K().fp8b128_gemv(cs, args(R, f32)); });
    }
    if (!run_ok("fp8b128_gemv", [&](CudaStream& cs) {
            PROP_TRY(K().fp8b128_gemv(cs, args(kR, false)));
            return K().fp8b128_gemv(cs, args(kR, true));
        })) {
        return;
    }
    check(rne_mismatches(y16, y32, size_t(kR) * n) == 0, "BF16 store == RNE(F32 store) for all %u x %u outputs", kR, n);

    auto run32 = [&](const std::vector<float>& scales, std::vector<float>* out) {
        std::memcpy(sbuf.h(), scales.data(), scales.size() * sizeof(float));
        if (!run_ok("fp8b128_gemv", [&](CudaStream& cs) { return K().fp8b128_gemv(cs, args(kR, true)); })) {
            return false;
        }
        out->assign(y32.as<float>(), y32.as<float>() + size_t(kR) * n);
        return true;
    };
    std::vector<float> y0, y1;
    if (!run32(sc, &y0)) {
        return;
    }
    size_t bad_pow2 = 0;
    for (int e = -3; e <= 3; ++e) {
        if (e == 0) {
            continue;
        }
        std::vector<float> sc2(sc);
        for (float& v : sc2) {
            v = std::ldexp(v, e);
        }
        if (!run32(sc2, &y1)) {
            return;
        }
        for (size_t i = 0; i < y0.size(); ++i) {
            bad_pow2 += fbits(y1[i]) != fbits(std::ldexp(y0[i], e));
        }
    }
    check(bad_pow2 == 0, "uniform 2^e block scales (e = -3..3) give exactly 2^e * y (%zu bad)", bad_pow2);

    const uint32_t     bn = g_rng.below(nb), bk = g_rng.below(kb);
    std::vector<float> sc3(sc);
    sc3[size_t(bn) * kb + bk] *= 3.0f;
    if (!run32(sc3, &y1)) {
        return;
    }
    size_t outside = 0, inside = 0;
    for (uint32_t r = 0; r < kR; ++r) {
        for (uint32_t i = 0; i < n; ++i) {
            const size_t idx  = size_t(r) * n + i;
            const bool   band = i / 128u == bn;
            const bool   diff = fbits(y1[idx]) != fbits(y0[idx]);
            outside += !band && diff;
            inside += band && diff;
        }
    }
    check(outside == 0 && inside > 0,
          "perturbing scale block (%u, %u) changes only output band [%u, %u) (%zu outside, %zu inside changed)", bn, bk,
          128u * bn, 128u * bn + 128u, outside, inside);
    std::memcpy(sbuf.h(), sc.data(), sc.size() * sizeof(float));
}

// =================================================================================================================
// 2. Dense GEMV / MoE
// =================================================================================================================
void prop_bf16_gemv() {
    section("bf16_gemv: rows-exact (BF16 / F32 / fused HcWrite), BF16 == RNE(F32)");
    const uint32_t n  = 33u + g_rng.below(96u);
    const uint32_t k  = 8u * (8u + g_rng.below(48u));
    const uint32_t hc = 4u;
    const Buf      x   = buf_from(rbf16(size_t(kR) * k, -1.0f, 1.0f));
    const Buf      w   = buf_from(rbf16(size_t(n) * k, -0.5f, 0.5f));
    const Buf      y16 = make_buf(uint64_t(kR) * n * 2u);
    const Buf      y32 = make_buf(uint64_t(kR) * n * 4u);
    const Buf      hx  = buf_from(rbf16(size_t(kR) * hc * n, -1.0f, 1.0f));
    const Buf      inj = buf_from(rbf16(size_t(kR) * hc, -2.0f, 2.0f));
    auto           args = [&](uint32_t R, bool f32, bool fuse) {
        Bf16GemvArgs a{};
        a.x       = x.view();
        a.w       = w.view();
        a.y       = f32 ? y32.view() : y16.view();
        a.rows    = R;
        a.n       = n;
        a.k       = k;
        a.out_f32 = f32;
        if (fuse) {
            a.hc_x     = hx.view();
            a.hc_inj   = inj.view();
            a.hc_fuse  = true;
            a.hc_count = hc;
        }
        return a;
    };
    for (int v = 0; v < 3; ++v) {
        const bool       f32 = v == 1, fuse = v == 2;
        std::vector<Out> outs;
        outs.push_back(f32 ? row_out(y32, uint64_t(n) * 4u, uint64_t(n) * 4u)
                           : row_out(y16, uint64_t(n) * 2u, uint64_t(n) * 2u));
        if (fuse) {
            outs.push_back(row_out(hx, uint64_t(hc) * n * 2u, uint64_t(hc) * n * 2u, true));
        }
        rows_exact(fmt("bf16_gemv[n=%u k=%u%s]", n, k, f32 ? " out_f32" : (fuse ? " hc_fuse" : "")), outs, {},
                   [&](CudaStream& cs, uint32_t R) { return K().bf16_gemv(cs, args(R, f32, fuse)); });
    }
    if (run_ok("bf16_gemv", [&](CudaStream& cs) {
            PROP_TRY(K().bf16_gemv(cs, args(kR, false, false)));
            return K().bf16_gemv(cs, args(kR, true, false));
        })) {
        check(rne_mismatches(y16, y32, size_t(kR) * n) == 0, "BF16 store == RNE(F32 store) for all %u x %u outputs",
              kR, n);
    }

    // Explicit G0 memcmp == 0 across R = 1 vs R = {2, 3, 4, 5, 8} covering regular SMEM (R=2..8),
    // SMEM-cap overflow (K = 4096 at R = 5, 8), smalln (router, in_proj_a/b, shared gate scalar),
    // and strided / hc_fuse / out_f32 variants.
    struct VerifyCfg {
        const char* label;
        uint32_t    n, k, x_extra, y_extra;
        bool        f32, hc;
    };
    static const VerifyCfg kVerifyCfgs[] = {
        {"shared_down-smem", 520, 512, 0, 0, false, true},
        {"qkv-smem-2048", 640, 2048, 16, 7, false, false},
        {"out_proj-smem-cap-4096", 576, 4096, 0, 0, true, false},
        {"router-smalln-256", 256, 2048, 0, 0, false, false},
        {"in_proj_ab-smalln-32", 32, 2048, 8, 5, true, false},
        {"shared_gate_scalar-smalln-1", 1, 2048, 0, 0, false, false},
    };
    static constexpr uint32_t kVerifyRs[] = {2u, 3u, 4u, 5u, 8u};
    for (const VerifyCfg& vc : kVerifyCfgs) {
        const uint32_t xs = vc.k + vc.x_extra;
        const uint32_t ys = vc.n + vc.y_extra;
        const uint32_t yb = vc.f32 ? 4u : 2u;
        const Buf      vx = buf_from(rbf16(size_t(kR) * xs, -1.0f, 1.0f));
        const Buf      vw = buf_from(rbf16(size_t(vc.n) * vc.k, -0.5f, 0.5f));
        const std::vector<uint16_t> hc0 = rbf16(size_t(kR) * hc * vc.n, -1.0f, 1.0f);
        const Buf      vinj = buf_from(rbf16(size_t(kR) * hc, -2.0f, 2.0f));
        const Buf      yref = make_buf(uint64_t(kR) * vc.n * yb);
        const Buf      href = buf_from(hc0);
        bool           ok   = true;
        for (uint32_t r = 0u; r < kR && ok; ++r) {
            ok = run_ok("bf16_gemv_r1_ref", [&](CudaStream& cs) {
                Bf16GemvArgs a1{};
                a1.x       = vx.at(uint64_t(r) * xs * 2u, uint64_t(vc.k) * 2u);
                a1.w       = vw.view();
                a1.y       = yref.at(uint64_t(r) * vc.n * yb, uint64_t(vc.n) * yb);
                a1.rows    = 1u;
                a1.n       = vc.n;
                a1.k       = vc.k;
                a1.out_f32 = vc.f32;
                if (vc.hc) {
                    a1.hc_x     = href.at(uint64_t(r) * hc * vc.n * 2u, uint64_t(hc) * vc.n * 2u);
                    a1.hc_inj   = vinj.at(uint64_t(r) * hc * 2u, uint64_t(hc) * 2u);
                    a1.hc_fuse  = true;
                    a1.hc_count = hc;
                }
                return K().bf16_gemv(cs, a1);
            });
        }
        const Buf   ymr = make_buf(uint64_t(kR) * ys * yb);
        const Buf   hmr = make_buf(uint64_t(kR) * hc * vc.n * 2u);
        std::string fail_at;
        for (const uint32_t R : kVerifyRs) {
            if (!ok) {
                break;
            }
            std::memset(ymr.h(), kSentinel, size_t(ymr.bytes()));
            std::memcpy(hmr.h(), hc0.data(), hc0.size() * 2u);
            if (!run_ok("bf16_gemv_verify_mr", [&](CudaStream& cs) {
                    Bf16GemvArgs am{};
                    am.x        = vx.view();
                    am.w        = vw.view();
                    am.y        = ymr.view();
                    am.rows     = R;
                    am.n        = vc.n;
                    am.k        = vc.k;
                    am.x_stride = xs;
                    am.y_stride = ys;
                    am.out_f32  = vc.f32;
                    if (vc.hc) {
                        am.hc_x     = hmr.view();
                        am.hc_inj   = vinj.view();
                        am.hc_fuse  = true;
                        am.hc_count = hc;
                    }
                    return K().bf16_gemv(cs, am);
                })) {
                ok = false;
                break;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                if (std::memcmp(ymr.h() + uint64_t(r) * ys * yb, yref.h() + uint64_t(r) * vc.n * yb,
                                size_t(vc.n) * yb) != 0) {
                    ok      = false;
                    fail_at = fmt(" (y diff at R=%u row=%u)", R, r);
                    break;
                }
            }
            if (ok && vc.hc && std::memcmp(hmr.h(), href.h(), size_t(R) * hc * vc.n * 2u) != 0) {
                ok      = false;
                fail_at = fmt(" (hc_x diff at R=%u)", R);
            }
        }
        check(ok, "bf16_gemv G0[%s n=%u k=%u xs=%u ys=%u]: R={2,3,4,5,8} == R=1 bitwise (memcmp==0)%s", vc.label,
              vc.n, vc.k, xs, ys, fail_at.c_str());
    }
}

void prop_moe_layer() {
    section("moe_layer (router GEMV, route, union, FP8 experts, swiglu, shared expert, combine): rows-exact");
    const uint32_t D = 128u, I = 128u, Is = 128u * (1u + g_rng.below(2u)), hc = 4u;
    const uint32_t E  = 8u + g_rng.below(9u);
    const uint32_t tk = 1u + g_rng.below(4u);
    auto           scales = [&](size_t cnt) {
        std::vector<float> v(cnt);
        for (float& s : v) {
            s = std::ldexp(1.0f + float(g_rng.unit()), -4);
        }
        return v;
    };
    const Buf x    = buf_from(rbf16(size_t(kR) * D, -1.0f, 1.0f));
    const Buf wr   = buf_from(rbf16(size_t(E) * D, -0.25f, 0.25f));
    const Buf wg   = buf_from(re4m3(size_t(E) * I * D));
    const Buf wu   = buf_from(re4m3(size_t(E) * I * D));
    const Buf wd   = buf_from(re4m3(size_t(E) * D * I));
    const Buf sg   = buf_from(scales(size_t(E) * (I / 128u) * (D / 128u)));
    const Buf su   = buf_from(scales(size_t(E) * (I / 128u) * (D / 128u)));
    const Buf sd   = buf_from(scales(size_t(E) * (D / 128u) * (I / 128u)));
    const Buf wsg  = buf_from(rbf16(size_t(Is) * D, -0.1f, 0.1f));
    const Buf wsu  = buf_from(rbf16(size_t(Is) * D, -0.1f, 0.1f));
    const Buf wsd  = buf_from(rbf16(size_t(D) * Is, -0.1f, 0.1f));
    const Buf wss  = buf_from(rbf16(D, -0.1f, 0.1f));
    const Buf lg   = make_buf(uint64_t(kR) * E * 2u);
    const Buf ids  = make_buf(uint64_t(kR) * tk * 4u);
    const Buf wts  = make_buf(uint64_t(kR) * tk * 2u);
    const Buf prb  = make_buf(uint64_t(kR) * E * 4u);
    const Buf uid  = make_buf(uint64_t(kR) * tk * 4u);
    const Buf ucn  = make_buf(4u);
    const Buf hh   = make_buf(uint64_t(kR) * tk * I * 2u);
    const Buf ye   = make_buf(uint64_t(kR) * tk * D * 2u);
    const Buf shg  = make_buf(uint64_t(kR) * Is * 2u);
    const Buf shu  = make_buf(uint64_t(kR) * Is * 2u);
    const Buf shh  = make_buf(uint64_t(kR) * Is * 2u);
    const Buf sho  = make_buf(uint64_t(kR) * D * 2u);
    const Buf shgt = make_buf(uint64_t(kR) * 2u);
    const Buf out  = make_buf(uint64_t(kR) * D * 2u);
    const Buf hx   = buf_from(rbf16(size_t(kR) * hc * D, -1.0f, 1.0f));
    const Buf hinj = buf_from(rbf16(size_t(kR) * hc, -2.0f, 2.0f));
    MoeExpertWeights ew{};
    ew.w_gate    = wg.view();
    ew.s_gate    = sg.view();
    ew.w_up      = wu.view();
    ew.s_up      = su.view();
    ew.w_down    = wd.view();
    ew.s_down    = sd.view();
    ew.n_experts = E;
    ew.d_model   = D;
    ew.d_ff      = I;
    for (const bool alt : {false, true}) { // alt: hf_bitwise + fused HcWrite epilogue
        std::vector<Out> outs = {row_out(out, D * 2u, D * 2u),       row_out(ids, tk * 4u, tk * 4u),
                                 row_out(wts, tk * 2u, tk * 2u),     row_out(prb, E * 4u, E * 4u),
                                 row_out(lg, E * 2u, E * 2u),        row_out(hh, tk * I * 2u, tk * I * 2u),
                                 row_out(ye, tk * D * 2u, tk * D * 2u), row_out(sho, D * 2u, D * 2u),
                                 row_out(shg, Is * 2u, Is * 2u),     row_out(shu, Is * 2u, Is * 2u),
                                 row_out(shh, Is * 2u, Is * 2u),     row_out(shgt, 2u, 2u)};
        if (alt) {
            outs.push_back(row_out(hx, hc * D * 2u, hc * D * 2u, true));
        }
        rows_exact(fmt("moe_layer[E=%u top_k=%u I_s=%u%s]", E, tk, Is, alt ? " hf_bitwise hc_fuse" : ""), outs,
                   {sentinel_reset(uid), sentinel_reset(ucn)}, [&](CudaStream& cs, uint32_t R) {
                       MoeLayerArgs a{};
                       a.x                = x.view();
                       a.w_router         = wr.view();
                       a.experts          = ew;
                       a.w_sh_gate        = wsg.view();
                       a.w_sh_up          = wsu.view();
                       a.w_sh_down        = wsd.view();
                       a.w_sh_gate_scalar = wss.view();
                       a.shared_ff        = Is;
                       a.logits           = lg.view();
                       a.ids              = ids.view();
                       a.weights          = wts.view();
                       a.probs            = prb.view();
                       a.union_ids        = uid.view();
                       a.union_count      = ucn.view();
                       a.h                = hh.view();
                       a.y_experts        = ye.view();
                       a.sh_g             = shg.view();
                       a.sh_u             = shu.view();
                       a.sh_h             = shh.view();
                       a.sh_out           = sho.view();
                       a.sh_gate          = shgt.view();
                       a.out              = out.view();
                       a.hc_x             = hx.view();
                       a.hc_inj           = hinj.view();
                       a.rows             = R;
                       a.top_k            = tk;
                       a.hf_bitwise       = alt;
                       a.hc_fuse          = alt;
                       a.hc_count         = hc;
                       return K().moe_layer(cs, a);
                   });
    }
}

// =================================================================================================================
// 3. Norms / HC / RoPE
// =================================================================================================================
void prop_norms() {
    section("rmsnorm (grouped, (1 + w) / plain) and rmsnorm_gated: rows-exact");
    {
        const uint32_t nseg = 1u + g_rng.below(4u), seg = 32u * (1u + g_rng.below(8u)), W = nseg * seg;
        const bool     grouped = g_rng.below(2u) == 1u, add_one = g_rng.below(2u) == 1u;
        const uint32_t wl = grouped ? W : seg;
        const Buf      x  = buf_from(rbf16(size_t(kR) * W, -2.0f, 2.0f));
        const Buf      w  = buf_from(rbf16(wl, -0.5f, 0.5f));
        const Buf      y  = make_buf(uint64_t(kR) * W * 2u);
        rows_exact(fmt("rmsnorm[n_seg=%u seg=%u w_len=%u add_one=%d]", nseg, seg, wl, int(add_one)),
                   {row_out(y, W * 2u, W * 2u)}, {}, [&](CudaStream& cs, uint32_t R) {
                       RmsNormArgs a{};
                       a.x       = x.view();
                       a.w       = w.view();
                       a.y       = y.view();
                       a.rows    = R;
                       a.n_seg   = nseg;
                       a.seg_len = seg;
                       a.w_len   = wl;
                       a.add_one = add_one;
                       return K().rmsnorm(cs, a);
                   });
    }
    {
        const uint32_t heads = 1u + g_rng.below(4u), dim = 32u << g_rng.below(3u), W = heads * dim;
        const Buf      x = buf_from(rbf16(size_t(kR) * W, -2.0f, 2.0f));
        const Buf      z = buf_from(rbf16(size_t(kR) * W, -3.0f, 3.0f));
        const Buf      w = buf_from(rbf16(dim, -1.0f, 1.0f));
        const Buf      y = make_buf(uint64_t(kR) * W * 2u);
        rows_exact(fmt("rmsnorm_gated[heads=%u dim=%u]", heads, dim), {row_out(y, W * 2u, W * 2u)}, {},
                   [&](CudaStream& cs, uint32_t R) {
                       GatedNormArgs a{};
                       a.x     = x.view();
                       a.z     = z.view();
                       a.w     = w.view();
                       a.y     = y.view();
                       a.rows  = R;
                       a.heads = heads;
                       a.dim   = dim;
                       return K().rmsnorm_gated(cs, a);
                   });
    }
}

void prop_hc() {
    section("hc_read (grouped rmsnorm, GEMVs, lowrank_act, hc_mix), hc_write, embed_hc_init: rows-exact");
    const uint32_t D = 64u, hc = 4u, rank = 32u, W = hc * D;
    {
        const Buf x    = buf_from(rbf16(size_t(kR) * W, -2.0f, 2.0f));
        const Buf wn   = buf_from(rbf16(W, -0.5f, 0.5f));
        const Buf wdn  = buf_from(rbf16(size_t(rank) * W, -0.1f, 0.1f));
        const Buf wup  = buf_from(rbf16(size_t(W) * rank, -0.2f, 0.2f));
        const Buf winj = buf_from(rbf16(size_t(hc) * W, -0.1f, 0.1f));
        const Buf nrm  = make_buf(uint64_t(kR) * W * 2u);
        const Buf dd   = make_buf(uint64_t(kR) * rank * 2u);
        const Buf aa   = make_buf(uint64_t(kR) * rank * 2u);
        const Buf uu   = make_buf(uint64_t(kR) * W * 2u);
        const Buf injr = make_buf(uint64_t(kR) * hc * 2u);
        const Buf xin  = make_buf(uint64_t(kR) * D * 2u);
        const Buf inj  = make_buf(uint64_t(kR) * hc * 2u);
        for (const bool has_inj : {true, false}) {
            std::vector<Out> outs = {row_out(xin, D * 2u, D * 2u), row_out(nrm, W * 2u, W * 2u),
                                     row_out(dd, rank * 2u, rank * 2u), row_out(aa, rank * 2u, rank * 2u),
                                     row_out(uu, W * 2u, W * 2u)};
            if (has_inj) {
                outs.push_back(row_out(inj, hc * 2u, hc * 2u));
                outs.push_back(row_out(injr, hc * 2u, hc * 2u));
            }
            rows_exact(fmt("hc_read[D=%u hc=%u rank=%u has_inj=%d]", D, hc, rank, int(has_inj)), outs, {},
                       [&](CudaStream& cs, uint32_t R) {
                           HcReadArgs ha{};
                           ha.x        = x.view();
                           ha.w_norm   = wn.view();
                           ha.w_down   = wdn.view();
                           ha.w_up     = wup.view();
                           ha.w_inj    = winj.view();
                           ha.normed   = nrm.view();
                           ha.d        = dd.view();
                           ha.a        = aa.view();
                           ha.u        = uu.view();
                           ha.inj_raw  = injr.view();
                           ha.x_in     = xin.view();
                           ha.inj      = inj.view();
                           ha.rows     = R;
                           ha.d_model  = D;
                           ha.hc_count = hc;
                           ha.rank     = rank;
                           ha.has_inj  = has_inj;
                           return K().hc_read(cs, ha);
                       });
        }
    }
    {
        const Buf x   = buf_from(rbf16(size_t(kR) * W, -1.0f, 1.0f));
        const Buf y   = buf_from(rbf16(size_t(kR) * D, -1.0f, 1.0f));
        const Buf inj = buf_from(rbf16(size_t(kR) * hc, 0.0f, 2.0f));
        rows_exact("hc_write (in place)", {row_out(x, W * 2u, W * 2u, true)}, {}, [&](CudaStream& cs, uint32_t R) {
            HcWriteArgs a{};
            a.x        = x.view();
            a.y        = y.view();
            a.inj      = inj.view();
            a.rows     = R;
            a.d_model  = D;
            a.hc_count = hc;
            return K().hc_write(cs, a);
        });
    }
    {
        const uint32_t       vocab = 50u + g_rng.below(200u);
        std::vector<int32_t> idv(kR);
        for (int32_t& t : idv) {
            t = int32_t(g_rng.below(vocab));
        }
        const Buf ids = buf_from(idv);
        const Buf emb = buf_from(rbf16(size_t(vocab) * D, -1.0f, 1.0f));
        const Buf x   = make_buf(uint64_t(kR) * W * 2u);
        rows_exact(fmt("embed_hc_init[vocab=%u]", vocab), {row_out(x, W * 2u, W * 2u)}, {},
                   [&](CudaStream& cs, uint32_t R) {
                       EmbedArgs a{};
                       a.ids      = ids.view();
                       a.embed    = emb.view();
                       a.x        = x.view();
                       a.rows     = R;
                       a.d_model  = D;
                       a.hc_count = hc;
                       a.vocab    = vocab;
                       return K().embed_hc_init(cs, a);
                   });
    }
}

void prop_rope() {
    section("rope64 (partial interleaved mRoPE): rows-exact, separate output and in place");
    const uint32_t       heads = 1u + g_rng.below(3u), hd = 64u * (1u + g_rng.below(4u)), W = heads * hd;
    std::vector<int32_t> pos(3u * kR);
    for (int32_t& p : pos) {
        p = int32_t(g_rng.below(1u << 20));
    }
    const Buf x   = buf_from(rbf16(size_t(kR) * W, -2.0f, 2.0f));
    const Buf y   = make_buf(uint64_t(kR) * W * 2u);
    const Buf pb  = buf_from(pos);
    const Buf inv = buf_from(rope_inv_freq());
    for (const bool inplace : {false, true}) {
        rows_exact(fmt("rope64[heads=%u head_dim=%u%s]", heads, hd, inplace ? " in place" : ""),
                   {inplace ? row_out(x, W * 2u, W * 2u, true) : row_out(y, W * 2u, W * 2u)}, {},
                   [&](CudaStream& cs, uint32_t R) {
                       RopeArgs a{};
                       a.x          = x.view();
                       a.positions  = pb.view();
                       a.inv_freq   = inv.view();
                       a.y          = inplace ? x.view() : y.view();
                       a.rows       = R;
                       a.heads      = heads;
                       a.head_dim   = hd;
                       a.pos_stride = kR; // pinned: the default (= rows) depends on R
                       return K().rope64(cs, a);
                   });
    }
}

// Reference 1-column scalar GDN recurrent kernel (exact scalar algorithm, no float2 / __ldcs / __stcs)
// used to verify 0-bit memcmp == 0 equivalence of vectorized qw4_gdn_recurrent across aligned & unaligned pointers,
// for both kWarps = 8 (v0.11.0 256-thread default) and kWarps = 4 (STATOR_NO_V11_GDN_FAST=1 128-thread rollback).
template <uint32_t kWarps>
__global__ void prop_gdn_recurrent_scalar_ref(const uint16_t* qkv, const float* beta, const float* g,
                                              const float* state_in, float* state_out, uint16_t* out, uint8_t* tape,
                                              Qw4GdnParams p) {
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    __shared__ float tg_k[QW4_GDN_DK];
    __shared__ float tg_q[QW4_GDN_DK];
    __shared__ float tg_red[4];
    __shared__ float tg_part[kWarps][32];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = q4d::qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t v     = slice * 32u + lane;
    const uint32_t kb    = sgi * kK;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[kK];
#pragma unroll
    for (uint32_t i = 0u; i < kK; ++i) {
        S[i] = state_in[sbase + uint64_t(kb + i) * QW4_GDN_DV + v];
    }

    auto sum128 = [&](float sq) -> float {
        if constexpr (kWarps == 4u) {
            return q4d::qw4_block_sum128(sq, tg_red, sgi, lane);
        } else {
            const float ws = q4d::qw4_warp_sum(sq);
            if (lane == 0u && sgi < 4u) {
                tg_red[sgi] = ws;
            }
            __syncthreads();
            const float tot = __fadd_rn(__fadd_rn(__fadd_rn(tg_red[0], tg_red[1]), tg_red[2]), tg_red[3]);
            __syncthreads();
            return tot;
        }
    };

    const uint32_t R = p.rows;
    for (uint32_t r = 0u; r < R; ++r) {
        const uint16_t* row   = qkv + uint64_t(r) * p.qkv_stride;
        const float     kraw  = (kWarps == 4u || tid < QW4_GDN_DK)
                                    ? q4d::qw4_bf2f(row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid])
                                    : 0.0f;
        const float     qraw  = (kWarps == 4u || tid < QW4_GDN_DK)
                                    ? q4d::qw4_bf2f(row[hk * QW4_GDN_DK + tid])
                                    : 0.0f;
        const uint16_t  vbits = row[2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v];
        const float     ssk   = sum128(__fmul_rn(kraw, kraw));
        if (kWarps == 4u || tid < QW4_GDN_DK) {
            tg_k[tid] = __fmul_rn(kraw, rsqrtf(__fadd_rn(ssk, 1e-6f)));
        }
        const float     ssq   = sum128(__fmul_rn(qraw, qraw));
        if (kWarps == 4u || tid < QW4_GDN_DK) {
            tg_q[tid] = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ssq, 1e-6f))), 0.08838834764831845f);
        }
        __syncthreads();

        const float bt    = beta[uint64_t(r) * p.hv + j];
        const float gt    = g[uint64_t(r) * p.hv + j];
        const float decay = expf(gt);
        float       acc   = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            S[i] = __fmul_rn(S[i], decay);
            acc  = fmaf(S[i], tg_k[kb + i], acc);
        }
        tg_part[sgi][lane] = acc;
        __syncthreads();
        float kv;
        if constexpr (kWarps == 4u) {
            kv = __fadd_rn(__fadd_rn(__fadd_rn(tg_part[0][lane], tg_part[1][lane]), tg_part[2][lane]),
                           tg_part[3][lane]);
        } else {
            const float p01 = __fadd_rn(tg_part[0][lane], tg_part[1][lane]);
            const float p23 = __fadd_rn(tg_part[2][lane], tg_part[3][lane]);
            const float p45 = __fadd_rn(tg_part[4][lane], tg_part[5][lane]);
            const float p67 = __fadd_rn(tg_part[6][lane], tg_part[7][lane]);
            kv              = __fadd_rn(__fadd_rn(p01, p23), __fadd_rn(p45, p67));
        }
        __syncthreads();
        const float delta = __fmul_rn(__fsub_rn(q4d::qw4_bf2f(vbits), kv), bt);
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            S[i] = fmaf(tg_k[kb + i], delta, S[i]);
        }

        if (p.write_out != 0u) {
            float oacc = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < kK; ++i) {
                oacc = fmaf(S[i], tg_q[kb + i], oacc);
            }
            tg_part[sgi][lane] = oacc;
            __syncthreads();
            if (sgi == 0u) {
                float o;
                if constexpr (kWarps == 4u) {
                    o = __fadd_rn(__fadd_rn(__fadd_rn(tg_part[0][lane], tg_part[1][lane]), tg_part[2][lane]),
                                  tg_part[3][lane]);
                } else {
                    const float p01 = __fadd_rn(tg_part[0][lane], tg_part[1][lane]);
                    const float p23 = __fadd_rn(tg_part[2][lane], tg_part[3][lane]);
                    const float p45 = __fadd_rn(tg_part[4][lane], tg_part[5][lane]);
                    const float p67 = __fadd_rn(tg_part[6][lane], tg_part[7][lane]);
                    o               = __fadd_rn(__fadd_rn(p01, p23), __fadd_rn(p45, p67));
                }
                out[(uint64_t(r) * p.hv + j) * QW4_GDN_DV + v] = q4d::qw4_f2bf(o);
            }
        }
        if (p.write_tape != 0u && r + 1u < R) {
            uint8_t*       trow  = tape + uint64_t(r) * p.tape_row_bytes;
            const uint32_t v_off = p.hk * QW4_GDN_DK * 2u;
            const uint32_t g_off = v_off + p.hv * QW4_GDN_DV * 2u;
            const uint32_t b_off = g_off + p.hv * 4u;
            if (sgi == 0u) {
                reinterpret_cast<uint16_t*>(trow + v_off)[j * QW4_GDN_DV + v] = vbits;
                if ((j % grp) == 0u) {
                    reinterpret_cast<uint16_t*>(trow)[hk * QW4_GDN_DK + v] =
                        row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + v];
                }
            }
            if (slice == 0u && tid == 0u) {
                reinterpret_cast<float*>(trow + g_off)[j] = gt;
                reinterpret_cast<float*>(trow + b_off)[j] = bt;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0u; i < kK; ++i) {
        state_out[sbase + uint64_t(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

void prop_gdn_vec_vs_scalar() {
    section("GDN vectorized float2 __ldcs/__stcs vs scalar reference: 0-bit parity (256T fast & 128T rollback, Hv <= 32, R = 1..8)");
    struct GdnCase {
        const char* label;
        uint32_t    hk, hv;
        uint32_t    sin_off, sout_off; // 0 (8B aligned) or 4 (4B aligned, unaligned for float2)
        uint32_t    qkv_off, out_off;  // 0 (4B aligned) or 2 (2B aligned, unaligned for uint32)
        uint32_t    qkv_extra_stride;  // 0 or odd (e.g. 3)
        bool        aliased;
    };
    static const GdnCase kCases[] = {
        {"aligned-hv1", 1, 1, 0, 0, 0, 0, 0, false},
        {"aligned-hv4-alias", 2, 4, 0, 0, 0, 0, 0, true},
        {"unaligned-s4-q2-o2-hv4", 2, 4, 4, 4, 2, 2, 3, false},
        {"unaligned-alias-s4-hv8", 4, 8, 4, 4, 2, 2, 1, true},
        {"mixed-align-sin0-sout4-hv16", 8, 16, 0, 4, 0, 2, 0, false},
        {"qwen4-full-hv32-aligned", 16, 32, 0, 0, 0, 0, 0, false},
        {"qwen4-full-hv32-unaligned", 16, 32, 4, 4, 2, 2, 3, true},
    };
    static constexpr uint32_t kTestRs[] = {1u, 2u, 3u, 4u, 5u, 8u};

    for (const bool rollback : {false, true}) {
        if (rollback) {
            setenv("STATOR_NO_V11_GDN_FAST", "1", 1);
        } else {
            unsetenv("STATOR_NO_V11_GDN_FAST");
        }
        const uint32_t blk_threads = rollback ? 128u : 256u;

        const char*       prev_bf16 = std::getenv(stator::qwen4::prefill::kGdnBf16DisableEnv);
        const bool        had_bf16  = prev_bf16 != nullptr;
        const std::string sav_bf16  = had_bf16 ? std::string(prev_bf16) : std::string();
        setenv(stator::qwen4::prefill::kGdnBf16DisableEnv, "1", 1); // isolate TF32 <= 2e-3 check below; unset for split invariance
        for (const GdnCase& c : kCases) {
            const uint32_t width   = 2u * c.hk * QW4_GDN_DK + c.hv * QW4_GDN_DV;
            const uint32_t qs      = width + c.qkv_extra_stride;
            const uint32_t trb     = gdn_tape_row_bytes(c.hk, c.hv);
            const uint32_t moff    = gdn_tape_mixed_off(c.hk, c.hv);
            const uint64_t sfloats = uint64_t(c.hv) * QW4_GDN_DK * QW4_GDN_DV;
            const uint64_t sbytes  = sfloats * 4u;
            const uint64_t obytes  = uint64_t(kR) * c.hv * QW4_GDN_DV * 2u;

            const std::vector<float>    sinit = rf32(size_t(sfloats), -0.25f, 0.25f);
            const std::vector<uint16_t> qkvh  = rbf16(size_t(kR) * qs, -1.0f, 1.0f);
            const Buf                   beta  = buf_from(rf32(size_t(kR) * c.hv, 0.05f, 0.95f));
            const Buf                   gg    = buf_from(rf32(size_t(kR) * c.hv, -2.0f, -0.01f));

            const Buf qkv   = make_buf(uint64_t(kR) * qs * 2u + c.qkv_off);
            std::memcpy(qkv.h() + c.qkv_off, qkvh.data(), qkvh.size() * 2u);
            const Buf sin_v = make_buf(sbytes + c.sin_off);
            const Buf sin_r = make_buf(sbytes + c.sin_off);
            const Buf sot_v = make_buf(sbytes + c.sout_off);
            const Buf sot_r = make_buf(sbytes + c.sout_off);
            const Buf out_v = make_buf(obytes + c.out_off);
            const Buf out_r = make_buf(obytes + c.out_off);
            const Buf tp_v  = make_buf(uint64_t(kR - 1u) * trb);
            const Buf tp_r  = make_buf(uint64_t(kR - 1u) * trb);

            bool        ok = true;
            std::string fail_at;
            for (const uint32_t R : kTestRs) {
                for (const bool wt : {false, true}) {
                    if (!ok) {
                        break;
                    }
                    const bool     wo    = !wt || (R & 1u) != 0u;
                    const uint64_t qspan = (uint64_t(R - 1u) * qs + width) * 2u;
                    std::memcpy(sin_v.h() + c.sin_off, sinit.data(), size_t(sbytes));
                    std::memcpy(sin_r.h() + c.sin_off, sinit.data(), size_t(sbytes));
                    std::memset(sot_v.h(), kSentinel, size_t(sot_v.bytes()));
                    std::memset(sot_r.h(), kSentinel, size_t(sot_r.bytes()));
                    std::memset(out_v.h(), kSentinel, size_t(out_v.bytes()));
                    std::memset(out_r.h(), kSentinel, size_t(out_r.bytes()));
                    std::memset(tp_v.h(), kSentinel, size_t(tp_v.bytes()));
                    std::memset(tp_r.h(), kSentinel, size_t(tp_r.bytes()));

                    const BufferView si_v = sin_v.at(c.sin_off, sbytes);
                    const BufferView so_v = c.aliased ? si_v : sot_v.at(c.sout_off, sbytes);
                    const BufferView si_r = sin_r.at(c.sin_off, sbytes);
                    const BufferView so_r = c.aliased ? si_r : sot_r.at(c.sout_off, sbytes);

                    if (!run_ok("gdn_vec_vs_scalar", [&](CudaStream& cs) {
                            GdnRecurrentArgs a{};
                            a.qkv            = qkv.at(c.qkv_off, qspan);
                            a.beta           = beta.at(0, uint64_t(R) * c.hv * 4u);
                            a.g              = gg.at(0, uint64_t(R) * c.hv * 4u);
                            a.state_in       = si_v;
                            a.state_out      = so_v;
                            a.out            = wo ? out_v.at(c.out_off, uint64_t(R) * c.hv * QW4_GDN_DV * 2u)
                                                  : BufferView{};
                            a.tape           = (wt && R > 1u) ? tp_v.at(0, uint64_t(R - 1u) * trb) : BufferView{};
                            a.rows           = R;
                            a.hv             = c.hv;
                            a.hk             = c.hk;
                            a.qkv_stride     = qs;
                            a.write_out      = wo;
                            a.write_tape     = wt;
                            a.tape_row_bytes = trb;
                            PROP_TRY(K().gdn_recurrent(cs, a));

                            const bool         do_tape = wt && R > 1u;
                            const Qw4GdnParams rp{R, c.hv, c.hk, qs, wo ? 1u : 0u, do_tape ? 1u : 0u, trb, 0u};
                            const BufferView   qkv_v  = qkv.at(c.qkv_off, qspan);
                            const BufferView   out_rv = out_r.at(c.out_off, uint64_t(R) * c.hv * QW4_GDN_DV * 2u);
                            auto               cu_st  = static_cast<cudaStream_t>(cs.raw_stream());
                            if (rollback) {
                                prop_gdn_recurrent_scalar_ref<4u><<<dim3(4, c.hv), dim3(128), 0, cu_st>>>(
                                    qkv_v.dev_ptr<const uint16_t>(), beta.view().dev_ptr<const float>(),
                                    gg.view().dev_ptr<const float>(), si_r.dev_ptr<const float>(), so_r.dev_ptr<float>(),
                                    wo ? out_rv.dev_ptr<uint16_t>() : nullptr,
                                    do_tape ? tp_r.view().dev_ptr<uint8_t>() : nullptr, rp);
                            } else {
                                prop_gdn_recurrent_scalar_ref<8u><<<dim3(4, c.hv), dim3(256), 0, cu_st>>>(
                                    qkv_v.dev_ptr<const uint16_t>(), beta.view().dev_ptr<const float>(),
                                    gg.view().dev_ptr<const float>(), si_r.dev_ptr<const float>(), so_r.dev_ptr<float>(),
                                    wo ? out_rv.dev_ptr<uint16_t>() : nullptr,
                                    do_tape ? tp_r.view().dev_ptr<uint8_t>() : nullptr, rp);
                            }
                            const cudaError_t ce = cudaGetLastError();
                            return ce == cudaSuccess ? Status::Ok()
                                                     : Status::Err(stator::ErrorCode::BackendError, cudaGetErrorString(ce));
                        })) {
                        ok = false;
                        break;
                    }

                    const uint8_t* sv_p = c.aliased ? (sin_v.h() + c.sin_off) : (sot_v.h() + c.sout_off);
                    const uint8_t* sr_p = c.aliased ? (sin_r.h() + c.sin_off) : (sot_r.h() + c.sout_off);
                    if (std::memcmp(sv_p, sr_p, size_t(sbytes)) != 0) {
                        ok      = false;
                        fail_at = fmt(" (state_out diff at R=%u wt=%d)", R, int(wt));
                    }
                    if (ok && wo &&
                        std::memcmp(out_v.h() + c.out_off, out_r.h() + c.out_off,
                                    size_t(uint64_t(R) * c.hv * QW4_GDN_DV * 2u)) != 0) {
                        ok      = false;
                        fail_at = fmt(" (out diff at R=%u wt=%d)", R, int(wt));
                    }
                    if (ok && wt && R > 1u) {
                        for (uint32_t u = 0u; u + 1u < R; ++u) {
                            if (std::memcmp(tp_v.h() + uint64_t(u) * trb, tp_r.h() + uint64_t(u) * trb, size_t(moff)) !=
                                0) {
                                ok      = false;
                                fail_at = fmt(" (tape diff at R=%u row=%u)", R, u);
                                break;
                            }
                        }
                    }
                    if (ok && wt && R == kR) {
                        const uint32_t acc = 3u;
                        std::memcpy(sin_v.h() + c.sin_off, sinit.data(), size_t(sbytes));
                        std::memcpy(sin_r.h() + c.sin_off, sinit.data(), size_t(sbytes));
                        std::memset(sot_v.h(), kSentinel, size_t(sot_v.bytes()));
                        std::memset(sot_r.h(), kSentinel, size_t(sot_r.bytes()));
                        if (!run_ok("gdn_replay_vec_vs_scalar", [&](CudaStream& cs) {
                                GdnReplayArgs ra{};
                                ra.tape           = tp_v.view();
                                ra.state_in       = si_v;
                                ra.state_out      = so_v;
                                ra.accepted       = acc;
                                ra.hv             = c.hv;
                                ra.hk             = c.hk;
                                ra.tape_row_bytes = trb;
                                PROP_TRY(K().gdn_replay(cs, ra));

                                const Qw4GdnParams rp{acc, c.hv, c.hk, qs, 0u, 0u, trb, 0u};
                                const BufferView   qkv_v = qkv.at(c.qkv_off, (uint64_t(acc - 1u) * qs + width) * 2u);
                                auto               cu_st = static_cast<cudaStream_t>(cs.raw_stream());
                                if (rollback) {
                                    prop_gdn_recurrent_scalar_ref<4u><<<dim3(4, c.hv), dim3(128), 0, cu_st>>>(
                                        qkv_v.dev_ptr<const uint16_t>(), beta.view().dev_ptr<const float>(),
                                        gg.view().dev_ptr<const float>(), si_r.dev_ptr<const float>(),
                                        so_r.dev_ptr<float>(), nullptr, nullptr, rp);
                                } else {
                                    prop_gdn_recurrent_scalar_ref<8u><<<dim3(4, c.hv), dim3(256), 0, cu_st>>>(
                                        qkv_v.dev_ptr<const uint16_t>(), beta.view().dev_ptr<const float>(),
                                        gg.view().dev_ptr<const float>(), si_r.dev_ptr<const float>(),
                                        so_r.dev_ptr<float>(), nullptr, nullptr, rp);
                                }
                                const cudaError_t ce = cudaGetLastError();
                                return ce == cudaSuccess
                                           ? Status::Ok()
                                           : Status::Err(stator::ErrorCode::BackendError, cudaGetErrorString(ce));
                            })) {
                            ok = false;
                            break;
                        }
                        if (std::memcmp(sv_p, sr_p, size_t(sbytes)) != 0) {
                            ok      = false;
                            fail_at = " (gdn_replay state_out diff)";
                        }
                    }
                }
            }
            check(ok,
                  "gdn_recurrent+replay[%uT %s hk=%u hv=%u]: R={1,2,3,4,5,8} wt={0,1} == scalar ref (memcmp==0)%s",
                  blk_threads, c.label, c.hk, c.hv, fail_at.c_str());
        }
    }
    unsetenv("STATOR_NO_V11_GDN_FAST");
}

// v0.11.0 property suite: 0-bit parity & dynamic rollback (STATOR_NO_V11_GDN_FAST=1) for:
//   - qw4_gdn_conv_tiled (rows = 1..15, 16..200, aligned & unaligned weights, non-default strides, tape)
//   - qw4_gdn_chunk_prep / qw4_gdn_chunk_scan (aligned & unaligned, partial & multi-chunk tokens)
//   - qw4_gdn_recurrent / qw4_gdn_replay 256T vs 128T rollback tolerance + dynamic env toggling
void prop_gdn_v11_fast_and_rollback() {
    section("GDN v0.11.0: conv_tiled, chunk_prep/scan, 256T recurrent+replay 0-bit parity & STATOR_NO_V11_GDN_FAST=1");

    // 1. qw4_gdn_conv: rows in {1, 7, 15, 16, 17, 63, 64, 65, 129, 200}, odd C + full C=8192, unaligned w + strides.
    {
        static constexpr uint32_t kConvRows[] = {1u, 7u, 15u, 16u, 17u, 63u, 64u, 65u, 129u, 200u};
        static constexpr uint32_t kConvCh[]   = {17u, 257u, 1024u, 8192u};
        size_t                    diffs = 0u, guards = 0u, cases = 0u;
        std::string               first;
        for (const uint32_t R : kConvRows) {
            const uint32_t C    = kConvCh[g_rng.below(4u)];
            const uint32_t xs   = C + g_rng.below(4u);
            const uint32_t ys   = C + g_rng.below(4u);
            const uint32_t woff = (g_rng.below(2u) != 0u) ? 2u : 0u;
            const bool     wt   = (g_rng.below(2u) != 0u) && (R > 1u) && (R <= QW4_MAX_ROWS);
            const uint32_t trb  = 2u * C + 16u;
            const uint32_t moff = 8u;

            const Buf mixed = buf_from(rbf16(size_t(R) * xs, -2.0f, 2.0f));
            const Buf sin   = buf_from(rbf16(size_t(3) * C, -2.0f, 2.0f));
            const Buf cw    = make_buf(size_t(C) * 8u + woff);
            const auto wh   = rbf16(size_t(C) * 4u, -0.6f, 0.6f);
            std::memcpy(cw.h() + woff, wh.data(), wh.size() * 2u);

            const Buf y_fast = make_buf(size_t(R) * ys * 2u + 32u);
            const Buf y_ref  = make_buf(size_t(R) * ys * 2u + 32u);
            const Buf s_fast = make_buf(size_t(3) * C * 2u + 32u);
            const Buf s_ref  = make_buf(size_t(3) * C * 2u + 32u);
            const Buf t_fast = make_buf(wt ? size_t(R - 1u) * trb : 16u);
            const Buf t_ref  = make_buf(wt ? size_t(R - 1u) * trb : 16u);
            std::memset(y_fast.h(), kSentinel, size_t(y_fast.bytes()));
            std::memset(y_ref.h(), kSentinel, size_t(y_ref.bytes()));
            std::memset(s_fast.h(), kSentinel, size_t(s_fast.bytes()));
            std::memset(s_ref.h(), kSentinel, size_t(s_ref.bytes()));
            std::memset(t_fast.h(), kSentinel, size_t(t_fast.bytes()));
            std::memset(t_ref.h(), kSentinel, size_t(t_ref.bytes()));

            auto run_conv = [&](bool no_fast, const Buf& y, const Buf& so, const Buf& tp) -> bool {
                if (no_fast) setenv("STATOR_NO_V11_GDN_FAST", "1", 1);
                else unsetenv("STATOR_NO_V11_GDN_FAST");
                return run_ok("prop_gdn_conv_v11", [&](CudaStream& cs) {
                    GdnConvArgs a{};
                    a.mixed          = mixed.view();
                    a.state_in       = sin.view();
                    a.w              = cw.at(woff, uint64_t(C) * 8u);
                    a.y              = y.at(0, uint64_t(R) * ys * 2u);
                    a.state_out      = so.at(0, uint64_t(3) * C * 2u);
                    a.tape           = wt ? tp.view() : BufferView{};
                    a.rows           = R;
                    a.channels       = C;
                    a.x_stride       = xs;
                    a.y_stride       = ys;
                    a.write_tape     = wt;
                    a.tape_row_bytes = trb;
                    a.tape_mixed_off = moff;
                    return K().gdn_conv(cs, a);
                });
            };
            if (!run_conv(false, y_fast, s_fast, t_fast) || !run_conv(true, y_ref, s_ref, t_ref)) {
                unsetenv("STATOR_NO_V11_GDN_FAST");
                return;
            }
            ++cases;
            if (std::memcmp(y_fast.h(), y_ref.h(), size_t(y_fast.bytes())) != 0 ||
                std::memcmp(s_fast.h(), s_ref.h(), size_t(s_fast.bytes())) != 0 ||
                (wt && std::memcmp(t_fast.h(), t_ref.h(), size_t(R - 1u) * trb) != 0)) {
                ++diffs;
                if (first.empty()) first = fmt(" (R=%u C=%u wt=%d woff=%u)", R, C, int(wt), woff);
            }
            for (uint32_t i = 0; i < 32u; ++i) {
                guards += y_fast.h()[size_t(R) * ys * 2u + i] != kSentinel;
                guards += s_fast.h()[size_t(3) * C * 2u + i] != kSentinel;
            }
        }
        unsetenv("STATOR_NO_V11_GDN_FAST");
        check(diffs == 0u && guards == 0u,
              "gdn_conv_tiled vs baseline across %zu shapes (R=1..200, aligned/unaligned w): 0-bit diff (%zu diffs, %zu guard)%s",
              cases, diffs, guards, first.c_str());
    }

    // 2. qw4_gdn_chunk_prep + qw4_gdn_chunk_scan: fast vs STATOR_NO_V11_GDN_FAST=1 (0-bit on out, state, work).
    {
        static constexpr uint32_t kTokens[] = {1u, 33u, 64u, 65u, 130u, 256u};
        size_t                    diffs = 0u, cases = 0u;
        std::string               first;
        for (const uint32_t T : kTokens) {
            const bool     unalign = (g_rng.below(2u) != 0u);
            const uint32_t hk = 2u, hv = 4u;
            const uint32_t width  = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
            const uint32_t qstr   = width + (unalign ? 3u : 0u);
            const uint32_t qoff   = unalign ? 2u : 0u;
            const uint32_t woff   = unalign ? 4u : 0u;
            const uint64_t wbytes = gdn_chunk_work_bytes(T, hv);
            const uint64_t sbytes = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
            const uint64_t obytes = uint64_t(T) * hv * QW4_GDN_DV * 2u;

            const Buf qkv  = make_buf(uint64_t(T) * qstr * 2u + qoff);
            const auto qh  = rbf16(size_t(T) * qstr, -1.0f, 1.0f);
            std::memcpy(qkv.h() + qoff, qh.data(), qh.size() * 2u);
            const Buf beta = buf_from(rf32(size_t(T) * hv, 0.05f, 0.95f));
            const Buf gg   = buf_from(rf32(size_t(T) * hv, -2.0f, -0.01f));
            const Buf sin  = buf_from(rf32(size_t(sbytes / 4u), -0.2f, 0.2f));
            const Buf wf   = make_buf(wbytes + woff);
            const Buf wr   = make_buf(wbytes + woff);
            const Buf sf   = make_buf(sbytes);
            const Buf sr   = make_buf(sbytes);
            const Buf of   = make_buf(obytes);
            const Buf or_  = make_buf(obytes);

            auto run_ch = [&](bool no_fast, const Buf& w, const Buf& so, const Buf& o) -> bool {
                if (no_fast) setenv("STATOR_NO_V11_GDN_FAST", "1", 1);
                else unsetenv("STATOR_NO_V11_GDN_FAST");
                return run_ok("prop_gdn_chunk_v11", [&](CudaStream& cs) {
                    GdnChunkArgs a{};
                    a.qkv        = qkv.at(qoff, uint64_t(T) * qstr * 2u);
                    a.beta       = beta.view();
                    a.g          = gg.view();
                    a.work       = w.at(woff, wbytes);
                    a.state_in   = sin.view();
                    a.state_out  = so.view();
                    a.out        = o.view();
                    a.tokens     = T;
                    a.hv         = hv;
                    a.hk         = hk;
                    a.qkv_stride = qstr;
                    return K().gdn_chunk(cs, a);
                });
            };
            if (!run_ch(false, wf, sf, of) || !run_ch(true, wr, sr, or_)) {
                unsetenv("STATOR_NO_V11_GDN_FAST");
                return;
            }
            ++cases;
            if (std::memcmp(of.h(), or_.h(), size_t(obytes)) != 0 ||
                std::memcmp(sf.h(), sr.h(), size_t(sbytes)) != 0 ||
                std::memcmp(wf.h() + woff, wr.h() + woff, size_t(wbytes)) != 0) {
                ++diffs;
                if (first.empty()) first = fmt(" (T=%u unalign=%d)", T, int(unalign));
            }
        }
        unsetenv("STATOR_NO_V11_GDN_FAST");
        check(diffs == 0u,
              "gdn_chunk_prep + gdn_chunk_scan fast vs STATOR_NO_V11_GDN_FAST=1 across %zu cases: 0-bit diff on out, state, work (%zu diffs)%s",
              cases, diffs, first.c_str());
    }

    // 3. 256T fast vs 128T rollback: replay == recurrent (both modes) + tight FP32/BF16 agreement between 256T and 128T.
    {
        const uint32_t hk = 2u, hv = 4u, R = 8u;
        const uint32_t width   = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
        const uint32_t trb     = gdn_tape_row_bytes(hk, hv);
        const uint64_t sfloats = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV;
        const Buf      qkv     = buf_from(rbf16(size_t(R) * width, -1.0f, 1.0f));
        const Buf      beta    = buf_from(rf32(size_t(R) * hv, 0.05f, 0.95f));
        const Buf      gg      = buf_from(rf32(size_t(R) * hv, -2.0f, -0.01f));
        const Buf      sin     = buf_from(rf32(size_t(sfloats), -0.25f, 0.25f));
        const Buf      s256    = make_buf(sfloats * 4u);
        const Buf      s128    = make_buf(sfloats * 4u);
        const Buf      o256    = make_buf(uint64_t(R) * hv * QW4_GDN_DV * 2u);
        const Buf      o128    = make_buf(uint64_t(R) * hv * QW4_GDN_DV * 2u);
        const Buf      tp256   = make_buf(uint64_t(R - 1u) * trb);
        const Buf      tp128   = make_buf(uint64_t(R - 1u) * trb);
        const Buf      sr256   = make_buf(sfloats * 4u);
        const Buf      sr128   = make_buf(sfloats * 4u);
        const Buf      sa256   = make_buf(sfloats * 4u);
        const Buf      sa128   = make_buf(sfloats * 4u);

        auto run_rec = [&](bool no_fast, uint32_t rows, const Buf& so, const Buf& oo, const Buf& tp) -> bool {
            if (no_fast) setenv("STATOR_NO_V11_GDN_FAST", "1", 1);
            else unsetenv("STATOR_NO_V11_GDN_FAST");
            return run_ok("prop_gdn_rec_v11", [&](CudaStream& cs) {
                GdnRecurrentArgs a{};
                a.qkv = qkv.view(); a.beta = beta.view(); a.g = gg.view();
                a.state_in = sin.view(); a.state_out = so.view(); a.out = oo.view();
                a.tape = tp.bytes() > 16 ? tp.view() : BufferView{};
                a.rows = rows; a.hv = hv; a.hk = hk;
                a.write_out = true; a.write_tape = tp.bytes() > 16; a.tape_row_bytes = trb;
                return K().gdn_recurrent(cs, a);
            });
        };
        auto run_rep = [&](bool no_fast, uint32_t acc, const Buf& tp, const Buf& so) -> bool {
            if (no_fast) setenv("STATOR_NO_V11_GDN_FAST", "1", 1);
            else unsetenv("STATOR_NO_V11_GDN_FAST");
            return run_ok("prop_gdn_rep_v11", [&](CudaStream& cs) {
                GdnReplayArgs ra{};
                ra.tape = tp.view(); ra.state_in = sin.view(); ra.state_out = so.view();
                ra.accepted = acc; ra.hv = hv; ra.hk = hk; ra.tape_row_bytes = trb;
                return K().gdn_replay(cs, ra);
            });
        };
        const Buf dummy = make_buf(16u);
        if (!run_rec(false, R, s256, o256, tp256) || !run_rec(true, R, s128, o128, tp128) ||
            !run_rec(false, 5u, sa256, o256, dummy) || !run_rep(false, 5u, tp256, sr256) ||
            !run_rec(true, 5u, sa128, o128, dummy) || !run_rep(true, 5u, tp128, sr128)) {
            unsetenv("STATOR_NO_V11_GDN_FAST");
            return;
        }
        // Re-run fast without restart to prove dynamic env re-read.
        if (!run_rec(false, R, s256, o256, tp256)) {
            return;
        }
        unsetenv("STATOR_NO_V11_GDN_FAST");

        const bool rep256_ok = std::memcmp(sa256.h(), sr256.h(), size_t(sfloats * 4u)) == 0;
        const bool rep128_ok = std::memcmp(sa128.h(), sr128.h(), size_t(sfloats * 4u)) == 0;
        float      max_sdiff = 0.0f;
        for (size_t i = 0; i < size_t(sfloats); ++i) {
            max_sdiff = std::max(max_sdiff, std::fabs(s256.as<float>()[i] - s128.as<float>()[i]));
        }
        float max_odiff = 0.0f;
        for (size_t i = 0; i < size_t(R) * hv * QW4_GDN_DV; ++i) {
            max_odiff = std::max(max_odiff, std::fabs(bf2f(o256.as<uint16_t>()[i]) - bf2f(o128.as<uint16_t>()[i])));
        }
        check(rep256_ok && rep128_ok && max_sdiff <= 1e-5f && max_odiff <= 1e-2f,
              "gdn_recurrent/replay 256T vs 128T rollback: replay-exact (%d/%d), max_state_diff=%.2e, max_out_diff=%.2e",
              int(rep256_ok), int(rep128_ok), double(max_sdiff), double(max_odiff));
    }
}

// =================================================================================================================
// 4. Gated DeltaNet
// =================================================================================================================
void prop_gdn() {
    section("GDN: conv (+ tape), gates, recurrent (+ tape, aliased state): rows-exact; replay == recurrent; chunk "
            "causal prefix; ring_commit oracle");
    static const uint32_t kShapes[3][2] = {{1u, 1u}, {1u, 2u}, {2u, 4u}};
    const uint32_t        si = g_rng.below(3u);
    const uint32_t        hk = kShapes[si][0], hv = kShapes[si][1];
    const uint32_t        width = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
    const uint32_t        trb = gdn_tape_row_bytes(hk, hv), moff = gdn_tape_mixed_off(hk, hv);
    const uint64_t        sfloats = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV;

    // ---- gdn_conv ----
    {
        const Buf mixed = buf_from(rbf16(size_t(kR) * width, -1.0f, 1.0f));
        const Buf cst   = buf_from(rbf16(size_t(3) * width, -1.0f, 1.0f));
        const Buf cw    = buf_from(rbf16(size_t(width) * 4u, -0.5f, 0.5f));
        const Buf cy    = make_buf(uint64_t(kR) * width * 2u);
        const Buf cso   = make_buf(uint64_t(3) * width * 2u);
        const Buf tape  = make_buf(uint64_t(kR - 1u) * trb);
        for (const bool wt : {false, true}) {
            std::vector<Out> outs = {row_out(cy, width * 2u, width * 2u)};
            if (wt) {
                outs.push_back(unit_out(tape, false, trb, moff, kR - 1u, [width](uint32_t R, uint32_t u) -> uint64_t {
                    return u + 1u < R ? uint64_t(width) * 2u : 0u;
                }));
            }
            rows_exact(fmt("gdn_conv[C=%u%s]", width, wt ? " write_tape" : ""), outs, {sentinel_reset(cso)},
                       [&](CudaStream& cs, uint32_t R) {
                           GdnConvArgs a{};
                           a.mixed          = mixed.view();
                           a.state_in       = cst.view();
                           a.w              = cw.view();
                           a.y              = cy.view();
                           a.state_out      = cso.view();
                           a.tape           = tape.view();
                           a.rows           = R;
                           a.channels       = width;
                           a.write_tape     = wt;
                           a.tape_row_bytes = trb;
                           a.tape_mixed_off = moff;
                           return K().gdn_conv(cs, a);
                       });
        }
    }
    // ---- gdn_gates ----
    {
        const uint32_t hvg  = 1u + g_rng.below(70u);
        const Buf      ga   = buf_from(rbf16(size_t(kR) * hvg, -3.0f, 3.0f));
        const Buf      gb   = buf_from(rbf16(size_t(kR) * hvg, -3.0f, 3.0f));
        const Buf      alog = buf_from(rbf16(hvg, -1.0f, 1.0f));
        const Buf      dtb  = buf_from(rbf16(hvg, -1.0f, 1.0f));
        const Buf      beta = make_buf(uint64_t(kR) * hvg * 4u);
        const Buf      gg   = make_buf(uint64_t(kR) * hvg * 4u);
        rows_exact(fmt("gdn_gates[hv=%u]", hvg), {row_out(beta, hvg * 4u, hvg * 4u), row_out(gg, hvg * 4u, hvg * 4u)},
                   {}, [&](CudaStream& cs, uint32_t R) {
                       GdnGatesArgs a{};
                       a.a       = ga.view();
                       a.b       = gb.view();
                       a.a_log   = alog.view();
                       a.dt_bias = dtb.view();
                       a.beta    = beta.view();
                       a.g       = gg.view();
                       a.rows    = R;
                       a.hv      = hvg;
                       return K().gdn_gates(cs, a);
                   });
    }
    // ---- gdn_recurrent / gdn_replay ----
    const std::vector<float> sinit = rf32(size_t(sfloats), -0.2f, 0.2f);
    const Buf                qkv   = buf_from(rbf16(size_t(kR) * width, -1.0f, 1.0f));
    const Buf                beta  = buf_from(rf32(size_t(kR) * hv, 0.05f, 0.95f));
    const Buf                gg    = buf_from(rf32(size_t(kR) * hv, -2.0f, -0.01f));
    const Buf                s_in  = buf_from(sinit);
    const Buf                sout  = make_buf(sfloats * 4u);
    const Buf                salias = buf_from(sinit);
    const Buf                out   = make_buf(uint64_t(kR) * hv * QW4_GDN_DV * 2u);
    const Buf                tape  = make_buf(uint64_t(kR - 1u) * trb);
    auto rec = [&](uint32_t R, const Buf& si_, const Buf& so_, bool write_out, bool write_tape) {
        GdnRecurrentArgs a{};
        a.qkv        = qkv.view();
        a.beta       = beta.view();
        a.g          = gg.view();
        a.state_in   = si_.view();
        a.state_out  = so_.view();
        a.out        = out.view();
        a.tape       = tape.view();
        a.rows       = R;
        a.hv         = hv;
        a.hk         = hk;
        a.write_out  = write_out;
        a.write_tape = write_tape;
        return a;
    };
    const uint64_t ob = uint64_t(hv) * QW4_GDN_DV * 2u;
    rows_exact(fmt("gdn_recurrent[hk=%u hv=%u write_tape]", hk, hv),
               {row_out(out, ob, ob), unit_out(tape, false, trb, 0, kR - 1u, [moff](uint32_t R, uint32_t u) -> uint64_t {
                    return u + 1u < R ? moff : 0u;
                })},
               {sentinel_reset(sout)},
               [&](CudaStream& cs, uint32_t R) { return K().gdn_recurrent(cs, rec(R, s_in, sout, true, true)); });
    rows_exact(fmt("gdn_recurrent[hk=%u hv=%u state_in == state_out]", hk, hv), {row_out(out, ob, ob)},
               {keep_reset(salias)},
               [&](CudaStream& cs, uint32_t R) { return K().gdn_recurrent(cs, rec(R, salias, salias, true, false)); });
    {
        const Buf sB = make_buf(sfloats * 4u);
        const Buf sC = make_buf(sfloats * 4u);
        if (run_ok("gdn_recurrent", [&](CudaStream& cs) { return K().gdn_recurrent(cs, rec(kR, s_in, sout, false, true)); })) {
            size_t bad = 0;
            for (uint32_t acc = 1; acc < kR; ++acc) {
                std::memset(sB.h(), kSentinel, size_t(sB.bytes()));
                std::memset(sC.h(), 0x5A, size_t(sC.bytes()));
                if (!run_ok("gdn_replay / gdn_recurrent", [&](CudaStream& cs) {
                        GdnReplayArgs ra{};
                        ra.tape      = tape.view();
                        ra.state_in  = s_in.view();
                        ra.state_out = sB.view();
                        ra.accepted  = acc;
                        ra.hv        = hv;
                        ra.hk        = hk;
                        PROP_TRY(K().gdn_replay(cs, ra));
                        return K().gdn_recurrent(cs, rec(acc, s_in, sC, false, false));
                    })) {
                    return;
                }
                bad += std::memcmp(sB.h(), sC.h(), size_t(sfloats * 4u)) != 0;
            }
            check(bad == 0, "gdn_replay(tape of an R = 8 step, accepted = a) state == gdn_recurrent(rows = a) state, "
                            "bitwise, a = 1..7 (%zu differ)", bad);
        }
    }
    // ---- gdn_chunk: causal prefix exactness (full chunks are unaffected by later tokens) + determinism ----
    {
        const uint32_t T1 = QW4_GDN_CHUNK * (1u + g_rng.below(2u));
        const uint32_t T2 = T1 + 1u + g_rng.below(QW4_GDN_CHUNK - 1u);
        const Buf      cq   = buf_from(rbf16(size_t(T2) * width, -1.0f, 1.0f));
        const Buf      cb   = buf_from(rf32(size_t(T2) * hv, 0.05f, 0.95f));
        const Buf      cg   = buf_from(rf32(size_t(T2) * hv, -2.0f, -0.01f));
        const Buf      work = make_buf(gdn_chunk_work_bytes(T2, hv));
        const Buf      cso  = make_buf(sfloats * 4u);
        const Buf      co1  = make_buf(uint64_t(T2) * ob);
        const Buf      co2  = make_buf(uint64_t(T2) * ob);
        const Buf      co3  = make_buf(uint64_t(T2) * ob);
        auto           chunk = [&](uint32_t T, const Buf& o) {
            GdnChunkArgs a{};
            a.qkv       = cq.view();
            a.beta      = cb.view();
            a.g         = cg.view();
            a.work      = work.view();
            a.state_in  = s_in.view();
            a.state_out = cso.view();
            a.out       = o.view();
            a.tokens    = T;
            a.hv        = hv;
            a.hk        = hk;
            return a;
        };
        if (run_ok("gdn_chunk", [&](CudaStream& cs) {
                PROP_TRY(K().gdn_chunk(cs, chunk(T1, co1)));
                PROP_TRY(K().gdn_chunk(cs, chunk(T2, co2)));
                return K().gdn_chunk(cs, chunk(T2, co3));
            })) {
            const bool prefix = std::memcmp(co1.h(), co2.h(), size_t(uint64_t(T1) * ob)) == 0;
            const bool det    = std::memcmp(co2.h(), co3.h(), size_t(uint64_t(T2) * ob)) == 0;
            check(prefix && det, "gdn_chunk: outputs of the first %u tokens identical for %u vs %u tokens (%d), "
                                 "repeat bit-identical (%d)", T1, T1, T2, int(prefix), int(det));
        }
    }
    // ---- ring_commit: exact oracle new[i] = (old ++ rows)[accepted + i] ----
    {
        const uint32_t L = g_rng.below(2u) == 0u ? 3u : QW4_PLE_CONV_LAGS;
        const uint32_t C = 64u + g_rng.below(200u);
        const uint32_t srb = 2u * C + 2u * g_rng.below(8u), soff = 2u * g_rng.below(4u);
        const std::vector<uint16_t> oldv = rbf16(size_t(L) * C, -1.0f, 1.0f);
        std::vector<uint8_t>        rowsv(size_t(kR) * srb + 16u);
        for (uint8_t& b : rowsv) {
            b = uint8_t(g_rng.u32());
        }
        const Buf ob_  = buf_from(oldv);
        const Buf rb   = buf_from(rowsv);
        const Buf nb_  = make_buf(uint64_t(L) * C * 2u);
        size_t    bad  = 0;
        for (uint32_t acc = 1; acc <= kR; ++acc) {
            std::memset(nb_.h(), kSentinel, size_t(nb_.bytes()));
            if (!run_ok("ring_commit", [&](CudaStream& cs) {
                    RingCommitArgs a{};
                    a.old_state     = ob_.view();
                    a.rows          = rb.view();
                    a.new_state     = nb_.view();
                    a.lags          = L;
                    a.channels      = C;
                    a.accepted      = acc;
                    a.src_row_bytes = srb;
                    a.src_off_bytes = soff;
                    return K().ring_commit(cs, a);
                })) {
                return;
            }
            for (uint32_t i = 0; i < L; ++i) {
                for (uint32_t c = 0; c < C; ++c) {
                    const uint32_t idx = acc + i;
                    uint16_t       want = 0;
                    if (idx < L) {
                        want = oldv[size_t(idx) * C + c];
                    } else {
                        std::memcpy(&want, rowsv.data() + size_t(idx - L) * srb + soff + 2u * c, 2);
                    }
                    bad += nb_.as<uint16_t>()[size_t(i) * C + c] != want;
                }
            }
        }
        check(bad == 0, "ring_commit[L=%u C=%u row_bytes=%u off=%u] == (old ++ rows)[accepted + i], accepted = 1..8 "
                        "(%zu bad)", L, C, srb, soff, bad);
    }
}

// =================================================================================================================
// 5. QSA indexer + attention
// =================================================================================================================
void prop_qsa() {
    section("QSA: compress (groups completing in the step), score (cg(t) columns), top-k: rows-exact; tail oracle");
    const Buf inv = buf_from(rope_inv_freq());
    {
        const uint32_t pos0 = g_rng.below(13u);
        const Buf      kr   = buf_from(rbf16(size_t(kR) * QW4_QSA_DIM, -2.0f, 2.0f));
        const Buf      tail = buf_from(rbf16(size_t(QW4_QSA_RATIO) * QW4_QSA_DIM, -2.0f, 2.0f));
        const Buf      wn   = buf_from(rbf16(QW4_QSA_DIM, -0.5f, 0.5f));
        const Buf      pool = make_buf(6u * QW4_QSA_DIM * 2u);
        rows_exact(fmt("qsa_compress[pos0=%u]", pos0),
                   {unit_out(pool, false, QW4_QSA_DIM * 2u, 0, 6u, [pos0](uint32_t R, uint32_t u) -> uint64_t {
                       return (u >= pos0 / QW4_QSA_RATIO && u < (pos0 + R) / QW4_QSA_RATIO) ? QW4_QSA_DIM * 2u : 0u;
                   })},
                   {}, [&](CudaStream& cs, uint32_t R) {
                       QsaCompressArgs a{};
                       a.k_rows   = kr.view();
                       a.tail     = tail.view();
                       a.w_norm   = wn.view();
                       a.inv_freq = inv.view();
                       a.pool     = pool.view();
                       a.pos0     = pos0;
                       a.rows     = R;
                       return K().qsa_compress(cs, a);
                   });
    }
    {
        const uint32_t pos0 = g_rng.below(24u), nh = 4u;
        const uint32_t ng8  = (pos0 + kR) / QW4_QSA_RATIO;
        const Buf      q    = buf_from(rbf16(size_t(kR) * nh * QW4_QSA_DIM, -1.0f, 1.0f));
        const Buf      pool = buf_from(rbf16(size_t(ng8) * QW4_QSA_DIM, -1.0f, 1.0f));
        const Buf      sc   = make_buf(uint64_t(kR) * ng8 * 4u);
        rows_exact(fmt("qsa_score[pos0=%u]", pos0),
                   {unit_out(sc, false, uint64_t(ng8) * 4u, 0, kR, [pos0](uint32_t R, uint32_t u) -> uint64_t {
                       return u < R ? uint64_t((pos0 + u + 1u) / QW4_QSA_RATIO) * 4u : 0u;
                   })},
                   {}, [&](CudaStream& cs, uint32_t R) {
                       QsaScoreArgs a{};
                       a.q            = q.view();
                       a.pool         = pool.view();
                       a.scores       = sc.view();
                       a.rows         = R;
                       a.pos0         = pos0;
                       a.n_heads      = nh;
                       a.score_stride = ng8; // pinned: the default (= cg of the last row) depends on R
                       return K().qsa_score(cs, a);
                   });
    }
    {
        const uint32_t     pos0 = g_rng.below(40u), budget = 1u + g_rng.below(6u);
        const uint32_t     ss   = std::max((pos0 + kR) / QW4_QSA_RATIO, 1u);
        std::vector<float> scv(size_t(kR) * ss);
        for (float& v : scv) {
            v = g_rng.below(33u) == 0u ? std::numeric_limits<float>::quiet_NaN()
                                       : float(int(g_rng.below(9u)) - 4) * 0.5f; // many exact ties
        }
        const Buf sc  = buf_from(scv);
        const Buf sel = make_buf(uint64_t(kR) * budget * 4u);
        const Buf cnt = make_buf(uint64_t(kR) * 4u);
        rows_exact(fmt("qsa_topk[pos0=%u budget=%u]", pos0, budget),
                   {unit_out(sel, false, uint64_t(budget) * 4u, 0, kR,
                             [pos0, budget](uint32_t R, uint32_t u) -> uint64_t {
                                 return u < R ? uint64_t(std::min(budget, (pos0 + u + 1u) / QW4_QSA_RATIO)) * 4u : 0u;
                             }),
                    row_out(cnt, 4u, 4u)},
                   {}, [&](CudaStream& cs, uint32_t R) {
                       QsaTopkArgs a{};
                       a.scores        = sc.view();
                       a.sel           = sel.view();
                       a.sel_count     = cnt.view();
                       a.rows          = R;
                       a.pos0          = pos0;
                       a.budget_groups = budget;
                       a.score_stride  = ss;     // pinned
                       a.sel_stride    = budget; // pinned
                       return K().qsa_topk(cs, a);
                   });
    }
    {
        const uint32_t              pos0 = g_rng.below(30u);
        const std::vector<uint16_t> kv   = rbf16(size_t(kR) * QW4_QSA_DIM, -2.0f, 2.0f);
        const std::vector<uint16_t> t0   = rbf16(size_t(QW4_QSA_RATIO) * QW4_QSA_DIM, -2.0f, 2.0f);
        const Buf                   kr   = buf_from(kv);
        const Buf                   tail = buf_from(t0);
        size_t                      bad  = 0;
        for (uint32_t acc = 1; acc <= kR; ++acc) {
            std::memcpy(tail.h(), t0.data(), t0.size() * 2u);
            if (!run_ok("qsa_tail_commit", [&](CudaStream& cs) {
                    QsaTailCommitArgs a{};
                    a.k_rows   = kr.view();
                    a.tail     = tail.view();
                    a.pos0     = pos0;
                    a.accepted = acc;
                    return K().qsa_tail_commit(cs, a);
                })) {
                return;
            }
            std::vector<uint16_t> want(t0);
            for (uint32_t i = 0; i < acc; ++i) {
                std::memcpy(want.data() + size_t((pos0 + i) % QW4_QSA_RATIO) * QW4_QSA_DIM,
                            kv.data() + size_t(i) * QW4_QSA_DIM, QW4_QSA_DIM * 2u);
            }
            bad += std::memcmp(tail.h(), want.data(), want.size() * 2u) != 0;
        }
        check(bad == 0, "qsa_tail_commit[pos0=%u]: tail[p %% 4] = raw k of the accepted rows, accepted = 1..8 (%zu bad)",
              pos0, bad);
    }
    {
        // End-to-end sparse QSA oracle property test for small-budget configs (budget_groups in {1,2,4,8}, cg in
        // 1..64), including exact score ties to verify deterministic `(score desc, g asc)` tie-breaking + visible
        // set attention parity against an FP64 host oracle.
        size_t qsa_bad = 0;
        for (int trial = 0; trial < 8; ++trial) {
            const uint32_t budgets[4] = {1u, 2u, 4u, 8u};
            const uint32_t budget     = budgets[trial % 4];
            const uint32_t R          = 1u + g_rng.below(kR);
            const uint32_t pos0       = g_rng.below(200u);
            const uint32_t total_t    = pos0 + R;
            const uint32_t ng         = total_t / QW4_QSA_RATIO;
            const uint32_t nh = 4u, H = 4u, hk = 2u, hd = 64u, pt = 16u;
            const uint32_t np = (total_t + pt - 1u) / pt;

            // Compressed keys via qsa_compress
            const std::vector<uint16_t> kr_h = rbf16(size_t(total_t) * QW4_QSA_DIM, -1.0f, 1.0f);
            const std::vector<uint16_t> wn_h = rbf16(QW4_QSA_DIM, -0.2f, 0.2f);
            const Buf                   tail = make_buf(uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u);
            const Buf                   pool = make_buf(uint64_t(std::max(ng, 1u)) * QW4_QSA_DIM * 2u);
            const Buf                   kr   = buf_from(kr_h);
            const Buf                   wn   = buf_from(wn_h);
            const Buf                   inv  = buf_from(rope_inv_freq());

            // Inject quantized queries to exercise exact ties in qsa_score -> qsa_topk
            std::vector<uint16_t> qi_h(size_t(R) * nh * QW4_QSA_DIM);
            for (uint16_t& x : qi_h) {
                x = f2bf(float(int(g_rng.below(5u)) - 2) * 0.5f);
            }
            const Buf qi  = buf_from(qi_h);
            const Buf sc  = make_buf(uint64_t(R) * std::max(ng, 1u) * 4u);
            const Buf sel = make_buf(uint64_t(R) * budget * 4u);
            const Buf cnt = make_buf(uint64_t(R) * 4u);

            std::vector<int32_t> ptab(np);
            for (uint32_t i = 0; i < np; ++i) ptab[i] = int32_t(i);
            for (uint32_t i = np - 1u; i > 0u; --i) std::swap(ptab[i], ptab[g_rng.below(i + 1u)]);

            const std::vector<uint16_t> kk_h   = rbf16(size_t(total_t) * hk * hd, -1.0f, 1.0f);
            const std::vector<uint16_t> vv_h   = rbf16(size_t(total_t) * hk * hd, -1.0f, 1.0f);
            const std::vector<uint16_t> q_h    = rbf16(size_t(R) * H * hd, -1.0f, 1.0f);
            const std::vector<uint16_t> gate_h = rbf16(size_t(R) * H * hd, -1.5f, 1.5f);
            const Buf kp   = make_buf(uint64_t(np) * pt * hk * hd * 2u);
            const Buf vp   = make_buf(uint64_t(np) * pt * hk * hd * 2u);
            const Buf kk   = buf_from(kk_h);
            const Buf vv   = buf_from(vv_h);
            const Buf pg   = buf_from(ptab);
            const Buf qb   = buf_from(q_h);
            const Buf gb   = buf_from(gate_h);
            const Buf odec = make_buf(uint64_t(R) * H * hd * 2u);
            const Buf oref = make_buf(uint64_t(R) * H * hd * 2u);

            if (!run_ok("prop_qsa_small_budget", [&](CudaStream& cs) {
                    if (ng > 0u) {
                        QsaCompressArgs ca{};
                        ca.k_rows   = kr.view();
                        ca.tail     = tail.view();
                        ca.w_norm   = wn.view();
                        ca.inv_freq = inv.view();
                        ca.pool     = pool.view();
                        ca.pos0     = 0u;
                        ca.rows     = total_t;
                        PROP_TRY(K().qsa_compress(cs, ca));

                        QsaScoreArgs sa{};
                        sa.q      = qi.view();
                        sa.pool   = pool.view();
                        sa.scores = sc.view();
                        sa.rows   = R;
                        sa.pos0   = pos0;
                        sa.n_heads = nh;
                        sa.score_stride = ng;
                        PROP_TRY(K().qsa_score(cs, sa));
                    }
                    QsaTopkArgs ta{};
                    ta.scores        = sc.view();
                    ta.sel           = sel.view();
                    ta.sel_count     = cnt.view();
                    ta.rows          = R;
                    ta.pos0          = pos0;
                    ta.budget_groups = budget;
                    ta.score_stride  = std::max(ng, 1u);
                    ta.sel_stride    = budget;
                    PROP_TRY(K().qsa_topk(cs, ta));

                    KvAppendArgs ka{};
                    ka.k = kk.view(); ka.v = vv.view(); ka.page_table = pg.view();
                    ka.k_pool = kp.view(); ka.v_pool = vp.view();
                    ka.rows = total_t; ka.pos0 = 0u; ka.hk = hk; ka.head_dim = hd; ka.page_tokens = pt;
                    PROP_TRY(K().kv_append(cs, ka));

                    AttnArgs aa{};
                    aa.q = qb.view(); aa.gate = gb.view(); aa.k_pool = kp.view(); aa.v_pool = vp.view();
                    aa.page_table = pg.view(); aa.sel = sel.view(); aa.sel_count = cnt.view();
                    aa.out = odec.view(); aa.rows = R; aa.pos0 = pos0; aa.heads = H; aa.hk = hk;
                    aa.head_dim = hd; aa.page_tokens = pt; aa.sparse = true; aa.sel_stride = budget;
                    PROP_TRY(K().attn_decode(cs, aa));
                    aa.out = oref.view();
                    return K().attn_ref(cs, aa);
                })) {
                return;
            }

            // Host oracle: verify (score desc, g asc) top-k selection and sparse attention against FP64
            const double scale = 1.0 / std::sqrt(double(hd));
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t t   = pos0 + r;
                const uint32_t cgr = (t + 1u) / QW4_QSA_RATIO;
                const uint32_t want_cnt = std::min(budget, cgr);
                if (cnt.as<uint32_t>()[r] != want_cnt) {
                    ++qsa_bad;
                    continue;
                }
                std::vector<std::pair<float, uint32_t>> cand;
                for (uint32_t g = 0; g < cgr; ++g) {
                    cand.emplace_back(sc.as<float>()[size_t(r) * ng + g], g);
                }
                std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                    const uint32_t ka = (fbits(a.first) & 0x80000000u) ? ~fbits(a.first) : (fbits(a.first) ^ 0x80000000u);
                    const uint32_t kb = (fbits(b.first) & 0x80000000u) ? ~fbits(b.first) : (fbits(b.first) ^ 0x80000000u);
                    return ka != kb ? ka > kb : a.second < b.second;
                });
                std::vector<uint32_t> want_g;
                for (uint32_t i = 0; i < want_cnt; ++i) want_g.push_back(cand[i].second);
                std::sort(want_g.begin(), want_g.end());
                std::vector<uint32_t> vis;
                for (uint32_t i = 0; i < want_cnt; ++i) {
                    const int32_t got_g = sel.as<int32_t>()[size_t(r) * budget + i];
                    if (got_g != int32_t(want_g[i])) ++qsa_bad;
                    for (uint32_t o = 0; o < QW4_QSA_RATIO; ++o) vis.push_back(want_g[i] * QW4_QSA_RATIO + o);
                }
                for (uint32_t p = cgr * QW4_QSA_RATIO; p <= t; ++p) vis.push_back(p);

                const uint32_t grp = H / hk;
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t kvh = h / grp;
                    std::vector<double> scores(vis.size());
                    double maxs = -std::numeric_limits<double>::infinity();
                    for (size_t vi = 0; vi < vis.size(); ++vi) {
                        const uint32_t pos = vis[vi];
                        double dot = 0.0;
                        for (uint32_t d = 0; d < hd; ++d) {
                            const double qv = bf2f(q_h[(size_t(r) * H + h) * hd + d]);
                            const double kv = bf2f(kk_h[(size_t(pos) * hk + kvh) * hd + d]);
                            dot += qv * kv;
                        }
                        scores[vi] = dot * scale;
                        maxs = std::max(maxs, scores[vi]);
                    }
                    double sumw = 0.0;
                    for (double s : scores) sumw += std::exp(s - maxs);
                    for (uint32_t d = 0; d < hd; ++d) {
                        double acc = 0.0;
                        for (size_t vi = 0; vi < vis.size(); ++vi) {
                            const double w = std::exp(scores[vi] - maxs) / sumw;
                            acc += w * double(bf2f(vv_h[(size_t(vis[vi]) * hk + kvh) * hd + d]));
                        }
                        const double gv = 1.0 / (1.0 + std::exp(-double(bf2f(gate_h[(size_t(r) * H + h) * hd + d]))));
                        const double want = acc * gv;
                        const size_t oi = (size_t(r) * H + h) * hd + d;
                        const double gd = bf2f(odec.as<uint16_t>()[oi]);
                        const double gr = bf2f(oref.as<uint16_t>()[oi]);
                        if (std::fabs(gd - want) > 2e-2 || std::fabs(gr - want) > 2e-2) ++qsa_bad;
                    }
                }
            }
        }
        check(qsa_bad == 0, "qsa small-budget sparse (score desc, g asc) + FP64 oracle parity (%zu bad)", qsa_bad);
    }
}

void prop_attn() {
    section("kv_append + attn_decode (dense / QSA-sparse) and attn_ref: rows-exact (paged, permuted page table)");
    const uint32_t H = 4u, hk = 2u, hd = 64u << g_rng.below(2u), pt = 8u, np = 4u;
    const uint32_t pos0  = g_rng.below(21u);
    const uint32_t selst = 3u;
    std::vector<int32_t> ptab = {0, 1, 2, 3};
    for (uint32_t i = np - 1u; i > 0u; --i) {
        std::swap(ptab[i], ptab[g_rng.below(i + 1u)]);
    }
    std::vector<int32_t>  selv(size_t(kR) * selst, -1);
    std::vector<uint32_t> cntv(kR, 0u);
    for (uint32_t r = 0; r < kR; ++r) {
        const uint32_t cgr = (pos0 + r + 1u) / QW4_QSA_RATIO;
        const uint32_t c   = std::min(selst, cgr);
        uint32_t       need = c;
        for (uint32_t g = 0; g < cgr && need > 0u; ++g) {
            if (g_rng.below(cgr - g) < need) {
                selv[size_t(r) * selst + (c - need)] = int32_t(g);
                --need;
            }
        }
        cntv[r] = c;
    }
    const uint64_t pool_elems = uint64_t(np) * pt * hk * hd;
    const Buf      kp   = buf_from(rbf16(size_t(pool_elems), -1.0f, 1.0f));
    const Buf      vp   = buf_from(rbf16(size_t(pool_elems), -1.0f, 1.0f));
    const Buf      kk   = buf_from(rbf16(size_t(kR) * hk * hd, -1.0f, 1.0f));
    const Buf      vv   = buf_from(rbf16(size_t(kR) * hk * hd, -1.0f, 1.0f));
    const Buf      q    = buf_from(rbf16(size_t(kR) * H * hd, -1.0f, 1.0f));
    const Buf      gate = buf_from(rbf16(size_t(kR) * H * hd, -2.0f, 2.0f));
    const Buf      pg   = buf_from(ptab);
    const Buf      sel  = buf_from(selv);
    const Buf      cnt  = buf_from(cntv);
    const Buf      out  = make_buf(uint64_t(kR) * H * hd * 2u);
    struct Variant {
        bool        ref;
        bool        sparse;
        const char* name;
    };
    for (const Variant v : {Variant{false, false, "attn_decode"}, Variant{false, true, "attn_decode sparse"},
                            Variant{true, false, "attn_ref"}}) {
        rows_exact(fmt("kv_append + %s[head_dim=%u pos0=%u]", v.name, hd, pos0),
                   {row_out(out, uint64_t(H) * hd * 2u, uint64_t(H) * hd * 2u)}, {keep_reset(kp), keep_reset(vp)},
                   [&](CudaStream& cs, uint32_t R) {
                       KvAppendArgs ka{};
                       ka.k           = kk.view();
                       ka.v           = vv.view();
                       ka.page_table  = pg.view();
                       ka.k_pool      = kp.view();
                       ka.v_pool      = vp.view();
                       ka.rows        = R;
                       ka.pos0        = pos0;
                       ka.hk          = hk;
                       ka.head_dim    = hd;
                       ka.page_tokens = pt;
                       PROP_TRY(K().kv_append(cs, ka));
                       AttnArgs aa{};
                       aa.q           = q.view();
                       aa.gate        = gate.view();
                       aa.k_pool      = kp.view();
                       aa.v_pool      = vp.view();
                       aa.page_table  = pg.view();
                       aa.sel         = sel.view();
                       aa.sel_count   = cnt.view();
                       aa.out         = out.view();
                       aa.rows        = R;
                       aa.pos0        = pos0;
                       aa.heads       = H;
                       aa.hk          = hk;
                       aa.head_dim    = hd;
                       aa.page_tokens = pt;
                       aa.sparse      = v.sparse;
                       aa.sel_stride  = selst;
                       return v.ref ? K().attn_ref(cs, aa) : K().attn_decode(cs, aa);
                   });
    }
}

// =================================================================================================================
// 6. PLE
// =================================================================================================================
void prop_ple() {
    section("PLE: ngram ids (GPU == CPU), gather, ple_layer (gate + conv, in-place X): rows-exact");
    {
        std::vector<int32_t> idv(kR);
        for (int32_t& t : idv) {
            t = g_rng.below(4u) == 0u ? kPleEosId : int32_t(g_rng.below(248320u));
        }
        const int32_t ctx0 = g_rng.below(2u) == 0u ? kPleEosId : int32_t(g_rng.below(248320u));
        const int32_t ctx1 = g_rng.below(2u) == 0u ? kPleEosId : int32_t(g_rng.below(248320u));
        const Buf     ids  = buf_from(idv);
        const Buf     hcb  = make_buf(sizeof(Qw4PleHashConsts));
        std::memcpy(hcb.h(), &kPleHash, sizeof(Qw4PleHashConsts));
        const Buf rid = make_buf(uint64_t(kR) * QW4_PLE_HEADS * 4u);
        auto      run = [&](CudaStream& cs, uint32_t R) {
            PleIdsArgs a{};
            a.ids     = ids.view();
            a.consts  = hcb.view();
            a.row_ids = rid.view();
            a.rows    = R;
            a.eos     = kPleEosId;
            a.ctx0    = ctx0;
            a.ctx1    = ctx1;
            return K().ple_ngram_ids(cs, a);
        };
        rows_exact("ple_ngram_ids", {row_out(rid, QW4_PLE_HEADS * 4u, QW4_PLE_HEADS * 4u)}, {}, run);
        if (run_ok("ple_ngram_ids", [&](CudaStream& cs) { return run(cs, kR); })) {
            std::vector<uint32_t> cpu(size_t(kR) * QW4_PLE_HEADS);
            const int32_t         ctx[2] = {ctx0, ctx1};
            ple_ngram_row_ids_cpu(idv.data(), kR, ctx, kPleEosId, kPleHash, cpu.data());
            check(std::memcmp(cpu.data(), rid.h(), cpu.size() * 4u) == 0,
                  "ple_ngram_ids GPU == ple_ngram_row_ids_cpu (8 rows x 16 heads, EOS segmentation)");
        }
    }
    {
        const uint32_t        trows = 64u;
        std::vector<uint8_t>  tbl(size_t(trows) * QW4_PLE_HEAD_DIM);
        std::vector<uint32_t> ridv(size_t(kR) * QW4_PLE_HEADS);
        for (uint8_t& b : tbl) {
            b = uint8_t(g_rng.u32());
        }
        for (uint32_t& r : ridv) {
            r = g_rng.below(trows);
        }
        const Buf      table = buf_from(tbl);
        const Buf      rid   = buf_from(ridv);
        const uint64_t ew    = uint64_t(QW4_PLE_HEADS) * QW4_PLE_HEAD_DIM * 2u;
        const Buf      e     = make_buf(uint64_t(kR) * ew);
        rows_exact("ple_gather", {row_out(e, ew, ew)}, {}, [&](CudaStream& cs, uint32_t R) {
            PleGatherArgs a{};
            a.table   = table.view();
            a.row_ids = rid.view();
            a.e       = e.view();
            a.rows    = R;
            return K().ple_gather(cs, a);
        });
    }
    {
        const uint32_t D = 64u, hc = 4u, W = hc * D;
        const Buf      e    = buf_from(rbf16(size_t(kR) * D, -1.0f, 1.0f));
        const Buf      x    = buf_from(rbf16(size_t(kR) * W, -2.0f, 2.0f));
        const Buf      wk   = buf_from(rbf16(size_t(W) * D, -0.2f, 0.2f));
        const Buf      wv   = buf_from(rbf16(size_t(D) * D, -0.2f, 0.2f));
        const Buf      wnk  = buf_from(rbf16(W, -0.3f, 0.3f));
        const Buf      wnq  = buf_from(rbf16(W, -0.3f, 0.3f));
        const Buf      wnc  = buf_from(rbf16(W, -0.3f, 0.3f));
        const Buf      wc   = buf_from(rbf16(size_t(W) * 4u, -0.5f, 0.5f));
        const Buf      rin  = buf_from(rbf16(size_t(QW4_PLE_CONV_LAGS) * W, -1.0f, 1.0f));
        const Buf      rout = make_buf(uint64_t(QW4_PLE_CONV_LAGS) * W * 2u);
        const Buf      kp   = make_buf(uint64_t(kR) * W * 2u);
        const Buf      kn   = make_buf(uint64_t(kR) * W * 2u);
        const Buf      qn   = make_buf(uint64_t(kR) * W * 2u);
        const Buf      vv   = make_buf(uint64_t(kR) * D * 2u);
        const Buf      gg   = make_buf(uint64_t(kR) * W * 2u);
        const Buf      gn   = make_buf(uint64_t(kR) * W * 2u);
        const Buf      pout = make_buf(uint64_t(kR) * W * 2u);
        rows_exact("ple_layer[D=64 hc=4]",
                   {row_out(x, W * 2u, W * 2u, true), row_out(pout, W * 2u, W * 2u), row_out(kp, W * 2u, W * 2u),
                    row_out(kn, W * 2u, W * 2u), row_out(qn, W * 2u, W * 2u), row_out(vv, D * 2u, D * 2u),
                    row_out(gg, W * 2u, W * 2u), row_out(gn, W * 2u, W * 2u)},
                   {sentinel_reset(rout)}, [&](CudaStream& cs, uint32_t R) {
                       PleLayerArgs a{};
                       a.e            = e.view();
                       a.x            = x.view();
                       a.w_key        = wk.view();
                       a.w_value      = wv.view();
                       a.w_norm_key   = wnk.view();
                       a.w_norm_query = wnq.view();
                       a.w_norm_conv  = wnc.view();
                       a.w_conv       = wc.view();
                       a.ring_in      = rin.view();
                       a.ring_out     = rout.view();
                       a.kp           = kp.view();
                       a.kn           = kn.view();
                       a.qn           = qn.view();
                       a.v            = vv.view();
                       a.g            = gg.view();
                       a.gn           = gn.view();
                       a.ple_out      = pout.view();
                       a.rows         = R;
                       a.d_model      = D;
                       a.hc_count     = hc;
                       return K().ple_layer(cs, a);
                   });
    }
}

// =================================================================================================================
// 7. Sampling: rows-exact (argmax / sample / st greedy / Mode B per sequence)
// =================================================================================================================
void prop_sampling_exact() {
    section("argmax, sample, st_dispatch_sample_greedy: rows-exact; Mode B per-sequence exact in n_seq");
    const uint32_t     vocab = 1000u + g_rng.below(4000u), stride = vocab + g_rng.below(8u);
    std::vector<float> lg(size_t(kR) * stride);
    for (uint32_t r = 0; r < kR; ++r) {
        for (uint32_t i = 0; i < stride; ++i) {
            float& v = lg[size_t(r) * stride + i];
            if (i >= vocab) {
                v = 1.0e30f; // padding: must never be selected
            } else if (g_rng.below(200u) == 0u) {
                v = std::numeric_limits<float>::quiet_NaN();
            } else if (g_rng.below(500u) == 0u) {
                v = -kInf;
            } else {
                v = float(int(g_rng.below(257u)) - 128) / 16.0f; // many exact ties
            }
        }
    }
    const Buf      logits = buf_from(lg);
    const Buf      ids    = make_buf(uint64_t(kR) * 4u);
    const Buf      vals   = make_buf(uint64_t(kR) * 4u);
    const Buf      tok    = make_buf(uint64_t(kR) * 4u);
    const uint64_t seed   = g_rng.next();
    const uint32_t pos0   = g_rng.below(1u << 20);
    const float    temp   = 0.5f + float(g_rng.unit());
    const float    cap    = g_rng.below(2u) == 0u ? 0.0f : 30.0f;
    auto           am     = [&](uint32_t R) {
        ArgmaxArgs a{};
        a.logits = logits.view();
        a.ids    = ids.view();
        a.vals   = vals.view();
        a.rows   = R;
        a.vocab  = vocab;
        a.stride = stride;
        return a;
    };
    auto greedy = [&](uint32_t R, float softcap) {
        SamplerDispatchParams p{};
        p.logits_f32     = logits.view();
        p.out_tokens_i32 = tok.view();
        p.rows           = R;
        p.vocab_real     = vocab;
        p.vocab_stride   = stride;
        p.temperature    = 0.0f;
        p.logit_softcap  = softcap;
        return p;
    };
    rows_exact(fmt("argmax[V=%u stride=%u]", vocab, stride), {row_out(ids, 4u, 4u), row_out(vals, 4u, 4u)}, {},
               [&](CudaStream& cs, uint32_t R) { return K().argmax(cs, am(R)); });
    rows_exact(fmt("sample[V=%u T=%.3f softcap=%.0f]", vocab, double(temp), double(cap)), {row_out(ids, 4u, 4u)}, {},
               [&](CudaStream& cs, uint32_t R) {
                   SampleArgs a{};
                   a.logits      = logits.view();
                   a.ids         = ids.view();
                   a.rows        = R;
                   a.vocab       = vocab;
                   a.stride      = stride;
                   a.seed        = seed;
                   a.pos0        = pos0;
                   a.temperature = temp;
                   a.softcap     = cap;
                   return K().sample(cs, a);
               });
    rows_exact(fmt("st_dispatch_sample_greedy[V=%u softcap=%.0f]", vocab, double(cap)), {row_out(tok, 4u, 4u)}, {},
               [&](CudaStream& cs, uint32_t R) { return stator::st_dispatch_sample_greedy(cs, greedy(R, cap)); });
    if (run_ok("argmax / st greedy", [&](CudaStream& cs) {
            PROP_TRY(K().argmax(cs, am(kR)));
            return stator::st_dispatch_sample_greedy(cs, greedy(kR, 0.0f));
        })) {
        size_t oob = 0;
        for (uint32_t r = 0; r < kR; ++r) {
            oob += tok.as<int32_t>()[r] < 0 || tok.as<int32_t>()[r] >= int32_t(vocab);
        }
        check(std::memcmp(ids.h(), tok.h(), kR * 4u) == 0 && oob == 0,
              "st_dispatch_sample_greedy == qw4_argmax ids (same comparator), never a padding id (%zu oob)", oob);
    }
    // Mode B: sequence b's result is independent of how many sequences share the launch.
    {
        const uint32_t     V2 = 300u + g_rng.below(300u), Rm = 2u + g_rng.below(7u), Km = Rm - 1u;
        std::vector<float> ml = rf32(size_t(kR) * Rm * V2, -3.0f, 3.0f);
        std::vector<float> mq(size_t(kR) * Km * V2);
        std::vector<int32_t> md(size_t(kR) * Km);
        for (size_t row = 0; row < size_t(kR) * Km; ++row) {
            double s = 0.0;
            for (uint32_t i = 0; i < V2; ++i) {
                mq[row * V2 + i] = float(0.01 + g_rng.unit());
                s += double(mq[row * V2 + i]);
            }
            for (uint32_t i = 0; i < V2; ++i) {
                mq[row * V2 + i] = float(double(mq[row * V2 + i]) / s);
            }
            md[row] = int32_t(g_rng.below(V2));
        }
        const Buf      bl   = buf_from(ml);
        const Buf      bq   = buf_from(mq);
        const Buf      bd   = buf_from(md);
        const Buf      bt   = make_buf(uint64_t(kR) * Rm * 4u);
        const Buf      bc   = make_buf(uint64_t(kR) * 4u);
        const uint64_t mseed = g_rng.next();
        rows_exact(fmt("spec_verify_mode_b[V=%u rows=%u] per-sequence exact in n_seq", V2, Rm),
                   {row_out(bt, Rm * 4u, Rm * 4u), row_out(bc, 4u, 4u)}, {}, [&](CudaStream& cs, uint32_t nseq) {
                       ModeBArgs a{};
                       a.logits      = bl.view();
                       a.q_probs     = bq.view();
                       a.drafts      = bd.view();
                       a.tokens      = bt.view();
                       a.count       = bc.view();
                       a.rows        = Rm;
                       a.vocab       = V2;
                       a.seed        = mseed;
                       a.pos0        = pos0;
                       a.temperature = temp;
                       a.n_seq       = nseq;
                       return K().spec_verify_mode_b(cs, a);
                   });
    }
}

// =================================================================================================================
// 8. Mode B zero bias (statistical) + q == p acceptance
// =================================================================================================================
struct Fit {
    double   chi2 = 0.0, crit = 0.0, tv = 0.0, tv_bound = 0.0;
    uint64_t n = 0, impossible = 0;
    uint32_t dof = 0;
};

// Pearson chi^2 over cells with p > 0 (critical value at alpha ~ 1e-6 via Wilson-Hilferty), total variation vs a
// 4x-expected bound, and the count of draws in p == 0 cells (must be 0).
Fit fit(const std::vector<uint64_t>& c, const std::vector<double>& p) {
    Fit f;
    for (const uint64_t v : c) {
        f.n += v;
    }
    if (f.n == 0) {
        return f;
    }
    const double kPi = 3.14159265358979323846;
    uint32_t     nz  = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        const double ph = double(c[i]) / double(f.n);
        f.tv += std::fabs(ph - p[i]);
        if (p[i] > 0.0) {
            ++nz;
            const double e = double(f.n) * p[i];
            f.chi2 += (double(c[i]) - e) * (double(c[i]) - e) / e;
            f.tv_bound += std::sqrt(2.0 * p[i] * (1.0 - p[i]) / (kPi * double(f.n)));
        } else {
            f.impossible += c[i];
        }
    }
    f.tv *= 0.5;
    f.tv_bound *= 2.0; // 4 x E[TV] (E[TV] = 0.5 sum sqrt(2 p (1 - p) / (pi N)))
    f.dof = nz > 0u ? nz - 1u : 0u;
    if (f.dof > 0u) {
        const double z = 4.753424; // upper-tail 1e-6 normal quantile
        const double a = 2.0 / (9.0 * double(f.dof));
        f.crit = double(f.dof) * std::pow(1.0 - a + z * std::sqrt(a), 3.0);
    }
    return f;
}

bool fit_ok(const Fit& f) {
    return f.n > 0 && f.impossible == 0 && (f.dof == 0u || f.chi2 < f.crit) && f.tv <= f.tv_bound + 1e-12;
}

std::vector<double> softmax_host(const std::vector<float>& z) {
    float m = -kInf;
    for (const float v : z) {
        m = std::max(m, v);
    }
    std::vector<double> p(z.size());
    double              s = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        p[i] = std::exp(double(z[i]) - double(m));
        s += p[i];
    }
    for (double& v : p) {
        v /= s;
    }
    return p;
}

struct Dist {
    uint32_t           V  = 0;
    float              T  = 1.0f;
    uint32_t           zp = 0; // p_0(zp) == 0 (logit -inf), q(zp) > 0
    uint32_t           zq = 0; // q(zq) == 0, p_0(zq) > 0
    std::vector<float> l0, l1, q;
    std::vector<double> qn, qcdf;
};

Dist make_dist() {
    Dist d;
    d.V  = 6u + g_rng.below(11u);
    d.T  = 0.6f + 0.8f * float(g_rng.unit());
    d.l0 = rf32(d.V, -2.0f, 2.0f);
    d.l1 = rf32(d.V, -2.0f, 2.0f);
    d.zp = g_rng.below(d.V);
    d.zq = (d.zp + 1u + g_rng.below(d.V - 1u)) % d.V;
    d.l0[d.zp] = -kInf;
    std::vector<double> w(d.V);
    double              s = 0.0;
    for (uint32_t i = 0; i < d.V; ++i) {
        w[i] = (i == d.zq) ? 0.0 : 0.05 + g_rng.unit();
        s += w[i];
    }
    d.q.resize(d.V);
    double qs = 0.0;
    for (uint32_t i = 0; i < d.V; ++i) {
        d.q[i] = float(w[i] / s);
        qs += double(d.q[i]);
    }
    d.qn.resize(d.V);
    d.qcdf.resize(d.V);
    double c = 0.0;
    for (uint32_t i = 0; i < d.V; ++i) {
        d.qn[i] = double(d.q[i]) / qs; // the exact distribution the host draws drafts from
        c += d.qn[i];
        d.qcdf[i] = c;
    }
    d.qcdf[d.V - 1u] = 2.0; // guard against rounding of the last cdf entry
    return d;
}

int32_t draw(const Dist& d) {
    const double u = g_rng.unit();
    for (uint32_t i = 0; i < d.V; ++i) {
        if (u < d.qcdf[i]) {
            return int32_t(i);
        }
    }
    return int32_t(d.V - 1u);
}

void report_mode_b(const char* who, const Dist& d, const std::vector<double>& p0, const std::vector<double>& p1,
                   const std::vector<uint64_t>& first, const std::vector<uint64_t>& bonus, uint64_t trials,
                   uint64_t accepted, size_t malformed) {
    double alpha = 0.0;
    for (uint32_t i = 0; i < d.V; ++i) {
        alpha += std::min(p0[i], d.qn[i]);
    }
    const Fit    ff = fit(first, p0);
    const Fit    fb = fit(bonus, p1);
    const double sd = std::sqrt(double(trials) * alpha * (1.0 - alpha));
    check(malformed == 0, "%s: %" PRIu64 " trials well-formed (count 1..2, ids in range, -1 tail) (%zu bad)", who,
          trials, malformed);
    check(fit_ok(ff),
          "%s: first emitted token ~ p_0 (zero bias, V = %u, T = %.3f): chi2 %.2f < %.2f (dof %u), TV %.5f <= %.5f, "
          "p = 0 token emitted %" PRIu64 "x",
          who, d.V, double(d.T), ff.chi2, ff.crit, ff.dof, ff.tv, ff.tv_bound, ff.impossible);
    check(std::fabs(double(accepted) - double(trials) * alpha) < 6.0 * sd + 1.0,
          "%s: acceptance %.5f == sum min(p, q) = %.5f (+- 6 sd)", who, double(accepted) / double(trials), alpha);
    check(fit_ok(fb), "%s: bonus after full acceptance ~ p_1: chi2 %.2f < %.2f (dof %u), TV %.5f <= %.5f (n = %" PRIu64
                      ")", who, fb.chi2, fb.crit, fb.dof, fb.tv, fb.tv_bound, fb.n);
}

void prop_mode_b_qw4(const Dist& d) {
    const uint32_t V = d.V, NS = 4096u, L = 16u;
    const float    it = 1.0f / d.T; // the dispatcher's inv_temp
    std::vector<float> z0(V), z1(V);
    for (uint32_t i = 0; i < V; ++i) {
        z0[i] = d.l0[i] * it;
        z1[i] = d.l1[i] * it;
    }
    const std::vector<double> p0 = softmax_host(z0), p1 = softmax_host(z1);
    std::vector<float>        lg(size_t(NS) * 2u * V), qv(size_t(NS) * V);
    for (uint32_t b = 0; b < NS; ++b) {
        std::memcpy(lg.data() + size_t(b) * 2u * V, d.l0.data(), V * 4u);
        std::memcpy(lg.data() + size_t(b) * 2u * V + V, d.l1.data(), V * 4u);
        std::memcpy(qv.data() + size_t(b) * V, d.q.data(), V * 4u);
    }
    const Buf             bl = buf_from(lg), bq = buf_from(qv);
    const Buf             bd = make_buf(uint64_t(NS) * 4u), bt = make_buf(uint64_t(NS) * 8u), bc = make_buf(uint64_t(NS) * 4u);
    std::vector<uint64_t> first(V, 0), bonus(V, 0);
    uint64_t              accepted = 0;
    size_t                malformed = 0;
    for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t b = 0; b < NS; ++b) {
            bd.as<int32_t>()[b] = draw(d);
        }
        std::memset(bt.h(), kSentinel, size_t(bt.bytes()));
        std::memset(bc.h(), kSentinel, size_t(bc.bytes()));
        const uint64_t seed = g_rng.next(); // the accept counter has no token id: a fresh key per launch
        const uint32_t pos0 = g_rng.u32() >> 8;
        if (!run_ok("spec_verify_mode_b", [&](CudaStream& cs) {
                ModeBArgs a{};
                a.logits      = bl.view();
                a.q_probs     = bq.view();
                a.drafts      = bd.view();
                a.tokens      = bt.view();
                a.count       = bc.view();
                a.rows        = 2;
                a.vocab       = V;
                a.seed        = seed;
                a.pos0        = pos0;
                a.temperature = d.T;
                a.n_seq       = NS;
                return K().spec_verify_mode_b(cs, a);
            })) {
            return;
        }
        for (uint32_t b = 0; b < NS; ++b) {
            const int32_t  t0 = bt.as<int32_t>()[2u * b], t1 = bt.as<int32_t>()[2u * b + 1u];
            const uint32_t c  = bc.as<uint32_t>()[b];
            if (t0 < 0 || t0 >= int32_t(V) || (c != 1u && c != 2u) || (c == 1u && t1 != -1) ||
                (c == 2u && (t1 < 0 || t1 >= int32_t(V) || t0 != bd.as<int32_t>()[b]))) {
                ++malformed;
                continue;
            }
            ++first[uint32_t(t0)];
            if (c == 2u) {
                ++accepted;
                ++bonus[uint32_t(t1)];
            }
        }
    }
    report_mode_b("qw4_spec_verify_mode_b", d, p0, p1, first, bonus, uint64_t(NS) * L, accepted, malformed);
}

void prop_mode_b_common(const Dist& d) {
    const uint32_t V = d.V, TN = 16384u, CH = 4096u;
    std::vector<float> z0(V), z1(V);
    for (uint32_t i = 0; i < V; ++i) {
        z0[i] = d.l0[i] / d.T; // st sampler: z = softcap(l) / T (IEEE division)
        z1[i] = d.l1[i] / d.T;
    }
    const std::vector<double> p0 = softmax_host(z0), p1 = softmax_host(z1);
    std::vector<float>        lg(2u * size_t(V));
    std::memcpy(lg.data(), d.l0.data(), V * 4u);
    std::memcpy(lg.data() + V, d.l1.data(), V * 4u);
    const Buf             bl = buf_from(lg), bq = buf_from(d.q), bo = make_buf(uint64_t(TN) * 8u);
    std::vector<int32_t>  drafts(TN);
    std::vector<uint64_t> first(V, 0), bonus(V, 0);
    uint64_t              accepted = 0;
    size_t                malformed = 0;
    for (uint32_t c0 = 0; c0 < TN; c0 += CH) {
        const uint64_t seed = g_rng.next();
        for (uint32_t b = c0; b < c0 + CH; ++b) {
            drafts[b]                     = draw(d);
            bo.as<int32_t>()[2u * b]      = drafts[b]; // drafts are carried IN through out_tokens
            bo.as<int32_t>()[2u * b + 1u] = 0x5A5A5A5A;
        }
        if (!run_ok("st_dispatch_sample_mode_b", [&](CudaStream& cs) {
                for (uint32_t b = c0; b < c0 + CH; ++b) {
                    SamplerDispatchParams p{};
                    p.logits_f32      = bl.view();
                    p.draft_probs_f32 = bq.view();
                    p.out_tokens_i32  = bo.at(uint64_t(b) * 8u, 8u);
                    p.rows            = 2;
                    p.vocab_real      = V;
                    p.vocab_stride    = V;
                    p.temperature     = d.T;
                    p.philox_seed     = seed;
                    p.philox_offset   = b; // distinct Philox stream per trial
                    PROP_TRY(stator::st_dispatch_sample_mode_b(cs, p));
                }
                return Status::Ok();
            })) {
            return;
        }
    }
    for (uint32_t b = 0; b < TN; ++b) {
        const int32_t t0 = bo.as<int32_t>()[2u * b], t1 = bo.as<int32_t>()[2u * b + 1u];
        if (t0 < 0 || t0 >= int32_t(V) || (t1 != -1 && (t1 < 0 || t1 >= int32_t(V) || t0 != drafts[b]))) {
            ++malformed;
            continue;
        }
        ++first[uint32_t(t0)];
        if (t1 != -1) {
            ++accepted;
            ++bonus[uint32_t(t1)];
        }
    }
    report_mode_b("st_dispatch_sample_mode_b", d, p0, p1, first, bonus, TN, accepted, malformed);
}

void prop_mode_b_qeqp() {
    section("Mode B q == p (all-zero logits, V = 64 = 2^6, R = 8): every draft accepted, bonus in range");
    const uint32_t V = 64u, RQ = kR, KQ = RQ - 1u; // (not `K`: that would shadow the K() accessor)
    {
        const uint32_t       NS = 512u;
        std::vector<int32_t> dr(size_t(NS) * KQ);
        for (int32_t& t : dr) {
            t = int32_t(g_rng.below(V));
        }
        const Buf      bl    = buf_from(std::vector<float>(size_t(NS) * RQ * V, 0.0f));
        const Buf      bq    = buf_from(std::vector<float>(size_t(NS) * KQ * V, 1.0f / float(V)));
        const Buf      bd    = buf_from(dr);
        const Buf      bt    = make_buf(uint64_t(NS) * RQ * 4u), bc = make_buf(uint64_t(NS) * 4u);
        const uint64_t qseed = g_rng.next();
        const uint32_t qpos0 = g_rng.below(1u << 20);
        if (run_ok("spec_verify_mode_b", [&](CudaStream& cs) {
                ModeBArgs a{};
                a.logits      = bl.view();
                a.q_probs     = bq.view();
                a.drafts      = bd.view();
                a.tokens      = bt.view();
                a.count       = bc.view();
                a.rows        = RQ;
                a.vocab       = V;
                a.seed        = qseed;
                a.pos0        = qpos0;
                a.temperature = 1.0f;
                a.n_seq       = NS;
                return K().spec_verify_mode_b(cs, a);
            })) {
            size_t bad = 0;
            for (uint32_t b = 0; b < NS; ++b) {
                const int32_t* t = bt.as<int32_t>() + size_t(b) * RQ;
                bool           ok = bc.as<uint32_t>()[b] == RQ && t[KQ] >= 0 && t[KQ] < int32_t(V);
                for (uint32_t r = 0; r < KQ; ++r) {
                    ok = ok && t[r] == dr[size_t(b) * KQ + r];
                }
                bad += !ok;
            }
            check(bad == 0, "qw4_spec_verify_mode_b: %u sequences x 7 drafts all accepted (acceptance 1.0) (%zu bad)",
                  NS, bad);
        }
    }
    {
        const uint32_t       TN = 256u;
        std::vector<int32_t> dr(size_t(TN) * KQ);
        for (int32_t& t : dr) {
            t = int32_t(g_rng.below(V));
        }
        const Buf bl = buf_from(std::vector<float>(size_t(RQ) * V, 0.0f));
        const Buf bq = buf_from(std::vector<float>(size_t(KQ) * V, 1.0f / float(V)));
        const Buf bo = make_buf(uint64_t(TN) * RQ * 4u);
        for (uint32_t b = 0; b < TN; ++b) {
            for (uint32_t r = 0; r < RQ; ++r) {
                bo.as<int32_t>()[size_t(b) * RQ + r] = r < KQ ? dr[size_t(b) * KQ + r] : 0x5A5A5A5A;
            }
        }
        const uint64_t seed = g_rng.next();
        if (run_ok("st_dispatch_sample_mode_b", [&](CudaStream& cs) {
                for (uint32_t b = 0; b < TN; ++b) {
                    SamplerDispatchParams p{};
                    p.logits_f32      = bl.view();
                    p.draft_probs_f32 = bq.view();
                    p.out_tokens_i32  = bo.at(uint64_t(b) * RQ * 4u, uint64_t(RQ) * 4u);
                    p.rows            = RQ;
                    p.vocab_real      = V;
                    p.vocab_stride    = V;
                    p.temperature     = 1.0f;
                    p.philox_seed     = seed;
                    p.philox_offset   = b;
                    PROP_TRY(stator::st_dispatch_sample_mode_b(cs, p));
                }
                return Status::Ok();
            })) {
            size_t bad = 0;
            for (uint32_t b = 0; b < TN; ++b) {
                const int32_t* t  = bo.as<int32_t>() + size_t(b) * RQ;
                bool           ok = t[KQ] >= 0 && t[KQ] < int32_t(V);
                for (uint32_t r = 0; r < KQ; ++r) {
                    ok = ok && t[r] == dr[size_t(b) * KQ + r];
                }
                bad += !ok;
            }
            check(bad == 0, "st_dispatch_sample_mode_b: %u trials x 7 drafts all accepted (acceptance 1.0) (%zu bad)",
                  TN, bad);
        }
    }
}

// ---- Regression: a zero-probability draft (logit -inf / NaN) with q(d) in {0, -1, NaN} is ALWAYS rejected ----
// One verify step of R rows: drafts at rows r < j are certainly accepted (logit 20 => p ~ 1 >> q = 0.01); the draft at
// row j is a p = 0 token whose draft probability is 0, -1 or NaN (sanitised to 0, so the pre-fix rule `p >= q` would
// have accepted it). Up to 2 further p = 0 tokens (some carrying positive q mass) sit in row j. Expected: rows < j
// emit their drafts, row j emits a token with a finite logit (p_j > 0), and every later slot is -1.
struct ZeroPCase {
    uint32_t             V = 0, R = 0, j = 0;
    std::vector<float>   logits; // [R, V]
    std::vector<float>   q;      // [R - 1, V]
    std::vector<int32_t> drafts; // [R - 1]
};

float zero_p_logit() {
    return g_rng.below(2u) == 0u ? -kInf : std::numeric_limits<float>::quiet_NaN();
}

ZeroPCase make_zero_p_case(uint32_t V, uint32_t R) {
    ZeroPCase c;
    c.V      = V;
    c.R      = R;
    c.j      = g_rng.below(R - 1u);
    c.logits = rf32(size_t(R) * V, -2.0f, 2.0f);
    c.q.assign(size_t(R - 1u) * V, 0.0f);
    c.drafts.assign(R - 1u, 0);
    for (uint32_t r = 0; r + 1u < R; ++r) {
        float*         l = c.logits.data() + size_t(r) * V;
        float*         q = c.q.data() + size_t(r) * V;
        const uint32_t d = g_rng.below(V);
        for (uint32_t i = 0; i < V; ++i) {
            q[i] = float(0.05 + g_rng.unit()) / float(V); // positive, sum < 1
        }
        c.drafts[r] = int32_t(d);
        if (r < c.j) {
            l[d] = 20.0f; // p(d) ~ 1 >= q(d) = 0.01: accepted with certainty
            q[d] = 0.01f;
        } else if (r == c.j) {
            const uint32_t extra = g_rng.below(3u);
            for (uint32_t e = 0; e < extra; ++e) {
                const uint32_t z = g_rng.below(V);
                if (z != d) {
                    l[z] = zero_p_logit();
                    q[z] = g_rng.below(2u) == 0u ? 0.0f : 0.2f; // p = 0 tokens with and without draft mass
                }
            }
            l[d]             = zero_p_logit();
            const uint32_t k = g_rng.below(3u);
            q[d] = k == 0u ? 0.0f : (k == 1u ? -1.0f : std::numeric_limits<float>::quiet_NaN());
        }
    }
    return c;
}

bool zero_p_ok(const ZeroPCase& c, const int32_t* t) {
    for (uint32_t r = 0; r < c.j; ++r) {
        if (t[r] != c.drafts[r]) {
            return false;
        }
    }
    const int32_t x = t[c.j];
    if (x < 0 || x >= int32_t(c.V)) {
        return false;
    }
    const float lx = c.logits[size_t(c.j) * c.V + uint32_t(x)];
    if (std::isnan(lx) || lx == -kInf) {
        return false; // emitted a p = 0 token (the rejected draft or another zero-probability id)
    }
    for (uint32_t r = c.j + 1u; r < c.R; ++r) {
        if (t[r] != -1) {
            return false;
        }
    }
    return true;
}

void prop_mode_b_zero_p() {
    section("Mode B regression: p_0(d) = 0 draft (logit -inf / NaN) with q(d) in {0, -1, NaN} is always rejected");
    // qw4_spec_verify_mode_b: 4 launches x 1024 sequences, each its own random case.
    {
        const uint32_t NS = 1024u, L = 4u;
        size_t         bad = 0, total = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const uint32_t         V = 8u + g_rng.below(57u), R = 2u + g_rng.below(kR - 1u);
            std::vector<ZeroPCase> cs(NS);
            std::vector<float>     lg(size_t(NS) * R * V), qv(size_t(NS) * (R - 1u) * V);
            std::vector<int32_t>   dr(size_t(NS) * (R - 1u));
            for (uint32_t b = 0; b < NS; ++b) {
                cs[b] = make_zero_p_case(V, R);
                std::copy(cs[b].logits.begin(), cs[b].logits.end(), lg.begin() + std::ptrdiff_t(size_t(b) * R * V));
                std::copy(cs[b].q.begin(), cs[b].q.end(), qv.begin() + std::ptrdiff_t(size_t(b) * (R - 1u) * V));
                std::copy(cs[b].drafts.begin(), cs[b].drafts.end(), dr.begin() + std::ptrdiff_t(size_t(b) * (R - 1u)));
            }
            const Buf      bl = buf_from(lg), bq = buf_from(qv), bd = buf_from(dr);
            const Buf      bt = make_buf(uint64_t(NS) * R * 4u), bc = make_buf(uint64_t(NS) * 4u);
            const uint64_t seed = g_rng.next();
            const uint32_t pos0 = g_rng.below(1u << 20);
            const float    temp = 0.5f + float(g_rng.unit());
            std::memset(bt.h(), kSentinel, size_t(bt.bytes()));
            std::memset(bc.h(), kSentinel, size_t(bc.bytes()));
            if (!run_ok("spec_verify_mode_b", [&](CudaStream& cs_) {
                    ModeBArgs a{};
                    a.logits      = bl.view();
                    a.q_probs     = bq.view();
                    a.drafts      = bd.view();
                    a.tokens      = bt.view();
                    a.count       = bc.view();
                    a.rows        = R;
                    a.vocab       = V;
                    a.seed        = seed;
                    a.pos0        = pos0;
                    a.temperature = temp;
                    a.n_seq       = NS;
                    return K().spec_verify_mode_b(cs_, a);
                })) {
                return;
            }
            for (uint32_t b = 0; b < NS; ++b) {
                const bool ok = bc.as<uint32_t>()[b] == cs[b].j + 1u &&
                                zero_p_ok(cs[b], bt.as<int32_t>() + size_t(b) * R);
                bad += !ok;
                ++total;
            }
        }
        check(bad == 0, "qw4_spec_verify_mode_b: %zu random sequences (V 8..64, R 2..8, rejection at a random row): "
                        "earlier drafts accepted, p = 0 draft rejected, resample has p > 0, -1 tail (%zu bad)",
              total, bad);
    }
    // st_dispatch_sample_mode_b: 32 random cases x 64 trials (distinct Philox offsets), drafts carried IN.
    {
        const uint32_t NC = 32u, TPC = 64u;
        size_t         bad = 0, total = 0;
        for (uint32_t ci = 0; ci < NC; ++ci) {
            const uint32_t  V = 8u + g_rng.below(57u), R = 2u + g_rng.below(kR - 1u);
            const ZeroPCase c  = make_zero_p_case(V, R);
            const Buf       bl = buf_from(c.logits), bq = buf_from(c.q);
            const Buf       bo = make_buf(uint64_t(TPC) * R * 4u);
            for (uint32_t t = 0; t < TPC; ++t) {
                for (uint32_t r = 0; r < R; ++r) {
                    bo.as<int32_t>()[size_t(t) * R + r] = r + 1u < R ? c.drafts[r] : 0x5A5A5A5A;
                }
            }
            const uint64_t seed = g_rng.next();
            const float    temp = 0.5f + float(g_rng.unit());
            if (!run_ok("st_dispatch_sample_mode_b", [&](CudaStream& cs_) {
                    for (uint32_t t = 0; t < TPC; ++t) {
                        SamplerDispatchParams p{};
                        p.logits_f32      = bl.view();
                        p.draft_probs_f32 = bq.view();
                        p.out_tokens_i32  = bo.at(uint64_t(t) * R * 4u, uint64_t(R) * 4u);
                        p.rows            = R;
                        p.vocab_real      = V;
                        p.vocab_stride    = V;
                        p.temperature     = temp;
                        p.philox_seed     = seed;
                        p.philox_offset   = ci * TPC + t;
                        PROP_TRY(stator::st_dispatch_sample_mode_b(cs_, p));
                    }
                    return Status::Ok();
                })) {
                return;
            }
            for (uint32_t t = 0; t < TPC; ++t) {
                bad += !zero_p_ok(c, bo.as<int32_t>() + size_t(t) * R);
                ++total;
            }
        }
        check(bad == 0, "st_dispatch_sample_mode_b: %zu trials over %u random cases: earlier drafts accepted, p = 0 "
                        "draft rejected, resample has p > 0, -1 tail (%zu bad)",
              total, NC, bad);
    }
}

void prop_mode_b() {
    prop_mode_b_zero_p();
    const Dist d = make_dist();
    section("Mode B zero bias: qw4_spec_verify_mode_b (65536 trials) and st_dispatch_sample_mode_b (16384 trials)");
    std::printf("  dist: V = %u, T = %.4f, p_0(%u) = 0 with q > 0, q(%u) = 0 with p_0 > 0\n", d.V, double(d.T), d.zp,
                d.zq);
    prop_mode_b_qw4(d);
    prop_mode_b_common(d);
    prop_mode_b_qeqp();
}

// =================================================================================================================
// v0.12.0 Tensor Core prefill property suite:
//   - prefill::prefill_qsa_score (m16n8k16 BF16 TC) vs STATOR_NO_V12_QSA_SCORE_TC=1 (K().qsa_score)
//   - prefill::prefill_gdn_chunk (m16n8k8 TF32 TC) vs STATOR_NO_V12_GDN_CHUNK_TC=1 (K().gdn_chunk)
// =================================================================================================================
void prop_v12_tc_prefill() {
    section("v0.12.0 TC prefill: prefill_qsa_score (rel_l2<=3e-3) & prefill_gdn_chunk (rel_l2<=2e-3) + rollback");
    unsetenv("STATOR_NO_V02_TC_PREFILL");
    unsetenv("STATOR_NO_V12_QSA_SCORE_TC");
    unsetenv("STATOR_NO_V12_GDN_CHUNK_TC");

    // 1. qw4_qsa_score_tc vs STATOR_NO_V12_QSA_SCORE_TC=1
    {
        struct QsaCase {
            uint32_t rows;
            uint32_t pos0;
            uint32_t nh;
            bool     unaligned;
        };
        static constexpr QsaCase kCases[] = {
            {16u, 64u, 4u, false},   // ng = 20 (>= 16), rows = 16
            {64u, 0u, 4u, false},    // ng = 16, pos0 = 0
            {64u, 19u, 4u, true},    // ng = 20, pos0 = 19, unaligned + non-default strides
            {37u, 256u, 4u, true},   // ng = 73 (>= 65), odd rows
            {256u, 256u, 4u, false}, // ng = 128, pos0 = 256
            {64u, 1024u, 4u, false}, // ng = 272 (>= 256)
            {128u, 128u, 6u, true},  // ng = 64, nh = 6
        };
        size_t      bad_rel = 0u, bad_inf = 0u, bad_nan = 0u, bad_guard = 0u, bad_disp = 0u, cases = 0u;
        double      worst_rel = 0.0;
        std::string first_bad;

        // Check below-threshold fallbacks (< 16 rows or < 16 groups) and dynamic env disable.
        {
            const Buf q0  = buf_from(rbf16(size_t(16) * 4u * QW4_QSA_DIM, -1.0f, 1.0f));
            const Buf p0  = buf_from(rbf16(size_t(20) * QW4_QSA_DIM, -1.0f, 1.0f));
            const Buf sc0 = make_buf(size_t(16) * 20u * 4u);
            QsaScoreArgs a{};
            a.q = q0.view(); a.pool = p0.view(); a.scores = sc0.view();
            a.rows = 15u; a.pos0 = 64u; a.n_heads = 4u; a.q_head_stride = QW4_QSA_DIM;
            Status err;
            const bool h_r15 = stator::qwen4::prefill::prefill_qsa_score(*g_gpu->stream, a, &err);
            bad_disp += (h_r15 || !err.ok()) ? 1u : 0u;

            a.rows = 16u; a.pos0 = 0u; // ng = 4 < 16
            const bool h_ng4 = stator::qwen4::prefill::prefill_qsa_score(*g_gpu->stream, a, &err);
            bad_disp += (h_ng4 || !err.ok()) ? 1u : 0u;

            a.pos0 = 64u; // ng = 20 >= 16
            setenv("STATOR_NO_V12_QSA_SCORE_TC", "1", 1);
            const bool h_dis = stator::qwen4::prefill::prefill_qsa_score(*g_gpu->stream, a, &err);
            bad_disp += (h_dis || !err.ok()) ? 1u : 0u;
            unsetenv("STATOR_NO_V12_QSA_SCORE_TC");
        }

        for (const QsaCase& c : kCases) {
            const uint32_t ng   = (c.pos0 + c.rows) / QW4_QSA_RATIO;
            const uint32_t qhs  = QW4_QSA_DIM + (c.unaligned ? 2u : 0u);
            const uint32_t qrs  = c.nh * qhs + (c.unaligned ? 3u : 0u);
            const uint32_t ss   = ng + (c.unaligned ? 3u : 0u);
            const uint32_t qoff = c.unaligned ? 2u : 0u;
            const uint32_t poff = c.unaligned ? 2u : 0u;
            const uint32_t soff = c.unaligned ? 4u : 0u;

            const Buf qbuf = make_buf(uint64_t(c.rows) * qrs * 2u + qoff + 64u);
            const auto qv  = rbf16(size_t(c.rows) * qrs, -1.0f, 1.0f);
            std::memcpy(qbuf.h() + qoff, qv.data(), qv.size() * 2u);

            const Buf pbuf = make_buf(uint64_t(ng) * QW4_QSA_DIM * 2u + poff + 64u);
            const auto pv  = rbf16(size_t(ng) * QW4_QSA_DIM, -1.0f, 1.0f);
            std::memcpy(pbuf.h() + poff, pv.data(), pv.size() * 2u);

            const uint64_t sbytes = uint64_t(c.rows) * ss * 4u;
            const Buf      sc_tc  = make_buf(sbytes + soff + 64u);
            const Buf      sc_ref = make_buf(sbytes + soff + 64u);
            std::memset(sc_tc.h(), kSentinel, size_t(sc_tc.bytes()));
            std::memset(sc_ref.h(), kSentinel, size_t(sc_ref.bytes()));

            QsaScoreArgs a{};
            a.q             = qbuf.at(qoff, uint64_t(c.rows) * qrs * 2u);
            a.pool          = pbuf.at(poff, uint64_t(ng) * QW4_QSA_DIM * 2u);
            a.scores        = sc_tc.at(soff, sbytes);
            a.rows          = c.rows;
            a.pos0          = c.pos0;
            a.n_heads       = c.nh;
            a.q_row_stride  = qrs;
            a.q_head_stride = qhs;
            a.score_stride  = ss;

            // Verify rollback env flag disables prefill_qsa_score without touching sc_tc.
            setenv("STATOR_NO_V12_QSA_SCORE_TC", "1", 1);
            Status e_dis;
            const bool handled_dis = stator::qwen4::prefill::prefill_qsa_score(*g_gpu->stream, a, &e_dis);
            if (handled_dis || !e_dis.ok()) {
                ++bad_disp;
            }
            unsetenv("STATOR_NO_V12_QSA_SCORE_TC");

            bool handled_tc = false;
            if (!run_ok("prop_qsa_score_tc", [&](CudaStream& cs) {
                    Status pe;
                    handled_tc = stator::qwen4::prefill::prefill_qsa_score(cs, a, &pe);
                    return pe;
                })) {
                return;
            }
            if (!handled_tc) {
                ++bad_disp;
            }

            QsaScoreArgs ar = a;
            ar.scores       = sc_ref.at(soff, sbytes);
            if (!run_ok("prop_qsa_score_ref", [&](CudaStream& cs) { return K().qsa_score(cs, ar); })) {
                return;
            }

            ++cases;
            const float* got = reinterpret_cast<const float*>(sc_tc.h() + soff);
            const float* ref = reinterpret_cast<const float*>(sc_ref.h() + soff);
            double       num = 0.0, den = 0.0;
            for (uint32_t r = 0u; r < c.rows; ++r) {
                const uint32_t cg = (c.pos0 + r + 1u) / QW4_QSA_RATIO;
                for (uint32_t g = 0u; g < ng; ++g) {
                    const float gv = got[size_t(r) * ss + g];
                    const float rv = ref[size_t(r) * ss + g];
                    if (g >= cg) {
                        if (gv != -kInf || rv != -kInf) {
                            ++bad_inf;
                        }
                    } else {
                        if (!std::isfinite(gv) || !std::isfinite(rv)) {
                            ++bad_nan;
                        } else {
                            const double d = double(gv) - double(rv);
                            num += d * d;
                            den += double(rv) * double(rv);
                        }
                    }
                }
            }
            const double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
            worst_rel        = std::max(worst_rel, rel);
            if (rel > 3e-3) {
                ++bad_rel;
                if (first_bad.empty()) {
                    first_bad = fmt(" (rows=%u pos0=%u ng=%u rel=%.3e)", c.rows, c.pos0, ng, rel);
                }
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                bad_guard += sc_tc.h()[soff + sbytes + i] != kSentinel;
            }
        }
        check(bad_disp == 0u && bad_nan == 0u && bad_inf == 0u && bad_rel == 0u && bad_guard == 0u,
              "qw4_qsa_score_tc vs STATOR_NO_V12_QSA_SCORE_TC=1 across %zu cases: worst rel_l2=%.3e (<= 3e-3), "
              "disp=%zu nan=%zu inf=%zu guard=%zu%s",
              cases, worst_rel, bad_disp, bad_nan, bad_inf, bad_guard, first_bad.c_str());
    }

    // 2. qw4_gdn_chunk_tc vs STATOR_NO_V12_GDN_CHUNK_TC=1
    {
        struct GdnCase {
            uint32_t tokens;
            bool     unaligned;
            bool     alias_state;
        };
        static constexpr GdnCase kCases[] = {
            {128u, false, false}, // n_chunks = 2
            {129u, true, false},  // n_chunks = 3, partial + unaligned
            {256u, false, true},  // n_chunks = 4, aliased state_in == state_out
            {512u, false, false}, // n_chunks = 8
            {500u, true, true},   // n_chunks = 8, partial + unaligned + alias
        };
        size_t      bad_rel = 0u, bad_nan = 0u, bad_guard = 0u, bad_disp = 0u, cases = 0u;
        double      worst_out_rel = 0.0, worst_st_rel = 0.0;
        std::string first_bad;

        // Verify n_chunks == 1 IS handled (returns true, 64-token split invariance), and STATOR_NO_V12_GDN_CHUNK_TC=1 /
        // STATOR_NO_V02_TC_PREFILL=1 return false.
        {
            const uint32_t hk = 2u, hv = 4u, T1 = 64u;
            const uint32_t width  = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
            const uint64_t sbytes = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
            const Buf q1 = make_buf(uint64_t(T1) * width * 2u);
            const Buf b1 = make_buf(uint64_t(T1) * hv * 4u);
            const Buf g1 = make_buf(uint64_t(T1) * hv * 4u);
            const Buf w1 = make_buf(gdn_chunk_work_bytes(T1, hv));
            const Buf si = make_buf(sbytes);
            const Buf so = make_buf(sbytes);
            const Buf o1 = make_buf(uint64_t(T1) * hv * QW4_GDN_DV * 2u);
            GdnChunkArgs a{q1.view(), b1.view(), g1.view(), w1.view(), si.view(), so.view(), o1.view(), T1, hv, hk, 0u};
            Status err;
            const bool h1 = stator::qwen4::prefill::prefill_gdn_chunk(*g_gpu->stream, a, &err);
            bad_disp += (!h1 || !err.ok()) ? 1u : 0u;
            if (!run_ok("prop_gdn_n1_sync", [](CudaStream&) { return Status::Ok(); })) {
                return;
            }
            setenv("STATOR_NO_V02_TC_PREFILL", "1", 1);
            Status err_v02;
            const bool h_v02 = stator::qwen4::prefill::prefill_gdn_chunk(*g_gpu->stream, a, &err_v02);
            bad_disp += (h_v02 || !err_v02.ok()) ? 1u : 0u;
            unsetenv("STATOR_NO_V02_TC_PREFILL");
        }

        const char*       prev_bf16 = std::getenv(stator::qwen4::prefill::kGdnBf16DisableEnv);
        const bool        had_bf16  = prev_bf16 != nullptr;
        const std::string sav_bf16  = had_bf16 ? std::string(prev_bf16) : std::string();
        setenv(stator::qwen4::prefill::kGdnBf16DisableEnv, "1", 1); // isolate TF32 <= 2e-3 check below; unset for split invariance
        for (const GdnCase& c : kCases) {
            const uint32_t hk = 2u, hv = 4u;
            const uint32_t width  = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
            const uint32_t qstr   = width + (c.unaligned ? 3u : 0u);
            const uint32_t qoff   = c.unaligned ? 2u : 0u;
            const uint32_t woff   = c.unaligned ? 4u : 0u;
            const uint32_t soff   = c.unaligned ? 4u : 0u;
            const uint32_t ooff   = c.unaligned ? 2u : 0u;
            const uint64_t wbytes = gdn_chunk_work_bytes(c.tokens, hv);
            const uint64_t sbytes = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
            const uint64_t obytes = uint64_t(c.tokens) * hv * QW4_GDN_DV * 2u;

            const Buf qkv = make_buf(uint64_t(c.tokens) * qstr * 2u + qoff + 32u);
            const auto qh = rbf16(size_t(c.tokens) * qstr, -1.0f, 1.0f);
            std::memcpy(qkv.h() + qoff, qh.data(), qh.size() * 2u);
            const Buf beta = buf_from(rf32(size_t(c.tokens) * hv, 0.05f, 0.95f));
            const Buf gg   = buf_from(rf32(size_t(c.tokens) * hv, -1.5f, -0.02f));
            const auto s_init = rf32(size_t(sbytes / 4u), -0.25f, 0.25f);

            const Buf si_tc  = make_buf(sbytes + soff + 64u);
            const Buf si_ref = make_buf(sbytes + soff + 64u);
            std::memcpy(si_tc.h() + soff, s_init.data(), size_t(sbytes));
            std::memcpy(si_ref.h() + soff, s_init.data(), size_t(sbytes));

            const Buf so_tc  = c.alias_state ? si_tc : make_buf(sbytes + soff + 64u);
            const Buf so_ref = c.alias_state ? si_ref : make_buf(sbytes + soff + 64u);
            if (!c.alias_state) {
                std::memset(so_tc.h(), kSentinel, size_t(so_tc.bytes()));
                std::memset(so_ref.h(), kSentinel, size_t(so_ref.bytes()));
            }
            const Buf w_tc  = make_buf(wbytes + woff + 64u);
            const Buf w_ref = make_buf(wbytes + woff + 64u);
            const Buf o_tc  = make_buf(obytes + ooff + 64u);
            const Buf o_ref = make_buf(obytes + ooff + 64u);
            std::memset(o_tc.h(), kSentinel, size_t(o_tc.bytes()));
            std::memset(o_ref.h(), kSentinel, size_t(o_ref.bytes()));

            GdnChunkArgs a_tc{};
            a_tc.qkv        = qkv.at(qoff, uint64_t(c.tokens) * qstr * 2u);
            a_tc.beta       = beta.view();
            a_tc.g          = gg.view();
            a_tc.work       = w_tc.at(woff, wbytes);
            a_tc.state_in   = si_tc.at(soff, sbytes);
            a_tc.state_out  = so_tc.at(soff, sbytes);
            a_tc.out        = o_tc.at(ooff, obytes);
            a_tc.tokens     = c.tokens;
            a_tc.hv         = hv;
            a_tc.hk         = hk;
            a_tc.qkv_stride = qstr;

            setenv("STATOR_NO_V12_GDN_CHUNK_TC", "1", 1);
            Status e_dis;
            const bool handled_dis = stator::qwen4::prefill::prefill_gdn_chunk(*g_gpu->stream, a_tc, &e_dis);
            if (handled_dis || !e_dis.ok()) {
                ++bad_disp;
            }
            unsetenv("STATOR_NO_V12_GDN_CHUNK_TC");

            bool handled_tc = false;
            if (!run_ok("prop_gdn_chunk_tc", [&](CudaStream& cs) {
                    Status pe;
                    handled_tc = stator::qwen4::prefill::prefill_gdn_chunk(cs, a_tc, &pe);
                    return pe;
                })) {
                return;
            }
            if (!handled_tc) {
                ++bad_disp;
            }

            GdnChunkArgs a_ref = a_tc;
            a_ref.work         = w_ref.at(woff, wbytes);
            a_ref.state_in     = si_ref.at(soff, sbytes);
            a_ref.state_out    = so_ref.at(soff, sbytes);
            a_ref.out          = o_ref.at(ooff, obytes);
            if (!run_ok("prop_gdn_chunk_ref", [&](CudaStream& cs) { return K().gdn_chunk(cs, a_ref); })) {
                return;
            }

            ++cases;
            const uint16_t* got_o = reinterpret_cast<const uint16_t*>(o_tc.h() + ooff);
            const uint16_t* ref_o = reinterpret_cast<const uint16_t*>(o_ref.h() + ooff);
            const size_t    n_out = size_t(c.tokens) * hv * QW4_GDN_DV;
            double          onum = 0.0, oden = 0.0;
            for (size_t i = 0u; i < n_out; ++i) {
                const float gv = bf2f(got_o[i]);
                const float rv = bf2f(ref_o[i]);
                if (!std::isfinite(gv) || !std::isfinite(rv)) {
                    ++bad_nan;
                } else {
                    const double d = double(gv) - double(rv);
                    onum += d * d;
                    oden += double(rv) * double(rv);
                }
            }
            const double orel = (oden > 0.0) ? std::sqrt(onum / oden) : std::sqrt(onum);
            worst_out_rel     = std::max(worst_out_rel, orel);

            const float* got_s = reinterpret_cast<const float*>(so_tc.h() + soff);
            const float* ref_s = reinterpret_cast<const float*>(so_ref.h() + soff);
            const size_t n_st  = size_t(sbytes / 4u);
            double       snum = 0.0, sden = 0.0;
            for (size_t i = 0u; i < n_st; ++i) {
                const float gv = got_s[i];
                const float rv = ref_s[i];
                if (!std::isfinite(gv) || !std::isfinite(rv)) {
                    ++bad_nan;
                } else {
                    const double d = double(gv) - double(rv);
                    snum += d * d;
                    sden += double(rv) * double(rv);
                }
            }
            const double srel = (sden > 0.0) ? std::sqrt(snum / sden) : std::sqrt(snum);
            worst_st_rel      = std::max(worst_st_rel, srel);

            if (orel > 2e-3 || srel > 2e-3) {
                ++bad_rel;
                if (first_bad.empty()) {
                    first_bad = fmt(" (T=%u unalign=%d alias=%d out_rel=%.3e st_rel=%.3e)", c.tokens, int(c.unaligned),
                                    int(c.alias_state), orel, srel);
                }
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                bad_guard += o_tc.h()[ooff + obytes + i] != kSentinel;
                if (!c.alias_state) {
                    bad_guard += so_tc.h()[soff + sbytes + i] != kSentinel;
                }
            }
        }
        check(bad_disp == 0u && bad_nan == 0u && bad_rel == 0u && bad_guard == 0u,
              "qw4_gdn_chunk_tc vs STATOR_NO_V12_GDN_CHUNK_TC=1 across %zu cases: worst out_rel=%.3e, state_rel=%.3e "
              "(<= 2e-3), disp=%zu nan=%zu guard=%zu%s",
              cases, worst_out_rel, worst_st_rel, bad_disp, bad_nan, bad_guard, first_bad.c_str());

        if (had_bf16) {
            setenv(stator::qwen4::prefill::kGdnBf16DisableEnv, sav_bf16.c_str(), 1);
        } else {
            unsetenv(stator::qwen4::prefill::kGdnBf16DisableEnv);
        }
        // Chunk-split invariance (interleave vs FIFO parity): splitting at any multiple of 64 MUST be 0-bit identical.
        struct SplitCase {
            uint32_t t1, t2;
        };
        static constexpr SplitCase kSplits[] = {{256u, 64u}, {128u, 65u}, {64u, 1u}};
        size_t split_diff = 0u, split_guard = 0u;
        for (const SplitCase& sp : kSplits) {
            const uint32_t hk = 2u, hv = 4u;
            const uint32_t tot    = sp.t1 + sp.t2;
            const uint32_t width  = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
            const uint64_t sbytes = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
            const uint64_t obytes = uint64_t(tot) * hv * QW4_GDN_DV * 2u;

            const Buf  qkv    = buf_from(rbf16(size_t(tot) * width, -1.0f, 1.0f));
            const Buf  beta   = buf_from(rf32(size_t(tot) * hv, 0.05f, 0.95f));
            const Buf  gg     = buf_from(rf32(size_t(tot) * hv, -1.5f, -0.02f));
            const auto s_init = rf32(size_t(sbytes / 4u), -0.25f, 0.25f);

            const Buf si_one = make_buf(sbytes + 64u);
            const Buf si_two = make_buf(sbytes + 64u);
            std::memcpy(si_one.h(), s_init.data(), size_t(sbytes));
            std::memcpy(si_two.h(), s_init.data(), size_t(sbytes));
            const Buf so_one = make_buf(sbytes + 64u);
            const Buf so_two = make_buf(sbytes + 64u);
            std::memset(so_one.h(), kSentinel, size_t(so_one.bytes()));
            std::memset(so_two.h(), kSentinel, size_t(so_two.bytes()));
            const Buf w_one = make_buf(gdn_chunk_work_bytes(tot, hv) + 64u);
            const Buf w_two = make_buf(gdn_chunk_work_bytes(std::max(sp.t1, sp.t2), hv) + 64u);
            const Buf o_one = make_buf(obytes + 64u);
            const Buf o_two = make_buf(obytes + 64u);
            std::memset(o_one.h(), kSentinel, size_t(o_one.bytes()));
            std::memset(o_two.h(), kSentinel, size_t(o_two.bytes()));

            GdnChunkArgs a_one{qkv.view(),
                               beta.view(),
                               gg.view(),
                               w_one.at(0u, gdn_chunk_work_bytes(tot, hv)),
                               si_one.at(0u, sbytes),
                               so_one.at(0u, sbytes),
                               o_one.at(0u, obytes),
                               tot,
                               hv,
                               hk,
                               width};
            bool ok_one = false;
            if (!run_ok("prop_gdn_split_one", [&](CudaStream& cs) {
                    Status pe;
                    ok_one = stator::qwen4::prefill::prefill_gdn_chunk(cs, a_one, &pe);
                    return pe;
                })) {
                return;
            }
            if (!ok_one) {
                ++split_diff;
            }

            const uint64_t o1_bytes = uint64_t(sp.t1) * hv * QW4_GDN_DV * 2u;
            const uint64_t o2_bytes = uint64_t(sp.t2) * hv * QW4_GDN_DV * 2u;
            GdnChunkArgs a_p1{qkv.at(0u, uint64_t(sp.t1) * width * 2u),
                              beta.at(0u, uint64_t(sp.t1) * hv * 4u),
                              gg.at(0u, uint64_t(sp.t1) * hv * 4u),
                              w_two.at(0u, gdn_chunk_work_bytes(sp.t1, hv)),
                              si_two.at(0u, sbytes),
                              si_two.at(0u, sbytes),
                              o_two.at(0u, o1_bytes),
                              sp.t1,
                              hv,
                              hk,
                              width};
            GdnChunkArgs a_p2{qkv.at(uint64_t(sp.t1) * width * 2u, uint64_t(sp.t2) * width * 2u),
                              beta.at(uint64_t(sp.t1) * hv * 4u, uint64_t(sp.t2) * hv * 4u),
                              gg.at(uint64_t(sp.t1) * hv * 4u, uint64_t(sp.t2) * hv * 4u),
                              w_two.at(0u, gdn_chunk_work_bytes(sp.t2, hv)),
                              si_two.at(0u, sbytes),
                              so_two.at(0u, sbytes),
                              o_two.at(o1_bytes, o2_bytes),
                              sp.t2,
                              hv,
                              hk,
                              width};
            bool ok_p1 = false, ok_p2 = false;
            if (!run_ok("prop_gdn_split_two", [&](CudaStream& cs) {
                    Status pe;
                    ok_p1 = stator::qwen4::prefill::prefill_gdn_chunk(cs, a_p1, &pe);
                    if (!pe.ok()) {
                        return pe;
                    }
                    ok_p2 = stator::qwen4::prefill::prefill_gdn_chunk(cs, a_p2, &pe);
                    return pe;
                })) {
                return;
            }
            if (!ok_p1 || !ok_p2) {
                ++split_diff;
            }
            if (std::memcmp(o_one.h(), o_two.h(), size_t(obytes)) != 0 ||
                std::memcmp(so_one.h(), so_two.h(), size_t(sbytes)) != 0) {
                ++split_diff;
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                split_guard += o_one.h()[obytes + i] != kSentinel;
                split_guard += o_two.h()[obytes + i] != kSentinel;
                split_guard += so_one.h()[sbytes + i] != kSentinel;
                split_guard += so_two.h()[sbytes + i] != kSentinel;
            }
        }
        check(split_diff == 0u && split_guard == 0u,
              "qw4_gdn_chunk_tc 64-token split invariance (320=256+64, 193=128+65, 65=64+1): 0-bit diff=%zu guard=%zu",
              split_diff, split_guard);
    }
}

// =================================================================================================================
// P17_gdn: v0.17.0 GDN_BF16WA (BF16 W/Aqk work slabs) + local-memory probe
// =================================================================================================================

// RAII save/restore of one environment variable (restores "unset" as unset).
class EnvSave {
public:
    explicit EnvSave(const char* n) : name_(n) {
        const char* v = std::getenv(n);
        had_          = v != nullptr;
        if (had_) {
            val_ = v;
        }
    }
    ~EnvSave() {
        if (had_) {
            setenv(name_.c_str(), val_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }
    EnvSave(const EnvSave&)            = delete;
    EnvSave& operator=(const EnvSave&) = delete;

private:
    std::string name_;
    std::string val_;
    bool        had_ = false;
};

void p17_set_flag(const char* n, bool disable) {
    if (disable) {
        setenv(n, "1", 1);
    } else {
        unsetenv(n);
    }
}

struct P17Case {
    uint32_t tokens;
    uint32_t hk;
    uint32_t hv;
    bool     unaligned;
};

struct P17Run {
    std::vector<uint16_t> out;
    std::vector<float>    st;
    std::vector<float>    work_f;  // raw work slab words (reinterpret as u16 pairs when BF16WA)
};

constexpr const char* kP17WaEnv  = "STATOR_NO_V17_GDN_BF16WA";

bool p17_run(const P17Case& c, const Buf& qkv, uint32_t qoff, uint32_t qstr, const Buf& beta, const Buf& gg,
             const std::vector<float>& s_init, bool wa_off, P17Run* r) {
    const uint32_t woff   = c.unaligned ? 4u : 0u;
    const uint32_t soff   = c.unaligned ? 4u : 0u;
    const uint32_t ooff   = c.unaligned ? 2u : 0u;
    const uint64_t wbytes = gdn_chunk_work_bytes(c.tokens, c.hv);
    const uint64_t sbytes = uint64_t(c.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    const uint64_t obytes = uint64_t(c.tokens) * c.hv * QW4_GDN_DV * 2u;

    const Buf si = make_buf(sbytes + soff + 64u);
    const Buf so = make_buf(sbytes + soff + 64u);
    const Buf w  = make_buf(wbytes + woff + 64u);
    const Buf o  = make_buf(obytes + ooff + 64u);
    std::memcpy(si.h() + soff, s_init.data(), size_t(sbytes));
    std::memset(so.h(), kSentinel, size_t(so.bytes()));
    std::memset(o.h(), kSentinel, size_t(o.bytes()));

    GdnChunkArgs a{};
    a.qkv        = qkv.at(qoff, uint64_t(c.tokens) * qstr * 2u);
    a.beta       = beta.view();
    a.g          = gg.view();
    a.work       = w.at(woff, wbytes);
    a.state_in   = si.at(soff, sbytes);
    a.state_out  = so.at(soff, sbytes);
    a.out        = o.at(ooff, obytes);
    a.tokens     = c.tokens;
    a.hv         = c.hv;
    a.hk         = c.hk;
    a.qkv_stride = qstr;

    p17_set_flag(kP17WaEnv, wa_off);
    bool handled = false;
    if (!run_ok("prop_p17_gdn", [&](CudaStream& cs) {
            Status pe;
            handled = stator::qwen4::prefill::prefill_gdn_chunk(cs, a, &pe);
            return pe;
        })) {
        return false;
    }
    if (!handled) {
        check(false, "P17_gdn[T=%u hk=%u hv=%u]: prefill_gdn_chunk did not handle the case", c.tokens, c.hk, c.hv);
        return false;
    }
    const uint16_t* po = reinterpret_cast<const uint16_t*>(o.h() + ooff);
    r->out.assign(po, po + size_t(obytes / 2u));
    const float* ps = reinterpret_cast<const float*>(so.h() + soff);
    r->st.assign(ps, ps + size_t(sbytes / 4u));
    const float* pw = reinterpret_cast<const float*>(w.h() + woff);
    r->work_f.assign(pw, pw + size_t(wbytes / 4u));
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (o.h()[ooff + obytes + i] != kSentinel || so.h()[soff + sbytes + i] != kSentinel) {
            check(false, "P17_gdn[T=%u hk=%u hv=%u]: output guard bytes clobbered", c.tokens, c.hk, c.hv);
            return false;
        }
    }
    return true;
}

void p17_bf16wa() {
    // Pin the v0.17 GDN prefill path: this property inspects GDN_BF16WA's FP32 khat/qhat/U `work` intermediates
    // (as p17_e2e in prop_nvfp4_kernels.cu). EnvSave also restores the flag on the early-return path.
    const EnvSave sv_gdn_v20("STATOR_NO_V20_GDN_PREFILL_V2");
    p17_set_flag("STATOR_NO_V20_GDN_PREFILL_V2", true);
    static constexpr uint32_t kTokens[] = {1u, 63u, 64u, 65u, 4097u};
    static constexpr uint32_t kGeom[][2] = {{2u, 2u}, {2u, 4u}, {1u, 4u}, {2u, 8u}}; // {hk, hv}: hv/hk = 1, 2, 4, 4
    size_t cases = 0u, bad_bits = 0u, bad_work = 0u;
    std::string first_bad;

    for (const uint32_t tokens : kTokens) {
        for (const auto& gm : kGeom) {
            for (const bool unal : {false, true}) {
                if (tokens == 4097u && gm[1] == 8u && unal) {
                    continue; // keep the largest shape aligned-only (runtime)
                }
                const P17Case c{tokens, gm[0], gm[1], unal};
                const uint32_t width = 2u * c.hk * QW4_GDN_DK + c.hv * QW4_GDN_DV;
                const uint32_t qstr  = width + (unal ? 3u : 0u);
                const uint32_t qoff  = unal ? 2u : 0u;
                const Buf      qkv   = make_buf(uint64_t(tokens) * qstr * 2u + qoff + 32u);
                const auto     qh    = rbf16(size_t(tokens) * qstr, -1.0f, 1.0f);
                std::memcpy(qkv.h() + qoff, qh.data(), qh.size() * 2u);
                const Buf  beta   = buf_from(rf32(size_t(tokens) * c.hv, 0.05f, 0.95f));
                const Buf  gg     = buf_from(rf32(size_t(tokens) * c.hv, -1.5f, -0.02f));
                const auto s_init = rf32(size_t(c.hv) * QW4_GDN_DK * QW4_GDN_DV, -0.25f, 0.25f);

                P17Run base, wa;
                if (!p17_run(c, qkv, qoff, qstr, beta, gg, s_init, /*wa_off=*/true, &base) ||
                    !p17_run(c, qkv, qoff, qstr, beta, gg, s_init, false, &wa)) {
                    return;
                }
                ++cases;
                // (1) BF16WA on vs off: out and state_out bitwise identical.
                const bool same = base.out.size() == wa.out.size() &&
                                  std::memcmp(base.out.data(), wa.out.data(), base.out.size() * 2u) == 0 &&
                                  std::memcmp(base.st.data(), wa.st.data(), base.st.size() * 4u) == 0;
                if (!same) {
                    ++bad_bits;
                }
                // (2) prep work slabs: FP32-only regions bitwise; W / Aqk == RNE BF16 of the FP32 baseline.
                const size_t nslab = size_t(base.work_f.size() / QW4_GDN_WORK_FLOATS);
                bool         wok   = nslab * QW4_GDN_WORK_FLOATS == base.work_f.size();
                for (size_t s = 0u; wok && s < nslab; ++s) {
                    const float* b = base.work_f.data() + s * QW4_GDN_WORK_FLOATS;
                    const float* w = wa.work_f.data() + s * QW4_GDN_WORK_FLOATS;
                    if (std::memcmp(b + QW4_GDN_WORK_KHAT, w + QW4_GDN_WORK_KHAT,
                                    (QW4_GDN_WORK_W - QW4_GDN_WORK_KHAT) * 4u) != 0 ||
                        std::memcmp(b + QW4_GDN_WORK_GAMMA, w + QW4_GDN_WORK_GAMMA,
                                    (QW4_GDN_WORK_FLOATS - QW4_GDN_WORK_GAMMA) * 4u) != 0) {
                        wok = false;
                        break;
                    }
                    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w + QW4_GDN_WORK_W);
                    for (uint32_t i = 0u; i < 8192u; ++i) {
                        if (w16[i] != f2bf(b[QW4_GDN_WORK_W + i])) {
                            wok = false;
                            break;
                        }
                    }
                    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(w + QW4_GDN_WORK_AQK);
                    for (uint32_t i = 0u; wok && i < 4096u; ++i) {
                        if (a16[i] != f2bf(b[QW4_GDN_WORK_AQK + i])) {
                            wok = false;
                        }
                    }
                }
                if (!wok) {
                    ++bad_work;
                }
                if ((!same || !wok) && first_bad.empty()) {
                    first_bad = fmt(" (first: T=%u hk=%u hv=%u unal=%d)", tokens, c.hk, c.hv, int(unal));
                }
            }
        }
    }
    check(bad_bits == 0u, "GDN_BF16WA: out + state_out bitwise identical vs STATOR_NO_V17_GDN_BF16WA=1 over %zu cases "
                          "(T={1,63,64,65,4097}, hv/hk={1,2,4}, aligned+unaligned) diffs=%zu%s",
          cases, bad_bits, first_bad.c_str());
    check(bad_work == 0u, "GDN_BF16WA: prep khat/qhat/U/gamma bitwise equal, W/Aqk == RNE-BF16(baseline FP32) diffs=%zu",
          bad_work);
    p17_set_flag("STATOR_NO_V20_GDN_PREFILL_V2", false);
}

void p17_local_bytes() {
    uint32_t     mx = 0xFFFFFFFFu, n = 0u;
    const Status st = stator::qwen4::prefill::detail::gdn_v15_local_bytes_for_test(&mx, &n);
    check(st.ok() && mx == 0u && n >= 2u,
          "GDN v17 BF16 TC kernels (prep<WA> x2, scan<WA> x2): localSizeBytes == 0 (max=%u, kernels=%u)%s%s",
          mx, n, st.ok() ? "" : " ", st.ok() ? "" : st.message.c_str());
}

void prop_p17_gdn() {
    section("P17_gdn: v0.17.0 GDN_BF16WA bitwise parity, localSizeBytes == 0");
    const EnvSave sv_wa(kP17WaEnv);
    const EnvSave sv_bf16(stator::qwen4::prefill::kGdnBf16DisableEnv);
    const EnvSave sv_tc(stator::qwen4::prefill::kGdnChunkTcDisableEnv);
    const EnvSave sv_v02(stator::qwen4::prefill::kTcDisableEnv);
    unsetenv(stator::qwen4::prefill::kGdnBf16DisableEnv); // BF16 path must be active
    unsetenv(stator::qwen4::prefill::kGdnChunkTcDisableEnv);
    unsetenv(stator::qwen4::prefill::kTcDisableEnv);
    p17_local_bytes();
    p17_bf16wa();
}

// =================================================================================================================
// P18_qsa: v0.18 qw4_qsa_score_multi_ctrl + qw4_attn_decode_ctrl_v2 (graph `_ctrl` launchers) -- 0-bit parity vs the
// rollback kernels, G0 rows-exact R = 1..8, exact host oracle for the scores, guards, localSizeBytes == 0.
// =================================================================================================================
constexpr const char* kP18ScoreEnv = "STATOR_NO_V18_QSA_SCORE_MULTI";
constexpr const char* kP18AttnEnv  = "STATOR_NO_V18_QSA_ATTN_V2";
constexpr uint32_t    kP18Guard    = 256u; // canary bytes after every output region

Buf p18_ctrl_buf(uint32_t pos0, uint32_t rows, uint32_t sparse) {
    Qw4StepCtrl c = qw4_make_step_ctrl(pos0, rows);
    c.sparse      = sparse;
    c.accepted    = rows;
    Buf b         = make_buf(sizeof(Qw4StepCtrl));
    std::memcpy(b.h(), &c, sizeof(c));
    return b;
}

const Qw4StepCtrl* p18_dev_ctrl(const Buf& b) {
    return reinterpret_cast<const Qw4StepCtrl*>(static_cast<uintptr_t>(b.cb.dev_addr));
}

// Host launch counters of the v0.18 kernels: {score_multi, attn_v2}.
std::array<uint64_t, 2> p18_counts() {
    std::array<uint64_t, 2> c{};
    q4d::qw4_v18_launch_counts_for_test(&c[0], &c[1]);
    return c;
}

// ---- score -------------------------------------------------------------------------------------------------------
struct P18ScoreCase {
    uint32_t pos0;
    uint32_t nh;
    uint32_t extra;  // score_stride = (pos0 + 8) / 4 + extra
    uint32_t qpad;   // q row-stride padding (elements)
    uint32_t poff;   // pool byte offset (16: aligned, 2: misaligned => rollback gate)
};

// Exact host oracle of qw4_qsa_score_ctrl (same fmaf chain, ascending heads, __fadd_rn, IEEE division).
float p18_score_ref(const uint16_t* q, uint32_t qrs, uint32_t nh, const uint16_t* pool, uint32_t r, uint32_t g,
                    uint32_t pos0) {
    const uint32_t cg = (pos0 + r + 1u) / QW4_QSA_RATIO;
    if (g >= cg) {
        return -kInf;
    }
    float tot = 0.0f;
    for (uint32_t h = 0u; h < nh; ++h) {
        float dot = 0.0f;
        for (uint32_t d = 0u; d < QW4_QSA_DIM; ++d) {
            dot = std::fmaf(bf2f(q[size_t(r) * qrs + h * QW4_QSA_DIM + d]), bf2f(pool[size_t(g) * QW4_QSA_DIM + d]), dot);
        }
        tot = tot + std::fmax(dot, 0.0f);
    }
    return tot / 11.313708498984761f;
}

void p18_score() {
    static constexpr P18ScoreCase kCases[] = {
        {0u, 4u, 0u, 0u, 16u},     {3u, 4u, 1u, 0u, 16u},     {5u, 1u, 37u, 8u, 16u},   {29u, 2u, 3u, 0u, 16u},
        {127u, 4u, 0u, 0u, 16u},   {1021u, 3u, 31u, 8u, 16u}, {4093u, 4u, 0u, 0u, 16u}, {4100u, 4u, 33u, 8u, 16u},
        {8190u, 4u, 5u, 0u, 16u},  {70001u, 4u, 9u, 0u, 16u}, {517u, 4u, 2u, 0u, 2u},   {517u, 5u, 2u, 0u, 16u},
    };
    size_t cases = 0u, bad_parity = 0u, bad_rows = 0u, bad_oracle = 0u, bad_guard = 0u, bad_dense = 0u, bad_path = 0u;
    std::string first_bad;
    for (const P18ScoreCase& c : kCases) {
        const uint32_t stride = (c.pos0 + kR) / QW4_QSA_RATIO + c.extra;
        const uint32_t qrs    = c.nh * QW4_QSA_DIM + c.qpad;
        const auto     qh     = rbf16(size_t(kR) * qrs, -1.0f, 1.0f);
        const auto     ph     = rbf16(size_t(stride) * QW4_QSA_DIM, -1.0f, 1.0f);
        const Buf      q      = buf_from(qh);
        const Buf      pool   = make_buf(uint64_t(stride) * QW4_QSA_DIM * 2u + c.poff);
        std::memcpy(pool.h() + c.poff, ph.data(), ph.size() * 2u);
        const uint64_t sbytes = uint64_t(kR) * stride * 4u;
        const Buf      sc     = make_buf(sbytes + kP18Guard);

        // run(R, sparse, rollback) -> full score-buffer image (sentinel-initialised, incl. guard).
        auto run = [&](uint32_t R, uint32_t sparse, bool rollback, std::vector<uint8_t>* img) -> bool {
            const Buf ctrl = p18_ctrl_buf(c.pos0, R, sparse);
            std::memset(sc.h(), kSentinel, size_t(sc.bytes()));
            QsaScoreArgs a{};
            a.q             = q.view();
            a.pool          = pool.at(c.poff, uint64_t(stride) * QW4_QSA_DIM * 2u);
            a.scores        = sc.at(0u, sbytes);
            a.rows          = R;
            a.pos0          = c.pos0;
            a.n_heads       = c.nh;
            a.q_row_stride  = qrs;
            a.q_head_stride = QW4_QSA_DIM;
            a.score_stride  = stride;
            p17_set_flag(kP18ScoreEnv, rollback);
            const uint64_t before = p18_counts()[0];
            if (!run_ok("prop_p18_score", [&](CudaStream& cs) { return qw4_qsa_score_ctrl(cs, p18_dev_ctrl(ctrl), a); })) {
                return false;
            }
            // Path selection: the multi kernel runs iff enabled (live getenv) and eligible (nh <= 4, 16 B pool).
            const uint64_t expect = (!rollback && c.nh <= 4u && c.poff % 16u == 0u) ? 1u : 0u;
            if (p18_counts()[0] - before != expect) {
                ++bad_path;
            }
            *img = image(sc);
            return true;
        };

        std::vector<uint8_t> ref8, img_m, img_r;
        if (!run(kR, 1u, true, &ref8)) {
            return;
        }
        ++cases;
        bool ok_case = true;
        // (1) exact host oracle on the R = 8 rollback image (also pins the v0.2 kernel itself).
        const float*    r8 = reinterpret_cast<const float*>(ref8.data());
        const uint32_t  ng8 = (c.pos0 + kR) / QW4_QSA_RATIO;
        const uint16_t* pp  = ph.data();
        for (uint32_t r = 0u; r < kR && ok_case; ++r) {
            for (uint32_t g = 0u; g < ng8; ++g) {
                if (fbits(r8[size_t(r) * stride + g]) != fbits(p18_score_ref(qh.data(), qrs, c.nh, pp, r, g, c.pos0))) {
                    ++bad_oracle;
                    ok_case = false;
                    break;
                }
            }
        }
        for (uint32_t R = 1u; R <= kR; ++R) {
            if (!run(R, 1u, false, &img_m) || !run(R, 1u, true, &img_r)) {
                return;
            }
            // (2) multi == rollback: whole image (write set + bits + untouched sentinel + guard).
            if (img_m != img_r) {
                ++bad_parity;
                ok_case = false;
            }
            // (3) G0 rows-exact vs R = 8: row r < R equal on g < n_groups(R); sentinel elsewhere; rows >= R untouched.
            const uint32_t ngR = (c.pos0 + R) / QW4_QSA_RATIO;
            const float*   fm  = reinterpret_cast<const float*>(img_m.data());
            bool           rok = true;
            for (uint32_t r = 0u; r < kR && rok; ++r) {
                for (uint32_t g = 0u; g < stride; ++g) {
                    const size_t   k   = size_t(r) * stride + g;
                    const uint32_t got = fbits(fm[k]);
                    if (r < R && g < ngR) {
                        rok = got == fbits(r8[k]);
                    } else {
                        uint32_t sent = 0u;
                        std::memset(&sent, kSentinel, 4u);
                        rok = got == sent;
                    }
                    if (!rok) {
                        break;
                    }
                }
            }
            if (!rok) {
                ++bad_rows;
                ok_case = false;
            }
            if (!std::all_of(img_m.begin() + std::ptrdiff_t(sbytes), img_m.end(), [](uint8_t b) { return b == kSentinel; })) {
                ++bad_guard;
                ok_case = false;
            }
        }
        // (4) dense regime (ctrl->sparse == 0): both kernels are no-ops.
        if (!run(kR, 0u, false, &img_m) || !run(kR, 0u, true, &img_r)) {
            return;
        }
        if (img_m != sentinel_image(sc) || img_r != img_m) {
            ++bad_dense;
            ok_case = false;
        }
        if (!ok_case && first_bad.empty()) {
            first_bad = fmt(" (first: pos0=%u nh=%u stride=%u poff=%u)", c.pos0, c.nh, stride, c.poff);
        }
    }
    check(bad_parity == 0u, "qsa_score_ctrl v18 multi-row == STATOR_NO_V18_QSA_SCORE_MULTI=1 bitwise (full image) over "
                            "%zu cases x R=1..8 (pos0 0..70001, nh 1..5, partial tiles, misaligned-pool gate) diffs=%zu%s",
          cases, bad_parity, first_bad.c_str());
    check(bad_rows == 0u, "qsa_score_ctrl v18: G0 rows-exact R=1..8 vs R=8, rows >= R / cols >= n_groups(R) untouched "
                          "diffs=%zu", bad_rows);
    check(bad_oracle == 0u, "qsa_score_ctrl: R=8 scores == exact host oracle (fmaf chain, -inf causal clamp) diffs=%zu",
          bad_oracle);
    check(bad_guard == 0u && bad_dense == 0u, "qsa_score_ctrl v18: guard canaries intact (%zu), dense regime no-op (%zu)",
          bad_guard, bad_dense);
    check(bad_path == 0u, "qsa_score_ctrl v18: multi kernel launched iff enabled (live STATOR_NO_V18_QSA_SCORE_MULTI) "
                          "and eligible (nh <= 4, 16 B pool) mismatches=%zu", bad_path);
}

// ---- attention ---------------------------------------------------------------------------------------------------
struct P18AttnGeom {
    uint32_t heads;
    uint32_t hk;
    uint32_t page_tokens;
    uint32_t qpad;  // q / gate / out row-stride padding (elements, multiple of 8 keeps the vec256 / v2 gate)
    uint32_t kvoff; // k_pool / v_pool byte offset (0: aligned; 2: misaligned => scalar-kernel gate)
};

void p18_attn() {
    static constexpr P18AttnGeom kGeom[] = {
        {16u, 2u, 16u, 0u, 0u},  // Qwen4 geometry, H/Hk = 8 (v2), small pages: many page boundaries
        {8u, 2u, 256u, 8u, 0u},  // H/Hk = 4 (v2), padded strides
        {4u, 1u, 64u, 0u, 0u},   // single KV head (v2)
        {8u, 4u, 16u, 0u, 0u},   // H/Hk = 2 (v2): every CTA's head pair is exactly one KV group
        {4u, 4u, 16u, 0u, 0u},   // H/Hk = 1: v2 gate off -> vec256 both ways
        {8u, 2u, 16u, 0u, 2u},   // misaligned pools -> scalar kernel both ways
    };
    static constexpr uint32_t kPos0[] = {0u, 1u, 13u, 253u, 1020u, 4093u, 5003u};
    constexpr uint32_t        kHd     = 256u;
    constexpr uint32_t        kBudget = 64u;
    size_t cases = 0u, bad_parity = 0u, bad_rows = 0u, bad_guard = 0u, bad_nan = 0u, bad_path = 0u;
    std::string first_bad;

    for (const P18AttnGeom& gm : kGeom) {
        for (const uint32_t pos0 : kPos0) {
            for (const uint32_t sparse : {0u, 1u}) {
                const uint32_t ctx = pos0 + kR;
                if (sparse != 0u && ctx / QW4_QSA_RATIO <= kBudget) {
                    continue; // sparse regime needs more complete groups than the budget
                }
                if (gm.kvoff != 0u && pos0 > 1100u) {
                    continue; // scalar fallback: keep the runtime bounded
                }
                const uint32_t pages = (ctx + gm.page_tokens - 1u) / gm.page_tokens;
                const uint32_t qhs   = kHd;
                const uint32_t qrs   = gm.heads * kHd + gm.qpad;
                const uint64_t kvel  = uint64_t(pages) * gm.page_tokens * gm.hk * kHd;

                // Random page permutation (non-identity => page-table indirection exercised).
                std::vector<int32_t> pt(pages);
                for (uint32_t i = 0u; i < pages; ++i) {
                    pt[i] = int32_t(i);
                }
                for (uint32_t i = pages; i > 1u; --i) {
                    std::swap(pt[i - 1u], pt[g_rng.below(i)]);
                }
                const Buf  ptb = buf_from(pt);
                const auto kh  = rbf16(size_t(kvel), -1.0f, 1.0f);
                const auto vh  = rbf16(size_t(kvel), -1.0f, 1.0f);
                const Buf  kp  = make_buf(kvel * 2u + gm.kvoff);
                const Buf  vp  = make_buf(kvel * 2u + gm.kvoff);
                std::memcpy(kp.h() + gm.kvoff, kh.data(), kh.size() * 2u);
                std::memcpy(vp.h() + gm.kvoff, vh.data(), vh.size() * 2u);
                const Buf q    = buf_from(rbf16(size_t(kR) * qrs, -2.0f, 2.0f));
                const Buf gate = buf_from(rbf16(size_t(kR) * qrs, -3.0f, 3.0f));

                // Top-k selection per row: distinct complete groups < cg(t) in random order (budget-capped).
                std::vector<int32_t>  sel(size_t(kR) * kBudget, 0);
                std::vector<uint32_t> selc(kR, 0u);
                for (uint32_t r = 0u; r < kR; ++r) {
                    const uint32_t       cg = (pos0 + r + 1u) / QW4_QSA_RATIO;
                    std::vector<int32_t> all(cg);
                    for (uint32_t g = 0u; g < cg; ++g) {
                        all[g] = int32_t(g);
                    }
                    for (uint32_t i = cg; i > 1u; --i) {
                        std::swap(all[i - 1u], all[g_rng.below(i)]);
                    }
                    selc[r] = std::min(cg, kBudget - g_rng.below(4u)); // partial budgets too
                    for (uint32_t i = 0u; i < selc[r]; ++i) {
                        sel[size_t(r) * kBudget + i] = all[i];
                    }
                }
                const Buf selb  = buf_from(sel);
                const Buf selcb = buf_from(selc);

                const uint64_t obytes = uint64_t(kR) * qrs * 2u;
                const Buf      out    = make_buf(obytes + kP18Guard);

                auto run = [&](uint32_t R, bool rollback, std::vector<uint8_t>* img) -> bool {
                    const Buf ctrl = p18_ctrl_buf(pos0, R, sparse);
                    std::memset(out.h(), kSentinel, size_t(out.bytes()));
                    AttnArgs a{};
                    a.q             = q.view();
                    a.gate          = gate.view();
                    a.k_pool        = kp.at(gm.kvoff, kvel * 2u);
                    a.v_pool        = vp.at(gm.kvoff, kvel * 2u);
                    a.page_table    = ptb.view();
                    a.sel           = selb.view();
                    a.sel_count     = selcb.view();
                    a.out           = out.at(0u, obytes);
                    a.rows          = R;
                    a.pos0          = pos0;
                    a.heads         = gm.heads;
                    a.hk            = gm.hk;
                    a.head_dim      = kHd;
                    a.page_tokens   = gm.page_tokens;
                    a.q_row_stride  = qrs;
                    a.q_head_stride = qhs;
                    a.g_row_stride  = qrs;
                    a.g_head_stride = qhs;
                    a.o_row_stride  = qrs;
                    a.o_head_stride = qhs;
                    a.sparse        = sparse != 0u;
                    a.sel_stride    = kBudget;
                    p17_set_flag(kP18AttnEnv, rollback);
                    const uint64_t before = p18_counts()[1];
                    if (!run_ok("prop_p18_attn",
                                [&](CudaStream& cs) { return qw4_attn_decode_ctrl(cs, p18_dev_ctrl(ctrl), a); })) {
                        return false;
                    }
                    // Path selection: v2 runs iff enabled (live getenv) and eligible ((H / Hk) % 2 == 0, 16 B pools).
                    const bool     elig   = (gm.heads / gm.hk) % 2u == 0u && gm.kvoff == 0u;
                    const uint64_t expect = (!rollback && elig) ? 1u : 0u;
                    if (p18_counts()[1] - before != expect) {
                        ++bad_path;
                    }
                    *img = image(out);
                    return true;
                };

                std::vector<uint8_t> ref8, img_v, img_r;
                if (!run(kR, true, &ref8)) {
                    return;
                }
                ++cases;
                bool ok_case = true;
                // Sanity: every written element is finite (no NaN from an empty / mis-gathered stream).
                const uint16_t* o8 = reinterpret_cast<const uint16_t*>(ref8.data());
                for (uint32_t r = 0u; r < kR && ok_case; ++r) {
                    for (uint32_t e = 0u; e < gm.heads * kHd; ++e) {
                        if (bf_isnan(o8[size_t(r) * qrs + e]) || (o8[size_t(r) * qrs + e] & 0x7F80u) == 0x7F80u) {
                            ++bad_nan;
                            ok_case = false;
                            break;
                        }
                    }
                }
                for (uint32_t R = 1u; R <= kR; ++R) {
                    if (!run(R, false, &img_v) || !run(R, true, &img_r)) {
                        return;
                    }
                    if (img_v != img_r) { // (1) v2 == vec256 (or the shared fallback): full image incl. guard
                        ++bad_parity;
                        ok_case = false;
                    }
                    // (2) G0 rows-exact: rows r < R == R = 8 rows; rows >= R and the pad lanes never written.
                    bool rok = true;
                    for (uint32_t r = 0u; r < kR && rok; ++r) {
                        const size_t off = size_t(r) * qrs * 2u;
                        if (r < R) {
                            rok = std::memcmp(img_v.data() + off, ref8.data() + off, size_t(gm.heads) * kHd * 2u) == 0;
                        }
                        for (size_t b = (r < R ? size_t(gm.heads) * kHd * 2u : 0u); rok && b < size_t(qrs) * 2u; ++b) {
                            rok = img_v[off + b] == kSentinel;
                        }
                    }
                    if (!rok) {
                        ++bad_rows;
                        ok_case = false;
                    }
                    if (!std::all_of(img_v.begin() + std::ptrdiff_t(obytes), img_v.end(),
                                     [](uint8_t b) { return b == kSentinel; })) {
                        ++bad_guard;
                        ok_case = false;
                    }
                }
                if (!ok_case && first_bad.empty()) {
                    first_bad = fmt(" (first: H=%u Hk=%u pt=%u pos0=%u sparse=%u kvoff=%u)", gm.heads, gm.hk,
                                    gm.page_tokens, pos0, sparse, gm.kvoff);
                }
            }
        }
    }
    check(bad_parity == 0u, "attn_decode_ctrl v18 v2 == STATOR_NO_V18_QSA_ATTN_V2=1 bitwise (full image) over %zu cases "
                            "x R=1..8 (dense + top-k sparse, ctx to 5011, page 16/64/256, H/Hk 1..8, gates) diffs=%zu%s",
          cases, bad_parity, first_bad.c_str());
    check(bad_rows == 0u, "attn_decode_ctrl v18: G0 rows-exact R=1..8 vs R=8, rows >= R / pad lanes untouched diffs=%zu",
          bad_rows);
    check(bad_guard == 0u && bad_nan == 0u, "attn_decode_ctrl v18: guard canaries intact (%zu), outputs finite (%zu)",
          bad_guard, bad_nan);
    check(bad_path == 0u, "attn_decode_ctrl v18: v2 kernel launched iff enabled (live STATOR_NO_V18_QSA_ATTN_V2) and "
                          "eligible ((H/Hk) %% 2 == 0, 16 B pools) mismatches=%zu", bad_path);
}

void p18_local_bytes() {
    uint32_t          lb[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t          nr[2] = {0u, 0u};
    uint32_t          n     = 0u;
    const cudaError_t e     = q4d::qw4_v18_func_attrs_for_test(lb, nr, 2u, &n);
    check(e == cudaSuccess && n == 2u && lb[0] == 0u && lb[1] == 0u,
          "v18 kernels localSizeBytes == 0: qw4_qsa_score_multi_ctrl=%u (regs %u), qw4_attn_decode_ctrl_v2=%u (regs %u)%s%s",
          lb[0], nr[0], lb[1], nr[1], e == cudaSuccess ? "" : " ", e == cudaSuccess ? "" : cudaGetErrorString(e));
}

void prop_p18_qsa() {
    section("P18_qsa: v0.18 QSA score multi-row + attention v2 (bitwise vs rollback, rows-exact, localSizeBytes == 0)");
    const EnvSave sv_score(kP18ScoreEnv);
    const EnvSave sv_attn(kP18AttnEnv);
    p18_local_bytes();
    p18_score();
    p18_attn();
}

// =================================================================================================================
// P20_hc_epi: v0.20.0 HC_EPI_V2 prefill kernels (qw4_bf16_to_fp8_row_v20, qw4_hc_norm_quant_inj_v20,
// qw4_fp8row_epilogue_bf16_v20 incl. the y-less hc_fuse epilogue) -- full-image 0-bit parity vs
// STATOR_NO_V20_HC_EPI_V2=1 (switched live, no restart), path selection via launch counters, Prompt sc.y
// independence (poisoned y, discarded y), edge values (+-0, subnormals, FP8 / BF16 max, +-Inf, NaN), misaligned /
// non-multiple widths, localSizeBytes == 0 && numRegs <= 128 on every v0.20 kernel.
// =================================================================================================================
namespace f8r = stator::qwen4::fp8row;

constexpr uint32_t kP20Guard  = 256u;    // sentinel canary bytes after every output region
constexpr uint16_t kP20Poison = 0x7FFFu; // BF16 NaN pre-filling the discarded y

// Finite BF16 edge codes: +-0, +-min / +-max subnormal, 448 (E4M3 max), -464, 1.0, +-BF16 max.
constexpr uint16_t kP20Finite[] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007Fu, 0x807Fu,
                                   0x43E0u, 0xC3E8u, 0x3F80u, 0x7F7Fu, 0xFF7Fu};
// Non-finite BF16 codes: +-Inf and NaNs (quiet, all-ones payload, negative, minimal payload).
constexpr uint16_t kP20NonFinite[] = {0x7F80u, 0xFF80u, 0x7FC0u, 0x7FFFu, 0xFFC1u, 0x7F81u};

template <size_t N>
uint16_t p20_pick(const uint16_t (&codes)[N]) {
    return codes[g_rng.below(uint32_t(N))];
}

// {epilogue v20, norm-quant-inj v20, quantizer v20, hc_mix epilogue v20} host launch counters.
using P20Counts = std::array<uint64_t, 4>;

P20Counts p20_counts() {
    P20Counts c{};
    f8r::fp8row_v20_launch_counts_for_test(&c[0], &c[1], &c[2], &c[3]);
    return c;
}

// Row-structured edge injection into the first `len` columns of every row of a BF16 [rows, stride] matrix:
//   r % 8 == 1: all +-0             r % 8 == 2: all +-subnormal         r % 8 == 3 / 7: ~1/16 finite edge codes
//   r % 8 == 5: one +-Inf / NaN (nonfinite only)                          r % 8 == 6: one BF16 max
void p20_edge_rows(std::vector<uint16_t>& v, uint32_t rows, uint32_t len, uint32_t stride, bool nonfinite) {
    for (uint32_t r = 0u; r < rows; ++r) {
        uint16_t* p = v.data() + size_t(r) * stride;
        switch (r % 8u) {
        case 1u:
            for (uint32_t c = 0u; c < len; ++c) {
                p[c] = uint16_t(g_rng.below(2u) != 0u ? 0x8000u : 0x0000u);
            }
            break;
        case 2u:
            for (uint32_t c = 0u; c < len; ++c) {
                p[c] = uint16_t((g_rng.below(2u) << 15) | (1u + g_rng.below(0x7Fu)));
            }
            break;
        case 3u:
        case 7u:
            for (uint32_t c = 0u; c < len; ++c) {
                if (g_rng.below(16u) == 0u) {
                    p[c] = p20_pick(kP20Finite);
                }
            }
            break;
        case 5u:
            if (nonfinite) {
                p[g_rng.below(len)] = p20_pick(kP20NonFinite);
            }
            break;
        case 6u:
            p[g_rng.below(len)] = uint16_t(g_rng.below(2u) != 0u ? 0x7F7Fu : 0xFF7Fu);
            break;
        default:
            break;
        }
    }
}

bool p20_all_sentinel(const std::vector<uint8_t>& img, size_t from) {
    return std::all_of(img.begin() + std::ptrdiff_t(from), img.end(), [](uint8_t b) { return b == kSentinel; });
}

// ---- live toggle ---------------------------------------------------------------------------------------------------
void p20_toggle() {
    struct T {
        const char* v;
        bool        enabled;
    };
    static constexpr T kT[] = {{nullptr, true}, {"1", false},  {"0", true},   {"", true},
                               {"true", false}, {"00", true},  {"yes", false}, {nullptr, true}};
    size_t bad = 0u;
    for (const T& t : kT) {
        if (t.v == nullptr) {
            unsetenv(f8r::kHcEpiV2DisableEnv);
        } else {
            setenv(f8r::kHcEpiV2DisableEnv, t.v, 1);
        }
        if (f8r::hc_epi_v2_enabled() != t.enabled) {
            ++bad;
        }
    }
    check(bad == 0u, "STATOR_NO_V20_HC_EPI_V2 re-read live (unset/1/0/\"\"/true/00/yes/unset: set && v[0] != 0 && "
                     "v[0] != '0' disables) mismatches=%zu", bad);
}

// ---- cudaFuncGetAttributes -------------------------------------------------------------------------------------
void p20_attrs() {
    constexpr uint32_t kCap = 16u;
    uint32_t           lb[kCap], nr[kCap];
    std::fill(lb, lb + kCap, 0xFFFFFFFFu);
    std::fill(nr, nr + kCap, 0xFFFFFFFFu);
    uint32_t     n  = 0u;
    const Status st = f8r::fp8row_v20_func_attrs_for_test(lb, nr, kCap, &n);
    // Per-kernel register caps = the launch-bounds occupancy targets (probe order: [0] epilogue_bf16_v20 (128, 6),
    // [1..4] hc_norm_quant_inj_v20 (256, 3), [5..7] bf16_to_fp8_row_v20 (256, 5), [8..9] hc_mix_v20 (128, 6)).
    static constexpr uint32_t kRegCap[] = {80u, 80u, 80u, 80u, 80u, 48u, 48u, 48u, 80u, 80u};
    constexpr uint32_t        kExpect   = uint32_t(std::size(kRegCap));
    uint32_t                  mx_l = 0u, bad = 0u;
    std::string               regs;
    for (uint32_t i = 0u; i < std::min(n, kCap); ++i) {
        mx_l = std::max(mx_l, lb[i]);
        const uint32_t cap = i < kExpect ? kRegCap[i] : 0u;
        bad += (lb[i] != 0u || nr[i] == 0u || nr[i] > cap || nr[i] > 128u) ? 1u : 0u;
        regs += fmt("%s%u/%u", i == 0u ? "" : " ", nr[i], cap);
    }
    check(st.ok() && n == kExpect && bad == 0u,
          "v20 kernels (epilogue_bf16_v20, hc_norm_quant_inj_v20 x4, bf16_to_fp8_row_v20 x3, hc_mix_v20 x2 = %u): "
          "localSizeBytes == 0 (max %u) && numRegs <= launch-bounds cap (regs/cap: %s), violations=%u%s%s",
          n, mx_l, regs.c_str(), bad, st.ok() ? "" : " ", st.ok() ? "" : st.message.c_str());
}

// ---- quantize_bf16_to_fp8_row ------------------------------------------------------------------------------------
struct P20QuantLay {
    uint32_t xpad; // x_stride = k + xpad (elements)
    uint32_t xoff; // x byte offset (2 => misaligned rows => non-reg rollback kernel both ways)
    uint32_t qoff; // x_fp8 byte offset (1 => byte stores, 4 => 4B-aligned byte stores, 8 => 8B stores)
};

void p20_quant() {
    static constexpr uint32_t    kRows[] = {8u, 16u, 17u, 31u, 64u, 129u, 256u};
    // kG boundaries: 1024 | 1032 (kG 1 -> 2), 2048 | 2056 (2 -> 4), 4096 | 4104 (v20 -> _reg).
    static constexpr uint32_t    kK[]    = {8u,    64u,   136u,  256u, 1024u, 1032u, 2048u, 2056u, 4096u,
                                            4104u, 6144u, 8192u, 17u,  63u,   255u,  2051u, 8200u};
    static constexpr P20QuantLay kLay[]  = {{0u, 0u, 0u}, {8u, 0u, 8u}, {3u, 0u, 1u}, {0u, 2u, 4u}, {16u, 0u, 1u}};
    size_t      cases = 0u, v20_cases = 0u, bad_bits = 0u, bad_path = 0u, bad_written = 0u;
    std::string first_bad;
    for (const uint32_t rows : kRows) {
        for (const uint32_t k : kK) {
            for (const P20QuantLay& lay : kLay) {
                const uint32_t xs = k + lay.xpad;
                auto           xh = rbf16(size_t(rows) * xs, -3.0f, 3.0f);
                p20_edge_rows(xh, rows, k, xs, true);
                const uint64_t xbytes = uint64_t(rows) * xs * 2u;
                const uint64_t qbytes = uint64_t(rows) * k;
                const Buf      bx     = make_buf(xbytes + lay.xoff);
                std::memcpy(bx.h() + lay.xoff, xh.data(), xh.size() * 2u);
                const Buf bq = make_buf(qbytes + lay.qoff + kP20Guard);
                const Buf bs = make_buf(uint64_t(rows) * 4u + kP20Guard);

                auto run = [&](bool rollback, std::vector<uint8_t>* iq, std::vector<uint8_t>* is,
                               uint64_t* launched) -> bool {
                    std::memset(bq.h(), kSentinel, size_t(bq.bytes()));
                    std::memset(bs.h(), kSentinel, size_t(bs.bytes()));
                    p17_set_flag(f8r::kHcEpiV2DisableEnv, rollback);
                    const uint64_t before = p20_counts()[2];
                    if (!run_ok("prop_p20_quant", [&](CudaStream& cs) {
                            return f8r::quantize_bf16_to_fp8_row(cs, bx.at(lay.xoff, xbytes), bq.at(lay.qoff, qbytes),
                                                                 bs.at(0u, uint64_t(rows) * 4u), rows, k, xs);
                        })) {
                        return false;
                    }
                    *launched = p20_counts()[2] - before;
                    *iq       = image(bq);
                    *is       = image(bs);
                    return true;
                };
                std::vector<uint8_t> q0, s0, q1, s1;
                uint64_t             l0 = 0u, l1 = 0u;
                if (!run(true, &q0, &s0, &l0) || !run(false, &q1, &s1, &l1)) {
                    return;
                }
                ++cases;
                // v20 iff rows >= 16, 16B rows (x 16B aligned, x_stride % 8 == 0), k % 8 == 0, k <= 4096 (larger k
                // stays on qw4_bf16_to_fp8_row_reg).
                const bool elig = rows >= 16u && (k % 8u) == 0u && k <= 4096u && (lay.xoff % 16u) == 0u &&
                                  (xs % 8u) == 0u;
                v20_cases += elig ? 1u : 0u;
                if (l0 != 0u || l1 != (elig ? 1u : 0u)) {
                    ++bad_path;
                }
                // Row 0 is plain random data: its scale must have been written (not the sentinel).
                if (p20_all_sentinel(std::vector<uint8_t>(s0.begin(), s0.begin() + 4), 0u)) {
                    ++bad_written;
                }
                const bool same = q0 == q1 && s0 == s1 && p20_all_sentinel(q1, size_t(qbytes) + lay.qoff) &&
                                  p20_all_sentinel(s1, size_t(rows) * 4u);
                if (!same) {
                    ++bad_bits;
                    if (first_bad.empty()) {
                        first_bad = fmt(" (first: rows=%u k=%u xpad=%u xoff=%u qoff=%u)", rows, k, lay.xpad, lay.xoff,
                                        lay.qoff);
                    }
                }
            }
        }
    }
    check(bad_bits == 0u && bad_written == 0u,
          "bf16_to_fp8_row_v20 == STATOR_NO_V20_HC_EPI_V2=1 bitwise (x_fp8 + x_scale full images incl. guards) over "
          "%zu cases (rows 8..256, k 8..8200 incl. 17/63/255/2051, padded / odd strides, misaligned x / x_fp8, "
          "+-0 / subnormal / FP8 & BF16 max / +-Inf / NaN rows) diffs=%zu unwritten=%zu%s",
          cases, bad_bits, bad_written, first_bad.c_str());
    check(bad_path == 0u && v20_cases > 0u,
          "bf16_to_fp8_row_v20 launched iff enabled (live) and eligible (rows >= 16, 16B rows, k %% 8 == 0, k <= 4096): "
          "%zu eligible cases, mismatches=%zu", v20_cases, bad_path);
}

// ---- hc_norm_quant_inj -----------------------------------------------------------------------------------------
void p20_hnq() {
    constexpr uint32_t        D = 2048u, HC = 4u, W = HC * D;
    static constexpr uint32_t kRows[] = {16u, 31u, 32u, 33u, 64u, 129u, 256u};
    auto                      wnh     = rbf16(W, -0.5f, 0.5f);
    wnh[0] = 0xBF80u; // -1 => (1 + w) = +0
    wnh[1] = 0x8000u; // -0
    wnh[5] = 0x0001u; // subnormal
    const Buf bwn = buf_from(wnh);
    const Buf bwi = buf_from(rbf16(size_t(HC) * W, -0.25f, 0.25f));
    size_t      cases = 0u, bad_bits = 0u, bad_path = 0u, bad_handled = 0u;
    std::string first_bad;
    for (const uint32_t rows : kRows) {
        auto xh = rbf16(size_t(rows) * W, -2.0f, 2.0f);
        p20_edge_rows(xh, rows, W, W, true);
        const Buf      bx     = buf_from(xh);
        const uint64_t nbytes = uint64_t(rows) * W * 2u;
        const Buf      bn     = make_buf(nbytes + kP20Guard);
        const Buf      brs    = make_buf(uint64_t(rows) * HC * 4u + kP20Guard);
        const Buf      bq     = make_buf(uint64_t(rows) * W + kP20Guard);
        const Buf      bs     = make_buf(uint64_t(rows) * 4u + kP20Guard);
        const Buf      bi     = make_buf(uint64_t(rows) * HC * 2u + kP20Guard);
        for (const bool has_inj : {false, true}) {
            for (const bool drop : {false, true}) {
                struct Img {
                    std::vector<uint8_t> n, rs, q, s, i;
                    bool                 handled  = false;
                    uint64_t             launched = 0u;
                };
                auto run = [&](bool rollback, Img* im) -> bool {
                    for (const Buf* b : {&bn, &brs, &bq, &bs, &bi}) {
                        std::memset(b->h(), kSentinel, size_t(b->bytes()));
                    }
                    p17_set_flag(f8r::kHcEpiV2DisableEnv, rollback);
                    const uint64_t before = p20_counts()[1];
                    if (!run_ok("prop_p20_hnq", [&](CudaStream& cs) {
                            f8r::HcNormQuantInjArgs a{};
                            a.x           = bx.view();
                            a.w_norm      = bwn.view();
                            a.w_inj       = bwi.view();
                            a.normed      = bn.at(0u, nbytes);
                            a.x_fp8       = bq.at(0u, uint64_t(rows) * W);
                            a.x_scale     = bs.at(0u, uint64_t(rows) * 4u);
                            a.inj_raw     = bi.at(0u, uint64_t(rows) * HC * 2u);
                            a.rows        = rows;
                            a.d_model     = D;
                            a.hc_count    = HC;
                            a.eps         = 1e-6f;
                            a.has_inj     = has_inj;
                            a.drop_normed = drop;
                            a.rs          = brs.at(0u, uint64_t(rows) * HC * 4u);
                            Status he;
                            im->handled = f8r::hc_norm_quant_inj(cs, a, &he);
                            return he;
                        })) {
                        return false;
                    }
                    im->launched = p20_counts()[1] - before;
                    im->n        = image(bn);
                    im->rs       = image(brs);
                    im->q        = image(bq);
                    im->s        = image(bs);
                    im->i        = image(bi);
                    return true;
                };
                Img a0, a1;
                if (!run(true, &a0) || !run(false, &a1)) {
                    return;
                }
                ++cases;
                const bool expect = rows >= 32u; // hc_norm_quant_inj declines rows < 32 (both ways)
                if (a0.handled != expect || a1.handled != expect ||
                    (expect && p20_all_sentinel(std::vector<uint8_t>(a0.s.begin(), a0.s.begin() + 4), 0u))) {
                    ++bad_handled;
                }
                if (a0.launched != 0u || a1.launched != (expect ? 1u : 0u)) {
                    ++bad_path;
                }
                const bool same = a0.n == a1.n && a0.rs == a1.rs && a0.q == a1.q && a0.s == a1.s && a0.i == a1.i &&
                                  p20_all_sentinel(a1.n, size_t(nbytes)) &&
                                  p20_all_sentinel(a1.q, size_t(rows) * W) && p20_all_sentinel(a1.s, size_t(rows) * 4u);
                if (!same) {
                    ++bad_bits;
                    if (first_bad.empty()) {
                        first_bad = fmt(" (first: rows=%u has_inj=%d drop=%d)", rows, int(has_inj), int(drop));
                    }
                }
            }
        }
    }
    check(bad_bits == 0u,
          "hc_norm_quant_inj_v20 == STATOR_NO_V20_HC_EPI_V2=1 bitwise (normed | rs, x_fp8, x_scale, inj_raw full "
          "images) over %zu cases (rows 16..256, has_inj x drop_normed, +-0 / subnormal / BF16 max / +-Inf / NaN rows, "
          "w_norm = -1 / -0 / subnormal) diffs=%zu%s",
          cases, bad_bits, first_bad.c_str());
    check(bad_handled == 0u && bad_path == 0u,
          "hc_norm_quant_inj_v20: handled iff rows >= 32 both ways, v20 launched iff enabled (live) "
          "handled-mismatches=%zu path-mismatches=%zu", bad_handled, bad_path);
}

// ---- fp8row_gemm_mma epilogue (BF16 raw path, Path B) -------------------------------------------------------------
struct P20GemmGeom {
    uint32_t n;
    uint32_t k;
    bool     hc;   // hc_fuse (HC = 4 HcWrite)
    uint32_t ypad; // y_stride = n + ypad
};

void p20_gemm() {
    constexpr uint32_t           HC      = 4u;
    static constexpr P20GemmGeom kGeom[] = {
        {2048u, 4096u, true, 0u},  // Qwen4 attention o_proj (Hq * hd -> D) + HcWrite
        {2048u, 2048u, true, 8u},  // HcWrite, padded y stride
        {2064u, 256u, true, 0u},   // HcWrite, partial 2048-col CTA span
        {4096u, 2048u, false, 0u}, // projection without HcWrite
        {6144u, 2048u, false, 8u}, // wide projection, padded y stride
        {2064u, 256u, false, 0u},  // partial CTA span
        {2056u, 2048u, true, 0u},  // n % 16 != 0 => declined both ways, nothing written
    };
    static constexpr uint32_t kRows[] = {16u, 17u, 31u, 32u, 64u, 129u, 256u};
    size_t      cases = 0u, bad_bits = 0u, bad_indep = 0u, bad_path = 0u, bad_handled = 0u, bad_elide = 0u;
    size_t      v20_epi = 0u;
    std::string first_bad;
    for (const P20GemmGeom& g : kGeom) {
        for (const uint32_t rows : kRows) {
            const uint32_t n = g.n, k = g.k, ys = n + g.ypad;
            const bool     expect_handled = (n % 16u) == 0u && (k % 16u) == 0u;
            auto           xh             = rbf16(size_t(rows) * k, -1.0f, 1.0f);
            p20_edge_rows(xh, rows, k, k, false);
            const Buf bx  = buf_from(xh);
            const Buf bw  = buf_from(re4m3(size_t(n) * k));
            auto      rsh = rf32(n, 0.01f, 0.25f);
            rsh[0]        = 0.0f;
            rsh[3]        = 1.0e-40f; // subnormal row_scale (non-ftz mul.rn keeps it)
            rsh[9]        = 3.0e4f;
            const Buf      brs   = buf_from(rsh);
            const uint64_t hcn   = uint64_t(HC) * n;
            auto           hch   = rbf16(size_t(rows) * hcn, -4.0f, 4.0f);
            p20_edge_rows(hch, rows, uint32_t(hcn), uint32_t(hcn), true);
            auto injh = rbf16(size_t(rows) * HC, -1.0f, 1.0f);
            injh[0]   = 0x8000u; // -0
            injh[1]   = 0x0000u; // +0
            injh[6]   = 0x4780u; // 65536
            const Buf      binj   = buf_from(injh);
            const uint64_t hbytes = uint64_t(rows) * hcn * 2u;
            const Buf      bhc    = make_buf(hbytes + kP20Guard);
            const uint64_t ybytes = uint64_t(rows) * ys * 2u;
            const Buf      by     = make_buf(ybytes + kP20Guard);
            const Buf      bxq    = make_buf(uint64_t(rows) * k + kP20Guard);
            const Buf      bxs    = make_buf(uint64_t(rows) * 4u + kP20Guard);
            const Buf      braw   = make_buf(uint64_t(rows) * n * 4u);

            struct Img {
                std::vector<uint8_t> y, hc, xq, xs;
                bool                 handled = false;
                P20Counts            d{};
            };
            auto run = [&](bool rollback, bool y_discard, bool poison_y, Img* im) -> bool {
                std::memset(by.h(), kSentinel, size_t(by.bytes()));
                if (poison_y) {
                    uint16_t* yp = by.as<uint16_t>();
                    for (uint64_t i = 0u; i < ybytes / 2u; ++i) {
                        yp[i] = kP20Poison;
                    }
                }
                std::memset(bhc.h(), kSentinel, size_t(bhc.bytes()));
                std::memcpy(bhc.h(), hch.data(), size_t(hbytes));
                std::memset(bxq.h(), kSentinel, size_t(bxq.bytes()));
                std::memset(bxs.h(), kSentinel, size_t(bxs.bytes()));
                p17_set_flag(f8r::kHcEpiV2DisableEnv, rollback);
                const P20Counts before = p20_counts();
                if (!run_ok("prop_p20_gemm", [&](CudaStream& cs) {
                        f8r::Fp8RowGemvArgs a{};
                        a.x         = bx.view();
                        a.w         = bw.view();
                        a.row_scale = brs.view();
                        a.y         = by.at(0u, ybytes);
                        a.x_fp8     = bxq.at(0u, uint64_t(rows) * k);
                        a.x_scale   = bxs.at(0u, uint64_t(rows) * 4u);
                        a.raw_f32   = braw.view();
                        a.rows      = rows;
                        a.n         = n;
                        a.k         = k;
                        a.y_stride  = ys;
                        if (g.hc) {
                            a.hc_fuse  = true;
                            a.hc_x     = bhc.at(0u, hbytes);
                            a.hc_inj   = binj.view();
                            a.hc_count = HC;
                        }
                        a.y_discard = y_discard; // ignored unless hc_fuse && v20 && BF16 raw V2 epilogue
                        Status pe;
                        im->handled = f8r::fp8row_gemm_mma(cs, a, &pe);
                        return pe;
                    })) {
                    return false;
                }
                const P20Counts after = p20_counts();
                for (size_t i = 0u; i < after.size(); ++i) {
                    im->d[i] = after[i] - before[i];
                }
                im->y  = image(by);
                im->hc = image(bhc);
                im->xq = image(bxq);
                im->xs = image(bxs);
                return true;
            };

            Img ia, ib, ic;
            // A: rollback (v0.19 kernels; y_discard must be ignored => y written). B: v20, y kept. C: v20, y discarded
            // and pre-poisoned with BF16 NaN (Prompt sc.y): hc_x must not depend on y's prior contents.
            if (!run(true, true, false, &ia) || !run(false, false, false, &ib) || !run(false, true, true, &ic)) {
                return;
            }
            ++cases;
            bool ok_case = true;
            if (ia.handled != expect_handled || ib.handled != expect_handled || ic.handled != expect_handled) {
                ++bad_handled;
                ok_case = false;
            }
            const bool     raw_v2  = expect_handled && rows >= 32u; // raw-BF16 path (Path B) + vec8 V2 epilogue
            const uint64_t e_quant = expect_handled ? 1u : 0u;      // every kGeom k is <= 4096
            // epilogue_bf16_v20 only replaces V2<4> for hc_fuse + y_discard (run C); y-kept (B) / no-HcWrite stay on V2.
            const uint64_t e_epi_c = (g.hc && raw_v2) ? 1u : 0u;
            v20_epi += e_epi_c;
            if (ia.d != P20Counts{} || ib.d != P20Counts{0u, 0u, e_quant, 0u} ||
                ic.d != P20Counts{e_epi_c, 0u, e_quant, 0u}) {
                ++bad_path;
                ok_case = false;
            }
            // (1) v20 (y kept) == rollback: y, hc_x, x_fp8, x_scale full images (incl. guards / untouched pads).
            if (ia.y != ib.y || ia.hc != ib.hc || ia.xq != ib.xq || ia.xs != ib.xs) {
                ++bad_bits;
                ok_case = false;
            }
            // (2) sc.y independence: discarded + poisoned y => hc_x / x_fp8 / x_scale still == rollback, y guard intact,
            //     and without hc_fuse y_discard is ignored (every row's n columns == rollback, pads keep the poison).
            bool indep = ia.hc == ic.hc && ia.xq == ic.xq && ia.xs == ic.xs && p20_all_sentinel(ic.y, size_t(ybytes));
            if (!g.hc) {
                for (uint32_t r = 0u; r < rows && indep; ++r) {
                    const size_t o = size_t(r) * ys * 2u;
                    indep          = std::memcmp(ic.y.data() + o, ia.y.data() + o, size_t(n) * 2u) == 0;
                    for (uint32_t c = n; c < ys && indep; ++c) {
                        uint16_t v = 0u;
                        std::memcpy(&v, ic.y.data() + o + size_t(c) * 2u, 2u);
                        indep = v == kP20Poison;
                    }
                }
            }
            if (!indep) {
                ++bad_indep;
                ok_case = false;
            }
            // (3) the y store really is elided on the v20 hc_fuse path (y keeps the in-place raw D, != scaled y).
            if (g.hc && raw_v2 && ic.y == ia.y) {
                ++bad_elide;
                ok_case = false;
            }
            if (!ok_case && first_bad.empty()) {
                first_bad = fmt(" (first: n=%u k=%u hc=%d ypad=%u rows=%u)", n, k, int(g.hc), g.ypad, rows);
            }
        }
    }
    check(bad_bits == 0u && bad_handled == 0u,
          "fp8row_gemm_mma v20 (quant_v20 + epilogue_bf16_v20) == STATOR_NO_V20_HC_EPI_V2=1 bitwise: y, hc_x, x_fp8, "
          "x_scale full images over %zu cases (rows 16..256, n 2048/2064/4096/6144, HcWrite +-Inf/NaN/subnormal hc_x, "
          "+-0 inj, padded y, n %% 16 != 0 declined) diffs=%zu handled-mismatches=%zu%s",
          cases, bad_bits, bad_handled, first_bad.c_str());
    check(bad_indep == 0u && bad_elide == 0u,
          "Prompt sc.y independence: hc_fuse + y_discard + NaN-poisoned y => hc_x / x_fp8 / x_scale == rollback, y guard "
          "intact, y_discard ignored without hc_fuse, y store elided on the v20 path: indep-diffs=%zu elide-misses=%zu",
          bad_indep, bad_elide);
    check(bad_path == 0u && v20_epi > 0u,
          "fp8row_gemm_mma v20 path selection (live toggle; epilogue_v20 iff hc_fuse + y_discard on the rows >= 32 "
          "raw-BF16 V2<4> path, quant_v20 iff handled; rollback launches none): %zu v20-epilogue cases, mismatches=%zu",
          v20_epi, bad_path);
}

// ---- fp8row_gemm_mma hw.up + hc_mix epilogue (hc_mix_fuse, HC = 4) -------------------------------------------------
void p20_mix() {
    constexpr uint32_t        HC = 4u, Rk = 256u;
    static constexpr uint32_t kD[]    = {2048u, 1032u}; // Qwen4 D; 129 col-vectors => partial 128-thread CTA
    static constexpr uint32_t kRows[] = {16u, 31u, 32u, 33u, 64u, 129u, 256u};
    size_t      cases = 0u, bad_bits = 0u, bad_path = 0u, bad_handled = 0u, v20_cases = 0u;
    std::string first_bad;
    for (const uint32_t D : kD) {
        const uint32_t W   = HC * D;
        const Buf      bw  = buf_from(re4m3(size_t(W) * Rk));
        auto           rsh = rf32(W, 0.01f, 0.25f);
        rsh[0]             = 0.0f;
        rsh[3]             = 1.0e-40f;
        rsh[9]             = 3.0e4f;
        const Buf brs      = buf_from(rsh);
        auto      wnh      = rbf16(W, -0.5f, 0.5f);
        wnh[0]             = 0xBF80u; // -1 => (1 + w) = +0
        wnh[2]             = 0x8000u;
        const Buf bwn      = buf_from(wnh);
        for (const uint32_t rows : kRows) {
            auto ah = rbf16(size_t(rows) * Rk, -1.0f, 1.0f);
            p20_edge_rows(ah, rows, Rk, Rk, false);
            const Buf bha = buf_from(ah);
            auto      xh  = rbf16(size_t(rows) * W, -2.0f, 2.0f);
            p20_edge_rows(xh, rows, W, W, true);
            const Buf bhx  = buf_from(xh);
            const Buf bnrm = buf_from(xh); // the kFromRs = false variant reads it as `normed`
            auto      rh   = rf32(size_t(rows) * HC, 0.05f, 4.0f);
            rh[1]          = 0.0f;
            rh[2]          = kInf;
            const Buf      bhr    = buf_from(rh);
            const uint64_t obytes = uint64_t(rows) * D * 2u;
            const Buf      bo     = make_buf(obytes + kP20Guard);
            const Buf      bxq    = make_buf(uint64_t(rows) * Rk + kP20Guard);
            const Buf      bxs    = make_buf(uint64_t(rows) * 4u + kP20Guard);
            const Buf      braw   = make_buf(uint64_t(rows) * W * 4u);
            for (const bool from_rs : {true, false}) {
                struct Img {
                    std::vector<uint8_t> o, xq, xs;
                    bool                 handled = false;
                    P20Counts            d{};
                };
                auto run = [&](bool rollback, Img* im) -> bool {
                    for (const Buf* b : {&bo, &bxq, &bxs}) {
                        std::memset(b->h(), kSentinel, size_t(b->bytes()));
                    }
                    p17_set_flag(f8r::kHcEpiV2DisableEnv, rollback);
                    const P20Counts before = p20_counts();
                    if (!run_ok("prop_p20_mix", [&](CudaStream& cs) {
                            f8r::Fp8RowGemvArgs a{};
                            a.x              = bha.view();
                            a.w              = bw.view();
                            a.row_scale      = brs.view();
                            a.x_fp8          = bxq.at(0u, uint64_t(rows) * Rk);
                            a.x_scale        = bxs.at(0u, uint64_t(rows) * 4u);
                            a.raw_f32        = braw.view();
                            a.rows           = rows;
                            a.n              = W;
                            a.k              = Rk;
                            a.hc_mix_fuse    = true;
                            a.hc_mix_normed  = bnrm.view();
                            a.hc_mix_out     = bo.at(0u, obytes);
                            a.hc_mix_d_model = D;
                            a.hc_mix_count   = HC;
                            if (from_rs) {
                                a.hc_mix_from_rs = true;
                                a.hc_mix_x       = bhx.view();
                                a.hc_mix_rs      = bhr.view();
                                a.hc_mix_w_norm  = bwn.view();
                            }
                            Status pe;
                            im->handled = f8r::fp8row_gemm_mma(cs, a, &pe);
                            return pe;
                        })) {
                        return false;
                    }
                    const P20Counts after = p20_counts();
                    for (size_t i = 0u; i < after.size(); ++i) {
                        im->d[i] = after[i] - before[i];
                    }
                    im->o  = image(bo);
                    im->xq = image(bxq);
                    im->xs = image(bxs);
                    return true;
                };
                Img i0, i1;
                if (!run(true, &i0) || !run(false, &i1)) {
                    return;
                }
                ++cases;
                const bool expect = rows >= 32u; // hc_mix_fuse needs the raw-BF16 path (rows >= 32)
                v20_cases += expect ? 1u : 0u;
                if (i0.handled != expect || i1.handled != expect ||
                    (expect && p20_all_sentinel(std::vector<uint8_t>(i0.o.begin(), i0.o.begin() + 2), 0u))) {
                    ++bad_handled;
                }
                const P20Counts e1{0u, 0u, expect ? 1u : 0u, expect ? 1u : 0u};
                if (i0.d != P20Counts{} || i1.d != e1) {
                    ++bad_path;
                }
                if (i0.o != i1.o || i0.xq != i1.xq || i0.xs != i1.xs || !p20_all_sentinel(i1.o, size_t(obytes))) {
                    ++bad_bits;
                    if (first_bad.empty()) {
                        first_bad = fmt(" (first: D=%u rows=%u from_rs=%d)", D, rows, int(from_rs));
                    }
                }
            }
        }
    }
    check(bad_bits == 0u,
          "hc_mix_v20 (hw.up + hc_mix epilogue) == STATOR_NO_V20_HC_EPI_V2=1 bitwise (x_in out, x_fp8, x_scale full "
          "images) over %zu cases (D 2048 / 1032, rows 16..256, from_rs + normed, +-Inf/NaN/subnormal x, rs 0 / Inf, "
          "w_norm -1 / -0, row_scale 0 / subnormal) diffs=%zu%s",
          cases, bad_bits, first_bad.c_str());
    check(bad_handled == 0u && bad_path == 0u && v20_cases > 0u,
          "hc_mix_v20: handled iff rows >= 32 both ways, v20 launched iff enabled (live), rollback launches none: "
          "handled-mismatches=%zu path-mismatches=%zu", bad_handled, bad_path);
}

void prop_p20_hc_epi() {
    section("P20_hc_epi: v0.20 HC_EPI_V2 prefill quant / norm-quant-inj / FP8 epilogue (0-bit vs rollback, live "
            "toggle, sc.y independence, localSizeBytes == 0, numRegs <= 128)");
    const EnvSave sv_v20(f8r::kHcEpiV2DisableEnv);
    const EnvSave sv_tc(f8r::kTcDisableEnv);
    const EnvSave sv_hcf(f8r::kHcFuseDisableEnv);
    const EnvSave sv_ov(f8r::kOuterVecDisableEnv);
    const EnvSave sv_at(f8r::kFp8AutotuneDisableEnv);
    const EnvSave sv_rb("STATOR_NO_V14_FP8_RAW_BF16");
    const EnvSave sv_e2("STATOR_NO_V19_FP8_EPILOGUE_V2");
    const EnvSave sv_qr("STATOR_NO_V13_FP8_QUANT_REG");
    unsetenv(f8r::kTcDisableEnv);
    unsetenv(f8r::kHcFuseDisableEnv);
    unsetenv("STATOR_NO_V14_FP8_RAW_BF16");
    unsetenv("STATOR_NO_V19_FP8_EPILOGUE_V2");
    unsetenv("STATOR_NO_V13_FP8_QUANT_REG");
    setenv(f8r::kOuterVecDisableEnv, "1", 1);    // force the raw-BF16 Path B (the v20 epilogue's home)
    setenv(f8r::kFp8AutotuneDisableEnv, "1", 1); // deterministic heuristic cuBLASLt algo across runs
    p20_toggle();
    p20_attrs();
    p20_quant();
    p20_hnq();
    p20_gemm();
    p20_mix();
}

// =================================================================================================================
// P21_gdn_fuse: v0.21 GDN recurrent/norm + prefill GDN norm/FP8-quant
// =================================================================================================================
// IEEE-strict reference FP8 E4M3 row quantizer (matches qw4_gdn_rmsnorm_gated_fp8_v21's exact IEEE scale + PTX
// cvt.rn.satfinite.e4m3x2.f32 quantization on a BF16 [rows, y_stride] matrix).
__global__ void prop_v21_quant_ieee_ref(const uint16_t* y, uint8_t* x_fp8, float* x_scale, uint32_t width,
                                        uint32_t y_stride) {
    __shared__ float red[8];
    const uint32_t   r    = blockIdx.x;
    const uint32_t   tid  = threadIdx.x;
    const uint32_t   sg   = tid >> 5;
    const uint32_t   lane = tid & 31u;
    const uint16_t*  yr   = y + uint64_t(r) * y_stride;
    float            amax = 0.0f;
    for (uint32_t c = tid; c < width; c += 256u) {
        amax = fmaxf(amax, fabsf(q4d::qw4_bf2f(yr[c])));
    }
    amax = q4d::qw4_warp_max(amax);
    if (lane == 0u) {
        red[sg] = amax;
    }
    __syncthreads();
    float bmax = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        bmax = fmaxf(bmax, red[i]);
    }
    const float scale = fmaxf(bmax / 448.0f, 1.0e-30f);
    if (tid == 0u) {
        x_scale[r] = scale;
    }
    const float inv = __frcp_rn(scale);
    uint8_t*    dst = x_fp8 + uint64_t(r) * width;
    for (uint32_t c = tid * 2u; c + 1u < width; c += 512u) {
        const float f0 = __fmul_rn(q4d::qw4_bf2f(yr[c]), inv);
        const float f1 = __fmul_rn(q4d::qw4_bf2f(yr[c + 1u]), inv);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint16_t lo = 0u;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(f0), "f"(f1));
        dst[c]      = static_cast<uint8_t>(lo & 0xFFu);
        dst[c + 1u] = static_cast<uint8_t>(lo >> 8);
#else
        dst[c]      = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f0, __NV_SATFINITE, __NV_E4M3));
        dst[c + 1u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f1, __NV_SATFINITE, __NV_E4M3));
#endif
    }
}

void p21_toggles() {
    struct T {
        const char* v;
        bool        enabled;
    };
    static constexpr T kT[] = {{nullptr, true}, {"1", false},  {"0", true},   {"", true},
                               {"true", false}, {"00", true},  {"yes", false}, {nullptr, true}};
    auto test_env = [&](const char* name, bool (*fn)() noexcept) -> size_t {
        size_t bad = 0u;
        for (const T& t : kT) {
            if (t.v == nullptr) {
                unsetenv(name);
            } else {
                setenv(name, t.v, 1);
            }
            if (fn() != t.enabled) {
                ++bad;
            }
        }
        return bad;
    };
    const size_t b1 = test_env(f8r::kGdnRecNormDisableEnv, f8r::gdn_rec_norm_v21_enabled);
    const size_t b2 = test_env(f8r::kGdnNormQuantDisableEnv, f8r::gdn_norm_quant_v21_enabled);
    check(b1 == 0u && b2 == 0u,
          "v21 live toggles (STATOR_NO_V21_GDN_REC_NORM / GDN_NORM_QUANT re-read live, never cached): "
          "mismatches=%zu/%zu",
          b1, b2);
}

void p21_attrs() {
    constexpr uint32_t kCap = 8u;
    uint32_t           lb[kCap], nr[kCap];
    std::fill(lb, lb + kCap, 0xFFFFFFFFu);
    std::fill(nr, nr + kCap, 0xFFFFFFFFu);
    uint32_t     n  = 0u;
    const Status st = f8r::gdn_v21_func_attrs_for_test(lb, nr, kCap, &n);
    uint32_t     mx_l = 0u, bad = 0u;
    std::string  regs;
    for (uint32_t i = 0u; i < std::min(n, kCap); ++i) {
        mx_l = std::max(mx_l, lb[i]);
        bad += (lb[i] != 0u || nr[i] == 0u || nr[i] > 128u) ? 1u : 0u;
        regs += fmt("%s%u", i == 0u ? "" : " ", nr[i]);
    }
    check(st.ok() && n == 6u && bad == 0u,
          "qw4_gdn_v21 (rec_norm x2 + rmsnorm_gated_fp8 x4 = %u kernels): localSizeBytes == 0 (max %u) && "
          "numRegs <= 128 (regs: %s), violations=%u%s%s",
          n, mx_l, regs.c_str(), bad, st.ok() ? "" : " ", st.ok() ? "" : st.message.c_str());
}

void p21_gdn_rec_norm() {
    struct Case {
        uint32_t hk, hv;
        uint32_t qpad, zpad, ypad;
        uint32_t zoff, woff, yoff, soff;
    };
    static constexpr Case kCases[] = {
        {16u, 32u, 0u,  0u,  0u,  0u, 0u, 0u, 0u}, // Qwen4 prod aligned
        {2u,  4u,  8u,  8u,  8u,  0u, 0u, 0u, 0u}, // padded aligned strides
        {1u,  3u,  3u,  5u,  7u,  2u, 2u, 2u, 4u}, // non-pow2 hv=3 + odd strides + misaligned +2B/+4B
    };
    static constexpr uint32_t kRows[] = {1u, 2u, 3u, 4u, 5u, 8u};
    size_t                    cases = 0u, bad_bits = 0u, bad_replay = 0u, bad_path = 0u, bad_guard = 0u;
    std::string               first_bad;
    for (const Case& c : kCases) {
        const uint32_t qkv_w  = 2u * c.hk * QW4_GDN_DK + c.hv * QW4_GDN_DV;
        const uint32_t out_w  = c.hv * QW4_GDN_DV;
        const uint32_t qs     = qkv_w + c.qpad;
        const uint32_t zs     = out_w + c.zpad;
        const uint32_t ys     = out_w + c.ypad;
        const uint32_t trb    = gdn_tape_row_bytes(c.hk, c.hv);
        const uint64_t sbytes = uint64_t(c.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;

        auto      wh = rbf16(QW4_GDN_DV, -1.5f, 1.5f);
        wh[0]        = 0x8000u;
        wh[1]        = 0x0001u;
        const Buf bw = make_buf(uint64_t(QW4_GDN_DV) * 2u + c.woff);
        std::memcpy(bw.h() + c.woff, wh.data(), size_t(QW4_GDN_DV) * 2u);

        auto      sh_in = rf32(size_t(c.hv) * QW4_GDN_DK * QW4_GDN_DV, -0.5f, 0.5f);
        const Buf bsin  = make_buf(sbytes + c.soff);
        std::memcpy(bsin.h() + c.soff, sh_in.data(), size_t(sbytes));

        for (const uint32_t R : kRows) {
            auto qh = rbf16(size_t(R) * qs, -1.5f, 1.5f);
            p20_edge_rows(qh, R, qkv_w, qs, false);
            if (R >= 4u) {
                // Inject non-finite / extreme edge into row 3 head 0 to verify exact IEEE propagation.
                qh[size_t(3u) * qs + 0u] = 0x8000u;
                qh[size_t(3u) * qs + 1u] = 0x0001u;
            }
            auto zh = rbf16(size_t(R) * zs, -3.0f, 3.0f);
            p20_edge_rows(zh, R, out_w, zs, true);
            auto bh = rf32(size_t(R) * c.hv, 0.0f, 1.0f);
            auto gh = rf32(size_t(R) * c.hv, -4.0f, 0.0f);
            bh[0]   = 0.0f;
            gh[0]   = 0.0f;

            const uint64_t qbytes = uint64_t(R) * qs * 2u;
            const uint64_t zbytes = uint64_t(R) * zs * 2u;
            const uint64_t ybytes = uint64_t(R) * ys * 2u;
            const uint64_t rbytes = uint64_t(R) * out_w * 2u;
            const uint64_t tbytes = R > 1u ? uint64_t(R - 1u) * trb : 16u;

            const Buf bq = buf_from(qh);
            const Buf bb = buf_from(bh);
            const Buf bg = buf_from(gh);
            const Buf bz = make_buf(zbytes + c.zoff);
            std::memcpy(bz.h() + c.zoff, zh.data(), size_t(zbytes));

            const Buf bs_ref = make_buf(sbytes + c.soff + kP20Guard);
            const Buf br_ref = make_buf(rbytes + kP20Guard);
            const Buf by_ref = make_buf(ybytes + c.yoff + kP20Guard);
            const Buf bt_ref = make_buf(tbytes + kP20Guard);

            const Buf bs_f = make_buf(sbytes + c.soff + kP20Guard);
            const Buf br_f = make_buf(rbytes + kP20Guard);
            const Buf by_f = make_buf(ybytes + c.yoff + kP20Guard);
            const Buf bt_f = make_buf(tbytes + kP20Guard);

            for (const bool wt : {false, true}) {
                for (const bool wraw : {false, true}) {
                    for (const bool alias_s : {false, true}) {
                        if (alias_s && (wt || wraw)) {
                            continue; // test in-place alias cleanly once per (c, R)
                        }
                        p17_set_flag("STATOR_NO_V11_GDN_FAST", false);
                        p17_set_flag(f8r::kGdnRecNormDisableEnv, false);

                        for (const Buf* b : {&bs_ref, &br_ref, &by_ref, &bt_ref, &bs_f, &br_f, &by_f, &bt_f}) {
                            std::memset(b->h(), kSentinel, size_t(b->bytes()));
                        }
                        if (alias_s) {
                            std::memcpy(bs_ref.h() + c.soff, sh_in.data(), size_t(sbytes));
                            std::memcpy(bs_f.h() + c.soff, sh_in.data(), size_t(sbytes));
                        }

                        // Reference: sequential gdn_recurrent + rmsnorm_gated.
                        if (!run_ok("prop_p21_gdn_rec_ref", [&](CudaStream& cs) {
                                GdnRecurrentArgs ra{};
                                ra.qkv            = bq.at(0u, qbytes);
                                ra.beta           = bb.view();
                                ra.g              = bg.view();
                                ra.state_in       = alias_s ? bs_ref.at(c.soff, sbytes) : bsin.at(c.soff, sbytes);
                                ra.state_out      = bs_ref.at(c.soff, sbytes);
                                ra.out            = br_ref.at(0u, rbytes);
                                ra.rows           = R;
                                ra.hv             = c.hv;
                                ra.hk             = c.hk;
                                ra.qkv_stride     = qs;
                                ra.write_out      = true;
                                ra.write_tape     = wt;
                                ra.tape           = wt ? bt_ref.at(0u, tbytes) : BufferView{};
                                ra.tape_row_bytes = trb;
                                Status st         = K().gdn_recurrent(cs, ra);
                                if (!st.ok()) return st;
                                GatedNormArgs gn{};
                                gn.x            = br_ref.at(0u, rbytes);
                                gn.z            = bz.at(c.zoff, zbytes);
                                gn.w            = bw.at(c.woff, uint64_t(QW4_GDN_DV) * 2u);
                                gn.y            = by_ref.at(c.yoff, ybytes);
                                gn.rows         = R;
                                gn.heads        = c.hv;
                                gn.dim          = QW4_GDN_DV;
                                gn.x_row_stride = out_w;
                                gn.z_row_stride = zs;
                                gn.y_row_stride = ys;
                                return K().rmsnorm_gated(cs, gn);
                            })) {
                            return;
                        }

                        // Fused v21 kernel.
                        uint64_t c0 = 0u, c1 = 0u;
                        f8r::gdn_v21_launch_counts_for_test(&c0, nullptr);
                        bool handled = false;
                        if (!run_ok("prop_p21_gdn_rec_fused", [&](CudaStream& cs) {
                                f8r::GdnRecurrentNormArgs fa{};
                                fa.qkv            = bq.at(0u, qbytes);
                                fa.beta           = bb.view();
                                fa.g              = bg.view();
                                fa.state_in       = alias_s ? bs_f.at(c.soff, sbytes) : bsin.at(c.soff, sbytes);
                                fa.state_out      = bs_f.at(c.soff, sbytes);
                                fa.z              = bz.at(c.zoff, zbytes);
                                fa.norm_w         = bw.at(c.woff, uint64_t(QW4_GDN_DV) * 2u);
                                fa.norm_out       = by_f.at(c.yoff, ybytes);
                                fa.raw_out        = wraw ? br_f.at(0u, rbytes) : BufferView{};
                                fa.tape           = wt ? bt_f.at(0u, tbytes) : BufferView{};
                                fa.rows           = R;
                                fa.hv             = c.hv;
                                fa.hk             = c.hk;
                                fa.qkv_stride     = qs;
                                fa.z_row_stride   = zs;
                                fa.y_row_stride   = ys;
                                fa.write_raw_out  = wraw;
                                fa.write_tape     = wt;
                                fa.tape_row_bytes = trb;
                                Status pe;
                                handled = f8r::gdn_recurrent_norm_v21(cs, fa, &pe);
                                return pe;
                            })) {
                            return;
                        }
                        f8r::gdn_v21_launch_counts_for_test(&c1, nullptr);
                        ++cases;
                        if (!handled || (c1 - c0) != 1u) {
                            ++bad_path;
                        }
                        const auto s0 = image(bs_ref), s1 = image(bs_f);
                        const auto y0 = image(by_ref), y1 = image(by_f);
                        const auto r0 = image(br_ref), r1 = image(br_f);
                        const auto t0 = image(bt_ref), t1 = image(bt_f);
                        const bool g_ok = p20_all_sentinel(s1, size_t(sbytes) + c.soff) &&
                                          p20_all_sentinel(y1, size_t(ybytes) + c.yoff) &&
                                          (wraw ? p20_all_sentinel(r1, size_t(rbytes)) : p20_all_sentinel(r1, 0u)) &&
                                          ((wt && R > 1u) ? p20_all_sentinel(t1, size_t(tbytes))
                                                          : p20_all_sentinel(t1, 0u));
                        if (!g_ok) {
                            ++bad_guard;
                        }
                        const bool same =
                            (s0 == s1) && (y0 == y1) && (!wraw || r0 == r1) && (!(wt && R > 1u) || t0 == t1);
                        if (!same) {
                            ++bad_bits;
                            if (first_bad.empty()) {
                                first_bad = fmt(" (first: hk=%u hv=%u R=%u wt=%d wraw=%d alias=%d)", c.hk, c.hv, R,
                                                int(wt), int(wraw), int(alias_s));
                            }
                        }

                        // Verify G1 replay parity directly on tape produced by gdn_recurrent_norm_v21!
                        if (wt && !wraw && !alias_s && R == 8u) {
                            const Buf bs_rep = make_buf(sbytes + c.soff);
                            const Buf bs_dir = make_buf(sbytes + c.soff);
                            for (const uint32_t acc : {1u, 3u, 7u}) {
                                if (!run_ok("prop_p21_gdn_rec_replay", [&](CudaStream& cs) {
                                        GdnReplayArgs rp{};
                                        rp.tape           = bt_f.at(0u, tbytes);
                                        rp.state_in       = bsin.at(c.soff, sbytes);
                                        rp.state_out      = bs_rep.at(c.soff, sbytes);
                                        rp.accepted       = acc;
                                        rp.hv             = c.hv;
                                        rp.hk             = c.hk;
                                        rp.tape_row_bytes = trb;
                                        Status st         = K().gdn_replay(cs, rp);
                                        if (!st.ok()) return st;
                                        f8r::GdnRecurrentNormArgs fa{};
                                        fa.qkv          = bq.at(0u, qbytes);
                                        fa.beta         = bb.view();
                                        fa.g            = bg.view();
                                        fa.state_in     = bsin.at(c.soff, sbytes);
                                        fa.state_out    = bs_dir.at(c.soff, sbytes);
                                        fa.z            = bz.at(c.zoff, zbytes);
                                        fa.norm_w       = bw.at(c.woff, uint64_t(QW4_GDN_DV) * 2u);
                                        fa.norm_out     = by_f.at(c.yoff, ybytes);
                                        fa.rows         = acc;
                                        fa.hv           = c.hv;
                                        fa.hk           = c.hk;
                                        fa.qkv_stride   = qs;
                                        fa.z_row_stride = zs;
                                        fa.y_row_stride = ys;
                                        Status pe;
                                        if (!f8r::gdn_recurrent_norm_v21(cs, fa, &pe)) {
                                            return pe.ok() ? Status::Err(stator::ErrorCode::Unsupported, "not handled")
                                                           : pe;
                                        }
                                        return pe;
                                    })) {
                                    return;
                                }
                                if (std::memcmp(bs_rep.h() + c.soff, bs_dir.h() + c.soff, size_t(sbytes)) != 0) {
                                    ++bad_replay;
                                }
                            }
                        }
                    }
                }
            }

            // Verify live rollback via STATOR_NO_V21_GDN_REC_NORM=1 AND STATOR_NO_V11_GDN_FAST=1 (nothing written).
            if (R == 2u) {
                for (const char* flag : {f8r::kGdnRecNormDisableEnv, "STATOR_NO_V11_GDN_FAST"}) {
                    std::memset(bs_f.h(), kSentinel, size_t(bs_f.bytes()));
                    std::memset(by_f.h(), kSentinel, size_t(by_f.bytes()));
                    p17_set_flag(flag, true);
                    uint64_t c0 = 0u, c1 = 0u;
                    f8r::gdn_v21_launch_counts_for_test(&c0, nullptr);
                    bool handled = true;
                    if (!run_ok("prop_p21_gdn_rec_rb", [&](CudaStream& cs) {
                            f8r::GdnRecurrentNormArgs fa{};
                            fa.qkv          = bq.at(0u, qbytes);
                            fa.beta         = bb.view();
                            fa.g            = bg.view();
                            fa.state_in     = bsin.at(c.soff, sbytes);
                            fa.state_out    = bs_f.at(c.soff, sbytes);
                            fa.z            = bz.at(c.zoff, zbytes);
                            fa.norm_w       = bw.at(c.woff, uint64_t(QW4_GDN_DV) * 2u);
                            fa.norm_out     = by_f.at(c.yoff, ybytes);
                            fa.rows         = R;
                            fa.hv           = c.hv;
                            fa.hk           = c.hk;
                            fa.qkv_stride   = qs;
                            fa.z_row_stride = zs;
                            fa.y_row_stride = ys;
                            Status pe;
                            handled = f8r::gdn_recurrent_norm_v21(cs, fa, &pe);
                            return pe;
                        })) {
                        return;
                    }
                    f8r::gdn_v21_launch_counts_for_test(&c1, nullptr);
                    p17_set_flag(flag, false);
                    if (handled || c1 != c0 || !p20_all_sentinel(image(bs_f), 0u) ||
                        !p20_all_sentinel(image(by_f), 0u)) {
                        ++bad_path;
                    }
                }
            }
        }
    }
    check(bad_bits == 0u && bad_guard == 0u && bad_replay == 0u,
          "qw4_gdn_recurrent_norm_v21 == gdn_recurrent + rmsnorm_gated bitwise (state, norm_out, tape, raw_out + "
          "guards + G1 replay parity) over %zu cases (hk/hv 1/3..16/32, R 1..8, alias, misaligned +2B/+4B, edges): "
          "diffs=%zu guard_bad=%zu replay_bad=%zu%s",
          cases, bad_bits, bad_guard, bad_replay, first_bad.c_str());
    check(bad_path == 0u && cases > 0u,
          "qw4_gdn_recurrent_norm_v21 path selection (enabled launches 1; STATOR_NO_V21_GDN_REC_NORM=1 and "
          "STATOR_NO_V11_GDN_FAST=1 return false & touch nothing): mismatches=%zu",
          bad_path);
}

void p21_gdn_norm_quant() {
    static constexpr uint32_t kHeads[] = {1u, 7u, 8u, 16u, 31u, 32u, 33u, 48u, 64u};
    static constexpr uint32_t kRows[]  = {16u, 17u, 31u, 32u, 64u, 129u};
    static constexpr uint32_t kQOffs[] = {0u, 1u, 2u, 4u, 8u};
    size_t                    cases = 0u, bad_bits = 0u, bad_discard = 0u, bad_path = 0u, bad_guard = 0u, bad_f8 = 0u;
    size_t                    bad_f8_q = 0u, total_q_elems = 0u, f8_q_ties = 0u;
    std::string               first_bad;

    auto      wh = rbf16(QW4_GDN_DV, -1.5f, 1.5f);
    wh[0]        = 0x8000u;
    wh[1]        = 0x0001u;
    const Buf bw = buf_from(wh);

    for (size_t hi = 0u; hi < std::size(kHeads); ++hi) {
        const uint32_t H = kHeads[hi];
        const uint32_t W = H * QW4_GDN_DV;
        for (size_t ri = 0u; ri < std::size(kRows); ++ri) {
            const uint32_t R    = kRows[ri];
            const uint32_t pad  = ((hi + ri) & 1u) != 0u ? 8u : 0u;
            const uint32_t qoff = kQOffs[(hi + ri) % std::size(kQOffs)];
            const uint32_t xs   = W + pad;
            const uint32_t zs   = W + pad;
            const uint32_t ys   = W + pad;

            auto xh = rbf16(size_t(R) * xs, -3.0f, 3.0f);
            auto zh = rbf16(size_t(R) * zs, -3.0f, 3.0f);
            p20_edge_rows(xh, R, W, xs, true);
            p20_edge_rows(zh, R, W, zs, true);

            const uint64_t xbytes = uint64_t(R) * xs * 2u;
            const uint64_t zbytes = uint64_t(R) * zs * 2u;
            const uint64_t ybytes = uint64_t(R) * ys * 2u;
            const uint64_t qbytes = uint64_t(R) * W;
            const uint64_t sbytes = uint64_t(R) * 4u;

            const Buf bx     = buf_from(xh);
            const Buf bz     = buf_from(zh);
            const Buf by_ref = make_buf(ybytes + kP20Guard);
            const Buf bq_ref = make_buf(qbytes + kP20Guard);
            const Buf bs_ref = make_buf(sbytes + kP20Guard);
            const Buf bq_f8  = make_buf(qbytes);
            const Buf bs_f8  = make_buf(sbytes);

            const Buf by_f   = make_buf(ybytes + kP20Guard);
            const Buf bq_f   = make_buf(qbytes + qoff + kP20Guard);
            const Buf bs_f   = make_buf(sbytes + kP20Guard);
            const Buf bq_d   = make_buf(qbytes + qoff + kP20Guard);
            const Buf bs_d   = make_buf(sbytes + kP20Guard);
            const Buf by_poi = make_buf(ybytes + kP20Guard);

            for (const Buf* b : {&by_ref, &bq_ref, &bs_ref, &by_f, &bq_f, &bs_f, &bq_d, &bs_d}) {
                std::memset(b->h(), kSentinel, size_t(b->bytes()));
            }
            for (size_t i = 0u; i < size_t(by_poi.bytes()) / 2u; ++i) {
                by_poi.as<uint16_t>()[i] = kP20Poison;
            }
            const auto poi_before = image(by_poi);

            p17_set_flag(f8r::kGdnNormQuantDisableEnv, false);

            // Reference: exact rmsnorm_gated + IEEE-strict FP8 quantizer (+ cross-check vs fp8row::quantize).
            if (!run_ok("prop_p21_nq_ref", [&](CudaStream& cs) {
                    GatedNormArgs gn{};
                    gn.x            = bx.at(0u, xbytes);
                    gn.z            = bz.at(0u, zbytes);
                    gn.w            = bw.view();
                    gn.y            = by_ref.at(0u, ybytes);
                    gn.rows         = R;
                    gn.heads        = H;
                    gn.dim          = QW4_GDN_DV;
                    gn.x_row_stride = xs;
                    gn.z_row_stride = zs;
                    gn.y_row_stride = ys;
                    Status st       = K().rmsnorm_gated(cs, gn);
                    if (!st.ok()) return st;
                    prop_v21_quant_ieee_ref<<<dim3(R), dim3(256), 0, static_cast<cudaStream_t>(cs.raw_stream())>>>(
                        by_ref.view().dev_ptr<const uint16_t>(), bq_ref.view().dev_ptr<uint8_t>(),
                        bs_ref.view().dev_ptr<float>(), W, ys);
                    const cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        return Status::Err(stator::ErrorCode::BackendError, cudaGetErrorString(e));
                    }
                    return f8r::quantize_bf16_to_fp8_row(cs, by_ref.at(0u, ybytes), bq_f8.view(), bs_f8.view(), R, W,
                                                         ys);
                })) {
                return;
            }

            // Fused v21: y_discard = false and y_discard = true (with poisoned y).
            uint64_t nq0 = 0u, nq1 = 0u;
            f8r::gdn_v21_launch_counts_for_test(nullptr, &nq0);
            bool h_keep = false, h_disc = false;
            if (!run_ok("prop_p21_nq_fused", [&](CudaStream& cs) {
                    f8r::GdnNormQuantArgs a{};
                    a.x            = bx.at(0u, xbytes);
                    a.z            = bz.at(0u, zbytes);
                    a.w            = bw.view();
                    a.y            = by_f.at(0u, ybytes);
                    a.x_fp8        = bq_f.at(qoff, qbytes);
                    a.x_scale      = bs_f.at(0u, sbytes);
                    a.rows         = R;
                    a.heads        = H;
                    a.dim          = QW4_GDN_DV;
                    a.x_row_stride = xs;
                    a.z_row_stride = zs;
                    a.y_row_stride = ys;
                    a.y_discard    = false;
                    Status pe;
                    h_keep = f8r::gdn_rmsnorm_gated_fp8_v21(cs, a, &pe);
                    if (!pe.ok()) return pe;

                    a.y         = by_poi.at(0u, ybytes); // poisoned, must NEVER be touched
                    a.x_fp8     = bq_d.at(qoff, qbytes);
                    a.x_scale   = bs_d.at(0u, sbytes);
                    a.y_discard = true;
                    h_disc      = f8r::gdn_rmsnorm_gated_fp8_v21(cs, a, &pe);
                    return pe;
                })) {
                return;
            }
            f8r::gdn_v21_launch_counts_for_test(nullptr, &nq1);
            ++cases;
            if (!h_keep || !h_disc || (nq1 - nq0) != 2u) {
                ++bad_path;
            }
            const auto yref_img = image(by_ref), yf_img = image(by_f);
            const auto qf_img = image(bq_f), sf_img = image(bs_f);
            const auto qd_img = image(bq_d), sd_img = image(bs_d);
            const bool g_ok = p20_all_sentinel(yf_img, size_t(ybytes)) &&
                              p20_all_sentinel(qf_img, size_t(qbytes) + qoff) && p20_all_sentinel(sf_img, size_t(sbytes)) &&
                              p20_all_sentinel(qd_img, size_t(qbytes) + qoff) && p20_all_sentinel(sd_img, size_t(sbytes));
            if (!g_ok) {
                ++bad_guard;
            }
            const bool same_y = (yref_img == yf_img);
            const bool same_q = (std::memcmp(bq_ref.h(), bq_f.h() + qoff, size_t(qbytes)) == 0);
            const bool same_s = (std::memcmp(bs_ref.h(), bs_f.h(), size_t(sbytes)) == 0);
            if (!same_y || !same_q || !same_s) {
                ++bad_bits;
                if (first_bad.empty()) {
                    first_bad = fmt(" (first: H=%u R=%u pad=%u qoff=%u y=%d q=%d s=%d)", H, R, pad, qoff, int(same_y),
                                    int(same_q), int(same_s));
                }
            }
            // y_discard == true must produce 0-bit identical x_fp8/x_scale and leave poisoned y untouched.
            if (qf_img != qd_img || sf_img != sd_img || image(by_poi) != poi_before) {
                ++bad_discard;
            }
            // Cross-check x_scale AND every x_fp8 element against fast-math fp8row::quantize_bf16_to_fp8_row:
            // IEEE div.rn vs --use_fast_math div.approx agrees within <= 2 FP32 ULP on x_scale and <= 1 E4M3 code
            // step on every finite element (exact NaN parity, exact sign/zero parity).
            const float*   sc_v21 = bs_f.as<float>();
            const float*   sc_f8  = bs_f8.as<float>();
            const uint8_t* q_v21  = bq_f.h() + qoff;
            const uint8_t* q_f8   = bq_f8.h();
            for (uint32_t r = 0u; r < R; ++r) {
                uint32_t u0, u1;
                std::memcpy(&u0, &sc_v21[r], 4u);
                std::memcpy(&u1, &sc_f8[r], 4u);
                const uint32_t diff = u0 > u1 ? (u0 - u1) : (u1 - u0);
                if (std::isnan(sc_v21[r]) != std::isnan(sc_f8[r]) || diff > 2u) {
                    ++bad_f8;
                }
            }
            const size_t nq = size_t(R) * W;
            total_q_elems += nq;
            for (size_t idx = 0u; idx < nq; ++idx) {
                const uint8_t b0 = q_v21[idx];
                const uint8_t b1 = q_f8[idx];
                if (b0 == b1) {
                    continue;
                }
                ++f8_q_ties;
                const uint8_t m0   = b0 & 0x7Fu;
                const uint8_t m1   = b1 & 0x7Fu;
                const bool    nan0 = (m0 == 0x7Fu);
                const bool    nan1 = (m1 == 0x7Fu);
                if (nan0 != nan1) {
                    ++bad_f8_q;
                } else if (!nan0) {
                    const bool    same_sign = ((b0 ^ b1) & 0x80u) == 0u;
                    const bool    both_zero = (m0 == 0u && m1 == 0u);
                    const uint8_t mdiff     = m0 > m1 ? uint8_t(m0 - m1) : uint8_t(m1 - m0);
                    if ((!same_sign && !both_zero) || mdiff > 1u) {
                        ++bad_f8_q;
                    }
                }
            }
        }
    }

    // Eligibility / fallback / rollback checks (must return false + Ok and touch nothing).
    {
        const uint32_t R = 16u, H = 32u, W = H * QW4_GDN_DV;
        const Buf      bx = make_buf(uint64_t(R) * W * 2u + 16u);
        const Buf      bz = make_buf(uint64_t(R) * W * 2u + 16u);
        const Buf      by = make_buf(uint64_t(R) * W * 2u + 16u);
        const Buf      bq = make_buf(uint64_t(R) * W + 16u);
        const Buf      bs = make_buf(uint64_t(R) * 4u + 16u);
        auto           try_inelig = [&](uint32_t rows, uint32_t heads, uint32_t dim, uint64_t xoff, bool rb) {
            std::memset(by.h(), kSentinel, size_t(by.bytes()));
            std::memset(bq.h(), kSentinel, size_t(bq.bytes()));
            std::memset(bs.h(), kSentinel, size_t(bs.bytes()));
            p17_set_flag(f8r::kGdnNormQuantDisableEnv, rb);
            uint64_t c0 = 0u, c1 = 0u;
            f8r::gdn_v21_launch_counts_for_test(nullptr, &c0);
            bool handled = true;
            if (!run_ok("prop_p21_nq_inelig", [&](CudaStream& cs) {
                    f8r::GdnNormQuantArgs a{};
                    if (rows > 0u) {
                        a.x       = bx.at(xoff, uint64_t(rows) * W * 2u);
                        a.z       = bz.at(0u, uint64_t(rows) * W * 2u);
                        a.w       = bw.view();
                        a.y       = by.at(0u, uint64_t(rows) * W * 2u);
                        a.x_fp8   = bq.at(0u, uint64_t(rows) * W);
                        a.x_scale = bs.at(0u, uint64_t(rows) * 4u);
                    }
                    a.rows    = rows;
                    a.heads   = heads;
                    a.dim     = dim;
                    Status pe;
                    handled = f8r::gdn_rmsnorm_gated_fp8_v21(cs, a, &pe);
                    return pe;
                })) {
                ++bad_path;
                return;
            }
            f8r::gdn_v21_launch_counts_for_test(nullptr, &c1);
            if (handled || c1 != c0 || !p20_all_sentinel(image(by), 0u) || !p20_all_sentinel(image(bq), 0u) ||
                !p20_all_sentinel(image(bs), 0u)) {
                ++bad_path;
            }
        };
        try_inelig(8u, 32u, 128u, 0u, false);  // rows < 16
        try_inelig(16u, 32u, 64u, 0u, false);  // dim != 128
        try_inelig(16u, 65u, 128u, 0u, false); // heads > 64
        try_inelig(16u, 32u, 128u, 2u, false); // misaligned x (+2B)
        try_inelig(16u, 32u, 128u, 0u, true);  // STATOR_NO_V21_GDN_NORM_QUANT=1
        try_inelig(0u, 0u, 0u, 0u, true);      // STATOR_NO_V21_GDN_NORM_QUANT=1 pure no-op even on empty args
        p17_set_flag(f8r::kGdnNormQuantDisableEnv, false);
    }

    check(bad_bits == 0u && bad_discard == 0u && bad_guard == 0u && bad_f8 == 0u && bad_f8_q == 0u &&
              f8_q_ties * 1000u <= total_q_elems,
          "qw4_gdn_rmsnorm_gated_fp8_v21 == rmsnorm_gated + IEEE FP8 quant bitwise (y, x_fp8, x_scale, y_discard "
          "independence + poisoned y untouched + guards; vs fast-math quantize: <=2 FP32 ULP scale, <=1 E4M3 ULP "
          "every elem) over %zu cases (H 1..64, R 16..129, qoff 0..8, padded strides, edges): diffs=%zu "
          "discard_bad=%zu guard_bad=%zu f8_sc_bad=%zu f8_q_bad=%zu ties=%zu/%zu%s",
          cases, bad_bits, bad_discard, bad_guard, bad_f8, bad_f8_q, f8_q_ties, total_q_elems, first_bad.c_str());
    check(bad_path == 0u && cases > 0u,
          "qw4_gdn_rmsnorm_gated_fp8_v21 path selection & fallback (rows<16, dim!=128, heads>64, misaligned, "
          "STATOR_NO_V21_GDN_NORM_QUANT=1 return false & touch nothing): mismatches=%zu",
          bad_path);
}

void prop_p21_gdn_fuse() {
    section("P21_gdn_fuse: v0.21 qw4_gdn_recurrent_norm_v21 + qw4_gdn_rmsnorm_gated_fp8_v21 "
            "(live toggles, LOCAL==0, REG<=128, 0-bit parity, y_discard, tape/replay, alignments, edges, canaries)");
    const EnvSave sv_rn(f8r::kGdnRecNormDisableEnv);
    const EnvSave sv_nq(f8r::kGdnNormQuantDisableEnv);
    const EnvSave sv_fast("STATOR_NO_V11_GDN_FAST");
    const EnvSave sv_v18g("STATOR_NO_V18_GDN_REC_V2");
    unsetenv(f8r::kGdnRecNormDisableEnv);
    unsetenv(f8r::kGdnNormQuantDisableEnv);
    unsetenv("STATOR_NO_V11_GDN_FAST");
    unsetenv("STATOR_NO_V18_GDN_REC_V2");
    p21_toggles();
    p21_attrs();
    p21_gdn_rec_norm();
    p21_gdn_norm_quant();
}

// =================================================================================================================
// P22_fp8_fused_mma: v0.22 qw4_fp8row_mma_fused_v22 (FP8 mma.sync GEMM + plain / HcWrite / hc_mix epilogue)
// =================================================================================================================
// Numerics: v22 accumulates in FP32 in a different K order than cuBLASLt and the reference below. To make a strict
// <= 2 BF16 ULP bound hold on EVERY element (no absolute-tolerance escape hatch) the inputs are sign-structured:
// every x row r has one sign sx[r] and every W row c one sign sw[c] (magnitudes x in [0.1, 1], E4M3 exponent 1..6),
// so all K products of output (r, c) share the sign sx[r] * sw[c] (condition number 1: no cancellation in the K sum,
// any FP32 summation order agrees to ~1e-6 relative) while half of all E4M3 operands / outputs are negative. HcWrite:
// hc_x[r, s, c] has the sign of y[r, c] * inj[r, s] and |hc_x| in [1, 3] > |y * inj| (no cancellation). hc_mix:
// |u| <= ~0.5 (bounded sigmoid sensitivity, both signs of u) and every stream's normed[r, s * D + c] has one sign per
// (r, c) (no cancellation across the 4 streams).

// FP32 reference GEMM acc[r, c] = sum_k e4m3(x_fp8[r, k]) * e4m3(w[c, k]) (exact products, ascending-k RN adds).
// 16 x 16 outputs per 256-thread block, 64-wide K tiles decoded once into SMEM.
__global__ void prop_v22_fp8_ref_gemm(const uint8_t* xq, const uint8_t* w, float* acc, uint32_t rows, uint32_t n,
                                      uint32_t k) {
    __shared__ float xt[16][65];
    __shared__ float wt[16][65];
    const uint32_t   tx  = threadIdx.x; // output column within the tile
    const uint32_t   ty  = threadIdx.y; // output row within the tile
    const uint32_t   tid = ty * 16u + tx;
    const uint32_t   r0  = blockIdx.y * 16u;
    const uint32_t   c0  = blockIdx.x * 16u;
    float            a   = 0.0f;
    for (uint32_t k0 = 0u; k0 < k; k0 += 64u) {
        for (uint32_t i = tid; i < 16u * 64u; i += 256u) {
            const uint32_t rr  = i / 64u;
            const uint32_t kk  = i % 64u;
            const bool     kin = k0 + kk < k;
            xt[rr][kk] = (kin && r0 + rr < rows) ? q4d::qw4_e4m3_to_f32(xq[uint64_t(r0 + rr) * k + k0 + kk]) : 0.0f;
            wt[rr][kk] = (kin && c0 + rr < n) ? q4d::qw4_e4m3_to_f32(w[uint64_t(c0 + rr) * k + k0 + kk]) : 0.0f;
        }
        __syncthreads();
        const uint32_t kn = q4d::qw4_minu(64u, k - k0);
        for (uint32_t kk = 0u; kk < kn; ++kk) {
            a = __fadd_rn(a, __fmul_rn(xt[ty][kk], wt[tx][kk]));
        }
        __syncthreads();
    }
    const uint32_t r = r0 + ty;
    const uint32_t c = c0 + tx;
    if (r < rows && c < n) {
        acc[uint64_t(r) * n + c] = a;
    }
}

struct P22RefEpi {
    const float*    acc       = nullptr; // [rows, n] FP32 (prop_v22_fp8_ref_gemm)
    const float*    xs        = nullptr;
    const float*    ws        = nullptr;
    uint16_t*       y         = nullptr; // plain / HcWrite: dense [rows, n]
    uint16_t*       hc        = nullptr; // HcWrite: [rows, hc_row_stride], updated in place
    const uint16_t* inj       = nullptr;
    const uint16_t* normed    = nullptr; // hc_mix (normed)
    const uint16_t* hx        = nullptr; // hc_mix (from_rs)
    const float*    rs        = nullptr;
    const uint16_t* wn        = nullptr;
    uint16_t*       mix_out   = nullptr; // hc_mix: [rows, d_model]
    uint32_t        rows      = 0u;
    uint32_t        n         = 0u;
    uint32_t        hc_stride = 0u;
    uint32_t        d_model   = 0u;
    uint32_t        mix       = 0u; // 0 plain / HcWrite, 1 hc_mix normed, 2 hc_mix from_rs
};

// Reference epilogues (one thread per output column; HC = 4, inj_stride = 4):
//   y = f2bf(acc * (xs * ws));  HcWrite: X_s <- rA(X_s + rA(y * inj_s)), s ascending;
//   hc_mix: out = f2bf((sum_s rA(rA(sigmoid(u_s)) * nf_s)) / 4), u_s = rA(acc * (xs * ws)), nf_s = normed or
//   rA(x * rs * (1 + w_norm)).
__global__ void prop_v22_fp8_ref_epi(P22RefEpi p) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.rows) {
        return;
    }
    const float xs = p.xs[r];
    if (p.mix != 0u) {
        const uint32_t D = p.d_model;
        if (c >= D) {
            return;
        }
        float a = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col = s * D + c;
            const uint64_t off = uint64_t(r) * p.n + col;
            const float    u   = q4d::qw4_rA(__fmul_rn(p.acc[off], __fmul_rn(xs, p.ws[col])));
            const float    m   = q4d::qw4_rA(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-u))));
            float          nf  = 0.0f;
            if (p.mix == 2u) {
                nf = q4d::qw4_rA(__fmul_rn(__fmul_rn(q4d::qw4_bf2f(p.hx[off]), p.rs[uint64_t(r) * 4u + s]),
                                           __fadd_rn(1.0f, q4d::qw4_bf2f(p.wn[col]))));
            } else {
                nf = q4d::qw4_bf2f(p.normed[off]);
            }
            a = __fadd_rn(a, q4d::qw4_rA(__fmul_rn(m, nf)));
        }
        p.mix_out[uint64_t(r) * D + c] = q4d::qw4_f2bf(__fdiv_rn(a, 4.0f));
        return;
    }
    if (c >= p.n) {
        return;
    }
    const uint16_t yb = q4d::qw4_f2bf(__fmul_rn(p.acc[uint64_t(r) * p.n + c], __fmul_rn(xs, p.ws[c])));
    p.y[uint64_t(r) * p.n + c] = yb;
    if (p.hc != nullptr) {
        const float yv = q4d::qw4_bf2f(yb);
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t i = uint64_t(r) * p.hc_stride + uint64_t(s) * p.n + c;
            p.hc[i]          = q4d::qw4_hc_write_elem(p.hc[i], yv, q4d::qw4_bf2f(p.inj[uint64_t(r) * 4u + s]));
        }
    }
}

// BF16 ULP distance: both NaN 0, one NaN / mismatched Inf 0xFFFF, +-0 equal; else the distance of the monotone
// sign-magnitude ranks (+0 / -0 -> 0, +-min subnormal -> +-1).
uint32_t p22_bf16_ulp(uint16_t a, uint16_t b) {
    const bool na = bf_isnan(a);
    const bool nb = bf_isnan(b);
    if (na && nb) {
        return 0u;
    }
    if (na || nb) {
        return 0xFFFFu;
    }
    if ((a & 0x7FFFu) == 0x7F80u || (b & 0x7FFFu) == 0x7F80u) {
        return a == b ? 0u : 0xFFFFu;
    }
    if ((a & 0x7FFFu) == 0u && (b & 0x7FFFu) == 0u) {
        return 0u;
    }
    const auto rank = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) != 0u ? -int32_t(u & 0x7FFFu) : int32_t(u & 0x7FFFu);
    };
    return uint32_t(std::abs(rank(a) - rank(b)));
}

struct P22Ulp {
    uint32_t max  = 0u;
    uint64_t over = 0u; // elements > 2 ULP
    uint64_t n    = 0u;
};

void p22_cmp(P22Ulp* u, const uint16_t* a, uint64_t sa, const uint16_t* b, uint64_t sb, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const uint32_t d = p22_bf16_ulp(a[uint64_t(r) * sa + c], b[uint64_t(r) * sb + c]);
            u->max           = std::max(u->max, d);
            u->over += d > 2u ? 1u : 0u;
            ++u->n;
        }
    }
}

// {plain, HcWrite, hc_mix} v22 host launch counters.
using P22Counts = std::array<uint64_t, 3>;

P22Counts p22_counts() {
    P22Counts c{};
    f8r::fp8row_v22_launch_counts_for_test(&c[0], &c[1], &c[2]);
    return c;
}

P22Counts p22_delta(const P22Counts& before) {
    const P22Counts after = p22_counts();
    return P22Counts{after[0] - before[0], after[1] - before[1], after[2] - before[2]};
}

enum class P22Mode { Plain, Hc, Mix };

struct P22Case {
    P22Mode  mode      = P22Mode::Plain;
    uint32_t m         = 0u;
    uint32_t n         = 0u; // hc_mix: 4 * D
    uint32_t k         = 0u;
    uint32_t ypad      = 0u; // y_stride = n + ypad
    uint32_t hpad      = 0u; // hc_row_stride = 4 n + hpad
    bool     prequant  = false;
    bool     raw       = false; // hand v22 a sentinel-filled raw_f32 (must stay untouched); else BufferView{}
    bool     y_discard = false;
    bool     from_rs   = false;
    bool     tail      = false; // tail shape: cuBLASLt may decline (compared only when it handles the call)
};

P22Case p22_plain(uint32_t m, uint32_t n, uint32_t k, uint32_t ypad, bool prequant, bool raw, bool tail = false) {
    P22Case c;
    c.mode     = P22Mode::Plain;
    c.m        = m;
    c.n        = n;
    c.k        = k;
    c.ypad     = ypad;
    c.prequant = prequant;
    c.raw      = raw;
    c.tail     = tail;
    return c;
}

P22Case p22_hc(uint32_t m, uint32_t n, uint32_t k, uint32_t ypad, uint32_t hpad, bool prequant, bool raw,
               bool y_discard, bool tail = false) {
    P22Case c   = p22_plain(m, n, k, ypad, prequant, raw, tail);
    c.mode      = P22Mode::Hc;
    c.hpad      = hpad;
    c.y_discard = y_discard;
    return c;
}

P22Case p22_mix(uint32_t m, uint32_t d_model, uint32_t k, bool from_rs, bool prequant, bool raw, bool tail = false) {
    P22Case c = p22_plain(m, 4u * d_model, k, 0u, prequant, raw, tail);
    c.mode    = P22Mode::Mix;
    c.from_rs = from_rs;
    return c;
}

struct P22Data {
    P22Case              c;
    uint32_t             D      = 0u;
    uint32_t             ys     = 0u;
    uint32_t             hs     = 0u;
    uint64_t             ybytes = 0u;
    uint64_t             hbytes = 0u;
    uint64_t             obytes = 0u;
    Buf                  bx, bw, brs, bxq, bxs, binj, bmx, bhr, bwn; // inputs (bmx: hc_mix normed / x)
    Buf                  by, bhc, bo, braw;                         // outputs under test (+ kP20Guard canaries)
    Buf                  bacc, by_ref, bhc_ref, bo_ref;             // GPU FP32 reference
    std::vector<uint8_t> hc_init;                                   // pristine hc_x image (incl. pads + guard)
};

P22Data p22_make(const P22Case& c) {
    P22Data        d;
    const uint32_t m = c.m, n = c.n, k = c.k;
    const bool     mix = c.mode == P22Mode::Mix;
    d.c                = c;
    d.D                = mix ? n / 4u : 0u;
    d.ys               = n + c.ypad;
    d.hs               = 4u * n + c.hpad;

    std::vector<float>    sx(m);
    std::vector<uint16_t> xh(size_t(m) * k);
    for (uint32_t r = 0u; r < m; ++r) {
        sx[r] = g_rng.below(2u) != 0u ? -1.0f : 1.0f;
        for (uint32_t i = 0u; i < k; ++i) {
            xh[size_t(r) * k + i] = f2bf(sx[r] * uni(0.1f, 1.0f));
        }
    }
    std::vector<float>   sw(n);
    std::vector<uint8_t> wh(size_t(n) * k);
    for (uint32_t col = 0u; col < n; ++col) {
        const uint32_t sg = g_rng.below(2u);
        sw[col]           = sg != 0u ? -1.0f : 1.0f;
        for (uint32_t i = 0u; i < k; ++i) {
            wh[size_t(col) * k + i] = uint8_t((sg << 7) | ((1u + g_rng.below(6u)) << 3) | g_rng.below(8u));
        }
    }
    // E|x * w| ~ 0.55 * 0.236 ~ 0.13 => |y| ~ [0.25, 1] (plain / HcWrite) or |u| ~ [0.1, 0.5] (hc_mix).
    const float        lo = mix ? 0.1f : 0.25f, hi = mix ? 0.5f : 1.0f;
    std::vector<float> rsh(n);
    for (float& v : rsh) {
        v = uni(lo, hi) / (0.13f * float(k));
    }
    d.bx   = buf_from(xh);
    d.bw   = buf_from(wh);
    d.brs  = buf_from(rsh);
    d.bxq  = make_buf(uint64_t(m) * k + kP20Guard);
    d.bxs  = make_buf(uint64_t(m) * 4u + kP20Guard);
    d.bacc = make_buf(uint64_t(m) * n * 4u);
    if (c.raw) {
        d.braw = make_buf(uint64_t(m) * n * 4u);
        std::memset(d.braw.h(), kSentinel, size_t(d.braw.bytes()));
    }
    if (!mix) {
        d.ybytes = uint64_t(m) * d.ys * 2u;
        d.by     = make_buf(d.ybytes + kP20Guard);
        d.by_ref = make_buf(uint64_t(m) * n * 2u);
    }
    if (c.mode == P22Mode::Hc) {
        std::vector<float>    sinj(size_t(m) * 4u);
        std::vector<uint16_t> injh(size_t(m) * 4u);
        for (size_t i = 0u; i < injh.size(); ++i) {
            sinj[i] = g_rng.below(2u) != 0u ? -1.0f : 1.0f;
            injh[i] = f2bf(sinj[i] * uni(0.1f, 0.5f));
        }
        d.binj   = buf_from(injh);
        d.hbytes = uint64_t(m) * d.hs * 2u;
        d.bhc    = make_buf(d.hbytes + kP20Guard);
        std::memset(d.bhc.h(), kSentinel, size_t(d.bhc.bytes()));
        uint16_t* hp = d.bhc.as<uint16_t>();
        for (uint32_t r = 0u; r < m; ++r) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                const float sg = sx[r] * sinj[size_t(r) * 4u + s];
                for (uint32_t col = 0u; col < n; ++col) {
                    hp[uint64_t(r) * d.hs + uint64_t(s) * n + col] = f2bf(sg * sw[col] * uni(1.0f, 3.0f));
                }
            }
        }
        d.hc_init = image(d.bhc);
        d.bhc_ref = make_buf(d.bhc.bytes());
        load(d.bhc_ref, d.hc_init);
    }
    if (mix) {
        const uint32_t        D = d.D;
        std::vector<uint16_t> mh(size_t(m) * n);
        for (uint32_t r = 0u; r < m; ++r) {
            for (uint32_t col = 0u; col < D; ++col) {
                const float sg = g_rng.below(2u) != 0u ? -1.0f : 1.0f; // one sign per (r, c) across the 4 streams
                for (uint32_t s = 0u; s < 4u; ++s) {
                    mh[size_t(r) * n + size_t(s) * D + col] = f2bf(sg * uni(0.5f, 2.0f));
                }
            }
        }
        d.bmx    = buf_from(mh);
        d.bhr    = buf_from(rf32(size_t(m) * 4u, 0.5f, 2.0f));
        d.bwn    = buf_from(rbf16(n, -0.4f, 0.5f)); // 1 + w_norm in [0.6, 1.5]
        d.obytes = uint64_t(m) * D * 2u;
        d.bo     = make_buf(d.obytes + kP20Guard);
        d.bo_ref = make_buf(d.obytes);
    }
    return d;
}

// Restores the outputs under test: y sentinel (or BF16-NaN poisoned when y_discard), pristine hc_x, sentinel hc_mix.
void p22_reset(P22Data& d) {
    if (d.c.mode != P22Mode::Mix) {
        std::memset(d.by.h(), kSentinel, size_t(d.by.bytes()));
        if (d.c.mode == P22Mode::Hc && d.c.y_discard) {
            uint16_t* yp = d.by.as<uint16_t>();
            for (uint64_t i = 0u; i < d.ybytes / 2u; ++i) {
                yp[i] = kP20Poison;
            }
        }
    }
    if (d.c.mode == P22Mode::Hc) {
        load(d.bhc, d.hc_init);
    }
    if (d.c.mode == P22Mode::Mix) {
        std::memset(d.bo.h(), kSentinel, size_t(d.bo.bytes()));
    }
}

f8r::Fp8RowGemvArgs p22_args(const P22Data& d, const Buf& y, const Buf& hc, const Buf& o, const BufferView& raw) {
    const P22Case&      c = d.c;
    f8r::Fp8RowGemvArgs a{};
    a.x              = d.bx.view();
    a.w              = d.bw.view();
    a.row_scale      = d.brs.view();
    a.x_fp8          = d.bxq.at(0u, uint64_t(c.m) * c.k);
    a.x_scale        = d.bxs.at(0u, uint64_t(c.m) * 4u);
    a.raw_f32        = raw;
    a.rows           = c.m;
    a.n              = c.n;
    a.k              = c.k;
    a.prequantized_x = c.prequant;
    if (c.mode != P22Mode::Mix) {
        a.y        = y.at(0u, d.ybytes);
        a.y_stride = d.ys;
    }
    if (c.mode == P22Mode::Hc) {
        a.hc_fuse       = true;
        a.hc_x          = hc.at(0u, d.hbytes);
        a.hc_inj        = d.binj.view();
        a.hc_count      = 4u;
        a.hc_row_stride = d.hs;
        a.inj_stride    = 4u;
        a.y_discard     = c.y_discard;
    }
    if (c.mode == P22Mode::Mix) {
        a.hc_mix_fuse    = true;
        a.hc_mix_out     = o.at(0u, d.obytes);
        a.hc_mix_d_model = d.D;
        a.hc_mix_count   = 4u;
        if (c.from_rs) {
            a.hc_mix_from_rs = true;
            a.hc_mix_x       = d.bmx.view();
            a.hc_mix_rs      = d.bhr.view();
            a.hc_mix_w_norm  = d.bwn.view();
        } else {
            a.hc_mix_normed = d.bmx.view();
        }
    }
    return a;
}

// Enqueues the FP32 reference (reads the x_fp8 / x_scale already in d.bxq / d.bxs).
Status p22_ref(CudaStream& cs, const P22Data& d) {
    const P22Case&     c  = d.c;
    const cudaStream_t st = static_cast<cudaStream_t>(cs.raw_stream());
    prop_v22_fp8_ref_gemm<<<dim3((c.n + 15u) / 16u, (c.m + 15u) / 16u), dim3(16u, 16u), 0, st>>>(
        d.bxq.view().dev_ptr<const uint8_t>(), d.bw.view().dev_ptr<const uint8_t>(), d.bacc.view().dev_ptr<float>(),
        c.m, c.n, c.k);
    P22RefEpi p{};
    p.acc  = d.bacc.view().dev_ptr<const float>();
    p.xs   = d.bxs.view().dev_ptr<const float>();
    p.ws   = d.brs.view().dev_ptr<const float>();
    p.rows = c.m;
    p.n    = c.n;
    if (c.mode == P22Mode::Mix) {
        p.mix     = c.from_rs ? 2u : 1u;
        p.d_model = d.D;
        p.mix_out = d.bo_ref.view().dev_ptr<uint16_t>();
        if (c.from_rs) {
            p.hx = d.bmx.view().dev_ptr<const uint16_t>();
            p.rs = d.bhr.view().dev_ptr<const float>();
            p.wn = d.bwn.view().dev_ptr<const uint16_t>();
        } else {
            p.normed = d.bmx.view().dev_ptr<const uint16_t>();
        }
    } else {
        p.y = d.by_ref.view().dev_ptr<uint16_t>();
        if (c.mode == P22Mode::Hc) {
            p.hc        = d.bhc_ref.view().dev_ptr<uint16_t>();
            p.inj       = d.binj.view().dev_ptr<const uint16_t>();
            p.hc_stride = d.hs;
        }
    }
    const uint32_t cols = c.mode == P22Mode::Mix ? d.D : c.n;
    prop_v22_fp8_ref_epi<<<dim3((cols + 127u) / 128u, c.m), dim3(128u), 0, st>>>(p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : Status::Err(stator::ErrorCode::BackendError, cudaGetErrorString(e));
}

// Compares the outputs under test (y / hc_x / hc_out of buffers y, hc, o laid out like d's) against `ref` buffers
// (dense y, pristine-strided hc_x, dense hc_out). y is skipped when !cmp_y.
void p22_cmp_outputs(const P22Data& d, const Buf& y, const Buf& hc, const Buf& o, const Buf& y_ref, const Buf& hc_ref,
                     const Buf& o_ref, bool cmp_y, P22Ulp* u) {
    const P22Case& c = d.c;
    if (c.mode == P22Mode::Mix) {
        p22_cmp(u, o.as<uint16_t>(), d.D, o_ref.as<uint16_t>(), d.D, c.m, d.D);
        return;
    }
    if (cmp_y) {
        p22_cmp(u, y.as<uint16_t>(), d.ys, y_ref.as<uint16_t>(), c.n, c.m, c.n);
    }
    if (c.mode == P22Mode::Hc) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            p22_cmp(u, hc.as<uint16_t>() + uint64_t(s) * c.n, d.hs, hc_ref.as<uint16_t>() + uint64_t(s) * c.n, d.hs,
                    c.m, c.n);
        }
    }
}

// Bytes the kernel must never write: y pads + guard (or the whole poisoned y when y_discard), hc_x pads + guard,
// hc_out guard. Call after a v22 run on d's own buffers.
bool p22_untouched_ok(const P22Data& d) {
    const P22Case& c  = d.c;
    bool           ok = true;
    if (c.mode != P22Mode::Mix) {
        const std::vector<uint8_t> yi = image(d.by);
        ok                            = ok && p20_all_sentinel(yi, size_t(d.ybytes));
        if (c.mode == P22Mode::Hc && c.y_discard) {
            const uint16_t* yp = d.by.as<uint16_t>();
            for (uint64_t i = 0u; i < d.ybytes / 2u && ok; ++i) {
                ok = yp[i] == kP20Poison;
            }
        } else {
            for (uint32_t r = 0u; r < c.m && ok; ++r) {
                const size_t o = size_t(r) * d.ys * 2u + size_t(c.n) * 2u;
                ok = std::all_of(yi.begin() + std::ptrdiff_t(o), yi.begin() + std::ptrdiff_t(o + size_t(c.ypad) * 2u),
                                 [](uint8_t b) { return b == kSentinel; });
            }
        }
    }
    if (c.mode == P22Mode::Hc) {
        ok = ok && p20_all_sentinel(image(d.bhc), size_t(d.hbytes));
        for (uint32_t r = 0u; r < c.m && ok; ++r) {
            const size_t o = size_t(r) * d.hs * 2u + size_t(c.n) * 8u;
            ok             = std::memcmp(d.bhc.h() + o, d.hc_init.data() + o, size_t(c.hpad) * 2u) == 0;
        }
    }
    if (c.mode == P22Mode::Mix) {
        ok = ok && p20_all_sentinel(image(d.bo), size_t(d.obytes));
    }
    return ok;
}

std::string p22_name(const P22Case& c) {
    static constexpr const char* kMode[] = {"plain", "hc", "mix"};
    return fmt("%s m=%u n=%u k=%u ypad=%u hpad=%u pre=%d raw=%d ydisc=%d rs=%d", kMode[int(c.mode)], c.m, c.n, c.k,
               c.ypad, c.hpad, int(c.prequant), int(c.raw), int(c.y_discard), int(c.from_rs));
}

void p22_toggles() {
    struct T {
        const char* v;
        bool        enabled;
    };
    static constexpr T kT[] = {{nullptr, true}, {"1", false},  {"0", true},   {"", true},
                               {"true", false}, {"00", true},  {"yes", false}, {nullptr, true}};
    size_t bad = 0u;
    for (const T& t : kT) {
        if (t.v == nullptr) {
            unsetenv(f8r::kFp8FusedMmaV22DisableEnv);
        } else {
            setenv(f8r::kFp8FusedMmaV22DisableEnv, t.v, 1);
        }
        if (f8r::fp8_fused_mma_v22_enabled() != t.enabled) {
            ++bad;
        }
    }
    check(bad == 0u,
          "STATOR_NO_V22_FP8_FUSED_MMA re-read live (unset/1/0/\"\"/true/00/yes/unset: set && v[0] != 0 && v[0] != "
          "'0' disables) mismatches=%zu",
          bad);
}

void p22_attrs() {
    constexpr uint32_t kCap = 16u;
    uint32_t           lb[kCap], nr[kCap];
    std::fill(lb, lb + kCap, 0xFFFFFFFFu);
    std::fill(nr, nr + kCap, 0xFFFFFFFFu);
    uint32_t     n    = 0u;
    const Status st   = f8r::fp8row_v22_func_attrs_for_test(lb, nr, kCap, &n);
    uint32_t     mx_l = 0u, bad = 0u;
    std::string  regs;
    for (uint32_t i = 0u; i < std::min(n, kCap); ++i) {
        mx_l = std::max(mx_l, lb[i]);
        bad += (lb[i] != 0u || nr[i] == 0u || nr[i] > 128u) ? 1u : 0u;
        regs += fmt("%s%u", i == 0u ? "" : " ", nr[i]);
    }
    check(st.ok() && n == 10u && bad == 0u,
          "qw4_fp8row_mma_fused_v22 (5 modes x kWM {1: (128, 4) 2-stage, 2: (256, 2) 3-stage} = %u kernels): "
          "localSizeBytes == 0 (max %u) && 0 < numRegs <= 128 (regs: %s), violations=%u%s%s",
          n, mx_l, regs.c_str(), bad, st.ok() ? "" : " ", st.ok() ? "" : st.message.c_str());
}

struct P22Stats {
    size_t      cases = 0u, bad = 0u, lt_cases = 0u, lt_missing = 0u;
    P22Ulp      ref, lt;
    std::string first_bad;
};

// One direct-launcher case: v22 (+ quantizer unless prequantized) vs the FP32 reference and vs cuBLASLt
// (fp8row_gemm_mma under STATOR_NO_V22_FP8_FUSED_MMA=1 on the same quantized activations).
void p22_case(const P22Case& c, P22Stats* st) {
    P22Data        d = p22_make(c);
    const uint32_t m = c.m, n = c.n, k = c.k;
    p22_reset(d);
    ++st->cases;
    const P22Counts before = p22_counts();
    bool            h22    = false;
    Status          e22;
    if (!run_ok("prop_p22 v22 + reference", [&](CudaStream& cs) {
            if (c.prequant) {
                PROP_TRY(f8r::quantize_bf16_to_fp8_row(cs, d.bx.view(), d.bxq.at(0u, uint64_t(m) * k),
                                                       d.bxs.at(0u, uint64_t(m) * 4u), m, k));
            }
            h22 = f8r::fp8row_gemm_fused_v22(cs, p22_args(d, d.by, d.bhc, d.bo, c.raw ? d.braw.view() : BufferView{}),
                                             &e22);
            if (!e22.ok()) {
                return e22;
            }
            return p22_ref(cs, d);
        })) {
        ++st->bad;
        return;
    }
    const P22Counts dl     = p22_delta(before);
    const P22Counts expect = {c.mode == P22Mode::Plain ? 1u : 0u, c.mode == P22Mode::Hc ? 1u : 0u,
                              c.mode == P22Mode::Mix ? 1u : 0u};
    bool            ok     = h22 && dl == expect && p22_untouched_ok(d) &&
                (!c.raw || p20_all_sentinel(image(d.braw), 0u));
    const uint64_t over_ref0 = st->ref.over;
    const bool     cmp_y     = !(c.mode == P22Mode::Hc && c.y_discard);
    p22_cmp_outputs(d, d.by, d.bhc, d.bo, d.by_ref, d.bhc_ref, d.bo_ref, cmp_y, &st->ref);

    // cuBLASLt on the same x_fp8 / x_scale (hc_mix needs the raw-BF16 path: rows >= 32).
    const uint64_t over_lt0 = st->lt.over;
    if (c.mode != P22Mode::Mix || m >= 32u) {
        Buf by_lt, bhc_lt, bo_lt;
        if (c.mode != P22Mode::Mix) {
            by_lt = make_buf(d.ybytes);
        }
        if (c.mode == P22Mode::Hc) {
            bhc_lt = make_buf(d.hc_init.size());
            load(bhc_lt, d.hc_init);
        }
        if (c.mode == P22Mode::Mix) {
            bo_lt = make_buf(d.obytes);
        }
        const Buf braw_lt = make_buf(uint64_t(m) * n * 4u);
        bool      hlt     = false;
        Status    elt;
        setenv(f8r::kFp8FusedMmaV22DisableEnv, "1", 1);
        const P22Counts b_lt  = p22_counts();
        const bool      lt_ok = run_ok("prop_p22 cuBLASLt", [&](CudaStream& cs) {
            f8r::Fp8RowGemvArgs la = p22_args(d, by_lt, bhc_lt, bo_lt, braw_lt.view());
            la.prequantized_x      = true;
            hlt                    = f8r::fp8row_gemm_mma(cs, la, &elt);
            return elt;
        });
        unsetenv(f8r::kFp8FusedMmaV22DisableEnv);
        ok = ok && lt_ok && p22_delta(b_lt) == P22Counts{};
        if (lt_ok && hlt) {
            ++st->lt_cases;
            // v22 vs cuBLASLt: identical (ys / hs-strided) layouts on both sides.
            if (c.mode == P22Mode::Mix) {
                p22_cmp(&st->lt, d.bo.as<uint16_t>(), d.D, bo_lt.as<uint16_t>(), d.D, m, d.D);
            } else {
                if (cmp_y) {
                    p22_cmp(&st->lt, d.by.as<uint16_t>(), d.ys, by_lt.as<uint16_t>(), d.ys, m, n);
                }
                if (c.mode == P22Mode::Hc) {
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        p22_cmp(&st->lt, d.bhc.as<uint16_t>() + uint64_t(s) * n, d.hs,
                                bhc_lt.as<uint16_t>() + uint64_t(s) * n, d.hs, m, n);
                    }
                }
            }
        } else if (!c.tail) {
            ++st->lt_missing;
        }
    }
    if (!ok) {
        ++st->bad;
    }
    if ((!ok || st->ref.over != over_ref0 || st->lt.over != over_lt0) && st->first_bad.empty()) {
        st->first_bad = fmt(" (first: %s h22=%d d=%llu/%llu/%llu)", p22_name(c).c_str(), int(h22),
                            static_cast<unsigned long long>(dl[0]), static_cast<unsigned long long>(dl[1]),
                            static_cast<unsigned long long>(dl[2]));
    }
}

void p22_report(const char* what, const P22Stats& st) {
    check(st.bad == 0u && st.cases > 0u && st.ref.over == 0u && st.ref.max <= 2u && st.lt.over == 0u &&
              st.lt.max <= 2u && st.lt_missing == 0u && st.lt_cases > 0u,
          "fp8row_gemm_fused_v22 %s: %zu cases, max ULP vs FP32 ref = %u (%llu elems > 2 of %llu), vs cuBLASLt = %u "
          "(%llu > 2 of %llu, %zu cases, %zu non-tail declines); handled + 1 launch + guards/pads/raw untouched: "
          "bad=%zu%s",
          what, st.cases, st.ref.max, static_cast<unsigned long long>(st.ref.over),
          static_cast<unsigned long long>(st.ref.n), st.lt.max, static_cast<unsigned long long>(st.lt.over),
          static_cast<unsigned long long>(st.lt.n), st.lt_cases, st.lt_missing, st.bad, st.first_bad.c_str());
}

void p22_shapes_and_modes() {
    // Plain y: every N in {256, 512, 2048, 4096, 8192}, K in {128, 2048, 4096, 8192}, M in {16, 32, 64, 129, 512,
    // 2048} + tails (M / N / K not multiples of the tile), odd / padded y strides, prequantized or not, raw_f32 given
    // (sentinel, must stay untouched) or empty.
    const std::vector<P22Case> plain = {
        p22_plain(16u, 256u, 128u, 0u, false, true),     p22_plain(32u, 512u, 2048u, 3u, true, false),
        p22_plain(64u, 2048u, 4096u, 0u, false, false),  p22_plain(129u, 2048u, 8192u, 8u, true, false),
        p22_plain(512u, 4096u, 4096u, 0u, false, false), p22_plain(2048u, 4096u, 2048u, 0u, true, false),
        p22_plain(256u, 8192u, 2048u, 0u, false, true),  p22_plain(2048u, 2048u, 128u, 0u, false, false),
        p22_plain(16u, 8192u, 8192u, 8u, false, false),  p22_plain(32u, 4096u, 128u, 0u, true, true),
        p22_plain(64u, 512u, 8192u, 3u, false, false),   p22_plain(129u, 256u, 4096u, 0u, true, false),
        p22_plain(512u, 2048u, 2048u, 0u, false, true),  p22_plain(2048u, 256u, 8192u, 0u, false, false),
        p22_plain(129u, 8192u, 128u, 0u, false, false),  p22_plain(17u, 272u, 48u, 3u, false, true, true),
        p22_plain(31u, 2064u, 80u, 0u, true, false, true), p22_plain(65u, 528u, 16u, 8u, false, false, true),
    };
    // HcWrite (HC = 4): y_discard (y poisoned, must stay poisoned) and y kept; Qwen4 o_proj / out_proj shapes, odd
    // hc_row_stride (2-byte hc_x path), tails.
    const std::vector<P22Case> hc = {
        p22_hc(16u, 256u, 128u, 0u, 0u, false, true, true),     p22_hc(32u, 2048u, 2048u, 0u, 0u, true, false, true),
        p22_hc(64u, 2048u, 4096u, 0u, 0u, false, false, false), p22_hc(64u, 2048u, 4096u, 8u, 0u, false, false, true),
        p22_hc(129u, 512u, 256u, 3u, 0u, false, true, true),    p22_hc(512u, 2048u, 2048u, 0u, 0u, true, false, true),
        p22_hc(2048u, 2048u, 128u, 0u, 0u, false, false, true),
        p22_hc(33u, 272u, 48u, 0u, 3u, false, false, true, true),
        p22_hc(33u, 272u, 48u, 3u, 3u, true, false, false, true),
    };
    // hc_mix (HC = 4): D in {512, 2048} + tail D = 1032 (partial 32-column tile), K in {128, 256, 2048} + tail 48,
    // normed and from_rs, raw_f32 sentinel (untouched).
    const std::vector<P22Case> mix = {
        p22_mix(16u, 512u, 128u, true, false, true),    p22_mix(32u, 2048u, 256u, false, true, false),
        p22_mix(64u, 2048u, 2048u, true, false, false), p22_mix(129u, 512u, 256u, false, false, true),
        p22_mix(512u, 2048u, 256u, true, true, false),  p22_mix(2048u, 512u, 128u, false, false, false),
        p22_mix(2048u, 2048u, 128u, true, false, true), p22_mix(33u, 1032u, 48u, true, false, false, true),
        p22_mix(129u, 1032u, 256u, false, true, true, true),
    };
    P22Stats sp, sh, sm;
    for (const P22Case& c : plain) {
        p22_case(c, &sp);
    }
    p22_report("plain y (M 16..2048, N 256..8192, K 16..8192, tails, padded y, prequant / raw on-off)", sp);
    for (const P22Case& c : hc) {
        p22_case(c, &sh);
    }
    p22_report("HcWrite HC=4 (y_discard: y stays BF16-NaN poisoned; y kept; odd hc_row_stride; tails)", sh);
    for (const P22Case& c : mix) {
        p22_case(c, &sm);
    }
    p22_report("hw.up + hc_mix HC=4 (normed / from_rs, D 512 / 2048 / 1032, raw_f32 untouched)", sm);
}

// Every decline returns false with an OK status, launches nothing and touches no byte of any view.
void p22_declines() {
    P22Data dp = p22_make(p22_plain(16u, 256u, 128u, 0u, false, false));
    P22Data dh = p22_make(p22_hc(16u, 256u, 128u, 0u, 0u, false, false, false));
    struct Decl {
        const char*                               what;
        bool                                      hc;
        bool                                      env;
        std::function<void(f8r::Fp8RowGemvArgs&)> mut;
    };
    const std::vector<Decl> kDecl = {
        {"rows=15", false, false, [](f8r::Fp8RowGemvArgs& a) { a.rows = 15u; }},
        {"out_f32", false, false, [](f8r::Fp8RowGemvArgs& a) { a.out_f32 = true; }},
        {"n%16=8", false, false, [](f8r::Fp8RowGemvArgs& a) { a.n = 248u; }},
        {"k%16=8", false, false, [](f8r::Fp8RowGemvArgs& a) { a.k = 120u; }},
        {"hc_count=2", true, false, [](f8r::Fp8RowGemvArgs& a) { a.hc_count = 2u; }},
        {"x_fp8+4B", false, false, [&dp](f8r::Fp8RowGemvArgs& a) { a.x_fp8 = dp.bxq.at(4u, 16u * 128u); }},
        {"y overlaps w", false, false, [&dp](f8r::Fp8RowGemvArgs& a) { a.y = dp.bw.at(0u, dp.ybytes); }},
        {"STATOR_NO_V22_FP8_FUSED_MMA=1", true, true, [](f8r::Fp8RowGemvArgs&) {}},
    };
    size_t      bad = 0u;
    std::string fails;
    for (const Decl& t : kDecl) {
        P22Data& d = t.hc ? dh : dp;
        p22_reset(d);
        const std::vector<uint8_t> iy = image(d.by), iq = image(d.bxq), is = image(d.bxs), iw = image(d.bw);
        const std::vector<uint8_t> ih = t.hc ? image(d.bhc) : std::vector<uint8_t>{};
        if (t.env) {
            setenv(f8r::kFp8FusedMmaV22DisableEnv, "1", 1);
        }
        const P22Counts before = p22_counts();
        bool            h      = true;
        Status          e;
        const bool      ran = run_ok("prop_p22 decline", [&](CudaStream& cs) {
            f8r::Fp8RowGemvArgs a = p22_args(d, d.by, d.bhc, d.bo, BufferView{});
            t.mut(a);
            h = f8r::fp8row_gemm_fused_v22(cs, a, &e);
            return Status::Ok();
        });
        if (t.env) {
            unsetenv(f8r::kFp8FusedMmaV22DisableEnv);
        }
        const bool ok = ran && !h && e.ok() && p22_delta(before) == P22Counts{} && image(d.by) == iy &&
                        image(d.bxq) == iq && image(d.bxs) == is && image(d.bw) == iw &&
                        (!t.hc || image(d.bhc) == ih);
        if (!ok) {
            ++bad;
            fails += fmt(" %s", t.what);
        }
    }
    check(bad == 0u,
          "fp8row_gemm_fused_v22 declines (rows < 16, out_f32, n %% 16, k %% 16, hc_count != 4, misaligned x_fp8, y "
          "overlapping w, STATOR_NO_V22_FP8_FUSED_MMA=1): false + OK status, 0 launches, 0 bytes touched; bad=%zu%s",
          bad, fails.c_str());
}

// fp8row_gemm_mma once on d's own buffers (outputs reset first); returns the v22 launch delta (all modes).
bool p22_mma_call(P22Data& d, bool* handled, uint64_t* dv22) {
    p22_reset(d);
    const P22Counts before = p22_counts();
    Status          e;
    *handled = false;
    if (!run_ok("prop_p22 fp8row_gemm_mma", [&](CudaStream& cs) {
            *handled = f8r::fp8row_gemm_mma(cs, p22_args(d, d.by, d.bhc, d.bo, d.braw.view()), &e);
            return e;
        })) {
        return false;
    }
    const P22Counts dl = p22_delta(before);
    *dv22              = dl[0] + dl[1] + dl[2];
    return true;
}

// fp8row_gemm_mma outputs vs the FP32 reference (<= 2 ULP); y compared unless discarded. y_discard + v22 => y still
// fully poisoned (never written, not even by an autotune rep).
bool p22_mma_matches(const P22Data& d, bool v22_ran, P22Ulp* u) {
    const P22Case& c     = d.c;
    const bool     cmp_y = !(c.mode == P22Mode::Hc && c.y_discard);
    const uint64_t over0 = u->over;
    p22_cmp_outputs(d, d.by, d.bhc, d.bo, d.by_ref, d.bhc_ref, d.bo_ref, cmp_y, u);
    bool ok = u->over == over0;
    if (c.mode == P22Mode::Hc && c.y_discard && v22_ran) {
        ok = ok && p22_untouched_ok(d);
    }
    return ok;
}

void p22_autotune_and_live_toggle() {
    size_t      bad_force = 0u, bad_toggle = 0u, bad_tune = 0u, tuned = 0u, tuned_v22 = 0u;
    P22Ulp      u_force, u_toggle, u_tune;
    std::string first;
    auto        note = [&first](const P22Case& c, const char* stage) {
        if (first.empty()) {
            first = fmt(" (first: %s at %s)", p22_name(c).c_str(), stage);
        }
    };
    // Quantize (prequant) + FP32 reference once per data set.
    auto prep = [](P22Data& d) {
        return run_ok("prop_p22 quant + reference", [&](CudaStream& cs) {
            PROP_TRY(f8r::quantize_bf16_to_fp8_row(cs, d.bx.view(), d.bxq.at(0u, uint64_t(d.c.m) * d.c.k),
                                                   d.bxs.at(0u, uint64_t(d.c.m) * 4u), d.c.m, d.c.k));
            return p22_ref(cs, d);
        });
    };

    // (1) STATOR_V22_FP8_FUSED_FORCE=1 => v22 for every call fp8row_gemm_mma would handle; (2) the rollback flag set
    // live wins over FORCE (cuBLASLt, 0 launches) and unsetting it resumes v22 immediately.
    setenv(f8r::kFp8FusedMmaV22ForceEnv, "1", 1);
    for (const uint32_t m : {16u, 32u, 129u}) {
        const std::vector<P22Case> cases = {p22_plain(m, 512u, 256u, 0u, true, true),
                                            p22_hc(m, 512u, 256u, 0u, 0u, true, true, true),
                                            p22_mix(m, 512u, 128u, true, true, true)};
        for (const P22Case& c : cases) {
            P22Data d = p22_make(c);
            if (!prep(d)) {
                ++bad_force;
                continue;
            }
            // hc_mix_fuse needs the raw-BF16 path (rows >= 32): below that fp8row_gemm_mma declines before v22.
            const bool expect = !(c.mode == P22Mode::Mix && m < 32u);
            bool       h      = false;
            uint64_t   dv     = 0u;
            if (!p22_mma_call(d, &h, &dv) || h != expect || dv != (expect ? 1u : 0u) ||
                (expect ? !p22_mma_matches(d, true, &u_force) : !p20_all_sentinel(image(d.bo), 0u))) {
                ++bad_force;
                note(c, "FORCE");
            }
            if (!expect) {
                continue;
            }
            setenv(f8r::kFp8FusedMmaV22DisableEnv, "1", 1);
            const bool r2 = p22_mma_call(d, &h, &dv);
            unsetenv(f8r::kFp8FusedMmaV22DisableEnv);
            if (!r2 || !h || dv != 0u || !p22_mma_matches(d, false, &u_toggle)) {
                ++bad_toggle;
                note(c, "NO_V22=1 live");
            }
            if (!p22_mma_call(d, &h, &dv) || !h || dv != 1u || !p22_mma_matches(d, true, &u_toggle)) {
                ++bad_toggle;
                note(c, "NO_V22 unset live");
            }
        }
    }
    unsetenv(f8r::kFp8FusedMmaV22ForceEnv);
    check(bad_force == 0u && u_force.max <= 2u,
          "fp8row_gemm_mma + STATOR_V22_FP8_FUSED_FORCE=1 (M 16 / 32 / 129; plain, HcWrite + y_discard, hc_mix "
          "from_rs): v22 launched once, y stays poisoned, <= 2 ULP vs FP32 ref (max %u over %llu); hc_mix M=16 "
          "declined untouched; bad=%zu%s",
          u_force.max, static_cast<unsigned long long>(u_force.n), bad_force, first.c_str());
    check(bad_toggle == 0u && u_toggle.max <= 2u,
          "STATOR_NO_V22_FP8_FUSED_MMA live over FORCE: =1 => cuBLASLt (0 v22 launches, <= 2 ULP), unset => v22 "
          "resumes on the next call (max ULP %u); bad=%zu%s",
          u_toggle.max, bad_toggle, first.c_str());

    // (3) Production autotuning (FORCE unset, STATOR_NO_V11_FP8_AUTOTUNE unset).
    // (3a) rows < kFp8FusedMmaV22AutoMinRows (512) OR min(n, k) < 256 never consider v22 in autotune: cuBLASLt on
    // both calls (0 v22 launches), which keeps legacy 0-bit contracts (prop_qwen4_prefill P16b at rows <= 256 and
    // prop_batch_longctx small-dim h=128 chunk invariance across 256..8192) intact.
    unsetenv(f8r::kFp8AutotuneDisableEnv);
    size_t bad_small = 0u;
    for (const P22Case& c : {p22_plain(256u, 2048u, 2048u, 0u, true, true),
                             p22_hc(256u, 2048u, 256u, 0u, 0u, true, true, true),
                             p22_mix(256u, 2048u, 256u, true, true, true),
                             p22_plain(1024u, 128u, 128u, 0u, true, true),
                             p22_hc(1024u, 256u, 128u, 0u, 0u, true, true, true),
                             p22_mix(1024u, 128u, 64u, true, true, true)}) {
        P22Data d = p22_make(c);
        if (!prep(d)) {
            ++bad_small;
            continue;
        }
        for (int call = 0; call < 2; ++call) {
            bool     h  = false;
            uint64_t dv = 0u;
            if (!p22_mma_call(d, &h, &dv) || !h || dv != 0u || !p22_mma_matches(d, false, &u_tune)) {
                ++bad_small;
                note(c, call == 0 ? "below auto threshold call 1" : "below auto threshold call 2");
            }
        }
    }
    check(bad_small == 0u,
          "fp8row_gemm_mma autotune below thresholds (M=256 < %u or min(N,K) < 256; plain, HcWrite + y_discard, "
          "hc_mix): stays on cuBLASLt (0 v22 launches) on every call; bad=%zu%s",
          f8r::kFp8FusedMmaV22AutoMinRows, bad_small, first.c_str());

    // (3b) rows >= kFp8FusedMmaV22AutoMinRows: the first call runs the per-(rows, n, k, mode) head-to-head (HcWrite on
    // dummy buffers: (A) temp at rows 512 / 513 x n 2048, (B) carved from raw_f32 at rows 2048 x n 2048 and 512 x n
    // 8192 (128-row carve)) and must apply HcWrite exactly once and never write a discarded y; the second call reuses
    // the cached decision. Every shape passes raw_f32: on sm_121a cuBLASLt OUTER_VEC_32F is NOT_SUPPORTED, so without
    // raw_f32 fp8row_gemm_mma would decline (h1 == false). With raw_f32 at rows >= 512, (B) always fits >= 128 rows,
    // so branch (C) is unreachable here.
    const std::vector<P22Case> tune = {
        p22_plain(512u, 2048u, 2048u, 0u, true, true),
        p22_plain(513u, 2048u, 2048u, 0u, true, true),
        p22_hc(512u, 2048u, 2048u, 0u, 0u, true, true, true),
        p22_hc(513u, 2048u, 2048u, 0u, 0u, true, true, true),
        p22_hc(2048u, 2048u, 128u, 0u, 0u, true, true, true),
        p22_hc(512u, 8192u, 128u, 0u, 0u, true, true, true),
        p22_hc(512u, 2048u, 256u, 0u, 0u, true, true, false),
        p22_mix(512u, 512u, 256u, true, true, true),
        p22_mix(513u, 2048u, 256u, true, true, true),
    };
    static_assert(f8r::kFp8FusedMmaV22AutoMinRows == 512u, "p22 (3b) shapes assume the 512-row v22 autotune gate");
    for (const P22Case& c : tune) {
        P22Data d = p22_make(c);
        if (!prep(d)) {
            ++bad_tune;
            continue;
        }
        bool     h1 = false, h2 = false;
        uint64_t d1 = 0u, d2 = 0u;
        if (!p22_mma_call(d, &h1, &d1) || !h1 || d1 > 1u || !p22_mma_matches(d, d1 == 1u, &u_tune)) {
            ++bad_tune;
            note(c, "autotune call 1");
        }
        if (!p22_mma_call(d, &h2, &d2) || !h2 || d2 != d1 || !p22_mma_matches(d, d2 == 1u, &u_tune)) {
            ++bad_tune;
            note(c, "autotune call 2 (cached)");
        }
        ++tuned;
        tuned_v22 += d1 == 1u ? 1u : 0u;
    }
    setenv(f8r::kFp8AutotuneDisableEnv, "1", 1);
    check(bad_tune == 0u && tuned == tune.size() && u_tune.max <= 2u,
          "fp8row_gemm_mma production autotune (M 512..2048; plain, HcWrite + y_discard / kept, hc_mix from_rs): "
          "handled, hc_x updated exactly once (<= 2 ULP vs FP32 ref, max %u over %llu), discarded y untouched when "
          "v22 wins, 2nd call == cached decision; %zu shapes, %zu chose v22; bad=%zu%s",
          u_tune.max, static_cast<unsigned long long>(u_tune.n), tuned, tuned_v22, bad_tune, first.c_str());
}

void prop_p22_fp8_fused_mma() {
    section("P22_fp8_fused_mma: v0.22 qw4_fp8row_mma_fused_v22 (live toggle, LOCAL==0, REG<=128, <= 2 BF16 ULP vs "
            "FP32 ref + cuBLASLt over plain / HcWrite / hc_mix, y_discard, guards, declines, FORCE, autotune)");
    const EnvSave sv_v22(f8r::kFp8FusedMmaV22DisableEnv);
    const EnvSave sv_force(f8r::kFp8FusedMmaV22ForceEnv);
    const EnvSave sv_at(f8r::kFp8AutotuneDisableEnv);
    const EnvSave sv_v20(f8r::kHcEpiV2DisableEnv);
    const EnvSave sv_tc(f8r::kTcDisableEnv);
    const EnvSave sv_hcf(f8r::kHcFuseDisableEnv);
    const EnvSave sv_ov(f8r::kOuterVecDisableEnv);
    const EnvSave sv_rb("STATOR_NO_V14_FP8_RAW_BF16");
    const EnvSave sv_e2("STATOR_NO_V19_FP8_EPILOGUE_V2");
    const EnvSave sv_qr("STATOR_NO_V13_FP8_QUANT_REG");
    unsetenv(f8r::kFp8FusedMmaV22DisableEnv);
    unsetenv(f8r::kFp8FusedMmaV22ForceEnv);
    unsetenv(f8r::kHcEpiV2DisableEnv); // y_discard is honoured only on the HC_EPI_V2 path
    unsetenv(f8r::kTcDisableEnv);
    unsetenv(f8r::kHcFuseDisableEnv);
    unsetenv(f8r::kOuterVecDisableEnv);
    unsetenv("STATOR_NO_V14_FP8_RAW_BF16");
    unsetenv("STATOR_NO_V19_FP8_EPILOGUE_V2");
    unsetenv("STATOR_NO_V13_FP8_QUANT_REG");
    setenv(f8r::kFp8AutotuneDisableEnv, "1", 1); // deterministic heuristic cuBLASLt baseline (p22_autotune unsets it)
    p22_toggles();
    p22_attrs();
    const stator::DeviceCapabilities& caps = g_gpu->dev->caps();
    if (caps.sm_major * 10 + caps.sm_minor < 89) {
        std::printf("  SKIP: sm_%d%d < sm_89 (no FP8 mma.sync) -- v22 numerics not run\n", caps.sm_major,
                    caps.sm_minor);
        return;
    }
    p22_shapes_and_modes();
    p22_declines();
    p22_autotune_and_live_toggle();
}

bool parse_u64(const char* s, uint64_t* out) {
    char*                    end = nullptr;
    const unsigned long long v   = std::strtoull(s, &end, 0);
    if (end == s || *end != '\0') {
        return false;
    }
    *out = uint64_t(v);
    return true;
}

} // namespace

// =================================================================================================================
// main
// =================================================================================================================
int main(int argc, char** argv) {
    uint64_t seed = kDefaultSeed;
    if (const char* env = std::getenv("STATOR_PROP_SEED")) {
        if (!parse_u64(env, &seed)) {
            std::fprintf(stderr, "STATOR_PROP_SEED: not an unsigned integer: '%s'\n", env);
            return 2;
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64(argv[++i], &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", argv[i]);
                return 2;
            }
        } else if (a.rfind("--seed=", 0) == 0) {
            if (!parse_u64(a.c_str() + 7, &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", a.c_str() + 7);
                return 2;
            }
        } else if (a != "--gpu") {
            std::fprintf(stderr, "usage: %s [--seed <u64>]   (or STATOR_PROP_SEED=<u64>)\n", argv[0]);
            return 2;
        }
    }
    g_seed  = seed;
    g_rng.s = seed;
    std::printf("=== stator Qwen4 kernel property suite (tests/property/prop_qwen4_kernels) ===\n");
    std::printf("seed = 0x%016" PRIx64 "  (reproduce: --seed 0x%016" PRIx64 " or STATOR_PROP_SEED)\n", seed, seed);

    // 1. Pure-CPU checks.
    cpu_philox_kat();
    cpu_u01();
    cpu_e4m3_bf16_ref();
    cpu_ple_ids();

    // 2. Device probe: no device -> 77 unless a CPU check failed.
    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices) -- GPU properties not run\n",
                    pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess", n_dev);
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    Gpu gpu;
    g_gpu     = &gpu;
    Status st = CudaDevice::create(&gpu.dev, 0);
    if (!st.ok() || gpu.dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s) -- GPU properties not run\n", st.message.c_str());
        (void)cudaGetLastError();
        g_gpu = nullptr;
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    st = CudaStream::create(*gpu.dev, &gpu.stream);
    if (st.ok()) {
        st = gpu.k.init(*gpu.dev);
    }
    if (!st.ok()) {
        check(false, "GPU setup (CudaStream::create / Qwen4Kernels::init): %s", st.message.c_str());
        gpu.stream.reset();
        g_gpu = nullptr;
        print_summary();
        return 1;
    }
    const stator::DeviceCapabilities& caps = gpu.dev->caps();
    std::printf("Device: %s (sm_%d%d)\n", caps.name.c_str(), caps.sm_major, caps.sm_minor);

    // 3. GPU properties.
    prop_philox_fill();
    prop_e4m3_exhaustive();
    prop_fp8b128();
    prop_bf16_gemv();
    prop_moe_layer();
    prop_norms();
    prop_hc();
    prop_rope();
    prop_gdn();
    prop_gdn_vec_vs_scalar();
    prop_gdn_v11_fast_and_rollback();
    prop_qsa();
    prop_attn();
    prop_ple();
    prop_sampling_exact();
    prop_mode_b();
    prop_v12_tc_prefill();
    prop_p17_gdn();
    prop_p18_qsa();
    prop_p20_hc_epi();
    prop_p21_gdn_fuse();
    prop_p22_fp8_fused_mma();

    print_summary();
    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    gpu.stream.reset();
    gpu.dev.reset();
    g_gpu = nullptr;
    return g_failures == 0 ? 0 : 1;
}
