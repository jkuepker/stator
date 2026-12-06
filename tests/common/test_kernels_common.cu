// tests/common/test_kernels_common.cu — unit tests for the family-agnostic `st_*` sampler kernels
// (src/kernels/sampler_exact.cu + kernel_dispatch.cpp). Self-contained: no model-family headers or constants.
//
// CPU-only checks run first (Philox4x32-10 Random123 KAT on a CPU twin of the device round code, u01 bounds).
// GPU checks need a CUDA device; without one the test returns 77 (ctest SKIP_RETURN_CODE) unless a CPU check failed.
// Exit code: 0 = all passed, 1 = any failure, 77 = skipped (no device).

#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace stator;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

constexpr uint32_t kTagAccept = 0x41434350u; // 'ACCP'
constexpr uint32_t kTagResid  = 0x52455344u; // 'RESD'
constexpr uint32_t kTagBonus  = 0x424F4E53u; // 'BONS'

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& name, const std::string& detail = std::string()) {
    ++g_checks;
    if (ok) {
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("FAIL %s%s%s\n", name.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    }
    std::fflush(stdout);
}

std::string fmt(const char* f, double a, double b = 0.0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), f, a, b);
    return std::string(buf);
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU twins of the device PRNG (line-for-line copy of st_philox4x32_10 / st_u01 / st_gumbel)
// ---------------------------------------------------------------------------------------------------------------------
struct Ph4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};

Ph4 cpu_philox4x32_10(Ph4 ctr, uint32_t k0, uint32_t k1) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(ctr.x);
        const uint64_t p1  = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(ctr.z);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        const Ph4      nx  = {hi1 ^ ctr.y ^ k0, lo1, hi0 ^ ctr.w ^ k1, lo0};
        ctr                = nx;
        k0 += kW0;
        k1 += kW1;
    }
    return ctr;
}

// .x word of philox(ctr = (c0, c1, c2, c3), key = (uint32(seed), uint32(seed >> 32))).
uint32_t cpu_px(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t seed) {
    const Ph4 c = {c0, c1, c2, c3};
    return cpu_philox4x32_10(c, static_cast<uint32_t>(seed & 0xFFFFFFFFull), static_cast<uint32_t>(seed >> 32)).x;
}

// Exact on any host (product and sum are exactly representable): (x >> 9) * 2^-23 + 2^-24.
float cpu_u01(uint32_t x) { return static_cast<float>(x >> 9) * 1.1920928955078125e-7f + 5.9604644775390625e-8f; }

float cpu_gumbel(uint32_t x) { return -std::log(-std::log(cpu_u01(x))); }

uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

void test_cpu_philox_kat() {
    struct Kat {
        Ph4      ctr;
        uint32_t k0;
        uint32_t k1;
        Ph4      expect;
    };
    const Kat kats[3] = {
        {{0u, 0u, 0u, 0u}, 0u, 0u, {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
        {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
         0xffffffffu,
         0xffffffffu,
         {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
        {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
         0xa4093822u,
         0x299f31d0u,
         {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}},
    };
    for (int k = 0; k < 3; ++k) {
        const Ph4  r  = cpu_philox4x32_10(kats[k].ctr, kats[k].k0, kats[k].k1);
        const bool ok = r.x == kats[k].expect.x && r.y == kats[k].expect.y && r.z == kats[k].expect.z &&
                        r.w == kats[k].expect.w;
        char       d[160];
        std::snprintf(d, sizeof(d), "got %08x %08x %08x %08x", r.x, r.y, r.z, r.w);
        check(ok, "cpu philox4x32-10 KAT #" + std::to_string(k), d);
    }
}

void test_cpu_u01() {
    const float lo = cpu_u01(0u);
    const float hi = cpu_u01(0xFFFFFFFFu);
    check(lo > 0.0f && lo < 1.0f && lo == 5.9604644775390625e-8f, "cpu u01(0) == 2^-24 strictly inside (0,1)");
    check(hi > 0.0f && hi < 1.0f && f2u(hi) == 0x3F7FFFFFu, "cpu u01(0xFFFFFFFF) == 1 - 2^-24 strictly inside (0,1)");
    check(std::isfinite(cpu_gumbel(0u)) && std::isfinite(cpu_gumbel(0xFFFFFFFFu)), "cpu gumbel finite at both ends");
    // Documented reason for the 23-bit lattice: the 24-bit (x >> 8) * 2^-24 + 2^-25 form rounds to 1.0f at the top.
    const float naive_top = static_cast<float>(0xFFFFFFFFu >> 8) * 5.9604644775390625e-8f + 2.98023223876953125e-8f;
    check(naive_top == 1.0f, "cpu 24-bit u01 lattice top rounds to 1.0f (why the 23-bit lattice is used)");
    bool lattice_ok = true;
    std::mt19937_64 rng(12345u);
    for (int i = 0; i < 4096; ++i) {
        const uint32_t x = static_cast<uint32_t>(rng());
        const double   v = static_cast<double>(cpu_u01(x)) * 16777216.0; // (2k + 1) exactly
        const double   k = (v - 1.0) * 0.5;
        if (!(v > 0.0 && v < 16777216.0 && k == std::floor(k) && k == static_cast<double>(x >> 9))) {
            lattice_ok = false;
        }
    }
    check(lattice_ok, "cpu u01 values are exactly (2k+1) * 2^-24 with k = x >> 9");
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU references
// ---------------------------------------------------------------------------------------------------------------------
bool cpu_better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = std::isnan(va);
    const bool nb = std::isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// Greedy reference without softcap (exact comparison semantics).
uint32_t cpu_greedy(const float* row, uint32_t vocab) {
    float    bv = kNaN;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < vocab; ++i) {
        if (cpu_better(row[i], i, bv, bi)) {
            bv = row[i];
            bi = i;
        }
    }
    return bi == 0xFFFFFFFFu ? 0u : bi;
}

// FP64 filtered softmax (softcap -> /T -> top_k -> top_p -> min_p -> normalise). `margin` receives the smallest
// distance of any filter decision from its threshold (top_k gap in z, top_p cumulative fraction, min_p ratio): if it
// is tiny, FP32 and FP64 may legitimately disagree on the kept set.
std::vector<double> ref_probs(const float* logits, uint32_t vocab, float cap, float temp, int32_t top_k, float top_p,
                              float min_p, double* margin) {
    std::vector<double>   z(vocab, 0.0);
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < vocab; ++i) {
        const float l = logits[i];
        if (std::isnan(l)) {
            continue;
        }
        double x = static_cast<double>(l);
        if (cap > 0.0f) {
            x = static_cast<double>(cap) * std::tanh(x / static_cast<double>(cap));
        }
        z[i] = x / static_cast<double>(temp);
        ids.push_back(i);
    }
    std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return z[a] > z[b] || (z[a] == z[b] && a < b); });
    double mg = std::numeric_limits<double>::infinity();
    if (top_k > 0 && static_cast<size_t>(top_k) < ids.size()) {
        const size_t k = static_cast<size_t>(top_k);
        mg             = std::min(mg, z[ids[k - 1]] - z[ids[k]]);
        ids.resize(k);
    }
    std::vector<double> p(vocab, 0.0);
    if (ids.empty()) {
        if (margin != nullptr) {
            *margin = mg;
        }
        return p;
    }
    const double        zmax = z[ids[0]];
    std::vector<double> e(vocab, 0.0);
    double              z1 = 0.0;
    for (uint32_t i : ids) {
        e[i] = std::exp(z[i] - zmax);
        z1 += e[i];
    }
    if (top_p < 1.0f) {
        double cum  = 0.0;
        size_t keep = ids.size();
        for (size_t j = 0; j < ids.size(); ++j) {
            cum += e[ids[j]];
            const double frac = cum / z1;
            mg                = std::min(mg, std::fabs(frac - static_cast<double>(top_p)));
            if (frac >= static_cast<double>(top_p)) {
                keep = j + 1;
                while (keep < ids.size() && z[ids[keep]] == z[ids[j]]) {
                    ++keep;
                }
                break;
            }
        }
        ids.resize(keep);
    }
    if (min_p > 0.0f) {
        std::vector<uint32_t> kept;
        for (uint32_t i : ids) {
            mg = std::min(mg, std::fabs(e[i] - static_cast<double>(min_p)));
            if (e[i] >= static_cast<double>(min_p)) {
                kept.push_back(i);
            }
        }
        ids.swap(kept);
    }
    double zs = 0.0;
    for (uint32_t i : ids) {
        zs += e[i];
    }
    for (uint32_t i : ids) {
        p[i] = e[i] / zs;
    }
    if (margin != nullptr) {
        *margin = mg;
    }
    return p;
}

double tv_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        s += std::fabs(a[i] - b[i]);
    }
    return 0.5 * s;
}

double u01_host(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0); }

float urand(std::mt19937_64& rng, float lo, float hi) {
    return static_cast<float>(static_cast<double>(lo) + (static_cast<double>(hi) - lo) * u01_host(rng));
}

// Inverse-CDF draw from a (not necessarily normalised) non-negative weight vector.
int32_t host_draw(std::mt19937_64& rng, const std::vector<double>& w) {
    double tot = 0.0;
    for (double v : w) {
        tot += v;
    }
    const double u   = u01_host(rng) * tot;
    double       cum = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
        cum += w[i];
        if (u < cum) {
            return static_cast<int32_t>(i);
        }
    }
    for (size_t i = w.size(); i-- > 0;) {
        if (w[i] > 0.0) {
            return static_cast<int32_t>(i);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU harness
// ---------------------------------------------------------------------------------------------------------------------
struct Gpu {
    CudaDevice* dev;
    CudaStream* stream;
};

CudaBuffer must_alloc(CudaDevice& dev, uint64_t bytes) {
    CudaBuffer   b;
    const Status st = dev.alloc_managed(bytes, 256, &b);
    if (!st.ok() || b.host_ptr == nullptr || b.dev_addr == 0) {
        std::fprintf(stderr, "FATAL: alloc_managed(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.host_ptr, 0, static_cast<size_t>(bytes));
    return b;
}

void must_sync(CudaStream& s, const char* what) {
    const Status      st = s.synchronize();
    const cudaError_t e  = cudaGetLastError();
    if (!st.ok() || e != cudaSuccess) {
        std::fprintf(stderr, "FATAL: synchronize after %s: status='%s' cuda=%s\n", what, st.message.c_str(),
                     cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* hp(const CudaBuffer& b) {
    return static_cast<T*>(b.host_ptr);
}

CudaBuffer make_f32(CudaDevice& dev, const std::vector<float>& v) {
    CudaBuffer b = must_alloc(dev, static_cast<uint64_t>(v.size()) * 4u);
    std::memcpy(b.host_ptr, v.data(), v.size() * sizeof(float));
    return b;
}

SamplerDispatchParams make_params(const BufferView& logits, const BufferView& tokens, uint32_t rows,
                                  uint32_t vocab_real, uint32_t stride) {
    SamplerDispatchParams p;
    p.logits_f32     = logits;
    p.out_tokens_i32 = tokens;
    p.rows           = rows;
    p.vocab_real     = vocab_real;
    p.vocab_stride   = stride;
    return p;
}

bool dispatch_ok(const Status& st, const std::string& what) {
    if (!st.ok()) {
        check(false, what + " dispatch", st.message);
        return false;
    }
    return true;
}

void prefill_slot(TokenFeedbackSlot* s) {
    for (uint32_t j = 0; j < kMaxTokensPerStep; ++j) {
        s->token_ids[j] = 77;
    }
    s->num_emitted      = 99u;
    s->seq_id           = 0xABCD1234u;
    s->step_index       = 0x00005678u;
    s->flags            = 0x1u;
    s->gpu_timestamp_ns = 0u;
}

void check_slot(const TokenFeedbackSlot* s, const int32_t* expect, uint32_t n, const std::string& name) {
    bool        ok = s->num_emitted == n && s->flags == 0x2u && s->seq_id == 0xABCD1234u && s->step_index == 0x5678u &&
              s->gpu_timestamp_ns != 0u;
    std::string d  = "num_emitted=" + std::to_string(s->num_emitted) + " flags=" + std::to_string(s->flags) +
                    " seq_id=" + std::to_string(s->seq_id) + " step=" + std::to_string(s->step_index) + " ids=";
    for (uint32_t j = 0; j < kMaxTokensPerStep; ++j) {
        const int32_t want = j < n ? expect[j] : -1;
        if (s->token_ids[j] != want) {
            ok = false;
        }
        d += std::to_string(s->token_ids[j]) + ",";
    }
    check(ok, name, d);
}

// ---------------------------------------------------------------------------------------------------------------------
// Greedy
// ---------------------------------------------------------------------------------------------------------------------
void test_greedy_edges(Gpu& g) {
    struct GCase {
        std::string        name;
        std::vector<float> row;
        uint32_t           vocab;
        float              cap;
        int32_t            expect;
    };
    std::vector<GCase> cases;
    cases.push_back({"lowest-index tie wins", {1.f, 5.f, 3.f, 5.f, 5.f, 0.f, 0.f, 0.f}, 5u, 0.f, 1});
    cases.push_back({"NaN never wins", {kNaN, 2.f, kNaN, 7.f, kNaN}, 5u, 0.f, 3});
    cases.push_back({"NaN loses to -inf", {kNaN, -kInf, -kInf}, 3u, 0.f, 1});
    cases.push_back({"all-NaN row -> 0", {kNaN, kNaN, kNaN, kNaN}, 4u, 0.f, 0});
    cases.push_back({"all -inf row -> 0", {-kInf, -kInf, -kInf}, 3u, 0.f, 0});
    cases.push_back({"-0/+0 tie -> lower id (-0 first)", {-1.f, -0.0f, 0.0f, -2.f}, 4u, 0.f, 1});
    cases.push_back({"+0/-0 tie -> lower id (+0 first)", {0.0f, -0.0f}, 2u, 0.f, 0});
    cases.push_back({"padding +inf/1e30/NaN never selected", {1.f, 2.f, 3.f, 2.f, 1.f, kInf, 1e30f, kNaN}, 5u, 0.f, 2});
    cases.push_back({"softcap 30 saturates 1e5 == 2e5 -> lower id", {0.f, 1e5f, 2e5f, 3.f}, 4u, 30.f, 1});
    cases.push_back({"no softcap 2e5 > 1e5", {0.f, 1e5f, 2e5f, 3.f}, 4u, 0.f, 2});
    cases.push_back({"softcap keeps NaN losing", {kNaN, -50.f, kNaN}, 3u, 30.f, 1});
    {
        std::vector<float> r(5000);
        for (uint32_t i = 0; i < 5000u; ++i) {
            r[i] = static_cast<float>(i % 97u) * 0.01f - 2.0f;
        }
        r[4321] = 9.0f;
        r[1234] = 9.0f;
        r[3000] = 9.0f;
        cases.push_back({"cross-warp tie -> lowest id", r, 5000u, 0.f, 1234});
        std::vector<float> r2(5003, -1.0f);
        r2[4999] = 0.5f;
        r2[5000] = 100.0f; // padding
        r2[5001] = kInf;
        r2[5002] = kNaN;
        cases.push_back({"single max at last real id", r2, 5000u, 0.f, 4999});
    }

    size_t total = 0;
    for (const GCase& c : cases) {
        total += c.row.size();
    }
    CudaBuffer logits = must_alloc(*g.dev, static_cast<uint64_t>(total) * 4u);
    CudaBuffer toks   = must_alloc(*g.dev, static_cast<uint64_t>(cases.size()) * 4u);
    size_t     off    = 0;
    bool       ok     = true;
    for (size_t k = 0; k < cases.size(); ++k) {
        const GCase& c = cases[k];
        std::memcpy(hp<float>(logits) + off, c.row.data(), c.row.size() * sizeof(float));
        hp<int32_t>(toks)[k] = -99;
        SamplerDispatchParams p =
            make_params(logits.view(off * 4u, c.row.size() * 4u), toks.view(k * 4u, 4u), 1u, c.vocab,
                        static_cast<uint32_t>(c.row.size()));
        p.logit_softcap = c.cap;
        ok              = ok && dispatch_ok(st_dispatch_sample_greedy(*g.stream, p), "greedy " + c.name);
        off += c.row.size();
    }
    must_sync(*g.stream, "greedy edges");
    if (!ok) {
        return;
    }
    for (size_t k = 0; k < cases.size(); ++k) {
        const int32_t got = hp<int32_t>(toks)[k];
        check(got == cases[k].expect, "greedy: " + cases[k].name,
              "got " + std::to_string(got) + " want " + std::to_string(cases[k].expect));
    }
}

void test_greedy_rows_exact(Gpu& g) {
    constexpr uint32_t kV = 3001u;
    constexpr uint32_t kS = 3008u;
    constexpr uint32_t kR = 8u;
    for (int variant = 0; variant < 2; ++variant) {
        const float        cap = variant == 0 ? 0.0f : 30.0f;
        std::mt19937_64    rng(777u + static_cast<uint64_t>(variant));
        std::vector<float> host(static_cast<size_t>(kR) * kS);
        for (uint32_t r = 0; r < kR; ++r) {
            for (uint32_t i = 0; i < kS; ++i) {
                float v = variant == 0 ? static_cast<float>(rng() % 40u) - 20.0f        // many exact ties
                                       : static_cast<float>(rng() % 2000u) * 10.0f;     // saturating softcap
                if (rng() % 100u == 0u) {
                    v = kNaN;
                }
                if (i >= kV) {
                    v = (i & 1u) ? kInf : 1e30f;
                }
                host[static_cast<size_t>(r) * kS + i] = v;
            }
        }
        CudaBuffer logits = make_f32(*g.dev, host);
        CudaBuffer toks   = must_alloc(*g.dev, (kR + 1u) * kR * 4u); // [R-variant 1..8][8] + 1-row refs [8]
        bool       ok     = true;
        for (uint32_t R = 1; R <= kR; ++R) {
            SamplerDispatchParams p =
                make_params(logits.view(0, static_cast<uint64_t>(R) * kS * 4u), toks.view((R - 1u) * kR * 4u, kR * 4u),
                            R, kV, kS);
            p.logit_softcap = cap;
            ok              = ok && dispatch_ok(st_dispatch_sample_greedy(*g.stream, p), "greedy rows R");
        }
        for (uint32_t r = 0; r < kR; ++r) {
            SamplerDispatchParams p =
                make_params(logits.view(static_cast<uint64_t>(r) * kS * 4u, kS * 4u),
                            toks.view((kR * kR + r) * 4u, 4u), 1u, kV, kS);
            p.logit_softcap = cap;
            ok              = ok && dispatch_ok(st_dispatch_sample_greedy(*g.stream, p), "greedy rows 1-row");
        }
        must_sync(*g.stream, "greedy rows exact");
        if (!ok) {
            return;
        }
        const int32_t* t     = hp<int32_t>(toks);
        bool           same  = true;
        bool           cpuok = true;
        for (uint32_t R = 1; R <= kR; ++R) {
            for (uint32_t r = 0; r < R; ++r) {
                if (t[(R - 1u) * kR + r] != t[kR * kR + r]) {
                    same = false;
                }
            }
        }
        if (cap == 0.0f) {
            for (uint32_t r = 0; r < kR; ++r) {
                if (t[kR * kR + r] != static_cast<int32_t>(cpu_greedy(host.data() + static_cast<size_t>(r) * kS, kV))) {
                    cpuok = false;
                }
            }
        }
        const std::string tag = variant == 0 ? " (no softcap)" : " (softcap 30)";
        check(same, "greedy: R-row output row r == 1-row dispatch on row r, R = 1..8" + tag);
        check(cpuok, "greedy: 1-row output == CPU comparator reference" + tag);
    }
}

void test_greedy_feedback(Gpu& g) {
    constexpr uint32_t kV = 37u;
    constexpr uint32_t kR = 3u;
    std::vector<float> host(static_cast<size_t>(kR) * kV, 0.0f);
    const int32_t      want[kR] = {5, 36, 0};
    for (uint32_t r = 0; r < kR; ++r) {
        host[static_cast<size_t>(r) * kV + static_cast<uint32_t>(want[r])] = 3.0f;
    }
    CudaBuffer logits = make_f32(*g.dev, host);
    CudaBuffer toks   = must_alloc(*g.dev, kR * 4u);
    CudaBuffer fb     = must_alloc(*g.dev, 128u);
    prefill_slot(hp<TokenFeedbackSlot>(fb));
    SamplerDispatchParams p = make_params(logits.view(), toks.view(), kR, kV, kV);
    p.out_feedback          = fb.view(0, 64);
    const bool ok           = dispatch_ok(st_dispatch_sample_greedy(*g.stream, p), "greedy feedback");
    must_sync(*g.stream, "greedy feedback");
    if (!ok) {
        return;
    }
    const int32_t* t = hp<int32_t>(toks);
    check(t[0] == want[0] && t[1] == want[1] && t[2] == want[2], "greedy feedback: tokens");
    check_slot(hp<TokenFeedbackSlot>(fb), t, kR, "greedy feedback: slot fields (n = R, -1 fill, flags 2, ids kept)");
}

// Deterministic seeded randomized property test for st_dispatch_sample_greedy across rows in {1,2,4,8,9,16,17,32}:
// covers exact ties (including cross-warp and -0/+0), -inf, NaN, subnormal edges, non-tight vocab_stride with
// poisoned padding, softcap rows-exact parity, and bit-exact agreement with CPU argmax.
void test_greedy_batch_property(Gpu& g) {
    std::mt19937_64    rng(0xC16BA7C420260001ULL);
    const uint32_t     row_counts[] = {1u, 2u, 4u, 8u, 9u, 16u, 17u, 32u};
    const uint32_t     vocabs[]     = {1u, 33u, 1025u, 3077u};
    const uint32_t     pads[]       = {1u, 7u, 19u, 64u};
    constexpr float    kDenormMin   = std::numeric_limits<float>::denorm_min();
    constexpr float    kSubA        = 1.0e-40f;
    constexpr float    kSubB        = 3.0e-40f;
    constexpr int32_t  kGuardTok    = -777777;
    constexpr uint32_t kGuardLen    = 4u;

    uint32_t    total_trials = 0u;
    uint32_t    total_rows   = 0u;
    uint32_t    cpu_mism     = 0u;
    uint32_t    row1_mism    = 0u;
    uint32_t    guard_bad    = 0u;
    std::string first_fail;

    for (size_t ri = 0u; ri < sizeof(row_counts) / sizeof(row_counts[0]); ++ri) {
        const uint32_t R = row_counts[ri];
        for (uint32_t trial = 0u; trial < 4u; ++trial) {
            const uint32_t vocab  = (trial < 3u) ? vocabs[(ri + trial) % 4u]
                                                 : static_cast<uint32_t>(1u + (rng() % 4096u));
            const uint32_t pad    = pads[(ri * 3u + trial) % 4u] + static_cast<uint32_t>(rng() % 17u);
            const uint32_t stride = vocab + pad; // always non-tight: vocab_stride > vocab_real
            const float    cap    = (trial == 3u) ? 30.0f : 0.0f;

            std::vector<float> host(static_cast<size_t>(R) * stride, 0.0f);
            for (uint32_t r = 0u; r < R; ++r) {
                float*         row  = host.data() + static_cast<size_t>(r) * stride;
                const uint32_t mode = static_cast<uint32_t>((r + trial + ri) % 8u);
                for (uint32_t i = 0u; i < vocab; ++i) {
                    switch (mode) {
                        case 0u: // random floats with occasional NaN
                            row[i] = (rng() % 23u == 0u) ? kNaN : urand(rng, -50.0f, 50.0f);
                            break;
                        case 1u: // discrete grid -> frequent exact ties across warps
                            row[i] = static_cast<float>(rng() % 16u) - 8.0f;
                            if (rng() % 31u == 0u) {
                                row[i] = kNaN;
                            }
                            break;
                        case 2u: // subnormal-only regime (positive & negative subnormals + -0/+0 + -inf)
                            switch (rng() % 6u) {
                                case 0u: row[i] = -kInf; break;
                                case 1u: row[i] = -kDenormMin; break;
                                case 2u: row[i] = -0.0f; break;
                                case 3u: row[i] = 0.0f; break;
                                case 4u: row[i] = kDenormMin; break;
                                default: row[i] = (rng() & 1u) ? kSubA : kSubB; break;
                            }
                            break;
                        case 3u: // all -inf with sporadic NaN (and optional single negative subnormal winner)
                            row[i] = (rng() & 1u) ? -kInf : kNaN;
                            break;
                        case 4u: // all NaN -> must return 0
                            row[i] = kNaN;
                            break;
                        case 5u: // -0.0f / +0.0f max ties among negative values
                            row[i] = (rng() % 5u == 0u) ? ((rng() & 1u) ? -0.0f : 0.0f) : urand(rng, -20.0f, -0.01f);
                            break;
                        case 6u: // +inf ties + large values (tests softcap saturation too)
                            row[i] = (rng() % 19u == 0u) ? kInf : urand(rng, -1e5f, 1e5f);
                            break;
                        default: // subnormals strictly beating -inf and NaN
                            row[i] = (rng() % 7u == 0u) ? kNaN : -kInf;
                            break;
                    }
                }
                if (mode == 3u && vocab >= 2u && (rng() & 1u) != 0u) {
                    row[rng() % vocab] = -kDenormMin;
                }
                if (mode == 7u) {
                    const uint32_t w1 = static_cast<uint32_t>(rng() % vocab);
                    const uint32_t w2 = static_cast<uint32_t>(rng() % vocab);
                    row[w1]           = kSubA;
                    row[w2]           = kSubA; // exact subnormal tie -> min(w1, w2) must win
                }
                // Poison non-tight padding columns [vocab, stride): must never be selected.
                for (uint32_t i = vocab; i < stride; ++i) {
                    const uint32_t sel = (i + r) % 4u;
                    row[i]             = (sel == 0u) ? kInf
                                                     : (sel == 1u ? std::numeric_limits<float>::max()
                                                                  : (sel == 2u ? 1e30f : kNaN));
                }
            }

            CudaBuffer logits = make_f32(*g.dev, host);
            CudaBuffer tok_b  = must_alloc(*g.dev, static_cast<uint64_t>(R + kGuardLen) * 4u);
            CudaBuffer tok_1  = must_alloc(*g.dev, static_cast<uint64_t>(R) * 4u);
            int32_t*   tb     = hp<int32_t>(tok_b);
            int32_t*   t1     = hp<int32_t>(tok_1);
            for (uint32_t i = 0u; i < R + kGuardLen; ++i) {
                tb[i] = kGuardTok;
            }
            for (uint32_t i = 0u; i < R; ++i) {
                t1[i] = kGuardTok;
            }

            SamplerDispatchParams pb =
                make_params(logits.view(0, static_cast<uint64_t>(R) * stride * 4u),
                            tok_b.view(0, static_cast<uint64_t>(R) * 4u), R, vocab, stride);
            pb.logit_softcap = cap;
            if (!dispatch_ok(st_dispatch_sample_greedy(*g.stream, pb),
                             "greedy batch property R=" + std::to_string(R))) {
                return;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                SamplerDispatchParams p1 =
                    make_params(logits.view(static_cast<uint64_t>(r) * stride * 4u, static_cast<uint64_t>(stride) * 4u),
                                tok_1.view(static_cast<uint64_t>(r) * 4u, 4u), 1u, vocab, stride);
                p1.logit_softcap = cap;
                if (!dispatch_ok(st_dispatch_sample_greedy(*g.stream, p1),
                                 "greedy 1-row property R=" + std::to_string(R))) {
                    return;
                }
            }
            must_sync(*g.stream, "greedy batch property");

            ++total_trials;
            total_rows += R;
            for (uint32_t r = 0u; r < R; ++r) {
                if (tb[r] != t1[r]) {
                    ++row1_mism;
                    if (first_fail.empty()) {
                        first_fail = "R=" + std::to_string(R) + " trial=" + std::to_string(trial) +
                                     " r=" + std::to_string(r) + " batch=" + std::to_string(tb[r]) +
                                     " row1=" + std::to_string(t1[r]);
                    }
                }
                if (cap == 0.0f) {
                    const int32_t ref = static_cast<int32_t>(
                        cpu_greedy(host.data() + static_cast<size_t>(r) * stride, vocab));
                    if (tb[r] != ref) {
                        ++cpu_mism;
                        if (first_fail.empty()) {
                            first_fail = "R=" + std::to_string(R) + " trial=" + std::to_string(trial) +
                                         " r=" + std::to_string(r) + " got=" + std::to_string(tb[r]) +
                                         " cpu=" + std::to_string(ref);
                        }
                    }
                }
            }
            for (uint32_t j = 0u; j < kGuardLen; ++j) {
                if (tb[R + j] != kGuardTok) {
                    ++guard_bad;
                }
            }
        }
    }

    check(cpu_mism == 0u,
          "greedy batch property (R in {1,2,4,8,9,16,17,32}): bit-exact vs CPU argmax across " +
              std::to_string(total_trials) + " randomized trials (" + std::to_string(total_rows) + " rows)",
          first_fail);
    check(row1_mism == 0u,
          "greedy batch property (R in {1,2,4,8,9,16,17,32}): R-row dispatch == 1-row dispatch (cap=0 & cap=30)",
          first_fail);
    check(guard_bad == 0u, "greedy batch property: out_tokens_i32 trailing sentinels untouched");
}

// ---------------------------------------------------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------------------------------------------------
void test_validation(Gpu& g) {
    CudaBuffer logits = must_alloc(*g.dev, 2u * 16u * 4u);
    CudaBuffer toks   = must_alloc(*g.dev, 8u * 4u);
    CudaBuffer fb     = must_alloc(*g.dev, 128u);
    CudaBuffer draft  = must_alloc(*g.dev, 16u * 4u);
    for (uint32_t i = 0; i < 16u; ++i) {
        hp<float>(draft)[i] = 0.1f;
    }
    auto base = [&]() {
        SamplerDispatchParams p = make_params(logits.view(), toks.view(), 2u, 10u, 16u);
        p.temperature           = 1.0f;
        p.draft_probs_f32       = draft.view();
        return p;
    };
    using Mut = std::function<void(SamplerDispatchParams&)>;
    struct VCase {
        std::string name;
        bool        mode_b;
        Mut         mut;
    };
    std::vector<VCase> cases;
    cases.push_back({"rows = 0", false, [](SamplerDispatchParams& p) { p.rows = 0u; }});
    cases.push_back({"rows = 65536", false, [](SamplerDispatchParams& p) { p.rows = 65536u; }});
    cases.push_back({"vocab_real = 0", false, [](SamplerDispatchParams& p) { p.vocab_real = 0u; }});
    cases.push_back({"vocab_real > vocab_stride", false, [](SamplerDispatchParams& p) { p.vocab_real = 17u; }});
    cases.push_back({"top_p = 0", false, [](SamplerDispatchParams& p) { p.top_p = 0.0f; }});
    cases.push_back({"top_p = 1.5", false, [](SamplerDispatchParams& p) { p.top_p = 1.5f; }});
    cases.push_back({"top_p = NaN", false, [](SamplerDispatchParams& p) { p.top_p = kNaN; }});
    cases.push_back({"min_p = 1.5", false, [](SamplerDispatchParams& p) { p.min_p = 1.5f; }});
    cases.push_back({"min_p = -0.1", false, [](SamplerDispatchParams& p) { p.min_p = -0.1f; }});
    cases.push_back({"temperature = -1", false, [](SamplerDispatchParams& p) { p.temperature = -1.0f; }});
    cases.push_back({"temperature = inf", false, [](SamplerDispatchParams& p) { p.temperature = kInf; }});
    cases.push_back({"temperature = NaN", false, [](SamplerDispatchParams& p) { p.temperature = kNaN; }});
    cases.push_back({"top_k = -1", false, [](SamplerDispatchParams& p) { p.top_k = -1; }});
    cases.push_back({"softcap = -1", false, [](SamplerDispatchParams& p) { p.logit_softcap = -1.0f; }});
    cases.push_back({"softcap = inf", false, [](SamplerDispatchParams& p) { p.logit_softcap = kInf; }});
    cases.push_back({"logits view too small", false,
                     [&](SamplerDispatchParams& p) { p.logits_f32 = logits.view(0, 100u); }});
    cases.push_back({"logits view missing", false, [](SamplerDispatchParams& p) { p.logits_f32 = BufferView(); }});
    cases.push_back({"tokens view too small", false,
                     [&](SamplerDispatchParams& p) { p.out_tokens_i32 = toks.view(0, 4u); }});
    cases.push_back({"tokens view missing", false, [](SamplerDispatchParams& p) { p.out_tokens_i32 = BufferView(); }});
    cases.push_back({"feedback misaligned", false,
                     [&](SamplerDispatchParams& p) { p.out_feedback = fb.view(4u, 64u); }});
    cases.push_back({"feedback too small", false,
                     [&](SamplerDispatchParams& p) { p.out_feedback = fb.view(0, 32u); }});
    cases.push_back({"mode_b rows = 0", true, [](SamplerDispatchParams& p) { p.rows = 0u; }});
    cases.push_back({"mode_b rows = 9", true, [](SamplerDispatchParams& p) { p.rows = 9u; }});
    cases.push_back({"mode_b top_p = 0", true, [](SamplerDispatchParams& p) { p.top_p = 0.0f; }});
    cases.push_back({"mode_b min_p > 1", true, [](SamplerDispatchParams& p) { p.min_p = 2.0f; }});
    cases.push_back({"mode_b negative temperature", true, [](SamplerDispatchParams& p) { p.temperature = -0.5f; }});
    cases.push_back({"mode_b T>0 R=2 draft probs missing", true,
                     [](SamplerDispatchParams& p) { p.draft_probs_f32 = BufferView(); }});
    cases.push_back({"mode_b T>0 R=2 draft probs too small", true,
                     [&](SamplerDispatchParams& p) { p.draft_probs_f32 = draft.view(0, 36u); }});
    for (const VCase& c : cases) {
        SamplerDispatchParams p = base();
        c.mut(p);
        const Status st =
            c.mode_b ? st_dispatch_sample_mode_b(*g.stream, p) : st_dispatch_sample_greedy(*g.stream, p);
        check(st.code == ErrorCode::InvalidArgument, "validation: " + c.name + " -> InvalidArgument", st.message);
    }
    // Multi-row (> kMaxTokensPerStep) validation split with buffers sized for 16 rows so only the rows cap triggers:
    //   * greedy without out_feedback allows rows in [1, 65535] (e.g. 9, 16)
    //   * greedy with out_feedback and mode_b still reject rows = 9, 16
    {
        constexpr uint32_t kMaxR = 16u;
        constexpr uint32_t kV16  = 10u;
        constexpr uint32_t kS16  = 16u;
        CudaBuffer         lg16  = must_alloc(*g.dev, static_cast<uint64_t>(kMaxR) * kS16 * 4u);
        CudaBuffer         tk16  = must_alloc(*g.dev, static_cast<uint64_t>(kMaxR) * 4u);
        CudaBuffer         dr16  = must_alloc(*g.dev, static_cast<uint64_t>(kMaxR - 1u) * kS16 * 4u);
        for (uint32_t i = 0u; i < (kMaxR - 1u) * kS16; ++i) {
            hp<float>(dr16)[i] = 0.1f;
        }
        for (const uint32_t R : {9u, 16u}) {
            const std::string rs = std::to_string(R);
            {
                SamplerDispatchParams p = make_params(lg16.view(0, static_cast<uint64_t>(R) * kS16 * 4u),
                                                      tk16.view(0, static_cast<uint64_t>(R) * 4u), R, kV16, kS16);
                const Status st = st_dispatch_sample_greedy(*g.stream, p);
                check(st.ok(), "validation: greedy without feedback rows = " + rs + " -> Ok", st.message);
            }
            {
                SamplerDispatchParams p = make_params(lg16.view(0, static_cast<uint64_t>(R) * kS16 * 4u),
                                                      tk16.view(0, static_cast<uint64_t>(R) * 4u), R, kV16, kS16);
                p.out_feedback          = fb.view(0, 64u);
                const Status st         = st_dispatch_sample_greedy(*g.stream, p);
                check(st.code == ErrorCode::InvalidArgument && st.message.find("rows") != std::string::npos,
                      "validation: greedy + out_feedback rows = " + rs + " -> InvalidArgument (rows)", st.message);
            }
            for (const float temp : {0.0f, 1.0f}) {
                SamplerDispatchParams p = make_params(lg16.view(0, static_cast<uint64_t>(R) * kS16 * 4u),
                                                      tk16.view(0, static_cast<uint64_t>(R) * 4u), R, kV16, kS16);
                p.temperature           = temp;
                p.draft_probs_f32       = dr16.view(0, static_cast<uint64_t>(R - 1u) * kS16 * 4u);
                const Status st         = st_dispatch_sample_mode_b(*g.stream, p);
                check(st.code == ErrorCode::InvalidArgument && st.message.find("rows") != std::string::npos,
                      "validation: mode_b (T=" + std::to_string(static_cast<int>(temp)) + ") rows = " + rs +
                          " -> InvalidArgument (rows)",
                      st.message);
            }
        }
    }
    // Positive controls (valid params launch).
    {
        SamplerDispatchParams p = base();
        p.out_feedback          = fb.view(0, 64u);
        const Status st         = st_dispatch_sample_greedy(*g.stream, p);
        check(st.ok(), "validation: valid greedy (+feedback) -> Ok", st.message);
    }
    {
        SamplerDispatchParams p = base();
        p.draft_probs_f32       = draft.view(0, 40u); // exactly ((R-2) * stride + vocab_real) * 4
        const Status st         = st_dispatch_sample_mode_b(*g.stream, p);
        check(st.ok(), "validation: valid Mode B T>0 (minimal draft view) -> Ok", st.message);
    }
    {
        SamplerDispatchParams p = base();
        p.temperature           = 0.0f;
        p.draft_probs_f32       = BufferView();
        const Status st         = st_dispatch_sample_mode_b(*g.stream, p);
        check(st.ok(), "validation: Mode B T=0 without draft probs -> Ok", st.message);
    }
    {
        SamplerDispatchParams p = base();
        p.rows                  = 1u;
        p.logits_f32            = logits.view(0, 40u);
        p.draft_probs_f32       = BufferView();
        const Status st         = st_dispatch_sample_mode_b(*g.stream, p);
        check(st.ok(), "validation: Mode B T>0 R=1 without draft probs, minimal logits view -> Ok", st.message);
    }
    must_sync(*g.stream, "validation");
}

// ---------------------------------------------------------------------------------------------------------------------
// Mode B
// ---------------------------------------------------------------------------------------------------------------------
struct ModeBCfg {
    uint32_t rows        = 1u;
    uint32_t vocab       = 0u;
    uint32_t stride      = 0u;
    float    temperature = 1.0f;
    float    top_p       = 1.0f;
    float    min_p       = 0.0f;
    float    cap         = 0.0f;
    int32_t  top_k       = 0;
    uint64_t seed        = 0x0123456789ABCDEFull;
};

// Runs n independent trials (offset = off0 + j), each on its own out_tokens slice pre-loaded with its drafts
// (drafts: n * (rows - 1) entries). Returns all out tokens [n * rows].
bool run_mode_b(Gpu& g, const BufferView& logits, const BufferView& draft, const ModeBCfg& c, uint32_t n,
                uint32_t off0, const std::vector<int32_t>& drafts, std::vector<int32_t>* out, const std::string& what) {
    const uint32_t R   = c.rows;
    CudaBuffer     tok = must_alloc(*g.dev, static_cast<uint64_t>(n) * R * 4u);
    int32_t*       th  = hp<int32_t>(tok);
    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t r = 0; r < R; ++r) {
            th[static_cast<size_t>(j) * R + r] =
                (r + 1u < R) ? drafts[static_cast<size_t>(j) * (R - 1u) + r] : -7;
        }
    }
    bool ok = true;
    for (uint32_t j = 0; j < n && ok; ++j) {
        SamplerDispatchParams p =
            make_params(logits, tok.view(static_cast<uint64_t>(j) * R * 4u, static_cast<uint64_t>(R) * 4u), R, c.vocab,
                        c.stride);
        p.draft_probs_f32 = draft;
        p.temperature     = c.temperature;
        p.top_p           = c.top_p;
        p.top_k           = c.top_k;
        p.min_p           = c.min_p;
        p.logit_softcap   = c.cap;
        p.philox_seed     = c.seed;
        p.philox_offset   = off0 + j;
        ok                = dispatch_ok(st_dispatch_sample_mode_b(*g.stream, p), what);
    }
    must_sync(*g.stream, what.c_str());
    if (ok) {
        out->assign(th, th + static_cast<size_t>(n) * R);
    }
    return ok;
}

// Emitted count of one trial; -1 if the output is malformed (not "n >= 1 valid ids then -1 fill").
int emitted_count(const int32_t* o, uint32_t R, uint32_t vocab) {
    uint32_t n = 0;
    while (n < R && o[n] >= 0) {
        if (static_cast<uint32_t>(o[n]) >= vocab) {
            return -1;
        }
        ++n;
    }
    if (n == 0u) {
        return -1;
    }
    for (uint32_t j = n; j < R; ++j) {
        if (o[j] != -1) {
            return -1;
        }
    }
    return static_cast<int>(n);
}

void test_mode_b_greedy(Gpu& g) {
    constexpr uint32_t kV = 16u;
    constexpr uint32_t kR = 4u;
    const int32_t      a[kR] = {3, 7, 11, 2};
    std::vector<float> host(static_cast<size_t>(kR) * kV);
    for (uint32_t r = 0; r < kR; ++r) {
        for (uint32_t i = 0; i < kV; ++i) {
            host[static_cast<size_t>(r) * kV + i] = static_cast<float>(i) * 0.1f - 1.0f;
        }
        host[static_cast<size_t>(r) * kV + static_cast<uint32_t>(a[r])] = 5.0f;
    }
    CudaBuffer logits = make_f32(*g.dev, host);
    struct TCase {
        std::string name;
        uint32_t    rows;
        int32_t     drafts[3];
        int32_t     expect[4];
    };
    const TCase cases[] = {
        {"all drafts accepted + bonus", 4u, {3, 7, 11}, {3, 7, 11, 2}},
        {"mismatch at row 1 -> correction, stop", 4u, {3, 8, 11}, {3, 7, -1, -1}},
        {"mismatch at row 0", 4u, {0, 7, 11}, {3, -1, -1, -1}},
        {"negative draft id rejected", 4u, {3, 7, -5}, {3, 7, 11, -1}},
        {"out-of-vocab draft id rejected", 4u, {99, 7, 11}, {3, -1, -1, -1}},
        {"R = 1 -> greedy bonus only", 1u, {0, 0, 0}, {3, 1234, 1234, 1234}},
        {"R = 2 accepted", 2u, {3, 0, 0}, {3, 7, 1234, 1234}},
    };
    constexpr size_t kN   = sizeof(cases) / sizeof(cases[0]);
    CudaBuffer       toks = must_alloc(*g.dev, kN * 4u * 4u);
    CudaBuffer       fb   = must_alloc(*g.dev, 128u);
    prefill_slot(hp<TokenFeedbackSlot>(fb));
    int32_t* th = hp<int32_t>(toks);
    bool     ok = true;
    for (size_t k = 0; k < kN; ++k) {
        for (uint32_t j = 0; j < 4u; ++j) {
            th[k * 4u + j] = (j < 3u && j + 1u < cases[k].rows) ? cases[k].drafts[j] : 1234;
        }
        SamplerDispatchParams p = make_params(logits.view(0, static_cast<uint64_t>(cases[k].rows) * kV * 4u),
                                              toks.view(k * 16u, 16u), cases[k].rows, kV, kV);
        p.temperature           = 0.0f;
        if (k == 1u) {
            p.out_feedback = fb.view(0, 64u);
        }
        ok = ok && dispatch_ok(st_dispatch_sample_mode_b(*g.stream, p), "mode_b T=0 " + cases[k].name);
    }
    must_sync(*g.stream, "mode_b greedy verify");
    if (!ok) {
        return;
    }
    for (size_t k = 0; k < kN; ++k) {
        bool        same = true;
        std::string d    = "got ";
        for (uint32_t j = 0; j < 4u; ++j) {
            if (th[k * 4u + j] != cases[k].expect[j]) {
                same = false;
            }
            d += std::to_string(th[k * 4u + j]) + ",";
        }
        check(same, "mode_b T=0: " + cases[k].name + " (writes nothing past R)", d);
    }
    check_slot(hp<TokenFeedbackSlot>(fb), cases[1].expect, 2u, "mode_b T=0 feedback: n = 2, tokens, -1 fill, flags 2");
}

// Exact-prediction test of the Philox counter conventions (ACCP / RESD / BONS, key word order, u01 lattice).
void test_mode_b_conventions(Gpu& g) {
    ModeBCfg c;
    c.rows   = 2u;
    c.vocab  = 3u;
    c.stride = 4u;
    c.seed   = 0x0123456789ABCDEFull;
    const std::vector<float> host = {0.f, 0.f, 0.f, kInf, 0.f, 0.f, 0.f, kInf};
    const std::vector<float> q    = {1.0f, 0.0f, 0.0f, 5.0f};
    CudaBuffer               logits = make_f32(*g.dev, host);
    CudaBuffer               qb     = make_f32(*g.dev, q);
    constexpr uint32_t       kN     = 512u;
    constexpr uint32_t       kOff0  = 1000u;
    std::vector<int32_t>     drafts(kN, 0);
    std::vector<int32_t>     out;
    if (!run_mode_b(g, logits.view(), qb.view(), c, kN, kOff0, drafts, &out, "mode_b conventions")) {
        return;
    }
    const float pd       = 1.0f / 3.0f;
    uint32_t    mismatch = 0;
    uint32_t    n_acc    = 0;
    uint32_t    n_rej    = 0;
    std::string first;
    for (uint32_t j = 0; j < kN; ++j) {
        const uint32_t off = kOff0 + j;
        const float    u   = cpu_u01(cpu_px(0u, off, 0u, kTagAccept, c.seed));
        int32_t        e0  = 0;
        int32_t        e1  = -1;
        if (u < pd) {
            ++n_acc;
            uint32_t best = 0;
            float    bu   = cpu_u01(cpu_px(0u, off, 1u, kTagBonus, c.seed));
            for (uint32_t i = 1; i < 3u; ++i) {
                const float ui = cpu_u01(cpu_px(i, off, 1u, kTagBonus, c.seed));
                if (ui > bu) {
                    bu   = ui;
                    best = i;
                }
            }
            e1 = static_cast<int32_t>(best);
        } else {
            ++n_rej;
            const float u1 = cpu_u01(cpu_px(1u, off, 0u, kTagResid, c.seed));
            const float u2 = cpu_u01(cpu_px(2u, off, 0u, kTagResid, c.seed));
            e0             = u2 > u1 ? 2 : 1;
        }
        if (out[2u * j] != e0 || out[2u * j + 1u] != e1) {
            if (mismatch == 0u) {
                first = "offset " + std::to_string(off) + ": got (" + std::to_string(out[2u * j]) + "," +
                        std::to_string(out[2u * j + 1u]) + ") want (" + std::to_string(e0) + "," +
                        std::to_string(e1) + ")";
            }
            ++mismatch;
        }
    }
    check(mismatch == 0u, "mode_b T>0: exact CPU prediction of accept/residual/bonus Philox counters (512 offsets)",
          std::to_string(mismatch) + " mismatches; first " + first);
    check(n_acc > 0u && n_rej > 0u, "mode_b conventions: both accept and reject branches exercised");
}

// Random target rows; q = unfiltered softmax of the same rows (so acceptance is frequent); drafts d ~ q on the host.
void test_mode_b_determinism(Gpu& g) {
    constexpr uint32_t kV = 1000u;
    constexpr uint32_t kS = 1024u;
    constexpr uint32_t kR = 4u;
    constexpr uint32_t kN = 256u;
    std::mt19937_64    rng(4242u);
    std::vector<float> host(static_cast<size_t>(kR) * kS, 1e30f);
    std::vector<float> q(static_cast<size_t>(kR - 1u) * kS, 0.9f);
    for (uint32_t r = 0; r < kR; ++r) {
        for (uint32_t i = 0; i < kV; ++i) {
            host[static_cast<size_t>(r) * kS + i] = urand(rng, -4.0f, 4.0f);
        }
    }
    std::vector<std::vector<double>> qd(kR - 1u);
    for (uint32_t r = 0; r + 1u < kR; ++r) {
        qd[r] = ref_probs(host.data() + static_cast<size_t>(r) * kS, kV, 0.0f, 1.0f, 0, 1.0f, 0.0f, nullptr);
        for (uint32_t i = 0; i < kV; ++i) {
            q[static_cast<size_t>(r) * kS + i] = static_cast<float>(qd[r][i]);
        }
    }
    std::vector<int32_t> drafts(static_cast<size_t>(kN) * (kR - 1u));
    for (uint32_t j = 0; j < kN; ++j) {
        for (uint32_t r = 0; r + 1u < kR; ++r) {
            drafts[static_cast<size_t>(j) * (kR - 1u) + r] = host_draw(rng, qd[r]);
        }
    }
    CudaBuffer logits = make_f32(*g.dev, host);
    CudaBuffer qb     = make_f32(*g.dev, q);

    for (int variant = 0; variant < 2; ++variant) {
        ModeBCfg c;
        c.rows   = kR;
        c.vocab  = kV;
        c.stride = kS;
        if (variant == 1) {
            c.temperature = 0.8f;
            c.cap         = 3.0f;
            c.top_k       = 50;
            c.top_p       = 0.9f;
            c.min_p       = 0.02f;
        }
        const std::string    tag = variant == 0 ? " (no filters)" : " (softcap+T+top_k+top_p+min_p)";
        std::vector<int32_t> o1, o2, o3;
        if (!run_mode_b(g, logits.view(), qb.view(), c, kN, 0u, drafts, &o1, "mode_b determinism a") ||
            !run_mode_b(g, logits.view(), qb.view(), c, kN, 0u, drafts, &o2, "mode_b determinism b")) {
            return;
        }
        ModeBCfg c3 = c;
        c3.seed     = c.seed + 1u;
        if (!run_mode_b(g, logits.view(), qb.view(), c3, kN, 0u, drafts, &o3, "mode_b determinism c")) {
            return;
        }
        check(o1 == o2, "mode_b T>0: same seed + offset -> bit-identical outputs" + tag);
        check(o1 != o3, "mode_b T>0: different seed -> different outputs" + tag);

        // Per-row supports of the filtered target distributions (skip rows whose filter margins are too thin).
        std::vector<std::vector<double>> pr(kR);
        std::vector<bool>                row_ok(kR, true);
        for (uint32_t r = 0; r < kR; ++r) {
            double mg = 0.0;
            pr[r]     = ref_probs(host.data() + static_cast<size_t>(r) * kS, kV, c.cap, c.temperature, c.top_k, c.top_p,
                                  c.min_p, &mg);
            row_ok[r] = mg > 1e-4;
        }
        bool     shape_ok   = true;
        bool     prefix_ok  = true;
        bool     support_ok = true;
        uint32_t multi      = 0;
        for (uint32_t j = 0; j < kN; ++j) {
            const int32_t* o = o1.data() + static_cast<size_t>(j) * kR;
            const int      n = emitted_count(o, kR, kV);
            if (n < 0) {
                shape_ok = false;
                continue;
            }
            if (n >= 2) {
                ++multi;
            }
            for (int t = 0; t + 1 < n; ++t) {
                if (o[t] != drafts[static_cast<size_t>(j) * (kR - 1u) + static_cast<size_t>(t)]) {
                    prefix_ok = false;
                }
            }
            for (int t = 0; t < n; ++t) {
                if (row_ok[static_cast<size_t>(t)] && !(pr[static_cast<size_t>(t)][static_cast<size_t>(o[t])] > 0.0)) {
                    support_ok = false;
                }
            }
        }
        check(shape_ok, "mode_b T>0: 1 <= n <= R valid ids then -1 fill" + tag);
        check(prefix_ok, "mode_b T>0: emitted prefix equals the accepted drafts" + tag);
        check(support_ok, "mode_b T>0: every emitted token lies in the filtered support of its row" + tag);
        check(multi > 0u, "mode_b T>0: some drafts accepted (n >= 2 occurs)" + tag);
    }

    // Feedback slot for Mode B T > 0.
    {
        ModeBCfg c;
        c.rows   = kR;
        c.vocab  = kV;
        c.stride = kS;
        CudaBuffer tok = must_alloc(*g.dev, kR * 4u);
        CudaBuffer fb  = must_alloc(*g.dev, 64u);
        prefill_slot(hp<TokenFeedbackSlot>(fb));
        for (uint32_t r = 0; r + 1u < kR; ++r) {
            hp<int32_t>(tok)[r] = drafts[r];
        }
        SamplerDispatchParams p = make_params(logits.view(), tok.view(), kR, kV, kS);
        p.draft_probs_f32       = qb.view();
        p.temperature           = 1.0f;
        p.philox_seed           = c.seed;
        p.philox_offset         = 0u;
        p.out_feedback          = fb.view();
        const bool ok           = dispatch_ok(st_dispatch_sample_mode_b(*g.stream, p), "mode_b feedback");
        must_sync(*g.stream, "mode_b feedback");
        if (ok) {
            const int n = emitted_count(hp<int32_t>(tok), kR, kV);
            check(n > 0, "mode_b T>0 feedback: output well-formed");
            if (n > 0) {
                check_slot(hp<TokenFeedbackSlot>(fb), hp<int32_t>(tok), static_cast<uint32_t>(n),
                           "mode_b T>0 feedback: num_emitted = n, tokens, -1 fill, flags 2, ids kept");
            }
        }
    }
}

// Filters that must collapse the distribution, on a large vocabulary (exercises the radix select across bins).
void test_mode_b_filters(Gpu& g) {
    constexpr uint32_t kV = 5000u;
    constexpr uint32_t kS = 5008u;
    constexpr uint32_t kN = 600u;
    std::vector<float> host(kS, -10.0f);
    host[100] = 5.0f;
    for (uint32_t id : {300u, 2000u, 4500u, 4501u}) {
        host[id] = 3.0f;
    }
    for (uint32_t i = kV; i < kS; ++i) {
        host[i] = (i & 1u) ? kInf : 1e30f;
    }
    CudaBuffer           logits = make_f32(*g.dev, host);
    std::vector<int32_t> none;
    auto                 run = [&](const ModeBCfg& c, const std::string& what, std::vector<uint32_t>* hist) {
        std::vector<int32_t> out;
        hist->assign(kV + 1u, 0u);
        if (!run_mode_b(g, logits.view(), BufferView(), c, kN, 7u, none, &out, what)) {
            return false;
        }
        for (int32_t t : out) {
            (*hist)[(t >= 0 && static_cast<uint32_t>(t) < kV) ? static_cast<uint32_t>(t) : kV] += 1u;
        }
        return true;
    };
    ModeBCfg c;
    c.rows   = 1u;
    c.vocab  = kV;
    c.stride = kS;
    std::vector<uint32_t> h;
    c.top_k = 3;
    if (run(c, "top_k=3", &h)) {
        check(h[100] + h[300] + h[2000] == kN && h[300] > 0u && h[2000] > 0u,
              "mode_b top_k=3 with 4-way tie at 2nd value keeps lowest ids {100,300,2000} only",
              "h100=" + std::to_string(h[100]) + " h300=" + std::to_string(h[300]) + " h2000=" +
                  std::to_string(h[2000]) + " h4500=" + std::to_string(h[4500]));
    }
    c.top_k = 4;
    if (run(c, "top_k=4", &h)) {
        check(h[4501] == 0u && h[4500] > 0u && h[100] + h[300] + h[2000] + h[4500] == kN,
              "mode_b top_k=4 keeps 4500 but never 4501 (id cutoff)");
    }
    c.top_k = 0;
    if (run(c, "top_k=0", &h)) {
        check(h[4500] + h[4501] > 0u && h[kV] == 0u, "mode_b top_k=0 control: tied tail ids are sampled, no padding");
    }
    c.top_k = 1;
    if (run(c, "top_k=1", &h)) {
        check(h[100] == kN, "mode_b top_k=1 -> always the argmax");
    }

    // Random row with a 2-way tie at the max (ids 1500, 2999) and a unique-max variant (id 2222).
    std::mt19937_64    rng(99u);
    std::vector<float> r2(kS);
    for (uint32_t i = 0; i < kS; ++i) {
        r2[i] = i < kV ? urand(rng, -3.0f, 1.0f) : 1e30f;
    }
    std::vector<float> r3 = r2;
    r2[1500]              = 2.0f;
    r2[2999]              = 2.0f;
    r3[2222]              = 2.0f;
    r3[2223]              = 1.9f;
    std::memcpy(logits.host_ptr, r2.data(), r2.size() * sizeof(float));
    ModeBCfg c2;
    c2.rows        = 1u;
    c2.vocab       = kV;
    c2.stride      = kS;
    c2.temperature = 1.5f;
    c2.top_k       = 1;
    if (run(c2, "top_k=1 tie", &h)) {
        check(h[1500] == kN, "mode_b top_k=1 with tied max -> always the lowest tied id");
    }
    c2.top_k       = 0;
    c2.temperature = 1.0f;
    c2.min_p       = 1.0f;
    if (run(c2, "min_p=1", &h)) {
        check(h[1500] + h[2999] == kN && h[1500] > 0u && h[2999] > 0u, "mode_b min_p=1 -> only the tied max tokens",
              "h1500=" + std::to_string(h[1500]) + " h2999=" + std::to_string(h[2999]));
    }
    std::memcpy(logits.host_ptr, r3.data(), r3.size() * sizeof(float));
    c2.min_p = 0.0f;
    c2.top_p = 1e-6f;
    if (run(c2, "top_p tiny", &h)) {
        check(h[2222] == kN, "mode_b top_p=1e-6 -> only the argmax");
    }
}

// Empirical sampling frequencies (R = 1 bonus path) vs the FP64 filtered-softmax reference.
void test_mode_b_frequencies(Gpu& g) {
    constexpr uint32_t       kN   = 20000u;
    constexpr double         kTol = 0.02;
    const std::vector<float> L    = {1.0f, 2.0f, 0.5f, -1.0f, 1.5f, 0.0f, -0.5f, 2.5f};
    struct FCase {
        std::string name;
        ModeBCfg    cfg;
    };
    std::vector<FCase> cases;
    {
        ModeBCfg c;
        c.rows   = 1u;
        c.vocab  = 8u;
        c.stride = 16u;
        cases.push_back({"T=1 plain", c});
        c.cap         = 2.0f;
        c.temperature = 0.8f;
        c.top_k       = 6;
        c.top_p       = 0.8f;
        c.min_p       = 0.5f;
        cases.push_back({"softcap 2, T=0.8, top_k 6, top_p 0.8, min_p 0.5", c});
        ModeBCfg c3;
        c3.rows        = 1u;
        c3.vocab       = 8u;
        c3.stride      = 16u;
        c3.temperature = 2.0f;
        c3.top_k       = 3;
        cases.push_back({"T=2, top_k 3", c3});
    }
    std::vector<float> host(16u, 0.0f);
    for (uint32_t i = 0; i < 8u; ++i) {
        host[i] = L[i];
    }
    for (uint32_t i = 8u; i < 16u; ++i) {
        host[i] = (i & 1u) ? kInf : 1e30f;
    }
    CudaBuffer           logits = make_f32(*g.dev, host);
    std::vector<int32_t> none;
    for (size_t k = 0; k < cases.size(); ++k) {
        const ModeBCfg&           c  = cases[k].cfg;
        double                    mg = 0.0;
        const std::vector<double> p  = ref_probs(L.data(), 8u, c.cap, c.temperature, c.top_k, c.top_p, c.min_p, &mg);
        check(mg > 1e-3, "freq config margin: " + cases[k].name, fmt("margin %.6f", mg));
        std::vector<int32_t> out;
        if (!run_mode_b(g, logits.view(), BufferView(), c, kN, 100000u * static_cast<uint32_t>(k + 1u), none, &out,
                        "freq " + cases[k].name)) {
            continue;
        }
        std::vector<double> f(8u, 0.0);
        uint32_t            outside = 0;
        for (int32_t t : out) {
            if (t < 0 || t >= 8 || !(p[static_cast<size_t>(t)] > 0.0)) {
                ++outside;
            } else {
                f[static_cast<size_t>(t)] += 1.0 / kN;
            }
        }
        if (k == 0u) {
            bool varied = false;
            for (size_t j = 1; j < 256u && j < out.size(); ++j) {
                if (out[j] != out[0]) {
                    varied = true;
                }
            }
            check(varied, "mode_b T>0: bonus tokens over 256 consecutive offsets are not all equal");
        }
        const double tv = tv_distance(f, p);
        check(outside == 0u, "mode_b freq: no samples outside the filtered support: " + cases[k].name,
              std::to_string(outside) + " outside");
        check(tv < kTol, "mode_b freq: TV(empirical, FP64 reference) < 0.02: " + cases[k].name, fmt("TV %.5f", tv));
    }
}

// q == p (uniform over 8 tokens, exact 1/8) -> every draft accepted.
void test_mode_b_q_equals_p(Gpu& g) {
    constexpr uint32_t   kV = 8u;
    constexpr uint32_t   kR = 8u;
    constexpr uint32_t   kN = 500u;
    std::vector<float>   host(static_cast<size_t>(kR) * kV, 0.0f);
    std::vector<float>   q(static_cast<size_t>(kR - 1u) * kV, 0.125f);
    CudaBuffer           logits = make_f32(*g.dev, host);
    CudaBuffer           qb     = make_f32(*g.dev, q);
    std::mt19937_64      rng(31337u);
    std::vector<int32_t> drafts(static_cast<size_t>(kN) * (kR - 1u));
    for (int32_t& d : drafts) {
        d = static_cast<int32_t>(rng() % kV);
    }
    ModeBCfg c;
    c.rows   = kR;
    c.vocab  = kV;
    c.stride = kV;
    std::vector<int32_t> out;
    if (!run_mode_b(g, logits.view(), qb.view(), c, kN, 5u, drafts, &out, "mode_b q == p")) {
        return;
    }
    bool all = true;
    for (uint32_t j = 0; j < kN; ++j) {
        const int32_t* o = out.data() + static_cast<size_t>(j) * kR;
        if (emitted_count(o, kR, kV) != static_cast<int>(kR)) {
            all = false;
        }
        for (uint32_t r = 0; r + 1u < kR; ++r) {
            if (o[r] != drafts[static_cast<size_t>(j) * (kR - 1u) + r]) {
                all = false;
            }
        }
    }
    check(all, "mode_b q == p (uniform 1/8, R = 8): acceptance rate exactly 1.0 (n == R every trial)");
}

// p(d) = 0 (logit -inf or NaN) with q(d) > 0 -> always rejected.
void test_mode_b_zero_p_rejected(Gpu& g) {
    constexpr uint32_t kV = 8u;
    constexpr uint32_t kN = 400u;
    std::vector<float> host = {0.3f, -0.2f, 1.0f, 0.1f, 0.4f, -kInf, kNaN, 0.0f,
                               0.0f, 0.0f,  0.0f, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f};
    std::vector<float> q    = {0.03f, 0.03f, 0.04f, 0.04f, 0.03f, 0.5f, 0.3f, 0.03f};
    CudaBuffer         logits = make_f32(*g.dev, host);
    CudaBuffer         qb     = make_f32(*g.dev, q);
    std::vector<int32_t> drafts(kN);
    for (uint32_t j = 0; j < kN; ++j) {
        drafts[j] = (j & 1u) ? 6 : 5;
    }
    ModeBCfg c;
    c.rows   = 2u;
    c.vocab  = kV;
    c.stride = kV;
    std::vector<int32_t> out;
    if (!run_mode_b(g, logits.view(), qb.view(), c, kN, 11u, drafts, &out, "mode_b p(d)=0")) {
        return;
    }
    bool ok = true;
    for (uint32_t j = 0; j < kN; ++j) {
        const int32_t t0 = out[2u * j];
        if (out[2u * j + 1u] != -1 || t0 < 0 || t0 >= 8 || t0 == 5 || t0 == 6) {
            ok = false;
        }
    }
    check(ok, "mode_b: draft with p(d) = 0 (-inf / NaN logit) and q(d) > 0 always rejected; residual avoids it");
}

// Zero-bias: R = 2, drafts d ~ q sampled on the HOST; marginal of out[0] must equal p_0.
void test_mode_b_zero_bias(Gpu& g) {
    constexpr uint32_t        kV   = 4u;
    constexpr uint32_t        kN   = 16000u;
    constexpr double          kTol = 0.02;
    const std::vector<float>  host = {2.0f, 1.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float>  q    = {0.05f, 0.05f, 0.45f, 0.45f};
    const std::vector<double> p    = ref_probs(host.data(), kV, 0.0f, 1.0f, 0, 1.0f, 0.0f, nullptr);
    std::vector<double>       qd(kV);
    for (uint32_t i = 0; i < kV; ++i) {
        qd[i] = static_cast<double>(q[i]);
    }
    // Analytic marginal of the naive (biased) scheme "on reject resample from p": min(p,q) + (1 - sum min) * p.
    double acc = 0.0;
    for (uint32_t i = 0; i < kV; ++i) {
        acc += std::min(p[i], qd[i]);
    }
    std::vector<double> naive(kV);
    for (uint32_t i = 0; i < kV; ++i) {
        naive[i] = std::min(p[i], qd[i]) + (1.0 - acc) * p[i];
    }
    const double naive_tv = tv_distance(naive, p);
    check(naive_tv > 2.0 * kTol, "zero-bias tolerance clearly rejects the naive resample-from-p scheme",
          fmt("naive TV %.5f tol %.3f", naive_tv, kTol));

    CudaBuffer           logits = make_f32(*g.dev, host);
    CudaBuffer           qb     = make_f32(*g.dev, q);
    std::mt19937_64      rng(2024u);
    std::vector<int32_t> drafts(kN);
    for (uint32_t j = 0; j < kN; ++j) {
        drafts[j] = host_draw(rng, qd);
    }
    ModeBCfg c;
    c.rows   = 2u;
    c.vocab  = kV;
    c.stride = kV;
    std::vector<int32_t> out;
    if (!run_mode_b(g, logits.view(), qb.view(), c, kN, 0u, drafts, &out, "mode_b zero-bias")) {
        return;
    }
    std::vector<double> f(kV, 0.0);
    uint32_t            accepted = 0;
    bool                shape    = true;
    for (uint32_t j = 0; j < kN; ++j) {
        const int32_t t0 = out[2u * j];
        if (t0 < 0 || t0 >= static_cast<int32_t>(kV)) {
            shape = false;
            continue;
        }
        f[static_cast<size_t>(t0)] += 1.0 / kN;
        if (out[2u * j + 1u] != -1) {
            ++accepted;
            if (t0 != drafts[j]) {
                shape = false;
            }
        }
    }
    const double tv   = tv_distance(f, p);
    const double rate = static_cast<double>(accepted) / kN;
    check(shape, "mode_b zero-bias: outputs well-formed (accepted -> out[0] == draft)");
    check(tv < kTol, "mode_b zero-bias: TV(marginal of out[0], p_0) < 0.02 with adversarial q",
          fmt("TV %.5f (naive would be %.5f)", tv, naive_tv));
    check(std::fabs(rate - acc) < kTol, "mode_b zero-bias: acceptance rate ~= sum_i min(p_i, q_i)",
          fmt("rate %.5f expected %.5f", rate, acc));
}

} // namespace

int main() {
    std::printf("== test_kernels_common: CPU checks ==\n");
    test_cpu_philox_kat();
    test_cpu_u01();

    int               count = 0;
    const cudaError_t ce    = cudaGetDeviceCount(&count);
    if (ce != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        std::printf("SKIP GPU checks: no CUDA device (%s)\n", ce != cudaSuccess ? cudaGetErrorString(ce) : "count 0");
        std::printf("SUMMARY: %d checks, %d failures (GPU skipped)\n", g_checks, g_failures);
        return g_failures != 0 ? 1 : 77;
    }
    std::unique_ptr<CudaDevice> dev;
    Status                      st = CudaDevice::create(&dev, 0);
    if (!st.ok() || !dev) {
        std::printf("SKIP GPU checks: CudaDevice::create failed: %s\n", st.message.c_str());
        std::printf("SUMMARY: %d checks, %d failures (GPU skipped)\n", g_checks, g_failures);
        return g_failures != 0 ? 1 : 77;
    }
    std::unique_ptr<CudaStream> stream;
    st = CudaStream::create(*dev, &stream);
    if (!st.ok() || !stream) {
        check(false, "CudaStream::create", st.message);
        std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_failures);
        return 1;
    }
    Gpu g{dev.get(), stream.get()};

    std::printf("== test_kernels_common: GPU checks ==\n");
    test_greedy_edges(g);
    test_greedy_rows_exact(g);
    test_greedy_feedback(g);
    test_greedy_batch_property(g);
    test_validation(g);
    test_mode_b_greedy(g);
    test_mode_b_conventions(g);
    test_mode_b_determinism(g);
    test_mode_b_filters(g);
    test_mode_b_frequencies(g);
    test_mode_b_q_equals_p(g);
    test_mode_b_zero_p_rejected(g);
    test_mode_b_zero_bias(g);

    std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures != 0 ? 1 : 0;
}
