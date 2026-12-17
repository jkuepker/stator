// tests/deepseek_v41/test_dsv41_exl3.cu — unit + deterministic property suite for the DeepSeek-V4.1-Flash-1214
// EXL3 v3 `mul1` kernels (src/models/deepseek_v41/kernels/ds41_exl3_{exact,mma}.cu; contract
// docs/plans/2026-12-16-deepseek-v41-math-contracts.md §1, §4.2, §8; oracle tools/eval/dsv41_reference.py).
//
// Host-only checks (run even without a GPU):
//   * mul1 codebook: host table for all 65,536 states (FP64 FMA -> one RNE rounding) has FNV-1a-64
//     0x55E1C748ED9F0CD7, computed from dsv41_reference.exl3_codebook("mul1") (and equal to the dp4a + hfma2 formula).
//   * The four real 1214 `tile00` trellis tiles (2.5 / 3 / 5 / 6 bpw) unpack (contract §1.2 u64-pair formula, written
//     independently of the kernels) to the embedded row0 / diag / sum / l2 golden values of §8.2.
//     (§8.2's sum(W_128) / ||W_128|| columns need the full 8x8-tile trellis + suh/svh, which is not embedded anywhere,
//     so they are intentionally not tested.)
//   * exl3_moe_scratch_bytes sizing.
// GPU checks:
//   * exl3_unpack_wq_exact BITWISE vs the host unpack: golden tiles, 1024x1024 random trellis per K2, and a crafted
//     K2 = 12 trellis that hits all 65,536 trellis states (every codeword decoded on the GPU == host table).
//   * Rotations: exact Sylvester ordering (unit vectors -> +-f16(1/sqrt(128)) with sign (-1)^popcount(i & j)),
//     prerotate vs FP64 (<= 1 f16 ulp), postrotate vs FP64 (F32 / BF16, accum), pre+post roundtrip & norm
//     preservation, K = 128 / 256 / 1152 / 5120, rows 1..8 / 33 / 64 with G0 bitwise row invariance.
//   * exl3_linear: all four bit-widths, non-square shapes up to 5120 x 1152 / 1152 x 5120, F32 / BF16 / accum vs FP64,
//     G0 0-bit-diff rows-exact (R = 1..8 and strict_exact R = 33, incl. zero / tiny / large rows), MMA prefill
//     (rows 16 / 33 / 47 / 64) vs strict_exact and vs FP64.
//   * Asymmetric swiglu_limit = 10: gate clamped above ONLY (g = -50 is NOT clamped: output underflows to exactly 0,
//     a symmetric clamp would not), up clamped to [-10, 10] on both sides, configurable limit, invalid limits.
//   * exl3_moe_routed: top_k = 6 (backbone-like K = 5120, N_local = 1152 and small shapes) and top_k = 3
//     (DSpark-like, 3 bpw), mixed bit-widths, invalid expert ids, accum_y, G0 bitwise R = 1..8 with overlapping and
//     disjoint expert sets, strict_exact R = 33 G0, MMA grouped prefill (rows 16 / 32 / 47 / 70; skewed routing with
//     0-token, 1-token and > 64-token experts) vs strict_exact and FP64.
//   * exl3_moe_shared (5 bpw): FP64, G0, accum (shared on top of routed), MMA vs exact.
//   * Argument validation (no writes on failure), 256 B canaries around every output.
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (host-only checks passed).

#include "models/deepseek_v41/kernels/dsv41_kernels.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
namespace dsv = stator::deepseek_v41;
namespace dk  = stator::deepseek_v41::kernels;

namespace {

// =================================================================================================================
// Reporting
// =================================================================================================================
int g_checks   = 0;
int g_failures = 0;

__attribute__((format(printf, 2, 3))) bool report(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

void print_summary() {
    std::printf("\n=== test_dsv41_exl3: %d checks, %d failures ===\n", g_checks, g_failures);
}

[[noreturn]] void fatal(const char* what, const char* msg) {
    ++g_failures;
    std::printf("  [FAIL] FATAL: %s: %s (aborting)\n", what, msg);
    print_summary();
    std::fflush(stdout);
    std::exit(1);
}

// =================================================================================================================
// Deterministic randomness (SplitMix64)
// =================================================================================================================
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return uint32_t(next() >> 32); }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    double   unif(double lo, double hi) { return lo + (hi - lo) * (double(next() >> 11) / 9007199254740992.0); }
};

// =================================================================================================================
// Exact FP16 / BF16 host conversions
// =================================================================================================================
double h2d(uint16_t h) {
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    double         v;
    if (e == 0u) {
        v = std::ldexp(double(m), -24);
    } else if (e == 31u) {
        v = m != 0u ? std::nan("") : HUGE_VAL;
    } else {
        v = std::ldexp(double(1024u + m), int(e) - 25);
    }
    return (h & 0x8000u) != 0u ? -v : v;
}

// Correctly rounded (RNE) double -> binary16.
uint16_t d2h(double x) {
    if (std::isnan(x)) {
        return 0x7E00u;
    }
    const uint16_t sign = std::signbit(x) ? 0x8000u : 0u;
    const double   a    = std::fabs(x);
    if (a >= 65520.0) {
        return uint16_t(sign | 0x7C00u);
    }
    if (a == 0.0) {
        return sign;
    }
    int e2 = 0;
    (void)std::frexp(a, &e2);  // a in [2^(e2-1), 2^e2)
    const int ex = e2 - 1;
    if (ex < -14) {
        const double r = std::nearbyint(std::ldexp(a, 24));  // subnormal units of 2^-24
        return uint16_t(sign | uint32_t(r));                 // r == 1024 -> smallest normal (0x0400)
    }
    double   r    = std::nearbyint(std::ldexp(a, 10 - ex));  // in [1024, 2048]
    int      ee   = ex + 15;
    uint32_t mant = uint32_t(r);
    if (mant == 2048u) {
        mant = 1024u;
        ++ee;
    }
    if (ee >= 31) {
        return uint16_t(sign | 0x7C00u);
    }
    return uint16_t(sign | (uint32_t(ee) << 10) | (mant - 1024u));
}

float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// =================================================================================================================
// mul1 codebook & trellis host reference (contract §1.2–§1.4)
// =================================================================================================================
uint16_t mul1_ref(uint32_t s) {
    const uint32_t x = s * 0x83DCD12Du;
    const uint32_t h = 1024u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
    // h * fp16(0x1EEE) + fp16(0xC931) is exact in FP64; one RNE rounding to FP16 == __hfma2.
    return d2h(double(h) * h2d(0x1EEEu) + h2d(0xC931u));
}

const std::vector<uint16_t>& mul1_table() {
    static const std::vector<uint16_t> t = [] {
        std::vector<uint16_t> v(65536);
        for (uint32_t s = 0; s < 65536u; ++s) {
            v[s] = mul1_ref(s);
        }
        return v;
    }();
    return t;
}

uint32_t end_bit(uint32_t p, uint32_t k2) {
    const uint32_t p1 = p + 1u;
    return (k2 & 1u) != 0u ? (p1 * k2 - (p1 & 1u)) / 2u : p1 * (k2 / 2u);
}

uint32_t tile_state(const uint32_t* tile, uint32_t k2, uint32_t p) {
    const uint32_t nw    = 4u * k2;
    const uint32_t ring  = 32u * nw;
    const uint32_t first = (end_bit(p, k2) + ring - 16u) % ring;
    const uint32_t i0    = first >> 5;
    const uint32_t off   = first & 31u;
    const uint32_t i1    = (i0 + 1u) % nw;
    const uint64_t pair  = (uint64_t(tile[i0]) << 32) | uint64_t(tile[i1]);
    return uint32_t((pair >> (48u - off)) & 0xFFFFu);
}

void tile_pos(uint32_t p, uint32_t& row, uint32_t& col) {
    const uint32_t lane = p / 8u;
    const uint32_t j    = p % 8u;
    row                 = 2u * (lane % 4u) + (j % 2u) + 8u * ((j % 4u) / 2u);
    col                 = lane / 4u + 8u * (j / 4u);
}

std::vector<uint16_t> host_unpack(const uint32_t* words, uint32_t k, uint32_t n, uint32_t k2) {
    const std::vector<uint16_t>& tab = mul1_table();
    std::vector<uint16_t>        wq(size_t(k) * n);
    const uint32_t               kt  = k / 16u;
    const uint32_t               nt  = n / 16u;
    const uint32_t               tw  = 4u * k2;
    for (uint32_t a = 0; a < kt; ++a) {
        for (uint32_t b = 0; b < nt; ++b) {
            const uint32_t* tile = words + (size_t(a) * nt + b) * tw;
            for (uint32_t p = 0; p < 256u; ++p) {
                uint32_t r;
                uint32_t c;
                tile_pos(p, r, c);
                wq[size_t(a * 16u + r) * n + b * 16u + c] = tab[tile_state(tile, k2, p)];
            }
        }
    }
    return wq;
}

std::vector<uint32_t> i16_to_words(const std::vector<int16_t>& t) {
    std::vector<uint32_t> w(t.size() / 2u);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = uint32_t(uint16_t(t[2 * i])) | (uint32_t(uint16_t(t[2 * i + 1])) << 16);
    }
    return w;
}

uint64_t fnv1a_u16(const std::vector<uint16_t>& v) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint16_t x : v) {
        h ^= uint64_t(x & 0xFFu);
        h *= 0x100000001b3ULL;
        h ^= uint64_t(x >> 8);
        h *= 0x100000001b3ULL;
    }
    return h;
}

// =================================================================================================================
// Real 1214 tile00 golden vectors (tools/eval/dsv41_reference.py `_REAL_EXL3_TILES`, contract §8.2)
// =================================================================================================================
struct GoldenTile {
    uint32_t             k2;
    const char*          name;
    std::vector<int16_t> tile;
    double               row0[8];
    double               diag[8];
    double               sum;
    double               l2;
};

std::vector<GoldenTile> golden_tiles() {
    return {
        {5u,
         "layers.0.ffn.experts.0.w1 (2.5 bpw)",
         {-5091,  14387,  -14195, -9472,  -2625, -25982, 26541,  30877,  -25727, -9088, 9875,   -4009,  -3005, -11595,
          -10354, 2034,   -5122,  24995,  21228, 6743,   -7056,  31343,  -1955,  -9761, -1916,  25149,  -13249, 23187,
          -3683,  -12648, -5352,  -27164, 15317, 31,     -32622, 7441,   -27239, -9567, -21793, 19418},
         {0.390625, -0.42822265625, -0.52978515625, -0.455322265625, 1.2841796875, -0.2386474609375, 0.174072265625,
          -1.4365234375},
         {0.390625, 0.458251953125, 0.7626953125, -1.369140625, -1.7685546875, 0.91845703125, 0.00495147705078125,
          0.410888671875},
         3.416877746582e+00,
         1.626133597806e+01},
        {6u,
         "mtp.0.ffn.experts.0.w1 (3.0 bpw)",
         {-1798, 15155,  4577,  27089,  -19641, -25471, 31692,  25256,  16353, 24834,  -21758, -9605,
          -6051, 19024,  -17487, 22412, 9812,   4419,   30575,  -29015, -30675, 7579,  2324,   -16803,
          27731, -8568,  23241, -7380,  -8271,  1532,   49,     -7263,  -17947, -6377, -23924, 22648,
          10593, 7442,   14327, -24158, 1944,   10517,  10564,  -25390, 28052,  -12486, -9295, -9677},
         {-0.31982421875, -0.69189453125, -1.8154296875, 0.93212890625, -1.5517578125, -1.009765625, 1.17578125,
          -0.0830078125},
         {-0.31982421875, -0.306396484375, -0.10333251953125, -0.51611328125, -0.52294921875, -0.50244140625,
          -0.110107421875, 1.845703125},
         -1.417025756836e+01,
         1.474438254433e+01},
        {10u,
         "layers.0.attn.wkv (5.0 bpw)",
         {-16620, 5779,   28122,  -5239,  24876,  -3688,  26999,  -8322,  -7830,  -26120, 10066,  -23330, -13712, 18918,
          3244,   -22408, -11957, -4812,  27685,  12294,  30483,  -31540, -16850, 15276,  -30763, -31538, 26973,  -755,
          2339,   -21112, 15595,  26257,  21054,  -16311, 27384,  16937,  -25809, -32399, 3093,   -9427,  13070,  32113,
          -20248, 5253,   10405,  5917,   -8384,  29498,  26113,  -17983, 13841,  4316,   27650,  4207,   32524,  539,
          21951,  -4048,  25862,  -11685, 13154,  -11762, -25838, -23432, 1529,   -30107, -8667,  27064,  -4220,  22229,
          -1778,  -24898, 5770,   -9418,  26457,  195,    -5119,  -10490, 2034,   22714},
         {-0.455322265625, -0.658203125, 0.228271484375, 1.40625, 0.086181640625, -0.2724609375, -0.61083984375,
          1.337890625},
         {-0.455322265625, 1.541015625, -0.9287109375, 0.9794921875, 0.56005859375, -0.658203125, -0.482177734375,
          -1.0166015625},
         8.403755187988e+00,
         1.369617684035e+01},
        {12u,
         "head (6.0 bpw)",
         {-11313, 28438,  26053,  -31578, -4811,  28522,  4056,   -12252, -28412, -24670, 18795,  -20749,
          -25268, -6062,  -10811, 13144,  -19891, 7504,   17365,  -16205, 24822,  20862,  4197,   10263,
          22821,  21965,  6269,   6614,   7458,   18079,  -20417, -6254,  5402,   -7932,  -8213,  13227,
          17381,  29624,  17602,  -27135, 3694,   14525,  -1493,  9643,   12605,  -8701,  -30809, 18049,
          -31777, 28168,  19068,  21489,  -814,   7979,   24224,  28020,  -19860, -12547, 29771,  -29057,
          -3686,  7529,   -27803, -1208,  -24549, -2700,  -29939, -5268,  10343,  27521,  13757,  -32403,
          20792,  29806,  3892,   27633,  -11955, -9062,  -5819,  12308,  -2772,  7761,   -521,   -19199,
          -7836,  -21967, -8795,  17210,  9723,   -4604,  -22499, -10457, -11959, -15748, -11519, 21357},
         {-0.062744140625, -0.6513671875, 1.5205078125, 0.65478515625, 0.8037109375, 0.228271484375, 0.71533203125,
          -0.63134765625},
         {-0.062744140625, -0.31982421875, -0.448486328125, 0.465087890625, -0.1439208984375, -0.0491943359375,
          -0.13720703125, -0.387451171875},
         -7.995971679688e+00,
         8.616572280079e+00},
    };
}

// Checks a 16x16 F16 tile (row stride ld) against the golden row0 / diag / sum / l2.
bool golden_tile_ok(const GoldenTile& g, const uint16_t* wq, uint32_t ld, std::string* why) {
    double sum = 0.0;
    double sq  = 0.0;
    for (uint32_t r = 0; r < 16u; ++r) {
        for (uint32_t c = 0; c < 16u; ++c) {
            const double v = h2d(wq[size_t(r) * ld + c]);
            sum += v;
            sq += v * v;
        }
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        if (h2d(wq[i]) != g.row0[i]) {
            *why = "row0[" + std::to_string(i) + "]";
            return false;
        }
        if (h2d(wq[size_t(i) * ld + i]) != g.diag[i]) {
            *why = "diag[" + std::to_string(i) + "]";
            return false;
        }
    }
    if (std::fabs(sum - g.sum) > 1e-9 || std::fabs(std::sqrt(sq) - g.l2) > 1e-9) {
        *why = "sum/l2";
        return false;
    }
    return true;
}

// =================================================================================================================
// FP64 rotation / GEMM / MoE references
// =================================================================================================================
constexpr double kInvSqrt128 = 0.08838834764831844055;  // 1 / sqrt(128)

void fwht128(double* v) {
    for (uint32_t len = 1; len < 128u; len <<= 1) {
        for (uint32_t i = 0; i < 128u; i += 2u * len) {
            for (uint32_t j = i; j < i + len; ++j) {
                const double a = v[j];
                const double b = v[j + len];
                v[j]           = a + b;
                v[j + len]     = a - b;
            }
        }
    }
}

// x~ = f16(H~(x * suh)) (returned as exact doubles of the f16 values), or unrounded when round_f16 == false.
std::vector<double> ref_prerot(const std::vector<double>& x, const uint16_t* suh, bool round_f16 = true) {
    std::vector<double> v(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        v[i] = x[i] * h2d(suh[i]);
    }
    for (size_t b = 0; b < v.size(); b += 128u) {
        fwht128(v.data() + b);
    }
    for (double& e : v) {
        e *= kInvSqrt128;
        if (round_f16) {
            e = h2d(d2h(e));
        }
    }
    return v;
}

std::vector<double> ref_postrot(std::vector<double> y, const uint16_t* svh) {
    for (size_t b = 0; b < y.size(); b += 128u) {
        fwht128(y.data() + b);
    }
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] = y[i] * kInvSqrt128 * h2d(svh[i]);
    }
    return y;
}

struct HostMat {
    uint32_t              k  = 0;
    uint32_t              n  = 0;
    uint32_t              k2 = 0;
    std::vector<uint32_t> words;
    std::vector<uint16_t> suh;
    std::vector<uint16_t> svh;
    std::vector<float>    wqf;  // exact unpacked Wq (lazy)

    void unpack() {
        if (wqf.empty()) {
            const std::vector<uint16_t> bits = host_unpack(words.data(), k, n, k2);
            wqf.resize(bits.size());
            for (size_t i = 0; i < bits.size(); ++i) {
                wqf[i] = float(h2d(bits[i]));
            }
        }
    }
};

std::vector<uint16_t> rand_scale_h(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& h : v) {
        const double m = r.unif(lo, hi);
        h              = d2h((r.next() & 1u) != 0u ? -m : m);
    }
    return v;
}

std::vector<uint16_t> rand_bf16(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        x = f2bf(float(r.unif(lo, hi)));
    }
    return v;
}

HostMat make_mat(Rng& r, uint32_t k, uint32_t n, uint32_t k2, double suh_lo, double suh_hi, double svh_lo,
                 double svh_hi) {
    HostMat m;
    m.k  = k;
    m.n  = n;
    m.k2 = k2;
    m.words.resize(size_t(k / 16u) * (n / 16u) * 4u * k2);
    for (auto& w : m.words) {
        w = r.u32();
    }
    m.suh = rand_scale_h(r, k, suh_lo, suh_hi);
    m.svh = rand_scale_h(r, n, svh_lo, svh_hi);
    return m;
}

std::vector<double> ref_gemm(const std::vector<double>& xt, HostMat& m) {
    m.unpack();
    std::vector<double> y(m.n, 0.0);
    for (uint32_t kk = 0; kk < m.k; ++kk) {
        const double xv = xt[kk];
        if (xv == 0.0) {
            continue;
        }
        const float* w = m.wqf.data() + size_t(kk) * m.n;
        for (uint32_t c = 0; c < m.n; ++c) {
            y[c] += xv * double(w[c]);
        }
    }
    return y;
}

std::vector<double> ref_linear(const std::vector<double>& x, HostMat& m) {
    return ref_postrot(ref_gemm(ref_prerot(x, m.suh.data()), m), m.svh.data());
}

enum class Clamp { Asym, Sym, None, UpOnlyUp };

double swiglu_ref(double g, double u, double lim, Clamp c) {
    switch (c) {
    case Clamp::Asym:
        g = std::min(g, lim);
        u = std::min(std::max(u, -lim), lim);
        break;
    case Clamp::Sym:
        g = std::min(std::max(g, -lim), lim);
        u = std::min(std::max(u, -lim), lim);
        break;
    case Clamp::None:
        break;
    case Clamp::UpOnlyUp:  // (wrong) upper-only clamp on the up projection
        g = std::min(g, lim);
        u = std::min(u, lim);
        break;
    }
    return g / (1.0 + std::exp(-g)) * u;
}

struct GuStats {
    uint32_t g_hi = 0;
    uint32_t g_lo = 0;
    uint32_t u_hi = 0;
    uint32_t u_lo = 0;
};

// z = expert(x) for one row (no routing weight).
std::vector<double> ref_expert(const std::vector<double>& x, HostMat& w1, HostMat& w3, HostMat& w2, double lim,
                               Clamp c, GuStats* st = nullptr) {
    const std::vector<double> g = ref_postrot(ref_gemm(ref_prerot(x, w1.suh.data()), w1), w1.svh.data());
    const std::vector<double> u = ref_postrot(ref_gemm(ref_prerot(x, w3.suh.data()), w3), w3.svh.data());
    std::vector<double>       a(g.size());
    for (size_t i = 0; i < g.size(); ++i) {
        a[i] = swiglu_ref(g[i], u[i], lim, c);
        if (st != nullptr) {
            st->g_hi += g[i] > lim ? 1u : 0u;
            st->g_lo += g[i] < -lim ? 1u : 0u;
            st->u_hi += u[i] > lim ? 1u : 0u;
            st->u_lo += u[i] < -lim ? 1u : 0u;
        }
    }
    return ref_postrot(ref_gemm(ref_prerot(a, w2.suh.data()), w2), w2.svh.data());
}

std::vector<double> bf16_row(const std::vector<uint16_t>& x, size_t row, uint32_t k) {
    std::vector<double> v(k);
    for (uint32_t i = 0; i < k; ++i) {
        v[i] = double(bf2f(x[row * k + i]));
    }
    return v;
}

struct Cmp {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double rel_l2  = 0.0;
};

Cmp compare(const double* ref, const float* got, size_t n) {
    Cmp    c;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - ref[i];
        c.max_abs      = std::max(c.max_abs, std::isfinite(d) ? std::fabs(d) : HUGE_VAL);
        c.max_ref      = std::max(c.max_ref, std::fabs(ref[i]));
        num += d * d;
        den += ref[i] * ref[i];
    }
    c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return c;
}

bool cmp_ok(const Cmp& c, double rel_l2_tol, double abs_frac_tol) {
    return c.rel_l2 <= rel_l2_tol && c.max_abs <= abs_frac_tol * std::max(c.max_ref, 1e-30);
}

// =================================================================================================================
// GPU harness: managed buffers with 256 B canaries
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
};
Gpu* g_gpu = nullptr;

constexpr uint64_t kGuard  = 256;
constexpr uint8_t  kCanary = 0xA5u;

struct Buf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    uint8_t*   raw() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T> T* as() const { return reinterpret_cast<T*>(raw() + kGuard); }
    BufferView view() const { return cb.view(kGuard, bytes); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(kGuard + off, len); }
};

Buf make_buf(uint64_t bytes) {
    Buf            b;
    const uint64_t payload = std::max<uint64_t>(bytes, 16u);
    const uint64_t total   = ((payload + 255u) / 256u) * 256u + 2u * kGuard;
    const Status   st      = g_gpu->dev->alloc_managed(total, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        fatal("alloc_managed", st.message.c_str());
    }
    b.bytes = payload;
    std::memset(b.raw(), kCanary, size_t(b.cb.size));
    std::memset(b.raw() + kGuard, 0, size_t(payload));
    return b;
}

template <typename T> Buf upload(const std::vector<T>& v) {
    Buf b = make_buf(v.size() * sizeof(T));
    if (!v.empty()) {
        std::memcpy(b.as<uint8_t>(), v.data(), v.size() * sizeof(T));
    }
    return b;
}

bool guards_ok(const Buf& b) {
    const uint8_t* p = b.raw();
    for (uint64_t i = 0; i < kGuard; ++i) {
        if (p[i] != kCanary) {
            return false;
        }
    }
    for (uint64_t i = kGuard + b.bytes; i < b.cb.size; ++i) {
        if (p[i] != kCanary) {
            return false;
        }
    }
    return true;
}

void sync_or_die(const char* what) {
    const Status st = g_gpu->stream->synchronize();
    if (!st.ok()) {
        fatal(what, st.message.c_str());
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fatal(what, cudaGetErrorString(e));
    }
}

bool st_ok(const Status& st, const char* what) {
    if (!st.ok()) {
        report(false, "%s returned error: %s", what, st.message.c_str());
        return false;
    }
    return true;
}

struct DevMat {
    Buf                 tr;
    Buf                 suh;
    Buf                 svh;
    dsv::Exl3MatrixView v;
};

DevMat upload_mat(const HostMat& m) {
    DevMat d;
    d.tr        = upload(m.words);
    d.suh       = upload(m.suh);
    d.svh       = upload(m.svh);
    d.v.trellis = d.tr.view();
    d.v.suh     = d.suh.view();
    d.v.svh     = d.svh.view();
    d.v.k       = m.k;
    d.v.n       = m.n;
    d.v.k2      = m.k2;
    return d;
}

struct DevBank {
    Buf                     tr;
    Buf                     suh;
    Buf                     svh;
    dsv::Exl3ExpertBankView v;
};

DevBank upload_bank(const std::vector<HostMat>& ms) {
    std::vector<uint32_t> w;
    std::vector<uint16_t> su;
    std::vector<uint16_t> sv;
    for (const HostMat& m : ms) {
        w.insert(w.end(), m.words.begin(), m.words.end());
        su.insert(su.end(), m.suh.begin(), m.suh.end());
        sv.insert(sv.end(), m.svh.begin(), m.svh.end());
    }
    DevBank d;
    d.tr            = upload(w);
    d.suh           = upload(su);
    d.svh           = upload(sv);
    d.v.trellis     = d.tr.view();
    d.v.suh         = d.suh.view();
    d.v.svh         = d.svh.view();
    d.v.num_experts = uint32_t(ms.size());
    d.v.k           = ms[0].k;
    d.v.n           = ms[0].n;
    d.v.k2          = ms[0].k2;
    return d;
}

std::vector<HostMat> make_bank(Rng& r, uint32_t E, uint32_t k, uint32_t n, uint32_t k2, double svh_lo,
                               double svh_hi) {
    std::vector<HostMat> v;
    v.reserve(E);
    for (uint32_t e = 0; e < E; ++e) {
        v.push_back(make_mat(r, k, n, k2, 0.5, 1.5, svh_lo, svh_hi));
    }
    return v;
}

bool bits_equal(const float* a, const float* b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// ---- call wrappers ----------------------------------------------------------------------------------------------
std::vector<float> linear_call(const DevMat& m, const uint16_t* x, uint32_t rows, bool strict, bool* ok,
                               const char* what) {
    Buf xb = make_buf(uint64_t(rows) * m.v.k * 2u);
    std::memcpy(xb.as<uint8_t>(), x, size_t(rows) * m.v.k * 2u);
    Buf          y  = make_buf(uint64_t(rows) * m.v.n * 4u);
    Buf          sh = make_buf(uint64_t(rows) * m.v.k * 2u);
    Buf          sf = make_buf(uint64_t(rows) * m.v.n * 4u);
    const Status st = dk::exl3_linear(*g_gpu->stream, xb.view(), m.v, y.view(), sh.view(), sf.view(), rows, true,
                                      false, strict);
    *ok             = st_ok(st, what);
    sync_or_die(what);
    if (!guards_ok(y) || !guards_ok(sh) || !guards_ok(sf)) {
        report(false, "%s: canary overwritten", what);
        *ok = false;
    }
    return std::vector<float>(y.as<float>(), y.as<float>() + size_t(rows) * m.v.n);
}

struct MoeIn {
    std::vector<uint16_t> x;
    std::vector<int32_t>  ids;
    std::vector<float>    wts;
};

std::vector<float> routed_call(const DevBank& w1, const DevBank& w3, const DevBank& w2, const MoeIn& in,
                               uint32_t row0, uint32_t rows, uint32_t top_k, bool strict, bool* ok,
                               const char* what, const std::vector<float>* y0 = nullptr) {
    const uint32_t K  = w1.v.k;
    const uint32_t N  = w1.v.n;
    std::vector<uint16_t> xs(in.x.begin() + std::ptrdiff_t(size_t(row0) * K), in.x.begin() + std::ptrdiff_t(size_t(row0 + rows) * K));
    std::vector<int32_t>  is(in.ids.begin() + std::ptrdiff_t(size_t(row0) * top_k),
                            in.ids.begin() + std::ptrdiff_t(size_t(row0 + rows) * top_k));
    std::vector<float>    ws(in.wts.begin() + std::ptrdiff_t(size_t(row0) * top_k),
                            in.wts.begin() + std::ptrdiff_t(size_t(row0 + rows) * top_k));
    Buf xb = upload(xs);
    Buf ib = upload(is);
    Buf wb = upload(ws);
    Buf y  = make_buf(uint64_t(rows) * K * 4u);
    if (y0 != nullptr) {
        std::memcpy(y.as<uint8_t>(), y0->data() + size_t(row0) * K, size_t(rows) * K * 4u);
    }
    Buf          sc = make_buf(dk::exl3_moe_scratch_bytes(rows, K, N, top_k));
    const Status st = dk::exl3_moe_routed(*g_gpu->stream, xb.view(), ib.view(), wb.view(), w1.v, w3.v, w2.v,
                                          y.view(), sc.view(), rows, top_k, dsv::kSwigluLimit, y0 != nullptr, strict);
    *ok             = st_ok(st, what);
    sync_or_die(what);
    if (!guards_ok(y) || !guards_ok(sc)) {
        report(false, "%s: canary overwritten", what);
        *ok = false;
    }
    return std::vector<float>(y.as<float>(), y.as<float>() + size_t(rows) * K);
}

std::vector<float> shared_call(const DevMat& w1, const DevMat& w3, const DevMat& w2, const std::vector<uint16_t>& x,
                               uint32_t rows, bool strict, float limit, bool* ok, const char* what,
                               const std::vector<float>* y0 = nullptr) {
    const uint32_t K  = w1.v.k;
    const uint32_t N  = w1.v.n;
    Buf            xb = make_buf(uint64_t(rows) * K * 2u);
    std::memcpy(xb.as<uint8_t>(), x.data(), size_t(rows) * K * 2u);
    Buf y = make_buf(uint64_t(rows) * K * 4u);
    if (y0 != nullptr) {
        std::memcpy(y.as<uint8_t>(), y0->data(), size_t(rows) * K * 4u);
    }
    Buf          sc = make_buf(dk::exl3_moe_scratch_bytes(rows, K, N, 1u));
    const Status st = dk::exl3_moe_shared(*g_gpu->stream, xb.view(), w1.v, w3.v, w2.v, y.view(), sc.view(), rows,
                                          limit, y0 != nullptr, strict);
    *ok             = st_ok(st, what);
    sync_or_die(what);
    if (!guards_ok(y) || !guards_ok(sc)) {
        report(false, "%s: canary overwritten", what);
        *ok = false;
    }
    return std::vector<float>(y.as<float>(), y.as<float>() + size_t(rows) * K);
}

// =================================================================================================================
// Host-only tests
// =================================================================================================================
void test_mul1_host() {
    section("mul1 codebook (host, all 65,536 states)");
    const std::vector<uint16_t>& t = mul1_table();
    const uint64_t               h = fnv1a_u16(t);
    report(h == 0x55E1C748ED9F0CD7ULL, "FNV-1a-64 of the 65,536 FP16 codewords = 0x%016" PRIX64
                                       " (reference 0x55E1C748ED9F0CD7)", h);
    const uint16_t first8[8] = {0xC2E8u, 0x3921u, 0xB72Du, 0x3239u, 0xBB29u, 0xB409u, 0xBD5Eu, 0xB997u};
    bool           ok        = t[65535] == 0xB936u;
    for (uint32_t i = 0; i < 8u; ++i) {
        ok = ok && t[i] == first8[i];
    }
    report(ok, "table[0..7] and table[65535] match the reference bit patterns");
    report(h2d(0x1EEEu) == 1774.0 / 262144.0 && h2d(0xC931u) == -10.3828125,
           "0x1EEE == 1774 * 2^-18 (0.0067672729..., NOT the contract's decimal typo 0.00579...), 0xC931 == -10.3828125");
    // byte-sum identity: 0x6400 + byte_sum is the FP16 encoding of 1024 + byte_sum (no exponent carry).
    bool carry_ok = true;
    for (uint32_t bs = 0; bs <= 1020u; ++bs) {
        carry_ok = carry_ok && h2d(uint16_t(0x6400u + bs)) == double(1024u + bs);
    }
    report(carry_ok, "0x6400 + byte_sum == fp16(1024 + byte_sum) for every byte_sum in [0, 1020]");
}

void test_golden_host() {
    section("Real 1214 tile00 golden vectors (host unpack)");
    for (const GoldenTile& g : golden_tiles()) {
        const std::vector<uint32_t> w  = i16_to_words(g.tile);
        const std::vector<uint16_t> wq = host_unpack(w.data(), 16u, 16u, g.k2);
        std::string                 why;
        report(g.tile.size() == 8u * g.k2 && golden_tile_ok(g, wq.data(), 16u, &why), "%s: host row0/diag/sum/l2 %s",
               g.name, why.empty() ? "match" : why.c_str());
    }
}

void test_scratch_bytes_host() {
    section("exl3_moe_scratch_bytes");
    const uint64_t a = dk::exl3_moe_scratch_bytes(8u, 5120u, 1152u, 6u);
    const uint64_t P = 48u;
    const uint64_t need = P * 5120u * 4u + P * 1152u * (4u + 4u + 2u);
    report(a >= need && (a % 256u) == 0u, "rows=8 K=5120 N=1152 top_k=6: %" PRIu64 " B >= %" PRIu64 " B, 256-aligned",
           a, need);
    bool mono = true;
    for (uint32_t r = 1; r < 80u; ++r) {
        mono = mono && dk::exl3_moe_scratch_bytes(r + 1u, 512u, 256u, 6u) >= dk::exl3_moe_scratch_bytes(r, 512u, 256u, 6u);
    }
    report(mono, "monotone in rows (1..80)");
    report(dk::exl3_moe_scratch_bytes(4u, 512u, 256u, 1u) < dk::exl3_moe_scratch_bytes(4u, 512u, 256u, 6u),
           "shared-expert scratch (top_k = 1) smaller than routed");
}

// =================================================================================================================
// GPU tests
// =================================================================================================================
std::vector<uint16_t> gpu_unpack(const DevMat& m, bool* ok, const char* what) {
    Buf          out = make_buf(uint64_t(m.v.k) * m.v.n * 2u);
    const Status st  = dk::exl3_unpack_wq_exact(*g_gpu->stream, m.v, out.view());
    *ok              = st_ok(st, what);
    sync_or_die(what);
    if (!guards_ok(out)) {
        report(false, "%s: canary overwritten", what);
        *ok = false;
    }
    return std::vector<uint16_t>(out.as<uint16_t>(), out.as<uint16_t>() + size_t(m.v.k) * m.v.n);
}

void test_unpack_golden() {
    section("exl3_unpack_wq_exact: real 1214 tile00 golden vectors (GPU)");
    Rng r(0x601DE7ULL);
    for (const GoldenTile& g : golden_tiles()) {
        // 16 x 16 single tile and tile [0, 0] of a random 128 x 128 matrix.
        for (uint32_t dim : {16u, 128u}) {
            HostMat m = make_mat(r, dim, dim, g.k2, 1.0, 1.0, 1.0, 1.0);
            const std::vector<uint32_t> w = i16_to_words(g.tile);
            std::copy(w.begin(), w.end(), m.words.begin());
            DevMat                      d = upload_mat(m);
            bool                        ok;
            const std::vector<uint16_t> wq   = gpu_unpack(d, &ok, "unpack golden");
            const std::vector<uint16_t> host = host_unpack(m.words.data(), dim, dim, g.k2);
            std::string                 why;
            report(ok && golden_tile_ok(g, wq.data(), dim, &why) && wq == host,
                   "%s K=N=%u: GPU tile00 row0/diag/sum/l2 %s, full matrix bitwise == host", g.name, dim,
                   why.empty() ? "match" : why.c_str());
        }
    }
}

void test_unpack_random() {
    section("exl3_unpack_wq_exact: random 1024 x 1024 trellis per bit-width (bitwise vs host)");
    Rng r(0xC0DEB00CULL);
    for (uint32_t k2 : {5u, 6u, 10u, 12u}) {
        HostMat                     m    = make_mat(r, 1024u, 1024u, k2, 1.0, 1.0, 1.0, 1.0);
        DevMat                      d    = upload_mat(m);
        bool                        ok;
        const std::vector<uint16_t> wq   = gpu_unpack(d, &ok, "unpack random");
        const std::vector<uint16_t> host = host_unpack(m.words.data(), 1024u, 1024u, k2);
        size_t                      bad  = 0;
        for (size_t i = 0; i < wq.size(); ++i) {
            bad += wq[i] != host[i] ? 1u : 0u;
        }
        report(ok && bad == 0u, "K2=%u (%.1f bpw): %zu / %zu mismatches", k2, double(k2) / 2.0, bad, wq.size());
    }
    // Non-square, non-128 multiple (16-aligned) shape.
    HostMat                     m    = make_mat(r, 48u, 80u, 5u, 1.0, 1.0, 1.0, 1.0);
    DevMat                      d    = upload_mat(m);
    bool                        ok;
    const std::vector<uint16_t> wq   = gpu_unpack(d, &ok, "unpack 48x80");
    report(ok && wq == host_unpack(m.words.data(), 48u, 80u, 5u), "K=48, N=80 (16-aligned) bitwise == host");
}

// Crafted K2 = 12 trellis: positions p = 3m (m = 0..84) have disjoint 16-bit windows, so every state can be planted.
void test_unpack_all_states() {
    section("exl3_unpack_wq_exact: all 65,536 mul1 codewords decoded on the GPU (crafted 6 bpw trellis)");
    constexpr uint32_t kK2 = 12u, kRing = 32u * 4u * kK2, kNt = 104u, kKt = 8u, kTiles = kKt * kNt;
    Rng                r(0xA11C0DEULL);
    HostMat            m;
    m.k  = kKt * 16u;
    m.n  = kNt * 16u;
    m.k2 = kK2;
    m.words.assign(size_t(kTiles) * 4u * kK2, 0u);
    m.suh.assign(m.k, 0x3C00u);
    m.svh.assign(m.n, 0x3C00u);
    std::vector<uint8_t> bits(kRing);
    bool                 plant_ok = true;
    for (uint32_t t = 0; t < kTiles; ++t) {
        for (auto& b : bits) {
            b = uint8_t(r.next() & 1u);
        }
        for (uint32_t mm = 0; mm < 85u; ++mm) {
            const uint32_t s     = (t * 85u + mm) & 0xFFFFu;
            const uint32_t first = (end_bit(3u * mm, kK2) + kRing - 16u) % kRing;
            for (uint32_t b = 0; b < 16u; ++b) {
                bits[(first + b) % kRing] = uint8_t((s >> (15u - b)) & 1u);
            }
        }
        uint32_t* tile = m.words.data() + size_t(t) * 4u * kK2;
        for (uint32_t w = 0; w < 4u * kK2; ++w) {
            uint32_t v = 0;
            for (uint32_t b = 0; b < 32u; ++b) {
                v |= uint32_t(bits[32u * w + b]) << (31u - b);
            }
            tile[w] = v;
        }
        for (uint32_t mm = 0; mm < 85u; ++mm) {
            plant_ok = plant_ok && tile_state(tile, kK2, 3u * mm) == ((t * 85u + mm) & 0xFFFFu);
        }
    }
    report(plant_ok, "host state extraction recovers every planted state");
    DevMat                       d = upload_mat(m);
    bool                         ok;
    const std::vector<uint16_t>  wq  = gpu_unpack(d, &ok, "unpack crafted");
    const std::vector<uint16_t>& tab = mul1_table();
    std::vector<uint8_t>         covered(65536, 0);
    size_t                       bad = 0;
    for (uint32_t t = 0; t < kTiles; ++t) {
        const uint32_t kt = t / kNt;
        const uint32_t nt = t % kNt;
        for (uint32_t mm = 0; mm < 85u; ++mm) {
            const uint32_t s = (t * 85u + mm) & 0xFFFFu;
            uint32_t       row;
            uint32_t       col;
            tile_pos(3u * mm, row, col);
            const uint16_t got = wq[size_t(kt * 16u + row) * m.n + nt * 16u + col];
            bad += got != tab[s] ? 1u : 0u;
            covered[s] = 1u;
        }
    }
    size_t ncov = 0;
    for (uint8_t c : covered) {
        ncov += c;
    }
    report(ok && ncov == 65536u && bad == 0u, "%zu / 65536 states covered, %zu GPU decode mismatches vs host table",
           ncov, bad);
    report(wq == host_unpack(m.words.data(), m.k, m.n, kK2), "full crafted matrix bitwise == host unpack");
}

void test_rotations() {
    section("Block-128 Sylvester FWHT pre/post rotations");
    Rng r(0x40717E5ULL);
    // (a) Exact Sylvester ordering: e_i -> (-1)^popcount(i & j) * f16(fp32(1/sqrt(128))).
    {
        const uint32_t     K = 128u;
        std::vector<float> xf(size_t(K) * K, 0.0f);
        std::vector<uint16_t> xb(size_t(K) * K, 0u);
        for (uint32_t i = 0; i < K; ++i) {
            xf[size_t(i) * K + i] = 1.0f;
            xb[size_t(i) * K + i] = 0x3F80u;
        }
        const std::vector<uint16_t> ones(K, 0x3C00u);
        Buf                         xfb = upload(xf);
        Buf                         xbb = upload(xb);
        Buf                         sb  = upload(ones);
        Buf                         o1  = make_buf(uint64_t(K) * K * 2u);
        Buf                         o2  = make_buf(uint64_t(K) * K * 2u);
        const bool ok = st_ok(dk::exl3_prerotate(*g_gpu->stream, xfb.view(), sb.view(), o1.view(), K, K, true), "pre f32") &&
                        st_ok(dk::exl3_prerotate(*g_gpu->stream, xbb.view(), sb.view(), o2.view(), K, K, false), "pre bf16");
        sync_or_die("prerotate unit vectors");
        const uint16_t pos = d2h(double(0.08838834764831845f));
        const uint16_t neg = uint16_t(pos | 0x8000u);
        size_t         bad = 0;
        for (uint32_t i = 0; i < K; ++i) {
            for (uint32_t j = 0; j < K; ++j) {
                const uint16_t want = (__builtin_popcount(i & j) & 1) != 0 ? neg : pos;
                bad += o1.as<uint16_t>()[size_t(i) * K + j] != want ? 1u : 0u;
                bad += o2.as<uint16_t>()[size_t(i) * K + j] != want ? 1u : 0u;
            }
        }
        report(ok && bad == 0u && guards_ok(o1) && guards_ok(o2),
               "unit vectors: prerotate == +-f16(1/sqrt(128)) with Sylvester sign (-1)^popcount(i&j) (F32 & BF16 in)");
    }
    // (b) prerotate vs FP64 + G0 rows; postrotate vs FP64; roundtrip; accum; BF16.
    for (uint32_t K : {128u, 256u, 1152u, 5120u}) {
        for (uint32_t rows : {1u, 3u, 8u, 33u, 64u}) {
            const std::vector<uint16_t> x   = rand_bf16(r, size_t(rows) * K, -4.0, 4.0);
            const std::vector<uint16_t> suh = rand_scale_h(r, K, 0.25, 2.0);
            Buf                         xb  = upload(x);
            Buf                         sb  = upload(suh);
            Buf                         ob  = make_buf(uint64_t(rows) * K * 2u);
            const bool ok = st_ok(dk::exl3_prerotate(*g_gpu->stream, xb.view(), sb.view(), ob.view(), rows, K, false),
                                  "exl3_prerotate");
            sync_or_die("prerotate");
            // Device: FP32 FWHT then one f16 rounding. Allowed error per element: 1 f16 ulp of the exact value, or
            // 1e-6 of the block's max |value| (FP32 FWHT error for near-zero outputs, far below an f16 ulp elsewhere).
            size_t exact   = 0;
            size_t too_far = 0;
            for (uint32_t row = 0; row < rows; ++row) {
                const std::vector<double> ref = ref_prerot(bf16_row(x, row, K), suh.data(), false);
                for (uint32_t b0 = 0; b0 < K; b0 += 128u) {
                    double bmax = 0.0;
                    for (uint32_t i = b0; i < b0 + 128u; ++i) {
                        bmax = std::max(bmax, std::fabs(ref[i]));
                    }
                    for (uint32_t i = b0; i < b0 + 128u; ++i) {
                        const uint16_t got = ob.as<uint16_t>()[size_t(row) * K + i];
                        exact += got == d2h(ref[i]) ? 1u : 0u;
                        int e2 = 0;
                        (void)std::frexp(std::fabs(ref[i]), &e2);
                        const double ulp = std::fabs(ref[i]) < 6.103515625e-05 ? 5.9604644775390625e-08
                                                                               : std::ldexp(1.0, e2 - 11);
                        too_far += std::fabs(h2d(got) - ref[i]) > std::max(ulp, 1e-6 * bmax) ? 1u : 0u;
                    }
                }
            }
            const double frac = double(exact) / double(size_t(rows) * K);
            // G0: last row alone == last row in batch.
            Buf        xs  = make_buf(uint64_t(K) * 2u);
            std::memcpy(xs.as<uint8_t>(), x.data() + size_t(rows - 1u) * K, size_t(K) * 2u);
            Buf os = make_buf(uint64_t(K) * 2u);
            const bool ok1 = st_ok(dk::exl3_prerotate(*g_gpu->stream, xs.view(), sb.view(), os.view(), 1u, K, false),
                                   "exl3_prerotate 1-row");
            sync_or_die("prerotate 1 row");
            const bool g0 = std::memcmp(os.as<uint8_t>(), ob.as<uint8_t>() + size_t(rows - 1u) * K * 2u, size_t(K) * 2u) == 0;
            if (rows == 64u || K == 5120u) {
                report(ok && ok1 && too_far == 0u && frac >= 0.99 && g0 && guards_ok(ob),
                       "prerotate K=%u rows=%u: %.4f%% bit-exact vs FP64 f16, %zu beyond max(1 ulp, 1e-6 blockmax), "
                       "G0 last row bitwise",
                       K, rows, 100.0 * frac, too_far);
            } else if (!(ok && ok1 && too_far == 0u && frac >= 0.99 && g0)) {
                report(false, "prerotate K=%u rows=%u: frac=%.4f too_far=%zu g0=%d", K, rows, frac, too_far, int(g0));
            }
        }
    }
    for (uint32_t N : {128u, 1152u, 5120u}) {
        const uint32_t           rows = 5u;
        std::vector<float>       yin(size_t(rows) * N);
        for (auto& v : yin) {
            v = float(r.unif(-20.0, 20.0));
        }
        const std::vector<uint16_t> svh = rand_scale_h(r, N, 0.01, 0.5);
        std::vector<float>          y0(size_t(rows) * N);
        for (auto& v : y0) {
            v = float(r.unif(-1.0, 1.0));
        }
        Buf  ib  = upload(yin);
        Buf  sb  = upload(svh);
        Buf  of  = make_buf(uint64_t(rows) * N * 4u);
        Buf  oa  = upload(y0);
        Buf  obf = make_buf(uint64_t(rows) * N * 2u);
        bool ok  = st_ok(dk::exl3_postrotate(*g_gpu->stream, ib.view(), sb.view(), of.view(), rows, N, true, false), "post f32");
        ok       = st_ok(dk::exl3_postrotate(*g_gpu->stream, ib.view(), sb.view(), oa.view(), rows, N, true, true), "post accum") && ok;
        ok       = st_ok(dk::exl3_postrotate(*g_gpu->stream, ib.view(), sb.view(), obf.view(), rows, N, false, false), "post bf16") && ok;
        sync_or_die("postrotate");
        std::vector<double> ref(size_t(rows) * N);
        std::vector<double> refa(size_t(rows) * N);
        for (uint32_t row = 0; row < rows; ++row) {
            std::vector<double> v(yin.begin() + std::ptrdiff_t(size_t(row) * N), yin.begin() + std::ptrdiff_t(size_t(row + 1u) * N));
            const std::vector<double> p = ref_postrot(v, svh.data());
            for (uint32_t i = 0; i < N; ++i) {
                ref[size_t(row) * N + i]  = p[i];
                refa[size_t(row) * N + i] = p[i] + double(y0[size_t(row) * N + i]);
            }
        }
        const Cmp c  = compare(ref.data(), of.as<float>(), ref.size());
        const Cmp ca = compare(refa.data(), oa.as<float>(), refa.size());
        std::vector<float> bfv(ref.size());
        for (size_t i = 0; i < bfv.size(); ++i) {
            bfv[i] = bf2f(obf.as<uint16_t>()[i]);
        }
        const Cmp cb = compare(ref.data(), bfv.data(), ref.size());
        report(ok && cmp_ok(c, 2e-6, 4e-6) && cmp_ok(ca, 2e-6, 4e-6) && cmp_ok(cb, 4e-3, 8e-3) && guards_ok(of) &&
                   guards_ok(oa) && guards_ok(obf),
               "postrotate N=%u: F32 rel_l2 %.2e, accum rel_l2 %.2e, BF16 rel_l2 %.2e", N, c.rel_l2, ca.rel_l2,
               cb.rel_l2);
    }
    // Roundtrip + orthogonality: post(pre(x; s); svh = s) == x (s = +-1), ||pre(x)|| == ||x||.
    for (uint32_t K : {128u, 1152u, 5120u}) {
        const uint32_t     rows = 4u;
        std::vector<float> x(size_t(rows) * K);
        for (auto& v : x) {
            v = float(r.unif(-3.0, 3.0));
        }
        std::vector<uint16_t> s(K);
        for (auto& h : s) {
            h = (r.next() & 1u) != 0u ? 0xBC00u : 0x3C00u;
        }
        Buf  xb  = upload(x);
        Buf  sb  = upload(s);
        Buf  hb  = make_buf(uint64_t(rows) * K * 2u);
        Buf  hf  = make_buf(uint64_t(rows) * K * 4u);
        Buf  ob  = make_buf(uint64_t(rows) * K * 4u);
        bool ok  = st_ok(dk::exl3_prerotate(*g_gpu->stream, xb.view(), sb.view(), hb.view(), rows, K, true), "pre");
        sync_or_die("roundtrip pre");
        double n_in = 0.0;
        double n_h  = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            hf.as<float>()[i] = float(h2d(hb.as<uint16_t>()[i]));
            n_in += double(x[i]) * double(x[i]);
            n_h += double(hf.as<float>()[i]) * double(hf.as<float>()[i]);
        }
        ok = st_ok(dk::exl3_postrotate(*g_gpu->stream, hf.view(), sb.view(), ob.view(), rows, K, true, false), "post") && ok;
        sync_or_die("roundtrip post");
        std::vector<double> xd(x.begin(), x.end());
        const Cmp           c = compare(xd.data(), ob.as<float>(), xd.size());
        report(ok && c.rel_l2 <= 6e-4 && std::fabs(std::sqrt(n_h / n_in) - 1.0) <= 1e-3,
               "K=%u: post(pre(x)) == x (rel_l2 %.2e <= 6e-4), norm ratio %.6f", K, c.rel_l2, std::sqrt(n_h / n_in));
    }
}

void test_linear() {
    section("exl3_linear: FP64 reference, G0 rows-exact, MMA prefill vs strict_exact");
    struct Shape {
        uint32_t k;
        uint32_t n;
        uint32_t k2;
        uint32_t ref_rows;
    };
    const Shape shapes[] = {
        {128u, 256u, 5u, 8u},   {256u, 128u, 6u, 8u},    {512u, 384u, 10u, 8u},  {384u, 512u, 12u, 8u},
        {1152u, 512u, 5u, 4u},  {5120u, 1152u, 5u, 1u},  {1152u, 5120u, 6u, 1u}, {5120u, 256u, 10u, 2u},
        {256u, 5120u, 12u, 2u},
    };
    Rng r(0x11AEA5ULL);
    for (const Shape& sh : shapes) {
        HostMat m = make_mat(r, sh.k, sh.n, sh.k2, 0.5, 1.5, 0.01, 0.1);
        DevMat  d = upload_mat(m);
        // 8 rows: random + edge rows (zeros, tiny, large) for G0.
        std::vector<uint16_t> x = rand_bf16(r, size_t(8) * sh.k, -1.0, 1.0);
        for (uint32_t i = 0; i < sh.k; ++i) {
            x[size_t(5) * sh.k + i] = (i & 1u) != 0u ? 0x8000u : 0x0000u;               // +-0
            x[size_t(6) * sh.k + i] = f2bf(float(r.unif(-1.0, 1.0) * 1e-30));            // underflows in f16
            x[size_t(7) * sh.k + i] = f2bf(float(r.unif(-1.0, 1.0) * 1500.0));           // large
        }
        bool                     ok8;
        const std::vector<float> y8 = linear_call(d, x.data(), 8u, false, &ok8, "exl3_linear R=8");
        // FP64 reference
        bool   ref_ok = ok8;
        double worst  = 0.0;
        for (uint32_t row = 0; row < sh.ref_rows; ++row) {
            const std::vector<double> ref = ref_linear(bf16_row(x, row, sh.k), m);
            const Cmp                 c   = compare(ref.data(), y8.data() + size_t(row) * sh.n, sh.n);
            worst                         = std::max(worst, c.rel_l2);
            ref_ok                        = ref_ok && cmp_ok(c, 1e-3, 1e-2);
        }
        report(ref_ok, "K=%u N=%u K2=%u: R=8 vs FP64 (%u rows) worst rel_l2 %.2e", sh.k, sh.n, sh.k2, sh.ref_rows,
               worst);
        // G0: singles vs batched R = 1..8.
        std::vector<std::vector<float>> single(8);
        bool                            g0_ok = true;
        for (uint32_t row = 0; row < 8u; ++row) {
            bool ok1;
            single[row] = linear_call(d, x.data() + size_t(row) * sh.k, 1u, false, &ok1, "exl3_linear R=1");
            g0_ok       = g0_ok && ok1;
        }
        for (uint32_t R = 1; R <= 8u; ++R) {
            bool                     okR = true;
            const std::vector<float> yR  = R == 8u ? y8 : linear_call(d, x.data(), R, false, &okR, "exl3_linear R");
            g0_ok                        = g0_ok && okR;
            for (uint32_t row = 0; row < R; ++row) {
                g0_ok = g0_ok && bits_equal(yR.data() + size_t(row) * sh.n, single[row].data(), sh.n);
            }
        }
        report(g0_ok, "K=%u N=%u K2=%u: G0 row t of R=1..8 == 1-row call, 0-bit diff (incl. +-0 / tiny / large rows)",
               sh.k, sh.n, sh.k2);
        // strict_exact R=33 G0 and MMA prefill vs strict.
        if (sh.k * sh.n <= 512u * 5120u) {
            std::vector<uint16_t> xs = rand_bf16(r, size_t(64) * sh.k, -1.0, 1.0);
            std::memcpy(xs.data(), x.data(), size_t(8) * sh.k * 2u);
            bool                     oks;
            const std::vector<float> s33 = linear_call(d, xs.data(), 33u, true, &oks, "exl3_linear strict R=33");
            bool                     g0s = oks;
            for (uint32_t row : {0u, 7u, 8u, 31u, 32u}) {
                bool                     ok1 = true;
                const std::vector<float> y1  = row < 8u ? single[row]
                                                        : linear_call(d, xs.data() + size_t(row) * sh.k, 1u, true, &ok1,
                                                                      "exl3_linear R=1 strict");
                g0s = g0s && ok1 && bits_equal(s33.data() + size_t(row) * sh.n, y1.data(), sh.n);
            }
            report(g0s, "K=%u N=%u: strict_exact R=33 rows {0,7,8,31,32} == 1-row calls, 0-bit diff", sh.k, sh.n);
            for (uint32_t rows : {16u, 33u, 47u, 64u}) {
                bool                     okm;
                bool                     oke;
                const std::vector<float> ym = linear_call(d, xs.data(), rows, false, &okm, "exl3_linear MMA");
                const std::vector<float> ye = linear_call(d, xs.data(), rows, true, &oke, "exl3_linear strict");
                std::vector<double>      ed(ye.begin(), ye.end());
                const Cmp                c  = compare(ed.data(), ym.data(), ed.size());
                // MMA vs FP64 on two rows (row 0 and the last row: partial tile tail).
                bool   mref = true;
                for (uint32_t row : {0u, rows - 1u}) {
                    const std::vector<double> ref = ref_linear(bf16_row(xs, row, sh.k), m);
                    mref = mref && cmp_ok(compare(ref.data(), ym.data() + size_t(row) * sh.n, sh.n), 1e-3, 1e-2);
                }
                report(okm && oke && cmp_ok(c, 1e-4, 1e-3) && mref,
                       "K=%u N=%u K2=%u rows=%u: MMA vs strict rel_l2 %.2e max_abs %.2e; MMA vs FP64 ok=%d", sh.k, sh.n,
                       sh.k2, rows, c.rel_l2, c.max_abs, int(mref));
            }
        }
    }
    // BF16 output + accum.
    {
        HostMat                     m = make_mat(r, 256u, 384u, 10u, 0.5, 1.5, 0.01, 0.1);
        DevMat                      d = upload_mat(m);
        const uint32_t              rows = 3u;
        const std::vector<uint16_t> x    = rand_bf16(r, size_t(rows) * 256u, -1.0, 1.0);
        const std::vector<uint16_t> y0   = rand_bf16(r, size_t(rows) * 384u, -1.0, 1.0);
        Buf                         xb   = upload(x);
        Buf                         yb   = upload(y0);
        Buf                         yb2  = make_buf(uint64_t(rows) * 384u * 2u);
        Buf                         sh   = make_buf(uint64_t(rows) * 256u * 2u);
        Buf                         sf   = make_buf(uint64_t(rows) * 384u * 4u);
        bool ok = st_ok(dk::exl3_linear(*g_gpu->stream, xb.view(), d.v, yb.view(), sh.view(), sf.view(), rows, false,
                                        true, false), "linear bf16 accum");
        ok = st_ok(dk::exl3_linear(*g_gpu->stream, xb.view(), d.v, yb2.view(), sh.view(), sf.view(), rows, false,
                                   false, false), "linear bf16") && ok;
        sync_or_die("linear bf16");
        std::vector<double> ra;
        std::vector<double> rp;
        std::vector<float>  ga;
        std::vector<float>  gp;
        for (uint32_t row = 0; row < rows; ++row) {
            const std::vector<double> ref = ref_linear(bf16_row(x, row, 256u), m);
            for (uint32_t i = 0; i < 384u; ++i) {
                rp.push_back(ref[i]);
                ra.push_back(ref[i] + double(bf2f(y0[size_t(row) * 384u + i])));
                gp.push_back(bf2f(yb2.as<uint16_t>()[size_t(row) * 384u + i]));
                ga.push_back(bf2f(yb.as<uint16_t>()[size_t(row) * 384u + i]));
            }
        }
        const Cmp ca = compare(ra.data(), ga.data(), ra.size());
        const Cmp cp = compare(rp.data(), gp.data(), rp.size());
        report(ok && cmp_ok(ca, 6e-3, 2e-2) && cmp_ok(cp, 6e-3, 2e-2) && guards_ok(yb) && guards_ok(yb2),
               "BF16 out rel_l2 %.2e, BF16 accum (y += x W) rel_l2 %.2e", cp.rel_l2, ca.rel_l2);
    }
}

// Shared-expert weights with per-column svh crafted so that g / u hit chosen targets for row 0.
void test_swiglu_limit() {
    section("Asymmetric swiglu_limit = 10 (gate: upper clamp ONLY; up: [-10, 10])");
    Rng            r(0x5A1C1ULL);
    const uint32_t K = 256u;
    const uint32_t N = 128u;
    HostMat        w1 = make_mat(r, K, N, 10u, 0.5, 1.5, 1.0, 1.0);
    HostMat        w3 = make_mat(r, K, N, 10u, 0.5, 1.5, 1.0, 1.0);
    HostMat        w2 = make_mat(r, N, K, 10u, 0.5, 1.5, 0.05, 0.2);
    for (auto& h : w1.svh) {
        h = 0x3C00u;
    }
    for (auto& h : w3.svh) {
        h = 0x3C00u;
    }
    const std::vector<uint16_t> x     = rand_bf16(r, K, -1.0, 1.0);
    const std::vector<double>   xr    = bf16_row(x, 0, K);
    const std::vector<double>   g_raw = ref_postrot(ref_gemm(ref_prerot(xr, w1.suh.data()), w1), w1.svh.data());
    const std::vector<double>   u_raw = ref_postrot(ref_gemm(ref_prerot(xr, w3.suh.data()), w3), w3.svh.data());

    struct Scenario {
        const char* name;
        double      g_target;   // NaN => alternate list
        double      u_target;
        Clamp       wrong;      // a plausible-but-wrong clamp that MUST disagree
    };
    const Scenario sc[] = {
        {"gate g = -50 (NOT clamped below)", -50.0, 5.0, Clamp::Sym},
        {"gate g = +50 (clamped to +10)", 50.0, 3.0, Clamp::None},
        {"up u = +-50 (clamped to +-10)", 2.0, std::nan(""), Clamp::UpOnlyUp},
    };
    for (const Scenario& s : sc) {
        HostMat a1 = w1;
        HostMat a3 = w3;
        for (uint32_t i = 0; i < N; ++i) {
            const double gt = s.g_target;
            const double ut = std::isnan(s.u_target) ? ((i & 1u) != 0u ? -50.0 : 50.0) : s.u_target;
            a1.svh[i]       = std::fabs(g_raw[i]) > 1e-3 ? d2h(gt / g_raw[i]) : uint16_t(0u);
            a3.svh[i]       = std::fabs(u_raw[i]) > 1e-3 ? d2h(ut / u_raw[i]) : uint16_t(0u);
        }
        DevMat              d1 = upload_mat(a1);
        DevMat              d3 = upload_mat(a3);
        DevMat              d2 = upload_mat(w2);
        GuStats             st;
        const std::vector<double> ref   = ref_expert(xr, a1, a3, w2, 10.0, Clamp::Asym, &st);
        const std::vector<double> wrong = ref_expert(xr, a1, a3, w2, 10.0, s.wrong);
        bool                      ok;
        const std::vector<float>  y   = shared_call(d1, d3, d2, x, 1u, true, 10.0f, &ok, "moe_shared swiglu");
        const Cmp                 c   = compare(ref.data(), y.data(), K);
        const Cmp                 cw  = compare(wrong.data(), y.data(), K);
        const Cmp                 dff = compare(ref.data(), std::vector<float>(wrong.begin(), wrong.end()).data(), K);
        bool                      pass = ok;
        if (s.g_target < -10.0) {
            // silu(-50) * u ~ 1e-20 underflows to 0 in the f16 a~: the output must be EXACTLY zero, while a symmetric
            // clamp (g -> -10) would give silu(-10) * u ~ -2.3e-3 per element.
            double maxy = 0.0;
            for (float v : y) {
                maxy = std::max(maxy, double(std::fabs(v)));
            }
            pass = pass && st.g_lo > N / 2u && maxy == 0.0 && dff.max_abs > 1e-5;
            report(pass, "%s: g<-10 count %u, max|y| = %.3e (must be 0), symmetric-clamp ref max|y| %.3e", s.name,
                   st.g_lo, maxy, dff.max_abs);
        } else {
            pass = pass && cmp_ok(c, 2e-3, 1e-2) && cw.rel_l2 > 20.0 * std::max(c.rel_l2, 1e-6);
            report(pass, "%s: g>10 %u, u>10 %u, u<-10 %u; vs asym ref rel_l2 %.2e, vs wrong clamp rel_l2 %.2e", s.name,
                   st.g_hi, st.u_hi, st.u_lo, c.rel_l2, cw.rel_l2);
        }
    }
    // Configurable limit: limit = 1e30 == no clamp; random rows also through the MMA path.
    {
        HostMat a1 = w1;
        HostMat a3 = w3;
        for (uint32_t i = 0; i < N; ++i) {
            a1.svh[i] = d2h(r.unif(-8.0, 8.0));
            a3.svh[i] = d2h(r.unif(-8.0, 8.0));
        }
        DevMat                    d1  = upload_mat(a1);
        DevMat                    d3  = upload_mat(a3);
        DevMat                    d2  = upload_mat(w2);
        GuStats                   st;
        const std::vector<double> ra  = ref_expert(xr, a1, a3, w2, 10.0, Clamp::Asym, &st);
        const std::vector<double> rn  = ref_expert(xr, a1, a3, w2, 1e30, Clamp::Asym);
        bool                      ok1;
        bool                      ok2;
        const std::vector<float>  ya  = shared_call(d1, d3, d2, x, 1u, false, 10.0f, &ok1, "swiglu limit 10");
        const std::vector<float>  yn  = shared_call(d1, d3, d2, x, 1u, false, 1e30f, &ok2, "swiglu limit 1e30");
        const Cmp                 ca  = compare(ra.data(), ya.data(), K);
        const Cmp                 cn  = compare(rn.data(), yn.data(), K);
        report(ok1 && ok2 && cmp_ok(ca, 2e-3, 1e-2) && cmp_ok(cn, 2e-3, 1e-2) && st.g_hi > 0u && st.g_lo > 0u &&
                   st.u_hi > 0u && st.u_lo > 0u,
               "mixed extremes (g>10:%u g<-10:%u u>10:%u u<-10:%u): limit=10 rel_l2 %.2e, limit=1e30 (no clamp) rel_l2 "
               "%.2e",
               st.g_hi, st.g_lo, st.u_hi, st.u_lo, ca.rel_l2, cn.rel_l2);
        // invalid limits are rejected
        Buf          xb = upload(x);
        Buf          yb = make_buf(uint64_t(K) * 4u);
        Buf          sb = make_buf(dk::exl3_moe_scratch_bytes(1u, K, N, 1u));
        const Status s0 = dk::exl3_moe_shared(*g_gpu->stream, xb.view(), d1.v, d3.v, d2.v, yb.view(), sb.view(), 1u,
                                              0.0f, false, false);
        const Status s1 = dk::exl3_moe_shared(*g_gpu->stream, xb.view(), d1.v, d3.v, d2.v, yb.view(), sb.view(), 1u,
                                              std::nanf(""), false, false);
        report(!s0.ok() && !s1.ok(), "swiglu_limit = 0 and NaN rejected");
    }
}

struct MoeCfg {
    const char* name;
    uint32_t    K;
    uint32_t    N;
    uint32_t    E;
    uint32_t    top_k;
    uint32_t    k2_1;
    uint32_t    k2_3;
    uint32_t    k2_2;
    uint32_t    ref_rows;  // FP64 reference rows
    bool        mma;       // run the MMA prefill comparisons
};

// Distinct experts per row; row 1 = permutation of row 0's set (full overlap), row 2 disjoint from row 0 when possible.
MoeIn make_routing(Rng& r, const MoeCfg& c, uint32_t rows, const std::vector<uint16_t>& x_all) {
    MoeIn in;
    in.x = x_all;
    in.ids.resize(size_t(rows) * c.top_k);
    in.wts.resize(size_t(rows) * c.top_k);
    std::vector<int32_t> perm(c.E);
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t e = 0; e < c.E; ++e) {
            perm[e] = int32_t(e);
        }
        for (uint32_t i = c.E - 1u; i > 0u; --i) {
            std::swap(perm[i], perm[r.below(i + 1u)]);
        }
        if (row == 1u) {
            for (uint32_t s = 0; s < c.top_k; ++s) {
                perm[s] = in.ids[c.top_k - 1u - s];  // same set, reversed order
            }
        } else if (row == 2u && c.E >= 2u * c.top_k) {
            uint32_t n = 0;
            for (uint32_t e = 0; e < c.E && n < c.top_k; ++e) {
                bool used = false;
                for (uint32_t s = 0; s < c.top_k; ++s) {
                    used = used || in.ids[s] == int32_t(e);
                }
                if (!used) {
                    perm[n++] = int32_t(e);
                }
            }
        }
        double sum = 0.0;
        std::vector<double> sc(c.top_k);
        for (uint32_t s = 0; s < c.top_k; ++s) {
            sc[s] = r.unif(0.2, 1.0);
            sum += sc[s];
        }
        for (uint32_t s = 0; s < c.top_k; ++s) {
            in.ids[size_t(row) * c.top_k + s] = perm[s];
            in.wts[size_t(row) * c.top_k + s] = float(1.5 * sc[s] / sum);
        }
    }
    return in;
}

std::vector<double> ref_routed_row(const MoeIn& in, uint32_t row, const MoeCfg& c, std::vector<HostMat>& b1,
                                   std::vector<HostMat>& b3, std::vector<HostMat>& b2) {
    const std::vector<double> x = bf16_row(in.x, row, c.K);
    std::vector<double>       y(c.K, 0.0);
    for (uint32_t s = 0; s < c.top_k; ++s) {
        const int32_t e = in.ids[size_t(row) * c.top_k + s];
        if (e < 0 || uint32_t(e) >= c.E) {
            continue;
        }
        const std::vector<double> z  = ref_expert(x, b1[size_t(e)], b3[size_t(e)], b2[size_t(e)], 10.0, Clamp::Asym);
        const double              wt = double(in.wts[size_t(row) * c.top_k + s]);
        for (uint32_t i = 0; i < c.K; ++i) {
            y[i] += wt * z[i];
        }
    }
    return y;
}

void test_moe_routed() {
    section("exl3_moe_routed: FP64, G0 rows-exact, invalid ids, accum, MMA grouped prefill");
    const MoeCfg cfgs[] = {
        {"small top6 2.5bpw", 256u, 128u, 12u, 6u, 5u, 5u, 5u, 8u, true},
        {"small top3 3bpw (DSpark-like)", 256u, 256u, 8u, 3u, 6u, 6u, 6u, 8u, true},
        {"mixed bit-widths w1=2.5 w3=3 w2=5", 384u, 256u, 10u, 6u, 5u, 6u, 10u, 4u, true},
        {"backbone-like K=5120 N=1152 top6 2.5bpw", 5120u, 1152u, 10u, 6u, 5u, 5u, 5u, 1u, true},
        {"DSpark-like K=5120 N=1152 top3 3bpw", 5120u, 1152u, 8u, 3u, 6u, 6u, 6u, 1u, false},
    };
    Rng r(0x30E5EEDULL);
    for (const MoeCfg& c : cfgs) {
        std::printf(" -- %s\n", c.name);
        std::vector<HostMat> b1 = make_bank(r, c.E, c.K, c.N, c.k2_1, 0.05, 0.2);
        std::vector<HostMat> b3 = make_bank(r, c.E, c.K, c.N, c.k2_3, 0.05, 0.2);
        std::vector<HostMat> b2 = make_bank(r, c.E, c.N, c.K, c.k2_2, 0.05, 0.2);
        DevBank              d1 = upload_bank(b1);
        DevBank              d3 = upload_bank(b3);
        DevBank              d2 = upload_bank(b2);
        const uint32_t       maxrows = c.mma ? 70u : 33u;
        MoeIn in = make_routing(r, c, maxrows, rand_bf16(r, size_t(maxrows) * c.K, -1.0, 1.0));
        // row 3: invalid ids (-1 and E) in two slots.
        in.ids[size_t(3) * c.top_k + 0u] = -1;
        in.ids[size_t(3) * c.top_k + c.top_k - 1u] = int32_t(c.E);

        bool                     ok8;
        const std::vector<float> y8 = routed_call(d1, d3, d2, in, 0u, 8u, c.top_k, false, &ok8, "routed R=8");
        bool                     ref_ok = ok8;
        double                   worst  = 0.0;
        for (uint32_t row = 0; row < c.ref_rows; ++row) {
            const std::vector<double> ref = ref_routed_row(in, row, c, b1, b3, b2);
            const Cmp                 cm  = compare(ref.data(), y8.data() + size_t(row) * c.K, c.K);
            worst                         = std::max(worst, cm.rel_l2);
            ref_ok                        = ref_ok && cmp_ok(cm, 3e-3, 2e-2);
        }
        report(ref_ok, "R=8 vs FP64 (%u rows, incl. invalid-id row when >= 4): worst rel_l2 %.2e", c.ref_rows, worst);

        std::vector<std::vector<float>> single(8);
        bool                            g0 = true;
        for (uint32_t row = 0; row < 8u; ++row) {
            bool ok1;
            single[row] = routed_call(d1, d3, d2, in, row, 1u, c.top_k, false, &ok1, "routed R=1");
            g0          = g0 && ok1;
        }
        for (uint32_t R = 2; R <= 8u; ++R) {
            bool                     okR = true;
            const std::vector<float> yR  = R == 8u ? y8 : routed_call(d1, d3, d2, in, 0u, R, c.top_k, false, &okR, "routed R");
            g0                           = g0 && okR;
            for (uint32_t row = 0; row < R; ++row) {
                g0 = g0 && bits_equal(yR.data() + size_t(row) * c.K, single[row].data(), c.K);
            }
        }
        // Different neighbours: rows 4..7 alone as a 4-row batch (disjoint from rows 0..3's batch context).
        {
            bool                     ok4;
            const std::vector<float> y4 = routed_call(d1, d3, d2, in, 4u, 4u, c.top_k, false, &ok4, "routed rows 4..7");
            for (uint32_t row = 0; row < 4u; ++row) {
                g0 = g0 && ok4 && bits_equal(y4.data() + size_t(row) * c.K, single[4u + row].data(), c.K);
            }
        }
        report(g0, "G0: row t of R=1..8 (overlapping / disjoint / invalid experts) == 1-row call, 0-bit diff");

        // accum_y
        {
            std::vector<float> y0(size_t(2) * c.K);
            for (auto& v : y0) {
                v = float(r.unif(-1.0, 1.0));
            }
            bool                     oka;
            const std::vector<float> ya = routed_call(d1, d3, d2, in, 0u, 2u, c.top_k, false, &oka, "routed accum", &y0);
            // (y0 + t0) + t1 + ... vs y0 + ((0 + t0) + t1 + ...): equal up to FP32 reassociation.
            std::vector<double> want(size_t(2) * c.K);
            for (size_t i = 0; i < want.size(); ++i) {
                want[i] = double(y0[i]) + double(single[i / c.K][i % c.K]);
            }
            const Cmp ca = compare(want.data(), ya.data(), want.size());
            report(oka && cmp_ok(ca, 1e-5, 1e-5), "accum_y: y == y0 + routed (rel_l2 %.2e, max_abs %.2e)", ca.rel_l2,
                   ca.max_abs);
        }

        // strict_exact R = 33 G0
        {
            bool                     oks;
            const std::vector<float> s33 = routed_call(d1, d3, d2, in, 0u, 33u, c.top_k, true, &oks, "routed strict 33");
            bool                     g0s = oks;
            for (uint32_t row : {0u, 3u, 7u, 8u, 20u, 32u}) {
                bool                     ok1 = true;
                const std::vector<float> y1  = row < 8u ? single[row]
                                                        : routed_call(d1, d3, d2, in, row, 1u, c.top_k, true, &ok1,
                                                                      "routed R=1 strict");
                g0s = g0s && ok1 && bits_equal(s33.data() + size_t(row) * c.K, y1.data(), c.K);
            }
            report(g0s, "strict_exact R=33: rows {0,3,7,8,20,32} == 1-row calls, 0-bit diff");
        }

        if (c.mma) {
            // Skewed routing: expert 0 in slot 0 of EVERY row (> 64 tokens -> 2 BM tiles), expert 1 used by exactly one
            // row, expert E-1 never used (0 tokens), remaining slots random distinct.
            MoeIn sk = in;
            for (uint32_t row = 0; row < maxrows; ++row) {
                int32_t* ids = sk.ids.data() + size_t(row) * c.top_k;
                std::vector<int32_t> pool;
                for (uint32_t e = 2; e + 1u < c.E; ++e) {
                    pool.push_back(int32_t(e));
                }
                for (size_t i = pool.size() - 1u; i > 0u; --i) {
                    std::swap(pool[i], pool[r.below(uint32_t(i + 1u))]);
                }
                ids[0] = 0;
                for (uint32_t s = 1; s < c.top_k; ++s) {
                    ids[s] = pool[s - 1u];
                }
                if (row == 5u) {
                    ids[c.top_k - 1u] = 1;
                }
            }
            sk.ids[size_t(9) * c.top_k + 1u] = -1;  // an invalid id inside the prefill batch
            for (uint32_t rows : {16u, 32u, 47u, 70u}) {
                bool                     okm;
                bool                     oke;
                const std::vector<float> ym = routed_call(d1, d3, d2, sk, 0u, rows, c.top_k, false, &okm, "routed MMA");
                const std::vector<float> ye = routed_call(d1, d3, d2, sk, 0u, rows, c.top_k, true, &oke, "routed strict");
                std::vector<double>      ed(ye.begin(), ye.end());
                const Cmp                cm = compare(ed.data(), ym.data(), ed.size());
                bool                     mref = true;
                if (c.K <= 512u) {
                    for (uint32_t row : {0u, 5u, 9u, rows - 1u}) {
                        const std::vector<double> ref = ref_routed_row(sk, row, c, b1, b3, b2);
                        mref = mref && cmp_ok(compare(ref.data(), ym.data() + size_t(row) * c.K, c.K), 3e-3, 2e-2);
                    }
                }
                report(okm && oke && cmp_ok(cm, 2e-3, 2e-2) && mref,
                       "MMA grouped prefill rows=%u (skewed: >64 / 1 / 0-token experts) vs strict rel_l2 %.2e, "
                       "max_abs %.2e; vs FP64 ok=%d",
                       rows, cm.rel_l2, cm.max_abs, int(mref));
            }
        }
    }
}

void test_moe_shared() {
    section("exl3_moe_shared (5 bpw): FP64, G0, accum on top of routed, MMA vs exact");
    Rng            r(0x5EA2EDULL);
    const uint32_t K = 512u;
    const uint32_t N = 256u;
    HostMat        w1 = make_mat(r, K, N, 10u, 0.5, 1.5, 0.05, 0.2);
    HostMat        w3 = make_mat(r, K, N, 10u, 0.5, 1.5, 0.05, 0.2);
    HostMat        w2 = make_mat(r, N, K, 10u, 0.5, 1.5, 0.05, 0.2);
    DevMat         d1 = upload_mat(w1);
    DevMat         d3 = upload_mat(w3);
    DevMat         d2 = upload_mat(w2);
    const std::vector<uint16_t> x = rand_bf16(r, size_t(64) * K, -1.0, 1.0);

    bool                     ok8;
    const std::vector<float> y8 = shared_call(d1, d3, d2, x, 8u, false, 10.0f, &ok8, "shared R=8");
    bool                     ref_ok = ok8;
    double                   worst  = 0.0;
    for (uint32_t row = 0; row < 8u; ++row) {
        const std::vector<double> ref = ref_expert(bf16_row(x, row, K), w1, w3, w2, 10.0, Clamp::Asym);
        const Cmp                 c   = compare(ref.data(), y8.data() + size_t(row) * K, K);
        worst                         = std::max(worst, c.rel_l2);
        ref_ok                        = ref_ok && cmp_ok(c, 3e-3, 2e-2);
    }
    report(ref_ok, "R=8 vs FP64 worst rel_l2 %.2e", worst);

    bool g0 = true;
    std::vector<std::vector<float>> single(8);
    for (uint32_t row = 0; row < 8u; ++row) {
        bool                        ok1;
        const std::vector<uint16_t> xr(x.begin() + std::ptrdiff_t(size_t(row) * K), x.begin() + std::ptrdiff_t(size_t(row + 1u) * K));
        single[row] = shared_call(d1, d3, d2, xr, 1u, false, 10.0f, &ok1, "shared R=1");
        g0          = g0 && ok1 && bits_equal(y8.data() + size_t(row) * K, single[row].data(), K);
    }
    for (uint32_t R = 2; R < 8u; ++R) {
        bool                     okR;
        const std::vector<float> yR = shared_call(d1, d3, d2, x, R, false, 10.0f, &okR, "shared R");
        for (uint32_t row = 0; row < R; ++row) {
            g0 = g0 && okR && bits_equal(yR.data() + size_t(row) * K, single[row].data(), K);
        }
    }
    bool                     oks;
    const std::vector<float> s33 = shared_call(d1, d3, d2, x, 33u, true, 10.0f, &oks, "shared strict R=33");
    for (uint32_t row = 0; row < 8u; ++row) {
        g0 = g0 && oks && bits_equal(s33.data() + size_t(row) * K, single[row].data(), K);
    }
    report(g0, "G0: R=1..8 and strict R=33 rows == 1-row calls, 0-bit diff");

    // routed (accum=false) followed by shared (accum=true) == routed + shared.
    {
        MoeCfg               c{"shared+routed", K, N, 6u, 3u, 5u, 5u, 5u, 2u, false};
        std::vector<HostMat> b1 = make_bank(r, c.E, K, N, 5u, 0.05, 0.2);
        std::vector<HostMat> b3 = make_bank(r, c.E, K, N, 5u, 0.05, 0.2);
        std::vector<HostMat> b2 = make_bank(r, c.E, N, K, 5u, 0.05, 0.2);
        DevBank              e1 = upload_bank(b1);
        DevBank              e3 = upload_bank(b3);
        DevBank              e2 = upload_bank(b2);
        MoeIn                in = make_routing(r, c, 2u, std::vector<uint16_t>(x.begin(), x.begin() + std::ptrdiff_t(size_t(2) * K)));
        bool                     ok1;
        bool                     ok2;
        const std::vector<float> yr = routed_call(e1, e3, e2, in, 0u, 2u, c.top_k, false, &ok1, "routed for shared");
        const std::vector<float> ys = shared_call(d1, d3, d2, in.x, 2u, false, 10.0f, &ok2, "shared accum", &yr);
        bool                     acc = ok1 && ok2;
        double                   wr  = 0.0;
        for (uint32_t row = 0; row < 2u; ++row) {
            std::vector<double>       ref = ref_routed_row(in, row, c, b1, b3, b2);
            const std::vector<double> sh  = ref_expert(bf16_row(in.x, row, K), w1, w3, w2, 10.0, Clamp::Asym);
            for (uint32_t i = 0; i < K; ++i) {
                ref[i] += sh[i];
                acc = acc && ys[size_t(row) * K + i] == yr[size_t(row) * K + i] + single[row][i];
            }
            const Cmp cm = compare(ref.data(), ys.data() + size_t(row) * K, K);
            wr           = std::max(wr, cm.rel_l2);
            acc          = acc && cmp_ok(cm, 3e-3, 2e-2);
        }
        report(acc, "routed + shared(accum_y) == bitwise sum of separate results; vs FP64 rel_l2 %.2e", wr);
    }

    for (uint32_t rows : {16u, 47u, 64u}) {
        bool                     okm;
        bool                     oke;
        const std::vector<float> ym = shared_call(d1, d3, d2, x, rows, false, 10.0f, &okm, "shared MMA");
        const std::vector<float> ye = shared_call(d1, d3, d2, x, rows, true, 10.0f, &oke, "shared strict");
        std::vector<double>      ed(ye.begin(), ye.end());
        const Cmp                cm = compare(ed.data(), ym.data(), ed.size());
        const std::vector<double> ref = ref_expert(bf16_row(x, rows - 1u, K), w1, w3, w2, 10.0, Clamp::Asym);
        const Cmp                 cr  = compare(ref.data(), ym.data() + size_t(rows - 1u) * K, K);
        report(okm && oke && cmp_ok(cm, 2e-3, 2e-2) && cmp_ok(cr, 3e-3, 2e-2),
               "MMA prefill rows=%u vs strict rel_l2 %.2e; last row vs FP64 rel_l2 %.2e", rows, cm.rel_l2, cr.rel_l2);
    }
}

void test_invalid_args() {
    section("Argument validation (errors leave outputs untouched)");
    Rng     r(0xBADA265ULL);
    HostMat m = make_mat(r, 256u, 128u, 5u, 0.5, 1.5, 0.05, 0.2);
    DevMat  d = upload_mat(m);
    Buf     x = upload(rand_bf16(r, size_t(2) * 256u, -1.0, 1.0));
    Buf     y = make_buf(uint64_t(2) * 128u * 4u);
    std::memset(y.as<uint8_t>(), 0x5A, size_t(y.bytes));
    Buf  sh = make_buf(uint64_t(2) * 256u * 2u);
    Buf  sf = make_buf(uint64_t(2) * 128u * 4u);
    auto lin = [&](const dsv::Exl3MatrixView& v, uint32_t rows) {
        return dk::exl3_linear(*g_gpu->stream, x.view(), v, y.view(), sh.view(), sf.view(), rows, true, false, false);
    };
    dsv::Exl3MatrixView v = d.v;
    v.k                   = 200u;
    const bool e1         = !lin(v, 2u).ok();
    v                     = d.v;
    v.k2                  = 7u;
    const bool e2         = !lin(v, 2u).ok();
    v                     = d.v;
    v.mul1                = 0xCBAC1FEDu;  // mcg marker
    const Status s3       = lin(v, 2u);
    const bool   e3       = !s3.ok() && s3.code == ErrorCode::Unsupported;
    v                     = d.v;
    v.trellis             = d.tr.at(0, 64);
    const bool e4         = !lin(v, 2u).ok();
    const bool e5 = !dk::exl3_linear(*g_gpu->stream, x.view(), d.v, y.view(), sh.at(0, 16), sf.view(), 2u, true, false,
                                     false).ok();
    const bool e6 = !dk::exl3_linear(*g_gpu->stream, x.at(2, 256u * 2u), d.v, y.view(), sh.view(), sf.view(), 1u, true,
                                     false, false).ok();  // misaligned activation view
    const bool z0 = lin(d.v, 0u).ok();
    sync_or_die("invalid args");
    bool untouched = true;
    for (uint64_t i = 0; i < y.bytes; ++i) {
        untouched = untouched && y.as<uint8_t>()[i] == 0x5Au;
    }
    report(e1 && e2 && e3 && e4 && e5 && e6 && z0 && untouched && guards_ok(y),
           "linear: k%%128, k2=7, mcg codebook (Unsupported), short trellis, short scratch, misaligned x rejected; "
           "rows=0 is a no-op; output untouched");

    // MoE validation
    std::vector<HostMat> b1 = make_bank(r, 4u, 256u, 128u, 5u, 0.05, 0.2);
    std::vector<HostMat> b3 = make_bank(r, 4u, 256u, 128u, 5u, 0.05, 0.2);
    std::vector<HostMat> b2 = make_bank(r, 4u, 128u, 256u, 5u, 0.05, 0.2);
    DevBank              d1 = upload_bank(b1);
    DevBank              d3 = upload_bank(b3);
    DevBank              d2 = upload_bank(b2);
    Buf                  ids = upload(std::vector<int32_t>{0, 1, 2, 3});
    Buf                  wts = upload(std::vector<float>{0.5f, 0.5f, 0.5f, 0.5f});
    Buf                  ym  = make_buf(uint64_t(2) * 256u * 4u);
    std::memset(ym.as<uint8_t>(), 0x5A, size_t(ym.bytes));
    Buf  sc  = make_buf(dk::exl3_moe_scratch_bytes(2u, 256u, 128u, 2u));
    auto moe = [&](const dsv::Exl3ExpertBankView& a, const dsv::Exl3ExpertBankView& b,
                   const dsv::Exl3ExpertBankView& c, uint32_t top_k, const BufferView& scr) {
        return dk::exl3_moe_routed(*g_gpu->stream, x.view(), ids.view(), wts.view(), a, b, c, ym.view(), scr, 2u,
                                   top_k, dsv::kSwigluLimit, false, false);
    };
    dsv::Exl3ExpertBankView bad = d2.v;
    bad.num_experts             = 3u;
    const bool m1               = !moe(d1.v, d3.v, bad, 2u, sc.view()).ok();     // E mismatch
    const bool m2               = !moe(d1.v, d3.v, d1.v, 2u, sc.view()).ok();    // w2 shape mismatch
    const bool m3               = !moe(d1.v, d3.v, d2.v, 0u, sc.view()).ok();    // top_k = 0
    const bool m4               = !moe(d1.v, d3.v, d2.v, 2u, sc.at(0, 256)).ok(); // scratch too small
    sync_or_die("invalid moe args");
    bool mu = true;
    for (uint64_t i = 0; i < ym.bytes; ++i) {
        mu = mu && ym.as<uint8_t>()[i] == 0x5Au;
    }
    report(m1 && m2 && m3 && m4 && mu && guards_ok(ym),
           "moe_routed: num_experts mismatch, shape mismatch, top_k=0, short scratch rejected; y untouched");

    // review-exl3: scalar MoE arguments are validated even when rows == 0 (valid empty calls still succeed).
    {
        HostMat m2 = make_mat(r, 128u, 256u, 5u, 0.5, 1.5, 0.05, 0.2);
        DevMat  e2 = upload_mat(m2);
        auto    shared0 = [&](float lim) {
            return dk::exl3_moe_shared(*g_gpu->stream, x.view(), d.v, d.v, e2.v, ym.view(), sc.view(), 0u, lim, false,
                                       false);
        };
        auto routed0 = [&](float lim, uint32_t top_k) {
            return dk::exl3_moe_routed(*g_gpu->stream, x.view(), ids.view(), wts.view(), d1.v, d3.v, d2.v, ym.view(),
                                       sc.view(), 0u, top_k, lim, false, false);
        };
        const bool z1 = !shared0(std::nanf("")).ok() && !shared0(0.0f).ok() && !shared0(-1.0f).ok() &&
                        !shared0(HUGE_VALF).ok();
        const bool z2 = shared0(10.0f).ok() && shared0(1e30f).ok();
        const bool z3 = !routed0(std::nanf(""), 2u).ok() && !routed0(HUGE_VALF, 2u).ok() && !routed0(10.0f, 0u).ok();
        const bool z4 = routed0(10.0f, 2u).ok();
        sync_or_die("rows == 0 validation");
        bool zu = true;
        for (uint64_t i = 0; i < ym.bytes; ++i) {
            zu = zu && ym.as<uint8_t>()[i] == 0x5Au;
        }
        report(z1 && z2 && z3 && z4 && zu,
               "rows == 0: NaN / 0 / -1 / inf swiglu_limit and top_k = 0 rejected, valid empty calls OK, y untouched");
    }

    // The MMA prefill path fuses postrot into the GEMM epilogue and never touches scratch_f32 (exact unfused path
    // still requires it).
    {
        const uint32_t rows = 16u;
        Buf            xx   = upload(rand_bf16(r, size_t(rows) * 256u, -1.0, 1.0));
        Buf            y1   = make_buf(uint64_t(rows) * 128u * 4u);
        Buf            y2   = make_buf(uint64_t(rows) * 128u * 4u);
        Buf            s16  = make_buf(uint64_t(rows) * 256u * 2u);
        Buf            sbig = make_buf(uint64_t(rows) * 128u * 4u);
        Buf            tiny = make_buf(16u);
        const bool     ok1  = dk::exl3_linear(*g_gpu->stream, xx.view(), d.v, y1.view(), s16.view(), sbig.view(), rows,
                                              true, false, false).ok();
        const bool     ok2  = dk::exl3_linear(*g_gpu->stream, xx.view(), d.v, y2.view(), s16.view(), tiny.view(), rows,
                                              true, false, false).ok();
        const bool     bad  = !dk::exl3_linear(*g_gpu->stream, xx.view(), d.v, y2.view(), s16.view(), tiny.view(), 4u,
                                               true, false, false).ok();  // exact unfused path (N = 128) needs it
        sync_or_die("mma scratch_f32");
        report(ok1 && ok2 && bad && std::memcmp(y1.as<uint8_t>(), y2.as<uint8_t>(), size_t(y1.bytes)) == 0 &&
                   guards_ok(tiny) && guards_ok(y2),
               "rows=16 MMA path: tiny scratch_f32 accepted (unused, canaries intact, same bits); rows=4 exact "
               "unfused path still rejects it");
    }
}

// =================================================================================================================
// Wave 1: tile-block GEMV fused / unfused equivalence, MaxRows transitions, FP8 MMA, --bench
// =================================================================================================================
constexpr const char* kNoFusedEnv = "STATOR_NO_DS41_EXL3_FUSED_GEMV";
constexpr const char* kNoFp8Env   = "STATOR_NO_DS41_FP8_MMA";
constexpr const char* kNoBf16Env  = "STATOR_NO_DS41_EXL3_BF16_MOE_SCRATCH";

// Scoped setenv / unsetenv (value == nullptr unsets); restores the previous state.
class EnvGuard {
public:
    EnvGuard(const char* name, const char* value) : name_(name) {
        const char* old = std::getenv(name);
        had_            = old != nullptr;
        if (had_) {
            old_ = old;
        }
        if (value != nullptr) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~EnvGuard() {
        if (had_) {
            setenv(name_.c_str(), old_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }
    EnvGuard(const EnvGuard&)            = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    std::string name_;
    std::string old_;
    bool        had_ = false;
};

bool device_fp8() {
    int dev = 0;
    int ma  = 0;
    int mi  = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) !=
                                                  cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return ma * 10 + mi >= 89;
}

double cosine(const double* ref, const float* got, size_t n) {
    double ab = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ab += ref[i] * double(got[i]);
        aa += ref[i] * ref[i];
        bb += double(got[i]) * double(got[i]);
    }
    return (aa > 0.0 && bb > 0.0) ? ab / std::sqrt(aa * bb) : 0.0;
}

// Raw output bytes of one exl3_linear call (F32 / BF16 output; accum on top of y0 when y0 != nullptr).
std::vector<uint8_t> linear_bytes(const DevMat& m, const uint16_t* x, uint32_t rows, bool strict, bool out_f32,
                                  const std::vector<uint8_t>* y0, bool* ok, const char* what) {
    const uint64_t ybytes = uint64_t(rows) * m.v.n * (out_f32 ? 4u : 2u);
    Buf            xb     = make_buf(uint64_t(rows) * m.v.k * 2u);
    std::memcpy(xb.as<uint8_t>(), x, size_t(rows) * m.v.k * 2u);
    Buf y = make_buf(ybytes);
    if (y0 != nullptr) {
        std::memcpy(y.as<uint8_t>(), y0->data(), size_t(ybytes));
    }
    Buf          sh = make_buf(uint64_t(rows) * m.v.k * 2u);
    Buf          sf = make_buf(uint64_t(rows) * m.v.n * 4u);
    const Status st = dk::exl3_linear(*g_gpu->stream, xb.view(), m.v, y.view(), sh.view(), sf.view(), rows, out_f32,
                                      y0 != nullptr, strict);
    *ok             = st_ok(st, what);
    sync_or_die(what);
    if (!guards_ok(y) || !guards_ok(sh) || !guards_ok(sf)) {
        report(false, "%s: canary overwritten", what);
        *ok = false;
    }
    return std::vector<uint8_t>(y.as<uint8_t>(), y.as<uint8_t>() + ybytes);
}

std::vector<uint8_t> rand_bytes(Rng& r, size_t n, bool f32) {
    std::vector<uint8_t> v(n);
    if (f32) {
        for (size_t i = 0; i + 4u <= n; i += 4u) {
            const float f = float(r.unif(-2.0, 2.0));
            std::memcpy(v.data() + i, &f, 4);
        }
    } else {
        for (size_t i = 0; i + 2u <= n; i += 2u) {
            const uint16_t b = f2bf(float(r.unif(-2.0, 2.0)));
            std::memcpy(v.data() + i, &b, 2);
        }
    }
    return v;
}

void test_fused_gemv_equivalence() {
    section("v1 tile-block GEMV: fused 128-col postrot == STATOR_NO_DS41_EXL3_FUSED_GEMV=1 (0-bit diff), G0");
    struct Shape {
        uint32_t k;
        uint32_t n;
        uint32_t k2;
    };
    // N < 3072: unfused tile widths 1..8 (both modes identical code); N >= 3072: fused 128-col epilogue by default.
    const Shape shapes[] = {{256u, 128u, 5u}, {512u, 1024u, 6u}, {384u, 3072u, 10u}, {256u, 4096u, 12u},
                            {1152u, 5120u, 5u}};
    Rng r(0xF05EDULL);
    for (const Shape& sh : shapes) {
        HostMat               m = make_mat(r, sh.k, sh.n, sh.k2, 0.5, 1.5, 0.01, 0.1);
        DevMat                d = upload_mat(m);
        std::vector<uint16_t> x = rand_bf16(r, size_t(33) * sh.k, -2.0, 2.0);
        for (uint32_t i = 0; i < sh.k; ++i) {
            x[size_t(2) * sh.k + i] = (i & 1u) != 0u ? 0x8000u : 0x0000u;      // +-0 row
            x[size_t(5) * sh.k + i] = f2bf(float(r.unif(-1.0, 1.0) * 3000.0));  // large row
        }
        const std::vector<uint8_t> y0f = rand_bytes(r, size_t(33) * sh.n * 4u, true);
        const std::vector<uint8_t> y0b = rand_bytes(r, size_t(33) * sh.n * 2u, false);
        bool                       eq  = true;
        bool                       ok  = true;
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 8u, 33u}) {
            const bool strict = R > 8u;
            for (uint32_t mode = 0; mode < 4u; ++mode) {
                const bool                  f32 = (mode & 1u) == 0u;
                const std::vector<uint8_t>* y0  = (mode & 2u) != 0u ? (f32 ? &y0f : &y0b) : nullptr;
                bool                        ok1;
                bool                        ok2;
                const std::vector<uint8_t>  a = linear_bytes(d, x.data(), R, strict, f32, y0, &ok1, "fused default");
                std::vector<uint8_t>        b;
                {
                    EnvGuard g(kNoFusedEnv, "1");
                    b = linear_bytes(d, x.data(), R, strict, f32, y0, &ok2, "fused rollback");
                }
                ok = ok && ok1 && ok2;
                eq = eq && a == b;
            }
        }
        report(ok && eq, "K=%u N=%u K2=%u: default == rollback BITWISE for R in {1,2,3,4,5,8} and strict R=33, "
                         "F32 / BF16, with and without accum", sh.k, sh.n, sh.k2);
        // G0 under the default path across MaxRows transitions (1 -> 2 -> 4 -> 8).
        std::vector<std::vector<float>> single(8);
        bool                            g0 = true;
        for (uint32_t row = 0; row < 8u; ++row) {
            bool ok1;
            single[row] = linear_call(d, x.data() + size_t(row) * sh.k, 1u, false, &ok1, "G0 single");
            g0          = g0 && ok1;
        }
        for (uint32_t R = 2; R <= 8u; ++R) {
            bool                     okR;
            const std::vector<float> yR = linear_call(d, x.data(), R, false, &okR, "G0 batch");
            g0                          = g0 && okR;
            for (uint32_t row = 0; row < R; ++row) {
                g0 = g0 && bits_equal(yR.data() + size_t(row) * sh.n, single[row].data(), sh.n);
            }
        }
        report(g0, "K=%u N=%u K2=%u: G0 row t of R=1..8 (MaxRows 1/2/4/8) == 1-row call, 0-bit diff", sh.k, sh.n,
               sh.k2);
        // FP64 sanity of the fused path itself.
        const std::vector<double> ref = ref_linear(bf16_row(x, 0, sh.k), m);
        report(cmp_ok(compare(ref.data(), single[0].data(), sh.n), 1e-3, 1e-2),
               "K=%u N=%u K2=%u: R=1 default path vs FP64 reference", sh.k, sh.n, sh.k2);
    }
}

void test_moe_fused_equivalence() {
    section("v1 fused MoE gate/up + w2 postrot epilogue == unfused (0-bit diff), MaxRows / group-cap transitions, G0");
    // K = 3072, N = 1152: routed gate/up fused (9 blocks x >= 3 groups >= 24 CTAs), w2 fused (24 blocks x groups);
    // shared: gate/up unfused (9 CTAs), w2 fused (24 CTAs). Both are compared against the rollback flag bitwise.
    const MoeCfg cfgs[] = {
        {"routed top6 2.5bpw K=3072 N=1152", 3072u, 1152u, 8u, 6u, 5u, 5u, 5u, 1u, false},
        {"routed top3 3bpw K=3072 N=1152 (DSpark-like)", 3072u, 1152u, 6u, 3u, 6u, 6u, 6u, 1u, false},
    };
    Rng r(0xFA5EDULL);
    for (const MoeCfg& c : cfgs) {
        std::printf(" -- %s\n", c.name);
        std::vector<HostMat> b1 = make_bank(r, c.E, c.K, c.N, c.k2_1, 0.05, 0.2);
        std::vector<HostMat> b3 = make_bank(r, c.E, c.K, c.N, c.k2_3, 0.05, 0.2);
        std::vector<HostMat> b2 = make_bank(r, c.E, c.N, c.K, c.k2_2, 0.05, 0.2);
        DevBank              d1 = upload_bank(b1);
        DevBank              d3 = upload_bank(b3);
        DevBank              d2 = upload_bank(b2);
        MoeIn                in = make_routing(r, c, 33u, rand_bf16(r, size_t(33) * c.K, -1.0, 1.0));
        in.ids[size_t(4) * c.top_k + 1u] = in.ids[size_t(4) * c.top_k];  // duplicate expert inside one row
        in.ids[size_t(6) * c.top_k]      = -1;                            // invalid id
        bool eq = true;
        bool ok = true;
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 8u, 33u}) {
            const bool               strict = R > 8u;
            bool                     ok1;
            bool                     ok2;
            const std::vector<float> a = routed_call(d1, d3, d2, in, 0u, R, c.top_k, strict, &ok1, "moe default");
            std::vector<float>       b;
            {
                EnvGuard g(kNoFusedEnv, "1");
                b = routed_call(d1, d3, d2, in, 0u, R, c.top_k, strict, &ok2, "moe rollback");
            }
            ok = ok && ok1 && ok2;
            eq = eq && bits_equal(a.data(), b.data(), a.size());
        }
        report(ok && eq, "default (fused) == rollback BITWISE for R in {1..6, 8} and strict R=33 (dup / invalid ids)");
        std::vector<std::vector<float>> single(8);
        bool                            g0 = true;
        for (uint32_t row = 0; row < 8u; ++row) {
            bool ok1;
            single[row] = routed_call(d1, d3, d2, in, row, 1u, c.top_k, false, &ok1, "moe G0 single");
            g0          = g0 && ok1;
        }
        for (uint32_t R = 2; R <= 8u; ++R) {
            bool                     okR;
            const std::vector<float> yR = routed_call(d1, d3, d2, in, 0u, R, c.top_k, false, &okR, "moe G0 batch");
            g0                          = g0 && okR;
            for (uint32_t row = 0; row < R; ++row) {
                g0 = g0 && bits_equal(yR.data() + size_t(row) * c.K, single[row].data(), c.K);
            }
        }
        report(g0, "G0: row t of R=1..8 (group cap 1/2/4/8) == 1-row call, 0-bit diff");
        const std::vector<double> ref = ref_routed_row(in, 0u, c, b1, b3, b2);
        report(cmp_ok(compare(ref.data(), single[0].data(), c.K), 3e-3, 2e-2), "R=1 fused path vs FP64 reference");
    }
    // Shared expert (5 bpw).
    {
        const uint32_t        K  = 3072u;
        const uint32_t        N  = 1152u;
        HostMat               w1 = make_mat(r, K, N, 10u, 0.5, 1.5, 0.05, 0.2);
        HostMat               w3 = make_mat(r, K, N, 10u, 0.5, 1.5, 0.05, 0.2);
        HostMat               w2 = make_mat(r, N, K, 10u, 0.5, 1.5, 0.05, 0.2);
        DevMat                d1 = upload_mat(w1);
        DevMat                d3 = upload_mat(w3);
        DevMat                d2 = upload_mat(w2);
        std::vector<uint16_t> x  = rand_bf16(r, size_t(33) * K, -1.0, 1.0);
        std::vector<float>    y0(size_t(33) * K);
        for (auto& v : y0) {
            v = float(r.unif(-1.0, 1.0));
        }
        bool eq = true;
        bool ok = true;
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 8u, 33u}) {
            for (uint32_t acc = 0; acc < 2u; ++acc) {
                const std::vector<float>* y0p = acc != 0u ? &y0 : nullptr;
                bool                      ok1;
                bool                      ok2;
                const std::vector<float>  a = shared_call(d1, d3, d2, x, R, R > 8u, 10.0f, &ok1, "shared default", y0p);
                std::vector<float>        b;
                {
                    EnvGuard g(kNoFusedEnv, "1");
                    b = shared_call(d1, d3, d2, x, R, R > 8u, 10.0f, &ok2, "shared rollback", y0p);
                }
                ok = ok && ok1 && ok2;
                eq = eq && bits_equal(a.data(), b.data(), a.size());
            }
        }
        const std::vector<double> ref = ref_expert(bf16_row(x, 0, K), w1, w3, w2, 10.0, Clamp::Asym);
        bool                      ok1;
        const std::vector<float>  y1  = shared_call(d1, d3, d2, x, 1u, false, 10.0f, &ok1, "shared R=1");
        report(ok && ok1 && eq && cmp_ok(compare(ref.data(), y1.data(), K), 3e-3, 2e-2),
               "shared 5bpw K=3072 N=1152: default (fused w2) == rollback BITWISE (R 1..8, strict 33, accum); vs FP64");
    }
}

void test_fp8_mma() {
    const bool fp8 = device_fp8();
    section("Prefill MMA: FP8 E4M3 m16n8k32 (default) and FP16 m16n8k16 (STATOR_NO_DS41_FP8_MMA=1) vs strict_exact");
    std::printf("  FP8 tensor-core path %s on this device\n", fp8 ? "ACTIVE" : "unavailable (FP16 fallback)");
    Rng r(0xF8F8ULL);
    for (uint32_t k2 : {5u, 6u, 10u, 12u}) {
        const uint32_t        K = 1152u;
        const uint32_t        N = 512u;
        HostMat               m = make_mat(r, K, N, k2, 0.5, 1.5, 0.01, 0.1);
        DevMat                d = upload_mat(m);
        std::vector<uint16_t> x = rand_bf16(r, size_t(129) * K, -2.0, 2.0);
        for (uint32_t i = 0; i < K; ++i) {
            x[size_t(7) * K + i] = 0u;  // zero row: scale 0, output exactly 0
        }
        for (uint32_t rows : {16u, 33u, 64u, 129u}) {
            bool                     ok8;
            bool                     oks;
            bool                     ok16;
            const std::vector<float> y8 = linear_call(d, x.data(), rows, false, &ok8, "fp8 mma");
            const std::vector<float> ys = linear_call(d, x.data(), rows, true, &oks, "strict");
            std::vector<float>       y16;
            {
                EnvGuard g(kNoFp8Env, "1");
                y16 = linear_call(d, x.data(), rows, false, &ok16, "fp16 mma");
            }
            std::vector<double> sd(ys.begin(), ys.end());
            std::vector<double> hd(y16.begin(), y16.end());
            const Cmp           c8   = compare(sd.data(), y8.data(), sd.size());
            const double        cos8 = cosine(sd.data(), y8.data(), sd.size());
            const Cmp           c16  = compare(sd.data(), y16.data(), sd.size());
            const Cmp           d816 = compare(hd.data(), y8.data(), hd.size());
            bool                zero = true;
            for (uint32_t i = 0; i < N; ++i) {
                zero = zero && y8[size_t(7) * N + i] == 0.0f;
            }
            const bool pass = ok8 && oks && ok16 && c8.rel_l2 <= 6e-2 && cos8 >= 0.998 && cmp_ok(c16, 1e-4, 1e-3) &&
                              zero && (!fp8 || d816.rel_l2 > 1e-3);
            report(pass,
                   "K2=%u K=%u N=%u rows=%u: FP8 vs strict rel_l2 %.3e cos %.6f; FP16 vs strict rel_l2 %.2e; "
                   "FP8 != FP16 (%.2e); zero row exact",
                   k2, K, N, rows, c8.rel_l2, cos8, c16.rel_l2, d816.rel_l2);
        }
    }
    // BF16 output + accum through the fused MMA epilogue (FP8 default).
    {
        HostMat                    m  = make_mat(r, 512u, 384u, 5u, 0.5, 1.5, 0.01, 0.1);
        DevMat                     d  = upload_mat(m);
        const uint32_t             rows = 40u;
        std::vector<uint16_t>      x  = rand_bf16(r, size_t(rows) * 512u, -1.0, 1.0);
        const std::vector<uint8_t> y0 = rand_bytes(r, size_t(rows) * 384u * 2u, false);
        bool                       ok1;
        bool                       ok2;
        const std::vector<uint8_t> a = linear_bytes(d, x.data(), rows, false, false, &y0, &ok1, "fp8 bf16 accum");
        const std::vector<uint8_t> b = linear_bytes(d, x.data(), rows, true, false, &y0, &ok2, "strict bf16 accum");
        std::vector<double>        sd(size_t(rows) * 384u);
        std::vector<float>         ga(sd.size());
        for (size_t i = 0; i < sd.size(); ++i) {
            uint16_t ua;
            uint16_t ub;
            std::memcpy(&ua, a.data() + 2u * i, 2);
            std::memcpy(&ub, b.data() + 2u * i, 2);
            ga[i] = bf2f(ua);
            sd[i] = double(bf2f(ub));
        }
        const Cmp c = compare(sd.data(), ga.data(), sd.size());
        // Expected ~2 % (3.8 % FP8 error on |x W| ~ 0.8 under |y0| ~ 1.15); a lost / doubled accum would be >= 60 %.
        report(ok1 && ok2 && c.rel_l2 <= 5e-2, "BF16 out + accum via fused MMA epilogue (rows=40): rel_l2 %.3e vs strict",
               c.rel_l2);
    }
    // Routed MoE (skewed: one expert in every row, one 1-token expert, one 0-token expert) and shared expert.
    {
        const MoeCfg         c{"fp8 routed", 512u, 256u, 12u, 6u, 5u, 6u, 10u, 0u, true};
        std::vector<HostMat> b1 = make_bank(r, c.E, c.K, c.N, c.k2_1, 0.05, 0.2);
        std::vector<HostMat> b3 = make_bank(r, c.E, c.K, c.N, c.k2_3, 0.05, 0.2);
        std::vector<HostMat> b2 = make_bank(r, c.E, c.N, c.K, c.k2_2, 0.05, 0.2);
        DevBank              d1 = upload_bank(b1);
        DevBank              d3 = upload_bank(b3);
        DevBank              d2 = upload_bank(b2);
        MoeIn                in = make_routing(r, c, 129u, rand_bf16(r, size_t(129) * c.K, -1.0, 1.0));
        for (uint32_t row = 0; row < 129u; ++row) {
            int32_t* ids = in.ids.data() + size_t(row) * c.top_k;
            for (uint32_t s = 0; s < c.top_k; ++s) {
                ids[s] = int32_t(2u + (row + s) % (c.E - 3u));  // experts 2 .. E-2, distinct per row (E-3 >= top_k)
            }
            ids[0] = 0;  // > 64-token expert
            if (row == 5u) {
                ids[1] = 1;  // 1-token expert; expert E-1 never used
            }
        }
        for (uint32_t rows : {16u, 47u, 70u, 129u}) {
            bool                     ok8;
            bool                     oks;
            bool                     ok16;
            const std::vector<float> y8 = routed_call(d1, d3, d2, in, 0u, rows, c.top_k, false, &ok8, "fp8 routed");
            const std::vector<float> ys = routed_call(d1, d3, d2, in, 0u, rows, c.top_k, true, &oks, "strict routed");
            std::vector<float>       y16;
            {
                EnvGuard g(kNoFp8Env, "1");
                EnvGuard g2(kNoBf16Env, "1");  // wave-1 F32 scratch: keeps the tight FP16 tolerance below
                y16 = routed_call(d1, d3, d2, in, 0u, rows, c.top_k, false, &ok16, "fp16 routed");
            }
            std::vector<double> sd(ys.begin(), ys.end());
            const Cmp           c8   = compare(sd.data(), y8.data(), sd.size());
            const double        cos8 = cosine(sd.data(), y8.data(), sd.size());
            const Cmp           c16  = compare(sd.data(), y16.data(), sd.size());
            report(ok8 && oks && ok16 && c8.rel_l2 <= 0.11 && cos8 >= 0.993 && cmp_ok(c16, 2e-3, 2e-2),
                   "routed mixed-bpw rows=%u (skewed): FP8 rel_l2 %.3e cos %.5f; FP16 rel_l2 %.2e", rows, c8.rel_l2,
                   cos8, c16.rel_l2);
        }
        HostMat               s1 = make_mat(r, c.K, c.N, 10u, 0.5, 1.5, 0.05, 0.2);
        HostMat               s3 = make_mat(r, c.K, c.N, 10u, 0.5, 1.5, 0.05, 0.2);
        HostMat               s2 = make_mat(r, c.N, c.K, 10u, 0.5, 1.5, 0.05, 0.2);
        DevMat                e1 = upload_mat(s1);
        DevMat                e3 = upload_mat(s3);
        DevMat                e2 = upload_mat(s2);
        for (uint32_t rows : {16u, 64u, 129u}) {
            bool                     ok8;
            bool                     oks;
            const std::vector<float> y8 = shared_call(e1, e3, e2, in.x, rows, false, 10.0f, &ok8, "fp8 shared");
            const std::vector<float> ys = shared_call(e1, e3, e2, in.x, rows, true, 10.0f, &oks, "strict shared");
            std::vector<double>      sd(ys.begin(), ys.end());
            const Cmp                c8   = compare(sd.data(), y8.data(), sd.size());
            const double             cos8 = cosine(sd.data(), y8.data(), sd.size());
            report(ok8 && oks && c8.rel_l2 <= 0.11 && cos8 >= 0.993,
                   "shared 5bpw rows=%u: FP8 rel_l2 %.3e cos %.5f", rows, c8.rel_l2, cos8);
        }
    }
}

// =================================================================================================================
// --bench (not run by ctest): latency, effective weight bandwidth, TFLOPS. Peak allocation < 1.2 GiB.
// =================================================================================================================
void fill_random_words(const Buf& b, uint64_t seed) {
    uint64_t  s = seed;
    uint32_t* p = b.as<uint32_t>();
    for (uint64_t i = 0; i < b.bytes / 4u; ++i) {
        s    = s * 6364136223846793005ULL + 1442695040888963407ULL;
        p[i] = uint32_t(s >> 32);
    }
}

DevMat bench_mat(uint32_t k, uint32_t n, uint32_t k2, uint32_t experts, uint64_t seed) {
    DevMat d;
    d.tr = make_buf(uint64_t(experts) * k * n * k2 / 16u);
    fill_random_words(d.tr, seed);
    d.suh = upload(std::vector<uint16_t>(size_t(experts) * k, 0x3C00u));
    d.svh = upload(std::vector<uint16_t>(size_t(experts) * n, 0x2E66u));
    d.v.trellis = d.tr.view();
    d.v.suh     = d.suh.view();
    d.v.svh     = d.svh.view();
    d.v.k       = k;
    d.v.n       = n;
    d.v.k2      = k2;
    return d;
}

dsv::Exl3ExpertBankView bank_view(const DevMat& d, uint32_t experts) {
    dsv::Exl3ExpertBankView v;
    v.trellis     = d.tr.view();
    v.suh         = d.suh.view();
    v.svh         = d.svh.view();
    v.num_experts = experts;
    v.k           = d.v.k;
    v.n           = d.v.n;
    v.k2          = d.v.k2;
    return v;
}

template <typename F>
double time_ms(F&& fn, uint32_t iters) {
    cudaStream_t st = static_cast<cudaStream_t>(g_gpu->stream->raw_stream());
    for (uint32_t i = 0; i < 3u; ++i) {
        if (!fn().ok()) {
            return -1.0;
        }
    }
    cudaEvent_t e0;
    cudaEvent_t e1;
    (void)cudaEventCreate(&e0);
    (void)cudaEventCreate(&e1);
    (void)cudaEventRecord(e0, st);
    for (uint32_t i = 0; i < iters; ++i) {
        (void)fn();
    }
    (void)cudaEventRecord(e1, st);
    (void)cudaEventSynchronize(e1);
    float ms = 0.0f;
    (void)cudaEventElapsedTime(&ms, e0, e1);
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    sync_or_die("bench");
    return double(ms) / double(iters);
}

void bench_line(const char* name, uint32_t rows, double ms, double bytes, double flops) {
    std::printf("  %-44s R=%5u: %9.4f ms  %8.1f GB/s  %7.2f TFLOPS\n", name, rows, ms, bytes / (ms * 1e6),
                flops / (ms * 1e9));
}

void bench_linear(const char* name, uint32_t k, uint32_t n, uint32_t k2, const std::vector<uint32_t>& rows_list) {
    DevMat         m     = bench_mat(k, n, k2, 1u, 0xB3ULL + k + n);
    const double   bytes = double(k) * n * k2 / 16.0;
    Rng            r(0xBE7CULL);
    for (uint32_t rows : rows_list) {
        Buf          x  = upload(rand_bf16(r, size_t(rows) * k, -1.0, 1.0));
        Buf          y  = make_buf(uint64_t(rows) * n * 2u);
        Buf          sh = make_buf(uint64_t(rows) * k * 2u);
        Buf          sf = make_buf(rows <= 8u ? uint64_t(rows) * n * 4u : 16u);
        const double ms = time_ms(
            [&] {
                return dk::exl3_linear(*g_gpu->stream, x.view(), m.v, y.view(), sh.view(), sf.view(), rows, false,
                                       false, false);
            },
            rows <= 8u ? 50u : 10u);
        bench_line(name, rows, ms, bytes, 2.0 * rows * double(k) * n);
    }
}

void bench_moe(const char* name, uint32_t experts, const std::vector<uint32_t>& rows_list) {
    const uint32_t K = 5120u;
    const uint32_t N = 1152u;
    const uint32_t top_k = 6u;
    DevMat         w1 = bench_mat(K, N, 5u, experts, 0x11ULL);
    DevMat         w3 = bench_mat(K, N, 5u, experts, 0x33ULL);
    DevMat         w2 = bench_mat(N, K, 5u, experts, 0x22ULL);
    Rng            r(0xB0E5ULL);
    for (uint32_t rows : rows_list) {
        std::vector<int32_t> ids(size_t(rows) * top_k);
        std::vector<float>   wts(ids.size(), 0.25f);
        std::vector<uint8_t> used(experts, 0u);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t s = 0; s < top_k; ++s) {
                ids[size_t(row) * top_k + s] = int32_t((r.below(experts / top_k) * top_k + s) % experts);
                used[size_t(ids[size_t(row) * top_k + s])] = 1u;
            }
        }
        uint32_t distinct = 0;
        for (uint8_t u : used) {
            distinct += u;
        }
        Buf          x  = upload(rand_bf16(r, size_t(rows) * K, -1.0, 1.0));
        Buf          ib = upload(ids);
        Buf          wb = upload(wts);
        Buf          y  = make_buf(uint64_t(rows) * K * 4u);
        Buf          sc = make_buf(dk::exl3_moe_scratch_bytes(rows, K, N, top_k));
        const double ms = time_ms(
            [&] {
                return dk::exl3_moe_routed(*g_gpu->stream, x.view(), ib.view(), wb.view(), bank_view(w1, experts),
                                           bank_view(w3, experts), bank_view(w2, experts), y.view(), sc.view(), rows,
                                           top_k, dsv::kSwigluLimit, false, false);
            },
            rows <= 8u ? 50u : 5u);
        const double bytes = double(distinct) * 3.0 * K * N * 5.0 / 16.0;
        bench_line(name, rows, ms, bytes, 2.0 * 3.0 * rows * top_k * double(K) * N);
    }
}

// =================================================================================================================
// Wave 2A: prefill MoE scratch diet (fused prerot + FP8 quant, BF16 post-rotated g / u / z~, shared w2 -> y)
// =================================================================================================================
struct ScratchMode {
    const char* name;
    bool        fp8;   // STATOR_NO_DS41_FP8_MMA unset
    bool        bf16;  // STATOR_NO_DS41_EXL3_BF16_MOE_SCRATCH unset
};
constexpr ScratchMode kScratchModes[4] = {
    {"FP8+BF16 (default)", true, true},
    {"FP8+F32", true, false},
    {"FP16+BF16", false, true},
    {"FP16+F32", false, false},
};

// Accuracy bound of a prefill mode vs strict_exact (FP8: E4M3 error budget; FP16+BF16: + ~0.2 % rms BF16 g/u/z~
// rounding; FP16+F32: the wave-0 FP16 MMA tolerance).
bool mode_ok(const ScratchMode& m, const Cmp& c, double cos) {
    if (m.fp8) {
        return c.rel_l2 <= 0.11 && cos >= 0.993;
    }
    if (m.bf16) {
        return c.rel_l2 <= 8e-3 && cos >= 0.99995;
    }
    return cmp_ok(c, 2e-3, 2e-2);
}

// Skewed routing: expert 0 in slot 0 of every row (> 64 tokens), expert 1 only in row 5 (1 token), expert E-1 never
// (0 tokens), row 3 carries invalid ids -1 and E + 5; other slots distinct in [2, E-2].
MoeIn skewed_routing(Rng& r, uint32_t E, uint32_t top_k, uint32_t rows, uint32_t K) {
    MoeIn in;
    in.x = rand_bf16(r, size_t(rows) * K, -1.0, 1.0);
    in.ids.resize(size_t(rows) * top_k);
    in.wts.resize(size_t(rows) * top_k);
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t* ids = in.ids.data() + size_t(row) * top_k;
        ids[0]       = 0;
        for (uint32_t s = 1; s < top_k; ++s) {
            ids[s] = int32_t(2u + (row + s) % (E - 3u));
        }
        if (row == 5u && top_k > 1u) {
            ids[1] = 1;
        }
        if (row == 3u && top_k > 2u) {
            ids[1] = -1;
            ids[2] = int32_t(E + 5u);
        }
        double sum = 0.0;
        for (uint32_t s = 0; s < top_k; ++s) {
            in.wts[size_t(row) * top_k + s] = float(r.unif(0.2, 1.0));
            sum += double(in.wts[size_t(row) * top_k + s]);
        }
        for (uint32_t s = 0; s < top_k; ++s) {
            in.wts[size_t(row) * top_k + s] = float(1.5 * double(in.wts[size_t(row) * top_k + s]) / sum);
        }
    }
    return in;
}

void test_moe_bf16_scratch() {
    section("Wave 2A prefill MoE scratch: 4 modes {FP8, FP16} x {BF16 fused, F32 rollback} vs strict_exact");
    Rng            r(0x2A5C2A7CULL);
    const uint32_t K2s[4] = {5u, 6u, 10u, 12u};
    const uint32_t K = 384u, N = 256u, E = 10u, top_k = 6u, max_rows = 129u;
    for (uint32_t ki = 0; ki < 4u; ++ki) {
        const uint32_t k2  = K2s[ki];
        const uint32_t k2b = K2s[(ki + 1u) % 4u];  // w2 at a different bit-width (mixed bpw)
        // ---- routed ----
        std::vector<HostMat> b1 = make_bank(r, E, K, N, k2, 0.05, 0.2);
        std::vector<HostMat> b3 = make_bank(r, E, K, N, k2, 0.05, 0.2);
        std::vector<HostMat> b2 = make_bank(r, E, N, K, k2b, 0.05, 0.2);
        DevBank              d1 = upload_bank(b1);
        DevBank              d3 = upload_bank(b3);
        DevBank              d2 = upload_bank(b2);
        MoeIn                in = skewed_routing(r, E, top_k, max_rows, K);
        std::vector<float>   y0(size_t(max_rows) * K);
        for (auto& v : y0) {
            v = float(r.unif(-1.0, 1.0));
        }
        // ---- shared (5 bpw-like: w1 / w3 at k2, w2 at k2b) ----
        HostMat s1 = make_mat(r, K, N, k2, 0.5, 1.5, 0.05, 0.2);
        HostMat s3 = make_mat(r, K, N, k2, 0.5, 1.5, 0.05, 0.2);
        HostMat s2 = make_mat(r, N, K, k2b, 0.5, 1.5, 0.05, 0.2);
        DevMat  e1 = upload_mat(s1);
        DevMat  e3 = upload_mat(s3);
        DevMat  e2 = upload_mat(s2);
        for (uint32_t kind = 0; kind < 2u; ++kind) {
            const bool routed = kind == 0u;
            for (uint32_t rows : {16u, 33u, 64u, 129u}) {
                bool        all_ok = true;
                std::string worst;
                double      worst_rel[4] = {0.0, 0.0, 0.0, 0.0};
                double      bf_vs_f32    = 0.0;
                for (uint32_t acc = 0; acc < 2u; ++acc) {
                    const std::vector<float>* y0p  = acc != 0u ? &y0 : nullptr;
                    auto                      call = [&](bool strict, bool* ok) {
                        return routed ? routed_call(d1, d3, d2, in, 0u, rows, top_k, strict, ok, "w2a routed", y0p)
                                                           : shared_call(e1, e3, e2, in.x, rows, strict, 10.0f, ok, "w2a shared", y0p);
                    };
                    bool                      oks;
                    const std::vector<float>  ys = call(true, &oks);
                    std::vector<double>       sd(ys.begin(), ys.end());
                    all_ok = all_ok && oks;
                    std::vector<float> ymode[4];
                    for (uint32_t mi = 0; mi < 4u; ++mi) {
                        const ScratchMode& m = kScratchModes[mi];
                        EnvGuard           g1(kNoFp8Env, m.fp8 ? nullptr : "1");
                        EnvGuard           g2(kNoBf16Env, m.bf16 ? nullptr : "1");
                        bool               okm;
                        ymode[mi]       = call(false, &okm);
                        const Cmp    cm = compare(sd.data(), ymode[mi].data(), sd.size());
                        const double cs = cosine(sd.data(), ymode[mi].data(), sd.size());
                        worst_rel[mi]   = std::max(worst_rel[mi], cm.rel_l2);
                        if (!(okm && mode_ok(m, cm, cs))) {
                            all_ok = false;
                            worst  = std::string(m.name) + (acc != 0u ? " (accum)" : "");
                        }
                    }
                    // FP16 + BF16 scratch vs FP16 + F32 scratch: only BF16 rounding of g / u / z~ separates them.
                    std::vector<double> fd(ymode[3].begin(), ymode[3].end());
                    bf_vs_f32 = std::max(bf_vs_f32, compare(fd.data(), ymode[2].data(), fd.size()).rel_l2);
                    // Decode / verify path untouched by the prefill flags: strict results bitwise equal under both
                    // rollback flags.
                    if (rows == 33u) {
                        EnvGuard                 g1(kNoFp8Env, "1");
                        EnvGuard                 g2(kNoBf16Env, "1");
                        bool                     ok2;
                        const std::vector<float> ys2 = call(true, &ok2);
                        if (!(ok2 && bits_equal(ys.data(), ys2.data(), ys.size()))) {
                            all_ok = false;
                            worst  = "strict path changed by prefill rollback flags";
                        }
                    }
                }
                all_ok = all_ok && bf_vs_f32 <= 8e-3;
                report(all_ok,
                       "%s K2=%u/%u rows=%u (accum 0/1, skewed%s): rel_l2 vs strict FP8+BF16 %.3e, FP8+F32 %.3e, "
                       "FP16+BF16 %.2e, FP16+F32 %.2e; BF16 vs F32 scratch %.2e%s%s",
                       routed ? "routed" : "shared", k2, k2b, rows, routed ? ", ids -1 / E+5" : "", worst_rel[0],
                       worst_rel[1], worst_rel[2], worst_rel[3], bf_vs_f32, worst.empty() ? "" : " FAIL: ",
                       worst.c_str());
            }
        }
    }

    // Mixed (K, N) FP8 eligibility: FP8 for w1 / w3 follows K, FP8 for w2 follows N (quantiser == GEMM kernel).
    struct Mixed {
        uint32_t    k;
        uint32_t    n;
        const char* what;
    };
    const Mixed mixed[2] = {{16512u, 128u, "K=16512 > 16384 (w1/w3 FP16), N=128 (w2 FP8)"},
                            {128u, 16512u, "K=128 (w1/w3 FP8), N=16512 > 16384 (w2 FP16)"}};
    for (const Mixed& mx : mixed) {
        const uint32_t       Em = 4u, tk = 2u, rows = 16u;
        const MoeCfg         c{"mixed", mx.k, mx.n, Em, tk, 5u, 5u, 5u, 0u, true};
        std::vector<HostMat> b1 = make_bank(r, Em, mx.k, mx.n, 5u, 0.05, 0.2);
        std::vector<HostMat> b3 = make_bank(r, Em, mx.k, mx.n, 5u, 0.05, 0.2);
        std::vector<HostMat> b2 = make_bank(r, Em, mx.n, mx.k, 5u, 0.05, 0.2);
        DevBank              d1 = upload_bank(b1);
        DevBank              d3 = upload_bank(b3);
        DevBank              d2 = upload_bank(b2);
        MoeIn                in = make_routing(r, c, rows, rand_bf16(r, size_t(rows) * mx.k, -1.0, 1.0));
        bool                     oks;
        bool                     okd;
        bool                     okf;
        const std::vector<float> ys = routed_call(d1, d3, d2, in, 0u, rows, tk, true, &oks, "mixed strict");
        const std::vector<float> yd = routed_call(d1, d3, d2, in, 0u, rows, tk, false, &okd, "mixed default");
        std::vector<float>       yf;
        {
            EnvGuard g(kNoBf16Env, "1");
            yf = routed_call(d1, d3, d2, in, 0u, rows, tk, false, &okf, "mixed f32 scratch");
        }
        std::vector<double> sd(ys.begin(), ys.end());
        const Cmp           cd = compare(sd.data(), yd.data(), sd.size());
        const Cmp           cf = compare(sd.data(), yf.data(), sd.size());
        const double        cs = cosine(sd.data(), yd.data(), sd.size());
        report(oks && okd && okf && cd.rel_l2 <= 0.11 && cs >= 0.993 && cf.rel_l2 <= 0.11,
               "%s: default rel_l2 %.3e cos %.5f, F32-scratch rel_l2 %.3e (no layout / kernel FP8 mismatch)", mx.what,
               cd.rel_l2, cs, cf.rel_l2);
    }
}

// End-to-end prefill MoE, 4 modes. rows=4096, K=5120, N=1024, E=128, top_k=12, 2.5 bpw:
// banks 3 x 210 MB = 629 MB, scratch exl3_moe_scratch_bytes = ~1.51 GB, x / y / ids ~ 125 MB => ~2.27 GB peak,
// allocated here and released when this function returns (all earlier bench buffers are already freed).
void bench_moe_wave2a() {
    const uint32_t rows = 4096u, K = 5120u, N = 1024u, E = 128u, top_k = 12u, k2 = 5u;
    section("--bench: wave 2A prefill MoE scratch (rows=4096 K=5120 N=1024 E=128 top_k=12 2.5bpw)");
    const uint64_t need = 3ull * E * K * N * k2 / 16u + dk::exl3_moe_scratch_bytes(rows, K, N, top_k) +
                          uint64_t(rows) * K * 6u + uint64_t(rows) * top_k * 8u;
    std::printf("  peak allocation ~%.2f GiB\n", double(need) / (1024.0 * 1024.0 * 1024.0));
    DevMat               w1 = bench_mat(K, N, k2, E, 0x2A1ULL);
    DevMat               w3 = bench_mat(K, N, k2, E, 0x2A3ULL);
    DevMat               w2 = bench_mat(N, K, k2, E, 0x2A2ULL);
    Rng                  r(0x2AB3ULL);
    std::vector<int32_t> ids(size_t(rows) * top_k);
    std::vector<float>   wts(ids.size(), 0.125f);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t base = r.below(E);
        for (uint32_t s = 0; s < top_k; ++s) {
            ids[size_t(row) * top_k + s] = int32_t((base + s * (E / top_k)) % E);  // distinct per row
        }
    }
    Buf            x  = upload(rand_bf16(r, size_t(rows) * K, -1.0, 1.0));
    Buf            ib = upload(ids);
    Buf            wb = upload(wts);
    Buf            y  = make_buf(uint64_t(rows) * K * 4u);
    Buf            sc = make_buf(dk::exl3_moe_scratch_bytes(rows, K, N, top_k));
    const double   bytes = 3.0 * E * K * N * k2 / 16.0;
    const double   flops = 2.0 * 3.0 * rows * top_k * double(K) * N;
    double         base_ms = 0.0;
    for (uint32_t mi = 0; mi < 4u; ++mi) {
        const ScratchMode& m = kScratchModes[mi];
        EnvGuard           g1(kNoFp8Env, m.fp8 ? nullptr : "1");
        EnvGuard           g2(kNoBf16Env, m.bf16 ? nullptr : "1");
        const double       ms = time_ms(
            [&] {
                return dk::exl3_moe_routed(*g_gpu->stream, x.view(), ib.view(), wb.view(), bank_view(w1, E),
                                           bank_view(w3, E), bank_view(w2, E), y.view(), sc.view(), rows, top_k,
                                           dsv::kSwigluLimit, false, false);
            },
            3u);
        if (mi == 0u) {
            base_ms = ms;
        }
        bench_line(m.name, rows, ms, bytes, flops);
        if (mi != 0u && base_ms > 0.0) {
            std::printf("    default is %.2fx faster than %s\n", ms / base_ms, m.name);
        }
    }
}

// =================================================================================================================
// Wave 2C: exl3_grouped_linear (fused grouped wo_a)
// =================================================================================================================
std::vector<dsv::Exl3MatrixView> mat_views(const std::vector<DevMat>& ms) {
    std::vector<dsv::Exl3MatrixView> v;
    for (const DevMat& m : ms) {
        v.push_back(m.v);
    }
    return v;
}

// Reference: G separate exl3_linear calls on the de-interleaved slices x[:, g, :] (BF16 out), scattered back into
// row-major [rows, G, N].
std::vector<uint16_t> grouped_ref(const std::vector<DevMat>& ms, const std::vector<uint16_t>& x, uint32_t rows,
                                  bool strict, bool* ok) {
    const uint32_t        G = uint32_t(ms.size());
    const uint32_t        K = ms[0].v.k;
    const uint32_t        N = ms[0].v.n;
    std::vector<uint16_t> out(size_t(rows) * G * N);
    *ok = true;
    for (uint32_t g = 0; g < G; ++g) {
        std::vector<uint16_t> xs(size_t(rows) * K);
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(xs.data() + size_t(r) * K, x.data() + (size_t(r) * G + g) * K, size_t(K) * 2u);
        }
        Buf          xb = upload(xs);
        Buf          y  = make_buf(uint64_t(rows) * N * 2u);
        Buf          sh = make_buf(uint64_t(rows) * K * 2u);
        Buf          sf = make_buf(uint64_t(rows) * N * 4u);
        const Status st = dk::exl3_linear(*g_gpu->stream, xb.view(), ms[g].v, y.view(), sh.view(), sf.view(), rows,
                                          false, false, strict);
        *ok             = st_ok(st, "grouped_ref exl3_linear") && *ok;
        sync_or_die("grouped_ref");
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(out.data() + (size_t(r) * G + g) * N, y.as<uint16_t>() + size_t(r) * N, size_t(N) * 2u);
        }
    }
    return out;
}

// One exl3_grouped_linear call; s32_bytes == 0 => rows * G * N * 4 (the graph's generous scratch).
std::vector<uint16_t> grouped_call(const std::vector<DevMat>& ms, const std::vector<uint16_t>& x, uint32_t rows,
                                   bool strict, bool* ok, const char* what, uint64_t s32_bytes = 0u) {
    const uint32_t                         G     = uint32_t(ms.size());
    const uint32_t                         K     = ms[0].v.k;
    const uint32_t                         N     = ms[0].v.n;
    const std::vector<dsv::Exl3MatrixView> views = mat_views(ms);
    Buf                                    xb    = upload(x);
    Buf                                    y     = make_buf(uint64_t(rows) * G * N * 2u);
    Buf                                    sh    = make_buf(uint64_t(rows) * G * K * 2u);
    Buf sf = make_buf(s32_bytes != 0u ? s32_bytes : uint64_t(rows) * G * N * 4u);
    const Status st = dk::exl3_grouped_linear(*g_gpu->stream, xb.view(), views.data(), G, y.view(), sh.view(),
                                              sf.view(), rows, strict);
    *ok             = st_ok(st, what);
    sync_or_die(what);
    if (!guards_ok(y) || !guards_ok(sh) || !guards_ok(sf) || !guards_ok(xb)) {
        report(false, "%s: canary overwritten", what);
        *ok = false;
    }
    return std::vector<uint16_t>(y.as<uint16_t>(), y.as<uint16_t>() + size_t(rows) * G * N);
}

std::vector<DevMat> make_group_mats(Rng& r, uint32_t G, uint32_t K, uint32_t N, uint32_t k2) {
    std::vector<DevMat> ms;
    for (uint32_t g = 0; g < G; ++g) {
        ms.push_back(upload_mat(make_mat(r, K, N, k2, 0.5, 1.5, 0.01, 0.1)));
    }
    return ms;
}

std::vector<double> bf16_to_d(const std::vector<uint16_t>& v) {
    std::vector<double> d(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        d[i] = double(bf2f(v[i]));
    }
    return d;
}

std::vector<float> bf16_to_f(const std::vector<uint16_t>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        f[i] = bf2f(v[i]);
    }
    return f;
}

void test_grouped_linear_exact() {
    section("Wave 2C exl3_grouped_linear exact path: 0-bit diff vs per-group exl3_linear (fused / rollback / sliced)");
    struct Shape {
        uint32_t k;
        uint32_t n;
        uint32_t k2;
        bool     wo_a;
    };
    const Shape shapes[] = {{128u, 128u, 5u, false},
                            {256u, 128u, 6u, false},
                            {128u, 3072u, 10u, false},
                            {256u, 256u, 12u, false},
                            {4096u, 1024u, 10u, true}};
    Rng r(0x2C0E7AC7ULL);
    for (const Shape& sh : shapes) {
        const std::vector<uint32_t> groups = sh.wo_a ? std::vector<uint32_t>{4u, 8u}
                                                     : std::vector<uint32_t>{1u, 2u, 3u, 4u, 8u};
        for (uint32_t G : groups) {
            std::vector<DevMat>   ms = make_group_mats(r, G, sh.k, sh.n, sh.k2);
            std::vector<uint16_t> x  = rand_bf16(r, size_t(33) * G * sh.k, -2.0, 2.0);
            for (uint32_t i = 0; i < G * sh.k; ++i) {
                x[size_t(1) * G * sh.k + i] = (i & 1u) != 0u ? 0x8000u : 0u;              // +-0 row
                x[size_t(4) * G * sh.k + i] = f2bf(float(r.unif(-1.0, 1.0) * 3000.0));    // large row
            }
            bool ok = true;
            bool eq = true;
            for (uint32_t R : {1u, 2u, 4u, 5u, 6u, 8u, 17u, 33u}) {
                const bool                  strict = R > 8u;
                bool                        okr;
                const std::vector<uint16_t> ref = grouped_ref(ms, x, R, strict, &okr);
                bool                        ok1;
                bool                        ok2;
                bool                        ok3 = true;
                const std::vector<uint16_t> a   = grouped_call(ms, x, R, strict, &ok1, "grouped default");
                std::vector<uint16_t>       b;
                std::vector<uint16_t>       c;
                {
                    EnvGuard g(kNoFusedEnv, "1");
                    b = grouped_call(ms, x, R, strict, &ok2, "grouped rollback");
                    // rollback with an 8-row scratch_f32: the unfused grouped path slices rows (8 per launch pair).
                    // (G == 1 forwards to exl3_linear, whose unfused path needs the full rows * N * 4 bytes.)
                    c = G == 1u ? b
                                : grouped_call(ms, x, R, strict, &ok3, "grouped rollback sliced",
                                               uint64_t(R < 8u ? R : 8u) * G * sh.n * 4u);
                }
                ok = ok && okr && ok1 && ok2 && ok3;
                eq = eq && a == ref && b == ref && c == ref;
            }
            report(ok && eq,
                   "K=%u N=%u K2=%u G=%u: R in {1,2,4,5,6,8} + strict {17,33}: default / rollback / 8-row-sliced "
                   "rollback == per-group exl3_linear BITWISE (incl. +-0 / large rows)",
                   sh.k, sh.n, sh.k2, G);
        }
    }
    // G0 on the wo_a shape: row t of an R-row grouped call == the 1-row grouped call on row t.
    {
        const uint32_t        G = 4u, K = 4096u, N = 1024u;
        std::vector<DevMat>   ms = make_group_mats(r, G, K, N, 10u);
        std::vector<uint16_t> x  = rand_bf16(r, size_t(8) * G * K, -1.0, 1.0);
        bool                  g0 = true;
        std::vector<std::vector<uint16_t>> single(8);
        for (uint32_t t = 0; t < 8u; ++t) {
            bool                        ok1;
            const std::vector<uint16_t> xr(x.begin() + std::ptrdiff_t(size_t(t) * G * K),
                                           x.begin() + std::ptrdiff_t(size_t(t + 1u) * G * K));
            single[t] = grouped_call(ms, xr, 1u, false, &ok1, "grouped G0 single");
            g0        = g0 && ok1;
        }
        for (uint32_t R = 2; R <= 8u; ++R) {
            bool                        okR;
            const std::vector<uint16_t> yR = grouped_call(ms, x, R, false, &okR, "grouped G0 batch");
            g0                             = g0 && okR;
            for (uint32_t t = 0; t < R; ++t) {
                g0 = g0 && std::memcmp(yR.data() + size_t(t) * G * N, single[t].data(), size_t(G) * N * 2u) == 0;
            }
        }
        report(g0, "wo_a G=4 K=4096 N=1024 5bpw: G0 row t of R=1..8 == 1-row grouped call, 0-bit diff");
    }
}

void test_grouped_linear_prefill() {
    section("Wave 2C exl3_grouped_linear prefill: grouped MMA == per-group exl3_linear (FP8 / FP16), vs strict");
    Rng r(0x2CF11ULL);
    for (uint32_t k2 : {5u, 6u, 10u, 12u}) {
        for (uint32_t G : {1u, 2u, 4u, 8u}) {
            const uint32_t        K = 256u, N = 256u;
            std::vector<DevMat>   ms = make_group_mats(r, G, K, N, k2);
            std::vector<uint16_t> x  = rand_bf16(r, size_t(129) * G * K, -2.0, 2.0);
            for (uint32_t i = 0; i < G * K; ++i) {
                x[size_t(7) * G * K + i] = 0u;  // zero row (FP8 scale 0)
            }
            bool        ok   = true;
            bool        eq   = true;
            double      w8   = 0.0;
            double      c8   = 1.0;
            double      w16  = 0.0;
            for (uint32_t rows : {16u, 33u, 64u, 129u}) {
                bool                        oks;
                const std::vector<uint16_t> ys = grouped_call(ms, x, rows, true, &oks, "grouped strict");
                const std::vector<double>   sd = bf16_to_d(ys);
                for (uint32_t mode = 0; mode < 2u; ++mode) {
                    EnvGuard                    g(kNoFp8Env, mode == 0u ? nullptr : "1");
                    bool                        okr;
                    bool                        okg;
                    const std::vector<uint16_t> ref = grouped_ref(ms, x, rows, false, &okr);
                    const std::vector<uint16_t> yg  = grouped_call(ms, x, rows, false, &okg, "grouped prefill");
                    ok = ok && oks && okr && okg;
                    eq = eq && yg == ref;
                    const std::vector<float> gf = bf16_to_f(yg);
                    const Cmp                cm = compare(sd.data(), gf.data(), sd.size());
                    if (mode == 0u) {
                        w8 = std::max(w8, cm.rel_l2);
                        c8 = std::min(c8, cosine(sd.data(), gf.data(), sd.size()));
                    } else {
                        w16 = std::max(w16, cm.rel_l2);
                    }
                }
            }
            report(ok && eq && w8 <= 6e-2 && c8 >= 0.998 && w16 <= 3e-3,
                   "K2=%u G=%u rows {16,33,64,129}: grouped == per-group BITWISE (FP8 & FP16); vs strict FP8 rel_l2 "
                   "%.3e cos %.5f, FP16 rel_l2 %.2e",
                   k2, G, w8, c8, w16);
        }
    }
    // K > 16384: FP8 operand prep not eligible -> FP16 grouped path (still bitwise == per-group exl3_linear).
    {
        const uint32_t        G = 2u, K = 16512u, N = 128u, rows = 16u;
        std::vector<DevMat>   ms = make_group_mats(r, G, K, N, 5u);
        std::vector<uint16_t> x  = rand_bf16(r, size_t(rows) * G * K, -1.0, 1.0);
        bool                  okr;
        bool                  okg;
        bool                  oks;
        const std::vector<uint16_t> ref = grouped_ref(ms, x, rows, false, &okr);
        const std::vector<uint16_t> yg  = grouped_call(ms, x, rows, false, &okg, "grouped K=16512");
        const std::vector<uint16_t> ys  = grouped_call(ms, x, rows, true, &oks, "grouped K=16512 strict");
        const std::vector<double>   sd  = bf16_to_d(ys);
        const std::vector<float>    gf  = bf16_to_f(yg);
        const Cmp                   cm  = compare(sd.data(), gf.data(), sd.size());
        report(okr && okg && oks && yg == ref && cm.rel_l2 <= 3e-3,
               "K=16512 N=128 G=2 rows=16 (> FP8 K bound -> FP16): grouped == per-group BITWISE, vs strict rel_l2 %.2e",
               cm.rel_l2);
    }
}

void test_grouped_linear_args() {
    section("Wave 2C exl3_grouped_linear argument validation (errors leave outputs and canaries untouched)");
    Rng                 r(0x2CA265ULL);
    const uint32_t      G = 2u, K = 256u, N = 128u, rows = 4u;
    std::vector<DevMat> ms   = make_group_mats(r, G, K, N, 5u);
    DevMat              wk   = upload_mat(make_mat(r, 128u, N, 5u, 0.5, 1.5, 0.01, 0.1));  // k mismatch
    DevMat              wn   = upload_mat(make_mat(r, K, 256u, 5u, 0.5, 1.5, 0.01, 0.1));  // n mismatch
    DevMat              wk2  = upload_mat(make_mat(r, K, N, 6u, 0.5, 1.5, 0.01, 0.1));     // k2 mismatch
    Buf                 x    = upload(rand_bf16(r, size_t(rows) * G * K, -1.0, 1.0));
    Buf                 y    = make_buf(uint64_t(rows) * G * N * 2u);
    Buf                 sh   = make_buf(uint64_t(rows) * G * K * 2u);
    Buf                 sf   = make_buf(uint64_t(rows) * G * N * 4u);
    Buf                 tiny = make_buf(16u);
    std::memset(y.as<uint8_t>(), 0x5A, size_t(y.bytes));
    std::vector<dsv::Exl3MatrixView> v = mat_views(ms);
    auto call = [&](const dsv::Exl3MatrixView* wsp, uint32_t g, const BufferView& xv, const BufferView& yv,
                    const BufferView& s16, const BufferView& s32, uint32_t rr) {
        return dk::exl3_grouped_linear(*g_gpu->stream, xv, wsp, g, yv, s16, s32, rr, false);
    };
    auto with = [&](uint32_t g, const dsv::Exl3MatrixView& w) {
        std::vector<dsv::Exl3MatrixView> t = v;
        t[g]                               = w;
        return t;
    };
    dsv::Exl3MatrixView bad_mul1 = v[1];
    bad_mul1.mul1                = 0xCBAC1FEDu;
    const std::vector<dsv::Exl3MatrixView> vk  = with(1u, wk.v);
    const std::vector<dsv::Exl3MatrixView> vn  = with(1u, wn.v);
    const std::vector<dsv::Exl3MatrixView> vk2 = with(1u, wk2.v);
    const std::vector<dsv::Exl3MatrixView> vm  = with(1u, bad_mul1);
    bool                                   e   = true;
    for (uint32_t rr : {rows, 0u}) {
        e = e && !call(v.data(), 0u, x.view(), y.view(), sh.view(), sf.view(), rr).ok();
        e = e && !call(v.data(), 9u, x.view(), y.view(), sh.view(), sf.view(), rr).ok();
        e = e && !call(nullptr, G, x.view(), y.view(), sh.view(), sf.view(), rr).ok();
        e = e && !call(vk.data(), G, x.view(), y.view(), sh.view(), sf.view(), rr).ok();
        e = e && !call(vn.data(), G, x.view(), y.view(), sh.view(), sf.view(), rr).ok();
        e = e && !call(vk2.data(), G, x.view(), y.view(), sh.view(), sf.view(), rr).ok();
        e = e && !call(vm.data(), G, x.view(), y.view(), sh.view(), sf.view(), rr).ok();
    }
    const bool b1 = !call(v.data(), G, x.at(0, x.bytes - 2u), y.view(), sh.view(), sf.view(), rows).ok();
    const bool b2 = !call(v.data(), G, x.view(), y.at(0, y.bytes - 2u), sh.view(), sf.view(), rows).ok();
    const bool b3 = !call(v.data(), G, x.view(), y.view(), sh.at(0, sh.bytes - 2u), sf.view(), rows).ok();
    bool       b4;
    {
        EnvGuard g(kNoFusedEnv, "1");  // unfused exact path needs >= min(rows, 8) * G * N * 4 bytes
        b4 = !call(v.data(), G, x.view(), y.view(), sh.view(), tiny.view(), rows).ok();
    }
    const bool z0 = call(v.data(), G, x.view(), y.view(), sh.view(), sf.view(), 0u).ok();
    sync_or_die("grouped args");
    bool untouched = true;
    for (uint64_t i = 0; i < y.bytes; ++i) {
        untouched = untouched && y.as<uint8_t>()[i] == 0x5Au;
    }
    report(e && b1 && b2 && b3 && b4 && z0 && untouched && guards_ok(y) && guards_ok(tiny),
           "num_groups 0 / 9, ws == nullptr, k / n / k2 / mul1 mismatch rejected (rows = 4 and rows = 0); short x / y "
           "/ scratch_f16 and (rollback) short scratch_f32 rejected; valid rows = 0 OK; y + canaries untouched");
    // Default fused path with a 16-byte scratch_f32 works (wo_a-like: scratch_f32 never touched).
    {
        bool                        ok1;
        bool                        okr;
        std::vector<uint16_t>       xx = rand_bf16(r, size_t(rows) * G * K, -1.0, 1.0);
        const std::vector<uint16_t> a  = grouped_call(ms, xx, rows, false, &ok1, "grouped tiny s32", 16u);
        const std::vector<uint16_t> rf = grouped_ref(ms, xx, rows, false, &okr);
        report(ok1 && okr && a == rf, "default path with a 16-byte scratch_f32: accepted, canaries intact, == ref");
    }
}

// --bench: exact TP=2 wo_a shape (G = 4, K = 4096, N = 1024, 5 bpw), grouped vs 4 separate exl3_linear calls on
// pre-sliced inputs (the separate-call numbers EXCLUDE the two transpose launches the grouped path also removes).
void bench_grouped_wo_a() {
    const uint32_t G = 4u, K = 4096u, N = 1024u, k2 = 10u;
    std::vector<DevMat> ms;
    for (uint32_t g = 0; g < G; ++g) {
        ms.push_back(bench_mat(K, N, k2, 1u, 0x2C00ULL + g));
    }
    const std::vector<dsv::Exl3MatrixView> views = mat_views(ms);
    const double                           bytes = double(G) * K * N * k2 / 16.0;
    Rng                                    r(0x2CB3ULL);
    for (int pass = 0; pass < 2; ++pass) {
        EnvGuard g(kNoFp8Env, pass == 0 ? nullptr : "1");
        section(pass == 0 ? "--bench: grouped wo_a G=4 4096->1024 5bpw (prefill FP8 default)"
                          : "--bench: grouped wo_a G=4 4096->1024 5bpw (prefill FP16, STATOR_NO_DS41_FP8_MMA=1)");
        const std::vector<uint32_t> rl = pass == 0 ? std::vector<uint32_t>{1u, 6u, 4096u} : std::vector<uint32_t>{4096u};
        for (uint32_t rows : rl) {
            Buf          x  = upload(rand_bf16(r, size_t(rows) * G * K, -1.0, 1.0));
            Buf          y  = make_buf(uint64_t(rows) * G * N * 2u);
            Buf          sh = make_buf(uint64_t(rows) * G * K * 2u);
            Buf          sf = make_buf(uint64_t(rows) * G * N * 4u);
            const double ms_g = time_ms(
                [&] {
                    return dk::exl3_grouped_linear(*g_gpu->stream, x.view(), views.data(), G, y.view(), sh.view(),
                                                   sf.view(), rows, false);
                },
                rows <= 8u ? 50u : 10u);
            const double ms_s = time_ms(
                [&] {
                    Status st = Status::Ok();
                    for (uint32_t gg = 0; gg < G && st.ok(); ++gg) {
                        st = dk::exl3_linear(*g_gpu->stream, x.at(uint64_t(gg) * rows * K * 2u, uint64_t(rows) * K * 2u),
                                             views[gg], y.at(uint64_t(gg) * rows * N * 2u, uint64_t(rows) * N * 2u),
                                             sh.view(), sf.view(), rows, false, false, false);
                    }
                    return st;
                },
                rows <= 8u ? 50u : 10u);
            bench_line("exl3_grouped_linear (1 launch pair)", rows, ms_g, bytes, 2.0 * rows * G * double(K) * N);
            bench_line("4 x exl3_linear (no transposes)", rows, ms_s, bytes, 2.0 * rows * G * double(K) * N);
        }
    }
}

void run_bench() {
    section("--bench: EXL3 decode / verify (rows-exact tile-block GEMV)");
    bench_linear("linear 2.5bpw 5120->1152", 5120u, 1152u, 5u, {1u, 6u});
    bench_linear("linear 2.5bpw 5120->1024", 5120u, 1024u, 5u, {1u, 6u});
    bench_linear("linear 2.5bpw 1152->5120", 1152u, 5120u, 5u, {1u, 6u});
    bench_linear("linear 2.5bpw 1024->5120", 1024u, 5120u, 5u, {1u, 6u});
    bench_linear("head 6bpw 5120->64640", 5120u, 64640u, 12u, {1u, 6u});
    bench_moe("moe_routed 2.5bpw E=64 top6 5120x1152", 64u, {1u, 6u});
    for (int pass = 0; pass < 2; ++pass) {
        const bool fp8 = pass == 0;
        EnvGuard   g(kNoFp8Env, fp8 ? nullptr : "1");
        section(fp8 ? "--bench: prefill, FP8 E4M3 m16n8k32 (default)" : "--bench: prefill, FP16 m16n8k16 "
                                                                        "(STATOR_NO_DS41_FP8_MMA=1)");
        bench_linear("linear 2.5bpw 5120->1024", 5120u, 1024u, 5u, {4096u});
        bench_linear("linear 2.5bpw 1024->5120", 1024u, 5120u, 5u, {4096u});
        bench_linear("head 6bpw 5120->64640 (BF16 out)", 5120u, 64640u, 12u, {4096u});
        bench_moe("moe_routed 2.5bpw E=32 top6 5120x1152", 32u, {512u});
    }
    bench_moe_wave2a();
    bench_grouped_wo_a();
}

} // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::printf("=== stator DeepSeek-V4.1 EXL3 v3 mul1 kernel suite (test_dsv41_exl3%s) ===\n",
                bench ? " --bench" : "");

    if (!bench) {
        test_mul1_host();
        test_golden_host();
        test_scratch_bytes_host();
    }

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    int               code  = 0;
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU checks not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        code = g_failures != 0 ? 1 : 77;
    } else {
        Gpu gpu;
        g_gpu     = &gpu;
        Status st = CudaDevice::create(&gpu.dev, 0);
        if (!st.ok() || gpu.dev == nullptr) {
            std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
            (void)cudaGetLastError();
            code = g_failures != 0 ? 1 : 77;
        } else {
            st = CudaStream::create(*gpu.dev, &gpu.stream);
            if (!st.ok()) {
                report(false, "CudaStream::create: %s", st.message.c_str());
                code = 1;
            } else {
                const DeviceCapabilities& caps = gpu.dev->caps();
                std::printf("Device: %s (sm_%d%d, %u SMs)\n", caps.name.c_str(), caps.sm_major, caps.sm_minor,
                            caps.sm_count);
                // CI may export rollback flags; run with them cleared (restored at scope exit).
                EnvGuard clear_fused(kNoFusedEnv, nullptr);
                EnvGuard clear_fp8(kNoFp8Env, nullptr);
                EnvGuard clear_bf16(kNoBf16Env, nullptr);
                if (bench) {
                    run_bench();
                } else {
                    test_unpack_golden();
                    test_unpack_random();
                    test_unpack_all_states();
                    test_rotations();
                    {
                        // Wave-0 suites keep their tight FP16-MMA / F32-scratch prefill tolerances; FP8 and the
                        // wave-2A BF16 scratch have their own suites below.
                        EnvGuard fp16(kNoFp8Env, "1");
                        EnvGuard f32s(kNoBf16Env, "1");
                        test_linear();
                        test_swiglu_limit();
                        test_moe_routed();
                        test_moe_shared();
                    }
                    test_invalid_args();
                    test_fused_gemv_equivalence();
                    test_moe_fused_equivalence();
                    test_fp8_mma();
                    test_moe_bf16_scratch();
                    test_grouped_linear_exact();
                    test_grouped_linear_prefill();
                    test_grouped_linear_args();
                }
                code = g_failures != 0 ? 1 : 0;
            }
            gpu.stream.reset();
        }
        gpu.dev.reset();
        g_gpu = nullptr;
    }
    print_summary();
    return code;
}
