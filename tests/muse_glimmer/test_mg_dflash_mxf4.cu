// tests/muse_glimmer/test_mg_dflash_mxf4.cu — Muse-Glimmer DFlash-2 Wave F3: native sm_121a W4A4 drafter kernels
// (mg_dflash_mxf4.cu), load-time NVFP4 a_kp / m_kp quantization, and the extended / multi-match suffix bypass.
//
// CPU section (always runs; deterministic seeds):
//   * activation layout arithmetic; pure integer NVFP4 encoders vs independent references (E2M1 RNE / satfinite over
//     random + boundary values, E4M3 RNE over every code boundary and random values, E4M3 decode == mg_e4m3_value);
//   * host BF16 -> NVFP4_G16 weight quantizer: per-element error bound, rel-Frobenius on Gaussian / heavy-tailed data,
//     codes 0x00..0x7E, all-zero tensor, non-finite detection, row-split invariance (threads give identical bytes);
//   * suffix: STATOR_MG_SUFFIX_MAX_K parsing; suffix_lookup_multi == an independent brute-force reference on random
//     planted-repeat histories (order, distinctness, bounds); suffix_propose_ext keeps k / ids of suffix_propose and
//     the ext prefix invariant; scan-window boundary (kSuffixScanWindow = 4096 default: an occurrence ending at
//     N - 1 - window is found, one ending a token earlier is not — lookup, multi and ext alike).
// GPU section (exit 77 when no CUDA device / device < sm_120, after the CPU section):
//   * quantizer BITWISE == mg_nvfp4_prefill_mxf4_quant_rows per (row, k-tile, term) incl. edge rows; padded rows zero;
//   * mg_df_mxf4_linear cfg 0 BITWISE == mg_nvfp4_prefill_mxf4_gemm (F32 + BF16); cfgs 1 / 2 == cfg 0 within the
//     K-split reordering tolerance; accuracy vs mg_nvfp4_w4a16_r16_mma (T1 rel <= 0.20 / cos >= 0.98, T2 <= 0.05 /
//     0.998);
//   * mg_df_mxf4_qkv BITWISE == per-segment linear (every cfg, Q|K|V and K|V-only);
//   * mg_df_mxf4_gate_up_swiglu BITWISE == linear(gate) + linear(up) + mg_swiglu_exact (cfg 0 / 1 / 2); tolerance
//     vs mg_df_gate_up_swiglu_w4a16_mma;
//   * mg_df_mxf4_lm_head_top16 BITWISE == linear(F32, cfg 0) + mg_df_top16_exact (planted exact ties, every column
//     tied (fast-reject threshold), Inf row, vocab_offset, half-empty subtile pairs, idle warps, G <= 64 and two-level
//     merge); overlap vs mg_df_lm_head_top16_mma;
//   * device weight quantizer BITWISE == host; argument guards (nothing written); tile / launch-bounds audit (warp-ring
//     SMEM -> CTAs / SM) and STACK:0 LOCAL:0 audit; auto tile config rule (T1 and T2 since Wave G10c: cfg 2 iff
//     ceil(n / 32) >= 2 x SMs, else cfg 0; pinned on 48-SM GB10: kp 0, q|k|v / o_proj / gate-up-SwiGLU / down / fc 2).
//   * GB10 micro-benchmark (default / --bench; skip with --no-bench): full 5-layer drafter projection chain (kp_a,
//     q|k|v, o, kp_m, gate/up/SwiGLU, down at R = 16, TP = 1 shapes, CUDA-graph replay) for W4A16 + BF16 kp (current
//     default), W4A16 + NVFP4 kp, W4A4 T1 / T2 + NVFP4 kp, W4A4 T1 + BF16 kp, in ms and weight GB/s per op; the
//     activation quantizer alone; a forced-cfg sweep (+ the auto pick); a W4A4 T2 forced-cfg sweep on the TP = 2 live
//     shapes (kp, q|k|v 3072, o_proj [6656, 2048], gate/up 9984, down [6656, 9984], fc [6656, 16640]); and the lm_head
//     top-16 at R = 16 (V_local
//     101024 = TP = 2 shard;
//     --head-full: 202048) W4A16 fused vs W4A4 T1 / T2 (head kernel alone and with the quantizer).
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device / device < sm_120 (the CPU section still runs and can fail).

#include "models/muse_glimmer/kernels/mg_dflash_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_dflash_mxf4.hpp"
#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_prefill_mxf4.hpp"
#include "models/muse_glimmer/mg_dflash.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::muse_glimmer;
using namespace stator::muse_glimmer::kernels;

namespace {

int g_checks   = 0;
int g_failures = 0;

__attribute__((format(printf, 2, 3))) bool report(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}
void section(const char* t) { std::printf("\n== %s ==\n", t); }

struct Rng {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    double   uni() { return double(next() >> 11) / 9007199254740992.0; }
    double   normal() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};
Rng g_rng{0xF3D1A5B0D7E4C3A1ULL};

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float bitsf(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf(float f) {
    uint32_t u = fbits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf2f(uint16_t b) { return bitsf(uint32_t(b) << 16); }

// Independent references.
const float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
float e2m1_ref(uint32_t c) { return (c & 8u) != 0u ? -kE2m1Mag[c & 7u] : kE2m1Mag[c & 7u]; }
float e4m3_ref(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u, e = (v >> 3) & 15u, m = v & 7u;
    if (e == 15u && m == 7u) return std::nanf("");
    const float mag = (e == 0u) ? float(m) * 0.001953125f : std::ldexp(float(8u + m), int(e) - 10);
    return s != 0u ? -mag : mag;
}
// Nearest-even magnitude index of |v| on a sorted grid (ties -> even index), saturating at the last entry.
uint32_t nearest_even(double a, const double* grid, uint32_t n) {
    if (a >= grid[n - 1u]) return n - 1u;
    uint32_t i = 0;
    while (i + 1u < n && grid[i + 1u] <= a) ++i;
    if (i + 1u >= n) return i;
    const double dl = a - grid[i], dh = grid[i + 1u] - a;
    if (dl < dh) return i;
    if (dh < dl) return i + 1u;
    return (i % 2u == 0u) ? i : i + 1u;
}

// =====================================================================================================================
// CPU: encoders
// =====================================================================================================================
void test_encoders() {
    section("NVFP4 encoders (pure integer, constexpr)");
    {
        const MgDfMxf4Layout l1 = mg_df_mxf4_layout(6656, 1), l2 = mg_df_mxf4_layout(6656, 2);
        report(l1.q_row == 3328u && l2.q_row == 6656u && l1.nkt == 104u, "q_row T1 3328 / T2 6656, nkt 104");
        report(l1.s_off % 256u == 0u && l1.r_off % 256u == 0u && l1.total % 256u == 0u && l1.total <= l2.total &&
                   l2.total <= mg_df_mxf4_scratch_bytes(6656),
               "256 B sections; T1 <= T2 == default scratch (%llu / %llu B)", (unsigned long long)l1.total,
               (unsigned long long)l2.total);
        report(mg_df_mxf4_s_offset(l2, 3, 5, 1) == l2.s_off + ((5u * 2u + 1u) * 16u + 3u) * 4u &&
                   mg_df_mxf4_q_offset(l2, 3, 5, 1) == 3u * 6656u + (5u * 2u + 1u) * 32u,
               "offset helpers");
    }
    // E2M1: boundary values + random.
    {
        const double grid[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        bool         ok      = true;
        std::vector<float> vals = {0.0f, -0.0f, 0.25f, 0.2500001f, 0.75f, 0.7499999f, 1.25f, 1.75f, 2.5f, 3.5f,
                                   5.0f,  5.0000005f, 6.0f, 7.0f, 1e30f, -0.25f, -0.75f, -5.0f, -100.0f};
        for (int i = 0; i < 200000; ++i) vals.push_back(float((g_rng.uni() * 2.0 - 1.0) * 8.0));
        for (const float v : vals) {
            const uint32_t c   = mg_df_e2m1_rne_code(fbits(v));
            const uint32_t ref = nearest_even(std::fabs(double(v)), grid, 8);
            const uint32_t sg  = std::signbit(v) ? 8u : 0u;
            if (c != (sg | ref)) {
                if (ok) std::printf("    e2m1 mismatch v=%.9g code %u ref %u\n", double(v), c, sg | ref);
                ok = false;
            }
        }
        report(ok, "e2m1 RNE / satfinite == nearest-even reference (%zu values)", vals.size());
    }
    // E4M3: decode, encode identity on every code, encode == nearest-even over the code grid.
    {
        bool dec_ok = true, id_ok = true, enc_ok = true;
        for (uint32_t c = 0; c < 256u; ++c) {
            const float a = bitsf(mg_df_e4m3_f32_bits(c)), b = mg_e4m3_value(uint8_t(c)), r = e4m3_ref(c);
            if (!((std::isnan(a) && std::isnan(b) && std::isnan(r)) || (fbits(a) == fbits(b) && fbits(a) == fbits(r))))
                dec_ok = false;
            if (c <= 0x7Eu && mg_df_e4m3_rne_code(mg_df_e4m3_f32_bits(c)) != c) id_ok = false;
        }
        double grid[127];
        for (uint32_t c = 0; c < 127u; ++c) grid[c] = double(e4m3_ref(c));
        std::vector<float> vals = {0.0f, 1e-30f, 0.0009765625f, 0.00097656256f, 0.0029296875f, 0.015625f, 447.0f,
                                   448.0f, 464.0f, 480.0f, 1e9f};
        for (uint32_t c = 0; c + 1u < 127u; ++c) {  // every midpoint (exact tie) and its neighbours
            const float mid = float((grid[c] + grid[c + 1u]) * 0.5);
            vals.push_back(mid);
            vals.push_back(std::nextafter(mid, 0.0f));
            vals.push_back(std::nextafter(mid, 1e9f));
        }
        for (int i = 0; i < 200000; ++i) vals.push_back(float(std::ldexp(g_rng.uni(), int(g_rng.below(30)) - 20)));
        for (const float v : vals) {
            const uint32_t c   = mg_df_e4m3_rne_code(fbits(v));
            const uint32_t ref = nearest_even(double(v), grid, 127);
            if (c != ref) {
                if (enc_ok) std::printf("    e4m3 mismatch v=%.9g code 0x%02X ref 0x%02X\n", double(v), c, ref);
                enc_ok = false;
            }
        }
        report(dec_ok, "e4m3 decode bits == mg_e4m3_value == reference (256 codes)");
        report(id_ok, "e4m3 encode(decode(c)) == c for c in 0x00..0x7E");
        report(enc_ok, "e4m3 RNE / satfinite == nearest-even reference (%zu values incl. every tie)", vals.size());
    }
}

// =====================================================================================================================
// CPU: host weight quantizer
// =====================================================================================================================
struct WqStats {
    double rel      = 0.0;
    bool   bound_ok = true;
    bool   codes_ok = true;
};
WqStats check_wq(const std::vector<uint16_t>& w, uint32_t n, uint32_t k, float s2, const std::vector<uint8_t>& q,
                 const std::vector<uint8_t>& s) {
    WqStats st;
    double  num = 0.0, den = 0.0;
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t b = 0; b < k / 16u; ++b) {
            const uint32_t code = s[size_t(r) * (k / 16u) + b];
            if (code > 0x7Eu) st.codes_ok = false;
            const double denom = double(e4m3_ref(code)) * double(s2);
            double       amax  = 0.0;
            for (uint32_t j = 0; j < 16u; ++j) amax = std::max(amax, std::fabs(double(bf2f(w[size_t(r) * k + b * 16u + j]))));
            const double bound = std::max(denom, amax - 6.0 * denom) * (1.0 + 1e-6) + 1e-30 + (code == 0u ? amax : 0.0);
            for (uint32_t j = 0; j < 16u; ++j) {
                const size_t   i   = size_t(r) * k + b * 16u + j;
                const uint8_t  by  = q[i / 2u];
                const uint32_t nib = (i & 1u) != 0u ? uint32_t(by >> 4) : uint32_t(by & 15u);
                const double   deq = double(e2m1_ref(nib)) * denom;
                const double   x   = double(bf2f(w[i]));
                if (std::fabs(x - deq) > bound) st.bound_ok = false;
                num += (x - deq) * (x - deq);
                den += x * x;
            }
        }
    }
    st.rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    return st;
}

void test_host_wquant() {
    section("host BF16 -> NVFP4_G16 weight quantizer (a_kp / m_kp at load)");
    const uint32_t N = 96, K = 6656;
    for (int dist = 0; dist < 2; ++dist) {
        std::vector<uint16_t> w(size_t(N) * K);
        for (auto& v : w) {
            const double g = g_rng.normal() * 0.02;
            v              = f2bf(float(dist == 0 ? g : g * std::exp(2.0 * g_rng.normal())));  // Gaussian / heavy tail
        }
        bool        fin = false;
        const float s2  = mg_df_nvfp4_scale2_host(w.data(), w.size(), &fin);
        std::vector<uint8_t> q(size_t(N) * K / 2u), s(size_t(N) * K / 16u), q2(q.size()), s2v(s.size());
        mg_df_quant_bf16_to_nvfp4_host(w.data(), K, s2, q.data(), s.data(), 0, N);
        // Row-split invariance (the loader splits rows over threads).
        mg_df_quant_bf16_to_nvfp4_host(w.data(), K, s2, q2.data(), s2v.data(), 0, 37);
        mg_df_quant_bf16_to_nvfp4_host(w.data(), K, s2, q2.data(), s2v.data(), 37, N - 37);
        const WqStats st = check_wq(w, N, K, s2, q, s);
        report(fin && s2 > 0.0f && std::isfinite(s2), "%s: scale2 %.6g finite", dist == 0 ? "gaussian" : "heavy-tail",
               double(s2));
        report(st.codes_ok, "%s: every block code is a UE4M3-safe E4M3 0x00..0x7E", dist == 0 ? "gaussian" : "heavy-tail");
        report(st.bound_ok, "%s: |w - deq| <= max(denom, amax - 6 denom) per element", dist == 0 ? "gaussian" : "heavy-tail");
        report(st.rel < (dist == 0 ? 0.12 : 0.15), "%s: rel-Frobenius %.4f", dist == 0 ? "gaussian" : "heavy-tail", st.rel);
        report(q == q2 && s == s2v, "%s: row-split quantization bitwise identical", dist == 0 ? "gaussian" : "heavy-tail");
    }
    {
        std::vector<uint16_t> z(32u * 256u, 0u);
        bool                  fin = false;
        const float           s2  = mg_df_nvfp4_scale2_host(z.data(), z.size(), &fin);
        std::vector<uint8_t>  q(z.size() / 2u, 0xAAu), s(z.size() / 16u, 0xAAu);
        mg_df_quant_bf16_to_nvfp4_host(z.data(), 256, s2, q.data(), s.data(), 0, 32);
        report(fin && s2 == 1.0f && std::all_of(q.begin(), q.end(), [](uint8_t b) { return b == 0u; }) &&
                   std::all_of(s.begin(), s.end(), [](uint8_t b) { return b == 0u; }),
               "all-zero tensor: scale2 1, every q / code 0");
        z[77] = 0x7F80u;  // +Inf
        bool fin2 = true;
        (void)mg_df_nvfp4_scale2_host(z.data(), z.size(), &fin2);
        z[77] = 0x7FC1u;  // NaN
        bool fin3 = true;
        (void)mg_df_nvfp4_scale2_host(z.data(), z.size(), &fin3);
        report(!fin2 && !fin3, "non-finite (+Inf / NaN) tensors are detected (loader refuses NVFP4 kp)");
    }
}

// =====================================================================================================================
// CPU: suffix
// =====================================================================================================================
using mg_df_detail::SuffixMultiMatch;

// Brute-force reference of suffix_lookup_multi (independent implementation of the documented contract).
uint32_t multi_ref(const std::vector<int32_t>& h, uint32_t max_k, uint32_t max_matches, size_t window,
                   std::vector<SuffixMultiMatch>* out) {
    out->clear();
    const size_t G = mg_df_detail::kSuffixMinMatch, N = h.size();
    if (max_matches == 0u || N < G + 1u) return 0u;
    const uint32_t kmax = std::clamp<uint32_t>(max_k, 1u, kMgDfSuffixMaxExtK);
    const uint32_t minc = std::min(kmax, mg_df_detail::kSuffixStrongMinCont);
    size_t         lo   = G - 1u;
    if (window != 0u && N > window + G) lo = std::max(lo, N - 1u - window);
    for (size_t e = N - 1u; e-- > lo;) {
        size_t L = 0;
        while (L < mg_df_detail::kSuffixMaxMatch && L <= e && h[e - L] == h[N - 1u - L]) ++L;
        if (L < G) continue;
        const uint32_t n = uint32_t(std::min<size_t>({size_t(kmax), N - 1u - e, L}));
        if (n < minc) continue;
        bool dup = false;
        for (const auto& m : *out) {
            bool same = true;
            for (uint32_t w = 0; w < std::min(n, m.n); ++w) same = same && m.ids[w] == h[e + 1u + w];
            dup = dup || same;
        }
        if (dup) continue;
        SuffixMultiMatch m{};
        m.n         = n;
        m.match_end = uint32_t(e);
        m.match_len = uint32_t(L);
        for (uint32_t w = 0; w < n; ++w) m.ids[w] = h[e + 1u + w];
        out->push_back(m);
        if (out->size() == max_matches) break;
        if (e == lo) break;
    }
    return uint32_t(out->size());
}

void test_suffix() {
    section("extended / multi-match suffix bypass (GPU-free)");
    using mg_df_detail::parse_suffix_max_k;
    report(parse_suffix_max_k(nullptr) == 48u && parse_suffix_max_k("") == 48u && parse_suffix_max_k("x") == 48u &&
               parse_suffix_max_k("-3") == 48u && parse_suffix_max_k("0") == 1u && parse_suffix_max_k("1") == 1u &&
               parse_suffix_max_k("63") == 63u && parse_suffix_max_k("64") == 63u &&
               parse_suffix_max_k("999999999") == 63u && parse_suffix_max_k("1234567890") == 48u &&
               parse_suffix_max_k("17") == 17u,
           "STATOR_MG_SUFFIX_MAX_K: default 48, clamp [1, 63], garbage => default");
    bool eq_ref = true, props = true, ext_ok = true, first_ok = true;
    int  hits = 0, multi_hits = 0;
    for (int it = 0; it < 3000; ++it) {
        const uint32_t      vocab = 2u + g_rng.below(it % 3 == 0 ? 3u : 40u);
        const size_t        N     = 7u + g_rng.below(900);
        std::vector<int32_t> h(N);
        for (auto& t : h) t = int32_t(g_rng.below(vocab));
        // Plant copies of the tail 6-gram (+ random continuations) to create several occurrences.
        const uint32_t plants = g_rng.below(5);
        for (uint32_t p = 0; p < plants && N > 20u; ++p) {
            const size_t at = g_rng.below(uint32_t(N - 13u));
            for (size_t j = 0; j < 6u && at + j < N - 7u; ++j) h[at + j] = h[N - 6u + j];
        }
        const uint32_t max_k = 1u + g_rng.below(70);
        const uint32_t mm    = g_rng.below(6);
        const size_t   win   = (it % 5 == 0) ? 64u : mg_df_detail::kSuffixScanWindow;
        SuffixMultiMatch out[8];
        const uint32_t   n = mg_df_detail::suffix_lookup_multi(std::span<const int32_t>(h), max_k, mm, true, out, win);
        std::vector<SuffixMultiMatch> ref;
        const uint32_t                nr = multi_ref(h, max_k, mm, win, &ref);
        if (n != nr) eq_ref = false;
        for (uint32_t i = 0; i < std::min(n, nr); ++i) {
            if (out[i].n != ref[i].n || out[i].match_end != ref[i].match_end || out[i].match_len != ref[i].match_len ||
                !std::equal(out[i].ids, out[i].ids + out[i].n, ref[i].ids))
                eq_ref = false;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const auto& m = out[i];
            props = props && m.n >= 1u && m.n <= std::min<uint32_t>(std::max(max_k, 1u), 63u) && m.match_len >= 6u &&
                    m.match_end + 1u + m.n <= N - 1u + 1u && (i == 0u || out[i - 1u].match_end > m.match_end);
            for (uint32_t j = 0; j < 6u; ++j) props = props && h[m.match_end - j] == h[N - 1u - j];
            for (uint32_t j = 0; j < i; ++j) {
                bool same = true;
                for (uint32_t w = 0; w < std::min(m.n, out[j].n); ++w) same = same && m.ids[w] == out[j].ids[w];
                props = props && !same;
            }
        }
        if (n > 1u) ++multi_hits;
        // suffix_propose_ext vs suffix_propose.
        const uint32_t   kx = 1u + g_rng.below(63), mk = 1u + g_rng.below(63);
        MgDFlashProposal a{}, b{};
        const bool       ra = mg_df_detail::suffix_propose(std::span<const int32_t>(h), std::min(kx, 15u), 16u, true, &a, win);
        const bool       rb = mg_df_detail::suffix_propose_ext(std::span<const int32_t>(h), kx, mk, 16u, true, &b, win);
        if (ra != rb) ext_ok = false;
        if (ra && rb) {
            ++hits;
            ext_ok = ext_ok && a.k == b.k && std::equal(a.ids, a.ids + a.k, b.ids) && b.from_suffix && a.ext_k == a.k &&
                     std::equal(a.ids, a.ids + a.k, a.ext_ids) && b.ext_k >= b.k && b.ext_k <= 63u &&
                     b.ext_k <= std::max(b.k, std::min(kx, mk)) && std::equal(b.ids, b.ids + b.k, b.ext_ids);
            // ext tokens are a real continuation of an occurrence of the last 6 tokens
            bool found = false;
            for (size_t e = 5; e + 1u < N && !found; ++e) {
                bool m6 = true;
                for (size_t j = 0; j < 6u && m6; ++j) m6 = h[e - j] == h[N - 1u - j];
                if (m6 && e + b.ext_k <= N - 1u && std::equal(b.ext_ids, b.ext_ids + b.ext_k, h.begin() + long(e) + 1))
                    found = true;
            }
            ext_ok = ext_ok && found;
            // the most recent strong multi match (max_k 15) starts like the gated proposal
            SuffixMultiMatch f[1];
            if (mg_df_detail::suffix_lookup_multi(std::span<const int32_t>(h), std::min(kx, 15u), 1u, true, f, win) == 1u)
                first_ok = first_ok && std::equal(a.ids, a.ids + std::min(a.k, f[0].n), f[0].ids);
        } else if (!ra) {
            ext_ok = ext_ok && b.k == 0u && b.ext_k == 0u;
        }
    }
    report(eq_ref, "suffix_lookup_multi == brute-force reference (3000 random histories)");
    report(props, "multi: 6-gram matches, bounds, most-recent-first order, pairwise divergent continuations");
    report(multi_hits > 50, "multi: >= 2 distinct continuations found in %d histories", multi_hits);
    report(ext_ok, "suffix_propose_ext: same gate / k / ids as suffix_propose; ext prefix + bounds + real (%d hits)", hits);
    report(first_ok, "first strong multi match agrees with the gated proposal");
    SuffixMultiMatch o[2];
    const std::vector<int32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6};
    report(mg_df_detail::suffix_lookup_multi(std::span<const int32_t>(h), 48, 2, false, o) == 0u &&
               mg_df_detail::suffix_lookup_multi(std::span<const int32_t>(h), 48, 0, true, o) == 0u &&
               mg_df_detail::suffix_lookup_multi(std::span<const int32_t>(h), 48, 2, true, nullptr) == 0u,
           "multi: disabled / max_matches 0 / null out => 0");

    // Wave G10c: scan-window bound of the DEFAULT arguments (== what MgDFlashDrafter::try_suffix_propose /
    // try_suffix_propose_ext / suffix_candidates pass): the only earlier occurrence of the tail 6-gram ends at
    // e = N - 1 - W (inside the 4096-token window: found) or e = N - 2 - W (one token too old: skipped, the scan stays
    // O(window)); window = 0 (unbounded, explicit) still finds the older one.
    {
        constexpr size_t W = mg_df_detail::kSuffixScanWindow;
        static_assert(W == 4096u, "default scan window");
        const size_t N  = W + 106u;  // N > W + 6 => the window is binding
        bool         wb = true;
        for (size_t back = 1u; back <= 2u; ++back) {
            std::vector<int32_t> hw(N);
            for (size_t i = 0; i < N; ++i) hw[i] = int32_t(1000u + i);  // all distinct: no accidental matches
            const size_t e = N - back - W;
            for (size_t j = 0; j < 6u; ++j) hw[N - 6u + j] = hw[e - 5u + j] = int32_t(1u + j);  // tail 6-gram + copy
            const std::span<const int32_t> sp(hw);
            const bool                     want = back == 1u;
            MgDFlashProposal               p{}, px{};
            SuffixMultiMatch               mm[2];
            const bool     rp = mg_df_detail::suffix_propose(sp, 15u, 16u, true, &p);
            const bool     rx = mg_df_detail::suffix_propose_ext(sp, 48u, 48u, 16u, true, &px);
            const uint32_t nm = mg_df_detail::suffix_lookup_multi(sp, 48u, 2u, true, mm);
            wb = wb && rp == want && rx == want && nm == (want ? 1u : 0u);
            if (want) {
                wb = wb && p.k == 6u && p.ids[0] == hw[e + 1u] && mm[0].match_end == uint32_t(e) && px.ext_k == 6u;
            }
            SuffixMultiMatch mu[2];
            wb = wb && mg_df_detail::suffix_lookup_multi(sp, 48u, 2u, true, mu, 0u) == 1u && mu[0].match_end == uint32_t(e);
        }
        report(wb, "suffix scan window (default %zu): occurrence ending at N - 1 - W found, at N - 2 - W skipped "
                   "(propose / propose_ext / lookup_multi); window 0 finds both",
               W);
    }
}

// =====================================================================================================================
// GPU harness
// =====================================================================================================================
cudaStream_t g_s = nullptr;

template <typename T>
struct DBuf {
    T*     p = nullptr;
    size_t n = 0;
    explicit DBuf(size_t count) : n(count) {
        const size_t bytes = std::max<size_t>(count, 1u) * sizeof(T);
        if (cudaMallocManaged(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) {
            std::printf("cudaMallocManaged(%zu) failed\n", bytes);
            std::exit(1);
        }
        std::memset(static_cast<void*>(p), 0, bytes);
    }
    ~DBuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    DBuf(const DBuf&)            = delete;
    DBuf& operator=(const DBuf&) = delete;
    size_t bytes() const { return n * sizeof(T); }
};

bool sync_ok(const char* what) {
    cudaError_t e = cudaStreamSynchronize(g_s);
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess) {
        report(false, "%s: CUDA error: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}
bool st_ok(const Status& st, const char* what) {
    if (!st.ok()) report(false, "%s: %s", what, st.message.c_str());
    return st.ok();
}
void fill_w(uint8_t* w, uint8_t* sb, uint32_t N, uint32_t K) {
    for (size_t i = 0; i < size_t(N) * K / 2u; ++i) w[i] = uint8_t(g_rng.next() & 0xFFu);
    for (size_t i = 0; i < size_t(N) * K / 16u; ++i) sb[i] = uint8_t(0x28u + g_rng.below(0x28));
}
void fill_x(uint16_t* x, size_t n, double scale) {
    for (size_t i = 0; i < n; ++i) x[i] = f2bf(float(g_rng.normal() * scale));
}
struct W {
    DBuf<uint8_t> w, s;
    MgNvfp4Weight v{};
    W(uint32_t N, uint32_t K, float ss = 0.01f) : w(size_t(N) * K / 2u), s(size_t(N) * K / 16u) {
        fill_w(w.p, s.p, N, K);
        v.w            = w.p;
        v.s_block      = s.p;
        v.scalar_scale = ss;
        v.n            = N;
        v.k            = K;
    }
};
void inject_edge_rows(uint16_t* x, uint32_t rows, uint32_t K) {
    if (rows > 2u) std::fill(x + size_t(1) * K, x + size_t(2) * K, uint16_t(0));                    // zero row
    if (rows > 3u) for (uint32_t k = 0; k < K; ++k) x[size_t(3) * K + k] = f2bf(float(g_rng.normal() * 1e30));
    if (rows > 4u) for (uint32_t k = 0; k < K; ++k) x[size_t(4) * K + k] = uint16_t(g_rng.below(128));  // subnormal
    if (rows > 5u) {
        std::fill(x + size_t(5) * K, x + size_t(6) * K, uint16_t(0));
        x[size_t(5) * K + 7] = f2bf(3.0f);  // single spike
    }
}
bool bits_eq(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }

// ---------------------------------------------------------------------------------------------------------------------
void test_quant(uint32_t rows, uint32_t K, uint32_t T, bool edge, bool nonfinite) {
    DBuf<uint16_t> x(size_t(16) * K);
    fill_x(x.p, size_t(rows) * K, 1.0);
    if (edge) inject_edge_rows(x.p, rows, K);
    if (nonfinite && rows > 6u) x.p[size_t(6) * K + 11] = (rows % 2u) ? 0x7F80u : 0x7FC3u;
    const MgMxf4Layout pl = mg_nvfp4_prefill_mxf4_layout(rows, K, T);
    DBuf<uint8_t>      ps(pl.total), ms(mg_df_mxf4_scratch_bytes(K, T));
    std::memset(ms.p, 0xCD, ms.bytes());
    MgMxf4Rows  pa{};
    MgDfMxf4Act ma{};
    if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, rows, K, T, ps.p, ps.bytes(), &pa), "prefill quant") ||
        !st_ok(mg_df_mxf4_quant(g_s, x.p, rows, K, T, ms.p, ms.bytes(), &ma), "df quant") || !sync_ok("quant"))
        return;
    const MgDfMxf4Layout& l  = ma.layout;
    bool                  ok = ma.rows == rows && l == mg_df_mxf4_layout(K, T);
    for (uint32_t r = 0; r < 16u && ok; ++r) {
        for (uint32_t kt = 0; kt < K / 64u && ok; ++kt) {
            for (uint32_t t = 0; t < T && ok; ++t) {
                const uint8_t* mq = ms.p + mg_df_mxf4_q_offset(l, r, kt, t);
                uint32_t       mw = 0;
                std::memcpy(&mw, ms.p + mg_df_mxf4_s_offset(l, r, kt, t), 4);
                if (r < rows) {
                    uint32_t pw = 0;
                    std::memcpy(&pw, ps.p + mg_mxf4_s_offset(pl, r, kt, t), 4);
                    ok = bits_eq(mq, ps.p + mg_mxf4_q_offset(pl, r, kt, t), 32) && mw == pw;
                } else {
                    static const uint8_t z[32] = {};
                    ok                         = bits_eq(mq, z, 32) && mw == 0u;
                }
            }
        }
        uint32_t mr = 0, pr = 0;
        std::memcpy(&mr, ms.p + mg_df_mxf4_r_offset(l, r), 4);
        if (r < rows) std::memcpy(&pr, ps.p + mg_mxf4_r_offset(pl, r), 4);
        ok = ok && mr == pr;
    }
    report(ok, "quant rows %u K %u T %u%s%s: BITWISE == prefill quantizer (q, scale codes, s_row); padded rows zero", rows,
           K, T, edge ? " +edge" : "", nonfinite ? " +nonfinite" : "");
}

// ---------------------------------------------------------------------------------------------------------------------
double rel_frob(const float* a, const float* ref, size_t n, double* cos_out) {
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0;
    for (size_t i = 0; i < n; ++i) {
        num += (double(a[i]) - ref[i]) * (double(a[i]) - ref[i]);
        den += double(ref[i]) * ref[i];
        dot += double(a[i]) * ref[i];
        na += double(a[i]) * a[i];
    }
    if (cos_out != nullptr) *cos_out = (na > 0.0 && den > 0.0) ? dot / std::sqrt(na * den) : 0.0;
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

void test_linear(uint32_t rows, uint32_t N, uint32_t K, uint32_t T) {
    W              w(N, K);
    DBuf<uint16_t> x(size_t(16) * K);
    fill_x(x.p, size_t(rows) * K, 1.0);
    const MgMxf4Layout pl = mg_nvfp4_prefill_mxf4_layout(rows, K, T);
    DBuf<uint8_t>      ps(pl.total), ms(mg_df_mxf4_scratch_bytes(K, T));
    DBuf<float>        pf(size_t(rows) * N), cf0(size_t(rows) * N), cf1(size_t(rows) * N), cf2(size_t(rows) * N);
    DBuf<float>*       cf[3] = {&cf0, &cf1, &cf2};
    DBuf<uint16_t>     pb(size_t(rows) * N), mb(size_t(rows) * N);
    DBuf<float>        ref(size_t(rows) * N);
    MgMxf4Rows         pa{};
    MgDfMxf4Act        ma{};
    if (!st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, rows, K, T, ps.p, ps.bytes(), &pa), "prefill quant") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, pa, w.v, pf.p, DType::F32), "prefill gemm F32") ||
        !st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, pa, w.v, pb.p, DType::BF16), "prefill gemm BF16") ||
        !st_ok(mg_df_mxf4_quant(g_s, x.p, rows, K, T, ms.p, ms.bytes(), &ma), "df quant"))
        return;
    for (int c = 0; c < 3; ++c)
        if (!st_ok(mg_df_mxf4_linear(g_s, ma, w.v, cf[c]->p, DType::F32, 0, c), "df linear F32")) return;
    if (!st_ok(mg_df_mxf4_linear(g_s, ma, w.v, mb.p, DType::BF16, 0, 0), "df linear BF16") ||
        !st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, w.v, ref.p, DType::F32, rows), "w4a16 ref") || !sync_ok("linear"))
        return;
    const size_t n = size_t(rows) * N;
    report(bits_eq(cf[0]->p, pf.p, n * 4u) && bits_eq(mb.p, pb.p, n * 2u),
           "linear rows %u N %u K %u T %u: cfg 0 BITWISE == mg_nvfp4_prefill_mxf4_gemm (F32 + BF16)", rows, N, K, T);
    bool tol_ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
        double rms = 0.0;
        for (uint32_t c = 0; c < N; ++c) rms += double(cf[0]->p[size_t(r) * N + c]) * cf[0]->p[size_t(r) * N + c];
        rms = std::sqrt(rms / N);
        for (int cc = 1; cc < 3; ++cc)
            for (uint32_t c = 0; c < N; ++c)
                if (std::fabs(double(cf[cc]->p[size_t(r) * N + c]) - cf[0]->p[size_t(r) * N + c]) > 1e-4 * rms + 1e-30)
                    tol_ok = false;
    }
    report(tol_ok, "linear rows %u N %u K %u T %u: cfgs 1 / 2 (K-split) == cfg 0 within 1e-4 rms", rows, N, K, T);
    double       cs  = 0.0;
    const double rel = rel_frob(cf[0]->p, ref.p, n, &cs);
    report(rel <= (T == 1u ? 0.20 : 0.05) && cs >= (T == 1u ? 0.98 : 0.998),
           "linear rows %u N %u K %u T %u: vs W4A16 rel %.4f cos %.5f", rows, N, K, T, rel, cs);
}

void test_qkv(uint32_t rows, uint32_t K, uint32_t T, uint32_t nq, uint32_t nkv) {
    W              wq(nq, K, 0.02f), wk(nkv, K, 0.03f), wv(nkv, K, 0.04f);
    DBuf<uint16_t> x(size_t(16) * K);
    fill_x(x.p, size_t(rows) * K, 1.0);
    DBuf<uint8_t> ms(mg_df_mxf4_scratch_bytes(K, T));
    MgDfMxf4Act   a{};
    if (!st_ok(mg_df_mxf4_quant(g_s, x.p, rows, K, T, ms.p, ms.bytes(), &a), "quant")) return;
    bool ok = true;
    for (int c = 0; c < 3 && ok; ++c) {
        DBuf<uint16_t> q(size_t(rows) * nq), k(size_t(rows) * nkv), v(size_t(rows) * nkv);
        DBuf<uint16_t> q2(q.n), k2(k.n), v2(v.n), k3(k.n), v3(v.n);
        ok = st_ok(mg_df_mxf4_qkv(g_s, a, wq.v, q.p, wk.v, k.p, wv.v, v.p, c), "qkv") &&
             st_ok(mg_df_mxf4_qkv(g_s, a, wq.v, nullptr, wk.v, k3.p, wv.v, v3.p, c), "kv") &&
             st_ok(mg_df_mxf4_linear(g_s, a, wq.v, q2.p, DType::BF16, 0, c), "lq") &&
             st_ok(mg_df_mxf4_linear(g_s, a, wk.v, k2.p, DType::BF16, 0, c), "lk") &&
             st_ok(mg_df_mxf4_linear(g_s, a, wv.v, v2.p, DType::BF16, 0, c), "lv") && sync_ok("qkv");
        ok = ok && bits_eq(q.p, q2.p, q.bytes()) && bits_eq(k.p, k2.p, k.bytes()) && bits_eq(v.p, v2.p, v.bytes()) &&
             bits_eq(k3.p, k2.p, k.bytes()) && bits_eq(v3.p, v2.p, v.bytes());
    }
    report(ok, "qkv rows %u K %u T %u [%u | %u | %u]: BITWISE == per-segment linear (cfg 0 / 1 / 2, Q|K|V and K|V)", rows,
           K, T, nq, nkv, nkv);
}

void test_swiglu(uint32_t rows, uint32_t N, uint32_t K, uint32_t T) {
    W              wg(N, K, 0.01f), wu(N, K, 0.012f);
    DBuf<uint16_t> x(size_t(16) * K);
    fill_x(x.p, size_t(rows) * K, 1.0);
    DBuf<uint8_t> ms(mg_df_mxf4_scratch_bytes(K, T));
    MgDfMxf4Act   a{};
    if (!st_ok(mg_df_mxf4_quant(g_s, x.p, rows, K, T, ms.p, ms.bytes(), &a), "quant")) return;
    bool ok = true;
    for (int c = 0; c < 3 && ok; ++c) {
        DBuf<uint16_t> o(size_t(rows) * N), g(o.n), u(o.n), r(o.n);
        ok = st_ok(mg_df_mxf4_gate_up_swiglu(g_s, a, wg.v, wu.v, o.p, c), "swiglu") &&
             st_ok(mg_df_mxf4_linear(g_s, a, wg.v, g.p, DType::BF16, 0, c), "lg") &&
             st_ok(mg_df_mxf4_linear(g_s, a, wu.v, u.p, DType::BF16, 0, c), "lu") &&
             st_ok(mg_swiglu_exact(g_s, g.p, u.p, r.p, rows, N), "swiglu exact") && sync_ok("swiglu");
        ok = ok && bits_eq(o.p, r.p, o.bytes());
    }
    report(ok,
           "gate_up_swiglu rows %u N %u K %u T %u: BITWISE == linear(gate) + linear(up) + mg_swiglu_exact (cfg 0 / 1 / 2)",
           rows, N, K, T);
    DBuf<uint16_t> o(size_t(rows) * N), r(o.n);
    if (!st_ok(mg_df_mxf4_gate_up_swiglu(g_s, a, wg.v, wu.v, o.p), "swiglu auto") ||
        !st_ok(mg_df_gate_up_swiglu_w4a16_mma(g_s, x.p, wg.v, wu.v, r.p, rows), "w4a16 swiglu") || !sync_ok("swiglu ref"))
        return;
    std::vector<float> of(o.n), rf(o.n);
    for (size_t i = 0; i < o.n; ++i) {
        of[i] = bf2f(o.p[i]);
        rf[i] = bf2f(r.p[i]);
    }
    double       cs  = 0.0;
    const double rel = rel_frob(of.data(), rf.data(), o.n, &cs);
    report(cs >= (T == 1u ? 0.97 : 0.995), "gate_up_swiglu rows %u N %u T %u: vs W4A16 fused rel %.4f cos %.5f", rows, N, T,
           rel, cs);
}

// ties: 0 none, 1 planted identical weight rows (exact logit ties, smaller id first), 2 EVERY weight row identical
// (every logit of a row ties: the per-warp key-only fast-reject threshold must keep exactly the 16 smallest ids).
void test_head(uint32_t rows, uint32_t N, uint32_t T, int32_t off, int ties, bool inf_row) {
    const uint32_t K = 1024;
    W              w(N, K, 0.05f);
    if (ties == 1) {
        for (uint32_t j = 0; j + 9u < N; j += 997u) {
            std::memcpy(w.w.p + size_t(j + 9u) * K / 2u, w.w.p + size_t(j) * K / 2u, K / 2u);
            std::memcpy(w.s.p + size_t(j + 9u) * K / 16u, w.s.p + size_t(j) * K / 16u, K / 16u);
        }
    } else if (ties == 2) {
        for (uint32_t j = 1; j < N; ++j) {
            std::memcpy(w.w.p + size_t(j) * K / 2u, w.w.p, K / 2u);
            std::memcpy(w.s.p + size_t(j) * K / 16u, w.s.p, K / 16u);
        }
    }
    DBuf<uint16_t> x(size_t(16) * K);
    fill_x(x.p, size_t(rows) * K, 1.0);
    if (inf_row && rows > 2u) x.p[size_t(2) * K + 5] = 0x7F80u;
    DBuf<uint8_t> ms(mg_df_mxf4_scratch_bytes(K, T)), scr(mg_df_lm_head_top16_scratch_bytes(rows)),
        scr2(mg_df_top16_scratch_bytes(rows));
    DBuf<float>   logits(size_t(rows) * N);
    DBuf<int32_t> ids(size_t(rows) * 16u), rids(ids.n);
    DBuf<float>   vals(ids.n), rvals(ids.n);
    MgDfMxf4Act   a{};
    if (!st_ok(mg_df_mxf4_quant(g_s, x.p, rows, K, T, ms.p, ms.bytes(), &a), "quant") ||
        !st_ok(mg_df_mxf4_lm_head_top16(g_s, a, w.v, off, scr.p, scr.bytes(), ids.p, vals.p), "head") ||
        !st_ok(mg_df_mxf4_linear(g_s, a, w.v, logits.p, DType::F32, 0, 0), "logits") ||
        !st_ok(mg_df_top16_exact(g_s, logits.p, rows, N, N, off, scr2.p, scr2.bytes(), rids.p, rvals.p), "top16") ||
        !sync_ok("head"))
        return;
    report(bits_eq(ids.p, rids.p, ids.bytes()) && bits_eq(vals.p, rvals.p, vals.bytes()),
           "head rows %u N %u T %u off %d%s%s (G %u): BITWISE == linear(F32) + mg_df_top16_exact", rows, N, T, off,
           ties == 1 ? " +ties" : (ties == 2 ? " +all-tied" : ""), inf_row ? " +Inf row" : "", mg_df_mxf4_head_ctas(N));
}

void test_head_vs_w4a16(uint32_t N, uint32_t K, uint32_t T) {
    const uint32_t rows = 15;
    W              w(N, K, 0.05f);
    DBuf<uint16_t> x(size_t(16) * K);
    fill_x(x.p, size_t(rows) * K, 1.0);
    DBuf<uint8_t> ms(mg_df_mxf4_scratch_bytes(K, T)), scr(mg_df_lm_head_top16_scratch_bytes(rows));
    DBuf<int32_t> ids(size_t(rows) * 16u), rids(ids.n);
    DBuf<float>   vals(ids.n), rvals(ids.n);
    MgDfMxf4Act   a{};
    if (!st_ok(mg_df_mxf4_quant(g_s, x.p, rows, K, T, ms.p, ms.bytes(), &a), "quant") ||
        !st_ok(mg_df_mxf4_lm_head_top16(g_s, a, w.v, 0, scr.p, scr.bytes(), ids.p, vals.p), "head") ||
        !st_ok(mg_df_lm_head_top16_mma(g_s, x.p, w.v, rows, 0, scr.p, scr.bytes(), rids.p, rvals.p), "w4a16 head") ||
        !sync_ok("head ref"))
        return;
    uint32_t top1 = 0, overlap = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        top1 += ids.p[r * 16u] == rids.p[r * 16u] ? 1u : 0u;
        for (uint32_t i = 0; i < 16u; ++i)
            for (uint32_t j = 0; j < 16u; ++j) overlap += ids.p[r * 16u + i] == rids.p[r * 16u + j] ? 1u : 0u;
    }
    const double ov = double(overlap) / (16.0 * rows);
    report(ov >= (T == 1u ? 0.35 : 0.6), "head N %u K %u T %u vs W4A16 fused head: top-1 %u / %u, top-16 overlap %.3f", N,
           K, T, top1, rows, ov);
}

void test_wquant_device() {
    const uint32_t N = 96, K = 6656;
    DBuf<uint16_t> w(size_t(N) * K);
    for (size_t i = 0; i < w.n; ++i) w.p[i] = f2bf(float(g_rng.normal() * 0.02 * std::exp(g_rng.normal())));
    bool        fin = false;
    const float s2  = mg_df_nvfp4_scale2_host(w.p, w.n, &fin);
    DBuf<uint8_t>        q(size_t(N) * K / 2u), s(size_t(N) * K / 16u);
    std::vector<uint8_t> hq(q.n), hs(s.n);
    mg_df_quant_bf16_to_nvfp4_host(w.p, K, s2, hq.data(), hs.data(), 0, N);
    if (!st_ok(mg_df_quant_bf16_to_nvfp4(g_s, w.p, N, K, s2, q.p, s.p), "device wquant") || !sync_ok("wquant")) return;
    report(bits_eq(q.p, hq.data(), q.n) && bits_eq(s.p, hs.data(), s.n), "device weight quantizer BITWISE == host (%ux%u)",
           N, K);
}

void test_guards() {
    const uint32_t K = 256;
    W              w(64, K);
    DBuf<uint16_t> x(16u * K), out(16u * 64u);
    DBuf<uint8_t>  ms(mg_df_mxf4_scratch_bytes(K, 2));
    MgDfMxf4Act    a{};
    fill_x(x.p, x.n, 1.0);
    bool ok = mg_df_mxf4_quant(g_s, x.p, 0, K, 1, ms.p, ms.bytes(), &a).code == ErrorCode::InvalidArgument &&
              mg_df_mxf4_quant(g_s, x.p, 17, K, 1, ms.p, ms.bytes(), &a).code == ErrorCode::InvalidArgument &&
              mg_df_mxf4_quant(g_s, x.p, 4, K, 3, ms.p, ms.bytes(), &a).code == ErrorCode::InvalidArgument &&
              mg_df_mxf4_quant(g_s, x.p, 4, 192, 1, ms.p, ms.bytes(), &a).code == ErrorCode::Unsupported &&
              mg_df_mxf4_quant(g_s, x.p, 4, K, 2, ms.p, 64, &a).code == ErrorCode::InvalidArgument &&
              mg_df_mxf4_quant(g_s, x.p + 1, 4, K, 1, ms.p, ms.bytes(), &a).code == ErrorCode::Unsupported &&
              mg_df_mxf4_quant(g_s, x.p, 4, K, 1, ms.p + 8, ms.bytes() - 8, &a).code == ErrorCode::InvalidArgument;
    report(ok, "quant guards (rows 0 / 17, terms 3, k %% 256, small / misaligned scratch, misaligned x)");
    if (!st_ok(mg_df_mxf4_quant(g_s, x.p, 4, K, 1, ms.p, ms.bytes(), &a), "guard quant") || !sync_ok("guard quant")) return;
    std::fill(out.p, out.p + out.n, uint16_t(0xBEEF));
    MgNvfp4Weight wb = w.v;
    wb.w             = w.w.p + 8;  // misaligned
    MgNvfp4Weight wk = w.v;
    wk.k             = 512;  // k mismatch
    MgDfMxf4Act   ab = a;
    ab.rows          = 0;
    MgDfMxf4Act   al = a;
    al.layout.q_row += 16u;
    ok = mg_df_mxf4_linear(g_s, a, wb, out.p, DType::BF16).code == ErrorCode::Unsupported &&
         mg_df_mxf4_linear(g_s, a, wk, out.p, DType::BF16).code == ErrorCode::InvalidArgument &&
         mg_df_mxf4_linear(g_s, ab, w.v, out.p, DType::BF16).code == ErrorCode::InvalidArgument &&
         mg_df_mxf4_linear(g_s, al, w.v, out.p, DType::BF16).code == ErrorCode::InvalidArgument &&
         mg_df_mxf4_linear(g_s, a, w.v, out.p, DType::BF16, 32).code == ErrorCode::InvalidArgument &&
         mg_df_mxf4_linear(g_s, a, w.v, out.p, DType::BF16, 0, 3).code == ErrorCode::InvalidArgument &&
         mg_df_mxf4_linear(g_s, a, w.v, out.p, DType::F16).code == ErrorCode::Unsupported &&
         mg_df_mxf4_gate_up_swiglu(g_s, a, w.v, wk, out.p).code == ErrorCode::InvalidArgument &&
         mg_df_mxf4_lm_head_top16(g_s, a, w.v, -1, ms.p, ms.bytes(), nullptr, nullptr).code == ErrorCode::InvalidArgument &&
         mg_df_quant_bf16_to_nvfp4(g_s, x.p, 4, 24, 1.0f, ms.p, ms.p).code == ErrorCode::InvalidArgument &&
         mg_df_quant_bf16_to_nvfp4(g_s, x.p, 4, K, -1.0f, ms.p, ms.p).code == ErrorCode::InvalidArgument;
    const bool untouched = sync_ok("guards") && std::all_of(out.p, out.p + out.n, [](uint16_t v) { return v == 0xBEEF; });
    report(ok && untouched, "launcher guards: misaligned / mismatched / bad cfg / dtype rejected, nothing written");
}

void test_quant_1pass_vs_wide() {
    section("Wave G11: 1-pass mg_df_mxf4_quant (kBPT 1/2/3) vs 2-pass wide (0-bit)");
    bool     all_ok = true;
    uint32_t cases  = 0u;
    for (uint32_t T = 1u; T <= 2u; ++T) {
        for (uint32_t K : {256u, 2048u, 4096u, 6656u, 8192u, 9984u, 12288u, 16640u}) {
            for (uint32_t rows : {1u, 7u, 15u, 16u}) {
                DBuf<uint16_t> x(size_t(16) * K);
                fill_x(x.p, size_t(rows) * K, 1.2);
                inject_edge_rows(x.p, rows, K);
                if (rows > 6u) x.p[size_t(6) * K + 13u] = (rows % 2u) ? 0x7F80u : 0x7FC3u;
                const uint64_t sb = mg_df_mxf4_scratch_bytes(K, T);
                DBuf<uint8_t>  sr(sb), sw(sb);
                std::memset(sr.p, 0xCD, sb);
                std::memset(sw.p, 0xCD, sb);
                MgDfMxf4Act ar{}, aw{};
                if (!st_ok(mg_df_mxf4_quant(g_s, x.p, rows, K, T, sr.p, sb, &ar), "1-pass quant") ||
                    !st_ok(mg_df_mxf4_quant_wide_for_test(g_s, x.p, rows, K, T, sw.p, sb, &aw), "wide quant") ||
                    !sync_ok("1-pass vs wide"))
                    return;
                all_ok = all_ok && ar.layout == aw.layout && ar.rows == aw.rows && bits_eq(sr.p, sw.p, sb);
                ++cases;
            }
        }
    }
    report(all_ok, "1-pass vs 2-pass wide quantizer (%u cases, K 256..16640, rows 1..16, T 1/2, edge/nonfinite): 0-bit ==",
           cases);
}

void test_conv0_mxf4_quant() {
    section("Wave G11: fused mg_df_dyn_conv_side0_mxf4_quant vs unfused dyn_conv(side=0) + mg_df_mxf4_quant");
    bool     all_ok = true;
    uint32_t cases  = 0u;
    for (uint32_t T = 1u; T <= 2u; ++T) {
        for (uint32_t H : {256u, 2048u, 6656u, 8192u}) {
            for (uint32_t ck : {1u, 2u}) {
                for (uint32_t cg : {8u, 16u, 32u, 64u}) {
                    if (H % cg != 0u) continue;
                    const uint32_t rows = (cases % 3u == 0u) ? 16u : (cases % 3u == 1u ? 7u : 1u);
                    const uint32_t G    = H / cg;
                    const uint32_t kp_n = 2u * ck * G;
                    DBuf<uint16_t> x(size_t(rows) * H), kp(size_t(rows) * kp_n), base(size_t(2u * ck) * H),
                        tmp(size_t(rows) * H);
                    fill_x(x.p, x.n, 1.2);
                    inject_edge_rows(x.p, rows, H);
                    if (rows > 6u) x.p[size_t(6) * H + 19u] = (T == 1u) ? 0x7F80u : 0x7FC3u;
                    fill_x(kp.p, kp.n, 0.3);
                    fill_x(base.p, base.n, 0.5);
                    const uint64_t sb = mg_df_mxf4_scratch_bytes(H, T);
                    DBuf<uint8_t>  s_ref(sb), s_fu(sb);
                    std::memset(s_ref.p, 0xCD, sb);
                    std::memset(s_fu.p, 0xCD, sb);
                    MgDfMxf4Act ar{}, af{};
                    if (!st_ok(mg_df_dyn_conv_exact(g_s, x.p, DType::BF16, kp.p, base.p, tmp.p, nullptr, rows, H, ck, cg,
                                                    0u),
                               "unfused conv0") ||
                        !st_ok(mg_df_mxf4_quant(g_s, tmp.p, rows, H, T, s_ref.p, sb, &ar), "unfused quant") ||
                        !st_ok(mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, rows, H, ck, cg, T, s_fu.p, sb,
                                                               &af),
                               "fused conv0+quant") ||
                        !sync_ok("conv0+quant"))
                        return;
                    all_ok = all_ok && ar.layout == af.layout && ar.rows == af.rows && bits_eq(s_ref.p, s_fu.p, sb);
                    ++cases;
                }
            }
        }
    }
    report(all_ok,
           "mg_df_dyn_conv_side0_mxf4_quant (%u cases, H {256,2048,6656,8192}, ck {1,2}, cg {8,16,32,64}, T {1,2}): "
           "0-bit == unfused",
           cases);
    // Guards (nothing written to scratch on rejection).
    constexpr uint32_t H = 256u, ck = 2u, cg = 16u, G = H / cg;
    DBuf<uint16_t>     x(16u * H + 16u), kp(16u * 2u * ck * G), base(2u * ck * H + 16u);
    const uint64_t     sb = mg_df_mxf4_scratch_bytes(H, 2u);
    DBuf<uint8_t>      scr(sb + 32u);
    std::memset(scr.p, 0xA5, scr.bytes());
    MgDfMxf4Act a{};
    const bool  gok =
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 0u, H, ck, cg, 1u, scr.p, sb, &a).code ==
            ErrorCode::InvalidArgument &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 17u, H, ck, cg, 1u, scr.p, sb, &a).code ==
            ErrorCode::InvalidArgument &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, H, ck, cg, 3u, scr.p, sb, &a).code ==
            ErrorCode::InvalidArgument &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, H, 3u, cg, 1u, scr.p, sb, &a).code ==
            ErrorCode::Unsupported &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, 192u, ck, cg, 1u, scr.p, sb, &a).code ==
            ErrorCode::Unsupported &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, kMgDfMxf4ConvMaxH + 256u, ck, cg, 1u, scr.p, sb, &a)
                .code == ErrorCode::Unsupported &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, H, ck, 0u, 1u, scr.p, sb, &a).code ==
            ErrorCode::InvalidArgument &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, H, ck, 12u, 1u, scr.p, sb, &a).code ==
            ErrorCode::InvalidArgument &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p + 1, kp.p, base.p, 4u, H, ck, cg, 1u, scr.p, sb, &a).code ==
            ErrorCode::Unsupported &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p + 1, 4u, H, ck, cg, 1u, scr.p, sb, &a).code ==
            ErrorCode::Unsupported &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, H, ck, cg, 2u, scr.p, 64u, &a).code ==
            ErrorCode::InvalidArgument &&
        mg_df_dyn_conv_side0_mxf4_quant(g_s, x.p, kp.p, base.p, 4u, H, ck, cg, 1u, scr.p + 8, sb, &a).code ==
            ErrorCode::InvalidArgument &&
        sync_ok("conv0 guards") &&
        std::all_of(scr.p, scr.p + scr.n, [](uint8_t b) { return b == 0xA5u; });
    report(gok, "mg_df_dyn_conv_side0_mxf4_quant guards: invalid/unsupported args rejected, scratch untouched");
}

void test_attrs() {
    // Tiling / launch-bounds arithmetic (Wave G2c warp rings; == the .cu static_asserts): n8 body 4 x 4 x 1152 B ->
    // 5 CTAs / SM, n8 pair (SwiGLU) 4 x 3 x 2304 B -> 3, head 4 x (4 x 2304 + 2 x 1088) B -> 2 (all 96 CTAs resident).
    const uint32_t sb = mg_df_mxf4_gemm_smem_bytes(false), sp = mg_df_mxf4_gemm_smem_bytes(true);
    const uint32_t sh = mg_df_mxf4_head_smem_bytes();
    const uint32_t mb = mg_df_mxf4_min_ctas_for_smem(sb), mp = mg_df_mxf4_min_ctas_for_smem(sp);
    const uint32_t mh = mg_df_mxf4_min_ctas_for_smem(sh);
    report(sb == 18432u && mb == 5u && sp == 27648u && mp == 3u && sh == 45568u && mh == 2u &&
               sh <= kMgDfMxf4StaticSmemMax && mh * 48u >= kMgDfMxf4HeadCtas,
           "tile audit: body %u B -> %u CTAs/SM, SwiGLU %u B -> %u, head %u B -> %u (x 48 SMs >= %u CTAs)", sb, mb, sp,
           mp, sh, mh, kMgDfMxf4HeadCtas);
    // LOCAL 0 also proves every __launch_bounds__ register cap (<= 65536 / (128 x min CTAs)) is met without spills.
    uint32_t lb = 99, regs = 0, nk = 0;
    if (!st_ok(mg_df_mxf4_kernel_attrs_for_test(&lb, &regs, &nk), "attrs")) return;
    report(lb == 0u && nk == kMgDfMxf4NumKernels && regs > 0u && regs <= 255u,
           "resource audit: %u kernels, max localSizeBytes %u (STACK:0 LOCAL:0, launch bounds met), max regs %u", nk, lb,
           regs);
}

// Wave G3c auto tile config: cfg 2 (BN 8, 4-way K split) iff the cfg 0 grid ceil(n / 32) gives every SM >= 2 CTAs,
// else cfg 0 — GB10 sweep: kp (1664) cfg 0; q|k|v, o_proj, gate/up/SwiGLU, down cfg 2. Wave G10c: the same rule for
// T = 2 (bt2 body / ht2 head / fc + K|V ingest), which previously fell back to the inverted makespan model.
void test_auto_cfg() {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || sms <= 0) {
        report(false, "auto cfg: cudaDevAttrMultiProcessorCount failed");
        return;
    }
    for (uint32_t T = 1u; T <= 2u; ++T) {
        bool rule = true;
        for (uint32_t n : {1u, 8u, 1664u, 2048u, 3000u, 3072u, 4096u, 6144u, 6656u, 9984u, 19968u, 101024u}) {
            const bool ge2 = (n + 31u) / 32u >= 2u * uint32_t(sms);
            for (uint32_t k : {256u, 2048u, 6656u, 9984u, 16640u, 33280u}) {
                for (bool paired : {false, true}) {
                    const uint32_t want = !ge2 ? 0u
                                               : ((T == 2u && !paired && (n <= 3072u || k <= 2048u)) ? 1u : 2u);
                    rule = rule && mg_df_mxf4_auto_cfg(n, k, T, paired) == want;
                }
            }
        }
        report(rule, "auto cfg T%u: Wave G13 rule (%d SMs, linear and paired, any k)", T, sms);
    }
    if (sms == 48) {  // GB10: the measured shapes (TP = 1 bench / TP = 2 live)
        const bool gb10 = mg_df_mxf4_auto_cfg(1664u, 6656u, 1u, false) == 0u &&   // kp x2
                          mg_df_mxf4_auto_cfg(6144u, 6656u, 1u, false) == 2u &&   // q|k|v TP 1
                          mg_df_mxf4_auto_cfg(3072u, 6656u, 1u, false) == 2u &&   // q|k|v TP 2 (boundary)
                          mg_df_mxf4_auto_cfg(6656u, 4096u, 1u, false) == 2u &&   // o_proj
                          mg_df_mxf4_auto_cfg(19968u, 6656u, 1u, true) == 2u &&   // gate/up/SwiGLU TP 1
                          mg_df_mxf4_auto_cfg(9984u, 6656u, 1u, true) == 2u &&    // gate/up/SwiGLU TP 2
                          mg_df_mxf4_auto_cfg(6656u, 19968u, 1u, false) == 2u;    // down
        report(gb10, "auto cfg GB10 T1: kp cfg 0; q|k|v / o_proj / gate-up-SwiGLU / down cfg 2");
        // Wave G13 #20751: TP = 2 live shapes at T = 2 (bt2 body + fc ingest).
        const bool gb10_t2 = mg_df_mxf4_auto_cfg(1664u, 6656u, 2u, false) == 0u &&   // kp x2
                             mg_df_mxf4_auto_cfg(3072u, 6656u, 2u, false) == 1u &&   // q|k|v (cfg 1 +5.7%)
                             mg_df_mxf4_auto_cfg(6656u, 2048u, 2u, false) == 1u &&   // o_proj (cfg 1 +3.3%)
                             mg_df_mxf4_auto_cfg(9984u, 6656u, 2u, true) == 2u &&    // gate/up/SwiGLU
                             mg_df_mxf4_auto_cfg(6656u, 9984u, 2u, false) == 2u &&   // down
                             mg_df_mxf4_auto_cfg(6656u, 16640u, 2u, false) == 2u;    // fc (ingest)
        report(gb10_t2, "auto cfg GB10 T2 (TP = 2): kp cfg 0; q|k|v / o_proj cfg 1; gate-up-SwiGLU / down / fc cfg 2");
    }
}

// =====================================================================================================================
// Micro-benchmark (GB10): full 5-layer drafter projection chain at R = 16 (CUDA-graph replay)
// =====================================================================================================================
template <typename T>
struct GBuf {
    T*     p = nullptr;
    size_t n = 0;
    bool   ok = false;
    explicit GBuf(size_t count) : n(count) { ok = cudaMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(n, 1u) * sizeof(T)) == cudaSuccess; }
    ~GBuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    GBuf(const GBuf&)            = delete;
    GBuf& operator=(const GBuf&) = delete;
};
// Device-side random fill (bytes) without a host staging copy of the whole tensor.
void dev_fill(void* p, size_t bytes, uint8_t lo, uint8_t span) {
    std::vector<uint8_t> h(std::min<size_t>(bytes, size_t(64) << 20));
    for (auto& b : h) b = uint8_t(lo + (span != 0u ? g_rng.below(span) : uint32_t(g_rng.next() & 0xFFu)));
    for (size_t o = 0; o < bytes; o += h.size())
        (void)cudaMemcpy(static_cast<uint8_t*>(p) + o, h.data(), std::min(h.size(), bytes - o), cudaMemcpyHostToDevice);
}
struct BW {
    GBuf<uint8_t> w, s;
    MgNvfp4Weight v{};
    BW(uint32_t N, uint32_t K) : w(size_t(N) * K / 2u), s(size_t(N) * K / 16u) {
        if (!w.ok || !s.ok) return;
        dev_fill(w.p, w.n, 0, 0);
        dev_fill(s.p, s.n, 0x30, 0x10);
        v = MgNvfp4Weight{w.p, s.p, 0.001f, N, K};
    }
    bool ok() const { return w.ok && s.ok; }
};

float time_graph(const std::function<Status(cudaStream_t)>& body, int iters) {
    cudaGraph_t     g  = nullptr;
    cudaGraphExec_t ge = nullptr;
    if (!body(g_s).ok() || cudaStreamSynchronize(g_s) != cudaSuccess) return -1.0f;  // warm-up (eager)
    if (cudaStreamBeginCapture(g_s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return -1.0f;
    const Status st = body(g_s);
    if (cudaStreamEndCapture(g_s, &g) != cudaSuccess || !st.ok()) return -1.0f;
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) return -1.0f;
    for (int i = 0; i < 3; ++i) (void)cudaGraphLaunch(ge, g_s);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, g_s);
    for (int i = 0; i < iters; ++i) (void)cudaGraphLaunch(ge, g_s);
    cudaEventRecord(b, g_s);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1000.0f / float(iters);
}

void bench(bool head_full) {
    section("GB10 micro-benchmark: 5-layer drafter projections, R = 16 (TP = 1 shapes, graph replay)");
    constexpr uint32_t L = 5, R = 16, H = 6656, QD = 4096, KVD = 1024, I = 19968, KP = 1664;
    struct Layer {
        BW  q{QD, H}, k{KVD, H}, v{KVD, H}, o{H, QD}, g{I, H}, u{I, H}, d{H, I}, akq{KP, H}, mkq{KP, H};
        GBuf<uint16_t> akb{size_t(KP) * H}, mkb{size_t(KP) * H};
    };
    std::vector<std::unique_ptr<Layer>> ls;
    bool                                have = true;
    for (uint32_t l = 0; l < L && have; ++l) {
        ls.push_back(std::make_unique<Layer>());
        const Layer& y = *ls.back();
        have = y.q.ok() && y.k.ok() && y.v.ok() && y.o.ok() && y.g.ok() && y.u.ok() && y.d.ok() && y.akq.ok() &&
               y.mkq.ok() && y.akb.ok && y.mkb.ok;
        if (have) {
            dev_fill(y.akb.p, y.akb.n * 2u, 0, 0);
            dev_fill(y.mkb.p, y.mkb.n * 2u, 0, 0);
        }
    }
    GBuf<uint16_t> xn(size_t(R) * H), xc(size_t(R) * H), xa(size_t(R) * QD), xg(size_t(R) * I), kp(size_t(R) * KP),
        q(size_t(R) * QD), k(size_t(R) * KVD), v(size_t(R) * KVD), o(size_t(R) * H), g(size_t(R) * I), u(size_t(R) * I);
    GBuf<uint8_t> scr(mg_df_mxf4_scratch_bytes(I, 2));
    have = have && xn.ok && xc.ok && xa.ok && xg.ok && kp.ok && q.ok && k.ok && v.ok && o.ok && g.ok && u.ok && scr.ok;
    if (!have) {
        std::printf("  SKIP: could not allocate the ~1.6 GB benchmark buffers\n");
        return;
    }
    {
        std::vector<uint16_t> hx(size_t(R) * I);
        for (auto& e : hx) e = f2bf(float(g_rng.normal()));
        (void)cudaMemcpy(xn.p, hx.data(), size_t(R) * H * 2u, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(xc.p, hx.data(), size_t(R) * H * 2u, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(xa.p, hx.data(), size_t(R) * QD * 2u, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(xg.p, hx.data(), size_t(R) * I * 2u, cudaMemcpyHostToDevice);
    }
    auto mq = [&](cudaStream_t s, const uint16_t* x, uint32_t kk, uint32_t T, MgDfMxf4Act* a) {
        return mg_df_mxf4_quant(s, x, R, kk, T, scr.p, mg_df_mxf4_scratch_bytes(I, 2), a);
    };
#define BT(e)                         \
    do {                              \
        Status _s = (e);              \
        if (!_s.ok()) return _s;      \
    } while (0)
    // mode: 0 = W4A16 (fused qkv, unfused gate/up + swiglu), 1 = W4A4 T1, 2 = W4A4 T2; kp: 0 BF16 MMA, 1 NVFP4
    auto chain = [&](int mode, int kpm, int only, int fc = -1) {
        return [&, mode, kpm, only, fc](cudaStream_t s) -> Status {
            const uint32_t T = mode == 2 ? 2u : 1u;
            for (uint32_t l = 0; l < L; ++l) {
                const Layer& y = *ls[l];
                for (int side = 0; side < 2; ++side) {  // a_kp, m_kp
                    if (only >= 0 && only != 0) break;
                    const MgNvfp4Weight& kw = side == 0 ? y.akq.v : y.mkq.v;
                    const uint16_t*      kb = side == 0 ? y.akb.p : y.mkb.p;
                    if (kpm == 0) {
                        BT(mg_dfm_linear_bf16_mma(s, xn.p, kb, kp.p, DType::BF16, R, KP, H));
                    } else if (mode == 0) {
                        BT(mg_nvfp4_gemv_or_mma(s, xn.p, kw, kp.p, DType::BF16, R, true));
                    } else {
                        MgDfMxf4Act a{};
                        BT(mq(s, xn.p, H, T, &a));
                        BT(mg_df_mxf4_linear(s, a, kw, kp.p, DType::BF16, 0, fc));
                    }
                }
                if (only < 0 || only == 1) {  // q|k|v
                    if (mode == 0) {
                        BT(mg_df_qkv_w4a16_mma(s, xc.p, y.q.v, q.p, y.k.v, k.p, y.v.v, v.p, R));
                    } else {
                        MgDfMxf4Act a{};
                        BT(mq(s, xc.p, H, T, &a));
                        BT(mg_df_mxf4_qkv(s, a, y.q.v, q.p, y.k.v, k.p, y.v.v, v.p, fc));
                    }
                }
                if (only < 0 || only == 2) {  // o_proj
                    if (mode == 0) {
                        BT(mg_nvfp4_gemv_or_mma(s, xa.p, y.o.v, o.p, DType::BF16, R, true));
                    } else {
                        MgDfMxf4Act a{};
                        BT(mq(s, xa.p, QD, T, &a));
                        BT(mg_df_mxf4_linear(s, a, y.o.v, o.p, DType::BF16, 0, fc));
                    }
                }
                if (only < 0 || only == 3) {  // gate / up / SwiGLU
                    if (mode == 0) {
                        BT(mg_nvfp4_gemv_or_mma(s, xc.p, y.g.v, g.p, DType::BF16, R, true));
                        BT(mg_nvfp4_gemv_or_mma(s, xc.p, y.u.v, u.p, DType::BF16, R, true));
                        BT(mg_swiglu_exact(s, g.p, u.p, g.p, R, I));
                    } else {
                        MgDfMxf4Act a{};
                        BT(mq(s, xc.p, H, T, &a));
                        BT(mg_df_mxf4_gate_up_swiglu(s, a, y.g.v, y.u.v, g.p, fc));
                    }
                }
                if (only < 0 || only == 4) {  // down
                    if (mode == 0) {
                        BT(mg_nvfp4_gemv_or_mma(s, xg.p, y.d.v, o.p, DType::BF16, R, true));
                    } else {
                        MgDfMxf4Act a{};
                        BT(mq(s, xg.p, I, T, &a));
                        BT(mg_df_mxf4_linear(s, a, y.d.v, o.p, DType::BF16, 0, fc));
                    }
                }
            }
            return Status::Ok();
        };
    };
    const char* names[5] = {"kp x2", "q|k|v", "o_proj", "gate/up/swiglu", "down"};
    // Weight bytes streamed per op over the 5 layers (NVFP4: k / 2 E2M1 + k / 16 scale bytes per row; BF16 kp: 2 B).
    constexpr double kNv = 0.5 + 1.0 / 16.0;
    auto op_bytes = [&](int op, int kpm) -> double {
        const double h = H;
        double       b = 0.0;
        switch (op) {
            case 0: b = 2.0 * KP * h * (kpm == 0 ? 2.0 : kNv); break;
            case 1: b = double(QD + 2u * KVD) * h * kNv; break;
            case 2: b = h * QD * kNv; break;
            case 3: b = 2.0 * double(I) * h * kNv; break;
            default: b = h * double(I) * kNv; break;
        }
        return b * L;
    };
    auto gbs = [](double bytes, float us) { return us > 0.0f ? bytes / (double(us) * 1e3) : 0.0; };
    struct Cfg {
        const char* name;
        int         mode, kpm;
    };
    const Cfg cfgs[5] = {{"W4A16 + BF16 kp (current)", 0, 0}, {"W4A16 + NVFP4 kp", 0, 1}, {"W4A4 T1 + NVFP4 kp", 1, 1},
                         {"W4A4 T2 + NVFP4 kp", 2, 1},        {"W4A4 T1 + BF16 kp", 1, 0}};
    float     base = 0.0f;
    for (const Cfg& c : cfgs) {
        const float  tot = time_graph(chain(c.mode, c.kpm, -1), 20);
        double       tb  = 0.0;
        for (int op = 0; op < 5; ++op) tb += op_bytes(op, c.kpm);
        if (c.mode == 0 && c.kpm == 0) base = tot;
        std::printf("  %-28s total %8.4f ms / step (5 layers, %6.1f GB/s weights)", c.name, double(tot) / 1e3,
                    gbs(tb, tot));
        if (base > 0.0f) std::printf("   x%.3f vs current", double(base / tot));
        std::printf("\n      per op (5 layers%s):\n", c.mode == 0 ? "" : ", incl. the activation quantizer");
        for (int op = 0; op < 5; ++op) {
            const float t = time_graph(chain(c.mode, c.kpm, op), 20);
            std::printf("        %-15s %8.4f ms  %6.1f GB/s\n", names[op], double(t) / 1e3, gbs(op_bytes(op, c.kpm), t));
        }
    }
    // Activation quantizer alone (W4A4 T1 + NVFP4 kp chain: 6 launches per layer = 30 per step).
    for (uint32_t T = 1; T <= 2; ++T) {
        const float tq = time_graph(
            [&, T](cudaStream_t s) -> Status {
                for (uint32_t l = 0; l < L; ++l) {
                    MgDfMxf4Act a{};
                    for (int i = 0; i < 4; ++i) BT(mq(s, xn.p, H, T, &a));  // kp a / kp m / q|k|v / gate-up
                    BT(mq(s, xa.p, QD, T, &a));
                    BT(mq(s, xg.p, I, T, &a));
                }
                return Status::Ok();
            },
            20);
        std::printf("  activation quantizer T%u alone: %8.4f ms / step (30 launches)\n", T, double(tq) / 1e3);
    }
    // Wave G11: fused side-0 dyn_conv + MXF4 quant vs unfused (10 calls/step: 5 layers x 2 sublayers, R=16, H=6656).
    {
        constexpr uint32_t CK = 2u, CG = 16u;
        GBuf<uint16_t>     cbase(size_t(2u * CK) * H);
        if (cbase.ok) {
            dev_fill(cbase.p, cbase.n * 2u, 0x3C, 0x04);
            for (uint32_t T = 1u; T <= 2u; ++T) {
                const float tu = time_graph(
                    [&, T](cudaStream_t s) -> Status {
                        for (uint32_t i = 0u; i < 2u * L; ++i) {
                            MgDfMxf4Act a{};
                            BT(mg_df_dyn_conv_exact(s, xn.p, DType::BF16, kp.p, cbase.p, xc.p, nullptr, R, H, CK, CG, 0u));
                            BT(mq(s, xc.p, H, T, &a));
                        }
                        return Status::Ok();
                    },
                    50);
                const float tf = time_graph(
                    [&, T](cudaStream_t s) -> Status {
                        for (uint32_t i = 0u; i < 2u * L; ++i) {
                            MgDfMxf4Act a{};
                            BT(mg_df_dyn_conv_side0_mxf4_quant(s, xn.p, kp.p, cbase.p, R, H, CK, CG, T, scr.p,
                                                               mg_df_mxf4_scratch_bytes(I, 2), &a));
                        }
                        return Status::Ok();
                    },
                    50);
                std::printf("  Wave G11 conv0+quant T%u (10x/step, R=16 H=6656): unfused %7.4f ms | fused %7.4f ms "
                            "(x%.2f, saved %.1f us/step)\n",
                            T, double(tu) / 1e3, double(tf) / 1e3, double(tu / tf), double(tu - tf));
            }
        }
    }
    // Tile-config sweep (W4A4 T1, forced cfg; recalibrates mg_df_mxf4_auto_cfg). Paired SwiGLU cfg 0 = BN 32.
    std::printf("  cfg sweep W4A4 T1 (5 layers, ms | GB/s):\n");
    for (int op = 0; op < 5; ++op) {
        std::printf("      %-15s", names[op]);
        const uint32_t sweep_n[5] = {KP, QD + 2u * KVD, H, I, H};
        const uint32_t sweep_k[5] = {H, H, QD, H, I};
        std::printf(" auto=%u", mg_df_mxf4_auto_cfg(sweep_n[op], sweep_k[op], 1u, op == 3));
        for (int c = -1; c < 3; ++c) {
            const float t = time_graph(chain(1, 1, op, c), 20);
            std::printf(" cfg %2d %7.4f | %5.1f", c, double(t) / 1e3, gbs(op_bytes(op, 1), t));
        }
        std::printf("\n");
    }
    // Wave G10c: tile-config sweep W4A4 T2 on the TP = 2 LIVE shapes (bt2 body: 5 layers with distinct weights so no
    // op is L2 resident; fc = the T = 2 ingest projection, one tensor). Confirms / recalibrates the T = 2 branch of
    // mg_df_mxf4_auto_cfg (now the T = 1 rule). Each timed graph = activation quantizer + GEMM per tensor, as above.
    {
        constexpr uint32_t QD2 = QD / 2u, KVD2 = KVD / 2u, I2 = I / 2u, FCK = 16640u;
        static_assert(FCK % 256u == 0u && FCK <= I, "fc k fits the xg activation / quant scratch");
        struct Tp2Layer {
            BW kpa{KP, H}, kpm{KP, H}, q{QD2, H}, k{KVD2, H}, v{KVD2, H}, o{H, QD2}, g{I2, H}, u{I2, H}, d{H, I2};
            bool ok() const {
                return kpa.ok() && kpm.ok() && q.ok() && k.ok() && v.ok() && o.ok() && g.ok() && u.ok() && d.ok();
            }
        };
        std::vector<std::unique_ptr<Tp2Layer>> tl;
        bool                                   ok2 = true;
        for (uint32_t l = 0; l < L && ok2; ++l) {
            tl.push_back(std::make_unique<Tp2Layer>());
            ok2 = tl.back()->ok();
        }
        BW fcw(H, FCK);
        ok2 = ok2 && fcw.ok();
        if (!ok2) {
            std::printf("  SKIP cfg sweep W4A4 T2: could not allocate the TP = 2 weights\n");
        } else {
            constexpr int  kOps2      = 6;
            const char*    n2[kOps2]  = {"kp x2", "q|k|v", "o_proj", "gate/up/swiglu", "down", "fc (ingest)"};
            const uint32_t sn[kOps2]  = {KP, QD2 + 2u * KVD2, H, I2, H, H};  // n_cols seen by auto_cfg (per weight)
            const uint32_t sk[kOps2]  = {H, H, QD2, H, I2, FCK};
            const double   cnt[kOps2] = {2.0 * L, 1.0 * L, 1.0 * L, 2.0 * L, 1.0 * L, 1.0};  // [sn, sk] tensors / graph
            auto op2 = [&](int op, int c) {
                return [&, op, c](cudaStream_t s) -> Status {
                    const uint32_t T = 2u;
                    if (op == 5) {
                        MgDfMxf4Act a{};
                        BT(mq(s, xg.p, FCK, T, &a));
                        return mg_df_mxf4_linear(s, a, fcw.v, o.p, DType::BF16, 0, c);
                    }
                    for (uint32_t l = 0; l < L; ++l) {
                        const Tp2Layer& y = *tl[l];
                        MgDfMxf4Act     a{};
                        switch (op) {
                            case 0:
                                BT(mq(s, xn.p, H, T, &a));
                                BT(mg_df_mxf4_linear(s, a, y.kpa.v, kp.p, DType::BF16, 0, c));
                                BT(mq(s, xn.p, H, T, &a));
                                BT(mg_df_mxf4_linear(s, a, y.kpm.v, kp.p, DType::BF16, 0, c));
                                break;
                            case 1:
                                BT(mq(s, xc.p, H, T, &a));
                                BT(mg_df_mxf4_qkv(s, a, y.q.v, q.p, y.k.v, k.p, y.v.v, v.p, c));
                                break;
                            case 2:
                                BT(mq(s, xa.p, QD2, T, &a));
                                BT(mg_df_mxf4_linear(s, a, y.o.v, o.p, DType::BF16, 0, c));
                                break;
                            case 3:
                                BT(mq(s, xc.p, H, T, &a));
                                BT(mg_df_mxf4_gate_up_swiglu(s, a, y.g.v, y.u.v, g.p, c));
                                break;
                            default:
                                BT(mq(s, xg.p, I2, T, &a));
                                BT(mg_df_mxf4_linear(s, a, y.d.v, o.p, DType::BF16, 0, c));
                                break;
                        }
                    }
                    return Status::Ok();
                };
            };
            std::printf("  cfg sweep W4A4 T2 (TP = 2 shapes; body ops 5 layers, fc 1 tensor; ms | GB/s):\n");
            for (int op = 0; op < kOps2; ++op) {
                const double bytes = cnt[op] * double(sn[op]) * double(sk[op]) * kNv;
                std::printf("      %-15s [%5u, %5u] auto=%u", n2[op], sn[op], sk[op],
                            mg_df_mxf4_auto_cfg(sn[op], sk[op], 2u, op == 3));
                for (int c = -1; c < 3; ++c) {
                    const float t = time_graph(op2(op, c), 20);
                    std::printf(" cfg %2d %7.4f | %5.1f", c, double(t) / 1e3, gbs(bytes, t));
                }
                std::printf("\n");
            }
        }
    }
    // Head: R = 16 drafter rows (one m16 tile), V_local = TP = 2 shard (--head-full: 202048).
    constexpr uint32_t HR = 16;
    const uint32_t     Vl = head_full ? 202048u : 101024u;
    BW                 lm(Vl, H);
    GBuf<uint8_t>      hs(mg_df_lm_head_top16_scratch_bytes(HR));
    GBuf<int32_t>      ids(HR * 16u);
    GBuf<float>        vals(HR * 16u);
    if (!lm.ok() || !hs.ok || !ids.ok || !vals.ok) {
        std::printf("  SKIP head: allocation failed\n");
        return;
    }
    const double    hbytes = double(Vl) * H * kNv;
    const uint16_t* hd     = xn.p;
    const float     th     = time_graph(
        [&](cudaStream_t s) {
            return mg_df_lm_head_top16_mma(s, hd, lm.v, HR, 0, hs.p, mg_df_lm_head_top16_scratch_bytes(HR), ids.p, vals.p);
        },
        10);
    // Default V_local 101024 == the TP = 2 live shard: the "W4A4 T2" line below is the ht2 head of the winning config.
    std::printf("  lm_head top-16 R %u V_local %u (%s, G %u): W4A16 fused %.4f ms (%.1f GB/s)\n", HR, Vl,
                head_full ? "TP = 1 full vocab" : "TP = 2 shard", mg_df_mxf4_head_ctas(Vl), double(th) / 1e3,
                gbs(hbytes, th));
    for (uint32_t T = 1; T <= 2; ++T) {
        MgDfMxf4Act ha{};
        if (!st_ok(mg_df_mxf4_quant(g_s, hd, HR, H, T, scr.p, mg_df_mxf4_scratch_bytes(I, 2), &ha), "head quant") ||
            !sync_ok("head quant"))
            return;
        const float tk = time_graph(  // head kernel + list merges only (activation already quantized)
            [&](cudaStream_t s) {
                return mg_df_mxf4_lm_head_top16(s, ha, lm.v, 0, hs.p, mg_df_lm_head_top16_scratch_bytes(HR), ids.p,
                                                vals.p);
            },
            10);
        const float t4 = time_graph(
            [&, T](cudaStream_t s) -> Status {
                MgDfMxf4Act a{};
                BT(mg_df_mxf4_quant(s, hd, HR, H, T, scr.p, mg_df_mxf4_scratch_bytes(I, 2), &a));
                return mg_df_mxf4_lm_head_top16(s, a, lm.v, 0, hs.p, mg_df_lm_head_top16_scratch_bytes(HR), ids.p,
                                                vals.p);
            },
            10);
        std::printf("    W4A4 T%u: head %.4f ms (%.1f GB/s) | + quant %.4f ms (%.1f GB/s, x%.3f vs W4A16)\n", T,
                    double(tk) / 1e3, gbs(hbytes, tk), double(t4) / 1e3, gbs(hbytes, t4), double(th / t4));
    }
    std::printf("  kp bytes / step: BF16 %.1f MB -> NVFP4 %.1f MB (10 tensors)\n", 10.0 * KP * H * 2.0 / 1e6,
                10.0 * (KP * H / 2.0 + KP * H / 16.0) / 1e6);
#undef BT
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = true, head_full = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;  // explicit (the default)
        if (std::strcmp(argv[i], "--head-full") == 0) head_full = true;
    }
    test_encoders();
    test_host_wquant();
    test_suffix();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU tests not run\n", cudaGetErrorString(pe));
        std::printf("\n=== test_mg_dflash_mxf4: %d checks, %d failures ===\n", g_checks, g_failures);
        return g_failures != 0 ? 1 : 77;
    }
    if (!mg_df_mxf4_device_ok()) {
        std::printf("\nSKIP: device < sm_120 (no mxf4nvf4 mma.sync) -- GPU tests not run\n");
        std::printf("\n=== test_mg_dflash_mxf4: %d checks, %d failures ===\n", g_checks, g_failures);
        return g_failures != 0 ? 1 : 77;
    }
    cudaStreamCreate(&g_s);

    section("activation quantizer (16-row m16 tile) vs mg_nvfp4_prefill_mxf4_quant_rows");
    for (uint32_t T = 1; T <= 2; ++T) {
        for (uint32_t rows : {1u, 7u, 15u, 16u}) test_quant(rows, 6656, T, rows >= 7u, rows == 7u || rows == 15u);
        for (uint32_t K : {256u, 2048u, 4096u, 19968u, 33280u}) test_quant(16, K, T, true, false);
    }
    section("mg_df_mxf4_linear");
    for (uint32_t T = 1; T <= 2; ++T) {
        test_linear(16, 1664, 6656, T);
        test_linear(16, 6656, 4096, T);
        test_linear(9, 37, 256, T);
        test_linear(15, 3000, 2048, T);
    }
    section("mg_df_mxf4_qkv");
    for (uint32_t T = 1; T <= 2; ++T) {
        test_qkv(16, 6656, T, 4096, 1024);
        test_qkv(5, 2048, T, 520, 72);
    }
    section("mg_df_mxf4_gate_up_swiglu");
    for (uint32_t T = 1; T <= 2; ++T) {
        test_swiglu(16, 2000, 6656, T);
        test_swiglu(3, 136, 512, T);
    }
    section("mg_df_mxf4_lm_head_top16");
    for (uint32_t T = 1; T <= 2; ++T) {
        test_head(15, 12345, T, 0, 1, false);
        test_head(16, 70001, T, 1000, 1, true);
        test_head(3, 64, T, 7, 0, false);
        test_head(16, 9001, T, 3, 2, false);  // every column ties; odd subtile counts per warp (half-empty last pair)
        test_head(1, 1, T, 0, 0, false);      // one column: 3 of 4 warps idle, 15 missing slots
        test_head_vs_w4a16(24576, 6656, T);
    }
    section("weight quantizer / guards / audit");
    test_wquant_device();
    test_quant_1pass_vs_wide();
    test_conv0_mxf4_quant();
    test_guards();
    test_attrs();
    test_auto_cfg();
    if (do_bench) bench(head_full);

    cudaStreamDestroy(g_s);
    std::printf("\n=== test_mg_dflash_mxf4: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures != 0 ? 1 : 0;
}
