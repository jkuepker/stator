// tests/property/prop_mg_decode_fused.cpp — deterministic-seed randomized properties of the fused Muse-Glimmer-1.5
// decode / verify W4A16 kernels (src/models/muse_glimmer/kernels/mg_decode_fused_mma.hpp). Pure host C++20 (no CUDA
// headers): launchers are driven through CudaDevice / CudaStream with managed buffers.
//
// CPU properties:
//   C0 tiling helpers: kWN * kWK == 8, kWN monotone in N, CTAs exactly cover N, workspace == 8 * 16 * CTAs; rollback
//      env names + mg_env_flag_set ("" / "0" / unset => off, anything else => on)
// GPU properties (exit 77 when no CUDA device and the CPU properties passed; min(trials, 12) each):
//   Rows: half the trials draw R = 1..16, half R = 17..64 (dual-m16 and quad-m16 kM64 passes; 33 / 46 / 48 / 60 / 61 /
//   64 favoured). The bitwise reference "r16" is mg_nvfp4_w4a16_r16_mma run in passes of <= 16 rows (single m16 tile
//   only), so the R > 16 paths are checked against an independent chain; mg_nvfp4_gemv_exact (rows <= 16) runs in
//   16-row chunks.
//   F1 single_mma: BITWISE == r16 and == a direct mg_nvfp4_w4a16_r16_mma call (every tiling, K % 128 tails, ldo / ldx
//      padding, BF16 / F32, edge E2M1 / E4M3 codes) and R-row == R 1-row launches (memcmp)
//   F2 qkvg: BITWISE == 4 x r16 (BF16) and R-row == 1-row; numerical parity vs mg_nvfp4_gemv_exact (FP64 bound)
//   F3 gate_up_swiglu: BITWISE == r16(gate) -> r16(up) -> mg_swiglu_exact and R-row == 1-row; numerical parity of the
//      fused output AND of the exact chain (gemv_exact -> gemv_exact -> mg_swiglu_exact) vs FP64 silu(g) * u
//   F4 lm_head_argmax: ids + value bits == mg_argmax_exact(r16 F32 logits), R-row == 1-row; injected exact ties
//      (duplicated hot rows across n8 / CTA boundaries) -> lowest id; NaN-scale rows ignored; all-NaN rows -> (offset,
//      NaN); numerical parity vs mg_nvfp4_gemv_exact + mg_argmax_exact (both winners are FP64 near-maxima)
//   F5 SwiGLU epilogue: random BF16 (gate, up) incl. +-0 / subnormal / +-inf / NaN / huge => BITWISE == mg_swiglu_exact
//
// Seed: --seed N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure, 77 = no usable CUDA device (CPU properties passed).

#include "models/muse_glimmer/kernels/mg_decode_fused_mma.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace stator;
using namespace stator::muse_glimmer::kernels;
namespace prop = stator::prop;

// Muse-Glimmer decode grids (48-SM GB10 wave math: mg_decode_fused_mma.cu "CTA waves"). TP = 2: gate_up I_l 9984,
// qkvg q / gate 2048 + k / v 128; TP = 1: I 19968, q / gate 4096 + k / v 256.
static_assert(mg_w4f_ctas(9984u) == 312u && mg_w4f_ctas(2048u) + mg_w4f_ctas(128u) == 144u &&
                  mg_w4f_ctas(19968u) == 312u && mg_w4f_ctas(4096u) + mg_w4f_ctas(256u) == 160u,
              "Muse-Glimmer fused decode CTA counts");

int g_failures = 0;
void tally(bool ok) {
    if (!ok) ++g_failures;
}
std::string fmt_u(const char* name, uint64_t v) { return std::string(name) + "=" + std::to_string(v) + " "; }

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}
float unif(prop::Rng& r, float lo, float hi) { return lo + (hi - lo) * float(double(r.next_u64() >> 11) / 9007199254740992.0); }
float gauss(prop::Rng& r) {
    const double u1 = (double(r.next_u64() >> 11) + 1.0) / 9007199254740993.0;
    const double u2 = double(r.next_u64() >> 11) / 9007199254740992.0;
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}
template <size_t N>
uint32_t pick(prop::Rng& r, const uint32_t (&a)[N]) {
    return a[r.below(N)];
}

// =====================================================================================================================
// CPU properties
// =====================================================================================================================
struct NIn {
    uint32_t n = 0;
};

bool env_props() {
    const char* name = "STATOR_PROP_MG_DECODE_FUSED_SELFTEST";
    bool        ok   = std::strcmp(kMgNoDecodeFusedEnv, "STATOR_NO_MG_DECODE_FUSED") == 0 &&
              std::strcmp(kMgNoFusedLmHeadEnv, "STATOR_NO_MG_FUSED_LMHEAD") == 0;
    (void)unsetenv(name);
    ok = ok && !mg_env_flag_set(name);
    (void)setenv(name, "", 1);
    ok = ok && !mg_env_flag_set(name);
    (void)setenv(name, "0", 1);
    ok = ok && !mg_env_flag_set(name);
    (void)setenv(name, "1", 1);
    ok = ok && mg_env_flag_set(name);
    (void)setenv(name, "00", 1);
    ok = ok && mg_env_flag_set(name);
    (void)unsetenv(name);
    std::printf("[prop] %s C0b rollback env names + mg_env_flag_set\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool cpu_props(const prop::Config& cfg) {
    bool all = env_props();
    all      = prop::check<NIn>(
              "C0 tiling / workspace helpers", cfg,
              [](prop::Rng& r) {
                  NIn in;
                  in.n = r.chance(1, 3) ? uint32_t(r.range(1, 20000)) : uint32_t(prop::log_uniform_u64(r, 1u << 22));
                  if (in.n == 0u) in.n = 1u;
                  return in;
              },
              [](const NIn& in, std::string* why) {
                  const uint32_t n = in.n, wn = mg_w4f_cfg_wn(n), wk = mg_w4f_cfg_wk(n), c = mg_w4f_ctas(n);
                  if (wn * wk != 8u) return *why = "kWN * kWK != 8", false;
                  if (mg_w4f_cfg_wn(n + 1u) < wn) return *why = "kWN not monotone", false;
                  if (uint64_t(c) * 8u * wn < n || uint64_t(c - 1u) * 8u * wn >= n) return *why = "CTAs do not cover N", false;
                  if (mg_nvfp4_lm_head_argmax_workspace_bytes(n) != 8ull * kMgW4fMaxRows * c) return *why = "workspace", false;
                  return true;
              },
              [](const NIn& in) { return fmt_u("n", in.n); }) &&
          all;
    return all;
}

// =====================================================================================================================
// GPU harness
// =====================================================================================================================
struct Ctx {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> s;
};
Ctx* g_ctx = nullptr;

cudaStream_t st() { return static_cast<cudaStream_t>(g_ctx->s->raw_stream()); }

struct HBuf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    template <typename T> T* h() const { return static_cast<T*>(cb.host_ptr); }
    template <typename T> T* d() const { return reinterpret_cast<T*>(static_cast<uintptr_t>(cb.dev_addr)); }
};

bool alloc(uint64_t bytes, HBuf* out) {
    const uint64_t b = std::max<uint64_t>(bytes, 16u);
    const Status   s = g_ctx->dev->alloc_managed((b + 255u) / 256u * 256u, 256, &out->cb);
    if (!s.ok() || out->cb.host_ptr == nullptr || out->cb.dev_addr == 0u) return false;
    out->bytes = b;
    std::memset(out->cb.host_ptr, 0, size_t(out->cb.size));
    return true;
}
bool sync(std::string* why) {
    const Status s = g_ctx->s->synchronize();
    if (!s.ok()) *why = "synchronize: " + s.message;
    return s.ok();
}
bool ok_or(const Status& s, std::string* why) {
    if (!s.ok()) *why = s.message;
    return s.ok();
}
bool same(const HBuf& a, const HBuf& b) {
    return std::memcmp(a.h<uint8_t>(), b.h<uint8_t>(), size_t(std::min(a.bytes, b.bytes))) == 0;
}
// First n bytes equal (buffers whose alloc() was rounded up past the written extent).
bool same_n(const HBuf& a, const HBuf& b, uint64_t n) {
    return n <= a.bytes && n <= b.bytes && std::memcmp(a.h<uint8_t>(), b.h<uint8_t>(), size_t(n)) == 0;
}
// Bytes [from, bytes) still hold the canary `c` (nothing written past the logical extent).
bool tail_is(const HBuf& a, uint64_t from, uint8_t c) {
    for (uint64_t i = from; i < a.bytes; ++i)
        if (a.h<uint8_t>()[i] != c) return false;
    return true;
}

struct GIn {
    uint64_t seed = 0;
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0;
};
std::string show_g(const GIn& in) {
    return fmt_u("seed", in.seed) + fmt_u("a", in.a) + fmt_u("b", in.b) + fmt_u("c", in.c) + fmt_u("d", in.d) +
           fmt_u("e", in.e) + fmt_u("f", in.f) + fmt_u("g", in.g) + fmt_u("h", in.h);
}

// Random NVFP4 weight; edge_mode 1 => frequent edge nibbles (+-0, +-6) and edge scales (0, -0, subnormal, negative,
// 448). Never a NaN scale (tests inject those explicitly).
struct WBuf {
    HBuf          w, sb;
    MgNvfp4Weight W{};
};
bool make_weight(prop::Rng& r, uint32_t N, uint32_t K, float s2, uint32_t edge_mode, WBuf* o) {
    if (!alloc(uint64_t(N) * K / 2u, &o->w) || !alloc(uint64_t(N) * K / 16u, &o->sb)) return false;
    uint8_t* wh = o->w.h<uint8_t>();
    r.fill(wh, size_t(uint64_t(N) * K / 2u));
    static const uint8_t kW[] = {0x77u, 0xFFu, 0x88u, 0x00u, 0x7Fu, 0xF7u, 0x80u, 0x08u};
    static const uint8_t kS[] = {0x00u, 0x80u, 0x01u, 0x81u, 0x07u, 0x08u, 0x38u, 0x7Eu, 0xFEu, 0xB8u};
    if (edge_mode != 0u)
        for (uint64_t i = 0; i < uint64_t(N) * K / 2u; ++i)
            if (r.chance(1, 3)) wh[i] = kW[r.below(8)];
    for (uint64_t i = 0; i < uint64_t(N) * K / 16u; ++i) {
        uint32_t c = 0x28u + uint32_t(r.below(0x20));
        if (edge_mode != 0u && r.chance(1, 3)) c = kS[r.below(10)];
        o->sb.h<uint8_t>()[i] = uint8_t(c);
    }
    o->W = MgNvfp4Weight{o->w.d<const uint8_t>(), o->sb.d<const uint8_t>(), s2, N, K};
    return true;
}

// x [R, ldx]: gaussian (occasionally x64), +-0, NaN padding columns (never read). positive => |x|.
void fill_x(prop::Rng& r, uint16_t* xh, uint32_t R, uint32_t K, uint32_t ldx, bool positive) {
    for (uint64_t i = 0; i < uint64_t(R) * ldx; ++i) {
        const uint64_t c = i % ldx;
        if (c >= K) xh[i] = 0x7FC0u;
        else if (r.chance(1, 16)) xh[i] = r.chance(1, 2) ? uint16_t(0x8000u) : uint16_t(0u);
        else {
            const float v = gauss(r) * (r.chance(1, 32) ? 64.0f : 1.0f);
            xh[i]         = f2bf(positive ? std::fabs(v) : v);
        }
    }
}

// FP64 reference of output n of row t (before / after scalar scale) and its absolute magnitude sum.
void ref_dot(const WBuf& w, const uint16_t* xh, uint32_t ldx, uint32_t t, uint32_t n, double* ref, double* mag) {
    const uint32_t K  = w.W.k;
    const uint8_t* wr = w.w.h<uint8_t>() + uint64_t(n) * K / 2u;
    const uint8_t* sr = w.sb.h<uint8_t>() + uint64_t(n) * K / 16u;
    double         s = 0.0, m = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t byte = wr[k / 2u];
        const double   wv   = double(mg_e2m1_value((k & 1u) ? (byte >> 4) : (byte & 15u))) * mg_e4m3_value(sr[k / 16u]);
        const double   p    = double(bf2f(xh[uint64_t(t) * ldx + k])) * wv;
        s += p;
        m += std::fabs(p);
    }
    *ref = s * w.W.scalar_scale;
    *mag = m * std::fabs(double(w.W.scalar_scale));
}
// Bitwise reference: mg_nvfp4_w4a16_r16_mma in passes of <= 16 rows (single m16 tile only — never the dual / quad-m16
// paths under test). out [R, ldo] (ldo == 0 => N), x [R, ldx] (ldx == 0 => K).
Status r16_by16(const uint16_t* x, const MgNvfp4Weight& w, void* out, DType dt, uint32_t R, uint32_t ldo = 0,
                uint32_t ldx = 0) {
    const uint64_t lo = ldo == 0u ? w.n : ldo;
    const uint64_t lx = ldx == 0u ? w.k : ldx;
    const uint64_t es = dt == DType::F32 ? 4u : 2u;
    for (uint32_t r0 = 0; r0 < R; r0 += kMgMaxRows) {
        const uint32_t n = std::min(kMgMaxRows, R - r0);
        const Status   s =
            mg_nvfp4_w4a16_r16_mma(st(), x + r0 * lx, w, static_cast<uint8_t*>(out) + r0 * lo * es, dt, n, ldo, ldx);
        if (!s.ok()) return s;
    }
    return Status::Ok();
}

// mg_nvfp4_gemv_exact (rows <= 16 per call) over R dense rows, in 16-row chunks (its rows-exact contract => same bits).
Status gemv_exact_by16(const uint16_t* x, const MgNvfp4Weight& w, void* out, DType dt, uint32_t R) {
    const uint64_t es = dt == DType::F32 ? 4u : 2u;
    for (uint32_t r0 = 0; r0 < R; r0 += kMgMaxRows) {
        const uint32_t n = std::min(kMgMaxRows, R - r0);
        const Status   s = mg_nvfp4_gemv_exact(st(), x + uint64_t(r0) * w.k, w,
                                               static_cast<uint8_t*>(out) + uint64_t(r0) * w.n * es, dt, n);
        if (!s.ok()) return s;
    }
    return Status::Ok();
}

// R for the bitwise properties: half 1..16 (single m16), half 17..64 (dual / quad m16, kM64 edges favoured).
uint32_t pick_rows(prop::Rng& r) {
    static const uint32_t kBig[] = {17u, 24u, 32u, 33u, 46u, 48u, 60u, 61u, 64u};
    if (r.chance(1, 2)) return uint32_t(r.range(1, kMgMaxRows));
    return r.chance(1, 2) ? pick(r, kBig) : uint32_t(r.range(kMgMaxRows + 1u, kMgW4fPassRows));
}

// Keep R * (n0 + n1) * K <= budget: re-pick K from `ks` (as before), then fall back to the smallest K and halve N.
template <size_t M>
void fit_budget(prop::Rng& r, uint32_t R, uint32_t* n0, uint32_t* n1, uint32_t* k, const uint32_t (&ks)[M],
                uint64_t budget) {
    auto cost = [&]() { return uint64_t(R) * (uint64_t(*n0) + (n1 != nullptr ? *n1 : 0u)) * *k; };
    for (int i = 0; i < 16 && cost() > budget; ++i) *k = pick(r, ks);
    if (cost() > budget) *k = ks[0];
    while (cost() > budget && (*n0 > 1u || (n1 != nullptr && *n1 > 1u))) {
        *n0 = std::max(1u, *n0 / 2u);
        if (n1 != nullptr) *n1 = std::max(1u, *n1 / 2u);
    }
}

// FP32 tensor-core / CUDA-core accumulation bound (loose, == prop_mg_kernels G9) for one GEMV output.
double acc_tol(double mag, uint32_t K) { return mag * (1e-6 + double(K) * 1.2e-7) + 1e-30; }

// =====================================================================================================================
// F1 single == r16, rows-exact. a R, b N, c K, d F32, e ldo pad, f ldx pad (% 8), g edge mode.
// =====================================================================================================================
bool g_single(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, N = in.b, K = in.c, ldo = in.b + in.e, ldx = in.c + in.f;
    const bool     f32 = in.d != 0u;
    const uint64_t es  = f32 ? 4u : 2u;
    const DType    dt  = f32 ? DType::F32 : DType::BF16;
    WBuf           w;
    HBuf           x, o1, o2, o3, o4;
    if (!make_weight(r, N, K, unif(r, 0.01f, 2.0f), in.g, &w) || !alloc(uint64_t(R) * ldx * 2u, &x) ||
        !alloc(uint64_t(R) * ldo * es, &o1) || !alloc(uint64_t(R) * ldo * es, &o2) ||
        !alloc(uint64_t(R) * ldo * es, &o3) || !alloc(uint64_t(R) * ldo * es, &o4))
        return *why = "alloc", false;
    fill_x(r, x.h<uint16_t>(), R, K, ldx, false);
    std::memset(o1.h<uint8_t>(), 0xA5, size_t(o1.bytes));
    std::memset(o2.h<uint8_t>(), 0xA5, size_t(o2.bytes));
    std::memset(o3.h<uint8_t>(), 0xA5, size_t(o3.bytes));
    std::memset(o4.h<uint8_t>(), 0xA5, size_t(o4.bytes));
    if (!ok_or(r16_by16(x.d<const uint16_t>(), w.W, o1.d<void>(), dt, R, ldo, ldx), why) ||
        !ok_or(mg_nvfp4_w4a16_single_mma(st(), x.d<const uint16_t>(), w.W, o2.d<void>(), dt, R, ldo, ldx), why) ||
        !ok_or(mg_nvfp4_w4a16_r16_mma(st(), x.d<const uint16_t>(), w.W, o4.d<void>(), dt, R, ldo, ldx), why))
        return false;
    for (uint32_t t = 0; t < R; ++t)
        if (!ok_or(mg_nvfp4_w4a16_single_mma(st(), x.d<const uint16_t>() + uint64_t(t) * ldx, w.W,
                                             o3.d<uint8_t>() + uint64_t(t) * ldo * es, dt, 1, ldo, ldx),
                   why))
            return false;
    if (!sync(why)) return false;
    if (!same(o1, o2)) return *why = "single != r16 16-row passes (bitwise)", false;
    if (!same(o1, o4)) return *why = "r16 R-row pass != r16 16-row passes (bitwise)", false;
    if (!same(o2, o3)) return *why = "R-row != 1-row launches (bitwise)", false;
    return true;
}

// =====================================================================================================================
// F2 qkvg. a R, b Nq, c K, d Nkv, f ldx pad.
// =====================================================================================================================
bool g_qkvg(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, Nq = in.b, K = in.c, Nkv = in.d, ldx = in.c + in.f;
    const uint32_t Ns[4] = {Nq, Nkv, Nkv, Nq};
    WBuf           w[4];
    HBuf           x, ref[4], got[4], one[4], ex[4];
    for (uint32_t i = 0; i < 4u; ++i) {
        if (!make_weight(r, Ns[i], K, unif(r, 0.05f, 2.0f), uint32_t(r.below(2)), &w[i]) ||
            !alloc(uint64_t(R) * Ns[i] * 2u, &ref[i]) || !alloc(uint64_t(R) * Ns[i] * 2u, &got[i]) ||
            !alloc(uint64_t(R) * Ns[i] * 2u, &one[i]) || !alloc(uint64_t(R) * Ns[i] * 2u, &ex[i]))
            return *why = "alloc", false;
    }
    if (!alloc(uint64_t(R) * ldx * 2u, &x)) return *why = "alloc", false;
    uint16_t* xh = x.h<uint16_t>();
    fill_x(r, xh, R, K, ldx, false);
    const uint16_t* xd = x.d<const uint16_t>();
    for (uint32_t i = 0; i < 4u; ++i)
        if (!ok_or(r16_by16(xd, w[i].W, ref[i].d<void>(), DType::BF16, R, 0, ldx), why)) return false;
    if (!ok_or(mg_nvfp4_qkvg_w4a16_mma(st(), xd, w[0].W, w[1].W, w[2].W, w[3].W, got[0].d<uint16_t>(),
                                       got[1].d<uint16_t>(), got[2].d<uint16_t>(), got[3].d<uint16_t>(), R, ldx),
               why))
        return false;
    for (uint32_t t = 0; t < R; ++t)
        if (!ok_or(mg_nvfp4_qkvg_w4a16_mma(st(), xd + uint64_t(t) * ldx, w[0].W, w[1].W, w[2].W, w[3].W,
                                           one[0].d<uint16_t>() + uint64_t(t) * Nq, one[1].d<uint16_t>() + uint64_t(t) * Nkv,
                                           one[2].d<uint16_t>() + uint64_t(t) * Nkv,
                                           one[3].d<uint16_t>() + uint64_t(t) * Nq, 1, ldx),
                   why))
            return false;
    const bool dense = ldx == K;  // mg_nvfp4_gemv_exact takes dense x
    if (dense)
        for (uint32_t i = 0; i < 4u; ++i)
            if (!ok_or(gemv_exact_by16(xd, w[i].W, ex[i].d<void>(), DType::BF16, R), why)) return false;
    if (!sync(why)) return false;
    static const char* kName[4] = {"q", "k", "v", "gate"};
    for (uint32_t i = 0; i < 4u; ++i) {
        if (!same(ref[i], got[i])) return *why = std::string("qkvg ") + kName[i] + " != r16 (bitwise)", false;
        if (!same(got[i], one[i])) return *why = std::string("qkvg ") + kName[i] + " R-row != 1-row (bitwise)", false;
    }
    if (dense) {  // numerical parity vs the CUDA-core exact GEMV (both within the FP64 bound of each other)
        for (uint32_t i = 0; i < 4u; ++i)
            for (uint32_t t = 0; t < R; ++t)
                for (uint32_t n = 0; n < Ns[i]; n += (Ns[i] > 512u ? 7u : 1u)) {
                    double rf = 0.0, mg = 0.0;
                    ref_dot(w[i], xh, ldx, t, n, &rf, &mg);
                    const double a   = bf2f(got[i].h<uint16_t>()[uint64_t(t) * Ns[i] + n]);
                    const double b   = bf2f(ex[i].h<uint16_t>()[uint64_t(t) * Ns[i] + n]);
                    const double tol = 2.0 * acc_tol(mg, K) + std::fabs(rf) / 128.0;
                    if (!(std::fabs(a - b) <= tol) || !(std::fabs(a - rf) <= tol))
                        return *why = std::string("qkvg ") + kName[i] + " vs gemv_exact / FP64: row " +
                                      std::to_string(t) + " n " + std::to_string(n) + " fused " + std::to_string(a) +
                                      " exact " + std::to_string(b) + " fp64 " + std::to_string(rf),
                               false;
                }
    }
    return true;
}

// =====================================================================================================================
// F3 gate + up + SwiGLU. a R, b N, c K, e ldo pad, f ldx pad.
// =====================================================================================================================
double silu64(double g) { return g / (1.0 + std::exp(-g)); }

bool g_swiglu(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, N = in.b, K = in.c, ldo = in.b + in.e, ldx = in.c + in.f;
    WBuf           wg, wu;
    HBuf           x, mg, mu, ref, got, one, eg, eu, eo;
    if (!make_weight(r, N, K, unif(r, 0.05f, 1.5f), uint32_t(r.below(2)), &wg) ||
        !make_weight(r, N, K, unif(r, 0.05f, 1.5f), uint32_t(r.below(2)), &wu) || !alloc(uint64_t(R) * ldx * 2u, &x) ||
        !alloc(uint64_t(R) * N * 2u, &mg) || !alloc(uint64_t(R) * N * 2u, &mu) || !alloc(uint64_t(R) * N * 2u, &ref) ||
        !alloc(uint64_t(R) * ldo * 2u, &got) || !alloc(uint64_t(R) * ldo * 2u, &one) ||
        !alloc(uint64_t(R) * N * 2u, &eg) || !alloc(uint64_t(R) * N * 2u, &eu) || !alloc(uint64_t(R) * N * 2u, &eo))
        return *why = "alloc", false;
    uint16_t* xh = x.h<uint16_t>();
    fill_x(r, xh, R, K, ldx, false);
    std::memset(got.h<uint8_t>(), 0xA5, size_t(got.bytes));
    std::memset(one.h<uint8_t>(), 0xA5, size_t(one.bytes));
    const uint16_t* xd = x.d<const uint16_t>();
    if (!ok_or(r16_by16(xd, wg.W, mg.d<void>(), DType::BF16, R, 0, ldx), why) ||
        !ok_or(r16_by16(xd, wu.W, mu.d<void>(), DType::BF16, R, 0, ldx), why) ||
        !ok_or(mg_swiglu_exact(st(), mg.d<const uint16_t>(), mu.d<const uint16_t>(), ref.d<uint16_t>(), R, N), why) ||
        !ok_or(mg_nvfp4_gate_up_swiglu_w4a16_mma(st(), xd, wg.W, wu.W, got.d<uint16_t>(), R, ldo, ldx), why))
        return false;
    for (uint32_t t = 0; t < R; ++t)
        if (!ok_or(mg_nvfp4_gate_up_swiglu_w4a16_mma(st(), xd + uint64_t(t) * ldx, wg.W, wu.W,
                                                     one.d<uint16_t>() + uint64_t(t) * ldo, 1, ldo, ldx),
                   why))
            return false;
    const bool dense = ldx == K;
    if (dense &&
        (!ok_or(gemv_exact_by16(xd, wg.W, eg.d<void>(), DType::BF16, R), why) ||
         !ok_or(gemv_exact_by16(xd, wu.W, eu.d<void>(), DType::BF16, R), why) ||
         !ok_or(mg_swiglu_exact(st(), eg.d<const uint16_t>(), eu.d<const uint16_t>(), eo.d<uint16_t>(), R, N), why)))
        return false;
    if (!sync(why)) return false;
    if (!same(got, one)) return *why = "R-row != 1-row launches (bitwise)", false;
    const uint16_t* gh = got.h<uint16_t>();
    for (uint32_t t = 0; t < R; ++t) {
        if (std::memcmp(gh + uint64_t(t) * ldo, ref.h<uint16_t>() + uint64_t(t) * N, size_t(N) * 2u) != 0)
            return *why = "fused != r16 -> r16 -> mg_swiglu_exact (bitwise), row " + std::to_string(t), false;
        for (uint32_t c = N; c < ldo; ++c)
            if (gh[uint64_t(t) * ldo + c] != 0xA5A5u) return *why = "ldo padding written", false;
    }
    if (!dense) return true;
    // Numerical parity vs FP64 silu(g) * u, for the fused output AND for the exact chain.
    for (uint32_t t = 0; t < R; ++t)
        for (uint32_t n = 0; n < N; n += (N > 512u ? 5u : 1u)) {
            double gd = 0.0, gm = 0.0, ud = 0.0, um = 0.0;
            ref_dot(wg, xh, ldx, t, n, &gd, &gm);
            ref_dot(wu, xh, ldx, t, n, &ud, &um);
            const double egt = acc_tol(gm, K) + std::fabs(gd) / 128.0;
            const double eut = acc_tol(um, K) + std::fabs(ud) / 128.0;
            const double rf  = silu64(gd) * ud;
            const double tol = 1.1 * egt * (std::fabs(ud) + eut) + std::fabs(silu64(gd)) * eut + std::fabs(rf) / 64.0 +
                               1e-30;
            const double a = bf2f(gh[uint64_t(t) * ldo + n]);
            const double b = bf2f(eo.h<uint16_t>()[uint64_t(t) * N + n]);
            if (!(std::fabs(a - rf) <= tol) || !(std::fabs(b - rf) <= tol))
                return *why = "swiglu vs FP64: row " + std::to_string(t) + " n " + std::to_string(n) + " fused " +
                              std::to_string(a) + " exact-chain " + std::to_string(b) + " fp64 " + std::to_string(rf),
                       false;
        }
    return true;
}

// =====================================================================================================================
// F4 lm_head + argmax. a R, b N, c K, d vocab_offset, e mode (0 random, 1 ties / NaN / all-NaN).
// =====================================================================================================================
bool g_lmhead(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, N = in.b, K = in.c, mode = in.e;
    const int32_t  off = int32_t(in.d);
    WBuf           w;
    HBuf           x, lg, ws, i1, v1, i2, v2, i3, v3, le, ie, ve;
    const uint64_t wsb = mg_nvfp4_lm_head_argmax_workspace_bytes(N, R);
    if (!make_weight(r, N, K, unif(r, 0.05f, 1.0f), mode == 1u ? 0u : uint32_t(r.below(2)), &w) ||
        !alloc(uint64_t(R) * K * 2u, &x) || !alloc(uint64_t(R) * N * 4u, &lg) || !alloc(wsb, &ws) ||
        !alloc(R * 4u, &i1) || !alloc(R * 4u, &v1) || !alloc(R * 4u, &i2) || !alloc(R * 4u, &v2) ||
        !alloc(R * 4u, &i3) || !alloc(R * 4u, &v3) || !alloc(uint64_t(R) * N * 4u, &le) || !alloc(R * 4u, &ie) ||
        !alloc(R * 4u, &ve))
        return *why = "alloc", false;
    uint16_t* xh = x.h<uint16_t>();
    fill_x(r, xh, R, K, K, mode == 1u);
    std::vector<uint32_t> hot;
    int32_t               nan_row = -1;
    if (mode == 1u) {
        // 2..5 duplicated hot rows (all +6 x 448): exact ties far above every other logit; ids straddle n8 / CTA
        // boundaries when N allows.
        const uint32_t bn     = 8u * mg_w4f_cfg_wn(N);
        const uint32_t cand[] = {uint32_t(r.below(N)), bn - 1u, bn, 7u, 8u, N - 1u};
        const uint32_t nh     = uint32_t(r.range(2, 5));
        for (uint32_t i = 0; i < 6u && hot.size() < nh; ++i) {
            const uint32_t h = cand[(i + uint32_t(in.seed)) % 6u];
            if (h < N && std::find(hot.begin(), hot.end(), h) == hot.end()) hot.push_back(h);
        }
        for (const uint32_t h : hot) {
            std::memset(w.w.h<uint8_t>() + uint64_t(h) * K / 2u, 0x77, K / 2u);
            std::memset(w.sb.h<uint8_t>() + uint64_t(h) * K / 16u, 0x7E, K / 16u);
        }
        for (int k = 0; k < 3; ++k) {  // NaN-scale rows (never hot): NaN logits, ignored
            const uint32_t n = uint32_t(r.below(N));
            if (std::find(hot.begin(), hot.end(), n) == hot.end()) w.sb.h<uint8_t>()[uint64_t(n) * K / 16u + r.below(K / 16u)] = 0x7Fu;
        }
        if (R > 1u && r.chance(1, 2)) {  // one all-NaN row
            nan_row                                   = int32_t(r.below(R));
            xh[uint64_t(nan_row) * K + r.below(K)] = 0x7FC0u;
        }
    }
    std::memset(i2.h<uint8_t>(), 0xA5, size_t(i2.bytes));
    std::memset(v2.h<uint8_t>(), 0xA5, size_t(v2.bytes));
    const uint16_t* xd = x.d<const uint16_t>();
    if (!ok_or(r16_by16(xd, w.W, lg.d<void>(), DType::F32, R), why) ||
        !ok_or(mg_argmax_exact(st(), lg.d<const void>(), DType::F32, i1.d<int32_t>(), v1.d<float>(), R, N, off), why) ||
        !ok_or(mg_nvfp4_lm_head_argmax_w4a16_mma(st(), xd, w.W, i2.d<int32_t>(), v2.d<float>(), R, off,
                                                 ws.d<void>(), wsb),
               why) ||
        !ok_or(gemv_exact_by16(xd, w.W, le.d<void>(), DType::F32, R), why) ||
        !ok_or(mg_argmax_exact(st(), le.d<const void>(), DType::F32, ie.d<int32_t>(), ve.d<float>(), R, N, off), why))
        return false;
    for (uint32_t t = 0; t < R; ++t)
        if (!ok_or(mg_nvfp4_lm_head_argmax_w4a16_mma(st(), xd + uint64_t(t) * K, w.W, i3.d<int32_t>() + t,
                                                     v3.d<float>() + t, 1, off, ws.d<void>(), wsb),
                   why))
            return false;
    if (!sync(why)) return false;
    // Compare exactly the R written records: alloc() rounds R * 4 up to >= 16 bytes, and i2 / v2 carry a 0xA5 canary
    // while i1 / v1 / i3 / v3 are zero-filled, so a whole-buffer memcmp fails for every R <= 3 on the unwritten tail.
    const uint64_t rb = uint64_t(R) * 4u;
    if (!same_n(i1, i2, rb) || !same_n(v1, v2, rb))
        return *why = "fused != mg_argmax_exact(r16 F32) (ids / value bits)", false;
    if (!same_n(i2, i3, rb) || !same_n(v2, v3, rb)) return *why = "R-row != 1-row launches (bitwise)", false;
    if (!tail_is(i2, rb, 0xA5u) || !tail_is(v2, rb, 0xA5u)) return *why = "fused wrote past rows", false;
    const int32_t* ids = i2.h<int32_t>();
    const float*   vs  = v2.h<float>();
    for (uint32_t t = 0; t < R; ++t) {
        if (int32_t(t) == nan_row) {
            if (ids[t] != off || !std::isnan(vs[t])) return *why = "all-NaN row must give (vocab_offset, NaN)", false;
            continue;
        }
        if (!hot.empty() && ids[t] != off + int32_t(*std::min_element(hot.begin(), hot.end())))
            return *why = "row " + std::to_string(t) + ": exact tie must pick the lowest id, got " + std::to_string(ids[t]),
                   false;
        // Numerical parity vs gemv_exact + argmax_exact: both winners are FP64 near-maxima, values within tol.
        const uint32_t step = std::max<uint32_t>(1u, N / 600u);
        double         best = -std::numeric_limits<double>::infinity();
        auto           tol_of = [&](double mag) { return 2.0 * acc_tol(mag, K); };
        for (uint32_t n = 0; n < N; n += step) {
            double rf = 0.0, mg = 0.0;
            ref_dot(w, xh, K, t, n, &rf, &mg);
            if (std::isfinite(rf)) best = std::max(best, rf - tol_of(mg));
        }
        const int32_t pairs[2] = {ids[t], ie.h<int32_t>()[t]};
        const float   vals[2]  = {vs[t], ve.h<float>()[t]};
        for (int j = 0; j < 2; ++j) {
            const uint32_t n = uint32_t(pairs[j] - off);
            if (n >= N) return *why = "winner id out of range", false;
            double rf = 0.0, mg = 0.0;
            ref_dot(w, xh, K, t, n, &rf, &mg);
            if (!std::isfinite(rf)) continue;  // NaN-scale row can only win an all-NaN row (handled above)
            const double tol = tol_of(mg);
            if (!(std::fabs(double(vals[j]) - rf) <= tol) || !(rf + tol >= best))
                return *why = std::string(j == 0 ? "fused" : "exact") + " argmax not an FP64 near-max: row " +
                              std::to_string(t) + " id " + std::to_string(pairs[j]) + " val " +
                              std::to_string(vals[j]) + " fp64 " + std::to_string(rf) + " best " + std::to_string(best),
                       false;
        }
    }
    return true;
}

// =====================================================================================================================
// F5 SwiGLU epilogue == mg_swiglu_exact. a n.
// =====================================================================================================================
bool g_epilogue(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t n = in.a;
    HBuf           g, u, a, b;
    if (!alloc(uint64_t(n) * 2u, &g) || !alloc(uint64_t(n) * 2u, &u) || !alloc(uint64_t(n) * 2u, &a) ||
        !alloc(uint64_t(n) * 2u, &b))
        return *why = "alloc", false;
    static const uint16_t kSp[] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007Fu, 0x7F80u, 0xFF80u, 0x7FC0u,
                                   0xFFC1u, 0x42AEu, 0xC2AEu, 0x42B0u, 0xC2B0u, 0x7F7Fu, 0xFF7Fu, 0x3F80u};
    for (uint32_t i = 0; i < n; ++i) {
        g.h<uint16_t>()[i] = r.chance(1, 4) ? kSp[r.below(16)] : uint16_t(r.next_u64());
        u.h<uint16_t>()[i] = r.chance(1, 4) ? kSp[r.below(16)] : f2bf(gauss(r) * 4.0f);
    }
    if (!ok_or(mg_swiglu_exact(st(), g.d<const uint16_t>(), u.d<const uint16_t>(), a.d<uint16_t>(), 1, n), why) ||
        !ok_or(mg_decode_fused_swiglu_epilogue_for_test(st(), g.d<const uint16_t>(), u.d<const uint16_t>(),
                                                        b.d<uint16_t>(), n),
               why) ||
        !sync(why))
        return false;
    for (uint32_t i = 0; i < n; ++i)
        if (a.h<uint16_t>()[i] != b.h<uint16_t>()[i]) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "epilogue != mg_swiglu_exact at g 0x%04x u 0x%04x: 0x%04x vs 0x%04x",
                          unsigned(g.h<uint16_t>()[i]), unsigned(u.h<uint16_t>()[i]), unsigned(b.h<uint16_t>()[i]),
                          unsigned(a.h<uint16_t>()[i]));
            return *why = buf, false;
        }
    return true;
}

// =====================================================================================================================
bool gpu_props(const prop::Config& base) {
    prop::Config cfg = base;
    cfg.trials       = std::min<uint32_t>(base.trials, 12u);
    bool all         = true;
    static const uint32_t kK[]  = {32, 64, 96, 160, 224, 256, 352, 1056, 3360, kMgHiddenSize};
    static const uint32_t kKs[] = {32, 64, 96, 160, 224};
    static const uint32_t kN[]  = {96, 128, 160, 224, 256, 352, 767, 768, 1056, 2048, 3071, 3072, 3360};

    all = prop::check<GIn>(
              "F1 single_mma == r16 bitwise + rows-exact", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = pick_rows(r);
                  switch (r.below(4)) {
                      case 0: in.b = uint32_t(r.range(1, 9)); break;
                      case 1: in.b = uint32_t(r.range(1, 300)); break;
                      case 2: in.b = pick(r, kN); break;
                      default: in.b = uint32_t(r.range(12280, 12420)); break;
                  }
                  in.c = pick(r, kK);
                  fit_budget(r, in.a, &in.b, nullptr, &in.c, kKs, uint64_t(1) << 26);
                  in.d = uint32_t(r.below(2));
                  in.e = uint32_t(r.below(4));
                  in.f = r.chance(1, 2) ? 0u : 8u * uint32_t(r.range(1, 3));
                  in.g = uint32_t(r.below(2));
                  return in;
              },
              g_single, show_g) &&
          all;

    all = prop::check<GIn>(
              "F2 qkvg == 4 x r16 bitwise + rows-exact + parity vs gemv_exact", cfg,
              [](prop::Rng& r) {
                  static const uint32_t kQ[]  = {256, 2048, 4096, 40, 3072, 800};
                  static const uint32_t kKv[] = {128, 256, 24, 8, 1000};
                  GIn                   in;
                  in.seed = r.next_u64();
                  in.a    = pick_rows(r);
                  in.b    = r.chance(1, 3) ? uint32_t(r.range(1, 400)) : pick(r, kQ);
                  in.d    = r.chance(1, 3) ? uint32_t(r.range(1, 200)) : pick(r, kKv);
                  in.c    = pick(r, kK);
                  fit_budget(r, in.a, &in.b, &in.d, &in.c, kKs, uint64_t(1) << 24);
                  in.f = r.chance(2, 3) ? 0u : 8u * uint32_t(r.range(1, 2));
                  return in;
              },
              g_qkvg, show_g) &&
          all;

    all = prop::check<GIn>(
              "F3 gate_up_swiglu == r16 -> r16 -> swiglu_exact bitwise + rows-exact + FP64 parity", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = pick_rows(r);
                  switch (r.below(3)) {
                      case 0: in.b = uint32_t(r.range(1, 300)); break;
                      case 1: in.b = pick(r, kN); break;
                      default: in.b = uint32_t(r.range(12280, 12420)); break;
                  }
                  in.c = pick(r, kK);
                  // 2^25: keeps the 8x1 tiling (N >= 12288) at R = 64 with the smallest K.
                  fit_budget(r, in.a, &in.b, nullptr, &in.c, kKs, uint64_t(1) << 25);
                  in.e = uint32_t(r.below(4));
                  in.f = r.chance(2, 3) ? 0u : 8u * uint32_t(r.range(1, 2));
                  return in;
              },
              g_swiglu, show_g) &&
          all;

    all = prop::check<GIn>(
              "F4 lm_head_argmax == argmax_exact(r16) + lowest-id ties + NaN + rows-exact + parity vs gemv_exact", cfg,
              [](prop::Rng& r) {
                  static const uint32_t kOff[] = {0u, 101024u, 7u};
                  GIn                   in;
                  in.seed = r.next_u64();
                  in.a    = pick_rows(r);
                  switch (r.below(4)) {
                      case 0: in.b = uint32_t(r.range(1, 100)); break;
                      case 1: in.b = uint32_t(r.range(700, 1200)); break;   // 2x4
                      case 2: in.b = uint32_t(r.range(3000, 5000)); break;  // 4x2
                      default: in.b = uint32_t(r.range(12280, 13000)); break;  // 8x1
                  }
                  in.c = pick(r, kKs);
                  in.d = pick(r, kOff);
                  in.e = uint32_t(r.below(2));
                  return in;
              },
              g_lmhead, show_g) &&
          all;

    all = prop::check<GIn>(
              "F5 fused SwiGLU epilogue == mg_swiglu_exact bitwise (random + special BF16)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 1u << 16));
                  return in;
              },
              g_epilogue, show_g) &&
          all;
    return all;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 200);
    prop::print_banner("prop_mg_decode_fused", cfg);

    tally(cpu_props(cfg));

    Ctx    ctx;
    Status s = CudaDevice::create(&ctx.dev, 0);
    if (!s.ok() || ctx.dev == nullptr || ctx.dev->caps().sm_major < 8) {
        std::printf("SKIP: no usable CUDA device (%s) -- GPU properties not run\n", s.ok() ? "sm < 8.0" : s.message.c_str());
        std::printf("%s\n", g_failures == 0 ? "CPU PROPERTIES PASS" : "FAILED");
        return g_failures != 0 ? 1 : 77;
    }
    s = CudaStream::create(*ctx.dev, &ctx.s);
    if (!s.ok()) {
        std::fprintf(stderr, "CudaStream::create failed: %s\n", s.message.c_str());
        return 1;
    }
    std::printf("Device: %s (sm_%d%d)\n", ctx.dev->caps().name.c_str(), ctx.dev->caps().sm_major, ctx.dev->caps().sm_minor);
    g_ctx = &ctx;
    tally(gpu_props(cfg));
    g_ctx = nullptr;
    ctx.s.reset();
    ctx.dev.reset();

    if (g_failures == 0) {
        std::printf("=== ALL MUSE-GLIMMER FUSED DECODE PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
