// tests/property/prop_mg_prefill_mxf4.cpp — deterministic-seed randomized properties of the Muse-Glimmer-1.5 native
// sm_121a W4A4 prefill GEMM (src/models/muse_glimmer/kernels/mg_prefill_mxf4.hpp). Pure host C++20 (no CUDA headers):
// the GPU properties drive the public launchers through CudaDevice / CudaStream with managed buffers.
//
// CPU properties (always run, `--trials` / STATOR_PROP_TRIALS):
//   C1 scratch layout: rows_padded = round_up(rows, 128); every (row < rows_padded, kt, t) E2M1 span / scale word /
//      s_row lies inside its section; distinct (row, kt, t) never collide; T = 1 never larger than T = 2;
//      mg_nvfp4_prefill_mxf4_scratch_bytes == layout(T = 2).total
//   C2 eligibility predicates == their documented definition for random k / ldx / pointer alignments
// GPU properties (skipped with exit 77 when no sm_120+ device and every CPU property passed; min(trials, 16) each):
//   G1 accuracy (randomized M 1..2048, N 1..2100 incl. N % 8 != 0, K % 64 up to 9984, T 1 / 2, BF16 / F32 out, ldo /
//      ldx padding, out offset (pair stores off), forced / auto tile, scalar_scale 0.01..2, edge rows: zero, BF16
//      subnormal, huge, spike, +-Inf / NaN; weight scales normal / wide / subnormal + zero):
//        (a) quantizer: s_row form, codes 0 | 8..126, |x - x_hat| <= s_row s_{T-1}, padded rows zero
//        (b) GEMM vs the exact W4A4 math on x_hat (FP64): |y - ref| <= 2^-8 |ref| (BF16) + 2^-14 sum |x_hat w| s
//        (c) vs mg_nvfp4_gemv_exact (W4A16 contract, 16-row chunks): |y_mxf4 - y_gemv| <= s (sum |w| |x - x_hat|_bound
//            + 2^-14 (sum |x_hat w| + sum |x w|)) + 2^-22 |ref|; non-finite rows => all-NaN rows
//        (d) aggregate vs gemv on Gaussian trials (M N >= 1024, K >= 256): T1 rel <= 0.20, T2 rel <= 0.05
//   G2 invariance (bitwise): all 3 tile configs == auto; row subset [r0, r0 + m) == full call; one MgMxf4Rows feeding
//      two different weights == fresh quantization per weight; ldo padding never written
//   G3 metamorphic (bitwise, F32 out): x * 2^j (|j| <= 20, exact) => y * 2^j; -x => -y (zeros: either sign)
//   G4 T = 2 never worse than T = 1 per trial on Gaussian data (rel error vs gemv_exact, M N >= 1024)
//   G5 cuBLASLt cached fallback on random (incl. MXF4-ineligible K % 64 != 0, negative / NaN-free E4M3 scales) shapes
//      vs mg_nvfp4_gemv_exact (FP32 accumulation slack), bitwise repeatable, the repeat adds no cache miss
//   G6 guards: a random invalid argument => non-OK status and the output canary untouched
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure, 77 = no usable CUDA device (CPU properties passed).

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_prefill_mxf4.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stator;
using namespace stator::muse_glimmer::kernels;
namespace prop = stator::prop;

int g_failures = 0;
void tally(bool ok) {
    if (!ok) ++g_failures;
}
std::string fmt_u(const char* name, uint64_t v) { return std::string(name) + "=" + std::to_string(v) + " "; }

// ---------------------------------------------------------------------------------------------------------------------
// Host numerics
// ---------------------------------------------------------------------------------------------------------------------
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
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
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
struct LIn {
    uint32_t rows = 1, k = 64, terms = 2;
    uint64_t probe_seed = 0;
};

bool cpu_props(const prop::Config& cfg) {
    bool all = true;
    all = prop::check<LIn>(
              "C1 scratch layout: sections, no collisions, T1 <= T2", cfg,
              [](prop::Rng& r) {
                  LIn in;
                  static const uint32_t kRows[] = {1u, 2u, 63u, 64u, 65u, 127u, 128u, 129u, 2048u, kMgMaxPrefillRows};
                  in.rows       = r.chance(1, 2) ? pick(r, kRows) : uint32_t(r.range(1, kMgMaxPrefillRows));
                  in.k          = 64u * uint32_t(r.range(1, kMgMxf4MaxK / 64u));
                  in.terms      = uint32_t(r.range(1, 2));
                  in.probe_seed = r.next_u64();
                  return in;
              },
              [](const LIn& in, std::string* why) {
                  const MgMxf4Layout l = mg_nvfp4_prefill_mxf4_layout(in.rows, in.k, in.terms);
                  if (l.rows_padded % 128u != 0u || l.rows_padded < in.rows || l.rows_padded >= in.rows + 128u)
                      return *why = "rows_padded", false;
                  if (l.nkt != in.k / 64u || l.terms != in.terms || l.q_row_bytes < in.terms * in.k / 2u)
                      return *why = "nkt / terms / q_row_bytes", false;
                  if (mg_nvfp4_prefill_mxf4_layout(in.rows, in.k, 1).total > mg_nvfp4_prefill_mxf4_layout(in.rows, in.k, 2).total ||
                      mg_nvfp4_prefill_mxf4_scratch_bytes(in.rows, in.k) != mg_nvfp4_prefill_mxf4_layout(in.rows, in.k, 2).total)
                      return *why = "T1 > T2 or scratch_bytes != T2 total", false;
                  // Probe random (row, kt, t): every address inside its section, and (row, kt, t) -> address
                  // injective (a fresh key must map to a fresh E2M1 span AND a fresh scale word).
                  prop::Rng          r(in.probe_seed);
                  std::set<uint64_t> keys, q_seen, s_seen;
                  for (int i = 0; i < 512; ++i) {
                      // Bias rows into one 64-row block half of the time (slot permutation collisions live there).
                      const uint32_t row = r.chance(1, 2) ? uint32_t(r.below(l.rows_padded))
                                                          : uint32_t(std::min<uint64_t>(l.rows_padded - 1u, r.below(64)));
                      const uint32_t kt = uint32_t(r.below(l.nkt)), t = uint32_t(r.below(l.terms));
                      const uint64_t qo = mg_mxf4_q_offset(l, row, kt, t), so = mg_mxf4_s_offset(l, row, kt, t),
                                     ro = mg_mxf4_r_offset(l, row);
                      if (qo + 32u > l.s_off || qo < l.q_off) return *why = "q span outside its section", false;
                      if (so < l.s_off || so + 4u > l.r_off) return *why = "scale word outside its section", false;
                      if (ro < l.r_off || ro + 4u > l.total) return *why = "s_row outside its section", false;
                      if (qo % 32u != 0u || so % 4u != 0u) return *why = "alignment", false;
                      const uint64_t key     = (uint64_t(row) << 32) | (uint64_t(kt) << 1) | t;
                      const bool     new_key = keys.insert(key).second;
                      const bool     new_q   = q_seen.insert(qo).second;
                      const bool     new_s   = s_seen.insert(so).second;
                      if (new_key != new_q || new_key != new_s) return *why = "address collision", false;
                  }
                  return true;
              },
              [](const LIn& in) { return fmt_u("rows", in.rows) + fmt_u("k", in.k) + fmt_u("T", in.terms); }) &&
          all;

    struct EIn {
        uint32_t k = 64, ldx = 0, xa = 0, wa = 0, sa = 0, n = 1;
    };
    all = prop::check<EIn>(
              "C2 eligibility predicates == definition", cfg,
              [](prop::Rng& r) {
                  EIn in;
                  in.k   = r.chance(2, 3) ? 64u * uint32_t(r.range(1, 400)) : 16u * uint32_t(r.range(1, 1600));
                  in.ldx = r.chance(1, 3) ? 0u : in.k + uint32_t(r.range(0, 70)) - (r.chance(1, 8) ? 8u : 0u);
                  in.xa  = uint32_t(r.below(16)) & ~1u;
                  in.wa  = uint32_t(r.below(16));
                  in.sa  = uint32_t(r.below(8));
                  in.n   = uint32_t(r.below(3));
                  return in;
              },
              [](const EIn& in, std::string* why) {
                  alignas(64) static uint8_t base[256];
                  const uint16_t*            x = reinterpret_cast<const uint16_t*>(base + 64 + in.xa);
                  const MgNvfp4Weight        w{base + 64 + in.wa, base + 128 + in.sa, 1.0f, in.n, in.k};
                  const uint32_t             lx  = in.ldx == 0u ? in.k : in.ldx;
                  const bool kk = in.k >= 64u && in.k % 64u == 0u && in.k <= kMgMxf4MaxK;
                  const bool want_w = kk && in.n != 0u && in.wa % 16u == 0u && in.sa % 4u == 0u;
                  const bool want_x = kk && lx >= in.k && lx % 8u == 0u && in.xa % 16u == 0u;
                  if (mg_nvfp4_prefill_mxf4_eligible(w) != want_w) return *why = "weight predicate", false;
                  if (mg_nvfp4_prefill_mxf4_x_eligible(x, in.k, in.ldx) != want_x) return *why = "x predicate", false;
                  return true;
              },
              [](const EIn& in) {
                  return fmt_u("k", in.k) + fmt_u("ldx", in.ldx) + fmt_u("xa", in.xa) + fmt_u("wa", in.wa) +
                         fmt_u("sa", in.sa) + fmt_u("n", in.n);
              }) &&
          all;

    struct PIn {
        uint32_t rows = 1, rows_zero = 0;
    };
    all = prop::check<PIn>(
              "C3 pad32 CTA packing covers [0, rows_zero) exactly once, leaves [rows_zero, rows_padded) untouched", cfg,
              [](prop::Rng& r) {
                  PIn in;
                  in.rows = r.chance(1, 2) ? uint32_t(r.range(1, 64)) : uint32_t(r.range(1, 512));
                  const uint32_t rp = mg_nvfp4_prefill_mxf4_layout(in.rows, 64u, 1u).rows_padded;
                  switch (r.below(5)) {
                      case 0: in.rows_zero = 0u; break;
                      case 1: in.rows_zero = in.rows; break;
                      case 2: in.rows_zero = std::min(rp, (in.rows + 63u) & ~63u); break;
                      case 3: in.rows_zero = rp; break;
                      default: in.rows_zero = uint32_t(r.range(in.rows, rp)); break;
                  }
                  return in;
              },
              [](const PIn& in, std::string* why) {
                  const uint32_t rp   = mg_nvfp4_prefill_mxf4_layout(in.rows, 64u, 1u).rows_padded;
                  const uint32_t rz   = in.rows_zero == 0u ? rp : in.rows_zero;
                  const uint32_t grid = in.rows + (rz - in.rows + kMgMxf4PadRowsPerCta - 1u) / kMgMxf4PadRowsPerCta;
                  std::vector<uint32_t> hits(rp, 0u);
                  for (uint32_t cta = 0u; cta < grid; ++cta) {
                      if (cta < in.rows) {
                          ++hits[cta];
                      } else {
                          const uint32_t first = in.rows + (cta - in.rows) * kMgMxf4PadRowsPerCta;
                          const uint32_t last  = std::min(first + kMgMxf4PadRowsPerCta, rz);
                          if (first >= rz) return *why = "empty pad CTA launched", false;
                          for (uint32_t r = first; r < last; ++r) ++hits[r];
                      }
                  }
                  for (uint32_t r = 0u; r < rp; ++r) {
                      const uint32_t want = r < rz ? 1u : 0u;
                      if (hits[r] != want)
                          return *why = "row " + std::to_string(r) + " hits=" + std::to_string(hits[r]) +
                                        " want=" + std::to_string(want),
                                 false;
                  }
                  return true;
              },
              [](const PIn& in) { return fmt_u("rows", in.rows) + fmt_u("rows_zero", in.rows_zero); }) &&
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
bool ok_or(const Status& s, const char* what, std::string* why) {
    if (!s.ok()) *why = std::string(what) + ": " + s.message;
    return s.ok();
}

// Every GPU input carries its own seed; the properties rebuild the random tensors from it.
struct GIn {
    uint64_t seed = 0;
    uint32_t M = 1, N = 1, K = 64, T = 2;
    uint32_t f32 = 0, ldo_pad = 0, ldx_pad = 0, out_off = 0, tile = 0;  // tile: 0 auto, 1..3 => cfg 0..2
    uint32_t edge = 0, wmode = 0;  // edge: 0 none, 1 finite edge rows, 2 + non-finite rows; wmode: 0 normal, 1 wide,
                                   // 2 subnormal + zero scales
};
std::string show_g(const GIn& in) {
    return fmt_u("seed", in.seed) + fmt_u("M", in.M) + fmt_u("N", in.N) + fmt_u("K", in.K) + fmt_u("T", in.T) +
           fmt_u("f32", in.f32) + fmt_u("ldo_pad", in.ldo_pad) + fmt_u("ldx_pad", in.ldx_pad) +
           fmt_u("out_off", in.out_off) + fmt_u("tile", in.tile) + fmt_u("edge", in.edge) + fmt_u("wmode", in.wmode);
}

GIn gen_shape(prop::Rng& r, uint32_t max_k) {
    static const uint32_t kM[] = {1u, 2u, 3u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 255u,
                                  256u, 257u, 511u, 1000u, 1024u, 2047u, 2048u};
    static const uint32_t kN[] = {1u, 7u, 8u, 9u, 100u, 127u, 128u, 129u, 136u, 255u, 256u, 257u, 384u, 1000u, 1024u, 2056u};
    static const uint32_t kK[] = {64u, 128u, 192u, 256u, 2048u, 4096u, 6656u, 9984u};
    GIn in;
    in.seed = r.next_u64();
    in.M    = r.chance(2, 3) ? pick(r, kM) : uint32_t(r.range(1, 2048));
    in.N    = r.chance(2, 3) ? pick(r, kN) : uint32_t(r.range(1, 2100));
    in.K    = r.chance(1, 2) ? pick(r, kK) : 64u * uint32_t(r.range(1, 64));
    in.K    = std::min(in.K, max_k);
    // Bound the GPU + CPU-reference cost: M * N * K <= 2^32, M * K <= 2^23 (host decode).
    while (uint64_t(in.M) * in.N * in.K > (1ull << 32) || uint64_t(in.M) * in.K > (1ull << 23)) in.M = std::max(1u, in.M / 2u);
    in.T       = uint32_t(r.range(1, 2));
    in.f32     = uint32_t(r.below(2));
    in.ldo_pad = r.chance(1, 2) ? 0u : uint32_t(r.range(1, 9));
    in.ldx_pad = r.chance(1, 2) ? 0u : 8u * uint32_t(r.range(1, 9));
    in.out_off = r.chance(1, 4) ? 1u : 0u;
    in.tile    = uint32_t(r.below(4));
    in.edge    = r.chance(1, 2) ? 0u : uint32_t(r.range(1, 2));
    in.wmode   = r.chance(1, 2) ? 0u : uint32_t(r.range(1, 2));
    return in;
}

// Weights: every E2M1 code; scales per wmode (always non-negative, non-NaN: the UE4M3 precondition).
void fill_weights(prop::Rng& r, uint8_t* w, uint8_t* sb, uint32_t N, uint32_t K, uint32_t wmode) {
    r.fill(w, size_t(N) * K / 2u);
    for (size_t i = 0; i < size_t(N) * K / 16u; ++i) {
        uint32_t c = 0x28u + uint32_t(r.below(0x28));
        if (wmode == 1u) c = 0x08u + uint32_t(r.below(0x77));  // every normal code 0x08..0x7E
        if (wmode == 2u && r.chance(1, 3)) c = uint32_t(r.below(8));  // subnormal 0x01..0x07 or zero
        sb[i] = uint8_t(c);
    }
}
void fill_x(prop::Rng& r, uint16_t* x, uint32_t M, uint32_t K, uint32_t ldx, uint32_t edge, float scale) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < ldx; ++k) x[size_t(m) * ldx + k] = k < K ? f2bf(gauss(r) * scale) : uint16_t(0x7FC0u);
    }
    if (edge == 0u) return;
    for (uint32_t m = 0; m < M; ++m) {
        if (!r.chance(1, 4)) continue;
        uint16_t* row  = x + size_t(m) * ldx;
        const uint32_t kind = uint32_t(r.below(edge == 2u ? 7u : 5u));
        switch (kind) {
            case 0: {  // +-0
                for (uint32_t k = 0; k < K; ++k) row[k] = r.chance(1, 2) ? uint16_t(0x8000u) : uint16_t(0u);
                break;
            }
            case 1: {  // BF16 subnormals (row max < 2^-116 => s_row clamped at 2^-126)
                for (uint32_t k = 0; k < K; ++k) row[k] = uint16_t((r.next_u32() & 0x807Fu) | 1u);
                break;
            }
            case 2: {  // huge (1e30: sums stay finite for every weight-scale mode)
                for (uint32_t k = 0; k < K; ++k) row[k] = f2bf(gauss(r) * 1e30f);
                break;
            }
            case 3: {  // single spike over a tiny background
                for (uint32_t k = 0; k < K; ++k) row[k] = f2bf(gauss(r) * 1e-4f);
                row[r.below(K)] = f2bf(512.0f);
                break;
            }
            case 4: {  // sparse
                for (uint32_t k = 0; k < K; ++k) row[k] = r.chance(1, 16) ? f2bf(gauss(r)) : uint16_t(0u);
                break;
            }
            case 5: {  // +-Inf
                row[r.below(K)] = r.chance(1, 2) ? uint16_t(0x7F80u) : uint16_t(0xFF80u);
                break;
            }
            default: {  // NaN
                row[r.below(K)] = uint16_t(0x7FC3u);
                break;
            }
        }
    }
}

// Decoded scratch (host): x_hat (FP64), per-element bound, s_row. "" on success.
std::string decode(const uint8_t* scr, const MgMxf4Layout& l, std::vector<double>* xhat, std::vector<double>* eb,
                   std::vector<float>* srow) {
    const uint32_t T = l.terms, K = l.k;
    xhat->assign(size_t(l.rows) * K, 0.0);
    eb->assign(size_t(l.rows) * K, 0.0);
    srow->assign(l.rows, 0.0f);
    for (uint32_t r = 0; r < l.rows_padded; ++r) {
        float s_row;
        std::memcpy(&s_row, scr + mg_mxf4_r_offset(l, r), 4);
        const bool pad   = r >= l.rows;
        const bool quiet = pad || std::isnan(s_row) || s_row == 0.0f;
        if (pad && fbits(s_row) != 0u) return "padded row s_row != 0";
        if (!pad) (*srow)[r] = s_row;
        if (!quiet) {
            int ex = 0;
            if (std::frexp(s_row, &ex) != 0.5f || s_row < 0x1p-126f) return "s_row not a normal power of 2";
        }
        for (uint32_t kt = 0; kt < l.nkt; ++kt) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint8_t* sw = scr + mg_mxf4_s_offset(l, r, kt, t);
                const uint8_t* qb = scr + mg_mxf4_q_offset(l, r, kt, t);
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t code = sw[j];
                    if (code != 0u && (code < 8u || code > 126u)) return "scale code outside {0, 8..126}";
                    if (quiet && code != 0u) return "non-zero scale on a padded / zero / non-finite row";
                    for (uint32_t e = 0; e < 16u; ++e) {
                        const uint8_t  byte = qb[j * 8u + e / 2u];
                        const uint32_t nib  = (e & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 15u);
                        if (quiet && (nib & 7u) != 0u) return "non-zero E2M1 on a padded / zero / non-finite row";
                        if (pad || std::isnan(s_row)) continue;
                        const size_t i = size_t(r) * K + kt * 64u + j * 16u + e;
                        (*xhat)[i] += double(s_row) * double(mg_e2m1_value(nib)) * double(mg_mxf4_ue4m3_value(code));
                        if (t + 1u == T)
                            (*eb)[i] = double(s_row) * (double(mg_mxf4_ue4m3_value(code)) * (1.0 + 0x1p-20) + 0x1p-140);
                    }
                }
            }
        }
    }
    return "";
}

std::vector<uint32_t> sample(prop::Rng& r, uint32_t n, uint32_t cap) {
    std::vector<uint32_t> v;
    if (n <= cap) {
        for (uint32_t i = 0; i < n; ++i) v.push_back(i);
        return v;
    }
    v.push_back(0u);
    v.push_back(n - 1u);
    while (v.size() < cap) v.push_back(uint32_t(r.below(n)));
    return v;
}

// =====================================================================================================================
// G1 accuracy
// =====================================================================================================================
bool g_accuracy(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t M = in.M, N = in.N, K = in.K, T = in.T, ldx = K + in.ldx_pad, ldo = N + in.ldo_pad;
    const bool     f32 = in.f32 != 0u;
    const uint64_t es  = f32 ? 4u : 2u;
    const float    ss  = unif(r, 0.01f, 2.0f);
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    HBuf           x, w, sb, scr, out, o32, ref;
    if (!alloc(uint64_t(M) * ldx * 2u, &x) || !alloc(uint64_t(N) * K / 2u, &w) || !alloc(uint64_t(N) * K / 16u, &sb) ||
        !alloc(sbytes, &scr) || !alloc((uint64_t(M) * ldo + in.out_off) * es, &out) ||
        !alloc(uint64_t(M) * N * 4u, &o32) || !alloc(uint64_t(M) * N * 4u, &ref))
        return *why = "alloc", false;
    fill_weights(r, w.h<uint8_t>(), sb.h<uint8_t>(), N, K, in.wmode);
    fill_x(r, x.h<uint16_t>(), M, K, ldx, in.edge, 1.0f);
    std::memset(scr.h<uint8_t>(), 0xCD, size_t(sbytes));
    std::memset(out.h<uint8_t>(), 0xA5, size_t(out.bytes));
    const MgNvfp4Weight W{w.d<const uint8_t>(), sb.d<const uint8_t>(), ss, N, K};
    void*               outp = out.d<uint8_t>() + in.out_off * es;
    MgMxf4Rows          a{};
    if (!ok_or(mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>(), M, K, T, scr.d<void>(), sbytes, &a, ldx),
               "quant", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, W, outp, f32 ? DType::F32 : DType::BF16, ldo, int(in.tile) - 1),
               "gemm", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, W, o32.d<void>(), DType::F32), "gemm f32", why))
        return false;
    if (in.ldx_pad == 0u) {  // gemv_exact needs dense x rows
        for (uint32_t r0 = 0; r0 < M; r0 += kMgMaxRows) {
            const uint32_t R = std::min(kMgMaxRows, M - r0);
            if (!ok_or(mg_nvfp4_gemv_exact(st(), x.d<const uint16_t>() + uint64_t(r0) * K, W,
                                           ref.d<float>() + uint64_t(r0) * N, DType::F32, R),
                       "gemv_exact", why))
                return false;
        }
    }
    if (!sync(why)) return false;

    std::vector<double> xhat, eb;
    std::vector<float>  srow;
    if (const std::string e = decode(scr.h<uint8_t>(), a.layout, &xhat, &eb, &srow); !e.empty()) return *why = e, false;
    // (a) quantizer vs x
    for (uint32_t m = 0; m < M; ++m) {
        double amax = 0.0;
        bool   nf   = false;
        for (uint32_t k = 0; k < K; ++k) {
            const float v = bf2f(x.h<uint16_t>()[size_t(m) * ldx + k]);
            if (!std::isfinite(v)) nf = true;
            else amax = std::max(amax, double(std::fabs(v)));
        }
        if (nf) {
            if (!std::isnan(srow[m])) return *why = "non-finite row without NaN s_row", false;
            continue;
        }
        if (amax == 0.0) {
            if (fbits(srow[m]) != 0u) return *why = "zero row with s_row != +0", false;
            continue;
        }
        const double ratio = amax / double(srow[m]);
        if (!(ratio <= 1024.0) || (!(ratio > 512.0) && srow[m] != 0x1p-126f))
            return *why = "amax / s_row = " + std::to_string(ratio) + " at row " + std::to_string(m), false;
        for (uint32_t k = 0; k < K; ++k) {
            const size_t i = size_t(m) * K + k;
            if (!(std::fabs(double(bf2f(x.h<uint16_t>()[size_t(m) * ldx + k])) - xhat[i]) <= eb[i]))
                return *why = "|x - x_hat| > s_row s_{T-1} at (" + std::to_string(m) + ", " + std::to_string(k) + ")", false;
        }
    }
    // ldo padding / out_off prefix never written.
    for (uint64_t b = 0; b < in.out_off * es; ++b)
        if (out.h<uint8_t>()[b] != 0xA5u) return *why = "bytes before out written", false;
    for (uint32_t m = 0; m < M; ++m)
        for (uint64_t b = uint64_t(N) * es; b < uint64_t(ldo) * es; ++b)
            if (out.h<uint8_t>()[(in.out_off + uint64_t(m) * ldo) * es + b] != 0xA5u) return *why = "ldo padding written", false;
    // (b) vs exact W4A4 math, (c) vs gemv_exact.
    std::vector<double> wrow(K), wabs(K);
    const std::vector<uint32_t> rows = sample(r, M, 40), cols = sample(r, N, 40);
    const bool gauss_trial = in.edge == 0u;
    double     e2 = 0.0, r2 = 0.0;
    for (const uint32_t n : cols) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint8_t  byte = w.h<uint8_t>()[size_t(n) * (K / 2u) + k / 2u];
            wrow[k] = double(mg_e2m1_value((k & 1u) ? (byte >> 4) : (byte & 15u))) *
                      double(mg_e4m3_value(sb.h<uint8_t>()[size_t(n) * (K / 16u) + k / 16u]));
            wabs[k] = std::fabs(wrow[k]);
        }
        for (const uint32_t m : rows) {
            const uint64_t oi  = in.out_off + uint64_t(m) * ldo + n;
            const double   got = f32 ? double(out.h<float>()[oi]) : double(bf2f(out.h<uint16_t>()[oi]));
            const double   g32 = double(o32.h<float>()[size_t(m) * N + n]);
            if (std::isnan(srow[m])) {
                if (!std::isnan(got) || !std::isnan(g32)) return *why = "non-finite row => output not NaN", false;
                continue;
            }
            double s = 0.0, sa = 0.0, sx = 0.0, sb_ = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double xh = xhat[size_t(m) * K + k];
                s += xh * wrow[k];
                sa += std::fabs(xh * wrow[k]);
                sx += std::fabs(double(bf2f(x.h<uint16_t>()[size_t(m) * ldx + k])) * wrow[k]);
                sb_ += wabs[k] * eb[size_t(m) * K + k];
            }
            const double ref_q = s * ss;
            const double tol_b = std::ldexp(std::fabs(ref_q), f32 ? -20 : -8) + std::ldexp(sa * ss, -14) + 1e-37;
            if (!(std::fabs(got - ref_q) <= tol_b))
                return *why = "gemm vs exact W4A4: (" + std::to_string(m) + ", " + std::to_string(n) + ") got " +
                              std::to_string(got) + " ref " + std::to_string(ref_q), false;
            if (in.ldx_pad == 0u) {
                const double gv  = double(ref.h<float>()[size_t(m) * N + n]);
                const double tol = ss * (sb_ + std::ldexp(sa + sx, -14)) + std::ldexp(std::fabs(gv), -22) + 1e-37;
                if (!(std::fabs(g32 - gv) <= tol))
                    return *why = "mxf4 vs gemv_exact beyond the quantization bound at (" + std::to_string(m) + ", " +
                                  std::to_string(n) + ") mxf4 " + std::to_string(g32) + " gemv " + std::to_string(gv),
                           false;
                e2 += (g32 - gv) * (g32 - gv);
                r2 += gv * gv;
            }
        }
    }
    // (d) aggregate accuracy on Gaussian trials with enough statistics.
    if (gauss_trial && in.ldx_pad == 0u && uint64_t(M) * N >= 1024u && K >= 256u && r2 > 0.0) {
        const double rel = std::sqrt(e2 / r2);
        if (!(rel <= (T == 1u ? 0.20 : 0.05)))
            return *why = "rel-Frobenius vs gemv_exact " + std::to_string(rel) + " (T " + std::to_string(T) + ")", false;
    }
    return true;
}

// =====================================================================================================================
// G2 invariance (tiles, row subsets, quantize-once reuse)
// =====================================================================================================================
bool g_invariance(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t M = in.M, N = in.N, K = in.K, T = in.T, ldo = N + in.ldo_pad;
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    HBuf           x, w, sb, w2, sb2, scr, o[4], ob, oc;
    if (!alloc(uint64_t(M) * K * 2u, &x) || !alloc(uint64_t(N) * K / 2u, &w) || !alloc(uint64_t(N) * K / 16u, &sb) ||
        !alloc(uint64_t(N) * K / 2u, &w2) || !alloc(uint64_t(N) * K / 16u, &sb2) || !alloc(sbytes, &scr) ||
        !alloc(uint64_t(M) * ldo * 2u, &o[0]) || !alloc(uint64_t(M) * ldo * 2u, &o[1]) ||
        !alloc(uint64_t(M) * ldo * 2u, &o[2]) || !alloc(uint64_t(M) * ldo * 2u, &o[3]) ||
        !alloc(uint64_t(M) * ldo * 2u, &ob) || !alloc(uint64_t(M) * ldo * 2u, &oc))
        return *why = "alloc", false;
    fill_weights(r, w.h<uint8_t>(), sb.h<uint8_t>(), N, K, in.wmode);
    fill_weights(r, w2.h<uint8_t>(), sb2.h<uint8_t>(), N, K, 0u);
    fill_x(r, x.h<uint16_t>(), M, K, K, in.edge, 1.0f);
    const MgNvfp4Weight W{w.d<const uint8_t>(), sb.d<const uint8_t>(), 0.75f, N, K};
    const MgNvfp4Weight W2{w2.d<const uint8_t>(), sb2.d<const uint8_t>(), 1.25f, N, K};
    MgMxf4Rows          a{};
    if (!ok_or(mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>(), M, K, T, scr.d<void>(), sbytes, &a), "quant", why))
        return false;
    for (int c = 0; c < 4; ++c) {
        std::memset(o[c].h<uint8_t>(), 0x5A, size_t(o[c].bytes));
        if (!ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, W, o[c].d<void>(), DType::BF16, ldo, c - 1), "gemm tile", why))
            return false;
    }
    if (!ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, W2, ob.d<void>(), DType::BF16, ldo), "gemm W2 shared", why)) return false;
    if (!sync(why)) return false;
    for (int c = 1; c < 4; ++c)
        if (std::memcmp(o[c].h<uint8_t>(), o[0].h<uint8_t>(), size_t(o[0].bytes)) != 0)
            return *why = "tile config " + std::to_string(c - 1) + " != auto (bitwise)", false;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t c = N; c < ldo; ++c)
            if (o[0].h<uint16_t>()[size_t(m) * ldo + c] != 0x5A5Au) return *why = "ldo padding written", false;
    // Fresh quantization for W2 == shared MgMxf4Rows.
    HBuf scr2;
    if (!alloc(sbytes, &scr2)) return *why = "alloc", false;
    if (!ok_or(mg_nvfp4_prefill_mxf4(st(), x.d<const uint16_t>(), W2, oc.d<void>(), DType::BF16, M, T, scr2.d<void>(),
                                     sbytes, ldo),
               "convenience", why) ||
        !sync(why))
        return false;
    for (uint32_t m = 0; m < M; ++m)
        if (std::memcmp(oc.h<uint16_t>() + size_t(m) * ldo, ob.h<uint16_t>() + size_t(m) * ldo, size_t(N) * 2u) != 0)
            return *why = "quantize-once reuse != fresh quantization (bitwise)", false;
    // Row subset.
    const uint32_t r0 = uint32_t(r.below(M)), m = uint32_t(r.range(1, M - r0));
    const uint64_t s3 = mg_nvfp4_prefill_mxf4_scratch_bytes(m, K, T);
    HBuf           scr3, o3;
    if (!alloc(s3, &scr3) || !alloc(uint64_t(m) * ldo * 2u, &o3)) return *why = "alloc", false;
    MgMxf4Rows a3{};
    if (!ok_or(mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>() + uint64_t(r0) * K, m, K, T, scr3.d<void>(),
                                                s3, &a3),
               "quant subset", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a3, W, o3.d<void>(), DType::BF16, ldo, int(r.below(4)) - 1),
               "gemm subset", why) ||
        !sync(why))
        return false;
    for (uint32_t i = 0; i < m; ++i)
        if (std::memcmp(o3.h<uint16_t>() + size_t(i) * ldo, o[0].h<uint16_t>() + size_t(r0 + i) * ldo, size_t(N) * 2u) != 0)
            return *why = "row subset [" + std::to_string(r0) + ", +" + std::to_string(m) + ") != full call (bitwise)", false;
    return true;
}

// =====================================================================================================================
// G3 metamorphic: power-of-2 row scaling and negation (F32 out)
// =====================================================================================================================
bool g_metamorphic(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t M = in.M, N = in.N, K = in.K, T = in.T;
    const int      j = int(r.range(0, 40)) - 20;
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    HBuf           x, xs, xn, w, sb, s1, s2, s3, y, ys, yn;
    if (!alloc(uint64_t(M) * K * 2u, &x) || !alloc(uint64_t(M) * K * 2u, &xs) || !alloc(uint64_t(M) * K * 2u, &xn) ||
        !alloc(uint64_t(N) * K / 2u, &w) || !alloc(uint64_t(N) * K / 16u, &sb) || !alloc(sbytes, &s1) ||
        !alloc(sbytes, &s2) || !alloc(sbytes, &s3) || !alloc(uint64_t(M) * N * 4u, &y) ||
        !alloc(uint64_t(M) * N * 4u, &ys) || !alloc(uint64_t(M) * N * 4u, &yn))
        return *why = "alloc", false;
    fill_weights(r, w.h<uint8_t>(), sb.h<uint8_t>(), N, K, in.wmode);
    fill_x(r, x.h<uint16_t>(), M, K, K, 0u, 1.0f);
    for (uint64_t i = 0; i < uint64_t(M) * K; ++i) {
        const uint16_t v = x.h<uint16_t>()[i];
        xs.h<uint16_t>()[i] = f2bf(std::ldexp(bf2f(v), j));  // exact: |x| in normal BF16 range, |j| <= 20
        xn.h<uint16_t>()[i] = uint16_t(v ^ 0x8000u);
    }
    const MgNvfp4Weight W{w.d<const uint8_t>(), sb.d<const uint8_t>(), 0.5f, N, K};
    if (!ok_or(mg_nvfp4_prefill_mxf4(st(), x.d<const uint16_t>(), W, y.d<void>(), DType::F32, M, T, s1.d<void>(), sbytes),
               "y", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4(st(), xs.d<const uint16_t>(), W, ys.d<void>(), DType::F32, M, T, s2.d<void>(), sbytes),
               "y scaled", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4(st(), xn.d<const uint16_t>(), W, yn.d<void>(), DType::F32, M, T, s3.d<void>(), sbytes),
               "y negated", why) ||
        !sync(why))
        return false;
    for (uint64_t i = 0; i < uint64_t(M) * N; ++i) {
        const float a = y.h<float>()[i], b = ys.h<float>()[i], c = yn.h<float>()[i];
        const float want = std::ldexp(a, j);
        // Exact unless the scaled result leaves the normal range (then compare loosely).
        const bool normal = std::fabs(want) >= 0x1p-120f && std::fabs(want) <= 0x1p120f && std::fabs(a) >= 0x1p-120f;
        if (normal && fbits(b) != fbits(want))
            return *why = "x * 2^" + std::to_string(j) + " != y * 2^" + std::to_string(j) + " (bitwise) at " +
                          std::to_string(i), false;
        if (!(c == -a)) return *why = "-x != -y at " + std::to_string(i), false;
    }
    return true;
}

// =====================================================================================================================
// G4 T = 2 never worse than T = 1 (Gaussian data, enough statistics)
// =====================================================================================================================
bool g_terms_order(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t M = std::min(in.M, 64u), N = std::max(in.N, 1024u / std::max(M, 1u) + 1u), K = std::max(in.K, 256u);
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K);
    HBuf           x, w, sb, scr, y1, y2, ref;
    if (!alloc(uint64_t(M) * K * 2u, &x) || !alloc(uint64_t(N) * K / 2u, &w) || !alloc(uint64_t(N) * K / 16u, &sb) ||
        !alloc(sbytes, &scr) || !alloc(uint64_t(M) * N * 4u, &y1) || !alloc(uint64_t(M) * N * 4u, &y2) ||
        !alloc(uint64_t(M) * N * 4u, &ref))
        return *why = "alloc", false;
    fill_weights(r, w.h<uint8_t>(), sb.h<uint8_t>(), N, K, in.wmode == 2u ? 0u : in.wmode);
    fill_x(r, x.h<uint16_t>(), M, K, K, 0u, unif(r, 0.01f, 100.0f));
    const MgNvfp4Weight W{w.d<const uint8_t>(), sb.d<const uint8_t>(), 1.0f, N, K};
    for (uint32_t r0 = 0; r0 < M; r0 += kMgMaxRows) {
        if (!ok_or(mg_nvfp4_gemv_exact(st(), x.d<const uint16_t>() + uint64_t(r0) * K, W, ref.d<float>() + uint64_t(r0) * N,
                                       DType::F32, std::min(kMgMaxRows, M - r0)),
                   "gemv_exact", why))
            return false;
    }
    if (!ok_or(mg_nvfp4_prefill_mxf4(st(), x.d<const uint16_t>(), W, y1.d<void>(), DType::F32, M, 1, scr.d<void>(), sbytes),
               "T1", why) ||
        !sync(why) ||
        !ok_or(mg_nvfp4_prefill_mxf4(st(), x.d<const uint16_t>(), W, y2.d<void>(), DType::F32, M, 2, scr.d<void>(), sbytes),
               "T2", why) ||
        !sync(why))
        return false;
    double e1 = 0.0, e2 = 0.0, rr = 0.0;
    for (uint64_t i = 0; i < uint64_t(M) * N; ++i) {
        const double g = ref.h<float>()[i];
        e1 += (y1.h<float>()[i] - g) * (y1.h<float>()[i] - g);
        e2 += (y2.h<float>()[i] - g) * (y2.h<float>()[i] - g);
        rr += g * g;
    }
    if (!(e2 < e1)) return *why = "T2 error " + std::to_string(e2) + " >= T1 error " + std::to_string(e1), false;
    if (rr > 0.0 && !(std::sqrt(e1 / rr) <= 0.20 && std::sqrt(e2 / rr) <= 0.05))
        return *why = "rel T1 " + std::to_string(std::sqrt(e1 / rr)) + " / T2 " + std::to_string(std::sqrt(e2 / rr)), false;
    return true;
}

// =====================================================================================================================
// G5 cuBLASLt cached fallback
// =====================================================================================================================
bool g_cublaslt(const GIn& in, std::string* why) {
    void* lt = g_ctx->dev->cublaslt_handle();
    if (lt == nullptr) return true;  // reported once in gpu_props
    prop::Rng      r(in.seed);
    const uint32_t M = std::min(in.M, 300u), N = in.N, K = 16u * uint32_t(r.range(1, 160)), ldo = N + in.ldo_pad;
    const bool     f32 = in.f32 != 0u;
    const uint64_t es  = f32 ? 4u : 2u;
    const uint32_t tile_rows = r.chance(1, 2) ? N : 16u * uint32_t(r.range(1, 8));
    const uint64_t wsb = mg_nvfp4_gemm_prefill_scratch_bytes(std::min(tile_rows, N) + (N < 16u ? 16u : 0u), K);
    HBuf           x, w, sb, wscr, lws, o1, o2, ref;
    if (!alloc(uint64_t(M) * K * 2u, &x) || !alloc(uint64_t(N) * K / 2u, &w) || !alloc(uint64_t(N) * K / 16u, &sb) ||
        !alloc(wsb, &wscr) || !alloc(4u << 20, &lws) || !alloc(uint64_t(M) * ldo * es, &o1) ||
        !alloc(uint64_t(M) * ldo * es, &o2) || !alloc(uint64_t(M) * N * 4u, &ref))
        return *why = "alloc", false;
    r.fill(w.h<uint8_t>(), size_t(uint64_t(N) * K / 2u));
    for (uint64_t i = 0; i < uint64_t(N) * K / 16u; ++i) {
        uint32_t c = uint32_t(r.below(0x7F));  // any non-NaN E4M3 incl. subnormal
        if (r.chance(1, 4)) c |= 0x80u;        // negative scales are fine on this path
        sb.h<uint8_t>()[i] = uint8_t(c);
    }
    fill_x(r, x.h<uint16_t>(), M, K, K, 0u, 1.0f);
    std::memset(o1.h<uint8_t>(), 0xA5, size_t(o1.bytes));
    std::memset(o2.h<uint8_t>(), 0xA5, size_t(o2.bytes));
    const float         ss = unif(r, 0.01f, 2.0f);
    const MgNvfp4Weight W{w.d<const uint8_t>(), sb.d<const uint8_t>(), ss, N, K};
    const DType         dt = f32 ? DType::F32 : DType::BF16;
    for (uint32_t r0 = 0; r0 < M; r0 += kMgMaxRows) {
        if (!ok_or(mg_nvfp4_gemv_exact(st(), x.d<const uint16_t>() + uint64_t(r0) * K, W, ref.d<float>() + uint64_t(r0) * N,
                                       DType::F32, std::min(kMgMaxRows, M - r0)),
                   "gemv_exact", why))
            return false;
    }
    const Status s1 = mg_nvfp4_prefill_cublaslt_cached(st(), lt, x.d<const uint16_t>(), W, o1.d<void>(), dt, M,
                                                       wscr.d<uint16_t>(), wsb, lws.d<void>(), lws.bytes, ldo);
    if (s1.code == ErrorCode::Unsupported) return true;  // cuBLASLt found no algorithm: documented outcome
    if (!ok_or(s1, "cached #1", why) || !sync(why)) return false;
    uint64_t m1 = 0, m2 = 0;
    mg_nvfp4_prefill_cublaslt_cache_stats(nullptr, &m1, nullptr);
    if (!ok_or(mg_nvfp4_prefill_cublaslt_cached(st(), lt, x.d<const uint16_t>(), W, o2.d<void>(), dt, M,
                                                wscr.d<uint16_t>(), wsb, lws.d<void>(), lws.bytes, ldo),
               "cached #2", why) ||
        !sync(why))
        return false;
    mg_nvfp4_prefill_cublaslt_cache_stats(nullptr, &m2, nullptr);
    if (m2 != m1) return *why = "repeat call missed the plan cache", false;
    if (std::memcmp(o1.h<uint8_t>(), o2.h<uint8_t>(), size_t(o1.bytes)) != 0) return *why = "not bitwise repeatable", false;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint64_t b = uint64_t(N) * es; b < uint64_t(ldo) * es; ++b)
            if (o1.h<uint8_t>()[uint64_t(m) * ldo * es + b] != 0xA5u) return *why = "ldo padding written", false;
        for (uint32_t n = 0; n < N; ++n) {
            double mag = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const uint8_t byte = w.h<uint8_t>()[size_t(n) * (K / 2u) + k / 2u];
                mag += std::fabs(double(bf2f(x.h<uint16_t>()[size_t(m) * K + k])) *
                                 double(mg_e2m1_value((k & 1u) ? (byte >> 4) : (byte & 15u))) *
                                 double(mg_e4m3_value(sb.h<uint8_t>()[size_t(n) * (K / 16u) + k / 16u])));
            }
            const double gv  = ref.h<float>()[size_t(m) * N + n];
            const size_t oi  = size_t(m) * ldo + n;
            const double got = f32 ? double(o1.h<float>()[oi]) : double(bf2f(o1.h<uint16_t>()[oi]));
            // Two FP32 accumulations of K terms in different orders: each within (K - 1) 2^-24 sum |.|.
            const double tol = ss * mag * double(K + 4u) * 0x1p-23 + (f32 ? 0.0 : std::ldexp(std::fabs(gv), -8)) + 1e-30;
            if (!(std::fabs(got - gv) <= tol))
                return *why = "cublaslt_cached vs gemv_exact at (" + std::to_string(m) + ", " + std::to_string(n) + ")", false;
        }
    }
    return true;
}

// =====================================================================================================================
// G6 guards: random invalid argument => non-OK, output untouched
// =====================================================================================================================
bool g_guards(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t M = std::min(in.M, 64u), N = std::max(in.N, 8u), K = std::min(in.K, 1024u);
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K);
    HBuf           x, w, sb, scr, o;
    if (!alloc(uint64_t(M) * K * 2u + 64u, &x) || !alloc(uint64_t(N) * K / 2u + 64u, &w) ||
        !alloc(uint64_t(N) * K / 16u + 64u, &sb) || !alloc(sbytes + 256u, &scr) || !alloc(uint64_t(M) * N * 4u + 64u, &o))
        return *why = "alloc", false;
    fill_weights(r, w.h<uint8_t>(), sb.h<uint8_t>(), N, K, 0u);
    fill_x(r, x.h<uint16_t>(), M, K, K, 0u, 1.0f);
    std::memset(o.h<uint8_t>(), 0xA5, size_t(o.bytes));
    MgNvfp4Weight W{w.d<const uint8_t>(), sb.d<const uint8_t>(), 1.0f, N, K};
    const uint16_t* xp    = x.d<const uint16_t>();
    void*           sp    = scr.d<void>();
    uint64_t        sbn   = sbytes;
    void*           op    = o.d<void>();
    uint32_t        rows  = M, terms = 2, ldo = 0, ldx = 0;
    DType           dt    = DType::F32;
    const uint32_t  which = uint32_t(r.below(11));
    switch (which) {
        case 0: terms = 3; break;
        case 1: rows = kMgMaxPrefillRows + 1u + uint32_t(r.below(100)); break;
        case 2: sbn = sbytes - 1u - r.below(64); break;
        case 3: sp = scr.d<uint8_t>() + 4u * (1u + r.below(3)); break;
        case 4: xp = x.d<const uint16_t>() + 1u + r.below(7); break;
        case 5: W.w = w.d<const uint8_t>() + 1u + r.below(15); break;
        case 6: W.s_block = sb.d<const uint8_t>() + 1u + r.below(3); break;
        case 7: ldo = N - 1u; break;
        case 8: dt = r.chance(1, 2) ? DType::F16 : DType::I32; break;
        case 9: op = o.d<uint8_t>() + 1u + r.below(3); break;
        default: ldx = K + 1u + uint32_t(r.below(7)); break;
    }
    const Status s = mg_nvfp4_prefill_mxf4(st(), xp, W, op, dt, rows, terms, sp, sbn, ldo, ldx);
    if (s.ok()) return *why = "invalid argument #" + std::to_string(which) + " accepted", false;
    if (!sync(why)) return false;
    for (uint64_t b = 0; b < o.bytes; ++b)
        if (o.h<uint8_t>()[b] != 0xA5u) return *why = "output written on rejection #" + std::to_string(which), false;
    return true;
}

// =====================================================================================================================
// G7 Wave G11: rows_zero + pad32 + 256x3 variant + uint4 zero-fill (0-bit live/padded parity + sentinel untouched)
// =====================================================================================================================
struct RzIn {
    uint64_t seed      = 0;
    uint32_t R         = 1;
    uint32_t K         = 64;
    uint32_t T         = 2;
    uint32_t rows_zero = 64;
    uint32_t kind      = 0;  // 0 quant_rows, 1 centered_rmsnorm+quant, 2 swiglu+quant, 3 attn_gate+quant
};
std::string show_rz(const RzIn& in) {
    return fmt_u("seed", in.seed) + fmt_u("R", in.R) + fmt_u("K", in.K) + fmt_u("T", in.T) +
           fmt_u("rows_zero", in.rows_zero) + fmt_u("kind", in.kind);
}

bool check_rz_scratch(const uint8_t* s_ref, const uint8_t* s_got, const MgMxf4Layout& l, uint32_t R, uint32_t rz,
                      uint8_t sent, std::string* why) {
    const uint32_t q_live_bytes = l.terms * (l.k / 2u);
    const uint32_t sent32       = uint32_t(sent) * 0x01010101u;
    for (uint32_t r = 0u; r < l.rows_padded; ++r) {
        const uint8_t* qr = s_ref + l.q_off + uint64_t(r) * l.q_row_bytes;
        const uint8_t* qg = s_got + l.q_off + uint64_t(r) * l.q_row_bytes;
        uint32_t       rr = 0u, rg = 0u;
        std::memcpy(&rr, s_ref + mg_mxf4_r_offset(l, r), 4u);
        std::memcpy(&rg, s_got + mg_mxf4_r_offset(l, r), 4u);
        if (r < rz) {
            if (std::memcmp(qr, qg, q_live_bytes) != 0)
                return *why = "q mismatch at row " + std::to_string(r), false;
            if (rr != rg) return *why = "row_scale mismatch at row " + std::to_string(r), false;
            if (r >= R) {
                for (uint32_t b = 0u; b < q_live_bytes; ++b) {
                    if (qg[b] != 0u) return *why = "padded q non-zero at row " + std::to_string(r), false;
                }
                if (rg != 0u) return *why = "padded row_scale non-zero at row " + std::to_string(r), false;
            }
            for (uint32_t kt = 0u; kt < l.nkt; ++kt) {
                for (uint32_t t = 0u; t < l.terms; ++t) {
                    uint32_t sr = 0u, sg = 0u;
                    std::memcpy(&sr, s_ref + mg_mxf4_s_offset(l, r, kt, t), 4u);
                    std::memcpy(&sg, s_got + mg_mxf4_s_offset(l, r, kt, t), 4u);
                    if (sr != sg) return *why = "scale mismatch at row " + std::to_string(r), false;
                    if (r >= R && sg != 0u) return *why = "padded scale non-zero at row " + std::to_string(r), false;
                }
            }
        } else {
            for (uint32_t b = 0u; b < q_live_bytes; ++b) {
                if (qg[b] != sent)
                    return *why = "sentinel overwritten in q at row " + std::to_string(r), false;
            }
            if (rg != sent32) return *why = "sentinel overwritten in row_scale at row " + std::to_string(r), false;
            for (uint32_t kt = 0u; kt < l.nkt; ++kt) {
                for (uint32_t t = 0u; t < l.terms; ++t) {
                    uint32_t sg = 0u;
                    std::memcpy(&sg, s_got + mg_mxf4_s_offset(l, r, kt, t), 4u);
                    if (sg != sent32)
                        return *why = "sentinel overwritten in scale at row " + std::to_string(r), false;
                }
            }
        }
    }
    return true;
}

bool g_rows_zero(const RzIn& in, std::string* why) {
    prop::Rng          r(in.seed);
    const uint32_t     R = in.R, K = in.K, T = in.T;
    const MgMxf4Layout l      = mg_nvfp4_prefill_mxf4_layout(R, K, T);
    const uint32_t     rz     = in.rows_zero == 0u ? l.rows_padded : in.rows_zero;
    const uint64_t     sbytes = l.total;
    constexpr uint8_t  kSent  = 0xA5u;
    HBuf               x, y, w, s_ref, s_rz, s_bad;
    if (!alloc(uint64_t(R) * K * 2u, &x) || !alloc(uint64_t(R) * K * 2u, &y) || !alloc(uint64_t(K) * 2u, &w) ||
        !alloc(sbytes, &s_ref) || !alloc(sbytes, &s_rz) || !alloc(sbytes, &s_bad))
        return *why = "alloc", false;
    fill_x(r, x.h<uint16_t>(), R, K, K, 2u, 1.5f);
    fill_x(r, y.h<uint16_t>(), R, K, K, 2u, 1.5f);
    for (uint32_t i = 0u; i < K; ++i) w.h<uint16_t>()[i] = f2bf(gauss(r) * 0.25f);
    std::memset(s_ref.h<uint8_t>(), kSent, size_t(sbytes));
    std::memset(s_rz.h<uint8_t>(), kSent, size_t(sbytes));
    std::memset(s_bad.h<uint8_t>(), kSent, size_t(sbytes));

    MgMxf4Rows a_ref{}, a_rz{}, a_bad{};
    if (in.kind == 0u) {
        if (!ok_or(mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>(), R, K, T, s_ref.d<void>(), sbytes,
                                                    &a_ref, 0u, 0u),
                   "quant ref", why) ||
            !ok_or(mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>(), R, K, T, s_rz.d<void>(), sbytes,
                                                    &a_rz, 0u, in.rows_zero),
                   "quant rz", why))
            return false;
        const uint32_t bad_rz = R > 1u ? (R - 1u) : (l.rows_padded + 1u);
        if (mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>(), R, K, T, s_bad.d<void>(), sbytes, &a_bad, 0u,
                                             bad_rz)
                .code != ErrorCode::InvalidArgument)
            return *why = "invalid rows_zero accepted (quant_rows)", false;
    } else if (in.kind == 1u) {
        if (!ok_or(mg_centered_rmsnorm_mxf4_quant_rows(st(), x.d<const uint16_t>(), w.d<const uint16_t>(), R, K,
                                                       kMgRmsEps, T, s_ref.d<void>(), sbytes, &a_ref, nullptr, 0u),
                   "norm quant ref", why) ||
            !ok_or(mg_centered_rmsnorm_mxf4_quant_rows(st(), x.d<const uint16_t>(), w.d<const uint16_t>(), R, K,
                                                       kMgRmsEps, T, s_rz.d<void>(), sbytes, &a_rz, nullptr,
                                                       in.rows_zero),
                   "norm quant rz", why))
            return false;
        if (mg_centered_rmsnorm_mxf4_quant_rows(st(), x.d<const uint16_t>(), w.d<const uint16_t>(), R, K, kMgRmsEps, T,
                                                s_bad.d<void>(), sbytes, &a_bad, nullptr, l.rows_padded + 1u)
                .code != ErrorCode::InvalidArgument)
            return *why = "invalid rows_zero accepted (norm_quant)", false;
    } else if (in.kind == 2u) {
        if (!ok_or(mg_swiglu_mxf4_quant_rows(st(), x.d<const uint16_t>(), y.d<const uint16_t>(), R, K, T,
                                             s_ref.d<void>(), sbytes, &a_ref, nullptr, 0u),
                   "swiglu quant ref", why) ||
            !ok_or(mg_swiglu_mxf4_quant_rows(st(), x.d<const uint16_t>(), y.d<const uint16_t>(), R, K, T,
                                             s_rz.d<void>(), sbytes, &a_rz, nullptr, in.rows_zero),
                   "swiglu quant rz", why))
            return false;
        if (mg_swiglu_mxf4_quant_rows(st(), x.d<const uint16_t>(), y.d<const uint16_t>(), R, K, T, s_bad.d<void>(),
                                      sbytes, &a_bad, nullptr, l.rows_padded + 1u)
                .code != ErrorCode::InvalidArgument)
            return *why = "invalid rows_zero accepted (swiglu_quant)", false;
    } else {
        if (!ok_or(mg_attn_gate_mxf4_quant_rows(st(), x.d<const uint16_t>(), y.d<const uint16_t>(), R, K, T,
                                                s_ref.d<void>(), sbytes, &a_ref, nullptr, 0u),
                   "attn_gate quant ref", why) ||
            !ok_or(mg_attn_gate_mxf4_quant_rows(st(), x.d<const uint16_t>(), y.d<const uint16_t>(), R, K, T,
                                                s_rz.d<void>(), sbytes, &a_rz, nullptr, in.rows_zero),
                   "attn_gate quant rz", why))
            return false;
    }
    if (!sync(why)) return false;
    for (uint64_t b = 0u; b < sbytes; ++b) {
        if (s_bad.h<uint8_t>()[b] != kSent) return *why = "rejected rows_zero wrote to scratch", false;
    }
    return check_rz_scratch(s_ref.h<uint8_t>(), s_rz.h<uint8_t>(), l, R, rz, kSent, why);
}

// =====================================================================================================================
// G9 Wave G12 P1: fused qkvg (0-bit == 4 GEMMs), fused gate_up_swiglu (0-bit == 2 GEMMs + mg_swiglu_exact), kGKt=2
// =====================================================================================================================
struct P1In {
    uint64_t seed = 0;
    uint32_t M    = 1;
    uint32_t K    = 128;
    uint32_t T    = 1;
    uint32_t edge = 0;
};
std::string show_p1(const P1In& in) {
    return fmt_u("seed", in.seed) + fmt_u("M", in.M) + fmt_u("K", in.K) + fmt_u("T", in.T) + fmt_u("edge", in.edge);
}

bool g_qkvg_parity(const P1In& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t M = in.M, K = in.K, T = in.T;
    const uint32_t Nq = 256u, Nk = 128u, Nv = 128u, Ng = 256u;
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    HBuf           x, scr, wq, sbq, wk, sbk, wv, sbv, wg, sbg, oq, ok, ov, og, rq, rk, rv, rg;
    if (!alloc(uint64_t(M) * K * 2u, &x) || !alloc(sbytes, &scr) ||
        !alloc(uint64_t(Nq) * K / 2u, &wq) || !alloc(uint64_t(Nq) * K / 16u, &sbq) ||
        !alloc(uint64_t(Nk) * K / 2u, &wk) || !alloc(uint64_t(Nk) * K / 16u, &sbk) ||
        !alloc(uint64_t(Nv) * K / 2u, &wv) || !alloc(uint64_t(Nv) * K / 16u, &sbv) ||
        !alloc(uint64_t(Ng) * K / 2u, &wg) || !alloc(uint64_t(Ng) * K / 16u, &sbg) ||
        !alloc(uint64_t(M) * Nq * 2u, &oq) || !alloc(uint64_t(M) * Nk * 2u, &ok) ||
        !alloc(uint64_t(M) * Nv * 2u, &ov) || !alloc(uint64_t(M) * Ng * 2u, &og) ||
        !alloc(uint64_t(M) * Nq * 2u, &rq) || !alloc(uint64_t(M) * Nk * 2u, &rk) ||
        !alloc(uint64_t(M) * Nv * 2u, &rv) || !alloc(uint64_t(M) * Ng * 2u, &rg))
        return *why = "alloc", false;
    fill_x(r, x.h<uint16_t>(), M, K, K, in.edge, 1.0f);
    fill_weights(r, wq.h<uint8_t>(), sbq.h<uint8_t>(), Nq, K, 0u);
    fill_weights(r, wk.h<uint8_t>(), sbk.h<uint8_t>(), Nk, K, 0u);
    fill_weights(r, wv.h<uint8_t>(), sbv.h<uint8_t>(), Nv, K, 0u);
    fill_weights(r, wg.h<uint8_t>(), sbg.h<uint8_t>(), Ng, K, 0u);
    const MgNvfp4Weight Wq{wq.d<const uint8_t>(), sbq.d<const uint8_t>(), 0.37f, Nq, K};
    const MgNvfp4Weight Wk{wk.d<const uint8_t>(), sbk.d<const uint8_t>(), 0.51f, Nk, K};
    const MgNvfp4Weight Wv{wv.d<const uint8_t>(), sbv.d<const uint8_t>(), 0.73f, Nv, K};
    const MgNvfp4Weight Wg{wg.d<const uint8_t>(), sbg.d<const uint8_t>(), 0.19f, Ng, K};
    MgMxf4Rows          a{};
    if (!ok_or(mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>(), M, K, T, scr.d<void>(), sbytes, &a),
               "quant", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_qkvg(st(), a, Wq, Wk, Wv, Wg, oq.d<uint16_t>(), ok.d<uint16_t>(),
                                          ov.d<uint16_t>(), og.d<uint16_t>()),
               "qkvg", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, Wq, rq.d<void>(), DType::BF16), "gemm q", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, Wk, rk.d<void>(), DType::BF16), "gemm k", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, Wv, rv.d<void>(), DType::BF16), "gemm v", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, Wg, rg.d<void>(), DType::BF16), "gemm g", why) ||
        !sync(why))
        return false;
    auto eq_bf16 = [](const uint16_t* u, const uint16_t* v, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (u[i] != v[i] && !(std::isnan(bf2f(u[i])) && std::isnan(bf2f(v[i])))) return false;
        }
        return true;
    };
    if (!eq_bf16(oq.h<uint16_t>(), rq.h<uint16_t>(), size_t(M) * Nq)) return *why = "q mismatch", false;
    if (!eq_bf16(ok.h<uint16_t>(), rk.h<uint16_t>(), size_t(M) * Nk)) return *why = "k mismatch", false;
    if (!eq_bf16(ov.h<uint16_t>(), rv.h<uint16_t>(), size_t(M) * Nv)) return *why = "v mismatch", false;
    if (!eq_bf16(og.h<uint16_t>(), rg.h<uint16_t>(), size_t(M) * Ng)) return *why = "g mismatch", false;
    return true;
}

bool g_gate_up_swiglu_parity(const P1In& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t M = in.M, K = in.K, T = in.T, N = 256u;
    const uint64_t sbytes = mg_nvfp4_prefill_mxf4_scratch_bytes(M, K, T);
    HBuf           x, scr, wg, sbg, wu, sbu, go, uo, ref, fused;
    if (!alloc(uint64_t(M) * K * 2u, &x) || !alloc(sbytes, &scr) ||
        !alloc(uint64_t(N) * K / 2u, &wg) || !alloc(uint64_t(N) * K / 16u, &sbg) ||
        !alloc(uint64_t(N) * K / 2u, &wu) || !alloc(uint64_t(N) * K / 16u, &sbu) ||
        !alloc(uint64_t(M) * N * 2u, &go) || !alloc(uint64_t(M) * N * 2u, &uo) ||
        !alloc(uint64_t(M) * N * 2u, &ref) || !alloc(uint64_t(M) * N * 2u, &fused))
        return *why = "alloc", false;
    fill_x(r, x.h<uint16_t>(), M, K, K, in.edge, 1.0f);
    fill_weights(r, wg.h<uint8_t>(), sbg.h<uint8_t>(), N, K, 0u);
    fill_weights(r, wu.h<uint8_t>(), sbu.h<uint8_t>(), N, K, 0u);
    const MgNvfp4Weight Wg{wg.d<const uint8_t>(), sbg.d<const uint8_t>(), 0.29f, N, K};
    const MgNvfp4Weight Wu{wu.d<const uint8_t>(), sbu.d<const uint8_t>(), 0.43f, N, K};
    MgMxf4Rows          a{};
    if (!ok_or(mg_nvfp4_prefill_mxf4_quant_rows(st(), x.d<const uint16_t>(), M, K, T, scr.d<void>(), sbytes, &a),
               "quant", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gate_up_swiglu(st(), a, Wg, Wu, fused.d<uint16_t>()), "gate_up_swiglu", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, Wg, go.d<void>(), DType::BF16), "gemm gate", why) ||
        !ok_or(mg_nvfp4_prefill_mxf4_gemm(st(), a, Wu, uo.d<void>(), DType::BF16), "gemm up", why) ||
        !ok_or(mg_swiglu_exact(st(), go.d<const uint16_t>(), uo.d<const uint16_t>(), ref.d<uint16_t>(), M, N),
               "swiglu_exact", why) ||
        !sync(why))
        return false;
    const uint16_t* got = fused.h<uint16_t>();
    const uint16_t* want = ref.h<uint16_t>();
    for (size_t i = 0; i < size_t(M) * N; ++i) {
        if (got[i] != want[i] && !(std::isnan(bf2f(got[i])) && std::isnan(bf2f(want[i]))))
            return *why = "gate_up_swiglu mismatch at " + std::to_string(i), false;
    }
    return true;
}

bool gpu_props(const prop::Config& base) {
    prop::Config cfg = base;
    cfg.trials       = std::min<uint32_t>(base.trials, 16u);
    bool all         = true;
    all = prop::check<GIn>("G1 accuracy: quantizer bound, exact W4A4 math, vs gemv_exact", cfg,
                           [](prop::Rng& r) { return gen_shape(r, 9984u); }, g_accuracy, show_g) &&
          all;
    all = prop::check<GIn>("G2 tiles / row subsets / quantize-once reuse bitwise", cfg,
                           [](prop::Rng& r) { return gen_shape(r, 6656u); }, g_invariance, show_g) &&
          all;
    all = prop::check<GIn>("G3 metamorphic: x * 2^j => y * 2^j, -x => -y (bitwise)", cfg,
                           [](prop::Rng& r) { return gen_shape(r, 4096u); }, g_metamorphic, show_g) &&
          all;
    all = prop::check<GIn>("G4 T = 2 strictly more accurate than T = 1 (Gaussian)", cfg,
                           [](prop::Rng& r) { return gen_shape(r, 6656u); }, g_terms_order, show_g) &&
          all;
    if (g_ctx->dev->cublaslt_handle() == nullptr) std::printf("[prop] SKIP G5 (no cuBLASLt handle)\n");
    all = prop::check<GIn>("G5 cuBLASLt cached fallback vs gemv_exact, cache hit on repeat", cfg,
                           [](prop::Rng& r) { return gen_shape(r, 2560u); }, g_cublaslt, show_g) &&
          all;
    all = prop::check<GIn>("G6 guards: invalid argument => error, nothing written", cfg,
                           [](prop::Rng& r) { return gen_shape(r, 1024u); }, g_guards, show_g) &&
          all;
    prop::Config rz_cfg = base;
    rz_cfg.trials       = std::min<uint32_t>(base.trials, 32u);
    all = prop::check<RzIn>(
              "G7 rows_zero + pad32 + 256x3 variant: [0, rows_zero) 0-bit == ref, [rows_zero, rows_padded) untouched",
              rz_cfg,
              [](prop::Rng& r) {
                  static const uint32_t kR[] = {1u, 2u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u};
                  static const uint32_t kK[] = {64u, 256u, 2048u, 4096u, 6656u, 8192u, 9984u, 12288u, 16384u};
                  RzIn in;
                  in.seed = r.next_u64();
                  in.R    = r.chance(2, 3) ? pick(r, kR) : uint32_t(r.range(1, 64));
                  in.K    = pick(r, kK);
                  in.T    = uint32_t(r.range(1, 2));
                  in.kind = uint32_t(r.below(4));
                  if (in.kind == 1u && in.K > kMgMxf4MaxNormK) in.kind = 0u;
                  const uint32_t rp = mg_nvfp4_prefill_mxf4_layout(in.R, in.K, in.T).rows_padded;
                  switch (r.below(5)) {
                      case 0: in.rows_zero = 0u; break;
                      case 1: in.rows_zero = in.R; break;
                      case 2: in.rows_zero = std::min(rp, (in.R + 63u) & ~63u); break;
                      case 3: in.rows_zero = rp; break;
                      default: in.rows_zero = uint32_t(r.range(in.R, rp)); break;
                  }
                  return in;
              },
              g_rows_zero, show_rz) &&
          all;
    {
        uint32_t     loc = 99u, regs = 0u, nk = 0u;
        const Status st_a = mg_prefill_mxf4_kernel_attrs_for_test(&loc, &regs, &nk);
        const bool   a_ok = st_a.ok() && loc == 0u && nk == kMgMxf4NumKernels && regs <= 128u;
        std::printf("[prop] %s G8 kernel audit: %u/%u kernels, localSizeBytes=%u, max_regs=%u\n",
                    a_ok ? "PASS" : "FAIL", nk, kMgMxf4NumKernels, loc, regs);
        all = all && a_ok;
    }
    auto gen_p1 = [](prop::Rng& r) {
        static const uint32_t kM[] = {1u, 17u, 64u, 128u, 129u, 512u, 1024u, 2048u};
        static const uint32_t kK[] = {64u, 128u, 2048u, 6656u, 9984u};
        P1In in;
        in.seed = r.next_u64();
        in.M    = pick(r, kM);
        in.K    = pick(r, kK);
        in.T    = uint32_t(r.range(1, 2));
        in.edge = uint32_t(r.below(3));
        return in;
    };
    all = prop::check<P1In>("G9a qkvg 0-bit parity vs 4x mg_nvfp4_prefill_mxf4_gemm", cfg, gen_p1, g_qkvg_parity,
                            show_p1) &&
          all;
    all = prop::check<P1In>("G9b gate_up_swiglu 0-bit parity vs 2x gemm + mg_swiglu_exact", cfg, gen_p1,
                            g_gate_up_swiglu_parity, show_p1) &&
          all;
    return all;
}

}  // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 200);
    prop::print_banner("prop_mg_prefill_mxf4", cfg);

    tally(cpu_props(cfg));

    Ctx    ctx;
    Status s = CudaDevice::create(&ctx.dev, 0);
    if (!s.ok() || ctx.dev == nullptr || ctx.dev->caps().sm_major < 12) {
        std::printf("SKIP: no sm_120+ CUDA device (%s) -- GPU properties not run\n",
                    s.ok() ? "sm < 12.0" : s.message.c_str());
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
        std::printf("=== ALL MUSE-GLIMMER MXF4 PREFILL PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
