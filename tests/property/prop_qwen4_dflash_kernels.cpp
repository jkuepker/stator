// tests/property/prop_qwen4_dflash_kernels.cpp — deterministic-seed randomized properties of the Qwen4 DFlash2 drafter
// kernels (src/models/qwen4/kernels/qw4_dflash_kernels.hpp). Pure host C++20 (no CUDA headers): the GPU properties
// drive the public launchers through CudaDevice / CudaStream with managed buffers.
//
// CPU properties (always run, `--trials` / STATOR_PROP_TRIALS):
//   C1 attention mask: causal visible => non-causal visible; keys below ctx_lo never visible; block keys under the
//      causal mask == (j <= r) when window >= T; row-0 visible counts; scanned keys <= window - 1 + T (ring no-alias)
//   C2 split selection: effective splits in [1, min(max, keys)], an in-range request is honoured, heuristic <= 16
//   C3 E2M1 encoder: nearest magnitude, ties to even index, sign symmetry, saturation at 6
//   C4 candidate order: strict total order (irreflexive, asymmetric, transitive, total on distinct ids)
//   C5 ring slot: periodic in ring_cap, consecutive positions -> consecutive slots (mod ring_cap)
//   C6 lm_head chunking: 1..1024 chunks covering V, no empty leading chunk; C7 rope base position selection
// GPU properties (skipped with exit 77 when no CUDA device and every CPU property passed; min(trials, 12) each):
//   G1 capture_tap placement exact; G2 merge_top16 == host merge bitwise; G3 linear_bf16 R-row == 1-row bitwise;
//   G4 dyn_conv block_len restart == per-block launches bitwise, d_params{block_len 0} == nullptr;
//   G5 rmsnorm R-row == 1-row and in-place == out-of-place bitwise; G6 q/k rope ring: pos0 == d_params variants,
//   R-row == R one-row launches at pos0 + r (ring wraparound), only slots (pos0 + r) % cap written;
//   G7 GQA attention: d_params(split_kv 0) == nullptr bitwise, forced splits close to the heuristic;
//   G8 NVFP4 quantiser dequant error bound; G9 selector: nk == k_draft, ids drawn from valid candidates,
//   probs in (0, 1], d_params anchor == host anchor bitwise.
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure, 77 = no usable CUDA device (CPU properties passed).

#include "models/qwen4/kernels/qw4_dflash_kernels.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stator;
using namespace stator::qwen4;
using namespace stator::qwen4::dflash;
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
constexpr float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
float           e2m1_f(uint32_t c) {
    const float m = kE2m1Mag[c & 7u];
    return ((c & 8u) != 0u && (c & 7u) != 0u) ? -m : m;
}
float e4m3_f(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u, e = (v >> 3) & 15u, m = v & 7u;
    if (e == 15u && m == 7u) return std::nanf("");
    const float mag = (e == 0u) ? float(m) * 0.001953125f : std::ldexp(float(8u + m), int(e) - 10);
    return s != 0u ? -mag : mag;
}

DFlashStepParamsDev params(int32_t anchor_pos, int32_t kv_len_before, int32_t anchor_tok, uint32_t split_kv,
                           int32_t block_len) {
    DFlashStepParamsDev p{};
    p.anchor_pos    = anchor_pos;
    p.causal_start  = anchor_pos;
    p.block_len     = block_len;
    p.anchor_tok    = anchor_tok;
    p.kv_len_before = kv_len_before;
    p.split_kv      = split_kv;
    return p;
}

// =====================================================================================================================
// CPU properties
// =====================================================================================================================
struct MaskIn {
    uint32_t pos0 = 0, T = 1, window = 1, ring_cap = 1;
};

bool cpu_props(const prop::Config& cfg) {
    bool all = true;

    all = prop::check<MaskIn>(
              "C1 attention mask invariants", cfg,
              [](prop::Rng& r) {
                  MaskIn in;
                  in.pos0     = r.chance(1, 3) ? uint32_t(r.below(40)) : uint32_t(r.below(1000000));
                  in.T        = uint32_t(r.range(1, 16));
                  in.window   = r.chance(1, 2) ? kDfWindow : uint32_t(r.range(1, 4096));
                  in.ring_cap = in.window + in.T - 1u + uint32_t(r.below(80));
                  return in;
              },
              [](const MaskIn& in, std::string* why) {
                  const uint32_t lo  = qw4_df_attn_ctx_lo(in.pos0, in.window);
                  const uint32_t tot = qw4_df_attn_tot_keys(in.pos0, in.T, in.window);
                  if (tot > in.window - 1u + in.T || tot > in.ring_cap) return *why = "scanned keys exceed window - 1 + T", false;
                  for (uint32_t r = 0; r < in.T; ++r) {
                      uint32_t vis_c = 0, vis_n = 0;
                      for (uint32_t kp = lo; kp < in.pos0 + in.T; ++kp) {
                          const bool c = qw4_df_attn_visible(kp, in.pos0, r, in.window, true);
                          const bool n = qw4_df_attn_visible(kp, in.pos0, r, in.window, false);
                          if (c && !n) return *why = "causal visible but non-causal not", false;
                          if (kp >= in.pos0 && in.window >= in.T && c != (kp - in.pos0 <= r)) return *why = "block causal mask", false;
                          if (kp >= in.pos0 && !n) return *why = "non-causal must see every block row", false;
                          vis_c += c ? 1u : 0u;
                          vis_n += n ? 1u : 0u;
                      }
                      for (uint32_t d = 1; d <= 3u && d <= lo; ++d) {
                          if (qw4_df_attn_visible(lo - d, in.pos0, r, in.window, false)) return *why = "key below ctx_lo visible", false;
                      }
                      if (r == 0u) {
                          const uint32_t ctx = std::min(in.pos0, in.window - 1u);
                          if (vis_c != ctx + 1u) return *why = "row-0 causal count", false;
                          if (vis_n != ctx + in.T) return *why = "row-0 non-causal count", false;
                      }
                  }
                  // Ring no-alias: scanned positions map to distinct slots.
                  std::vector<uint8_t> used(in.ring_cap, 0u);
                  for (uint32_t kp = lo; kp < in.pos0 + in.T; ++kp) {
                      uint8_t& u = used[qw4_df_ring_slot(kp, in.ring_cap)];
                      if (u != 0u) return *why = "ring slot aliasing", false;
                      u = 1u;
                  }
                  return true;
              },
              [](const MaskIn& in) {
                  return fmt_u("pos0", in.pos0) + fmt_u("T", in.T) + fmt_u("window", in.window) + fmt_u("cap", in.ring_cap);
              }) &&
          all;

    struct SplitIn {
        uint32_t req = 0, tot = 1, T = 1, kvh = 1, mx = 1;
    };
    all = prop::check<SplitIn>(
              "C2 split selection", cfg,
              [](prop::Rng& r) {
                  SplitIn in;
                  in.req = r.chance(1, 3) ? 0u : uint32_t(r.below(40));
                  in.tot = uint32_t(r.range(1, 5000));
                  in.T   = uint32_t(r.range(1, 16));
                  in.kvh = uint32_t(r.range(1, 64));
                  in.mx  = uint32_t(r.range(1, kDfMaxSplits));
                  return in;
              },
              [](const SplitIn& in, std::string* why) {
                  const uint32_t s  = qw4_df_effective_splits(in.req, in.tot, in.T, in.kvh, in.mx);
                  const uint32_t hi = std::max(1u, std::min(in.mx, in.tot));
                  if (s < 1u || s > hi) return *why = "out of [1, min(max, keys)]", false;
                  if (in.req >= 1u && in.req <= hi && s != in.req) return *why = "in-range request not honoured", false;
                  const uint32_t h = qw4_df_choose_attn_splits(in.tot, in.T, in.kvh);
                  if (h < 1u || h > 16u) return *why = "heuristic out of 1..16", false;
                  return true;
              },
              [](const SplitIn& in) {
                  return fmt_u("req", in.req) + fmt_u("tot", in.tot) + fmt_u("T", in.T) + fmt_u("kvh", in.kvh) + fmt_u("max", in.mx);
              }) &&
          all;

    all = prop::check<float>(
              "C3 E2M1 nearest-even encoder", cfg,
              [](prop::Rng& r) {
                  static const float kMid[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f, 0.0f};
                  if (r.chance(1, 3)) return (r.chance(1, 2) ? -1.0f : 1.0f) * kMid[r.below(9)];
                  return unif(r, -10.0f, 10.0f);
              },
              [](const float& x, std::string* why) {
                  const uint32_t c = qw4_df_e2m1_code(x);
                  const double   a = std::min(std::fabs(double(x)), 6.0);
                  double         best = 1e30;
                  for (float m : kE2m1Mag) best = std::min(best, std::fabs(a - double(m)));
                  const double got = std::fabs(double(e2m1_f(c)));
                  if (std::fabs(got - a) != best) return *why = "not nearest", false;
                  uint32_t n_best = 0;
                  for (float m : kE2m1Mag) n_best += std::fabs(a - double(m)) == best ? 1u : 0u;
                  if (n_best == 2u && (c & 1u) != 0u) return *why = "tie not resolved to even index", false;
                  if (x > 0.0f && qw4_df_e2m1_code(-x) != ((c & 7u) == 0u ? 0u : (c | 8u))) return *why = "sign asymmetry", false;
                  return true;
              },
              [](const float& x) { return std::to_string(x); }) &&
          all;

    struct OrdIn {
        float   v[3] = {};
        int32_t id[3] = {};
    };
    all = prop::check<OrdIn>(
              "C4 candidate total order", cfg,
              [](prop::Rng& r) {
                  OrdIn in;
                  for (int i = 0; i < 3; ++i) {
                      in.v[i]  = float(r.below(4)) * 0.5f;
                      in.id[i] = int32_t(r.below(6));
                  }
                  return in;
              },
              [](const OrdIn& in, std::string* why) {
                  for (int a = 0; a < 3; ++a) {
                      if (qw4_df_better(in.v[a], in.id[a], in.v[a], in.id[a])) return *why = "reflexive", false;
                      for (int b = 0; b < 3; ++b) {
                          const bool ab = qw4_df_better(in.v[a], in.id[a], in.v[b], in.id[b]);
                          const bool ba = qw4_df_better(in.v[b], in.id[b], in.v[a], in.id[a]);
                          if (ab && ba) return *why = "not asymmetric", false;
                          const bool same = in.v[a] == in.v[b] && in.id[a] == in.id[b];
                          if (!same && !ab && !ba) return *why = "not total", false;
                          for (int c = 0; c < 3; ++c) {
                              if (ab && qw4_df_better(in.v[b], in.id[b], in.v[c], in.id[c]) &&
                                  !qw4_df_better(in.v[a], in.id[a], in.v[c], in.id[c])) {
                                  return *why = "not transitive", false;
                              }
                          }
                      }
                  }
                  return true;
              },
              [](const OrdIn& in) {
                  std::string s;
                  for (int i = 0; i < 3; ++i) s += "(" + std::to_string(in.v[i]) + "," + std::to_string(in.id[i]) + ") ";
                  return s;
              }) &&
          all;

    struct SlotIn {
        uint32_t pos = 0, cap = 1;
    };
    all = prop::check<SlotIn>(
              "C5 ring slot periodicity", cfg,
              [](prop::Rng& r) {
                  SlotIn in;
                  in.cap = r.chance(1, 2) ? kDfRingCap : uint32_t(r.range(1, 5000));
                  in.pos = uint32_t(r.below(1u << 30));
                  return in;
              },
              [](const SlotIn& in, std::string* why) {
                  const uint32_t s = qw4_df_ring_slot(in.pos, in.cap);
                  if (s >= in.cap) return *why = "slot >= cap", false;
                  if (qw4_df_ring_slot(in.pos + in.cap, in.cap) != s) return *why = "not periodic", false;
                  if (qw4_df_ring_slot(in.pos + 1u, in.cap) != (s + 1u) % in.cap) return *why = "not consecutive", false;
                  return true;
              },
              [](const SlotIn& in) { return fmt_u("pos", in.pos) + fmt_u("cap", in.cap); }) &&
          all;

    all = prop::check<uint32_t>(
              "C6 lm_head chunking covers the shard", cfg,
              [](prop::Rng& r) { return uint32_t(r.chance(1, 4) ? r.range(16, 600) : r.range(16, 1u << 20)); },
              [](const uint32_t& V, std::string* why) {
                  const uint32_t c  = qw4_df_lm_head_chunks(V);
                  const uint64_t sz = (uint64_t(V) + c - 1u) / c;
                  if (c < 1u || c > kDfLmHeadMaxChunk) return *why = "chunks out of range", false;
                  if (sz * c < V) return *why = "does not cover", false;
                  if (uint64_t(c - 1u) * sz >= V) return *why = "empty trailing chunk", false;
                  return true;
              },
              [](const uint32_t& V) { return fmt_u("V", V); }) &&
          all;

    struct BaseIn {
        int32_t pos0 = 0, anchor = 0, kvlen = 0;
        bool    has = false, use_anchor = false;
    };
    all = prop::check<BaseIn>(
              "C7 rope base position", cfg,
              [](prop::Rng& r) {
                  BaseIn in;
                  in.pos0       = int32_t(r.below(100000));
                  in.anchor     = int32_t(r.below(100000));
                  in.kvlen      = int32_t(r.below(100000));
                  in.has        = r.chance(1, 2);
                  in.use_anchor = r.chance(1, 2);
                  return in;
              },
              [](const BaseIn& in, std::string* why) {
                  const DFlashStepParamsDev p = params(in.anchor, in.kvlen, 0, 0u, 0);
                  const int32_t b = qw4_df_rope_base_pos(in.pos0, in.has ? &p : nullptr, in.use_anchor);
                  const int32_t e = !in.has ? in.pos0 : (in.use_anchor ? in.anchor : in.kvlen);
                  if (b != e) return *why = "wrong base", false;
                  return true;
              },
              [](const BaseIn& in) {
                  return fmt_u("pos0", uint64_t(in.pos0)) + fmt_u("has", in.has) + fmt_u("use_anchor", in.use_anchor);
              }) &&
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

struct HBuf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    template <typename T> T* p() const { return static_cast<T*>(cb.host_ptr); }
    BufferView v() const { return cb.view(0, bytes); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(off, len); }
};

bool alloc(uint64_t bytes, HBuf* out) {
    const uint64_t b  = std::max<uint64_t>(bytes, 16u);
    const Status   st = g_ctx->dev->alloc_managed((b + 255u) / 256u * 256u, 256, &out->cb);
    if (!st.ok() || out->cb.host_ptr == nullptr) return false;
    out->bytes = b;
    std::memset(out->cb.host_ptr, 0, size_t(out->cb.size));
    return true;
}

void fill_bf16(const HBuf& b, uint64_t n, prop::Rng& r, float scale) {
    for (uint64_t i = 0; i < n; ++i) b.p<uint16_t>()[i] = f2bf(gauss(r) * scale);
}

bool sync(std::string* why) {
    const Status st = g_ctx->s->synchronize();
    if (!st.ok()) *why = "synchronize: " + st.message;
    return st.ok();
}

bool ok_or(const Status& st, std::string* why) {
    if (!st.ok()) *why = st.message;
    return st.ok();
}

const DFlashStepParamsDev* dev_params(const HBuf& b) { return b.v().dev_ptr<const DFlashStepParamsDev>(); }

void put_params(const HBuf& b, const DFlashStepParamsDev& p) { std::memcpy(b.p<uint8_t>(), &p, sizeof(p)); }

// Every GPU input carries its own seed; the properties rebuild the random tensors from it.
struct GIn {
    uint64_t seed = 0;
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
};
std::string show_g(const GIn& in) {
    return fmt_u("seed", in.seed) + fmt_u("a", in.a) + fmt_u("b", in.b) + fmt_u("c", in.c) + fmt_u("d", in.d) + fmt_u("e", in.e);
}

bool gpu_props(const prop::Config& base) {
    prop::Config cfg = base;
    cfg.trials       = std::min<uint32_t>(base.trials, 12u);
    bool all         = true;

    // G1 capture_tap.
    all = prop::check<GIn>(
              "G1 capture_tap placement", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 9));          // rows
                  in.b    = uint32_t(r.range(1, 300)) * 2u;   // H
                  in.c    = uint32_t(r.range(1, 6));          // taps
                  in.d    = uint32_t(r.below(in.c));          // tap idx
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng r(in.seed);
                  HBuf      x, t;
                  if (!alloc(uint64_t(in.a) * in.b * 2u, &x) || !alloc(uint64_t(in.a) * in.c * in.b * 2u, &t)) return *why = "alloc", false;
                  fill_bf16(x, uint64_t(in.a) * in.b, r, 1.0f);
                  std::memset(t.p<uint8_t>(), 0x77, size_t(t.bytes));
                  if (!ok_or(qw4_df_capture_tap_exact(*g_ctx->s, x.v(), t.v(), in.a, in.b, in.d, in.c), why) || !sync(why)) return false;
                  for (uint64_t r0 = 0; r0 < in.a; ++r0) {
                      for (uint64_t c = 0; c < uint64_t(in.c) * in.b; ++c) {
                          const uint16_t got = t.p<uint16_t>()[r0 * in.c * in.b + c];
                          const uint16_t exp = (c / in.b == in.d) ? x.p<uint16_t>()[r0 * in.b + c % in.b] : uint16_t(0x7777);
                          if (got != exp) return *why = "mismatch", false;
                      }
                  }
                  return true;
              },
              show_g) &&
          all;

    // G2 merge_top16 == host merge.
    all = prop::check<GIn>(
              "G2 merge_top16 == host merge (bitwise)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kDfMaxHeadRows));
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng      r(in.seed);
                  const uint64_t n = uint64_t(in.a) * kDfTopK;
                  HBuf           i0, v0, i1, v1, mi, mv;
                  if (!alloc(n * 4u, &i0) || !alloc(n * 4u, &v0) || !alloc(n * 4u, &i1) || !alloc(n * 4u, &v1) ||
                      !alloc(n * 4u, &mi) || !alloc(n * 4u, &mv)) {
                      return *why = "alloc", false;
                  }
                  for (uint64_t k = 0; k < n; ++k) {
                      i0.p<int32_t>()[k] = int32_t(r.below(5000));
                      i1.p<int32_t>()[k] = int32_t(5000 + r.below(5000));
                      v0.p<float>()[k]   = r.chance(1, 20) ? std::numeric_limits<float>::quiet_NaN() : float(r.below(6)) * 0.25f;
                      v1.p<float>()[k]   = r.chance(1, 20) ? -std::numeric_limits<float>::infinity() : float(r.below(6)) * 0.25f;
                  }
                  if (!ok_or(qw4_df_merge_top16_exact(*g_ctx->s, i0.v(), v0.v(), i1.v(), v1.v(), in.a, mi.v(), mv.v()), why) ||
                      !sync(why)) {
                      return false;
                  }
                  for (uint32_t row = 0; row < in.a; ++row) {
                      std::vector<std::pair<float, int32_t>> all_c;
                      for (uint32_t j = 0; j < kDfTopK; ++j) {
                          for (int l = 0; l < 2; ++l) {
                              float v = (l == 0 ? v0 : v1).p<float>()[row * kDfTopK + j];
                              if (!std::isfinite(v)) v = kDfMergeFloor;
                              all_c.emplace_back(v, (l == 0 ? i0 : i1).p<int32_t>()[row * kDfTopK + j]);
                          }
                      }
                      std::stable_sort(all_c.begin(), all_c.end(), [](const auto& x, const auto& y) {
                          return x.first != y.first ? x.first > y.first : x.second < y.second;
                      });
                      for (uint32_t j = 0; j < kDfTopK; ++j) {
                          if (mi.p<int32_t>()[row * kDfTopK + j] != all_c[j].second ||
                              fbits(mv.p<float>()[row * kDfTopK + j]) != fbits(all_c[j].first)) {
                              return *why = "row " + std::to_string(row) + " slot " + std::to_string(j), false;
                          }
                      }
                  }
                  return true;
              },
              show_g) &&
          all;

    // G3 linear_bf16 rows-exact.
    all = prop::check<GIn>(
              "G3 linear_bf16 R-row == 1-row (bitwise)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(2, 20));                                  // rows
                  in.b    = uint32_t(r.range(1, 70));                                  // N
                  in.c    = r.chance(1, 2) ? uint32_t(r.range(1, 40)) * 8u : uint32_t(r.range(1, 300));  // K
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng r(in.seed);
                  HBuf      x, w, y, y1;
                  const uint64_t R = in.a, N = in.b, K = in.c;
                  if (!alloc(R * K * 2u, &x) || !alloc(N * K * 2u, &w) || !alloc(R * N * 2u, &y) || !alloc(N * 2u, &y1)) return *why = "alloc", false;
                  fill_bf16(x, R * K, r, 1.0f);
                  fill_bf16(w, N * K, r, 0.2f);
                  if (!ok_or(qw4_df_linear_bf16_exact(*g_ctx->s, x.v(), w.v(), y.v(), in.a, in.b, in.c), why) || !sync(why)) return false;
                  for (uint64_t row = 0; row < R; ++row) {
                      const bool same_path = (K % 8u) != 0u || ((row * K * 2u) % 16u) == 0u;
                      if (!same_path) continue;  // a misaligned slice legitimately takes the scalar path
                      if (!ok_or(qw4_df_linear_bf16_exact(*g_ctx->s, x.at(row * K * 2u, K * 2u), w.v(), y1.v(), 1u, in.b, in.c), why) ||
                          !sync(why)) {
                          return false;
                      }
                      if (std::memcmp(y1.p<uint16_t>(), y.p<uint16_t>() + row * N, size_t(N) * 2u) != 0) {
                          return *why = "row " + std::to_string(row), false;
                      }
                  }
                  return true;
              },
              show_g) &&
          all;

    // G4 dyn_conv block restart.
    all = prop::check<GIn>(
              "G4 dyn_conv block_len restart == per-block launches (bitwise)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 8));    // block_len
                  in.b    = uint32_t(r.range(1, 4));    // blocks
                  in.c    = uint32_t(r.range(1, 32)) * 16u;  // H
                  in.d    = uint32_t(r.below(2));       // side
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng      r(in.seed);
                  const uint32_t B = in.a, R = in.a * in.b, H = in.c, Kc = 2, Cg = 16, G = H / Cg;
                  HBuf           x, kp, base, y, yb, dp;
                  if (!alloc(uint64_t(R) * H * 2u, &x) || !alloc(uint64_t(R) * 2u * Kc * G * 2u, &kp) ||
                      !alloc(2u * Kc * H * 2u, &base) || !alloc(uint64_t(R) * H * 2u, &y) || !alloc(uint64_t(R) * H * 2u, &yb) ||
                      !alloc(sizeof(DFlashStepParamsDev), &dp)) {
                      return *why = "alloc", false;
                  }
                  fill_bf16(x, uint64_t(R) * H, r, 1.0f);
                  fill_bf16(kp, uint64_t(R) * 2u * Kc * G, r, 0.5f);
                  fill_bf16(base, 2u * Kc * H, r, 0.5f);
                  put_params(dp, params(0, 0, 0, 0u, int32_t(B)));
                  if (!ok_or(qw4_df_dyn_conv_exact(*g_ctx->s, x.v(), kp.v(), base.v(), y.v(), R, H, Kc, Cg, in.d, dev_params(dp)), why)) return false;
                  for (uint32_t blk = 0; blk < in.b; ++blk) {
                      const uint64_t xo = uint64_t(blk) * B * H * 2u, ko = uint64_t(blk) * B * 2u * Kc * G * 2u;
                      if (!ok_or(qw4_df_dyn_conv_exact(*g_ctx->s, x.at(xo, uint64_t(B) * H * 2u), kp.at(ko, uint64_t(B) * 2u * Kc * G * 2u),
                                                       base.v(), yb.at(xo, uint64_t(B) * H * 2u), B, H, Kc, Cg, in.d, nullptr),
                                 why)) {
                          return false;
                      }
                  }
                  if (!sync(why)) return false;
                  if (std::memcmp(y.p<uint8_t>(), yb.p<uint8_t>(), size_t(R) * H * 2u) != 0) return *why = "restart mismatch", false;
                  put_params(dp, params(5, 6, 7, 3u, 0));
                  if (!ok_or(qw4_df_dyn_conv_exact(*g_ctx->s, x.v(), kp.v(), base.v(), y.v(), R, H, Kc, Cg, in.d, dev_params(dp)), why) ||
                      !ok_or(qw4_df_dyn_conv_exact(*g_ctx->s, x.v(), kp.v(), base.v(), yb.v(), R, H, Kc, Cg, in.d, nullptr), why) || !sync(why)) {
                      return false;
                  }
                  if (std::memcmp(y.p<uint8_t>(), yb.p<uint8_t>(), size_t(R) * H * 2u) != 0) return *why = "block_len 0 != nullptr", false;
                  return true;
              },
              show_g) &&
          all;

    // G5 rmsnorm rows-exact + in place.
    all = prop::check<GIn>(
              "G5 rmsnorm R-row == 1-row, in place == out of place (bitwise)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 9));
                  in.b    = uint32_t(r.range(1, kDfMaxNormDim));
                  in.c    = uint32_t(r.below(2));  // add_residual
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng      r(in.seed);
                  const uint64_t R = in.a, D = in.b;
                  const bool     add = in.c != 0u;
                  HBuf           x, w, res, res1, y, y1, xi;
                  if (!alloc(R * D * 2u, &x) || !alloc(D * 2u, &w) || !alloc(R * D * 2u, &res) || !alloc(R * D * 2u, &res1) ||
                      !alloc(R * D * 2u, &y) || !alloc(R * D * 2u, &y1) || !alloc(R * D * 2u, &xi)) {
                      return *why = "alloc", false;
                  }
                  fill_bf16(x, R * D, r, 2.0f);
                  fill_bf16(w, D, r, 1.0f);
                  fill_bf16(res, R * D, r, 1.0f);
                  std::memcpy(res1.p<uint8_t>(), res.p<uint8_t>(), size_t(R * D * 2u));
                  std::memcpy(xi.p<uint8_t>(), x.p<uint8_t>(), size_t(R * D * 2u));
                  if (!ok_or(qw4_df_rmsnorm_exact(*g_ctx->s, x.v(), w.v(), y.v(), in.a, in.b, 1e-6f, add, res.v()), why)) return false;
                  for (uint64_t row = 0; row < R; ++row) {
                      if (!ok_or(qw4_df_rmsnorm_exact(*g_ctx->s, x.at(row * D * 2u, D * 2u), w.v(), y1.at(row * D * 2u, D * 2u), 1u,
                                                      in.b, 1e-6f, add, res1.at(row * D * 2u, D * 2u)),
                                 why)) {
                          return false;
                      }
                  }
                  if (!sync(why)) return false;
                  if (std::memcmp(y.p<uint8_t>(), y1.p<uint8_t>(), size_t(R * D * 2u)) != 0) return *why = "R-row != 1-row", false;
                  if (add && std::memcmp(res.p<uint8_t>(), res1.p<uint8_t>(), size_t(R * D * 2u)) != 0) return *why = "residual", false;
                  if (!add) {
                      if (!ok_or(qw4_df_rmsnorm_exact(*g_ctx->s, xi.v(), w.v(), xi.v(), in.a, in.b, 1e-6f), why) || !sync(why)) return false;
                      if (std::memcmp(xi.p<uint8_t>(), y.p<uint8_t>(), size_t(R * D * 2u)) != 0) return *why = "in place", false;
                  }
                  return true;
              },
              show_g) &&
          all;

    // G6 q/k rope ring.
    all = prop::check<GIn>(
              "G6 rope ring: pos0 == d_params variants, R-row == 1-row launches, touched slots", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 8));                       // rows
                  in.b    = uint32_t(r.below(3u * kDfRingCap));            // pos0
                  in.c    = 32u << uint32_t(r.below(3));                   // head_dim 32 / 64 / 128
                  in.d    = uint32_t(r.range(1, 4));                       // q_heads
                  in.e    = uint32_t(r.range(1, 2));                       // kv_heads
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng      r(in.seed);
                  const uint32_t R = in.a, hd = in.c, nq = in.d, nkv = in.e, cap = kDfRingCap;
                  const uint64_t stride = uint64_t(nq + 2u * nkv) * hd, kvd = uint64_t(nkv) * hd, rb = cap * kvd * 2u;
                  HBuf           qkv, qn, kn, qo, qo1, kr, vr, kr1, vr1, dp;
                  if (!alloc(R * stride * 2u, &qkv) || !alloc(hd * 2u, &qn) || !alloc(hd * 2u, &kn) || !alloc(uint64_t(R) * nq * hd * 2u, &qo) ||
                      !alloc(uint64_t(R) * nq * hd * 2u, &qo1) || !alloc(rb, &kr) || !alloc(rb, &vr) || !alloc(rb, &kr1) || !alloc(rb, &vr1) ||
                      !alloc(sizeof(DFlashStepParamsDev), &dp)) {
                      return *why = "alloc", false;
                  }
                  fill_bf16(qkv, R * stride, r, 1.5f);
                  fill_bf16(qn, hd, r, 1.0f);
                  fill_bf16(kn, hd, r, 1.0f);
                  std::memset(kr.p<uint8_t>(), 0x33, size_t(rb));
                  std::memset(vr.p<uint8_t>(), 0x44, size_t(rb));
                  auto run = [&](const HBuf& q_out, const HBuf& k, const HBuf& v, uint64_t row0, uint32_t rows, int32_t pos0,
                                 const DFlashStepParamsDev* d, bool use_anchor) {
                      return qw4_df_qk_norm_rope_ring_write_exact(
                          *g_ctx->s, qkv.at(row0 * stride * 2u, uint64_t(rows) * stride * 2u), qn.v(), kn.v(),
                          q_out.at(row0 * nq * hd * 2u, uint64_t(rows) * nq * hd * 2u), k.v(), v.v(), nq, nkv, hd, cap, kDfRmsEps,
                          kDfRopeTheta, rows, pos0, d, true, use_anchor);
                  };
                  if (!ok_or(run(qo, kr, vr, 0u, R, int32_t(in.b), nullptr, false), why) || !sync(why)) return false;
                  // Touched slots.
                  for (uint32_t slot = 0; slot < cap; ++slot) {
                      const bool expect = ((slot + cap - in.b % cap) % cap) < R;
                      const bool k_touched = kr.p<uint16_t>()[slot * kvd] != 0x3333u || kr.p<uint16_t>()[slot * kvd + 1u] != 0x3333u;
                      const bool v_touched = std::memcmp(vr.p<uint8_t>() + slot * kvd * 2u, std::vector<uint8_t>(kvd * 2u, 0x44u).data(),
                                                         size_t(kvd) * 2u) != 0;
                      if (!expect && (k_touched || v_touched)) return *why = "slot " + std::to_string(slot) + " written", false;
                  }
                  // d_params variants and single-row launches == the R-row launch.
                  for (int variant = 0; variant < 3; ++variant) {
                      std::memset(kr1.p<uint8_t>(), 0x33, size_t(rb));
                      std::memset(vr1.p<uint8_t>(), 0x44, size_t(rb));
                      Status st;
                      if (variant < 2) {
                          put_params(dp, variant == 0 ? params(int32_t(in.b), 1, 0, 0u, 0) : params(2, int32_t(in.b), 0, 0u, 0));
                          st = run(qo1, kr1, vr1, 0u, R, -5, dev_params(dp), variant == 0);
                      } else {
                          for (uint32_t row = 0; row < R && st.ok(); ++row) st = run(qo1, kr1, vr1, row, 1u, int32_t(in.b + row), nullptr, false);
                      }
                      if (!ok_or(st, why) || !sync(why)) return false;
                      if (std::memcmp(kr.p<uint8_t>(), kr1.p<uint8_t>(), size_t(rb)) != 0 ||
                          std::memcmp(vr.p<uint8_t>(), vr1.p<uint8_t>(), size_t(rb)) != 0 ||
                          std::memcmp(qo.p<uint8_t>(), qo1.p<uint8_t>(), size_t(R) * nq * hd * 2u) != 0) {
                          return *why = "variant " + std::to_string(variant) + " differs", false;
                      }
                  }
                  return true;
              },
              show_g) &&
          all;

    // G7 GQA attention.
    all = prop::check<GIn>(
              "G7 gqa_attn: d_params(split 0) == nullptr bitwise, forced splits ~ heuristic", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 8));                    // T
                  in.b    = uint32_t(r.below(6000));                    // anchor_pos
                  in.c    = uint32_t(r.below(2));                       // causal
                  in.d    = uint32_t(r.range(1, kDfMaxSplits));         // forced splits
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng      r(in.seed);
                  const uint32_t nq = kDfNumQHeads, nkv = kDfNumKvHeads, hd = kDfHeadDim, cap = kDfRingCap, T = in.a;
                  const uint64_t qb = uint64_t(T) * nq * hd * 2u, rb = uint64_t(cap) * nkv * hd * 2u;
                  HBuf           q, kr, vr, o, o2, part, dp;
                  if (!alloc(qb, &q) || !alloc(rb, &kr) || !alloc(rb, &vr) || !alloc(qb, &o) || !alloc(qb, &o2) ||
                      !alloc(qw4_df_attn_partial_bytes(nq, hd, T, kDfMaxSplits), &part) || !alloc(sizeof(DFlashStepParamsDev), &dp)) {
                      return *why = "alloc", false;
                  }
                  fill_bf16(q, qb / 2u, r, 1.0f);
                  fill_bf16(kr, rb / 2u, r, 1.0f);
                  fill_bf16(vr, rb / 2u, r, 1.0f);
                  const bool causal = in.c != 0u;
                  if (!ok_or(qw4_df_gqa_attn_exact(*g_ctx->s, q.v(), kr.v(), vr.v(), o.v(), part.v(), nq, nkv, hd, cap, kDfWindow, T,
                                                   int32_t(in.b), nullptr, causal),
                             why)) {
                      return false;
                  }
                  put_params(dp, params(int32_t(in.b), 0, 0, 0u, int32_t(T)));
                  if (!ok_or(qw4_df_gqa_attn_exact(*g_ctx->s, q.v(), kr.v(), vr.v(), o2.v(), part.v(), nq, nkv, hd, cap, kDfWindow, T,
                                                   -1, dev_params(dp), causal),
                             why) ||
                      !sync(why)) {
                      return false;
                  }
                  if (std::memcmp(o.p<uint8_t>(), o2.p<uint8_t>(), size_t(qb)) != 0) return *why = "d_params != nullptr", false;
                  put_params(dp, params(int32_t(in.b), 0, 0, in.d, int32_t(T)));
                  if (!ok_or(qw4_df_gqa_attn_exact(*g_ctx->s, q.v(), kr.v(), vr.v(), o2.v(), part.v(), nq, nkv, hd, cap, kDfWindow, T,
                                                   -1, dev_params(dp), causal),
                             why) ||
                      !sync(why)) {
                      return false;
                  }
                  for (uint64_t i = 0; i < qb / 2u; ++i) {
                      const float a = bf2f(o.p<uint16_t>()[i]), b = bf2f(o2.p<uint16_t>()[i]);
                      if (!(std::fabs(a - b) <= 8e-3f + 1e-2f * std::fabs(a))) return *why = "split mismatch at " + std::to_string(i), false;
                  }
                  return true;
              },
              show_g) &&
          all;

    // G8 NVFP4 quantiser error bound.
    all = prop::check<GIn>(
              "G8 NVFP4 quantiser dequant error bound", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 40));       // n
                  in.b    = uint32_t(r.range(1, 24)) * 16u; // k
                  in.c    = uint32_t(r.below(6));           // scale exponent
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng      r(in.seed);
                  const uint64_t n = uint64_t(in.a) * in.b;
                  HBuf           w, q, sb, st;
                  if (!alloc(n * 2u, &w) || !alloc(n / 2u, &q) || !alloc(n / 16u, &sb) || !alloc(4u, &st)) return *why = "alloc", false;
                  fill_bf16(w, n, r, std::ldexp(1.0f, -int(in.c) * 3));
                  if (r.chance(1, 3)) std::memset(w.p<uint8_t>(), 0, size_t(in.b) * 2u);  // an all-zero row
                  if (!ok_or(qw4_df_quantize_nvfp4_weight_exact(*g_ctx->s, w.v(), q.at(0, n / 2u), sb.at(0, n / 16u), st.at(0, 4), in.a, in.b), why) ||
                      !sync(why)) {
                      return false;
                  }
                  const float stv = st.p<float>()[0];
                  if (!(stv > 0.0f) || !std::isfinite(stv)) return *why = "bad tensor scale", false;
                  for (uint64_t b = 0; b < n / 16u; ++b) {
                      double bmax = 0.0;
                      for (uint32_t j = 0; j < 16u; ++j) bmax = std::max(bmax, std::fabs(double(bf2f(w.p<uint16_t>()[b * 16u + j]))));
                      const double sbv = double(e4m3_f(sb.p<uint8_t>()[b]));
                      for (uint32_t j = 0; j < 16u; ++j) {
                          const uint64_t e   = b * 16u + j;
                          const uint8_t  by  = q.p<uint8_t>()[e / 2u];
                          const uint32_t nib = (e & 1u) != 0u ? uint32_t(by >> 4) : uint32_t(by & 0xFu);
                          const double   deq = double(stv) * sbv * double(e2m1_f(nib));
                          const double   err = std::fabs(double(bf2f(w.p<uint16_t>()[e])) - deq);
                          if (err > (1.125 * bmax / 6.0 + double(stv) / 512.0) * (1.0 + 1e-6)) return *why = "error bound at " + std::to_string(e), false;
                      }
                  }
                  return true;
              },
              show_g) &&
          all;

    // G9 selector structure.
    all = prop::check<GIn>(
              "G9 candidate_selector: nk, valid ids, probs in (0, 1], d_params anchor == host anchor", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kDfMaxDraft));   // k_draft
                  in.b    = uint32_t(r.range(1, 16));            // top_k
                  in.c    = uint32_t(r.range(1, 16)) * 4u;       // rank
                  in.d    = uint32_t(r.range(17, 700));          // vocab
                  return in;
              },
              [](const GIn& in, std::string* why) {
                  prop::Rng      r(in.seed);
                  const uint32_t k = in.a, top_k = in.b, rank = in.c, V = in.d, H = 64;
                  HBuf           fh, sp, pc, sc, ci, cv, out, out2, dp;
                  if (!alloc(uint64_t(k) * H * 2u, &fh) || !alloc(uint64_t(rank) * H * 2u, &sp) || !alloc(uint64_t(V) * rank * 2u, &pc) ||
                      !alloc(uint64_t(V) * rank * 2u, &sc) || !alloc(uint64_t(k) * kDfTopK * 4u, &ci) || !alloc(uint64_t(k) * kDfTopK * 4u, &cv) ||
                      !alloc(kDfPackInts * 4u, &out) || !alloc(kDfPackInts * 4u, &out2) || !alloc(sizeof(DFlashStepParamsDev), &dp)) {
                      return *why = "alloc", false;
                  }
                  fill_bf16(fh, uint64_t(k) * H, r, 1.0f);
                  fill_bf16(sp, uint64_t(rank) * H, r, 0.1f);
                  fill_bf16(pc, uint64_t(V) * rank, r, 1.0f);
                  fill_bf16(sc, uint64_t(V) * rank, r, 1.0f);
                  for (uint64_t i = 0; i < uint64_t(k) * kDfTopK; ++i) {
                      ci.p<int32_t>()[i] = r.chance(1, 10) ? -1 : int32_t(r.below(V + 5u));  // some invalid ids
                      cv.p<float>()[i]   = gauss(r) * 3.0f;
                  }
                  for (uint32_t s = 0; s < k; ++s) ci.p<int32_t>()[s * kDfTopK] = int32_t(r.below(V));  // >= 1 valid per row
                  const int32_t anchor = int32_t(r.below(V));
                  if (!ok_or(qw4_df_candidate_selector_exact(*g_ctx->s, fh.v(), sp.v(), pc.v(), sc.v(), ci.v(), cv.v(), uint32_t(anchor), nullptr,
                                                             k, V, H, rank, top_k, 1.0f, out.v()),
                             why)) {
                      return false;
                  }
                  put_params(dp, params(0, 0, anchor, 0u, 0));
                  if (!ok_or(qw4_df_candidate_selector_exact(*g_ctx->s, fh.v(), sp.v(), pc.v(), sc.v(), ci.v(), cv.v(), 999999u, dev_params(dp),
                                                             k, V, H, rank, top_k, 1.0f, out2.v()),
                             why) ||
                      !sync(why)) {
                      return false;
                  }
                  const int32_t* o = out.p<int32_t>();
                  if (std::memcmp(o, out2.p<int32_t>(), kDfPackInts * 4u) != 0) return *why = "d_params anchor != host anchor", false;
                  if (o[kDfPackNkOff] != int32_t(k)) return *why = "nk != k_draft", false;
                  for (uint32_t s = 0; s < k; ++s) {
                      const int32_t id = o[kDfPackIdsOff + s];
                      bool          found = false;
                      for (uint32_t j = 0; j < top_k; ++j) {
                          const int32_t c = ci.p<int32_t>()[s * kDfTopK + j];
                          found           = found || (c == id && c >= 0 && uint32_t(c) < V);
                      }
                      float p;
                      std::memcpy(&p, &o[kDfPackProbsOff + s], 4);
                      if (!found) return *why = "id not a valid candidate at step " + std::to_string(s), false;
                      if (!(p > 0.0f && p <= 1.0f)) return *why = "prob out of (0, 1] at step " + std::to_string(s), false;
                  }
                  for (uint32_t s = k; s < kDfMaxDraft; ++s) {
                      if (o[kDfPackIdsOff + s] != 0 || o[kDfPackProbsOff + s] != 0) return *why = "unused slot not zero", false;
                  }
                  return true;
              },
              show_g) &&
          all;
    return all;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 200);
    prop::print_banner("prop_qwen4_dflash_kernels", cfg);

    tally(cpu_props(cfg));

    Ctx    ctx;
    Status st = CudaDevice::create(&ctx.dev, 0);
    if (!st.ok() || ctx.dev == nullptr || ctx.dev->caps().sm_major < 8) {
        std::printf("SKIP: no usable CUDA device (%s) -- GPU properties not run\n", st.ok() ? "sm < 8.0" : st.message.c_str());
        std::printf("%s\n", g_failures == 0 ? "CPU PROPERTIES PASS" : "FAILED");
        return g_failures != 0 ? 1 : 77;
    }
    st = CudaStream::create(*ctx.dev, &ctx.s);
    if (!st.ok()) {
        std::fprintf(stderr, "CudaStream::create failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("Device: %s (sm_%d%d)\n", ctx.dev->caps().name.c_str(), ctx.dev->caps().sm_major, ctx.dev->caps().sm_minor);
    g_ctx = &ctx;
    tally(gpu_props(cfg));
    g_ctx = nullptr;
    ctx.s.reset();
    ctx.dev.reset();

    if (g_failures == 0) {
        std::printf("=== ALL QWEN4 DFLASH KERNEL PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
