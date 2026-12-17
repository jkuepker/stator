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
//   C8 v25 fast lm_head chunking: 1..288 chunks covering V, <= the baseline count, == it while V <= 288 x 256
//   C9 rollback toggles (STATOR_NO_V25_DFLASH_FAST_LMHEAD / _FUSE): set <=> present, non-empty, != "0"; live reads
// GPU properties (skipped with exit 77 when no CUDA device and every CPU property passed; min(trials, 12) each):
//   G1 capture_tap placement exact; G2 merge_top16 == host merge bitwise; G3 linear_bf16 R-row == 1-row bitwise;
//   G4 dyn_conv block_len restart == per-block launches bitwise, d_params{block_len 0} == nullptr;
//   G5 rmsnorm R-row == 1-row and in-place == out-of-place bitwise; G6 q/k rope ring: pos0 == d_params variants,
//   R-row == R one-row launches at pos0 + r (ring wraparound), only slots (pos0 + r) % cap written;
//   G7 GQA attention: d_params(split_kv 0) == nullptr bitwise, forced splits close to the heuristic;
//   G8 NVFP4 quantiser dequant error bound; G9 selector: nk == k_draft, ids drawn from valid candidates,
//   probs in (0, 1], d_params anchor == host anchor bitwise.
//   G10 lm_head_top16 over BF16 / FP8_PerRow / NVFP4_G16 (row_scale, row_scale x s_tensor, s_tensor), V 16..600 /
//   2000..6000 / > 288 x 256, H 1..300 / 16..256 / 2048, rows 1..16, injected cross-chunk ties, NaN scales / codes,
//   -0 logits: (id, value bits) == a host FP32 replica (lane order + butterfly), strict order, fast ==
//   STATOR_NO_V25_DFLASH_FAST_LMHEAD=1 bitwise, R-row == 1-row launches bitwise.
//   G11 dyn_conv_rmsnorm (rows 1..16, H <= 8192, conv_k 1 / 2, side 0 / 1, residual on / off, d_params nullptr /
//   block_len 0 / 1..8) == dyn_conv_exact + rmsnorm_exact bitwise, fused and STATOR_NO_V25_DFLASH_FUSE rollback.
//   G12 kernel resource audit: 27 qw4_df_* / qw4_dfm_* kernels, max localSizeBytes == 0.
//   G13 v25 coalesced NVFP4 linear / SwiGLU (rows 1..8, K {16, 64, 512, 528, 2048, 2064, 6144, 10240, 16 m}, N {1, 7,
//   33, 256, 2048, 6144}, x 16- / 4-byte aligned, s_tensor present / absent, "-0" codes): exact-representable inputs =>
//   coalesced == STATOR_NO_V25_DFLASH_COALESCED_MMA=1 baseline bitwise; gaussian => linear == host FP32 replica
//   bitwise and both paths vs FP64 within the FP32-reorder bound; toggle "" / "0" == coalesced, "1" / "yes" / "00" ==
//   baseline; R-row == 1-row; fused [2N, K] == separate SwiGLU. Fixed anchors cover K 6144 / 10240, N 2048 / 6144.
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure, 77 = no usable CUDA device (CPU properties passed).

#include "models/qwen4/kernels/qw4_dflash_kernels.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

// Sets (value != nullptr) or unsets an environment variable for one scope, restoring the previous state on every exit
// path (an early `return false` never leaks a rollback toggle into later properties).
class EnvScope {
public:
    EnvScope(const char* name, const char* value) : name_(name) {
        const char* old = std::getenv(name);
        had_            = old != nullptr;
        if (had_) old_ = old;
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ~EnvScope() {
        if (had_) {
            ::setenv(name_.c_str(), old_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    EnvScope(const EnvScope&)            = delete;
    EnvScope& operator=(const EnvScope&) = delete;

private:
    std::string name_;
    std::string old_;
    bool        had_ = false;
};

// Host FP32 replica of the lm_head kernels' per-(row, vocab) dot: lane l accumulates chunks c = l, l + 32, ... (chunk
// = 8 / 16 elements in the vectorised order, 1 element otherwise) with fmaf, then the xor butterfly of qw4_warp_sum.
float replica_dot(const float* x, const float* w, uint32_t H, uint32_t chunk) {
    float          acc[32] = {};
    const uint32_t n       = H / chunk;
    for (uint32_t l = 0; l < 32u; ++l) {
        for (uint32_t c = l; c < n; c += 32u) {
            for (uint32_t j = 0; j < chunk; ++j) acc[l] = std::fma(x[c * chunk + j], w[c * chunk + j], acc[l]);
        }
    }
    for (uint32_t o = 16u; o > 0u; o >>= 1) {
        float nx[32];
        for (uint32_t l = 0; l < 32u; ++l) nx[l] = acc[l] + acc[l ^ o];
        std::memcpy(acc, nx, sizeof(acc));
    }
    return acc[0];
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

    all = prop::check<uint32_t>(
              "C8 fast lm_head chunking covers the shard (<= 288 chunks, == baseline while V <= 288 x 256)", cfg,
              [](prop::Rng& r) {
                  switch (r.below(4)) {
                      case 0: return uint32_t(r.range(16, 600));
                      case 1: return uint32_t(r.range(kDfLmHeadFastMaxChunk * kDfLmHeadChunk - 300u,
                                                      kDfLmHeadFastMaxChunk * kDfLmHeadChunk + 300u));
                      default: return uint32_t(r.range(16, 1u << 20));
                  }
              },
              [](const uint32_t& V, std::string* why) {
                  const uint32_t c  = qw4_df_lm_head_fast_chunks(V);
                  const uint64_t sz = (uint64_t(V) + c - 1u) / c;
                  if (c < 1u || c > kDfLmHeadFastMaxChunk) return *why = "chunks out of range", false;
                  if (sz * c < V) return *why = "does not cover", false;
                  if (uint64_t(c - 1u) * sz >= V) return *why = "empty trailing chunk", false;
                  if (c > qw4_df_lm_head_chunks(V)) return *why = "more chunks than the baseline", false;
                  if (V <= kDfLmHeadFastMaxChunk * kDfLmHeadChunk && c != qw4_df_lm_head_chunks(V)) {
                      return *why = "differs from the baseline below the cap", false;
                  }
                  return true;
              },
              [](const uint32_t& V) { return fmt_u("V", V); }) &&
          all;

    all = prop::check<uint32_t>(
              "C9 rollback toggles: set <=> present, non-empty and != \"0\"; read live on every call", cfg,
              [](prop::Rng& r) { return uint32_t(r.below(8)); },
              [](const uint32_t& k, std::string* why) {
                  static const char* const kVals[8] = {nullptr, "", "0", "1", "yes", "00", "false", " 0"};
                  const bool               expect   = kVals[k] != nullptr && k >= 3u;
                  const char* const        names[3] = {"STATOR_PROP_DF_ENV_PROBE", "STATOR_NO_V25_DFLASH_FAST_LMHEAD",
                                                       "STATOR_NO_V25_DFLASH_FUSE"};
                  for (const char* nm : names) {
                      const EnvScope env(nm, kVals[k]);
                      if (qw4_df_env_flag_set(nm) != expect) return *why = std::string("flag ") + nm, false;
                  }
                  {
                      const EnvScope env(names[1], kVals[k]);
                      if (qw4_df_fast_lmhead_enabled() == expect) return *why = "fast lm_head toggle", false;
                  }
                  {
                      const EnvScope env(names[2], kVals[k]);
                      if (qw4_df_fuse_enabled() == expect) return *why = "fuse toggle", false;
                  }
                  return true;
              },
              [](const uint32_t& k) { return fmt_u("value_idx", k); }) &&
          all;

    all = prop::check<uint32_t>(
              "C10 register-only IEEE sincos <= 1 ULP across [-2^128, 2^128] & RoPE angles up to 10M ctx", cfg,
              [](prop::Rng& r) {
                  const uint32_t mode = uint32_t(r.below(4));
                  if (mode == 0u) {  // actual NeoX RoPE angle pos * expf(-logf(1e7) * 2i / 128)
                      const uint32_t pos  = uint32_t(r.below(10000000));
                      const uint32_t pair = uint32_t(r.below(64));
                      const float    inv  = std::exp((-std::log(kDfRopeTheta) * float(2u * pair)) / 128.0f);
                      const float    ang  = float(pos) * inv;
                      return fbits(r.chance(1, 4) ? -ang : ang);
                  }
                  if (mode == 1u) {  // near-multiples of pi/2 in Cody-Waite domain (q in [1, 41722], +/-1 ULP, incl. 0x474d246f)
                      if (r.chance(1, 32)) return r.chance(1, 2) ? 0x474d246fu : (0x80000000u | 0x474d246fu);
                      constexpr double kPiHalf = 1.570796326794896619231321691639751442;
                      const uint32_t   q       = uint32_t(r.range(1, 41722));
                      const uint32_t   ub      = fbits(static_cast<float>(double(q) * kPiHalf));
                      const int32_t    delta   = int32_t(r.below(3)) - 1;
                      const uint32_t   u       = uint32_t(int32_t(ub) + delta);
                      return r.chance(1, 2) ? (u ^ 0x80000000u) : u;
                  }
                  if (mode == 2u) {  // near-multiples of pi/2 in Payne-Hanek domain (|x| >= 65536 up to ~2^52)
                      constexpr double kPiHalf = 1.570796326794896619231321691639751442;
                      const uint32_t   sh      = uint32_t(r.range(16, 50));
                      const uint64_t   q       = uint64_t(r.range(1, 4096)) + (uint64_t(1) << (sh - 12u));
                      const uint32_t   ub      = fbits(static_cast<float>(double(q) * kPiHalf));
                      const int32_t    delta   = int32_t(r.below(3)) - 1;
                      const uint32_t   u       = uint32_t(int32_t(ub) + delta);
                      return r.chance(1, 2) ? (u ^ 0x80000000u) : u;
                  }
                  const uint32_t exp_b = uint32_t(r.below(255));  // unbiased exponents -127..127 (subnormal + normal)
                  const uint32_t mant  = uint32_t(r.below(1u << 23));
                  const uint32_t sign  = r.chance(1, 2) ? 0x80000000u : 0u;
                  return sign | (exp_b << 23) | mant;
              },
              [](const uint32_t& u, std::string* why) {
                  float x = 0.0f;
                  std::memcpy(&x, &u, 4);
                  float sn = 0.0f, cs = 0.0f;
                  qw4_df_sincosf_bits_exact(x, u, &sn, &cs);
                  if ((u & 0x7FFFFFFFu) == 0u) {
                      if (fbits(sn) != u || cs != 1.0f) return *why = "+-0 identity", false;
                      return true;
                  }
                  const float sr = float(std::sin(double(x)));
                  const float cr = float(std::cos(double(x)));
                  auto ord_k = [](uint32_t b) -> uint32_t { return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u); };
                  auto ulp_d = [&](float a, float b) -> uint32_t {
                      if (a == 0.0f && b == 0.0f) return 0u;
                      const uint32_t ka = ord_k(fbits(a)), kb = ord_k(fbits(b));
                      return ka >= kb ? (ka - kb) : (kb - ka);
                  };
                  if (ulp_d(sn, sr) > 1u) return *why = "sin > 1 ULP", false;
                  if (ulp_d(cs, cr) > 1u) return *why = "cos > 1 ULP", false;
                  return true;
              },
              [](const uint32_t& u) { return fmt_u("float_bits", u); }) &&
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

constexpr const char* kFastLmEnv = "STATOR_NO_V25_DFLASH_FAST_LMHEAD";
constexpr const char* kFuseEnv   = "STATOR_NO_V25_DFLASH_FUSE";

// G10 body. in.a = format (0 BF16, 1 FP8_PerRow, 2 NVFP4 row_scale, 3 NVFP4 row_scale x s_tensor, 4 NVFP4 s_tensor),
// in.b = V, in.c = H, in.d = rows, in.e = vocab_offset. Managed buffers are 256-byte aligned, so the kernels take the
// vectorised order exactly when H allows it (BF16: H % 8 == 0, FP8 / NVFP4: H % 16 == 0), like the replica.
bool prop_lm_head(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t fmt = in.a, V = in.b, H = in.c, R = in.d, off = in.e;
    const bool     fp4 = fmt >= 2u, fp8 = fmt == 1u, bf16 = fmt == 0u;
    const bool     use_rs = fmt >= 1u && fmt <= 3u, use_st = fmt >= 3u;
    const uint64_t wbytes = fp4 ? uint64_t(V) * H / 2u : (fp8 ? uint64_t(V) * H : uint64_t(V) * H * 2u);
    const uint64_t wrow   = wbytes / V;
    const uint32_t nblk   = H / 16u;
    HBuf           w, sb, rs, st, h, ids_f, vals_f, ids_b, vals_b, ids1, vals1;
    if (!alloc(wbytes, &w) || !alloc(fp4 ? uint64_t(V) * nblk : 16u, &sb) || !alloc(uint64_t(V) * 4u, &rs) || !alloc(4u, &st) ||
        !alloc(uint64_t(R) * H * 2u, &h) || !alloc(uint64_t(R) * kDfTopK * 4u, &ids_f) || !alloc(uint64_t(R) * kDfTopK * 4u, &vals_f) ||
        !alloc(uint64_t(R) * kDfTopK * 4u, &ids_b) || !alloc(uint64_t(R) * kDfTopK * 4u, &vals_b) || !alloc(kDfTopK * 4u, &ids1) ||
        !alloc(kDfTopK * 4u, &vals1)) {
        return *why = "alloc", false;
    }
    fill_bf16(h, uint64_t(R) * H, r, 1.0f);
    uint8_t* wp  = w.p<uint8_t>();
    uint8_t* sbp = sb.p<uint8_t>();
    float*   rsp = rs.p<float>();
    if (bf16) {
        fill_bf16(w, uint64_t(V) * H, r, 0.2f);
    } else if (fp8) {
        for (uint64_t i = 0; i < wbytes; ++i) {
            wp[i] = r.chance(1, 4000) ? uint8_t(0x7Fu) : uint8_t((r.below(2) << 7) | (r.range(3, 10) << 3) | r.below(8));
        }
    } else {
        r.fill(wp, size_t(wbytes));  // every nibble incl. the "-0" code 0x8
        for (uint64_t i = 0; i < uint64_t(V) * nblk; ++i) sbp[i] = uint8_t((r.below(2) << 7) | (r.range(4, 9) << 3) | r.below(8));
        if (r.chance(1, 4)) sbp[r.below(uint64_t(V) * nblk)] = 0x7Fu;  // NaN block scale -> -inf logit
    }
    for (uint32_t v = 0; v < V; ++v) rsp[v] = (r.chance(1, 8) ? -1.0f : 1.0f) * unif(r, 0.25f, 2.0f);
    st.p<float>()[0] = unif(r, 0.5f, 1.5f);
    // Exact duplicates in distant rows (ties across chunks), a NaN row scale, a zero row with a negative scale (-0).
    const uint32_t ndup = uint32_t(r.range(1, 3));
    for (uint32_t k = 0; k < ndup; ++k) {
        const uint32_t src = uint32_t(r.below(V));
        const uint32_t dst = uint32_t((uint64_t(src) + V / 2u + r.below(V / 4u + 1u)) % V);
        if (src == dst) continue;
        std::memcpy(wp + uint64_t(dst) * wrow, wp + uint64_t(src) * wrow, size_t(wrow));
        if (fp4) std::memcpy(sbp + uint64_t(dst) * nblk, sbp + uint64_t(src) * nblk, nblk);
        rsp[dst] = rsp[src];
    }
    if (use_rs && r.chance(1, 2)) rsp[r.below(V)] = std::numeric_limits<float>::quiet_NaN();
    if (r.chance(1, 2)) {
        const uint32_t z = uint32_t(r.below(V));
        std::memset(wp + uint64_t(z) * wrow, 0, size_t(wrow));
        rsp[z] = -std::fabs(rsp[z]);
    }

    DenseWeight dw{};
    dw.w      = w.at(0, wbytes);
    dw.n_rows = V;
    dw.k_cols = H;
    dw.quant  = fp4 ? QuantKind::NVFP4_G16 : (fp8 ? QuantKind::FP8_PerRow : QuantKind::None);
    if (fp4) dw.s_block = sb.at(0, uint64_t(V) * nblk);
    if (use_rs) dw.row_scale = rs.at(0, uint64_t(V) * 4u);
    if (use_st) dw.s_tensor = st.at(0, 4u);

    auto run = [&](bool fast, BufferView hv, uint32_t rows, const HBuf& ids, const HBuf& vals) {
        const EnvScope env(kFastLmEnv, fast ? nullptr : "1");
        return qw4_df_lm_head_top16_exact(*g_ctx->s, hv, dw, off, rows, ids.v(), vals.v());
    };
    if (!ok_or(run(true, h.v(), R, ids_f, vals_f), why) || !ok_or(run(false, h.v(), R, ids_b, vals_b), why) || !sync(why)) {
        return false;
    }
    const size_t ob = size_t(R) * kDfTopK * 4u;
    if (std::memcmp(ids_f.p<int32_t>(), ids_b.p<int32_t>(), ob) != 0 || std::memcmp(vals_f.p<float>(), vals_b.p<float>(), ob) != 0) {
        return *why = "fast != STATOR_NO_V25_DFLASH_FAST_LMHEAD=1 baseline", false;
    }

    // Host FP32 replica (exact dequantisation, lane order, butterfly, scale epilogue, NaN -> -inf, top-16 order).
    const uint32_t     chunk = bf16 ? ((H % 8u) == 0u ? 8u : 1u) : ((H % 16u) == 0u ? 16u : 1u);
    std::vector<float> wf(uint64_t(V) * H), xf(H);
    for (uint64_t i = 0; i < uint64_t(V) * H; ++i) {
        if (bf16) {
            uint16_t b;
            std::memcpy(&b, wp + 2u * i, 2);
            wf[i] = bf2f(b);
        } else if (fp8) {
            wf[i] = e4m3_f(wp[i]);
        } else {
            const uint8_t  byte = wp[i / 2u];
            const uint32_t nib  = (i & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 0xFu);
            wf[i]               = e2m1_f(nib) * e4m3_f(sbp[i / 16u]);
        }
    }
    const float stv = use_st ? st.p<float>()[0] : 1.0f;
    std::vector<std::pair<float, int32_t>> all_c(V);
    for (uint32_t row = 0; row < R; ++row) {
        for (uint32_t k = 0; k < H; ++k) xf[k] = bf2f(h.p<uint16_t>()[uint64_t(row) * H + k]);
        for (uint32_t v = 0; v < V; ++v) {
            const float acc = replica_dot(xf.data(), wf.data() + uint64_t(v) * H, H, chunk);
            float       l   = acc;
            if (fp8) {
                l = rsp[v] * acc;
            } else if (fp4) {
                const float sc = use_rs ? rsp[v] * stv : stv;
                l              = sc * acc;
            }
            all_c[v] = {std::isnan(l) ? -std::numeric_limits<float>::infinity() : l, int32_t(v)};
        }
        std::partial_sort(all_c.begin(), all_c.begin() + kDfTopK, all_c.end(),
                          [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                              return qw4_df_better(a.first, a.second, b.first, b.second);
                          });
        const int32_t* gi = ids_f.p<int32_t>() + uint64_t(row) * kDfTopK;
        const float*   gv = vals_f.p<float>() + uint64_t(row) * kDfTopK;
        for (uint32_t j = 0; j < kDfTopK; ++j) {
            if (gi[j] != int32_t(uint32_t(all_c[j].second) + off) || fbits(gv[j]) != fbits(all_c[j].first)) {
                return *why = "row " + std::to_string(row) + " slot " + std::to_string(j) + " != host FP32 replica", false;
            }
            if (j > 0u && !qw4_df_better(gv[j - 1u], gi[j - 1u], gv[j], gi[j])) return *why = "order not strict", false;
        }
        // Row-independence: this row alone (1-row launch on its slice) == row `row` of the R-row launch.
        if (!ok_or(run(true, h.at(uint64_t(row) * H * 2u, uint64_t(H) * 2u), 1u, ids1, vals1), why) || !sync(why)) return false;
        if (std::memcmp(ids1.p<int32_t>(), gi, kDfTopK * 4u) != 0 || std::memcmp(vals1.p<float>(), gv, kDfTopK * 4u) != 0) {
            return *why = "row " + std::to_string(row) + ": 1-row launch != R-row launch", false;
        }
    }
    return true;
}

// G11 body. in.a = rows, in.b = H, in.c = conv_g, in.d = d_params mode / block_len, in.e = conv_k | side | residual.
bool prop_dyn_conv_rmsnorm(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, H = in.b, Cg = in.c, G = H / Cg, Kc = 1u + (in.e & 1u), side = (in.e >> 1) & 1u;
    const bool     add   = ((in.e >> 2) & 1u) != 0u;
    const uint32_t pmode = in.d % 3u;  // 0: d_params nullptr, 1: block_len 0, 2: block_len 1..8
    const int32_t  bl    = pmode == 2u ? int32_t(1u + (in.d / 3u) % 8u) : 0;
    const uint64_t hb    = uint64_t(R) * H * 2u;
    HBuf           x, kp, base, nw, res0, y, out_ref, res_ref, out_f, res_f, scr, dp;
    if (!alloc(hb, &x) || !alloc(uint64_t(R) * 2u * Kc * G * 2u, &kp) || !alloc(2u * Kc * H * 2u, &base) || !alloc(uint64_t(H) * 2u, &nw) ||
        !alloc(hb, &res0) || !alloc(hb, &y) || !alloc(hb, &out_ref) || !alloc(hb, &res_ref) || !alloc(hb, &out_f) || !alloc(hb, &res_f) ||
        !alloc(hb, &scr) || !alloc(sizeof(DFlashStepParamsDev), &dp)) {
        return *why = "alloc", false;
    }
    fill_bf16(x, uint64_t(R) * H, r, 1.0f);
    fill_bf16(kp, uint64_t(R) * 2u * Kc * G, r, 0.5f);
    fill_bf16(base, 2u * Kc * H, r, 0.5f);
    fill_bf16(nw, H, r, 1.0f);
    fill_bf16(res0, uint64_t(R) * H, r, 2.0f);
    put_params(dp, params(3, 4, 5, 0u, bl));
    const DFlashStepParamsDev* d = pmode == 0u ? nullptr : dev_params(dp);
    std::memcpy(res_ref.p<uint8_t>(), res0.p<uint8_t>(), size_t(hb));
    if (!ok_or(qw4_df_dyn_conv_exact(*g_ctx->s, x.v(), kp.v(), base.v(), y.v(), R, H, Kc, Cg, side, d), why) ||
        !ok_or(qw4_df_rmsnorm_exact(*g_ctx->s, y.v(), nw.v(), out_ref.v(), R, H, 1e-6f, add, res_ref.v()), why) || !sync(why)) {
        return false;
    }
    for (int variant = 0; variant < 3; ++variant) {  // fused, rollback + scratch, rollback (out as the intermediate)
        const EnvScope env(kFuseEnv, variant == 0 ? nullptr : "1");
        std::memcpy(res_f.p<uint8_t>(), res0.p<uint8_t>(), size_t(hb));
        std::memset(out_f.p<uint8_t>(), 0x5A, size_t(hb));
        if (!ok_or(qw4_df_dyn_conv_rmsnorm_exact(*g_ctx->s, x.v(), kp.v(), base.v(), nw.v(), out_f.v(), R, H, Kc, Cg, side, 1e-6f, add,
                                                 add ? res_f.v() : BufferView{}, d, variant == 1 ? scr.v() : BufferView{}),
                   why) ||
            !sync(why)) {
            return false;
        }
        if (std::memcmp(out_f.p<uint8_t>(), out_ref.p<uint8_t>(), size_t(hb)) != 0) {
            return *why = "out differs (variant " + std::to_string(variant) + ")", false;
        }
        if (add && std::memcmp(res_f.p<uint8_t>(), res_ref.p<uint8_t>(), size_t(hb)) != 0) {
            return *why = "res_inout differs (variant " + std::to_string(variant) + ")", false;
        }
    }
    return true;
}

// ---- G13: v25 coalesced warp-per-row NVFP4 linear / SwiGLU (rows <= 8) ---------------------------------------------
constexpr const char* kCoEnv = "STATOR_NO_V25_DFLASH_COALESCED_MMA";

// IEEE BF16 ULP distance on the ordered-integer line (+0 and -0 are 0 ULP apart).
uint32_t bf16_ulp(uint16_t a, uint16_t b) {
    if ((a & 0x7FFFu) == 0u && (b & 0x7FFFu) == 0u) return 0u;
    auto key = [](uint16_t v) -> uint32_t {
        return (v & 0x8000u) != 0u ? (~uint32_t(v) & 0xFFFFu) : (uint32_t(v) | 0x8000u);
    };
    const uint32_t ka = key(a), kb = key(b);
    return ka >= kb ? ka - kb : kb - ka;
}

// FP32 bound of a K-term dot in either order (lane-strided fmaf + butterfly, or k16 tensor-core steps).
double co_fp32_err(uint32_t K, double s_abs) { return (double(K) / 8.0 + 64.0) * 0x1p-24 * s_abs; }
// |bf16(fp32 dot) - FP64 dot|: FP32 error e plus the BF16 rounding (half ULP <= 2^-8 relative).
double co_lin_tol(double ref, double e) { return 0x1p-8 * (std::fabs(ref) + e) + e; }
// SwiGLU: FP32 errors eg / eu through silu (|silu'| <= 1.1, |silu(g)| <= max(|g|, 0.28)), the fast-math sigmoid and the
// BF16 rounding.
double co_swi_tol(double g, double u, double eg, double eu, double ref) {
    const double e = 1.1 * eg * (std::fabs(u) + eu) + (std::max(std::fabs(g), 0.28) + eg) * eu +
                     (0x1p-18 + std::fabs(g) * 0x1p-21) * std::fabs(ref);
    return 0x1p-8 * (std::fabs(ref) + e) + e;
}

// G13 body. in.a = rows (1..8), in.b = K (% 16 == 0), in.c = N, in.d = bit 0: x at +4 bytes (4-byte aligned staging),
// bit 1: s_tensor present, bit 2: exact-representable values (block scales {0.5, 1, 2, -1}, s_tensor 0.5, x = i / 8:
// every partial sum is exact, so coalesced == baseline bitwise); otherwise gaussian x (linear == the host FP32 replica
// of the lane order bitwise, both paths vs FP64 within the FP32-reorder + BF16 bound). Codes are random bytes (every
// nibble incl. the "-0" code 0x8).
bool prop_coalesced_mma(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, K = in.b, N = in.c;
    const bool     mis = (in.d & 1u) != 0u, use_st = (in.d & 2u) != 0u, exact = (in.d & 4u) != 0u;
    const uint64_t xoff = mis ? 4u : 0u, xb = uint64_t(R) * K * 2u;
    const uint64_t qb = uint64_t(N) * K / 2u, sbb = uint64_t(N) * K / 16u;
    HBuf           x, ql, sl, qgu, sgu, qg, sg, qu, su, st;
    if (!alloc(xb + 16u, &x) || !alloc(qb, &ql) || !alloc(sbb, &sl) || !alloc(2u * qb, &qgu) || !alloc(2u * sbb, &sgu) ||
        !alloc(qb, &qg) || !alloc(sbb, &sg) || !alloc(qb, &qu) || !alloc(sbb, &su) || !alloc(4u, &st)) {
        return *why = "alloc", false;
    }
    static constexpr uint8_t kPow2Sb[4] = {0x30u, 0x38u, 0x40u, 0xB8u};  // 0.5, 1, 2, -1
    auto fill_w = [&](const HBuf& q, const HBuf& sb, uint64_t nq, uint64_t ns) {
        r.fill(q.p<uint8_t>(), size_t(nq));
        for (uint64_t i = 0; i < ns; ++i) {
            sb.p<uint8_t>()[i] = exact ? kPow2Sb[r.below(4)] : uint8_t((r.below(2) << 7) | (r.range(4, 8) << 3) | r.below(8));
        }
    };
    fill_w(ql, sl, qb, sbb);
    fill_w(qgu, sgu, 2u * qb, 2u * sbb);
    std::memcpy(qg.p<uint8_t>(), qgu.p<uint8_t>(), size_t(qb));  // separate gate / up allocations
    std::memcpy(qu.p<uint8_t>(), qgu.p<uint8_t>() + qb, size_t(qb));
    std::memcpy(sg.p<uint8_t>(), sgu.p<uint8_t>(), size_t(sbb));
    std::memcpy(su.p<uint8_t>(), sgu.p<uint8_t>() + sbb, size_t(sbb));
    const float stv  = exact ? 0.5f : unif(r, 0.5f, 1.5f);
    st.p<float>()[0] = stv;
    uint16_t*    xp  = reinterpret_cast<uint16_t*>(x.p<uint8_t>() + xoff);
    const double xs  = 0.5 / std::sqrt(double(K));
    for (uint64_t i = 0; i < uint64_t(R) * K; ++i) {
        xp[i] = exact ? f2bf(float(int32_t(r.below(17)) - 8) / 8.0f) : f2bf(float(double(gauss(r)) * xs));
    }
    auto dw = [&](const HBuf& q, const HBuf& sb, uint32_t n) {
        DenseWeight d{};
        d.w       = q.at(0, uint64_t(n) * K / 2u);
        d.s_block = sb.at(0, uint64_t(n) * K / 16u);
        if (use_st) d.s_tensor = st.at(0, 4u);
        d.n_rows = n;
        d.k_cols = K;
        d.quant  = QuantKind::NVFP4_G16;
        return d;
    };
    const DenseWeight wl = dw(ql, sl, N), wgu = dw(qgu, sgu, 2u * N), wg = dw(qg, sg, N), wu = dw(qu, su, N);
    const DenseWeight none{};

    // kind 0: linear, 1: fused [2N, K] SwiGLU, 2: separate SwiGLU; env nullptr = toggle unset. Fresh output per call;
    // the payload tail beyond rows * N elements must stay untouched.
    auto run = [&](int kind, const char* env, BufferView xv, uint32_t rows, std::vector<uint16_t>* o) -> bool {
        const uint64_t n_out = uint64_t(rows) * N;
        HBuf           y;
        if (!alloc(n_out * 2u, &y)) return *why = "alloc", false;
        std::memset(y.p<uint8_t>(), 0x6B, size_t(y.cb.size));
        Status s;
        {
            const EnvScope   env_scope(kCoEnv, env);
            const BufferView yv = y.at(0, n_out * 2u);
            s = kind == 0 ? qw4_df_linear_nvfp4_mma(*g_ctx->s, xv, wl, yv, BufferView{}, rows)
                          : qw4_df_swiglu_nvfp4_mma(*g_ctx->s, xv, kind == 1 ? wgu : wg, kind == 1 ? none : wu, yv, rows);
        }
        if (!ok_or(s, why) || !sync(why)) return false;
        for (uint64_t i = n_out * 2u; i < y.cb.size; ++i) {
            if (y.p<uint8_t>()[i] != 0x6Bu) return *why = "output written past rows * N", false;
        }
        o->assign(y.p<uint16_t>(), y.p<uint16_t>() + n_out);
        return true;
    };

    const BufferView      xv = x.at(xoff, xb);
    std::vector<uint16_t> lc, lb, sf, ss, sbs;
    if (!run(0, nullptr, xv, R, &lc) || !run(0, "1", xv, R, &lb) || !run(1, nullptr, xv, R, &sf) || !run(2, nullptr, xv, R, &ss) ||
        !run(1, "1", xv, R, &sbs)) {
        return false;
    }
    if (sf != ss) return *why = "coalesced: fused [2N, K] SwiGLU != separate (gate, up)", false;

    // Live rollback values: "" / "0" => coalesced bits, "yes" / "00" => baseline bits.
    const char* const on_vals[]  = {"", "0"};
    const char* const off_vals[] = {"yes", "00"};
    for (const char* v : on_vals) {
        std::vector<uint16_t> l, s;
        if (!run(0, v, xv, R, &l) || !run(1, v, xv, R, &s)) return false;
        if (l != lc || s != sf) return *why = std::string("toggle \"") + v + "\" != coalesced bits", false;
    }
    for (const char* v : off_vals) {
        std::vector<uint16_t> l, s;
        if (!run(0, v, xv, R, &l) || !run(1, v, xv, R, &s)) return false;
        if (l != lb || s != sbs) return *why = std::string("toggle \"") + v + "\" != baseline bits", false;
    }

    // Rows-exact on the coalesced path: each row alone == row `row` of the R-row launch.
    for (uint32_t row = 0; row < R; ++row) {
        const BufferView      x1 = x.at(xoff + uint64_t(row) * K * 2u, uint64_t(K) * 2u);
        std::vector<uint16_t> l1, s1;
        if (!run(0, nullptr, x1, 1u, &l1) || !run(1, nullptr, x1, 1u, &s1)) return false;
        if (std::memcmp(l1.data(), lc.data() + uint64_t(row) * N, size_t(N) * 2u) != 0 ||
            std::memcmp(s1.data(), sf.data() + uint64_t(row) * N, size_t(N) * 2u) != 0) {
            return *why = "row " + std::to_string(row) + ": 1-row launch != R-row launch", false;
        }
    }

    if (exact) {
        uint32_t max_ulp = 0u;
        for (uint64_t i = 0; i < lc.size(); ++i) max_ulp = std::max({max_ulp, bf16_ulp(lc[i], lb[i]), bf16_ulp(sf[i], sbs[i])});
        if (lc != lb || sf != sbs) {
            return *why = "exact-representable inputs: coalesced != baseline (max " + std::to_string(max_ulp) + " ULP)", false;
        }
        return true;
    }

    // Gaussian inputs: host FP32 replica (linear, bitwise) and FP64 references (both paths, linear + SwiGLU).
    auto deq = [&](const HBuf& q, const HBuf& sb, uint64_t e) {
        const uint8_t  byte = q.p<uint8_t>()[e / 2u];
        const uint32_t nib  = (e & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 0xFu);
        return e2m1_f(nib) * e4m3_f(sb.p<uint8_t>()[e / 16u]);  // exact
    };
    std::vector<float> xf(uint64_t(R) * K), wlf(uint64_t(N) * K), wgf(uint64_t(N) * K), wuf(uint64_t(N) * K);
    for (uint64_t i = 0; i < xf.size(); ++i) xf[i] = bf2f(xp[i]);
    for (uint64_t e = 0; e < wlf.size(); ++e) {
        wlf[e] = deq(ql, sl, e);
        wgf[e] = deq(qg, sg, e);
        wuf[e] = deq(qu, su, e);
    }
    const float  stl = use_st ? stv : 1.0f;
    const double sd  = stl;
    for (uint32_t row = 0; row < R; ++row) {
        const float* xr = xf.data() + uint64_t(row) * K;
        for (uint32_t n = 0; n < N; ++n) {
            const uint64_t i   = uint64_t(row) * N + n;
            const float*   wlr = wlf.data() + uint64_t(n) * K;
            const float*   wgr = wgf.data() + uint64_t(n) * K;
            const float*   wur = wuf.data() + uint64_t(n) * K;
            if (lc[i] != f2bf(stl * replica_dot(xr, wlr, K, 16u))) {
                return *why = "row " + std::to_string(row) + " col " + std::to_string(n) + ": linear != host FP32 replica", false;
            }
            double d = 0.0, ad = 0.0, g = 0.0, ag = 0.0, u = 0.0, au = 0.0;
            for (uint32_t c = 0; c < K; ++c) {
                const double xv_c = xr[c], a = xv_c * wlr[c], b = xv_c * wgr[c], e = xv_c * wur[c];
                d += a;
                ad += std::fabs(a);
                g += b;
                ag += std::fabs(b);
                u += e;
                au += std::fabs(e);
            }
            const double lref = sd * d;
            const double ltol = co_lin_tol(lref, co_fp32_err(K, sd * ad) + 0x1p-23 * std::fabs(lref));
            g *= sd;
            u *= sd;
            const double sref = g / (1.0 + std::exp(-g)) * u;
            const double stol = co_swi_tol(g, u, co_fp32_err(K, sd * ag) + 0x1p-23 * std::fabs(g),
                                           co_fp32_err(K, sd * au) + 0x1p-23 * std::fabs(u), sref);
            if (std::fabs(double(bf2f(lc[i])) - lref) > ltol || std::fabs(double(bf2f(lb[i])) - lref) > ltol) {
                return *why = "linear vs FP64 outside the FP32-reorder bound (row " + std::to_string(row) + " col " + std::to_string(n) +
                              ", " + std::to_string(bf16_ulp(lc[i], lb[i])) + " ULP co vs base)",
                       false;
            }
            if (std::fabs(double(bf2f(sf[i])) - sref) > stol || std::fabs(double(bf2f(sbs[i])) - sref) > stol) {
                return *why = "SwiGLU vs FP64 outside the FP32-reorder bound (row " + std::to_string(row) + " col " + std::to_string(n) +
                              ", " + std::to_string(bf16_ulp(sf[i], sbs[i])) + " ULP co vs base)",
                       false;
            }
        }
    }
    return true;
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

    // G10 lm_head top-16 across BF16 / FP8_PerRow / NVFP4_G16 (row_scale / row_scale x s_tensor / s_tensor).
    all = prop::check<GIn>(
              "G10 lm_head_top16 (BF16 / FP8_PerRow / NVFP4_G16): == host FP32 replica, fast == baseline, R-row == 1-row", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed            = r.next_u64();
                  in.a               = uint32_t(r.below(5));
                  const uint32_t cls = uint32_t(r.below(8));
                  const bool     q16 = in.a >= 2u || r.chance(2, 3);  // NVFP4 needs H % 16 == 0
                  if (cls == 7u) {  // V > 288 x 256: the fast path re-chunks
                      in.b = uint32_t(r.range(kDfLmHeadFastMaxChunk * kDfLmHeadChunk + 1u, 80000));
                      in.c = q16 ? 16u * uint32_t(r.range(1, 2)) : uint32_t(r.range(1, 40));
                      in.d = uint32_t(r.range(1, 9));
                  } else {
                      in.b = cls < 5u ? uint32_t(r.range(16, 600)) : uint32_t(r.range(2000, 6000));
                      if (cls < 5u && r.chance(1, 6)) {
                          in.c = kDfLmHeadFastMaxH;  // the production hidden size (valid for every format)
                      } else {
                          in.c = q16 ? 16u << uint32_t(r.below(5)) : uint32_t(r.range(1, 300));
                      }
                      in.d = r.chance(1, 4) ? uint32_t(r.range(9, kDfMaxHeadRows)) : uint32_t(r.range(1, 8));
                  }
                  in.e = uint32_t(r.below(200000));  // vocab_offset
                  return in;
              },
              prop_lm_head, show_g) &&
          all;

    // G11 fused dyn_conv + residual + RMSNorm == the unfused pair, and the STATOR_NO_V25_DFLASH_FUSE rollback.
    all = prop::check<GIn>(
              "G11 dyn_conv_rmsnorm == dyn_conv_exact + rmsnorm_exact (fused / rollback, bitwise)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kDfMaxHeadRows));                      // rows
                  in.c    = 8u << uint32_t(r.below(3));                                // conv_g 8 / 16 / 32
                  in.b    = r.chance(1, 8) ? 16u * uint32_t(r.range(256, kDfMaxNormDim / 16u))
                                           : in.c * uint32_t(r.range(1, 64));          // H (% conv_g == 0)
                  if (in.b % in.c != 0u) in.c = 16u;
                  in.d = uint32_t(r.below(30));                                        // d_params mode / block_len
                  in.e = uint32_t(r.below(8));                                         // conv_k | side | residual
                  return in;
              },
              prop_dyn_conv_rmsnorm, show_g) &&
          all;

    // G12 resource audit: LOCAL:0 (spill-free) across every instantiated qw4_df_* / qw4_dfm_* kernel
    // (21 in qw4_dflash_exact.cu + 4 qw4_dfm_mma_kernel + 2 qw4_dfm_coalesced_nvfp4_kernel).
    all = prop::check<uint32_t>(
              "G12 kernel resource audit: max localSizeBytes == 0 across all 27 qw4_df_* / qw4_dfm_* kernels",
              prop::Config{cfg.seed, 1u},
              [](prop::Rng&) { return 0u; },
              [](const uint32_t&, std::string* why) {
                  uint32_t max_lb = 1u, max_regs = 0u, nk = 0u;
                  if (!ok_or(qw4_df_kernel_attrs_for_test(&max_lb, &max_regs, &nk), why)) return false;
                  if (nk != 27u) return *why = "expected 27 kernels, got " + std::to_string(nk), false;
                  if (max_lb != 0u) return *why = "localSizeBytes=" + std::to_string(max_lb), false;
                  if (max_regs == 0u || max_regs > 255u) return *why = "bad max_regs=" + std::to_string(max_regs), false;
                  return true;
              },
              [](const uint32_t&) { return std::string("attrs"); }) &&
          all;

    // G13 v25 coalesced NVFP4 linear / SwiGLU (rows <= 8) vs the STATOR_NO_V25_DFLASH_COALESCED_MMA baseline.
    // Host reference cost is rows * N * K, so large K pairs with small N and N = 6144 with small K.
    all = prop::check<GIn>(
              "G13 coalesced NVFP4 MMA (rows 1..8): == host replica / baseline, live toggle, rows-exact, fused == separate", cfg,
              [](prop::Rng& r) {
                  static const uint32_t kKs[] = {16u, 64u, 512u, 528u, 2048u, 2064u};
                  static const uint32_t kNs[] = {1u, 7u, 33u, 256u, 2048u};
                  static const uint32_t kNb[] = {1u, 7u, 33u, 256u};
                  static const uint32_t kKn[] = {16u, 64u, 512u};
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, 8));
                  switch (r.below(4)) {
                      case 0:  // small / odd K (random multiple of 16 up to 2560), N up to 2048
                          in.b = r.chance(1, 3) ? 16u * uint32_t(r.range(1, 160)) : kKs[r.below(6)];
                          in.c = kNs[r.below(5)];
                          if (uint64_t(in.b) * in.c > (1ull << 22)) in.c = 256u;
                          break;
                      case 1:  // multi-chunk K
                          in.b = r.chance(1, 2) ? 6144u : 10240u;
                          in.c = kNb[r.below(4)];
                          break;
                      case 2:  // N = 6144
                          in.b = kKn[r.below(3)];
                          in.c = 6144u;
                          break;
                      default:  // production-like N = 2048
                          in.b = r.chance(1, 2) ? 2048u : 2064u;
                          in.c = 2048u;
                          break;
                  }
                  in.d = uint32_t(r.below(8));  // x + 4 | s_tensor | exact-representable
                  return in;
              },
              prop_coalesced_mma, show_g) &&
          all;

    // G13 anchors: K 6144 / 10240 and N 2048 / 6144 are exercised whatever --trials is.
    {
        const GIn anchors[] = {
            {prop::trial_seed(cfg.seed, 1001u), 8u, 6144u, 33u, 3u, 0u},  {prop::trial_seed(cfg.seed, 1002u), 3u, 10240u, 7u, 0u, 0u},
            {prop::trial_seed(cfg.seed, 1003u), 5u, 2048u, 2048u, 2u, 0u}, {prop::trial_seed(cfg.seed, 1004u), 8u, 64u, 6144u, 1u, 0u},
            {prop::trial_seed(cfg.seed, 1005u), 1u, 16u, 1u, 6u, 0u},      {prop::trial_seed(cfg.seed, 1006u), 7u, 10240u, 33u, 7u, 0u},
        };
        bool anchors_ok = true;
        for (const GIn& a : anchors) {
            std::string why;
            if (!prop_coalesced_mma(a, &why)) {
                std::fprintf(stderr, "[PROP FAIL] G13 anchor\n  reason : %s\n  input  : %s\n", why.c_str(), show_g(a).c_str());
                anchors_ok = false;
            }
        }
        if (anchors_ok) std::printf("[prop] PASS G13 anchors (K 6144 / 10240, N 2048 / 6144, rows 1 / 3 / 5 / 7 / 8)\n");
        all = anchors_ok && all;
    }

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
