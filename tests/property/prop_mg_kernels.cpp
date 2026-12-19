// tests/property/prop_mg_kernels.cpp — deterministic-seed randomized properties of the Muse-Glimmer-1.5 kernels
// (src/models/muse_glimmer/kernels/mg_kernels.hpp). Pure host C++20 (no CUDA headers): the GPU properties drive the
// public launchers through CudaDevice / CudaStream with managed buffers (cudaStream_t is forward-declared by the
// kernel header; the stream is CudaStream::raw_stream()).
//
// CPU properties (always run, `--trials` / STATOR_PROP_TRIALS):
//   C0 layout / constants: MgStepMetaDev 144 B, field offsets, RoPE inv_freq table (1 at i = 0, strictly decreasing,
//      positive), 13 Full layers of 52
//   C1 split-KV schedule: splits in [1, 32], split_len % 64 == 0, splits * len covers the keys, 1 split for <= 256
//      keys, monotone in n_keys, pure
//   C2 mg_attn_key_lo: 0 for kv_len <= window / window == 0, else exactly kv_len - window
//   C3 mg_argmax_better: irreflexive, asymmetric, transitive, total on distinct (value, id), -0 == +0 -> lower id
//   C4 FP4 / FP8 decode (exhaustive): sign symmetry, E4M3 strictly increasing on 0x00..0x7E, 448 max, 2^-9 min,
//      NaN codes, every e2m1 * e4m3 product exact in FP32 AND in BF16, |product| in [2^-10, 2688]
//   C5 mg_sincosf_bits_exact: <= 1 ulp vs FP64 sin / cos (|x| up to 2e6, RoPE angles, near k pi / 2, tiny),
//      odd / even symmetry bitwise, sin^2 + cos^2 ~ 1
//   C6 DFlash-2 config.json sliding_window (#682): absent / null => 2048, u32 integer taken as-is (0 / > 2048 =>
//      Unsupported), string / fraction / bool / negative / object / array / > u32 => FormatError (no silent default)
// GPU properties (skipped with exit 77 when no CUDA device and every CPU property passed; min(trials, 12) each).
// G0 rows-exact: an R-row launch (R = 1..16) is BITWISE identical to R one-row launches of the same rows:
//   G1 / G2 mg_nvfp4_gemv_exact (vec K % 32 == 0 / scalar K % 32 == 16 paths, BF16 / F32 out, ldo padding untouched)
//      + FP64 sanity bound
//   G3 mg_centered_rmsnorm_exact (eps 1e-5 / 1e-8, dim <= 8192, zero rows, in-place == out-of-place) + FP64 sanity
//   G4 mg_qk_norm_rope_exact: R-row d_meta == 1-row d_meta == 1-row host pos0 == R-row in-place host pos0 (RoPE on /
//      off, pos up to 1M) + host replica (same mg_sincosf_bits_exact angle) within BF16 tolerance
//   G5 mg_swa_attn_exact + mg_swa_kv_write_exact: R-row step (ring 2048 wrap, hist up to 6000, small windows) == R
//      one-row steps each followed by a one-row commit (d_meta / host pos0, split on / off); commit result == host ring
//      (n_commit clamped to [0, R]); FP64 sanity
//   G6 mg_full_attn_exact + mg_paged_kv_write_exact: shuffled block table, page_tokens 1..256, multi-page; R-row ==
//      1-row (d_meta / host, split on / off); pool rows land in the right page / slot; FP64 sanity
//   G7 mg_logit_softcap_exact: R-row == per-row (BF16 / F32 in, F32 in-place), vs FP64 tanh within 4 ulp, NaN / inf
//   G8 mg_argmax_exact: injected exact ties (incl. -0 / +0), NaNs, all-NaN rows, ld padding of huge values => lowest
//      tied id + vocab_offset and the winner's value bits; R-row == 1-row
//   G9 mg_nvfp4_w4a16_r16_mma (W4A16 warp MMA): randomized N (1..12420, every BN 8 / 16 / 32 / 64 tile config incl.
//      partial tiles), K % 32 == 0 incl. K % 128 != 0 (96, 160, 224, 352, 1056, 3360), R 1..16, ldx >= K (NaN
//      padding never read), ldo >= N (padding untouched), BF16 / F32 out, scalar_scale 0.01..2, edge E2M1 codes
//      (+-0, +-6) and E4M3 scales (zero, subnormal, negative, 448): (a) R-row == R 1-row launches BITWISE (and ==
//      mg_nvfp4_gemv_or_mma(use_mma) for dense x), (b) FP64 bound
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure, 77 = no usable CUDA device (CPU properties passed).

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/mg_dflash.hpp"

#include "format/json_meta.hpp"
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
// Spacing of FP32 just above |ref| (denorm_min near 0); refs are finite.
double ulp_above(double ref) {
    const float f = std::fabs(float(ref));
    if (!(f >= std::numeric_limits<float>::min())) return double(std::numeric_limits<float>::denorm_min());
    return double(std::nextafter(f, std::numeric_limits<float>::infinity()) - f);
}
template <size_t N>
uint32_t pick(prop::Rng& r, const uint32_t (&a)[N]) {
    return a[r.below(N)];
}

// =====================================================================================================================
// CPU properties
// =====================================================================================================================
bool layout_props() {
    bool               ok = sizeof(MgStepMetaDev) == 144u && offsetof(MgStepMetaDev, pos) == 16u &&
              offsetof(MgStepMetaDev, kv_len) == 80u && offsetof(MgStepMetaDev, n_commit) == 4u;
    float inv[64];
    mg_rope_inv_freq_host(kMgRopeTheta, kMgHeadDim, inv);
    ok = ok && inv[0] == 1.0f && inv[63] > 0.0f;
    for (uint32_t i = 1; i < 64u; ++i) ok = ok && inv[i] < inv[i - 1u];
    uint32_t full = 0;
    for (uint32_t l = 0; l < kMgNumLayers; ++l) full += mg_layer_is_full(l) ? 1u : 0u;
    ok = ok && full == 13u && mg_layer_is_full(3) && !mg_layer_is_full(0) && mg_layer_uses_rope(2);
    std::printf("[prop] %s C0 layout / constants\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool decode_props() {  // C4, exhaustive (one pass)
    std::string why;
    for (uint32_t b = 0; b < 256u && why.empty(); ++b) {
        const float v = mg_e4m3_value(uint8_t(b)), n = mg_e4m3_value(uint8_t(b ^ 0x80u));
        const bool  nan_code = (b & 0x7Fu) == 0x7Fu;
        if (std::isnan(v) != nan_code || std::isnan(n) != nan_code) why = "E4M3 NaN codes";
        else if (!nan_code && (fbits(v) ^ fbits(n)) != 0x80000000u) why = "E4M3 sign symmetry";
        else if (b >= 1u && b <= 0x7Eu && !(v > mg_e4m3_value(uint8_t(b - 1u)))) why = "E4M3 not strictly increasing";
    }
    if (why.empty() && (mg_e4m3_value(0x7E) != 448.0f || mg_e4m3_value(0x01) != 0.001953125f)) why = "E4M3 range";
    for (uint32_t c = 0; c < 16u && why.empty(); ++c) {
        if ((fbits(mg_e2m1_value(c)) ^ fbits(mg_e2m1_value(c ^ 8u))) != 0x80000000u) why = "E2M1 sign symmetry";
        for (uint32_t b = 0; b < 256u && why.empty(); ++b) {
            if ((b & 0x7Fu) == 0x7Fu) continue;
            const float  p  = mg_e2m1_value(c) * mg_e4m3_value(uint8_t(b));
            const double pd = double(mg_e2m1_value(c)) * double(mg_e4m3_value(uint8_t(b)));
            if (double(p) != pd) why = "e2m1 * e4m3 not exact in FP32";
            else if (bf2f(f2bf(p)) != p) why = "e2m1 * e4m3 not exact in BF16";
            else if (p != 0.0f && (std::fabs(p) < 0x1p-10f || std::fabs(p) > 2688.0f)) why = "product magnitude range";
        }
    }
    std::printf("[prop] %s C4 FP4 / FP8 decode (exhaustive)%s%s\n", why.empty() ? "PASS" : "FAIL",
                why.empty() ? "" : ": ", why.c_str());
    return why.empty();
}

struct U64In {
    uint64_t a = 0, b = 0;
};
std::string show_u(const U64In& in) { return fmt_u("a", in.a) + fmt_u("b", in.b); }

struct KeyIn {
    int32_t  kv = 0;
    uint32_t w  = 0;
};

struct OrdIn {
    float   v[3] = {0.0f, 0.0f, 0.0f};
    int32_t id[3] = {0, 0, 0};
};

// C6 DFlash-2 config.json `sliding_window` (#682 review): absent / null => the 2048 default; a u32 integer is taken
// as-is (then 1..2048 else Unsupported); every other JSON value (string, fraction, bool, negative, object, array,
// > u32) => FormatError (it used to fall back to 2048 silently).
bool dflash_cfg_props(const prop::Config& cfg) {
    if (!format::json_meta_backend_available()) {
        std::printf("[prop] SKIP C6 dflash config sliding_window (no JSON backend)\n");
        return true;
    }
    return prop::check<U64In>(
        "C6 dflash config sliding_window: null / integer / FormatError", cfg,
        [](prop::Rng& r) {
            U64In in;
            in.a = r.below(12);
            in.b = r.range(1, 2048);
            return in;
        },
        [](const U64In& in, std::string* why) {
            const std::string v = std::to_string(in.b);
            std::string       sw;  // the "sliding_window" member (empty => absent)
            uint32_t          want_win = 2048u;
            ErrorCode         want     = ErrorCode::Ok;
            switch (in.a) {
                case 0: break;
                case 1: sw = "null"; break;
                case 2: sw = v; want_win = uint32_t(in.b); break;
                case 3: sw = "0"; want = ErrorCode::Unsupported; break;
                case 4: sw = std::to_string(2048u + in.b); want = ErrorCode::Unsupported; break;
                case 5: sw = "\"" + v + "\""; want = ErrorCode::FormatError; break;
                case 6: sw = v + ".5"; want = ErrorCode::FormatError; break;
                case 7: sw = (in.b & 1u) != 0u ? "true" : "false"; want = ErrorCode::FormatError; break;
                case 8: sw = "-" + v; want = ErrorCode::FormatError; break;
                case 9: sw = "{\"w\":" + v + "}"; want = ErrorCode::FormatError; break;
                case 10: sw = "[" + v + "]"; want = ErrorCode::FormatError; break;
                default: sw = std::to_string(4294967296ull + in.b); want = ErrorCode::FormatError; break;
            }
            const std::string json =
                std::string(R"({"model_type":"qwen3","hidden_size":256,"num_hidden_layers":1,"num_attention_heads":2,)") +
                R"("num_key_value_heads":2,"head_dim":128,"intermediate_size":512,"rms_norm_eps":1e-05,)" +
                R"("rope_theta":500000.0,"is_causal":false,"vocab_size":96,)" +
                (sw.empty() ? std::string() : "\"sliding_window\":" + sw + ",") +
                R"("dflash_config":{"block_size":16,"mask_token_id":95,"target_layer_ids":[0],"conv_kernel_size":2,)" +
                R"("conv_group_size":16,"selector_rank":32,"selector_top_k":16}})";
            muse_glimmer::MgDFlashConfig c;
            const Status st = muse_glimmer::mg_df_detail::parse_config_json(json, &c);
            if (st.code != want)
                return *why = "status " + std::to_string(int(st.code)) + " (want " + std::to_string(int(want)) +
                              "): " + st.message,
                       false;
            if (want == ErrorCode::Ok && c.sliding_window != want_win) return *why = "window value", false;
            return true;
        },
        show_u);
}

bool cpu_props(const prop::Config& cfg) {
    bool all = layout_props();
    all      = decode_props() && all;
    all      = dflash_cfg_props(cfg) && all;

    all = prop::check<U64In>(
              "C1 split-KV schedule", cfg,
              [](prop::Rng& r) {
                  U64In in;
                  in.a = r.chance(1, 4) ? r.range(250, 270) : prop::log_uniform_u64(r, 1u << 21);
                  return in;
              },
              [](const U64In& in, std::string* why) {
                  const uint32_t n = uint32_t(in.a);
                  const uint32_t s = mg_attn_num_splits(n), len = mg_attn_split_len(n);
                  if (s < 1u || s > kMgAttnMaxSplits) return *why = "splits outside [1, 32]", false;
                  if (len % kMgAttnSplitAlign != 0u) return *why = "split_len % 64 != 0", false;
                  if (uint64_t(s) * len < n) return *why = "splits do not cover the keys", false;
                  if (n <= kMgAttnMinSplitKeys && s != 1u) return *why = "<= 256 keys must use one split", false;
                  if (n > 0u && len == 0u) return *why = "empty split length", false;
                  if (mg_attn_num_splits(n + 1u) < s) return *why = "splits not monotone", false;
                  if (mg_attn_num_splits(n) != s || mg_attn_split_len(n) != len) return *why = "not pure", false;
                  return true;
              },
              show_u) &&
          all;

    all = prop::check<KeyIn>(
              "C2 mg_attn_key_lo window bound", cfg,
              [](prop::Rng& r) {
                  KeyIn in;
                  in.kv = int32_t(int64_t(r.range(0, 3000005)) - 5);
                  in.w  = r.chance(1, 3) ? kMgSlidingWindow : (r.chance(1, 5) ? 0u : uint32_t(r.range(1, 4096)));
                  return in;
              },
              [](const KeyIn& in, std::string* why) {
                  const int32_t lo = mg_attn_key_lo(in.kv, in.w);
                  if (in.w == 0u || in.kv <= int32_t(in.w)) {
                      if (lo != 0) return *why = "lo must be 0", false;
                  } else if (lo != in.kv - int32_t(in.w)) {
                      return *why = "lo != kv_len - window", false;
                  }
                  return true;
              },
              [](const KeyIn& in) { return "kv=" + std::to_string(in.kv) + " " + fmt_u("w", in.w); }) &&
          all;

    all = prop::check<OrdIn>(
              "C3 argmax order (strict total, lowest id on ties)", cfg,
              [](prop::Rng& r) {
                  static const float kVals[] = {-std::numeric_limits<float>::infinity(), -1.5f, -0.0f, 0.0f, 0.5f,
                                                1.5f, 3.0f, std::numeric_limits<float>::infinity()};
                  OrdIn in;
                  for (int i = 0; i < 3; ++i) {
                      in.v[i]  = kVals[r.below(8)];
                      in.id[i] = int32_t(r.below(4));
                  }
                  return in;
              },
              [](const OrdIn& in, std::string* why) {
                  for (int i = 0; i < 3; ++i) {
                      if (mg_argmax_better(in.v[i], in.id[i], in.v[i], in.id[i])) return *why = "not irreflexive", false;
                      for (int j = 0; j < 3; ++j) {
                          const bool ab = mg_argmax_better(in.v[i], in.id[i], in.v[j], in.id[j]);
                          const bool ba = mg_argmax_better(in.v[j], in.id[j], in.v[i], in.id[i]);
                          if (ab && ba) return *why = "not asymmetric", false;
                          const bool same = in.v[i] == in.v[j] && in.id[i] == in.id[j];
                          if (!same && !ab && !ba) return *why = "not total on distinct (value, id)", false;
                          if (in.v[i] == in.v[j] && in.id[i] != in.id[j] && ab != (in.id[i] < in.id[j]))
                              return *why = "tie not broken by lower id", false;
                          for (int k = 0; k < 3; ++k) {
                              if (ab && mg_argmax_better(in.v[j], in.id[j], in.v[k], in.id[k]) &&
                                  !mg_argmax_better(in.v[i], in.id[i], in.v[k], in.id[k]))
                                  return *why = "not transitive", false;
                          }
                      }
                  }
                  if (!mg_argmax_better(-0.0f, 1, 0.0f, 2) || mg_argmax_better(0.0f, 2, -0.0f, 1))
                      return *why = "-0 / +0 tie", false;
                  return true;
              },
              [](const OrdIn& in) {
                  std::string s;
                  for (int i = 0; i < 3; ++i) s += std::to_string(in.v[i]) + "#" + std::to_string(in.id[i]) + " ";
                  return s;
              }) &&
          all;

    all = prop::check<U64In>(
              "C5 mg_sincosf_bits_exact <= 1 ulp", cfg,
              [](prop::Rng& r) {
                  float inv[64];
                  mg_rope_inv_freq_host(kMgRopeTheta, kMgHeadDim, inv);
                  float x = 0.0f;
                  switch (r.below(5)) {
                      case 0: x = unif(r, -2.0e6f, 2.0e6f); break;
                      case 1: x = float(int32_t(r.below(1048577))) * inv[r.below(64)]; break;
                      case 2: x = float(double(int64_t(r.below(20001)) - 10000) * 1.5707963267948966); break;
                      case 3: x = unif(r, -1.0f, 1.0f) * 0x1p-12f; break;
                      default: x = unif(r, 65536.0f, 2.0e6f); break;
                  }
                  U64In in;
                  in.a = fbits(x);
                  return in;
              },
              [](const U64In& in, std::string* why) {
                  const uint32_t u = uint32_t(in.a);
                  float          x;
                  std::memcpy(&x, &u, 4);
                  float s = 0.0f, c = 0.0f, sn = 0.0f, cn = 0.0f;
                  mg_sincosf_bits_exact(x, u, &s, &c);
                  mg_sincosf_bits_exact(-x, u ^ 0x80000000u, &sn, &cn);
                  const double rs = std::sin(double(x)), rc = std::cos(double(x));
                  if (std::fabs(double(s) - rs) > ulp_above(rs)) return *why = "sin > 1 ulp", false;
                  if (std::fabs(double(c) - rc) > ulp_above(rc)) return *why = "cos > 1 ulp", false;
                  if ((fbits(s) ^ fbits(sn)) != 0x80000000u || fbits(c) != fbits(cn)) return *why = "symmetry", false;
                  if (std::fabs(double(s) * s + double(c) * c - 1.0) > 5e-7) return *why = "sin^2 + cos^2", false;
                  return true;
              },
              [](const U64In& in) { return fmt_u("x_bits", in.a); }) &&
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
    const uint64_t b  = std::max<uint64_t>(bytes, 16u);
    const Status   s  = g_ctx->dev->alloc_managed((b + 255u) / 256u * 256u, 256, &out->cb);
    if (!s.ok() || out->cb.host_ptr == nullptr || out->cb.dev_addr == 0u) return false;
    out->bytes = b;
    std::memset(out->cb.host_ptr, 0, size_t(out->cb.size));
    return true;
}

void fill_bf16(uint16_t* p, uint64_t n, prop::Rng& r, float scale) {
    for (uint64_t i = 0; i < n; ++i) p[i] = f2bf(gauss(r) * scale);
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

bool same(const HBuf& a, const HBuf& b) { return std::memcmp(a.h<uint8_t>(), b.h<uint8_t>(), size_t(std::min(a.bytes, b.bytes))) == 0; }

void put_meta(const HBuf& b, uint32_t i, const MgStepMetaDev& m) {
    std::memcpy(b.h<uint8_t>() + uint64_t(i) * sizeof(MgStepMetaDev), &m, sizeof(m));
}
const MgStepMetaDev* meta_at(const HBuf& b, uint32_t i) { return b.d<const MgStepMetaDev>() + i; }
MgStepMetaDev one_row_meta(int32_t hist, int32_t pos, int32_t kv_len, int32_t n_commit) {
    MgStepMetaDev m{};
    m.hist_len  = hist;
    m.n_commit  = n_commit;
    m.pos[0]    = pos;
    m.kv_len[0] = kv_len;
    return m;
}

// Every GPU input carries its own seed; the properties rebuild the random tensors from it.
struct GIn {
    uint64_t seed = 0;
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0;
};
std::string show_g(const GIn& in) {
    return fmt_u("seed", in.seed) + fmt_u("a", in.a) + fmt_u("b", in.b) + fmt_u("c", in.c) + fmt_u("d", in.d) +
           fmt_u("e", in.e) + fmt_u("f", in.f) + fmt_u("g", in.g) + fmt_u("h", in.h);
}

// FP64 attention reference of all q heads of one row: keys [lo, hi), key_row(p, g, is_v) -> BF16 [128] row.
template <class KeyRow>
bool attn_row_ok(const uint16_t* q_row, const uint16_t* out_row, uint32_t qh, uint32_t G, int64_t lo, int64_t hi,
                 KeyRow&& key_row, std::string* why) {
    std::vector<double> sc;
    for (uint32_t h = 0; h < qh; ++h) {
        const uint32_t g = h / G;
        double         o[kMgHeadDim] = {};
        if (hi > lo) {
            sc.assign(size_t(hi - lo), 0.0);
            double m = -std::numeric_limits<double>::infinity();
            for (int64_t p = lo; p < hi; ++p) {
                const uint16_t* k   = key_row(p, g, false);
                double          dot = 0.0;
                for (uint32_t d = 0; d < kMgHeadDim; ++d) dot += double(bf2f(q_row[h * kMgHeadDim + d])) * bf2f(k[d]);
                sc[size_t(p - lo)] = dot * double(kMgSoftmaxScale);
                m                  = std::max(m, sc[size_t(p - lo)]);
            }
            double den = 0.0;
            for (int64_t p = lo; p < hi; ++p) {
                const double    w = std::exp(sc[size_t(p - lo)] - m);
                const uint16_t* v = key_row(p, g, true);
                den += w;
                for (uint32_t d = 0; d < kMgHeadDim; ++d) o[d] += w * bf2f(v[d]);
            }
            for (uint32_t d = 0; d < kMgHeadDim; ++d) o[d] /= den;
        }
        for (uint32_t d = 0; d < kMgHeadDim; ++d) {
            const double got = bf2f(out_row[h * kMgHeadDim + d]);
            if (!(std::fabs(got - o[d]) <= 1e-2 * std::fabs(o[d]) + 4e-3)) {
                return *why = "attention vs FP64: head " + std::to_string(h) + " d " + std::to_string(d) + " got " +
                              std::to_string(got) + " ref " + std::to_string(o[d]),
                       false;
            }
        }
    }
    return true;
}

// =====================================================================================================================
// GPU properties
// =====================================================================================================================
// G1 / G2: in.a R, in.b N, in.c K, in.d F32 out, in.e ldo padding.
bool g_gemv(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, N = in.b, K = in.c, ldo = in.b + in.e;
    const bool     f32 = in.d != 0u;
    const uint64_t es  = f32 ? 4u : 2u;
    HBuf           x, w, sb, o1, o2;
    if (!alloc(uint64_t(R) * K * 2u, &x) || !alloc(uint64_t(N) * K / 2u, &w) || !alloc(uint64_t(N) * K / 16u, &sb) ||
        !alloc(uint64_t(R) * ldo * es, &o1) || !alloc(uint64_t(R) * ldo * es, &o2))
        return *why = "alloc", false;
    fill_bf16(x.h<uint16_t>(), uint64_t(R) * K, r, 1.0f);
    r.fill(w.h<uint8_t>(), size_t(uint64_t(N) * K / 2u));
    for (uint64_t i = 0; i < uint64_t(N) * K / 16u; ++i) {
        uint32_t c = uint32_t(r.below(0x7F));  // never a NaN code
        if (r.chance(1, 4)) c |= 0x80u;
        sb.h<uint8_t>()[i] = uint8_t(c);
    }
    std::memset(o1.h<uint8_t>(), 0xA5, size_t(o1.bytes));
    std::memset(o2.h<uint8_t>(), 0xA5, size_t(o2.bytes));
    const float         s2 = unif(r, 0.01f, 2.0f);
    const MgNvfp4Weight wt{w.d<const uint8_t>(), sb.d<const uint8_t>(), s2, N, K};
    const DType         dt = f32 ? DType::F32 : DType::BF16;
    if (!ok_or(mg_nvfp4_gemv_exact(st(), x.d<const uint16_t>(), wt, o1.d<void>(), dt, R, ldo), why)) return false;
    for (uint32_t t = 0; t < R; ++t) {
        if (!ok_or(mg_nvfp4_gemv_exact(st(), x.d<const uint16_t>() + uint64_t(t) * K, wt,
                                       o2.d<uint8_t>() + uint64_t(t) * ldo * es, dt, 1, ldo),
                   why))
            return false;
    }
    if (!sync(why)) return false;
    if (!same(o1, o2)) return *why = "R-row != 1-row launches (bitwise)", false;
    for (uint32_t t = 0; t < R; ++t) {
        for (uint64_t bt = uint64_t(N) * es; bt < uint64_t(ldo) * es; ++bt)
            if (o1.h<uint8_t>()[uint64_t(t) * ldo * es + bt] != 0xA5u) return *why = "ldo padding written", false;
        for (uint32_t n = 0; n < N; ++n) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t byte = w.h<uint8_t>()[uint64_t(n) * K / 2u + k / 2u];
                const double   wv   = double(mg_e2m1_value((k & 1u) ? (byte >> 4) : (byte & 15u))) *
                                  mg_e4m3_value(sb.h<uint8_t>()[uint64_t(n) * K / 16u + k / 16u]);
                const double p = double(bf2f(x.h<uint16_t>()[uint64_t(t) * K + k])) * wv;
                ref += p;
                mag += std::fabs(p);
            }
            ref *= s2;
            mag *= s2;
            const uint64_t i   = uint64_t(t) * ldo + n;
            const double   got = f32 ? double(o1.h<float>()[i]) : double(bf2f(o1.h<uint16_t>()[i]));
            const double   tol = mag * 1e-5 + (f32 ? 0.0 : std::fabs(ref) / 256.0) + 1e-30;
            if (!(std::fabs(got - ref) <= tol))
                return *why = "gemv vs FP64: row " + std::to_string(t) + " n " + std::to_string(n), false;
        }
    }
    return true;
}

// G3: in.a R, in.b dim, in.c eps 1e-8, in.d input scale index.
bool g_rmsnorm(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, dim = in.b;
    const float    eps    = in.c != 0u ? kMgPostNormEps : kMgRmsEps;
    const float    kSc[3] = {1.0f, 1e-3f, 40.0f};
    const uint64_t n      = uint64_t(R) * dim;
    HBuf           x, w, o1, o2, o3;
    if (!alloc(n * 2u, &x) || !alloc(uint64_t(dim) * 2u, &w) || !alloc(n * 2u, &o1) || !alloc(n * 2u, &o2) ||
        !alloc(n * 2u, &o3))
        return *why = "alloc", false;
    fill_bf16(x.h<uint16_t>(), n, r, kSc[in.d % 3u]);
    for (uint32_t t = 0; t < R; ++t)
        if (r.chance(1, 8)) std::memset(x.h<uint16_t>() + uint64_t(t) * dim, 0, size_t(dim) * 2u);
    fill_bf16(w.h<uint16_t>(), dim, r, 0.5f);
    std::memcpy(o3.h<uint8_t>(), x.h<uint8_t>(), size_t(n * 2u));
    const uint16_t* wd = w.d<const uint16_t>();
    if (!ok_or(mg_centered_rmsnorm_exact(st(), x.d<const uint16_t>(), wd, o1.d<uint16_t>(), R, dim, eps), why))
        return false;
    for (uint32_t t = 0; t < R; ++t) {
        if (!ok_or(mg_centered_rmsnorm_exact(st(), x.d<const uint16_t>() + uint64_t(t) * dim, wd,
                                             o2.d<uint16_t>() + uint64_t(t) * dim, 1, dim, eps),
                   why))
            return false;
    }
    if (!ok_or(mg_centered_rmsnorm_exact(st(), o3.d<const uint16_t>(), wd, o3.d<uint16_t>(), R, dim, eps), why))
        return false;
    if (!sync(why)) return false;
    if (!same(o1, o2)) return *why = "R-row != 1-row launches (bitwise)", false;
    if (!same(o1, o3)) return *why = "in-place != out-of-place (bitwise)", false;
    for (uint32_t t = 0; t < R; ++t) {
        const uint16_t* xr = x.h<uint16_t>() + uint64_t(t) * dim;
        double          ss = 0.0;
        for (uint32_t i = 0; i < dim; ++i) ss += double(bf2f(xr[i])) * bf2f(xr[i]);
        const double inv = 1.0 / std::sqrt(ss / dim + double(eps));
        for (uint32_t i = 0; i < dim; ++i) {
            const double ref = double(bf2f(xr[i])) * inv * (1.0 + double(bf2f(w.h<uint16_t>()[i])));
            const double got = bf2f(o1.h<uint16_t>()[uint64_t(t) * dim + i]);
            if (!(std::fabs(got - ref) <= std::fabs(ref) / 128.0 + 1e-30))
                return *why = "rmsnorm vs FP64: row " + std::to_string(t) + " i " + std::to_string(i), false;
        }
    }
    return true;
}

// G4: in.a R, in.b q heads, in.c kv heads, in.d rope, in.e pos0.
bool g_qk_rope(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, qh = in.b, kh = in.c;
    const bool     rope = in.d != 0u;
    const int32_t  pos0 = int32_t(in.e);
    const uint64_t nq = uint64_t(R) * qh * kMgHeadDim, nk = uint64_t(R) * kh * kMgHeadDim;
    HBuf           qi, ki, qA, kA, qB, kB, qC, kC, qD, kD, meta, inv;
    if (!alloc(nq * 2u, &qi) || !alloc(nk * 2u, &ki) || !alloc(nq * 2u, &qA) || !alloc(nk * 2u, &kA) ||
        !alloc(nq * 2u, &qB) || !alloc(nk * 2u, &kB) || !alloc(nq * 2u, &qC) || !alloc(nk * 2u, &kC) ||
        !alloc(nq * 2u, &qD) || !alloc(nk * 2u, &kD) || !alloc((R + 1u) * sizeof(MgStepMetaDev), &meta) ||
        !alloc(64u * 4u, &inv))
        return *why = "alloc", false;
    fill_bf16(qi.h<uint16_t>(), nq, r, unif(r, 0.01f, 8.0f));
    fill_bf16(ki.h<uint16_t>(), nk, r, unif(r, 0.01f, 8.0f));
    std::memcpy(qD.h<uint8_t>(), qi.h<uint8_t>(), size_t(nq * 2u));
    std::memcpy(kD.h<uint8_t>(), ki.h<uint8_t>(), size_t(nk * 2u));
    mg_rope_inv_freq_host(kMgRopeTheta, kMgHeadDim, inv.h<float>());
    MgStepMetaDev m0{};
    for (uint32_t t = 0; t < R; ++t) {
        m0.pos[t] = pos0 + int32_t(t);
        put_meta(meta, 1u + t, one_row_meta(0, pos0 + int32_t(t), 0, 0));
    }
    put_meta(meta, 0, m0);
    const float*    invd = inv.d<const float>();
    const uint16_t* qid  = qi.d<const uint16_t>();
    const uint16_t* kid  = ki.d<const uint16_t>();
    const uint64_t  sq = uint64_t(qh) * kMgHeadDim, sk = uint64_t(kh) * kMgHeadDim;
    if (!ok_or(mg_qk_norm_rope_exact(st(), qid, kid, qA.d<uint16_t>(), kA.d<uint16_t>(), invd, R, qh, kh, kMgHeadDim,
                                     meta_at(meta, 0), -12345, rope),
               why))
        return false;
    for (uint32_t t = 0; t < R; ++t) {
        if (!ok_or(mg_qk_norm_rope_exact(st(), qid + t * sq, kid + t * sk, qB.d<uint16_t>() + t * sq,
                                         kB.d<uint16_t>() + t * sk, invd, 1, qh, kh, kMgHeadDim, meta_at(meta, 1u + t),
                                         -7, rope),
                   why) ||
            !ok_or(mg_qk_norm_rope_exact(st(), qid + t * sq, kid + t * sk, qC.d<uint16_t>() + t * sq,
                                         kC.d<uint16_t>() + t * sk, rope ? invd : nullptr, 1, qh, kh, kMgHeadDim,
                                         nullptr, pos0 + int32_t(t), rope),
                   why))
            return false;
    }
    if (!ok_or(mg_qk_norm_rope_exact(st(), qD.d<const uint16_t>(), kD.d<const uint16_t>(), qD.d<uint16_t>(),
                                     kD.d<uint16_t>(), invd, R, qh, kh, kMgHeadDim, nullptr, pos0, rope),
               why))
        return false;
    if (!sync(why)) return false;
    if (!same(qA, qB) || !same(kA, kB)) return *why = "R-row d_meta != 1-row d_meta (bitwise)", false;
    if (!same(qA, qC) || !same(kA, kC)) return *why = "d_meta != host pos0 (bitwise)", false;
    if (!same(qA, qD) || !same(kA, kD)) return *why = "in-place R-row host pos0 != R-row d_meta (bitwise)", false;
    for (uint32_t t = 0; t < R; ++t) {
        for (uint32_t hh = 0; hh < qh + kh; ++hh) {
            const bool      is_q = hh < qh;
            const uint64_t  off  = is_q ? t * sq + uint64_t(hh) * kMgHeadDim : t * sk + uint64_t(hh - qh) * kMgHeadDim;
            const uint16_t* src  = (is_q ? qi : ki).h<uint16_t>() + off;
            const uint16_t* got  = (is_q ? qA : kA).h<uint16_t>() + off;
            double          ss   = 0.0;
            for (uint32_t d = 0; d < kMgHeadDim; ++d) ss += double(bf2f(src[d])) * bf2f(src[d]);
            const double rinv = 1.0 / std::sqrt(ss / kMgHeadDim + double(kMgRmsEps));
            const double sc   = is_q ? double(kMgQScale) : double(kMgKScale);
            for (uint32_t i = 0; i < 64u; ++i) {
                const double xs0 = double(bf2f(src[i])) * rinv * sc, xs1 = double(bf2f(src[i + 64u])) * rinv * sc;
                double       y0 = xs0, y1 = xs1;
                if (rope) {
                    const float ang = float(pos0 + int32_t(t)) * inv.h<float>()[i];
                    float       s = 0.0f, c = 0.0f;
                    mg_sincosf_bits_exact(ang, fbits(ang), &s, &c);
                    y0 = xs0 * c - xs1 * s;
                    y1 = xs1 * c + xs0 * s;
                }
                const double tol = (std::fabs(xs0) + std::fabs(xs1)) / 128.0 + 1e-6;
                if (!(std::fabs(bf2f(got[i]) - y0) <= tol) || !(std::fabs(bf2f(got[i + 64u]) - y1) <= tol))
                    return *why = "qk_norm_rope vs host replica: row " + std::to_string(t) + " head " +
                                  std::to_string(hh) + " pair " + std::to_string(i),
                           false;
            }
        }
    }
    return true;
}

// Sequential ring commit of history positions [p0, p0 + n) (later writes win), == the host model of the ring.
void ring_commit(std::vector<uint16_t>* ring, const uint16_t* hist, int64_t p0, int64_t n, uint32_t cap, uint32_t width) {
    for (int64_t p = p0; p < p0 + n; ++p)
        std::memcpy(ring->data() + uint64_t(p % cap) * width, hist + uint64_t(p) * width, size_t(width) * 2u);
}

// G5: in.a R, in.b kv heads, in.c G, in.d window, in.e ring_cap, in.f hist, in.g (meta | split << 1), in.h n_commit.
bool g_swa(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, kh = in.b, G = in.c, qh = kh * G, window = in.d, cap = in.e;
    const int32_t  hist = int32_t(in.f), nc = int32_t(in.h);
    const bool     use_meta = (in.g & 1u) != 0u, split = (in.g & 2u) != 0u;
    const uint32_t width = kh * kMgHeadDim;
    const uint64_t P = uint64_t(hist) + R, nq = uint64_t(R) * qh * kMgHeadDim, nring = uint64_t(cap) * width;
    HBuf           khs, vhs, q, kr1, vr1, kr2, vr2, o1, o2, part, meta;
    if (!alloc(P * width * 2u, &khs) || !alloc(P * width * 2u, &vhs) || !alloc(nq * 2u, &q) ||
        !alloc(nring * 2u, &kr1) || !alloc(nring * 2u, &vr1) || !alloc(nring * 2u, &kr2) || !alloc(nring * 2u, &vr2) ||
        !alloc(nq * 2u, &o1) || !alloc(nq * 2u, &o2) || !alloc(mg_attn_partial_bytes(R, qh, kMgHeadDim), &part) ||
        !alloc((R + 1u) * sizeof(MgStepMetaDev), &meta))
        return *why = "alloc", false;
    fill_bf16(khs.h<uint16_t>(), P * width, r, 1.0f);
    fill_bf16(vhs.h<uint16_t>(), P * width, r, 1.0f);
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    std::vector<uint16_t> ek(nring), ev(nring);
    for (uint64_t i = 0; i < nring; ++i) {  // garbage in never-committed slots
        ek[i] = f2bf(gauss(r) * 50.0f);
        ev[i] = f2bf(gauss(r) * 50.0f);
    }
    const int64_t c0 = std::max<int64_t>(0, int64_t(hist) - int64_t(cap));
    ring_commit(&ek, khs.h<uint16_t>(), c0, hist - c0, cap, width);
    ring_commit(&ev, vhs.h<uint16_t>(), c0, hist - c0, cap, width);
    for (HBuf* b : {&kr1, &kr2}) std::memcpy(b->h<uint8_t>(), ek.data(), size_t(nring * 2u));
    for (HBuf* b : {&vr1, &vr2}) std::memcpy(b->h<uint8_t>(), ev.data(), size_t(nring * 2u));
    MgStepMetaDev m0{};
    m0.hist_len = hist;
    m0.n_commit = nc;
    for (uint32_t t = 0; t < R; ++t) {
        m0.pos[t]    = hist + int32_t(t);
        m0.kv_len[t] = hist + int32_t(t) + 1;
        put_meta(meta, 1u + t, one_row_meta(hist + int32_t(t), hist + int32_t(t), hist + int32_t(t) + 1, 1));
    }
    put_meta(meta, 0, m0);
    const uint16_t* ks  = khs.d<const uint16_t>() + uint64_t(hist) * width;
    const uint16_t* vs  = vhs.d<const uint16_t>() + uint64_t(hist) * width;
    float*          pp  = split ? part.d<float>() : nullptr;
    const uint64_t  pb  = split ? part.bytes : 0u;
    const uint64_t  sq  = uint64_t(qh) * kMgHeadDim;
    if (!ok_or(mg_swa_attn_exact(st(), q.d<const uint16_t>(), ks, vs, kr1.d<const uint16_t>(), vr1.d<const uint16_t>(),
                                 o1.d<uint16_t>(), pp, pb, R, qh, kh, kMgHeadDim, cap, window,
                                 use_meta ? meta_at(meta, 0) : nullptr, hist),
               why) ||
        !ok_or(mg_swa_kv_write_exact(st(), ks, vs, kr1.d<uint16_t>(), vr1.d<uint16_t>(), R, kh, kMgHeadDim, cap,
                                     use_meta ? meta_at(meta, 0) : nullptr, hist),
               why))
        return false;
    for (uint32_t t = 0; t < R; ++t) {
        const MgStepMetaDev* mt = use_meta ? meta_at(meta, 1u + t) : nullptr;
        if (!ok_or(mg_swa_attn_exact(st(), q.d<const uint16_t>() + t * sq, ks + uint64_t(t) * width,
                                     vs + uint64_t(t) * width, kr2.d<const uint16_t>(), vr2.d<const uint16_t>(),
                                     o2.d<uint16_t>() + t * sq, pp, pb, 1, qh, kh, kMgHeadDim, cap, window, mt,
                                     hist + int32_t(t)),
                   why) ||
            !ok_or(mg_swa_kv_write_exact(st(), ks + uint64_t(t) * width, vs + uint64_t(t) * width, kr2.d<uint16_t>(),
                                         vr2.d<uint16_t>(), 1, kh, kMgHeadDim, cap, mt, hist + int32_t(t)),
                   why))
            return false;
    }
    if (!sync(why)) return false;
    if (!same(o1, o2)) return *why = "R-row step != R one-row steps + commits (bitwise)", false;
    // Ring state: ring2 committed all R rows one by one; ring1 committed clamp(n_commit, 0, R) rows in one call.
    const int64_t         n1 = use_meta ? std::clamp<int64_t>(nc, 0, R) : int64_t(R);
    std::vector<uint16_t> ek2 = ek, ev2 = ev;
    ring_commit(&ek, khs.h<uint16_t>(), hist, n1, cap, width);
    ring_commit(&ev, vhs.h<uint16_t>(), hist, n1, cap, width);
    ring_commit(&ek2, khs.h<uint16_t>(), hist, R, cap, width);
    ring_commit(&ev2, vhs.h<uint16_t>(), hist, R, cap, width);
    if (std::memcmp(kr1.h<uint8_t>(), ek.data(), size_t(nring * 2u)) != 0 ||
        std::memcmp(vr1.h<uint8_t>(), ev.data(), size_t(nring * 2u)) != 0)
        return *why = "R-row commit != host ring model", false;
    if (std::memcmp(kr2.h<uint8_t>(), ek2.data(), size_t(nring * 2u)) != 0 ||
        std::memcmp(vr2.h<uint8_t>(), ev2.data(), size_t(nring * 2u)) != 0)
        return *why = "1-row commits != host ring model", false;
    const uint16_t* kh_h = khs.h<uint16_t>();
    const uint16_t* vh_h = vhs.h<uint16_t>();
    auto            row  = [&](int64_t p, uint32_t g, bool v) {
        return (v ? vh_h : kh_h) + uint64_t(p) * width + uint64_t(g) * kMgHeadDim;
    };
    for (uint32_t t : {0u, R - 1u}) {
        const int64_t hi = int64_t(hist) + t + 1;
        const int64_t lo = std::max<int64_t>({0, hi - int64_t(window), int64_t(hist) - int64_t(cap)});
        if (!attn_row_ok(q.h<uint16_t>() + t * sq, o1.h<uint16_t>() + t * sq, qh, G, lo, hi, row, why)) return false;
    }
    return true;
}

// G6: in.a R, in.b kv heads, in.c G, in.d page_tokens, in.e extra (blocks % 3, pages / 3 % 4), in.f pos0, in.g flags.
bool g_full(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, kh = in.b, G = in.c, qh = kh * G, pt = in.d;
    const int32_t  pos0     = int32_t(in.f);
    const bool     use_meta = (in.g & 1u) != 0u, split = (in.g & 2u) != 0u;
    const uint32_t width = kh * kMgHeadDim;
    const uint64_t P = uint64_t(pos0) + R, nq = uint64_t(R) * qh * kMgHeadDim;
    const uint32_t nblk = uint32_t((P + pt - 1u) / pt), max_blocks = nblk + in.e % 3u, pages = nblk + (in.e / 3u) % 4u;
    const uint64_t npool = uint64_t(pages) * pt * width;
    HBuf           khs, vhs, kst, vst, kp, vp, table, q, o1, o2, part, meta;
    if (!alloc(uint64_t(pos0) * width * 2u, &khs) || !alloc(uint64_t(pos0) * width * 2u, &vhs) ||
        !alloc(uint64_t(R) * width * 2u, &kst) || !alloc(uint64_t(R) * width * 2u, &vst) || !alloc(npool * 2u, &kp) ||
        !alloc(npool * 2u, &vp) || !alloc(uint64_t(max_blocks) * 4u, &table) || !alloc(nq * 2u, &q) ||
        !alloc(nq * 2u, &o1) || !alloc(nq * 2u, &o2) || !alloc(mg_attn_partial_bytes(R, qh, kMgHeadDim), &part) ||
        !alloc((R + 1u) * sizeof(MgStepMetaDev), &meta))
        return *why = "alloc", false;
    fill_bf16(khs.h<uint16_t>(), uint64_t(pos0) * width, r, 1.0f);
    fill_bf16(vhs.h<uint16_t>(), uint64_t(pos0) * width, r, 1.0f);
    fill_bf16(kst.h<uint16_t>(), uint64_t(R) * width, r, 1.0f);
    fill_bf16(vst.h<uint16_t>(), uint64_t(R) * width, r, 1.0f);
    fill_bf16(kp.h<uint16_t>(), npool, r, 50.0f);
    fill_bf16(vp.h<uint16_t>(), npool, r, 50.0f);
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
    for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[r.below(i)]);
    int32_t* tb = table.h<int32_t>();
    for (uint32_t i = 0; i < max_blocks; ++i) tb[i] = i < nblk ? perm[i] : -1;
    auto pool_off = [&](int64_t p) { return (uint64_t(tb[p / pt]) * pt + uint64_t(p % pt)) * width; };
    for (int64_t p = 0; p < pos0; ++p) {
        std::memcpy(kp.h<uint16_t>() + pool_off(p), khs.h<uint16_t>() + uint64_t(p) * width, size_t(width) * 2u);
        std::memcpy(vp.h<uint16_t>() + pool_off(p), vhs.h<uint16_t>() + uint64_t(p) * width, size_t(width) * 2u);
    }
    MgStepMetaDev m0{};
    m0.hist_len = pos0;
    for (uint32_t t = 0; t < R; ++t) {
        m0.pos[t]    = pos0 + int32_t(t);
        m0.kv_len[t] = pos0 + int32_t(t) + 1;
        put_meta(meta, 1u + t, one_row_meta(pos0 + int32_t(t), pos0 + int32_t(t), pos0 + int32_t(t) + 1, 1));
    }
    put_meta(meta, 0, m0);
    const MgPagedKv kv{kp.d<void>(), vp.d<void>(), nullptr, nullptr, table.d<const int32_t>(), pt, pages, max_blocks,
                       KVDtype::BF16};
    float*          pp = split ? part.d<float>() : nullptr;
    const uint64_t  pb = split ? part.bytes : 0u;
    const uint64_t  sq = uint64_t(qh) * kMgHeadDim;
    if (!ok_or(mg_paged_kv_write_exact(st(), kst.d<const uint16_t>(), vst.d<const uint16_t>(), kv, R, kh, kMgHeadDim,
                                       use_meta ? meta_at(meta, 0) : nullptr, pos0),
               why) ||
        !ok_or(mg_full_attn_exact(st(), q.d<const uint16_t>(), kv, o1.d<uint16_t>(), pp, pb, R, qh, kh, kMgHeadDim,
                                  use_meta ? meta_at(meta, 0) : nullptr, pos0),
               why))
        return false;
    for (uint32_t t = 0; t < R; ++t) {
        if (!ok_or(mg_full_attn_exact(st(), q.d<const uint16_t>() + t * sq, kv, o2.d<uint16_t>() + t * sq, pp, pb, 1,
                                      qh, kh, kMgHeadDim, use_meta ? meta_at(meta, 1u + t) : nullptr,
                                      pos0 + int32_t(t)),
                   why))
            return false;
    }
    if (!sync(why)) return false;
    if (!same(o1, o2)) return *why = "R-row != 1-row launches (bitwise)", false;
    for (uint32_t t = 0; t < R; ++t) {
        const uint64_t o = pool_off(int64_t(pos0) + t);
        if (std::memcmp(kp.h<uint16_t>() + o, kst.h<uint16_t>() + uint64_t(t) * width, size_t(width) * 2u) != 0 ||
            std::memcmp(vp.h<uint16_t>() + o, vst.h<uint16_t>() + uint64_t(t) * width, size_t(width) * 2u) != 0)
            return *why = "paged write: row " + std::to_string(t) + " not at its page / slot", false;
    }
    auto row = [&](int64_t p, uint32_t g, bool v) -> const uint16_t* {
        if (p < pos0) return (v ? vhs : khs).h<uint16_t>() + uint64_t(p) * width + uint64_t(g) * kMgHeadDim;
        return (v ? vst : kst).h<uint16_t>() + uint64_t(p - pos0) * width + uint64_t(g) * kMgHeadDim;
    };
    for (uint32_t t : {0u, R - 1u}) {
        if (!attn_row_ok(q.h<uint16_t>() + t * sq, o1.h<uint16_t>() + t * sq, qh, G, 0, int64_t(pos0) + t + 1, row, why))
            return false;
    }
    return true;
}

// G7: in.a R, in.b V, in.c F32 input.
bool g_softcap(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, V = in.b;
    const bool     f32 = in.c != 0u;
    const uint64_t n = uint64_t(R) * V, es = f32 ? 4u : 2u;
    const float    inf = std::numeric_limits<float>::infinity();
    const float    kEdge[] = {0.0f, -0.0f, inf, -inf, std::numeric_limits<float>::quiet_NaN(), 1e30f, -1e30f, 1e-30f,
                              101.9f, -101.9f};
    HBuf           x, o1, o2, o3;
    if (!alloc(n * es, &x) || !alloc(n * 4u, &o1) || !alloc(n * 4u, &o2) || !alloc(n * 4u, &o3))
        return *why = "alloc", false;
    std::vector<float> xv(n);
    for (uint64_t i = 0; i < n; ++i) {
        float v = r.chance(1, 10) ? kEdge[r.below(10)] : gauss(r) * 60.0f;
        if (!f32) v = bf2f(f2bf(v));
        xv[i] = v;
        if (f32) x.h<float>()[i] = v;
        else x.h<uint16_t>()[i] = f2bf(v);
    }
    if (f32) std::memcpy(o3.h<uint8_t>(), x.h<uint8_t>(), size_t(n * 4u));
    const DType dt = f32 ? DType::F32 : DType::BF16;
    if (!ok_or(mg_logit_softcap_exact(st(), x.d<const void>(), dt, o1.d<float>(), R, V), why)) return false;
    for (uint32_t t = 0; t < R; ++t) {
        if (!ok_or(mg_logit_softcap_exact(st(), x.d<const uint8_t>() + uint64_t(t) * V * es, dt,
                                          o2.d<float>() + uint64_t(t) * V, 1, V),
                   why))
            return false;
    }
    if (f32 && !ok_or(mg_logit_softcap_exact(st(), o3.d<const void>(), DType::F32, o3.d<float>(), R, V), why))
        return false;
    if (!sync(why)) return false;
    if (!same(o1, o2)) return *why = "R-row != 1-row launches (bitwise)", false;
    if (f32 && !same(o1, o3)) return *why = "in-place != out-of-place (bitwise)", false;
    for (uint64_t i = 0; i < n; ++i) {
        const float got = o1.h<float>()[i];
        if (std::isnan(xv[i])) {
            if (!std::isnan(got)) return *why = "NaN input must stay NaN", false;
            continue;
        }
        const float  u   = (xv[i] * kMgOutputMult) / kMgLogitSoftcap;
        const double ref = double(kMgLogitSoftcap) * std::tanh(double(u));
        if (!(std::fabs(double(got) - ref) <= 4.0 * ulp_above(ref)))
            return *why = "softcap vs FP64 > 4 ulp at x=" + std::to_string(xv[i]), false;
    }
    return true;
}

// G9: in.a R, in.b N, in.c K, in.d F32 out, in.e ldo padding, in.f ldx padding (% 8 == 0), in.g scale mode
// (0 typical, 1 full non-NaN range incl. negatives / subnormals, 2 edge set), in.h weight mode (0 random, 1 edges).
bool g_w4a16(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, N = in.b, K = in.c, ldo = in.b + in.e, ldx = in.c + in.f;
    const bool     f32 = in.d != 0u;
    const uint64_t es  = f32 ? 4u : 2u;
    HBuf           x, w, sb, o1, o2, o3;
    if (!alloc(uint64_t(R) * ldx * 2u, &x) || !alloc(uint64_t(N) * K / 2u, &w) || !alloc(uint64_t(N) * K / 16u, &sb) ||
        !alloc(uint64_t(R) * ldo * es, &o1) || !alloc(uint64_t(R) * ldo * es, &o2) || !alloc(uint64_t(R) * ldo * es, &o3))
        return *why = "alloc", false;
    uint16_t* xh = x.h<uint16_t>();
    for (uint64_t i = 0; i < uint64_t(R) * ldx; ++i) {
        const uint64_t c = i % ldx;
        if (c >= K) xh[i] = 0x7FC0u;  // NaN padding: never read
        else if (r.chance(1, 16)) xh[i] = r.chance(1, 2) ? uint16_t(0x8000u) : uint16_t(0u);
        else xh[i] = f2bf(gauss(r) * (r.chance(1, 32) ? 64.0f : 1.0f));
    }
    r.fill(w.h<uint8_t>(), size_t(uint64_t(N) * K / 2u));
    if (in.h != 0u) {
        static const uint8_t kW[] = {0x77u, 0xFFu, 0x88u, 0x00u, 0x7Fu, 0xF7u, 0x80u, 0x08u};
        for (uint64_t i = 0; i < uint64_t(N) * K / 2u; ++i)
            if (r.chance(1, 3)) w.h<uint8_t>()[i] = kW[r.below(8)];
    }
    static const uint8_t kS[] = {0x00u, 0x80u, 0x01u, 0x81u, 0x07u, 0x08u, 0x38u, 0x7Eu, 0xFEu, 0xB8u};
    for (uint64_t i = 0; i < uint64_t(N) * K / 16u; ++i) {
        uint32_t c = 0x28u + uint32_t(r.below(0x20));
        if (in.g == 1u) c = uint32_t(r.below(0x7F)) | (r.chance(1, 4) ? 0x80u : 0u);  // never a NaN code
        else if (in.g == 2u && r.chance(1, 2)) c = kS[r.below(10)];
        sb.h<uint8_t>()[i] = uint8_t(c);
    }
    std::memset(o1.h<uint8_t>(), 0xA5, size_t(o1.bytes));
    std::memset(o2.h<uint8_t>(), 0xA5, size_t(o2.bytes));
    std::memset(o3.h<uint8_t>(), 0xA5, size_t(o3.bytes));
    const float         s2 = unif(r, 0.01f, 2.0f);
    const MgNvfp4Weight wt{w.d<const uint8_t>(), sb.d<const uint8_t>(), s2, N, K};
    const DType         dt = f32 ? DType::F32 : DType::BF16;
    if (!ok_or(mg_nvfp4_w4a16_r16_mma(st(), x.d<const uint16_t>(), wt, o1.d<void>(), dt, R, ldo, ldx), why)) return false;
    for (uint32_t t = 0; t < R; ++t) {
        if (!ok_or(mg_nvfp4_w4a16_r16_mma(st(), x.d<const uint16_t>() + uint64_t(t) * ldx, wt,
                                          o2.d<uint8_t>() + uint64_t(t) * ldo * es, dt, 1, ldo),
                   why))
            return false;
    }
    // Dense x: the decode / verify dispatcher (use_mma) must pick the same kernel => the same bits.
    if (ldx == K && !ok_or(mg_nvfp4_gemv_or_mma(st(), x.d<const uint16_t>(), wt, o3.d<void>(), dt, R, true, ldo), why))
        return false;
    if (!sync(why)) return false;
    if (!same(o1, o2)) return *why = "(a) R-row != 1-row launches (bitwise)", false;
    if (ldx == K && !same(o1, o3)) return *why = "mg_nvfp4_gemv_or_mma(use_mma) != mg_nvfp4_w4a16_r16_mma", false;
    for (uint32_t t = 0; t < R; ++t) {
        for (uint64_t bt = uint64_t(N) * es; bt < uint64_t(ldo) * es; ++bt)
            if (o1.h<uint8_t>()[uint64_t(t) * ldo * es + bt] != 0xA5u) return *why = "ldo padding written", false;
        for (uint32_t n = 0; n < N; ++n) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t byte = w.h<uint8_t>()[uint64_t(n) * K / 2u + k / 2u];
                const double   wv   = double(mg_e2m1_value((k & 1u) ? (byte >> 4) : (byte & 15u))) *
                                  mg_e4m3_value(sb.h<uint8_t>()[uint64_t(n) * K / 16u + k / 16u]);
                const double p = double(bf2f(xh[uint64_t(t) * ldx + k])) * wv;
                ref += p;
                mag += std::fabs(p);
            }
            ref *= s2;
            mag *= s2;
            const uint64_t i   = uint64_t(t) * ldo + n;
            const double   got = f32 ? double(o1.h<float>()[i]) : double(bf2f(o1.h<uint16_t>()[i]));
            // FP32 tensor-core accumulation over K / 16 MMAs: <= ~K ulp of the running magnitude (loose, like G1).
            const double tol = mag * (1e-6 + double(K) * 1.2e-7) + (f32 ? 0.0 : std::fabs(ref) / 256.0) + 1e-30;
            if (!(std::fabs(got - ref) <= tol))
                return *why = "(b) w4a16 vs FP64: row " + std::to_string(t) + " n " + std::to_string(n) + " got " +
                              std::to_string(got) + " ref " + std::to_string(ref),
                       false;
        }
    }
    return true;
}

// G8: in.a R, in.b V, in.c F32, in.d vocab_offset, in.e ld padding, in.f mode (0 ties, 1 zero ties, 2 all-NaN rows).
bool g_argmax(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t R = in.a, V = in.b, ld = in.b + in.e, mode = in.f;
    const bool     f32 = in.c != 0u;
    const int32_t  off = int32_t(in.d);
    const uint64_t es  = f32 ? 4u : 2u;
    const float    nan = std::numeric_limits<float>::quiet_NaN();
    HBuf           lg, i1, v1, i2, v2;
    if (!alloc(uint64_t(R) * ld * es, &lg) || !alloc(R * 4u, &i1) || !alloc(R * 4u, &v1) || !alloc(R * 4u, &i2) ||
        !alloc(R * 4u, &v2))
        return *why = "alloc", false;
    std::vector<float> vals(uint64_t(R) * ld);
    for (uint32_t t = 0; t < R; ++t) {
        float*     row     = vals.data() + uint64_t(t) * ld;
        const bool all_nan = mode == 2u && r.chance(1, 2);
        for (uint32_t v = 0; v < V; ++v)
            row[v] = all_nan ? nan
                             : (mode == 1u ? -float(r.range(1, 40)) * 0.5f : float(int32_t(r.below(61)) - 30) * 0.5f);
        if (!all_nan) {
            for (int k = 0; k < 3; ++k)
                if (r.chance(1, 3)) row[r.below(V)] = nan;
            const uint32_t ties = uint32_t(r.range(1, 4));
            for (uint32_t k = 0; k < ties; ++k)
                row[r.below(V)] = mode == 1u ? (r.chance(1, 2) ? -0.0f : 0.0f) : 40.5f;
        }
        for (uint32_t v = V; v < ld; ++v) row[v] = 1e30f;  // ld padding must be ignored
        for (uint32_t v = 0; v < ld; ++v) {
            if (f32) lg.h<float>()[uint64_t(t) * ld + v] = row[v];
            else lg.h<uint16_t>()[uint64_t(t) * ld + v] = f2bf(row[v]);
        }
    }
    const DType dt = f32 ? DType::F32 : DType::BF16;
    if (!ok_or(mg_argmax_exact(st(), lg.d<const void>(), dt, i1.d<int32_t>(), v1.d<float>(), R, V, off, ld), why))
        return false;
    for (uint32_t t = 0; t < R; ++t) {
        if (!ok_or(mg_argmax_exact(st(), lg.d<const uint8_t>() + uint64_t(t) * ld * es, dt, i2.d<int32_t>() + t,
                                   v2.d<float>() + t, 1, V, off, ld),
                   why))
            return false;
    }
    if (!sync(why)) return false;
    if (!same(i1, i2) || !same(v1, v2)) return *why = "R-row != 1-row launches (bitwise)", false;
    for (uint32_t t = 0; t < R; ++t) {
        int64_t best = -1;
        float   bx   = 0.0f;
        for (uint32_t v = 0; v < V; ++v) {
            const float x = f32 ? vals[uint64_t(t) * ld + v] : bf2f(f2bf(vals[uint64_t(t) * ld + v]));
            if (std::isnan(x)) continue;
            if (best < 0 || x > bx) {
                best = v;
                bx   = x;
            }
        }
        const int32_t id = i1.h<int32_t>()[t];
        const float   gv = v1.h<float>()[t];
        if (best < 0) {
            if (id != off || !std::isnan(gv)) return *why = "all-NaN row: id must be vocab_offset, value NaN", false;
            continue;
        }
        if (id != off + int32_t(best))
            return *why = "row " + std::to_string(t) + ": id " + std::to_string(id) + " != lowest tied id " +
                          std::to_string(off + best),
                   false;
        if (fbits(gv) != fbits(bx)) return *why = "row " + std::to_string(t) + ": winner value bits", false;
    }
    return true;
}

bool gpu_props(const prop::Config& base) {
    prop::Config cfg = base;
    cfg.trials       = std::min<uint32_t>(base.trials, 12u);
    bool all         = true;

    auto gemv_gen = [](bool vec) {
        return [vec](prop::Rng& r) {
            static const uint32_t kVecK[]    = {32, 64, 1024, 2080};
            static const uint32_t kScalarK[] = {16, 48, 80, 2064};
            GIn                   in;
            in.seed = r.next_u64();
            in.a    = uint32_t(r.range(1, kMgMaxRows));
            in.b    = r.chance(1, 4) ? uint32_t(r.range(1, 9)) : uint32_t(r.range(1, 300));
            in.c    = vec ? pick(r, kVecK) : pick(r, kScalarK);
            in.d    = uint32_t(r.below(2));
            in.e    = uint32_t(r.below(4));
            return in;
        };
    };
    all = prop::check<GIn>("G1 nvfp4_gemv rows-exact (uint4 path)", cfg, gemv_gen(true), g_gemv, show_g) && all;
    all = prop::check<GIn>("G2 nvfp4_gemv rows-exact (scalar path)", cfg, gemv_gen(false), g_gemv, show_g) && all;

    all = prop::check<GIn>(
              "G3 centered_rmsnorm rows-exact", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kMgMaxRows));
                  in.b    = r.chance(1, 4) ? kMgHiddenSize : uint32_t(r.range(1, kMgMaxNormDim));
                  in.c    = uint32_t(r.below(2));
                  in.d    = uint32_t(r.below(3));
                  return in;
              },
              g_rmsnorm, show_g) &&
          all;

    all = prop::check<GIn>(
              "G4 qk_norm_rope rows-exact (d_meta == host pos0)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kMgMaxRows));
                  in.b    = uint32_t(r.range(1, 32));
                  in.c    = uint32_t(r.range(1, 4));
                  in.d    = r.chance(3, 4) ? 1u : 0u;
                  switch (r.below(3)) {
                      case 0: in.e = uint32_t(r.below(64)); break;
                      case 1: in.e = uint32_t(r.range(2040, 2100)); break;
                      default: in.e = uint32_t(r.below(1048576u - kMgMaxRows)); break;
                  }
                  return in;
              },
              g_qk_rope, show_g) &&
          all;

    auto attn_heads = [](prop::Rng& r, GIn* in) {
        static const uint32_t kG[] = {1, 2, 4, 8, 16};
        in->a                      = uint32_t(r.range(1, kMgMaxRows));
        in->b                      = uint32_t(r.range(1, 2));
        in->c                      = r.chance(3, 4) ? pick(r, kG) : uint32_t(r.range(1, 16));
        in->g                      = uint32_t(r.below(4));
    };
    all = prop::check<GIn>(
              "G5 swa_attn + ring commit rows-exact", cfg,
              [&](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  attn_heads(r, &in);
                  if (r.chance(7, 10)) {
                      in.d = kMgSlidingWindow;
                      in.e = kMgSwaRingCap;
                  } else {
                      in.d = uint32_t(r.range(1, 300));
                      in.e = in.d + uint32_t(r.below(40));
                  }
                  switch (r.below(4)) {
                      case 0: in.f = uint32_t(r.below(40)); break;
                      case 1: in.f = uint32_t(r.range(1990, 2100)); break;
                      case 2: in.f = uint32_t(r.range(4076, 4116)); break;
                      default: in.f = uint32_t(r.below(6000)); break;
                  }
                  int32_t nc = int32_t(in.a);
                  switch (r.below(4)) {
                      case 0: nc = int32_t(r.below(in.a + 1u)); break;
                      case 1: nc = int32_t(in.a + r.below(5)); break;
                      case 2: nc = -int32_t(r.range(1, 5)); break;
                      default: break;
                  }
                  in.h = uint32_t(nc);
                  return in;
              },
              g_swa, show_g) &&
          all;

    all = prop::check<GIn>(
              "G6 full_attn (paged) rows-exact", cfg,
              [&](prop::Rng& r) {
                  static const uint32_t kPt[] = {1, 3, 16, 64, 256};
                  GIn                   in;
                  in.seed = r.next_u64();
                  attn_heads(r, &in);
                  in.d = pick(r, kPt);
                  in.e = uint32_t(r.below(12));
                  in.f = r.chance(1, 3) ? uint32_t(r.below(50)) : uint32_t(r.range(200, 3000));
                  return in;
              },
              g_full, show_g) &&
          all;

    all = prop::check<GIn>(
              "G7 logit_softcap rows-exact + FP64 bound", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kMgMaxRows));
                  in.b    = uint32_t(r.range(1, 2000));
                  in.c    = uint32_t(r.below(2));
                  return in;
              },
              g_softcap, show_g) &&
          all;

    all = prop::check<GIn>(
              "G8 argmax lowest-id tie-break rows-exact", cfg,
              [](prop::Rng& r) {
                  static const uint32_t kOff[] = {0u, 101024u, 7u};
                  GIn                   in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kMgMaxRows));
                  switch (r.below(3)) {
                      case 0: in.b = uint32_t(r.range(1, 64)); break;
                      case 1: in.b = uint32_t(r.range(200, 1000)); break;
                      default: in.b = uint32_t(r.range(3000, 5000)); break;
                  }
                  in.c = uint32_t(r.below(2));
                  in.d = pick(r, kOff);
                  in.e = r.chance(1, 2) ? 0u : uint32_t(r.range(1, 5));
                  in.f = uint32_t(r.below(3));
                  return in;
              },
              g_argmax, show_g) &&
          all;

    all = prop::check<GIn>(
              "G9 w4a16_r16_mma rows-exact (R-row == 1-row bitwise) + FP64 bound", cfg,
              [](prop::Rng& r) {
                  static const uint32_t kK[]  = {32, 64, 96, 160, 224, 256, 352, 1056, 3360, kMgHiddenSize};
                  static const uint32_t kKs[] = {32, 64, 96, 160};
                  static const uint32_t kN[]  = {96, 128, 160, 224, 256, 352, 767, 768, 1056, 3071, 3072, 3360};
                  GIn                   in;
                  in.seed = r.next_u64();
                  in.a    = uint32_t(r.range(1, kMgMaxRows));
                  switch (r.below(4)) {
                      case 0: in.b = uint32_t(r.range(1, 9)); break;
                      case 1: in.b = uint32_t(r.range(1, 300)); break;
                      case 2: in.b = pick(r, kN); break;
                      default: in.b = uint32_t(r.range(12280, 12420)); break;  // BN 64 tiles (+ partial)
                  }
                  in.c = pick(r, kK);
                  // Bound the FP64 reference work (R * N * K MACs).
                  while (uint64_t(in.a) * in.b * in.c > (uint64_t(1) << 25)) in.c = pick(r, kKs);
                  in.d = uint32_t(r.below(2));
                  in.e = uint32_t(r.below(4));
                  in.f = r.chance(1, 2) ? 0u : 8u * uint32_t(r.range(1, 3));
                  in.g = uint32_t(r.below(3));
                  in.h = uint32_t(r.below(2));
                  return in;
              },
              g_w4a16, show_g) &&
          all;
    return all;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 200);
    prop::print_banner("prop_mg_kernels", cfg);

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
        std::printf("=== ALL MUSE-GLIMMER KERNEL PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
