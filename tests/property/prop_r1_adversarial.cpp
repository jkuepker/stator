// tests/property/prop_r1_adversarial.cpp — Round-1 adversarial review regressions (pure C++20, no CUDA).
//   1. host_sampling::filtered_probs (SoloSpec verify target / MTP draft q) == brute-force filter semantics of
//      `st_dispatch_sample_mode_b`: logit_bias -> top_k -> top_p over the top-k mass (ties kept) -> min_p; NaN / +-Inf safe.
//   2. FP16 block scales stay finite, block codes stay in range, and the FP64 WHT never overflows.
//   3. min_tokens / deliverable_count / delivered_accepts == a token-by-token emit() simulation.

#include "cache/kv_codec_helpers.hpp"
#include "kernels/host_sampling.hpp"
#include "prop_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace hs   = stator::host_sampling;
namespace q    = stator::cache::quant;
namespace prop = stator::prop;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

bool fail(std::string* why, std::string msg) {
    if (why != nullptr) *why = std::move(msg);
    return false;
}

float unit(prop::Rng& r) { return static_cast<float>(r.below(1u << 20)) / static_cast<float>(1u << 20); }

// ---------------------------------------------------------------------------------------------------------------------
// 1. filtered_probs
// ---------------------------------------------------------------------------------------------------------------------
struct SampInput {
    std::vector<float>       logits;
    armature::SamplingParams sp;
};

SampInput gen_samp(prop::Rng& r) {
    SampInput      in;
    const uint32_t V       = 1u + static_cast<uint32_t>(r.below(64));
    const bool     coarse  = r.chance(1, 2);  // many exact ties
    const uint32_t special = static_cast<uint32_t>(r.below(4));
    for (uint32_t i = 0; i < V; ++i) {
        float v = coarse ? static_cast<float>(r.below(6)) : (unit(r) * 20.0f - 10.0f);
        if (special == 1u && r.chance(1, 4)) v = kNaN;
        if (special == 2u && r.chance(1, 4)) v = r.chance(1, 2) ? -kInf : kNaN;
        if (special == 3u && r.chance(1, 8)) v = r.chance(1, 2) ? kInf : kNaN;
        in.logits.push_back(v);
    }
    if (r.chance(1, 32)) std::fill(in.logits.begin(), in.logits.end(), kNaN);
    in.sp.temperature = 0.1f + unit(r) * 2.0f;
    in.sp.top_k       = r.chance(1, 2) ? static_cast<int32_t>(r.below(V + 4u)) : 0;
    in.sp.top_p       = r.chance(1, 2) ? unit(r) : 1.0f;
    in.sp.min_p       = r.chance(1, 2) ? unit(r) * 1.1f : 0.0f;
    for (uint64_t n = r.below(4); n > 0; --n) {
        const int32_t id = static_cast<int32_t>(r.below(V + 4u)) - 2;  // may be out of range on purpose
        const float   b  = r.chance(1, 4) ? -kInf : static_cast<float>(static_cast<int>(r.below(201)) - 100);
        in.sp.logit_bias.emplace_back(id, b);
    }
    return in;
}

// O(V^2) oracle: ranks by counting, no sorting. Rows without a candidate above -inf put all mass on the lowest non-NaN id.
std::vector<double> oracle_probs(const SampInput& in) {
    const size_t       V = in.logits.size();
    std::vector<float> l = in.logits;
    for (const auto& [id, b] : in.sp.logit_bias) {
        if (id >= 0 && static_cast<size_t>(id) < V) l[static_cast<size_t>(id)] += b;
    }
    size_t lowest_real = 0;
    while (lowest_real < V && std::isnan(l[lowest_real])) ++lowest_real;
    for (float& v : l) {
        if (std::isnan(v)) v = -kInf;
    }
    std::vector<double> p(V, 0.0);
    const float         mx = *std::max_element(l.begin(), l.end());
    if (mx == -kInf) {
        p[lowest_real < V ? lowest_real : 0] = 1.0;
        return p;
    }
    if (in.sp.top_p <= 0.0f) {  // exactly one candidate survives, also among ties
        p[static_cast<size_t>(std::find(l.begin(), l.end(), mx) - l.begin())] = 1.0;
        return p;
    }
    std::vector<char>   alive(V, 0);
    std::vector<double> e(V, 0.0);
    for (size_t i = 0; i < V; ++i) {
        size_t rank = 0;
        for (size_t j = 0; j < V; ++j) rank += (l[j] > l[i] || (l[j] == l[i] && j < i)) ? 1u : 0u;
        alive[i] = l[i] > -kInf && (in.sp.top_k <= 0 || rank < static_cast<size_t>(in.sp.top_k));
        if (alive[i]) {
            e[i] = l[i] == mx ? 1.0
                              : std::exp((double(l[i]) - double(mx)) / std::max(1e-6, double(in.sp.temperature)));
        }
    }
    double z1 = 0.0;
    for (double v : e) z1 += v;
    std::vector<char> keep = alive;
    for (size_t i = 0; i < V; ++i) {
        if (!alive[i]) continue;
        // top_p: dropped when the strictly larger candidates alone already reach the target mass.
        double above = 0.0;
        for (size_t j = 0; j < V; ++j) above += (alive[j] && l[j] > l[i]) ? e[j] : 0.0;
        if (in.sp.top_p < 1.0f && l[i] != mx && above >= double(in.sp.top_p) * z1) keep[i] = 0;
        if (in.sp.min_p > 0.0f && e[i] < std::min(1.0, double(in.sp.min_p))) keep[i] = 0;
    }
    double z = 0.0;
    for (size_t i = 0; i < V; ++i) z += keep[i] ? e[i] : 0.0;
    for (size_t i = 0; i < V; ++i) p[i] = keep[i] ? e[i] / z : 0.0;
    return p;
}

bool prop_filtered(const SampInput& in, std::string* why) {
    const uint32_t     V = static_cast<uint32_t>(in.logits.size());
    std::vector<float> out(V, -1.0f);
    hs::filtered_probs(in.logits.data(), V, in.sp, out.data());
    const std::vector<double> want = oracle_probs(in);
    double                    sum  = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isfinite(out[i]) || out[i] < 0.0f) return fail(why, "non-finite/negative p at " + std::to_string(i));
        if (std::fabs(double(out[i]) - want[i]) > 1e-6) {
            return fail(why, "id " + std::to_string(i) + " got " + std::to_string(out[i]) + " want " +
                                 std::to_string(want[i]));
        }
        sum += out[i];
    }
    if (std::fabs(sum - 1.0) > 1e-5) return fail(why, "sum " + std::to_string(sum));
    return true;
}

std::string show_samp(const SampInput& in) {
    std::string s = "T=" + std::to_string(in.sp.temperature) + " k=" + std::to_string(in.sp.top_k) +
                    " p=" + std::to_string(in.sp.top_p) + " min_p=" + std::to_string(in.sp.min_p) + " l=[";
    for (float v : in.logits) s += std::to_string(v) + ",";
    s += "] bias=[";
    for (const auto& [id, b] : in.sp.logit_bias) s += std::to_string(id) + ":" + std::to_string(b) + ",";
    return s + "]";
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Quantized KV codec helpers
// ---------------------------------------------------------------------------------------------------------------------
struct BlockInput {
    std::vector<float> x;  // 128 values
};

BlockInput gen_block(prop::Rng& r) {
    BlockInput  in;
    const float mags[] = {0.0f, 1e-40f, 1e-3f, 1.0f, 6.0e4f, 1e6f, 1e20f, 1e36f, 3e38f};
    const float mag    = mags[r.below(std::size(mags))];
    const bool  weird  = r.chance(1, 4);
    for (uint32_t i = 0; i < 128u; ++i) {
        float v = (unit(r) * 2.0f - 1.0f) * mag;
        if (weird && r.chance(1, 16)) v = r.chance(1, 2) ? kNaN : (r.chance(1, 2) ? kInf : -kInf);
        in.x.push_back(v);
    }
    if (r.chance(1, 8)) std::fill(in.x.begin(), in.x.end(), mag);  // all energy in one coefficient
    return in;
}

bool prop_codec(const BlockInput& in, std::string* why) {
    for (const float denom : {7.0f, 127.0f}) {
        const float amax  = q::kv_block_amax(in.x.data(), in.x.size());
        const float scale = q::kv_block_scale(amax, denom);
        if (!(scale >= 0.0f) || scale > q::kMaxFiniteFp16) return fail(why, "scale " + std::to_string(scale));
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (float v : in.x) {
            const int32_t c = q::kv_block_code(v, inv, -denom, denom);
            if (c < -int32_t(denom) || c > int32_t(denom)) return fail(why, "code " + std::to_string(c));
            if (!std::isfinite(float(c) * scale)) return fail(why, "non-finite dequant");
        }
    }
    const bool finite = std::all_of(in.x.begin(), in.x.end(), [](float v) { return std::isfinite(v); });
    if (!finite) return true;
    std::vector<float> w = in.x;
    q::wht128_inplace_fp64(w.data());
    for (float v : w) {
        if (!std::isfinite(v)) return fail(why, "FP64 WHT overflow");
    }
    const float amax = q::kv_block_amax(in.x.data(), in.x.size());
    if (amax <= 1e30f) {  // orthonormal => involution (no clamping at this magnitude)
        q::wht128_inplace_fp64(w.data());
        for (size_t i = 0; i < w.size(); ++i) {
            if (std::fabs(double(w[i]) - double(in.x[i])) > 1e-5 * double(amax) + 1e-44) {
                return fail(why, "WHT round trip at " + std::to_string(i));
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Stop rules and spec accounting
// ---------------------------------------------------------------------------------------------------------------------
struct EmitInput {
    std::vector<int32_t> toks;  // accepted drafts + bonus
    uint32_t             gen_before = 0, min_tokens = 0, budget = 0;
    int32_t              stop = 0;
};

EmitInput gen_emit(prop::Rng& r) {
    EmitInput in;
    for (uint64_t n = 1u + r.below(16); n > 0; --n) in.toks.push_back(static_cast<int32_t>(r.below(4)));
    in.gen_before = static_cast<uint32_t>(r.below(24));
    in.min_tokens = r.chance(1, 2) ? static_cast<uint32_t>(r.below(40)) : 0u;
    in.budget     = static_cast<uint32_t>(r.below(20));
    in.stop       = static_cast<int32_t>(r.below(5));  // 4 never occurs
    return in;
}

bool prop_emit(const EmitInput& in, std::string* why) {
    uint32_t want = 0;
    bool     hit  = false;
    for (int32_t t : in.toks) {
        if (want == in.budget || hit) break;
        ++want;
        hit = t == in.stop && in.gen_before + want > in.min_tokens;
    }
    const uint32_t n   = static_cast<uint32_t>(in.toks.size());
    const uint32_t got = hs::deliverable_count(in.toks.data(), n, in.gen_before, in.min_tokens, in.budget,
                                               [&](int32_t t) { return t == in.stop; });
    if (got != want) return fail(why, "deliverable " + std::to_string(got) + " want " + std::to_string(want));
    if (hit && in.gen_before + got <= in.min_tokens) return fail(why, "stopped within min_tokens");
    const uint32_t acc = hs::delivered_accepts(n - 1u, got);
    if (acc > n - 1u || acc > got) return fail(why, "accepted exceeds drafts / delivered tokens");
    if (got == n && acc != n - 1u) return fail(why, "full block must count every accepted draft");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 20000);
    bool               ok  = true;
    ok &= prop::check<SampInput>("r1 filtered_probs == brute-force sampler semantics (NaN, bias, k+p+min_p)", cfg, gen_samp,
                                 prop_filtered, show_samp);
    ok &= prop::check<BlockInput>("r1 KV codec: FP16 scale clamp, bounded codes, finite FP64 WHT", cfg, gen_block,
                                  prop_codec, [](const BlockInput& in) {
                                      return "amax=" + std::to_string(q::kv_block_amax(in.x.data(), in.x.size()));
                                  });
    ok &= prop::check<EmitInput>("r1 min_tokens / deliverable_count == emit() simulation", cfg, gen_emit, prop_emit,
                                 [](const EmitInput& in) {
                                     return "n=" + std::to_string(in.toks.size()) + " gen=" +
                                            std::to_string(in.gen_before) + " min=" + std::to_string(in.min_tokens) +
                                            " budget=" + std::to_string(in.budget) + " stop=" + std::to_string(in.stop);
                                 });
    return ok ? 0 : 1;
}
