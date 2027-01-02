// tests/property/prop_r2_adversarial.cpp — Regressions for the Round 2 adversarial review (no GPU, no weights):
//   1. filtered_probs / greedy_argmax / sanitize_sampling_params: +Inf, NaN vs -Inf, all-NaN rows, degenerate parameters
//   2. NemoChonk TP=2 control wire: every count is bounded, sections add up exactly, Submit round trip with logit_bias
//   3. KV-headroom admission: admitted requests always fit, a lone request is never blocked
//   4. Delayed SSD write vs RAM eviction: the radix pin keeps a page resident until its SSD copy is recorded

#include "prop_runner.hpp"

#include "cache/cache_internal.hpp"
#include "cache/kv_admission.hpp"
#include "kernels/host_sampling.hpp"
#include "models/nemochonk/nc_tp_wire.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace prop = stator::prop;
namespace hs   = stator::host_sampling;
namespace nc   = stator::nemochonk;
namespace sc   = stator::cache;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

bool fail(std::string* why, std::string msg) {
    if (why != nullptr) *why = std::move(msg);
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Sampling
// ---------------------------------------------------------------------------------------------------------------------
std::vector<float> probs(const std::vector<float>& l, const armature::SamplingParams& sp) {
    std::vector<float> out(l.size(), -1.0f);
    hs::filtered_probs(l.data(), static_cast<uint32_t>(l.size()), sp, out.data());
    return out;
}

bool sampling_examples() {
    armature::SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_k       = 0;
    sp.top_p       = 1.0f;
    sp.min_p       = 0.0f;
    bool       ok     = true;
    const auto expect = [&ok](const char* what, const std::vector<float>& got, const std::vector<float>& want) {
        if (got == want) return;
        ok = false;
        std::fprintf(stderr, "FAIL r2 sampling example: %s\n", what);
    };
    expect("+Inf ties share the mass", probs({1.0f, kInf, kNaN, kInf}, sp), {0.0f, 0.5f, 0.0f, 0.5f});
    expect("[NaN, -Inf] -> id 1", probs({kNaN, -kInf}, sp), {0.0f, 1.0f});
    expect("all NaN -> id 0", probs({kNaN, kNaN, kNaN}, sp), {1.0f, 0.0f, 0.0f});

    auto p = sp;
    p.top_p = 0.0f;
    expect("top_p = 0 keeps one of the ties", probs({2.0f, 5.0f, 5.0f, 5.0f}, p), {0.0f, 1.0f, 0.0f, 0.0f});
    p       = sp;
    p.min_p = 1.0f;
    expect("min_p = 1 keeps the maximum's ties", probs({2.0f, 5.0f, 5.0f, 4.99f}, p), {0.0f, 0.5f, 0.5f, 0.0f});
    p             = sp;
    p.temperature = kNaN;
    expect("NaN temperature is greedy", probs({2.0f, 5.0f, 5.0f}, p), {0.0f, 1.0f, 0.0f});
    p             = sp;
    p.temperature = 1e-6f;
    expect("T < 1e-5 is greedy", probs({5.0f, 5.0f, 1.0f}, p), {1.0f, 0.0f, 0.0f});
    p       = sp;
    p.top_p = kNaN;
    p.min_p = kNaN;
    expect("NaN top_p / min_p disable the filters", probs({1.0f, 1.0f}, p), {0.5f, 0.5f});
    p             = sp;
    p.temperature = kInf;
    expect("infinite temperature is clamped", probs({3.0f, 3.0f}, p), {0.5f, 0.5f});
    p            = sp;
    p.logit_bias = {{0, -kInf}, {1, kInf}};
    expect("-Inf + Inf is not a candidate", probs({1.0f, -kInf, 1.0f}, p), {0.0f, 0.0f, 1.0f});
    return ok;
}

struct RowInput {
    std::vector<float>       logits;
    armature::SamplingParams sp;
};

RowInput gen_row(prop::Rng& r) {
    RowInput    in;
    const float vals[]   = {kNaN, -kInf, kInf, 0.0f, -0.0f, 1.0f, 1.0f, -3.0f, 3e38f, -3e38f};
    const float params[] = {kNaN, -kInf, kInf, 0.0f, -1.0f, 1e-6f, 1e-5f, 0.3f, 1.0f, 1.5f, 1e7f};
    for (uint64_t n = 1u + r.below(24); n > 0; --n) in.logits.push_back(vals[r.below(std::size(vals))]);
    in.sp.temperature = params[r.below(std::size(params))];
    in.sp.top_p       = params[r.below(std::size(params))];
    in.sp.min_p       = params[r.below(std::size(params))];
    in.sp.top_k       = static_cast<int32_t>(r.below(8)) - 2;
    return in;
}

bool prop_row(const RowInput& in, std::string* why) {
    const uint32_t V = static_cast<uint32_t>(in.logits.size());
    // Any parameter values: a finite distribution that never gives mass to a NaN logit while a real one exists.
    const std::vector<float> out   = probs(in.logits, in.sp);
    double                   sum   = 0.0;
    const bool all_nan = std::all_of(in.logits.begin(), in.logits.end(), [](float v) { return std::isnan(v); });
    const uint32_t g = hs::greedy_argmax(in.logits.data(), V);
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isfinite(out[i]) || out[i] < 0.0f) return fail(why, "bad p at " + std::to_string(i));
        if (out[i] > 0.0f && std::isnan(in.logits[i]) && !all_nan) return fail(why, "mass on a NaN logit");
        if (out[i] > out[g]) return fail(why, "argmax is not the mode");
        if (!std::isnan(in.logits[i]) && (std::isnan(in.logits[g]) || in.logits[i] > in.logits[g])) {
            return fail(why, "greedy_argmax missed id " + std::to_string(i));
        }
        sum += out[i];
    }
    if (std::fabs(sum - 1.0) > 1e-5) return fail(why, "sum " + std::to_string(sum));
    // Sanitizing at submit() yields values the GPU sampler accepts and the same distribution.
    armature::SamplingParams s = in.sp;
    hs::sanitize_sampling_params(&s);
    if (!(s.top_p > 0.0f && s.top_p <= 1.0f && s.min_p >= 0.0f && s.min_p <= 1.0f && s.top_k >= 0 &&
          (s.temperature == 0.0f || (s.temperature >= hs::kMinTemperature && s.temperature <= hs::kMaxTemperature)))) {
        return fail(why, "sanitized parameters out of range");
    }
    if (probs(in.logits, s) != out) return fail(why, "sanitizing changed the distribution");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. TP=2 wire
// ---------------------------------------------------------------------------------------------------------------------
constexpr nc::TpLimits kLim{512u, 8u, 1000u, 32u};

struct WireInput {
    uint64_t seed = 0;
};

uint32_t edge_u32(prop::Rng& r) {
    const uint32_t edges[] = {0u, 1u, 3u, 4u, 7u, 8u, 63u, 64u, 65u, 511u, 512u, 513u, 4096u, 4097u, 0x40000000u,
                              0x80000000u, 0xC0000000u, 0xFFFFFFFFu};
    return r.chance(1, 4) ? static_cast<uint32_t>(r.below(uint64_t{1} << 32)) : edges[r.below(std::size(edges))];
}

bool prop_wire(const WireInput& in, std::string* why) {
    prop::Rng r(in.seed);

    // Headers: an accepted payload length is bounded by what the command can carry.
    nc::TpHeader h{};
    h.kind        = r.chance(1, 8) ? edge_u32(r) : static_cast<uint32_t>(r.below(13));
    h.payload_len = edge_u32(r);
    h.aux0        = edge_u32(r);
    if (r.chance(1, 8)) h.magic ^= 1u;
    if (nc::tp_header_ok(h, kLim)) {
        if (h.magic != nc::kTpMagic || h.kind > 11u) return fail(why, "accepted a foreign header");
        if (h.payload_len > 64u * 512u * 4u + 4096u) return fail(why, "accepted an oversized payload");
        if (h.kind == uint32_t(nc::TpCmdKind::CbRelease) && h.aux0 >= kLim.num_slots) return fail(why, "slot range");
    }

    // Fixed-size commands.
    nc::TpCbSingleMtpWire m{};
    m.slot    = r.chance(3, 4) ? static_cast<uint32_t>(r.below(8)) : edge_u32(r);
    m.cur_pos = r.chance(1, 2) ? static_cast<uint32_t>(r.below(512)) : edge_u32(r);
    m.k_draft = r.chance(3, 4) ? static_cast<uint32_t>(r.below(6)) : edge_u32(r);
    for (int32_t& d : m.drafts) d = static_cast<int32_t>(r.below(1002)) - 1;
    const bool mtp_ok = nc::tp_single_mtp_ok(m, kLim);
    bool       want   = m.slot < 8u && m.k_draft <= 3u && uint64_t(m.cur_pos) + 1u + m.k_draft <= 512u;
    for (uint32_t j = 0; want && j < m.k_draft; ++j) want = m.drafts[j] >= 0 && m.drafts[j] < 1000;
    if (mtp_ok != want) return fail(why, "CbSingleMtp bounds, k=" + std::to_string(m.k_draft));

    nc::TpSampledVerifyWire v{};
    v.matched        = r.chance(3, 4) ? static_cast<uint32_t>(r.below(5)) : edge_u32(r);
    v.next_k         = r.chance(3, 4) ? static_cast<uint32_t>(r.below(5)) : edge_u32(r);
    const uint32_t k = static_cast<uint32_t>(r.below(4));
    if (nc::tp_sampled_verify_ok(v, k, kLim) != (v.matched <= k && v.next_k <= 3u)) return fail(why, "verdict bounds");
    if (nc::tp_next_k_ok(nc::kTpStepFailed)) return fail(why, "failure sentinel taken for a next-k");

    nc::TpCbBatchDecodeWire b{};
    b.batch = r.chance(3, 4) ? static_cast<uint32_t>(r.below(10)) : edge_u32(r);
    for (uint32_t i = 0; i < 64u; ++i) {
        b.slots[i] = i % 8u;
        b.pos[i]   = static_cast<uint32_t>(r.below(512));
    }
    if (nc::tp_batch_decode_ok(b, kLim) != (b.batch >= 1u && b.batch <= 8u)) return fail(why, "batch bounds");
    if (b.batch >= 2u && b.batch <= 8u) {
        b.slots[1] = b.slots[0];
        if (nc::tp_batch_decode_ok(b, kLim)) return fail(why, "duplicate slot accepted");
    }

    // Variable-size commands: round trip, then any truncation, extension or count corruption is rejected.
    nc::TpSubmitWire                       sw{};
    std::vector<int32_t>                   prompt(1u + r.below(40)), stops(r.below(5));
    std::vector<std::pair<int32_t, float>> bias(r.below(5));
    for (int32_t& t : prompt) t = static_cast<int32_t>(r.below(1000));
    for (int32_t& t : stops) t = static_cast<int32_t>(r.below(1000));
    for (auto& [id, x] : bias) {
        id = static_cast<int32_t>(r.below(1000));
        x  = static_cast<float>(r.below(200)) - 100.0f;
    }
    std::vector<uint8_t> pay = nc::tp_pack_submit(sw, prompt, stops, bias);
    nc::TpHeader         sh{};
    sh.kind        = static_cast<uint32_t>(nc::TpCmdKind::Submit);
    sh.payload_len = static_cast<uint32_t>(pay.size());
    nc::TpSubmit sub;
    if (!nc::tp_header_ok(sh, kLim) || !nc::tp_parse_submit(pay, kLim, &sub)) return fail(why, "valid Submit rejected");
    if (sub.prompt != prompt || sub.stops != stops || sub.bias != bias) return fail(why, "Submit round trip");
    std::vector<uint8_t> cut(pay.begin(), pay.begin() + static_cast<std::ptrdiff_t>(r.below(pay.size())));
    if (nc::tp_parse_submit(cut, kLim, &sub)) return fail(why, "truncated Submit accepted");
    const size_t count_off[] = {offsetof(nc::TpSubmitWire, n_prompt), offsetof(nc::TpSubmitWire, n_stops),
                                offsetof(nc::TpSubmitWire, n_bias)};
    const size_t off = count_off[r.below(3)];
    uint32_t     old = 0u;
    std::memcpy(&old, pay.data() + off, 4u);
    const uint32_t forged = edge_u32(r);
    if (forged != old) {
        std::memcpy(pay.data() + off, &forged, 4u);
        if (nc::tp_parse_submit(pay, kLim, &sub)) return fail(why, "forged Submit count accepted");
    }

    const uint32_t                          B = 1u + static_cast<uint32_t>(r.below(8));
    std::vector<nc::TpCbAdmitBatchItemWire> items(B);
    std::vector<int32_t>                    toks;
    for (uint32_t i = 0; i < B; ++i) {
        items[i] = {i, 1u + static_cast<uint32_t>(r.below(6))};
        toks.insert(toks.end(), items[i].n_prompt, static_cast<int32_t>(i));
    }
    const auto pack_batch = [&](uint32_t count) {
        const nc::TpCbAdmitBatchHeaderWire hd{count, 1u};
        std::vector<uint8_t>               p(sizeof(hd) + items.size() * 8u + toks.size() * 4u);
        std::memcpy(p.data(), &hd, sizeof(hd));
        std::memcpy(p.data() + sizeof(hd), items.data(), items.size() * 8u);
        std::memcpy(p.data() + sizeof(hd) + items.size() * 8u, toks.data(), toks.size() * 4u);
        return p;
    };
    nc::TpBatchAdmit ba;
    if (!nc::tp_parse_admit_batch(pack_batch(B), kLim, &ba) || ba.slots.size() != B) return fail(why, "valid batch rejected");
    for (uint32_t i = 0; i < B; ++i) {
        if (ba.prompts[i] != std::vector<int32_t>(items[i].n_prompt, static_cast<int32_t>(i))) return fail(why, "batch toks");
    }
    if (nc::tp_parse_admit_batch(pack_batch(8u + 1u + edge_u32(r) % 1000u), kLim, &ba)) return fail(why, "forged batch count");
    items[r.below(B)].n_prompt = 513u + edge_u32(r) % 100000u;
    if (nc::tp_parse_admit_batch(pack_batch(B), kLim, &ba)) return fail(why, "forged prompt length");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Admission
// ---------------------------------------------------------------------------------------------------------------------
struct AdmitInput {
    uint32_t              page_tokens = 1, pool_pages = 1;
    std::vector<uint32_t> prompts;
};

AdmitInput gen_admit(prop::Rng& r) {
    AdmitInput in;
    in.page_tokens = uint32_t{1} << r.below(9);
    in.pool_pages  = 1u + static_cast<uint32_t>(r.below(64));
    for (uint64_t n = 1u + r.below(12); n > 0; --n) {
        in.prompts.push_back(1u + static_cast<uint32_t>(r.below(uint64_t(in.page_tokens) * in.pool_pages)));
    }
    return in;
}

bool prop_admit(const AdmitInput& in, std::string* why) {
    // FIFO admission of a burst; pages are allocated lazily, so `outstanding` carries the promises made so far.
    uint64_t outstanding = 0u;
    uint32_t n_active    = 0u;
    uint64_t prompt_pages = 0u;
    for (uint32_t P : in.prompts) {
        const uint64_t need = sc::kv_admission_pages(P, n_active, outstanding, in.page_tokens);
        if (!sc::kv_admit(n_active, need, in.pool_pages)) {
            if (n_active == 0u) return fail(why, "a lone request was blocked");
            break;
        }
        ++n_active;
        outstanding += sc::kv_outstanding_pages(P, 0u, in.page_tokens);
        prompt_pages += (uint64_t(P) + in.page_tokens) / in.page_tokens;
        if (n_active >= 2u && prompt_pages + n_active > in.pool_pages) return fail(why, "admitted more than the pool holds");
    }
    for (uint32_t P : in.prompts) {
        const uint64_t want = (uint64_t(P) + in.page_tokens) / in.page_tokens;
        for (uint64_t held = 0u; held <= want + 1u; ++held) {
            if (sc::kv_outstanding_pages(P, held, in.page_tokens) != (want > held ? want - held : 0u)) {
                return fail(why, "outstanding pages");
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Delayed SSD write vs RAM eviction (the pin protocol of KVCacheManagerImpl::write_pages_to_ssd_async)
// ---------------------------------------------------------------------------------------------------------------------
struct EvictInput {
    std::vector<uint32_t> write_order;  // permutation of the published pages
};

EvictInput gen_evict(prop::Rng& r) {
    EvictInput in;
    for (uint32_t i = 0, n = 1u + static_cast<uint32_t>(r.below(8)); i < n; ++i) in.write_order.push_back(i);
    for (size_t i = in.write_order.size(); i > 1u; --i) std::swap(in.write_order[i - 1u], in.write_order[r.below(i)]);
    return in;
}

bool prop_evict(const EvictInput& in, std::string* why) {
    constexpr uint32_t pt = 4;
    const uint32_t     n  = static_cast<uint32_t>(in.write_order.size());
    sc::RadixPrefixTree  tree(stator::Hash256{}, pt, 0);
    std::vector<int32_t> toks(n * pt + 1u), pids(n);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(i);
    for (uint32_t i = 0; i < n; ++i) pids[i] = static_cast<int32_t>(i);
    std::vector<stator::Hash256> hashes;
    tree.insert_pages(toks.data(), n, pids.data(), /*on_ssd=*/false, &hashes);
    for (const auto& h : hashes) tree.add_page_ref(h);

    std::vector<char> persisted(n, 0);
    const auto        evict_all = [&]() {  // memory pressure: drop whatever the radix offers
        stator::Hash256 h{};
        int32_t         pid = -1;
        while (tree.select_evictable_ram_page(&h, &pid)) {
            if (pid < 0 || static_cast<uint32_t>(pid) >= n || !persisted[static_cast<size_t>(pid)]) return false;
            tree.mark_page_evicted_from_ram(h);
        }
        return true;
    };
    for (uint32_t i : in.write_order) {
        if (!evict_all()) return fail(why, "evicted a page whose SSD write is still in flight");
        persisted[i] = 1;
        tree.mark_page_on_ssd(hashes[i]);
        tree.release_page_ref(hashes[i]);
    }
    if (!evict_all()) return fail(why, "evicted an unpersisted page");
    if (tree.cached_ram_pages_count() != 0u) return fail(why, "a pin outlived its write");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 20000);
    bool               ok  = sampling_examples();
    ok &= prop::check<RowInput>("r2 sampling: degenerate rows and parameters", cfg, gen_row, prop_row,
                                [](const RowInput& in) {
                                    std::string s = "T=" + std::to_string(in.sp.temperature) + " k=" +
                                                    std::to_string(in.sp.top_k) + " p=" + std::to_string(in.sp.top_p) +
                                                    " min_p=" + std::to_string(in.sp.min_p) + " l=";
                                    for (float v : in.logits) s += std::to_string(v) + ",";
                                    return s;
                                });
    ok &= prop::check<WireInput>(
        "r2 TP=2 wire: counts are bounded and sections exact", cfg,
        [](prop::Rng& r) { return WireInput{r.below(std::numeric_limits<uint64_t>::max())}; }, prop_wire,
        [](const WireInput& in) { return "seed=" + std::to_string(in.seed); });
    ok &= prop::check<AdmitInput>("r2 KV-headroom admission", cfg, gen_admit, prop_admit, [](const AdmitInput& in) {
        std::string s = "pt=" + std::to_string(in.page_tokens) + " pool=" + std::to_string(in.pool_pages) + " P=";
        for (uint32_t p : in.prompts) s += std::to_string(p) + ",";
        return s;
    });
    ok &= prop::check<EvictInput>("r2 delayed SSD write vs RAM eviction", cfg, gen_evict, prop_evict,
                                  [](const EvictInput& in) { return "pages=" + std::to_string(in.write_order.size()); });
    return ok ? 0 : 1;
}
