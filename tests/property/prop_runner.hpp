#pragma once

// tests/property/prop_runner.hpp — header-only, dependency-free deterministic property-test runner.
//
//   * SplitMix64 seeding + Xoshiro256++ generator  (architecture doc §Property framework)
//   * Config: seed from `--seed N` / `--seed=N` / env STATOR_PROP_SEED; trials from `--trials N` /
//     env STATOR_PROP_TRIALS. The default seed is a fixed constant, so CI runs are reproducible.
//   * Every trial derives its own seed from (base seed, trial index): a failure prints the base seed and trial
//     index, and re-running with `STATOR_PROP_SEED=<seed>` replays the identical sequence.
//   * Boundary-biased generators (0, 1, 4 KiB / 16 KiB / 16 MiB edges, UINT64_MAX - k, ...).
//   * Greedy counterexample shrinking through a user-supplied candidate generator.
//
// Plain C++20, host-only, no exceptions required, no <ranges>/<concepts>: safe to include from .cpp and .cu.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace stator::prop {

inline constexpr uint64_t kDefaultSeed   = 0x57A70A5EED2026ULL;
inline constexpr uint32_t kDefaultTrials = 200;

// -------------------------------------------------------------------------------------------------
// PRNG
// -------------------------------------------------------------------------------------------------
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed = 0) noexcept : state_(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

private:
    uint64_t state_;
};

class Rng {
public:
    explicit Rng(uint64_t seed = 1) noexcept { reseed(seed); }

    void reseed(uint64_t seed) noexcept {
        SplitMix64 sm(seed);
        for (auto& w : s_) w = sm.next();
        if ((s_[0] | s_[1] | s_[2] | s_[3]) == 0) s_[0] = 1;  // xoshiro must not start all-zero
    }

    uint64_t next_u64() noexcept {  // xoshiro256++
        const uint64_t result = rotl(s_[0] + s_[3], 23) + s_[0];
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }
    uint32_t next_u32() noexcept { return static_cast<uint32_t>(next_u64() >> 32); }

    // Uniform in [0, n) without modulo bias (n == 0 yields 0).
    uint64_t below(uint64_t n) noexcept {
        if (n <= 1) return 0;
        const uint64_t threshold = (0 - n) % n;  // == 2^64 mod n
        for (;;) {
            const uint64_t r = next_u64();
            if (r >= threshold) return r % n;
        }
    }
    // Uniform in the inclusive range [lo, hi] (lo <= hi; the full 64-bit range is handled).
    uint64_t range(uint64_t lo, uint64_t hi) noexcept {
        if (hi < lo) std::swap(lo, hi);
        const uint64_t span = hi - lo;
        if (span == UINT64_MAX) return next_u64();
        return lo + below(span + 1);
    }
    bool chance(uint32_t num, uint32_t den) noexcept { return below(den) < num; }

    void fill(void* dst, size_t n) noexcept {
        auto* p = static_cast<uint8_t*>(dst);
        while (n >= 8) {
            const uint64_t v = next_u64();
            std::memcpy(p, &v, 8);
            p += 8;
            n -= 8;
        }
        if (n > 0) {
            const uint64_t v = next_u64();
            std::memcpy(p, &v, n);
        }
    }
    std::vector<uint8_t> bytes(size_t n) {
        std::vector<uint8_t> v(n);
        fill(v.data(), n);
        return v;
    }
    template <class T>
    const T& pick(const std::vector<T>& v) noexcept {
        return v[static_cast<size_t>(below(v.size()))];
    }

private:
    static uint64_t rotl(uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }
    uint64_t s_[4] = {};
};

// -------------------------------------------------------------------------------------------------
// Generators
// -------------------------------------------------------------------------------------------------
// Boundary-biased u64: classic edges, edge +/- small deltas, UINT64_MAX - k (wraparound territory), or uniform.
inline uint64_t edge_u64(Rng& r) {
    static const uint64_t kEdges[] = {
        0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257,
        4095, 4096, 4097, 16383, 16384, 16385, 65535, 65536,
        (1ULL << 20), (1ULL << 24) - 1, (1ULL << 24), (1ULL << 24) + 1,
        (1ULL << 31), (1ULL << 32) - 1, (1ULL << 32), (1ULL << 32) + 1,
        (1ULL << 62), (1ULL << 63), UINT64_MAX / 2, UINT64_MAX / 2 + 1, UINT64_MAX - 1, UINT64_MAX,
    };
    constexpr uint64_t kN = sizeof(kEdges) / sizeof(kEdges[0]);
    switch (r.below(5)) {
        case 0: return kEdges[r.below(kN)];
        case 1: return UINT64_MAX - r.below(300);
        case 2: return kEdges[r.below(kN)] + r.below(5);                  // may wrap on purpose
        case 3: return kEdges[r.below(kN)] - r.below(5);                  // may wrap on purpose
        default: return r.next_u64();
    }
}

// Log-uniform in [0, max]: pick a bit length first so small and large magnitudes are both well covered.
inline uint64_t log_uniform_u64(Rng& r, uint64_t max) {
    if (max == 0) return 0;
    int bits = 0;
    for (uint64_t m = max; m != 0; m >>= 1) ++bits;
    const int pick = static_cast<int>(r.below(static_cast<uint64_t>(bits) + 1));  // 0..bits
    if (pick == 0) return 0;
    const uint64_t hi = (pick >= 64) ? UINT64_MAX : ((1ULL << pick) - 1);
    return std::min(max, r.range(pick == 1 ? 1 : (1ULL << (pick - 1)), hi));
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// -------------------------------------------------------------------------------------------------
// Shrinking helpers (candidates are ordered "most aggressive first")
// -------------------------------------------------------------------------------------------------
inline std::vector<uint64_t> shrink_u64(uint64_t v) {
    std::vector<uint64_t> c;
    if (v == 0) return c;
    c.push_back(0);
    if (v > 1) c.push_back(1);
    for (uint64_t d = v / 2; d > 1; d /= 2) c.push_back(v - d);  // v - v/2, v - v/4, ...
    c.push_back(v - 1);
    c.erase(std::remove(c.begin(), c.end(), v), c.end());
    return c;
}

template <class T>
std::vector<std::vector<T>> shrink_vec(const std::vector<T>& v) {
    std::vector<std::vector<T>> out;
    if (v.empty()) return out;
    out.emplace_back();                                                   // empty
    if (v.size() > 1) {
        out.emplace_back(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2));
        out.emplace_back(v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    }
    const size_t limit = std::min<size_t>(v.size(), 16);
    for (size_t i = 0; i < limit; ++i) {                                  // drop one element
        std::vector<T> w = v;
        w.erase(w.begin() + static_cast<std::ptrdiff_t>(i));
        out.push_back(std::move(w));
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
// Config / runner
// -------------------------------------------------------------------------------------------------
struct Config {
    uint64_t seed   = kDefaultSeed;
    uint32_t trials = kDefaultTrials;
};

inline std::string hex64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return buf;
}

// Precedence: command line > environment > defaults. Unknown arguments (e.g. `--gpu`) are ignored.
inline Config config_from_args(int argc, char** argv, uint32_t default_trials = kDefaultTrials) {
    Config c;
    c.trials = default_trials;
    if (const char* e = std::getenv("STATOR_PROP_SEED"); e != nullptr && e[0] != '\0') {
        c.seed = std::strtoull(e, nullptr, 0);
    }
    if (const char* e = std::getenv("STATOR_PROP_TRIALS"); e != nullptr && e[0] != '\0') {
        c.trials = static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    }
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--seed") == 0 && i + 1 < argc) {
            c.seed = std::strtoull(argv[++i], nullptr, 0);
        } else if (std::strncmp(a, "--seed=", 7) == 0) {
            c.seed = std::strtoull(a + 7, nullptr, 0);
        } else if (std::strcmp(a, "--trials") == 0 && i + 1 < argc) {
            c.trials = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (std::strncmp(a, "--trials=", 9) == 0) {
            c.trials = static_cast<uint32_t>(std::strtoul(a + 9, nullptr, 0));
        }
    }
    if (c.trials == 0) c.trials = 1;
    return c;
}

inline void print_banner(const char* suite, const Config& c) {
    std::printf("[prop] %s seed=%s trials=%u  (replay: STATOR_PROP_SEED=%llu)\n", suite, hex64(c.seed).c_str(),
                c.trials, static_cast<unsigned long long>(c.seed));
}

// Deterministic per-trial seed.
inline uint64_t trial_seed(uint64_t base, uint64_t index) {
    SplitMix64 sm(base + index * 0x9E3779B97F4A7C15ULL);
    return sm.next();
}

struct NoShrink {
    template <class T>
    std::vector<T> operator()(const T&) const {
        return {};
    }
};

// Run `cfg.trials` trials of one property.
//   gen   : Input(Rng&)                       builds one random input
//   prop  : bool(const Input&, std::string*)  true = holds; on false may write a reason into *why
//   shrink: std::vector<Input>(const Input&)  simpler candidates (see NoShrink)
//   show  : std::string(const Input&)         human-readable counterexample
// Returns true when every trial passed. Failures print the base seed, trial index and the shrunk input.
template <class Input, class Gen, class Prop, class Shrink, class Show>
bool check(const char* name, const Config& cfg, Gen&& gen, Prop&& prop, Shrink&& shrink, Show&& show) {
    auto eval = [&](const Input& in, std::string* why) -> bool {
        try {
            return prop(in, why);
        } catch (const std::exception& ex) {
            if (why != nullptr) *why = std::string("exception: ") + ex.what();
            return false;
        } catch (...) {
            if (why != nullptr) *why = "unknown exception";
            return false;
        }
    };

    for (uint32_t i = 0; i < cfg.trials; ++i) {
        Rng rng(trial_seed(cfg.seed, i));
        Input in = gen(rng);
        std::string why;
        if (eval(in, &why)) continue;

        // Greedy shrink: keep taking the first simpler candidate that still fails.
        uint32_t budget = 2000;
        bool progress = true;
        while (progress && budget > 0) {
            progress = false;
            for (Input& cand : shrink(in)) {
                if (budget == 0) break;
                --budget;
                std::string w2;
                if (!eval(cand, &w2)) {
                    in = std::move(cand);
                    why = std::move(w2);
                    progress = true;
                    break;
                }
            }
        }
        std::fprintf(stderr,
                     "[PROP FAIL] %s\n  trial %u of %u, base seed %s\n  reason : %s\n  input  : %s\n"
                     "  replay : STATOR_PROP_SEED=%llu STATOR_PROP_TRIALS=%u\n",
                     name, i, cfg.trials, hex64(cfg.seed).c_str(), why.c_str(), show(in).c_str(),
                     static_cast<unsigned long long>(cfg.seed), i + 1);
        return false;
    }
    std::printf("[prop] PASS %s (%u trials)\n", name, cfg.trials);
    return true;
}

// Convenience overload without shrinking.
template <class Input, class Gen, class Prop, class Show>
bool check(const char* name, const Config& cfg, Gen&& gen, Prop&& prop, Show&& show) {
    return check<Input>(name, cfg, std::forward<Gen>(gen), std::forward<Prop>(prop), NoShrink{},
                        std::forward<Show>(show));
}

} // namespace stator::prop
