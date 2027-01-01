// tests/deepseek_v41/test_dsv41_w8_plan.cpp — DeepSeek-V4.1 Wave 8 planners (pure C++20 host test, deterministic seed).
//   1. CSA2 softmax ownership: every (head, key) of a batch is owned by exactly one thread; a head's 4 threads are
//      consecutive lanes of one warp (the kernel exchanges max / sum with shuffles).
//   2. The lane-to-lane chained row sum is bit-identical to the single-thread loop for random cnt / history.
//   3. MMA tail row groups cover every valid row and nothing beyond the last needed m16 group; rollback keeps 4.
//   4. Rollback flag parsing.

#include "models/deepseek_v41/kernels/dsv41_w8_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace stator::deepseek_v41::kernels;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) ++g_failures;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
}

void softmax_ownership() {
    std::array<std::array<uint32_t, w8::kSoftmaxKeys>, w8::kSoftmaxHeads> hits{};
    bool one_warp = true;
    bool in_range = true;
    for (uint32_t tid = 0; tid < w8::kSoftmaxThreads; ++tid) {
        const uint32_t h = w8::softmax_head(tid);
        const uint32_t q = w8::softmax_quarter(tid);
        const uint32_t first = tid - q;
        one_warp = one_warp && (first / 32u == tid / 32u) && (first % 4u == 0u) && w8::softmax_head(first) == h;
        for (uint32_t i = 0; i < w8::kSoftmaxKeysThread; ++i) {
            const uint32_t k = w8::softmax_key(tid, i);
            if (h < w8::kSoftmaxHeads && k < w8::kSoftmaxKeys) {
                ++hits[h][k];
            } else {
                in_range = false;
            }
        }
    }
    bool exactly_once = true;
    for (const auto& head : hits) {
        for (const uint32_t n : head) exactly_once = exactly_once && n == 1u;
    }
    check(w8::kSoftmaxThreads <= 256u && in_range && exactly_once, "softmax: every (head, key) owned exactly once");
    check(one_warp, "softmax: a head's 4 threads are an aligned 4-lane group of one warp");
}

void softmax_chain_order() {
    std::mt19937 rng(0xD541'0801u);
    std::uniform_real_distribution<float> logit(-30.0f, 30.0f);
    std::uniform_real_distribution<float> hist(1.0f, 500.0f);
    bool equal = true;
    for (int trial = 0; trial < 20000; ++trial) {
        const uint32_t cnt = 1u + rng() % w8::kSoftmaxKeys;
        std::array<float, w8::kSoftmaxKeys> p{};
        float m = -30.0f;
        std::array<float, w8::kSoftmaxKeys> sc{};
        for (uint32_t k = 0; k < cnt; ++k) {
            sc[k] = logit(rng);
            m = std::max(m, sc[k]);
        }
        for (uint32_t k = 0; k < cnt; ++k) p[k] = std::exp(sc[k] - m);
        const float l0 = hist(rng);
        volatile float serial = l0;  // volatile: one rounded add per step, no reassociation
        for (uint32_t k = 0; k < cnt; ++k) serial = serial + p[k];
        volatile float chain = l0;
        for (uint32_t turn = 0; turn < w8::kSoftmaxThreadsHead; ++turn) {
            for (uint32_t i = 0; i < w8::kSoftmaxKeysThread; ++i) chain = chain + p[w8::softmax_key(turn, i)];
        }
        const float a = serial;
        const float b = chain;
        equal = equal && std::memcmp(&a, &b, 4) == 0;
    }
    check(equal, "softmax: chained 4-lane row sum == single-thread sum (bit-exact, 20000 trials)");
}

void mma_tail() {
    bool cover = true;
    bool tight = true;
    bool rollback = true;
    for (uint32_t cnt = 1; cnt <= w8::kMmaRowGroup * w8::kMmaRowGroups; ++cnt) {
        const uint32_t g = w8::mma_row_groups(cnt, true);
        cover = cover && g * w8::kMmaRowGroup >= cnt && g <= w8::kMmaRowGroups;
        tight = tight && (g - 1u) * w8::kMmaRowGroup < cnt;
        rollback = rollback && w8::mma_row_groups(cnt, false) == w8::kMmaRowGroups;
    }
    check(cover && tight, "mma tail: minimal m16 row groups covering cnt = 1..64");
    check(rollback, "mma tail: rollback runs all 4 row groups");
}

void rollback_flags() {
    constexpr const char* kName = "STATOR_NO_DS41_W8_TEST_FLAG";
    ::unsetenv(kName);
    bool ok = !w8::env_disables(kName);
    ::setenv(kName, "", 1);
    ok = ok && !w8::env_disables(kName);
    ::setenv(kName, "0", 1);
    ok = ok && !w8::env_disables(kName);
    ::setenv(kName, "1", 1);
    ok = ok && w8::env_disables(kName);
    ::unsetenv(kName);
    check(ok, "rollback flag: unset / empty / \"0\" keep the optimisation, \"1\" disables it");
}

} // namespace

int main() {
    std::printf("=== test_dsv41_w8_plan ===\n");
    softmax_ownership();
    softmax_chain_order();
    mma_tail();
    rollback_flags();
    std::printf("test_dsv41_w8_plan: %d failed\n", g_failures);
    return g_failures != 0 ? 1 : 0;
}
