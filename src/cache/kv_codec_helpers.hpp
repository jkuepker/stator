#pragma once

// src/cache/kv_codec_helpers.hpp — Overflow-safe scalar helpers of the quantized KV row codec (pure C++20).
//
// Block scales are stored as FP16. An `amax / denom` above 65504 would round to +Inf, which turns every zero code of the
// block into `0 * Inf = NaN` on dequantize and poisons attention. These helpers keep every stored scale finite.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace stator::cache::quant {

inline constexpr float kMaxFiniteFp16 = 65504.0f;
// Above this magnitude the unnormalized FP32 WHT-128 butterfly (gain 128) can overflow.
inline constexpr float kWhtFp64Threshold = 1e36f;

// Largest magnitude of a block; NaN elements are ignored.
inline float kv_block_amax(const float* x, size_t n) noexcept {
    float amax = 0.0f;
    for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    return amax;
}

// FP32 block scale that is always representable as a finite FP16.
inline float kv_block_scale(float amax, float denom) noexcept { return std::min(amax / denom, kMaxFiniteFp16); }

// Integer code of `v` (NaN encodes as 0, so the float -> int conversion is always defined).
inline int32_t kv_block_code(float v, float inv_scale, float lo, float hi) noexcept {
    const float q = std::rint(v * inv_scale);
    return std::isnan(q) ? 0 : static_cast<int32_t>(std::clamp(q, lo, hi));
}

template <typename T>
inline void wht128_butterfly(T* x) noexcept {
    for (size_t len = 1; len < 128; len <<= 1) {
        for (size_t i = 0; i < 128; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const T u      = x[i + j];
                const T v      = x[i + len + j];
                x[i + j]       = u + v;
                x[i + len + j] = u - v;
            }
        }
    }
}

// True when the FP32 WHT-128 of `x` could overflow or meets a non-finite input.
inline bool wht128_needs_fp64(const float x[128]) noexcept {
    for (size_t i = 0; i < 128; ++i) {
        if (!(std::fabs(x[i]) < kWhtFp64Threshold)) return true;  // also true for NaN
    }
    return false;
}

// Normalized WHT-128 evaluated in FP64 and saturated to the finite FP32 range. NaN inputs count as 0 and infinities as
// +-FLT_MAX, so the output is always finite.
inline void wht128_inplace_fp64(float x[128]) noexcept {
    constexpr double kMax = static_cast<double>(std::numeric_limits<float>::max());
    double           d[128];
    for (size_t i = 0; i < 128; ++i) {
        d[i] = std::isnan(x[i]) ? 0.0 : std::clamp(static_cast<double>(x[i]), -kMax, kMax);
    }
    wht128_butterfly(d);
    constexpr double kInvSqrt128 = 0.08838834764831844055;  // 1 / sqrt(128)
    for (size_t i = 0; i < 128; ++i) x[i] = static_cast<float>(std::clamp(d[i] * kInvSqrt128, -kMax, kMax));
}

}  // namespace stator::cache::quant
