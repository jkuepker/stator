// src/models/deepseek_v41/kernels/dsv41_w8_plan.hpp — Wave 8 prefill planners shared by the CUDA kernels and the
// pure-C++20 host tests (no CUDA headers here).
//   * CSA2 MQA-32 prefill online softmax: 128 threads (4 warps) instead of 32; 4 threads per head, 4 keys each.
//   * EXL3 MMA GEMM tail tiles: skip the m16 row groups of a 64-row tile that hold no valid row.
// Rollback: STATOR_NO_DS41_W8_CSA2_SOFTMAX=1, STATOR_NO_DS41_W8_MMA_TAIL=1.

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define DS41_W8_HD __host__ __device__ __forceinline__
#else
#define DS41_W8_HD inline
#endif

namespace stator::deepseek_v41::kernels::w8 {

inline constexpr uint32_t kSoftmaxHeads       = 32u;
inline constexpr uint32_t kSoftmaxKeys        = 16u;  // == kBK of the CSA2 prefill kernel
inline constexpr uint32_t kSoftmaxThreadsHead = 4u;
inline constexpr uint32_t kSoftmaxKeysThread  = kSoftmaxKeys / kSoftmaxThreadsHead;
inline constexpr uint32_t kSoftmaxThreads     = kSoftmaxHeads * kSoftmaxThreadsHead;

// Thread tid < kSoftmaxThreads owns keys [4 q, 4 q + 4) of one head; the 4 threads of a head are lanes of one warp.
DS41_W8_HD constexpr uint32_t softmax_head(uint32_t tid) { return tid / kSoftmaxThreadsHead; }
DS41_W8_HD constexpr uint32_t softmax_quarter(uint32_t tid) { return tid % kSoftmaxThreadsHead; }
DS41_W8_HD constexpr uint32_t softmax_key(uint32_t tid, uint32_t i) {
    return softmax_quarter(tid) * kSoftmaxKeysThread + i;
}

inline constexpr uint32_t kMmaRowGroup  = 16u;  // rows per m16 fragment
inline constexpr uint32_t kMmaRowGroups = 4u;   // m16 fragments per 64-row tile

// Number of m16 row groups of a tile with `cnt` valid rows (1 <= cnt <= 64) that need tensor-core work.
DS41_W8_HD constexpr uint32_t mma_row_groups(uint32_t cnt, bool skip_tail) {
    if (!skip_tail) return kMmaRowGroups;
    const uint32_t g = (cnt + kMmaRowGroup - 1u) / kMmaRowGroup;
    return g < kMmaRowGroups ? g : kMmaRowGroups;
}

// Rollback flag convention: set, non-empty and not "0" disables the optimisation. Host only.
inline bool env_disables(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace stator::deepseek_v41::kernels::w8

#undef DS41_W8_HD
