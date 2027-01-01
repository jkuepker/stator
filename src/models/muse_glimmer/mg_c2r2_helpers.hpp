// src/models/muse_glimmer/mg_c2r2_helpers.hpp — pure helpers of Campaign 2 Round 2 (burst prefill drain, multi-slot
// BatchTree launches). No CUDA dependency: the kernels, the engine and the host tests share the SAME functions.
#pragma once

#include "mg_tree_spec.hpp"

#include <cstdint>

namespace stator::muse_glimmer {

// Rollbacks (any value but "" / "0" disables; latched once in MuseGlimmerEngine::create).
inline constexpr const char* kMgNoC2R2BurstDrainEnv  = "STATOR_NO_MG_C2R2_BURST_DRAIN";
inline constexpr const char* kMgNoC2R2BatchZEnv      = "STATOR_NO_MG_C2R2_BATCH_Z";
inline constexpr const char* kMgNoC2R2AsyncCommitEnv = "STATOR_NO_MG_C2R2_ASYNC_COMMIT";

// ---- 1. burst prefill drain -------------------------------------------------------------------------------------------
// A decoder that has emitted at most this many tokens still belongs to the burst being prefilled.
inline constexpr uint32_t kMgC2R2BurstMaxGen = 1;

// True while prefills should run at the full chunk with no decode step in between. `max_gen` is the largest token count
// over ALL decoding slots, so one stream that is already producing output is never stalled by later arrivals.
// Terminates: a waiting request always makes progress and the slot count bounds how many can wait.
constexpr bool mg_c2r2_burst_drain(bool enabled, uint32_t waiting, uint32_t decoding, uint32_t max_gen) noexcept {
    return enabled && waiting > 0u && decoding > 0u && max_gen <= kMgC2R2BurstMaxGen;
}

// Requests that can prefill on the next tick: the admitted ones plus queued ones a free slot can take.
constexpr uint32_t mg_c2r2_waiting_prefills(uint32_t prefilling, uint64_t queued, uint32_t free_slots) noexcept {
    return prefilling + (queued < uint64_t(free_slots) ? static_cast<uint32_t>(queued) : free_slots);
}

// ---- 2. multi-slot BatchTree launches (blockIdx.z = batch index) ------------------------------------------------------
inline constexpr uint32_t kMgBatchTreeZ = 4;  // == kMgBatchTreeMaxSlots

// One slot of a batched tree launch, passed BY VALUE in the kernel arguments (=> CUDA-graph safe). The slot owns rows
// [row_off, row_off + rows) of every step buffer.
struct MgBatchTreeSlotDesc {
    const MgTreeMetaDev* meta        = nullptr;
    uint16_t*            k_ring      = nullptr;  // SWA layers
    uint16_t*            v_ring      = nullptr;
    const int32_t*       block_table = nullptr;  // paged layers
    uint64_t             row_off     = 0;
};

// 1 .. 4 slots, 1 .. 64 rows each, disjoint row slices inside [0, 64).
constexpr bool mg_batch_tree_slots_ok(const MgBatchTreeSlotDesc* d, uint32_t n_slots, uint32_t rows) noexcept {
    if (d == nullptr || n_slots == 0u || n_slots > kMgBatchTreeZ || rows == 0u || rows > kMgTreeMaxNodes) return false;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if (d[i].row_off > uint64_t(kMgTreeMaxNodes - rows)) return false;
        for (uint32_t j = 0u; j < i; ++j) {
            if (d[i].row_off < d[j].row_off + rows && d[j].row_off < d[i].row_off + rows) return false;
        }
    }
    return true;
}

}  // namespace stator::muse_glimmer
