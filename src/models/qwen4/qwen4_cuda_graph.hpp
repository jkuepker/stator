#pragma once

// src/models/qwen4/qwen4_cuda_graph.hpp — Phase 2 (v0.2.0) CUDA-Graph runner + L2 persistence helper for Qwen4.
// Pure C++20 (no <cuda_runtime.h>); the device-side pieces live in kernels/qw4_graph_ctrl.cuh.
//
//   * Qwen4CudaGraphRunner: owns the device-resident Qw4StepCtrl and a ring of pinned staging slots. `run_step`
//     refreshes the ctrl block with ONE tiny async H2D copy (outside capture), then captures the step once per
//     GraphKey and replays it afterwards: zero recapture as pos0 grows or the QSA regime toggles.
//   * Env rollbacks (read on every call, never cached): STATOR_NO_V02_GRAPHS=1 (eager steps),
//     STATOR_NO_V02_HEAD_SCREEN=1 (exact lm_head argmax only).
//   * configure_l2_persistence(): GB10 L2 access-policy window for the hot decode weights / KV.

#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstdint>
#include <functional>

namespace stator::qwen4 {

// ---------------------------------------------------------------------------------------------------------------
// L2 persistence
// ---------------------------------------------------------------------------------------------------------------
// Pins [ptr, ptr + min(bytes, accessPolicyMaxWindowSize)) as persisting in L2 for work enqueued on `stream`.
// ptr == nullptr / bytes == 0 / unsupported device => resets the window and returns Ok (out_applied_bytes = 0).
Status configure_l2_persistence(CudaDevice& device, CudaStream& stream, const void* ptr, uint64_t bytes,
                                uint64_t* out_applied_bytes = nullptr);
Status configure_l2_persistence(CudaStream& stream, const void* ptr, uint64_t bytes,
                                uint64_t* out_applied_bytes = nullptr);
// Clears the stream's access-policy window (num_bytes = 0).
Status reset_l2_persistence(CudaStream& stream);

// ---------------------------------------------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------------------------------------------
class Qwen4CudaGraphRunner final {
public:
    static constexpr uint32_t kStagingSlots = 8; // pinned staging ring (a slot is reused only after its H2D ran)

    // STATOR_NO_V02_GRAPHS set (non-empty, not "0") => false.
    static bool graphs_enabled() noexcept;
    // STATOR_NO_V02_HEAD_SCREEN set (non-empty, not "0") => false.
    static bool head_screen_enabled() noexcept;

    static GraphKey make_decode_key(uint16_t rows, uint16_t batch_bucket = 1, uint8_t spec_mode = 0,
                                    uint8_t flags = 0) noexcept;

    Status init(CudaDevice& device);

    // Device pointer of the ctrl block (valid after init); pass it to the *_ctrl launchers.
    const Qw4StepCtrl* device_ctrl() const noexcept;
    // Host-side scratch ctrl (convenience for callers that edit fields in place before run_step).
    Qw4StepCtrl&       host_ctrl() noexcept { return host_ctrl_; }
    BufferView         ctrl_view() const noexcept;

    // Writes `ctrl` to a pinned staging slot and enqueues ONE async H2D copy into the device ctrl block.
    // Must be called OUTSIDE graph capture.
    Status update_ctrl_async(CudaStream& stream, const Qw4StepCtrl& ctrl);

    // 1) update_ctrl_async  2) graphs disabled: record_step_fn() eagerly; enabled: replay the graph for `key`,
    // capturing record_step_fn() the first time. record_step_fn must only enqueue work on `stream` and reference
    // only buffers whose addresses are stable across steps (per-step values go through the ctrl block).
    Status run_step(CudaStream& stream, const GraphKey& key, const Qw4StepCtrl& ctrl,
                    const std::function<Status()>& record_step_fn);

    void invalidate(CudaStream& stream) noexcept;

    uint64_t graph_captures() const noexcept { return graph_captures_; }
    uint64_t graph_replays() const noexcept { return graph_replays_; }
    uint64_t eager_steps() const noexcept { return eager_steps_; }

private:
    CudaBuffer  ctrl_dev_;                    // device Qw4StepCtrl (256 B aligned)
    CudaBuffer  staging_;                     // pinned mapped ring: kStagingSlots x Qw4StepCtrl
    Qw4StepCtrl host_ctrl_{};
    std::array<uint64_t, kStagingSlots> slot_event_{}; // event value recorded after each slot's H2D (0 = never used)
    uint32_t    slot_used_ = 0;               // bit i set once slot i has a recorded event
    uint32_t    next_slot_ = 0;
    uint64_t    graph_captures_ = 0;
    uint64_t    graph_replays_  = 0;
    uint64_t    eager_steps_    = 0;
    bool        inited_         = false;
};

static_assert(std::is_final_v<Qwen4CudaGraphRunner>, "Qwen4CudaGraphRunner must be final (AGENTS.md §3.1)");

} // namespace stator::qwen4
