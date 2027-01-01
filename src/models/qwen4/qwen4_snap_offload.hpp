#pragma once

// src/models/qwen4/qwen4_snap_offload.hpp — Round 2 prefix-snapshot offload (rollback STATOR_NO_Q4_R2_SNAP_OFFLOAD=1).
//
// Round 1 staged the floor64(P) snapshot D2H right after token 0 and flushed it (memcpy + hash + radix / SSD insert) on
// the worker between decode steps. Round 2 only ARMS the snapshot at token 0. It is staged when its request finishes, or
// earlier when another prompt needs the single device checkpoint, and the host work runs on one background thread.
//
// Threading contract:
//   * every method except the job body is called by the engine thread that holds `exec_mu`;
//   * the job never takes `exec_mu`, so waiting for it while holding `exec_mu` cannot deadlock;
//   * at most one job is in flight (it owns the single pinned staging buffer), hence at most one parked slot.

#include "stator/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace stator::qwen4 {

inline constexpr const char* kSnapOffloadDisableEnv = "STATOR_NO_Q4_R2_SNAP_OFFLOAD";

enum class SnapFlushAction : uint8_t {
    None           = 0, // nothing armed
    Submit         = 1, // background thread is free: stage D2H + hand over
    WaitThenSubmit = 2, // busy, but nobody is decoding: waiting stalls no token stream
    Drop           = 3, // busy while a request decodes: give up this best-effort cache entry instead of stalling
};

constexpr SnapFlushAction qwen4_snap_flush_action(bool armed, bool job_busy, bool any_decoding) noexcept {
    if (!armed) return SnapFlushAction::None;
    if (!job_busy) return SnapFlushAction::Submit;
    return any_decoding ? SnapFlushAction::Drop : SnapFlushAction::WaitThenSubmit;
}

// Length of the common prefix of two token sequences, capped at `cap` (admission uses it to decide whether an unpublished
// snapshot is worth waiting for).
inline uint32_t qwen4_common_prefix(const int32_t* a, size_t na, const int32_t* b, size_t nb, uint32_t cap) noexcept {
    uint32_t n = 0u;
    while (n < cap && n < na && n < nb && a[n] == b[n]) ++n;
    return n;
}

// Which slot the in-flight job reads, and the finished request (at most one) whose slot must outlive that job.
// Every ParkedSlot handed out by begin() / reap() must be released by the caller, exactly once.
template <class Kv>
class SnapSlotLedger final {
public:
    struct ParkedSlot {
        uint32_t seq_id    = 0;
        Kv*      kv        = nullptr;
        uint32_t state_idx = 0;
    };

    // The previous job is done and a new one starts reading `kv`. Returns the slot parked behind the PREVIOUS job: the
    // engine may not have reaped it yet, and parking `kv` later would otherwise overwrite (leak) it.
    [[nodiscard]] std::optional<ParkedSlot> begin(Kv* kv) noexcept {
        inflight_ = kv;
        return std::exchange(parked_, std::nullopt);
    }
    // The worker is idle: nothing is read any more.
    [[nodiscard]] std::optional<ParkedSlot> reap() noexcept { return begin(nullptr); }
    // A request finished. true => its slot is still being read and is now parked; false => release it right away.
    [[nodiscard]] bool park(uint32_t seq_id, Kv* kv, uint32_t state_idx) noexcept {
        if (kv == nullptr || kv != inflight_) return false;
        parked_ = ParkedSlot{seq_id, kv, state_idx};
        return true;
    }
    bool has_parked() const noexcept { return parked_.has_value(); }

private:
    Kv*                       inflight_ = nullptr;
    std::optional<ParkedSlot> parked_;
};

// One-job background executor. Jobs return a Status: failures are counted and the FIRST one is logged; they never reach
// a request.
class SnapOffloadWorker final {
public:
    using Job = std::function<Status()>;

    SnapOffloadWorker() = default;
    ~SnapOffloadWorker() { stop(); }
    SnapOffloadWorker(const SnapOffloadWorker&)            = delete;
    SnapOffloadWorker& operator=(const SnapOffloadWorker&) = delete;

    // Invoked on the background thread after each job, once busy() is already false. Set before the first submit.
    void set_on_done(std::function<void()> fn) { on_done_ = std::move(fn); }

    // false (job untouched, nothing queued) when a job is in flight or the thread cannot be started.
    bool try_submit(Job job) {
        std::unique_lock<std::mutex> lk(mu_);
        if (busy_) return false;
        if (!thread_.joinable()) {
            quit_ = false;
            try {
                thread_ = std::thread([this] { loop(); });
            } catch (const std::exception&) {
                return false;
            }
        }
        job_  = std::move(job);
        busy_ = true;
        lk.unlock();
        cv_.notify_all();
        return true;
    }

    bool busy() const {
        std::lock_guard<std::mutex> lk(mu_);
        return busy_;
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !busy_; });
    }

    // Finishes the in-flight job, then joins. Idempotent; a later try_submit restarts the thread.
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void note_error(const Status& st) noexcept {
        errors_.fetch_add(1u, std::memory_order_relaxed);
        if (!logged_.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[qwen4] prefix snapshot skipped (logged once; requests are unaffected): %s\n",
                         st.message.c_str());
        }
    }
    void note_drop() noexcept { drops_.fetch_add(1u, std::memory_order_relaxed); }

    uint64_t completed() const noexcept { return completed_.load(std::memory_order_relaxed); }
    uint64_t errors() const noexcept { return errors_.load(std::memory_order_relaxed); }
    uint64_t drops() const noexcept { return drops_.load(std::memory_order_relaxed); }

private:
    void loop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this] { return quit_ || busy_; });
            if (!busy_) return; // quit with nothing in flight
            Job job = std::move(job_);
            job_    = nullptr;
            lk.unlock();
            Status st = Status::Ok();
            try {
                st = job();
            } catch (const std::exception& e) {
                st = Status::Err(ErrorCode::BackendError, std::string("snapshot job threw: ") + e.what());
            }
            job = nullptr; // drop captures before the job counts as finished
            if (st.ok()) completed_.fetch_add(1u, std::memory_order_relaxed);
            else note_error(st);
            lk.lock();
            busy_ = false;
            lk.unlock();
            cv_.notify_all();
            if (on_done_) on_done_();
            lk.lock();
        }
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::thread             thread_;
    Job                     job_;
    std::function<void()>   on_done_;
    bool                    busy_ = false;
    bool                    quit_ = false;
    std::atomic<uint64_t>   completed_{0};
    std::atomic<uint64_t>   errors_{0};
    std::atomic<uint64_t>   drops_{0};
    std::atomic<bool>       logged_{false};
};

} // namespace stator::qwen4
