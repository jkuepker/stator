#pragma once

// src/models/muse_glimmer/mg_snap_offload.hpp — Pure-C++20 prefix-cache policy & async snapshot commit worker
// for MuseGlimmerEngine (modeled on Qwen4's SnapOffloadWorker, zero CUDA headers so CPU property tests can
// exercise the exact production code).
//
// Rollbacks / knobs:
//   STATOR_MG_PREFIX_MIN_TOKENS=N : minimum unpinned prefix length to cache (default 512; 0 disables floor)
//   STATOR_NO_MG_ASYNC_SNAP=1     : revert to synchronous stream sync + prefix_cache.put()

#include "stator/types.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace stator::muse_glimmer {

inline constexpr uint32_t    kMgDefaultPrefixMinTokens = 512u;
inline constexpr const char* kMgPrefixMinTokensEnv     = "STATOR_MG_PREFIX_MIN_TOKENS";
inline constexpr const char* kMgNoAsyncSnapEnv         = "STATOR_NO_MG_ASYNC_SNAP";

// Unset / empty / malformed => kMgDefaultPrefixMinTokens (512); "0" disables the minimum-token floor.
inline uint32_t mg_parse_prefix_min_tokens(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return kMgDefaultPrefixMinTokens;
    const std::string_view sv(v);
    uint32_t n = 0u;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), n, 10);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return kMgDefaultPrefixMinTokens;
    return n;
}

// Under W12_PREFILL_FIRST_TOK=1 (`a.prefill_end == a.prompt_len`), `lookup_and_restore_prefix` caps matches at
// `prompt_len - 1` so row `P - 1` always runs for fresh token-0 logits. Splitting the final 1-token row whenever
// prefix caching is active and `prompt_len - 1 >= min_tokens` aligns capture and lookup lengths at `prompt_len - 1`
// so repeated prompts hit `cached_tokens == prompt_len - 1` instead of 0%.
constexpr bool mg_should_split_first_tok_for_cache(bool w12_first_tok, bool prefix_cache_on,
                                                   bool allow_prefix_cache, uint32_t prompt_len,
                                                   uint32_t min_tokens) noexcept {
    if (!w12_first_tok || !prefix_cache_on || !allow_prefix_cache || prompt_len < 2u) return false;
    const uint32_t snap_len = prompt_len - 1u;
    return min_tokens == 0u || snap_len >= min_tokens;
}

// Gate before staging a D2H prefix snapshot (mirrors RecurrentPrefixCache::put's min_unpinned_tokens floor so
// short prompts pay 0 D2H / allocation overhead).
constexpr bool mg_should_capture_prefix(bool prefix_cache_on, bool allow_prefix_cache, uint32_t snap_len,
                                        uint32_t cached_tokens, uint32_t min_tokens) noexcept {
    if (!prefix_cache_on || !allow_prefix_cache) return false;
    if (snap_len == 0u || snap_len <= cached_tokens) return false;
    return min_tokens == 0u || snap_len >= min_tokens;
}

// True iff an in-flight background snapshot of `inflight` tokens could satisfy `lookup_longest(incoming, max_match)`.
// Disjoint arriving prompts return false and pay 0 ms waiting for the background worker.
inline bool mg_prefix_overlaps_inflight(std::span<const int32_t> incoming, uint32_t max_match,
                                        std::span<const int32_t> inflight) noexcept {
    if (inflight.empty() || inflight.size() > max_match || inflight.size() > incoming.size()) return false;
    return std::equal(inflight.begin(), inflight.end(), incoming.begin());
}

// Single-job background offload executor for prefix-cache commits (event sync + RAM/SSD put).
// Threading contract:
//   * try_submit / busy / wait_idle / stop are called under MuseGlimmerEngine::Impl::exec_mu (or destructor);
//   * the job body NEVER acquires exec_mu, so wait_idle() under exec_mu cannot deadlock;
//   * at most one job is in flight at a time (owning exclusive read access to the single staging buffer).
class MgSnapWorker final {
public:
    using Job = std::function<Status()>;

    MgSnapWorker() = default;
    ~MgSnapWorker() { stop(); }
    MgSnapWorker(const MgSnapWorker&)            = delete;
    MgSnapWorker& operator=(const MgSnapWorker&) = delete;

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
            std::fprintf(stderr,
                         "[muse_glimmer] prefix snapshot skipped (logged once; requests are unaffected): %s\n",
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
            if (!busy_) return;
            Job job = std::move(job_);
            job_    = nullptr;
            lk.unlock();
            Status st = Status::Ok();
            try {
                st = job();
            } catch (const std::bad_alloc&) {
                st = Status::Err(ErrorCode::OutOfMemory, "muse_glimmer prefix snapshot: std::bad_alloc");
            } catch (const std::exception& e) {
                st = Status::Err(ErrorCode::BackendError, std::string("muse_glimmer prefix snapshot threw: ") + e.what());
            }
            job = nullptr;
            if (st.ok()) completed_.fetch_add(1u, std::memory_order_relaxed);
            else note_error(st);
            lk.lock();
            busy_ = false;
            lk.unlock();
            cv_.notify_all();
            lk.lock();
        }
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::thread             thread_;
    Job                     job_;
    bool                    busy_ = false;
    bool                    quit_ = false;
    std::atomic<uint64_t>   completed_{0};
    std::atomic<uint64_t>   errors_{0};
    std::atomic<uint64_t>   drops_{0};
    std::atomic<bool>       logged_{false};
};

} // namespace stator::muse_glimmer
