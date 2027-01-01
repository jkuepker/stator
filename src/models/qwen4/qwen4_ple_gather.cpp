// src/models/qwen4/qwen4_ple_gather.cpp — see qwen4_ple_gather.hpp.

#include "qwen4_ple_gather.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <system_error>
#include <thread>

namespace stator::qwen4 {

namespace {

Status no_table() { return Status::Err(ErrorCode::FormatError, "qwen4 weights: PLE gather: no table bound"); }
Status bad_row() { return Status::Err(ErrorCode::FormatError, "qwen4 PLE row id out of range"); }
Status bad_args() { return Status::Err(ErrorCode::InvalidArgument, "qwen4 PLE gather: null buffer"); }

bool ple_geometry_valid(const PleWeights& p) noexcept {
    if (p.num_heads > kPleHeads) return false;
    if (uint64_t(p.num_heads) * uint64_t(p.head_dim) > uint64_t(p.embed_dim)) return false;
    for (uint32_t h = 0; h < p.num_heads; ++h) {
        if (p.consts.prime[h] == 0u) return false;
    }
    return true;
}

bool ple_batch_enabled() noexcept {
    const char* v = std::getenv(kPleBatchDisableEnv);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

const std::array<float, 256>& e4m3_lut() noexcept {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (uint32_t b = 0; b < 256u; ++b) t[b] = e4m3_to_f32(static_cast<uint8_t>(b));
        return t;
    }();
    return lut;
}

// byte -> bf16_rne(e4m3(byte) * scale): the scalar loop's per-element expression, tabulated once per scale.
struct ScaledLut {
    bool                      valid      = false;
    uint32_t                  scale_bits = 0;
    std::array<uint16_t, 256> v{};
};

const uint16_t* scaled_lut(float scale) noexcept {
    thread_local ScaledLut c;
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    if (!c.valid || c.scale_bits != bits) {
        const std::array<float, 256>& lut = e4m3_lut();
        for (uint32_t b = 0; b < 256u; ++b) c.v[b] = f32_to_bf16_rne(lut[b] * scale);
        c.scale_bits = bits;
        c.valid      = true;
    }
    return c.v.data();
}

struct GatherJob {
    const PleWeights* p        = nullptr;
    const int32_t*    ids      = nullptr;
    const int32_t*    ctx      = nullptr;
    const uint16_t*   lut      = nullptr;
    uint32_t*         row_ids  = nullptr;
    uint16_t*         out      = nullptr;
    uint32_t          rows     = 0;
    int32_t           eos      = 0;
    std::atomic<uint32_t> next{0};
    std::atomic<bool>     failed{false};
};

// Rows [r0, r1). Row ids come first so that the copy loop can prefetch one full token (16 table rows) ahead.
// Defense-in-depth: any row whose token id is OOB (`tok < 0 || (vocab_size > 0 && uint32_t(tok) >= vocab_size)`) is
// zero-filled without dereferencing `p.table`.
bool gather_range(const GatherJob& j, uint32_t r0, uint32_t r1) noexcept {
    const PleWeights& p = *j.p;
    const int32_t ctx[2] = {r0 >= 2u ? j.ids[r0 - 2u] : j.ctx[r0], r0 >= 1u ? j.ids[r0 - 1u] : j.ctx[1]};
    ple_ngram_row_ids_cpu(j.ids + r0, r1 - r0, ctx, j.eos, p.consts, j.row_ids + size_t(r0) * kPleHeads);

    const uint32_t hd = p.head_dim, nh = p.num_heads;
    for (uint32_t r = r0; r < r1; ++r) {
        if (!ple_token_in_bounds(j.ids[r], p.vocab_size)) {
            std::memset(j.row_ids + size_t(r) * kPleHeads, 0, sizeof(uint32_t) * kPleHeads);
            continue;
        }
        for (uint32_t h = 0; h < nh; ++h) {
            if (j.row_ids[size_t(r) * kPleHeads + h] >= p.table_rows) return false;
        }
    }
    auto prefetch_token = [&](uint32_t r) {
        if (!ple_token_in_bounds(j.ids[r], p.vocab_size)) return;
        for (uint32_t h = 0; h < nh; ++h) {
            const uint8_t* src = p.table + uint64_t(j.row_ids[size_t(r) * kPleHeads + h]) * hd;
            for (uint32_t b = 0; b < hd; b += 64u) __builtin_prefetch(src + b, 0, 3);
        }
    };
    if (r0 < r1) prefetch_token(r0);
    for (uint32_t r = r0; r < r1; ++r) {
        if (r + 1u < r1) prefetch_token(r + 1u);
        if (!ple_token_in_bounds(j.ids[r], p.vocab_size)) {
            std::memset(j.out + size_t(r) * p.embed_dim, 0, size_t(p.embed_dim) * sizeof(uint16_t));
            continue;
        }
        for (uint32_t h = 0; h < nh; ++h) {
            const uint8_t* src = p.table + uint64_t(j.row_ids[size_t(r) * kPleHeads + h]) * hd;
            uint16_t*      dst = j.out + size_t(r) * p.embed_dim + size_t(h) * hd;
            for (uint32_t d = 0; d < hd; ++d) dst[d] = j.lut[src[d]];
        }
    }
    return true;
}

void drain(GatherJob& j) noexcept {
    while (!j.failed.load(std::memory_order_relaxed)) {
        const uint32_t r0 = j.next.fetch_add(kPleParallelChunk, std::memory_order_relaxed);
        if (r0 >= j.rows) return;
        if (!gather_range(j, r0, std::min(r0 + kPleParallelChunk, j.rows))) {
            j.failed.store(true, std::memory_order_relaxed);
        }
    }
}

// kPleMaxThreads - 1 persistent helpers. One job at a time: a concurrent caller simply runs its own pass alone. The
// caller drains too and closes the job before waiting, so it only ever waits for helpers that joined, never for one
// the OS has not scheduled yet.
class PleHelpers {
public:
    static PleHelpers& instance() {
        static PleHelpers h;
        return h;
    }

    void run(GatherJob& job) {
        std::unique_lock<std::mutex> owner(run_mu_, std::try_to_lock);
        if (!owner.owns_lock()) {
            drain(job);
            return;
        }
        start_helpers();
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &job;
            ++epoch_;
        }
        wake_.notify_all();
        drain(job);
        std::unique_lock<std::mutex> lk(mu_);
        job_ = nullptr;
        idle_.wait(lk, [&] { return busy_ == 0u; }); // mu_ also publishes the helpers' writes to the caller
    }

    PleHelpers(const PleHelpers&) = delete;
    PleHelpers& operator=(const PleHelpers&) = delete;

private:
    PleHelpers() = default;
    ~PleHelpers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    void start_helpers() { // under run_mu_
        if (started_) return;
        started_ = true;
        const uint32_t hw = std::thread::hardware_concurrency();
        const uint32_t n  = std::min<uint32_t>(kPleMaxThreads, std::max<uint32_t>(hw, 1u)) - 1u;
        for (uint32_t i = 0; i < n; ++i) {
            try {
                threads_[i] = std::thread([this] { loop(); });
            } catch (const std::system_error&) {
                return; // thread limit reached: fewer helpers, same result
            }
        }
    }

    void loop() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            wake_.wait(lk, [&] { return stop_ || (job_ != nullptr && epoch_ != seen); });
            if (stop_) return;
            seen = epoch_;
            GatherJob* job = job_;
            ++busy_;
            lk.unlock();
            drain(*job);
            lk.lock();
            if (--busy_ == 0u) idle_.notify_one();
        }
    }

    std::mutex              run_mu_; // held by the caller that owns the helpers
    std::mutex              mu_;
    std::condition_variable wake_, idle_;
    GatherJob*              job_     = nullptr;
    uint64_t                epoch_   = 0;
    uint32_t                busy_    = 0;
    bool                    stop_    = false;
    bool                    started_ = false;
    std::array<std::thread, kPleMaxThreads - 1u> threads_;
};

} // namespace

uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = b >> 7, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    const float v = (e == 0) ? std::ldexp(float(m) / 8.0f, -6) : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return s ? -v : v;
}

void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const PleHashConsts35b& hc, uint32_t* out) {
    if (rows == 0u || ids == nullptr || ctx == nullptr || out == nullptr) return;
    auto hist = [&](int64_t t) -> int32_t { return t == 0 ? ctx[0] : (t == 1 ? ctx[1] : ids[t - 2]); };
    for (uint32_t r = 0; r < rows; ++r) {
        const int64_t t = int64_t(r) + 2;
        const int32_t s0 = hist(t);
        const int32_t s1 = hist(t - 1);
        const int32_t s2 = (s1 == eos) ? eos : hist(t - 2);
        const uint64_t m2 = (uint64_t(uint32_t(s0)) * hc.mult[0]) ^ (uint64_t(uint32_t(s1)) * hc.mult[1]);
        const uint64_t m3 = m2 ^ (uint64_t(uint32_t(s2)) * hc.mult[2]);
        for (uint32_t h = 0; h < kPleHeads; ++h) {
            const uint64_t mixed = h < 8 ? m2 : m3;
            out[size_t(r) * kPleHeads + h] =
                (hc.prime[h] == 0u) ? 0u : (uint32_t(mixed % hc.prime[h]) + hc.off[h]);
        }
    }
}

Status ple_gather_rows_scalar_cpu(const PleWeights& p, const int32_t* ids, uint32_t rows, const int32_t ctx[2],
                                  int32_t eos, uint32_t* row_scratch, uint16_t* out_bf16) {
    if (!p.present || p.table == nullptr) return no_table();
    if (rows == 0u) return Status::Ok();
    if (ids == nullptr || ctx == nullptr || row_scratch == nullptr || out_bf16 == nullptr) return bad_args();
    if (!ple_geometry_valid(p)) return bad_row();
    const std::array<float, 256>& lut = e4m3_lut();
    ple_ngram_row_ids_cpu(ids, rows, ctx, eos, p.consts, row_scratch);
    const uint32_t hd = p.head_dim, nh = p.num_heads, Pd = p.embed_dim;
    for (uint32_t r = 0; r < rows; ++r) {
        if (!ple_token_in_bounds(ids[r], p.vocab_size)) {
            std::memset(row_scratch + size_t(r) * kPleHeads, 0, sizeof(uint32_t) * kPleHeads);
            std::memset(out_bf16 + size_t(r) * Pd, 0, size_t(Pd) * sizeof(uint16_t));
            continue;
        }
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t row = row_scratch[size_t(r) * kPleHeads + h];
            if (row >= p.table_rows) return bad_row();
            const uint8_t* src = p.table + uint64_t(row) * hd;
            uint16_t* dst = out_bf16 + size_t(r) * Pd + size_t(h) * hd;
            for (uint32_t d = 0; d < hd; ++d) dst[d] = f32_to_bf16_rne(lut[src[d]] * p.scale);
        }
    }
    return Status::Ok();
}

Status ple_gather_rows_cpu(const PleWeights& p, const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           uint32_t* row_scratch, uint16_t* out_bf16) {
    if (!ple_batch_enabled()) return ple_gather_rows_scalar_cpu(p, ids, rows, ctx, eos, row_scratch, out_bf16);
    if (!p.present || p.table == nullptr) return no_table();
    if (rows == 0u) return Status::Ok();
    if (ids == nullptr || ctx == nullptr || row_scratch == nullptr || out_bf16 == nullptr) return bad_args();
    if (!ple_geometry_valid(p)) return bad_row();
    GatherJob j;
    j.p = &p; j.ids = ids; j.ctx = ctx; j.lut = scaled_lut(p.scale);
    j.row_ids = row_scratch; j.out = out_bf16; j.rows = rows; j.eos = eos;
    if (rows < kPleParallelMinRows) return gather_range(j, 0u, rows) ? Status::Ok() : bad_row();
    PleHelpers::instance().run(j);
    return j.failed.load(std::memory_order_relaxed) ? bad_row() : Status::Ok();
}

} // namespace stator::qwen4
