// src/models/deepseek_v41/dsv41_kv_state.cpp — per-slot DeepSeek-V4.1 device state + speculative-verify transaction.

#include "dsv41_kv_state.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

namespace stator::deepseek_v41 {

namespace {

#define DS41K_TRY(expr)                   \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

constexpr uint64_t kSubAlign  = 256;     // sub-buffer alignment inside an allocation
constexpr uint64_t kSlotAlign = 4096;    // allocation alignment

constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

// Fixed (capacity-independent) sub-buffers of one slot.
struct FixedLayout {
    uint64_t swa = 0, swa_bytes = 0;
    uint64_t carry = 0, carry_bytes = 0, carry_backup = 0;
    uint64_t ds = 0, ds_bytes = 0;
    uint64_t stash_x = 0, stash_x_bytes = 0;
    uint64_t stash_u = 0, stash_u_bytes = 0;
    uint64_t stash_pre = 0, stash_post = 0, stash_comb = 0;
    uint64_t stash_tap = 0, stash_tap_bytes = 0;
    uint64_t total = 0;
};

// Capacity-dependent compressed KV / index-key pools of one slot (one allocation, regrown by ensure_capacity).
struct PoolLayout {
    std::vector<uint64_t> comp, comp_bytes, ikeys, ikeys_bytes;
    std::vector<uint32_t> rows;
    uint64_t total = 0;
};

FixedLayout make_fixed(const Dsv41Config& c, bool dspark) {
    FixedLayout L;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t at = off;
        off = align_up(off + bytes, kSubAlign);
        return at;
    };
    L.swa_bytes = uint64_t(c.num_layers) * kSwaRingSize * kKvRecordBytes;
    L.swa = take(L.swa_bytes);
    L.carry_bytes = uint64_t(c.num_ratio2_sources) * kDsv41CarryFloats * 4u;
    if (L.carry_bytes > 0) {
        L.carry = take(L.carry_bytes);
        L.carry_backup = take(L.carry_bytes);
    }
    const uint64_t D = c.hidden_size;
    if (dspark && c.dspark_num_layers > 0u) {
        L.ds_bytes = uint64_t(c.dspark_num_layers) * kSwaRingSize * kKvRecordBytes;
        L.ds = take(L.ds_bytes);
        // CED stash of the ENCODER-layer DSpark taps (one [127, D] BF16 block per tap slot; 3.72 MiB @ 1214).
        L.stash_tap_bytes = uint64_t(kDsv41NumTaps) * kDsv41CedKeepMax * D * 2u;
        L.stash_tap = take(L.stash_tap_bytes);
    }
    L.stash_x_bytes = uint64_t(kDsv41CedKeepMax) * kHcStreams * D * 2u;
    L.stash_x = take(L.stash_x_bytes);
    L.stash_u_bytes = uint64_t(kDsv41CedKeepMax) * D * 2u;
    L.stash_u = take(L.stash_u_bytes);
    L.stash_pre = take(uint64_t(kDsv41CedKeepMax) * 4u * 4u);
    L.stash_post = take(uint64_t(kDsv41CedKeepMax) * 4u * 4u);
    L.stash_comb = take(uint64_t(kDsv41CedKeepMax) * 16u * 4u);
    L.total = align_up(off, kSlotAlign);
    return L;
}

PoolLayout make_pools(const Dsv41Config& c, uint32_t cap_len) {
    PoolLayout L;
    uint64_t off = 0;
    const uint32_t K = c.num_kv_sources();
    L.comp.resize(K);
    L.comp_bytes.resize(K);
    L.ikeys.resize(K);
    L.ikeys_bytes.resize(K);
    L.rows.resize(K);
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t rows = dsv41_comp_rows(cap_len, static_cast<uint32_t>(c.kv_source_ratio[k]));
        L.rows[k] = rows;
        L.comp_bytes[k] = uint64_t(rows) * kKvRecordBytes;
        L.comp[k] = off;
        off = align_up(off + L.comp_bytes[k], kSubAlign);
        L.ikeys_bytes[k] = uint64_t(rows) * kIndexHeadDim * 2u;
        L.ikeys[k] = off;
        off = align_up(off + L.ikeys_bytes[k], kSubAlign);
    }
    L.total = align_up(off, kSlotAlign);
    return L;
}

} // namespace

// =====================================================================================================================
// Dsv41SeqCursor
// =====================================================================================================================
void Dsv41SeqCursor::reset() noexcept {
    seq_len   = 0;
    r0        = 0;
    ds_ctx_lo = 0;
    ds_ctx_hi = 0;
    lookback.clear();
    open      = false;
    open_pos0 = 0;
    open_rows = 0;
}

Status Dsv41SeqCursor::open_verify(uint32_t rows) noexcept {
    if (open) return Status::Err(ErrorCode::InvalidArgument, "dsv41 kv: verify transaction already open");
    if (rows == 0u || rows > kMaxTokensPerStep) {
        return Status::Err(ErrorCode::InvalidArgument, "dsv41 kv: verify rows must be in [1, 8]");
    }
    open      = true;
    open_pos0 = seq_len;
    open_rows = rows;
    return Status::Ok();
}

Status Dsv41SeqCursor::commit_open(uint32_t n_commit, const int64_t* committed_c) noexcept {
    if (!open) return Status::Err(ErrorCode::InvalidArgument, "dsv41 kv: commit without an open verify");
    if (n_commit == 0u || n_commit > open_rows || committed_c == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "dsv41 kv: commit count out of range");
    }
    open = false;
    advance(n_commit, committed_c);
    return Status::Ok();
}

void Dsv41SeqCursor::advance(uint32_t n, const int64_t* committed_c) noexcept {
    if (committed_c != nullptr) {
        // Only the last <= 3 ids survive (push shifts the oldest out once 3 are held).
        const uint32_t first = n > kEngramLookback ? n - kEngramLookback : 0u;
        for (uint32_t i = first; i < n; ++i) lookback.push(committed_c[i]);
        if (first > 0u) lookback.count = kEngramLookback;
    }
    seq_len += n;
}

void Dsv41SeqCursor::truncate(uint32_t new_len, const int64_t* history_c) noexcept {
    open = false;
    if (new_len >= seq_len) return;
    seq_len = new_len;
    lookback.clear();
    if (history_c != nullptr) {
        const uint32_t first = new_len > kEngramLookback ? new_len - kEngramLookback : 0u;
        for (uint32_t i = first; i < new_len; ++i) lookback.push(history_c[i]);
    }
    ds_ctx_hi = std::min(ds_ctx_hi, new_len);
    ds_ctx_lo = std::min(ds_ctx_lo, ds_ctx_hi);
    r0 = std::min(r0, new_len);
}

bool Dsv41SeqCursor::dspark_ready(uint32_t p) const noexcept {
    const uint32_t need_lo = p > kSlidingWindow ? p - kSlidingWindow : 0u;
    return ds_ctx_hi == p && ds_ctx_lo <= need_lo;
}

CarryPlan dsv41_carry_plan(uint32_t pos0, uint32_t n_commit) noexcept {
    // csa2_compress_and_store always leaves carry = [kv_c | sc_c] of the pass's LAST row (rows - 1), whatever its
    // parity; the R = 1 step-by-step reference therefore holds the row of the last committed position. Rebuild exactly
    // that from the tape (bit-identical state, not just the even-position rows the next group close reads).
    (void)pos0;
    CarryPlan p{};
    if (n_commit == 0u) return p;  // Keep (nothing committed; callers never do this)
    p.source = CarrySource::Tape;
    p.tape_row = n_commit - 1u;
    return p;
}

uint32_t dsv41_comp_rows(uint32_t max_model_len, uint32_t ratio) noexcept {
    if (ratio == 0u) return 0u;
    return (max_model_len + ratio - 1u) / ratio + 1u;
}

uint32_t dsv41_initial_kv_cap(uint32_t max_model_len) noexcept {
    return std::min<uint32_t>(max_model_len, kDsv41InitialKvCap);
}

uint64_t dsv41_pool_bytes(const Dsv41Config& c, uint32_t cap_len) noexcept { return make_pools(c, cap_len).total; }

uint64_t dsv41_slot_state_bytes(const Dsv41Config& c, uint32_t max_model_len, bool dspark) noexcept {
    return make_fixed(c, dspark).total + dsv41_pool_bytes(c, dsv41_initial_kv_cap(max_model_len));
}

uint32_t dsv41_grow_cap(uint32_t cur_cap, uint32_t needed_len, uint32_t max_len) noexcept {
    if (needed_len <= cur_cap) return cur_cap;
    if (needed_len > max_len) return 0u;
    uint64_t c = std::max<uint32_t>(cur_cap, 1u);
    while (c < needed_len) c *= 2u;
    return static_cast<uint32_t>(std::min<uint64_t>(c, max_len));
}

uint32_t dsv41_slots_for_budget(bool meminfo_ok, uint64_t requested_budget, uint64_t effective_budget,
                                uint64_t slot_bytes, uint32_t requested_slots) noexcept {
    if (slot_bytes == 0u) return 0u;
    const uint32_t want = std::max<uint32_t>(1u, requested_slots);
    // Unbounded ONLY when nothing can be measured AND no explicit budget was given (e.g. a host without
    // /proc/meminfo); a readable meminfo with zero headroom (MemAvailable <= OS reserve) is a hard "does not fit".
    if (!meminfo_ok && requested_budget == 0u) return want;
    return static_cast<uint32_t>(std::min<uint64_t>(want, effective_budget / slot_bytes));
}

Status dsv41_plan_slots(CudaDevice& dev, uint64_t kv_budget_bytes, uint64_t slot_bytes, uint32_t requested,
                        uint32_t* out_slots) {
    if (out_slots == nullptr || slot_bytes == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "dsv41_plan_slots: bad arguments");
    }
    // MemAvailable minus the OS reserve (OomGuard::read_meminfo, AGENTS.md §2.3), capped by --kv-budget-gb.
    MemInfoSnapshot snap{};
    const bool meminfo_ok = OomGuard::read_meminfo(&snap).ok();
    const uint64_t budget = dev.kv_budget_bytes(kv_budget_bytes);
    const uint32_t slots = dsv41_slots_for_budget(meminfo_ok, kv_budget_bytes, budget, slot_bytes, requested);
    if (slots == 0u) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "dsv41 kv: one slot needs %.2f GiB but the KV budget is %.2f GiB (raise --kv-budget-gb or lower "
                      "--max-model-len)",
                      double(slot_bytes) / double(1ull << 30), double(budget) / double(1ull << 30));
        return Status::Err(ErrorCode::OutOfMemory, buf);
    }
    DS41K_TRY(OomGuard::check_budget(uint64_t(slots) * slot_bytes, OomGuard::recommended_os_reserve_bytes(),
                                     "dsv41 per-slot KV / SWA / compressor state"));
    *out_slots = slots;
    return Status::Ok();
}

// =====================================================================================================================
// Dsv41KvState
// =====================================================================================================================
Status Dsv41KvState::create(CudaDevice& dev, CudaStream& stream, const Dsv41Config& c, uint32_t max_model_len,
                            bool dspark, std::unique_ptr<Dsv41KvState>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "Dsv41KvState::create: null out");
    out->reset();
    if (max_model_len == 0u) return Status::Err(ErrorCode::InvalidArgument, "Dsv41KvState::create: max_model_len 0");
    const FixedLayout L = make_fixed(c, dspark);
    std::unique_ptr<Dsv41KvState> s(new Dsv41KvState());
    DS41K_TRY(dev.alloc_device(L.total, kSlotAlign, &s->buf_));
    s->cfg_ = c;
    s->max_len_ = max_model_len;
    s->num_layers_ = c.num_layers;
    s->num_r2_ = c.num_ratio2_sources;
    s->ds_layers_ = (dspark && L.ds_bytes > 0u) ? c.dspark_num_layers : 0u;
    s->swa_ = s->buf_.view(L.swa, L.swa_bytes);
    if (L.carry_bytes > 0u) {
        s->carry_ = s->buf_.view(L.carry, L.carry_bytes);
        s->carry_backup_ = s->buf_.view(L.carry_backup, L.carry_bytes);
    }
    if (s->ds_layers_ > 0u) {
        s->ds_ = s->buf_.view(L.ds, L.ds_bytes);
        s->stash_tap_ = s->buf_.view(L.stash_tap, L.stash_tap_bytes);
    }
    s->stash_x_ = s->buf_.view(L.stash_x, L.stash_x_bytes);
    s->stash_u_ = s->buf_.view(L.stash_u, L.stash_u_bytes);
    s->stash_pre_ = s->buf_.view(L.stash_pre, uint64_t(kDsv41CedKeepMax) * 16u);
    s->stash_post_ = s->buf_.view(L.stash_post, uint64_t(kDsv41CedKeepMax) * 16u);
    s->stash_comb_ = s->buf_.view(L.stash_comb, uint64_t(kDsv41CedKeepMax) * 64u);
    // Deterministic initial contents (stale rows are never read, but zeroed slabs keep dumps / tests reproducible).
    DS41K_TRY(stream.memset_async(s->buf_.view(0, L.total), 0, L.total));
    {
        const uint32_t cap = dsv41_initial_kv_cap(max_model_len);
        const uint64_t pb = dsv41_pool_bytes(c, cap);
        CudaBuffer nb;
        if (pb > 0u) {
            DS41K_TRY(dev.alloc_device(pb, kSlotAlign, &nb));
            DS41K_TRY(stream.memset_async(nb.view(0, pb), 0, pb));
        }
        s->bind_pools(std::move(nb), cap);
    }
    s->cur_.reset();
    *out = std::move(s);
    return Status::Ok();
}

void Dsv41KvState::bind_pools(CudaBuffer&& nb, uint32_t cap_len) noexcept {
    const PoolLayout P = make_pools(cfg_, cap_len);
    const uint32_t K = static_cast<uint32_t>(P.rows.size());
    std::vector<BufferView> comp(K), ikeys(K);
    for (uint32_t k = 0; k < K; ++k) {
        comp[k] = nb.view(P.comp[k], P.comp_bytes[k]);
        ikeys[k] = nb.view(P.ikeys[k], P.ikeys_bytes[k]);
    }
    pool_buf_ = std::move(nb);
    comp_ = std::move(comp);
    ikeys_ = std::move(ikeys);
    comp_rows_ = P.rows;
    pool_bytes_ = P.total;
    cap_len_.store(cap_len, std::memory_order_relaxed);
}

Status Dsv41KvState::prepare_growth(CudaDevice& dev, CudaStream& stream, uint32_t needed_len, uint64_t max_extra_bytes,
                                    Dsv41PoolGrowth* g) {
    if (g == nullptr) return Status::Err(ErrorCode::InvalidArgument, "dsv41 kv: prepare_growth: null out");
    *g = Dsv41PoolGrowth{};
    const uint32_t cur = capacity();
    if (needed_len <= cur) return Status::Ok();  // nothing to do (g->cap == 0)
    const uint32_t new_cap = dsv41_grow_cap(cur, needed_len, max_len_);
    if (new_cap == 0u) {
        return Status::Err(ErrorCode::ContextOverflow,
                           "dsv41 kv: " + std::to_string(needed_len) + " positions exceed max_model_len " +
                               std::to_string(max_len_));
    }
    const uint64_t new_bytes = dsv41_pool_bytes(cfg_, new_cap);
    const uint64_t delta = new_bytes > pool_bytes_ ? new_bytes - pool_bytes_ : 0u;
    if (delta > max_extra_bytes) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "dsv41 kv: growing a slot to %u positions needs %.1f MiB more KV state, beyond the --kv-budget-gb "
                      "budget (%.1f MiB left)",
                      new_cap, double(delta) / double(1ull << 20), double(max_extra_bytes) / double(1ull << 20));
        return Status::Err(ErrorCode::OutOfMemory, buf);
    }
    // The new pools coexist with the old ones until the copy completes: guard the full new allocation.
    DS41K_TRY(OomGuard::check_budget(new_bytes, OomGuard::recommended_os_reserve_bytes(),
                                     "dsv41 compressed-KV pool growth"));
    CudaBuffer nb;
    DS41K_TRY(dev.alloc_device(new_bytes, kSlotAlign, &nb));
    const Status ms = stream.memset_async(nb.view(0, new_bytes), 0, new_bytes);
    if (!ms.ok()) {
        (void)stream.synchronize();  // never free a buffer with queued work on it
        return ms;
    }
    g->buf = std::move(nb);
    g->cap = new_cap;
    g->bytes = new_bytes;
    g->delta = delta;
    return Status::Ok();
}

Status Dsv41KvState::commit_growth(CudaStream& stream, Dsv41PoolGrowth* g) {
    if (g == nullptr || g->cap == 0u) return Status::Ok();
    const PoolLayout P = make_pools(cfg_, g->cap);
    Status st = Status::Ok();
    for (uint32_t k = 0; k < static_cast<uint32_t>(P.rows.size()) && k < comp_.size() && st.ok(); ++k) {
        // Old pools are a prefix of the new ones (rows only grow): copy every existing row.
        const uint64_t cb = std::min<uint64_t>(comp_[k].size, P.comp_bytes[k]);
        const uint64_t ib = std::min<uint64_t>(ikeys_[k].size, P.ikeys_bytes[k]);
        if (cb > 0u) st = stream.copy_d2d_async(g->buf.view(P.comp[k], cb), comp_[k].slice(0, cb), cb);
        if (st.ok() && ib > 0u) st = stream.copy_d2d_async(g->buf.view(P.ikeys[k], ib), ikeys_[k].slice(0, ib), ib);
    }
    // Queued work may still read the old pool (and the copies read it): drain before anything is freed.
    const Status sy = stream.synchronize();
    if (!st.ok() || !sy.ok()) {
        *g = Dsv41PoolGrowth{};  // drop the new pool; the old pool / capacity stay untouched
        return !st.ok() ? st : sy;
    }
    bind_pools(std::move(g->buf), g->cap);
    *g = Dsv41PoolGrowth{};
    return Status::Ok();
}

void Dsv41KvState::abort_growth(CudaStream& stream, Dsv41PoolGrowth* g) noexcept {
    if (g == nullptr || g->cap == 0u) return;
    (void)stream.synchronize();  // the new pool's memset may still be queued
    *g = Dsv41PoolGrowth{};
}

Status Dsv41KvState::ensure_capacity(CudaDevice& dev, CudaStream& stream, uint32_t needed_len, bool* reallocated,
                                     uint64_t max_extra_bytes) {
    if (reallocated != nullptr) *reallocated = false;
    Dsv41PoolGrowth g;
    DS41K_TRY(prepare_growth(dev, stream, needed_len, max_extra_bytes, &g));
    if (g.cap == 0u) return Status::Ok();
    DS41K_TRY(commit_growth(stream, &g));
    if (reallocated != nullptr) *reallocated = true;
    return Status::Ok();
}

Status Dsv41KvState::reset(CudaStream& stream) {
    cur_.reset();
    if (carry_.valid()) {
        DS41K_TRY(stream.memset_async(carry_, 0, carry_.size));
        DS41K_TRY(stream.memset_async(carry_backup_, 0, carry_backup_.size));
    }
    return Status::Ok();
}

Status Dsv41KvState::begin_verify(CudaStream& stream, uint32_t rows) {
    DS41K_TRY(cur_.open_verify(rows));
    if (carry_.valid()) DS41K_TRY(stream.copy_d2d_async(carry_backup_, carry_, carry_.size));
    return Status::Ok();
}

Status Dsv41KvState::commit_verify(CudaStream& stream, uint32_t n_commit, const int64_t* committed_c,
                                   const BufferView* kvc_tape, const BufferView* scc_tape) {
    const uint32_t pos0 = cur_.open_pos0;
    DS41K_TRY(cur_.commit_open(n_commit, committed_c));
    if (num_r2_ == 0u) return Status::Ok();
    const CarryPlan plan = dsv41_carry_plan(pos0, n_commit);
    const uint64_t half = uint64_t(kHeadDim) * 4u;  // 512 F32
    for (uint32_t i = 0; i < num_r2_; ++i) {
        const BufferView dst = carry(i);
        if (plan.source == CarrySource::Tape) {
            if (kvc_tape == nullptr || scc_tape == nullptr || !kvc_tape[i].valid() || !scc_tape[i].valid()) {
                return Status::Err(ErrorCode::InvalidArgument, "dsv41 kv: commit needs the ratio-2 kv_c / sc_c tape");
            }
            const uint64_t row_off = uint64_t(plan.tape_row) * half;
            DS41K_TRY(stream.copy_d2d_async(dst.slice(0, half), kvc_tape[i].slice(row_off, half), half));
            DS41K_TRY(stream.copy_d2d_async(dst.slice(half, half), scc_tape[i].slice(row_off, half), half));
        } else if (plan.source == CarrySource::Backup) {
            DS41K_TRY(stream.copy_d2d_async(dst, carry_backup_.slice(uint64_t(i) * 2u * half, 2u * half), 2u * half));
        }
    }
    return Status::Ok();
}

BufferView Dsv41KvState::swa_ring(uint32_t layer) const noexcept {
    if (layer >= num_layers_) return BufferView{};
    const uint64_t ring = uint64_t(kSwaRingSize) * kKvRecordBytes;
    return swa_.slice(uint64_t(layer) * ring, ring);
}

BufferView Dsv41KvState::comp_pool(uint32_t kv_slot) const noexcept {
    return kv_slot < comp_.size() ? comp_[kv_slot] : BufferView{};
}

BufferView Dsv41KvState::ikeys(uint32_t kv_slot) const noexcept {
    return kv_slot < ikeys_.size() ? ikeys_[kv_slot] : BufferView{};
}

BufferView Dsv41KvState::carry(uint32_t r2_idx) const noexcept {
    if (r2_idx >= num_r2_) return BufferView{};
    const uint64_t b = uint64_t(kDsv41CarryFloats) * 4u;
    return carry_.slice(uint64_t(r2_idx) * b, b);
}

BufferView Dsv41KvState::ds_ring(uint32_t block) const noexcept {
    if (block >= ds_layers_) return BufferView{};
    const uint64_t ring = uint64_t(kSwaRingSize) * kKvRecordBytes;
    return ds_.slice(uint64_t(block) * ring, ring);
}

BufferView Dsv41KvState::stash_enc_tap(uint32_t tap_slot) const noexcept {
    if (tap_slot >= kDsv41NumTaps || !stash_tap_.valid()) return BufferView{};
    const uint64_t b = uint64_t(kDsv41CedKeepMax) * cfg_.hidden_size * 2u;
    return stash_tap_.slice(uint64_t(tap_slot) * b, b);
}

} // namespace stator::deepseek_v41
