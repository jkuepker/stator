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

constexpr uint64_t kSubAlign  = 256;     // sub-buffer alignment inside the slot allocation
constexpr uint64_t kSlotAlign = 4096;    // slot allocation alignment

constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

// Sub-buffer layout of one slot (offsets relative to the slot allocation).
struct SlotLayout {
    uint64_t swa = 0, swa_bytes = 0;
    std::vector<uint64_t> comp, comp_bytes, ikeys, ikeys_bytes;
    uint64_t carry = 0, carry_bytes = 0, carry_backup = 0;
    uint64_t ds = 0, ds_bytes = 0;
    uint64_t stash_x = 0, stash_x_bytes = 0;
    uint64_t stash_u = 0, stash_u_bytes = 0;
    uint64_t stash_pre = 0, stash_post = 0, stash_comb = 0;
    uint64_t total = 0;
};

SlotLayout make_layout(const Dsv41Config& c, uint32_t max_model_len, bool dspark) {
    SlotLayout L;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t at = off;
        off = align_up(off + bytes, kSubAlign);
        return at;
    };
    L.swa_bytes = uint64_t(c.num_layers) * kSwaRingSize * kKvRecordBytes;
    L.swa = take(L.swa_bytes);
    const uint32_t K = c.num_kv_sources();
    L.comp.resize(K);
    L.comp_bytes.resize(K);
    L.ikeys.resize(K);
    L.ikeys_bytes.resize(K);
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t rows = dsv41_comp_rows(max_model_len, static_cast<uint32_t>(c.kv_source_ratio[k]));
        L.comp_bytes[k] = uint64_t(rows) * kKvRecordBytes;
        L.comp[k] = take(L.comp_bytes[k]);
        L.ikeys_bytes[k] = uint64_t(rows) * kIndexHeadDim * 2u;
        L.ikeys[k] = take(L.ikeys_bytes[k]);
    }
    L.carry_bytes = uint64_t(c.num_ratio2_sources) * kDsv41CarryFloats * 4u;
    if (L.carry_bytes > 0) {
        L.carry = take(L.carry_bytes);
        L.carry_backup = take(L.carry_bytes);
    }
    if (dspark && c.dspark_num_layers > 0u) {
        L.ds_bytes = uint64_t(c.dspark_num_layers) * kSwaRingSize * kKvRecordBytes;
        L.ds = take(L.ds_bytes);
    }
    const uint64_t D = c.hidden_size;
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

uint64_t dsv41_slot_state_bytes(const Dsv41Config& c, uint32_t max_model_len, bool dspark) noexcept {
    return make_layout(c, max_model_len, dspark).total;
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
    const SlotLayout L = make_layout(c, max_model_len, dspark);
    std::unique_ptr<Dsv41KvState> s(new Dsv41KvState());
    DS41K_TRY(dev.alloc_device(L.total, kSlotAlign, &s->buf_));
    s->num_layers_ = c.num_layers;
    s->num_r2_ = c.num_ratio2_sources;
    s->ds_layers_ = (dspark && L.ds_bytes > 0u) ? c.dspark_num_layers : 0u;
    s->swa_ = s->buf_.view(L.swa, L.swa_bytes);
    const uint32_t K = c.num_kv_sources();
    s->comp_.resize(K);
    s->ikeys_.resize(K);
    s->comp_rows_.resize(K);
    for (uint32_t k = 0; k < K; ++k) {
        s->comp_rows_[k] = dsv41_comp_rows(max_model_len, static_cast<uint32_t>(c.kv_source_ratio[k]));
        s->comp_[k] = s->buf_.view(L.comp[k], L.comp_bytes[k]);
        s->ikeys_[k] = s->buf_.view(L.ikeys[k], L.ikeys_bytes[k]);
    }
    if (L.carry_bytes > 0u) {
        s->carry_ = s->buf_.view(L.carry, L.carry_bytes);
        s->carry_backup_ = s->buf_.view(L.carry_backup, L.carry_bytes);
    }
    if (s->ds_layers_ > 0u) s->ds_ = s->buf_.view(L.ds, L.ds_bytes);
    s->stash_x_ = s->buf_.view(L.stash_x, L.stash_x_bytes);
    s->stash_u_ = s->buf_.view(L.stash_u, L.stash_u_bytes);
    s->stash_pre_ = s->buf_.view(L.stash_pre, uint64_t(kDsv41CedKeepMax) * 16u);
    s->stash_post_ = s->buf_.view(L.stash_post, uint64_t(kDsv41CedKeepMax) * 16u);
    s->stash_comb_ = s->buf_.view(L.stash_comb, uint64_t(kDsv41CedKeepMax) * 64u);
    // Deterministic initial contents (stale rows are never read, but zeroed slabs keep dumps / tests reproducible).
    DS41K_TRY(stream.memset_async(s->buf_.view(0, L.total), 0, L.total));
    s->cur_.reset();
    *out = std::move(s);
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

} // namespace stator::deepseek_v41
