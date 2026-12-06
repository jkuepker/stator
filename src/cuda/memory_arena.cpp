// src/cuda/memory_arena.cpp — MemoryArena: thread-safe bump sub-allocator over one device allocation.
//
// Alignment is applied to the ABSOLUTE device address (not the arena offset), so a slice is aligned for the
// kernels that consume it even if the backing buffer is only 256 B aligned. All bounds arithmetic is
// subtractive, so no input (alignment or size near UINT64_MAX) can wrap.

#include "cuda/cuda_internal.hpp"

#include <mutex>

namespace stator {

namespace {

class MemoryArenaImpl final : public MemoryArena {
public:
    explicit MemoryArenaImpl(CudaBuffer backing) : backing_(std::move(backing)) {}

    Status alloc(uint64_t bytes, uint64_t alignment, BufferView* out) override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::alloc: null out");
        if (alignment == 0) alignment = kCudaMinAlignment;
        if (!detail::is_pow2(alignment)) {
            return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::alloc: alignment must be a power of two");
        }
        if (bytes == 0) {
            *out = BufferView{};  // empty view; consumes nothing
            return Status::Ok();
        }
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t cap = backing_.size;
        const uint64_t remaining = cap - used_;  // used_ <= cap invariant
        const uint64_t addr = backing_.dev_addr + used_;  // dev_addr + cap cannot wrap (valid allocation)
        const uint64_t pad = (alignment - (addr & (alignment - 1))) & (alignment - 1);
        if (pad > remaining || bytes > remaining - pad) {
            return Status::Err(ErrorCode::OutOfMemory,
                               "MemoryArena: " + std::to_string(bytes) + " B (align " +
                                   std::to_string(alignment) + ") exceeds remaining " +
                                   std::to_string(remaining) + " B");
        }
        *out = backing_.view(used_ + pad, bytes);
        used_ += pad + bytes;
        return Status::Ok();
    }

    void reset() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        used_ = 0;
    }

    uint64_t used_bytes() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return used_;
    }

    uint64_t capacity_bytes() const noexcept override { return backing_.size; }

private:
    CudaBuffer         backing_;
    mutable std::mutex mu_;
    uint64_t           used_ = 0;
};

} // namespace

Status MemoryArena::create(CudaDevice& device, uint64_t capacity_bytes, std::unique_ptr<MemoryArena>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::create: null out");
    if (capacity_bytes == 0) return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::create: zero capacity");
    CudaBuffer backing;
    const Status st = device.alloc_device(capacity_bytes, kCudaMinAlignment, &backing);
    if (!st.ok()) return st;
    *out = std::make_unique<MemoryArenaImpl>(std::move(backing));
    return Status::Ok();
}

} // namespace stator
