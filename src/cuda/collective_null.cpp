// src/cuda/collective_null.cpp — single-rank (world_size = 1) no-op CollectiveBackend for M1/M2.

#include "stator/collective.hpp"

#include <cstring>
#include <string>

namespace stator {

namespace {

// Buffer must hold `count` elements of `elem_bytes` each (overflow-safe: divide, never multiply).
Status check_elems(const BufferView& buf, size_t count, uint64_t elem_bytes, const char* what) {
    if (count == 0) return Status::Ok();
    if (!buf.valid()) return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": invalid buffer");
    if (static_cast<uint64_t>(count) > buf.size / elem_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": count exceeds buffer size");
    }
    return Status::Ok();
}

class NullCollective final : public CollectiveBackend {
public:
    int  rank() const noexcept override { return 0; }
    int  world_size() const noexcept override { return 1; }
    bool is_distributed() const noexcept override { return false; }

    // Sum over one rank is the identity: nothing to do (still validates the arguments).
    Status all_reduce_bf16(const BufferView& buf, size_t count, CudaStream&) override {
        return check_elems(buf, count, 2, "all_reduce_bf16");
    }
    Status all_reduce_f32(const BufferView& buf, size_t count, CudaStream&) override {
        return check_elems(buf, count, 4, "all_reduce_f32");
    }
    // Gather over one rank copies the local contribution into the receive buffer.
    Status all_gather_bf16(const BufferView& send_buf, const BufferView& recv_buf, size_t send_count,
                           CudaStream& stream) override {
        Status st = check_elems(send_buf, send_count, 2, "all_gather_bf16 send");
        if (!st.ok()) return st;
        st = check_elems(recv_buf, send_count, 2, "all_gather_bf16 recv");
        if (!st.ok()) return st;
        if (send_count == 0) return Status::Ok();
        if (send_buf.dev_addr == recv_buf.dev_addr) return Status::Ok();  // in-place
        return stream.copy_d2d_async(recv_buf, send_buf, static_cast<uint64_t>(send_count) * 2);
    }
    Status broadcast_bytes(void* buf, size_t bytes) override {
        if (bytes > 0 && buf == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "broadcast_bytes: null buffer");
        }
        return Status::Ok();
    }
    Status barrier() override { return Status::Ok(); }
    // Exchange with oneself: the payload sent is the payload received (sizes must match; 0 / 0 is a no-op).
    Status exchange_host_bytes(const void* send_buf, size_t send_bytes, void* recv_buf, size_t recv_bytes) override {
        if ((send_bytes > 0 && send_buf == nullptr) || (recv_bytes > 0 && recv_buf == nullptr)) {
            return Status::Err(ErrorCode::InvalidArgument, "exchange_host_bytes: null buffer");
        }
        if (send_bytes != recv_bytes) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "exchange_host_bytes: single rank needs send_bytes == recv_bytes");
        }
        if (send_bytes > 0) std::memmove(recv_buf, send_buf, send_bytes);
        return Status::Ok();
    }
};

} // namespace

Status CollectiveBackend::create_null(std::unique_ptr<CollectiveBackend>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "create_null: null out");
    *out = std::make_unique<NullCollective>();
    return Status::Ok();
}

#if !defined(STATOR_HAS_NCCL)
// NCCL is optional (-DSTATOR_ENABLE_NCCL=ON defines STATOR_HAS_NCCL and a real backend must provide this).
Status CollectiveBackend::create_nccl(int, int, std::unique_ptr<CollectiveBackend>*) {
    return Status::Err(ErrorCode::Unsupported, "NCCL collective backend not built (STATOR_ENABLE_NCCL=OFF)");
}
#endif

} // namespace stator
