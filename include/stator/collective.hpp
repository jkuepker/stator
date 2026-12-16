#pragma once

// include/stator/collective.hpp — Collective communication abstraction for single-GPU (M1/M2) and TP=2 (M3).

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace stator {

struct RoceConfig {
    int         rank        = 0;
    int         world_size  = 1;
    std::string master_addr;
    uint16_t    master_port = 29500;
    std::string hca_list    = "rocep1s0f0,roceP2p1s0f0";
    bool        loopback    = false;
};

struct CollectiveHcWrite {
    BufferView x;                     // BF16 [rows, x_row_stride] in/out
    BufferView inj;                   // BF16 [rows, inj_stride]
    uint32_t   rows         = 0;
    uint32_t   d_model      = 0;
    uint32_t   hc_count     = 0;
    uint32_t   x_row_stride = 0;      // 0 => hc_count * d_model
    uint32_t   y_stride     = 0;      // 0 => d_model
    uint32_t   inj_stride   = 0;      // 0 => hc_count
    bool       y_discard    = false;  // when true, reduced y output writeback may be skipped
};

class CollectiveBackend {
public:
    virtual ~CollectiveBackend() = default;

    static Status create_null(std::unique_ptr<CollectiveBackend>* out);
    static Status create_nccl(int rank, int world_size, std::unique_ptr<CollectiveBackend>* out);
    static Status create_roce(const RoceConfig& cfg, std::unique_ptr<CollectiveBackend>* out);

    virtual int  rank() const noexcept = 0;
    virtual int  world_size() const noexcept = 0;
    virtual bool is_distributed() const noexcept = 0;

    virtual Status all_reduce_bf16(const BufferView& buf, size_t count, CudaStream& stream) = 0;
    virtual Status all_reduce_bf16_hc_write(const BufferView& /*y*/, const CollectiveHcWrite& /*hc*/,
                                            CudaStream& /*stream*/) {
        return Status::Err(ErrorCode::Unsupported, "CollectiveBackend: fused all_reduce_bf16_hc_write unsupported");
    }
    virtual Status all_reduce_f32(const BufferView& buf, size_t count, CudaStream& stream) = 0;
    virtual Status all_gather_bf16(const BufferView& send_buf, const BufferView& recv_buf,
                                   size_t send_count, CudaStream& stream) = 0;
    virtual Status broadcast_bytes(void* buf, size_t bytes) = 0;
    virtual Status barrier() = 0;
};

} // namespace stator
