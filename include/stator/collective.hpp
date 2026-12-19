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

// Fused BF16 all-reduce of y [rows, d_model] + post RMSNorm + residual add + optional next RMSNorm, bitwise identical to
// all_reduce_bf16(y, rows * d_model) followed by the IEEE-strict "rmsnorm + res_add (+ next norm)" of
// mg_centered_rmsnorm_res_add_exact (post_centered = true; false selects the standard x * inv * w post norm):
//   y_red  = rank-0-first BF16 sum (written back to y unless y_discard)
//   h      = bf16(h + bf16(post_norm(y_red)))                     (h_inout updated in place)
//   x_out  = bf16(next_norm(h))                                    (only when next_w / x_out are valid)
struct CollectiveResNorm {
    BufferView post_w;                 // BF16 [d_model]
    BufferView h_inout;                // BF16 [rows, d_model] residual stream, updated in place
    BufferView next_w;                 // BF16 [d_model] (optional; valid iff x_out is valid)
    BufferView x_out;                  // BF16 [rows, d_model] (optional)
    uint32_t   rows          = 0;
    uint32_t   d_model       = 0;
    float      post_eps      = 1e-8f;
    float      next_eps      = 1e-5f;
    bool       post_centered = true;   // x * inv * (1 + w) (true) or x * inv * w (false)
    bool       next_centered = true;
    bool       y_discard     = false;  // when true, the reduced y is not written back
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
    // Unsupported => callers fall back to all_reduce_bf16 + the unfused norm / res_add kernel.
    virtual Status all_reduce_bf16_res_norm(const BufferView& /*y*/, const CollectiveResNorm& /*rn*/,
                                            CudaStream& /*stream*/) {
        return Status::Err(ErrorCode::Unsupported, "CollectiveBackend: fused all_reduce_bf16_res_norm unsupported");
    }
    virtual Status all_reduce_f32(const BufferView& buf, size_t count, CudaStream& stream) = 0;
    virtual Status all_gather_bf16(const BufferView& send_buf, const BufferView& recv_buf,
                                   size_t send_count, CudaStream& stream) = 0;
    virtual Status broadcast_bytes(void* buf, size_t bytes) = 0;
    virtual Status barrier() = 0;
};

} // namespace stator
