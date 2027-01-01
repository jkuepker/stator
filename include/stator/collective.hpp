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
    std::string bind_ip;     // optional rank-0 listener IPv4 bind address (empty => INADDR_ANY)
    std::string peer_ip;     // optional rank-0 expected peer IPv4 address (empty => accept any)
    std::string auth_token;  // optional shared secret for BLAKE3 challenge-nonce auth (fallback: STATOR_ROCE_AUTH_KEY)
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

// Optional fused W4A4 activation quantization (MXF4 / NVFP4 E2M1 + UE4M3 block-16 scales, T = 1 or 2 residual terms) of
// the next-norm output x = bf16(next_norm(h)), family-agnostic and IEEE-strict (ftz-immune integer / div.rn / fma.rn
// math, bitwise identical to running a stand-alone 1-pass T-term row quantizer over x_out). terms == 0 disables it
// (the default, so every existing caller is untouched). Device output layout (rows_padded % 128 == 0, k = d_model):
//   q_out         : U8  [rows_padded][q_row_bytes]  packed E2M1 (low nibble = even element), term-interleaved per
//                                                   64-wide k-tile: (row, kt, t) at
//                                                   row * q_row_bytes + (kt * T + t) * 32
//   s_out         : U32 [k / 64][T][rows_padded]     UE4M3 codes, byte j of word (kt, t, r) = scale of block 4 kt + j;
//                                                   word at kt * s_kt_bytes + t * s_term_bytes + 4 * slot(r), with
//                                                   the 64-row-block MMA-fragment permutation
//                                                   slot(r) = (r & ~63) | ((((r & 7) << 1) | ((r >> 3) & 1)) << 2) |
//                                                             ((r >> 4) & 3)
//   row_scale_out : F32 [rows_padded]                per-row power-of-two scale s_row (0: zero row, qNaN: non-finite)
// Rows [rows, rows_zero) are written as exact zeros (q = 0, scale words 0, row_scale +0), where rows_zero == 0 (the
// default: every existing caller unchanged) means rows_padded. Contract change (Wave G10b): a caller whose consumers
// provably never read rows >= R' may pass rows_zero = R' (rows <= R' <= rows_padded, else InvalidArgument); rows
// [rows_zero, rows_padded) of q_out / s_out (their slot words) / row_scale_out are then left UNTOUCHED (stale), and
// the q_out / s_out / row_scale_out extents are still validated over the full rows_padded layout. (Muse-Glimmer's
// W4A4 verify GEMMs, R <= 64, read q rows < BM <= 64, scale slot block 0 only and row_scale[r < R]: rows_zero =
// round_up(R, 64).)
struct CollectiveMxf4Out {
    uint8_t*  q_out         = nullptr;  // device, 16 B aligned
    uint32_t* s_out         = nullptr;  // device, 4 B aligned
    float*    row_scale_out = nullptr;  // device, 4 B aligned
    uint64_t  q_row_bytes   = 0;        // >= terms * d_model / 2, multiple of 16
    uint64_t  s_term_bytes  = 0;        // >= rows_padded * 4, multiple of 4
    uint64_t  s_kt_bytes    = 0;        // >= terms * s_term_bytes, multiple of 4
    uint32_t  rows_padded   = 0;        // >= rows, multiple of 128
    uint32_t  terms         = 0;        // 0 = disabled, 1 or 2
    uint32_t  rows_zero     = 0;        // 0 = rows_padded, else rows <= rows_zero <= rows_padded (zero-fill bound)
};

// Fused BF16 all-reduce of y [rows, d_model] + post RMSNorm + residual add + optional next RMSNorm (+ optional MXF4
// quantization of the next-norm output), bitwise identical to all_reduce_bf16(y, rows * d_model) followed by the
// IEEE-strict "rmsnorm + res_add (+ next norm)" exact kernel (post_centered = true; false selects the standard
// x * inv * w post norm) (+ the stand-alone MXF4 row quantizer over x_out):
//   y_red  = rank-0-first BF16 sum (written back to y unless y_discard)
//   h      = bf16(h + bf16(post_norm(y_red)))                     (h_inout updated in place)
//   x_out  = bf16(next_norm(h))                                    (next_w valid and x_out valid and !x_discard)
//   mxf4   = MXF4(bf16(next_norm(h)))                              (mxf4.terms != 0; requires next_w)
// Pairing rules: x_out valid => next_w valid; next_w valid => x_out valid or mxf4 enabled; x_discard requires mxf4
// (then x_out is never written, even when valid). mxf4 needs d_model % 64 == 0 and a CC >= 12.0 device (Unsupported
// otherwise, so callers fall back to the unfused pair).
//
// fp8_ar (Wave G2b, default false = the exact BF16 all-reduce above, every existing caller unchanged): the all-reduce
// itself is LOSSY — each rank sends its partial y as FP8 E4M3 (e4m3fn, max 448) with one FP32 scale per 128-element
// group, halving wire / staging bytes. Everything after y_red (post norm, res_add, next norm, MXF4) is unchanged.
//   Wire row (bytes): [e4m3 codes, d_model | f32 group scales, d_model / 128 | 0 pad] = (d_model + d_model / 32 + 15)
//   & ~15 (6656 -> 6864 B = 51.6 % of the 13312 B BF16 row); total wire = rows * wire row.
//   Encode, per group g of 128 BF16 elements x (amax = max |x| over the FINITE elements of g):
//     s_g = amax == 0 ? 0 : div.rn(amax, 448); code = cvt.rn.satfinite.e4m3(div.rn(x, s_g)) (x itself when s_g == 0,
//     so +-0 keeps its sign); a +-Inf / NaN element gets the reserved code 0x7F | sign (never produced by a finite
//     value) and a group containing any NaN carries its scale with the sign bit set.
//   Decode: reserved code -> NaN (group has a NaN) or +-Inf (by the code's sign); else e4m3 value * |s_g| (mul.rn).
//   y_red = bf16_rn(add.rn(dec(rank 0), dec(rank 1))): EVERY rank decodes its own quantized partial too, so y_red /
//   h_inout / x_out / mxf4 are bit-identical on both ranks. Per element |dec(x) - x| <= 2^-4 |x| + 2^-10 s_g (+ FP32
//   rounding); elements below ~amax * 2^-10 / 448 of their own 128-group flush to +-0 (group scaling confines an
//   outlier channel's damage to its group). All-zero groups / rows stay exact zeros; non-finite values never touch
//   other groups or rows (a NaN group also turns its +-Inf into NaN; the row's norms then go NaN exactly as in BF16).
//   y (unless y_discard) receives this y_red. Both ranks MUST pass the same fp8_ar (like counts: the wire sizes differ).
//   Unsupported (call again with fp8_ar = false, or use the unfused pair): d_model % 128 != 0, wire > one staging slot,
//   CC < 8.9 device (hardware e4m3 cvt), host-fallback build. Combines with mxf4 (terms 1 / 2) and x_discard.
struct CollectiveResNorm {
    BufferView        post_w;                 // BF16 [d_model]
    BufferView        h_inout;                // BF16 [rows, d_model] residual stream, updated in place
    BufferView        next_w;                 // BF16 [d_model] (optional)
    BufferView        x_out;                  // BF16 [rows, d_model] (optional; requires next_w)
    uint32_t          rows          = 0;
    uint32_t          d_model       = 0;
    float             post_eps      = 1e-8f;
    float             next_eps      = 1e-5f;
    bool              post_centered = true;   // x * inv * (1 + w) (true) or x * inv * w (false)
    bool              next_centered = true;
    bool              y_discard     = false;  // when true, the reduced y is not written back
    bool              x_discard     = false;  // mxf4 only: when true, x_out is not written (quantized output only)
    CollectiveMxf4Out mxf4{};                 // optional fused MXF4 quantization (terms == 0: disabled)
    bool              fp8_ar        = false;  // Wave G2b: lossy FP8 E4M3 group-128 all-reduce (see above)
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
    // Host-memory point-to-point exchange (TP = 2 control plane): this rank sends send_bytes from send_buf and receives
    // exactly recv_bytes into recv_buf in ONE control round trip. Sizes may be asymmetric (rank 0: N out / M in, rank
    // 1: M out / N in); a peer size disagreement is an error on both ranks (no hang). World size 1: a self exchange
    // (send_bytes == recv_bytes, copied). Unsupported => callers use broadcast_bytes instead.
    virtual Status exchange_host_bytes(const void* /*send_buf*/, size_t /*send_bytes*/, void* /*recv_buf*/,
                                       size_t /*recv_bytes*/) {
        return Status::Err(ErrorCode::Unsupported, "CollectiveBackend: exchange_host_bytes unsupported");
    }
};

} // namespace stator
