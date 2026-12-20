// src/models/qwen4/kernels/qw4_tp_exact.cu — Qwen4 TP = 2 weight slicing + vocab-parallel lm_head reductions,
// IEEE-strict (sm_121a; `*_exact.cu` => --ftz=false --prec-div=true --prec-sqrt=true, never --use_fast_math).
//
// Every kernel here is either a pure bit move or a comparison-only selection, so all results are exact by
// construction (no rounding anywhere):
//   * slicing (`qw4_tp_slice_*_exact`, `qw4_tp_copy_box_exact`, `qw4_tp_vocab_merge_exact`): one shared byte-box copy
//     body (`qw4tp_run_box`). A launch carries up to 3 boxes (blockIdx.y selects one), so a payload and its scales
//     (FP8 data + row / block128 scales, NVFP4 packed nibbles + E4M3 block scales) or the three GDN q / k / v
//     segments are sliced in ONE launch. Rows are copied with the widest vector (16 / 8 / 4 / 2 / 1 B) that every
//     address, pitch and width allows; narrow rows (row scales: 4 B, conv taps: 8 B) pack several rows per block.
//   * `qw4_tp_vocab_top1_pack_exact`: per-row local argmax (scan, or a precomputed local argmax) -> (value bits,
//     global id bits). Values travel as raw 32-bit patterns (never through float arithmetic or an all-reduce), so
//     NaN payloads and -0 survive; ids are u32 bit patterns (exact for every id, no 2^24 float limit).
//   * `qw4_tp_vocab_top1_reduce_exact`: rank-major merge with the qw4_argmax total order (qwen4_kernels.cu
//     `qw4_better`): NaN loses to any number, larger wins, equal values (-0 == +0) and NaN-vs-NaN => lowest id.
//     Because rank q owns a contiguous id range above rank q - 1, the merged record is BITWISE the TP = 1 qw4_argmax
//     result (value bits and id) for every row. v24 mode A over HeadScreen records (canonical values: no NaN, no -0)
//     therefore also reproduces the TP = 1 HeadScreen key order (rows = 1..16 batch buckets; dead slots carry id -1).
//   * v24 `qw4_tp_draft_top2_pack_exact` / `qw4_tp_draft_top2_reduce_exact`: the NVFP4 draft head's per-rank
//     Qw4DraftTop2 records (canonical value bits + local id) -> global id -> merged with the HeadScreen integer key
//     order (qw4_hs_pack / qw4_hs_order_key from qw4_graph_ctrl.cuh: integer-only). The ONLY float operation is the
//     margin subtraction, which reproduces the TP = 1 draft kernel's --use_fast_math `sub.ftz.f32` with an IEEE-RN
//     subtraction plus explicit integer flushes of subnormal operands / result (bitwise identical; no -ftz flag, no
//     fast-math intrinsics in this TU).
// No host synchronisation / allocation in any launcher => CUDA-Graph capturable. No tcgen05 / TMEM.

#include "models/qwen4/qwen4_tp.hpp"

#include "qw4_graph_ctrl.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <type_traits>

static_assert(std::is_same_v<cudaStream_t, CUstream_st*>, "qwen4_tp.hpp forward-declares cudaStream_t as CUstream_st*");

namespace stator::qwen4::detail {

inline constexpr uint32_t kQw4TpThreads  = 256;
inline constexpr uint32_t kQw4TpMaxBoxes = 3;
inline constexpr uint32_t kQw4TpNoId     = 0xFFFFFFFFu;
inline constexpr uint32_t kQw4TpQNaN     = 0x7FC00000u;

// One byte box: dst[b, i, 0 .. width) = src[b, i, 0 .. width) with src / dst already offset to the first byte.
struct Qw4TpBox {
    const uint8_t* src;
    uint8_t*       dst;
    uint64_t       src_batch_stride;
    uint64_t       src_pitch;
    uint64_t       dst_batch_stride;
    uint64_t       dst_pitch;
    uint64_t       width;  // bytes per row
    uint32_t       batch;
    uint32_t       rows;   // rows per batch item
    uint32_t       vec;    // 16 / 8 / 4 / 2 / 1 bytes per access
    uint32_t       tpr;    // threads per row: power of two in [1, kQw4TpThreads]
};

struct Qw4TpBoxSet {
    Qw4TpBox box[kQw4TpMaxBoxes];
    uint32_t n;
    uint32_t _pad0;
};

struct Qw4TpTop1PackParams {
    const float*   logits;  // mode B (nullptr => mode A)
    const int32_t* ids;     // mode A local ids (nullptr => no candidate)
    const float*   vals;
    uint32_t*      packed;  // [rows, 2] (value bits, global id)
    uint32_t       rows;
    uint32_t       vocab_local;
    uint32_t       stride;
    uint32_t       vocab_offset;
};

struct Qw4TpTop1ReduceParams {
    const uint32_t* gathered;    // [tp_size, rows, 2]
    int32_t*        out_ids;     // [rows]
    uint32_t*       out_vals;    // [rows] (optional)
    uint32_t*       out_packed;  // [rows, 2] (optional)
    uint32_t        rows;
    uint32_t        tp_size;
};

// v24 draft top-2: u32[4] records {v1 bits, id1, v2 bits, flags} (== Qw4DraftTop2).
inline constexpr uint32_t kQw4TpNegInf     = 0xFF800000u;
inline constexpr uint32_t kQw4TpPosInf     = 0x7F800000u;
inline constexpr uint32_t kQw4TpDraftWords = 4u;
static_assert(sizeof(Qw4DraftTop2) == kQw4TpDraftWords * 4u, "Qw4DraftTop2 is u32[4] on the wire");
static_assert(kQw4DraftTop2NoId == kQw4TpNoId, "draft and top-1 records share the no-id sentinel");

struct Qw4TpDraftPackParams {
    const uint32_t* local;   // u32[4] LOCAL record (nullptr => no row scanned on this rank)
    uint32_t*       packed;  // u32[4] wire record (GLOBAL id)
    uint32_t        vocab_local;
    uint32_t        vocab_offset;
};

struct Qw4TpDraftReduceParams {
    const uint32_t* gathered;    // [tp_size, 4] wire records (rank-major)
    int32_t*        out_token;   // [1]
    uint32_t*       out_margin;  // [1] F32 bits (optional)
    uint32_t*       out_top2;    // u32[4] global record (optional)
    uint32_t        tp_size;
    uint32_t        _pad0;
};

template <typename T>
__device__ __forceinline__ void qw4tp_copy_row(const uint8_t* s, uint8_t* d, uint64_t n_vec, uint32_t lane,
                                               uint32_t tpr) {
    const T* sv = reinterpret_cast<const T*>(s);
    T*       dv = reinterpret_cast<T*>(d);
    for (uint64_t i = lane; i < n_vec; i += tpr) {
        dv[i] = sv[i];
    }
}

__device__ __forceinline__ void qw4tp_run_box(const Qw4TpBox& b) {
    const uint32_t tpr   = b.tpr;
    const uint32_t rpb   = kQw4TpThreads / tpr;
    const uint32_t sub   = threadIdx.x / tpr;
    const uint32_t lane  = threadIdx.x % tpr;
    const uint64_t total = uint64_t(b.batch) * b.rows;
    const uint64_t n_vec = b.width / b.vec;
    for (uint64_t lr = uint64_t(blockIdx.x) * rpb + sub; lr < total; lr += uint64_t(gridDim.x) * rpb) {
        const uint64_t bi = lr / b.rows;
        const uint64_t r  = lr - bi * b.rows;
        const uint8_t* s  = b.src + bi * b.src_batch_stride + r * b.src_pitch;
        uint8_t*       d  = b.dst + bi * b.dst_batch_stride + r * b.dst_pitch;
        switch (b.vec) {
            case 16u: qw4tp_copy_row<uint4>(s, d, n_vec, lane, tpr); break;
            case 8u: qw4tp_copy_row<uint2>(s, d, n_vec, lane, tpr); break;
            case 4u: qw4tp_copy_row<uint32_t>(s, d, n_vec, lane, tpr); break;
            case 2u: qw4tp_copy_row<uint16_t>(s, d, n_vec, lane, tpr); break;
            default: qw4tp_copy_row<uint8_t>(s, d, n_vec, lane, tpr); break;
        }
    }
}

__device__ __forceinline__ void qw4tp_run_set(const Qw4TpBoxSet& p) {
    if (blockIdx.y < p.n) {
        qw4tp_run_box(p.box[blockIdx.y]);
    }
}

// qw4_argmax order on raw value bits (qwen4_kernels.cu qw4_better): true iff (va, ia) beats (vb, ib).
__device__ __forceinline__ bool qw4tp_better(uint32_t va_bits, uint32_t ia, uint32_t vb_bits, uint32_t ib) {
    const bool na = (va_bits & 0x7FFFFFFFu) > 0x7F800000u;
    const bool nb = (vb_bits & 0x7FFFFFFFu) > 0x7F800000u;
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    const float va = __uint_as_float(va_bits);
    const float vb = __uint_as_float(vb_bits);
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// ---- slicing kernels (one shared body; distinct symbols per tensor family for profiling / prefix audit) --------
__launch_bounds__(256)
__global__ void qw4_tp_copy_box_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_slice_bf16_rows_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_slice_bf16_cols_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_slice_fp8_rows_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_slice_fp8_cols_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_slice_nvfp4_rows_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_slice_nvfp4_cols_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_slice_gdn_qkv_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

__launch_bounds__(256)
__global__ void qw4_tp_vocab_merge_exact(const Qw4TpBoxSet p) { qw4tp_run_set(p); }

// ---- vocab-parallel top-1 ----------------------------------------------------------------------------------------
// Grid rows x 256. Mode B scans the local logits (any reduction tree yields the same record: the order is total).
__launch_bounds__(256)
__global__ void qw4_tp_vocab_top1_pack_exact(const Qw4TpTop1PackParams p) {
    __shared__ uint32_t s_val[kQw4TpThreads / 32u];
    __shared__ uint32_t s_idx[kQw4TpThreads / 32u];
    const uint32_t r   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (r >= p.rows) {
        return;  // block-uniform
    }
    uint32_t bv = kQw4TpQNaN;
    uint32_t bi = kQw4TpNoId;
    if (p.logits != nullptr) {
        const float* row = p.logits + uint64_t(r) * p.stride;
        for (uint32_t i = tid; i < p.vocab_local; i += kQw4TpThreads) {
            const uint32_t v = __float_as_uint(row[i]);
            if (qw4tp_better(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (qw4tp_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if ((tid & 31u) == 0u) {
            s_val[tid >> 5] = bv;
            s_idx[tid >> 5] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            for (uint32_t w = 1u; w < kQw4TpThreads / 32u; ++w) {
                if (qw4tp_better(s_val[w], s_idx[w], bv, bi)) {
                    bv = s_val[w];
                    bi = s_idx[w];
                }
            }
        }
    } else if (p.ids != nullptr && tid == 0u) {
        const int32_t id = p.ids[r];
        if (id >= 0 && uint32_t(id) < p.vocab_local) {
            bi = uint32_t(id);
            bv = __float_as_uint(p.vals[r]);
        }
    }
    if (tid == 0u) {
        const bool has = bi != kQw4TpNoId && bi < p.vocab_local;
        p.packed[2u * uint64_t(r)]      = has ? bv : kQw4TpQNaN;
        p.packed[2u * uint64_t(r) + 1u] = has ? bi + p.vocab_offset : kQw4TpNoId;
    }
}

// One thread per row; ranks merged in ascending order (rank q's ids all exceed rank q - 1's).
__launch_bounds__(256)
__global__ void qw4_tp_vocab_top1_reduce_exact(const Qw4TpTop1ReduceParams p) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.rows) {
        return;
    }
    uint32_t bv = p.gathered[2u * uint64_t(r)];
    uint32_t bi = p.gathered[2u * uint64_t(r) + 1u];
    for (uint32_t q = 1u; q < p.tp_size; ++q) {
        const uint64_t o = (uint64_t(q) * p.rows + r) * 2u;
        const uint32_t v = p.gathered[o];
        const uint32_t i = p.gathered[o + 1u];
        if (qw4tp_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    p.out_ids[r] = bi == kQw4TpNoId ? -1 : int32_t(bi);
    if (p.out_vals != nullptr) {
        p.out_vals[r] = bv;
    }
    if (p.out_packed != nullptr) {
        p.out_packed[2u * uint64_t(r)]      = bv;
        p.out_packed[2u * uint64_t(r) + 1u] = bi;
    }
}

// ---- v24 vocab-parallel NVFP4 draft head top-2 ------------------------------------------------------------------
// Canonical HeadScreen value bits (NaN -> -inf, -0 -> +0): the order-key round trip, integer-only.
__device__ __forceinline__ uint32_t qw4tp_canon_bits(uint32_t bits) {
    return __float_as_uint(qw4_hs_key_to_float(qw4_hs_order_key(__uint_as_float(bits))));
}

// Subnormal -> sign-preserving zero (integer-only).
__device__ __forceinline__ float qw4tp_flush_subnormal(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x7F800000u) == 0u ? __uint_as_float(u & 0x80000000u) : f;
}

// Bitwise `sub.ftz.f32` (the TP = 1 draft margin is compiled in qw4_head_screen.cu under --use_fast_math): operands
// and result flushed to sign-preserving zero when subnormal around an IEEE-RN subtraction. A subnormal difference of
// two non-subnormal floats is exact (Sterbenz range), so flushing after rounding equals the hardware's flush.
__device__ __forceinline__ float qw4tp_sub_ftz(float a, float b) {
    const float d = qw4tp_flush_subnormal(a) - qw4tp_flush_subnormal(b);  // IEEE-RN (this TU: --ftz=false)
    return qw4tp_flush_subnormal(d);
}

// Grid 1 x 32 (thread 0 works): local record -> wire record (global id, canonical values, sanitised flags).
__launch_bounds__(32)
__global__ void qw4_tp_draft_top2_pack_exact(const Qw4TpDraftPackParams p) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    uint32_t v1 = kQw4TpNegInf, id1 = kQw4TpNoId, v2 = kQw4TpNegInf, flags = 0u;
    if (p.local != nullptr) {
        const uint32_t lf  = p.local[3];
        const uint32_t lid = p.local[1];
        if ((lf & kQw4DraftTop2HasTop1) != 0u && lid < p.vocab_local) {
            v1    = qw4tp_canon_bits(p.local[0]);
            id1   = lid + p.vocab_offset;
            flags = kQw4DraftTop2HasTop1;
            if ((lf & kQw4DraftTop2HasRunnerUp) != 0u) {
                v2 = qw4tp_canon_bits(p.local[2]);
                flags |= kQw4DraftTop2HasRunnerUp;
            }
        }
    }
    p.packed[0] = v1;
    p.packed[1] = id1;
    p.packed[2] = v2;
    p.packed[3] = flags;
}

// Grid 1 x 32 (thread 0 works): rank-major wire records -> the TP = 1 draft token / margin / global record.
// Winner: largest qw4_hs_pack(v1, global id) key (canonical value, then lowest id) == the TP = 1 top-1 key. Runner-up:
// the largest order key among the winner's v2 and every other rank's v1 == the TP = 1 distinct-row runner-up value
// (the per-rank scans are disjoint and partition the TP = 1 scan set).
__launch_bounds__(32)
__global__ void qw4_tp_draft_top2_reduce_exact(const Qw4TpDraftReduceParams p) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    unsigned long long best = 0ull;  // key 0 => none (every real key has a non-zero ~id low word)
    uint32_t           win  = kQw4TpNoId;
    for (uint32_t q = 0u; q < p.tp_size; ++q) {
        const uint32_t* r = p.gathered + uint64_t(q) * kQw4TpDraftWords;
        if ((r[3] & kQw4DraftTop2HasTop1) == 0u) {
            continue;
        }
        const unsigned long long k = qw4_hs_pack(__uint_as_float(r[0]), r[1]);
        if (k > best) {
            best = k;
            win  = q;
        }
    }
    bool     has_ru = false;
    uint32_t ru_key = 0u;
    for (uint32_t q = 0u; q < p.tp_size; ++q) {
        const uint32_t* r    = p.gathered + uint64_t(q) * kQw4TpDraftWords;
        const bool      mine = q == win;
        const bool      has  = (r[3] & (mine ? kQw4DraftTop2HasRunnerUp : kQw4DraftTop2HasTop1)) != 0u;
        if (!has) {
            continue;
        }
        const uint32_t k = qw4_hs_order_key(__uint_as_float(mine ? r[2] : r[0]));
        if (!has_ru || k > ru_key) {
            ru_key = k;
            has_ru = true;
        }
    }
    const bool     has1 = win != kQw4TpNoId;
    const float    v1   = has1 ? qw4_hs_unpack_logit(best) : __uint_as_float(kQw4TpNegInf);
    const uint32_t id1  = has1 ? qw4_hs_unpack_row(best) : kQw4TpNoId;
    const float    vru  = has_ru ? qw4_hs_key_to_float(ru_key) : __uint_as_float(kQw4TpNegInf);
    *p.out_token = has1 ? int32_t(id1) : 0;
    if (p.out_margin != nullptr) {
        *p.out_margin = has_ru ? __float_as_uint(qw4tp_sub_ftz(v1, vru)) : kQw4TpPosInf;
    }
    if (p.out_top2 != nullptr) {
        p.out_top2[0] = __float_as_uint(v1);
        p.out_top2[1] = id1;
        p.out_top2[2] = __float_as_uint(vru);
        p.out_top2[3] = (has1 ? kQw4DraftTop2HasTop1 : 0u) | (has_ru ? kQw4DraftTop2HasRunnerUp : 0u);
    }
}

} // namespace stator::qwen4::detail

// =================================================================================================================
// Host launchers
// =================================================================================================================
namespace stator::qwen4::tp {

namespace {

using detail::kQw4TpMaxBoxes;
using detail::kQw4TpThreads;
using detail::Qw4TpBox;
using detail::Qw4TpBoxSet;

using BoxKernel = void (*)(Qw4TpBoxSet);

Status bad(const std::string& msg) { return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: " + msg); }

Status cuda_fail(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string("qwen4 tp: ") + what + ": " + cudaGetErrorString(e));
}

cudaStream_t raw(CudaStream& s) noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }

bool has(const BufferView& v, uint64_t bytes) noexcept { return bytes == 0 || (v.valid() && v.size >= bytes); }

uint32_t pick_vec(const Qw4TpBox& b) noexcept {
    const uint64_t sa = reinterpret_cast<uintptr_t>(b.src);
    const uint64_t da = reinterpret_cast<uintptr_t>(b.dst);
    for (uint32_t v = 16u; v > 1u; v >>= 1) {
        if ((sa % v) == 0 && (da % v) == 0 && (b.src_batch_stride % v) == 0 && (b.src_pitch % v) == 0 &&
            (b.dst_batch_stride % v) == 0 && (b.dst_pitch % v) == 0 && (b.width % v) == 0) {
            return v;
        }
    }
    return 1u;
}

uint32_t pick_tpr(uint64_t n_vec) noexcept {
    uint32_t t = 1u;
    while (t < kQw4TpThreads && uint64_t(t) < n_vec) {
        t <<= 1;
    }
    return t;
}

// Validates `a` (bounds within the src geometry, src / dst view extents) and appends its box to `set` unless empty.
Status add_box(Qw4TpBoxSet* set, const CopyBoxArgs& a, const char* what) {
    const uint64_t dst_pitch = a.dst_pitch == 0 ? a.col_bytes : a.dst_pitch;
    if (uint64_t(a.row_offset) + a.row_count > a.src_rows) {
        return bad(std::string(what) + ": row range [" + std::to_string(a.row_offset) + ", +" +
                   std::to_string(a.row_count) + ") exceeds " + std::to_string(a.src_rows) + " rows");
    }
    if (a.col_byte_offset + a.col_bytes > a.src_pitch) {
        return bad(std::string(what) + ": column bytes exceed the source pitch");
    }
    if (dst_pitch < a.col_bytes) {
        return bad(std::string(what) + ": destination pitch smaller than the row width");
    }
    if (a.batch == 0 || a.row_count == 0 || a.col_bytes == 0) {
        return Status::Ok();  // nothing to copy
    }
    const uint64_t src_bs   = uint64_t(a.src_rows) * a.src_pitch;
    const uint64_t src_need = uint64_t(a.batch - 1u) * src_bs + uint64_t(a.row_offset + a.row_count - 1u) * a.src_pitch +
                              a.col_byte_offset + a.col_bytes;
    const uint64_t dst_rows = uint64_t(a.batch) * a.row_count;
    const uint64_t dst_need = (dst_rows - 1u) * dst_pitch + a.col_bytes;
    if (!has(a.src, src_need)) {
        return bad(std::string(what) + ": source view too small (" + std::to_string(a.src.size) + " < " +
                   std::to_string(src_need) + ")");
    }
    if (!has(a.dst, dst_need)) {
        return bad(std::string(what) + ": destination view too small (" + std::to_string(a.dst.size) + " < " +
                   std::to_string(dst_need) + ")");
    }
    if (set->n >= kQw4TpMaxBoxes) {
        return bad(std::string(what) + ": too many boxes in one launch");
    }
    Qw4TpBox b{};
    b.src              = a.src.dev_ptr<const uint8_t>() + uint64_t(a.row_offset) * a.src_pitch + a.col_byte_offset;
    b.dst              = a.dst.dev_ptr<uint8_t>();
    b.src_batch_stride = src_bs;
    b.src_pitch        = a.src_pitch;
    b.dst_batch_stride = uint64_t(a.row_count) * dst_pitch;
    b.dst_pitch        = dst_pitch;
    b.width            = a.col_bytes;
    b.batch            = a.batch;
    b.rows             = a.row_count;
    b.vec              = pick_vec(b);
    b.tpr              = pick_tpr(b.width / b.vec);
    set->box[set->n++] = b;
    return Status::Ok();
}

Status launch_set(CudaStream& s, BoxKernel kernel, const Qw4TpBoxSet& set, const char* what) {
    if (set.n == 0) {
        return Status::Ok();
    }
    uint64_t blocks = 1;
    for (uint32_t i = 0; i < set.n; ++i) {
        const uint64_t rpb  = kQw4TpThreads / set.box[i].tpr;
        const uint64_t rows = uint64_t(set.box[i].batch) * set.box[i].rows;
        const uint64_t need = (rows + rpb - 1u) / rpb;
        blocks              = need > blocks ? need : blocks;
    }
    const uint32_t grid_x = static_cast<uint32_t>(blocks < 65536u ? blocks : 65536u);
    kernel<<<dim3(grid_x, set.n), dim3(kQw4TpThreads), 0, raw(s)>>>(set);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, what);
}

#define QW4TP_TRY(expr)              \
    do {                             \
        const Status _st = (expr);   \
        if (!_st.ok()) {             \
            return _st;              \
        }                            \
    } while (0)

CopyBoxArgs rows_box(const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n, uint64_t row_bytes,
                     TpRange rows) {
    CopyBoxArgs a;
    a.src             = src;
    a.dst             = dst;
    a.batch           = batch;
    a.src_rows        = n;
    a.src_pitch       = row_bytes;
    a.row_offset      = rows.offset;
    a.row_count       = rows.count;
    a.col_byte_offset = 0;
    a.col_bytes       = row_bytes;
    a.dst_pitch       = row_bytes;
    return a;
}

CopyBoxArgs cols_box(const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n, uint64_t row_bytes,
                     uint64_t col_byte_offset, uint64_t col_bytes) {
    CopyBoxArgs a;
    a.src             = src;
    a.dst             = dst;
    a.batch           = batch;
    a.src_rows        = n;
    a.src_pitch       = row_bytes;
    a.row_offset      = 0;
    a.row_count       = n;
    a.col_byte_offset = col_byte_offset;
    a.col_bytes       = col_bytes;
    a.dst_pitch       = col_bytes;
    return a;
}

Status check_range(TpRange r, uint32_t extent, const char* what) {
    if (uint64_t(r.offset) + r.count > extent) {
        return bad(std::string(what) + ": range [" + std::to_string(r.offset) + ", +" + std::to_string(r.count) +
                   ") exceeds " + std::to_string(extent));
    }
    return Status::Ok();
}

} // namespace

Status copy_box(CudaStream& s, const CopyBoxArgs& a) {
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set, a, "copy_box"));
    return launch_set(s, detail::qw4_tp_copy_box_exact, set, "qw4_tp_copy_box_exact");
}

Status slice_bf16_rows(CudaStream& s, const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n,
                       uint32_t k, TpRange rows) {
    QW4TP_TRY(check_range(rows, n, "slice_bf16_rows"));
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set, rows_box(src, dst, batch, n, uint64_t(k) * 2u, rows), "slice_bf16_rows"));
    return launch_set(s, detail::qw4_tp_slice_bf16_rows_exact, set, "qw4_tp_slice_bf16_rows_exact");
}

Status slice_bf16_cols(CudaStream& s, const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n,
                       uint32_t k, TpRange cols) {
    QW4TP_TRY(check_range(cols, k, "slice_bf16_cols"));
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set,
                      cols_box(src, dst, batch, n, uint64_t(k) * 2u, uint64_t(cols.offset) * 2u, uint64_t(cols.count) * 2u),
                      "slice_bf16_cols"));
    return launch_set(s, detail::qw4_tp_slice_bf16_cols_exact, set, "qw4_tp_slice_bf16_cols_exact");
}

Status slice_f32_box(CudaStream& s, const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n,
                     uint32_t k, TpRange rows, TpRange cols) {
    QW4TP_TRY(check_range(rows, n, "slice_f32_box rows"));
    QW4TP_TRY(check_range(cols, k, "slice_f32_box cols"));
    CopyBoxArgs a;
    a.src             = src;
    a.dst             = dst;
    a.batch           = batch;
    a.src_rows        = n;
    a.src_pitch       = uint64_t(k) * 4u;
    a.row_offset      = rows.offset;
    a.row_count       = rows.count;
    a.col_byte_offset = uint64_t(cols.offset) * 4u;
    a.col_bytes       = uint64_t(cols.count) * 4u;
    a.dst_pitch       = a.col_bytes;
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set, a, "slice_f32_box"));
    return launch_set(s, detail::qw4_tp_copy_box_exact, set, "qw4_tp_copy_box_exact");
}

Status slice_fp8_rows(CudaStream& s, const Fp8SliceArgs& a) {
    QW4TP_TRY(check_range(a.range, a.n, "slice_fp8_rows"));
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set, rows_box(a.w_src, a.w_dst, a.batch, a.n, a.k, a.range), "slice_fp8_rows data"));
    if (a.scale == Fp8ScaleMode::PerRow) {
        QW4TP_TRY(add_box(&set, rows_box(a.s_src, a.s_dst, a.batch, a.n, 4u, a.range), "slice_fp8_rows row_scale"));
    } else if (a.scale == Fp8ScaleMode::Block128) {
        if ((a.n % kTpFp8Block) != 0 || (a.k % kTpFp8Block) != 0 || (a.range.offset % kTpFp8Block) != 0 ||
            (a.range.count % kTpFp8Block) != 0) {
            return bad("slice_fp8_rows: FP8_Block128 needs n, k, row offset and row count multiples of 128");
        }
        const TpRange br{a.range.offset / kTpFp8Block, a.range.count / kTpFp8Block};
        QW4TP_TRY(add_box(&set, rows_box(a.s_src, a.s_dst, a.batch, a.n / kTpFp8Block,
                                         uint64_t(a.k / kTpFp8Block) * 4u, br),
                          "slice_fp8_rows block128 scales"));
    }
    return launch_set(s, detail::qw4_tp_slice_fp8_rows_exact, set, "qw4_tp_slice_fp8_rows_exact");
}

Status slice_fp8_cols(CudaStream& s, const Fp8SliceArgs& a) {
    QW4TP_TRY(check_range(a.range, a.k, "slice_fp8_cols"));
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set, cols_box(a.w_src, a.w_dst, a.batch, a.n, a.k, a.range.offset, a.range.count),
                      "slice_fp8_cols data"));
    if (a.scale == Fp8ScaleMode::PerRow) {
        // Per-output-row scales are unaffected by a K split: copy [batch, n] whole.
        const uint64_t bytes = uint64_t(a.batch) * a.n * 4u;
        QW4TP_TRY(add_box(&set, cols_box(a.s_src, a.s_dst, 1u, 1u, bytes, 0u, bytes), "slice_fp8_cols row_scale"));
    } else if (a.scale == Fp8ScaleMode::Block128) {
        if ((a.n % kTpFp8Block) != 0 || (a.k % kTpFp8Block) != 0 || (a.range.offset % kTpFp8Block) != 0 ||
            (a.range.count % kTpFp8Block) != 0) {
            return bad("slice_fp8_cols: FP8_Block128 needs n, k, column offset and column count multiples of 128");
        }
        const uint64_t pitch = uint64_t(a.k / kTpFp8Block) * 4u;
        QW4TP_TRY(add_box(&set, cols_box(a.s_src, a.s_dst, a.batch, a.n / kTpFp8Block, pitch,
                                         uint64_t(a.range.offset / kTpFp8Block) * 4u,
                                         uint64_t(a.range.count / kTpFp8Block) * 4u),
                          "slice_fp8_cols block128 scales"));
    }
    return launch_set(s, detail::qw4_tp_slice_fp8_cols_exact, set, "qw4_tp_slice_fp8_cols_exact");
}

Status slice_nvfp4_rows(CudaStream& s, const Nvfp4SliceArgs& a) {
    if ((a.k % kTpNvfp4Group) != 0) {
        return bad("slice_nvfp4_rows: k % 16 != 0");
    }
    QW4TP_TRY(check_range(a.range, a.n, "slice_nvfp4_rows"));
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set, rows_box(a.w_src, a.w_dst, a.batch, a.n, a.k / 2u, a.range), "slice_nvfp4_rows data"));
    QW4TP_TRY(add_box(&set, rows_box(a.sb_src, a.sb_dst, a.batch, a.n, a.k / kTpNvfp4Group, a.range),
                      "slice_nvfp4_rows block scales"));
    return launch_set(s, detail::qw4_tp_slice_nvfp4_rows_exact, set, "qw4_tp_slice_nvfp4_rows_exact");
}

Status slice_nvfp4_cols(CudaStream& s, const Nvfp4SliceArgs& a) {
    if ((a.k % kTpNvfp4Group) != 0) {
        return bad("slice_nvfp4_cols: k % 16 != 0");
    }
    if ((a.range.offset % kTpNvfp4Group) != 0 || (a.range.count % kTpNvfp4Group) != 0) {
        return bad("slice_nvfp4_cols: column offset / count must be multiples of 16 (one E4M3 block scale)");
    }
    QW4TP_TRY(check_range(a.range, a.k, "slice_nvfp4_cols"));
    Qw4TpBoxSet set{};
    QW4TP_TRY(add_box(&set, cols_box(a.w_src, a.w_dst, a.batch, a.n, a.k / 2u, a.range.offset / 2u, a.range.count / 2u),
                      "slice_nvfp4_cols data"));
    QW4TP_TRY(add_box(&set,
                      cols_box(a.sb_src, a.sb_dst, a.batch, a.n, a.k / kTpNvfp4Group, a.range.offset / kTpNvfp4Group,
                               a.range.count / kTpNvfp4Group),
                      "slice_nvfp4_cols block scales"));
    return launch_set(s, detail::qw4_tp_slice_nvfp4_cols_exact, set, "qw4_tp_slice_nvfp4_cols_exact");
}

Status slice_gdn_qkv(CudaStream& s, const GdnQkvSliceArgs& a) {
    if (a.tp_size == 0 || a.tp_size > kTpMaxSize || a.tp_rank >= a.tp_size) {
        return bad("slice_gdn_qkv: invalid tp_size / tp_rank");
    }
    if (a.hk == 0 || a.hv == 0 || a.dk == 0 || a.dv == 0 || (a.hk % a.tp_size) != 0 || (a.hv % a.tp_size) != 0) {
        return bad("slice_gdn_qkv: hk / hv must be non-zero multiples of tp_size");
    }
    if (a.row_bytes == 0) {
        return bad("slice_gdn_qkv: row_bytes == 0");
    }
    const uint32_t hk_l   = a.hk / a.tp_size;
    const uint32_t hv_l   = a.hv / a.tp_size;
    const uint32_t c_full = 2u * a.hk * a.dk + a.hv * a.dv;
    const uint32_t c_loc  = 2u * hk_l * a.dk + hv_l * a.dv;
    if (!has(a.dst, uint64_t(c_loc) * a.row_bytes)) {
        return bad("slice_gdn_qkv: destination view too small");
    }
    const TpRange  src_seg[3] = {{a.tp_rank * hk_l * a.dk, hk_l * a.dk},
                                 {a.hk * a.dk + a.tp_rank * hk_l * a.dk, hk_l * a.dk},
                                 {2u * a.hk * a.dk + a.tp_rank * hv_l * a.dv, hv_l * a.dv}};
    const uint32_t dst_row[3] = {0u, hk_l * a.dk, 2u * hk_l * a.dk};
    Qw4TpBoxSet    set{};
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t   off = uint64_t(dst_row[i]) * a.row_bytes;
        const BufferView dst = a.dst.slice(off, a.dst.size - off);
        QW4TP_TRY(add_box(&set, rows_box(a.src, dst, 1u, c_full, a.row_bytes, src_seg[i]), "slice_gdn_qkv"));
    }
    return launch_set(s, detail::qw4_tp_slice_gdn_qkv_exact, set, "qw4_tp_slice_gdn_qkv_exact");
}

Status vocab_top1_pack(CudaStream& s, const VocabTop1PackArgs& a) {
    if (a.rows == 0) {
        return bad("vocab_top1_pack: rows == 0");
    }
    if (!has(a.packed, uint64_t(a.rows) * 8u)) {
        return bad("vocab_top1_pack: packed view too small");
    }
    detail::Qw4TpTop1PackParams p{};
    p.packed       = a.packed.dev_ptr<uint32_t>();
    p.rows         = a.rows;
    p.vocab_local  = a.vocab_local;
    p.vocab_offset = a.vocab_offset;
    p.stride       = a.logit_stride == 0 ? a.vocab_local : a.logit_stride;
    if (a.vocab_local > 0) {
        if (a.local_logits.valid()) {
            if (p.stride < a.vocab_local) {
                return bad("vocab_top1_pack: logit_stride < vocab_local");
            }
            if (!has(a.local_logits, (uint64_t(a.rows - 1u) * p.stride + a.vocab_local) * 4u)) {
                return bad("vocab_top1_pack: local_logits view too small");
            }
            p.logits = a.local_logits.dev_ptr<const float>();
        } else {
            if (!has(a.local_ids, uint64_t(a.rows) * 4u) || !has(a.local_vals, uint64_t(a.rows) * 4u)) {
                return bad("vocab_top1_pack: local_ids / local_vals views too small (or missing)");
            }
            p.ids  = a.local_ids.dev_ptr<const int32_t>();
            p.vals = a.local_vals.dev_ptr<const float>();
        }
    }
    detail::qw4_tp_vocab_top1_pack_exact<<<dim3(a.rows), dim3(kQw4TpThreads), 0, raw(s)>>>(p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_tp_vocab_top1_pack_exact");
}

Status vocab_top1_reduce(CudaStream& s, const VocabTop1ReduceArgs& a) {
    if (a.rows == 0 || a.tp_size == 0 || a.tp_size > kTpMaxSize) {
        return bad("vocab_top1_reduce: rows == 0 or tp_size not in {1, 2}");
    }
    if (!has(a.gathered, uint64_t(a.tp_size) * a.rows * 8u) || !has(a.out_ids, uint64_t(a.rows) * 4u)) {
        return bad("vocab_top1_reduce: gathered / out_ids view too small");
    }
    if ((a.out_vals.valid() && a.out_vals.size < uint64_t(a.rows) * 4u) ||
        (a.out_packed.valid() && a.out_packed.size < uint64_t(a.rows) * 8u)) {
        return bad("vocab_top1_reduce: out_vals / out_packed view too small");
    }
    detail::Qw4TpTop1ReduceParams p{};
    p.gathered   = a.gathered.dev_ptr<const uint32_t>();
    p.out_ids    = a.out_ids.dev_ptr<int32_t>();
    p.out_vals   = a.out_vals.valid() ? a.out_vals.dev_ptr<uint32_t>() : nullptr;
    p.out_packed = a.out_packed.valid() ? a.out_packed.dev_ptr<uint32_t>() : nullptr;
    p.rows       = a.rows;
    p.tp_size    = a.tp_size;
    const uint32_t blocks = (a.rows + kQw4TpThreads - 1u) / kQw4TpThreads;
    detail::qw4_tp_vocab_top1_reduce_exact<<<dim3(blocks), dim3(kQw4TpThreads), 0, raw(s)>>>(p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_tp_vocab_top1_reduce_exact");
}

Status vocab_merge(CudaStream& s, const VocabMergeArgs& a) {
    if (a.rows == 0 || a.vocab == 0 || a.tp_size == 0 || a.tp_size > kTpMaxSize) {
        return bad("vocab_merge: rows / vocab == 0 or tp_size not in {1, 2}");
    }
    if (a.elem_bytes != 2u && a.elem_bytes != 4u) {
        return bad("vocab_merge: elem_bytes must be 2 or 4");
    }
    const uint32_t full_stride = a.full_stride == 0 ? a.vocab : a.full_stride;
    if (full_stride < a.vocab || a.v0_pitch < tp_vocab_split(a.vocab, a.tp_size)) {
        return bad("vocab_merge: full_stride < vocab or v0_pitch < V0");
    }
    const uint64_t eb = a.elem_bytes;
    if (!has(a.full, (uint64_t(a.rows - 1u) * full_stride + a.vocab) * eb)) {
        return bad("vocab_merge: full view too small");
    }
    Qw4TpBoxSet set{};
    for (uint32_t q = 0; q < a.tp_size; ++q) {
        const TpRange vr = tp_vocab_range(a.vocab, a.tp_size, q);
        if (vr.count == 0) {
            continue;
        }
        const uint64_t off = uint64_t(vr.offset) * eb;
        CopyBoxArgs    b;
        b.src             = a.gathered;
        b.dst             = a.full.slice(off, a.full.size - off);
        b.batch           = 1u;
        b.src_rows        = a.tp_size * a.rows;
        b.src_pitch       = uint64_t(a.v0_pitch) * eb;
        b.row_offset      = q * a.rows;
        b.row_count       = a.rows;
        b.col_byte_offset = 0;
        b.col_bytes       = uint64_t(vr.count) * eb;
        b.dst_pitch       = uint64_t(full_stride) * eb;
        QW4TP_TRY(add_box(&set, b, "vocab_merge"));
    }
    return launch_set(s, detail::qw4_tp_vocab_merge_exact, set, "qw4_tp_vocab_merge_exact");
}

Status draft_top2_pack(CudaStream& s, const DraftTop2PackArgs& a) {
    if (!has(a.packed, kTpDraftTop2Bytes) || (a.packed.dev_addr % 4u) != 0u) {
        return bad("draft_top2_pack: packed view too small / not 4-byte aligned");
    }
    detail::Qw4TpDraftPackParams p{};
    p.packed       = a.packed.dev_ptr<uint32_t>();
    p.vocab_local  = a.vocab_local;
    p.vocab_offset = a.vocab_offset;
    if (a.local_top2.valid() && a.vocab_local > 0u) {
        if (a.local_top2.size < kTpDraftTop2Bytes || (a.local_top2.dev_addr % 4u) != 0u) {
            return bad("draft_top2_pack: local_top2 view too small / not 4-byte aligned");
        }
        p.local = a.local_top2.dev_ptr<const uint32_t>();
    }
    detail::qw4_tp_draft_top2_pack_exact<<<dim3(1), dim3(32), 0, raw(s)>>>(p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_tp_draft_top2_pack_exact");
}

Status draft_top2_reduce(CudaStream& s, const DraftTop2ReduceArgs& a) {
    if (a.tp_size == 0 || a.tp_size > kTpMaxSize) {
        return bad("draft_top2_reduce: tp_size not in {1, 2}");
    }
    if (!has(a.gathered, tp_draft_top2_gathered_bytes(a.tp_size)) || (a.gathered.dev_addr % 4u) != 0u) {
        return bad("draft_top2_reduce: gathered view too small / not 4-byte aligned");
    }
    if (!has(a.out_token, 4u) || (a.out_token.dev_addr % 4u) != 0u) {
        return bad("draft_top2_reduce: out_token view too small / not 4-byte aligned");
    }
    if (a.out_margin.valid() && (a.out_margin.size < 4u || (a.out_margin.dev_addr % 4u) != 0u)) {
        return bad("draft_top2_reduce: out_margin view too small / not 4-byte aligned");
    }
    if (a.out_top2.valid() && (a.out_top2.size < kTpDraftTop2Bytes || (a.out_top2.dev_addr % 4u) != 0u)) {
        return bad("draft_top2_reduce: out_top2 view too small / not 4-byte aligned");
    }
    detail::Qw4TpDraftReduceParams p{};
    p.gathered   = a.gathered.dev_ptr<const uint32_t>();
    p.out_token  = a.out_token.dev_ptr<int32_t>();
    p.out_margin = a.out_margin.valid() ? a.out_margin.dev_ptr<uint32_t>() : nullptr;
    p.out_top2   = a.out_top2.valid() ? a.out_top2.dev_ptr<uint32_t>() : nullptr;
    p.tp_size    = a.tp_size;
    detail::qw4_tp_draft_top2_reduce_exact<<<dim3(1), dim3(32), 0, raw(s)>>>(p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_tp_draft_top2_reduce_exact");
}

Status stream_synchronize(CUstream_st* stream) {
    const cudaError_t e = cudaStreamSynchronize(stream);
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "cudaStreamSynchronize");
}

#undef QW4TP_TRY

} // namespace stator::qwen4::tp
