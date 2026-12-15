// src/cuda/collective_roce_exact.cu — IEEE-strict `st_roce_*` GPU-doorbell collective kernels for RoceCollective
// (`--ftz=false --prec-div=true --prec-sqrt=true`; the only arithmetic is `__fadd_rn` + `__float2bfloat16_rn`).
//
// One launch = one collective of arbitrary `count` (0 is never launched; counts above the slot capacity are chunked
// INSIDE the kernel), single CTA of kRoceThreads threads. Per chunk c (seq = dev_seq_at_entry + c + 1, slot = seq & 1):
//   1. stage   : all threads copy the local slice into stage_send[slot] (st.relaxed.sys: v4.u32 when 16 B aligned,
//                element tail / fallback otherwise), every thread fence.acq_rel.sys, __syncthreads().
//   2. ring    : thread 0 writes cmd_* (relaxed.sys), __threadfence_system(), st.release.sys req_seq = seq.
//   3. wait    : thread 0 spins ld.acquire.sys ack_seq >= seq; every 256 polls it checks abort_flag / shutdown and the
//                timeout (elapsed accumulated from forward %globaltimer steps only -> a non-monotonic timer re-sync
//                can never fake a timeout; timeout -> sticky fault_flag + fault_code + fault_seq, kernel exits without
//                touching dst). Success: dev_seq = seq, fence.sys, __syncthreads() publishes the verdict, then EVERY
//                thread executes fence.acq_rel.sys before reading stage_recv.
//   4. combine : all threads read the peer slice from stage_recv[slot] with ld.relaxed.sys (system-coherent; the slot
//                address repeats every 2 seqs) and the local slice from src, then
//                  sum   : acc = __fadd_rn(v0, v1) with v0 = rank 0's element, v1 = rank 1's element on BOTH ranks
//                          (identical operands in identical order -> bit-identical results, NaN payloads included);
//                          BF16 widens exactly (bits << 16) and rounds back with __float2bfloat16_rn.
//                  gather: dst[rank * count + i] = local[i], dst[peer * count + i] = peer[i].
//                Each element is read and written by the same thread, so dst == src (in place) is safe. The chunk
//                ends with fence.acq_rel.sys + __syncthreads() before chunk c + 1 is staged.
// No grid barrier, no device allocation, no host sync: the kernel is CUDA-graph capturable and every replay advances
// dev_seq (a captured exec replays 1000s of times without re-capture). No tcgen05 / TMEM, no local arrays.

#include "cuda/collective_roce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <type_traits>

namespace stator::roce {

namespace {

constexpr uint32_t kRoceThreads   = 512;
constexpr uint32_t kRoceSpinCheck = 255;    // check flags / timer every 256 polls
constexpr uint32_t kRoceSpinHot   = 4096;   // polls before backing off with __nanosleep
constexpr uint64_t kRoceTimerStepCapNs = 10ULL * 1000ULL * 1000ULL;  // max credited %globaltimer step per check

// ---- System-scope memory operations on mapped host memory (sm_70+) ------------------------------------------------
__device__ __forceinline__ uint64_t st_roce_ld_acquire_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t st_roce_ld_relaxed_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t st_roce_ld_relaxed_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_roce_st_release_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_relaxed_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_relaxed_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t st_roce_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void st_roce_fence_acq_rel_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }

// Staging payload accessors: strong (relaxed) .sys-scope loads / stores on the mapped host slots. The CPU proxy (and,
// on the IB path, the NIC) reads stage_send / writes stage_recv, so every payload access is coherent at system scope
// (no .gpu-scope cache-operator loads / stores such as ld.global.cv / st.global.cg on this memory).
__device__ __forceinline__ uint16_t st_roce_ld_sys(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.relaxed.sys.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t st_roce_ld_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 st_roce_ld_sys(const uint4* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_roce_st_sys(uint16_t* p, uint16_t v) {
    asm volatile("st.relaxed.sys.global.u16 [%0], %1;" : : "l"(p), "h"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_sys(uint4* p, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

// ---- Element helpers --------------------------------------------------------------------------------------------
// Rank-0-first BF16 pair sum: lo/hi halves of a 32-bit word hold two BF16 elements.
__device__ __forceinline__ uint32_t st_roce_bf16x2_sum(uint32_t r0, uint32_t r1) {
    const float a_lo = __uint_as_float(r0 << 16);
    const float a_hi = __uint_as_float(r0 & 0xFFFF0000u);
    const float b_lo = __uint_as_float(r1 << 16);
    const float b_hi = __uint_as_float(r1 & 0xFFFF0000u);
    const uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a_lo, b_lo))));
    const uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a_hi, b_hi))));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t st_roce_f32_sum(uint32_t r0, uint32_t r1) {
    return __float_as_uint(__fadd_rn(__uint_as_float(r0), __uint_as_float(r1)));
}

template <uint32_t kOp>
__device__ __forceinline__ uint32_t st_roce_sum_word(uint32_t local, uint32_t peer, bool rank0) {
    const uint32_t r0 = rank0 ? local : peer;  // operand order fixed to (rank 0, rank 1) on both ranks
    const uint32_t r1 = rank0 ? peer : local;
    if constexpr (kOp == kRoceOpSumF32) {
        return st_roce_f32_sum(r0, r1);
    } else {
        return st_roce_bf16x2_sum(r0, r1);
    }
}

template <uint32_t kOp>
__device__ __forceinline__ uint4 st_roce_sum_vec(uint4 local, uint4 peer, bool rank0) {
    uint4 out;
    out.x = st_roce_sum_word<kOp>(local.x, peer.x, rank0);
    out.y = st_roce_sum_word<kOp>(local.y, peer.y, rank0);
    out.z = st_roce_sum_word<kOp>(local.z, peer.z, rank0);
    out.w = st_roce_sum_word<kOp>(local.w, peer.w, rank0);
    return out;
}

// Scalar element sum (T = uint16_t BF16 bits or uint32_t F32 bits).
template <uint32_t kOp, class T>
__device__ __forceinline__ T st_roce_sum_elem(T local, T peer, bool rank0) {
    const T r0 = rank0 ? local : peer;
    const T r1 = rank0 ? peer : local;
    if constexpr (kOp == kRoceOpSumF32) {
        return static_cast<T>(st_roce_f32_sum(static_cast<uint32_t>(r0), static_cast<uint32_t>(r1)));
    } else {
        const float a = __uint_as_float(static_cast<uint32_t>(r0) << 16);
        const float b = __uint_as_float(static_cast<uint32_t>(r1) << 16);
        return static_cast<T>(__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a, b))));
    }
}

__device__ __forceinline__ bool st_roce_aligned16(const void* a, const void* b) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0u;
}

__device__ __forceinline__ bool st_roce_aligned16(const void* a, const void* b, const void* c) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(c)) &
            15u) == 0u;
}

// Stage: src (device / any global memory) -> stage_send slot (mapped host memory, st.relaxed.sys).
template <class T>
__device__ __forceinline__ void st_roce_stage(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                                              uint64_t nbytes, uint32_t tid) {
    uint64_t done = 0;
    if (st_roce_aligned16(dst, src)) {
        const uint64_t nv = nbytes >> 4;
        const uint4*   s  = reinterpret_cast<const uint4*>(src);
        uint4*         d  = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < nv; i += kRoceThreads) st_roce_st_sys(d + i, s[i]);
        done = nv << 4;
    }
    const T*       s  = reinterpret_cast<const T*>(src + done);
    T*             d  = reinterpret_cast<T*>(dst + done);
    const uint64_t ne = (nbytes - done) / sizeof(T);
    for (uint64_t i = tid; i < ne; i += kRoceThreads) st_roce_st_sys(d + i, s[i]);
}

// Copy with the source read through ld.relaxed.sys (peer staging) or plain loads (local input). dst / src may be
// identical (in-place gather): every element is read and written by the same thread.
template <class T, bool kPeer>
__device__ __forceinline__ void st_roce_copy_out(uint8_t* dst, const uint8_t* src, uint64_t nbytes, uint32_t tid) {
    uint64_t done = 0;
    if (st_roce_aligned16(dst, src)) {
        const uint64_t nv = nbytes >> 4;
        const uint4*   s  = reinterpret_cast<const uint4*>(src);
        uint4*         d  = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < nv; i += kRoceThreads) {
            if constexpr (kPeer) {
                d[i] = st_roce_ld_sys(s + i);
            } else {
                d[i] = s[i];
            }
        }
        done = nv << 4;
    }
    const T*       s  = reinterpret_cast<const T*>(src + done);
    T*             d  = reinterpret_cast<T*>(dst + done);
    const uint64_t ne = (nbytes - done) / sizeof(T);
    for (uint64_t i = tid; i < ne; i += kRoceThreads) {
        if constexpr (kPeer) {
            d[i] = st_roce_ld_sys(s + i);
        } else {
            d[i] = s[i];
        }
    }
}

// Combine: dst = sum(local, peer) in rank-0-first order. dst may equal local (in place).
template <uint32_t kOp, class T>
__device__ __forceinline__ void st_roce_combine(uint8_t* dst, const uint8_t* local, const uint8_t* peer,
                                                uint64_t nbytes, uint32_t tid, bool rank0) {
    uint64_t done = 0;
    if (st_roce_aligned16(dst, local, peer)) {
        const uint64_t nv = nbytes >> 4;
        const uint4*   l  = reinterpret_cast<const uint4*>(local);
        const uint4*   p  = reinterpret_cast<const uint4*>(peer);
        uint4*         d  = reinterpret_cast<uint4*>(dst);
        uint64_t       i  = tid;
        // 2-way unrolled: both loads of an iteration are issued before either store (same-thread indices only).
        for (; i + kRoceThreads < nv; i += 2u * kRoceThreads) {
            const uint4 l0 = l[i];
            const uint4 l1 = l[i + kRoceThreads];
            const uint4 p0 = st_roce_ld_sys(p + i);
            const uint4 p1 = st_roce_ld_sys(p + i + kRoceThreads);
            d[i]                = st_roce_sum_vec<kOp>(l0, p0, rank0);
            d[i + kRoceThreads] = st_roce_sum_vec<kOp>(l1, p1, rank0);
        }
        for (; i < nv; i += kRoceThreads) d[i] = st_roce_sum_vec<kOp>(l[i], st_roce_ld_sys(p + i), rank0);
        done = nv << 4;
    }
    const T*       l  = reinterpret_cast<const T*>(local + done);
    const T*       p  = reinterpret_cast<const T*>(peer + done);
    T*             d  = reinterpret_cast<T*>(dst + done);
    const uint64_t ne = (nbytes - done) / sizeof(T);
    for (uint64_t i = tid; i < ne; i += kRoceThreads) {
        d[i] = st_roce_sum_elem<kOp, T>(l[i], st_roce_ld_sys(p + i), rank0);
    }
}

// Thread 0 only. Returns 1 once ack_seq >= seq; 0 after recording a sticky fault (timeout / abort / shutdown).
// %globaltimer is NOT guaranteed monotonic (the driver periodically re-synchronizes it to host time). The previous
// `now - t0 > timeout_ns` wrapped to ~2^64 on any backward step and faulted instantly (kernel exits with dst untouched,
// communicator dead). Elapsed time is now accumulated from forward steps only, each capped, so neither a backward
// nor a forward re-sync can fake a timeout.
__device__ __forceinline__ uint32_t st_roce_wait_ack(DoorbellCtrl* ctrl, uint64_t seq, uint64_t timeout_ns) {
    uint64_t prev    = st_roce_globaltimer_ns();
    uint64_t elapsed = 0;
    uint32_t spins   = 0;
    for (;;) {
        if (st_roce_ld_acquire_sys_u64(&ctrl->ack_seq) >= seq) return 1u;
        ++spins;
        if ((spins & kRoceSpinCheck) == 0u) {
            const uint64_t now = st_roce_globaltimer_ns();
            if (now > prev) elapsed += (now - prev < kRoceTimerStepCapNs) ? (now - prev) : kRoceTimerStepCapNs;
            prev = now;
            uint32_t code = 0u;
            if ((st_roce_ld_relaxed_sys_u32(&ctrl->abort_flag) | st_roce_ld_relaxed_sys_u32(&ctrl->shutdown)) != 0u) {
                code = kRoceFaultAborted;
            } else if (elapsed > timeout_ns) {
                code = kRoceFaultTimeout;
            }
            if (code != 0u) {
                st_roce_st_relaxed_sys_u32(&ctrl->fault_code, code);
                st_roce_st_relaxed_sys_u64(&ctrl->fault_seq, seq);
                __threadfence_system();
                st_roce_st_release_sys_u32(&ctrl->fault_flag, 1u);
                return 0u;
            }
        }
        if (spins > kRoceSpinHot) __nanosleep(128u);
    }
}

template <uint32_t kOp>
__device__ __forceinline__ void st_roce_collective_body(RoceKernelParams p) {
    using Elem = typename std::conditional<kOp == kRoceOpSumF32, uint32_t, uint16_t>::type;
    constexpr uint64_t kElem = sizeof(Elem);

    __shared__ uint32_t           s_go;
    __shared__ unsigned long long s_base;
    DoorbellCtrl*  ctrl = p.ctrl;
    const uint32_t tid  = threadIdx.x;
    if (tid == 0u) {
        const uint32_t bad = st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) |
                             st_roce_ld_relaxed_sys_u32(&ctrl->abort_flag) |
                             st_roce_ld_relaxed_sys_u32(&ctrl->shutdown);
        s_go   = (bad == 0u) ? 1u : 0u;
        s_base = static_cast<unsigned long long>(st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq));
    }
    __syncthreads();
    if (s_go == 0u) return;  // dead communicator: skip (host reports the fault)
    const uint64_t base        = static_cast<uint64_t>(s_base);
    const uint64_t chunk_elems = p.slot_bytes / kElem;
    const uint64_t nchunks     = (p.count + chunk_elems - 1u) / chunk_elems;
    const uint8_t* src         = static_cast<const uint8_t*>(p.src);
    uint8_t*       dst         = static_cast<uint8_t*>(p.dst);

    for (uint64_t c = 0; c < nchunks; ++c) {
        const uint64_t seq    = base + c + 1u;
        const uint64_t slot   = seq & static_cast<uint64_t>(kRoceSlots - 1u);
        const uint64_t e0     = c * chunk_elems;
        const uint64_t left   = p.count - e0;
        const uint64_t n      = left < chunk_elems ? left : chunk_elems;
        const uint64_t nbytes = n * kElem;
        const uint8_t* local  = src + e0 * kElem;
        uint8_t*       ssend  = p.stage_send + slot * p.slot_bytes;
        const uint8_t* srecv  = p.stage_recv + slot * p.slot_bytes;

        // 1. stage the local slice for the proxy (each thread releases its own .sys stores before the barrier)
        st_roce_stage<Elem>(ssend, local, nbytes, tid);
        st_roce_fence_acq_rel_sys();
        __syncthreads();

        // 2 + 3. ring the doorbell and wait for the peer's slice of the same seq
        if (tid == 0u) {
            st_roce_st_relaxed_sys_u64(&ctrl->cmd_nbytes, nbytes);
            st_roce_st_relaxed_sys_u32(&ctrl->cmd_op, p.op);
            st_roce_st_relaxed_sys_u32(&ctrl->cmd_slot, static_cast<uint32_t>(slot));
            st_roce_st_relaxed_sys_u32(&ctrl->cmd_chunk_idx, static_cast<uint32_t>(c));
            st_roce_st_relaxed_sys_u32(&ctrl->cmd_num_chunks, static_cast<uint32_t>(nchunks));
            __threadfence_system();
            st_roce_st_release_sys_u64(&ctrl->req_seq, seq);
            const uint32_t ok = st_roce_wait_ack(ctrl, seq, p.timeout_ns);
            if (ok != 0u) st_roce_st_relaxed_sys_u64(&ctrl->dev_seq, seq);
            __threadfence_system();
            s_go = ok;
        }
        __syncthreads();
        if (s_go == 0u) return;
        // Every thread (not only thread 0) is .sys-ordered after the ack_seq acquire before touching stage_recv.
        st_roce_fence_acq_rel_sys();

        // 4. combine (stage_recv[slot] stays untouched by the peer until this CTA rings seq + 1)
        if constexpr (kOp == kRoceOpGatherBF16) {
            uint8_t* mine   = dst + (static_cast<uint64_t>(p.rank) * p.count + e0) * kElem;
            uint8_t* theirs = dst + (static_cast<uint64_t>(1 - p.rank) * p.count + e0) * kElem;
            st_roce_copy_out<Elem, false>(mine, local, nbytes, tid);
            st_roce_copy_out<Elem, true>(theirs, srecv, nbytes, tid);
        } else {
            st_roce_combine<kOp, Elem>(dst + e0 * kElem, local, srecv, nbytes, tid, p.rank == 0);
        }
        // All reads of stage_recv[slot] for this seq complete before any thread stages chunk c + 1 (whose ring is
        // what lets the peer reuse this slot two seqs later).
        st_roce_fence_acq_rel_sys();
        __syncthreads();
    }
}

} // namespace

// ---- Kernels ------------------------------------------------------------------------------------------------------
__launch_bounds__(kRoceThreads)
__global__ void st_roce_allreduce_bf16_exact(RoceKernelParams p) { st_roce_collective_body<kRoceOpSumBF16>(p); }

__launch_bounds__(kRoceThreads)
__global__ void st_roce_allreduce_f32_exact(RoceKernelParams p) { st_roce_collective_body<kRoceOpSumF32>(p); }

__launch_bounds__(kRoceThreads)
__global__ void st_roce_allgather_bf16_exact(RoceKernelParams p) { st_roce_collective_body<kRoceOpGatherBF16>(p); }

// ---- Eager kernel load -------------------------------------------------------------------------------------------
// Under CUDA_MODULE_LOADING=LAZY (the default) the first launch of a function loads it, and loading may require a
// context synchronization. With two ranks in one context (loopback on one GPU) a first launch on one rank while the
// other rank's st_roce kernel spins on the doorbell can stall until the GPU timeout fires. cudaFuncGetAttributes
// forces the load, so RoceCollective::create loads all three kernels before any doorbell kernel can exist.
Status preload_roce_kernels() {
    cudaFuncAttributes attr{};
    cudaError_t        e = cudaFuncGetAttributes(&attr, st_roce_allreduce_bf16_exact);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, st_roce_allreduce_f32_exact);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, st_roce_allgather_bf16_exact);
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::CudaError, std::string("st_roce kernel preload: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

// ---- Host launcher (no sync / copy / allocation: CUDA-graph capturable) ------------------------------------------
Status launch_roce_collective(const RoceKernelParams& p, void* stream) {
    if (p.count == 0) return Status::Ok();
    if (p.ctrl == nullptr || p.stage_send == nullptr || p.stage_recv == nullptr || p.src == nullptr ||
        p.dst == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: null pointer");
    }
    if (p.slot_bytes < 16 || p.slot_bytes % 16 != 0 || (p.rank != 0 && p.rank != 1)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: bad slot size / rank");
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (p.op) {
        case kRoceOpSumBF16:    st_roce_allreduce_bf16_exact<<<1, kRoceThreads, 0, s>>>(p); break;
        case kRoceOpSumF32:     st_roce_allreduce_f32_exact<<<1, kRoceThreads, 0, s>>>(p); break;
        case kRoceOpGatherBF16: st_roce_allgather_bf16_exact<<<1, kRoceThreads, 0, s>>>(p); break;
        default: return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: unknown op");
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::CudaError, std::string("st_roce collective launch: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

} // namespace stator::roce
