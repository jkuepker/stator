// src/models/qwen4/kernels/qw4_mtp_exact.cu — Qwen4 MTP speculative-step device helpers, IEEE-strict (sm_121a).
//
// Pure integer kernels (no floating point at all): device-side M-RoPE position prep for the MTP draft chain and the
// greedy (T = 0) verdict. They remove the host fill + sync before drafting and fold the verdict into one tiny kernel
// whose result the host reads after ONE stream synchronize. Contract / conventions: see qwen4_mtp_opt.hpp.
//
//   qw4_mtp_write_pos        mtp_pos[j * 3 + ax] = P_c + j,  j = 0..K, ax = 0..2     (exactly 3 * (K + 1) int32 written)
//   qw4_mtp_chain_prep       the same + draft_tok[0] = anchor
//   qw4_mtp_chain_ctrl       v0.18 single-graph draft chain: ctrl[j] = *base with pos0 = base.pos0 + j, rows = 1,
//                            accepted = 1, sparse = ((pos0 + j + 1) / 4 > budget_groups) for j = 0..K, plus the
//                            qw4_mtp_chain_prep writes (P_c = base.pos0, anchor = bits of base.reserved0).
//   qw4_mtp_verdict_greedy   m = length of the leading run trunk[t] == draft[t + 1] (t < K), then
//                            verdict[0] = m, verdict[1 + t] = trunk[t] (t <= m), verdict[m + 2 .. K + 1] = -1.
//                            Reads trunk[0..K] and draft[1..K]; writes exactly verdict[0 .. K + 1] (never >= K + 2).
//
// All kernels are one warp (<<<1, 32>>>), allocation-free and CUDA-graph capturable. P_c / anchor may be supplied by
// value or through an int32 device scalar (so a captured graph does not bake the position in).

#include "qw4_common.cuh"
#include "qw4_graph_ctrl.cuh"

#include "models/qwen4/qwen4_mtp_opt.hpp"

#include <string>

namespace stator::qwen4::detail {

inline constexpr uint32_t kQw4MtpThreads = 32u;
static_assert(3u * (kMaxMtpK + 1u) <= kQw4MtpThreads, "one warp must cover every mtp_pos entry");
static_assert(kMaxMtpK + 1u <= kQw4MtpThreads, "one warp must cover every verdict lane");

struct Qw4MtpPrepParams {
    uint32_t k;
    int32_t  p_c;
    int32_t  anchor;
    uint32_t pad;
};

struct Qw4MtpVerdictParams {
    uint32_t k;
    int32_t  pad_value;
    uint32_t pad0;
    uint32_t pad1;
};

__device__ __forceinline__ void qw4_mtp_store_pos(int32_t* mtp_pos, uint32_t lane, uint32_t k, int32_t p_c) {
    if (lane < 3u * (k + 1u)) {
        // unsigned add: no signed-overflow UB; the host rejects P_c + K > INT32_MAX on the by-value path
        mtp_pos[lane] = static_cast<int32_t>(static_cast<uint32_t>(p_c) + lane / 3u);
    }
}

__global__ void qw4_mtp_write_pos(int32_t* mtp_pos, const int32_t* p_c_dev, Qw4MtpPrepParams p) {
    const int32_t p_c = (p_c_dev != nullptr) ? *p_c_dev : p.p_c;
    qw4_mtp_store_pos(mtp_pos, threadIdx.x, p.k, p_c);
}

__global__ void qw4_mtp_chain_prep(int32_t* mtp_pos, int32_t* draft_tok, const int32_t* p_c_dev,
                                   const int32_t* anchor_dev, Qw4MtpPrepParams p) {
    const int32_t p_c = (p_c_dev != nullptr) ? *p_c_dev : p.p_c;
    qw4_mtp_store_pos(mtp_pos, threadIdx.x, p.k, p_c);
    if (threadIdx.x == 0u) {
        draft_tok[0] = (anchor_dev != nullptr) ? *anchor_dev : p.anchor;
    }
}

struct Qw4MtpChainCtrlParams {
    uint32_t k;
    uint32_t budget_groups;
    uint32_t pad0;
    uint32_t pad1;
};

__global__ void qw4_mtp_chain_ctrl(const Qw4StepCtrl* base, Qw4StepCtrl* chain, int32_t* mtp_pos, int32_t* draft_tok,
                                   Qw4MtpChainCtrlParams p) {
    const uint32_t lane = threadIdx.x;
    const uint32_t p_c  = base->pos0;
    qw4_mtp_store_pos(mtp_pos, lane, p.k, static_cast<int32_t>(p_c));
    if (lane <= p.k) {
        Qw4StepCtrl c = *base;
        c.pos0        = p_c + lane;
        c.rows        = 1u;
        c.accepted    = 1u;
        // == qw4_step_is_sparse(p_c + lane, 1, budget_groups) (the per-step draft graph's host-built ctrl)
        c.sparse      = ((p_c + lane + 1u) / kQsaRatio) > p.budget_groups ? 1u : 0u;
        chain[lane]   = c;
    }
    if (lane == 0u) {
        draft_tok[0] = static_cast<int32_t>(base->reserved0);
    }
}

__global__ void qw4_mtp_verdict_greedy(const int32_t* trunk, const int32_t* draft, int32_t* verdict, Qw4MtpVerdictParams p) {
    const uint32_t lane = threadIdx.x;
    const uint32_t k    = p.k;
    // Lane j < K compares target j with draft d_{j+1} = draft[j + 1]; lanes >= K never touch draft[K + 1].
    const bool     mismatch = (lane < k) && (trunk[lane] != draft[lane + 1u]);
    const uint32_t bits     = __ballot_sync(kQw4FullMask, mismatch);
    const uint32_t m        = (bits == 0u) ? k : static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
    if (lane <= k) {
        verdict[1u + lane] = (lane <= m) ? trunk[lane] : p.pad_value; // lane == K <= 7 < 32; index <= K + 1
    }
    if (lane == 0u) {
        verdict[0] = static_cast<int32_t>(m);
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4 {

namespace {

Status mtp_bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

Status mtp_cuda(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

bool mtp_has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes && (v.dev_addr % 4u) == 0u;
}

cudaStream_t mtp_raw(CudaStream& s) noexcept {
    return static_cast<cudaStream_t>(s.raw_stream());
}

Status mtp_check_k_pc(uint32_t k, uint32_t p_c, const BufferView& p_c_dev) {
    if (k > kMaxMtpK) {
        return mtp_bad("mtp: K exceeds kMaxMtpK");
    }
    if (p_c_dev.valid()) {
        if (!mtp_has(p_c_dev, 4u)) {
            return mtp_bad("mtp: p_c_dev view too small / misaligned");
        }
    } else if (p_c > static_cast<uint32_t>(INT32_MAX) - kMaxMtpK) {
        return mtp_bad("mtp: P_c + K exceeds INT32_MAX");
    }
    return Status::Ok();
}

} // namespace

Status dispatch_mtp_write_pos(CudaStream& stream, const BufferView& mtp_pos, uint32_t k, uint32_t p_c,
                              const BufferView& p_c_dev) {
    Status st = mtp_check_k_pc(k, p_c, p_c_dev);
    if (!st.ok()) {
        return st;
    }
    if (!mtp_has(mtp_pos, uint64_t(mtp_pos_ints(k)) * 4u)) {
        return mtp_bad("mtp_write_pos: mtp_pos view too small / misaligned");
    }
    const detail::Qw4MtpPrepParams p{k, static_cast<int32_t>(p_c), 0, 0u};
    detail::qw4_mtp_write_pos<<<dim3(1), dim3(detail::kQw4MtpThreads), 0, mtp_raw(stream)>>>(
        mtp_pos.dev_ptr<int32_t>(), p_c_dev.valid() ? p_c_dev.dev_ptr<const int32_t>() : nullptr, p);
    const cudaError_t ce = cudaGetLastError();
    return ce == cudaSuccess ? Status::Ok() : mtp_cuda(ce, "mtp_write_pos");
}

Status dispatch_mtp_chain_prep(CudaStream& stream, const BufferView& mtp_pos, const BufferView& draft_tok, uint32_t k,
                               uint32_t p_c, int32_t anchor, const BufferView& p_c_dev, const BufferView& anchor_dev) {
    Status st = mtp_check_k_pc(k, p_c, p_c_dev);
    if (!st.ok()) {
        return st;
    }
    if (!mtp_has(mtp_pos, uint64_t(mtp_pos_ints(k)) * 4u)) {
        return mtp_bad("mtp_chain_prep: mtp_pos view too small / misaligned");
    }
    if (!mtp_has(draft_tok, uint64_t(k + 1u) * 4u)) {
        return mtp_bad("mtp_chain_prep: draft_tok view too small / misaligned");
    }
    if (anchor_dev.valid() && !mtp_has(anchor_dev, 4u)) {
        return mtp_bad("mtp_chain_prep: anchor_dev view too small / misaligned");
    }
    const detail::Qw4MtpPrepParams p{k, static_cast<int32_t>(p_c), anchor, 0u};
    detail::qw4_mtp_chain_prep<<<dim3(1), dim3(detail::kQw4MtpThreads), 0, mtp_raw(stream)>>>(
        mtp_pos.dev_ptr<int32_t>(), draft_tok.dev_ptr<int32_t>(),
        p_c_dev.valid() ? p_c_dev.dev_ptr<const int32_t>() : nullptr,
        anchor_dev.valid() ? anchor_dev.dev_ptr<const int32_t>() : nullptr, p);
    const cudaError_t ce = cudaGetLastError();
    return ce == cudaSuccess ? Status::Ok() : mtp_cuda(ce, "mtp_chain_prep");
}

Status dispatch_mtp_chain_ctrl(CudaStream& stream, const void* base_ctrl, const BufferView& chain_ctrl,
                               const BufferView& mtp_pos, const BufferView& draft_tok, uint32_t k,
                               uint32_t budget_groups) {
    static_assert(sizeof(Qw4StepCtrl) == kMtpChainCtrlBytes, "chain ctrl stride must equal sizeof(Qw4StepCtrl)");
    if (k == 0u || k > kMaxMtpK) {
        return mtp_bad("mtp_chain_ctrl: K must be in 1..kMaxMtpK");
    }
    if (base_ctrl == nullptr || (reinterpret_cast<uintptr_t>(base_ctrl) % alignof(Qw4StepCtrl)) != 0u) {
        return mtp_bad("mtp_chain_ctrl: base ctrl null / misaligned");
    }
    if (!chain_ctrl.valid() || chain_ctrl.size < uint64_t(k + 1u) * kMtpChainCtrlBytes ||
        (chain_ctrl.dev_addr % alignof(Qw4StepCtrl)) != 0u) {
        return mtp_bad("mtp_chain_ctrl: chain ctrl view too small / misaligned");
    }
    if (!mtp_has(mtp_pos, uint64_t(mtp_pos_ints(k)) * 4u) || !mtp_has(draft_tok, 4u)) {
        return mtp_bad("mtp_chain_ctrl: mtp_pos / draft_tok view too small / misaligned");
    }
    const detail::Qw4MtpChainCtrlParams p{k, budget_groups, 0u, 0u};
    detail::qw4_mtp_chain_ctrl<<<dim3(1), dim3(detail::kQw4MtpThreads), 0, mtp_raw(stream)>>>(
        static_cast<const Qw4StepCtrl*>(base_ctrl), chain_ctrl.dev_ptr<Qw4StepCtrl>(), mtp_pos.dev_ptr<int32_t>(),
        draft_tok.dev_ptr<int32_t>(), p);
    const cudaError_t ce = cudaGetLastError();
    return ce == cudaSuccess ? Status::Ok() : mtp_cuda(ce, "mtp_chain_ctrl");
}

Status dispatch_mtp_verdict_greedy(CudaStream& stream, const BufferView& trunk_greedy, const BufferView& draft_tok,
                                   const BufferView& verdict, uint32_t k) {
    if (k > kMaxMtpK) {
        return mtp_bad("mtp_verdict_greedy: K exceeds kMaxMtpK");
    }
    if (!mtp_has(trunk_greedy, uint64_t(k + 1u) * 4u) || !mtp_has(draft_tok, uint64_t(k + 1u) * 4u) ||
        !mtp_has(verdict, uint64_t(mtp_verdict_ints(k)) * 4u)) {
        return mtp_bad("mtp_verdict_greedy: view too small / misaligned");
    }
    const detail::Qw4MtpVerdictParams p{k, kMtpVerdictPad, 0u, 0u};
    detail::qw4_mtp_verdict_greedy<<<dim3(1), dim3(detail::kQw4MtpThreads), 0, mtp_raw(stream)>>>(
        trunk_greedy.dev_ptr<const int32_t>(), draft_tok.dev_ptr<const int32_t>(), verdict.dev_ptr<int32_t>(), p);
    const cudaError_t ce = cudaGetLastError();
    return ce == cudaSuccess ? Status::Ok() : mtp_cuda(ce, "mtp_verdict_greedy");
}

} // namespace stator::qwen4
