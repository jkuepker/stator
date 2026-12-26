// src/models/nemochonk/kernels/nc_gemm_lt.cpp — Cached-plan cuBLASLt BF16 GEMM for NemoChonk prefill.

#include "nc_gemm_lt.hpp"

#include "cuda/cuda_internal.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace stator::nemochonk {

#if STATOR_HAS_CUDA && STATOR_HAS_CUBLASLT

namespace {

struct PlanKey {
    uint64_t handle   = 0;
    uint32_t m        = 0;
    uint32_t n        = 0;
    uint32_t k        = 0;
    uint32_t ldc      = 0;
    uint8_t  out_f32  = 0;
    uint8_t  has_ws   = 0;

    bool operator==(const PlanKey& o) const noexcept {
        return handle == o.handle && m == o.m && n == o.n && k == o.k && ldc == o.ldc &&
               out_f32 == o.out_f32 && has_ws == o.has_ws;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const noexcept {
        uint64_t h = k.handle ^ (uint64_t(k.m) << 1) ^ (uint64_t(k.n) << 17) ^ (uint64_t(k.k) << 33) ^
                     (uint64_t(k.ldc) << 49) ^ (uint64_t(k.out_f32) << 61) ^ (uint64_t(k.has_ws) << 62);
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct CachedPlan {
    cublasLtMatmulDesc_t   op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc  = nullptr;  // B^T col-major (K x N)
    cublasLtMatrixLayout_t b_desc  = nullptr;  // A^T col-major (K x M)
    cublasLtMatrixLayout_t c_desc  = nullptr;  // C^T col-major (N x M, ld=ldc)
    cublasLtMatmulAlgo_t   algo{};
    bool                   has_algo = false;

    ~CachedPlan() {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    }
};

Status lt_err(cublasStatus_t st, const char* what) {
    return Status::Err(ErrorCode::BackendError,
                       std::string("nc_bf16_gemm_lt: ") + what + " (cublasStatus=" + std::to_string(int(st)) + ")");
}

std::mutex                                          g_plan_mu;
std::unordered_map<PlanKey, std::unique_ptr<CachedPlan>, PlanKeyHash> g_plans;

} // namespace

Status nc_bf16_gemm_lt(CudaDevice& dev, CudaStream& stream, const NcGemmLtArgs& a) {
    if (a.m == 0u || a.n == 0u || a.k == 0u) return Status::Ok();
    const uint32_t ldc = a.ldc == 0u ? a.n : a.ldc;
    if (ldc < a.n) return Status::Err(ErrorCode::InvalidArgument, "nc_bf16_gemm_lt: ldc < n");
    if (!a.a_bf16.valid() || !a.b_bf16.valid() || !a.c_out.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "nc_bf16_gemm_lt: invalid buffer view");
    }
    const uint64_t a_need = uint64_t(a.m) * a.k * 2u;
    const uint64_t b_need = uint64_t(a.n) * a.k * 2u;
    const uint64_t c_need = (uint64_t(a.m - 1u) * ldc + a.n) * (a.out_f32 ? 4u : 2u);
    if (a.a_bf16.size < a_need || a.b_bf16.size < b_need || a.c_out.size < c_need) {
        return Status::Err(ErrorCode::InvalidArgument, "nc_bf16_gemm_lt: buffer too small");
    }

    auto lt = reinterpret_cast<cublasLtHandle_t>(dev.cublaslt_handle());
    if (lt == nullptr) {
        return Status::Err(ErrorCode::BackendError, "nc_bf16_gemm_lt: null cublasLtHandle_t");
    }

    const uint64_t ws_bytes = a.workspace.valid() ? a.workspace.size : 0u;
    void*          ws_ptr   = a.workspace.valid() ? a.workspace.dev_ptr<void>() : nullptr;

    const PlanKey key{reinterpret_cast<uint64_t>(lt), a.m, a.n, a.k, ldc, a.out_f32 ? uint8_t(1) : uint8_t(0),
                      ws_bytes > 0u ? uint8_t(1) : uint8_t(0)};

    CachedPlan* plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_plan_mu);
        auto it = g_plans.find(key);
        if (it != g_plans.end()) {
            plan = it->second.get();
        } else {
            auto p = std::make_unique<CachedPlan>();
            cublasStatus_t cs = cublasLtMatmulDescCreate(&p->op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "MatmulDescCreate");
            const cublasOperation_t op_t = CUBLAS_OP_T;
            const cublasOperation_t op_n = CUBLAS_OP_N;
            cs = cublasLtMatmulDescSetAttribute(p->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
            if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "DESC_TRANSA");
            cs = cublasLtMatmulDescSetAttribute(p->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
            if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "DESC_TRANSB");

            const cudaDataType_t dt_out = a.out_f32 ? CUDA_R_32F : CUDA_R_16BF;
            cs = cublasLtMatrixLayoutCreate(&p->a_desc, CUDA_R_16BF, a.k, a.n, a.k);
            if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "LayoutCreate A");
            cs = cublasLtMatrixLayoutCreate(&p->b_desc, CUDA_R_16BF, a.k, a.m, a.k);
            if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "LayoutCreate B");
            cs = cublasLtMatrixLayoutCreate(&p->c_desc, dt_out, a.n, a.m, ldc);
            if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "LayoutCreate C");

            cublasLtMatmulPreference_t pref = nullptr;
            cs = cublasLtMatmulPreferenceCreate(&pref);
            if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "PreferenceCreate");
            const size_t max_ws = static_cast<size_t>(ws_bytes);
            (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
                                                       sizeof(max_ws));
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            cs = cublasLtMatmulAlgoGetHeuristic(lt, p->op_desc, p->a_desc, p->b_desc, p->c_desc, p->c_desc, pref, 1,
                                                &heur, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (cs == CUBLAS_STATUS_SUCCESS && returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
                p->algo     = heur.algo;
                p->has_algo = true;
            }
            plan = p.get();
            g_plans.emplace(key, std::move(p));
        }
    }

    const float alpha = 1.0f;
    const float beta  = a.beta_one ? 1.0f : 0.0f;
    auto        cu_s  = static_cast<cudaStream_t>(stream.raw_stream());
    const cublasStatus_t cs = cublasLtMatmul(lt, plan->op_desc, &alpha, a.b_bf16.dev_ptr<void>(), plan->a_desc,
                                             a.a_bf16.dev_ptr<void>(), plan->b_desc, &beta, a.c_out.dev_ptr<void>(),
                                             plan->c_desc, a.c_out.dev_ptr<void>(), plan->c_desc,
                                             plan->has_algo ? &plan->algo : nullptr, ws_ptr,
                                             static_cast<size_t>(ws_bytes), cu_s);
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_err(cs, "cublasLtMatmul");
    return Status::Ok();
}

#else

Status nc_bf16_gemm_lt(CudaDevice&, CudaStream&, const NcGemmLtArgs&) {
    return Status::Err(ErrorCode::Unsupported, "nc_bf16_gemm_lt requires CUDA + cuBLASLt");
}

#endif

} // namespace stator::nemochonk
