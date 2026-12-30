// src/models/nemochonk/kernels/nc_gemm_lt.cpp — Cached-plan cuBLASLt BF16 GEMM for NemoChonk prefill.

#include "nc_gemm_lt.hpp"

#include "cuda/cuda_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace stator::nemochonk {

namespace {

std::atomic<int> g_nc_cublas_fp8_trunk_override{-1};

bool nc_lt_env_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace

bool nc_cublas_fp8_trunk_enabled() noexcept {
    const int ov = g_nc_cublas_fp8_trunk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on =
        nc_lt_env_set("STATOR_NC_W10_CUBLAS_FP8_TRUNK") && !nc_lt_env_set("STATOR_NO_NC_W10_CUBLAS_FP8_TRUNK");
    return on;
}

void nc_set_cublas_fp8_trunk_override_for_test(int mode) noexcept {
    g_nc_cublas_fp8_trunk_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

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

namespace {

#if defined(CUBLAS_VERSION) && (CUBLAS_VERSION >= 120900)
#  define NC_LT_HAVE_OUTER_VEC 1
#else
#  define NC_LT_HAVE_OUTER_VEC 0
#endif

#if NC_LT_HAVE_OUTER_VEC

uint32_t nc_lt_low_align_128(uint64_t v) noexcept {
    if (v == 0u) return 128u;
    const uint64_t low = v & (~v + 1u);
    return low >= 128u ? 128u : static_cast<uint32_t>(low);
}

struct Fp8PlanKey {
    uint64_t handle    = 0;
    uint64_t ws_bytes  = 0;
    uint32_t m         = 0;
    uint32_t n         = 0;
    uint32_t k         = 0;
    uint32_t ldc       = 0;
    uint32_t align_key = 0;
    uint8_t  out_f32   = 0;

    bool operator==(const Fp8PlanKey& o) const noexcept {
        return handle == o.handle && ws_bytes == o.ws_bytes && m == o.m && n == o.n && k == o.k && ldc == o.ldc &&
               align_key == o.align_key && out_f32 == o.out_f32;
    }
};

struct Fp8PlanKeyHash {
    size_t operator()(const Fp8PlanKey& k) const noexcept {
        uint64_t h = k.handle ^ (k.ws_bytes * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(k.m) << 1) ^ (uint64_t(k.n) << 17) ^
                     (uint64_t(k.k) << 33) ^ (uint64_t(k.ldc) << 49) ^ (uint64_t(k.align_key) << 7) ^
                     (uint64_t(k.out_f32) << 61);
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct CachedFp8Algo {
    cublasLtMatmulAlgo_t algo{};
    uint64_t             ws_need = 0;
    bool                 ok      = false;
};

struct Fp8LtDescs {
    cublasLtMatmulDesc_t       op   = nullptr;
    cublasLtMatrixLayout_t     a    = nullptr;
    cublasLtMatrixLayout_t     b    = nullptr;
    cublasLtMatrixLayout_t     c    = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    Fp8LtDescs() = default;
    Fp8LtDescs(const Fp8LtDescs&) = delete;
    Fp8LtDescs& operator=(const Fp8LtDescs&) = delete;
    ~Fp8LtDescs() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
    }
};

Status lt_fp8_err(cublasStatus_t st, const char* what) {
    return Status::Err(ErrorCode::BackendError,
                       std::string("nc_fp8_gemm_lt: ") + what + " (cublasStatus=" + std::to_string(int(st)) + ")");
}

std::mutex                                                   g_fp8_mu;
std::unordered_map<Fp8PlanKey, CachedFp8Algo, Fp8PlanKeyHash> g_fp8_algos;

#endif // NC_LT_HAVE_OUTER_VEC

} // namespace

Status nc_fp8_gemm_lt(CudaDevice& dev, CudaStream& stream, const NcFp8GemmLtArgs& a) {
#if !NC_LT_HAVE_OUTER_VEC
    (void)dev;
    (void)stream;
    (void)a;
    return Status::Err(ErrorCode::Unsupported, "nc_fp8_gemm_lt requires cuBLASLt >= 12.9 (OUTER_VEC_32F)");
#else
    if (a.m == 0u || a.n == 0u || a.k == 0u) return Status::Ok();
    const uint32_t ldc = a.ldc == 0u ? a.n : a.ldc;
    if (ldc < a.n) return Status::Err(ErrorCode::InvalidArgument, "nc_fp8_gemm_lt: ldc < n");
    if (!a.a_fp8.valid() || !a.a_scale_f32.valid() || !a.b_fp8.valid() || !a.b_scale_f32.valid() || !a.c_out.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "nc_fp8_gemm_lt: invalid buffer view");
    }
    const uint32_t elem_b = a.out_f32 ? 4u : 2u;
    const uint64_t a_need = uint64_t(a.m) * a.k;
    const uint64_t b_need = uint64_t(a.n) * a.k;
    const uint64_t c_need = (uint64_t(a.m - 1u) * ldc + a.n) * elem_b;
    if (a.a_fp8.size < a_need || a.b_fp8.size < b_need || a.a_scale_f32.size < uint64_t(a.m) * 4u ||
        a.b_scale_f32.size < uint64_t(a.n) * 4u || a.c_out.size < c_need) {
        return Status::Err(ErrorCode::InvalidArgument, "nc_fp8_gemm_lt: buffer too small");
    }
    if ((a.k % 16u) != 0u || (a.n % 16u) != 0u) {
        return Status::Err(ErrorCode::Unsupported, "nc_fp8_gemm_lt: N and K must be multiples of 16");
    }
    const uint32_t al_a = nc_lt_low_align_128(a.b_fp8.dev_addr);
    const uint32_t al_b = nc_lt_low_align_128(a.a_fp8.dev_addr);
    const uint32_t al_c = std::min(nc_lt_low_align_128(a.c_out.dev_addr), nc_lt_low_align_128(uint64_t(ldc) * elem_b));
    if (al_a < 16u || al_b < 16u || al_c < 16u || (a.a_scale_f32.dev_addr & 3u) != 0u ||
        (a.b_scale_f32.dev_addr & 3u) != 0u) {
        return Status::Err(ErrorCode::Unsupported, "nc_fp8_gemm_lt: 16 B matrix / ldc alignment required");
    }

    auto lt = reinterpret_cast<cublasLtHandle_t>(dev.cublaslt_handle());
    if (lt == nullptr) {
        return Status::Err(ErrorCode::BackendError, "nc_fp8_gemm_lt: null cublasLtHandle_t");
    }

    const uint64_t ws_bytes = a.workspace.valid() ? a.workspace.size : 0u;
    void*          ws_ptr   = a.workspace.valid() ? a.workspace.dev_ptr<void>() : nullptr;

    Fp8LtDescs     d;
    cublasStatus_t cs = cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "MatmulDescCreate");
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    cs = cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "DESC_TRANSA");
    cs = cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "DESC_TRANSB");

    const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    if (cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) !=
            CUBLAS_STATUS_SUCCESS) {
        return Status::Err(ErrorCode::Unsupported, "nc_fp8_gemm_lt: OUTER_VEC_32F scale mode unsupported");
    }
    const void* a_sc_ptr = a.b_scale_f32.dev_ptr<const void>(); // col-major A = B^T -> weight row scales [N]
    const void* b_sc_ptr = a.a_scale_f32.dev_ptr<const void>(); // col-major B = A^T -> act row scales [M]
    cs = cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "A_SCALE_POINTER");
    cs = cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "B_SCALE_POINTER");

    const cudaDataType_t dt_out = a.out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    cs = cublasLtMatrixLayoutCreate(&d.a, CUDA_R_8F_E4M3, a.k, a.n, int64_t(a.k));
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "LayoutCreate A");
    cs = cublasLtMatrixLayoutCreate(&d.b, CUDA_R_8F_E4M3, a.k, a.m, int64_t(a.k));
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "LayoutCreate B");
    cs = cublasLtMatrixLayoutCreate(&d.c, dt_out, a.n, a.m, int64_t(ldc));
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "LayoutCreate C");

    const uint32_t   align_key = al_a | (al_b << 8) | (al_c << 16);
    const Fp8PlanKey key{reinterpret_cast<uint64_t>(lt), ws_bytes, a.m, a.n, a.k, ldc, align_key,
                         a.out_f32 ? uint8_t(1) : uint8_t(0)};

    CachedFp8Algo cached{};
    bool          found = false;
    {
        std::lock_guard<std::mutex> lk(g_fp8_mu);
        auto it = g_fp8_algos.find(key);
        if (it != g_fp8_algos.end()) {
            cached = it->second;
            found  = true;
        }
    }
    if (!found) {
        cs = cublasLtMatmulPreferenceCreate(&d.pref);
        if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "PreferenceCreate");
        const size_t max_ws = static_cast<size_t>(ws_bytes);
        (void)cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
                                                   sizeof(max_ws));
        (void)cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al_a,
                                                   sizeof(al_a));
        (void)cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al_b,
                                                   sizeof(al_b));
        (void)cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al_c,
                                                   sizeof(al_c));
        (void)cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al_c,
                                                   sizeof(al_c));
        constexpr int                   kMaxCands = 8;
        cublasLtMatmulHeuristicResult_t cands[kMaxCands]{};
        int                             n_ret = 0;
        cs = cublasLtMatmulAlgoGetHeuristic(lt, d.op, d.a, d.b, d.c, d.c, d.pref, kMaxCands, cands, &n_ret);
        if (cs == CUBLAS_STATUS_SUCCESS && n_ret > 0) {
            for (int i = 0; i < n_ret; ++i) {
                if (cands[i].state == CUBLAS_STATUS_SUCCESS &&
                    static_cast<uint64_t>(cands[i].workspaceSize) <= ws_bytes) {
                    cached.algo    = cands[i].algo;
                    cached.ws_need = static_cast<uint64_t>(cands[i].workspaceSize);
                    cached.ok      = true;
                    break;
                }
            }
        }
        std::lock_guard<std::mutex> lk(g_fp8_mu);
        g_fp8_algos[key] = cached;
    }

    if (!cached.ok || cached.ws_need > ws_bytes) {
        return Status::Err(ErrorCode::Unsupported, "nc_fp8_gemm_lt: no valid OUTER_VEC_32F heuristic");
    }

    const float alpha = 1.0f;
    const float beta  = a.beta_one ? 1.0f : 0.0f;
    auto        cu_s  = static_cast<cudaStream_t>(stream.raw_stream());
    cs = cublasLtMatmul(lt, d.op, &alpha, a.b_fp8.dev_ptr<void>(), d.a, a.a_fp8.dev_ptr<void>(), d.b, &beta,
                        a.c_out.dev_ptr<void>(), d.c, a.c_out.dev_ptr<void>(), d.c, &cached.algo, ws_ptr,
                        static_cast<size_t>(ws_bytes), cu_s);
    if (cs != CUBLAS_STATUS_SUCCESS) return lt_fp8_err(cs, "cublasLtMatmul");
    return Status::Ok();
#endif
}

#else

Status nc_bf16_gemm_lt(CudaDevice&, CudaStream&, const NcGemmLtArgs&) {
    return Status::Err(ErrorCode::Unsupported, "nc_bf16_gemm_lt requires CUDA + cuBLASLt");
}

Status nc_fp8_gemm_lt(CudaDevice&, CudaStream&, const NcFp8GemmLtArgs&) {
    return Status::Err(ErrorCode::Unsupported, "nc_fp8_gemm_lt requires CUDA + cuBLASLt");
}

#endif

} // namespace stator::nemochonk
