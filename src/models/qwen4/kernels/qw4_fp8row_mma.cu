// src/models/qwen4/kernels/qw4_fp8row_mma.cu — Qwen4 dense FP8_Row SM121 (`sm_121a`) cuBLASLt FP8 TN GEMM +
// activation quantizer + scaled epilogue (+ optional non-ftz HcWrite).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: --use_fast_math). The HcWrite element update uses explicit non-.ftz
// inline PTX (`mul.rn.f32`, `add.rn.f32`) so it stays bitwise consistent with `qw4_hc_write`.
//
// Row-major -> column-major cuBLASLt FP8 TN mapping for raw_f32[rows, N] = x_fp8[rows, K] . W[N, K]^T:
//   W     row-major [N, K]    (ld K) == col-major [K, N]    (ld K) -> A, transa = CUBLAS_OP_T => op(A) = [N, K]
//   x_fp8 row-major [rows, K] (ld K) == col-major [K, rows] (ld K) -> B, transb = CUBLAS_OP_N => op(B) = [K, rows]
//   raw   row-major [rows, N] (ld N) == col-major [N, rows] (ld N) -> C = D, m = N, n = rows, k = K.

#include "qw4_fp8row_dispatch.hpp"

#include "qw4_common.cuh"

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>

namespace stator::qwen4::fp8row {

namespace {

namespace q4 = ::stator::qwen4::detail;

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool fail(Status* err, Status st) {
    if (err != nullptr) {
        *err = std::move(st);
    }
    return false;
}

inline void reset(Status* err) {
    if (err != nullptr) {
        *err = Status::Ok();
    }
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * stride + width) * elem;
}

Status cuda_status(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_status(e, what);
}

// ---------------------------------------------------------------------------------------------------------------
// Non-ftz IEEE RN primitives (immune to --use_fast_math / --ftz=true).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float qw4f_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float qw4f_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ uint16_t qw4f_hc_write_elem(uint16_t x_bits, float y, float inj) {
    const float t = q4::qw4_rA(qw4f_mul_rn(y, inj));
    return q4::qw4_f2bf(qw4f_add_rn(q4::qw4_bf2f(x_bits), t));
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_bf16_to_fp8_row: Grid(rows) x 256. Computes per-row absmax -> x_scale[r] = max(amax / 448, 1e-30) and
// quantises x[r, k] (stride x_stride) into dense x_fp8[r, k] (stride k).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_bf16_to_fp8_row(const uint16_t* x, uint8_t* x_fp8, float* x_scale, uint32_t k,
                                    uint32_t x_stride) {
    __shared__ float red[8];
    const uint32_t   r    = blockIdx.x;
    const uint32_t   tid  = threadIdx.x;
    const uint32_t   sg   = tid >> 5;
    const uint32_t   lane = tid & 31u;
    const uint16_t*  xr   = x + uint64_t(r) * uint64_t(x_stride);
    uint8_t*         dst  = x_fp8 + uint64_t(r) * uint64_t(k);

    const bool vec_x = ((k & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u);
    float      amax  = 0.0f;
    if (vec_x) {
        const uint32_t kv8 = k >> 3;
        const uint4*   x4  = reinterpret_cast<const uint4*>(xr);
        for (uint32_t c = tid; c < kv8; c += 256u) {
            float xf[8];
            q4::qw4_unpack8(__ldg(&x4[c]), xf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                amax = fmaxf(amax, fabsf(xf[j]));
            }
        }
    } else {
        for (uint32_t c = tid; c < k; c += 256u) {
            amax = fmaxf(amax, fabsf(q4::qw4_bf2f(xr[c])));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(q4::kQw4FullMask, amax, off));
    }
    if (lane == 0u) {
        red[sg] = amax;
    }
    __syncthreads();

    float bmax = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        bmax = fmaxf(bmax, red[i]);
    }
    const float scale = fmaxf(bmax / 448.0f, 1.0e-30f);
    if (tid == 0u) {
        x_scale[r] = scale;
    }

    if (vec_x && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        const uint32_t kv8 = k >> 3;
        const uint4*   x4  = reinterpret_cast<const uint4*>(xr);
        uint2*         d2  = reinterpret_cast<uint2*>(dst);
        for (uint32_t c = tid; c < kv8; c += 256u) {
            float xf[8];
            q4::qw4_unpack8(__ldg(&x4[c]), xf);
            uint32_t lo = 0u;
            uint32_t hi = 0u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t qlo = static_cast<uint32_t>(
                    __nv_cvt_float_to_fp8(xf[j] / scale, __NV_SATFINITE, __NV_E4M3));
                const uint32_t qhi = static_cast<uint32_t>(
                    __nv_cvt_float_to_fp8(xf[4u + j] / scale, __NV_SATFINITE, __NV_E4M3));
                lo |= (qlo & 0xFFu) << (8u * j);
                hi |= (qhi & 0xFFu) << (8u * j);
            }
            d2[c] = make_uint2(lo, hi);
        }
    } else {
        for (uint32_t c = tid; c < k; c += 256u) {
            dst[c] = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(q4::qw4_bf2f(xr[c]) / scale, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_fp8row_epilogue: Grid(ceil(n / 256), rows) x 256.
// Scales raw_f32[r, c] * x_scale[r] * row_scale[c], writes y[r, c] (BF16 or F32), and applies HcWrite if hc_fuse.
// ---------------------------------------------------------------------------------------------------------------
struct Qw4Fp8EpilogueParams {
    uint32_t rows;
    uint32_t n;
    uint32_t y_stride;
    uint32_t out_f32;
    uint32_t hc_fuse;
    uint32_t hc_count;
    uint32_t hc_row_stride;
    uint32_t inj_stride;
};

__global__ void qw4_fp8row_epilogue(const float* raw_f32, const float* x_scale, const float* row_scale, void* y,
                                    uint16_t* hc_x, const uint16_t* hc_inj, Qw4Fp8EpilogueParams p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= p.n || r >= p.rows) {
        return;
    }
    const float xs  = __ldg(&x_scale[r]);
    const float ws  = __ldg(&row_scale[c]);
    const float raw = raw_f32[uint64_t(r) * uint64_t(p.n) + c];
    const float val = qw4f_mul_rn(raw, qw4f_mul_rn(xs, ws));
    if (p.out_f32 != 0u) {
        reinterpret_cast<float*>(y)[uint64_t(r) * uint64_t(p.y_stride) + c] = val;
    } else {
        const uint16_t yb = q4::qw4_f2bf(val);
        reinterpret_cast<uint16_t*>(y)[uint64_t(r) * uint64_t(p.y_stride) + c] = yb;
        if (p.hc_fuse != 0u) {
            const float yv = q4::qw4_bf2f(yb);
#pragma unroll 1
            for (uint32_t s = 0u; s < p.hc_count; ++s) {
                const uint64_t xi  = uint64_t(r) * uint64_t(p.hc_row_stride) + uint64_t(s) * uint64_t(p.n) + c;
                const float    inj = q4::qw4_bf2f(__ldg(&hc_inj[uint64_t(r) * uint64_t(p.inj_stride) + s]));
                hc_x[xi] = qw4f_hc_write_elem(hc_x[xi], yv, inj);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// cuBLASLt handle / workspace / FP8 heuristic cache (identical lifecycle to qw4_prefill_mma.cu).
// ---------------------------------------------------------------------------------------------------------------
constexpr uint64_t kLtWorkspaceBytes = 8ull << 20;

struct LtWorkspace {
    void*    ptr   = nullptr;
    uint64_t bytes = 0;
};

struct LtAlgo {
    bool                  ok = false;
    cublasLtMatmulAlgo_t  algo{};
    uint64_t              ws = 0;
};

// Key: (device, ws_bytes, rows, n, k, align_key)
using LtKey = std::tuple<int, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>;

struct LtState {
    std::mutex                                     mu;
    std::map<int, cublasLtHandle_t>                handles;
    std::map<std::pair<int, uintptr_t>, LtWorkspace> workspaces;
    std::map<LtKey, LtAlgo>                        algos;
};

LtState& lt_state() {
    static LtState* st = new LtState();
    return *st;
}

uint32_t ptr_align_128(const void* p) noexcept {
    const uintptr_t v = reinterpret_cast<uintptr_t>(p);
    if (v == 0u) {
        return 128u;
    }
    const uintptr_t low = v & (~v + 1u);
    return low >= 128u ? 128u : static_cast<uint32_t>(low);
}

const char* lt_status_name(cublasStatus_t st) noexcept {
    switch (st) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    default: return "CUBLAS_STATUS_<other>";
    }
}

Status lt_err(cublasStatus_t st, const char* what) {
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + lt_status_name(st));
}

struct LtDescs {
    cublasLtMatmulDesc_t       op   = nullptr;
    cublasLtMatrixLayout_t     a    = nullptr;
    cublasLtMatrixLayout_t     b    = nullptr;
    cublasLtMatrixLayout_t     c    = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    LtDescs() = default;
    LtDescs(const LtDescs&) = delete;
    LtDescs& operator=(const LtDescs&) = delete;
    ~LtDescs() {
        if (pref != nullptr) {
            cublasLtMatmulPreferenceDestroy(pref);
        }
        if (c != nullptr) {
            cublasLtMatrixLayoutDestroy(c);
        }
        if (b != nullptr) {
            cublasLtMatrixLayoutDestroy(b);
        }
        if (a != nullptr) {
            cublasLtMatrixLayoutDestroy(a);
        }
        if (op != nullptr) {
            cublasLtMatmulDescDestroy(op);
        }
    }
};

#define QW4F_LT(expr, what)                   \
    do {                                      \
        const cublasStatus_t _ls = (expr);    \
        if (_ls != CUBLAS_STATUS_SUCCESS) {   \
            return lt_err(_ls, (what));       \
        }                                     \
    } while (0)

struct LtPrepared {
    cublasLtHandle_t handle = nullptr;
    LtWorkspace      ws{};
    LtAlgo           algo{};
    bool             ready = false;
};

Status prepare_lt_fp8_f32(cudaStream_t st, const void* w, const void* x_fp8, const void* raw_f32, uint32_t rows,
                          uint32_t n, uint32_t k, LtDescs* d, LtPrepared* out) {
    out->ready = false;
    int dev = 0;
    {
        const cudaError_t ce = cudaGetDevice(&dev);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "fp8row_gemm_mma: cudaGetDevice");
        }
    }

    LtState& S = lt_state();
    {
        std::lock_guard<std::mutex> lk(S.mu);
        auto hit = S.handles.find(dev);
        if (hit == S.handles.end()) {
            cublasLtHandle_t h = nullptr;
            QW4F_LT(cublasLtCreate(&h), "fp8row_gemm_mma: cublasLtCreate");
            hit = S.handles.emplace(dev, h).first;
        }
        out->handle = hit->second;
        const std::pair<int, uintptr_t> wk{dev, reinterpret_cast<uintptr_t>(st)};
        auto wit = S.workspaces.find(wk);
        if (wit == S.workspaces.end()) {
            LtWorkspace nw{};
            if (cudaMalloc(&nw.ptr, kLtWorkspaceBytes) == cudaSuccess) {
                nw.bytes = kLtWorkspaceBytes;
            } else {
                (void)cudaGetLastError();
                nw.ptr   = nullptr;
                nw.bytes = 0;
            }
            wit = S.workspaces.emplace(wk, nw).first;
        }
        out->ws = wit->second;
    }

    const uint32_t al_a = w != nullptr ? ptr_align_128(w) : 128u;
    const uint32_t al_b = x_fp8 != nullptr ? ptr_align_128(x_fp8) : 128u;
    const uint32_t al_c = raw_f32 != nullptr ? ptr_align_128(raw_f32) : 128u;
    if (al_a < 16u || al_b < 16u || al_c < 16u) {
        return Status::Ok(); // not handled: FP8 tensor cores require >= 16B alignment
    }
    const uint32_t align_key = al_a | (al_b << 8) | (al_c << 16);

    QW4F_LT(cublasLtMatmulDescCreate(&d->op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "fp8row_gemm_mma: MatmulDescCreate");
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    QW4F_LT(cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)),
            "fp8row_gemm_mma: TRANSA");
    QW4F_LT(cublasLtMatmulDescSetAttribute(d->op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)),
            "fp8row_gemm_mma: TRANSB");
    QW4F_LT(cublasLtMatrixLayoutCreate(&d->a, CUDA_R_8F_E4M3, k, n, int64_t(k)), "fp8row_gemm_mma: layout A");
    QW4F_LT(cublasLtMatrixLayoutCreate(&d->b, CUDA_R_8F_E4M3, k, rows, int64_t(k)), "fp8row_gemm_mma: layout B");
    QW4F_LT(cublasLtMatrixLayoutCreate(&d->c, CUDA_R_32F, n, rows, int64_t(n)), "fp8row_gemm_mma: layout C");

    const LtKey key{dev, out->ws.bytes, rows, n, k, align_key};
    bool        cached = false;
    {
        std::lock_guard<std::mutex> lk(S.mu);
        auto it = S.algos.find(key);
        if (it != S.algos.end()) {
            out->algo = it->second;
            cached    = true;
        }
    }
    if (!cached) {
        QW4F_LT(cublasLtMatmulPreferenceCreate(&d->pref), "fp8row_gemm_mma: PreferenceCreate");
        const uint64_t ws_bytes = out->ws.bytes;
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                     sizeof(ws_bytes)),
                "fp8row_gemm_mma: MAX_WORKSPACE_BYTES");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al_a,
                                                     sizeof(al_a)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_A");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al_b,
                                                     sizeof(al_b)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_B");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al_c,
                                                     sizeof(al_c)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_C");
        QW4F_LT(cublasLtMatmulPreferenceSetAttribute(d->pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al_c,
                                                     sizeof(al_c)),
                "fp8row_gemm_mma: MIN_ALIGNMENT_D");
        cublasLtMatmulHeuristicResult_t res{};
        int                             n_res = 0;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(out->handle, d->op, d->a, d->b, d->c, d->c, d->pref, 1,
                                                                 &res, &n_res);
        if (hs == CUBLAS_STATUS_SUCCESS && n_res > 0 && res.state == CUBLAS_STATUS_SUCCESS) {
            out->algo.ok   = true;
            out->algo.algo = res.algo;
            out->algo.ws   = static_cast<uint64_t>(res.workspaceSize);
        } else if (hs != CUBLAS_STATUS_SUCCESS && hs != CUBLAS_STATUS_NOT_SUPPORTED && hs != CUBLAS_STATUS_INVALID_VALUE) {
            return lt_err(hs, "fp8row_gemm_mma: cublasLtMatmulAlgoGetHeuristic");
        }
        std::lock_guard<std::mutex> lk(S.mu);
        S.algos[key] = out->algo; // cache negative heuristic too so unsupported shapes never re-query
    }
    if (!out->algo.ok || out->algo.ws > out->ws.bytes) {
        return Status::Ok();
    }
    out->ready = true;
    return Status::Ok();
}

#undef QW4F_LT

#define QW4FM_REQUIRE(cond, msg)         \
    do {                                 \
        if (!(cond)) {                   \
            return fail(err, bad(msg));  \
        }                                \
    } while (0)

#define QW4FM_TRY(expr)                          \
    do {                                         \
        Status _st = (expr);                     \
        if (!_st.ok()) {                         \
            return fail(err, std::move(_st));    \
        }                                        \
    } while (0)

} // namespace

bool env_value_disables(const char* v) noexcept {
    if (v == nullptr) {
        return false;
    }
    static constexpr const char* kDisable[] = {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On"};
    for (const char* s : kDisable) {
        if (std::strcmp(v, s) == 0) {
            return true;
        }
    }
    return false;
}

bool tc_fp8_enabled() noexcept {
    return !env_value_disables(std::getenv(kTcDisableEnv));
}

bool prewarm_fp8row_gemm(CudaStream& s, uint32_t rows, uint32_t n, uint32_t k, Status* err) {
    reset(err);
    if (!tc_fp8_enabled() || rows < kMmaMinRows || rows > 65535u || n == 0u || k == 0u || (k % 16u) != 0u ||
        (n % 16u) != 0u) {
        return false;
    }
    LtDescs    d;
    LtPrepared prep;
    QW4FM_TRY(prepare_lt_fp8_f32(as_stream(s.raw_stream()), nullptr, nullptr, nullptr, rows, n, k, &d, &prep));
    return prep.ready;
}

bool fp8row_gemm_mma(CudaStream& s, const Fp8RowGemvArgs& a, Status* err) {
    reset(err);
    if (!tc_fp8_enabled() || a.rows < kMmaMinRows) {
        return false;
    }
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4FM_REQUIRE(a.n > 0u && a.k > 0u, "fp8row_gemm_mma: empty shape");
    QW4FM_REQUIRE(xs >= a.k && ys >= a.n, "fp8row_gemm_mma: stride smaller than row");
    QW4FM_REQUIRE(!(a.hc_fuse && a.out_f32), "fp8row_gemm_mma: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4FM_REQUIRE(has(a.w, uint64_t(a.n) * a.k), "fp8row_gemm_mma: weight view too small");
    QW4FM_REQUIRE(has(a.row_scale, uint64_t(a.n) * 4u), "fp8row_gemm_mma: row_scale view too small");
    QW4FM_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2u)), "fp8row_gemm_mma: x view too small");
    QW4FM_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "fp8row_gemm_mma: y view too small");
    if (a.hc_fuse) {
        QW4FM_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "fp8row_gemm_mma: hc_count out of range");
        QW4FM_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2u)), "fp8row_gemm_mma: hc_x view too small");
        QW4FM_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2u)), "fp8row_gemm_mma: hc_inj view too small");
    }
    if (!a.x_fp8.valid() || !a.x_scale.valid() || !a.raw_f32.valid()) {
        return false; // scratch not provided: clean fallback
    }
    QW4FM_REQUIRE(has(a.x_fp8, uint64_t(a.rows) * a.k), "fp8row_gemm_mma: x_fp8 scratch too small");
    QW4FM_REQUIRE(has(a.x_scale, uint64_t(a.rows) * 4u), "fp8row_gemm_mma: x_scale scratch too small");
    QW4FM_REQUIRE(has(a.raw_f32, uint64_t(a.rows) * a.n * 4u), "fp8row_gemm_mma: raw_f32 scratch too small");

    if (a.rows > 65535u || (a.k % 16u) != 0u || (a.n % 16u) != 0u || (a.x.dev_addr % 2u) != 0u ||
        (a.w.dev_addr % 16u) != 0u || (a.x_fp8.dev_addr % 16u) != 0u || (a.raw_f32.dev_addr % 16u) != 0u ||
        (a.row_scale.dev_addr % 4u) != 0u || (a.x_scale.dev_addr % 4u) != 0u || (a.y.dev_addr % yb) != 0u) {
        return false; // unsupported shape / alignment: clean fallback
    }

    const cudaStream_t st     = as_stream(s.raw_stream());
    const void*        w_ptr  = a.w.dev_ptr<const void>();
    void*              xf_ptr = a.x_fp8.dev_ptr<void>();
    void*              rf_ptr = a.raw_f32.dev_ptr<void>();

    LtDescs    d;
    LtPrepared prep;
    QW4FM_TRY(prepare_lt_fp8_f32(st, w_ptr, xf_ptr, rf_ptr, a.rows, a.n, a.k, &d, &prep));
    if (!prep.ready) {
        return false; // no cuBLASLt FP8 algorithm: nothing was written
    }

    // 1. Dynamic per-row BF16 -> FP8 E4M3 activation quantization (writes scratch only).
    qw4_bf16_to_fp8_row<<<dim3(a.rows), dim3(256), 0, st>>>(a.x.dev_ptr<const uint16_t>(),
                                                             a.x_fp8.dev_ptr<uint8_t>(),
                                                             a.x_scale.dev_ptr<float>(), a.k, xs);
    QW4FM_TRY(last_launch("qw4_bf16_to_fp8_row"));

    // 2. Native SM121 cuBLASLt FP8 TN GEMM -> raw_f32 (writes scratch only).
    const float          alpha = 1.0f;
    const float          beta  = 0.0f;
    const cublasStatus_t ms    = cublasLtMatmul(prep.handle, d.op, &alpha, w_ptr, d.a, xf_ptr, d.b, &beta, rf_ptr, d.c,
                                                rf_ptr, d.c, &prep.algo.algo, prep.ws.ptr,
                                                static_cast<size_t>(prep.ws.bytes), st);
    if (ms == CUBLAS_STATUS_NOT_SUPPORTED) {
        return false; // nothing caller-visible was written
    }
    if (ms != CUBLAS_STATUS_SUCCESS) {
        return fail(err, lt_err(ms, "fp8row_gemm_mma: cublasLtMatmul"));
    }
    QW4FM_TRY(last_launch("fp8row_gemm_mma: cublasLtMatmul"));

    // 3. Scaled epilogue (+ optional HcWrite): the ONLY caller-visible writes.
    Qw4Fp8EpilogueParams ep{};
    ep.rows          = a.rows;
    ep.n             = a.n;
    ep.y_stride      = ys;
    ep.out_f32       = a.out_f32 ? 1u : 0u;
    ep.hc_fuse       = a.hc_fuse ? 1u : 0u;
    ep.hc_count      = a.hc_count;
    ep.hc_row_stride = hs;
    ep.inj_stride    = is;
    qw4_fp8row_epilogue<<<dim3(q4::qw4_ceil_div(a.n, 256u), a.rows), dim3(256), 0, st>>>(
        a.raw_f32.dev_ptr<const float>(), a.x_scale.dev_ptr<const float>(), a.row_scale.dev_ptr<const float>(),
        a.y.dev_ptr<void>(), a.hc_fuse ? a.hc_x.dev_ptr<uint16_t>() : nullptr,
        a.hc_fuse ? a.hc_inj.dev_ptr<const uint16_t>() : nullptr, ep);
    QW4FM_TRY(last_launch("qw4_fp8row_epilogue"));
    return true;
}

void release_resources() noexcept {
    LtState& S = lt_state();
    std::lock_guard<std::mutex> lk(S.mu);
    for (auto& kv : S.workspaces) {
        if (kv.second.ptr != nullptr) {
            int cur = 0;
            if (cudaGetDevice(&cur) == cudaSuccess && cur != kv.first.first) {
                (void)cudaSetDevice(kv.first.first);
                (void)cudaFree(kv.second.ptr);
                (void)cudaSetDevice(cur);
            } else {
                (void)cudaFree(kv.second.ptr);
            }
        }
    }
    S.workspaces.clear();
    for (auto& kv : S.handles) {
        (void)cublasLtDestroy(kv.second);
    }
    S.handles.clear();
    S.algos.clear();
    (void)cudaGetLastError();
}

#undef QW4FM_REQUIRE
#undef QW4FM_TRY

} // namespace stator::qwen4::fp8row
