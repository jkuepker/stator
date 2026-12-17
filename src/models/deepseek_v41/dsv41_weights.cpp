// src/models/deepseek_v41/dsv41_weights.cpp — DeepSeek-V4.1 per-rank `.stator` v2 bundle -> POD device views
// (see dsv41_weights.hpp for the residency model and the tensor-name contract).

#include "dsv41_weights.hpp"

#include "format/bundle_mmap.hpp"  // stator::BundleMmap / TensorEntry / BundleLoadOptions (src/format, format lane)

#include "stator/cuda_ctx.hpp"

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace stator::deepseek_v41 {

namespace {

#define DS41_TRY(expr)                    \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

Status werr(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "dsv41 weights: " + msg); }

constexpr uint64_t kNormAlign = 256;
constexpr uint64_t kBankAlign = 4096;

uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

uint64_t dtype_bytes(DType d) noexcept {
    switch (d) {
        case DType::F32:
        case DType::I32:
        case DType::U32: return 4;
        case DType::BF16:
        case DType::F16:
        case DType::I16: return 2;
        case DType::U64: return 8;
        default: return 1;
    }
}

uint64_t numel(const StatorTensorDesc& d) noexcept {
    if (d.ndim == 0) return 1;
    uint64_t n = 1;
    for (uint32_t i = 0; i < d.ndim && i < 4u; ++i) n *= d.shape[i];
    return n;
}

DType dtype_of(const TensorEntry* e) noexcept { return static_cast<DType>(e->desc.dtype); }

// ---- exact scalar conversions ---------------------------------------------------------------------------------------
float bits_to_f32(uint32_t b) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

uint32_t f32_to_bits(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return bits_to_f32(sign);
        const float v = std::ldexp(static_cast<float>(mant), -24);  // exact subnormal
        return sign != 0 ? -v : v;
    }
    if (exp == 31u) return bits_to_f32(sign | 0x7F800000u | (mant << 13));
    return bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

float bf16_to_f32(uint16_t b) noexcept { return bits_to_f32(static_cast<uint32_t>(b) << 16); }

uint16_t f32_to_bf16(float f) noexcept {
    const uint32_t b = f32_to_bits(f);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((b >> 16) | 0x0040u);  // quiet NaN, sign kept
    const uint32_t rounding = 0x7FFFu + ((b >> 16) & 1u);
    return static_cast<uint16_t>((b + rounding) >> 16);
}

uint16_t f32_to_f16(float f) noexcept {
    const uint32_t x    = f32_to_bits(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t ax   = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u : 0u));
    if (ax >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);  // >= 65520 rounds (RNE) to inf
    if (ax < 0x38800000u) {                                                // below 2^-14: subnormal half
        const double scaled = static_cast<double>(bits_to_f32(ax)) * 16777216.0;  // exact (* 2^24)
        const double r = std::nearbyint(scaled);                                     // RNE (default mode)
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(r));
    }
    uint32_t h = (((ax >> 23) - 112u) << 10) | ((ax & 0x7FFFFFu) >> 13);
    const uint32_t rem = ax & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0)) ++h;
    return static_cast<uint16_t>(sign | h);
}

// Element i of a host copy of an F32 / BF16 / F16 tensor, as F32.
float load_elem(const uint8_t* p, DType d, uint64_t i) noexcept {
    if (d == DType::F32) {
        float f = 0.0f;
        std::memcpy(&f, p + i * 4u, 4u);
        return f;
    }
    uint16_t h = 0;
    std::memcpy(&h, p + i * 2u, 2u);
    return d == DType::BF16 ? bf16_to_f32(h) : f16_to_f32(h);
}

// fp32(bf16(x)) of element i (identity for BF16 sources, RNE otherwise).
float load_elem_as_bf16(const uint8_t* p, DType d, uint64_t i) noexcept {
    if (d == DType::BF16) {
        uint16_t h = 0;
        std::memcpy(&h, p + i * 2u, 2u);
        return bf16_to_f32(h);
    }
    return bf16_to_f32(f32_to_bf16(load_elem(p, d, i)));
}

bool is_float_dtype(DType d) noexcept { return d == DType::F32 || d == DType::BF16 || d == DType::F16; }

} // namespace

std::string dsv41_layer_prefix(uint32_t layer) { return "layers." + std::to_string(layer) + "."; }
std::string dsv41_mtp_prefix(uint32_t block) { return "mtp." + std::to_string(block) + "."; }

Dsv41Weights::Dsv41Weights() = default;
Dsv41Weights::~Dsv41Weights() = default;

const BundleInfo& Dsv41Weights::info() const noexcept { return bundle_->info(); }
uint64_t Dsv41Weights::wired_bytes() const noexcept { return bundle_ ? bundle_->wired_mapped_bytes() : 0u; }

// =====================================================================================================================
// Loader
// =====================================================================================================================
struct Dsv41Weights::Loader {
    enum class JobKind : uint8_t { Convert, Qk };
    struct NormJob {
        JobKind            kind   = JobKind::Convert;
        const TensorEntry* src    = nullptr;
        const TensorEntry* src2   = nullptr;  // Qk: k_weight
        DType              target = DType::F32;
        uint64_t           elems  = 0;
        BufferView*        dst    = nullptr;
        uint64_t           offset = 0;
        std::string        name;
    };

    CudaDevice&        dev;
    CudaStream&        stream;
    const Dsv41Config& c;
    Dsv41Weights&      w;
    const BundleMmap&  b;
    std::vector<NormJob> jobs;
    uint64_t             norm_total = 0;

    Loader(CudaDevice& d, CudaStream& s, const Dsv41Config& cfg, Dsv41Weights& wt, const BundleMmap& bm)
        : dev(d), stream(s), c(cfg), w(wt), b(bm) {}

    const TensorEntry* find(const std::string& name) const noexcept { return b.find_tensor(name); }

    const TensorEntry* find_any(std::initializer_list<std::string> names) const noexcept {
        for (const std::string& n : names) {
            if (const TensorEntry* e = b.find_tensor(n); e != nullptr) return e;
        }
        return nullptr;
    }

    Status need_any(std::initializer_list<std::string> names, const TensorEntry** out) const {
        const TensorEntry* e = find_any(names);
        if (e == nullptr) return werr("missing tensor " + *names.begin());
        if (!e->data.valid()) return werr("tensor has no payload: " + *names.begin());
        *out = e;
        return Status::Ok();
    }

    Status read_host(const TensorEntry* e, std::vector<uint8_t>* out) {
        const uint64_t bytes = e->desc.byte_length;
        out->resize(static_cast<size_t>(bytes));
        if (bytes == 0) return Status::Ok();
        if (e->data.host_ptr != nullptr) {
            std::memcpy(out->data(), e->data.host_ptr, static_cast<size_t>(bytes));
            return Status::Ok();
        }
        DS41_TRY(stream.copy_d2h_async(out->data(), e->data, bytes));
        return stream.synchronize();
    }

    // ---- EXL3 -------------------------------------------------------------------------------------------------------
    // Optional `<base>.mul1` companion (pack_dsv41.py: I32 scalar `[]` or `[1]`, replicated): must be 0x83DCD12D.
    Status check_mul1(const std::string& base, uint32_t* out) {
        const TensorEntry* m = find(base + ".mul1");
        if (m == nullptr) return Status::Ok();
        if ((dtype_of(m) != DType::I32 && dtype_of(m) != DType::U32) || m->desc.byte_length != 4u || !m->data.valid()) {
            return werr(base + ".mul1: expected a 4-byte I32 / U32 scalar");
        }
        uint32_t v = 0;
        if (m->data.host_ptr != nullptr) {
            std::memcpy(&v, m->data.host_ptr, 4u);
        } else {
            DS41_TRY(stream.copy_d2h_async(&v, m->data, 4u));
            DS41_TRY(stream.synchronize());
        }
        if (v != kExl3Mul1Const) return werr(base + ".mul1: codebook is not mul1 (0x83DCD12D)");
        *out = v;
        return Status::Ok();
    }

    Status exl3(const std::string& prefix, uint32_t expect_k, uint32_t expect_n, Exl3MatrixView* out) {
        const TensorEntry* tr = find(prefix + ".trellis");
        const TensorEntry* su = find(prefix + ".suh");
        const TensorEntry* sv = find(prefix + ".svh");
        if (tr == nullptr || su == nullptr || sv == nullptr) {
            return werr("missing EXL3 tensor " + prefix + ".{trellis,suh,svh}");
        }
        if (dtype_of(tr) != DType::I16 || tr->desc.ndim != 3 || dtype_of(su) != DType::F16 ||
            dtype_of(sv) != DType::F16) {
            return werr(prefix + ": expected trellis I16 [K/16, N/16, 8*k2], suh / svh F16");
        }
        const uint64_t K = numel(su->desc), N = numel(sv->desc);
        const uint64_t w3 = tr->desc.shape[2];
        if (tr->desc.shape[0] * 16u != K || tr->desc.shape[1] * 16u != N || (w3 % 8u) != 0 || w3 / 8u < 2u ||
            w3 / 8u > 16u || (K % kExl3HadamardBlock) != 0 || (N % kExl3HadamardBlock) != 0 ||
            tr->desc.byte_length != (K / 16u) * (N / 16u) * w3 * 2u || su->desc.byte_length != K * 2u ||
            sv->desc.byte_length != N * 2u) {
            return werr(prefix + ": inconsistent EXL3 shapes (K=" + std::to_string(K) + ", N=" + std::to_string(N) +
                        ", tile words=" + std::to_string(w3) + ")");
        }
        if ((expect_k != 0 && K != expect_k) || (expect_n != 0 && N != expect_n)) {
            return werr(prefix + ": expected K=" + std::to_string(expect_k) + " N=" + std::to_string(expect_n) +
                        ", got K=" + std::to_string(K) + " N=" + std::to_string(N));
        }
        if (!tr->data.valid() || !su->data.valid() || !sv->data.valid()) return werr(prefix + ": empty EXL3 payload");
        uint32_t mul1 = kExl3Mul1Const;
        DS41_TRY(check_mul1(prefix, &mul1));
        Exl3MatrixView v{};
        v.trellis = tr->data;
        v.suh     = su->data;
        v.svh     = sv->data;
        v.k       = static_cast<uint32_t>(K);
        v.n       = static_cast<uint32_t>(N);
        v.k2      = static_cast<uint32_t>(w3 / 8u);
        v.mul1    = mul1;
        *out = v;
        return Status::Ok();
    }

    // Routed expert bank `prefix + "ffn.experts."` projection `proj` with per-expert dims K x N.
    Status bank(const std::string& prefix, const char* proj, uint32_t E, uint32_t K, uint32_t N,
                Exl3ExpertBankView* out) {
        const std::string sp = prefix + "ffn.experts." + proj;
        // (a) packer-stacked [E, ...] tensors.
        if (const TensorEntry* tr = find(sp + ".trellis"); tr != nullptr) {
            const TensorEntry* su = find(sp + ".suh");
            const TensorEntry* sv = find(sp + ".svh");
            if (su == nullptr || sv == nullptr) return werr(sp + ": stacked bank missing suh / svh");
            if (dtype_of(tr) != DType::I16 || tr->desc.ndim != 4 || tr->desc.shape[0] != E ||
                tr->desc.shape[1] * 16u != K || tr->desc.shape[2] * 16u != N || (tr->desc.shape[3] % 8u) != 0 ||
                dtype_of(su) != DType::F16 || dtype_of(sv) != DType::F16 || numel(su->desc) != uint64_t(E) * K ||
                numel(sv->desc) != uint64_t(E) * N || !tr->data.valid() || !su->data.valid() || !sv->data.valid()) {
                return werr(sp + ": stacked bank must be trellis I16 [E, K/16, N/16, 8*k2], suh F16 [E, K], svh F16 "
                                 "[E, N] (E=" + std::to_string(E) + ", K=" + std::to_string(K) +
                            ", N=" + std::to_string(N) + ")");
            }
            const uint64_t w3 = tr->desc.shape[3];
            if (tr->desc.byte_length != uint64_t(E) * (K / 16u) * (N / 16u) * w3 * 2u || w3 / 8u < 2u ||
                w3 / 8u > 16u) {
                return werr(sp + ": stacked trellis byte length mismatch");
            }
            uint32_t mul1 = kExl3Mul1Const;
            DS41_TRY(check_mul1(sp, &mul1));
            Exl3ExpertBankView v{};
            v.trellis     = tr->data;
            v.suh         = su->data;
            v.svh         = sv->data;
            v.num_experts = E;
            v.k           = K;
            v.n           = N;
            v.k2          = static_cast<uint32_t>(w3 / 8u);
            v.mul1        = mul1;
            *out = v;
            ++w.zero_copy_banks_;
            return Status::Ok();
        }
        // (b) per-expert tensors.
        std::vector<Exl3MatrixView> ex(E);
        for (uint32_t e = 0; e < E; ++e) {
            DS41_TRY(exl3(prefix + "ffn.experts." + std::to_string(e) + "." + proj, K, N, &ex[e]));
            if (ex[e].k2 != ex[0].k2) return werr(sp + ": experts disagree on EXL3 bit width");
        }
        const uint64_t tb = ex[0].trellis.size, ub = ex[0].suh.size, vb = ex[0].svh.size;
        bool contiguous = true;
        for (uint32_t e = 1; e < E && contiguous; ++e) {
            contiguous = ex[e].trellis.dev_addr == ex[0].trellis.dev_addr + uint64_t(e) * tb &&
                         ex[e].suh.dev_addr == ex[0].suh.dev_addr + uint64_t(e) * ub &&
                         ex[e].svh.dev_addr == ex[0].svh.dev_addr + uint64_t(e) * vb &&
                         ex[e].trellis.buffer == ex[0].trellis.buffer && ex[e].suh.buffer == ex[0].suh.buffer &&
                         ex[e].svh.buffer == ex[0].svh.buffer;
        }
        Exl3ExpertBankView v{};
        v.num_experts = E;
        v.k           = K;
        v.n           = N;
        v.k2          = ex[0].k2;
        v.mul1        = ex[0].mul1;
        if (contiguous) {
            v.trellis = ex[0].trellis.slice(0, uint64_t(E) * tb);
            v.suh     = ex[0].suh.slice(0, uint64_t(E) * ub);
            v.svh     = ex[0].svh.slice(0, uint64_t(E) * vb);
            ++w.zero_copy_banks_;
        } else {
            const uint64_t off_u = align_up(uint64_t(E) * tb, kBankAlign);
            const uint64_t off_v = off_u + align_up(uint64_t(E) * ub, kBankAlign);
            const uint64_t total = off_v + align_up(uint64_t(E) * vb, kBankAlign);
            DS41_TRY(OomGuard::check_budget(total, OomGuard::recommended_os_reserve_bytes(), "dsv41 expert bank restack"));
            CudaBuffer buf;
            DS41_TRY(dev.alloc_device(total, kBankAlign, &buf));
            v.trellis = buf.view(0, uint64_t(E) * tb);
            v.suh     = buf.view(off_u, uint64_t(E) * ub);
            v.svh     = buf.view(off_v, uint64_t(E) * vb);
            for (uint32_t e = 0; e < E; ++e) {
                DS41_TRY(stream.copy_d2d_async(v.trellis.slice(uint64_t(e) * tb, tb), ex[e].trellis, tb));
                DS41_TRY(stream.copy_d2d_async(v.suh.slice(uint64_t(e) * ub, ub), ex[e].suh, ub));
                DS41_TRY(stream.copy_d2d_async(v.svh.slice(uint64_t(e) * vb, vb), ex[e].svh, vb));
            }
            w.restacked_bytes_ += total;
            w.restacked_.push_back(std::move(buf));
        }
        *out = v;
        return Status::Ok();
    }

    // ---- dtype-normalised parameters (phase 1: plan) ------------------------------------------------------------------
    Status plan(const TensorEntry* e, const std::string& name, DType target, uint64_t elems, BufferView* dst) {
        const DType sd = dtype_of(e);
        if (!is_float_dtype(sd)) return werr(name + ": expected an F32 / BF16 / F16 tensor");
        if (numel(e->desc) != elems || e->desc.byte_length != elems * dtype_bytes(sd)) {
            return werr(name + ": expected " + std::to_string(elems) + " elements, got " +
                        std::to_string(numel(e->desc)));
        }
        if (sd == target) {
            *dst = e->data;  // already the kernel dtype: use in place
            return Status::Ok();
        }
        NormJob j;
        j.kind   = JobKind::Convert;
        j.src    = e;
        j.target = target;
        j.elems  = elems;
        j.dst    = dst;
        j.offset = norm_total;
        j.name   = name;
        norm_total = align_up(norm_total + elems * dtype_bytes(target), kNormAlign);
        jobs.push_back(std::move(j));
        return Status::Ok();
    }

    Status param(std::initializer_list<std::string> names, DType target, uint64_t elems, BufferView* dst) {
        const TensorEntry* e = nullptr;
        DS41_TRY(need_any(names, &e));
        return plan(e, *names.begin(), target, elems, dst);
    }

    Status plan_qk(const std::string& p, BufferView* dst) {
        const TensorEntry* q = nullptr;
        const TensorEntry* k = nullptr;
        DS41_TRY(need_any({p + "engram.q_weight", p + "engram.q_weight.weight"}, &q));
        DS41_TRY(need_any({p + "engram.k_weight", p + "engram.k_weight.weight"}, &k));
        const uint64_t elems = uint64_t(c.hc_mult) * c.hidden_size;
        for (const TensorEntry* e : {q, k}) {
            const DType sd = dtype_of(e);
            if (!is_float_dtype(sd) || numel(e->desc) != elems || e->desc.byte_length != elems * dtype_bytes(sd)) {
                return werr(p + "engram.{q,k}_weight: expected float [4, D]");
            }
        }
        NormJob j;
        j.kind   = JobKind::Qk;
        j.src    = q;
        j.src2   = k;
        j.target = DType::F32;
        j.elems  = elems;
        j.dst    = dst;
        j.offset = norm_total;
        j.name   = p + "engram.qk";
        norm_total = align_up(norm_total + elems * 4u, kNormAlign);
        jobs.push_back(std::move(j));
        return Status::Ok();
    }

    // Plain F16 / BF16 [N, K] linear used in place.
    Status plain(const std::string& name, uint64_t elems, BufferView* dst, bool* is_f16) {
        const TensorEntry* e = nullptr;
        DS41_TRY(need_any({name}, &e));
        const DType sd = dtype_of(e);
        if ((sd != DType::F16 && sd != DType::BF16) || numel(e->desc) != elems || e->desc.byte_length != elems * 2u) {
            return werr(name + ": expected an F16 / BF16 [N, K] linear with " + std::to_string(elems) + " elements");
        }
        *dst    = e->data;
        *is_f16 = sd == DType::F16;
        return Status::Ok();
    }

    // ---- phase 2: convert + upload ------------------------------------------------------------------------------------
    Status materialize() {
        if (jobs.empty() || norm_total == 0) return Status::Ok();
        DS41_TRY(dev.alloc_device(norm_total, 4096, &w.normalized_));
        std::vector<uint8_t> blob(static_cast<size_t>(norm_total), 0u);
        std::vector<uint8_t> a, b2;
        for (const NormJob& j : jobs) {
            DS41_TRY(read_host(j.src, &a));
            uint8_t* o = blob.data() + j.offset;
            const DType sd = dtype_of(j.src);
            if (j.kind == JobKind::Qk) {
                DS41_TRY(read_host(j.src2, &b2));
                const DType kd = dtype_of(j.src2);
                for (uint64_t i = 0; i < j.elems; ++i) {
                    const float v = load_elem_as_bf16(a.data(), sd, i) * load_elem_as_bf16(b2.data(), kd, i);  // exact
                    std::memcpy(o + i * 4u, &v, 4u);
                }
            } else if (j.target == DType::F32) {
                for (uint64_t i = 0; i < j.elems; ++i) {
                    const float v = load_elem(a.data(), sd, i);
                    std::memcpy(o + i * 4u, &v, 4u);
                }
            } else if (j.target == DType::BF16) {
                for (uint64_t i = 0; i < j.elems; ++i) {
                    const uint16_t h = f32_to_bf16(load_elem(a.data(), sd, i));
                    std::memcpy(o + i * 2u, &h, 2u);
                }
            } else if (j.target == DType::F16) {
                for (uint64_t i = 0; i < j.elems; ++i) {
                    const uint16_t h = f32_to_f16(load_elem(a.data(), sd, i));
                    std::memcpy(o + i * 2u, &h, 2u);
                }
            } else {
                return werr(j.name + ": unsupported normalisation target");
            }
            *j.dst = w.normalized_.view(j.offset, j.elems * dtype_bytes(j.target));
        }
        DS41_TRY(stream.copy_h2d_async(w.normalized_.view(0, norm_total), blob.data(), norm_total));
        return stream.synchronize();  // before `blob` goes out of scope
    }

    // ---- layer binding ------------------------------------------------------------------------------------------------
    Status hc(const std::string& p, const char* site, Dsv41HcWeights* out) {
        const std::string base = p + "hc_" + site + "_";
        const uint64_t D = c.hidden_size;
        DS41_TRY(param({base + "fn", base + "fn.weight"}, DType::F32, uint64_t(kHcMixDim) * c.hc_mult * D, &out->fn));
        DS41_TRY(param({base + "base", base + "base.weight"}, DType::F32, kHcMixDim, &out->base));
        DS41_TRY(param({base + "scale", base + "scale.weight"}, DType::F32, 3u, &out->scale));
        return Status::Ok();
    }

    Status moe(const std::string& p, uint32_t E, uint32_t top_k, Dsv41MoeWeights* m) {
        const uint32_t D = c.hidden_size, I = c.inter_local();
        DS41_TRY(param({p + "ffn.gate.weight"}, DType::BF16, uint64_t(E) * D, &m->gate_w));
        DS41_TRY(param({p + "ffn.gate.bias"}, DType::F32, E, &m->gate_b));
        DS41_TRY(bank(p, "w1", E, D, I, &m->w1));
        DS41_TRY(bank(p, "w3", E, D, I, &m->w3));
        DS41_TRY(bank(p, "w2", E, I, D, &m->w2));
        DS41_TRY(exl3(p + "ffn.shared_experts.w1", D, I, &m->sh_w1));
        DS41_TRY(exl3(p + "ffn.shared_experts.w3", D, I, &m->sh_w3));
        DS41_TRY(exl3(p + "ffn.shared_experts.w2", I, D, &m->sh_w2));
        m->num_experts = E;
        m->top_k       = top_k;
        return Status::Ok();
    }

    // Attention common to backbone and DSpark blocks (projections, norms, sink, grouped output).
    Status attn_core(const std::string& p, Dsv41AttnWeights* a) {
        const uint32_t D = c.hidden_size, Hd = c.head_dim, QL = c.q_lora_rank;
        const uint32_t G = c.local_groups();
        DS41_TRY(exl3(p + "attn.wq_a", D, QL, &a->wq_a));
        DS41_TRY(param({p + "attn.q_norm.weight"}, DType::F32, QL, &a->q_norm));
        DS41_TRY(exl3(p + "attn.wq_b", QL, c.local_heads() * Hd, &a->wq_b));
        DS41_TRY(exl3(p + "attn.wkv", D, Hd, &a->wkv));
        DS41_TRY(param({p + "attn.kv_norm.weight"}, DType::F32, Hd, &a->kv_norm));
        DS41_TRY(param({p + "attn.attn_sink", p + "attn.attn_sink.weight"}, DType::F32, c.local_heads(), &a->attn_sink));
        a->wo_a.resize(G);
        for (uint32_t j = 0; j < G; ++j) {
            const std::string global_name = p + "attn.wo_a.slice." + std::to_string(c.tp_rank * G + j);
            const std::string local_name  = p + "attn.wo_a.slice." + std::to_string(j);
            const std::string name = find(global_name + ".trellis") != nullptr ? global_name : local_name;
            DS41_TRY(exl3(name, kOGroupInDim, c.o_lora_rank, &a->wo_a[j]));
        }
        DS41_TRY(exl3(p + "attn.wo_b", G * c.o_lora_rank, D, &a->wo_b));
        return Status::Ok();
    }

    Status layer(uint32_t l, Dsv41LayerWeights* L) {
        const std::string p = dsv41_layer_prefix(l);
        const uint64_t D = c.hidden_size;
        const LayerTopology& t = c.topo[l];
        DS41_TRY(param({p + "attn_norm.weight"}, DType::F32, D, &L->attn_norm));
        DS41_TRY(param({p + "ffn_norm.weight"}, DType::F32, D, &L->ffn_norm));
        DS41_TRY(hc(p, "attn", &L->hc_attn));
        DS41_TRY(hc(p, "ffn", &L->hc_ffn));
        Dsv41AttnWeights& a = L->attn;
        DS41_TRY(attn_core(p, &a));
        if (t.role == LayerAttnRole::Full && t.kv_source == static_cast<int32_t>(l)) {
            const uint64_t Hd = c.head_dim;
            DS41_TRY(plain(p + "attn.compressor.wkv.weight", Hd * D, &a.comp_wkv, &a.comp_wkv_f16));
            if (t.compress_ratio == 2u) {
                DS41_TRY(plain(p + "attn.compressor.wgate.weight", Hd * D, &a.comp_wgate, &a.comp_wgate_f16));
            }
            DS41_TRY(param({p + "attn.compressor.norm.weight"}, DType::F32, Hd, &a.comp_norm));
            DS41_TRY(param({p + "attn.indexer.wk.weight"}, DType::F16, uint64_t(c.index_head_dim) * Hd, &a.idx_wk));
            DS41_TRY(param({p + "attn.indexer.k_norm.weight"}, DType::F32, c.index_head_dim, &a.idx_knorm));
        }
        if (t.index_source == static_cast<int32_t>(l)) {
            DS41_TRY(exl3(p + "attn.indexer.wq_b", c.q_lora_rank, c.index_n_heads * c.index_head_dim, &a.idx_wq_b));
            DS41_TRY(param({p + "attn.indexer.weights_proj.weight"}, DType::BF16, uint64_t(c.index_n_heads) * D,
                           &a.idx_wproj));
        }
        DS41_TRY(moe(p, c.n_routed_experts, c.num_experts_per_tok, &L->moe));
        for (uint32_t el : c.engram_layer_ids) {
            if (el != l) continue;
            L->has_engram = true;
            const uint64_t E_in = uint64_t(c.engram_cols()) * c.engram_head_dim;  // 6144
            DS41_TRY(plain(p + "engram.wkv.weight", uint64_t(5u) * D * E_in, &L->engram.wkv, &L->engram.wkv_f16));
            DS41_TRY(plan_qk(p, &L->engram.qk));
        }
        return Status::Ok();
    }

    Status dspark_block(uint32_t bi, Dsv41LayerWeights* L) {
        const std::string p = dsv41_mtp_prefix(bi);
        const uint64_t D = c.hidden_size;
        DS41_TRY(param({p + "attn_norm.weight"}, DType::F32, D, &L->attn_norm));
        DS41_TRY(param({p + "ffn_norm.weight"}, DType::F32, D, &L->ffn_norm));
        DS41_TRY(hc(p, "attn", &L->hc_attn));
        DS41_TRY(hc(p, "ffn", &L->hc_ffn));
        DS41_TRY(attn_core(p, &L->attn));
        DS41_TRY(moe(p, c.dspark_n_routed_experts, c.dspark_num_experts_per_tok, &L->moe));
        return Status::Ok();
    }

    Status bind_all(const Dsv41WeightOptions& opts) {
        const uint64_t D = c.hidden_size;
        // Trunk.
        {
            const TensorEntry* e = nullptr;
            DS41_TRY(need_any({"embed.weight"}, &e));
            if (dtype_of(e) != DType::BF16 || numel(e->desc) != uint64_t(c.vocab_local()) * D ||
                e->desc.byte_length != uint64_t(c.vocab_local()) * D * 2u) {
                return werr("embed.weight: expected BF16 [V_local, D]");
            }
            w.embed = e->data;
        }
        DS41_TRY(exl3("head", c.hidden_size, c.vocab_local(), &w.head));
        DS41_TRY(param({"norm.weight"}, DType::F32, D, &w.final_norm));
        for (uint32_t l = 0; l < c.num_layers; ++l) DS41_TRY(layer(l, &w.layers[l]));

        // DSpark.
        Dsv41DsparkWeights& ds = w.dspark;
        const bool present = opts.load_dspark && c.dspark_num_layers > 0 &&
                             find(dsv41_mtp_prefix(0) + "attn.wq_a.trellis") != nullptr;
        if (opts.require_dspark && !present) return werr("spec dspark requires mtp.* tensors");
        ds.present = present;
        if (!present) {
            ds.blocks.clear();
            return Status::Ok();
        }
        for (uint32_t bi = 0; bi < c.dspark_num_layers; ++bi) DS41_TRY(dspark_block(bi, &ds.blocks[bi]));
        const std::string p0 = dsv41_mtp_prefix(0);
        const std::string pl = dsv41_mtp_prefix(c.dspark_num_layers - 1u);
        DS41_TRY(exl3(p0 + "main_proj", 3u * c.hidden_size, c.hidden_size, &ds.main_proj));
        DS41_TRY(param({p0 + "main_norm.weight"}, DType::F32, D, &ds.main_norm));
        DS41_TRY(param({pl + "norm.weight"}, DType::F32, D, &ds.final_norm));
        const uint64_t mv = uint64_t(c.vocab_size) * c.dspark_markov_rank;
        DS41_TRY(param({pl + "markov_head.markov_w1.weight", pl + "markov_head.embed.weight"}, DType::BF16, mv,
                       &ds.markov_w1));
        DS41_TRY(param({pl + "markov_head.markov_w2.weight", pl + "markov_head.head.weight"}, DType::BF16, mv,
                       &ds.markov_w2));
        DS41_TRY(param({pl + "confidence_head.proj.weight"}, DType::F32, D + c.dspark_markov_rank, &ds.conf_w));
        return Status::Ok();
    }
};

// =====================================================================================================================
// Dsv41Weights::load
// =====================================================================================================================
Status Dsv41Weights::load(CudaDevice& dev, CudaStream& stream, const std::string& bundle_path, const Dsv41Config& cfg,
                          const Dsv41WeightOptions& opts, std::unique_ptr<Dsv41Weights>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "dsv41 weights: null out");
    out->reset();
    if (cfg.topo.size() != cfg.num_layers) {
        return Status::Err(ErrorCode::InvalidArgument, "dsv41 weights: config is not finalized (topology missing)");
    }
    std::unique_ptr<Dsv41Weights> w(new Dsv41Weights());
    BundleLoadOptions bo{};
    bo.verify_xxh64_checksums = opts.verify_checksums;
    bo.require_nonzero_blake3 = false;
    bo.wire_weights_on_start  = opts.wire_weights_on_start;
    DS41_TRY(BundleMmap::load(bundle_path, &dev, bo, &w->bundle_));
    const BundleInfo& info = w->bundle_->info();
    if (info.family != ModelFamily::DeepSeekV41 || info.format_version != kFormatVersionV2) {
        return werr("bundle is not a DeepSeek-V4.1 v2 bundle");
    }
    w->model_fp_ = info.model_fp;

    // Size every container BEFORE planning: NormJob::dst points into these vectors.
    w->layers.resize(cfg.num_layers);
    w->dspark.blocks.resize(cfg.dspark_num_layers);

    Loader ld(dev, stream, cfg, *w, *w->bundle_);
    DS41_TRY(ld.bind_all(opts));
    DS41_TRY(ld.materialize());
    DS41_TRY(stream.synchronize());  // restack D2D copies complete before first use
    *out = std::move(w);
    return Status::Ok();
}

} // namespace stator::deepseek_v41
