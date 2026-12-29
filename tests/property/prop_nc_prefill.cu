// tests/property/prop_nc_prefill.cu — Standalone GPU unit + deterministic-seed randomized property suite verifying
// NemoChonk's sm_121a Tensor Core prefill kernels (`nc_dsa_mqa_prefill_mma` and `nc_gdp_householder_prefill_wy`)
// against the IEEE-strict exact references (`nc_dsa_sparse_mqa` and `launch_gdp_householder_step`).
//
// Uses `prop_runner.hpp` (`--seed`, `--trials`, `STATOR_PROP_SEED`, `STATOR_PROP_TRIALS`).
// Exit codes: 0 = all pass, 1 = failure, 77 = SKIP (no CUDA device).

#include "prop_runner.hpp"

#include "models/nemochonk/kernels/nc_dsa_gdp_prefill.hpp"
#include "models/nemochonk/kernels/nc_dsa_moe.hpp"
#include "models/nemochonk/kernels/nc_wide_gdp.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::nemochonk;
using stator::prop::Config;
using stator::prop::Rng;

namespace {

inline uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline double unit_d(Rng& rng) { return double(rng.next_u64() >> 11) * (1.0 / 9007199254740992.0); }
inline float  unif(Rng& rng, float lo, float hi) { return lo + (hi - lo) * static_cast<float>(unit_d(rng)); }

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float lo = -1.2f, float hi = 1.2f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f2bf(unif(rng, lo, hi));
    return v;
}

std::vector<float> rand_f32(Rng& rng, size_t n, float lo = -1.2f, float hi = 1.2f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = unif(rng, lo, hi);
    return v;
}

struct ErrStats {
    float  max_abs    = 0.0f;
    double rel_l2     = 0.0;
    bool   non_finite = false;
};

ErrStats compare_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    ErrStats e;
    double   num = 0.0;
    double   den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = bf2f(got[i]);
        const float r = bf2f(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            e.non_finite = true;
            continue;
        }
        const float d = std::fabs(g - r);
        if (d > e.max_abs) e.max_abs = d;
        num += double(d) * double(d);
        den += double(r) * double(r);
    }
    e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

ErrStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats e;
    double   num = 0.0;
    double   den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            e.non_finite = true;
            continue;
        }
        const float d = std::fabs(g - r);
        if (d > e.max_abs) e.max_abs = d;
        num += double(d) * double(d);
        den += double(r) * double(r);
    }
    e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

class DevBuf {
public:
    Status alloc(CudaDevice& dev, uint64_t bytes) {
        logical_size_ = bytes;
        return dev.alloc_device(std::max<uint64_t>(bytes, 16u), 256u, &buf_);
    }
    template <class T>
    Status upload(CudaDevice& dev, CudaStream& st, const std::vector<T>& host) {
        const uint64_t bytes = uint64_t(host.size()) * sizeof(T);
        Status         s     = alloc(dev, bytes);
        if (!s.ok()) return s;
        if (bytes == 0u) return Status::Ok();
        return st.copy_h2d_async(buf_.view(0, bytes), host.data(), bytes);
    }
    Status alloc_zero(CudaDevice& dev, CudaStream& st, uint64_t bytes) {
        Status s = alloc(dev, bytes);
        if (!s.ok()) return s;
        return st.memset_async(buf_.view(0, buf_.size), 0, buf_.size);
    }
    Status alloc_fill(CudaDevice& dev, CudaStream& st, uint64_t bytes, int byte_val) {
        Status s = alloc(dev, bytes);
        if (!s.ok()) return s;
        return st.memset_async(buf_.view(0, buf_.size), byte_val, buf_.size);
    }
    template <class T>
    Status download(CudaStream& st, std::vector<T>* host, size_t count) const {
        host->resize(count);
        if (count == 0u) return st.synchronize();
        Status s = st.copy_d2h_async(host->data(), buf_.view(0, uint64_t(count) * sizeof(T)),
                                     uint64_t(count) * sizeof(T));
        if (!s.ok()) return s;
        return st.synchronize();
    }
    BufferView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const noexcept {
        if (off >= logical_size_) return {};
        return buf_.view(off, std::min<uint64_t>(len, logical_size_ - off));
    }

private:
    CudaBuffer buf_;
    uint64_t   logical_size_ = 0u;
};

#define PROP_OK(expr)                                \
    do {                                             \
        const ::stator::Status _ps = (expr);         \
        if (!_ps.ok()) {                             \
            if (why != nullptr) *why = _ps.message;  \
            return false;                            \
        }                                            \
    } while (0)

// =====================================================================================================================
// Shared DSA verification helper (builds paged KV via `nc_dsa_kv_cache_write`, runs MMA vs exact reference)
// =====================================================================================================================
struct DsaCase {
    uint32_t num_tokens         = 16u;
    uint32_t num_q_heads        = 16u;
    uint32_t page_tokens        = 32u;
    uint32_t num_slots          = 2u;
    uint32_t kv_len_per_slot    = 64u;
    uint32_t index_topk         = 32u;
    bool     kv_fp8             = true;
    bool     use_sparse         = true;
    bool     include_padding    = false;
    bool     include_bad_topk   = false;
    bool     include_bad_pages  = false;
    float    attn_scale         = 0.0625f;
    uint64_t seed               = 1u;
};

bool run_dsa_compare(CudaDevice& dev, CudaStream& st, const DsaCase& c, std::string* why) {
    Rng            rng(c.seed);
    const uint32_t hd       = 256u;
    const uint32_t idx_hd   = 128u;
    const uint32_t maxp     = (c.kv_len_per_slot + c.page_tokens - 1u) / c.page_tokens;
    const uint32_t num_pg   = c.num_slots * maxp + 2u;
    const uint64_t kv_rows  = uint64_t(num_pg) * c.page_tokens;

    // Randomize page table permutation so logical pages are non-contiguous in physical memory.
    std::vector<int32_t> pool(num_pg);
    std::iota(pool.begin(), pool.end(), 0);
    for (uint32_t i = num_pg; i > 1u; --i) {
        std::swap(pool[i - 1u], pool[static_cast<size_t>(rng.below(i))]);
    }
    std::vector<int32_t> page_table(size_t(c.num_slots) * maxp, -1);
    for (uint32_t s = 0u; s < c.num_slots; ++s) {
        for (uint32_t p = 0u; p < maxp; ++p) {
            page_table[size_t(s) * maxp + p] = pool[size_t(s) * maxp + p];
        }
    }
    if (c.include_bad_pages && maxp >= 2u) {
        page_table[maxp - 1u] = -1;
    }

    // Populate KV slabs using `nc_dsa_kv_cache_write` across all slots x kv_len_per_slot.
    const uint32_t        n_write = c.num_slots * c.kv_len_per_slot;
    std::vector<uint16_t> k_in    = rand_bf16(rng, size_t(n_write) * hd, -1.0f, 1.0f);
    std::vector<uint16_t> v_in    = rand_bf16(rng, size_t(n_write) * hd, -1.0f, 1.0f);
    std::vector<uint16_t> ik_in   = rand_bf16(rng, size_t(n_write) * idx_hd, -0.5f, 0.5f);
    std::vector<int32_t>  w_slot(n_write);
    std::vector<int32_t>  w_pos(n_write);
    for (uint32_t s = 0u; s < c.num_slots; ++s) {
        for (uint32_t p = 0u; p < c.kv_len_per_slot; ++p) {
            const uint32_t idx = s * c.kv_len_per_slot + p;
            w_slot[idx]        = static_cast<int32_t>(s);
            w_pos[idx]         = static_cast<int32_t>(p);
        }
    }

    DevBuf dk_in, dv_in, dik_in, dw_slot, dw_pos, dpt;
    DevBuf dk_slab, dv_slab, dik_slab, dk_sc, dv_sc, dik_sc;
    PROP_OK(dk_in.upload(dev, st, k_in));
    PROP_OK(dv_in.upload(dev, st, v_in));
    PROP_OK(dik_in.upload(dev, st, ik_in));
    PROP_OK(dw_slot.upload(dev, st, w_slot));
    PROP_OK(dw_pos.upload(dev, st, w_pos));
    PROP_OK(dpt.upload(dev, st, page_table));

    const uint64_t kv_elem_bytes = c.kv_fp8 ? 1u : 2u;
    PROP_OK(dk_slab.alloc_zero(dev, st, kv_rows * hd * kv_elem_bytes));
    PROP_OK(dv_slab.alloc_zero(dev, st, kv_rows * hd * kv_elem_bytes));
    PROP_OK(dik_slab.alloc_zero(dev, st, kv_rows * idx_hd * kv_elem_bytes));
    if (c.kv_fp8) {
        PROP_OK(dk_sc.alloc_zero(dev, st, kv_rows * 4u));
        PROP_OK(dv_sc.alloc_zero(dev, st, kv_rows * 4u));
        PROP_OK(dik_sc.alloc_zero(dev, st, kv_rows * 4u));
    }
    PROP_OK(nc_dsa_kv_cache_write(st, dk_in.view(), dv_in.view(), dik_in.view(), dk_slab.view(), dv_slab.view(),
                                  dik_slab.view(), dpt.view(), dw_slot.view(), dw_pos.view(), n_write, maxp,
                                  c.page_tokens, hd, idx_hd, c.kv_fp8 ? dk_sc.view() : BufferView{},
                                  c.kv_fp8 ? dv_sc.view() : BufferView{}, c.kv_fp8 ? dik_sc.view() : BufferView{}));

    // Build queries, slots, positions, and optional sparse topk indices.
    std::vector<uint16_t> q_host = rand_bf16(rng, size_t(c.num_tokens) * c.num_q_heads * hd, -1.0f, 1.0f);
    std::vector<int32_t>  q_slot(c.num_tokens);
    std::vector<int32_t>  q_pos(c.num_tokens);
    std::vector<int32_t>  topk_host;
    if (c.use_sparse) {
        topk_host.assign(size_t(c.num_tokens) * c.index_topk, -1);
    }

    for (uint32_t t = 0u; t < c.num_tokens; ++t) {
        if (c.include_padding && (t % 7u == 0u)) {
            q_slot[t] = (t % 14u == 0u) ? -1 : static_cast<int32_t>(c.num_slots);
            q_pos[t]  = (t % 21u == 0u) ? -1 : 5;
            continue;
        }
        q_slot[t] = static_cast<int32_t>(rng.below(c.num_slots));
        q_pos[t]  = static_cast<int32_t>(rng.below(c.kv_len_per_slot));
        if (c.use_sparse) {
            const uint32_t L = static_cast<uint32_t>(q_pos[t]) + 1u;
            if (L > c.index_topk) {
                std::vector<int32_t> cand(L);
                std::iota(cand.begin(), cand.end(), 0);
                for (uint32_t k = 0u; k < c.index_topk; ++k) {
                    const uint32_t pick = k + static_cast<uint32_t>(rng.below(L - k));
                    std::swap(cand[k], cand[pick]);
                    topk_host[size_t(t) * c.index_topk + k] = cand[k];
                }
                std::sort(topk_host.begin() + static_cast<std::ptrdiff_t>(size_t(t) * c.index_topk),
                          topk_host.begin() + static_cast<std::ptrdiff_t>(size_t(t + 1u) * c.index_topk));
                if (c.include_bad_topk) {
                    // Sprinkle negative and future (> tok_pos) indices that both kernels must ignore.
                    topk_host[size_t(t) * c.index_topk + 0u] = -1;
                    if (c.index_topk > 2u) {
                        topk_host[size_t(t) * c.index_topk + 1u] = q_pos[t] + 10;
                    }
                    if (t == c.num_tokens - 1u) {
                        // Make last sparse token have ALL invalid topk entries -> exact zero output.
                        for (uint32_t k = 0u; k < c.index_topk; ++k) {
                            topk_host[size_t(t) * c.index_topk + k] = -1;
                        }
                    }
                }
            }
        }
    }

    DevBuf dq, dq_slot, dq_pos, dtopk, dout_ref, dout_mma;
    PROP_OK(dq.upload(dev, st, q_host));
    PROP_OK(dq_slot.upload(dev, st, q_slot));
    PROP_OK(dq_pos.upload(dev, st, q_pos));
    if (c.use_sparse) PROP_OK(dtopk.upload(dev, st, topk_host));
    const uint64_t obytes = uint64_t(c.num_tokens) * c.num_q_heads * hd * 2u;
    PROP_OK(dout_ref.alloc_fill(dev, st, obytes, 0xA5));
    PROP_OK(dout_mma.alloc_fill(dev, st, obytes, 0x5A));

    const BufferView ks_v   = c.kv_fp8 ? dk_sc.view() : BufferView{};
    const BufferView vs_v   = c.kv_fp8 ? dv_sc.view() : BufferView{};
    const BufferView topk_v = c.use_sparse ? dtopk.view() : BufferView{};

    PROP_OK(nc_dsa_sparse_mqa(st, dq.view(), dk_slab.view(), dv_slab.view(), dpt.view(), dq_slot.view(), dq_pos.view(),
                              topk_v, dout_ref.view(), c.num_tokens, maxp, c.page_tokens, c.num_q_heads, hd,
                              c.index_topk, c.attn_scale, ks_v, vs_v));

    PROP_OK(nc_dsa_mqa_prefill_mma(st, dq.view(), dk_slab.view(), dv_slab.view(), ks_v, vs_v, dpt.view(),
                                   dq_slot.view(), dq_pos.view(), topk_v, dout_mma.view(), c.num_tokens, maxp,
                                   c.page_tokens, c.num_q_heads, hd, c.index_topk, c.attn_scale, num_pg, c.num_slots,
                                   c.kv_fp8));

    std::vector<uint16_t> o_ref, o_mma;
    const size_t          nelem = size_t(c.num_tokens) * c.num_q_heads * hd;
    PROP_OK(dout_ref.download(st, &o_ref, nelem));
    PROP_OK(dout_mma.download(st, &o_mma, nelem));

    // Verify padding tokens are exact bit-zero.
    for (uint32_t t = 0u; t < c.num_tokens; ++t) {
        if (q_slot[t] < 0 || static_cast<uint32_t>(q_slot[t]) >= c.num_slots || q_pos[t] < 0) {
            for (uint32_t i = 0u; i < c.num_q_heads * hd; ++i) {
                if (o_mma[size_t(t) * c.num_q_heads * hd + i] != 0u) {
                    if (why != nullptr) *why = "padding token " + std::to_string(t) + " produced non-zero output";
                    return false;
                }
            }
        }
    }

    const ErrStats e = compare_bf16(o_mma, o_ref);
    if (e.non_finite || e.max_abs >= 2e-2f || e.rel_l2 >= 5e-3) {
        if (why != nullptr) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "DSA mismatch: non_finite=%d max_abs=%.6f rel_l2=%.6f",
                          e.non_finite ? 1 : 0, e.max_abs, e.rel_l2);
            *why = buf;
        }
        return false;
    }
    return true;
}

// =====================================================================================================================
// Shared GDP verification helper (compares `nc_gdp_householder_prefill_wy` vs `launch_gdp_householder_step`)
// =====================================================================================================================
struct GdpCase {
    std::vector<uint32_t> seq_lens          = {33u};
    uint32_t              num_heads         = 8u;
    uint32_t              hr                = 3u;
    bool                  nonzero_init      = true;
    bool                  in_place_state    = false;
    bool                  mid_chunk_ckpt    = false;
    float                 decay_lo          = -2.0f;
    float                 decay_hi          = 1.0f;
    float                 alog_lo           = -3.0f;
    float                 alog_hi           = -0.5f;
    uint64_t              seed              = 1u;
};

bool run_gdp_compare(CudaDevice& dev, CudaStream& st, const GdpCase& c, std::string* why) {
    Rng            rng(c.seed);
    const uint32_t dk       = 128u;
    const uint32_t dv       = 64u;
    const uint32_t num_seqs = static_cast<uint32_t>(c.seq_lens.size());
    const float    l2_eps   = 1e-6f;

    std::vector<int32_t> cu(num_seqs + 1u, 0);
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        cu[s + 1u] = cu[s] + static_cast<int32_t>(c.seq_lens[s]);
    }
    const uint32_t T = static_cast<uint32_t>(cu[num_seqs]);
    if (T == 0u) return true;

    std::vector<int32_t> seq_in(num_seqs, -1);
    std::vector<int32_t> tok_out(T, -1);
    std::vector<int32_t> out_slots;
    int32_t              next_slot = 0;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        if (c.nonzero_init) {
            seq_in[s] = next_slot++;
        }
        if (c.seq_lens[s] > 0u) {
            if (c.mid_chunk_ckpt && c.seq_lens[s] >= 7u) {
                const int32_t mid_slot    = next_slot++;
                tok_out[size_t(cu[s] + 4)] = mid_slot;
                out_slots.push_back(mid_slot);
            }
            const int32_t end_slot = (c.in_place_state && seq_in[s] >= 0) ? seq_in[s] : next_slot++;
            tok_out[size_t(cu[s + 1u] - 1)] = end_slot;
            out_slots.push_back(end_slot);
        }
    }
    const uint32_t num_slots  = static_cast<uint32_t>(std::max<int32_t>(next_slot, 1));
    const uint64_t rec_floats = uint64_t(c.num_heads) * dv * dk;
    const uint64_t rec_bytes  = rec_floats * 4u;

    const uint64_t th  = uint64_t(T) * c.num_heads;
    const uint64_t thr = th * c.hr;

    auto q_h     = rand_bf16(rng, size_t(th * dk), -1.0f, 1.0f);
    auto k_h     = rand_bf16(rng, size_t(thr * dk), -1.0f, 1.0f);
    auto v_h     = rand_bf16(rng, size_t(thr * dv), -1.0f, 1.0f);
    auto decay_h = rand_bf16(rng, size_t(th), c.decay_lo, c.decay_hi);
    auto beta_h  = rand_bf16(rng, size_t(thr), -2.5f, 1.5f);
    auto alog_h  = rand_f32(rng, c.num_heads, c.alog_lo, c.alog_hi);
    auto dtb_h   = rand_f32(rng, c.num_heads, -1.0f, 1.0f);

    std::vector<float> init_states(size_t(num_slots * rec_floats), 0.0f);
    if (c.nonzero_init) {
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            if (seq_in[s] >= 0) {
                const size_t off = size_t(seq_in[s]) * size_t(rec_floats);
                for (size_t i = 0; i < rec_floats; ++i) {
                    init_states[off + i] = unif(rng, -0.5f, 0.5f);
                }
            }
        }
    }

    DevBuf dq, dk_b, dv_b, ddec, dbeta, dalog, ddtb, dcu, dsin, dtout;
    DevBuf dst_ref, dst_wy, dout_ref, dout_wy, dws;
    PROP_OK(dq.upload(dev, st, q_h));
    PROP_OK(dk_b.upload(dev, st, k_h));
    PROP_OK(dv_b.upload(dev, st, v_h));
    PROP_OK(ddec.upload(dev, st, decay_h));
    PROP_OK(dbeta.upload(dev, st, beta_h));
    PROP_OK(dalog.upload(dev, st, alog_h));
    PROP_OK(ddtb.upload(dev, st, dtb_h));
    PROP_OK(dcu.upload(dev, st, cu));
    PROP_OK(dsin.upload(dev, st, seq_in));
    PROP_OK(dtout.upload(dev, st, tok_out));
    PROP_OK(dst_ref.upload(dev, st, init_states));
    PROP_OK(dst_wy.upload(dev, st, init_states));
    PROP_OK(dout_ref.alloc_fill(dev, st, th * dv * 2u, 0xCC));
    PROP_OK(dout_wy.alloc_fill(dev, st, th * dv * 2u, 0x33));

    const uint64_t ws_bytes = nc_gdp_prefill_wy_workspace_bytes(T, c.num_heads, dk, dv, c.hr);
    if (ws_bytes == 0u) {
        if (why != nullptr) *why = "nc_gdp_prefill_wy_workspace_bytes returned 0";
        return false;
    }
    PROP_OK(dws.alloc_fill(dev, st, ws_bytes, 0xEE));

    SlotStateView sv_ref{dst_ref.view(), rec_bytes};
    SlotStateView sv_wy{dst_wy.view(), rec_bytes};

    PROP_OK(launch_gdp_householder_step(st, dq.view(), dk_b.view(), dv_b.view(), ddec.view(), dbeta.view(),
                                        dalog.view(), ddtb.view(), sv_ref, dcu.view(), dsin.view(), dtout.view(),
                                        dout_ref.view(), T, num_seqs, c.num_heads, c.hr, dk, dv, l2_eps));

    PROP_OK(nc_gdp_householder_prefill_wy(st, dq.view(), dk_b.view(), dv_b.view(), ddec.view(), dbeta.view(),
                                          dalog.view(), ddtb.view(), sv_wy, dcu.view(), dsin.view(), dtout.view(),
                                          dws.view(), dout_wy.view(), T, num_seqs, c.num_heads, c.hr, dk, dv, l2_eps));

    std::vector<uint16_t> o_ref, o_wy;
    std::vector<float>    s_ref, s_wy;
    PROP_OK(dout_ref.download(st, &o_ref, size_t(th * dv)));
    PROP_OK(dout_wy.download(st, &o_wy, size_t(th * dv)));
    PROP_OK(dst_ref.download(st, &s_ref, size_t(num_slots * rec_floats)));
    PROP_OK(dst_wy.download(st, &s_wy, size_t(num_slots * rec_floats)));

    const ErrStats oe = compare_bf16(o_wy, o_ref);
    if (oe.non_finite || oe.rel_l2 >= 5e-3) {
        if (why != nullptr) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "GDP out mismatch: non_finite=%d max_abs=%.6f rel_l2=%.6f",
                          oe.non_finite ? 1 : 0, oe.max_abs, oe.rel_l2);
            *why = buf;
        }
        return false;
    }

    for (int32_t sl : out_slots) {
        const size_t       off = size_t(sl) * size_t(rec_floats);
        std::vector<float> sr(s_ref.begin() + static_cast<std::ptrdiff_t>(off),
                              s_ref.begin() + static_cast<std::ptrdiff_t>(off + rec_floats));
        std::vector<float> sw(s_wy.begin() + static_cast<std::ptrdiff_t>(off),
                              s_wy.begin() + static_cast<std::ptrdiff_t>(off + rec_floats));
        const ErrStats     se = compare_f32(sw, sr);
        if (se.non_finite || se.rel_l2 >= 5e-3) {
            if (why != nullptr) {
                char buf[180];
                std::snprintf(buf, sizeof(buf), "GDP state(slot=%d) mismatch: non_finite=%d max_abs=%.6f rel_l2=%.6f",
                              sl, se.non_finite ? 1 : 0, se.max_abs, se.rel_l2);
                *why = buf;
            }
            return false;
        }
    }
    return true;
}

// =====================================================================================================================
// Unit / Edge-Case Tests
// =====================================================================================================================
bool test_unit_edge_cases(CudaDevice& dev, CudaStream& st) {
    // 1. Supported-shape predicates
    if (!nc_dsa_mqa_prefill_mma_supported(8u, 256u) || !nc_dsa_mqa_prefill_mma_supported(16u, 256u) ||
        nc_dsa_mqa_prefill_mma_supported(4u, 256u) || nc_dsa_mqa_prefill_mma_supported(16u, 128u)) {
        std::fprintf(stderr, "[UNIT FAIL] nc_dsa_mqa_prefill_mma_supported predicate wrong\n");
        return false;
    }
    if (!nc_gdp_prefill_wy_supported(128u, 64u, 1u) || !nc_gdp_prefill_wy_supported(128u, 64u, 2u) ||
        !nc_gdp_prefill_wy_supported(128u, 64u, 3u) || nc_gdp_prefill_wy_supported(128u, 64u, 0u) ||
        nc_gdp_prefill_wy_supported(128u, 64u, 4u) || nc_gdp_prefill_wy_supported(64u, 64u, 3u) ||
        nc_gdp_prefill_wy_supported(128u, 128u, 3u)) {
        std::fprintf(stderr, "[UNIT FAIL] nc_gdp_prefill_wy_supported predicate wrong\n");
        return false;
    }

    // 2. Zero-token no-ops and unsupported-shape rejections
    Status s = nc_dsa_mqa_prefill_mma(st, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 0u, 1u, 16u, 16u, 256u, 32u,
                                      0.0625f, 1u, 1u, true);
    if (!s.ok()) {
        std::fprintf(stderr, "[UNIT FAIL] DSA T=0 should be Ok: %s\n", s.message.c_str());
        return false;
    }
    s = nc_dsa_mqa_prefill_mma(st, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 4u, 1u, 16u, 12u, 256u, 32u, 0.0625f, 1u,
                               1u, false);
    if (s.code != ErrorCode::Unsupported) {
        std::fprintf(stderr, "[UNIT FAIL] DSA unsupported Hq=12 should return Unsupported\n");
        return false;
    }
    s = nc_gdp_householder_prefill_wy(st, {}, {}, {}, {}, {}, {}, {}, SlotStateView{}, {}, {}, {}, {}, {}, 0u, 1u, 4u,
                                      3u, 128u, 64u, 1e-6f);
    if (!s.ok()) {
        std::fprintf(stderr, "[UNIT FAIL] GDP T=0 should be Ok: %s\n", s.message.c_str());
        return false;
    }
    s = nc_gdp_householder_prefill_wy(st, {}, {}, {}, {}, {}, {}, {}, SlotStateView{}, {}, {}, {}, {}, {}, 4u, 1u, 4u,
                                      4u, 128u, 64u, 1e-6f);
    if (s.code != ErrorCode::Unsupported) {
        std::fprintf(stderr, "[UNIT FAIL] GDP unsupported Hr=4 should return Unsupported\n");
        return false;
    }

    // 3. Targeted DSA edge cases: all-padding, sparse invalid topk, invalid page table, BF16 & FP8, Hq=8 & Hq=16
    std::string why;
    {
        DsaCase c;
        c.num_tokens        = 24u;
        c.num_q_heads       = 16u;
        c.page_tokens       = 16u;
        c.num_slots         = 2u;
        c.kv_len_per_slot   = 96u;
        c.index_topk        = 32u;
        c.kv_fp8            = true;
        c.use_sparse        = true;
        c.include_padding   = true;
        c.include_bad_topk  = true;
        c.include_bad_pages = true;
        c.seed              = 0x11223344ULL;
        if (!run_dsa_compare(dev, st, c, &why)) {
            std::fprintf(stderr, "[UNIT FAIL] DSA FP8 edge case: %s\n", why.c_str());
            return false;
        }
        c.kv_fp8      = false;
        c.num_q_heads = 8u;
        c.seed        = 0x55667788ULL;
        if (!run_dsa_compare(dev, st, c, &why)) {
            std::fprintf(stderr, "[UNIT FAIL] DSA BF16 Hq=8 edge case: %s\n", why.c_str());
            return false;
        }
    }

    // 4. Targeted GDP edge cases: T in {1, 16, 17, 33, 64, 256, 512}, Hr in {1, 2, 3}, multi-seq + empty seq,
    //    in-place state, mid-chunk checkpoint, and extreme decays.
    const std::vector<GdpCase> gdp_edges = {
        {{1u}, 4u, 3u, true, false, false, -1.0f, 1.0f, -2.0f, -0.5f, 101u},
        {{16u}, 8u, 3u, true, true, false, -2.0f, 1.0f, -2.5f, -0.5f, 102u},
        {{33u}, 8u, 3u, false, false, true, -2.0f, 1.0f, -2.5f, -0.5f, 103u},
        {{64u}, 12u, 2u, true, false, false, -2.0f, 1.0f, -2.5f, -0.5f, 104u},
        {{256u}, 8u, 3u, true, false, false, -2.0f, 1.0f, -2.5f, -0.5f, 105u},
        {{512u}, 4u, 3u, true, false, false, -2.0f, 1.0f, -2.5f, -0.5f, 106u},
        {{17u, 0u, 33u, 15u}, 6u, 3u, true, true, true, -2.0f, 1.0f, -2.5f, -0.5f, 107u},
        {{48u}, 4u, 1u, true, false, false, -6.0f, -4.0f, -8.0f, -6.0f, 108u},  // near-zero decay (exp(g) ~ 1)
        {{48u}, 4u, 3u, true, false, false, 6.0f, 10.0f, 1.0f, 2.0f, 109u},     // very strong decay (exp(g) -> 0)
    };
    for (size_t i = 0; i < gdp_edges.size(); ++i) {
        if (!run_gdp_compare(dev, st, gdp_edges[i], &why)) {
            std::fprintf(stderr, "[UNIT FAIL] GDP edge case #%zu: %s\n", i, why.c_str());
            return false;
        }
    }

    std::printf("[unit] PASS unit_edge_cases (DSA + GDP)\n");
    return true;
}

// =====================================================================================================================
// Property 1: Randomized DSA MQA Prefill MMA vs Exact Reference (dense/sparse, BF16/FP8, Hq in {8, 16}, padding)
// =====================================================================================================================
bool prop_dsa_mqa_prefill_mma(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    return stator::prop::check<DsaCase>(
        "nc_dsa_mqa_prefill_mma_eq_exact", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kHqs    = {8u, 16u};
            static const std::vector<uint32_t> kPtoks  = {16u, 32u, 64u, 256u};
            static const std::vector<uint32_t> kTopks  = {16u, 32u, 64u, 96u};
            DsaCase                            c;
            c.num_tokens        = static_cast<uint32_t>(r.range(1u, 64u));
            c.num_q_heads       = r.pick(kHqs);
            c.page_tokens       = r.pick(kPtoks);
            c.num_slots         = static_cast<uint32_t>(r.range(1u, 3u));
            c.kv_len_per_slot   = static_cast<uint32_t>(r.range(1u, 256u));
            c.index_topk        = r.pick(kTopks);
            c.kv_fp8            = r.chance(1, 2);
            c.use_sparse        = r.chance(1, 2);
            c.include_padding   = r.chance(1, 2);
            c.include_bad_topk  = c.use_sparse && r.chance(1, 2);
            c.include_bad_pages = r.chance(1, 4);
            c.attn_scale        = 1.0f / std::sqrt(256.0f);
            c.seed              = r.next_u64();
            return c;
        },
        [&](const DsaCase& c, std::string* why) -> bool { return run_dsa_compare(dev, st, c, why); },
        [](const DsaCase& c) {
            return "T=" + std::to_string(c.num_tokens) + " Hq=" + std::to_string(c.num_q_heads) +
                   " ptok=" + std::to_string(c.page_tokens) + " kv_len=" + std::to_string(c.kv_len_per_slot) +
                   " topk=" + std::to_string(c.index_topk) + " fp8=" + std::to_string(c.kv_fp8 ? 1 : 0) +
                   " sparse=" + std::to_string(c.use_sparse ? 1 : 0);
        });
}

// =====================================================================================================================
// Property 2: Long-context multi-tile DSA MQA Prefill MMA (exercises 16+ BK_kv=32 tiles & online softmax rescaling)
// =====================================================================================================================
bool prop_dsa_mqa_long_ctx(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    Config sub = cfg;
    sub.trials = std::min<uint32_t>(cfg.trials, 8u);
    return stator::prop::check<DsaCase>(
        "nc_dsa_mqa_prefill_mma_long_ctx", sub,
        [](Rng& r) {
            DsaCase c;
            c.num_tokens        = static_cast<uint32_t>(r.range(16u, 64u));
            c.num_q_heads       = r.chance(1, 2) ? 16u : 8u;
            c.page_tokens       = r.chance(1, 2) ? 64u : 256u;
            c.num_slots         = 1u;
            c.kv_len_per_slot   = static_cast<uint32_t>(r.range(257u, 640u));
            c.index_topk        = r.chance(1, 2) ? 128u : 256u;
            c.kv_fp8            = r.chance(1, 2);
            c.use_sparse        = r.chance(1, 2);
            c.include_padding   = r.chance(1, 3);
            c.include_bad_topk  = false;
            c.include_bad_pages = false;
            c.attn_scale        = 0.0625f;
            c.seed              = r.next_u64();
            return c;
        },
        [&](const DsaCase& c, std::string* why) -> bool { return run_dsa_compare(dev, st, c, why); },
        [](const DsaCase& c) {
            return "T=" + std::to_string(c.num_tokens) + " Hq=" + std::to_string(c.num_q_heads) +
                   " kv_len=" + std::to_string(c.kv_len_per_slot) + " fp8=" + std::to_string(c.kv_fp8 ? 1 : 0) +
                   " sparse=" + std::to_string(c.use_sparse ? 1 : 0);
        });
}

// =====================================================================================================================
// Property 3: Randomized GDP Householder WY Prefill vs Exact Reference
// =====================================================================================================================
bool prop_gdp_householder_wy(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    return stator::prop::check<GdpCase>(
        "nc_gdp_householder_prefill_wy_eq_exact", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kTotals = {16u, 33u, 64u, 129u, 256u, 512u};
            static const std::vector<uint32_t> kHeads  = {1u, 4u, 8u, 24u};
            GdpCase                            c;
            const uint32_t                     total  = r.pick(kTotals);
            const uint32_t                     nseqs  = static_cast<uint32_t>(r.range(1u, 3u));
            c.num_heads                               = (total >= 256u) ? static_cast<uint32_t>(r.range(2u, 8u))
                                                                        : r.pick(kHeads);
            c.hr                                      = static_cast<uint32_t>(r.range(1u, 3u));
            c.nonzero_init                            = r.chance(2, 3);
            c.in_place_state                          = r.chance(1, 3);
            c.mid_chunk_ckpt                          = r.chance(1, 4);
            c.seq_lens.clear();
            uint32_t rem = total;
            for (uint32_t s = 0u; s < nseqs; ++s) {
                if (s + 1u == nseqs) {
                    c.seq_lens.push_back(rem);
                } else {
                    const uint32_t take = (rem > 0u) ? static_cast<uint32_t>(r.range(1u, rem)) : 0u;
                    c.seq_lens.push_back(take);
                    rem -= take;
                }
            }
            c.seed = r.next_u64();
            return c;
        },
        [&](const GdpCase& c, std::string* why) -> bool { return run_gdp_compare(dev, st, c, why); },
        [](const GdpCase& c) {
            std::string sl = "[";
            for (size_t i = 0; i < c.seq_lens.size(); ++i) {
                if (i > 0) sl += ",";
                sl += std::to_string(c.seq_lens[i]);
            }
            sl += "]";
            return "seqs=" + sl + " nh=" + std::to_string(c.num_heads) + " hr=" + std::to_string(c.hr) +
                   " init=" + std::to_string(c.nonzero_init ? 1 : 0) +
                   " inplace=" + std::to_string(c.in_place_state ? 1 : 0);
        });
}

} // namespace

int main(int argc, char** argv) {
    const Config cfg = stator::prop::config_from_args(argc, argv, /*default_trials=*/24u);

    int               dev_count = 0;
    const cudaError_t derr      = cudaGetDeviceCount(&dev_count);
    if (derr != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    std::unique_ptr<CudaDevice> dev;
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::unique_ptr<CudaStream> st;
    if (!CudaStream::create(*dev, &st).ok() || !st) {
        std::fprintf(stderr, "FAIL: CudaStream::create failed\n");
        return 1;
    }

    stator::prop::print_banner("prop_nc_prefill", cfg);
    bool ok = true;
    ok      = test_unit_edge_cases(*dev, *st) && ok;
    ok      = prop_dsa_mqa_prefill_mma(*dev, *st, cfg) && ok;
    ok      = prop_dsa_mqa_long_ctx(*dev, *st, cfg) && ok;
    ok      = prop_gdp_householder_wy(*dev, *st, cfg) && ok;
    return ok ? 0 : 1;
}
