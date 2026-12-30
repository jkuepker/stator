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

// =====================================================================================================================
// Unit Oracle & Property 4: sm_121a Native `mxf8f6f4` (`e4m3 x e2m1`, `m16n8k32`, `UE8M0`) Micro-Kernel & Grouped MoE
// =====================================================================================================================
inline double host_e4m3_to_d(uint8_t b) noexcept {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 15u;
    const uint32_t m = b & 7u;
    if (e == 15u && m == 7u) return 0.0;
    const double mag = (e == 0u) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + double(m) * 0.125, int(e) - 7);
    return s ? -mag : mag;
}

inline double host_e2m1_to_d(uint8_t nib) noexcept {
    static constexpr double kLut[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nib & 15u];
}

bool run_mxf8f6f4_probe_trial(CudaDevice& dev, CudaStream& st, uint64_t seed, uint32_t num_tiles, bool use_cin,
                              std::string* why) {
    static constexpr uint8_t kE4M3Vals[16] = {
        0x00u, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x44u, 0x48u,
        0x80u, 0xB0u, 0xB4u, 0xB8u, 0xBCu, 0xC0u, 0xC4u, 0xC8u,
    };
    Rng                   rng(seed);
    std::vector<uint32_t> h_a(size_t(num_tiles) * 128u, 0u);
    std::vector<uint32_t> h_b(size_t(num_tiles) * 64u, 0u);
    std::vector<uint32_t> h_sa(size_t(num_tiles) * 32u, 0u);
    std::vector<uint32_t> h_sb(size_t(num_tiles) * 32u, 0u);
    std::vector<float>    h_c(size_t(num_tiles) * 128u, 0.0f);
    std::vector<float>    h_ref(size_t(num_tiles) * 128u, 0.0f);

    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        uint8_t matA[16][32];
        uint8_t matB[8][32];
        uint8_t scA[16];
        uint8_t scB[8];
        for (uint32_t m = 0u; m < 16u; ++m) {
            // Distinct non-symmetric row scales on tile 0; randomized on subsequent tiles
            scA[m] = (tile == 0u) ? static_cast<uint8_t>(120u + m)
                                  : static_cast<uint8_t>(118u + rng.below(17u));
            for (uint32_t k = 0u; k < 32u; ++k) {
                matA[m][k] = kE4M3Vals[rng.below(16u)];
            }
        }
        for (uint32_t n = 0u; n < 8u; ++n) {
            scB[n] = (tile == 0u) ? static_cast<uint8_t>(123u + n)
                                  : static_cast<uint8_t>(118u + rng.below(17u));
            for (uint32_t k = 0u; k < 32u; ++k) {
                matB[n][k] = static_cast<uint8_t>(rng.below(16u));
            }
        }

        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t gid = lane >> 2;
            const uint32_t tig = lane & 3u;
            uint32_t       a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            uint32_t       b0 = 0u, b1 = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                a0 |= uint32_t(matA[gid][4u * tig + j]) << (8u * j);
                a1 |= uint32_t(matA[gid + 8u][4u * tig + j]) << (8u * j);
                a2 |= uint32_t(matA[gid][16u + 4u * tig + j]) << (8u * j);
                a3 |= uint32_t(matA[gid + 8u][16u + 4u * tig + j]) << (8u * j);
                b0 |= (uint32_t(matB[gid][4u * tig + j] & 15u) << 2) << (8u * j);
                b1 |= (uint32_t(matB[gid][16u + 4u * tig + j] & 15u) << 2) << (8u * j);
            }
            const size_t base4  = (size_t(tile) * 32u + lane) * 4u;
            const size_t base2  = (size_t(tile) * 32u + lane) * 2u;
            const size_t base1  = size_t(tile) * 32u + lane;
            h_a[base4 + 0u]     = a0;
            h_a[base4 + 1u]     = a1;
            h_a[base4 + 2u]     = a2;
            h_a[base4 + 3u]     = a3;
            h_b[base2 + 0u]     = b0;
            h_b[base2 + 1u]     = b1;
            h_sa[base1]         = uint32_t(scA[gid + 8u * (tig & 1u)]);
            h_sb[base1]         = uint32_t(scB[gid]);

            for (uint32_t dr = 0u; dr < 4u; ++dr) {
                const float cin = use_cin ? static_cast<float>(int(rng.below(33u)) - 16) * 0.25f : 0.0f;
                h_c[base4 + dr] = cin;
                const uint32_t m = gid + ((dr >= 2u) ? 8u : 0u);
                const uint32_t n = tig * 2u + (dr & 1u);
                double         s = 0.0;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    s += host_e4m3_to_d(matA[m][k]) * host_e2m1_to_d(matB[n][k]);
                }
                const double sc = std::ldexp(1.0, int(scA[m]) - 127 + int(scB[n]) - 127);
                h_ref[base4 + dr] = static_cast<float>(double(cin) + s * sc);
            }
        }
    }

    DevBuf da, db, dsa, dsb, dc, dd;
    PROP_OK(da.upload(dev, st, h_a));
    PROP_OK(db.upload(dev, st, h_b));
    PROP_OK(dsa.upload(dev, st, h_sa));
    PROP_OK(dsb.upload(dev, st, h_sb));
    if (use_cin) PROP_OK(dc.upload(dev, st, h_c));
    PROP_OK(dd.alloc_fill(dev, st, uint64_t(num_tiles) * 512u, 0xAA));

    PROP_OK(nc_mxf8f6f4_mma_probe(st, da.view(), db.view(), dsa.view(), dsb.view(),
                                  use_cin ? dc.view() : BufferView{}, dd.view(), num_tiles));
    std::vector<float> h_got;
    PROP_OK(dd.download(st, &h_got, h_ref.size()));

    const ErrStats e = compare_f32(h_got, h_ref);
    if (e.non_finite || e.max_abs > 1e-4f || e.rel_l2 > 1e-6) {
        if (why != nullptr) {
            char buf[180];
            std::snprintf(buf, sizeof(buf), "mxf8f6f4 probe mismatch: non_finite=%d max_abs=%.6e rel_l2=%.6e",
                          e.non_finite ? 1 : 0, e.max_abs, e.rel_l2);
            *why = buf;
        }
        return false;
    }
    return true;
}

bool test_mxf8f6f4_mma_oracle(CudaDevice& dev, CudaStream& st) {
    if (dev.caps().sm_major < 12 || !nc_moe_mxf8f4_device_supported()) {
        if (nc_verify_mxf8f6f4_device_once(dev, st)) {
            std::fprintf(stderr, "[UNIT FAIL] nc_verify_mxf8f6f4_device_once returned true on < sm_120\n");
            return false;
        }
        std::printf("[unit] SKIP mxf8f6f4 micro-kernel oracle (device sm_%d%d < sm_120)\n",
                    dev.caps().sm_major, dev.caps().sm_minor);
        return true;
    }

    if (!nc_verify_mxf8f6f4_device_once(dev, st)) {
        std::fprintf(stderr, "[UNIT FAIL] nc_verify_mxf8f6f4_device_once failed on sm_%d%d\n",
                     dev.caps().sm_major, dev.caps().sm_minor);
        return false;
    }
    std::string why;
    if (!run_mxf8f6f4_probe_trial(dev, st, 0x121A0F84ULL, 4u, /*use_cin=*/false, &why) ||
        !run_mxf8f6f4_probe_trial(dev, st, 0x121AC1A0ULL, 4u, /*use_cin=*/true, &why)) {
        std::fprintf(stderr, "[UNIT FAIL] mxf8f6f4 non-symmetric [16,32]x[8,32] oracle: %s\n", why.c_str());
        return false;
    }
    std::printf("[unit] PASS mxf8f6f4_mma_oracle ([16,32]x[8,32] distinct row/col UE8M0 scales)\n");
    return true;
}

bool prop_mxf8f6f4_mma_probe(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    if (dev.caps().sm_major < 12 || !nc_moe_mxf8f4_device_supported()) return true;
    struct ProbeIn {
        uint32_t num_tiles = 4u;
        bool     use_cin   = false;
        uint64_t seed      = 1u;
    };
    return stator::prop::check<ProbeIn>(
        "nc_mxf8f6f4_mma_m16n8k32_exact_oracle", cfg,
        [](Rng& r) {
            ProbeIn p;
            p.num_tiles = static_cast<uint32_t>(r.range(1u, 8u));
            p.use_cin   = r.chance(1, 2);
            p.seed      = r.next_u64();
            return p;
        },
        [&](const ProbeIn& p, std::string* why) -> bool {
            return run_mxf8f6f4_probe_trial(dev, st, p.seed, p.num_tiles, p.use_cin, why);
        },
        [](const ProbeIn& p) {
            return "tiles=" + std::to_string(p.num_tiles) + " cin=" + std::to_string(p.use_cin ? 1 : 0);
        });
}

struct MoeGroupedCase {
    uint32_t num_tokens    = 64u;
    uint32_t num_experts   = 16u;
    uint32_t topk          = 4u;
    uint32_t k_in          = 128u;
    uint32_t n_inter       = 128u;
    bool     has_zero_sc   = false;
    bool     has_oob_eid   = false;
    uint64_t seed          = 1u;
};

inline uint8_t host_f32_to_e4m3_rne(float v) noexcept {
    if (!std::isfinite(v)) return 0x7Fu;
    const uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    const double  av   = std::fabs(double(v));
    if (av >= 464.0) return static_cast<uint8_t>(sign | 0x7Eu); // satfinite -> 448.0
    uint8_t best_c = 0u;
    double  best_d = av; // code 0 -> 0.0
    for (uint8_t c = 1u; c <= 0x7Eu; ++c) {
        const double val = host_e4m3_to_d(c);
        const double d   = std::fabs(av - val);
        if (d < best_d || (d == best_d && ((c & 1u) == 0u))) {
            best_d = d;
            best_c = c;
        }
    }
    return static_cast<uint8_t>(sign | best_c);
}

inline void host_quant_mxf8_row(const uint16_t* bf_row, uint32_t K, std::vector<double>* out_d) {
    out_d->resize(K);
    for (uint32_t b0 = 0u; b0 < K; b0 += 32u) {
        float amax = 0.0f;
        float fv[32];
        for (uint32_t j = 0u; j < 32u; ++j) {
            fv[j] = bf2f(bf_row[b0 + j]);
            amax  = std::max(amax, std::fabs(fv[j]));
        }
        uint32_t am_u = 0u;
        std::memcpy(&am_u, &amax, 4);
        uint32_t exp_a = 127u;
        float    inv_s = 0.0f;
        if (am_u >= 0x7F800000u) {
            exp_a = 255u;
            inv_s = 1.0f;
        } else if (am_u != 0u) {
            const uint32_t e_ceil = (am_u + 0x1FFFFFu) >> 23;
            exp_a                 = (e_ceil <= 9u) ? 1u : ((e_ceil >= 262u) ? 254u : (e_ceil - 8u));
            const uint32_t inv_u  = (exp_a < 254u) ? ((254u - exp_a) << 23) : 0x00400000u;
            std::memcpy(&inv_s, &inv_u, 4);
        }
        const double sc_a = std::ldexp(1.0, int(exp_a) - 127);
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint8_t q      = host_f32_to_e4m3_rne(fv[j] * inv_s);
            (*out_d)[b0 + j]     = host_e4m3_to_d(q) * sc_a;
        }
    }
}

inline std::vector<uint16_t> host_mxf8f6f4_moe_oracle(const std::vector<uint16_t>& x_h,
                                                      const std::vector<uint8_t>& w1p,
                                                      const std::vector<uint8_t>& w1s,
                                                      const std::vector<uint8_t>& w2p,
                                                      const std::vector<uint8_t>& w2s,
                                                      const std::vector<int32_t>& ids,
                                                      const std::vector<float>& wts,
                                                      const MoeGroupedCase& c,
                                                      float clamp_scale) {
    auto deq_w_val = [](const std::vector<uint8_t>& wp, const std::vector<uint8_t>& ws,
                        size_t row, uint32_t K, uint32_t col) -> double {
        const uint8_t sc_u8 = ws[row * (K / 32u) + (col >> 5)];
        if (sc_u8 == 0u) return 0.0;
        const uint8_t byte = wp[row * (K / 2u) + (col >> 1)];
        const uint8_t nib  = (col & 1u) ? (byte >> 4) : (byte & 15u);
        return host_e2m1_to_d(nib) * std::ldexp(1.0, int(sc_u8) - 127);
    };

    std::vector<uint16_t> out(size_t(c.num_tokens) * c.k_in, 0u);
    std::vector<double>   xq, iq;
    std::vector<uint16_t> inter_bf(c.n_inter);
    for (uint32_t t = 0u; t < c.num_tokens; ++t) {
        host_quant_mxf8_row(x_h.data() + size_t(t) * c.k_in, c.k_in, &xq);
        std::vector<float> acc_out(c.k_in, 0.0f);
        for (uint32_t k = 0u; k < c.topk; ++k) {
            const size_t  p   = size_t(t) * c.topk + k;
            const int32_t eid = ids[p];
            if (eid < 0 || static_cast<uint32_t>(eid) >= c.num_experts) continue;
            for (uint32_t i = 0u; i < c.n_inter; ++i) {
                const size_t r1 = size_t(eid) * c.n_inter + i;
                double       s  = 0.0;
                for (uint32_t col = 0u; col < c.k_in; ++col) {
                    s += xq[col] * deq_w_val(w1p, w1s, r1, c.k_in, col);
                }
                const float vf = static_cast<float>(s);
                const float yf = std::max(0.0f, clamp_scale * std::tanh(vf / clamp_scale));
                inter_bf[i]    = f2bf(yf * yf);
            }
            host_quant_mxf8_row(inter_bf.data(), c.n_inter, &iq);
            for (uint32_t o = 0u; o < c.k_in; ++o) {
                const size_t r2 = size_t(eid) * c.k_in + o;
                double       s  = 0.0;
                for (uint32_t col = 0u; col < c.n_inter; ++col) {
                    s += iq[col] * deq_w_val(w2p, w2s, r2, c.n_inter, col);
                }
                const float part_bf = bf2f(f2bf(static_cast<float>(s)));
                acc_out[o] += wts[p] * part_bf;
            }
        }
        for (uint32_t o = 0u; o < c.k_in; ++o) {
            out[size_t(t) * c.k_in + o] = f2bf(acc_out[o]);
        }
    }
    return out;
}

bool run_moe_grouped_compare(CudaDevice& dev, CudaStream& st, const MoeGroupedCase& c, std::string* why) {
    Rng            rng(c.seed);
    const uint64_t P    = uint64_t(c.num_tokens) * c.topk;
    auto           x_h  = rand_bf16(rng, size_t(c.num_tokens) * c.k_in, -1.0f, 1.0f);

    const size_t         w1_rows = size_t(c.num_experts) * c.n_inter;
    const size_t         w2_rows = size_t(c.num_experts) * c.k_in;
    std::vector<uint8_t> w1p(w1_rows * (c.k_in / 2u)), w1s(w1_rows * (c.k_in / 32u));
    std::vector<uint8_t> w2p(w2_rows * (c.n_inter / 2u)), w2s(w2_rows * (c.n_inter / 32u));
    rng.fill(w1p.data(), w1p.size());
    rng.fill(w2p.data(), w2p.size());
    for (size_t i = 0; i < w1s.size(); ++i) {
        w1s[i] = (c.has_zero_sc && (i % 19u == 0u)) ? 0u : static_cast<uint8_t>(122u + rng.below(5u));
    }
    for (size_t i = 0; i < w2s.size(); ++i) {
        w2s[i] = (c.has_zero_sc && (i % 23u == 0u)) ? 0u : static_cast<uint8_t>(122u + rng.below(5u));
    }

    std::vector<int32_t> ids(static_cast<size_t>(P));
    std::vector<float>   wts(static_cast<size_t>(P));
    for (uint32_t t = 0u; t < c.num_tokens; ++t) {
        for (uint32_t k = 0u; k < c.topk; ++k) {
            int32_t eid = static_cast<int32_t>(rng.below(c.num_experts));
            if (c.has_oob_eid && ((t + k) % 17u == 0u)) {
                eid = ((t + k) % 34u == 0u) ? -1 : static_cast<int32_t>(c.num_experts + 2u);
            }
            ids[size_t(t) * c.topk + k] = eid;
            wts[size_t(t) * c.topk + k] = unif(rng, 0.05f, 1.0f);
        }
    }

    DevBuf dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws_ref, dws_grp, dout_ref, dout_bf16, dout_mxf8;
    PROP_OK(dx.upload(dev, st, x_h));
    PROP_OK(dw1p.upload(dev, st, w1p));
    PROP_OK(dw1s.upload(dev, st, w1s));
    PROP_OK(dw2p.upload(dev, st, w2p));
    PROP_OK(dw2s.upload(dev, st, w2s));
    PROP_OK(dids.upload(dev, st, ids));
    PROP_OK(dwts.upload(dev, st, wts));
    PROP_OK(dws_ref.alloc(dev, nc_mxfp4_moe_workspace_bytes(c.num_tokens, c.topk, c.n_inter, c.k_in)));
    PROP_OK(dws_grp.alloc(dev, nc_mxfp4_moe_grouped_workspace_bytes(c.num_tokens, c.topk, c.n_inter, c.k_in,
                                                                    c.num_experts)));
    const uint64_t obytes = uint64_t(c.num_tokens) * c.k_in * 2u;
    PROP_OK(dout_ref.alloc_fill(dev, st, obytes, 0xCC));
    PROP_OK(dout_bf16.alloc_fill(dev, st, obytes, 0x55));
    PROP_OK(dout_mxf8.alloc_fill(dev, st, obytes, 0xAA));

    PROP_OK(nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(), dids.view(),
                                 dwts.view(), dws_ref.view(), dout_ref.view(), c.num_tokens, c.num_experts, c.topk,
                                 c.k_in, c.n_inter, 16.0f));

    PROP_OK(nc_mxfp4_moe_forward_grouped(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(), dids.view(),
                                         dwts.view(), dws_grp.view(), dout_bf16.view(), c.num_tokens, c.num_experts,
                                         c.topk, c.k_in, c.n_inter, 16.0f, /*allow_mxf8f4=*/false));

    nc_set_moe_mxf8f4_override_for_test(1);
    nc_set_moe_e4m3_inter_override_for_test(1);
    const Status sm = nc_mxfp4_moe_forward_grouped(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                                   dids.view(), dwts.view(), dws_grp.view(), dout_mxf8.view(),
                                                   c.num_tokens, c.num_experts, c.topk, c.k_in, c.n_inter, 16.0f,
                                                   /*allow_mxf8f4=*/true);
    DevBuf dout_mxf8_legacy;
    PROP_OK(dout_mxf8_legacy.alloc_fill(dev, st, obytes, 0x33));
    nc_set_moe_e4m3_inter_override_for_test(0);
    const Status sm_leg = nc_mxfp4_moe_forward_grouped(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                                       dids.view(), dwts.view(), dws_grp.view(),
                                                       dout_mxf8_legacy.view(), c.num_tokens, c.num_experts, c.topk,
                                                       c.k_in, c.n_inter, 16.0f, /*allow_mxf8f4=*/true);
    nc_set_moe_e4m3_inter_override_for_test(-1);
    nc_set_moe_mxf8f4_override_for_test(-1);
    PROP_OK(sm);
    PROP_OK(sm_leg);

    const size_t          nelem = size_t(c.num_tokens) * c.k_in;
    std::vector<uint16_t> o_ref, o_bf16, o_mxf8, o_mxf8_leg;
    PROP_OK(dout_ref.download(st, &o_ref, nelem));
    PROP_OK(dout_bf16.download(st, &o_bf16, nelem));
    PROP_OK(dout_mxf8.download(st, &o_mxf8, nelem));
    PROP_OK(dout_mxf8_legacy.download(st, &o_mxf8_leg, nelem));

    const ErrStats e_bf16 = compare_bf16(o_bf16, o_ref);
    if (e_bf16.non_finite || e_bf16.rel_l2 >= 1e-2) {
        if (why != nullptr) *why = "BF16 grouped MoE rel_l2=" + std::to_string(e_bf16.rel_l2);
        return false;
    }
    if (dev.caps().sm_major >= 12 && nc_moe_mxf8f4_device_supported()) {
        const auto     o_mxf8_oracle = host_mxf8f6f4_moe_oracle(x_h, w1p, w1s, w2p, w2s, ids, wts, c, 16.0f);
        const ErrStats e_oracle      = compare_bf16(o_mxf8, o_mxf8_oracle);
        const ErrStats e_vs_leg      = compare_bf16(o_mxf8, o_mxf8_leg);
        if (e_oracle.non_finite || e_oracle.rel_l2 >= 3e-3 || e_vs_leg.non_finite || e_vs_leg.rel_l2 >= 2e-3) {
            if (why != nullptr) {
                char buf[220];
                std::snprintf(buf, sizeof(buf),
                              "mxf8f6f4 E4M3-inter MoE mismatch: oracle_rel_l2=%.6f vs_bf16inter_rel_l2=%.6f nf=%d/%d",
                              e_oracle.rel_l2, e_vs_leg.rel_l2, e_oracle.non_finite ? 1 : 0,
                              e_vs_leg.non_finite ? 1 : 0);
                *why = buf;
            }
            return false;
        }
    }
    const ErrStats e_mxf8 = compare_bf16(o_mxf8, o_ref);
    if (e_mxf8.non_finite || e_mxf8.rel_l2 >= 6.5e-2) {
        if (why != nullptr) {
            char buf[180];
            std::snprintf(buf, sizeof(buf), "mxf8f6f4 grouped MoE vs SIMT mismatch: non_finite=%d max_abs=%.6f rel_l2=%.6f",
                          e_mxf8.non_finite ? 1 : 0, e_mxf8.max_abs, e_mxf8.rel_l2);
            *why = buf;
        }
        return false;
    }
    return true;
}

bool prop_moe_grouped_mxf8f4(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    return stator::prop::check<MoeGroupedCase>(
        "nc_mxfp4_moe_grouped_mxf8f4_and_bf16_eq_simt", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kDims = {128u, 256u};
            static const std::vector<uint32_t> kEs   = {8u, 16u, 32u};
            static const std::vector<uint32_t> kTks  = {1u, 2u, 4u, 8u};
            MoeGroupedCase                     c;
            c.num_tokens  = static_cast<uint32_t>(r.range(64u, 160u));
            c.num_experts = r.pick(kEs);
            c.topk        = r.pick(kTks);
            c.k_in        = r.pick(kDims);
            c.n_inter     = r.pick(kDims);
            c.has_zero_sc = r.chance(1, 2);
            c.has_oob_eid = r.chance(1, 3);
            c.seed        = r.next_u64();
            return c;
        },
        [&](const MoeGroupedCase& c, std::string* why) -> bool { return run_moe_grouped_compare(dev, st, c, why); },
        [](const MoeGroupedCase& c) {
            return "T=" + std::to_string(c.num_tokens) + " E=" + std::to_string(c.num_experts) +
                   " topk=" + std::to_string(c.topk) + " K=" + std::to_string(c.k_in) +
                   " I=" + std::to_string(c.n_inter) + " zsc=" + std::to_string(c.has_zero_sc ? 1 : 0);
        });
}

// =====================================================================================================================
// Wave 10 Property 5: GDP Conv1D Vec8 0-bit Parity + WY Opt (BF16 Prep + V-Split Scan) vs Rollback
// =====================================================================================================================
bool prop_w10_gdp_conv_and_wy_vsplit(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct ConvCase {
        uint32_t seq0 = 72u;
        uint32_t seq1 = 64u;
        uint32_t qd   = 128u;
        uint32_t kd   = 256u;
        uint32_t vd   = 128u;
        bool     init = true;
        uint64_t seed = 1u;
    };
    const bool ok_conv = stator::prop::check<ConvCase>(
        "nc_w10_gdp_conv_parallel_vec8_0bit_eq_scalar", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kDims = {64u, 128u, 256u};
            ConvCase                           c;
            c.seq0 = static_cast<uint32_t>(r.range(64u, 160u));
            c.seq1 = r.chance(1, 2) ? static_cast<uint32_t>(r.range(16u, 96u)) : 0u;
            c.qd   = r.pick(kDims);
            c.kd   = r.pick(kDims);
            c.vd   = r.pick(kDims);
            c.init = r.chance(2, 3);
            c.seed = r.next_u64();
            return c;
        },
        [&](const ConvCase& c, std::string* why) -> bool {
            Rng            rng(c.seed);
            const uint32_t T     = c.seq0 + c.seq1;
            const uint32_t nseqs = c.seq1 > 0u ? 2u : 1u;
            const uint32_t C     = c.qd + c.kd + c.vd;
            const auto     in_h  = rand_bf16(rng, size_t(T) * C, -1.5f, 1.5f);
            const auto     wq_h  = rand_bf16(rng, size_t(c.qd) * 4u, -0.8f, 0.8f);
            const auto     wk_h  = rand_bf16(rng, size_t(c.kd) * 4u, -0.8f, 0.8f);
            const auto     wv_h  = rand_bf16(rng, size_t(c.vd) * 4u, -0.8f, 0.8f);
            const uint64_t rec_b = nc_prefill_align256(uint64_t(3u) * C * 2u);
            const uint32_t nrec  = 4u;
            auto           st_h  = rand_bf16(rng, size_t(nrec) * (rec_b / 2u), -1.0f, 1.0f);

            std::vector<int32_t> cu   = (nseqs == 2u) ? std::vector<int32_t>{0, int32_t(c.seq0), int32_t(T)}
                                                      : std::vector<int32_t>{0, int32_t(T)};
            std::vector<int32_t> sin  = (nseqs == 2u) ? std::vector<int32_t>{c.init ? 0 : -1, c.init ? 1 : -1}
                                                      : std::vector<int32_t>{c.init ? 0 : -1};
            std::vector<int32_t> tso(T, -1);
            tso[c.seq0 / 2u] = 2; // mid-chunk snapshot!
            tso[c.seq0 - 1u] = 0;
            if (nseqs == 2u) tso[T - 1u] = 1;

            DevBuf din, dwq, dwk, dwv, dcu, dsin, dtso, dst0, dst1, dq0, dk0, dv0, dq1, dk1, dv1;
            PROP_OK(din.upload(dev, st, in_h));
            PROP_OK(dwq.upload(dev, st, wq_h));
            PROP_OK(dwk.upload(dev, st, wk_h));
            PROP_OK(dwv.upload(dev, st, wv_h));
            PROP_OK(dcu.upload(dev, st, cu));
            PROP_OK(dsin.upload(dev, st, sin));
            PROP_OK(dtso.upload(dev, st, tso));
            PROP_OK(dst0.upload(dev, st, st_h));
            PROP_OK(dst1.upload(dev, st, st_h));
            PROP_OK(dq0.alloc(dev, uint64_t(T) * c.qd * 2u));
            PROP_OK(dk0.alloc(dev, uint64_t(T) * c.kd * 2u));
            PROP_OK(dv0.alloc(dev, uint64_t(T) * c.vd * 2u));
            PROP_OK(dq1.alloc(dev, uint64_t(T) * c.qd * 2u));
            PROP_OK(dk1.alloc(dev, uint64_t(T) * c.kd * 2u));
            PROP_OK(dv1.alloc(dev, uint64_t(T) * c.vd * 2u));

            nc_set_gdp_w10_opt_override_for_test(0);
            const Status s0 = launch_gdp_conv1d_silu_split(st, din.view(), dwq.view(), dwk.view(), dwv.view(),
                                                           dq0.view(), dk0.view(), dv0.view(),
                                                           SlotStateView{dst0.view(), rec_b}, dcu.view(), dsin.view(),
                                                           dtso.view(), T, nseqs, c.qd, c.kd, c.vd, 4u);
            nc_set_gdp_w10_opt_override_for_test(1);
            const Status s1 = launch_gdp_conv1d_silu_split(st, din.view(), dwq.view(), dwk.view(), dwv.view(),
                                                           dq1.view(), dk1.view(), dv1.view(),
                                                           SlotStateView{dst1.view(), rec_b}, dcu.view(), dsin.view(),
                                                           dtso.view(), T, nseqs, c.qd, c.kd, c.vd, 4u);
            nc_set_gdp_w10_opt_override_for_test(-1);
            PROP_OK(s0);
            PROP_OK(s1);

            std::vector<uint16_t> hq0, hk0, hv0, hs0, hq1, hk1, hv1, hs1;
            PROP_OK(dq0.download(st, &hq0, size_t(T) * c.qd));
            PROP_OK(dk0.download(st, &hk0, size_t(T) * c.kd));
            PROP_OK(dv0.download(st, &hv0, size_t(T) * c.vd));
            PROP_OK(dst0.download(st, &hs0, st_h.size()));
            PROP_OK(dq1.download(st, &hq1, size_t(T) * c.qd));
            PROP_OK(dk1.download(st, &hk1, size_t(T) * c.kd));
            PROP_OK(dv1.download(st, &hv1, size_t(T) * c.vd));
            PROP_OK(dst1.download(st, &hs1, st_h.size()));
            if (hq0 != hq1 || hk0 != hk1 || hv0 != hv1 || hs0 != hs1) {
                if (why != nullptr) *why = "conv_parallel_vec8 not 0-bit identical to scalar parallel";
                return false;
            }
            return true;
        },
        [](const ConvCase& c) {
            return "T=" + std::to_string(c.seq0 + c.seq1) + " C=" + std::to_string(c.qd + c.kd + c.vd);
        });

    // Also verify WY rollback (W10_GDP_OPT=0) and V-split nh in {12 (4-split), 24 (2-split)} pass exact oracle.
    bool ok_wy = true;
    for (int mode = 0; mode < 2 && ok_wy; ++mode) {
        nc_set_gdp_w10_opt_override_for_test(mode);
        const std::vector<GdpCase> cases = {
            {{64u}, 12u, 3u, true, false, true, -2.0f, 1.0f, -2.5f, -0.5f, 9101u + uint64_t(mode)},
            {{96u}, 24u, 3u, true, false, true, -2.0f, 1.0f, -2.5f, -0.5f, 9201u + uint64_t(mode)},
        };
        for (const auto& gc : cases) {
            std::string why;
            if (!run_gdp_compare(dev, st, gc, &why)) {
                std::fprintf(stderr, "[UNIT FAIL] W10 GDP WY mode=%d nh=%u: %s\n", mode, gc.num_heads, why.c_str());
                ok_wy = false;
                break;
            }
        }
    }
    nc_set_gdp_w10_opt_override_for_test(-1);
    return ok_conv && ok_wy;
}

// =====================================================================================================================
// Wave 10 Property 6: Tensor Core BF16 m16n8k16 DSA Indexer Scoring (`nc_dsa_idx_scores_mma`) vs Exact Scalar
// =====================================================================================================================
bool prop_dsa_idx_scores_mma(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct IdxCase {
        uint32_t T         = 80u;
        uint32_t kv_len    = 192u;
        uint32_t page_tok  = 32u;
        uint32_t topk      = 32u;
        uint32_t num_slots = 2u;
        bool     fp8       = false;
        bool     bad_pages = false;
        uint64_t seed      = 1u;
    };
    return stator::prop::check<IdxCase>(
        "nc_w10_dsa_idx_scores_mma_eq_scalar", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kPtok = {16u, 32u, 64u};
            IdxCase                            c;
            c.T         = static_cast<uint32_t>(r.range(64u, 144u));
            c.kv_len    = static_cast<uint32_t>(r.range(96u, 320u));
            c.page_tok  = r.pick(kPtok);
            c.topk      = static_cast<uint32_t>(r.range(16u, 64u));
            c.num_slots = static_cast<uint32_t>(r.range(1u, 3u));
            c.fp8       = r.chance(1, 2);
            c.bad_pages = r.chance(1, 3);
            c.seed      = r.next_u64();
            return c;
        },
        [&](const IdxCase& c, std::string* why) -> bool {
            constexpr uint32_t H = 4u;
            constexpr uint32_t D = 128u;
            Rng                rng(c.seed);
            const uint32_t     maxp      = (c.kv_len + c.page_tok - 1u) / c.page_tok;
            const uint32_t     num_pages = c.num_slots * maxp + 2u;
            const uint32_t     stride    = std::max<uint32_t>(c.kv_len, c.topk);

            const auto q_h = rand_bf16(rng, size_t(c.T) * H * D, -1.0f, 1.0f);
            const auto w_h = rand_bf16(rng, size_t(c.T) * H, 0.1f, 1.5f);
            std::vector<int32_t> pt(size_t(c.num_slots) * maxp, -1);
            for (uint32_t sl = 0u; sl < c.num_slots; ++sl) {
                for (uint32_t p = 0u; p < maxp; ++p) {
                    if (c.bad_pages && ((sl + p) % 5u == 3u)) {
                        pt[size_t(sl) * maxp + p] = -1;
                    } else {
                        pt[size_t(sl) * maxp + p] = static_cast<int32_t>((sl * maxp + p + 1u) % num_pages);
                    }
                }
            }
            std::vector<int32_t> tslot(c.T), tpos(c.T);
            for (uint32_t t = 0u; t < c.T; ++t) {
                if (t % 29u == 7u) {
                    tslot[t] = -1;
                    tpos[t]  = -1;
                } else {
                    tslot[t] = static_cast<int32_t>((t * c.num_slots) / c.T);
                    tpos[t]  = static_cast<int32_t>(rng.below(c.kv_len));
                }
            }

            const size_t kv_rows = size_t(num_pages) * c.page_tok;
            DevBuf       dq, dw, dik, diks, dpt, dts, dtp, dsc_ref, dsc_mma, dtk_ref, dtk_mma;
            PROP_OK(dq.upload(dev, st, q_h));
            PROP_OK(dw.upload(dev, st, w_h));
            PROP_OK(dpt.upload(dev, st, pt));
            PROP_OK(dts.upload(dev, st, tslot));
            PROP_OK(dtp.upload(dev, st, tpos));
            if (c.fp8) {
                std::vector<uint8_t> ik8(kv_rows * D);
                std::vector<float>   sc(kv_rows);
                for (size_t i = 0; i < ik8.size(); ++i) {
                    static constexpr uint8_t kPool[8] = {0x00u, 0x30u, 0x38u, 0x40u, 0x80u, 0xB0u, 0xB8u, 0xC0u};
                    ik8[i]                            = kPool[rng.below(8u)];
                }
                for (size_t i = 0; i < sc.size(); ++i) sc[i] = unif(rng, 0.01f, 0.5f);
                PROP_OK(dik.upload(dev, st, ik8));
                PROP_OK(diks.upload(dev, st, sc));
            } else {
                const auto ik16 = rand_bf16(rng, kv_rows * D, -1.0f, 1.0f);
                PROP_OK(dik.upload(dev, st, ik16));
            }
            const uint64_t sc_bytes = uint64_t(c.T) * stride * 4u;
            const uint64_t tk_bytes = uint64_t(c.T) * c.topk * 4u;
            PROP_OK(dsc_ref.alloc_fill(dev, st, sc_bytes, 0x00));
            PROP_OK(dsc_mma.alloc_fill(dev, st, sc_bytes, 0x00));
            PROP_OK(dtk_ref.alloc_fill(dev, st, tk_bytes, 0xFF));
            PROP_OK(dtk_mma.alloc_fill(dev, st, tk_bytes, 0xFF));

            const float ws = 1.0f / std::sqrt(float(H * D));
            PROP_OK(nc_dsa_indexer_topk(st, dq.view(), dw.view(), dik.view(), dpt.view(), dts.view(), dtp.view(),
                                        dsc_ref.view(), stride, dtk_ref.view(), c.T, maxp, c.page_tok, H, D, c.topk, ws,
                                        c.fp8 ? diks.view() : BufferView{}, /*allow_mma=*/false));
            nc_set_dsa_idx_mma_override_for_test(1);
            const Status sm = nc_dsa_indexer_topk(st, dq.view(), dw.view(), dik.view(), dpt.view(), dts.view(),
                                                  dtp.view(), dsc_mma.view(), stride, dtk_mma.view(), c.T, maxp,
                                                  c.page_tok, H, D, c.topk, ws, c.fp8 ? diks.view() : BufferView{},
                                                  /*allow_mma=*/true);
            nc_set_dsa_idx_mma_override_for_test(-1);
            PROP_OK(sm);

            std::vector<float> h_ref, h_mma;
            PROP_OK(dsc_ref.download(st, &h_ref, size_t(c.T) * stride));
            PROP_OK(dsc_mma.download(st, &h_mma, size_t(c.T) * stride));

            double num = 0.0, den = 0.0;
            for (uint32_t t = 0u; t < c.T; ++t) {
                if (tslot[t] < 0 || tpos[t] < 0) continue;
                const uint32_t L = std::min<uint32_t>(static_cast<uint32_t>(tpos[t]) + 1u, stride);
                if (L <= c.topk) continue;
                for (uint32_t j = 0u; j < L; ++j) {
                    const float r = h_ref[size_t(t) * stride + j];
                    const float g = h_mma[size_t(t) * stride + j];
                    if (std::isinf(r) && r < 0.0f) {
                        if (!(std::isinf(g) && g < 0.0f)) {
                            if (why != nullptr) *why = "invalid page did not produce -inf";
                            return false;
                        }
                        continue;
                    }
                    if (!std::isfinite(g)) {
                        if (why != nullptr) *why = "non-finite MMA indexer score";
                        return false;
                    }
                    const double d = double(g) - double(r);
                    num += d * d;
                    den += double(r) * double(r);
                }
            }
            const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
            if (rel_l2 >= 2e-3) {
                if (why != nullptr) *why = "MMA indexer score rel_l2=" + std::to_string(rel_l2);
                return false;
            }
            return true;
        },
        [](const IdxCase& c) {
            return "T=" + std::to_string(c.T) + " kv=" + std::to_string(c.kv_len) +
                   " fp8=" + std::to_string(c.fp8 ? 1 : 0) + " slots=" + std::to_string(c.num_slots);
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
    ok      = test_mxf8f6f4_mma_oracle(*dev, *st) && ok;
    ok      = prop_mxf8f6f4_mma_probe(*dev, *st, cfg) && ok;
    ok      = prop_dsa_mqa_prefill_mma(*dev, *st, cfg) && ok;
    ok      = prop_dsa_mqa_long_ctx(*dev, *st, cfg) && ok;
    ok      = prop_gdp_householder_wy(*dev, *st, cfg) && ok;
    ok      = prop_moe_grouped_mxf8f4(*dev, *st, cfg) && ok;
    ok      = prop_w10_gdp_conv_and_wy_vsplit(*dev, *st, cfg) && ok;
    ok      = prop_dsa_idx_scores_mma(*dev, *st, cfg) && ok;
    return ok ? 0 : 1;
}
