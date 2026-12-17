// tests/qwen4/test_qwen4_solospec_kernels.cu — GPU unit & bit-exactness verification tests for Qwen4 SoloSpec:
//   1. qw4_solospec_lora_add (row-selective isolation + accuracy vs FP32 CPU reference)
//   2. qw4_solospec_soft_embed_hc_init (mixed fallback + soft top-k carry vs CPU reference)
//   3. qw4_solospec_block_moe_route (exact match to compute_block_shared_moe_cpu on B=16, E=256, K_e=8)
//   4. qw4_solospec_bidir_attn (bidirectional intra-block visibility + gated output vs CPU reference)
//   5. qw4_solospec_tree32_gdn_{conv,recurrent,commit}_exact on branched R=24 tree (0-bit identical to R=1 decode!)
//   6. qw4_solospec_tree32_verdict_exact (T=0 greedy + T>0 Philox4x32-10 sample-and-match vs CPU reference)

#include "models/qwen4/kernels/qw4_solospec_kernels.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_solospec.hpp"
#include "models/qwen4/qwen4_weights.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace stator;
using namespace stator::qwen4;
using namespace stator::qwen4::solospec_detail;

uint64_t g_seed = 0xCAFEBABE12345678ULL;
uint64_t next_u64() noexcept {
    g_seed += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_seed;
    z          = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}
float rand_sym(float mag = 1.0f) noexcept {
    return ((static_cast<float>(next_u64() & 0xFFFFu) / 32767.5f) - 1.0f) * mag;
}
float bf2f(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16u;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}
uint16_t f2bf(float f) noexcept { return f32_to_bf16_rne(f); }

#define TCHECK(cond, msg)                                                                  \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

#define TOK(expr)                                                                          \
    do {                                                                                   \
        Status _s = (expr);                                                                \
        if (!_s.ok()) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, _s.message.c_str()); \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------
// Test 1: Runtime LoRA (row-selective slice isolation + numerical accuracy)
// ---------------------------------------------------------------------------------------------------------------
bool test_lora_add(CudaDevice& dev, CudaStream& stream) {
    const uint32_t total_rows = 12u;
    const uint32_t row_start  = 4u;
    const uint32_t row_count  = 6u; // leaves rows [0..3] and [10..11] untouched (one-pass readiness!)
    const uint32_t k_in       = 256u;
    const uint32_t rank       = 32u;
    const uint32_t n_out      = 192u;
    const float    scale      = 2.0f;

    std::vector<uint16_t> h_x(total_rows * k_in), h_a(rank * k_in), h_b(n_out * rank), h_y0(total_rows * n_out);
    for (auto& v : h_x) v = f2bf(rand_sym(0.5f));
    for (auto& v : h_a) v = f2bf(rand_sym(0.2f));
    for (auto& v : h_b) v = f2bf(rand_sym(0.2f));
    for (auto& v : h_y0) v = f2bf(rand_sym(1.0f));

    // CPU reference
    std::vector<uint16_t> ref_y = h_y0;
    for (uint32_t r = 0; r < row_count; ++r) {
        const uint32_t rr = row_start + r;
        std::vector<float> tmp(rank, 0.0f);
        for (uint32_t rk = 0; rk < rank; ++rk) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < k_in; ++k) acc += bf2f(h_x[rr * k_in + k]) * bf2f(h_a[rk * k_in + k]);
            tmp[rk] = acc;
        }
        for (uint32_t n = 0; n < n_out; ++n) {
            float acc = 0.0f;
            for (uint32_t rk = 0; rk < rank; ++rk) acc += tmp[rk] * bf2f(h_b[n * rank + rk]);
            ref_y[rr * n_out + n] = f2bf(bf2f(h_y0[rr * n_out + n]) + scale * acc);
        }
    }

    CudaBuffer d_x, d_a, d_b, d_tmp, d_y;
    TOK(dev.alloc_device(h_x.size() * 2u, 256u, &d_x));
    TOK(dev.alloc_device(h_a.size() * 2u, 256u, &d_a));
    TOK(dev.alloc_device(h_b.size() * 2u, 256u, &d_b));
    TOK(dev.alloc_device(uint64_t(row_count) * rank * 4u, 256u, &d_tmp));
    TOK(dev.alloc_device(h_y0.size() * 2u, 256u, &d_y));
    TOK(stream.copy_h2d_async(d_x.view(), h_x.data(), h_x.size() * 2u));
    TOK(stream.copy_h2d_async(d_a.view(), h_a.data(), h_a.size() * 2u));
    TOK(stream.copy_h2d_async(d_b.view(), h_b.data(), h_b.size() * 2u));
    TOK(stream.copy_h2d_async(d_y.view(), h_y0.data(), h_y0.size() * 2u));

    SoloSpecLoraAddArgs la{d_x.view(), d_a.view(), d_b.view(), d_tmp.view(), d_y.view(),
                           row_start,  row_count,  k_in,       rank,         n_out,      scale};
    TOK(dispatch_solospec_lora_add(stream, la));
    std::vector<uint16_t> got_y(total_rows * n_out);
    TOK(stream.copy_d2h_async(got_y.data(), d_y.view(), got_y.size() * 2u));
    TOK(stream.synchronize());

    float max_err = 0.0f;
    for (uint32_t r = 0; r < total_rows; ++r) {
        for (uint32_t n = 0; n < n_out; ++n) {
            const uint32_t idx = r * n_out + n;
            if (r < row_start || r >= row_start + row_count) {
                TCHECK(got_y[idx] == h_y0[idx], "untouched rows must be 0-bit identical");
            } else {
                max_err = std::max(max_err, std::fabs(bf2f(got_y[idx]) - bf2f(ref_y[idx])));
            }
        }
    }
    TCHECK(max_err < 2e-2f, "LoRA max error too large");
    std::printf("  [PASS] test_lora_add (row-selective isolation exact, max_err=%.5f)\n", max_err);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2: Soft-token Prediction Carry Embedding + 4-stream HC init
// ---------------------------------------------------------------------------------------------------------------
bool test_soft_embed(CudaDevice& dev, CudaStream& stream) {
    const uint32_t vocab = 64u, D = 128u, HC = 4u, B = 6u;
    std::vector<uint16_t> h_embed(vocab * D);
    for (auto& v : h_embed) v = f2bf(rand_sym(1.0f));

    SoloSpecCarryBlock blk{};
    carry_reset(&blk, B, 4u, 63);
    blk.rows[0].k_valid     = 0u;
    blk.rows[0].fallback_id = 7;
    blk.rows[1].k_valid     = 3u;
    blk.rows[1].ids[0]      = 1; blk.rows[1].probs[0] = 0.5f;
    blk.rows[1].ids[1]      = 2; blk.rows[1].probs[1] = 0.3f;
    blk.rows[1].ids[2]      = 3; blk.rows[1].probs[2] = 0.2f;
    blk.rows[2].k_valid     = 0u; // mask fallback = 63

    CudaBuffer d_carry, d_embed, d_x;
    TOK(dev.alloc_device(sizeof(SoloSpecCarryBlock), 256u, &d_carry));
    TOK(dev.alloc_device(h_embed.size() * 2u, 256u, &d_embed));
    TOK(dev.alloc_device(uint64_t(B) * HC * D * 2u, 256u, &d_x));
    TOK(stream.copy_h2d_async(d_carry.view(), &blk, sizeof(blk)));
    TOK(stream.copy_h2d_async(d_embed.view(), h_embed.data(), h_embed.size() * 2u));

    SoloSpecSoftEmbedArgs sa{d_carry.view(), d_embed.view(), d_x.view(), B, D, HC, vocab};
    TOK(dispatch_solospec_soft_embed_hc_init(stream, sa));
    std::vector<uint16_t> got_x(B * HC * D);
    TOK(stream.copy_d2h_async(got_x.data(), d_x.view(), got_x.size() * 2u));
    TOK(stream.synchronize());

    for (uint32_t d = 0; d < D; ++d) {
        const uint16_t r0 = h_embed[7u * D + d];
        const float    r1f = 0.5f * bf2f(h_embed[1u * D + d]) + 0.3f * bf2f(h_embed[2u * D + d]) +
                             0.2f * bf2f(h_embed[3u * D + d]);
        const uint16_t r2 = h_embed[63u * D + d];
        for (uint32_t s = 0; s < HC; ++s) {
            TCHECK(got_x[(0u * HC + s) * D + d] == r0, "row 0 fallback exact");
            TCHECK(std::fabs(bf2f(got_x[(1u * HC + s) * D + d]) - r1f) < 2e-2f, "row 1 soft carry accuracy");
            TCHECK(got_x[(2u * HC + s) * D + d] == r2, "row 2 mask fallback exact");
        }
    }
    std::printf("  [PASS] test_soft_embed\n");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: Block-shared MoE Eq. 9 GPU vs CPU reference (B=16, E=256, K_e=8)
// ---------------------------------------------------------------------------------------------------------------
bool test_block_moe_route(CudaDevice& dev, CudaStream& stream) {
    const uint32_t R = 16u, E = 256u, Ke = 8u;
    std::vector<uint16_t> h_logits(R * E);
    std::vector<float>    h_probs_ref(R * E);
    for (uint32_t r = 0; r < R; ++r) {
        float mx = -1e30f;
        for (uint32_t e = 0; e < E; ++e) {
            h_logits[r * E + e] = f2bf(rand_sym(3.0f));
            mx                  = std::max(mx, bf2f(h_logits[r * E + e]));
        }
        float sum = 0.0f;
        for (uint32_t e = 0; e < E; ++e) {
            const float v            = std::exp(bf2f(h_logits[r * E + e]) - mx);
            h_probs_ref[r * E + e]   = v;
            sum                     += v;
        }
        for (uint32_t e = 0; e < E; ++e) h_probs_ref[r * E + e] /= sum;
    }

    std::vector<int32_t> ref_shared(Ke), ref_ids(R * Ke);
    std::vector<float>   ref_w(R * Ke);
    TCHECK(compute_block_shared_moe_cpu(h_probs_ref.data(), nullptr, R, E, Ke, kSoloSpecBlockMoeEta, ref_shared.data(),
                                        ref_ids.data(), ref_w.data()),
           "CPU block MoE reference failed");

    CudaBuffer d_logits, d_ids, d_w, d_probs, d_union, d_ucount;
    TOK(dev.alloc_device(h_logits.size() * 2u, 256u, &d_logits));
    TOK(dev.alloc_device(uint64_t(R) * Ke * 4u, 256u, &d_ids));
    TOK(dev.alloc_device(uint64_t(R) * Ke * 2u, 256u, &d_w));
    TOK(dev.alloc_device(uint64_t(R) * E * 4u, 256u, &d_probs));
    TOK(dev.alloc_device(uint64_t(Ke) * 4u, 256u, &d_union));
    TOK(dev.alloc_device(16u, 256u, &d_ucount));
    TOK(stream.copy_h2d_async(d_logits.view(), h_logits.data(), h_logits.size() * 2u));

    SoloSpecBlockMoeRouteArgs br{d_logits.view(), d_ids.view(), d_w.view(), d_probs.view(), d_union.view(),
                                 d_ucount.view(), R,            E,          Ke,             kSoloSpecBlockMoeEta};
    TOK(dispatch_solospec_block_moe_route(stream, br));

    std::vector<int32_t>  got_ids(R * Ke), got_union(Ke);
    std::vector<uint16_t> got_w(R * Ke);
    int32_t               got_uc = 0;
    TOK(stream.copy_d2h_async(got_ids.data(), d_ids.view(), got_ids.size() * 4u));
    TOK(stream.copy_d2h_async(got_w.data(), d_w.view(), got_w.size() * 2u));
    TOK(stream.copy_d2h_async(got_union.data(), d_union.view(), got_union.size() * 4u));
    TOK(stream.copy_d2h_async(&got_uc, d_ucount.view(), 4u));
    TOK(stream.synchronize());

    TCHECK(got_uc == static_cast<int32_t>(Ke), "union_count must equal K_e");
    for (uint32_t j = 0; j < Ke; ++j) {
        TCHECK(got_union[j] == ref_shared[j], "GPU block-shared expert set must match CPU reference");
    }
    float max_werr = 0.0f;
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t j = 0; j < Ke; ++j) {
            TCHECK(got_ids[r * Ke + j] == ref_shared[j], "every row must carry shared expert ids");
            max_werr = std::max(max_werr, std::fabs(bf2f(got_w[r * Ke + j]) - ref_w[r * Ke + j]));
        }
    }
    TCHECK(max_werr < 1e-2f, "block-shared gate weights mismatch");
    std::printf("  [PASS] test_block_moe_route (B=16 E=256 K_e=8 exact expert set, max_werr=%.5f)\n", max_werr);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 4: Bidirectional Intra-Block Attention (row 0 attends future draft tokens!)
// ---------------------------------------------------------------------------------------------------------------
bool test_bidir_attn(CudaDevice& dev, CudaStream& stream) {
    const uint32_t kv_len = 12u, B = 6u, Hq = 4u, Hk = 2u, hd = 64u, pt = 16u;
    const uint32_t tot = kv_len + B;
    const uint32_t npages = (tot + pt - 1u) / pt;

    std::vector<uint16_t> h_q(B * Hq * hd), h_qg(B * 2u * Hq * hd), h_k(npages * pt * Hk * hd),
        h_v(npages * pt * Hk * hd);
    for (auto& v : h_q) v = f2bf(rand_sym(0.5f));
    for (auto& v : h_qg) v = f2bf(rand_sym(0.5f));
    for (auto& v : h_k) v = f2bf(rand_sym(0.5f));
    for (auto& v : h_v) v = f2bf(rand_sym(0.5f));
    std::vector<int32_t> h_pt(npages);
    for (uint32_t i = 0; i < npages; ++i) h_pt[i] = static_cast<int32_t>(i);

    // CPU bidirectional reference: every row r in [0, B) attends ALL [0, kv_len + B).
    std::vector<float> ref_out(B * Hq * hd, 0.0f);
    const float        scale = 1.0f / std::sqrt(float(hd));
    for (uint32_t r = 0; r < B; ++r) {
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t     kvh = h / (Hq / Hk);
            std::vector<float> sc(tot, 0.0f);
            float              mx = -1e30f;
            for (uint32_t p = 0; p < tot; ++p) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) {
                    dot += bf2f(h_q[(r * Hq + h) * hd + d]) * bf2f(h_k[(p * Hk + kvh) * hd + d]);
                }
                sc[p] = dot * scale;
                mx    = std::max(mx, sc[p]);
            }
            float z = 0.0f;
            for (uint32_t p = 0; p < tot; ++p) {
                sc[p] = std::exp(sc[p] - mx);
                z    += sc[p];
            }
            for (uint32_t d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (uint32_t p = 0; p < tot; ++p) acc += (sc[p] / z) * bf2f(h_v[(p * Hk + kvh) * hd + d]);
                const float g = 1.0f / (1.0f + std::exp(-bf2f(h_qg[(r * Hq + h) * 2u * hd + hd + d])));
                ref_out[(r * Hq + h) * hd + d] = acc * g;
            }
        }
    }

    CudaBuffer d_q, d_qg, d_k, d_v, d_pt, d_out;
    TOK(dev.alloc_device(h_q.size() * 2u, 256u, &d_q));
    TOK(dev.alloc_device(h_qg.size() * 2u, 256u, &d_qg));
    TOK(dev.alloc_device(h_k.size() * 2u, 256u, &d_k));
    TOK(dev.alloc_device(h_v.size() * 2u, 256u, &d_v));
    TOK(dev.alloc_device(h_pt.size() * 4u, 256u, &d_pt));
    TOK(dev.alloc_device(h_q.size() * 2u, 256u, &d_out));
    TOK(stream.copy_h2d_async(d_q.view(), h_q.data(), h_q.size() * 2u));
    TOK(stream.copy_h2d_async(d_qg.view(), h_qg.data(), h_qg.size() * 2u));
    TOK(stream.copy_h2d_async(d_k.view(), h_k.data(), h_k.size() * 2u));
    TOK(stream.copy_h2d_async(d_v.view(), h_v.data(), h_v.size() * 2u));
    TOK(stream.copy_h2d_async(d_pt.view(), h_pt.data(), h_pt.size() * 4u));

    SoloSpecBidirAttnArgs ba{};
    ba.q = d_q.view(); ba.gate = d_qg.view(uint64_t(hd) * 2u); ba.k_pool = d_k.view(); ba.v_pool = d_v.view();
    ba.page_table = d_pt.view(); ba.out = d_out.view(); ba.rows = B; ba.kv_len = kv_len; ba.heads = Hq; ba.hk = Hk;
    ba.head_dim = hd; ba.page_tokens = pt; ba.q_row_stride = Hq * hd; ba.q_head_stride = hd;
    ba.g_row_stride = 2u * Hq * hd; ba.g_head_stride = 2u * hd; ba.o_row_stride = Hq * hd; ba.o_head_stride = hd;
    TOK(dispatch_solospec_bidir_attn(stream, ba));

    std::vector<uint16_t> got(h_q.size());
    TOK(stream.copy_d2h_async(got.data(), d_out.view(), got.size() * 2u));
    TOK(stream.synchronize());

    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::fabs(bf2f(got[i]) - ref_out[i]));
    TCHECK(max_err < 1e-2f, "bidirectional attention error too high");
    std::printf("  [PASS] test_bidir_attn (max_err=%.5f)\n", max_err);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 5: TreePlan32 GDN 4-slot DFS Verify + Commit — 0-BIT IDENTICAL to sequential R=1 decode!
// ---------------------------------------------------------------------------------------------------------------
bool test_tree32_gdn_bit_exact(CudaDevice& dev, CudaStream& stream, const Qwen4Kernels& kern) {
    const uint32_t R = 24u, Hk = 2u, Hv = 4u, C = (2u * Hk + Hv) * 128u;
    const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);

    // Build a deeply branched 24-node binary-ish tree exercising >= 3 GDN scratch slots.
    TreePlan32 plan{};
    tree32_reset(&plan, 100);
    plan.num_nodes = static_cast<int32_t>(R);
    for (uint32_t r = 1u; r < R; ++r) {
        plan.parent[r]    = static_cast<int8_t>((r - 1u) / 2u);
        plan.token_ids[r] = static_cast<int32_t>(100u + r);
    }
    TCHECK(schedule_tree32_gdn(&plan, /*keep_node=*/19), "schedule 24-node binary tree");
    TCHECK(validate_tree32(plan) && plan.gdn_slots_used >= 3u && plan.gdn_slots_used <= 4u,
           "24-node binary tree must exercise 3..4 scratch slots");

    std::vector<uint16_t> h_mixed(R * C), h_conv_in(3u * C), h_conv_w(C * 4u);
    std::vector<float>    h_beta(R * Hv), h_g(R * Hv), h_state0(Hv * 128u * 128u);
    for (auto& v : h_mixed) v = f2bf(rand_sym(0.5f));
    for (auto& v : h_conv_in) v = f2bf(rand_sym(0.5f));
    for (auto& v : h_conv_w) v = f2bf(rand_sym(0.5f));
    for (auto& v : h_beta) v = 0.1f + 0.4f * std::fabs(rand_sym(1.0f));
    for (auto& v : h_g) v = -0.1f - 0.5f * std::fabs(rand_sym(1.0f));
    for (auto& v : h_state0) v = rand_sym(0.25f);

    CudaBuffer d_plan, d_verdict, d_mixed, d_conv_in, d_conv_w, d_conv_out, d_conv_new;
    CudaBuffer d_beta, d_g, d_sbase, d_sout, d_scr[kSoloSpecGdnScratchSlots], d_out, d_tape;
    TOK(dev.alloc_device(sizeof(TreePlan32), 256u, &d_plan));
    TOK(dev.alloc_device(sizeof(TreeVerdict32), 256u, &d_verdict));
    TOK(dev.alloc_device(h_mixed.size() * 2u, 256u, &d_mixed));
    TOK(dev.alloc_device(h_conv_in.size() * 2u, 256u, &d_conv_in));
    TOK(dev.alloc_device(h_conv_w.size() * 2u, 256u, &d_conv_w));
    TOK(dev.alloc_device(h_mixed.size() * 2u, 256u, &d_conv_out));
    TOK(dev.alloc_device(h_conv_in.size() * 2u, 256u, &d_conv_new));
    TOK(dev.alloc_device(h_beta.size() * 4u, 256u, &d_beta));
    TOK(dev.alloc_device(h_g.size() * 4u, 256u, &d_g));
    TOK(dev.alloc_device(h_state0.size() * 4u, 256u, &d_sbase));
    TOK(dev.alloc_device(h_state0.size() * 4u, 256u, &d_sout));
    for (uint32_t i = 0; i < kSoloSpecGdnScratchSlots; ++i) TOK(dev.alloc_device(h_state0.size() * 4u, 256u, &d_scr[i]));
    TOK(dev.alloc_device(uint64_t(R) * Hv * 128u * 2u, 256u, &d_out));
    TOK(dev.alloc_device(uint64_t(R) * trb, 256u, &d_tape));

    TOK(stream.copy_h2d_async(d_plan.view(), &plan, sizeof(plan)));
    TOK(stream.copy_h2d_async(d_mixed.view(), h_mixed.data(), h_mixed.size() * 2u));
    TOK(stream.copy_h2d_async(d_conv_in.view(), h_conv_in.data(), h_conv_in.size() * 2u));
    TOK(stream.copy_h2d_async(d_conv_w.view(), h_conv_w.data(), h_conv_w.size() * 2u));
    TOK(stream.copy_h2d_async(d_beta.view(), h_beta.data(), h_beta.size() * 4u));
    TOK(stream.copy_h2d_async(d_g.view(), h_g.data(), h_g.size() * 4u));
    TOK(stream.copy_h2d_async(d_sbase.view(), h_state0.data(), h_state0.size() * 4u));

    // Run TreePlan32 conv + 4-slot DFS GDN recurrent.
    SoloSpecTree32GdnConvArgs ca{d_plan.view(), d_mixed.view(), d_conv_in.view(), d_conv_w.view(), d_conv_out.view(),
                                 d_tape.view(), R, C, true, trb, gdn_tape_mixed_off(Hk, Hv)};
    TOK(dispatch_solospec_tree32_gdn_conv_exact(stream, ca));

    SoloSpecTree32GdnArgs ga{};
    ga.plan = d_plan.view(); ga.qkv = d_conv_out.view(); ga.beta = d_beta.view(); ga.g = d_g.view();
    ga.state_base = d_sbase.view(); ga.state_out = d_sout.view();
    for (uint32_t i = 0; i < kSoloSpecGdnScratchSlots; ++i) ga.scratch[i] = d_scr[i].view();
    ga.out = d_out.view(); ga.tape = d_tape.view(); ga.rows = R; ga.hv = Hv; ga.hk = Hk;
    ga.write_out = true; ga.write_tape = true; ga.tape_row_bytes = trb;
    TOK(dispatch_solospec_tree32_gdn_recurrent_exact(stream, ga));

    std::vector<uint16_t> tree_out(R * Hv * 128u);
    std::vector<float>    tree_keep_state(h_state0.size());
    TOK(stream.copy_d2h_async(tree_out.data(), d_out.view(), tree_out.size() * 2u));
    TOK(stream.copy_d2h_async(tree_keep_state.data(), d_sout.view(), tree_keep_state.size() * 4u));
    TOK(stream.synchronize());

    // Pick a non-keep winning leaf (node 22 != keep_node 19) and commit via replay!
    const uint32_t win_node = 22u;
    TreeVerdict32  ver{};
    ver.win_end_node    = static_cast<int32_t>(win_node);
    ver.accepted_drafts = static_cast<int32_t>(plan.depth[win_node]);
    ver.emitted_count   = ver.accepted_drafts + 1;
    TOK(stream.copy_h2d_async(d_verdict.view(), &ver, sizeof(ver)));

    SoloSpecTree32GdnCommitArgs gc{d_plan.view(), d_verdict.view(), d_tape.view(), d_sbase.view(), d_sout.view(), R,
                                   Hv, Hk, trb};
    TOK(dispatch_solospec_tree32_gdn_commit_exact(stream, gc));
    SoloSpecTree32GdnConvCommitArgs cc{d_plan.view(), d_verdict.view(), d_conv_in.view(), d_tape.view(),
                                       d_conv_new.view(), R, C, trb, gdn_tape_mixed_off(Hk, Hv)};
    TOK(dispatch_solospec_tree32_gdn_conv_commit_exact(stream, cc));

    std::vector<float>    committed_state(h_state0.size());
    std::vector<uint16_t> committed_conv(h_conv_in.size());
    TOK(stream.copy_d2h_async(committed_state.data(), d_sout.view(), committed_state.size() * 4u));
    TOK(stream.copy_d2h_async(committed_conv.data(), d_conv_new.view(), committed_conv.size() * 2u));
    TOK(stream.synchronize());

    // Reference: sequential R=1 decode along the root-to-node chain for EVERY node r in 0..R-1!
    CudaBuffer r_s0, r_s1, r_c0, r_c1, r_mx, r_cy, r_bt, r_gg, r_y;
    TOK(dev.alloc_device(h_state0.size() * 4u, 256u, &r_s0));
    TOK(dev.alloc_device(h_state0.size() * 4u, 256u, &r_s1));
    TOK(dev.alloc_device(h_conv_in.size() * 2u, 256u, &r_c0));
    TOK(dev.alloc_device(h_conv_in.size() * 2u, 256u, &r_c1));
    TOK(dev.alloc_device(uint64_t(C) * 2u, 256u, &r_mx));
    TOK(dev.alloc_device(uint64_t(C) * 2u, 256u, &r_cy));
    TOK(dev.alloc_device(uint64_t(Hv) * 4u, 256u, &r_bt));
    TOK(dev.alloc_device(uint64_t(Hv) * 4u, 256u, &r_gg));
    TOK(dev.alloc_device(uint64_t(Hv) * 128u * 2u, 256u, &r_y));

    for (uint32_t target = 0u; target < R; ++target) {
        std::vector<uint32_t> path;
        for (uint32_t i = 0; i < R; ++i) {
            if (((plan.anc_mask[target] >> i) & 1u) != 0u) path.push_back(i);
        }
        TOK(stream.copy_h2d_async(r_s0.view(), h_state0.data(), h_state0.size() * 4u));
        TOK(stream.copy_h2d_async(r_c0.view(), h_conv_in.data(), h_conv_in.size() * 2u));
        uint32_t cur = 0u;
        for (uint32_t nd : path) {
            TOK(stream.copy_h2d_async(r_mx.view(), h_mixed.data() + size_t(nd) * C, size_t(C) * 2u));
            TOK(stream.copy_h2d_async(r_bt.view(), h_beta.data() + size_t(nd) * Hv, size_t(Hv) * 4u));
            TOK(stream.copy_h2d_async(r_gg.view(), h_g.data() + size_t(nd) * Hv, size_t(Hv) * 4u));
            GdnConvArgs rca{};
            rca.mixed = r_mx.view(); rca.state_in = (cur == 0u ? r_c0.view() : r_c1.view()); rca.w = d_conv_w.view();
            rca.y = r_cy.view(); rca.state_out = (cur == 0u ? r_c1.view() : r_c0.view()); rca.rows = 1u; rca.channels = C;
            TOK(kern.gdn_conv(stream, rca));
            GdnRecurrentArgs rga{};
            rga.qkv = r_cy.view(); rga.beta = r_bt.view(); rga.g = r_gg.view();
            rga.state_in = (cur == 0u ? r_s0.view() : r_s1.view());
            rga.state_out = (cur == 0u ? r_s1.view() : r_s0.view());
            rga.out = r_y.view(); rga.rows = 1u; rga.hv = Hv; rga.hk = Hk; rga.write_out = true;
            TOK(kern.gdn_recurrent(stream, rga));
            cur ^= 1u;
        }
        std::vector<uint16_t> ref_y(Hv * 128u);
        TOK(stream.copy_d2h_async(ref_y.data(), r_y.view(), ref_y.size() * 2u));
        TOK(stream.synchronize());
        // 0-BIT IDENTICAL output check for EVERY single node of the 24-node tree!
        TCHECK(std::memcmp(ref_y.data(), tree_out.data() + size_t(target) * Hv * 128u, ref_y.size() * 2u) == 0,
               "TreePlan32 GDN output must be 0-bit identical to R=1 sequential decode");

        if (target == static_cast<uint32_t>(plan.keep_node)) {
            std::vector<float> ref_st(h_state0.size());
            TOK(stream.copy_d2h_async(ref_st.data(), (cur == 0u ? r_s0.view() : r_s1.view()), ref_st.size() * 4u));
            TOK(stream.synchronize());
            TCHECK(std::memcmp(ref_st.data(), tree_keep_state.data(), ref_st.size() * 4u) == 0,
                   "keep_node GDN post-state must be 0-bit identical to R=1 sequential decode");
        }
        if (target == win_node) {
            std::vector<float>    ref_st(h_state0.size());
            std::vector<uint16_t> ref_cv(h_conv_in.size());
            TOK(stream.copy_d2h_async(ref_st.data(), (cur == 0u ? r_s0.view() : r_s1.view()), ref_st.size() * 4u));
            TOK(stream.copy_d2h_async(ref_cv.data(), (cur == 0u ? r_c0.view() : r_c1.view()), ref_cv.size() * 2u));
            TOK(stream.synchronize());
            TCHECK(std::memcmp(ref_st.data(), committed_state.data(), ref_st.size() * 4u) == 0,
                   "committed GDN replay state must be 0-bit identical to R=1 sequential decode");
            TCHECK(std::memcmp(ref_cv.data(), committed_conv.data(), ref_cv.size() * 2u) == 0,
                   "committed GDN conv ring must be 0-bit identical to R=1 sequential decode");
        }
    }

    std::printf("  [PASS] test_tree32_gdn_bit_exact (R=24, %u scratch slots: 0-bit identical to R=1 decode on all 24 nodes + commit)\n",
                plan.gdn_slots_used);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 6: TreePlan32 Verdict (T=0 greedy + T>0 Philox4x32-10 sample-and-match vs CPU reference)
// ---------------------------------------------------------------------------------------------------------------
bool test_tree32_verdict(CudaDevice& dev, CudaStream& stream) {
    const uint32_t R = 10u, V = 256u;
    TreePlan32     plan{};
    tree32_reset(&plan, 5);
    plan.num_nodes    = static_cast<int32_t>(R);
    plan.parent[1]    = 0; plan.token_ids[1] = 10;
    plan.parent[2]    = 0; plan.token_ids[2] = 20;
    plan.parent[3]    = 1; plan.token_ids[3] = 11;
    plan.parent[4]    = 2; plan.token_ids[4] = 21;
    plan.parent[5]    = 2; plan.token_ids[5] = 22;
    plan.parent[6]    = 4; plan.token_ids[6] = 23;
    plan.parent[7]    = 5; plan.token_ids[7] = 24;
    plan.parent[8]    = 6; plan.token_ids[8] = 25;
    plan.parent[9]    = 7; plan.token_ids[9] = 26;
    TCHECK(schedule_tree32_gdn(&plan, kTreeKeepAuto), "verdict tree schedule");

    std::vector<float> h_logits(R * V, -5.0f);
    // Force greedy path: 0 -> 2 (tok 20) -> 5 (tok 22) -> 7 (tok 24) -> bonus 99.
    h_logits[0u * V + 20u] = 10.0f;
    h_logits[2u * V + 22u] = 10.0f;
    h_logits[5u * V + 24u] = 10.0f;
    h_logits[7u * V + 99u] = 10.0f;

    CudaBuffer d_plan, d_logits, d_ver;
    TOK(dev.alloc_device(sizeof(TreePlan32), 256u, &d_plan));
    TOK(dev.alloc_device(h_logits.size() * 4u, 256u, &d_logits));
    TOK(dev.alloc_device(sizeof(TreeVerdict32), 256u, &d_ver));
    TOK(stream.copy_h2d_async(d_plan.view(), &plan, sizeof(plan)));
    TOK(stream.copy_h2d_async(d_logits.view(), h_logits.data(), h_logits.size() * 4u));

    // Greedy T = 0 check
    SoloSpecTree32VerdictArgs va{};
    va.plan = d_plan.view(); va.logits = d_logits.view(); va.verdict = d_ver.view();
    va.rows = R; va.vocab = V; va.logit_stride = V; va.temperature = 0.0f;
    TOK(dispatch_solospec_tree32_verdict_exact(stream, va));
    TreeVerdict32 gv{};
    TOK(stream.copy_d2h_async(&gv, d_ver.view(), sizeof(gv)));
    TOK(stream.synchronize());

    TCHECK(gv.accepted_drafts == 3 && gv.emitted_count == 4 && gv.win_end_node == 7 && gv.bonus_tok == 99,
           "greedy branch verdict mismatch");
    TCHECK(gv.node_ids[0] == 0 && gv.node_ids[1] == 2 && gv.node_ids[2] == 5 && gv.node_ids[3] == 7,
           "greedy node_ids mismatch");
    TCHECK(gv.tokens[0] == 20 && gv.tokens[1] == 22 && gv.tokens[2] == 24 && gv.tokens[3] == 99,
           "greedy tokens mismatch");

    // T > 0 Philox4x32-10 sample-and-match exact check vs CPU host Philox
    for (auto& x : h_logits) x = rand_sym(2.0f);
    TOK(stream.copy_h2d_async(d_logits.view(), h_logits.data(), h_logits.size() * 4u));
    const uint64_t seed = 0xDEADBEEF01234567ULL;
    const uint32_t pos0 = 77u;
    const float    T    = 0.8f;
    va.temperature      = T;
    va.seed             = seed;
    va.pos0             = pos0;
    TOK(dispatch_solospec_tree32_verdict_exact(stream, va));
    TOK(stream.copy_d2h_async(&gv, d_ver.view(), sizeof(gv)));
    TOK(stream.synchronize());

    // CPU reference sample-and-match
    const uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
    uint32_t       cur = 0u;
    for (uint32_t d = 0u; d < R; ++d) {
        float   best_s = -1e30f;
        int32_t best_v = 0;
        for (uint32_t v = 0u; v < V; ++v) {
            const auto  rnd = philox4x32_10_host(v, pos0 + plan.depth[cur], 0u, 0x53534847u, k0, k1);
            const float s   = h_logits[cur * V + v] * (1.0f / T) + gumbel_host(rnd[0]);
            if (s > best_s) {
                best_s = s;
                best_v = static_cast<int32_t>(v);
            }
        }
        TCHECK(gv.tokens[d] == best_v, "T>0 sample-and-match token must match CPU Philox reference");
        int32_t hit = -1;
        for (uint32_t r = cur + 1u; r < R; ++r) {
            if (int32_t(plan.parent[r]) == int32_t(cur) && plan.token_ids[r] == best_v) {
                hit = int32_t(r);
                break;
            }
        }
        if (hit >= 0) {
            cur = uint32_t(hit);
        } else {
            TCHECK(gv.accepted_drafts == int32_t(d) && gv.bonus_tok == best_v && gv.win_end_node == int32_t(cur),
                   "T>0 verdict stop state mismatch");
            break;
        }
    }
    std::printf("  [PASS] test_tree32_verdict (T=0 greedy + T>0 Philox sample-and-match exact)\n");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 7 (Property/Regression for Bug #1): Tree32 Attention Streams8 & Streams16/Auto bit-exact vs R=1 decode
// Verifies across randomized short (kv_len < 512) and longer contexts that:
//   - Streams8 is 0-bit identical to sequential R=1 qw4_attn_decode on every root-to-node path;
//   - Auto selects Streams16 (lane*8+e) for aligned head_dim=256 regardless of kv_len, matching Streams16 0-bit.
// ---------------------------------------------------------------------------------------------------------------
bool test_tree32_attn_streams_bit_exact(CudaDevice& dev, CudaStream& stream, const Qwen4Kernels& kern) {
    const uint32_t Hq = 4u, Hk = 2u, hd = 256u, pt = 64u, R = 16u;
    const uint32_t kv_lens[3] = {5u, 27u, 129u};

    for (uint32_t kv_len : kv_lens) {
        TreePlan32 plan{};
        tree32_reset(&plan, 1);
        plan.num_nodes = static_cast<int32_t>(R);
        for (uint32_t r = 1u; r < R; ++r) {
            plan.parent[r]    = static_cast<int8_t>((r - 1u) / 2u);
            plan.token_ids[r] = static_cast<int32_t>(1u + r);
        }
        TCHECK(schedule_tree32_gdn(&plan, 0), "schedule tree32 for attn test");

        const uint32_t total = kv_len + R;
        const uint32_t pages = (total + pt - 1u) / pt;
        std::vector<int32_t>  h_pt(pages);
        for (uint32_t p = 0u; p < pages; ++p) h_pt[p] = static_cast<int32_t>(pages - 1u - p);

        std::vector<uint16_t> h_q(size_t(R) * Hq * hd);
        std::vector<uint16_t> h_qg(size_t(R) * 2u * Hq * hd);
        std::vector<uint16_t> h_kp(size_t(pages) * pt * Hk * hd, 0u);
        std::vector<uint16_t> h_vp(size_t(pages) * pt * Hk * hd, 0u);
        for (auto& v : h_q) v = f2bf(rand_sym(0.5f));
        for (auto& v : h_qg) v = f2bf(rand_sym(0.5f));
        for (uint32_t pos = 0u; pos < total; ++pos) {
            const uint64_t pg = static_cast<uint64_t>(h_pt[pos / pt]);
            const uint64_t sl = pos % pt;
            for (uint32_t kvh = 0u; kvh < Hk; ++kvh) {
                const uint64_t base = ((pg * pt + sl) * Hk + kvh) * hd;
                for (uint32_t d = 0u; d < hd; ++d) {
                    h_kp[base + d] = f2bf(rand_sym(0.5f));
                    h_vp[base + d] = f2bf(rand_sym(0.5f));
                }
            }
        }

        CudaBuffer d_plan, d_q, d_qg, d_kp, d_vp, d_pt, d_o8, d_o16, d_oauto;
        TOK(dev.alloc_device(sizeof(TreePlan32), 256u, &d_plan));
        TOK(dev.alloc_device(h_q.size() * 2u, 256u, &d_q));
        TOK(dev.alloc_device(h_qg.size() * 2u, 256u, &d_qg));
        TOK(dev.alloc_device(h_kp.size() * 2u, 256u, &d_kp));
        TOK(dev.alloc_device(h_vp.size() * 2u, 256u, &d_vp));
        TOK(dev.alloc_device(h_pt.size() * 4u, 256u, &d_pt));
        TOK(dev.alloc_device(h_q.size() * 2u, 256u, &d_o8));
        TOK(dev.alloc_device(h_q.size() * 2u, 256u, &d_o16));
        TOK(dev.alloc_device(h_q.size() * 2u, 256u, &d_oauto));

        TOK(stream.copy_h2d_async(d_plan.view(), &plan, sizeof(plan)));
        TOK(stream.copy_h2d_async(d_q.view(), h_q.data(), h_q.size() * 2u));
        TOK(stream.copy_h2d_async(d_qg.view(), h_qg.data(), h_qg.size() * 2u));
        TOK(stream.copy_h2d_async(d_kp.view(), h_kp.data(), h_kp.size() * 2u));
        TOK(stream.copy_h2d_async(d_vp.view(), h_vp.data(), h_vp.size() * 2u));
        TOK(stream.copy_h2d_async(d_pt.view(), h_pt.data(), h_pt.size() * 4u));

        SoloSpecTree32AttnArgs ta{};
        ta.plan = d_plan.view(); ta.q = d_q.view(); ta.gate = d_qg.view(uint64_t(hd) * 2u);
        ta.k_pool = d_kp.view(); ta.v_pool = d_vp.view(); ta.page_table = d_pt.view();
        ta.rows = R; ta.kv_len = kv_len; ta.heads = Hq; ta.hk = Hk; ta.head_dim = hd; ta.page_tokens = pt;
        ta.q_row_stride = Hq * hd; ta.q_head_stride = hd; ta.g_row_stride = 2u * Hq * hd; ta.g_head_stride = 2u * hd;
        ta.o_row_stride = Hq * hd; ta.o_head_stride = hd; ta.sparse = false;

        ta.out = d_o8.view(); ta.variant = TreeAttnVariant::Streams8;
        TOK(dispatch_solospec_tree32_attn_exact(stream, ta));
        ta.out = d_o16.view(); ta.variant = TreeAttnVariant::Streams16;
        TOK(dispatch_solospec_tree32_attn_exact(stream, ta));
        ta.out = d_oauto.view(); ta.variant = TreeAttnVariant::Auto;
        TOK(dispatch_solospec_tree32_attn_exact(stream, ta));

        std::vector<uint16_t> o8(h_q.size()), o16(h_q.size()), oauto(h_q.size());
        TOK(stream.copy_d2h_async(o8.data(), d_o8.view(), o8.size() * 2u));
        TOK(stream.copy_d2h_async(o16.data(), d_o16.view(), o16.size() * 2u));
        TOK(stream.copy_d2h_async(oauto.data(), d_oauto.view(), oauto.size() * 2u));
        TOK(stream.synchronize());

        // Regression check for Bug #1: Auto MUST select Streams16 for aligned head_dim=256 even when kv_len < 512!
        TCHECK(oauto == o16, "Auto must match Streams16 0-bit for aligned head_dim=256 at all kv_len");

        // Verify Streams8 is 0-bit identical to R=1 qw4_attn_decode along every root-to-node path!
        CudaBuffer d_rkp, d_rvp, d_ro;
        TOK(dev.alloc_device(h_kp.size() * 2u, 256u, &d_rkp));
        TOK(dev.alloc_device(h_vp.size() * 2u, 256u, &d_rvp));
        TOK(dev.alloc_device(size_t(Hq) * hd * 2u, 256u, &d_ro));
        for (uint32_t r = 0u; r < R; ++r) {
            std::vector<uint16_t> rkp = h_kp, rvp = h_vp;
            uint32_t              d_idx = 0u;
            for (uint32_t i = 0u; i < R; ++i) {
                if (((plan.anc_mask[r] >> i) & 1u) == 0u) continue;
                const uint32_t src_pos = kv_len + i;
                const uint32_t dst_pos = kv_len + d_idx;
                const uint64_t spg = static_cast<uint64_t>(h_pt[src_pos / pt]), ssl = src_pos % pt;
                const uint64_t dpg = static_cast<uint64_t>(h_pt[dst_pos / pt]), dsl = dst_pos % pt;
                for (uint32_t kvh = 0u; kvh < Hk; ++kvh) {
                    const uint64_t sb = ((spg * pt + ssl) * Hk + kvh) * hd;
                    const uint64_t db = ((dpg * pt + dsl) * Hk + kvh) * hd;
                    std::memcpy(rkp.data() + db, h_kp.data() + sb, size_t(hd) * 2u);
                    std::memcpy(rvp.data() + db, h_vp.data() + sb, size_t(hd) * 2u);
                }
                ++d_idx;
            }
            TOK(stream.copy_h2d_async(d_rkp.view(), rkp.data(), rkp.size() * 2u));
            TOK(stream.copy_h2d_async(d_rvp.view(), rvp.data(), rvp.size() * 2u));
            AttnArgs aa{};
            aa.q = d_q.view(uint64_t(r) * Hq * hd * 2u, uint64_t(Hq) * hd * 2u);
            aa.gate = d_qg.view(uint64_t(r) * 2u * Hq * hd * 2u + uint64_t(hd) * 2u, uint64_t(2u * Hq - 1u) * hd * 2u);
            aa.k_pool = d_rkp.view(); aa.v_pool = d_rvp.view(); aa.page_table = d_pt.view(); aa.out = d_ro.view();
            aa.rows = 1u; aa.pos0 = kv_len + plan.depth[r]; aa.heads = Hq; aa.hk = Hk; aa.head_dim = hd;
            aa.page_tokens = pt; aa.q_row_stride = Hq * hd; aa.q_head_stride = hd;
            aa.g_row_stride = 2u * Hq * hd; aa.g_head_stride = 2u * hd; aa.o_row_stride = Hq * hd; aa.o_head_stride = hd;
            aa.sparse = false;
            TOK(kern.attn_decode(stream, aa));
            std::vector<uint16_t> ro(size_t(Hq) * hd);
            TOK(stream.copy_d2h_async(ro.data(), d_ro.view(), ro.size() * 2u));
            TOK(stream.synchronize());
            const uint16_t* got = o8.data() + size_t(r) * Hq * hd;
            for (size_t i = 0; i < ro.size(); ++i) {
                TCHECK(got[i] == ro[i], "Streams8 tree32 attn must be 0-bit identical to R=1 attn_decode");
            }
        }
    }
    std::printf("  [PASS] test_tree32_attn_streams_bit_exact (kv_len=5,27,129: Auto==Streams16 & Streams8==R=1 0-bit)\n");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 8 (Property/Regression for Bug #3): GPU-stream-ordered copy on unwired host memory (no CPU staging race)
// Exercises back-to-back GPU write -> save(unwired->dev) -> overwrite(unwired) -> restore(dev->unwired)
// across 32 trials WITHOUT host syncs between operations, catching any regression to pageable cudaMemcpyAsync.
// ---------------------------------------------------------------------------------------------------------------
bool test_qsa_key_copy_unwired_stream_order(CudaDevice& dev, CudaStream& stream) {
    const uint32_t kDim = 128u;
    const uint32_t kTrials = 32u;
    CudaBuffer unwired_pool, dev_save, dev_pat_a, dev_pat_b;
    TOK(dev.alloc_unwired_host(uint64_t(kTrials) * kDim * 2u, &unwired_pool));
    TOK(dev.alloc_device(uint64_t(kDim) * 2u, 256u, &dev_save));
    TOK(dev.alloc_device(uint64_t(kTrials) * kDim * 2u, 256u, &dev_pat_a));
    TOK(dev.alloc_device(uint64_t(kTrials) * kDim * 2u, 256u, &dev_pat_b));

    std::vector<uint16_t> pat_a(size_t(kTrials) * kDim), pat_b(size_t(kTrials) * kDim);
    for (uint32_t i = 0u; i < kTrials * kDim; ++i) {
        pat_a[i] = static_cast<uint16_t>(0x3C00u ^ (i * 2654435761u >> 16));
        pat_b[i] = static_cast<uint16_t>(0xBC00u ^ ((i + 777u) * 2246822519u >> 16));
    }
    TOK(stream.copy_h2d_async(dev_pat_a.view(), pat_a.data(), pat_a.size() * 2u));
    TOK(stream.copy_h2d_async(dev_pat_b.view(), pat_b.data(), pat_b.size() * 2u));
    TOK(stream.synchronize());

    // Zero unwired pool first on host, then enqueue ALL 32 GPU write -> save -> overwrite -> restore chains
    // on the stream with ZERO host synchronizations in between!
    std::memset(unwired_pool.host_ptr, 0, static_cast<size_t>(unwired_pool.size));
    const uint64_t row_bytes = uint64_t(kDim) * 2u;
    for (uint32_t t = 0u; t < kTrials; ++t) {
        const BufferView slot = unwired_pool.view(uint64_t(t) * row_bytes, row_bytes);
        const BufferView pa   = dev_pat_a.view(uint64_t(t) * row_bytes, row_bytes);
        const BufferView pb   = dev_pat_b.view(uint64_t(t) * row_bytes, row_bytes);
        // 1. GPU writes pat_a into unwired slot
        TOK(dispatch_solospec_qsa_key_copy_exact(stream, slot, pa, kDim));
        // 2. Save unwired slot -> dev_save (must see pat_a, NOT pre-kernel 0s!)
        TOK(dispatch_solospec_qsa_key_copy_exact(stream, dev_save.view(), slot, kDim));
        // 3. Overwrite unwired slot with pat_b
        TOK(dispatch_solospec_qsa_key_copy_exact(stream, slot, pb, kDim));
        // 4. Restore dev_save -> unwired slot (must restore pat_a, 0-bit exact!)
        TOK(dispatch_solospec_qsa_key_copy_exact(stream, slot, dev_save.view(), kDim));
    }
    TOK(stream.synchronize());

    const auto* got = static_cast<const uint16_t*>(unwired_pool.host_ptr);
    for (size_t i = 0; i < pat_a.size(); ++i) {
        TCHECK(got[i] == pat_a[i], "unwired qsa_key save/restore raced with in-flight GPU writes");
    }
    std::printf("  [PASS] test_qsa_key_copy_unwired_stream_order (%u unsynced unwired save/overwrite/restore trials 0-bit exact)\n",
                kTrials);
    return true;
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("No CUDA GPU detected — skipping test_qwen4_solospec_kernels (exit 77).\n");
        return 77;
    }
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    if (!CudaDevice::create(&dev, 0).ok() || !CudaStream::create(*dev, &stream).ok()) {
        std::fprintf(stderr, "Failed to initialize CUDA device/stream.\n");
        return 1;
    }
    Qwen4Kernels kern;
    if (!kern.init(*dev).ok()) {
        std::fprintf(stderr, "Failed to initialize Qwen4Kernels.\n");
        return 1;
    }

    std::printf("Running test_qwen4_solospec_kernels...\n");
    if (!test_lora_add(*dev, *stream)) return 1;
    if (!test_soft_embed(*dev, *stream)) return 1;
    if (!test_block_moe_route(*dev, *stream)) return 1;
    if (!test_bidir_attn(*dev, *stream)) return 1;
    if (!test_tree32_gdn_bit_exact(*dev, *stream, kern)) return 1;
    if (!test_tree32_verdict(*dev, *stream)) return 1;
    if (!test_tree32_attn_streams_bit_exact(*dev, *stream, kern)) return 1;
    if (!test_qsa_key_copy_unwired_stream_order(*dev, *stream)) return 1;
    std::printf("ALL test_qwen4_solospec_kernels checks PASSED.\n");
    return 0;
}
