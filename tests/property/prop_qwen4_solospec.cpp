// tests/property/prop_qwen4_solospec.cpp — Deterministic-seed randomized property tests for Qwen4 SoloSpec
// host logic (TreePlan32 4-slot GDN DFS scheduler, marginal & LiteTree builders, prediction carry shift,
// block-shared MoE Eq. 9 reference, and safetensors header parser).

#include "models/qwen4/qwen4_solospec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace stator;
using namespace stator::qwen4;
using namespace stator::qwen4::solospec_detail;

uint64_t g_rng = 0x534F4C4F53504543ULL;

uint64_t rng_next() noexcept {
    g_rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_rng;
    z          = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

uint32_t rng_u32(uint32_t lo, uint32_t hi) noexcept {
    return lo + static_cast<uint32_t>(rng_next() % static_cast<uint64_t>(hi - lo + 1u));
}

float rng_f32() noexcept { return static_cast<float>(rng_next() & 0xFFFFFFu) / 16777216.0f; }

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));              \
            return false;                                                                       \
        }                                                                                       \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------
// Property 1: 4-slot GDN DFS invariant across 2,500 random & adversarial R <= 32 trees x keep_node choices
// ---------------------------------------------------------------------------------------------------------------
bool prop_tree32_gdn_4slots() {
    uint32_t max_slots_seen = 0u;
    uint32_t checked        = 0u;

    auto test_tree = [&](const std::vector<int8_t>& parents) -> bool {
        const int32_t R = static_cast<int32_t>(parents.size());
        // Test keep_node = Auto, None, root, last leaf, and 2 random internal/leaf nodes.
        const int32_t keeps[] = {kTreeKeepAuto, kTreeKeepNone, 0, R - 1, static_cast<int32_t>(rng_u32(0u, uint32_t(R - 1)))};
        for (int32_t kn : keeps) {
            TreePlan32 p{};
            tree32_reset(&p, 100);
            p.num_nodes = R;
            for (int32_t r = 0; r < R; ++r) {
                p.parent[r]    = parents[static_cast<size_t>(r)];
                p.token_ids[r] = 100 + r;
            }
            CHECK(schedule_tree32_gdn(&p, kn), "schedule_tree32_gdn must succeed with <= 4 scratch slots");
            CHECK(validate_tree32(p), "validate_tree32 must accept scheduled tree");
            CHECK(p.gdn_slots_used <= kSoloSpecGdnScratchSlots, "gdn_slots_used must be <= 4");
            if (p.gdn_slots_used > max_slots_seen) max_slots_seen = p.gdn_slots_used;

            // Canonicalize must preserve topology validity and place main chain at 0..chain_len-1.
            TreePlan32 canon{};
            uint32_t   chain_len = 0u;
            CHECK(tree32_canonicalize(p, &canon, &chain_len), "tree32_canonicalize must succeed");
            CHECK(validate_tree32(canon), "canonicalized TreePlan32 must validate");
            CHECK(chain_len >= 1u && chain_len <= static_cast<uint32_t>(R), "valid chain_len");
            for (uint32_t d = 1u; d < chain_len; ++d) {
                CHECK(canon.parent[d] == static_cast<int8_t>(d - 1u), "main chain must occupy 0..chain_len-1");
            }
            ++checked;
        }
        return true;
    };

    // Adversarial worst-case trees at R = 32:
    //   1. Complete binary tree (maximizes register/scratch pressure: requires 4 slots!)
    {
        std::vector<int8_t> par(32, -1);
        for (int32_t r = 1; r < 32; ++r) par[static_cast<size_t>(r)] = static_cast<int8_t>((r - 1) / 2);
        if (!test_tree(par)) return false;
    }
    //   2. Pure linear chain R = 32 (requires 0 slots)
    {
        std::vector<int8_t> par(32, -1);
        for (int32_t r = 1; r < 32; ++r) par[static_cast<size_t>(r)] = static_cast<int8_t>(r - 1);
        if (!test_tree(par)) return false;
    }
    //   3. Pure star R = 32 (all children of root; requires 1 slot)
    {
        std::vector<int8_t> par(32, -1);
        for (int32_t r = 1; r < 32; ++r) par[static_cast<size_t>(r)] = 0;
        if (!test_tree(par)) return false;
    }
    //   4. 31-node binary tree hanging off root + keep_node on single child (worst-case keep-path side subtree = 30)
    {
        std::vector<int8_t> par(32, -1);
        par[1] = 0;
        par[2] = 0;
        for (int32_t r = 3; r < 32; ++r) {
            par[static_cast<size_t>(r)] = static_cast<int8_t>(1 + (r - 2) / 2);
        }
        if (!test_tree(par)) return false;
    }

    // 500 random trees across R in [1, 32] (5 keep_nodes each = 2,500+ schedule proofs).
    for (uint32_t trial = 0; trial < 500u; ++trial) {
        const uint32_t      R = rng_u32(1u, kSoloSpecMaxTreeNodes);
        std::vector<int8_t> par(R, -1);
        const uint32_t      mode = trial % 3u;
        for (uint32_t r = 1u; r < R; ++r) {
            if (mode == 0u) {
                par[r] = static_cast<int8_t>(rng_u32(0u, r - 1u)); // uniform random recursive tree
            } else if (mode == 1u) {
                par[r] = static_cast<int8_t>(r - 1u - rng_u32(0u, std::min<uint32_t>(r - 1u, 2u))); // deep bushy
            } else {
                par[r] = static_cast<int8_t>(rng_u32(0u, std::min<uint32_t>(r - 1u, 4u))); // shallow bushy
            }
        }
        if (!test_tree(par)) return false;
    }

    std::printf("  [PASS] prop_tree32_gdn_4slots (%u schedules verified, max_slots_seen=%u <= 4)\n", checked,
                max_slots_seen);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Property 2: Marginal & LiteTree best-first builders (with & without Philox Gumbel hedge)
// ---------------------------------------------------------------------------------------------------------------
bool prop_tree_builders() {
    for (uint32_t trial = 0; trial < 200u; ++trial) {
        const uint32_t depth = rng_u32(1u, 15u);
        const uint32_t K     = rng_u32(2u, 12u);
        const uint32_t N_cap = rng_u32(2u, 32u);

        std::vector<int32_t> pos_ids(size_t(depth) * K);
        std::vector<float>   pos_logp(size_t(depth) * K);
        for (uint32_t d = 0; d < depth; ++d) {
            float sum = 0.0f;
            float p[kSoloSpecMaxTopK];
            for (uint32_t c = 0; c < K; ++c) {
                pos_ids[size_t(d) * K + c] = static_cast<int32_t>(1000u + d * 100u + c);
                p[c]                       = 0.01f + rng_f32() * std::exp(-0.5f * float(c));
                sum                       += p[c];
            }
            for (uint32_t c = 0; c < K; ++c) {
                pos_logp[size_t(d) * K + c] = std::log(p[c] / sum);
            }
        }

        // Marginal builder (T=0 and T>0 with hedge)
        MarginalTreeInput mi{};
        mi.anchor       = 42;
        mi.depth        = depth;
        mi.top_k        = K;
        mi.max_nodes    = N_cap;
        mi.pos_ids      = pos_ids.data();
        mi.pos_logp     = pos_logp.data();
        mi.temperature  = (trial & 1u) ? 1.0f : 0.0f;
        mi.hedge_weight = (trial & 1u) ? 0.5f : 0.0f;
        mi.seed         = 0x123456789ABCDEF0ULL ^ trial;
        mi.pos0         = trial * 17u;
        mi.force_linear = (trial % 7u) == 0u;

        TreePlan32 tp{};
        CHECK(build_solospec_marginal_tree(mi, &tp), "build_solospec_marginal_tree failed");
        CHECK(validate_tree32(tp), "marginal TreePlan32 failed validation");
        CHECK(tp.num_nodes >= 2 && tp.num_nodes <= static_cast<int32_t>(N_cap), "marginal num_nodes bounds");
        if (mi.force_linear) CHECK(!tp.is_branched(), "force_linear must not branch");

        // Verify unique sibling tokens per parent.
        for (int32_t r = 1; r < tp.num_nodes; ++r) {
            for (int32_t s = r + 1; s < tp.num_nodes; ++s) {
                if (tp.parent[r] == tp.parent[s]) {
                    CHECK(tp.token_ids[r] != tp.token_ids[s], "duplicate sibling token in marginal tree");
                }
            }
        }

        // LiteTree builder with parent-conditioned scores [depth, K+1, K].
        std::vector<float> lt_scores(size_t(depth) * (K + 1u) * K);
        for (uint32_t d = 0; d < depth; ++d) {
            for (uint32_t ps = 0; ps <= K; ++ps) {
                float sum = 0.0f;
                float p[kSoloSpecMaxTopK];
                for (uint32_t c = 0; c < K; ++c) {
                    p[c] = 0.01f + rng_f32();
                    sum += p[c];
                }
                for (uint32_t c = 0; c < K; ++c) {
                    lt_scores[(size_t(d) * (K + 1u) + ps) * K + c] = std::log(p[c] / sum);
                }
            }
        }
        LiteTreeInput li{};
        li.anchor       = 42;
        li.depth        = depth;
        li.top_k        = K;
        li.max_nodes    = N_cap;
        li.pos_ids      = pos_ids.data();
        li.scores       = lt_scores.data();
        li.force_linear = (trial % 11u) == 0u;

        TreePlan32 ltp{};
        CHECK(build_solospec_litetree(li, &ltp), "build_solospec_litetree failed");
        CHECK(validate_tree32(ltp), "LiteTree TreePlan32 failed validation");
        CHECK(ltp.num_nodes >= 2 && ltp.num_nodes <= static_cast<int32_t>(N_cap), "litetree num_nodes bounds");
    }

    std::printf("  [PASS] prop_tree_builders (200 randomized marginal + LiteTree builds)\n");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Property 3: Prediction Carry shift state machine invariants
// ---------------------------------------------------------------------------------------------------------------
bool prop_carry_shift() {
    for (uint32_t trial = 0; trial < 200u; ++trial) {
        const uint32_t B       = rng_u32(4u, 32u);
        const uint32_t carry_k = rng_u32(1u, kSoloSpecMaxCarryK);
        TreePlan32     plan{};
        tree32_reset(&plan, 10);
        plan.num_nodes = static_cast<int32_t>(B);
        for (uint32_t r = 1u; r < B; ++r) {
            plan.parent[r]    = static_cast<int8_t>(r <= 4u ? r - 1u : rng_u32(0u, r - 1u));
            plan.token_ids[r] = static_cast<int32_t>(20 + r);
        }
        CHECK(schedule_tree32_gdn(&plan, kTreeKeepAuto), "carry test plan schedule");

        const int32_t win = static_cast<int32_t>(rng_u32(0u, B - 1u));
        TreeVerdict32 v{};
        v.win_end_node    = win;
        v.accepted_drafts = static_cast<int32_t>(plan.depth[win]);
        v.emitted_count   = v.accepted_drafts + 1;
        v.bonus_tok       = 9999;

        int32_t src_nodes[kSoloSpecMaxBlock];
        compute_carry_source_nodes(plan, v, B, src_nodes);
        CHECK(src_nodes[0] == -1, "row 0 never uses carry");

        std::vector<int32_t> topk_ids(size_t(B) * carry_k);
        std::vector<float>   topk_probs(size_t(B) * carry_k);
        for (uint32_t r = 0; r < B; ++r) {
            for (uint32_t k = 0; k < carry_k; ++k) {
                topk_ids[size_t(r) * carry_k + k]   = static_cast<int32_t>(500 + r * 20 + k);
                topk_probs[size_t(r) * carry_k + k] = 0.05f + rng_f32();
            }
        }

        SoloSpecCarryBlock blk{};
        carry_reset(&blk, B, carry_k, kSoloSpecMaskTokenId);
        carry_update_from_verify(&blk, v.bonus_tok, B, src_nodes, topk_ids.data(), topk_probs.data(), carry_k);

        CHECK(blk.rows[0].k_valid == 0u && blk.rows[0].fallback_id == v.bonus_tok,
              "row 0 must be exact next_anchor with k_valid == 0");
        for (uint32_t j = 1u; j < B; ++j) {
            if (src_nodes[j] >= 0) {
                CHECK(blk.rows[j].k_valid == carry_k, "carried row must have carry_k valid entries");
                float sum = 0.0f;
                for (uint32_t k = 0; k < blk.rows[j].k_valid; ++k) {
                    CHECK(blk.rows[j].probs[k] > 0.0f, "carry prob > 0");
                    sum += blk.rows[j].probs[k];
                }
                CHECK(std::fabs(sum - 1.0f) < 1e-4f, "carry probs must normalize to 1.0");
            } else {
                CHECK(blk.rows[j].k_valid == 0u && blk.rows[j].fallback_id == kSoloSpecMaskTokenId,
                      "uncovered tail row must fall back to mask_token_id");
            }
        }
    }
    std::printf("  [PASS] prop_carry_shift (200 randomized carry updates)\n");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Property 4: Block-shared MoE Eq. 9 invariants (reserves, uniqueness, sortedness, weight normalization)
// ---------------------------------------------------------------------------------------------------------------
bool prop_block_shared_moe() {
    for (uint32_t trial = 0; trial < 200u; ++trial) {
        const uint32_t rows = rng_u32(1u, 32u);
        const uint32_t E    = rng_u32(8u, 256u);
        const uint32_t ke   = rng_u32(std::min<uint32_t>(6u, E), std::min<uint32_t>(16u, E));

        std::vector<float> probs(size_t(rows) * E);
        for (uint32_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (uint32_t e = 0; e < E; ++e) {
                const float v = std::exp(-3.0f * rng_f32());
                probs[size_t(r) * E + e] = v;
                sum += v;
            }
            for (uint32_t e = 0; e < E; ++e) probs[size_t(r) * E + e] /= sum;
        }

        std::vector<int32_t> shared(ke, -1);
        std::vector<int32_t> out_ids(size_t(rows) * ke, -1);
        std::vector<float>   out_w(size_t(rows) * ke, 0.0f);
        CHECK(compute_block_shared_moe_cpu(probs.data(), nullptr, rows, E, ke, kSoloSpecBlockMoeEta, shared.data(),
                                           out_ids.data(), out_w.data()),
              "compute_block_shared_moe_cpu failed");

        // Strictly ascending unique experts in [0, E).
        for (uint32_t j = 0; j < ke; ++j) {
            CHECK(shared[j] >= 0 && static_cast<uint32_t>(shared[j]) < E, "expert id in range");
            if (j > 0u) CHECK(shared[j] > shared[j - 1u], "shared experts strictly sorted and unique");
        }
        // Reserve guarantee: top-1 of row 1 (when rows >= 2) and top-1 of row 0 must be in shared.
        auto top1_of = [&](uint32_t r) -> int32_t {
            int32_t best = 0;
            for (uint32_t e = 1u; e < E; ++e) {
                if (probs[size_t(r) * E + e] > probs[size_t(r) * E + static_cast<size_t>(best)]) {
                    best = static_cast<int32_t>(e);
                }
            }
            return best;
        };
        const int32_t t0 = top1_of(0u);
        CHECK(std::binary_search(shared.begin(), shared.end(), t0), "row 0 top-1 expert must be reserved");
        if (rows >= 2u) {
            const int32_t t1 = top1_of(1u);
            CHECK(std::binary_search(shared.begin(), shared.end(), t1), "row 1 top-1 expert must be reserved");
        }
        // Every row uses the exact same expert set and weights sum to 1.
        for (uint32_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (uint32_t j = 0; j < ke; ++j) {
                CHECK(out_ids[size_t(r) * ke + j] == shared[j], "every row must share identical expert ids");
                const float w = out_w[size_t(r) * ke + j];
                CHECK(std::isfinite(w) && w >= 0.0f, "gate weight finite & non-negative");
                sum += w;
            }
            CHECK(std::fabs(sum - 1.0f) < 1e-4f, "per-row gate weights must sum to 1.0");
        }
    }
    std::printf("  [PASS] prop_block_shared_moe (200 randomized Eq. 9 runs)\n");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Property 5: Safetensors header parser correctness & adversarial rejection
// ---------------------------------------------------------------------------------------------------------------
bool prop_safetensors_parser() {
    auto make_st = [](const std::string& json, uint64_t payload_bytes) -> std::vector<uint8_t> {
        const uint64_t       hlen = json.size();
        std::vector<uint8_t> buf(8u + hlen + payload_bytes, 0u);
        std::memcpy(buf.data(), &hlen, 8u);
        std::memcpy(buf.data() + 8u, json.data(), hlen);
        return buf;
    };

    // Valid header with __metadata__ + 2 tensors.
    {
        const std::string j =
            R"({"__metadata__":{"format":"pt","nested":{"a":[1,2]}},"layer.0.lora_A.weight":{"dtype":"BF16","shape":[16,64],"data_offsets":[0,2048]},"layer.0.lora_B.weight":{"dtype":"F32","shape":[128,16],"data_offsets":[2048,10240]}})";
        const auto                     buf = make_st(j, 10240u);
        uint64_t                       doff = 0;
        std::vector<SafetensorsEntry>  entries;
        const Status                   st = parse_safetensors_header(buf, buf.size(), &doff, &entries);
        CHECK(st.ok(), "valid safetensors header must parse");
        CHECK(doff == 8u + j.size(), "data_offset mismatch");
        CHECK(entries.size() == 2u, "expected 2 tensor entries");
        CHECK(entries[0].dtype == "BF16" && entries[0].shape.size() == 2u && entries[0].shape[0] == 16u &&
                  entries[0].shape[1] == 64u,
              "entry 0 metadata mismatch");
        CHECK(entries[1].dtype == "F32" && entries[1].data_begin == 2048u && entries[1].data_end == 10240u,
              "entry 1 metadata mismatch");
    }

    // Adversarial: OOB data_end
    {
        const std::string j   = R"({"t":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,999999]}})";
        const auto        buf = make_st(j, 64u);
        uint64_t          doff = 0;
        std::vector<SafetensorsEntry> entries;
        CHECK(!parse_safetensors_header(buf, buf.size(), &doff, &entries).ok(), "OOB data_end must fail");
    }
    // Adversarial: inverted offsets
    {
        const std::string j   = R"({"t":{"dtype":"BF16","shape":[4,4],"data_offsets":[64,32]}})";
        const auto        buf = make_st(j, 128u);
        uint64_t          doff = 0;
        std::vector<SafetensorsEntry> entries;
        CHECK(!parse_safetensors_header(buf, buf.size(), &doff, &entries).ok(), "inverted offsets must fail");
    }
    // Adversarial: truncated prefix / huge header length
    {
        std::vector<uint8_t> buf(16u, 0xFFu);
        uint64_t             doff = 0;
        std::vector<SafetensorsEntry> entries;
        CHECK(!parse_safetensors_header(buf, buf.size(), &doff, &entries).ok(), "huge header length must fail");
    }

    std::printf("  [PASS] prop_safetensors_parser (valid + adversarial rejection)\n");
    return true;
}

} // namespace

int main() {
    std::printf("Running prop_qwen4_solospec...\n");
    if (!prop_tree32_gdn_4slots()) return 1;
    if (!prop_tree_builders()) return 1;
    if (!prop_carry_shift()) return 1;
    if (!prop_block_shared_moe()) return 1;
    if (!prop_safetensors_parser()) return 1;
    std::printf("ALL prop_qwen4_solospec checks PASSED.\n");
    return 0;
}
