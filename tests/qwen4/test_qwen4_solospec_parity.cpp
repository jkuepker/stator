// tests/qwen4/test_qwen4_solospec_parity.cpp — End-to-end tiny-Qwen4 G1 parity test for SpecMode::SoloSpec:
// Verifies that Qwen4Engine with SpecMode::SoloSpec (LoRA draft + bidirectional block + block-shared MoE +
// soft carry + zero draft PLE + IEEE-strict TreePlan32 verify) produces the 0-BIT-IDENTICAL greedy (T = 0)
// token stream as SpecMode::Off across dense AND sparse-QSA contexts, with both synthetic and PEFT-loaded adapters.

#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_solospec.hpp"

#include "format/bundle_mmap.hpp"
#include "stator/cuda_ctx.hpp"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace stator;
using namespace stator::qwen4;

namespace {

const char* kTinyGenPy = R"PY(
import sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
from tools.eval import qwen4_tiny as qt
from tools.packers.qwen4 import pack_qwen4 as pk
from tools.solospec.loss_and_routing import write_peft_solospec_adapter

EOS, IM_END, V = 273, 275, 640
cfg = qt.make_tiny_config(vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=False)
tc = cfg["text_config"]
tc.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "partial_rotary_factor": 0.25})
tc["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
tensors = qt.make_tiny_tensors(cfg, seed=7)
ck = out / "ckpt"
qt.write_checkpoint(ck, cfg, tensors)
ov = {"im_end_id": IM_END, "served_model_name": "qwen4-tiny-solospec", "git_sha": "fixture"}
pk.pack(ck, out / "tiny.stator", include_mtp=False, metadata_overrides=ov)

# Write a matching PEFT safetensors SoloSpec adapter (rank 8) so Qwen4SoloSpecAdapter::load is exercised E2E.
rng = np.random.default_rng(123)
D = tc["hidden_size"]
Hq = tc["num_attention_heads"]
Hk = tc["num_key_value_heads"]
hd = tc["head_dim"]
Hk_g = tc["linear_num_key_heads"]
Hv_g = tc["linear_num_value_heads"]
C = (2 * Hk_g + Hv_g) * 128
r = 8
ad_t = {}
for l, lt in enumerate(tc["layer_types"]):
    if lt == "full_attention":
        for name, n_out, k_in in [
            ("q_proj", 2 * Hq * hd, D),
            ("k_proj", Hk * hd, D),
            ("v_proj", Hk * hd, D),
            ("o_proj", D, Hq * hd),
        ]:
            pfx = f"base_model.model.model.layers.{l}.self_attn.{name}"
            ad_t[pfx + ".lora_A.weight"] = rng.normal(0.0, 0.02, size=(r, k_in)).astype(np.float32)
            ad_t[pfx + ".lora_B.weight"] = rng.normal(0.0, 0.02, size=(n_out, r)).astype(np.float32)
    else:
        for name, n_out, k_in in [
            ("in_proj_qkv", C, D),
            ("in_proj_z", Hv_g * 128, D),
            ("out_proj", D, Hv_g * 128),
        ]:
            pfx = f"base_model.model.model.layers.{l}.linear_attn.{name}"
            ad_t[pfx + ".lora_A.weight"] = rng.normal(0.0, 0.02, size=(r, k_in)).astype(np.float32)
            ad_t[pfx + ".lora_B.weight"] = rng.normal(0.0, 0.02, size=(n_out, r)).astype(np.float32)

write_peft_solospec_adapter(
    out / "adapter", ad_t, rank=r, lora_alpha=16.0, block_size=12, tree_nodes=12,
    carry_top_k=8, draft_experts=2, mask_token_id=EOS, zero_draft_ple=True,
)
)PY";

bool run_generate(Qwen4Engine& eng, const std::vector<int32_t>& prompt, uint32_t max_tokens, float temp, uint64_t seed,
                  std::vector<int32_t>* out_toks, RequestMetrics* out_m) {
    GenerationRequest req{};
    req.prompt_tokens           = prompt;
    req.sampling.temperature    = temp;
    req.sampling.max_tokens     = max_tokens;
    req.sampling.ignore_eos     = true;
    req.sampling.seed           = seed;
    req.sampling.has_seed       = true;

    std::mutex              mu;
    std::condition_variable cv;
    bool                    done = false;
    bool                    err  = false;
    out_toks->clear();
    const Status st = eng.submit(std::move(req), [&](const TokenStreamEvent& ev) {
        std::lock_guard<std::mutex> lk(mu);
        for (int32_t tid : ev.token_ids) {
            if (tid >= 0) out_toks->push_back(tid);
        }
        if (ev.finish_reason != FinishReason::None) {
            if (ev.finish_reason == FinishReason::Error) err = true;
            if (out_m != nullptr) *out_m = ev.metrics;
            done = true;
            cv.notify_one();
        }
    });
    if (!st.ok()) {
        std::fprintf(stderr, "submit failed: %s\n", st.message.c_str());
        return false;
    }
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return done; });
    return !err;
}

} // namespace

int main() {
    {
        std::unique_ptr<CudaDevice> probe;
        if (!CudaDevice::create(&probe, 0).ok()) {
            std::printf("No CUDA GPU detected — skipping test_qwen4_solospec_parity (exit 77).\n");
            return 77;
        }
    }

    // Locate repo root containing tools/eval/qwen4_tiny.py.
    fs::path repo = fs::current_path();
    while (!repo.empty() && !fs::exists(repo / "tools/eval/qwen4_tiny.py")) {
        const fs::path p = repo.parent_path();
        if (p == repo) break;
        repo = p;
    }
    if (!fs::exists(repo / "tools/eval/qwen4_tiny.py")) {
        std::printf("Cannot locate tools/eval/qwen4_tiny.py — skipping (exit 77).\n");
        return 77;
    }

    const fs::path work = fs::current_path() / "solospec_parity_fixture";
    fs::remove_all(work);
    fs::create_directories(work);
    const fs::path pyfile = work / "gen.py";
    {
        FILE* f = std::fopen(pyfile.c_str(), "wb");
        if (!f) return 1;
        std::fwrite(kTinyGenPy, 1, std::strlen(kTinyGenPy), f);
        std::fclose(f);
    }
    const std::string cmd =
        "PYTHONPATH=\"" + repo.string() + "\" uv run --project \"" + (repo / "tools").string() + "\" python \"" +
        pyfile.string() + "\" \"" + work.string() + "\"";
    if (std::system(cmd.c_str()) != 0) {
        std::printf("uv fixture generation unavailable — skipping (exit 77).\n");
        fs::remove_all(work);
        return 77;
    }

    const std::string bundle_path  = (work / "tiny.stator").string();
    const std::string adapter_path = (work / "adapter").string();
    BundleInfo        info{};
    Status            st = peek_bundle_info(bundle_path, &info);
    if (!st.ok()) {
        std::fprintf(stderr, "peek_bundle_info failed: %s\n", st.message.c_str());
        fs::remove_all(work);
        return 1;
    }

    auto make_cfg = [&](SpecMode mode, const std::string& ad_path, uint32_t B, uint32_t N) {
        EngineConfig cfg{};
        cfg.model_path                  = bundle_path;
        cfg.family                      = ModelFamily::Qwen4;
        cfg.max_model_len               = 256u;
        cfg.max_num_seqs                = 2u;
        cfg.prefill_chunk               = 64u;
        cfg.kv_page_tokens              = 64u;
        cfg.enable_prefix_cache         = false;
        cfg.enable_cuda_graphs          = false;
        cfg.spec.mode                   = mode;
        cfg.spec.solospec_adapter_path  = ad_path;
        cfg.spec.solospec_block_size    = B;
        cfg.spec.solospec_tree_nodes    = N;
        cfg.spec.solospec_carry_top_k   = 8u;
        cfg.spec.solospec_draft_experts = 2u;
        return cfg;
    };

    std::unique_ptr<Qwen4Engine> eng_off, eng_ss_peft, eng_ss_synth;
    st = Qwen4Engine::create(make_cfg(SpecMode::Off, "", 16, 16), info, &eng_off);
    if (!st.ok()) {
        std::fprintf(stderr, "create off failed: %s\n", st.message.c_str());
        fs::remove_all(work);
        return 1;
    }
    st = Qwen4Engine::create(make_cfg(SpecMode::SoloSpec, adapter_path, 12, 12), info, &eng_ss_peft);
    if (!st.ok()) {
        std::fprintf(stderr, "create solospec PEFT failed: %s\n", st.message.c_str());
        fs::remove_all(work);
        return 1;
    }
    st = Qwen4Engine::create(make_cfg(SpecMode::SoloSpec, "synthetic", 16, 16), info, &eng_ss_synth);
    if (!st.ok()) {
        std::fprintf(stderr, "create solospec synthetic failed: %s\n", st.message.c_str());
        fs::remove_all(work);
        return 1;
    }

    eng_off->start();
    eng_ss_peft->start();
    eng_ss_synth->start();

    // Regression: Prometheus spec_enabled must be false when off and true when SoloSpec is active.
    if (eng_off->metrics_snapshot().spec_enabled || !eng_ss_peft->metrics_snapshot().spec_enabled ||
        !eng_ss_synth->metrics_snapshot().spec_enabled) {
        std::fprintf(stderr, "FAIL: Prometheus metrics_snapshot().spec_enabled mismatch\n");
        eng_off->stop();
        eng_ss_peft->stop();
        eng_ss_synth->stop();
        fs::remove_all(work);
        return 1;
    }

    // Prompt 1: short dense QSA crossing into sparse QSA (len 6 -> gen 32 crosses multiple 4-tok QSA groups!);
    // Prompt 2: starts deep in sparse QSA (len 38 > 8*4=32);
    // Prompt 3-4: misaligned QSA group boundaries (len 9, len 15) exercising multi-group off-chain QSA recompress.
    const std::vector<std::vector<int32_t>> prompts = {
        {1, 17, 42, 99, 123, 200},
        {5, 11, 23, 37, 53, 71, 89, 101, 131, 151, 173, 193, 211, 233, 251, 3,
         9, 19, 29, 43, 61, 79, 97, 113, 139, 163, 181, 199, 223, 241, 257, 7,
         13, 31, 47, 67, 83, 107},
        {2, 4, 8, 16, 32, 64, 128, 256, 300},
        {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150},
    };

    bool ok = true;
    // Test both max_tokens=24 (often ends on R=1 decode_one transition after solospec_step) and max_tokens=25
    // (solospec_step-ended) plus repeated T=0 determinism across dense, sparse, and misaligned QSA boundaries.
    const uint32_t gen_lens[2] = {24u, 25u};
    for (uint32_t max_toks : gen_lens) {
        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            std::vector<int32_t> t_off, t_peft, t_peft2, t_synth;
            RequestMetrics       m_off{}, m_peft{}, m_peft2{}, m_synth{};
            if (!run_generate(*eng_off, prompts[pi], max_toks, 0.0f, 1u, &t_off, &m_off) ||
                !run_generate(*eng_ss_peft, prompts[pi], max_toks, 0.0f, 1u, &t_peft, &m_peft) ||
                !run_generate(*eng_ss_peft, prompts[pi], max_toks, 0.0f, 1u, &t_peft2, &m_peft2) ||
                !run_generate(*eng_ss_synth, prompts[pi], max_toks, 0.0f, 1u, &t_synth, &m_synth)) {
                std::fprintf(stderr, "FAIL: generation error on prompt %zu (max_toks=%u)\n", pi, max_toks);
                ok = false;
                break;
            }
            if (t_off != t_peft || t_peft != t_peft2) {
                std::fprintf(stderr, "FAIL: G1 T=0 parity/determinism mismatch (off vs solospec PEFT) on prompt %zu (max_toks=%u steps=%u acc=%u prop=%u)\n",
                             pi, max_toks, m_peft.spec_steps, m_peft.spec_accepted, m_peft.spec_proposed);
                for (size_t i = 0; i < std::min(t_off.size(), t_peft.size()); ++i) {
                    if (t_off[i] != t_peft[i]) {
                        std::fprintf(stderr, "  first diff at idx=%zu (pos=%zu): off=%d peft=%d\n", i,
                                     prompts[pi].size() + i, t_off[i], t_peft[i]);
                        break;
                    }
                }
                ok = false;
                break;
            }
            if (t_off != t_synth) {
                std::fprintf(stderr, "FAIL: G1 T=0 parity mismatch (off vs solospec synthetic B=16) on prompt %zu (max_toks=%u steps=%u)\n",
                             pi, max_toks, m_synth.spec_steps);
                for (size_t i = 0; i < std::min(t_off.size(), t_synth.size()); ++i) {
                    if (t_off[i] != t_synth[i]) {
                        std::fprintf(stderr, "  first diff at idx=%zu (pos=%zu): off=%d synth=%d\n", i,
                                     prompts[pi].size() + i, t_off[i], t_synth[i]);
                        break;
                    }
                }
                ok = false;
                break;
            }
            if (m_peft.spec_steps == 0u || m_synth.spec_steps == 0u) {
                std::fprintf(stderr, "FAIL: solospec did not run spec steps on prompt %zu\n", pi);
                ok = false;
                break;
            }
            std::printf("  [PASS] prompt %zu (len=%zu, gen=%u): T=0 off == solospec(PEFT B=12, steps=%u, x2) == solospec(synth B=16, steps=%u) 0-bit exact!\n",
                        pi, prompts[pi].size(), max_toks, m_peft.spec_steps, m_synth.spec_steps);
        }
        if (!ok) break;
    }

    // T > 0 determinism check: same seed => identical output.
    {
        std::vector<int32_t> t1, t2;
        RequestMetrics       m1{}, m2{};
        if (!run_generate(*eng_ss_peft, prompts[0], 16u, 0.9f, 0x12345678ULL, &t1, &m1) ||
            !run_generate(*eng_ss_peft, prompts[0], 16u, 0.9f, 0x12345678ULL, &t2, &m2) || t1 != t2) {
            std::fprintf(stderr, "FAIL: T>0 seeded determinism mismatch\n");
            ok = false;
        } else {
            std::printf("  [PASS] T=0.9 seeded determinism exact (%zu tokens, steps=%u)\n", t1.size(), m1.spec_steps);
        }
    }

    eng_off->stop();
    eng_ss_peft->stop();
    eng_ss_synth->stop();
    fs::remove_all(work);
    if (!ok) return 1;
    std::printf("ALL test_qwen4_solospec_parity checks PASSED.\n");
    return 0;
}
