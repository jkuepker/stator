// tests/qwen4/test_qwen4_forward.cpp — Qwen4 forward / parity / resume / spec-decode / backend suite (CUDA, GPU required).
//
// Exit codes: 0 = pass, 1 = fail, 77 = SKIP (no CUDA device, `--gpu` without STATOR_QWEN4_BUNDLE, no `uv`).
//
// The tiny fixture (kernel-compatible geometry: D 128, head_dim 256 / rotary 64, GDN dk = dv = 128, QSA dim 128,
// budget 8 groups => dense rows t <= 10, sparse rows t >= 11; 4 layers = 3 GDN + 1 full; E 8 top-2; PLE on layer 1; MTP
// on) is generated at runtime under the build tree (never in the source tree) with `uv run` from tools/eval/qwen4_tiny.py +
// tools/packers/qwen4/pack_qwen4.py, with BF16 goldens from tools/eval/qwen4_reference.py (mode bf16, attn fp32,
// moe_sum fp32 = the canonical reference numerics). Fixture failure is a FAIL.
//
// Sub-checks:
//   1. config:   35B JSON closed forms (PLE hash constants == contract §5.1), per-slot wired state scaled to config
//                (<= 135 MiB on 35B), tiny kv_geometry_spec.
//   2. parity:   per-layer X + final mixer output vs golden (relative tolerance) + final logits (dense / sparse QSA rows
//                reported separately, top-1 with golden-near-tie allowance) on a 48-token and a 330-token prompt;
//                chunked prefill bitwise equal to single-pass prefill; `--no-mtp` bundle bitwise equal to the MTP bundle.
//   3. resume:   P2 = P1 + suffix with the snapshot at P1 (on the 64 grid; EOS inside the prefix): 0-bit diff.
//   4. ssd:      engine A captures -> destroyed -> engine B resumes from SSD with a 0-bit diff.
//   5. residency: no engine buffer overlaps the unwired PLE slab.
//   6. G0:       strict R-row verify pass rows == R sequential R = 1 decode steps, bitwise, R = 2..8.
//   7. G1:       MTP speculative decoding at T = 0 produces the identical token stream as spec off (and drafts happened);
//                T > 0 spec decoding is deterministic per seed and stays in range.
//   8. backend:  tokenizer / chat template / reasoning parser / create_engine / logprobs / submit / slots / metrics.
//
// Deviation from the original (Dynamo) suite: the discrete-decision dumps (QSA selection / MoE route / PLE row ids) are not
// exposed by this engine's debug hook, so the near-tie classification is replaced by per-row top-1 gating with a golden
// near-tie allowance (gap < 2e-2) and separate dense / sparse max_abs gates.

#include "models/qwen4/qwen4_config.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_state_codec.hpp"

#include "format/bundle_mmap.hpp" // peek_bundle_info (the family test target links stator_model_qwen4, not stator_models)

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace stator::qwen4 {
const ModelBackend& backend() noexcept; // src/models/qwen4/qwen4_backend.cpp
}

namespace fs = std::filesystem;
using namespace stator;
using namespace stator::qwen4;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        ++g_checks;                                                                       \
        const Status _s = (expr);                                                         \
        if (!_s.ok()) {                                                                   \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                         _s.message.c_str());                                             \
        }                                                                                 \
    } while (0)

// ---------------------------------------------------------------------------------------------------------
// Fixture generation (Python, uv)
// ---------------------------------------------------------------------------------------------------------
const char* kFixturePy = R"PY(
import json, sys
from pathlib import Path
import numpy as np
import torch

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
from tools.eval import qwen4_tiny as qt
from tools.eval import qwen4_reference as qr
from tools.packers.qwen4 import pack_qwen4 as pk

EOS, IM_END, V = 273, 275, 640
cfg = qt.make_tiny_config(vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=True)
tc = cfg["text_config"]
# Kernel-compatible geometry: GDN dk = dv = 128, QSA dim 128, rotary 64 = 0.25 * 256.
tc.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "partial_rotary_factor": 0.25})
tc["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
tensors = qt.make_tiny_tensors(cfg, seed=0)
ck = out / "ckpt"
qt.write_checkpoint(ck, cfg, tensors)
ov = {"im_end_id": IM_END, "served_model_name": "qwen4-tiny", "git_sha": "fixture"}
pk.pack(ck, out / "tiny.stator", include_mtp=True, metadata_overrides=ov)
pk.pack(ck, out / "tiny-nomtp.stator", include_mtp=False, metadata_overrides=ov)

rng = np.random.default_rng(1234)
main = qt.make_prompts(cfg, 0, 48)[0]["ids"]
long_ = rng.integers(0, EOS, size=330).tolist()
long_[100] = EOS
long_[290] = EOS
long_[9:12] = long_[3:6]
ref = qr.Qwen4Reference(qr.SafetensorsWeights(ck), mode="bf16", attn="fp32", moe_sum="fp32")
g = out / "golden"
g.mkdir(exist_ok=True)
LM = "model.language_model."
for name, ids in (("main", main), ("long", long_)):
    res = ref.forward(ids, collect=True)
    np.asarray(ids, dtype=np.int32).tofile(g / f"{name}_ids.i32")
    res.logits.detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_logits.f32")
    for i in range(tc["num_hidden_layers"]):
        lp = f"{LM}layers.{i}."
        x = res.dumps[lp + "X_out"].detach().to(torch.float32).numpy()
        x.reshape(len(ids), -1).astype(np.float32).tofile(g / f"{name}_x{i}.f32")
    res.dumps["final.h"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_h.f32")

# Synthetic Qwen4 tokenizer: 256 bytes + 17 merges + named specials (BASE == EOS, BASE + 2 == IM_END).
MERGES = [("h", "e"), ("l", "l"), ("ll", "o"), ("he", "llo"), (" ", "w"), ("o", "r"), (" w", "or"), ("l", "d"),
          (" wor", "ld"), (" ", "t"), ("i", "n"), ("in", "g"), (" ", "<"), ("t", "h"), ("in", "k"), ("th", "ink"),
          ("\n", "\n")]
BASE = 256 + len(MERGES)
NAMED = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
         "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
         "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
         "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
         "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>",
         "<tts_text_bos_single>", "<|audio_pad|>"]
assert BASE == EOS and NAMED[2] == "<|im_end|>" and BASE + 2 == IM_END

def tok_bytes(i):
    return bytes([i]) if i < 256 else (MERGES[i - 256][0] + MERGES[i - 256][1]).encode()

def b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
         list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

enc = b2u()
sym = lambda s: "".join(enc[b] for b in s.encode())
tcfg = {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None,
        "added_tokens_decoder": {str(BASE + k): {"content": NAMED[k], "special": not (16 <= k <= 21)}
                                 for k in range(len(NAMED))}}
import base64
tk = out / "tok_tiktoken"
tk.mkdir(exist_ok=True)
with open(tk / "tiktoken.model", "w") as f:
    for i in range(BASE):
        f.write(base64.b64encode(tok_bytes(i)).decode() + " " + str(i) + "\n")
(tk / "tokenizer_config.json").write_text(json.dumps(tcfg))
hf = out / "tok_hf" / "tokenizer-compat"
hf.mkdir(parents=True, exist_ok=True)
tj = {"model": {"type": "BPE", "ignore_merges": True,
                "vocab": {"".join(enc[b] for b in tok_bytes(i)): i for i in range(BASE)},
                "merges": [sym(a) + " " + sym(b) for a, b in MERGES]},
      "added_tokens": [{"id": BASE + k, "content": NAMED[k], "special": True} for k in range(len(NAMED))]}
(hf / "tokenizer.json").write_text(json.dumps(tj))
(hf / "tokenizer_config.json").write_text(json.dumps(tcfg))
(out / "fixture.json").write_text(json.dumps({"eos": EOS, "im_end": IM_END, "vocab": V,
                                              "main_len": len(main), "long_len": len(long_)}))
)PY";

uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string read_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

template <class T>
std::vector<T> read_bin(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const auto n = static_cast<size_t>(f.tellg());
    std::vector<T> v(n / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return v;
}

// 0 = ok, 77 = no `uv` (SKIP), 1 = generation failed (FAIL).
int generate_fixture(const fs::path& repo, const fs::path& out) {
    const std::string stamp = std::to_string(fnv1a(kFixturePy));
    if (fs::exists(out / "DONE") && read_text(out / "DONE") == stamp && fs::exists(out / "tiny.stator")) {
        std::printf("  [fixture] reusing %s\n", out.string().c_str());
        return 0;
    }
    if (std::system("command -v uv >/dev/null 2>&1 || test -x \"$HOME/.local/bin/uv\"") != 0) {
        std::printf("SKIP: `uv` not found; cannot generate the tiny Qwen4 fixture\n");
        return 77;
    }
    std::error_code ec;
    fs::remove_all(out, ec);
    fs::create_directories(out, ec);
    {
        std::ofstream py(out / "gen_fixture.py");
        py << kFixturePy;
    }
    const std::string cmd =
        "cd '" + out.string() + "' && UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && "
        "PYTHONPATH='" + repo.string() + "' PYTHONDONTWRITEBYTECODE=1 \"$UV\" run --no-project "
        "--with numpy --with safetensors --with torch python gen_fixture.py '" + out.string() +
        "' > gen_fixture.log 2>&1";
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = std::system(cmd.c_str());
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: fixture generation exited %d; log:\n%s\n", rc, read_text(out / "gen_fixture.log").c_str());
        return 1;
    }
    std::ofstream(out / "DONE") << stamp;
    std::printf("  [fixture] generated in %.1f s under %s\n", secs, out.string().c_str());
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------------------
float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        d += (x != y) ? 1u : 0u;
    }
    return d;
}

int32_t argmax_row(const float* l, uint32_t V) {
    int32_t b = 0;
    for (uint32_t i = 1; i < V; ++i) {
        if (l[i] > l[b]) b = static_cast<int32_t>(i);
    }
    return b;
}

EngineConfig make_cfg(const fs::path& bundle, uint32_t prefill_chunk, bool prefix_cache, const std::string& ssd_dir = {},
                      SpecMode spec = SpecMode::Off) {
    EngineConfig c;
    c.model_path = bundle.string();
    c.family = ModelFamily::Qwen4;
    c.max_model_len = 1024;
    c.max_num_seqs = 4;
    c.prefill_chunk = prefill_chunk;
    c.ram_cache_max_bytes = 256ULL << 20;
    c.ssd_cache_dir = ssd_dir;
    c.ssd_cache_max_bytes = 1ULL << 30;
    c.enable_prefix_cache = prefix_cache;
    c.enable_ring_snapshots = true;
    c.spec.mode = spec;
    c.spec.max_draft_k = 4;
    return c;
}

Status open_engine(const EngineConfig& cfg, std::unique_ptr<Qwen4Engine>* out) {
    BundleInfo info;
    Status st = peek_bundle_info(cfg.model_path, &info);
    if (!st.ok()) return st;
    return Qwen4Engine::create(cfg, info, out);
}

// ---------------------------------------------------------------------------------------------------------
// 1. config
// ---------------------------------------------------------------------------------------------------------
std::string json_35b() {
    std::string lt;
    for (int i = 0; i < 40; ++i) lt += std::string(i ? "," : "") + (((i + 1) % 4 == 0) ? "\"full_attention\"" : "\"linear_attention\"");
    return std::string(R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1,)") +
           R"("tokenizer":{"kind":"qwen4_tiktoken","vocab_size":248320,"bos_id":248044,"eos_id":248044,"im_end_id":248046},)" +
           R"("dims":{"hidden_size":2048,"vocab_size":248320,"num_hidden_layers":40,"layer_types":[)" + lt +
           R"(],"full_attention_interval":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,)" +
           R"("partial_rotary_factor":0.25,"rope_parameters":{"mrope_section":[11,11,10],"partial_rotary_factor":0.25,)" +
           R"("rope_theta":10000000},"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,)" +
           R"("linear_value_head_dim":128,"linear_conv_kernel_dim":4,"output_gate_type":"sigmoid","num_experts":256,)" +
           R"("num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,)" +
           R"("norm_topk_prob":true,"hc_count":4,"hc_lowrank":256,"indexer_n_heads":4,"indexer_kv_heads":1,)" +
           R"("indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,"ple_layer_ids":[2],)" +
           R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,)" +
           R"("ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,)" +
           R"("rms_norm_eps":1e-06,"mtp_num_hidden_layers":1,"tie_word_embeddings":false,"bos_token_id":248044,)" +
           R"("eos_token_id":248044},"mtp":{"included":true}})";
}

void test_config(CudaDevice& dev, const fs::path& tiny_bundle) {
    std::printf("[TEST] 1. config: 35B closed forms, per-slot state scaling, tiny geometry\n");
    BundleInfo bi;
    bi.family = ModelFamily::Qwen4;
    bi.format_version = kFormatVersionV2;
    bi.json_meta = json_35b();
    Qwen4Config c;
    CHECK_OK(parse_qwen4_config(bi, &c));
    CHECK(c.is_35b);
    CHECK(c.num_full() == 10 && c.num_gdn() == 30 && c.full_layers[9] == 39);
    CHECK(c.ple.present && c.ple.layer == 1 && c.ple.padded_rows == 160003584ULL && c.ple.head_dim == 128);
    bool hash_ok = true;
    for (int i = 0; i < 3; ++i) hash_ok = hash_ok && c.ple.multipliers[i] == kPle35b.mult[i];
    for (int h = 0; h < 16; ++h) hash_ok = hash_ok && c.ple.primes[h] == kPle35b.prime[h] && c.ple.offsets[h] == kPle35b.off[h];
    CHECK(hash_ok);
    CHECK(c.im_end_id == 248046 && c.eos_id == 248044 && c.dense_t_max() == 2050 && c.budget_groups() == 512);

    std::unique_ptr<CudaStream> stream;
    CHECK_OK(CudaStream::create(dev, &stream));
    if (stream) {
        std::unique_ptr<Qwen4SlotState> s;
        CHECK_OK(Qwen4SlotState::create(dev, *stream, c, 4096, /*mtp=*/false, &s));
        const uint64_t expect = 2ULL * 30 * 32 * 128 * 128 * 4 + 2ULL * 30 * 3 * 8192 * 2 + 7ULL * 30 * 28928 +
                                2ULL * 9 * 8192 * 2 + 10ULL * 4 * 128 * 2;
        if (s) {
            CHECK(s->wired_bytes() == expect);
            CHECK(s->wired_bytes() <= 135ULL * 1024 * 1024 && s->wired_bytes() >= 120ULL * 1024 * 1024);
            std::printf("  [35b] per-slot wired state %.2f MiB (budget 135 MiB)\n", double(s->wired_bytes()) / 1048576.0);
        }
    }
    // Corrupted multiplier in the packer block must be rejected.
    BundleInfo bad = bi;
    bad.json_meta.insert(bad.json_meta.size() - 1, R"(,"ple":{"multipliers":[1,2,3]})");
    Qwen4Config c2;
    CHECK(!parse_qwen4_config(bad, &c2).ok());

    BundleInfo tiny;
    CHECK_OK(peek_bundle_info(tiny_bundle.string(), &tiny));
    const ModelBackend* be = &qwen4::backend();
    CHECK(be != nullptr);
    if (be != nullptr) {
        KVGeometrySpec gs{};
        CHECK_OK(be->kv_geometry_spec(tiny, EngineConfig{}, &gs));
        CHECK(gs.num_full_layers == 1 && gs.num_kv_heads == 2 && gs.head_dim == 256 && gs.index_key_dim == 128);
    }
    Qwen4Config tc;
    CHECK_OK(parse_qwen4_config(tiny, &tc));
    CHECK(!tc.is_35b && tc.num_layers == 4 && tc.num_full() == 1 && tc.full_layers[0] == 3 && tc.ple.layer == 1);
    CHECK(tc.eos_id == 273 && tc.im_end_id == 275 && tc.dense_t_max() == 10 && tc.budget_groups() == 2);
}

// ---------------------------------------------------------------------------------------------------------
// 2. parity vs the BF16 golden
// ---------------------------------------------------------------------------------------------------------
struct LogitStats {
    double   max_abs_dense = 0, max_abs_sparse = 0;
    uint32_t rows = 0, top1_match = 0, near_ties = 0;
};

// Gates: max_abs <= 1e-2 on dense rows, <= 5e-2 on sparse-QSA rows (discrete selections may legitimately flip on near-ties
// and cannot be classified without selection dumps), top-1 match on every row unless the golden's own margin is < 2e-2.
LogitStats compare_logits(const std::vector<float>& got, const std::vector<float>& ref, uint32_t V, uint32_t dense_t_max,
                          const char* tag) {
    LogitStats s;
    s.rows = static_cast<uint32_t>(ref.size() / V);
    if (got.size() != ref.size() || ref.empty()) {
        std::fprintf(stderr, "FAIL [%s] logits size %zu != golden %zu\n", tag, got.size(), ref.size());
        CHECK(false);
        return s;
    }
    uint32_t worst_row = 0;
    for (uint32_t r = 0; r < s.rows; ++r) {
        double m = 0;
        for (uint32_t i = 0; i < V; ++i) m = std::max(m, std::fabs(double(got[size_t(r) * V + i]) - ref[size_t(r) * V + i]));
        if (r <= dense_t_max) {
            s.max_abs_dense = std::max(s.max_abs_dense, m);
        } else if (m > s.max_abs_sparse) {
            s.max_abs_sparse = m;
            worst_row = r;
        }
        const int32_t a = argmax_row(&got[size_t(r) * V], V), b = argmax_row(&ref[size_t(r) * V], V);
        if (a == b) {
            ++s.top1_match;
        } else {
            const double gap = double(ref[size_t(r) * V + b] - ref[size_t(r) * V + a]);
            std::printf("  [%s] row %u top-1 %d != golden %d (golden margin %.4g)\n", tag, r, a, b, gap);
            s.near_ties += gap < 2e-2 ? 1u : 0u;
            CHECK(gap < 2e-2);
        }
    }
    std::printf("  [%s] logits rows=%u max_abs dense(t<=%u)=%.3e sparse=%.3e (row %u) top1=%u/%u (+%u golden near-ties)\n",
                tag, s.rows, dense_t_max, s.max_abs_dense, s.max_abs_sparse, worst_row, s.top1_match, s.rows, s.near_ties);
    CHECK(s.max_abs_dense <= 1e-2);
    CHECK(s.max_abs_sparse <= 5e-2);
    return s;
}

void test_parity(const fs::path& fx) {
    std::printf("[TEST] 2. parity vs the BF16 reference golden (per-layer + final logits, dense + sparse QSA)\n");
    std::unique_ptr<Qwen4Engine> e64, e1k, enomtp;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, false), &e64));
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 1024, false), &e1k));
    CHECK_OK(open_engine(make_cfg(fx / "tiny-nomtp.stator", 64, false), &enomtp));
    if (!e64 || !e1k || !enomtp) return;
    const Qwen4Config& c = e64->config();
    const uint32_t V = c.vocab, W = c.hc_width(), D = c.hidden;
    CHECK(e64->memory_report().pass_rows == 64 && e1k->memory_report().pass_rows == 1024);

    const auto main_ids = read_bin<int32_t>(fx / "golden" / "main_ids.i32");
    const auto long_ids = read_bin<int32_t>(fx / "golden" / "long_ids.i32");
    CHECK(main_ids.size() == 48 && long_ids.size() == 330);

    DebugForwardOptions o;
    o.all_logits = true;
    o.collect_layers = true;
    DebugForwardResult r;
    CHECK_OK(e64->debug_forward(main_ids, o, &r));
    const uint32_t T = static_cast<uint32_t>(main_ids.size());
    for (uint32_t l = 0; l < c.num_layers && l < r.layer_x.size(); ++l) {
        const auto ref = read_bin<float>(fx / "golden" / ("main_x" + std::to_string(l) + ".f32"));
        CHECK(ref.size() == size_t(T) * W && r.layer_x[l].size() == ref.size());
        if (ref.size() != r.layer_x[l].size()) continue;
        double ma = 0, mref = 0, num = 0, den = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double g = bf16_to_f32(r.layer_x[l][i]), d = g - ref[i];
            ma = std::max(ma, std::fabs(d));
            mref = std::max(mref, std::fabs(double(ref[i])));
            num += d * d;
            den += double(ref[i]) * ref[i];
        }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        std::printf("  [layer %u %s] X max_abs=%.3e (max|ref|=%.3g) rel_l2=%.3e\n", l, c.is_full[l] ? "full" : "gdn ", ma,
                    mref, rel);
        CHECK(ma <= 0.05 * std::max(1.0, mref));
        CHECK(rel <= 1e-2);
    }
    {
        const auto ref = read_bin<float>(fx / "golden" / "main_h.f32");
        CHECK(ref.size() == size_t(T) * D && r.final_h.size() == ref.size());
        double ma = 0, mref = 0;
        for (size_t i = 0; i < ref.size() && i < r.final_h.size(); ++i) {
            ma = std::max(ma, std::fabs(double(bf16_to_f32(r.final_h[i])) - ref[i]));
            mref = std::max(mref, std::fabs(double(ref[i])));
        }
        std::printf("  [final.h] max_abs=%.3e (max|ref|=%.3g)\n", ma, mref);
        CHECK(ma <= 0.05 * std::max(1.0, mref));
    }
    compare_logits(r.logits, read_bin<float>(fx / "golden" / "main_logits.f32"), V, c.dense_t_max(), "main48");

    DebugForwardOptions ol;
    ol.all_logits = true;
    DebugForwardResult rl64, rl1k, rn;
    CHECK_OK(e64->debug_forward(long_ids, ol, &rl64));
    CHECK_OK(e1k->debug_forward(long_ids, ol, &rl1k));
    compare_logits(rl64.logits, read_bin<float>(fx / "golden" / "long_logits.f32"), V, c.dense_t_max(), "long330/64-row");
    const size_t chunk_diff = bit_diff(rl64.logits, rl1k.logits);
    std::printf("  [chunked prefill] 64-row passes vs single 1024-row pass: %zu differing logit bits\n", chunk_diff);
    CHECK(chunk_diff == 0);
    CHECK_OK(enomtp->debug_forward(long_ids, ol, &rn));
    const size_t mtp_diff = bit_diff(rl64.logits, rn.logits);
    std::printf("  [--no-mtp bundle] vs MTP bundle: %zu differing logit bits\n", mtp_diff);
    CHECK(mtp_diff == 0);
}

// ---------------------------------------------------------------------------------------------------------
// 3 / 4. resume on the 64 grid (RAM) and SSD round-trip
// ---------------------------------------------------------------------------------------------------------
std::vector<int32_t> make_ids(uint32_t n, uint32_t seed, int32_t eos, const std::vector<uint32_t>& eos_at) {
    std::vector<int32_t> v(n);
    uint64_t x = 0x9E3779B97F4A7C15ULL * (seed + 1u);
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v[i] = static_cast<int32_t>(x % uint64_t(eos));
    }
    for (uint32_t p : eos_at) {
        if (p < n) v[p] = eos;
    }
    return v;
}

struct ResumeOutcome {
    uint32_t cached = 0;
    size_t   prompt_bits = 0, gen_bits = 0, token_mismatch = 0;
    bool     from_ssd = false;
};

ResumeOutcome compare_runs(const DebugForwardResult& cold, const DebugForwardResult& warm, uint32_t V, uint32_t P1) {
    ResumeOutcome o;
    o.cached = warm.cached_tokens;
    o.from_ssd = warm.from_ssd;
    std::vector<float> cold_tail; // cold has rows [0, P2); warm has rows [P1, P2)
    if (cold.logits.size() >= size_t(P1) * V) cold_tail.assign(cold.logits.begin() + size_t(P1) * V, cold.logits.end());
    o.prompt_bits = bit_diff(cold_tail, warm.logits);
    o.gen_bits = bit_diff(cold.gen_logits, warm.gen_logits);
    o.token_mismatch = cold.gen_tokens == warm.gen_tokens ? 0 : 1;
    return o;
}

void test_resume(const fs::path& fx) {
    std::printf("[TEST] 3. resume_grid_bitwise (RAM radix + codec snapshot at the 64-token grid)\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, true), &e));
    if (!e) return;
    const Qwen4Config& c = e->config();
    struct Case { uint32_t p1, suffix, seed; std::vector<uint32_t> eos; };
    const Case cases[] = {{320, 70, 11, {100, 200}}, {192, 41, 12, {50}}};
    for (const Case& cs : cases) {
        const auto p1 = make_ids(cs.p1, cs.seed, c.eos_id, cs.eos);
        auto p2 = p1;
        const auto sfx = make_ids(cs.suffix, cs.seed + 100, c.eos_id, {});
        p2.insert(p2.end(), sfx.begin(), sfx.end());
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0;
        CHECK_OK(e->debug_forward(p1, cap, &r0)); // captures the snapshot at P1 (on the grid)
        CHECK(r0.cached_tokens == 0);
        DebugForwardOptions cold;
        cold.all_logits = true;
        cold.greedy_tokens = 6;
        DebugForwardResult rc;
        CHECK_OK(e->debug_forward(p2, cold, &rc));
        DebugForwardOptions warm = cold;
        warm.use_prefix_cache = true;
        DebugForwardResult rw;
        CHECK_OK(e->debug_forward(p2, warm, &rw));
        const ResumeOutcome o = compare_runs(rc, rw, c.vocab, cs.p1);
        std::printf("  [P1=%u P2=%u] cached=%u prompt-row bit diff=%zu decode-logit bit diff=%zu token mismatch=%zu\n",
                    cs.p1, cs.p1 + cs.suffix, o.cached, o.prompt_bits, o.gen_bits, o.token_mismatch);
        CHECK(o.cached == cs.p1);
        CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
        CHECK(rw.logits.size() == size_t(cs.suffix) * c.vocab && rc.gen_logits.size() == size_t(6) * c.vocab);
    }
    const PrometheusSnapshot m = e->metrics_snapshot();
    CHECK(m.prefix_cache_hits_total >= 2);
}

void test_ssd(const fs::path& fx) {
    std::printf("[TEST] 4. SSD round-trip (engine A capture -> destroy -> engine B resume from SSD)\n");
    const fs::path dir = fx / "ssd_cache";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const auto p1 = make_ids(320, 21, 273, {64, 255});
    auto p2 = p1;
    const auto sfx = make_ids(57, 22, 273, {});
    p2.insert(p2.end(), sfx.begin(), sfx.end());
    DebugForwardOptions cold;
    cold.all_logits = true;
    cold.greedy_tokens = 5;
    DebugForwardResult rc;
    {
        std::unique_ptr<Qwen4Engine> a;
        CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, true, dir.string()), &a));
        if (!a) return;
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0;
        CHECK_OK(a->debug_forward(p1, cap, &r0));
        CHECK_OK(a->debug_forward(p2, cold, &rc));
    } // engine A destroyed: the KV manager drains async SSD writes
    size_t files = 0;
    for (const auto& ent : fs::recursive_directory_iterator(dir, ec)) {
        if (ent.is_regular_file()) ++files;
    }
    std::printf("  [ssd] files after engine A: %zu\n", files);
    CHECK(files >= 1);
    std::unique_ptr<Qwen4Engine> b;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, true, dir.string()), &b));
    if (!b) return;
    DebugForwardOptions warm = cold;
    warm.use_prefix_cache = true;
    DebugForwardResult rw;
    CHECK_OK(b->debug_forward(p2, warm, &rw));
    const ResumeOutcome o = compare_runs(rc, rw, b->config().vocab, 320);
    const PrometheusSnapshot m = b->metrics_snapshot();
    std::printf("  [ssd] cached=%u from_ssd=%d prompt-row bit diff=%zu decode-logit bit diff=%zu token mismatch=%zu "
                "ssd_hits=%llu\n", o.cached, int(o.from_ssd), o.prompt_bits, o.gen_bits, o.token_mismatch,
                static_cast<unsigned long long>(m.ssd_cache_hits_total));
    CHECK(o.cached == 320 && o.from_ssd);
    CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
    CHECK(m.ssd_cache_hits_total > 0);
}

// ---------------------------------------------------------------------------------------------------------
// 5. residency audit
// ---------------------------------------------------------------------------------------------------------
void test_residency(const fs::path& fx) {
    std::printf("[TEST] 5. residency audit: no engine buffer overlaps the unwired PLE slab\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, true), &e));
    if (!e) return;
    const ResidencyAudit a = e->residency_audit();
    std::printf("  [audit] overlap=%llu audited_buffers=%u bundle_unwired_device_buffers=%u unwired_slab=%llu B "
                "wired_weights=%llu B (zero-copy expert layers %u, restacked buffers %u)\n",
                static_cast<unsigned long long>(a.unwired_bytes_overlapping_engine_buffers), a.audited_buffers,
                a.bundle_unwired_device_buffers, static_cast<unsigned long long>(a.unwired_slab_bytes),
                static_cast<unsigned long long>(a.wired_weight_bytes), a.zero_copy_expert_layers, a.restacked_expert_buffers);
    CHECK(a.unwired_bytes_overlapping_engine_buffers == 0 && e->unwired_bytes_overlapping_engine_buffers() == 0);
    CHECK(a.bundle_unwired_device_buffers == 0);
    CHECK(a.audited_buffers > 10 && a.unwired_slab_bytes > 0);
}

// ---------------------------------------------------------------------------------------------------------
// 6. G0 rows-exact verify
// ---------------------------------------------------------------------------------------------------------
void test_g0_rows_exact(const fs::path& fx) {
    std::printf("[TEST] 6. G0 rows-exact: strict R-row verify rows == R = 1 decode rows (bitwise), R = 2..8\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, false, {}, SpecMode::Mtp), &e));
    if (!e) return;
    const uint32_t V = e->config().vocab;
    for (uint32_t prompt_len : {37u, 64u, 131u}) {
        const auto ids = make_ids(prompt_len, 900 + prompt_len, e->config().eos_id, {});
        for (uint32_t R = 2; R <= 8; ++R) {
            DebugForwardOptions o;
            o.greedy_tokens = 2;
            o.verify_rows = R;
            DebugForwardResult r;
            CHECK_OK(e->debug_forward(ids, o, &r));
            CHECK(r.verify_logits.size() == size_t(R) * V && r.decode_logits.size() == size_t(R) * V);
            const size_t d = bit_diff(r.verify_logits, r.decode_logits);
            if (d != 0) std::printf("  [G0 P=%u R=%u] %zu differing logit bits\n", prompt_len, R, d);
            CHECK(d == 0);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Request plumbing shared by 7 / 8
// ---------------------------------------------------------------------------------------------------------
struct Collector {
    std::mutex m;
    std::condition_variable cv;
    std::vector<int32_t> toks;
    FinishReason fr = FinishReason::None;
    RequestMetrics metrics;
    std::string err;
    bool done = false;
    TokenCallback cb() {
        return [this](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(m);
            toks.insert(toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                fr = ev.finish_reason;
                metrics = ev.metrics;
                err = ev.error_message;
                done = true;
                cv.notify_all();
            }
        };
    }
    bool wait() {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(180), [&] { return done; });
    }
};

bool run_request(Engine& eng, const std::vector<int32_t>& prompt, const SamplingParams& sp, uint64_t id, Collector* col) {
    GenerationRequest req;
    req.request_id = id;
    req.prompt_tokens = prompt;
    req.sampling = sp;
    const Status st = eng.submit(req, col->cb());
    CHECK_OK(st);
    if (!st.ok()) return false;
    const bool ok = col->wait();
    CHECK(ok);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------
// 7. G1 speculative decoding
// ---------------------------------------------------------------------------------------------------------
void test_g1_spec(const fs::path& fx) {
    std::printf("[TEST] 7. G1 MTP speculative decoding: T=0 stream == spec off; T>0 deterministic per seed\n");
    std::unique_ptr<Qwen4Engine> off, on;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, false), &off));
    CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, false, {}, SpecMode::Mtp), &on));
    if (!off || !on) return;
    CHECK_OK(off->start());
    CHECK_OK(on->start());
    CHECK(on->server_info().spec_mode == "mtp" && off->server_info().spec_mode == "off");
    for (uint32_t plen : {5u, 48u, 130u}) {
        const auto prompt = make_ids(plen, 300 + plen, on->config().eos_id, {});
        SamplingParams g;
        g.temperature = 0.0f;
        g.max_tokens = 40;
        g.ignore_eos = true;
        Collector a, b;
        run_request(*off, prompt, g, 1, &a);
        run_request(*on, prompt, g, 2, &b);
        std::printf("  [T=0 P=%u] spec-off %zu tokens, spec-on %zu tokens, identical: %s, accepted/proposed %llu/%llu\n",
                    plen, a.toks.size(), b.toks.size(), a.toks == b.toks ? "yes" : "NO",
                    static_cast<unsigned long long>(b.metrics.spec_accepted),
                    static_cast<unsigned long long>(b.metrics.spec_proposed));
        CHECK(a.fr == FinishReason::Length && b.fr == FinishReason::Length);
        CHECK(a.toks.size() == 40 && a.toks == b.toks);
        CHECK(b.metrics.spec_proposed > 0);
    }
    const PrometheusSnapshot m = on->metrics_snapshot();
    CHECK(m.spec_enabled && m.spec_drafts_total > 0 && m.spec_draft_tokens_total >= m.spec_accepted_total);
    // Runtime A/B flag: spec off at runtime == the plain path.
    CHECK_OK(on->set_runtime_ab_flags(false, false, 0.0f));
    {
        const auto prompt = make_ids(48, 77, on->config().eos_id, {});
        SamplingParams g;
        g.max_tokens = 16;
        g.ignore_eos = true;
        Collector a, b;
        const uint64_t before = on->metrics_snapshot().spec_drafts_total;
        run_request(*off, prompt, g, 3, &a);
        run_request(*on, prompt, g, 4, &b);
        CHECK(a.toks == b.toks);
        CHECK(on->metrics_snapshot().spec_drafts_total == before);
    }
    CHECK_OK(on->set_runtime_ab_flags(true, false, 0.0f));
    // T > 0: exact-rejection path; same seed => same stream, tokens in range.
    {
        const auto prompt = make_ids(48, 78, on->config().eos_id, {});
        SamplingParams t;
        t.temperature = 0.9f;
        t.top_p = 0.9f;
        t.seed = 4242;
        t.has_seed = true;
        t.max_tokens = 32;
        t.ignore_eos = true;
        Collector a, b;
        run_request(*on, prompt, t, 5, &a);
        run_request(*on, prompt, t, 6, &b);
        bool range = true;
        for (int32_t x : a.toks) range = range && x >= 0 && x < int32_t(on->config().vocab);
        std::printf("  [T=0.9 seeded] %zu tokens, repeat identical: %s\n", a.toks.size(), a.toks == b.toks ? "yes" : "NO");
        CHECK(a.fr == FinishReason::Length && a.toks.size() == 32 && range && a.toks == b.toks);
    }
    on->stop();
    off->stop();
}

// ---------------------------------------------------------------------------------------------------------
// 8. backend end-to-end
// ---------------------------------------------------------------------------------------------------------
void test_backend(const fs::path& fx) {
    std::printf("[TEST] 8. backend end-to-end (tokenizer, template, parser, engine, logprobs, submit, slots)\n");
    const ModelBackend* bp = &qwen4::backend();
    CHECK(bp != nullptr);
    if (bp == nullptr) return;
    const ModelBackend& be = *bp;
    CHECK(be.family() == ModelFamily::Qwen4 && be.family_name() == "qwen4");
    BundleInfo info;
    CHECK_OK(peek_bundle_info((fx / "tiny.stator").string(), &info));
    CHECK(info.family == ModelFamily::Qwen4 && info.format_version == kFormatVersionV2);
    CHECK(info.tokenizer_kind == TokenizerKind::Qwen4Tiktoken);

    std::unique_ptr<Tokenizer> tok, tok_hf;
    CHECK_OK(be.create_tokenizer((fx / "tok_tiktoken").string(), info, &tok));
    CHECK_OK(be.create_tokenizer((fx / "tok_hf").string(), info, &tok_hf)); // tiktoken.model absent -> tokenizer.json
    std::vector<int32_t> a;
    if (tok && tok_hf) {
        CHECK(tok->kind() == TokenizerKind::Qwen4Tiktoken && tok_hf->kind() == TokenizerKind::Qwen4HfTokenizerJson);
        std::vector<int32_t> b;
        CHECK_OK(tok->encode("hello world thinking", false, &a));
        CHECK_OK(tok_hf->encode("hello world thinking", false, &b));
        CHECK(!a.empty() && a == b);
    }

    std::vector<int32_t> chat = make_ids(24, 5, 273, {});
    bool in_reasoning = false;
    if (tok) {
        std::unique_ptr<ChatTemplateRenderer> tmpl;
        const Status ts = be.create_chat_template(*tok, info, &tmpl);
        if (ts.code == ErrorCode::Unsupported) {
            std::printf("  [chat template] SKIP sub-check: tokenizer lane provides no Qwen4 renderer in this build\n");
        } else {
            CHECK_OK(ts);
            if (tmpl) {
                std::vector<ChatMessage> msgs(1);
                msgs[0].role = "user";
                msgs[0].content = "hello world";
                std::vector<int32_t> ids;
                CHECK_OK(tmpl->encode_chat(msgs, ChatRenderOptions{}, &ids, &in_reasoning));
                CHECK(!ids.empty());
                bool in_vocab = true;
                for (int32_t t : ids) in_vocab = in_vocab && t >= 0 && t < 640;
                CHECK(in_vocab);
                if (!ids.empty() && in_vocab) chat = ids;
            }
        }
        auto parser = be.create_reasoning_parser(*tok, in_reasoning);
        CHECK(parser != nullptr);
        if (parser && !a.empty()) {
            std::vector<ParsedStreamDelta> deltas;
            for (int32_t t : a) parser->feed(t, &deltas);
            parser->flush(&deltas);
            std::string text;
            for (const auto& d : deltas) text += d.text;
            CHECK(text.find("hello") != std::string::npos);
        }
    }

    // Non-v2 bundle identity => Unsupported, engine left null.
    {
        BundleInfo v0;
        v0.family = ModelFamily::Qwen4;
        std::unique_ptr<Engine> none;
        const Status st = be.create_engine(EngineConfig{}, v0, &none);
        CHECK(!st.ok() && st.code == ErrorCode::Unsupported && none == nullptr);
    }

    EngineConfig cfg = make_cfg(fx / "tiny.stator", 64, true);
    std::unique_ptr<Engine> eng;
    CHECK_OK(be.create_engine(cfg, info, &eng));
    if (!eng) return;
    CHECK(eng->family() == ModelFamily::Qwen4);
    auto* q = static_cast<Qwen4Engine*>(eng.get());

    // Teacher-forced prompt_logprobs vs the golden (main prompt).
    const auto main_ids = read_bin<int32_t>(fx / "golden" / "main_ids.i32");
    const auto main_ref = read_bin<float>(fx / "golden" / "main_logits.f32");
    PromptLogprobsResult lp;
    CHECK_OK(eng->eval_prompt_logprobs(main_ids, 5, &lp));
    CHECK(lp.rows.size() == main_ids.size() && lp.rows[0].empty());
    uint32_t top1_near = 0, rows_ok = 0;
    for (size_t j = 1; j < lp.rows.size() && main_ref.size() == main_ids.size() * 640; ++j) {
        const auto& row = lp.rows[j];
        rows_ok += (row.size() >= 5 && row[0].rank == 1) ? 1u : 0u;
        const int32_t want = argmax_row(&main_ref[(j - 1) * 640], 640);
        if (!row.empty() && row[0].token_id == want) {
            ++top1_near;
        } else if (!row.empty()) { // allow a golden near-tie (margin < 2e-2)
            const float* l = &main_ref[(j - 1) * 640];
            top1_near += (l[want] - l[row[0].token_id] < 2e-2f) ? 1u : 0u;
        }
    }
    std::printf("  [prompt_logprobs] rows=%zu well-formed=%u top-1 ok %u/%zu eval_ms=%.1f\n", lp.rows.size(), rows_ok,
                top1_near, lp.rows.size() - 1, lp.eval_ms);
    CHECK(rows_ok == main_ids.size() - 1 && top1_near == main_ids.size() - 1);

    DebugForwardOptions dg;
    dg.greedy_tokens = 7;
    DebugForwardResult ref;
    CHECK_OK(q->debug_forward(chat, dg, &ref));

    CHECK_OK(eng->start());
    CHECK(eng->is_ready());
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    greedy.max_tokens = 8;
    greedy.ignore_eos = true;
    Collector g1;
    run_request(*eng, chat, greedy, 1, &g1);
    std::printf("  [submit greedy] %zu tokens finish=%d cached=%u (debug-path greedy match: %s)\n", g1.toks.size(),
                int(g1.fr), g1.metrics.cached_tokens, g1.toks == ref.gen_tokens ? "yes" : "NO");
    CHECK(g1.fr == FinishReason::Length && g1.toks.size() == 8 && g1.toks == ref.gen_tokens);
    CHECK(g1.metrics.prompt_tokens == chat.size() && g1.metrics.completion_tokens == 8);

    SamplingParams t1;
    t1.temperature = 0.9f;
    t1.seed = 77;
    t1.has_seed = true;
    t1.max_tokens = 10;
    t1.ignore_eos = true;
    Collector s1, s2;
    run_request(*eng, chat, t1, 2, &s1);
    run_request(*eng, chat, t1, 3, &s2);
    SamplingParams t2 = t1;
    t2.top_p = 0.8f;
    t2.top_k = 20;
    t2.logit_bias = {{5, 1.5f}};
    Collector s3;
    run_request(*eng, chat, t2, 4, &s3);
    bool range_ok = true;
    for (int32_t t : s1.toks) range_ok = range_ok && t >= 0 && t < 640;
    for (int32_t t : s3.toks) range_ok = range_ok && t >= 0 && t < 640;
    std::printf("  [submit T>0] gpu-sampler %zu tokens (seeded repeat identical: %s), biased %zu tokens finish=%d\n",
                s1.toks.size(), s1.toks == s2.toks ? "yes" : "NO", s3.toks.size(), int(s3.fr));
    CHECK(s1.fr == FinishReason::Length && s1.toks.size() == 10 && s1.toks == s2.toks && range_ok);
    CHECK(s3.fr == FinishReason::Length && s3.toks.size() == 10);
    Collector stop_eos;
    SamplingParams se = greedy;
    se.ignore_eos = false;
    se.max_tokens = 4;
    se.stop_token_ids = {ref.gen_tokens.size() > 1 ? ref.gen_tokens[1] : 0};
    run_request(*eng, chat, se, 5, &stop_eos);
    CHECK(stop_eos.fr == FinishReason::Stop || stop_eos.fr == FinishReason::Length);

    const auto slots = eng->slots_status();
    CHECK(slots.size() == cfg.max_num_seqs);
    bool idle = true;
    for (const auto& s : slots) idle = idle && !s.is_processing && s.n_ctx == cfg.max_model_len;
    CHECK(idle);
    const PrometheusSnapshot m = eng->metrics_snapshot();
    std::printf("  [metrics] gen_tokens=%llu prompt_tokens=%llu ple_gather_seconds=%.6f spec_enabled=%d gpu_steps=%llu\n",
                static_cast<unsigned long long>(m.generation_tokens_total),
                static_cast<unsigned long long>(m.prompt_tokens_total), m.ple_gather_seconds, int(m.spec_enabled),
                static_cast<unsigned long long>(m.gpu_step_count));
    CHECK(m.ple_gather_seconds >= 0.0 && !m.spec_enabled && m.spec_draft_tokens_total == 0);
    CHECK(m.generation_tokens_total >= 8 + 10 + 10 + 10 && m.requests_running == 0);
    const ServerInfo si = eng->server_info();
    CHECK(si.model_family == "qwen4" && si.bundle_format_version == 2 && si.spec_mode == "off");
    eng->stop();
    CHECK(!eng->is_ready());
}

} // namespace

int main(int argc, char** argv) {
    bool gpu_mode = false;
    for (int i = 1; i < argc; ++i) gpu_mode = gpu_mode || std::strcmp(argv[i], "--gpu") == 0;

    std::unique_ptr<CudaDevice> dev;
    // Host-memory fallback builds (no <cuda_runtime.h>) return Ok() with sm_major == 0: also SKIP.
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    if (gpu_mode) {
        // Weight-dependent variant: the real 35B bundle via STATOR_QWEN4_BUNDLE (absent => SKIP).
        const char* b = std::getenv("STATOR_QWEN4_BUNDLE");
        if (b == nullptr || !fs::exists(b)) {
            std::printf("SKIP: STATOR_QWEN4_BUNDLE not set / missing\n");
            return 77;
        }
        std::unique_ptr<Qwen4Engine> e;
        EngineConfig c;
        c.model_path = b;
        c.max_model_len = 8192;
        c.max_num_seqs = 1;
        c.prefill_chunk = 512;
        CHECK_OK(open_engine(c, &e));
        if (e) {
            CHECK(e->config().is_35b && e->unwired_bytes_overlapping_engine_buffers() == 0);
            PromptLogprobsResult lp;
            CHECK_OK(e->eval_prompt_logprobs({248045, 846, 198, 9707, 248046}, 5, &lp));
        }
        std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }

    const fs::path repo = fs::path(__FILE__).parent_path().parent_path().parent_path();
    fs::path scratch = fs::current_path() / "qwen4_forward_fixture";
    if (const char* s = std::getenv("STATOR_QWEN4_FIXTURE_DIR")) scratch = s;
    std::printf("[qwen4_forward] repo=%s scratch=%s\n", repo.string().c_str(), scratch.string().c_str());
    if (scratch.string().find(repo.string() + "/src") == 0 || scratch.string().find(repo.string() + "/tests") == 0) {
        std::fprintf(stderr, "FAIL: fixture dir must not live in the source tree\n");
        return 1;
    }
    const int fx_rc = generate_fixture(repo, scratch);
    if (fx_rc != 0) {
        if (fx_rc != 77) std::printf("FAIL: fixture generation\n");
        return fx_rc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    test_config(*dev, scratch / "tiny.stator");
    test_parity(scratch);
    test_resume(scratch);
    test_ssd(scratch);
    test_residency(scratch);
    test_g0_rows_exact(scratch);
    test_g1_spec(scratch);
    test_backend(scratch);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s: qwen4_forward %d checks, %d failures (%.1f s)\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail, secs);
    return g_fail ? 1 : 0;
}
