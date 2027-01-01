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

#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_config.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_cuda_graph.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp"
#include "models/qwen4/qwen4_snap_offload.hpp"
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
alt_ref = qr.Qwen4Reference(qr.SafetensorsWeights(ck), mode="bf16", attn="eager", moe_sum="hf")
g = out / "golden"
g.mkdir(exist_ok=True)
LM = "model.language_model."

def attach_rprob(model):
    orig_moe = model.moe
    def wrapped_moe(x, p, dumps):
        if dumps is not None:
            logits = model.nm.linear(x, model.W(p + "gate.weight"))
            dumps[p + "router.prob"] = torch.softmax(logits, dim=-1)
        return orig_moe(x, p, dumps)
    model.moe = wrapped_moe

attach_rprob(ref)
for name, ids in (("main", main), ("long", long_)):
    res = ref.forward(ids, collect=True)
    np.asarray(ids, dtype=np.int32).tofile(g / f"{name}_ids.i32")
    res.logits.detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_logits.f32")
    for i, lt in enumerate(tc["layer_types"]):
        if lt not in ("full_attention", "indexed_attention"):
            continue
        q = f"{LM}layers.{i}.self_attn.qsa."
        res.dumps[q + "scores"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_qsa{i}_scores.f32")
        res.dumps[q + "selected"].detach().numpy().astype(np.uint8).tofile(g / f"{name}_qsa{i}_sel.u8")
    for i in range(tc["num_hidden_layers"]):
        lp = f"{LM}layers.{i}."
        x = res.dumps[lp + "X_out"].detach().to(torch.float32).numpy()
        x.reshape(len(ids), -1).astype(np.float32).tofile(g / f"{name}_x{i}.f32")
        res.dumps[lp + "mlp.router.ids"].detach().numpy().astype(np.int32).tofile(g / f"{name}_rids{i}.i32")
        res.dumps[lp + "mlp.router.prob"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_rprob{i}.f32")
    res.dumps["final.h"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_h.f32")
    alt = alt_ref.forward(ids, collect=True)
    alt.logits.detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_alt_logits.f32")
    for i, lt in enumerate(tc["layer_types"]):
        lp = f"{LM}layers.{i}."
        alt.dumps[lp + "mlp.router.ids"].detach().numpy().astype(np.int32).tofile(g / f"{name}_alt_rids{i}.i32")
        if lt in ("full_attention", "indexed_attention"):
            alt.dumps[lp + "self_attn.qsa.selected"].detach().numpy().astype(np.uint8).tofile(g / f"{name}_alt_qsa{i}_sel.u8")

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
constexpr uint32_t kNoDivergence = UINT32_MAX;
struct TieInfo {
    std::vector<uint32_t>    first_key;
    std::vector<double>      rel;
    std::vector<uint32_t>    pert;
    std::vector<uint8_t>     inherited;
    std::vector<std::string> why;
    uint32_t qsa_rows = 0, qsa_mismatch = 0, route_rows = 0, route_mismatch = 0;
};

void tie_mark(TieInfo* q, uint32_t t, uint32_t key, double rel, const std::string& why) {
    if (key < q->first_key[t]) {
        q->first_key[t] = key;
        q->rel[t] = rel;
    }
    q->why[t] += (q->why[t].empty() ? "" : ", ") + why;
}

bool visible_at(const DebugForwardResult& r, const Qwen4Config& c, uint32_t f, uint32_t t, uint32_t s) {
    const uint32_t cg = (t + 1u) / kQsaRatio, bg = c.budget_groups();
    if (s > t) return false;
    if (s >= cg * kQsaRatio) return true;
    const uint32_t g = s / kQsaRatio, cnt = r.qsa_count[f][t];
    if (cnt == UINT32_MAX) return g < cg;
    for (uint32_t i = 0; i < cnt && i < bg; ++i) {
        if (r.qsa_sel[f][size_t(t) * bg + i] == int32_t(g)) return true;
    }
    return false;
}

void propagate_ties(const DebugForwardResult& r, const Qwen4Config& c, uint32_t T, TieInfo* q) {
    q->pert.assign(T, kNoDivergence);
    q->inherited.assign(T, 0u);
    for (uint32_t t = 0; t < T; ++t) {
        if (q->first_key[t] != kNoDivergence) q->pert[t] = q->first_key[t] / 2u;
    }
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const bool full = c.is_full[l];
        uint32_t f = 0;
        while (full && f < c.num_full() && c.full_layers[f] != l) ++f;
        if (full && (f >= c.num_full() || f >= r.qsa_count.size())) continue;
        for (uint32_t t = 0; t < T; ++t) {
            if (q->pert[t] < l || q->inherited[t]) continue;
            for (uint32_t s = 0; s < t; ++s) {
                if (q->pert[s] >= l) continue;
                if (!full || visible_at(r, c, f, t, s)) {
                    q->pert[t] = l;
                    q->inherited[t] = 1u;
                    break;
                }
            }
        }
    }
}

void compare_qsa(const DebugForwardResult& r, const Qwen4Config& c, const fs::path& golden, const std::string& name,
                 uint32_t T, TieInfo* q) {
    q->first_key.assign(T, kNoDivergence);
    q->rel.assign(T, 0.0);
    q->why.assign(T, std::string());
    const uint32_t bg = c.budget_groups();
    CHECK(r.qsa_count.size() == c.num_full() && r.qsa_sel.size() == c.num_full());
    for (uint32_t f = 0; f < c.num_full() && f < r.qsa_count.size(); ++f) {
        const uint32_t li = c.full_layers[f];
        const std::string base = name + "_qsa" + std::to_string(li);
        const auto sc = read_bin<float>(golden / (base + "_scores.f32"));
        const auto sl = read_bin<uint8_t>(golden / (base + "_sel.u8"));
        const uint32_t G = T / kQsaRatio;
        CHECK(sc.size() == size_t(T) * G && sl.size() == sc.size());
        CHECK(r.qsa_count[f].size() == T && r.qsa_sel[f].size() == size_t(T) * bg);
        if (sc.size() != size_t(T) * G || sl.size() != sc.size() || r.qsa_count[f].size() != T ||
            r.qsa_sel[f].size() != size_t(T) * bg) {
            for (uint32_t t = 0; t < T; ++t) tie_mark(q, t, 0u, 1e30, "QSA dump missing");
            continue;
        }
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t cg = (t + 1u) / kQsaRatio;
            std::vector<uint8_t> eng(G, 0u);
            const uint32_t cnt = r.qsa_count[f][t];
            if (cnt == UINT32_MAX) {
                for (uint32_t g = 0; g < cg && g < G; ++g) eng[g] = 1u;
            } else {
                for (uint32_t i = 0; i < cnt && i < bg; ++i) {
                    const int32_t g = r.qsa_sel[f][size_t(t) * bg + i];
                    if (g >= 0 && uint32_t(g) < G) eng[uint32_t(g)] = 1u;
                }
            }
            bool same = true;
            double cut = 1e30;
            for (uint32_t g = 0; g < G; ++g) {
                if (sl[size_t(t) * G + g]) cut = std::min(cut, double(sc[size_t(t) * G + g]));
                same = same && (eng[g] == sl[size_t(t) * G + g]);
            }
            if (t > c.dense_t_max()) ++q->qsa_rows;
            if (same) continue;
            ++q->qsa_mismatch;
            double ex = 0;
            for (uint32_t g = 0; g < G; ++g) {
                if (eng[g] && !sl[size_t(t) * G + g]) ex = std::max(ex, cut - double(sc[size_t(t) * G + g]));
            }
            char buf[96];
            std::snprintf(buf, sizeof(buf), "QSA L%u %.2e below cutoff %.3g", li, ex, cut);
            tie_mark(q, t, 2u * li, ex / std::max(1.0, std::fabs(cut)), buf);
        }
    }
}

void compare_routes(const DebugForwardResult& r, const Qwen4Config& c, const fs::path& golden, const std::string& name,
                    uint32_t T, TieInfo* q) {
    const uint32_t K = c.top_k, E = c.num_experts;
    CHECK(r.router_ids.size() == c.num_layers);
    for (uint32_t l = 0; l < c.num_layers && l < r.router_ids.size(); ++l) {
        const auto ids = read_bin<int32_t>(golden / (name + "_rids" + std::to_string(l) + ".i32"));
        const auto pr = read_bin<float>(golden / (name + "_rprob" + std::to_string(l) + ".f32"));
        CHECK(ids.size() == size_t(T) * K && pr.size() == size_t(T) * E && r.router_ids[l].size() == ids.size());
        if (ids.size() != size_t(T) * K || pr.size() != size_t(T) * E || r.router_ids[l].size() != ids.size()) {
            for (uint32_t t = 0; t < T; ++t) tie_mark(q, t, 0u, 1e30, "route dump missing");
            continue;
        }
        for (uint32_t t = 0; t < T; ++t) {
            ++q->route_rows;
            std::vector<uint8_t> in_ref(E, 0u);
            double p_cut = 1e30;
            for (uint32_t i = 0; i < K; ++i) {
                const int32_t e = ids[size_t(t) * K + i];
                if (e >= 0 && uint32_t(e) < E) {
                    in_ref[uint32_t(e)] = 1u;
                    p_cut = std::min(p_cut, double(pr[size_t(t) * E + uint32_t(e)]));
                }
            }
            double ex = 0;
            bool same = true;
            for (uint32_t i = 0; i < K; ++i) {
                const int32_t e = r.router_ids[l][size_t(t) * K + i];
                if (e < 0 || uint32_t(e) >= E) {
                    same = false;
                    ex = 1e30;
                } else if (!in_ref[uint32_t(e)]) {
                    same = false;
                    ex = std::max(ex, std::log(p_cut / std::max(1e-30, double(pr[size_t(t) * E + uint32_t(e)]))));
                }
            }
            if (same) continue;
            ++q->route_mismatch;
            char buf[96];
            std::snprintf(buf, sizeof(buf), "route L%u logit gap %.2e", l, ex);
            tie_mark(q, t, 2u * l + 1u, ex, buf);
        }
    }
}

struct LogitStats {
    double   max_abs_dense = 0, max_abs_sparse = 0;
    uint32_t rows = 0, top1_match = 0;
    std::vector<uint32_t> over;
};

LogitStats compare_logits(const std::vector<float>& got, const std::vector<float>& ref, uint32_t V, uint32_t dense_t_max,
                          const char* tag, const TieInfo* qi, double tol) {
    LogitStats s;
    s.rows = static_cast<uint32_t>(ref.size() / V);
    if (got.size() != ref.size() || ref.empty()) {
        std::fprintf(stderr, "FAIL [%s] logits size %zu != golden %zu\n", tag, got.size(), ref.size());
        CHECK(false);
        return s;
    }
    uint32_t gated = 0, worst_row = 0, tie_rows = 0, tie_top1 = 0, inh_rows = 0, inh_top1 = 0, logit_ties = 0;
    double tie_max_abs = 0, tie_max_excess = 0, inh_max_abs = 0;
    for (uint32_t r = 0; r < s.rows; ++r) {
        double m = 0;
        for (uint32_t i = 0; i < V; ++i) m = std::max(m, std::fabs(double(got[size_t(r) * V + i]) - ref[size_t(r) * V + i]));
        const int32_t a = argmax_row(&got[size_t(r) * V], V), b = argmax_row(&ref[size_t(r) * V], V);
        const bool diverged = qi != nullptr && r < qi->pert.size() && qi->pert[r] != kNoDivergence;
        if (diverged && qi->inherited[r]) {
            ++inh_rows;
            inh_top1 += (a == b) ? 1u : 0u;
            inh_max_abs = std::max(inh_max_abs, m);
            continue;
        }
        if (diverged) {
            ++tie_rows;
            tie_top1 += (a == b) ? 1u : 0u;
            tie_max_abs = std::max(tie_max_abs, m);
            tie_max_excess = std::max(tie_max_excess, qi->rel[r]);
            std::printf("  [%s] row %u: near-tie [%s] first-decision rel=%.2e max_abs=%.3e top1 %s\n", tag, r,
                        qi->why[r].c_str(), qi->rel[r], m, a == b ? "match" : "differs");
            CHECK(qi->rel[r] <= 2e-2);
            continue;
        }
        ++gated;
        if (m > 1e-2) s.over.push_back(r);
        if (r <= dense_t_max) {
            s.max_abs_dense = std::max(s.max_abs_dense, m);
        } else if (m > s.max_abs_sparse) {
            s.max_abs_sparse = m;
            worst_row = r;
        }
        if (a == b) {
            ++s.top1_match;
        } else {
            const double gap = double(ref[size_t(r) * V + b] - ref[size_t(r) * V + a]);
            std::printf("  [%s] row %u top-1 %d != golden %d (golden top-1 margin %.4g)\n", tag, r, a, b, gap);
            logit_ties += gap < 2e-2 ? 1u : 0u;
            CHECK(gap < 2e-2);
        }
    }
    std::printf("  [%s] logits rows=%u gated=%u max_abs dense(t<=%u)=%.3e sparse=%.3e (row %u) top1=%u/%u "
                "(+%u golden near-ties)\n",
                tag, s.rows, gated, dense_t_max, s.max_abs_dense, s.max_abs_sparse, worst_row, s.top1_match, gated,
                logit_ties);
    if (qi != nullptr) {
        std::printf("  [%s] decisions == reference: QSA %u/%u sparse rows, MoE routes %u/%u (row, layer)\n", tag,
                    qi->qsa_rows - qi->qsa_mismatch, qi->qsa_rows, qi->route_rows - qi->route_mismatch, qi->route_rows);
        std::printf("  [%s] own near-tie rows=%u (max rel %.3e, max_abs %.3e, top1 %u/%u); "
                    "inherited rows=%u (max_abs %.3e, top1 %u/%u)\n",
                    tag, tie_rows, tie_max_excess, tie_max_abs, tie_top1, tie_rows, inh_rows, inh_max_abs, inh_top1,
                    inh_rows);
        CHECK(tie_rows * 10u <= s.rows);
    }
    std::printf("  [%s] gate: max_abs <= %.3e on %u gated rows -> dense %s, sparse %s\n", tag, tol, gated,
                s.max_abs_dense <= tol ? "PASS" : "FAIL", s.max_abs_sparse <= tol ? "PASS" : "FAIL");
    CHECK(s.max_abs_dense <= tol);
    CHECK(s.max_abs_sparse <= tol);
    CHECK(s.top1_match + logit_ties == gated);
    return s;
}

double ref_self_noise(const Qwen4Config& c, const fs::path& golden, const std::string& name, uint32_t T) {
    const uint32_t V = c.vocab, bg = c.budget_groups(), G = T / kQsaRatio;
    DebugForwardResult a;
    a.logits = read_bin<float>(golden / (name + "_alt_logits.f32"));
    const auto ref = read_bin<float>(golden / (name + "_logits.f32"));
    CHECK(a.logits.size() == size_t(T) * V && ref.size() == a.logits.size());
    if (a.logits.size() != size_t(T) * V || ref.size() != a.logits.size()) return 0.0;
    for (uint32_t f = 0; f < c.num_full(); ++f) {
        const auto sl = read_bin<uint8_t>(golden / (name + "_alt_qsa" + std::to_string(c.full_layers[f]) + "_sel.u8"));
        CHECK(sl.size() == size_t(T) * G);
        a.qsa_count.emplace_back(T, 0u);
        a.qsa_sel.emplace_back(size_t(T) * bg, -1);
        for (uint32_t t = 0; t < T && sl.size() == size_t(T) * G; ++t) {
            uint32_t n = 0;
            for (uint32_t g = 0; g < G; ++g) {
                if (!sl[size_t(t) * G + g]) continue;
                if (n < bg) a.qsa_sel[f][size_t(t) * bg + n] = int32_t(g);
                ++n;
            }
            a.qsa_count[f][t] = std::min(n, bg);
        }
    }
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        a.router_ids.push_back(read_bin<int32_t>(golden / (name + "_alt_rids" + std::to_string(l) + ".i32")));
    }
    TieInfo q;
    compare_qsa(a, c, golden, name, T, &q);
    compare_routes(a, c, golden, name, T, &q);
    propagate_ties(a, c, T, &q);
    double ma = 0;
    uint32_t gated = 0;
    for (uint32_t r = 0; r < T; ++r) {
        if (q.pert[r] != kNoDivergence) continue;
        ++gated;
        for (uint32_t i = 0; i < V; ++i) {
            ma = std::max(ma, std::fabs(double(a.logits[size_t(r) * V + i]) - ref[size_t(r) * V + i]));
        }
    }
    std::printf("  [%s self-noise] HF-eager BF16 reference vs canonical golden: max_abs=%.3e over %u/%u equal-decision rows\n",
                name.c_str(), ma, gated, T);
    return ma;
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
    const double noise = std::max(ref_self_noise(c, fx / "golden", "main", 48),
                                  ref_self_noise(c, fx / "golden", "long", 330));
    const double tol = std::max(1e-2, noise);
    std::printf("  [logit gate] spec 1e-2, reference self-noise %.3e -> gate %.3e\n", noise, tol);

    DebugForwardOptions o;
    o.all_logits = true;
    o.collect_layers = true;
    o.collect_decisions = true;
    DebugForwardResult r;
    CHECK_OK(e64->debug_forward(main_ids, o, &r));
    const uint32_t T = static_cast<uint32_t>(main_ids.size());
    const auto main_ref = read_bin<float>(fx / "golden" / "main_logits.f32");
    TieInfo qm;
    compare_qsa(r, c, fx / "golden", "main", T, &qm);
    compare_routes(r, c, fx / "golden", "main", T, &qm);
    propagate_ties(r, c, T, &qm);
    for (uint32_t l = 0; l < c.num_layers && l < r.layer_x.size(); ++l) {
        const auto ref = read_bin<float>(fx / "golden" / ("main_x" + std::to_string(l) + ".f32"));
        CHECK(ref.size() == size_t(T) * W && r.layer_x[l].size() == ref.size());
        if (ref.size() != r.layer_x[l].size()) continue;
        double ma_clean = 0, mref = 0, num_clean = 0, den_clean = 0;
        for (uint32_t t = 0; t < T; ++t) {
            const bool clean = (t >= qm.pert.size() || qm.pert[t] > l);
            for (uint32_t d = 0; d < W; ++d) {
                const size_t idx = size_t(t) * W + d;
                const double g = bf16_to_f32(r.layer_x[l][idx]), diff = g - ref[idx];
                mref = std::max(mref, std::fabs(double(ref[idx])));
                if (clean) {
                    ma_clean = std::max(ma_clean, std::fabs(diff));
                    num_clean += diff * diff;
                    den_clean += double(ref[idx]) * ref[idx];
                }
            }
        }
        const double rel_clean = std::sqrt(num_clean / std::max(den_clean, 1e-30));
        std::printf("  [layer %u %s] X max_abs_clean=%.3e (max|ref|=%.3g) rel_l2_clean=%.3e\n", l,
                    c.is_full[l] ? "full" : "gdn ", ma_clean, mref, rel_clean);
        CHECK(ma_clean <= 0.05 * std::max(1.0, mref));
        CHECK(rel_clean <= 1e-2);
    }
    {
        const auto ref = read_bin<float>(fx / "golden" / "main_h.f32");
        CHECK(ref.size() == size_t(T) * D && r.final_h.size() == ref.size());
        double ma_clean = 0, mref = 0;
        for (uint32_t t = 0; t < T && size_t(t + 1) * D <= ref.size() && size_t(t + 1) * D <= r.final_h.size(); ++t) {
            const bool clean = (t >= qm.pert.size() || qm.pert[t] == kNoDivergence);
            for (uint32_t d = 0; d < D; ++d) {
                const size_t idx = size_t(t) * D + d;
                const double ad = std::fabs(double(bf16_to_f32(r.final_h[idx])) - ref[idx]);
                mref = std::max(mref, std::fabs(double(ref[idx])));
                if (clean) ma_clean = std::max(ma_clean, ad);
            }
        }
        std::printf("  [final.h] max_abs_clean=%.3e (max|ref|=%.3g)\n", ma_clean, mref);
        CHECK(ma_clean <= 0.05 * std::max(1.0, mref));
    }
    const double tc_tol = std::max(2e-2, 1.5 * tol);
    compare_logits(r.logits, main_ref, V, c.dense_t_max(), "main48", &qm, tc_tol);

    DebugForwardOptions ol;
    ol.all_logits = true;
    DebugForwardOptions olc = ol;
    olc.collect_decisions = true;
    DebugForwardResult rl64, rl1k, rn;
    CHECK_OK(e64->debug_forward(long_ids, olc, &rl64));
    CHECK_OK(e1k->debug_forward(long_ids, olc, &rl1k));
    const uint32_t TL = static_cast<uint32_t>(long_ids.size());
    TieInfo ql;
    compare_qsa(rl64, c, fx / "golden", "long", TL, &ql);
    compare_routes(rl64, c, fx / "golden", "long", TL, &ql);
    propagate_ties(rl64, c, TL, &ql);
    compare_logits(rl64.logits, read_bin<float>(fx / "golden" / "long_logits.f32"), V, c.dense_t_max(),
                   "long330/64-row", &ql, tc_tol);
    {
        TieInfo ql1k;
        compare_qsa(rl1k, c, fx / "golden", "long", TL, &ql1k);
        compare_routes(rl1k, c, fx / "golden", "long", TL, &ql1k);
        propagate_ties(rl1k, c, TL, &ql1k);
        compare_logits(rl1k.logits, read_bin<float>(fx / "golden" / "long_logits.f32"), V, c.dense_t_max(),
                       "long330/1k-row", &ql1k, tc_tol);
    }
    {
        const char* prev_tc = std::getenv("STATOR_NO_V02_TC_PREFILL");
        std::string saved_tc = prev_tc ? prev_tc : "";
        setenv("STATOR_NO_V02_TC_PREFILL", "1", 1);
        DebugForwardResult ex64, ex1k;
        CHECK_OK(e64->debug_forward(long_ids, olc, &ex64));
        CHECK_OK(e1k->debug_forward(long_ids, ol, &ex1k));
        if (prev_tc) setenv("STATOR_NO_V02_TC_PREFILL", saved_tc.c_str(), 1);
        else unsetenv("STATOR_NO_V02_TC_PREFILL");
        TieInfo qex;
        compare_qsa(ex64, c, fx / "golden", "long", TL, &qex);
        compare_routes(ex64, c, fx / "golden", "long", TL, &qex);
        propagate_ties(ex64, c, TL, &qex);
        compare_logits(ex64.logits, read_bin<float>(fx / "golden" / "long_logits.f32"), V, c.dense_t_max(),
                       "long330/64-row-exact", &qex, tol);
        const size_t exact_chunk_diff = bit_diff(ex64.logits, ex1k.logits);
        std::printf("  [chunked prefill exact] 64-row vs 1024-row: %zu differing logit bits\n", exact_chunk_diff);
        CHECK(exact_chunk_diff == 0);
    }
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

// Sets an environment variable for a scope (the Round 2 rollback flags are latched in Qwen4Engine::create()).
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* p = std::getenv(name)) { had_ = true; prev_ = p; }
        if (value != nullptr) setenv(name, value, 1);
        else unsetenv(name);
    }
    ~ScopedEnv() {
        if (had_) setenv(name_, prev_.c_str(), 1);
        else unsetenv(name_);
    }
    ScopedEnv(const ScopedEnv&)            = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    bool        had_ = false;
    std::string prev_;
};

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
    // Rounds 1 + 2: c = 2..4 concurrent greedy BatchMtp parity (0-bit identical to c = 1 spec=off), with the Round 2
    // path (cursor-free graphs, batched draft forward) on and rolled back.
    // Slot 2 uses a repeated pattern to exercise mixed MorphSpec + catch-up + neural MTP phase ordering on GPU.
    {
        const uint32_t plens[4] = {33u, 48u, 65u, 130u};
        std::vector<std::vector<int32_t>> prompts(4);
        std::vector<std::vector<int32_t>> solo(4);
        SamplingParams g;
        g.temperature = 0.0f;
        g.max_tokens  = 24;
        g.ignore_eos  = true;
        for (uint32_t i = 0; i < 4; ++i) {
            if (i == 2u) {
                prompts[i].reserve(plens[i]);
                for (uint32_t p = 0; p < plens[i]; ++p) {
                    prompts[i].push_back(static_cast<int32_t>(10u + (p % 12u)));
                }
            } else {
                prompts[i] = make_ids(plens[i], 500u + i * 37u, on->config().eos_id, {});
            }
            Collector c;
            run_request(*off, prompts[i], g, 100 + i, &c);
            CHECK(c.fr == FinishReason::Length && c.toks.size() == 24);
            solo[i] = std::move(c.toks);
        }
        const auto check_parity = [&](Qwen4Engine& eng, const char* tag) -> uint64_t {
            uint64_t batch_drafts = 0;
            for (uint32_t B : {2u, 3u, 4u}) {
                qwen4_r1_reset_counters();
                std::vector<std::unique_ptr<Collector>> cols(B);
                for (uint32_t i = 0; i < B; ++i) {
                    cols[i] = std::make_unique<Collector>();
                    GenerationRequest req;
                    req.request_id    = 200u + B * 10u + i;
                    req.prompt_tokens = prompts[i];
                    req.sampling      = g;
                    CHECK_OK(eng.submit(std::move(req), cols[i]->cb()));
                }
                bool     all_eq   = true;
                uint64_t tot_prop = 0;
                for (uint32_t i = 0; i < B; ++i) {
                    CHECK(cols[i]->wait());
                    CHECK(cols[i]->fr == FinishReason::Length);
                    all_eq = all_eq && (cols[i]->toks == solo[i]);
                    tot_prop += cols[i]->metrics.spec_proposed;
                }
                const uint64_t bmtp_steps = qwen4_r1_batch_mtp_steps();
                std::printf("  [%s c=%u BatchMtp T=0 parity] all_exact=%s bmtp_steps=%llu total_proposed=%llu\n",
                            tag, B, all_eq ? "yes" : "NO", static_cast<unsigned long long>(bmtp_steps),
                            static_cast<unsigned long long>(tot_prop));
                CHECK(all_eq && bmtp_steps > 0 && tot_prop > 0);
                batch_drafts += qwen4_r2_batch_drafts();
            }
            return batch_drafts;
        };
        {
            ScopedEnv                    v2_on(kBatchMtpV2DisableEnv, nullptr);
            std::unique_ptr<Qwen4Engine> eng;
            CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, false, {}, SpecMode::Mtp), &eng));
            if (eng) {
                CHECK_OK(eng->start());
                const uint64_t n = check_parity(*eng, "R2");
                std::printf("  [R2 BatchMtp] batched draft forwards: %llu\n", static_cast<unsigned long long>(n));
                CHECK(n > 0);
                eng->stop();
            }
        }
        {
            ScopedEnv                    v2_off(kBatchMtpV2DisableEnv, "1");
            std::unique_ptr<Qwen4Engine> eng;
            CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 64, false, {}, SpecMode::Mtp), &eng));
            if (eng) {
                CHECK_OK(eng->start());
                CHECK(check_parity(*eng, "R2 rollback") == 0);
                eng->stop();
            }
        }
    }
    on->stop();
    off->stop();

    // Round 1: single-pass floor64(P) prefix-cache capture, max_tokens==1, & warm resume logit parity across P={127,128,129}.
    {
        std::unique_ptr<Qwen4Engine> sp_off, sp_on;
        CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 256, false), &sp_off));
        CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 256, true, {}, SpecMode::Mtp), &sp_on));
        if (sp_off && sp_on) {
            CHECK_OK(sp_off->start());
            CHECK_OK(sp_on->start());
            SamplingParams g;
            g.temperature = 0.0f;
            g.max_tokens  = 16;
            g.ignore_eos  = true;
            for (uint32_t plen : {127u, 128u, 129u}) {
                qwen4_r1_reset_counters();
                const auto p1 = make_ids(plen, 700u + plen, sp_on->config().eos_id, {});
                auto p2 = p1;
                p2.push_back(42);
                p2.push_back(43);
                Collector ref1, ref2, got1, got2;
                run_request(*sp_off, p1, g, 300u + plen, &ref1);
                run_request(*sp_off, p2, g, 400u + plen, &ref2);
                run_request(*sp_on, p1, g, 500u + plen, &got1);
                const uint64_t mid_snaps = qwen4_r1_single_pass_mid_snaps();
                run_request(*sp_on, p2, g, 600u + plen, &got2);
                const uint32_t expect_cached = (plen / kResumeGranularity) * kResumeGranularity;
                std::printf("  [R1 single-pass P=%u] cold_eq=%s warm_eq=%s mid_snaps=%llu cached=%u (expect %u)\n",
                            plen, got1.toks == ref1.toks ? "yes" : "NO", got2.toks == ref2.toks ? "yes" : "NO",
                            static_cast<unsigned long long>(mid_snaps), got2.metrics.cached_tokens, expect_cached);
                CHECK(got1.toks == ref1.toks && got2.toks == ref2.toks);
                CHECK(got2.metrics.cached_tokens == expect_cached);
                if ((plen % kResumeGranularity) != 0u) CHECK(mid_snaps > 0);
            }
            // max_tokens == 1 on P = 129: token 0 must emit cleanly AND still populate floor64(129) = 128 in prefix cache.
            {
                const auto p129 = make_ids(129u, 9129u, sp_on->config().eos_id, {});
                auto p131 = p129;
                p131.push_back(11);
                p131.push_back(12);
                SamplingParams g1 = g;
                g1.max_tokens = 1;
                Collector r1, g_one, g_warm;
                run_request(*sp_off, p129, g1, 701, &r1);
                run_request(*sp_on, p129, g1, 702, &g_one);
                run_request(*sp_on, p131, g, 703, &g_warm);
                std::printf("  [R1 single-pass max_tokens=1 P=129] tok0_eq=%s next_cached=%u\n",
                            g_one.toks == r1.toks ? "yes" : "NO", g_warm.metrics.cached_tokens);
                CHECK(g_one.fr == FinishReason::Length && g_one.toks.size() == 1 && g_one.toks == r1.toks);
                CHECK(g_warm.metrics.cached_tokens == 128u);
            }
            sp_on->stop();
            sp_off->stop();
        }
        // Round 2 snapshot offload, on and rolled back: a request that shares a prefix with one that is STILL decoding
        // resumes from its snapshot, a burst reuses every slot (none leaks behind the background job), and stop() drains.
        for (const bool offload : {true, false}) {
            ScopedEnv                    env(kSnapOffloadDisableEnv, offload ? nullptr : "1");
            std::unique_ptr<Qwen4Engine> ref, eng;
            CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 256, false), &ref));
            CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 256, true, {}, SpecMode::Mtp), &eng));
            if (!ref || !eng) continue;
            CHECK_OK(ref->start());
            CHECK_OK(eng->start());
            SamplingParams g;
            g.temperature = 0.0f;
            g.max_tokens  = 64;
            g.ignore_eos  = true;
            const auto pa = make_ids(129u, 6129u, eng->config().eos_id, {});
            auto       pb = pa;
            pb.push_back(21);
            pb.push_back(22);
            Collector ra, rb, a, b;
            run_request(*ref, pa, g, 801, &ra);
            run_request(*ref, pb, g, 802, &rb);
            GenerationRequest qa, qb;
            qa.request_id = 803; qa.prompt_tokens = pa; qa.sampling = g;
            qb.request_id = 804; qb.prompt_tokens = pb; qb.sampling = g;
            CHECK_OK(eng->submit(std::move(qa), a.cb()));
            CHECK_OK(eng->submit(std::move(qb), b.cb()));
            CHECK(a.wait() && b.wait());
            std::printf("  [R2 snapshot offload=%d] a_eq=%s b_eq=%s b_cached=%u (expect 128)\n", offload ? 1 : 0,
                        a.toks == ra.toks ? "yes" : "NO", b.toks == rb.toks ? "yes" : "NO", b.metrics.cached_tokens);
            CHECK(a.toks == ra.toks && b.toks == rb.toks && b.metrics.cached_tokens == 128u);

            g.max_tokens = 3;
            std::vector<std::unique_ptr<Collector>> burst;
            for (uint32_t i = 0; i < 16u; ++i) {
                burst.push_back(std::make_unique<Collector>());
                GenerationRequest q;
                q.request_id    = 900u + i;
                q.prompt_tokens = make_ids(70u + 13u * i, 7000u + i, eng->config().eos_id, {});
                q.sampling      = g;
                CHECK_OK(eng->submit(std::move(q), burst.back()->cb()));
            }
            bool all_done = true;
            for (const auto& c : burst) all_done = c->wait() && c->fr == FinishReason::Length && all_done;
            CHECK(all_done);
            eng->stop();
            ref->stop();
        }
        // Logit-level cold vs warm resume check on single-pass mid-snap (P = 129, prefill_chunk = 256, exact TC off).
        const char* prev_tc = std::getenv("STATOR_NO_V02_TC_PREFILL");
        std::string saved_tc = prev_tc ? prev_tc : "";
        setenv("STATOR_NO_V02_TC_PREFILL", "1", 1);
        std::unique_ptr<Qwen4Engine> sp_exact;
        CHECK_OK(open_engine(make_cfg(fx / "tiny.stator", 256, true), &sp_exact));
        if (sp_exact) {
            const auto p1 = make_ids(129u, 8129u, sp_exact->config().eos_id, {});
            auto p2 = p1;
            p2.push_back(17);
            p2.push_back(19);
            qwen4_r1_reset_counters();
            DebugForwardOptions cap_opt;
            cap_opt.use_prefix_cache = true;
            DebugForwardResult rcap;
            CHECK_OK(sp_exact->debug_forward(p1, cap_opt, &rcap));
            const uint64_t mid_snaps = qwen4_r1_single_pass_mid_snaps();
            DebugForwardOptions cold_opt;
            cold_opt.greedy_tokens = 4;
            DebugForwardResult rcold, rwarm;
            CHECK_OK(sp_exact->debug_forward(p2, cold_opt, &rcold));
            DebugForwardOptions warm_opt = cold_opt;
            warm_opt.use_prefix_cache = true;
            CHECK_OK(sp_exact->debug_forward(p2, warm_opt, &rwarm));
            const size_t gen_bits = bit_diff(rcold.gen_logits, rwarm.gen_logits);
            std::printf("  [R1 single-pass logit parity P=129 exact] mid_snaps=%llu cached=%u gen_logit_bit_diff=%zu\n",
                        static_cast<unsigned long long>(mid_snaps), rwarm.cached_tokens, gen_bits);
            CHECK(mid_snaps > 0 && rwarm.cached_tokens == 128u && gen_bits == 0 && rcold.gen_tokens == rwarm.gen_tokens);
        }
        if (prev_tc) setenv("STATOR_NO_V02_TC_PREFILL", saved_tc.c_str(), 1);
        else unsetenv("STATOR_NO_V02_TC_PREFILL");
    }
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
        CHECK(tok->kind() == stator::tokenizer_kind_name(TokenizerKind::Qwen4Tiktoken) && tok_hf->kind() == stator::tokenizer_kind_name(TokenizerKind::Qwen4HfTokenizerJson));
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
    CHECK(si.cuda_graphs_on == Qwen4CudaGraphRunner::graphs_enabled());
    eng->stop();
    CHECK(!eng->is_ready());

    // Verify --no-cuda-graphs (cfg.enable_cuda_graphs = false) is reflected in /server_info
    // and produces bit-identical greedy tokens across env combinations.
    {
        EngineConfig no_g = cfg;
        no_g.enable_cuda_graphs = false;
        std::unique_ptr<Engine> eng_ng;
        CHECK_OK(be.create_engine(no_g, info, &eng_ng));
        if (eng_ng) {
            for (const char* env_v : {static_cast<const char*>(nullptr), "0", "1"}) {
                if (env_v) setenv("STATOR_NO_V02_GRAPHS", env_v, 1);
                else unsetenv("STATOR_NO_V02_GRAPHS");
                CHECK(!eng_ng->server_info().cuda_graphs_on);
            }
            unsetenv("STATOR_NO_V02_GRAPHS");
            CHECK_OK(eng_ng->start());
            Collector g_ng;
            run_request(*eng_ng, chat, greedy, 10, &g_ng);
            CHECK(g_ng.fr == FinishReason::Length && g_ng.toks == g1.toks);
            CHECK(!eng_ng->server_info().cuda_graphs_on);
            eng_ng->stop();
        }
    }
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
