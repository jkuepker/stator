// src/main_serve.cpp — Native C++20 `stator-serve` OpenAI/SSE HTTP Server CLI (multi-family)
//
// Startup sequence:
//   1. Parse the CLI (`--model`, `--family`, `--kv-budget-gb`, `--prefault-unwired`, etc.), recording which
//      flags the user set explicitly.
//   2. Resolve the bundle: ModelRegistry::resolve(model_path, forced_family) -> ModelBackend + BundleInfo.
//   3. Apply backend->defaults(info) to every field the user did NOT set.
//   4. Validate the request against the family (fail fast, listing the supported set).
//   5. Size the paged KV pool from KVPoolGeometry::compute(backend->kv_geometry_spec(...)) and run the
//      pre-allocation OOM budget check via CudaDevice + OomGuard.
//   6. Build tokenizer / chat template / engine through the backend.
//   7. Start OpenAiApiHandler(engine, tokenizer, template, parser_factory, launch_meta) + HttpServer.
//   8. Log family, bundle version, KV geometry, spec mode, and CUDA device info.
//
// Zero-Python, zero-GC; graceful SIGINT/SIGTERM shutdown. No family header is included here: family
// knowledge (including Inkling DFlash2 discovery) lives strictly inside ModelBackend.

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "server/server_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*sig*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}

void print_usage(const char* argv0) {
    fmt::print(stderr,
        "Usage: {} --model <path> [options]\n"
        "\n"
        "Model & Runtime:\n"
        "  --model <path>              Path to packed .stator / .dynamo bundle (v1 or v2) (required)\n"
        "  --family <f>                auto|inkling2|qwen4 (default: auto = from bundle header)\n"
        "  --tokenizer-dir <path>      Tokenizer directory (default: family candidates next to the bundle, then HF cache)\n"
        "  --served-model-name <name>  Model ID reported on /v1/models (default: family default)\n"
        "  --quant <tier>              Weight tier label: native|p12|fp8|nvfp4|turbo (default: fp8)\n"
        "  --max-model-len <N>         Maximum context length in tokens (default: family default; cap 1048576)\n"
        "  --max-batch <N>             Max concurrent sequences / --max-num-seqs (default: 16)\n"
        "  --prefill-chunk <N>         Prefill chunk size (default: family default, 2048)\n"
        "  --busy-chunk <N>            Prefill chunk size while decode active (default: family default, 2048)\n"
        "  --kv-dtype <dtype>          KV cache dtype: bf16|q8|wht-q8|wht-q4 (default: family default)\n"
        "  --kv-page-tokens <N>        Tokens per paged full-attn KV block (default: 256)\n"
        "  --kv-budget-gb <GiB>        Hard cap for paged KV pool in GiB (default: auto from /proc/meminfo)\n"
        "  --prefault-unwired          Pre-fault unwired slabs (e.g. Qwen4 PLE) at startup (env STATOR_PREFAULT_UNWIRED)\n"
        "\n"
        "Speculative Decoding:\n"
        "  --spec <mode>               off|suffix|dspark|cascade|mtp|dflash|dflash-tree|dflash-chain (default: family default)\n"
        "  --draft-tier <tier>         bf16|fp8|nvfp4 (Inkling2 only; default: bf16)\n"
        "  --spec-k <N>                Max draft tokens (<= 7 for DSpark, <= 16 for DFlash2; default: 7)\n"
        "  --dflash-model <path>       Explicit DFlash2 directory/bundle override (Inkling2 only)\n"
        "  --dflash-k <N>              Max DFlash2 block-diffusion draft tokens (1..16)\n"
        "  --dflash-prec <prec>        DFlash2 weight precision: bf16|int8|mixed|int4|int4_g32|nvfp4 (default: int4_g32)\n"
        "  --dflash-tree [0|1]         Enable/disable DFlash2 multi-branch tree verification (env: STATOR_DFLASH_TREE)\n"
        "  --no-dflash-tree            Disable DFlash2 tree verification (force linear chain)\n"
        "  --spec-cut <adaptive|float> Adaptive cutoff or fixed probability threshold (default: adaptive)\n"
        "  --no-head-screen            Disable greedy FP8 unembed screen\n"
        "\n"
        "Prefix Cache (RAM + NVMe SSD):\n"
        "  --ssd-cache-dir <dir>       NVMe SSD radix/ring cache directory (empty = RAM-only)\n"
        "  --ssd-cache-gb <GiB>        Max SSD cache size in GiB (default: 64)\n"
        "  --ram-cache-gb <GiB>        Max L1 RAM radix cache in GiB (default: 8, auto-sized to max_model_len)\n"
        "  --ssd-io-threads <N>        O_DIRECT pread worker threads (default: 4)\n"
        "  --no-prefix-cache           Disable radix prefix cache\n"
        "  --no-ring-snapshots         Disable prompt-boundary recurrent/ring snapshots\n"
        "\n"
        "Kernel & Server Options:\n"
        "  --host <addr>               Listen address (default: 127.0.0.1)\n"
        "  --port <port>               Listen TCP port (default: 8080)\n"
        "  --no-wire                   Skip startup weight loading/wiring\n"
        "  --no-cuda-graphs            Disable CUDA Graph capture/replay\n"
        "  --no-macro-fused            Use modular visit/layer path\n"
        "  --strict-rows-exact         Enforce bitwise 1-row==R-row attention & GEMV\n"
        "  -h, --help                  Show this help message\n",
        argv0);
}

bool parse_u32(std::string_view sv, uint32_t* out) {
    try {
        unsigned long v = std::stoul(std::string(sv));
        if (v > UINT32_MAX) return false;
        *out = static_cast<uint32_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u64(std::string_view sv, uint64_t* out) {
    try {
        *out = std::stoull(std::string(sv));
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_f32(std::string_view sv, float* out) {
    try {
        *out = std::stof(std::string(sv));
        return true;
    } catch (...) {
        return false;
    }
}

// Flags whose value must NOT be overwritten by ModelBackend defaults.
struct ExplicitFlags {
    bool served_model_name = false;
    bool tokenizer_dir     = false;
    bool spec              = false;
    bool kv_dtype          = false;
    bool max_model_len     = false;
    bool prefill_chunk     = false;
    bool busy_chunk        = false;
    bool ram_cache_gb      = false;
    bool kv_budget_gb      = false;
    bool draft_tier        = false;
};

const char* spec_mode_name(stator::SpecMode m) {
    switch (m) {
        case stator::SpecMode::Off:        return "off";
        case stator::SpecMode::SuffixOnly: return "suffix";
        case stator::SpecMode::DSpark:     return "dspark";
        case stator::SpecMode::Cascade:    return "cascade";
        case stator::SpecMode::Mtp:        return "mtp";
    }
    return "?";
}

const char* kv_dtype_name(stator::KVDtype d) {
    switch (d) {
        case stator::KVDtype::BF16:              return "bf16";
        case stator::KVDtype::Q8_B32:            return "q8";
        case stator::KVDtype::WHT_KQ8B16_VQ8B32: return "wht-q8";
        case stator::KVDtype::WHT_KQ8B16_VQ4B32: return "wht-q4";
    }
    return "?";
}

std::string list_supported(uint32_t mask, bool spec) {
    std::string out;
    for (uint32_t i = 0; i < 8; ++i) {
        if ((mask & (1u << i)) == 0) continue;
        if (!out.empty()) out.append(", ");
        out.append(spec ? spec_mode_name(static_cast<stator::SpecMode>(i))
                        : kv_dtype_name(static_cast<stator::KVDtype>(i)));
    }
    return out.empty() ? std::string("(none)") : out;
}

fs::path hf_hub_dir() {
    if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0] != '\0') {
        return hub;
    }
    if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
        return fs::path(hf_home) / "hub";
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return fs::path(home) / ".cache" / "huggingface" / "hub";
    }
    return {};
}

// A directory "looks like" a tokenizer dir if it holds any backend's tokenizer file.
bool has_tokenizer_files(const fs::path& dir) {
    std::error_code ec;
    for (const char* rel : {"tiktoken/tokenizer.model", "tokenizer.model", "tiktoken.model",
                            "tokenizer.json", "tokenizer-compat/tokenizer.json"}) {
        if (fs::exists(dir / rel, ec)) return true;
    }
    return false;
}

// ModelDefaults::tokenizer_dir_candidates: paths relative to the bundle dir first, then HF hub repo ids
// ("org/name" -> <hub>/models--org--name/snapshots/*). Falls back to the bundle dir itself.
std::string resolve_tokenizer_dir(const std::string& model_path,
                                  const std::vector<std::string>& candidates) {
    std::error_code ec;
    const fs::path mp(model_path);
    const fs::path bundle_dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
    for (const auto& cand : candidates) {
        const fs::path rel = bundle_dir / cand;
        if (fs::is_directory(rel, ec) && has_tokenizer_files(rel)) {
            return rel.string();
        }
    }
    if (has_tokenizer_files(bundle_dir)) {
        return bundle_dir.string();
    }
    const fs::path hub = hf_hub_dir();
    if (!hub.empty()) {
        for (const auto& cand : candidates) {
            const size_t slash = cand.find('/');
            if (slash == std::string::npos || cand.find('/', slash + 1) != std::string::npos) continue;
            const fs::path snaps = hub / ("models--" + cand.substr(0, slash) + "--" + cand.substr(slash + 1)) /
                                   "snapshots";
            if (!fs::is_directory(snaps, ec)) continue;
            for (const auto& entry : fs::directory_iterator(snaps, ec)) {
                if (entry.is_directory() && has_tokenizer_files(entry.path())) {
                    return entry.path().string();
                }
            }
        }
    }
    return bundle_dir.string();
}

} // namespace

int main(int argc, char** argv) {
    stator::EngineConfig engine_cfg;
    stator::server::HttpServerConfig http_cfg;
    stator::server::ServerLaunchMeta launch_meta;
    ExplicitFlags explicit_flags;
    stator::ModelFamily forced_family = stator::ModelFamily::Unknown;
    std::string draft_tier_name;
    bool dflash_requested = false;
    uint32_t pending_spec_k = 0;
    bool has_pending_spec_k = false;
    // Max drafts per verify step for row-capped spec modes (1 + k <= kMaxTokensPerStep).
    constexpr uint32_t kMaxDraftK = stator::kMaxTokensPerStep - 1u;

    auto next_val = [&](int& i, std::string_view flag, std::string_view eq_val,
                        std::string* out) -> bool {
        if (!eq_val.empty()) {
            *out = std::string(eq_val);
            return true;
        }
        if (i + 1 >= argc) {
            fmt::print(stderr, "Error: {} requires a value\n", flag);
            return false;
        }
        *out = argv[++i];
        return true;
    };

    // ------------------------------------------------------------------------------------------------
    // 1. Parse the CLI
    // ------------------------------------------------------------------------------------------------
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        std::string_view flag = arg;
        std::string_view eq_val;
        size_t eq = arg.find('=');
        if (eq != std::string_view::npos) {
            flag = arg.substr(0, eq);
            eq_val = arg.substr(eq + 1);
        }

        std::string val;
        if (flag == "-h" || flag == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (flag == "--model") {
            if (!next_val(i, flag, eq_val, &engine_cfg.model_path)) return 2;
        } else if (flag == "--family") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            if (val == "auto") {
                forced_family = stator::ModelFamily::Unknown;
            } else if (val == "inkling2") {
                forced_family = stator::ModelFamily::Inkling2;
            } else if (val == "qwen4") {
                forced_family = stator::ModelFamily::Qwen4;
            } else {
                fmt::print(stderr, "Error: unknown --family (expected auto|inkling2|qwen4): {}\n", val);
                return 2;
            }
        } else if (flag == "--tokenizer-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.tokenizer_dir)) return 2;
            explicit_flags.tokenizer_dir = true;
        } else if (flag == "--served-model-name") {
            if (!next_val(i, flag, eq_val, &engine_cfg.served_model_name)) return 2;
            explicit_flags.served_model_name = true;
        } else if (flag == "--host") {
            if (!next_val(i, flag, eq_val, &http_cfg.host)) return 2;
        } else if (flag == "--port") {
            uint32_t p = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &p) || p > 65535u) {
                fmt::print(stderr, "Error: invalid --port: {}\n", val);
                return 2;
            }
            http_cfg.port = static_cast<uint16_t>(p);
        } else if (flag == "--quant") {
            if (!next_val(i, flag, eq_val, &launch_meta.quant)) return 2;
        } else if (flag == "--spec") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            explicit_flags.spec = true;
            if (val == "off" || val == "none") {
                engine_cfg.spec.mode = stator::SpecMode::Off;
                dflash_requested = false;
            } else if (val == "suffix" || val == "suffix-only") {
                engine_cfg.spec.mode = stator::SpecMode::SuffixOnly;
                dflash_requested = false;
            } else if (val == "dspark") {
                engine_cfg.spec.mode = stator::SpecMode::DSpark;
                dflash_requested = false;
            } else if (val == "cascade") {
                engine_cfg.spec.mode = stator::SpecMode::Cascade;
                dflash_requested = false;
            } else if (val == "mtp") {
                engine_cfg.spec.mode = stator::SpecMode::Mtp;
                dflash_requested = false;
            } else if (val == "dflash" || val == "dflash2" || val == "dflash-cascade") {
                engine_cfg.spec.mode = stator::SpecMode::Cascade;
                dflash_requested = true;
            } else if (val == "dflash-tree" || val == "dflash2-tree" || val == "tree") {
                engine_cfg.spec.mode = stator::SpecMode::Cascade;
                dflash_requested = true;
                launch_meta.dflash_tree = 1;
            } else if (val == "dflash-chain" || val == "dflash2-chain") {
                engine_cfg.spec.mode = stator::SpecMode::Cascade;
                dflash_requested = true;
                launch_meta.dflash_tree = 0;
            } else {
                fmt::print(stderr, "Error: unknown --spec mode: {}\n", val);
                return 2;
            }
        } else if (flag == "--dflash-tree") {
            std::string tval = std::string(eq_val);
            if (tval.empty() && (i + 1 < argc)) {
                std::string_view peek(argv[i + 1]);
                if (peek == "0" || peek == "1" || peek == "true" || peek == "false" ||
                    peek == "on" || peek == "off" || peek == "yes" || peek == "no") {
                    tval = argv[++i];
                }
            }
            if (tval.empty() || tval == "1" || tval == "true" || tval == "on" || tval == "yes") {
                launch_meta.dflash_tree = 1;
                dflash_requested = true;
                if (engine_cfg.spec.mode == stator::SpecMode::Off) {
                    engine_cfg.spec.mode = stator::SpecMode::Cascade;
                }
                explicit_flags.spec = true;
            } else if (tval == "0" || tval == "false" || tval == "off" || tval == "no") {
                launch_meta.dflash_tree = 0;
            } else {
                fmt::print(stderr, "Error: invalid --dflash-tree value (expected 0|1): {}\n", tval);
                return 2;
            }
        } else if (flag == "--no-dflash-tree") {
            launch_meta.dflash_tree = 0;
        } else if (flag == "--dflash-model") {
            if (!next_val(i, flag, eq_val, &launch_meta.dflash_model)) return 2;
            dflash_requested = true;
            if (engine_cfg.spec.mode == stator::SpecMode::Off) {
                engine_cfg.spec.mode = stator::SpecMode::Cascade;
            }
            explicit_flags.spec = true;
        } else if (flag == "--dflash-k") {
            uint32_t dk = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &dk) || dk == 0 || dk > 16u) {
                fmt::print(stderr, "Error: invalid --dflash-k (must be 1..16): {}\n", val);
                return 2;
            }
            launch_meta.dflash_k = dk;
            engine_cfg.spec.max_draft_k = std::min<uint32_t>(dk, kMaxDraftK);
        } else if (flag == "--dflash-prec") {
            if (!next_val(i, flag, eq_val, &val) ||
                (val != "bf16" && val != "int8" && val != "mixed" && val != "mixed32" &&
                 val != "int4" && val != "int4_g64" && val != "int4_g32" &&
                 val != "int4_g32_kp8" && val != "int4_perrow" &&
                 val != "nvfp4" && val != "nvfp4_g16")) {
                fmt::print(stderr,
                    "Error: invalid --dflash-prec (must be bf16|int8|mixed|mixed32|int4|int4_g64|int4_g32|int4_g32_kp8|int4_perrow|nvfp4|nvfp4_g16): {}\n",
                    val);
                return 2;
            }
            launch_meta.dflash_prec = val;
        } else if (flag == "--draft-tier") {
            if (!next_val(i, flag, eq_val, &draft_tier_name)) return 2;
            if (draft_tier_name != "bf16" && draft_tier_name != "fp8" &&
                draft_tier_name != "nvfp4" && draft_tier_name != "nvfp4-sidecar") {
                fmt::print(stderr, "Error: unknown --draft-tier: {}\n", draft_tier_name);
                return 2;
            }
            explicit_flags.draft_tier = true;
        } else if (flag == "--spec-k") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &pending_spec_k) ||
                pending_spec_k > 16u) {
                fmt::print(stderr, "Error: invalid --spec-k (must be 0..{}): {}\n", kMaxDraftK, val);
                return 2;
            }
            has_pending_spec_k = true;
        } else if (flag == "--spec-cut") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            launch_meta.spec_cut = val;
            if (val == "adaptive") {
                engine_cfg.spec.adaptive_cut = true;
            } else {
                float c = 0.5f;
                if (!parse_f32(val, &c) || c < 0.0f || c > 1.0f) {
                    fmt::print(stderr, "Error: invalid --spec-cut: {}\n", val);
                    return 2;
                }
                engine_cfg.spec.adaptive_cut = false;
                engine_cfg.spec.fixed_cut = c;
            }
        } else if (flag == "--kv-dtype") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            explicit_flags.kv_dtype = true;
            if (val == "bf16") {
                engine_cfg.kv_dtype = stator::KVDtype::BF16;
            } else if (val == "q8" || val == "q8-b32") {
                engine_cfg.kv_dtype = stator::KVDtype::Q8_B32;
            } else if (val == "wht-q8" || val == "wht_kq8b16_vq8b32") {
                engine_cfg.kv_dtype = stator::KVDtype::WHT_KQ8B16_VQ8B32;
            } else if (val == "wht-q4" || val == "wht_kq8b16_vq4b32") {
                engine_cfg.kv_dtype = stator::KVDtype::WHT_KQ8B16_VQ4B32;
            } else {
                fmt::print(stderr, "Error: unknown --kv-dtype: {}\n", val);
                return 2;
            }
        } else if (flag == "--ssd-cache-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.ssd_cache_dir)) return 2;
            launch_meta.ssd_cache_dir = engine_cfg.ssd_cache_dir;
        } else if (flag == "--ssd-cache-gb") {
            uint64_t gb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u64(val, &gb)) {
                fmt::print(stderr, "Error: invalid --ssd-cache-gb: {}\n", val);
                return 2;
            }
            engine_cfg.ssd_cache_max_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
        } else if (flag == "--ram-cache-gb") {
            uint64_t gb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u64(val, &gb)) {
                fmt::print(stderr, "Error: invalid --ram-cache-gb: {}\n", val);
                return 2;
            }
            engine_cfg.ram_cache_max_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
            explicit_flags.ram_cache_gb = true;
        } else if (flag == "--kv-budget-gb") {
            uint64_t gb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u64(val, &gb)) {
                fmt::print(stderr, "Error: invalid --kv-budget-gb: {}\n", val);
                return 2;
            }
            engine_cfg.kv_budget_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
            explicit_flags.kv_budget_gb = true;
        } else if (flag == "--max-model-len") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.max_model_len)) {
                fmt::print(stderr, "Error: invalid --max-model-len: {}\n", val);
                return 2;
            }
            explicit_flags.max_model_len = true;
        } else if (flag == "--max-batch" || flag == "--max-num-seqs") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.max_num_seqs)) {
                fmt::print(stderr, "Error: invalid {}: {}\n", flag, val);
                return 2;
            }
        } else if (flag == "--prefill-chunk") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.prefill_chunk)) {
                fmt::print(stderr, "Error: invalid --prefill-chunk: {}\n", val);
                return 2;
            }
            explicit_flags.prefill_chunk = true;
        } else if (flag == "--busy-chunk") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.busy_chunk)) {
                fmt::print(stderr, "Error: invalid --busy-chunk: {}\n", val);
                return 2;
            }
            explicit_flags.busy_chunk = true;
        } else if (flag == "--kv-page-tokens") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.kv_page_tokens)) {
                fmt::print(stderr, "Error: invalid --kv-page-tokens: {}\n", val);
                return 2;
            }
        } else if (flag == "--ssd-io-threads") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.ssd_io_threads)) {
                fmt::print(stderr, "Error: invalid --ssd-io-threads: {}\n", val);
                return 2;
            }
        } else if (flag == "--prefault-unwired") {
            engine_cfg.prefault_unwired = true;
        } else if (flag == "--no-prefix-cache") {
            engine_cfg.enable_prefix_cache = false;
        } else if (flag == "--no-ring-snapshots") {
            engine_cfg.enable_ring_snapshots = false;
        } else if (flag == "--no-wire") {
            engine_cfg.wire_weights_on_start = false;
        } else if (flag == "--no-cuda-graphs") {
            engine_cfg.enable_cuda_graphs = false;
        } else if (flag == "--no-head-screen") {
            engine_cfg.spec.enable_head_screen = false;
        } else if (flag == "--no-macro-fused") {
            engine_cfg.enable_macro_fused = false;
        } else if (flag == "--strict-rows-exact") {
            engine_cfg.strict_rows_exact = true;
        } else {
            fmt::print(stderr, "Error: unknown argument: {}\n", arg);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (engine_cfg.model_path.empty()) {
        fmt::print(stderr, "Error: --model is required\n");
        print_usage(argv[0]);
        return 2;
    }

    // ------------------------------------------------------------------------------------------------
    // 2. Resolve the bundle (pread of the 4096 B header; no mmap, no CUDA init yet)
    // ------------------------------------------------------------------------------------------------
    const stator::ModelBackend* backend = nullptr;
    stator::BundleInfo info;
    stator::Status st = stator::ModelRegistry::resolve(engine_cfg.model_path, forced_family, &backend, &info);
    if (!st.ok() || backend == nullptr) {
        fmt::print(stderr, "[stator-serve] Failed to resolve model {}: {}\n", engine_cfg.model_path,
                   st.ok() ? std::string("no backend for bundle family") : st.message);
        return 1;
    }
    const std::string family_name(backend->family_name());
    const bool is_inkling2 = (backend->family() == stator::ModelFamily::Inkling2);
    engine_cfg.family = backend->family();

    // ------------------------------------------------------------------------------------------------
    // 3. Apply backend defaults to every field the user did not set
    // ------------------------------------------------------------------------------------------------
    stator::ModelDefaults defaults;
    st = backend->defaults(info, &defaults);
    if (!st.ok()) {
        fmt::print(stderr, "[stator-serve] {} defaults failed: {}\n", family_name, st.message);
        return 1;
    }
    if (!explicit_flags.served_model_name) engine_cfg.served_model_name = defaults.served_model_name;
    if (!explicit_flags.spec)              engine_cfg.spec.mode         = defaults.default_spec;
    if (!explicit_flags.kv_dtype)          engine_cfg.kv_dtype          = defaults.default_kv_dtype;
    if (!explicit_flags.max_model_len)     engine_cfg.max_model_len     = defaults.default_max_model_len;
    if (!explicit_flags.prefill_chunk)     engine_cfg.prefill_chunk     = defaults.default_prefill_chunk;
    if (!explicit_flags.busy_chunk)        engine_cfg.busy_chunk        = defaults.default_busy_chunk;
    if (!explicit_flags.tokenizer_dir) {
        engine_cfg.tokenizer_dir = resolve_tokenizer_dir(engine_cfg.model_path, defaults.tokenizer_dir_candidates);
    }

    // ------------------------------------------------------------------------------------------------
    // 4. Validate against the family (fail fast, listing the supported set)
    // ------------------------------------------------------------------------------------------------
    const auto spec_bit = 1u << static_cast<uint32_t>(engine_cfg.spec.mode);
    if (dflash_requested && !is_inkling2) {
        fmt::print(stderr, "Error: --spec dflash / --dflash-* are not supported for family {} (supported --spec: {})\n",
                   family_name, list_supported(defaults.supported_spec_mask, true));
        return 2;
    }
    if (defaults.supported_spec_mask != 0 && (defaults.supported_spec_mask & spec_bit) == 0) {
        fmt::print(stderr, "Error: --spec {} is not supported for family {} (supported: {})\n",
                   spec_mode_name(engine_cfg.spec.mode), family_name,
                   list_supported(defaults.supported_spec_mask, true));
        return 2;
    }
    const auto kv_bit = 1u << static_cast<uint32_t>(engine_cfg.kv_dtype);
    if (defaults.supported_kv_mask != 0 && (defaults.supported_kv_mask & kv_bit) == 0) {
        fmt::print(stderr, "Error: --kv-dtype {} is not supported for family {} (supported: {})\n",
                   kv_dtype_name(engine_cfg.kv_dtype), family_name,
                   list_supported(defaults.supported_kv_mask, false));
        return 2;
    }
    if (engine_cfg.max_model_len == 0 || engine_cfg.max_model_len > defaults.max_model_len_cap) {
        fmt::print(stderr, "Error: --max-model-len {} must be in 1..{} for family {}\n",
                   engine_cfg.max_model_len, defaults.max_model_len_cap, family_name);
        return 2;
    }
    if (explicit_flags.draft_tier) {
        if (!is_inkling2) {
            fmt::print(stderr, "Error: --draft-tier is not supported for family {} (Inkling2 only)\n", family_name);
            return 2;
        }
        engine_cfg.spec.draft_tier = draft_tier_name == "bf16" ? 0u : (draft_tier_name == "fp8" ? 1u : 2u);
    }

    if (has_pending_spec_k) {
        if (!dflash_requested && pending_spec_k > kMaxDraftK) {
            fmt::print(stderr, "Error: invalid --spec-k (must be 0..{}): {}\n", kMaxDraftK, pending_spec_k);
            return 2;
        }
        engine_cfg.spec.max_draft_k = std::min<uint32_t>(pending_spec_k, kMaxDraftK);
        if (dflash_requested && launch_meta.dflash_k == 0) {
            launch_meta.dflash_k = pending_spec_k;
        }
    }

    // Forward explicit DFlash2 CLI overrides to Inkling2Backend via env; all DFlash2 discovery lives in Inkling2Backend.
    if (dflash_requested) {
        ::setenv("STATOR_DFLASH_MODE", "dflash", 1);
        if (!launch_meta.dflash_model.empty()) {
            ::setenv("STATOR_DFLASH_DIR", launch_meta.dflash_model.c_str(), 1);
        }
        if (launch_meta.dflash_k > 0) {
            std::string ks = std::to_string(launch_meta.dflash_k);
            ::setenv("STATOR_DFLASH_K", ks.c_str(), 1);
        }
        if (!launch_meta.dflash_prec.empty()) {
            ::setenv("STATOR_DFLASH_PREC", launch_meta.dflash_prec.c_str(), 1);
        }
        if (launch_meta.dflash_tree == 1) {
            ::setenv("STATOR_DFLASH_TREE", "1", 1);
        } else if (launch_meta.dflash_tree == 0) {
            ::setenv("STATOR_DFLASH_TREE", "0", 1);
        }
    } else {
        ::unsetenv("STATOR_DFLASH_MODE");
        if (launch_meta.dflash_tree == 0) {
            ::setenv("STATOR_DFLASH_TREE", "0", 1);
        }
    }
    if (engine_cfg.prefault_unwired) {
        ::setenv("STATOR_PREFAULT_UNWIRED", "1", 1);
    }

    // ------------------------------------------------------------------------------------------------
    // 5. Size KV and memory: paged KV pool from backend geometry + GB10 OOM guard
    // ------------------------------------------------------------------------------------------------
    if (engine_cfg.kv_page_tokens == 0u) {
        engine_cfg.kv_page_tokens = stator::kDefaultGlobalPageTokens;
    }
    stator::KVGeometrySpec kv_spec;
    st = backend->kv_geometry_spec(info, engine_cfg, &kv_spec);
    if (!st.ok()) {
        fmt::print(stderr, "[stator-serve] {} KV geometry failed: {}\n", family_name, st.message);
        return 1;
    }
    stator::KVPoolGeometry geom;
    st = stator::KVPoolGeometry::compute(kv_spec, engine_cfg.kv_dtype, engine_cfg.kv_page_tokens, &geom);
    if (!st.ok()) {
        fmt::print(stderr, "[stator-serve] Invalid KV geometry ({} kv_dtype={} page_tokens={}): {}\n",
                   family_name, kv_dtype_name(engine_cfg.kv_dtype), engine_cfg.kv_page_tokens, st.message);
        return 2;
    }
    {
        const uint64_t page_toks = geom.page_tokens;
        const uint64_t min_pages = (static_cast<uint64_t>(engine_cfg.max_model_len) + page_toks - 1ULL) / page_toks;
        const uint64_t min_ram_bytes = geom.ram_bytes_for(engine_cfg.max_model_len);
        if (!explicit_flags.ram_cache_gb && !explicit_flags.kv_budget_gb &&
            engine_cfg.ram_cache_max_bytes < min_ram_bytes) {
            engine_cfg.ram_cache_max_bytes = min_ram_bytes;
            fmt::print(stderr,
                       "[stator-serve] Auto-sized paged KV pool to {:.2f} GiB ({} pages) to fit max_model_len={}\n",
                       static_cast<double>(min_ram_bytes) / kGiB, min_pages, engine_cfg.max_model_len);
        } else if (explicit_flags.ram_cache_gb && engine_cfg.ram_cache_max_bytes < min_ram_bytes) {
            const uint64_t fit_pages = engine_cfg.ram_cache_max_bytes / std::max<uint64_t>(1ULL, geom.page_bytes);
            const uint64_t fit_tokens = fit_pages * page_toks;
            fmt::print(stderr,
                       "[stator-serve] Warning: --ram-cache-gb ({:.2f} GiB) fits at most {} tokens (< max_model_len={}); need >= {:.2f} GiB\n",
                       static_cast<double>(engine_cfg.ram_cache_max_bytes) / kGiB, fit_tokens,
                       engine_cfg.max_model_len, static_cast<double>(min_ram_bytes) / kGiB);
        }
    }

    // Startup wired-memory + per-slot wired state OOM guard (GB10 unified memory safety).
    std::string gpu_desc = "CUDA";
    if (defaults.per_slot_wired_state_bytes > 0 || engine_cfg.wire_weights_on_start) {
        std::unique_ptr<stator::CudaDevice> probe_dev;
        if (stator::CudaDevice::create(&probe_dev).ok() && probe_dev) {
            const auto& caps = probe_dev->caps();
            gpu_desc = fmt::format("{} (sm_{}{})", caps.name, caps.sm_major, caps.sm_minor);
            launch_meta.cuda_toolchain = fmt::format("cuda/sm_{}{}", caps.sm_major, caps.sm_minor);
            const uint64_t wired_weights = engine_cfg.wire_weights_on_start ? info.wired_data_bytes : 0ULL;
            const uint64_t per_slot_wired = defaults.per_slot_wired_state_bytes;
            const uint64_t seqs = static_cast<uint64_t>(engine_cfg.max_num_seqs);
            const bool slot_mul_overflow = (per_slot_wired > 0 && seqs > UINT64_MAX / per_slot_wired);
            const uint64_t slot_state_bytes = slot_mul_overflow ? UINT64_MAX : (seqs * per_slot_wired);
            const uint64_t total_wired = (slot_mul_overflow || wired_weights > UINT64_MAX - slot_state_bytes)
                                             ? UINT64_MAX
                                             : (wired_weights + slot_state_bytes);
            stator::Status budget_st = stator::OomGuard::check_budget(
                total_wired, caps.os_reserve_bytes, "stator-serve startup wired weights + slot state");
            if (!budget_st.ok()) {
                fmt::print(stderr, "[stator-serve] Error: {}\n", budget_st.message);
                return 2;
            }
        }
    }

    // ------------------------------------------------------------------------------------------------
    // 6. Build tokenizer, chat template and engine through the backend
    // ------------------------------------------------------------------------------------------------
    fmt::print(stderr, "[stator-serve] Loading {} tokenizer from {}\n", family_name, engine_cfg.tokenizer_dir);
    std::unique_ptr<stator::Tokenizer> tokenizer;
    st = backend->create_tokenizer(engine_cfg.tokenizer_dir, info, &tokenizer);
    if (!st.ok() || !tokenizer) {
        fmt::print(stderr, "[stator-serve] Tokenizer load failed: {}\n", st.message);
        return 1;
    }
    fmt::print(stderr, "[stator-serve] Tokenizer ready (vocab_real={}, eos={}, pad={})\n",
               tokenizer->vocab_size_real(), tokenizer->eos_token_id(), tokenizer->pad_token_id());

    std::unique_ptr<stator::ChatTemplateRenderer> chat_template;
    st = backend->create_chat_template(*tokenizer, info, &chat_template);
    if (!st.ok() || !chat_template) {
        fmt::print(stderr, "[stator-serve] Chat template creation failed: {}\n", st.message);
        return 1;
    }

    fmt::print(stderr, "[stator-serve] Initializing {} engine from {}\n", family_name, engine_cfg.model_path);
    std::unique_ptr<stator::Engine> engine;
    st = backend->create_engine(engine_cfg, info, &engine);
    if (!st.ok() || !engine) {
        fmt::print(stderr, "[stator-serve] Engine creation failed: {}\n", st.message);
        return 1;
    }

    st = engine->start();
    if (!st.ok()) {
        fmt::print(stderr, "[stator-serve] Engine start failed: {}\n", st.message);
        return 1;
    }

    // ------------------------------------------------------------------------------------------------
    // 7. Start the server
    // ------------------------------------------------------------------------------------------------
    launch_meta.model_family = family_name;
    launch_meta.bundle_format_version = info.format_version;
    launch_meta.build_info = fmt::format("stator v0.1 C++20/CUDA ({})", family_name);

    const stator::Tokenizer& tok_ref = *tokenizer;
    stator::server::ParserFactory parser_factory = [backend, &tok_ref](bool starts_in_reasoning) {
        return backend->create_reasoning_parser(tok_ref, starts_in_reasoning);
    };
    stator::server::OpenAiApiHandler api(*engine, *tokenizer, *chat_template, std::move(parser_factory),
                                         launch_meta);
    stator::server::HttpServer server(
        http_cfg,
        [&api](const stator::server::HttpRequest& req,
               stator::server::SseWriter* writer,
               stator::server::HttpResponse* resp,
               bool* handled_via_writer) {
            api.handle(req, writer, resp, handled_via_writer);
        });
    api.set_active_connections_source([&server]() { return server.active_connections(); });

    st = server.start();
    if (!st.ok()) {
        fmt::print(stderr, "[stator-serve] HTTP server start failed: {}\n", st.message);
        engine->stop();
        return 1;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // ------------------------------------------------------------------------------------------------
    // 8. Log
    // ------------------------------------------------------------------------------------------------
    fmt::print(stderr,
               "[stator-serve] family={} bundle=v{} wired={:.3f} GiB unwired={:.3f} GiB "
               "kv={} x {}h x {}d ({}; {} B/token, {} tok/page) spec={} cuda_graphs={} device={}\n",
               family_name, info.format_version,
               static_cast<double>(info.wired_data_bytes) / kGiB,
               static_cast<double>(info.unwired_data_bytes) / kGiB,
               kv_spec.num_full_layers, kv_spec.num_kv_heads, kv_spec.head_dim,
               kv_dtype_name(engine_cfg.kv_dtype), geom.token_bytes, geom.page_tokens,
               dflash_requested ? "dflash" : spec_mode_name(engine_cfg.spec.mode),
               engine_cfg.enable_cuda_graphs ? "on" : "off",
               gpu_desc);
    fmt::print(stderr, "[stator-serve] Listening on http://{}:{} (model={}, max_model_len={})\n",
               http_cfg.host, server.bound_port(), engine_cfg.served_model_name,
               engine_cfg.max_model_len);

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    fmt::print(stderr, "[stator-serve] Shutting down...\n");
    server.stop();
    engine->stop();
    return 0;
}
