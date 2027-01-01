// src/main_bench.cpp — `stator-bench`: bundle `info`, GB10 `microbench`, KL21 `golden-dump`, end-to-end `speed`.
//
//   stator-bench info        --model <bundle.stator|.dynamo>
//   stator-bench microbench  [--mem-gib 1] [--sizes 1024,2048,4096,8192] [--iters 20] [--json-out f.json]
//   stator-bench golden-dump --model <bundle> --prompts <golden.safetensors> --out <dump.json> [--top-k 20]
//   stator-bench speed       --model <bundle> [--sizes 128,1024,4096] [--gen 128] [--reps 3] [--concurrency 1,4]
//
// The subcommand may also be given as `--mode <name>` (dynamo-bench compatibility). Uses ONLY public
// include/stator/*.hpp: no family headers, no family constants (AGENTS.md §3.3). Prompt tokens for `speed` are
// synthesized from the bundle header's vocabulary size, so any family works.
//
// Exit codes: 0 ok, 2 usage / missing file, 3 invalid bundle, 4 engine create/start failed, 5 request failed,
//             8 unsupported on this build (e.g. `microbench` without the CUDA runtime).

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/model_registry.hpp"
#include "stator/types.hpp"

#include "server/cli_parse.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// The CMake tree defines no STATOR_HAS_CUDA: detect the CUDA runtime / cuBLASLt headers (present on the include
// path only when the CUDA toolkit is linked). Hosts without them still build; `microbench` then reports Unsupported.
#if !defined(STATOR_HAS_CUDA)
#  if defined(__has_include)
#    if __has_include(<cuda_runtime.h>)
#      define STATOR_HAS_CUDA 1
#    endif
#  endif
#endif
#if !defined(STATOR_HAS_CUDA)
#  define STATOR_HAS_CUDA 0
#endif
#if STATOR_HAS_CUDA
#  include <cuda_runtime.h>
#  if defined(__has_include)
#    if __has_include(<cublasLt.h>)
#      include <cublasLt.h>
#      define STATOR_BENCH_HAS_CUBLASLT 1
#    endif
#  endif
#endif
#if !defined(STATOR_BENCH_HAS_CUBLASLT)
#  define STATOR_BENCH_HAS_CUBLASLT 0
#endif

namespace {

using namespace stator;
using Clock = std::chrono::steady_clock;

constexpr uint64_t kGiB = 1ULL << 30;

// -------------------------------------------------------------------------------------------------
// Small helpers
// -------------------------------------------------------------------------------------------------
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

constexpr bool range_within(uint64_t offset, uint64_t bytes, uint64_t limit) noexcept {
    return offset <= limit && bytes <= (limit - offset);
}

const char* family_name(ModelFamily f) {
    switch (f) {
        case ModelFamily::Inkling2:    return "inkling2";
        case ModelFamily::Qwen4:       return "qwen4";
        case ModelFamily::DeepSeekV41: return "deepseek_v41";
        case ModelFamily::MuseGlimmer: return "muse_glimmer";
        case ModelFamily::NemoChonk:   return "nemochonk";
        case ModelFamily::Unknown:     return "unknown";
    }
    return "unknown";
}

const char* bench_tokenizer_kind_name(TokenizerKind k) {
    switch (k) {
        case TokenizerKind::Unknown:              return "unknown";
        case TokenizerKind::InklingTiktokenO200k: return "inkling_tiktoken_o200k";
        case TokenizerKind::Qwen4Tiktoken:        return "qwen4_tiktoken";
        case TokenizerKind::Qwen4HfTokenizerJson: return "qwen4_hf_tokenizer_json";
        case TokenizerKind::DeepSeekV41HfJson:    return "deepseek_v41_hf_json";
        case TokenizerKind::MuseGlimmerHfJson:    return "muse_glimmer_hf_json";
        case TokenizerKind::NemoChonkTekken:      return "nemochonk_tekken";
    }
    return "unknown";
}

KVDtype parse_kv_dtype(const std::string& s) {
    if (s == "bf16") return KVDtype::BF16;
    if (s == "q8" || s == "q8_b32") return KVDtype::Q8_B32;
    if (s == "wht_q8" || s == "wht-q8" || s == "wht_kq8b16_vq8b32") return KVDtype::WHT_KQ8B16_VQ8B32;
    if (s == "wht_q4" || s == "wht-q4" || s == "wht_q8_q4" || s == "wht-q8-q4" || s == "wht128" ||
        s == "wht-128" || s == "wht_kq8b16_vq4b32") {
        return KVDtype::WHT_KQ8B16_VQ4B32;
    }
    if (s == "fp8" || s == "fp8_e4m3") return KVDtype::FP8_E4M3;
    if (s == "fp4" || s == "fp4_e2m1_g16") return KVDtype::FP4_E2M1_G16;
    throw std::invalid_argument("Unknown --kv-dtype: " + s);
}

SpecMode parse_spec_mode(const std::string& s) {
    if (s == "off" || s == "none") return SpecMode::Off;
    if (s == "suffix" || s == "suffix-only") return SpecMode::SuffixOnly;
    if (s == "dspark") return SpecMode::DSpark;
    if (s == "cascade") return SpecMode::Cascade;
    if (s == "mtp" || s == "suffix+mtp") return SpecMode::Mtp;
    if (s == "dflash" || s == "dflash2") return SpecMode::DFlash;
    if (s == "solospec") return SpecMode::SoloSpec;
    throw std::invalid_argument("Unknown --spec: " + s);
}

bool read_bundle_header(const std::string& path, StatorHeader* hdr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.read(reinterpret_cast<char*>(hdr), static_cast<std::streamsize>(sizeof(StatorHeader)));
    return static_cast<bool>(in);
}

// Vocabulary hint for synthetic prompts, read from the bundle header (family-agnostic).
uint32_t vocab_hint(const std::string& path) {
    StatorHeader hdr{};
    if (!read_bundle_header(path, &hdr)) return 32000;
    const uint32_t real = hdr.dims.vocab_size_real;
    const uint32_t padded = hdr.dims.vocab_size_padded;
    const uint32_t v = real != 0 ? real : padded;
    return v > 1024 ? v : 32000;
}

std::vector<int32_t> make_synthetic_prompt(uint32_t n_tokens, uint64_t seed, uint32_t vocab) {
    std::vector<int32_t> ids;
    ids.reserve(n_tokens);
    uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint64_t span = std::max<uint32_t>(vocab, 1024) - 100;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        ids.push_back(static_cast<int32_t>(100 + ((x >> 32) % span)));
    }
    return ids;
}

// Minimal pure-C++20 `.safetensors` reader extracting `ids_0`, `ids_1`, ... (I32) from golden bundles.
std::vector<std::vector<int32_t>> read_golden_prompt_ids(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open golden safetensors: " + path);
    uint64_t hlen = 0;
    in.read(reinterpret_cast<char*>(&hlen), sizeof(hlen));
    if (!in || hlen == 0 || hlen > (64ULL << 20)) {
        throw std::runtime_error("Invalid safetensors header length in " + path);
    }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    in.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (!in) throw std::runtime_error("Truncated safetensors header in " + path);
    const uint64_t base = sizeof(hlen) + hlen;

    std::vector<std::vector<int32_t>> prompts;
    for (uint32_t idx = 0;; ++idx) {
        const std::string key = "\"ids_" + std::to_string(idx) + "\"";
        const size_t kpos = hdr.find(key);
        if (kpos == std::string::npos) break;
        const size_t opos = hdr.find("\"data_offsets\"", kpos);
        const size_t br_open = (opos == std::string::npos) ? std::string::npos : hdr.find('[', opos);
        const size_t comma = (br_open == std::string::npos) ? std::string::npos : hdr.find(',', br_open);
        const size_t br_close = (comma == std::string::npos) ? std::string::npos : hdr.find(']', comma);
        if (br_close == std::string::npos) throw std::runtime_error("Malformed data_offsets for " + key);
        const std::string_view hv(hdr);
        uint64_t               a = 0, b = 0;
        if (!cli::parse_json_u64(hv.substr(br_open + 1, comma - br_open - 1), &a) ||
            !cli::parse_json_u64(hv.substr(comma + 1, br_close - comma - 1), &b)) {
            throw std::runtime_error("Malformed data_offsets for " + key);
        }
        // The upper bound on `b` keeps `base + a` representable as a (signed) stream offset.
        if (b < a || (b - a) > (1ULL << 30) || (b - a) % sizeof(int32_t) != 0 ||
            b > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - base) {
            throw std::runtime_error("Implausible tensor extent for " + key);
        }
        std::vector<int32_t> ids(static_cast<size_t>((b - a) / sizeof(int32_t)));
        in.seekg(static_cast<std::streamoff>(base + a));
        in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(ids.size() * sizeof(int32_t)));
        if (!in) throw std::runtime_error("Truncated tensor payload for " + key);
        prompts.push_back(std::move(ids));
    }
    if (prompts.empty()) throw std::runtime_error("No ids_0.. tensors found in " + path);
    return prompts;
}

void write_text_file(const std::string& path, const std::string& body) {
    if (path.empty()) return;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p);
    if (!out) throw std::runtime_error("Cannot open output path: " + path);
    out << body;
}

// -------------------------------------------------------------------------------------------------
// CLI
// -------------------------------------------------------------------------------------------------
struct BenchCli {
    std::string           mode = "speed";
    EngineConfig          engine_cfg{};
    std::vector<uint32_t> sizes;                 // empty => per-mode default
    std::vector<uint32_t> concurrency = {1};
    uint32_t              gen_tokens = 128;
    uint32_t              reps = 3;
    float                 temperature = 0.0f;
    uint64_t              seed = 42;
    std::string           prompts_path;          // golden safetensors (ids_0..)
    std::vector<int32_t>  prompt_ids;            // --prompt-ids 1,2,3
    uint32_t              top_k = 20;
    std::string           json_out;
    uint64_t              mem_bytes = kGiB;      // microbench copy buffer (--mem-gib)
    uint32_t              iters = 20;            // microbench timed iterations
    bool                  explicit_prefill_chunk = false;
    bool                  explicit_non_dflash_spec = false;
    bool                  dflash_model_flag = false;
    uint32_t              dflash_k_raw = 0;
    std::string           dflash_prec_raw;
};

void print_usage() {
    std::cout
        << "Usage: stator-bench <info|microbench|golden-dump|speed> [options]\n"
        << "  info         --model <bundle>                         header / tensor / slab summary\n"
        << "  microbench   [--mem-gib 1] [--sizes 1024,2048,4096,8192] [--iters 20] [--json-out f]\n"
        << "               GB10 D2D + GEMV bandwidth (cudaMalloc vs cudaMallocManaged), cuBLASLt BF16/FP8 TFLOPS\n"
        << "  golden-dump  --model <bundle> --prompts <golden.safetensors> --out <dump.json> [--top-k 20]\n"
        << "               (or --prompt-ids 1,2,3; aliases: --golden, --json-out)\n"
        << "  speed        --model <bundle> [--sizes 128,1024,4096] [--gen 128] [--reps 3] [--concurrency 1,4]\n"
        << "               [--temp 0] [--seed 42] [--json-out f]\n"
        << "Engine options: --family auto|inkling2|qwen4  --tokenizer-dir <dir>  --ssd-cache-dir <dir>\n"
        << "  --kv-dtype bf16|q8|wht_q8|wht_q4  --spec off|suffix|dspark|cascade|mtp|dflash|solospec  --spec-k <n>\n"
        << "  --dflash-model <path> --dflash-k <1..7> --dflash-prec bf16|nvfp4 --no-dflash-suffix\n"
        << "  --solospec-adapter <dir> --solospec-block <8|16|32> --solospec-tree <1..32> --solospec-carry-k <0..16>\n"
        << "  --solospec-draft-experts <n>\n"
        << "  --prefill-chunk <n> --busy-chunk <n> --max-model-len <n> --max-num-seqs <n> --kv-budget-gb <f>\n"
        << "  --no-wire --prefault-unwired --no-graphs --no-macro-fused --strict-rows-exact --no-prefix-cache\n"
        << "Tensor parallel: --tp <1|2> --tp-rank <0|1> --tp-master <host[:port]|[v6]:port> --tp-port <port>\n"
        << "  --tp-hcas <csv> --tp-loopback   (rank 0 runs the benchmark; rank > 0 follows headless until rank 0 stops)\n"
        << "  (--mode <name> is accepted instead of the positional subcommand)\n";
}

// Strict flag-value parsers (stator::cli): throw std::invalid_argument, which main() reports on stderr with exit code 2.
[[noreturn]] void throw_bad_value(const char* flag, const char* expected, const std::string& v) {
    throw std::invalid_argument(std::string("Invalid ") + flag + " (expected " + expected + "): '" + v + "'");
}

uint32_t parse_u32_or_throw(const std::string& v, const char* flag,
                            uint32_t max_value = std::numeric_limits<uint32_t>::max()) {
    uint32_t out = 0;
    if (!cli::parse_u32(v, &out) || out > max_value) {
        throw_bad_value(flag, ("an integer in 0.." + std::to_string(max_value)).c_str(), v);
    }
    return out;
}

// Comma-separated positive integers (a zero size or concurrency would silently benchmark nothing).
std::vector<uint32_t> parse_positive_list_or_throw(const std::string& v, const char* flag) {
    std::vector<uint32_t> out;
    if (!cli::parse_u32_list(v, &out) || std::find(out.begin(), out.end(), 0u) != out.end()) {
        throw_bad_value(flag, "comma-separated positive integers", v);
    }
    return out;
}

uint64_t parse_gib_or_throw(const std::string& v, const char* flag) {
    uint64_t bytes = 0;
    if (!cli::parse_gib_f64_bytes(v, &bytes)) throw_bad_value(flag, "a finite, non-negative GiB value", v);
    return bytes;
}

uint16_t parse_port_or_throw(const std::string& v, const char* flag) {
    uint16_t port = 0;
    if (!cli::parse_port(v, &port)) throw_bad_value(flag, "1..65535", v);
    return port;
}

BenchCli parse_cli(int argc, char** argv) {
    BenchCli c;
    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
        return argv[++i];
    };
    bool tp_port_set = false;  // a rendezvous port came from --tp-port or --tp-master host:port
    int  i           = 1;
    if (i < argc && argv[i][0] != '-') c.mode = argv[i++];  // positional subcommand
    for (; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            std::exit(0);
        } else if (a == "--mode") {
            c.mode = need(i, "--mode");
        } else if (a == "--model") {
            c.engine_cfg.model_path = need(i, "--model");
        } else if (a == "--family") {
            const std::string f = need(i, "--family");
            if (f == "auto") c.engine_cfg.family = ModelFamily::Unknown;
            else if (f == "inkling2") c.engine_cfg.family = ModelFamily::Inkling2;
            else if (f == "qwen4") c.engine_cfg.family = ModelFamily::Qwen4;
            else if (f == "deepseek_v41" || f == "dsv41") c.engine_cfg.family = ModelFamily::DeepSeekV41;
            else if (f == "muse_glimmer" || f == "muse-glimmer") c.engine_cfg.family = ModelFamily::MuseGlimmer;
            else if (f == "nemochonk" || f == "nemo_chonk" || f == "chonk") c.engine_cfg.family = ModelFamily::NemoChonk;
            else throw std::invalid_argument("Unknown --family: " + f);
        } else if (a == "--engram-path") {
            c.engine_cfg.engram_path = need(i, "--engram-path");
        } else if (a == "--tokenizer-dir") {
            c.engine_cfg.tokenizer_dir = need(i, "--tokenizer-dir");
        } else if (a == "--ssd-cache-dir") {
            c.engine_cfg.ssd_cache_dir = need(i, "--ssd-cache-dir");
        } else if (a == "--kv-dtype") {
            c.engine_cfg.kv_dtype = parse_kv_dtype(need(i, "--kv-dtype"));
        } else if (a == "--spec") {
            const std::string sm = need(i, "--spec");
            c.engine_cfg.spec.mode = parse_spec_mode(sm);
            c.explicit_non_dflash_spec = (c.engine_cfg.spec.mode != SpecMode::DFlash);
        } else if (a == "--spec-k") {
            // Same accepted range as stator-serve; values above the verify width clamp.
            c.engine_cfg.spec.max_draft_k =
                std::min<uint32_t>(parse_u32_or_throw(need(i, "--spec-k"), "--spec-k", 16u), kMaxTokensPerStep - 1u);
        } else if (a == "--dflash-model") {
            c.engine_cfg.spec.dflash_model_path = need(i, "--dflash-model");
            c.dflash_model_flag = true;
            if (!c.explicit_non_dflash_spec && c.engine_cfg.spec.mode == SpecMode::Off) {
                c.engine_cfg.spec.mode = SpecMode::DFlash;
            }
        } else if (a == "--dflash-k") {
            const std::string v  = need(i, "--dflash-k");
            uint32_t          dk = 0;
            if (!cli::parse_u32(v, &dk) || dk == 0u || dk > 16u) throw_bad_value("--dflash-k", "1..16", v);
            c.dflash_k_raw = dk;
            c.engine_cfg.spec.max_draft_k = std::min<uint32_t>(dk, kMaxTokensPerStep - 1u);
        } else if (a == "--dflash-prec") {
            const std::string p = need(i, "--dflash-prec");
            if (p != "bf16" && p != "int8" && p != "mixed" && p != "mixed32" && p != "int4" && p != "int4_g64" &&
                p != "int4_g32" && p != "int4_g32_kp8" && p != "int4_perrow" && p != "nvfp4" && p != "nvfp4_g16") {
                throw std::invalid_argument("Invalid --dflash-prec: " + p);
            }
            c.dflash_prec_raw = p;
            c.engine_cfg.spec.dflash_prec = (p == "nvfp4_g16") ? "nvfp4" : p;
        } else if (a == "--no-dflash-suffix") {
            c.engine_cfg.spec.dflash_suffix_bypass = false;
        } else if (a == "--solospec-adapter") {
            c.engine_cfg.spec.solospec_adapter_path = need(i, "--solospec-adapter");
        } else if (a == "--solospec-block") {
            c.engine_cfg.spec.solospec_block_size = parse_u32_or_throw(need(i, "--solospec-block"), "--solospec-block");
        } else if (a == "--solospec-tree") {
            c.engine_cfg.spec.solospec_tree_nodes = parse_u32_or_throw(need(i, "--solospec-tree"), "--solospec-tree");
        } else if (a == "--solospec-carry-k") {
            c.engine_cfg.spec.solospec_carry_top_k = parse_u32_or_throw(need(i, "--solospec-carry-k"), "--solospec-carry-k");
        } else if (a == "--solospec-draft-experts") {
            c.engine_cfg.spec.solospec_draft_experts = parse_u32_or_throw(need(i, "--solospec-draft-experts"), "--solospec-draft-experts");
        } else if (a == "--prefill-chunk") {
            c.engine_cfg.prefill_chunk = parse_u32_or_throw(need(i, "--prefill-chunk"), "--prefill-chunk");
            c.explicit_prefill_chunk = true;
        } else if (a == "--busy-chunk") {
            c.engine_cfg.busy_chunk = parse_u32_or_throw(need(i, "--busy-chunk"), "--busy-chunk");
        } else if (a == "--max-model-len") {
            c.engine_cfg.max_model_len = parse_u32_or_throw(need(i, "--max-model-len"), "--max-model-len");
        } else if (a == "--max-num-seqs") {
            c.engine_cfg.max_num_seqs = parse_u32_or_throw(need(i, "--max-num-seqs"), "--max-num-seqs");
        } else if (a == "--kv-budget-gb") {
            c.engine_cfg.kv_budget_bytes = parse_gib_or_throw(need(i, "--kv-budget-gb"), "--kv-budget-gb");
        } else if (a == "--no-wire") {
            c.engine_cfg.wire_weights_on_start = false;
        } else if (a == "--prefault-unwired") {
            c.engine_cfg.prefault_unwired = true;
        } else if (a == "--no-graphs") {
            c.engine_cfg.enable_cuda_graphs = false;
        } else if (a == "--no-macro-fused") {
            c.engine_cfg.enable_macro_fused = false;
        } else if (a == "--strict-rows-exact") {
            c.engine_cfg.strict_rows_exact = true;
        } else if (a == "--no-prefix-cache") {
            c.engine_cfg.enable_prefix_cache = false;
        } else if (a == "--tp") {
            const std::string v = need(i, "--tp");
            if (v != "1" && v != "2") throw std::invalid_argument("Invalid --tp (must be 1 or 2): " + v);
            c.engine_cfg.tp_size = v == "2" ? 2u : 1u;
        } else if (a == "--tp-rank") {
            const std::string v = need(i, "--tp-rank");
            if (v != "0" && v != "1") throw std::invalid_argument("Invalid --tp-rank (must be 0 or 1): " + v);
            c.engine_cfg.tp_rank = v == "1" ? 1u : 0u;
        } else if (a == "--tp-master") {
            uint16_t p     = 0;
            bool     has_p = false;
            const std::string v = need(i, "--tp-master");
            if (!cli::split_host_port(v, &c.engine_cfg.tp_master_addr, &p, &has_p)) {
                throw_bad_value("--tp-master", "host[:port] with port 1..65535", v);
            }
            if (has_p) {
                if (tp_port_set && p != c.engine_cfg.tp_master_port) {
                    throw std::invalid_argument("--tp-master port " + std::to_string(p) + " conflicts with --tp-port " +
                                                std::to_string(c.engine_cfg.tp_master_port));
                }
                c.engine_cfg.tp_master_port = p;
                tp_port_set                 = true;
            }
        } else if (a == "--tp-port") {
            const uint16_t p = parse_port_or_throw(need(i, "--tp-port"), "--tp-port");
            if (tp_port_set && p != c.engine_cfg.tp_master_port) {
                throw std::invalid_argument("--tp-port " + std::to_string(p) + " conflicts with the --tp-master port " +
                                            std::to_string(c.engine_cfg.tp_master_port));
            }
            c.engine_cfg.tp_master_port = p;
            tp_port_set                 = true;
        } else if (a == "--tp-hcas") {
            const std::string v = need(i, "--tp-hcas");
            if (v.empty() || v.front() == ',' || v.back() == ',' || v.find(",,") != std::string::npos) {
                throw std::invalid_argument("Invalid --tp-hcas (expected a non-empty comma-separated HCA list): " + v);
            }
            c.engine_cfg.tp_hca_list = v;
        } else if (a == "--tp-loopback") {
            c.engine_cfg.tp_loopback = true;
        } else if (a == "--sizes") {
            c.sizes = parse_positive_list_or_throw(need(i, "--sizes"), "--sizes");
        } else if (a == "--concurrency") {
            c.concurrency = parse_positive_list_or_throw(need(i, "--concurrency"), "--concurrency");
        } else if (a == "--gen") {
            c.gen_tokens = parse_u32_or_throw(need(i, "--gen"), "--gen");
        } else if (a == "--reps") {
            c.reps = parse_u32_or_throw(need(i, "--reps"), "--reps");
        } else if (a == "--temp") {
            const std::string v = need(i, "--temp");
            if (!cli::parse_f32_finite(v, &c.temperature) || c.temperature < 0.0f) {
                throw_bad_value("--temp", "a finite, non-negative number", v);
            }
        } else if (a == "--seed") {
            const std::string v = need(i, "--seed");
            if (!cli::parse_u64(v, &c.seed)) throw_bad_value("--seed", "an unsigned 64-bit integer", v);
        } else if (a == "--prompts" || a == "--golden") {
            c.prompts_path = need(i, a.c_str());
        } else if (a == "--prompt-ids") {
            const std::string v = need(i, "--prompt-ids");
            if (!cli::parse_token_id_list(v, &c.prompt_ids)) {
                throw_bad_value("--prompt-ids", "comma-separated token ids in 0..2147483647", v);
            }
        } else if (a == "--top-k") {
            c.top_k = parse_u32_or_throw(need(i, "--top-k"), "--top-k");
        } else if (a == "--out" || a == "--json-out") {
            c.json_out = need(i, a.c_str());
        } else if (a == "--mem-gib") {
            const std::string v = need(i, "--mem-gib");
            c.mem_bytes = parse_gib_or_throw(v, "--mem-gib");
            // run_microbench budgets 4 buffers of this size: keep that product representable.
            if (c.mem_bytes > std::numeric_limits<uint64_t>::max() / 4) throw_bad_value("--mem-gib", "a smaller GiB value", v);
        } else if (a == "--iters") {
            c.iters = std::max<uint32_t>(
                1, parse_u32_or_throw(need(i, "--iters"), "--iters", uint32_t(std::numeric_limits<int>::max())));
        } else {
            throw std::invalid_argument("Unknown flag: " + a);
        }
    }
    if (c.dflash_model_flag && c.explicit_non_dflash_spec) {
        throw std::invalid_argument("--dflash-model conflicts with an explicit non-dflash --spec mode");
    }
    const EngineConfig& e = c.engine_cfg;
    if (e.tp_rank >= e.tp_size) {
        throw std::invalid_argument("--tp-rank " + std::to_string(e.tp_rank) + " must be < --tp " +
                                    std::to_string(e.tp_size));
    }
    if (e.tp_size > 1u && !e.tp_loopback && e.tp_master_addr.empty()) {
        throw std::invalid_argument("--tp " + std::to_string(e.tp_size) +
                                    " requires --tp-master <host[:port]> (or --tp-loopback)");
    }
    if (e.tp_size > 1u && !e.wire_weights_on_start) {
        throw std::invalid_argument("--no-wire is not supported with --tp " + std::to_string(e.tp_size));
    }
    return c;
}

// -------------------------------------------------------------------------------------------------
// info
// -------------------------------------------------------------------------------------------------
int run_info_mode(const std::string& model_path) {
    std::error_code ec;
    if (model_path.empty() || !std::filesystem::exists(model_path, ec)) {
        std::cerr << "Model file not found: " << model_path << "\n";
        return 2;
    }
    const uint64_t fsize = std::filesystem::file_size(model_path, ec);
    StatorHeader hdr{};
    if (ec || fsize < kHeaderBytes || !read_bundle_header(model_path, &hdr)) {
        std::cerr << "Cannot read a 4096 B bundle header from " << model_path << "\n";
        return 3;
    }
    BundleInfo binfo;
    const Status dec = decode_bundle_header(hdr, &binfo);
    if (!dec.ok()) {
        std::cerr << "Invalid bundle header in " << model_path << ": " << dec.message << "\n";
        return 3;
    }
    if (hdr.total_file_bytes > fsize) {
        std::cerr << "Truncated bundle: header total=" << hdr.total_file_bytes << " actual=" << fsize << "\n";
        return 3;
    }

    const uint64_t num_tensors = hdr.num_tensors;
    const uint64_t table_off = hdr.table_offset;
    const uint64_t table_bytes = hdr.table_bytes;
    const uint64_t data_off = hdr.data_offset;
    if (table_bytes != num_tensors * kTensorDescBytes || table_off < kHeaderBytes ||
        !range_within(table_off, table_bytes, data_off)) {
        std::cerr << "Invalid tensor table geometry\n";
        return 3;
    }
    std::vector<StatorTensorDesc> descs(static_cast<size_t>(num_tensors));
    {
        std::ifstream in(model_path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(table_off));
        in.read(reinterpret_cast<char*>(descs.data()), static_cast<std::streamsize>(table_bytes));
        if (!in) {
            std::cerr << "Failed reading the tensor descriptor table\n";
            return 3;
        }
    }

    const bool is_v2 = binfo.format_version >= kFormatVersionV2;
    uint64_t n_wired = 0, n_unwired = 0, n_mtp = 0, wired_payload = 0, unwired_payload = 0, aligned_ok = 0;
    for (const StatorTensorDesc& d : descs) {
        const uint32_t flags = is_v2 ? d.tensor_flags : 0u;
        const bool unwired = (flags & kTensorUnwired) != 0;
        const uint64_t slab_bytes = unwired ? binfo.unwired_data_bytes : binfo.wired_data_bytes;
        const uint64_t off = d.data_offset;
        const uint64_t len = d.byte_length;
        const uint64_t aux_off = d.aux_offset;
        const uint64_t aux_len = d.aux_bytes;
        const bool bad_name = ::strnlen(d.name, kNameMax) == kNameMax;
        if (bad_name || (len > 0 && ((off % kTensorAlign) != 0 || !range_within(off, len, slab_bytes))) ||
            (aux_len > 0 && ((is_v2 && (aux_off % kTensorAlign) != 0) || !range_within(aux_off, aux_len, slab_bytes)))) {
            std::cerr << "Invalid tensor offset/bounds: " << (bad_name ? "<unterminated name>" : d.name) << "\n";
            return 3;
        }
        ++aligned_ok;
        (unwired ? n_unwired : n_wired)++;
        (unwired ? unwired_payload : wired_payload) += len + aux_len;
        if ((flags & kTensorMtpModule) != 0) ++n_mtp;
    }
    if (!range_within(binfo.wired_data_offset, binfo.wired_data_bytes, fsize) ||
        (binfo.unwired_data_bytes > 0 && !range_within(binfo.unwired_data_offset, binfo.unwired_data_bytes, fsize))) {
        std::cerr << "Slab extends past the end of the file\n";
        return 3;
    }

    std::string json;
    if (hdr.json_meta_bytes > 0 && hdr.json_meta_bytes <= (4ULL << 20) &&
        range_within(hdr.json_meta_offset, hdr.json_meta_bytes, fsize)) {
        std::ifstream in(model_path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(hdr.json_meta_offset));
        json.resize(static_cast<size_t>(hdr.json_meta_bytes));
        in.read(json.data(), static_cast<std::streamsize>(json.size()));
        if (!in) json.clear();
    }

    char fp[65] = {};
    for (size_t i = 0; i < 32; ++i) std::snprintf(fp + i * 2, 3, "%02x", hdr.model_fp_blake3[i]);
    const StatorModelDims& d = hdr.dims;
    std::cout << "STATOR INFO PASS\n"
              << "  file:           " << model_path << " (" << (static_cast<double>(fsize) / 1e9) << " GB)\n"
              << "  magic:          " << (binfo.is_stator_magic ? "STATOR01" : "DYNAMO01") << "  format: v"
              << binfo.format_version << "\n"
              << "  family:         " << family_name(binfo.family) << "  tokenizer: "
              << bench_tokenizer_kind_name(binfo.tokenizer_kind) << "\n"
              << "  weight_tier:    " << static_cast<unsigned>(hdr.weight_tier)
              << "  draft_tier: " << static_cast<unsigned>(hdr.draft_tier) << "  flags: 0x" << std::hex
              << hdr.flags << std::dec << "\n"
              << "  model_fp:       " << fp << "\n"
              << "  tensors:        " << aligned_ok << " / " << num_tensors << " aligned (" << n_wired << " wired, "
              << n_unwired << " unwired, " << n_mtp << " mtp)\n"
              << "  wired_bytes:    " << binfo.wired_data_bytes << " (payload " << wired_payload << ")\n"
              << "  unwired_bytes:  " << binfo.unwired_data_bytes << " (payload " << unwired_payload << ")\n"
              << "  json_meta:      " << hdr.json_meta_bytes << " B\n"
              << "  dims:           vocab=" << d.vocab_size_real << "/" << d.vocab_size_padded
              << " hidden=" << d.hidden_size << " layers=" << d.num_layers << " heads=" << d.num_q_heads << "/"
              << d.num_kv_heads << " head_dim=" << d.head_dim << " experts=" << d.num_experts << " top_k="
              << d.top_k_experts << "\n";
    if (!json.empty()) std::cout << "  json:           " << json.substr(0, 240) << (json.size() > 240 ? "..." : "") << "\n";
    return 0;
}

// -------------------------------------------------------------------------------------------------
// microbench (GB10 roofline: LPDDR5X bandwidth + cuBLASLt tensor-core throughput)
// -------------------------------------------------------------------------------------------------
#if STATOR_HAS_CUDA

struct MicroRow {
    std::string name;
    std::string unit;
    double      value = 0.0;
    std::string note;
};

// Average milliseconds per call of `f` (returns false on failure), measured with CUDA events on `s`.
template <class F>
bool time_ms(cudaStream_t s, int warmup, int iters, F&& f, double* out_ms) {
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) return false;
    bool ok = true;
    for (int i = 0; i < warmup && ok; ++i) ok = f();
    (void)cudaStreamSynchronize(s);
    (void)cudaEventRecord(e0, s);
    for (int i = 0; i < iters && ok; ++i) ok = f();
    (void)cudaEventRecord(e1, s);
    (void)cudaEventSynchronize(e1);
    float ms = 0.0f;
    const bool timed = cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    if (!ok || !timed) return false;
    *out_ms = static_cast<double>(ms) / static_cast<double>(iters);
    return true;
}

#  if STATOR_BENCH_HAS_CUBLASLT
struct LtPlan {
    cublasLtMatmulDesc_t       op   = nullptr;
    cublasLtMatrixLayout_t     a    = nullptr;
    cublasLtMatrixLayout_t     b    = nullptr;
    cublasLtMatrixLayout_t     c    = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    LtPlan() = default;
    LtPlan(const LtPlan&) = delete;
    LtPlan& operator=(const LtPlan&) = delete;
    ~LtPlan() {
        if (pref != nullptr) (void)cublasLtMatmulPreferenceDestroy(pref);
        if (c != nullptr) (void)cublasLtMatrixLayoutDestroy(c);
        if (b != nullptr) (void)cublasLtMatrixLayoutDestroy(b);
        if (a != nullptr) (void)cublasLtMatrixLayoutDestroy(a);
        if (op != nullptr) (void)cublasLtMatmulDescDestroy(op);
    }
};

// D[m x n] (BF16) = A^T[m x k] * B[k x n]; A/B element type `in_t` (BF16 or FP8 E4M3), FP32 accumulate.
// TN layout, as cuBLASLt requires for FP8.
bool lt_gemm_time(cublasLtHandle_t h, cudaStream_t s, cudaDataType in_t, uint64_t m, uint64_t n, uint64_t k,
                  const void* A, const void* B, void* C, void* ws, size_t ws_bytes, int warmup, int iters,
                  double* out_ms, std::string* err) {
    LtPlan p;
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        *err = "cublasLtMatmulDescCreate failed";
        return false;
    }
    const cublasOperation_t ta = CUBLAS_OP_T;
    const cublasOperation_t tb = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS) {
        *err = "cublasLtMatmulDescSetAttribute failed";
        return false;
    }
    if (cublasLtMatrixLayoutCreate(&p.a, in_t, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.b, in_t, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, m, n, m) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&p.pref) != CUBLAS_STATUS_SUCCESS) {
        *err = "cublasLt layout/preference creation failed";
        return false;
    }
    if (cublasLtMatmulPreferenceSetAttribute(p.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                             sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) {
        *err = "cublasLtMatmulPreferenceSetAttribute failed";
        return false;
    }
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.c, p.pref, 1, &heur, &returned);
    if (hs != CUBLAS_STATUS_SUCCESS || returned < 1) {
        *err = "no cuBLASLt algorithm for this type/shape on this device (status " + std::to_string(static_cast<int>(hs)) + ")";
        return false;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto call = [&]() {
        return cublasLtMatmul(h, p.op, &alpha, A, p.a, B, p.b, &beta, C, p.c, C, p.c, &heur.algo, ws, ws_bytes, s) ==
               CUBLAS_STATUS_SUCCESS;
    };
    if (!time_ms(s, warmup, iters, call, out_ms)) {
        *err = "cublasLtMatmul launch failed";
        return false;
    }
    return true;
}
#  endif  // STATOR_BENCH_HAS_CUBLASLT

int run_microbench(const BenchCli& cli) {
    std::unique_ptr<CudaDevice> dev;
    Status st = CudaDevice::create(&dev, 0);
    if (!st.ok()) {
        std::cerr << "microbench: no usable CUDA device: " << st.message << "\n";
        return 4;
    }
    std::unique_ptr<CudaStream> stream;
    if (!(st = CudaStream::create(*dev, &stream)).ok()) {
        std::cerr << "microbench: " << st.message << "\n";
        return 4;
    }
    auto cu = static_cast<cudaStream_t>(stream->raw_stream());
    const DeviceCapabilities& caps = dev->caps();
    std::cout << "MICROBENCH device=" << caps.name << " sm=" << caps.sm_major << "." << caps.sm_minor
              << " sms=" << caps.sm_count << " mem=" << (static_cast<double>(caps.total_memory_bytes) / double(kGiB))
              << " GiB integrated=" << caps.integrated << " managed=" << caps.managed_memory
              << " earlyoom=" << caps.earlyoom_active << "\n";

    std::vector<MicroRow> rows;
    auto emit = [&](const std::string& name, double value, const std::string& unit, const std::string& note = "") {
        std::cout << std::fixed << std::setprecision(2) << "  " << std::left << std::setw(34) << name << std::right
                  << std::setw(12) << value << " " << unit << (note.empty() ? "" : "  (" + note + ")") << "\n";
        rows.push_back({name, unit, value, note});
    };

    // ---- 1. D2D copy bandwidth: cudaMalloc vs cudaMallocManaged ----
    const uint64_t copy_bytes = std::max<uint64_t>(1ULL << 20, cli.mem_bytes);
    {
        const Status budget = OomGuard::check_budget(copy_bytes * 4, OomGuard::recommended_os_reserve_bytes(), "microbench copy buffers");
        if (!budget.ok()) {
            std::cerr << "microbench: " << budget.message << "\n";
            return 4;
        }
    }
    for (const bool managed : {false, true}) {
        CudaBuffer src, dst;
        const Status a = managed ? dev->alloc_managed(copy_bytes, 256, &src) : dev->alloc_device(copy_bytes, 256, &src);
        const Status b = managed ? dev->alloc_managed(copy_bytes, 256, &dst) : dev->alloc_device(copy_bytes, 256, &dst);
        const char* kind = managed ? "cudaMallocManaged" : "cudaMalloc";
        if (!a.ok() || !b.ok()) {
            emit(std::string("d2d_copy_GBps ") + kind, 0.0, "GB/s", "alloc failed: " + (a.ok() ? b.message : a.message));
            continue;
        }
        (void)stream->memset_async(src.view(), 0x3C, copy_bytes);
        (void)stream->memset_async(dst.view(), 0x00, copy_bytes);
        (void)stream->synchronize();
        double ms = 0.0;
        const bool ok = time_ms(cu, 3, static_cast<int>(cli.iters),
                                [&]() { return stream->copy_d2d_async(dst.view(), src.view(), copy_bytes).ok(); }, &ms);
        if (ok && ms > 0.0) {
            emit(std::string("d2d_copy_GBps ") + kind, (2.0 * static_cast<double>(copy_bytes)) / (ms * 1e6), "GB/s",
                 "read+write");
        } else {
            emit(std::string("d2d_copy_GBps ") + kind, 0.0, "GB/s", "timing failed");
        }
    }

    // ---- 2/3. cuBLASLt: GEMV bandwidth (N=1), BF16 + FP8 square GEMM TFLOPS ----
#  if STATOR_BENCH_HAS_CUBLASLT
    auto* lt = static_cast<cublasLtHandle_t>(dev->cublaslt_handle());
    if (lt == nullptr) {
        emit("cublasLt", 0.0, "n/a", "handle unavailable");
    } else {
        constexpr size_t kWsBytes = 32ULL << 20;
        CudaBuffer ws;
        if (!dev->alloc_device(kWsBytes, 256, &ws).ok()) {
            std::cerr << "microbench: workspace allocation failed\n";
            return 4;
        }
        std::string err;
        // GEMV: y[m] = W[m x k] x[k], W in BF16 => streams 2*m*k bytes once.
        const uint64_t gm = 16384;
        const uint64_t gk = std::max<uint64_t>(1024, (copy_bytes / 2 / gm) & ~uint64_t{15});
        for (const bool managed : {false, true}) {
            CudaBuffer w, x, y;
            const char* kind = managed ? "cudaMallocManaged" : "cudaMalloc";
            const uint64_t w_bytes = gm * gk * 2;
            const bool alloc_ok = (managed ? dev->alloc_managed(w_bytes, 256, &w) : dev->alloc_device(w_bytes, 256, &w)).ok() &&
                                  dev->alloc_device(gk * 2, 256, &x).ok() && dev->alloc_device(gm * 2, 256, &y).ok();
            if (!alloc_ok) {
                emit(std::string("gemv_bf16_GBps ") + kind, 0.0, "GB/s", "alloc failed");
                continue;
            }
            (void)stream->memset_async(w.view(), 0x3C, w_bytes);
            (void)stream->memset_async(x.view(), 0x3C, gk * 2);
            (void)stream->synchronize();
            double ms = 0.0;
            err.clear();
            if (lt_gemm_time(lt, cu, CUDA_R_16BF, gm, 1, gk, w.view().dev_ptr(), x.view().dev_ptr(), y.view().dev_ptr(),
                             ws.view().dev_ptr(), kWsBytes, 3, static_cast<int>(cli.iters), &ms, &err) && ms > 0.0) {
                emit(std::string("gemv_bf16_GBps ") + kind, static_cast<double>(w_bytes) / (ms * 1e6), "GB/s",
                     "m=" + std::to_string(gm) + " k=" + std::to_string(gk));
            } else {
                emit(std::string("gemv_bf16_GBps ") + kind, 0.0, "GB/s", err);
            }
        }

        const std::vector<uint32_t> sweep = cli.sizes.empty() ? std::vector<uint32_t>{1024, 2048, 4096, 8192} : cli.sizes;
        struct Prec { const char* name; cudaDataType t; uint64_t elem; };
        const Prec precs[] = {{"bf16", CUDA_R_16BF, 2}, {"fp8_e4m3", CUDA_R_8F_E4M3, 1}};
        for (const Prec& pr : precs) {
            for (const uint32_t sz : sweep) {
                const uint64_t d = (static_cast<uint64_t>(sz) + 15) & ~uint64_t{15};  // FP8 needs multiples of 16
                const uint64_t ab_bytes = d * d * pr.elem;
                const uint64_t c_bytes = d * d * 2;
                // Huge d wraps the 64-bit byte counts above and would slip past the guard; 2^24 is already >= 256 TiB.
                if (d > (1ULL << 24) ||
                    !OomGuard::check_budget(2 * ab_bytes + c_bytes, OomGuard::recommended_os_reserve_bytes(), "microbench gemm").ok()) {
                    emit(std::string("gemm_") + pr.name + "_TFLOPS n=" + std::to_string(d), 0.0, "TFLOPS", "skipped (OOM guard)");
                    continue;
                }
                CudaBuffer A, B, C;
                if (!dev->alloc_device(ab_bytes, 256, &A).ok() || !dev->alloc_device(ab_bytes, 256, &B).ok() ||
                    !dev->alloc_device(c_bytes, 256, &C).ok()) {
                    emit(std::string("gemm_") + pr.name + "_TFLOPS n=" + std::to_string(d), 0.0, "TFLOPS", "alloc failed");
                    continue;
                }
                (void)stream->memset_async(A.view(), 0x3C, ab_bytes);
                (void)stream->memset_async(B.view(), 0x3C, ab_bytes);
                (void)stream->synchronize();
                double ms = 0.0;
                err.clear();
                if (lt_gemm_time(lt, cu, pr.t, d, d, d, A.view().dev_ptr(), B.view().dev_ptr(), C.view().dev_ptr(),
                                 ws.view().dev_ptr(), kWsBytes, 3,
                                 static_cast<int>(cli.iters), &ms, &err) && ms > 0.0) {
                    const double flops = 2.0 * double(d) * double(d) * double(d);
                    emit(std::string("gemm_") + pr.name + "_TFLOPS n=" + std::to_string(d), flops / (ms * 1e9), "TFLOPS");
                } else {
                    emit(std::string("gemm_") + pr.name + "_TFLOPS n=" + std::to_string(d), 0.0, "TFLOPS", err);
                }
            }
        }
    }
#  else
    emit("cublasLt", 0.0, "n/a", "built without <cublasLt.h>: GEMV / GEMM sweeps skipped");
#  endif

    if (!cli.json_out.empty()) {
        std::ostringstream js;
        js << "{\n  \"mode\": \"microbench\",\n  \"device\": \"" << json_escape(caps.name) << "\",\n  \"results\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            js << "    {\"name\":\"" << json_escape(rows[i].name) << "\",\"value\":" << rows[i].value << ",\"unit\":\""
               << rows[i].unit << "\",\"note\":\"" << json_escape(rows[i].note) << "\"}" << (i + 1 < rows.size() ? "," : "")
               << "\n";
        }
        js << "  ]\n}\n";
        write_text_file(cli.json_out, js.str());
    }
    return 0;
}

#else  // !STATOR_HAS_CUDA

int run_microbench(const BenchCli&) {
    std::cerr << "microbench: Unsupported — this stator-bench was built without the CUDA runtime "
                 "(<cuda_runtime.h> not found). Rebuild on a CUDA host (DGX Spark / GB10).\n";
    return 8;
}

#endif  // STATOR_HAS_CUDA

// -------------------------------------------------------------------------------------------------
// Engine-driven modes: speed + golden-dump
// -------------------------------------------------------------------------------------------------
struct RunOutcome {
    RequestMetrics       metrics{};
    double               ttft_ms = 0.0;
    double               total_ms = 0.0;
    double               prefill_tok_s = 0.0;
    double               decode_tok_s = 0.0;
    uint32_t             generated_tokens = 0;
    std::vector<int32_t> token_ids;
    FinishReason         finish = FinishReason::None;
    std::string          error;
};

RunOutcome run_sync_request(Engine& engine, uint64_t req_id, std::vector<int32_t> prompt_tokens,
                            const SamplingParams& sampling,
                            std::shared_ptr<std::atomic<bool>> cancel_flag = nullptr) {
    GenerationRequest req;
    req.request_id = req_id;
    req.prompt_tokens = std::move(prompt_tokens);
    req.sampling = sampling;
    req.stream = true;
    req.cancel_flag = std::move(cancel_flag);

    auto done_promise = std::make_shared<std::promise<RunOutcome>>();
    auto done_future = done_promise->get_future();
    const auto t_start = Clock::now();

    struct Shared {
        std::mutex            mu;
        std::vector<int32_t>  tokens;
        double                ttft_ms = -1.0;
        bool                  completed = false;
    };
    auto sh = std::make_shared<Shared>();

    const Status st = engine.submit(std::move(req), [t_start, sh, done_promise](const TokenStreamEvent& ev) {
        std::lock_guard<std::mutex> lk(sh->mu);
        if (!ev.token_ids.empty()) {
            if (sh->ttft_ms < 0.0) sh->ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            sh->tokens.insert(sh->tokens.end(), ev.token_ids.begin(), ev.token_ids.end());
        }
        if (ev.finish_reason != FinishReason::None && !sh->completed) {
            sh->completed = true;
            RunOutcome out;
            out.metrics = ev.metrics;
            out.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            out.ttft_ms = sh->ttft_ms >= 0.0 ? sh->ttft_ms : out.total_ms;
            out.token_ids = sh->tokens;
            out.generated_tokens = std::max<uint32_t>(ev.metrics.completion_tokens, static_cast<uint32_t>(sh->tokens.size()));
            const double p_ms = ev.metrics.prompt_ms > 0.0 ? ev.metrics.prompt_ms : out.ttft_ms;
            const double d_ms = ev.metrics.decode_ms > 0.0 ? ev.metrics.decode_ms : std::max(0.0, out.total_ms - out.ttft_ms);
            const uint32_t new_prompt = ev.metrics.prompt_tokens > ev.metrics.cached_tokens
                                            ? ev.metrics.prompt_tokens - ev.metrics.cached_tokens
                                            : 0u;
            out.prefill_tok_s = (p_ms > 0.0 && new_prompt > 0) ? 1000.0 * new_prompt / p_ms : 0.0;
            out.decode_tok_s = (d_ms > 0.0 && out.generated_tokens > 1)
                                   ? 1000.0 * static_cast<double>(out.generated_tokens - 1) / d_ms
                                   : (out.total_ms > 0.0 && out.generated_tokens > 0 ? 1000.0 * out.generated_tokens / out.total_ms : 0.0);
            out.finish = ev.finish_reason;
            out.error = ev.error_message;
            done_promise->set_value(std::move(out));
        }
    });
    if (!st.ok()) {
        RunOutcome fail;
        fail.finish = FinishReason::Error;
        fail.error = st.message;
        return fail;
    }
    return done_future.get();
}

struct SpecTelemetry {
    double avg_draft_k = 0.0;
    double avg_accept = 0.0;
    double effective_tok_per_step = 1.0;
};

SpecTelemetry spec_telemetry(uint64_t proposed, uint64_t accepted, uint64_t steps) {
    SpecTelemetry t;
    if (steps > 0) {
        t.avg_draft_k = double(proposed) / double(steps);
        t.avg_accept = double(accepted) / double(steps);
        t.effective_tok_per_step = double(accepted + steps) / double(steps);
    }
    return t;
}

int run_speed_sweep(Engine& engine, const BenchCli& cli, uint32_t vocab) {
    SamplingParams sp;
    sp.temperature = cli.temperature;
    sp.seed = cli.seed;
    sp.has_seed = true;
    sp.max_tokens = cli.gen_tokens;
    sp.min_tokens = cli.gen_tokens;
    sp.ignore_eos = true;

    const std::vector<uint32_t> sizes = cli.sizes.empty() ? std::vector<uint32_t>{128, 1024, 4096} : cli.sizes;
    std::ostringstream runs_json, sum_json, conc_json;
    bool first_run = true, first_sum = true, first_conc = true;
    uint64_t req_id = 1;

    const bool run_single = std::find(cli.concurrency.begin(), cli.concurrency.end(), 1u) != cli.concurrency.end();
    if (run_single) {
        for (const uint32_t sz : sizes) {
            if (sz >= cli.engine_cfg.max_model_len) continue;
            double burst_ttft = 0, burst_prefill = 0, burst_decode = 0, s_ttft = 0, s_prefill = 0, s_decode = 0;
            uint32_t s_cnt = 0;
            uint64_t tot_prop = 0, tot_acc = 0, tot_steps = 0;
            for (uint32_t rep = 0; rep <= cli.reps; ++rep) {  // rep 0 = warmup; rep 1 = burst; rep >= 2 = sustained
                const RunOutcome r = run_sync_request(engine, req_id, make_synthetic_prompt(sz, cli.seed + req_id * 101ULL, vocab), sp);
                ++req_id;
                if (r.finish == FinishReason::Error) {
                    std::cerr << "Speed request failed (size=" << sz << "): " << r.error << "\n";
                    return 5;
                }
                const SpecTelemetry t = spec_telemetry(r.metrics.spec_proposed, r.metrics.spec_accepted, r.metrics.spec_steps);
                const char* regime = rep <= 1 ? "burst" : "sustained";
                std::cout << "size=" << sz << " rep=" << rep << (rep == 0 ? " (warmup)" : "") << " [" << regime << "]"
                          << " ttft=" << std::fixed << std::setprecision(2) << r.ttft_ms << "ms"
                          << " prefill=" << std::setprecision(1) << r.prefill_tok_s << "tok/s"
                          << " decode=" << r.decode_tok_s << "tok/s"
                          << " spec_acc=" << r.metrics.spec_accepted << "/" << r.metrics.spec_proposed
                          << " effective_tok_per_step=" << std::setprecision(2) << t.effective_tok_per_step << "\n";
                if (rep == 0) continue;
                if (rep == 1) {
                    burst_ttft = r.ttft_ms; burst_prefill = r.prefill_tok_s; burst_decode = r.decode_tok_s;
                } else {
                    s_ttft += r.ttft_ms; s_prefill += r.prefill_tok_s; s_decode += r.decode_tok_s; ++s_cnt;
                }
                tot_prop += r.metrics.spec_proposed; tot_acc += r.metrics.spec_accepted; tot_steps += r.metrics.spec_steps;
                runs_json << (first_run ? "" : ",\n") << "    {\"prompt_tokens\":" << sz << ",\"concurrency\":1,\"rep\":" << rep
                          << ",\"regime\":\"" << regime << "\",\"ttft_ms\":" << r.ttft_ms << ",\"prefill_tok_s\":"
                          << r.prefill_tok_s << ",\"decode_tok_s\":" << r.decode_tok_s << ",\"generated_tokens\":"
                          << r.generated_tokens << ",\"spec_proposed\":" << r.metrics.spec_proposed << ",\"spec_accepted\":"
                          << r.metrics.spec_accepted << ",\"spec_steps\":" << r.metrics.spec_steps << "}";
                first_run = false;
            }
            const double sus_ttft = s_cnt ? s_ttft / s_cnt : burst_ttft;
            const double sus_prefill = s_cnt ? s_prefill / s_cnt : burst_prefill;
            const double sus_decode = s_cnt ? s_decode / s_cnt : burst_decode;
            const SpecTelemetry agg = spec_telemetry(tot_prop, tot_acc, tot_steps);
            std::cout << "SUMMARY size=" << sz << " burst_ttft=" << std::fixed << std::setprecision(2) << burst_ttft
                      << "ms sustained_ttft=" << sus_ttft << "ms burst_prefill=" << std::setprecision(1) << burst_prefill
                      << "tok/s sustained_prefill=" << sus_prefill << "tok/s burst_decode=" << burst_decode
                      << "tok/s sustained_decode=" << sus_decode << "tok/s effective_tok_per_step=" << std::setprecision(2)
                      << agg.effective_tok_per_step << "\n";
            sum_json << (first_sum ? "" : ",\n") << "    {\"prompt_tokens\":" << sz << ",\"burst_ttft_ms\":" << burst_ttft
                     << ",\"sustained_ttft_ms\":" << sus_ttft << ",\"burst_prefill_tok_s\":" << burst_prefill
                     << ",\"sustained_prefill_tok_s\":" << sus_prefill << ",\"burst_decode_tok_s\":" << burst_decode
                     << ",\"sustained_decode_tok_s\":" << sus_decode << ",\"effective_tok_per_step\":"
                     << agg.effective_tok_per_step << "}";
            first_sum = false;
        }
    }

    for (const uint32_t conc : cli.concurrency) {
        if (conc <= 1) continue;
        for (const uint32_t sz : sizes) {
            if (sz >= cli.engine_cfg.max_model_len) continue;
            for (uint32_t rep = 1; rep <= cli.reps; ++rep) {
                auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
                std::vector<std::future<RunOutcome>> futs;
                futs.reserve(conc);
                const auto t0 = Clock::now();
                for (uint32_t s = 0; s < conc; ++s) {
                    const uint64_t rid = req_id++;
                    futs.push_back(std::async(std::launch::async, [&engine, rid, sp, sz, vocab, seed = cli.seed, cancel_flag]() {
                        RunOutcome r = run_sync_request(
                            engine, rid, make_synthetic_prompt(sz, seed + rid * 131ULL, vocab), sp, cancel_flag);
                        if (r.finish == FinishReason::Error) {
                            cancel_flag->store(true, std::memory_order_relaxed);
                        }
                        return r;
                    }));
                }
                double sum_ttft = 0, max_ttft = 0, sum_stream = 0;
                uint64_t gen_total = 0;
                bool any_error = false;
                std::string first_error;
                for (auto& f : futs) {
                    const RunOutcome r = f.get();
                    if (r.finish == FinishReason::Error) {
                        cancel_flag->store(true, std::memory_order_relaxed);
                        if (!any_error) {
                            any_error = true;
                            first_error = r.error;
                        }
                        continue;
                    }
                    if (!any_error) {
                        sum_ttft += r.ttft_ms;
                        max_ttft = std::max(max_ttft, r.ttft_ms);
                        sum_stream += r.decode_tok_s;
                        gen_total += r.generated_tokens;
                    }
                }
                if (any_error) {
                    std::cerr << "Concurrent speed request failed (conc=" << conc << " size=" << sz << "): "
                              << first_error << "\n";
                    return 5;
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                const double agg_tok_s = wall_ms > 0.0 ? 1000.0 * double(gen_total) / wall_ms : 0.0;
                std::cout << "concurrency=" << conc << " size=" << sz << " rep=" << rep << " mean_ttft=" << std::fixed
                          << std::setprecision(2) << sum_ttft / conc << "ms max_ttft=" << max_ttft
                          << "ms stream_decode=" << std::setprecision(1) << sum_stream / conc << "tok/s agg_decode="
                          << agg_tok_s << "tok/s\n";
                conc_json << (first_conc ? "" : ",\n") << "    {\"concurrency\":" << conc << ",\"prompt_tokens\":" << sz
                          << ",\"rep\":" << rep << ",\"wall_ms\":" << wall_ms << ",\"mean_ttft_ms\":" << sum_ttft / conc
                          << ",\"max_ttft_ms\":" << max_ttft << ",\"mean_stream_decode_tok_s\":" << sum_stream / conc
                          << ",\"agg_decode_tok_s\":" << agg_tok_s << ",\"total_generated_tokens\":" << gen_total << "}";
                first_conc = false;
            }
        }
    }

    std::ostringstream json;
    json << "{\n  \"mode\": \"speed\",\n  \"runs\": [\n" << runs_json.str() << "\n  ],\n  \"burst_vs_sustained\": [\n"
         << sum_json.str() << "\n  ],\n  \"concurrency_runs\": [\n" << conc_json.str() << "\n  ]\n}\n";
    write_text_file(cli.json_out, json.str());
    return 0;
}

// Output shape consumed by tools/eval/verify_golden.py:
//   {"golden": ..., "prompts": [{"name":"prompt_i","row_offset":1,"eval_ms":..,"rows":[{"<token_id>":<logprob>,...}|null,...]}]}
int run_golden_dump(Engine& engine, const BenchCli& cli) {
    std::vector<std::vector<int32_t>> prompts;
    if (!cli.prompts_path.empty()) {
        prompts = read_golden_prompt_ids(cli.prompts_path);
    } else if (!cli.prompt_ids.empty()) {
        prompts.push_back(cli.prompt_ids);
    } else {
        std::cerr << "golden-dump needs --prompts <golden.safetensors> or --prompt-ids 1,2,3\n";
        return 2;
    }

    std::ostringstream json;
    json << std::setprecision(9);
    json << "{\n  \"golden\": \"" << json_escape(cli.prompts_path) << "\",\n  \"prompts\": [\n";
    for (size_t i = 0; i < prompts.size(); ++i) {
        PromptLogprobsResult res;
        const Status st = engine.eval_prompt_logprobs(prompts[i], cli.top_k, &res);
        if (!st.ok()) {
            std::cerr << "eval_prompt_logprobs failed on prompt " << i << ": " << st.message << "\n";
            return 5;
        }
        std::cout << "prompt_" << i << " tokens=" << res.prompt_token_ids.size() << " eval_ms=" << std::fixed
                  << std::setprecision(2) << res.eval_ms << "\n";
        if (i > 0) json << ",\n";
        json << "    {\"name\":\"prompt_" << i << "\",\"row_offset\":1,\"eval_ms\":" << res.eval_ms << ",\"rows\":[\n";
        for (size_t r = 0; r < res.rows.size(); ++r) {
            if (r > 0) json << ",\n";
            if (res.rows[r].empty()) {
                json << "      null";
                continue;
            }
            json << "      {";
            for (size_t k = 0; k < res.rows[r].size(); ++k) {
                if (k > 0) json << ",";
                const float lp = res.rows[r][k].logprob;
                json << "\"" << res.rows[r][k].token_id << "\":" << (std::isfinite(lp) ? lp : -1e30f);
            }
            json << "}";
        }
        json << "\n    ]}";
    }
    json << "\n  ]\n}\n";
    write_text_file(cli.json_out, json.str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        BenchCli cli = parse_cli(argc, argv);

        if (cli.mode == "microbench") return run_microbench(cli);
        if (cli.mode != "info" && cli.mode != "speed" && cli.mode != "golden-dump") {
            std::cerr << "Unknown subcommand: " << cli.mode << "\n";
            print_usage();
            return 2;
        }
        if (cli.engine_cfg.model_path.empty()) {
            std::cerr << "--model is required for " << cli.mode << "\n";
            return 2;
        }
        if (cli.mode == "info") return run_info_mode(cli.engine_cfg.model_path);

        {
            const ModelBackend* backend = nullptr;
            BundleInfo          binfo;
            if (ModelRegistry::resolve(cli.engine_cfg.model_path, cli.engine_cfg.family, &backend, &binfo).ok() &&
                backend != nullptr) {
                if (!cli.explicit_prefill_chunk) {
                    ModelDefaults defaults;
                    if (backend->defaults(binfo, &defaults).ok()) {
                        cli.engine_cfg.prefill_chunk = defaults.default_prefill_chunk;
                    }
                }
                if (cli.engine_cfg.spec.mode == SpecMode::DFlash) {
                    if (backend->family() == ModelFamily::Inkling2) {
                        // Preserve Inkling2 DFlash2 mapping (SpecMode::Cascade + STATOR_DFLASH_* env).
                        cli.engine_cfg.spec.mode = SpecMode::Cascade;
                        ::setenv("STATOR_DFLASH_MODE", "dflash", 1);
                        if (!cli.engine_cfg.spec.dflash_model_path.empty()) {
                            ::setenv("STATOR_DFLASH_DIR", cli.engine_cfg.spec.dflash_model_path.c_str(), 1);
                        }
                        if (cli.dflash_k_raw > 0u) {
                            const std::string ks = std::to_string(cli.dflash_k_raw);
                            ::setenv("STATOR_DFLASH_K", ks.c_str(), 1);
                        }
                        if (!cli.dflash_prec_raw.empty()) {
                            ::setenv("STATOR_DFLASH_PREC", cli.dflash_prec_raw.c_str(), 1);
                        }
                    } else if (backend->family() == ModelFamily::Qwen4) {
                        if (!cli.dflash_prec_raw.empty() && cli.engine_cfg.spec.dflash_prec != "bf16" &&
                            cli.engine_cfg.spec.dflash_prec != "nvfp4") {
                            std::cerr << "Invalid --dflash-prec for qwen4 (expected bf16|nvfp4): "
                                      << cli.dflash_prec_raw << "\n";
                            return 2;
                        }
                    }
                }
            }
        }

        // Context must hold the largest synthetic prompt plus the generated tokens.
        if (cli.mode == "speed") {
            const std::vector<uint32_t> sz = cli.sizes.empty() ? std::vector<uint32_t>{128, 1024, 4096} : cli.sizes;
            const uint32_t max_sz = *std::max_element(sz.begin(), sz.end());
            const uint64_t needed = ((uint64_t{max_sz} + cli.gen_tokens + 255u) / 256u) * 256u + 256u;
            if (needed > std::numeric_limits<uint32_t>::max()) {
                std::cerr << "--sizes " << max_sz << " + --gen " << cli.gen_tokens << " exceeds the 32-bit context limit\n";
                return 2;
            }
            cli.engine_cfg.max_model_len = std::max(cli.engine_cfg.max_model_len, static_cast<uint32_t>(needed));
            for (const uint32_t c : cli.concurrency) cli.engine_cfg.max_num_seqs = std::max(cli.engine_cfg.max_num_seqs, c);
        }

        std::unique_ptr<Engine> engine;
        const Status c_st = Engine::create(cli.engine_cfg, &engine);
        if (!c_st.ok() || !engine) {
            std::cerr << "Engine::create failed: " << c_st.message << "\n";
            return 4;
        }
        const Status s_st = engine->start();
        if (!s_st.ok()) {
            std::cerr << "Engine::start failed: " << s_st.message << "\n";
            return 4;
        }

        if (cli.engine_cfg.tp_size > 1u && cli.engine_cfg.tp_rank > 0u) {
            // TP rank > 0 issues no requests: it follows rank 0's lockstep step commands until rank 0 stops the group.
            std::cerr << "stator-bench: TP rank " << cli.engine_cfg.tp_rank << "/" << cli.engine_cfg.tp_size
                      << " following rank 0 (headless)\n";
            while (engine->is_ready()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            engine->stop();
            return 0;
        }

        int rc = 0;
        if (cli.mode == "speed") {
            rc = run_speed_sweep(*engine, cli, vocab_hint(cli.engine_cfg.model_path));
        } else {
            rc = run_golden_dump(*engine, cli);
        }
        engine->stop();
        return rc;
    } catch (const std::exception& ex) {
        std::cerr << "stator-bench error: " << ex.what() << "\n";
        return 2;
    }
}
