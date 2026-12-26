// tests/common/test_registry.cpp — ModelRegistry: explicit-switch `find`, `peek_bundle` on synthetic STATOR01 /
// DYNAMO01 v1 / v2 headers and HF directories (`config.json` model_type), `resolve()` forced-family mismatch
// rejection, the Inkling2 stub (Unsupported), the Qwen4 backend identity / KV geometry spec, and overflow-safe
// JSON-metadata bounds (including a deterministic-seed property sweep against a 128-bit reference predicate).
//
// CPU-only: no CUDA device is touched, so this test never needs `SKIP_RETURN_CODE 77`.

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "stator/types.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace stator;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

StatorHeader make_header(const char (&magic)[8], uint32_t format_version, ModelFamily family, TokenizerKind tok,
                         uint64_t json_bytes) {
    StatorHeader h{};
    std::memcpy(h.magic, magic, sizeof(h.magic));
    h.format_version   = format_version;
    h.header_size      = static_cast<uint32_t>(kHeaderBytes);
    h.tensor_desc_size = static_cast<uint32_t>(kTensorDescBytes);
    h.num_tensors      = 0;
    h.table_offset     = kHeaderBytes;
    h.table_bytes      = 0;
    h.json_meta_offset = json_bytes > 0 ? kHeaderBytes : 0;
    h.json_meta_bytes  = json_bytes;
    h.data_offset      = 16384;
    h.data_bytes       = 16384;
    h.total_file_bytes = 32768;
    if (format_version == kFormatVersionV2) {
        h.model_family   = static_cast<uint16_t>(family);
        h.tokenizer_kind = static_cast<uint8_t>(tok);
    } else {
        h.model_family = 0xBEEF; // v1: reserved_u16, must be ignored
    }
    return h;
}

// Write `file_bytes` (zero padded) containing `h` at offset 0 and `json` at `json_at` (when it fits).
void write_file(const fs::path& p, const StatorHeader& h, const std::string& json, uint64_t json_at,
                uint64_t file_bytes) {
    std::vector<char> bytes(static_cast<size_t>(file_bytes), 0);
    const size_t n = std::min<size_t>(sizeof(h), bytes.size());
    std::memcpy(bytes.data(), &h, n);
    if (!json.empty() && json_at <= bytes.size() && json.size() <= bytes.size() - json_at) {
        std::memcpy(bytes.data() + json_at, json.data(), json.size());
    }
    std::ofstream out(p, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void write_bundle(const fs::path& p, const StatorHeader& h, const std::string& json) {
    write_file(p, h, json, h.json_meta_offset, h.total_file_bytes);
}

void write_text(const fs::path& p, const std::string& s) {
    std::ofstream out(p, std::ios::binary);
    out << s;
}

// Independent 128-bit reference for the JSON-metadata bounds rule used by peek_bundle.
bool json_meta_ok_reference(uint64_t off, uint64_t bytes, uint64_t data_offset, uint64_t file_bytes) {
    if (bytes == 0) return true;
    if (bytes > 64ULL * 1024 * 1024) return false;
    if (off < kHeaderBytes) return false;
    const unsigned __int128 end = static_cast<unsigned __int128>(off) + bytes;
    return end <= data_offset && end <= file_bytes;
}

uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

} // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / ("stator_test_registry_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    // ---- find(): explicit switch, singletons, identities ----
    {
        const ModelBackend* ink = ModelRegistry::find(ModelFamily::Inkling2);
        const ModelBackend* qw  = ModelRegistry::find(ModelFamily::Qwen4);
        const ModelBackend* nc  = ModelRegistry::find(ModelFamily::NemoChonk);
        CHECK(ink != nullptr);
        CHECK(qw != nullptr);
        CHECK(nc != nullptr && nc->family() == ModelFamily::NemoChonk && nc->family_name() == "nemochonk");
        CHECK(ModelRegistry::find(ModelFamily::Unknown) == nullptr);
        CHECK(ModelRegistry::find(static_cast<ModelFamily>(99)) == nullptr);
        CHECK(ink == ModelRegistry::find(ModelFamily::Inkling2));
        CHECK(qw == ModelRegistry::find(ModelFamily::Qwen4));
        if (ink) {
            // Inkling2 is a stub in this lane: identity is real, every capability is Unsupported.
            CHECK(ink->family() == ModelFamily::Inkling2);
            CHECK(ink->family_name() == "inkling2");
            BundleInfo bi;
            bi.family = ModelFamily::Inkling2;
            KVGeometrySpec s{};
            const Status kv = ink->kv_geometry_spec(bi, EngineConfig{}, &s);
            CHECK(!kv.ok() && kv.code == ErrorCode::Unsupported);
            ModelDefaults d;
            const Status ds = ink->defaults(bi, &d);
            CHECK(!ds.ok() && ds.code == ErrorCode::Unsupported);
            std::unique_ptr<Engine> eng;
            const Status es = ink->create_engine(EngineConfig{}, bi, &eng);
            CHECK(!es.ok() && es.code == ErrorCode::Unsupported && eng == nullptr);
            std::unique_ptr<Tokenizer> tok;
            const Status ts = ink->create_tokenizer("/nonexistent", bi, &tok);
            CHECK(!ts.ok() && ts.code == ErrorCode::Unsupported && tok == nullptr);
            CHECK(!ink->defaults(bi, nullptr).ok());
        }
        if (qw) {
            CHECK(qw->family() == ModelFamily::Qwen4);
            CHECK(qw->family_name() == "qwen4");
            BundleInfo bi;
            bi.family = ModelFamily::Qwen4;
            KVGeometrySpec s{};
            CHECK(qw->kv_geometry_spec(bi, EngineConfig{}, &s).ok());
            CHECK(s.num_full_layers == 10 && s.num_kv_heads == 2 && s.head_dim == 256);
            CHECK(s.index_key_dim == 128 && s.index_compress_ratio == 4);
            ModelDefaults d;
            CHECK(qw->defaults(bi, &d).ok());
            CHECK(d.served_model_name == "qwen4-35b-a3b");
            CHECK(d.default_spec == SpecMode::Off);
            CHECK(d.default_kv_dtype == KVDtype::BF16);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::Off))) != 0);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::SuffixOnly))) != 0);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::Mtp))) != 0);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::DSpark))) == 0);
            CHECK((d.supported_kv_mask & (1u << static_cast<uint32_t>(KVDtype::BF16))) != 0);
            CHECK((d.supported_kv_mask & (1u << static_cast<uint32_t>(KVDtype::WHT_KQ8B16_VQ4B32))) == 0);
            CHECK(d.default_max_model_len == 65536u && d.max_model_len_cap == 1048576u);
            CHECK(d.per_slot_wired_state_bytes == 135ULL * 1024ULL * 1024ULL);
            EngineConfig mtp_cfg{};
            mtp_cfg.spec.mode = SpecMode::Mtp;
            CHECK(qw->kv_geometry_spec(bi, mtp_cfg, &s).ok());
            CHECK(s.num_full_layers == 11); // +1 full layer for mtp.layers.0
            BundleInfo wrong;
            wrong.family = ModelFamily::Inkling2;
            CHECK(!qw->kv_geometry_spec(wrong, EngineConfig{}, &s).ok());
            // A bundle that is not a Qwen4 v2 bundle must be rejected before any CUDA work.
            std::unique_ptr<Engine> eng;
            const Status st = qw->create_engine(EngineConfig{}, bi, &eng);
            CHECK(!st.ok() && st.code == ErrorCode::Unsupported);
            CHECK(eng == nullptr);
        }
    }

    // ---- peek_bundle(): DYNAMO01 v1 (always Inkling2; bytes 18..19 ignored) ----
    const fs::path v1 = tmp / "v1.dynamo";
    write_bundle(v1, make_header(kDynamoMagic, kFormatVersionV1, ModelFamily::Unknown, TokenizerKind::Unknown, 0), "");
    {
        BundleInfo info;
        const Status st = ModelRegistry::peek_bundle(v1.string(), &info);
        CHECK(st.ok());
        CHECK(info.family == ModelFamily::Inkling2);
        CHECK(info.format_version == kFormatVersionV1);
        CHECK(!info.is_stator_magic);
        CHECK(info.tokenizer_kind == TokenizerKind::InklingTiktokenO200k);
        CHECK(info.unwired_data_bytes == 0);
        CHECK(info.path == v1.string());
    }

    // ---- peek_bundle(): DYNAMO01 v2 and STATOR01 v2 Qwen4 with JSON metadata ----
    const std::string json = R"({"schema":"stator.bundle/v2","family":"qwen4","family_config_version":1})";
    const fs::path v2d = tmp / "v2.dynamo";
    const fs::path v2s = tmp / "v2.stator";
    write_bundle(v2d, make_header(kDynamoMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken,
                                  json.size()), json);
    write_bundle(v2s, make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken,
                                  json.size()), json);
    for (const fs::path& p : {v2d, v2s}) {
        BundleInfo info;
        const Status st = ModelRegistry::peek_bundle(p.string(), &info);
        CHECK(st.ok());
        CHECK(info.family == ModelFamily::Qwen4);
        CHECK(info.format_version == kFormatVersionV2);
        CHECK(info.tokenizer_kind == TokenizerKind::Qwen4Tiktoken);
        CHECK(info.json_meta == json);
        CHECK(info.is_stator_magic == (p == v2s));
    }

    // ---- peek_bundle(): bad magic / truncated / missing / corrupted JSON-meta bounds ----
    {
        StatorHeader bad = make_header(kDynamoMagic, kFormatVersionV1, ModelFamily::Unknown, TokenizerKind::Unknown, 0);
        bad.magic[0] = 'X';
        const fs::path badp = tmp / "bad.dynamo";
        write_bundle(badp, bad, "");
        BundleInfo info;
        CHECK(!ModelRegistry::peek_bundle(badp.string(), &info).ok());

        const fs::path shortp = tmp / "short.dynamo";
        write_text(shortp, "DYNAMO01");
        CHECK(!ModelRegistry::peek_bundle(shortp.string(), &info).ok());
        CHECK(!ModelRegistry::peek_bundle((tmp / "missing.dynamo").string(), &info).ok());
        CHECK(!ModelRegistry::peek_bundle(v2s.string(), nullptr).ok());

        // offset + bytes wraps uint64_t to a small value below the file size: must be rejected, not accepted.
        StatorHeader wrap = make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        wrap.json_meta_offset = std::numeric_limits<uint64_t>::max() - 16ULL;
        const fs::path wrapp = tmp / "wrap_json.stator";
        write_file(wrapp, wrap, "", 0, wrap.total_file_bytes);
        const Status wrap_st = ModelRegistry::peek_bundle(wrapp.string(), &info);
        CHECK(!wrap_st.ok() && wrap_st.code == ErrorCode::FormatError);

        // JSON metadata before the header end must fail.
        StatorHeader pre_hdr = make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        pre_hdr.json_meta_offset = 128;
        const fs::path pre_p = tmp / "pre_json.stator";
        write_bundle(pre_p, pre_hdr, std::string(64, ' '));
        const Status pre_st = ModelRegistry::peek_bundle(pre_p.string(), &info);
        CHECK(!pre_st.ok() && pre_st.code == ErrorCode::FormatError);

        // JSON metadata overlapping the wired slab (data_offset) must fail.
        StatorHeader overlap = make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        overlap.json_meta_offset = overlap.data_offset - 32;
        const fs::path ov_p = tmp / "overlap_json.stator";
        write_bundle(ov_p, overlap, std::string(64, ' '));
        const Status ov_st = ModelRegistry::peek_bundle(ov_p.string(), &info);
        CHECK(!ov_st.ok() && ov_st.code == ErrorCode::FormatError);

        // JSON metadata larger than the 64 MiB cap must fail even when the header ranges look self-consistent.
        StatorHeader huge = make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken,
                                        64ULL * 1024 * 1024 + 1);
        huge.data_offset = huge.json_meta_offset + huge.json_meta_bytes + 4096;
        huge.total_file_bytes = huge.data_offset + 16384;
        const fs::path huge_p = tmp / "huge_json.stator";
        write_file(huge_p, huge, "", 0, 32768); // actual file is tiny
        const Status huge_st = ModelRegistry::peek_bundle(huge_p.string(), &info);
        CHECK(!huge_st.ok() && huge_st.code == ErrorCode::FormatError);

        // File truncated inside the JSON range (header claims more bytes than exist on disk).
        StatorHeader trunc = make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        const fs::path trunc_p = tmp / "trunc_json.stator";
        write_file(trunc_p, trunc, "", 0, kHeaderBytes + 16);
        const Status trunc_st = ModelRegistry::peek_bundle(trunc_p.string(), &info);
        CHECK(!trunc_st.ok() && trunc_st.code == ErrorCode::FormatError);

        // Boundary: JSON range ending exactly at data_offset is valid.
        StatorHeader edge = make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        edge.json_meta_offset = edge.data_offset - 64;
        const fs::path edge_p = tmp / "edge_json.stator";
        write_bundle(edge_p, edge, std::string(64, ' '));
        CHECK(ModelRegistry::peek_bundle(edge_p.string(), &info).ok());
    }

    // ---- property sweep: peek_bundle accepts iff the 128-bit reference predicate holds; never crashes ----
    {
        uint64_t rng = 0x5EED0123456789ABULL; // deterministic seed
        const uint64_t interesting[] = {0, 1, 63, 64, 4095, 4096, 4097, 16384 - 64, 16384 - 1, 16384, 16385, 32767,
                                        32768, 32769, 1ULL << 31, 1ULL << 32, (1ULL << 63) - 1, 1ULL << 63,
                                        std::numeric_limits<uint64_t>::max() - 1, std::numeric_limits<uint64_t>::max()};
        const size_t n_int = sizeof(interesting) / sizeof(interesting[0]);
        const fs::path pp = tmp / "prop.stator";
        uint32_t checked = 0, accepted = 0;
        for (uint32_t i = 0; i < 400; ++i) {
            StatorHeader h = make_header(kStatorMagic, kFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 0);
            const uint64_t off = (xorshift64(&rng) % 3 == 0) ? xorshift64(&rng) : interesting[xorshift64(&rng) % n_int];
            const uint64_t len = (xorshift64(&rng) % 3 == 0) ? xorshift64(&rng) % 100000 : interesting[xorshift64(&rng) % n_int];
            h.json_meta_offset = off;
            h.json_meta_bytes  = len;
            // File is always the nominal 32768 B; JSON text is placed only when the range is legitimately inside it.
            const std::string text(static_cast<size_t>(len <= 16384 ? len : 0), ' ');
            write_file(pp, h, text, off, 32768);
            BundleInfo info;
            const Status st = ModelRegistry::peek_bundle(pp.string(), &info);
            const bool expect = json_meta_ok_reference(off, len, h.data_offset, 32768);
            if (st.ok() != expect) {
                std::fprintf(stderr, "property mismatch: off=%llu len=%llu expect_ok=%d got_ok=%d\n",
                             static_cast<unsigned long long>(off), static_cast<unsigned long long>(len), int(expect),
                             int(st.ok()));
            }
            CHECK(st.ok() == expect);
            if (expect && len > 0) CHECK(info.json_meta.size() == len);
            ++checked;
            accepted += st.ok() ? 1u : 0u;
        }
        CHECK(checked == 400);
        CHECK(accepted > 0 && accepted < checked); // both branches exercised
    }

    // ---- peek_bundle(): directory config.json model_type ----
    {
        const fs::path dir = tmp / "hf_inkling";
        fs::create_directories(dir);
        write_text(dir / "config.json", "{\n  \"architectures\": [\"Inkling2Loop\"],\n  \"model_type\": \"inkling2_loop\"\n}\n");
        BundleInfo info;
        CHECK(ModelRegistry::peek_bundle(dir.string(), &info).ok());
        CHECK(info.family == ModelFamily::Inkling2);
        CHECK(info.tokenizer_kind == TokenizerKind::InklingTiktokenO200k);

        const fs::path other = tmp / "hf_other";
        fs::create_directories(other);
        write_text(other / "config.json", R"({"model_type": "llama"})");
        const Status os = ModelRegistry::peek_bundle(other.string(), &info);
        CHECK(!os.ok() && os.code == ErrorCode::Unsupported);

        const fs::path empty = tmp / "hf_empty";
        fs::create_directories(empty);
        CHECK(!ModelRegistry::peek_bundle(empty.string(), &info).ok());

        const fs::path notype = tmp / "hf_notype";
        fs::create_directories(notype);
        write_text(notype / "config.json", R"({"architectures": []})");
        const Status ns = ModelRegistry::peek_bundle(notype.string(), &info);
        CHECK(!ns.ok() && ns.code == ErrorCode::FormatError);
    }

    // ---- resolve(): auto, matching force, mismatch rejection, Inkling2 resolves to the stub ----
    {
        const ModelBackend* be = nullptr;
        BundleInfo info;
        CHECK(ModelRegistry::resolve(v1.string(), ModelFamily::Unknown, &be, &info).ok());
        CHECK(be == ModelRegistry::find(ModelFamily::Inkling2));
        CHECK(ModelRegistry::resolve(v1.string(), ModelFamily::Inkling2, &be, &info).ok());

        be = nullptr;
        const Status mm = ModelRegistry::resolve(v1.string(), ModelFamily::Qwen4, &be, &info);
        CHECK(!mm.ok() && mm.code == ErrorCode::InvalidArgument);
        CHECK(be == nullptr);

        for (const fs::path& p : {v2d, v2s}) {
            CHECK(ModelRegistry::resolve(p.string(), ModelFamily::Unknown, &be, &info).ok());
            CHECK(be == ModelRegistry::find(ModelFamily::Qwen4));
            CHECK(info.family == ModelFamily::Qwen4);
            be = nullptr;
            const Status mm2 = ModelRegistry::resolve(p.string(), ModelFamily::Inkling2, &be, &info);
            CHECK(!mm2.ok() && mm2.code == ErrorCode::InvalidArgument);
            CHECK(be == nullptr);
        }
        CHECK(!ModelRegistry::resolve(v1.string(), ModelFamily::Unknown, nullptr, &info).ok());
        CHECK(!ModelRegistry::resolve(v1.string(), ModelFamily::Unknown, &be, nullptr).ok());
    }

    // ---- Engine::create shim: resolves, then the Inkling2 stub reports Unsupported ----
    {
        EngineConfig cfg;
        cfg.model_path = v1.string();
        std::unique_ptr<Engine> eng;
        const Status st = Engine::create(cfg, &eng);
        CHECK(!st.ok() && st.code == ErrorCode::Unsupported && eng == nullptr);
        cfg.model_path = (tmp / "missing.stator").string();
        CHECK(!Engine::create(cfg, &eng).ok());
        CHECK(!Engine::create(cfg, nullptr).ok());
    }

    // ---- Qwen4Backend::create_tokenizer fallback (tiktoken <-> HF tokenizer.json / tokenizer-compat) ----
    {
        const ModelBackend* qbe = ModelRegistry::find(ModelFamily::Qwen4);
        CHECK(qbe != nullptr);
        if (qbe != nullptr) {
            BundleInfo qinfo{};
            qinfo.family = ModelFamily::Qwen4;
            qinfo.format_version = kFormatVersionV2;
            qinfo.json_meta =
                R"({"family":"qwen4","family_config_version":1,"dims":{)"
                R"("hidden_size":128,"vocab_size":532,"num_hidden_layers":1,"layer_types":["full_attention"],)"
                R"("hc_count":4,"hc_lowrank":16,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,)"
                R"("linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
                R"("num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,)"
                R"("indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":8,"indexer_compress_ratio":4,"indexer_kv_heads":1,)"
                R"("rms_norm_eps":1e-6,"output_gate_type":"sigmoid",)"
                R"("rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":10000000,"mrope_section":[11,11,10]},)"
                R"("eos_token_id":256,"bos_token_id":256}})";

            const fs::path tk_dir = tmp / "qwen4_tk_only";
            const fs::path hf_root = tmp / "qwen4_hf_root";
            const fs::path hf_compat = tmp / "qwen4_hf_compat";
            const fs::path hf_subdir = hf_compat / "tokenizer-compat";
            const fs::path empty_dir = tmp / "qwen4_tok_empty";
            const fs::path bad_hf = tmp / "qwen4_tok_bad_hf";
            for (const fs::path& d : {tk_dir, hf_root, hf_subdir, empty_dir, bad_hf}) fs::create_directories(d);

            // Base64 table for 256 byte tokens + <|endoftext|> / <|im_end|>
            const char* b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            auto b64_byte = [&](int v) {
                const uint32_t b0 = static_cast<uint8_t>(v);
                std::string s(4, '=');
                s[0] = b64[(b0 >> 2) & 0x3Fu];
                s[1] = b64[((b0 & 0x3u) << 4)];
                return s;
            };
            {
                std::ofstream f(tk_dir / "tiktoken.model");
                for (int i = 0; i < 256; ++i) f << b64_byte(i) << ' ' << i << '\n';
                write_text(tk_dir / "tokenizer_config.json",
                           R"({"added_tokens_decoder":{)"
                           R"("256":{"content":"<|endoftext|>","special":true},)"
                           R"("257":{"content":"<|im_start|>","special":true},)"
                           R"("258":{"content":"<|im_end|>","special":true},)"
                           R"("259":{"content":"<think>","special":true},)"
                           R"("260":{"content":"</think>","special":true},)"
                           R"("261":{"content":"<tool_call>","special":true},)"
                           R"("262":{"content":"</tool_call>","special":true}}})");
            }
            auto write_min_hf = [&](const fs::path& dir) {
                // GPT-2 bytes_to_unicode printable ASCII 33..126 -> themselves; encode just printable + minimal rest
                std::string vocab = "{";
                int cs = 256;
                for (int b = 0; b < 256; ++b) {
                    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
                    const int cp = direct ? b : cs++;
                    std::string u8;
                    if (cp < 0x80) {
                        if (cp == '"' || cp == '\\') u8.push_back('\\');
                        u8.push_back(static_cast<char>(cp));
                    } else {
                        u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    if (b > 0) vocab += ",";
                    vocab += "\"" + u8 + "\":" + std::to_string(b);
                }
                vocab += "}";
                write_text(dir / "tokenizer.json",
                           R"({"model":{"type":"BPE","vocab":)" + vocab +
                               R"(,"merges":[]},"added_tokens":[)"
                               R"({"id":256,"content":"<|endoftext|>","special":true},)"
                               R"({"id":257,"content":"<|im_start|>","special":true},)"
                               R"({"id":258,"content":"<|im_end|>","special":true},)"
                               R"({"id":259,"content":"<think>","special":true},)"
                               R"({"id":260,"content":"</think>","special":true},)"
                               R"({"id":261,"content":"<tool_call>","special":true},)"
                               R"({"id":262,"content":"</tool_call>","special":true}]})");
                write_text(dir / "tokenizer_config.json",
                           R"({"added_tokens_decoder":{)"
                           R"("256":{"content":"<|endoftext|>","special":true},)"
                           R"("257":{"content":"<|im_start|>","special":true},)"
                           R"("258":{"content":"<|im_end|>","special":true},)"
                           R"("259":{"content":"<think>","special":true},)"
                           R"("260":{"content":"</think>","special":true},)"
                           R"("261":{"content":"<tool_call>","special":true},)"
                           R"("262":{"content":"</tool_call>","special":true}}})");
            };
            write_min_hf(hf_root);
            write_min_hf(hf_subdir);
            write_text(bad_hf / "tokenizer.json", "{not valid json");

            uint64_t rng = 0x51A705ULL;
            auto next_u64 = [&]() {
                rng += 0x9E3779B97F4A7C15ULL;
                uint64_t z = rng;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            for (int trial = 0; trial < 24; ++trial) {
                qinfo.tokenizer_kind = (next_u64() & 1u) ? TokenizerKind::Qwen4Tiktoken
                                                         : TokenizerKind::Qwen4HfTokenizerJson;
                std::unique_ptr<Tokenizer> tok;
                const uint32_t kind_pick = static_cast<uint32_t>(next_u64() % 5u);
                if (kind_pick == 0) {
                    CHECK(qbe->create_tokenizer(tk_dir.string(), qinfo, &tok).ok() && tok != nullptr);
                    if (tok) CHECK(tok->kind() == stator::tokenizer_kind_name(TokenizerKind::Qwen4Tiktoken));
                } else if (kind_pick == 1) {
                    CHECK(qbe->create_tokenizer(hf_root.string(), qinfo, &tok).ok() && tok != nullptr);
                    if (tok) CHECK(tok->kind() == stator::tokenizer_kind_name(TokenizerKind::Qwen4HfTokenizerJson));
                } else if (kind_pick == 2) {
                    CHECK(qbe->create_tokenizer(hf_compat.string(), qinfo, &tok).ok() && tok != nullptr);
                    if (tok) CHECK(tok->kind() == stator::tokenizer_kind_name(TokenizerKind::Qwen4HfTokenizerJson));
                } else if (kind_pick == 3) {
                    const Status es = qbe->create_tokenizer(empty_dir.string(), qinfo, &tok);
                    CHECK(!es.ok() && es.code == ErrorCode::IoError && tok == nullptr);
                } else {
                    const Status bs = qbe->create_tokenizer(bad_hf.string(), qinfo, &tok);
                    CHECK(!bs.ok() && bs.code == ErrorCode::FormatError && tok == nullptr);
                }
            }
        }
    }

    fs::remove_all(tmp, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_registry: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("test_registry: all checks passed\n");
    return 0;
}
