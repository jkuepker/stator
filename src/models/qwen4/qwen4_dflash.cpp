// src/models/qwen4/qwen4_dflash.cpp — Qwen4 DFlash2 drafter runtime: config + safetensors loader (pread, no mmap), optional
// NVFP4 weight quantisation, per-slot KV rings, ingest / block-body (single-device CUDA graph) / candidate selection and the
// suffix bypass. Host-only translation unit: every device operation goes through `kernels/qw4_dflash_kernels.hpp`.
//
// Kernel-contract assumptions (the kernels worker's header is authoritative; the semantics below mirror the proven DFlash2
// kernels of the reference runtime):
//   * qw4_df_rmsnorm_exact(x, norm, out, ..., add_residual = true, res_inout): res_inout += x (BF16 round), out =
//     rmsnorm(res_inout) * norm. x == out aliasing (add_residual = false) is element-row-local and allowed.
//   * qw4_df_dyn_conv_exact(x, kp_out, base, out, ...): `kp_out` is the [rows, 2*Kc*G] kernel projection of the PRE-conv
//     normed input; side 0 = pre-conv on that input, side 1 = post-conv on the sub-layer output (same kp_out).
//   * qw4_df_qk_norm_rope_ring_write_exact: input row layout [qd | kvd | kvd] when write_q, else [kvd | kvd] (ingest).
//     d_params != nullptr && use_anchor_offset: position of row r = d_params->anchor_pos + r; otherwise pos0 + r.
//     The ring is [ring_cap, num_kv_heads, head_dim] BF16 per (layer, k|v); position p lives at slot p % ring_cap.
//   * qw4_df_gqa_attn_exact reads the split-KV count from d_params->split_kv (host heuristic below); `partial_f32` is
//     sized for 16 splits x q_heads x 16 rows x (head_dim + 2) floats.
//   * qw4_df_candidate_selector_exact writes the FIXED-stride packed block [int32 nk | int32 ids[16] | f32 probs[16]].
//   * DFlashStepParamsDev: anchor_pos / anchor_tok of the block, causal_start = anchor_pos (first block position),
//     block_len = rows of the block, kv_len_before = committed context rows at propose time, split_kv = attention splits.

#include "qwen4_dflash.hpp"

#include "format/json_meta.hpp"
#include "qwen4_weights.hpp"
#include "kernels/qw4_dflash_kernels.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

namespace stator::qwen4 {

namespace {

Status err(ErrorCode c, std::string m) { return Status::Err(c, "qwen4 dflash: " + std::move(m)); }
Status bad(std::string m) { return err(ErrorCode::InvalidArgument, std::move(m)); }
Status fmt_err(std::string m) { return err(ErrorCode::FormatError, std::move(m)); }

#define DF_TRY(expr)                              \
    do {                                          \
        Status _df_s = (expr);                    \
        if (!_df_s.ok()) return _df_s;            \
    } while (0)

// CudaDevice / CudaStream methods are non-const virtuals; the frozen API hands us const references to objects that are
// mutable by construction (they come out of create() as unique_ptrs).
CudaStream& mut(const CudaStream& s) { return const_cast<CudaStream&>(s); }
CudaDevice& mut(const CudaDevice& d) { return const_cast<CudaDevice&>(d); }

bool mul_ovf(uint64_t a, uint64_t b, uint64_t* r) {
    if (a != 0u && b > UINT64_MAX / a) return true;
    *r = a * b;
    return false;
}

std::string json_ptr_escape(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (const char c : s) {
        if (c == '~') o += "~0";
        else if (c == '/') o += "~1";
        else o += c;
    }
    return o;
}

constexpr uint64_t kMaxHeaderBytes = 64ULL << 20;
constexpr uint64_t kMaxConfigBytes = 16ULL << 20;
constexpr uint64_t kStageHalfBytes = 16ULL << 20; // two halves of pinned staging
constexpr uint64_t kPinParamSlots  = 8;
constexpr uint64_t kPinParamBytes  = 64;
constexpr uint64_t kPinOutOff      = kPinParamSlots * kPinParamBytes; // 512
constexpr uint32_t kOutIdsWord     = 1;                               // packed: [nk | ids[16] | probs[16]]
constexpr uint32_t kOutProbsWord   = 1 + kDFlashTopK;
constexpr uint32_t kOutWords       = 1 + 2 * kDFlashTopK;             // 33 int32
constexpr uint64_t kPinBytes       = kPinOutOff + 192;
static_assert(kOutIdsWord == dflash::kDfPackIdsOff && kOutProbsWord == dflash::kDfPackProbsOff && kOutWords == dflash::kDfPackInts &&
                  dflash::kDfPackNkOff == 0u,
              "packed selector output layout must match the kernels' kDfPack* constants");

// Per-instance graph-key id: a drafter must never replay a graph captured by another (destroyed) instance on the same
// stream, whose device buffers are gone. 15 bits; once 32768 instances have been created further ones run eager.
std::atomic<uint32_t> g_next_inst_id{0};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

bool pread_exact(int fd, void* dst, uint64_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, static_cast<size_t>(n), static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<uint64_t>(r);
    }
    return true;
}

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f) : fd(f) {}
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
    FdGuard(const FdGuard&)            = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

} // namespace

// =====================================================================================================================
// dflash_detail: suffix lookup
// =====================================================================================================================
namespace dflash_detail {

SuffixMatch suffix_lookup(std::span<const int32_t> hist, uint32_t k_max, uint32_t block_size, bool enabled, int32_t* out,
                          size_t window) noexcept {
    SuffixMatch    r{};
    constexpr size_t G = kSuffixMinMatch;
    const size_t   N   = hist.size();
    if (!enabled || out == nullptr || k_max == 0u || block_size < 2u || N < G + 1u) return r;
    const uint32_t cap = std::min({k_max, block_size - 1u, kDFlashMaxBlock - 1u});
    const int32_t* const h = hist.data();
    const auto key = [](int32_t a, int32_t b) noexcept -> uint64_t {
        return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
    };
    const uint64_t key_lo = key(h[N - 2u], h[N - 1u]);
    // e = index of the LAST token of an earlier occurrence, e in [e_min, N - 2], most recent first (e >= G - 1 so the
    // G-gram fits; N >= G + 1 => N - 2 >= G - 1, window >= 1 => N - 1 - window <= N - 2: no underflow).
    size_t e_min = G - 1u;
    if (window != 0u && N > window + G) e_min = std::max<size_t>(e_min, N - 1u - window);
    for (size_t e = N - 2u;; --e) {
        if (key(h[e - 1u], h[e]) == key_lo) { // 64-bit trailing-bigram prefilter
            bool eq = true;
            for (size_t j = 2u; j < G && eq; ++j) eq = (h[e - j] == h[N - 1u - j]);
            if (eq) {
                size_t L = G; // backwards extension (h[e - L] == h[N - 1 - L]), bounded
                while (L < kSuffixMaxMatch && L <= e && h[e - L] == h[N - 1u - L]) ++L;
                const size_t   avail = N - 1u - e; // >= 1 real continuation tokens (never extrapolated)
                const uint32_t n     = uint32_t(std::min<size_t>({size_t(cap), avail, L}));
                for (uint32_t w = 0; w < n; ++w) out[w] = h[e + 1u + w];
                r.n         = n;
                r.match_end = uint32_t(e);
                r.match_len = uint32_t(L);
                return r; // the most recent occurrence decides
            }
        }
        if (e == e_min) break;
    }
    return r;
}

// =====================================================================================================================
// dflash_detail: config.json
// =====================================================================================================================
namespace {

using format::JsonMeta;

Status get_u32(const JsonMeta& j, const std::string& ptr, uint32_t* out) {
    uint64_t v = 0;
    Status   st = j.get_u64(ptr, &v);
    if (!st.ok()) return fmt_err("config: " + st.message);
    if (v > 0xffffffffULL) return fmt_err("config: '" + ptr + "' out of range");
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

// `dflash_config` first, top level as fallback. Returns the pointer that exists ("" when neither does).
std::string df_ptr(const JsonMeta& j, std::string_view key) {
    std::string p = "/dflash_config/" + std::string(key);
    if (j.has(p)) return p;
    p = "/" + std::string(key);
    return j.has(p) ? p : std::string();
}

Status opt_u32_df(const JsonMeta& j, std::string_view key, uint32_t* out) {
    const std::string p = df_ptr(j, key);
    return p.empty() ? Status::Ok() : get_u32(j, p, out);
}

Status req_u32_top(const JsonMeta& j, std::string_view key, uint32_t* out) {
    const std::string p = "/" + std::string(key);
    if (!j.has(p)) return fmt_err("config: missing required key '" + std::string(key) + "'");
    return get_u32(j, p, out);
}

Status opt_f32(const JsonMeta& j, const std::string& p, float* out) {
    if (!j.has(p)) return Status::Ok();
    double   v  = 0.0;
    Status   st = j.get_double(p, &v);
    if (!st.ok()) return fmt_err("config: " + st.message);
    if (!std::isfinite(v) || std::fabs(v) > 3.0e38) return fmt_err("config: '" + p + "' not a finite float");
    *out = static_cast<float>(v);
    return Status::Ok();
}

} // namespace

Status parse_config_json(std::string_view json, Qwen4DFlashConfig* out) {
    if (out == nullptr) return bad("parse_config_json: null out");
    if (!format::json_meta_backend_available()) return err(ErrorCode::Unsupported, "JSON backend (simdjson) not built in");
    JsonMeta j;
    DF_TRY(JsonMeta::parse(json, &j));
    if (!j.is_object("")) return fmt_err("config: root must be a JSON object");

    Qwen4DFlashConfig c;
    DF_TRY(req_u32_top(j, "hidden_size", &c.hidden_size));
    DF_TRY(req_u32_top(j, "num_hidden_layers", &c.num_layers));
    DF_TRY(req_u32_top(j, "num_attention_heads", &c.num_q_heads));
    DF_TRY(req_u32_top(j, "num_key_value_heads", &c.num_kv_heads));
    DF_TRY(req_u32_top(j, "head_dim", &c.head_dim));
    DF_TRY(req_u32_top(j, "intermediate_size", &c.intermediate_size));
    DF_TRY(req_u32_top(j, "vocab_size", &c.vocab_size));
    if (j.has("/sliding_window")) DF_TRY(get_u32(j, "/sliding_window", &c.sliding_window));
    DF_TRY(opt_u32_df(j, "block_size", &c.block_size));
    DF_TRY(opt_u32_df(j, "conv_kernel_size", &c.conv_kernel_size));
    DF_TRY(opt_u32_df(j, "conv_group_size", &c.conv_group_size));
    DF_TRY(opt_u32_df(j, "selector_rank", &c.selector_rank));
    DF_TRY(opt_u32_df(j, "selector_top_k", &c.selector_top_k));
    if (const std::string p = df_ptr(j, "mask_token_id"); !p.empty()) {
        int64_t v  = 0;
        Status  st = j.get_i64(p, &v);
        if (!st.ok()) return fmt_err("config: " + st.message);
        if (v < 0 || v > 0x7fffffffLL) return fmt_err("config: mask_token_id out of range");
        c.mask_token_id = static_cast<int32_t>(v);
    }

    DF_TRY(opt_f32(j, "/rms_norm_eps", &c.rms_norm_eps));
    // Newer HF configs nest the RoPE settings in `rope_parameters`; the flat keys win when both are present.
    if (j.has("/rope_theta")) DF_TRY(opt_f32(j, "/rope_theta", &c.rope_theta));
    else DF_TRY(opt_f32(j, "/rope_parameters/rope_theta", &c.rope_theta));
    for (const char* p : {"/partial_rotary_factor", "/rope_parameters/partial_rotary_factor"}) {
        if (!j.has(p)) continue;
        double v  = 0.0;
        Status st = j.get_double(p, &v);
        if (!st.ok() || std::fabs(v - 1.0) > 1e-9) return err(ErrorCode::Unsupported, "partial_rotary_factor != 1.0");
    }
    if (const std::string p = df_ptr(j, "output_multiplier"); !p.empty()) DF_TRY(opt_f32(j, p, &c.output_multiplier));

    // Block attention mask: causal unless the config explicitly says otherwise. A key that is present but not a JSON bool
    // is an error, never a silent fallback; first hit wins (top level before dflash_config).
    c.is_causal = true;
    bool causal_set = false;
    for (const char* key : {"is_causal", "causal"}) {
        for (const char* base : {"/", "/dflash_config/"}) {
            const std::string p = std::string(base) + key;
            if (!j.has(p)) continue;
            bool   flag = false;
            Status st   = j.get_bool(p, &flag);
            if (!st.ok()) return fmt_err("config: '" + p + "' must be true / false");
            if (!causal_set) {
                c.is_causal = flag;
                causal_set  = true;
            }
        }
    }

    // target_layer_ids: array of non-negative integers (probe "/…/0", "/…/1", … — JsonMeta cannot enumerate).
    const std::string ids_ptr = df_ptr(j, "target_layer_ids");
    if (ids_ptr.empty()) return fmt_err("config: missing dflash_config.target_layer_ids");
    c.target_layer_ids.clear();
    for (uint32_t i = 0; j.has(ids_ptr + "/" + std::to_string(i)); ++i) {
        if (i >= kDFlashMaxTaps) return fmt_err("config: too many target_layer_ids");
        uint32_t v = 0;
        DF_TRY(get_u32(j, ids_ptr + "/" + std::to_string(i), &v));
        c.target_layer_ids.push_back(v);
    }
    if (c.target_layer_ids.empty()) return fmt_err("config: empty / invalid target_layer_ids");

    // Geometry the kernels support.
    if (!(c.rope_theta > 1.0f) || !std::isfinite(c.rope_theta)) return fmt_err("config: rope_theta must be > 1");
    if (!(c.rms_norm_eps > 0.0f) || !std::isfinite(c.rms_norm_eps)) return fmt_err("config: rms_norm_eps must be > 0");
    if (!(c.output_multiplier > 0.0f) || !std::isfinite(c.output_multiplier)) return fmt_err("config: output_multiplier must be > 0");
    if (c.num_layers == 0u || c.num_layers > kDFlashMaxLayers) return fmt_err("config: num_hidden_layers out of range");
    if (c.hidden_size == 0u || c.intermediate_size == 0u || c.vocab_size == 0u) return fmt_err("config: zero dimension");
    if (c.head_dim != 128u) return err(ErrorCode::Unsupported, "head_dim != 128");
    if (c.conv_group_size != 16u) return err(ErrorCode::Unsupported, "conv_group_size != 16");
    if (c.num_kv_heads == 0u || c.num_q_heads == 0u || c.num_q_heads % c.num_kv_heads != 0u)
        return fmt_err("config: q heads % kv heads != 0");
    if (c.num_q_heads / c.num_kv_heads > 8u) return err(ErrorCode::Unsupported, "gqa group > 8");
    if (c.hidden_size % c.conv_group_size != 0u || c.hidden_size % 64u != 0u) return fmt_err("config: bad hidden_size");
    if (c.intermediate_size % 64u != 0u) return fmt_err("config: intermediate_size % 64 != 0");
    if (c.block_size < 2u || c.block_size > kDFlashMaxBlock) return fmt_err("config: block_size out of range");
    if (c.conv_kernel_size < 1u || c.conv_kernel_size > 2u) return err(ErrorCode::Unsupported, "conv_kernel_size must be 1 or 2");
    if (c.selector_rank == 0u || c.selector_rank > 256u || (c.selector_rank % 4u) != 0u)
        return err(ErrorCode::Unsupported, "selector_rank must be a multiple of 4 in 1..256");
    if (c.selector_top_k != kDFlashTopK) return err(ErrorCode::Unsupported, "selector_top_k != 16");
    if (c.sliding_window == 0u || c.sliding_window + kDFlashRingSlack > kDFlashRingCap)
        return err(ErrorCode::Unsupported, "sliding_window must be in 1..2048");
    if (c.mask_token_id < 0 || uint32_t(c.mask_token_id) >= c.vocab_size) return fmt_err("config: mask_token_id out of vocab");
    *out = std::move(c);
    return Status::Ok();
}

// =====================================================================================================================
// dflash_detail: safetensors header
// =====================================================================================================================
uint64_t StSpec::elems() const noexcept {
    switch (shape) {
        case StShape::Vector: return rows;
        case StShape::ConvBase: return 2u * rows * cols;
        case StShape::Matrix:
        case StShape::MatrixMinRows: break;
    }
    return rows * cols;
}

std::vector<StSpec> expected_tensors(const Qwen4DFlashConfig& c) {
    const uint64_t H = c.hidden_size, I = c.intermediate_size, hd = c.head_dim;
    const uint64_t qd = uint64_t(c.num_q_heads) * hd, kvd = uint64_t(c.num_kv_heads) * hd;
    const uint64_t Kc = c.conv_kernel_size;
    const uint64_t kp = 2u * Kc * (c.conv_group_size != 0u ? H / c.conv_group_size : 0u);
    const uint64_t nt = c.target_layer_ids.size();
    std::vector<StSpec> v;
    v.reserve(6u + size_t(c.num_layers) * 15u);
    const auto add = [&](StSlot s, StShape sh, uint32_t l, std::string n, uint64_t rows, uint64_t cols) {
        StSpec sp;
        sp.slot  = s;
        sp.shape = sh;
        sp.layer = l;
        sp.name  = std::move(n);
        sp.rows  = rows;
        sp.cols  = cols;
        v.push_back(std::move(sp));
    };
    const auto Mat = [&](StSlot s, uint32_t l, std::string n, uint64_t r, uint64_t cc) { add(s, StShape::Matrix, l, std::move(n), r, cc); };
    const auto Vec = [&](StSlot s, uint32_t l, std::string n, uint64_t r) { add(s, StShape::Vector, l, std::move(n), r, 1u); };
    Mat(StSlot::Fc, 0u, "fc.weight", H, nt * H);
    Vec(StSlot::HiddenNorm, 0u, "hidden_norm.weight", H);
    Vec(StSlot::FinalNorm, 0u, "norm.weight", H);
    Mat(StSlot::SelProj, 0u, "candidate_selector.hidden_projection.weight", c.selector_rank, H);
    add(StSlot::PredCb, StShape::MatrixMinRows, 0u, "candidate_selector.predecessor_codebook", c.vocab_size, c.selector_rank);
    add(StSlot::SuccCb, StShape::MatrixMinRows, 0u, "candidate_selector.successor_codebook", c.vocab_size, c.selector_rank);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Vec(StSlot::Ln1, l, p + "input_layernorm.weight", H);
        Vec(StSlot::Ln2, l, p + "post_attention_layernorm.weight", H);
        Vec(StSlot::QNorm, l, p + "self_attn.q_norm.weight", hd);
        Vec(StSlot::KNorm, l, p + "self_attn.k_norm.weight", hd);
        Mat(StSlot::Q, l, p + "self_attn.q_proj.weight", qd, H);
        Mat(StSlot::K, l, p + "self_attn.k_proj.weight", kvd, H);
        Mat(StSlot::V, l, p + "self_attn.v_proj.weight", kvd, H);
        Mat(StSlot::O, l, p + "self_attn.o_proj.weight", H, qd);
        Mat(StSlot::Gate, l, p + "mlp.gate_proj.weight", I, H);
        Mat(StSlot::Up, l, p + "mlp.up_proj.weight", I, H);
        Mat(StSlot::Down, l, p + "mlp.down_proj.weight", H, I);
        Mat(StSlot::AKp, l, p + "attention_conv.kernel_projection.weight", kp, H);
        add(StSlot::ABase, StShape::ConvBase, l, p + "attention_conv.base_kernel", Kc, H);
        Mat(StSlot::MKp, l, p + "mlp_conv.kernel_projection.weight", kp, H);
        add(StSlot::MBase, StShape::ConvBase, l, p + "mlp_conv.base_kernel", Kc, H);
    }
    return v;
}

Status parse_st_prefix(const uint8_t* prefix8, uint64_t file_size, uint64_t* header_len) {
    if (prefix8 == nullptr || header_len == nullptr) return bad("parse_st_prefix: null argument");
    if (file_size < 8u) return fmt_err("safetensors: file smaller than the 8-byte header prefix");
    uint64_t len = 0;
    for (int i = 7; i >= 0; --i) len = (len << 8) | prefix8[i]; // little endian
    if (len == 0u) return fmt_err("safetensors: empty header");
    if (len > kMaxHeaderBytes) return fmt_err("safetensors: header larger than 64 MiB");
    if (len > file_size - 8u) return fmt_err("safetensors: header length exceeds the file size");
    *header_len = len;
    return Status::Ok();
}

Status validate_st_header(std::string_view header_json, uint64_t data_bytes, const Qwen4DFlashConfig& cfg,
                          std::vector<StTensorLoc>* out) {
    if (out == nullptr) return bad("validate_st_header: null out");
    if (!format::json_meta_backend_available()) return err(ErrorCode::Unsupported, "JSON backend (simdjson) not built in");
    JsonMeta j;
    DF_TRY(JsonMeta::parse(header_json, &j));
    if (!j.is_object("")) return fmt_err("safetensors: header is not a JSON object");

    const std::vector<StSpec> specs = expected_tensors(cfg);
    std::vector<StTensorLoc>  locs;
    locs.reserve(specs.size());
    for (const StSpec& sp : specs) {
        const std::string base = "/" + json_ptr_escape(sp.name);
        const std::string what = "safetensors: tensor '" + sp.name + "'";
        if (!j.has(base)) return fmt_err(what + " is missing");
        std::string dtype;
        if (Status st = j.get_string(base + "/dtype", &dtype); !st.ok()) return fmt_err(what + ": " + st.message);
        if (dtype != "BF16") return fmt_err(what + " is " + dtype + ", expected BF16");

        uint64_t dims[4] = {};
        uint32_t rank    = 0;
        while (j.has(base + "/shape/" + std::to_string(rank))) {
            if (rank >= 4u) return fmt_err(what + ": rank > 4");
            if (Status st = j.get_u64(base + "/shape/" + std::to_string(rank), &dims[rank]); !st.ok())
                return fmt_err(what + ": bad shape entry");
            ++rank;
        }
        bool ok = false;
        switch (sp.shape) {
            case StShape::Vector: ok = rank == 1u && dims[0] == sp.rows; break;
            case StShape::Matrix: ok = rank == 2u && dims[0] == sp.rows && dims[1] == sp.cols; break;
            case StShape::MatrixMinRows: ok = rank == 2u && dims[0] >= sp.rows && dims[1] == sp.cols; break;
            case StShape::ConvBase: ok = rank == 3u && dims[0] == 2u && dims[1] == sp.rows && dims[2] == sp.cols; break;
        }
        if (!ok || sp.rows == 0u || sp.cols == 0u) return fmt_err(what + ": shape mismatch (rank " + std::to_string(rank) + ")");

        uint64_t numel = 1;
        for (uint32_t i = 0; i < rank; ++i) {
            if (mul_ovf(numel, dims[i], &numel)) return fmt_err(what + ": element count overflows");
        }
        uint64_t nbytes = 0;
        if (mul_ovf(numel, 2u, &nbytes)) return fmt_err(what + ": byte size overflows");

        if (!j.has(base + "/data_offsets/0") || !j.has(base + "/data_offsets/1") || j.has(base + "/data_offsets/2"))
            return fmt_err(what + ": data_offsets must be [begin, end]");
        uint64_t b = 0, e = 0;
        if (!j.get_u64(base + "/data_offsets/0", &b).ok() || !j.get_u64(base + "/data_offsets/1", &e).ok())
            return fmt_err(what + ": bad data_offsets");
        if (b > e) return fmt_err(what + ": data_offsets begin > end");
        if (e > data_bytes) return fmt_err(what + ": data_offsets exceed the data section");
        if ((b & 1u) != 0u) return fmt_err(what + ": data_offsets begin is not 2-byte aligned");
        if (e - b != nbytes) return fmt_err(what + ": data_offsets span != numel * 2");

        StTensorLoc loc;
        loc.slot       = sp.slot;
        loc.layer      = sp.layer;
        loc.begin      = b;
        loc.end        = e;
        loc.load_bytes = sp.load_bytes();
        locs.push_back(loc);
    }
    // No overlap between the required tensors.
    std::vector<size_t> order(locs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b2) { return locs[a].begin < locs[b2].begin; });
    for (size_t i = 1; i < order.size(); ++i) {
        if (locs[order[i]].begin < locs[order[i - 1]].end) {
            return fmt_err("safetensors: tensors '" + specs[order[i - 1]].name + "' and '" + specs[order[i]].name + "' overlap");
        }
    }
    *out = std::move(locs);
    return Status::Ok();
}

} // namespace dflash_detail

// =====================================================================================================================
// Drafter implementation
// =====================================================================================================================
struct Qwen4DFlashDrafter::Impl {
    // ---- configuration ----
    Qwen4DFlashConfig cfg;
    DFlashPrec        prec           = DFlashPrec::Bf16;
    uint32_t          num_slots      = 1;
    bool              graphs         = false; // enable_cuda_graphs && !STATOR_NO_V25_DFLASH_GRAPHS (cached at create)
    bool              suffix_enabled = true;  // !STATOR_NO_V25_DFLASH_SUFFIX (cached at create)
    CudaDevice*       dev            = nullptr;
    uint32_t H = 0, I = 0, hd = 0, qd = 0, kvd = 0, qkv_n = 0, G = 0, kp_n = 0, B = 0, T = 0;

    // ---- device memory (all allocated in create()) ----
    std::vector<CudaBuffer> allocs;

    struct Lin {
        BufferView  bf16;       // Bf16 mode: [n, k] BF16
        DenseWeight q;          // Nvfp4 mode: NVFP4_G16 [n, k]
        uint32_t    n = 0, k = 0;
    };
    struct Layer {
        BufferView ln1, ln2, q_norm, k_norm, a_base, m_base;
        Lin        qkv, kv, o, gate, up, down, akp, mkp; // kv = row slice [qd, qd + 2 kvd) of qkv (ingest)
    };
    std::vector<Layer> layers;
    BufferView         fc, hidden_norm, final_norm, sel_proj, pred_cb, succ_cb;

    BufferView x, nrm, c, y, o_out, dyn, qkv_buf, q_rot, attn_out, gate_buf, up_buf, mid, h_final, partial, h_ctx, kv_buf,
        mask_rows, d_params, d_out_pack;
    BufferView kv_slab;
    uint64_t   plane_bytes = 0, slot_bytes = 0;
    uint64_t   mask_src = 0; // embedding-table address the cached mask rows were gathered from
    CudaBuffer pin;          // pinned: step-param ring | packed selector output

    // ---- per-slot state ----
    std::vector<dflash_detail::SlotKv> slots;
    std::vector<uint8_t>               warmed; // [slot][k-bucket]: block graph warm-up (eager run) done
    uint32_t                           param_ring = 0;
    uint32_t                           inst_id = 0; // 15-bit per-instance id folded into the GraphKey (see propose_body)

    // ---------------------------------------------------------------------------------------------------------------
    // allocation helpers
    // ---------------------------------------------------------------------------------------------------------------
    Status alloc(uint64_t bytes, BufferView* out) {
        bytes = align_up(std::max<uint64_t>(bytes, 256u), 256u);
        CudaBuffer b;
        DF_TRY(dev->alloc_device(bytes, 256u, &b));
        allocs.push_back(b);
        *out = b.view(0, bytes);
        return Status::Ok();
    }

    static BufferView rows_of(const BufferView& v, uint64_t rows, uint64_t row_bytes) { return v.slice(0, rows * row_bytes); }

    // ---------------------------------------------------------------------------------------------------------------
    // Weight loading
    // ---------------------------------------------------------------------------------------------------------------
    // pread -> pinned staging (two halves) -> async H2D into dst[dst_off, dst_off + bytes); never mmap.
    Status stream_into(CudaStream& s, int fd, uint64_t file_off, uint64_t bytes, const BufferView& stage, const BufferView& dst,
                       uint64_t dst_off) {
        uint64_t done = 0;
        while (done < bytes) {
            for (uint32_t h = 0; h < 2u && done < bytes; ++h) {
                const uint64_t n = std::min<uint64_t>(kStageHalfBytes, bytes - done);
                void* const    p = static_cast<uint8_t*>(stage.host_ptr) + uint64_t(h) * kStageHalfBytes;
                if (!pread_exact(fd, p, n, file_off + done)) return err(ErrorCode::IoError, "short read of a drafter tensor");
                DF_TRY(s.copy_h2d_async(dst.slice(dst_off + done, n), p, n));
                done += n;
            }
            DF_TRY(s.synchronize()); // both halves are reusable
        }
#if defined(__linux__)
        (void)::posix_fadvise(fd, static_cast<off_t>(file_off), static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
#endif
        return Status::Ok();
    }

    // BF16 [n, k] device scratch -> preallocated NVFP4 DenseWeight (w, s_block, s_tensor).
    Status quantize_into(CudaStream& s, const BufferView& w_bf16, uint32_t n, uint32_t k, DenseWeight* dw) {
        BufferView w, sb, st;
        DF_TRY(alloc(uint64_t(n) * k / 2u, &w));
        DF_TRY(alloc(align_up(uint64_t(n) * (k / 16u), 16u), &sb));
        DF_TRY(alloc(16u, &st));
        DF_TRY(dflash::qw4_df_quantize_nvfp4_weight_exact(s, w_bf16, w, sb, st, n, k));
        DF_TRY(s.synchronize());
        dw->w        = w;
        dw->s_block  = sb;
        dw->s_tensor = st;
        dw->n_rows   = n;
        dw->k_cols   = k;
        dw->quant    = QuantKind::NVFP4_G16;
        return Status::Ok();
    }

    Status load(const CudaStream& stream_c, const std::string& path, DFlashPrec p, uint32_t slots_n, bool enable_graphs) {
        namespace fs = std::filesystem;
        CudaStream& s = mut(stream_c);
        prec          = p;
        num_slots     = slots_n;
        graphs        = enable_graphs && !dflash_detail::env_flag_disables(std::getenv(kDFlashNoGraphsEnv));
        suffix_enabled = !dflash_detail::env_flag_disables(std::getenv(kDFlashNoSuffixEnv));
        const uint32_t id = g_next_inst_id.fetch_add(1u, std::memory_order_relaxed);
        inst_id           = id & 0x7fffu;
        if (id >= 0x8000u) graphs = false; // key space exhausted: a collision with a stale graph must be impossible

        // ---- locate config.json + model.safetensors ----
        std::error_code ec;
        const fs::path  pp(path);
        fs::path        weights, dir;
        if (fs::is_directory(pp, ec)) {
            dir     = pp;
            weights = pp / "model.safetensors";
        } else if (fs::is_regular_file(pp, ec) && pp.extension() == ".safetensors") {
            dir     = pp.parent_path();
            weights = pp;
        } else {
            return err(ErrorCode::IoError, "no drafter directory / .safetensors file at: " + path);
        }
        const fs::path cfgp = dir / "config.json";
        if (!fs::is_regular_file(weights, ec)) return err(ErrorCode::IoError, "missing " + weights.string());
        if (!fs::is_regular_file(cfgp, ec)) return err(ErrorCode::IoError, "missing " + cfgp.string());

        // ---- config.json ----
        {
            FdGuard fd(::open(cfgp.c_str(), O_RDONLY));
            if (fd.fd < 0) return err(ErrorCode::IoError, "cannot open " + cfgp.string());
            const off_t sz = ::lseek(fd.fd, 0, SEEK_END);
            if (sz <= 0 || uint64_t(sz) > kMaxConfigBytes) return fmt_err("config.json empty or too large");
            std::string text(static_cast<size_t>(sz), '\0');
            if (!pread_exact(fd.fd, text.data(), uint64_t(sz), 0)) return err(ErrorCode::IoError, "cannot read config.json");
            DF_TRY(dflash_detail::parse_config_json(text, &cfg));
        }
        H = cfg.hidden_size;
        I = cfg.intermediate_size;
        hd = cfg.head_dim;
        qd = cfg.num_q_heads * hd;
        kvd = cfg.num_kv_heads * hd;
        qkv_n = qd + 2u * kvd;
        G = H / cfg.conv_group_size;
        kp_n = 2u * cfg.conv_kernel_size * G;
        B = cfg.block_size;
        T = static_cast<uint32_t>(cfg.target_layer_ids.size());
        if (prec == DFlashPrec::Nvfp4 && ((H % 64u) != 0u || (I % 64u) != 0u || (qd % 64u) != 0u))
            return err(ErrorCode::Unsupported, "NVFP4 mode needs hidden / intermediate / q dims % 64 == 0");
        if (num_slots == 0u || num_slots > 4096u) return bad("num_slots must be in 1..4096");

        // ---- safetensors header ----
        FdGuard fd(::open(weights.c_str(), O_RDONLY));
        if (fd.fd < 0) return err(ErrorCode::IoError, "cannot open " + weights.string());
        const off_t fsz = ::lseek(fd.fd, 0, SEEK_END);
        if (fsz < 8) return fmt_err("safetensors file too small");
        uint8_t prefix[8] = {};
        if (!pread_exact(fd.fd, prefix, 8u, 0u)) return err(ErrorCode::IoError, "cannot read the safetensors prefix");
        uint64_t hlen = 0;
        DF_TRY(dflash_detail::parse_st_prefix(prefix, uint64_t(fsz), &hlen));
        std::string header(static_cast<size_t>(hlen), '\0');
        if (!pread_exact(fd.fd, header.data(), hlen, 8u)) return err(ErrorCode::IoError, "cannot read the safetensors header");
        const uint64_t data_off   = 8u + hlen;
        const uint64_t data_bytes = uint64_t(fsz) - data_off;
        std::vector<dflash_detail::StTensorLoc> locs;
        DF_TRY(dflash_detail::validate_st_header(header, data_bytes, cfg, &locs));

        // ---- budget (weights as BF16 upper bound + scratch + KV rings) ----
        uint64_t est = 0;
        for (const auto& l : locs) est += l.load_bytes;
        plane_bytes = uint64_t(kDFlashRingCap) * kvd * 2u;
        slot_bytes  = uint64_t(cfg.num_layers) * 2u * plane_bytes;
        est += slot_bytes * num_slots + (96ULL << 20) + 2u * kStageHalfBytes;
        DF_TRY(OomGuard::check_budget(est, OomGuard::recommended_os_reserve_bytes(), "qwen4 dflash drafter"));

        allocs.reserve(size_t(cfg.num_layers) * 24u + 64u);
        layers.assign(cfg.num_layers, Layer{});

        // ---- load ----
        CudaBuffer stage_buf;
        DF_TRY(dev->alloc_pinned_mapped(2u * kStageHalfBytes, &stage_buf));
        const BufferView stage = stage_buf.view();

        // Reusable BF16 device scratch for NVFP4 quantisation (largest quantised matrix), freed right after the load.
        CudaBuffer  scr_buf;
        BufferView  scr;
        if (prec == DFlashPrec::Nvfp4) {
            const uint64_t mx = std::max<uint64_t>({uint64_t(qkv_n) * H, uint64_t(H) * qd, uint64_t(I) * H, uint64_t(kp_n) * H}) * 2u;
            DF_TRY(dev->alloc_device(align_up(mx, 256u), 256u, &scr_buf));
            scr = scr_buf.view();
        }

        const auto read_top = [&](const dflash_detail::StTensorLoc& l, BufferView* dst) -> Status {
            DF_TRY(alloc(l.load_bytes, dst));
            return stream_into(s, fd.fd, data_off + l.begin, l.load_bytes, stage, *dst, 0u);
        };
        // Quantisable linear [n, k] (own tensor): BF16 buffer, or BF16 scratch -> NVFP4.
        const auto read_lin = [&](const dflash_detail::StTensorLoc& l, uint32_t n, uint32_t k, Lin* dst) -> Status {
            dst->n = n;
            dst->k = k;
            if (prec == DFlashPrec::Bf16) {
                DF_TRY(alloc(l.load_bytes, &dst->bf16));
                return stream_into(s, fd.fd, data_off + l.begin, l.load_bytes, stage, dst->bf16, 0u);
            }
            DF_TRY(stream_into(s, fd.fd, data_off + l.begin, l.load_bytes, stage, scr, 0u));
            return quantize_into(s, scr, n, k, &dst->q);
        };

        using dflash_detail::StSlot;
        for (const auto& l : locs) {
            Layer& L = layers[std::min<size_t>(l.layer, layers.size() - 1u)];
            switch (l.slot) {
                case StSlot::Fc: DF_TRY(read_top(l, &fc)); break;
                case StSlot::HiddenNorm: DF_TRY(read_top(l, &hidden_norm)); break;
                case StSlot::FinalNorm: DF_TRY(read_top(l, &final_norm)); break;
                case StSlot::SelProj: DF_TRY(read_top(l, &sel_proj)); break;
                case StSlot::PredCb: DF_TRY(read_top(l, &pred_cb)); break;
                case StSlot::SuccCb: DF_TRY(read_top(l, &succ_cb)); break;
                case StSlot::Ln1: DF_TRY(read_top(l, &L.ln1)); break;
                case StSlot::Ln2: DF_TRY(read_top(l, &L.ln2)); break;
                case StSlot::QNorm: DF_TRY(read_top(l, &L.q_norm)); break;
                case StSlot::KNorm: DF_TRY(read_top(l, &L.k_norm)); break;
                case StSlot::ABase: DF_TRY(read_top(l, &L.a_base)); break;
                case StSlot::MBase: DF_TRY(read_top(l, &L.m_base)); break;
                // q | k | v are stacked row-wise into ONE [qd + 2 kvd, H] matrix (quantised as ONE tensor: one s_tensor).
                case StSlot::Q:
                    L.qkv.n = qkv_n;
                    L.qkv.k = H;
                    if (prec == DFlashPrec::Bf16) DF_TRY(alloc(uint64_t(qkv_n) * H * 2u, &L.qkv.bf16));
                    DF_TRY(stream_into(s, fd.fd, data_off + l.begin, l.load_bytes, stage, prec == DFlashPrec::Bf16 ? L.qkv.bf16 : scr, 0u));
                    break;
                case StSlot::K:
                    DF_TRY(stream_into(s, fd.fd, data_off + l.begin, l.load_bytes, stage, prec == DFlashPrec::Bf16 ? L.qkv.bf16 : scr,
                                       uint64_t(qd) * H * 2u));
                    break;
                case StSlot::V:
                    DF_TRY(stream_into(s, fd.fd, data_off + l.begin, l.load_bytes, stage, prec == DFlashPrec::Bf16 ? L.qkv.bf16 : scr,
                                       uint64_t(qd + kvd) * H * 2u));
                    if (prec == DFlashPrec::Nvfp4) DF_TRY(quantize_into(s, scr, qkv_n, H, &L.qkv.q));
                    // ingest k | v = rows [qd, qd + 2 kvd) of the stacked matrix (row-sliced view; s_block is linear, s_tensor shared)
                    L.kv.n = 2u * kvd;
                    L.kv.k = H;
                    if (prec == DFlashPrec::Bf16) {
                        L.kv.bf16 = L.qkv.bf16.slice(uint64_t(qd) * H * 2u, uint64_t(2u * kvd) * H * 2u);
                    } else {
                        L.kv.q          = L.qkv.q;
                        L.kv.q.w        = L.qkv.q.w.slice(uint64_t(qd) * H / 2u, uint64_t(2u * kvd) * H / 2u);
                        L.kv.q.s_block  = L.qkv.q.s_block.slice(uint64_t(qd) * (H / 16u), uint64_t(2u * kvd) * (H / 16u));
                        L.kv.q.n_rows   = 2u * kvd;
                    }
                    break;
                case StSlot::O: DF_TRY(read_lin(l, H, qd, &L.o)); break;
                case StSlot::Gate: DF_TRY(read_lin(l, I, H, &L.gate)); break;
                case StSlot::Up: DF_TRY(read_lin(l, I, H, &L.up)); break;
                case StSlot::Down: DF_TRY(read_lin(l, H, I, &L.down)); break;
                case StSlot::AKp: DF_TRY(read_lin(l, kp_n, H, &L.akp)); break;
                case StSlot::MKp: DF_TRY(read_lin(l, kp_n, H, &L.mkp)); break;
            }
        }
        DF_TRY(s.synchronize());
        scr_buf = CudaBuffer{}; // free the reusable BF16 scratch immediately
        stage_buf = CudaBuffer{};

        // ---- scratch arena (bump-sliced; every workspace of ingest / propose / select) ----
        struct Item {
            BufferView* v;
            uint64_t    bytes;
            uint64_t    off;
        };
        Item     items[24] = {};
        size_t   n_items = 0;
        uint64_t total   = 0;
        const auto add = [&](BufferView* v, uint64_t bytes) {
            total = align_up(total, 256u);
            items[n_items++] = Item{v, bytes, total};
            total += align_up(std::max<uint64_t>(bytes, 16u), 256u);
        };
        add(&x, uint64_t(B) * H * 2u);
        add(&nrm, uint64_t(B) * H * 2u);
        add(&c, uint64_t(B) * H * 2u);
        add(&y, uint64_t(B) * H * 2u);
        add(&o_out, uint64_t(B) * H * 2u);
        add(&dyn, uint64_t(B) * kp_n * 2u);
        add(&qkv_buf, uint64_t(B) * qkv_n * 2u);
        add(&q_rot, uint64_t(B) * qd * 2u);
        add(&attn_out, uint64_t(B) * qd * 2u);
        add(&gate_buf, uint64_t(B) * I * 2u);
        add(&up_buf, uint64_t(B) * I * 2u);
        add(&mid, uint64_t(B) * I * 2u);
        add(&h_final, uint64_t(B) * H * 2u);
        add(&partial, uint64_t(16) * cfg.num_q_heads * 16u * (hd + 2u) * 4u);
        add(&h_ctx, uint64_t(kDFlashIngestRowsCap) * H * 2u);
        add(&kv_buf, uint64_t(kDFlashIngestRowsCap) * 2u * kvd * 2u);
        add(&mask_rows, uint64_t(B - 1u) * H * 2u);
        add(&d_params, 64u);
        add(&d_out_pack, 256u);
        BufferView arena;
        DF_TRY(alloc(total, &arena));
        for (size_t i = 0; i < n_items; ++i) {
            *items[i].v = arena.slice(items[i].off, align_up(std::max<uint64_t>(items[i].bytes, 16u), 256u));
        }
        DF_TRY(s.memset_async(arena, 0, arena.size));

        DF_TRY(alloc(slot_bytes * num_slots, &kv_slab));
        DF_TRY(s.memset_async(kv_slab, 0, kv_slab.size));
        DF_TRY(dev->alloc_pinned_mapped(kPinBytes, &pin));
        std::memset(pin.host_ptr, 0, kPinBytes);
        DF_TRY(s.synchronize());

        slots.assign(num_slots, dflash_detail::SlotKv{});
        warmed.assign(size_t(num_slots) * (B + 1u), 0u);
        return Status::Ok();
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Device flow
    // ---------------------------------------------------------------------------------------------------------------
    Status lin(const CudaStream& s, const Lin& w, const BufferView& xin, const BufferView& out, uint32_t rows) {
        if (prec == DFlashPrec::Bf16) return dflash::qw4_df_linear_bf16_exact(s, xin, w.bf16, out, rows, w.n, w.k);
        return dflash::qw4_df_linear_nvfp4_mma(s, xin, w.q, out, /*ws=*/BufferView{}, rows);
    }

    BufferView k_ring(uint32_t slot, uint32_t layer) const {
        return kv_slab.slice(uint64_t(slot) * slot_bytes + uint64_t(layer) * 2u * plane_bytes, plane_bytes);
    }
    BufferView v_ring(uint32_t slot, uint32_t layer) const {
        return kv_slab.slice(uint64_t(slot) * slot_bytes + (uint64_t(layer) * 2u + 1u) * plane_bytes, plane_bytes);
    }

    const dflash::DFlashStepParamsDev* dev_params() const { return d_params.dev_ptr<const dflash::DFlashStepParamsDev>(); }

    // One ingest chunk (<= kDFlashIngestRowsCap rows): fc -> hidden_norm -> per layer k|v -> K-norm -> RoPE -> ring write.
    Status ingest_chunk(const CudaStream& s, uint32_t slot, const BufferView& taps, uint32_t pos0, uint32_t rows) {
        const BufferView hc = rows_of(h_ctx, rows, uint64_t(H) * 2u);
        DF_TRY(dflash::qw4_df_linear_bf16_exact(s, taps, fc, hc, rows, H, T * H));
        DF_TRY(dflash::qw4_df_rmsnorm_exact(s, hc, hidden_norm, hc, rows, H, cfg.rms_norm_eps));
        const BufferView kvb = rows_of(kv_buf, rows, uint64_t(2u * kvd) * 2u);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const Layer& L = layers[l];
            DF_TRY(lin(s, L.kv, hc, kvb, rows));
            DF_TRY(dflash::qw4_df_qk_norm_rope_ring_write_exact(
                s, kvb, L.q_norm, L.k_norm, BufferView{}, k_ring(slot, l), v_ring(slot, l), /*q_heads=*/0u, cfg.num_kv_heads, hd,
                kDFlashRingCap, cfg.rms_norm_eps, cfg.rope_theta, rows, static_cast<int32_t>(pos0), nullptr, /*write_q=*/false,
                /*use_anchor_offset=*/false));
        }
        return Status::Ok();
    }

    // The transformer body for a block of `rows` rows whose embeddings are already in `x`. Launches only
    // (graph-capturable); every per-step scalar is read from the fixed-address device params.
    Status block_body(const CudaStream& s, uint32_t slot, int32_t anchor_pos, uint32_t rows) {
        const uint64_t hb = uint64_t(H) * 2u;
        const BufferView xr = rows_of(x, rows, hb), nr = rows_of(nrm, rows, hb), cr = rows_of(c, rows, hb), yr = rows_of(y, rows, hb),
                         orr = rows_of(o_out, rows, hb), dr = rows_of(dyn, rows, uint64_t(kp_n) * 2u),
                         qkvr = rows_of(qkv_buf, rows, uint64_t(qkv_n) * 2u), qr = rows_of(q_rot, rows, uint64_t(qd) * 2u),
                         ar = rows_of(attn_out, rows, uint64_t(qd) * 2u), gr = rows_of(gate_buf, rows, uint64_t(I) * 2u),
                         ur = rows_of(up_buf, rows, uint64_t(I) * 2u), mr = rows_of(mid, rows, uint64_t(I) * 2u),
                         hf = rows_of(h_final, rows, hb);
        const dflash::DFlashStepParamsDev* dp = dev_params();
        const float                        eps = cfg.rms_norm_eps;

        DF_TRY(dflash::qw4_df_rmsnorm_exact(s, xr, layers[0].ln1, nr, rows, H, eps));
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const Layer& L    = layers[l];
            const bool   last = (l + 1u == cfg.num_layers);
            // attention conv (side 0) on the normed input
            DF_TRY(lin(s, L.akp, nr, dr, rows));
            DF_TRY(dflash::qw4_df_dyn_conv_exact(s, nr, dr, L.a_base, cr, rows, H, cfg.conv_kernel_size, cfg.conv_group_size, 0u, dp));
            // q | k | v -> [rows, qd | kvd | kvd]; NeoX RoPE; block K / V into the ring; Q out
            DF_TRY(lin(s, L.qkv, cr, qkvr, rows));
            DF_TRY(dflash::qw4_df_qk_norm_rope_ring_write_exact(
                s, qkvr, L.q_norm, L.k_norm, qr, k_ring(slot, l), v_ring(slot, l), cfg.num_q_heads, cfg.num_kv_heads, hd,
                kDFlashRingCap, eps, cfg.rope_theta, rows, anchor_pos, dp, /*write_q=*/true, /*use_anchor_offset=*/true));
            // SWA block attention over [window | block]
            DF_TRY(dflash::qw4_df_gqa_attn_exact(s, qr, k_ring(slot, l), v_ring(slot, l), ar, partial, cfg.num_q_heads, cfg.num_kv_heads,
                                                 hd, kDFlashRingCap, cfg.sliding_window, rows, anchor_pos, dp, cfg.is_causal));
            // o_proj + attention conv (side 1) + residual + post_attention_layernorm
            DF_TRY(lin(s, L.o, ar, orr, rows));
            DF_TRY(dflash::qw4_df_dyn_conv_exact(s, orr, dr, L.a_base, yr, rows, H, cfg.conv_kernel_size, cfg.conv_group_size, 1u, dp));
            DF_TRY(dflash::qw4_df_rmsnorm_exact(s, yr, L.ln2, nr, rows, H, eps, /*add_residual=*/true, xr));
            // MLP conv (side 0) + SwiGLU MLP
            DF_TRY(lin(s, L.mkp, nr, dr, rows));
            DF_TRY(dflash::qw4_df_dyn_conv_exact(s, nr, dr, L.m_base, cr, rows, H, cfg.conv_kernel_size, cfg.conv_group_size, 0u, dp));
            if (prec == DFlashPrec::Nvfp4) {
                DF_TRY(dflash::qw4_df_swiglu_nvfp4_mma(s, cr, L.gate.q, L.up.q, mr, rows));
            } else {
                DF_TRY(lin(s, L.gate, cr, gr, rows));
                DF_TRY(lin(s, L.up, cr, ur, rows));
                DF_TRY(dflash::qw4_df_swiglu_bf16_exact(s, gr, ur, mr, rows, I));
            }
            DF_TRY(lin(s, L.down, mr, orr, rows));
            // MLP conv (side 1) + residual + next ln1 / final norm
            DF_TRY(dflash::qw4_df_dyn_conv_exact(s, orr, dr, L.m_base, yr, rows, H, cfg.conv_kernel_size, cfg.conv_group_size, 1u, dp));
            DF_TRY(dflash::qw4_df_rmsnorm_exact(s, yr, last ? final_norm : layers[l + 1u].ln1, last ? hf : nr, rows, H, eps,
                                                /*add_residual=*/true, xr));
        }
        return Status::Ok();
    }

    // Stages `sp` into the next pinned param slot and uploads it to the fixed-address device params (ONE tiny H2D).
    Status upload_params(const CudaStream& s, const dflash::DFlashStepParamsDev& sp) {
        uint8_t* const slot_p = static_cast<uint8_t*>(pin.host_ptr) + uint64_t(param_ring++ % kPinParamSlots) * kPinParamBytes;
        std::memcpy(slot_p, &sp, sizeof(sp));
        DF_TRY(mut(s).copy_h2d_async(d_params.slice(0, sizeof(sp)), slot_p, sizeof(sp)));
        return Status::Ok();
    }

    // Gathers the cached mask-token rows from the embedding table (cold path: only when the table address changes).
    Status refresh_mask_rows(const CudaStream& s, const BufferView& embed) {
        const uint64_t hb = uint64_t(H) * 2u;
        CudaStream&    ms = mut(s);
        DF_TRY(ms.copy_d2d_async(mask_rows.slice(0, hb), embed.slice(uint64_t(cfg.mask_token_id) * hb, hb), hb));
        for (uint32_t r = 1; r + 1u < B; ++r) DF_TRY(ms.copy_d2d_async(mask_rows.slice(uint64_t(r) * hb, hb), mask_rows.slice(0, hb), hb));
        mask_src = embed.dev_addr;
        return Status::Ok();
    }
};

// =====================================================================================================================
// Public API
// =====================================================================================================================
Qwen4DFlashDrafter::Qwen4DFlashDrafter() : impl_(std::make_unique<Impl>()) {}
Qwen4DFlashDrafter::~Qwen4DFlashDrafter() = default;

Status Qwen4DFlashDrafter::create(const CudaDevice& dev, const CudaStream& stream, const std::string& path, DFlashPrec prec,
                                  uint32_t num_slots, bool enable_cuda_graphs, std::unique_ptr<Qwen4DFlashDrafter>* out) {
    if (out == nullptr) return bad("create: null out");
    if (prec != DFlashPrec::Bf16 && prec != DFlashPrec::Nvfp4) return bad("create: bad precision");
    std::unique_ptr<Qwen4DFlashDrafter> d(new Qwen4DFlashDrafter());
    d->impl_->dev = &mut(dev);
    DF_TRY(d->impl_->load(stream, path, prec, num_slots, enable_cuda_graphs));
    *out = std::move(d);
    return Status::Ok();
}

const Qwen4DFlashConfig& Qwen4DFlashDrafter::config() const noexcept { return impl_->cfg; }
DFlashPrec Qwen4DFlashDrafter::precision() const noexcept { return impl_->prec; }
uint32_t Qwen4DFlashDrafter::num_taps() const noexcept { return static_cast<uint32_t>(impl_->cfg.target_layer_ids.size()); }

void Qwen4DFlashDrafter::reset_slot(uint32_t slot) {
    if (slot < impl_->slots.size()) impl_->slots[slot] = dflash_detail::SlotKv{};
}
uint32_t Qwen4DFlashDrafter::slot_kv_len(uint32_t slot) const noexcept {
    return slot < impl_->slots.size() ? impl_->slots[slot].kv_len : 0u;
}
Status Qwen4DFlashDrafter::truncate_slot(uint32_t slot, uint32_t new_kv_len) {
    if (slot >= impl_->slots.size()) return bad("truncate_slot: slot out of range");
    (void)dflash_detail::truncate_kv(&impl_->slots[slot], new_kv_len, impl_->cfg.sliding_window);
    return Status::Ok();
}

Status Qwen4DFlashDrafter::ingest_rows(const CudaStream& stream, uint32_t slot, BufferView taps_bf16, uint32_t pos0, uint32_t n) {
    Impl& m = *impl_;
    if (slot >= m.num_slots) return bad("ingest_rows: slot out of range");
    if (n == 0u) return Status::Ok();
    dflash_detail::SlotKv& st = m.slots[slot];
    if (!dflash_detail::ingest_ok(st, pos0, n, m.cfg.sliding_window))
        return bad("ingest_rows: pos0 > kv_len (hole in the draft KV), position overflow, or the ring lost rows below pos0 (re-ingest from 0)");
    const uint64_t row_bytes = uint64_t(m.T) * m.H * 2u;
    if (!taps_bf16.valid() || taps_bf16.size < uint64_t(n) * row_bytes) return bad("ingest_rows: tap buffer too small");

    // Rows that later rows of the same ingest overwrite in the ring are never computed.
    const uint32_t first = dflash_detail::ingest_first_row(pos0, n);
    for (uint32_t off = first; off < n; off += kDFlashIngestRowsCap) {
        const uint32_t chunk = std::min<uint32_t>(kDFlashIngestRowsCap, n - off);
        DF_TRY(m.ingest_chunk(stream, slot, taps_bf16.slice(uint64_t(off) * row_bytes, uint64_t(chunk) * row_bytes), pos0 + off, chunk));
    }
    dflash_detail::ingest_commit(&st, pos0, n);
    return Status::Ok();
}

Status Qwen4DFlashDrafter::propose_body(const CudaStream& stream, uint32_t slot, BufferView embed_tokens_bf16, int32_t anchor_tok,
                                        int32_t anchor_pos, uint32_t k_req, BufferView out_hidden_bf16) {
    Impl& m = *impl_;
    const Qwen4DFlashConfig& cfg = m.cfg;
    if (slot >= m.num_slots) return bad("propose_body: slot out of range");
    if (k_req == 0u || k_req > cfg.block_size - 1u) return bad("propose_body: k_req must be in 1..block_size-1");
    if (anchor_tok < 0 || static_cast<uint32_t>(anchor_tok) >= cfg.vocab_size) return bad("propose_body: anchor token out of vocab");
    if (anchor_pos < 0 || int64_t(anchor_pos) + cfg.block_size > 0x7fffffffLL) return bad("propose_body: anchor_pos out of range");
    const uint64_t hb = uint64_t(m.H) * 2u;
    if (!embed_tokens_bf16.valid() ||
        embed_tokens_bf16.size < (uint64_t(std::max<uint32_t>(uint32_t(anchor_tok), uint32_t(cfg.mask_token_id))) + 1u) * hb)
        return bad("propose_body: embedding table view too small");
    if (!out_hidden_bf16.valid() || out_hidden_bf16.size < uint64_t(k_req) * hb) return bad("propose_body: out_hidden too small");
    dflash_detail::SlotKv& st = m.slots[slot];
    if (!dflash_detail::propose_ok(st, static_cast<uint32_t>(anchor_pos), cfg.sliding_window))
        return bad("propose_body: draft KV does not cover [0, anchor_pos) (missing ingest or ring rolled past the window)");

    // Causal => rows 1..k of the full block are exact for any k_req (always run the full block: one graph per slot);
    // non-causal blocks attend to their own length, so the block is exactly [anchor, mask x k_req].
    const uint32_t rows = cfg.is_causal ? cfg.block_size : 1u + k_req;
    const uint32_t apos = static_cast<uint32_t>(anchor_pos);

    dflash::DFlashStepParamsDev sp{};
    sp.anchor_pos    = anchor_pos;
    sp.causal_start  = anchor_pos;
    sp.block_len     = static_cast<int32_t>(rows);
    sp.anchor_tok    = anchor_tok;
    sp.kv_len_before = static_cast<int32_t>(st.kv_len);
    const uint32_t win_lo = dflash_detail::window_lo(apos, cfg.sliding_window);
    sp.split_kv = dflash_detail::choose_attn_splits(apos + rows - win_lo, rows, cfg.num_kv_heads);

    // Inputs outside the graph: ONE tiny H2D (params) + the anchor token's embedding row (4 KiB D2D) + cached mask rows.
    DF_TRY(m.upload_params(stream, sp));
    CudaStream& ms = mut(stream);
    if (m.mask_src != embed_tokens_bf16.dev_addr) DF_TRY(m.refresh_mask_rows(stream, embed_tokens_bf16));
    DF_TRY(ms.copy_d2d_async(m.x.slice(0, hb), embed_tokens_bf16.slice(uint64_t(anchor_tok) * hb, hb), hb));
    DF_TRY(ms.copy_d2d_async(m.x.slice(hb, uint64_t(rows - 1u) * hb), m.mask_rows.slice(0, uint64_t(rows - 1u) * hb), uint64_t(rows - 1u) * hb));

    bool ran = false;
    if (m.graphs) {
        GraphKey key;
        key.step_kind    = static_cast<uint8_t>(kDFlashStepKind);
        key.rows         = static_cast<uint16_t>(cfg.is_causal ? 1u : rows);
        key.batch_bucket = static_cast<uint16_t>(slot);
        // The key carries this drafter's instance id (15 bits: flags = low 8, spec_mode bits 0..6 = high 7) and the precision
        // (spec_mode bit 7), so a drafter never replays a graph captured by another instance on the same stream.
        key.spec_mode    = static_cast<uint8_t>(((uint32_t(m.prec) & 1u) << 7) | ((m.inst_id >> 8) & 0x7fu));
        key.flags        = static_cast<uint8_t>(m.inst_id & 0xffu);
        // 0 = cold, 1 = eager warm-up done, 2 = captured by THIS instance
        uint8_t& warm    = m.warmed[size_t(slot) * (cfg.block_size + 1u) + (cfg.is_causal ? 0u : k_req)];
        if (warm == 2u && ms.has_graph(key)) {
            DF_TRY(ms.launch_graph(key));
            ran = true;
        } else if (warm >= 1u) {
            // Second use (or the stream's graphs were invalidated externally): (re)capture; the capture also launches. A failed
            // capture falls back to eager for good (capture_and_launch cleans up after itself; the shared stream's other
            // graphs are left alone).
            const Status cs = ms.capture_and_launch(key, [&]() { return m.block_body(stream, slot, anchor_pos, rows); });
            if (cs.ok()) {
                warm = 2u;
                ran  = true;
            } else {
                m.graphs = false;
            }
        } else {
            warm = 1u; // first use: eager warm-up (lazy kernel attribute setup must not happen inside a capture)
        }
    }
    if (!ran) DF_TRY(m.block_body(stream, slot, anchor_pos, rows));

    // Rows 1..k_req of the final-normed block -> the caller's buffer.
    DF_TRY(ms.copy_d2d_async(out_hidden_bf16.slice(0, uint64_t(k_req) * hb), m.h_final.slice(hb, uint64_t(k_req) * hb), uint64_t(k_req) * hb));
    dflash_detail::propose_commit(&st, apos, rows);
    return Status::Ok();
}

Status Qwen4DFlashDrafter::select_chain(const CudaStream& stream, BufferView hidden_bf16, BufferView top_ids_i32, BufferView top_vals_f32,
                                        int32_t anchor_tok, uint32_t k_req, float conf_cut, bool keep_min_one,
                                        Qwen4DFlashProposal* out) {
    Impl& m = *impl_;
    const Qwen4DFlashConfig& cfg = m.cfg;
    if (out == nullptr) return bad("select_chain: null out");
    *out = Qwen4DFlashProposal{};
    if (k_req == 0u || k_req > cfg.block_size - 1u) return bad("select_chain: k_req must be in 1..block_size-1");
    if (anchor_tok < 0 || static_cast<uint32_t>(anchor_tok) >= cfg.vocab_size) return bad("select_chain: anchor token out of vocab");
    if (!hidden_bf16.valid() || hidden_bf16.size < uint64_t(k_req) * m.H * 2u) return bad("select_chain: hidden view too small");
    const uint64_t tab = uint64_t(k_req) * kDFlashTopK * 4u;
    if (!top_ids_i32.valid() || top_ids_i32.size < tab || !top_vals_f32.valid() || top_vals_f32.size < tab)
        return bad("select_chain: top-16 tables too small");

    // Eager (the stream is synchronised below): the anchor token goes in by value, no device params involved.
    DF_TRY(dflash::qw4_df_candidate_selector_exact(stream, hidden_bf16, m.sel_proj, m.pred_cb, m.succ_cb, top_ids_i32, top_vals_f32,
                                                   static_cast<uint32_t>(anchor_tok), /*d_params=*/nullptr, k_req, cfg.vocab_size, m.H,
                                                   cfg.selector_rank, cfg.selector_top_k, cfg.output_multiplier, m.d_out_pack));
    uint8_t* const host = static_cast<uint8_t*>(m.pin.host_ptr) + kPinOutOff;
    CudaStream&    ms   = mut(stream);
    DF_TRY(ms.copy_d2h_async(host, m.d_out_pack.slice(0, uint64_t(kOutWords) * 4u), uint64_t(kOutWords) * 4u));
    DF_TRY(ms.synchronize());

    int32_t words[kOutWords];
    std::memcpy(words, host, sizeof(words));
    const uint32_t nk = words[0] < 0 ? 0u : std::min<uint32_t>(static_cast<uint32_t>(words[0]), std::min(k_req, kDFlashTopK));
    float          probs[kDFlashTopK] = {};
    for (uint32_t i = 0; i < nk; ++i) probs[i] = std::bit_cast<float>(words[kOutProbsWord + i]);
    // Cumulative confidence cut (cum_cut convention: cum *= prob[i]; stop when cum < conf_cut); keep >= 1 when asked; never
    // beyond block_size - 1. `out->probs` keeps the selector's per-step probabilities.
    const uint32_t k = dflash_detail::adaptive_k(probs, nk, cfg.block_size - 1u, conf_cut, keep_min_one);
    out->k = k;
    for (uint32_t i = 0; i < k; ++i) {
        out->ids[i]   = words[kOutIdsWord + i];
        out->probs[i] = probs[i];
    }
    out->from_suffix = false;
    return Status::Ok();
}

bool Qwen4DFlashDrafter::try_suffix_propose(const std::vector<int32_t>& history, uint32_t k_max, Qwen4DFlashProposal* out) const {
    if (out == nullptr) return false;
    *out = Qwen4DFlashProposal{};
    int32_t ids[kDFlashMaxBlock] = {};
    const dflash_detail::SuffixMatch r = dflash_detail::suffix_lookup(std::span<const int32_t>(history.data(), history.size()), k_max,
                                                                       impl_->cfg.block_size, impl_->suffix_enabled, ids);
    if (r.n == 0u) return false;
    out->k = r.n;
    for (uint32_t i = 0; i < r.n; ++i) {
        out->ids[i]   = ids[i];
        out->probs[i] = 1.0f;
    }
    out->from_suffix = true;
    return true;
}

} // namespace stator::qwen4
