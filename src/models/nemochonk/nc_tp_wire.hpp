#pragma once

// src/models/nemochonk/nc_tp_wire.hpp — TP=2 control wire of the NemoChonk engine (pure C++20, header-only).
// Rank 0 broadcasts a TpHeader (+ payload) per command and rank 1 replays it. Every count a peer sends is checked here
// before it sizes an allocation, indexes a fixed array or reaches a kernel; a violation is fatal for the TP group.

#include "nc_constants.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace stator::nemochonk {

inline constexpr uint32_t kTpMagic = 0x4E435450u;  // "NCTP"

enum class TpCmdKind : uint32_t {
    Stop               = 0,
    Submit             = 1,
    Logprobs           = 2,
    DebugGen           = 3,
    SetAbFlags         = 4,
    CbAdmit            = 5,
    CbSingleMtp        = 6,
    CbBatchDecode      = 7,
    CbRelease          = 8,
    CbAdmitBatch       = 9,
    CbSingleSampledMtp = 10,
    Noop               = 11,  // idle heartbeat: keeps rank 1 inside its control timeout
};

struct TpSampledVerifyWire {
    uint32_t matched    = 0;
    uint32_t next_k     = 0;
    int32_t  emitted[4] = {0, 0, 0, 0};
};
static_assert(std::is_trivially_copyable_v<TpSampledVerifyWire>, "TpSampledVerifyWire POD");

struct TpMorphDraftWire {
    uint32_t count     = 0;
    int32_t  drafts[4] = {0, 0, 0, 0};
};
static_assert(std::is_trivially_copyable_v<TpMorphDraftWire>, "TpMorphDraftWire POD");

struct TpCbAdmitWire {
    uint32_t slot      = 0;
    uint32_t n_prompt  = 0;
    uint32_t max_new   = 0;
    uint8_t  is_greedy = 0;
    uint8_t  use_mtp   = 0;
    uint8_t  pad[2]    = {0, 0};
};
static_assert(std::is_trivially_copyable_v<TpCbAdmitWire>, "TpCbAdmitWire POD");

struct TpCbAdmitBatchItemWire {
    uint32_t slot     = 0;
    uint32_t n_prompt = 0;
};
static_assert(std::is_trivially_copyable_v<TpCbAdmitBatchItemWire>, "TpCbAdmitBatchItemWire POD");

struct TpCbAdmitBatchHeaderWire {
    uint32_t count      = 0;
    uint32_t all_greedy = 0;
};
static_assert(std::is_trivially_copyable_v<TpCbAdmitBatchHeaderWire>, "TpCbAdmitBatchHeaderWire POD");

struct TpCbSingleMtpWire {
    uint32_t slot           = 0;
    uint32_t cur_pos        = 0;
    int32_t  cur_tok        = 0;
    uint32_t k_draft        = 0;
    uint32_t next_k_want    = 0;
    uint32_t max_new_rem    = 0;
    int32_t  drafts[4]      = {0, 0, 0, 0};
};
static_assert(std::is_trivially_copyable_v<TpCbSingleMtpWire>, "TpCbSingleMtpWire POD");

struct TpCbBatchDecodeWire {
    uint32_t batch      = 0;
    uint32_t all_greedy = 0;
    uint32_t slots[kNcMaxBatchSeqs]{};
    uint32_t pos[kNcMaxBatchSeqs]{};
    int32_t  toks[kNcMaxBatchSeqs]{};
};
static_assert(std::is_trivially_copyable_v<TpCbBatchDecodeWire>, "TpCbBatchDecodeWire POD");

struct TpHeader {
    uint32_t magic       = kTpMagic;
    uint32_t kind        = 0;
    uint32_t payload_len = 0;
    uint32_t aux0        = 0;
    uint32_t aux1        = 0;
    uint32_t aux2        = 0;
    uint32_t reserved[62]{};
};
// Both ranks check the size of every control broadcast. The header is larger than any message exchanged inside a command
// (at most kNcMaxBatchSeqs tokens), so a rank that left a command early meets a size error, never a misread message.
static_assert(sizeof(TpHeader) == 272u && sizeof(TpHeader) > kNcMaxBatchSeqs * sizeof(int32_t) &&
              sizeof(TpHeader) > sizeof(TpSampledVerifyWire), "TpHeader size must be unique");
static_assert(std::is_trivially_copyable_v<TpHeader>, "TpHeader POD");

struct TpSubmitWire {
    uint64_t request_id    = 0;
    uint32_t n_prompt      = 0;
    uint32_t n_stops       = 0;
    uint32_t n_bias        = 0;
    uint32_t max_tokens    = 0;
    float    temperature   = 0.0f;
    float    top_p         = 1.0f;
    int32_t  top_k         = 0;
    float    min_p         = 0.0f;
    uint64_t seed          = 0;
    uint8_t  has_seed      = 0;
    uint8_t  ignore_eos    = 0;
    uint8_t  pad[2]        = {0, 0};  // pad[0]: not device-greedy (logit_bias or think guard)
    uint32_t min_tokens    = 0;
};
static_assert(std::is_trivially_copyable_v<TpSubmitWire>, "TpSubmitWire POD");

// next-k word of CbSingleMtp: a flag bit, or the number of neural drafts to produce.
inline constexpr uint32_t kCbMtpDeferBit   = 0x80000000u;  // bypass draft, MTP catch-up stays deferred
inline constexpr uint32_t kCbMtpCatchupBit = 0x40000000u;  // bypass draft, deferred MTP rows are flushed now

// Sent in place of a step result when rank 0's step failed, so rank 1 never waits for a message that will not come.
inline constexpr uint32_t kTpStepFailed    = 0xFFFFFFFFu;  // nk word / TpSampledVerifyWire::matched
inline constexpr int32_t  kTpTokenFailed   = std::numeric_limits<int32_t>::min();

inline constexpr uint32_t kTpMaxStops = 4096u;
inline constexpr uint32_t kTpMaxBias  = 4096u;

struct TpBiasWire {
    int32_t id   = 0;
    float   bias = 0.0f;
};
static_assert(sizeof(TpBiasWire) == 8u && std::is_trivially_copyable_v<TpBiasWire>, "TpBiasWire POD");

struct TpLimits {
    uint32_t max_model_len  = 0;
    uint32_t num_slots      = 0;
    uint32_t vocab          = 0;
    uint32_t debug_opts_len = 0;  // sizeof(NcDebugOptions)
};

inline bool tp_header_ok(const TpHeader& h, const TpLimits& lim) noexcept {
    if (h.magic != kTpMagic) return false;
    const uint64_t n       = h.payload_len;
    const uint64_t ctx     = uint64_t(lim.max_model_len) * 4u;
    const auto     between = [n](uint64_t lo, uint64_t hi) { return n >= lo && n <= hi; };
    switch (static_cast<TpCmdKind>(h.kind)) {
    case TpCmdKind::Stop:
    case TpCmdKind::SetAbFlags:
    case TpCmdKind::Noop: return n == 0u;
    case TpCmdKind::CbRelease: return n == 0u && h.aux0 < lim.num_slots;
    case TpCmdKind::Submit:
        return between(sizeof(TpSubmitWire) + 4u,
                       sizeof(TpSubmitWire) + ctx + uint64_t(kTpMaxStops) * 4u + uint64_t(kTpMaxBias) * sizeof(TpBiasWire));
    case TpCmdKind::Logprobs: return between(4u, ctx) && n % 4u == 0u;
    case TpCmdKind::DebugGen:
        return between(uint64_t(lim.debug_opts_len) + 4u, lim.debug_opts_len + ctx) && (n - lim.debug_opts_len) % 4u == 0u;
    case TpCmdKind::CbAdmit: return between(sizeof(TpCbAdmitWire) + 4u, sizeof(TpCbAdmitWire) + ctx);
    case TpCmdKind::CbAdmitBatch:
        return between(sizeof(TpCbAdmitBatchHeaderWire) + sizeof(TpCbAdmitBatchItemWire) + 4u,
                       sizeof(TpCbAdmitBatchHeaderWire) +
                           uint64_t(kNcMaxBatchSeqs) * (sizeof(TpCbAdmitBatchItemWire) + ctx));
    case TpCmdKind::CbSingleMtp:
    case TpCmdKind::CbSingleSampledMtp: return n == sizeof(TpCbSingleMtpWire);
    case TpCmdKind::CbBatchDecode: return n == sizeof(TpCbBatchDecodeWire);
    }
    return false;  // unknown kind
}

inline bool tp_token_ok(int32_t t, const TpLimits& lim) noexcept {
    return t >= 0 && static_cast<uint32_t>(t) < lim.vocab;
}

inline bool tp_single_mtp_ok(const TpCbSingleMtpWire& m, const TpLimits& lim) noexcept {
    if (m.slot >= lim.num_slots || m.k_draft > kNcMtpMaxDepth || !tp_token_ok(m.cur_tok, lim)) return false;
    if (uint64_t(m.cur_pos) + 1u + m.k_draft > lim.max_model_len) return false;
    for (uint32_t j = 0; j < m.k_draft; ++j) {
        if (!tp_token_ok(m.drafts[j], lim)) return false;
    }
    return true;
}

inline bool tp_next_k_ok(uint32_t nk) noexcept {
    return nk <= kNcMtpMaxDepth || nk == kCbMtpDeferBit || nk == kCbMtpCatchupBit;
}

inline bool tp_sampled_verify_ok(const TpSampledVerifyWire& v, uint32_t k_draft, const TpLimits& lim) noexcept {
    if (v.matched > k_draft || v.matched > kNcMtpMaxDepth || v.next_k > kNcMtpMaxDepth) return false;
    for (uint32_t j = 0; j <= v.matched; ++j) {
        if (!tp_token_ok(v.emitted[j], lim)) return false;
    }
    return true;
}

inline bool tp_batch_decode_ok(const TpCbBatchDecodeWire& b, const TpLimits& lim) noexcept {
    if (b.batch < 1u || b.batch > kNcMaxBatchSeqs || b.batch > lim.num_slots) return false;
    for (uint32_t i = 0; i < b.batch; ++i) {
        if (b.slots[i] >= lim.num_slots || b.pos[i] >= lim.max_model_len || !tp_token_ok(b.toks[i], lim)) return false;
        for (uint32_t j = 0; j < i; ++j) {
            if (b.slots[j] == b.slots[i]) return false;
        }
    }
    return true;
}

// Payload parsers: false unless every count is in range and the sections add up to exactly `p.size()` bytes.
inline bool tp_parse_admit(std::span<const uint8_t> p, const TpLimits& lim, TpCbAdmitWire* w,
                           std::vector<int32_t>* prompt) {
    if (p.size() < sizeof(*w)) return false;
    std::memcpy(w, p.data(), sizeof(*w));
    if (w->slot >= lim.num_slots || w->n_prompt == 0u || w->n_prompt > lim.max_model_len ||
        w->max_new > lim.max_model_len || p.size() != sizeof(*w) + uint64_t(w->n_prompt) * 4u) {
        return false;
    }
    prompt->resize(w->n_prompt);
    std::memcpy(prompt->data(), p.data() + sizeof(*w), size_t(w->n_prompt) * 4u);
    return true;
}

struct TpBatchAdmit {
    TpCbAdmitBatchHeaderWire          hdr;
    std::vector<uint32_t>             slots;
    std::vector<std::vector<int32_t>> prompts;
};

inline bool tp_parse_admit_batch(std::span<const uint8_t> p, const TpLimits& lim, TpBatchAdmit* out) {
    if (p.size() < sizeof(out->hdr)) return false;
    std::memcpy(&out->hdr, p.data(), sizeof(out->hdr));
    const uint32_t B = out->hdr.count;
    if (B < 1u || B > kNcMaxBatchSeqs || B > lim.num_slots) return false;
    size_t off = sizeof(out->hdr);
    if (p.size() - off < size_t(B) * sizeof(TpCbAdmitBatchItemWire)) return false;
    std::vector<TpCbAdmitBatchItemWire> items(B);
    std::memcpy(items.data(), p.data() + off, size_t(B) * sizeof(TpCbAdmitBatchItemWire));
    off += size_t(B) * sizeof(TpCbAdmitBatchItemWire);
    uint64_t total = 0u;
    for (uint32_t i = 0; i < B; ++i) {
        if (items[i].slot >= lim.num_slots || items[i].n_prompt == 0u || items[i].n_prompt > lim.max_model_len) return false;
        for (uint32_t j = 0; j < i; ++j) {
            if (items[j].slot == items[i].slot) return false;
        }
        total += items[i].n_prompt;
    }
    if (p.size() - off != total * 4u) return false;
    out->slots.clear();
    out->prompts.clear();
    for (const TpCbAdmitBatchItemWire& it : items) {
        std::vector<int32_t> toks(it.n_prompt);
        std::memcpy(toks.data(), p.data() + off, size_t(it.n_prompt) * 4u);
        off += size_t(it.n_prompt) * 4u;
        out->slots.push_back(it.slot);
        out->prompts.push_back(std::move(toks));
    }
    return true;
}

struct TpSubmit {
    TpSubmitWire                           w;
    std::vector<int32_t>                   prompt;
    std::vector<int32_t>                   stops;
    std::vector<std::pair<int32_t, float>> bias;
};

inline std::vector<uint8_t> tp_pack_submit(TpSubmitWire w, std::span<const int32_t> prompt, std::span<const int32_t> stops,
                                           std::span<const std::pair<int32_t, float>> bias) {
    w.n_prompt = static_cast<uint32_t>(prompt.size());
    w.n_stops  = static_cast<uint32_t>(stops.size());
    w.n_bias   = static_cast<uint32_t>(bias.size());
    std::vector<uint8_t> out(sizeof(w) + prompt.size_bytes() + stops.size_bytes() + bias.size() * sizeof(TpBiasWire));
    uint8_t*             p = out.data();
    std::memcpy(p, &w, sizeof(w));
    p += sizeof(w);
    if (!prompt.empty()) std::memcpy(p, prompt.data(), prompt.size_bytes());
    p += prompt.size_bytes();
    if (!stops.empty()) std::memcpy(p, stops.data(), stops.size_bytes());
    p += stops.size_bytes();
    for (const auto& [id, b] : bias) {
        const TpBiasWire e{id, b};
        std::memcpy(p, &e, sizeof(e));
        p += sizeof(e);
    }
    return out;
}

inline bool tp_parse_submit(std::span<const uint8_t> p, const TpLimits& lim, TpSubmit* out) {
    TpSubmitWire& w = out->w;
    if (p.size() < sizeof(w)) return false;
    std::memcpy(&w, p.data(), sizeof(w));
    if (w.n_prompt == 0u || w.n_prompt > lim.max_model_len || w.n_stops > kTpMaxStops || w.n_bias > kTpMaxBias) return false;
    const uint64_t want = sizeof(w) + (uint64_t(w.n_prompt) + w.n_stops) * 4u + uint64_t(w.n_bias) * sizeof(TpBiasWire);
    if (p.size() != want) return false;
    size_t off = sizeof(w);
    out->prompt.resize(w.n_prompt);
    std::memcpy(out->prompt.data(), p.data() + off, size_t(w.n_prompt) * 4u);
    off += size_t(w.n_prompt) * 4u;
    out->stops.resize(w.n_stops);
    if (w.n_stops > 0u) std::memcpy(out->stops.data(), p.data() + off, size_t(w.n_stops) * 4u);
    off += size_t(w.n_stops) * 4u;
    out->bias.clear();
    for (uint32_t i = 0; i < w.n_bias; ++i, off += sizeof(TpBiasWire)) {
        TpBiasWire e{};
        std::memcpy(&e, p.data() + off, sizeof(e));
        out->bias.emplace_back(e.id, e.bias);
    }
    return true;
}

}  // namespace stator::nemochonk
