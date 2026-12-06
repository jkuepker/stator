// src/server/metrics.cpp — Prometheus `/metrics` serializer (`localeval`-compliant)
//
// Emits vLLM-compatible gauges & counters read by `localeval` (`client.py`, `protocol.py`, `agent.py`):
//   - Always: `vllm:num_requests_running`, `vllm:num_requests_waiting`,
//             `vllm:prompt_tokens_total`, `vllm:generation_tokens_total`,
//             `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`.
//   - ONLY when `snap.spec_enabled == true` (CRITICAL: omitted when false so `localeval`
//     `ENGINES["vllm"]` `absent_is_off: True` classifies plain lane and grants `lane-counters`!):
//             `vllm:spec_decode_num_draft_tokens_total`,
//             `vllm:spec_decode_num_accepted_tokens_total`,
//             `vllm:spec_decode_num_drafts_total`.
//   - Always: `stator_*` telemetry (never collides with `localeval` ENGINES prefixes);
//             `stator_ple_gather_seconds` is emitted only when `snap.ple_gather_seconds >= 0.0`.
//   - Info gauge: `stator_model_info{family="inkling2|qwen4",format="v1|v2"} 1` (appended last).

#include "server_internal.hpp"

#include <fmt/format.h>

#include <cmath>
#include <string>

namespace stator::server {
namespace {

double safe_finite(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

void append_u64_metric(std::string* out,
                       const char* name,
                       const char* type,
                       const char* help,
                       uint64_t value) {
    fmt::format_to(std::back_inserter(*out),
                   "# HELP {} {}\n"
                   "# TYPE {} {}\n"
                   "{} {}\n",
                   name, help, name, type, name, value);
}

void append_f64_metric(std::string* out,
                       const char* name,
                       const char* type,
                       const char* help,
                       double value) {
    fmt::format_to(std::back_inserter(*out),
                   "# HELP {} {}\n"
                   "# TYPE {} {}\n"
                   "{} {:.6f}\n",
                   name, help, name, type, name, safe_finite(value));
}

} // namespace

std::string format_prometheus_metrics(const PrometheusSnapshot& snap) {
    std::string out;
    out.reserve(2048);

    // Always-present vLLM-compatible gauges & counters.
    append_u64_metric(&out, "vllm:num_requests_running", "gauge",
                      "Number of requests currently running on GPU.",
                      snap.requests_running);
    append_u64_metric(&out, "vllm:num_requests_waiting", "gauge",
                      "Number of requests waiting to be processed.",
                      snap.requests_waiting);
    append_u64_metric(&out, "vllm:prompt_tokens_total", "counter",
                      "Number of prefill tokens processed.",
                      snap.prompt_tokens_total);
    append_u64_metric(&out, "vllm:generation_tokens_total", "counter",
                      "Number of generation tokens processed.",
                      snap.generation_tokens_total);
    append_u64_metric(&out, "vllm:prefix_cache_hits_total", "counter",
                      "Prefix cache hits, in terms of number of cached tokens.",
                      snap.prefix_cache_hits_total);
    append_u64_metric(&out, "vllm:prefix_cache_queries_total", "counter",
                      "Prefix cache queries, in terms of number of queried tokens.",
                      snap.prefix_cache_queries_tot);

    // Conditional speculative decoding counters: emitted ONLY when spec_enabled == true!
    if (snap.spec_enabled) {
        append_u64_metric(&out, "vllm:spec_decode_num_draft_tokens_total", "counter",
                          "Number of speculative draft tokens proposed.",
                          snap.spec_draft_tokens_total);
        append_u64_metric(&out, "vllm:spec_decode_num_accepted_tokens_total", "counter",
                          "Number of speculative draft tokens accepted.",
                          snap.spec_accepted_total);
        append_u64_metric(&out, "vllm:spec_decode_num_drafts_total", "counter",
                          "Number of speculative verification passes executed.",
                          snap.spec_drafts_total);
    }

    // Stator-specific internal telemetry (`stator_*` prefix).
    append_u64_metric(&out, "stator_suffix_draft_tokens_total", "counter",
                      "Stage-0 Suffix Automaton proposed tokens.",
                      snap.suffix_draft_tokens_tot);
    append_u64_metric(&out, "stator_suffix_accepted_tokens_total", "counter",
                      "Stage-0 Suffix Automaton accepted tokens.",
                      snap.suffix_accepted_tot);
    append_u64_metric(&out, "stator_ssd_cache_hits_total", "counter",
                      "Number of NVMe SSD prefix cache hits.",
                      snap.ssd_cache_hits_total);
    append_u64_metric(&out, "stator_ssd_cache_read_bytes_total", "counter",
                      "Total bytes read from NVMe SSD prefix cache.",
                      snap.ssd_cache_read_bytes_tot);
    append_f64_metric(&out, "stator_ssd_cache_read_seconds_total", "counter",
                      "Cumulative seconds spent reading from NVMe SSD prefix cache.",
                      snap.ssd_cache_read_secs_tot);
    append_u64_metric(&out, "stator_kv_blocks_used", "gauge",
                      "Currently allocated paged full-attention KV blocks.",
                      snap.kv_pages_used);
    append_u64_metric(&out, "stator_kv_blocks_total", "gauge",
                      "Total paged full-attention KV blocks in pool.",
                      snap.kv_pages_total);
    append_f64_metric(&out, "stator_gpu_step_seconds", "counter",
                      "Cumulative GPU execution step seconds.",
                      snap.gpu_step_seconds_sum);
    append_u64_metric(&out, "stator_gpu_step_count_total", "counter",
                      "Total GPU execution steps completed.",
                      snap.gpu_step_count);
    if (snap.ple_gather_seconds >= 0.0) {
        append_f64_metric(&out, "stator_ple_gather_seconds", "counter",
                          "Total seconds spent gathering unwired embedding rows on CPU",
                          snap.ple_gather_seconds);
    }

    return out;
}

std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version) {
    std::string out = format_prometheus_metrics(snap);
    std::string family(model_family.empty() ? std::string_view("unknown") : model_family);
    for (char& c : family) {
        if (c == '"' || c == '\\' || c == '\n') c = '_';
    }
    fmt::format_to(std::back_inserter(out),
                   "# HELP stator_model_info Served model family and bundle format version.\n"
                   "# TYPE stator_model_info gauge\n"
                   "stator_model_info{{family=\"{}\",format=\"v{}\"}} 1\n",
                   family, bundle_format_version);
    return out;
}

} // namespace stator::server
