// src/server/openai_api.cpp — OpenAI & `localeval`-Compliant HTTP/SSE API Router
//
// Implements all endpoints & contracts from `docs/research/runtime-and-bench-plan.md` §4:
//   - GET  /health
//   - GET  /v1/models (mandatory `max_model_len`, `root`, `owned_by`)
//   - GET  /metrics   (`vllm:*` + conditional `vllm:spec_decode_*` + `stator_*`)
//   - GET  /slots     (llama.cpp-compatible slot status)
//   - GET  /server_info, /get_server_info, /props, /version
//   - POST /v1/chat/completions (zero-buffering SSE, reasoning/tool parser, explicit `cached_tokens`,
//                                `timings`, `system_fingerprint`, `response_format`, `logit_bias`,
//                                `ignore_eos`, `min_tokens`, `seed`, `reasoning_effort`)
//   - POST /v1/completions (supports `prompt` as `list[int]` raw token IDs + `prompt_logprobs: K`
//                           for `localeval accuracy` KL21 gate, plus standard streaming/non-streaming)

#include "server_internal.hpp"
#include "../tokenizer/tokenizer_internal.hpp"

#include <fmt/format.h>
#include <simdjson.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stator::server {
namespace {

using Clock = std::chrono::steady_clock;

int64_t current_unix_seconds() noexcept {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void set_error(HttpResponse* resp, int status, std::string_view type, std::string_view message) {
    resp->status = status;
    resp->content_type = "application/json; charset=utf-8";
    std::string out;
    out.append("{\"error\":{\"message\":");
    detail::append_json_string(message, &out);
    out.append(",\"type\":");
    detail::append_json_string(type, &out);
    out.append(",\"code\":null}}");
    resp->body = std::move(out);
}

int status_to_http(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok:              return 200;
        case ErrorCode::InvalidArgument: return 400;
        case ErrorCode::ContextOverflow: return 400;
        case ErrorCode::Unsupported:     return 400;
        case ErrorCode::Busy:            return 503;
        case ErrorCode::OutOfMemory:     return 503;
        default:                         return 500;
    }
}

const char* finish_reason_str(FinishReason r, bool had_tool_calls) noexcept {
    switch (r) {
        case FinishReason::Length:    return "length";
        case FinishReason::ToolCalls: return "tool_calls";
        case FinishReason::Stop:      return had_tool_calls ? "tool_calls" : "stop";
        case FinishReason::Cancelled: return "stop";
        case FinishReason::Error:     return "stop";
        case FinishReason::None:      return "stop";
    }
    return "stop";
}

bool get_number_as_double(simdjson::dom::element el, double* out) noexcept {
    switch (el.type()) {
        case simdjson::dom::element_type::DOUBLE:
            *out = el.get_double().value();
            return true;
        case simdjson::dom::element_type::INT64:
            *out = static_cast<double>(el.get_int64().value());
            return true;
        case simdjson::dom::element_type::UINT64:
            *out = static_cast<double>(el.get_uint64().value());
            return true;
        default:
            return false;
    }
}

bool get_int_nonneg(simdjson::dom::element el, uint64_t* out) noexcept {
    if (el.type() == simdjson::dom::element_type::UINT64) {
        *out = el.get_uint64().value();
        return true;
    }
    if (el.type() == simdjson::dom::element_type::INT64) {
        int64_t v = el.get_int64().value();
        if (v < 0) return false;
        *out = static_cast<uint64_t>(v);
        return true;
    }
    return false;
}

void append_usage_and_timings_fields(std::string* out,
                                     uint32_t prompt_tokens,
                                     uint32_t cached_tokens,
                                     uint32_t completion_tokens,
                                     uint32_t reasoning_tokens,
                                     double prompt_ms,
                                     double decode_ms) {
    const uint32_t total_tokens = prompt_tokens + completion_tokens;
    const uint32_t uncached = (prompt_tokens >= cached_tokens) ? (prompt_tokens - cached_tokens) : 0u;
    const double prompt_tps = (prompt_ms > 0.0)
                                  ? (static_cast<double>(uncached > 0 ? uncached : prompt_tokens) * 1000.0 / prompt_ms)
                                  : 0.0;
    const double decode_tps = (decode_ms > 0.0 && completion_tokens > 0)
                                  ? (static_cast<double>(completion_tokens) * 1000.0 / decode_ms)
                                  : 0.0;

    fmt::format_to(
        std::back_inserter(*out),
        ",\"usage\":{{"
        "\"prompt_tokens\":{},"
        "\"completion_tokens\":{},"
        "\"total_tokens\":{},"
        "\"prompt_tokens_details\":{{\"cached_tokens\":{}}},"
        "\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}"
        "}},"
        "\"timings\":{{"
        "\"prompt_n\":{},"
        "\"prompt_ms\":{:.3f},"
        "\"prompt_per_second\":{:.2f},"
        "\"predicted_n\":{},"
        "\"predicted_ms\":{:.3f},"
        "\"predicted_per_second\":{:.2f}"
        "}}",
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cached_tokens,
        reasoning_tokens,
        prompt_tokens,
        std::isfinite(prompt_ms) ? prompt_ms : 0.0,
        std::isfinite(prompt_tps) ? prompt_tps : 0.0,
        completion_tokens,
        std::isfinite(decode_ms) ? decode_ms : 0.0,
        std::isfinite(decode_tps) ? decode_tps : 0.0);
}

// Parse common OpenAI sampling fields from request object.
Status parse_sampling_params(simdjson::dom::object root,
                             uint32_t max_model_len,
                             uint32_t vocab_size_real,
                             SamplingParams* out,
                             std::vector<std::string>* out_stop_strings) {
    simdjson::dom::element el;
    double dv = 0.0;
    uint64_t uv = 0;

    if (root["temperature"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_number_as_double(el, &dv) || dv < 0.0) {
            return Status::Err(ErrorCode::InvalidArgument, "temperature must be a non-negative number");
        }
        out->temperature = static_cast<float>(dv);
    }
    if (root["top_p"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_number_as_double(el, &dv) || dv <= 0.0 || dv > 1.0) {
            return Status::Err(ErrorCode::InvalidArgument, "top_p must be in (0, 1]");
        }
        out->top_p = static_cast<float>(dv);
    }
    if (root["top_k"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        int64_t iv = 0;
        if (el.get_int64().get(iv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "top_k must be an integer");
        }
        out->top_k = (iv < 0) ? 0 : static_cast<int32_t>(iv);
    }
    if (root["min_p"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_number_as_double(el, &dv) || dv < 0.0 || dv > 1.0) {
            return Status::Err(ErrorCode::InvalidArgument, "min_p must be in [0, 1]");
        }
        out->min_p = static_cast<float>(dv);
    }
    if (root["seed"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        int64_t sv = 0;
        uint64_t usv = 0;
        if (el.get_uint64().get(usv) == simdjson::SUCCESS) {
            out->seed = usv;
            out->has_seed = true;
        } else if (el.get_int64().get(sv) == simdjson::SUCCESS) {
            out->seed = static_cast<uint64_t>(sv);
            out->has_seed = true;
        } else {
            return Status::Err(ErrorCode::InvalidArgument, "seed must be an integer");
        }
    }
    // Support both max_tokens and OpenAI's newer max_completion_tokens alias.
    bool got_max = false;
    if (root["max_completion_tokens"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_int_nonneg(el, &uv)) {
            return Status::Err(ErrorCode::InvalidArgument, "max_completion_tokens must be >= 0");
        }
        out->max_tokens = static_cast<uint32_t>(std::min<uint64_t>(uv, max_model_len));
        got_max = true;
    }
    if (!got_max && root["max_tokens"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_int_nonneg(el, &uv)) {
            return Status::Err(ErrorCode::InvalidArgument, "max_tokens must be >= 0");
        }
        out->max_tokens = static_cast<uint32_t>(std::min<uint64_t>(uv, max_model_len));
    }
    if (root["min_tokens"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_int_nonneg(el, &uv)) {
            return Status::Err(ErrorCode::InvalidArgument, "min_tokens must be >= 0");
        }
        out->min_tokens = static_cast<uint32_t>(std::min<uint64_t>(uv, max_model_len));
    }
    if (root["ignore_eos"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        bool bv = false;
        if (el.get_bool().get(bv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "ignore_eos must be a boolean");
        }
        out->ignore_eos = bv;
    }
    if (root["stop_token_ids"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        simdjson::dom::array arr;
        if (el.get_array().get(arr) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "stop_token_ids must be an array");
        }
        for (simdjson::dom::element item : arr) {
            int64_t tid = 0;
            if (item.get_int64().get(tid) == simdjson::SUCCESS && tid >= 0) {
                out->stop_token_ids.push_back(static_cast<int32_t>(tid));
            }
        }
    }
    if (root["logit_bias"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        simdjson::dom::object bias_obj;
        if (el.get_object().get(bias_obj) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "logit_bias must be an object");
        }
        for (auto kv : bias_obj) {
            int32_t tid = -1;
            try {
                tid = std::stoi(std::string(kv.key));
            } catch (...) {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "logit_bias key must be an integer token ID string");
            }
            double bias = 0.0;
            if (!get_number_as_double(kv.value, &bias)) {
                return Status::Err(ErrorCode::InvalidArgument, "logit_bias value must be numeric");
            }
            if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_size_real) {
                out->logit_bias.emplace_back(tid, static_cast<float>(bias));
            }
        }
    }
    if (out_stop_strings && root["stop"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (el.type() == simdjson::dom::element_type::STRING) {
            std::string_view sv = el.get_string().value();
            if (!sv.empty()) out_stop_strings->emplace_back(sv);
        } else if (el.type() == simdjson::dom::element_type::ARRAY) {
            simdjson::dom::array arr;
            if (el.get_array().get(arr) == simdjson::SUCCESS) {
                for (simdjson::dom::element s : arr) {
                    std::string_view sv;
                    if (s.get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
                        out_stop_strings->emplace_back(sv);
                    }
                }
            }
        }
    }
    return Status::Ok();
}

// Parse OpenAI `response_format` -> schema JSON string (empty when unconstrained).
Status parse_response_format(simdjson::dom::object root,
                             const Tokenizer& tokenizer,
                             std::string* out_schema) {
    simdjson::dom::element rf_el;
    if (root["response_format"].get(rf_el) != simdjson::SUCCESS ||
        rf_el.type() == simdjson::dom::element_type::NULL_VALUE) {
        return Status::Ok();
    }
    simdjson::dom::object rf_obj;
    if (rf_el.get_object().get(rf_obj) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "response_format must be an object");
    }
    std::string_view rtype;
    if (rf_obj["type"].get_string().get(rtype) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "response_format.type is required");
    }
    if (rtype == "text") {
        return Status::Ok();
    }
    if (rtype == "json_object") {
        *out_schema = R"({"type":"object"})";
        return Status::Ok();
    }
    if (rtype == "json_schema") {
        simdjson::dom::object js_obj;
        if (rf_obj["json_schema"].get_object().get(js_obj) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "response_format.json_schema must be an object");
        }
        simdjson::dom::element schema_el;
        if (js_obj["schema"].get(schema_el) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "response_format.json_schema.schema is required");
        }
        std::string schema_str = simdjson::minify(schema_el);
        // Validate eagerly so unsupported/malformed schemas return clean HTTP 400.
        std::unique_ptr<JsonSchemaGrammar> check;
        Status st = JsonSchemaGrammar::compile(tokenizer, schema_str, &check);
        if (!st.ok()) return st;
        *out_schema = std::move(schema_str);
        return Status::Ok();
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "Unsupported response_format.type: " + std::string(rtype));
}

// Parse `reasoning_effort` & `enable_thinking` from `chat_template_kwargs` and top-level body.
Status parse_thinking_options(simdjson::dom::object root, ChatRenderOptions* opts) {
    auto apply_effort = [&](simdjson::dom::element el) -> Status {
        if (el.type() == simdjson::dom::element_type::NULL_VALUE) return Status::Ok();
        if (el.type() == simdjson::dom::element_type::STRING) {
            opts->reasoning_effort_str = std::string(el.get_string().value());
            opts->reasoning_effort_num.reset();
            return Status::Ok();
        }
        double d = 0.0;
        if (get_number_as_double(el, &d)) {
            opts->reasoning_effort_num = d;
            opts->reasoning_effort_str.reset();
            return Status::Ok();
        }
        return Status::Err(ErrorCode::InvalidArgument, "reasoning_effort must be a string or number");
    };

    bool has_explicit_effort = false;
    std::optional<bool> enable_thinking;

    // Top-level fields first (lower precedence than chat_template_kwargs).
    simdjson::dom::element el;
    if (root["enable_thinking"].get(el) == simdjson::SUCCESS &&
        el.type() == simdjson::dom::element_type::BOOL) {
        enable_thinking = el.get_bool().value();
    }
    if (root["reasoning_effort"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        Status st = apply_effort(el);
        if (!st.ok()) return st;
        has_explicit_effort = true;
    }

    // chat_template_kwargs overrides top-level if specified.
    simdjson::dom::object kwargs;
    if (root["chat_template_kwargs"].get_object().get(kwargs) == simdjson::SUCCESS) {
        if (kwargs["enable_thinking"].get(el) == simdjson::SUCCESS &&
            el.type() == simdjson::dom::element_type::BOOL) {
            enable_thinking = el.get_bool().value();
        }
        if (kwargs["reasoning_effort"].get(el) == simdjson::SUCCESS &&
            el.type() != simdjson::dom::element_type::NULL_VALUE) {
            Status st = apply_effort(el);
            if (!st.ok()) return st;
            has_explicit_effort = true;
        }
    }

    // v2: forwarded to the family template. Inkling maps `false` without an explicit effort to "none"
    // (v0.18.0 behaviour, now in templates/inkling2_template.cpp); Qwen4 reads it via THINKING_MAPPING.
    (void)has_explicit_effort;
    opts->enable_thinking = enable_thinking;
    return Status::Ok();
}

// Parse OpenAI `messages[]` array into `std::vector<ChatMessage>`.
Status parse_chat_messages(simdjson::dom::object root, std::vector<ChatMessage>* out_msgs) {
    simdjson::dom::array arr;
    if (root["messages"].get_array().get(arr) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "messages must be a JSON array");
    }
    out_msgs->clear();
    for (simdjson::dom::element m_el : arr) {
        simdjson::dom::object m;
        if (m_el.get_object().get(m) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "each message must be a JSON object");
        }
        std::string_view role_sv;
        if (m["role"].get_string().get(role_sv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "message.role is required");
        }
        ChatMessage cm;
        // Map OpenAI "developer" role alias to "system" cleanly.
        cm.role = (role_sv == "developer") ? "system" : std::string(role_sv);

        simdjson::dom::element c_el;
        if (m["content"].get(c_el) == simdjson::SUCCESS &&
            c_el.type() != simdjson::dom::element_type::NULL_VALUE) {
            if (c_el.type() == simdjson::dom::element_type::STRING) {
                cm.content = std::string(c_el.get_string().value());
            } else if (c_el.type() == simdjson::dom::element_type::ARRAY) {
                simdjson::dom::array c_arr;
                if (c_el.get_array().get(c_arr) == simdjson::SUCCESS) {
                    for (simdjson::dom::element part : c_arr) {
                        if (part.type() == simdjson::dom::element_type::STRING) {
                            cm.content.append(part.get_string().value());
                        } else if (part.type() == simdjson::dom::element_type::OBJECT) {
                            simdjson::dom::object po;
                            if (part.get_object().get(po) != simdjson::SUCCESS) continue;
                            std::string_view ptype;
                            bool has_type = (po["type"].get_string().get(ptype) == simdjson::SUCCESS);
                            if (!has_type || ptype == "text" || ptype == "input_text") {
                                std::string_view txt;
                                if (po["text"].get_string().get(txt) == simdjson::SUCCESS) {
                                    cm.content.append(txt);
                                }
                            } else {
                                return Status::Err(ErrorCode::InvalidArgument,
                                                   "Unsupported multimodal content part type: " +
                                                       std::string(ptype));
                            }
                        }
                    }
                }
            }
        }

        std::string_view sv;
        if (m["reasoning_content"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.reasoning_content = std::string(sv);
        } else if (m["reasoning"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.reasoning_content = std::string(sv);
        }
        if (m["name"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.name = std::string(sv);
        }
        if (m["tool_call_id"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.tool_call_id = std::string(sv);
        }

        simdjson::dom::array tc_arr;
        if (m["tool_calls"].get_array().get(tc_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element tc_el : tc_arr) {
                simdjson::dom::object tc_obj;
                if (tc_el.get_object().get(tc_obj) != simdjson::SUCCESS) continue;
                ToolCallSpec spec;
                if (tc_obj["id"].get_string().get(sv) == simdjson::SUCCESS) {
                    spec.id = std::string(sv);
                }
                simdjson::dom::object fn_obj;
                if (tc_obj["function"].get_object().get(fn_obj) != simdjson::SUCCESS) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "tool_calls[].function must be an object");
                }
                if (fn_obj["name"].get_string().get(sv) != simdjson::SUCCESS) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "tool_calls[].function.name must be a string");
                }
                spec.name = std::string(sv);

                simdjson::dom::element args_el;
                if (fn_obj["arguments"].get(args_el) == simdjson::SUCCESS &&
                    args_el.type() != simdjson::dom::element_type::NULL_VALUE) {
                    if (args_el.type() == simdjson::dom::element_type::STRING) {
                        spec.arguments_json = std::string(args_el.get_string().value());
                    } else if (args_el.type() == simdjson::dom::element_type::OBJECT) {
                        spec.arguments_json = simdjson::minify(args_el);
                    } else {
                        return Status::Err(ErrorCode::InvalidArgument,
                                           "tool_calls[].function.arguments must be a JSON string or object");
                    }
                } else {
                    spec.arguments_json = "{}";
                }
                cm.tool_calls.push_back(std::move(spec));
            }
        }
        out_msgs->push_back(std::move(cm));
    }
    if (out_msgs->empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "messages array must not be empty");
    }
    return Status::Ok();
}

// Parse OpenAI `tools[]` declarations into `ChatRenderOptions::tools`.
Status parse_tool_declarations(simdjson::dom::object root, std::vector<ToolDeclaration>* out_tools) {
    // Honor `tool_choice: "none"` by hiding tool declarations (matches OpenAI & vLLM).
    std::string_view tc_str;
    if (root["tool_choice"].get_string().get(tc_str) == simdjson::SUCCESS && tc_str == "none") {
        return Status::Ok();
    }
    simdjson::dom::array arr;
    if (root["tools"].get_array().get(arr) != simdjson::SUCCESS) {
        return Status::Ok();
    }
    for (simdjson::dom::element t_el : arr) {
        simdjson::dom::object t_obj;
        if (t_el.get_object().get(t_obj) != simdjson::SUCCESS) continue;
        ToolDeclaration decl;
        std::string_view sv;
        if (t_obj["type"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            decl.type = std::string(sv);
        }
        simdjson::dom::object fn_obj = t_obj;
        simdjson::dom::object nested_fn;
        if (t_obj["function"].get_object().get(nested_fn) == simdjson::SUCCESS) {
            fn_obj = nested_fn;
        }
        if (fn_obj["name"].get_string().get(sv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "tool declaration requires function.name");
        }
        decl.name = std::string(sv);
        if (fn_obj["description"].get_string().get(sv) == simdjson::SUCCESS) {
            decl.description = std::string(sv);
        }
        simdjson::dom::element params_el;
        if (fn_obj["parameters"].get(params_el) == simdjson::SUCCESS &&
            params_el.type() != simdjson::dom::element_type::NULL_VALUE) {
            decl.parameters_json = simdjson::minify(params_el);
        } else {
            decl.parameters_json = "{}";
        }
        out_tools->push_back(std::move(decl));
    }
    return Status::Ok();
}

// Helper for checking string stop sequences on streaming content text.
struct StopSequenceFilter {
    std::vector<std::string> stops;
    size_t                   max_stop_len = 0;
    std::string              holdback;
    bool                     hit = false;

    explicit StopSequenceFilter(std::vector<std::string> s) : stops(std::move(s)) {
        for (const auto& x : stops) {
            max_stop_len = std::max(max_stop_len, x.size());
        }
    }

    bool active() const noexcept { return !stops.empty(); }

    // Process incoming text, returning the safe prefix that can be emitted now.
    std::string push(std::string_view piece) {
        if (stops.empty()) return std::string(piece);
        if (hit) return {};
        holdback.append(piece);

        size_t best_pos = std::string::npos;
        for (const auto& st : stops) {
            size_t p = holdback.find(st);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            hit = true;
            std::string emit = holdback.substr(0, best_pos);
            holdback.clear();
            return emit;
        }

        // Keep at most `max_stop_len - 1` trailing bytes that could start a stop match.
        size_t keep = max_stop_len > 1 ? (max_stop_len - 1) : 0;
        if (holdback.size() > keep) {
            size_t emit_len = holdback.size() - keep;
            std::string emit = holdback.substr(0, emit_len);
            holdback.erase(0, emit_len);
            return emit;
        }
        return {};
    }

    std::string flush() {
        std::string out = std::move(holdback);
        holdback.clear();
        return out;
    }
};

} // namespace

OpenAiApiHandler::OpenAiApiHandler(Engine& engine,
                                   const Tokenizer& tokenizer,
                                   const ChatTemplateRenderer& chat_template,
                                   ParserFactory parser_factory,
                                   ServerLaunchMeta launch_meta)
    : engine_(engine),
      tokenizer_(tokenizer),
      chat_template_(chat_template),
      parser_factory_(std::move(parser_factory)),
      launch_meta_(std::move(launch_meta)),
      created_epoch_(current_unix_seconds()) {}

std::unique_ptr<ReasoningStreamParser> OpenAiApiHandler::make_parser(bool starts_in_reasoning) const {
    std::unique_ptr<ReasoningStreamParser> p;
    if (parser_factory_) {
        p = parser_factory_(starts_in_reasoning);
    }
    if (!p) {
        p = ReasoningStreamParser::create(tokenizer_, starts_in_reasoning);
    }
    return p;
}

std::string OpenAiApiHandler::resolved_model_family(const ServerInfo& info) const {
    return !info.model_family.empty() ? info.model_family : launch_meta_.model_family;
}

uint32_t OpenAiApiHandler::resolved_bundle_format_version(const ServerInfo& info) const {
    return info.bundle_format_version != 0 ? info.bundle_format_version : launch_meta_.bundle_format_version;
}

void OpenAiApiHandler::handle(const HttpRequest& req,
                              SseWriter* writer,
                              HttpResponse* out_resp,
                              bool* handled_via_writer) {
    *handled_via_writer = false;

    if (req.method == "GET") {
        if (req.path == "/health") {
            handle_health(out_resp);
            return;
        }
        if (req.path == "/v1/models" || req.path == "/models") {
            handle_models(out_resp);
            return;
        }
        if (req.path == "/metrics") {
            handle_metrics(out_resp);
            return;
        }
        if (req.path == "/slots") {
            handle_slots(out_resp);
            return;
        }
        if (req.path == "/server_info" || req.path == "/get_server_info") {
            handle_server_info(out_resp);
            return;
        }
        if (req.path == "/props") {
            handle_props(out_resp);
            return;
        }
        if (req.path == "/version") {
            handle_version(out_resp);
            return;
        }
        set_error(out_resp, 404, "not_found_error", "Unknown GET endpoint: " + req.path);
        return;
    }

    if (req.method == "POST") {
        if (req.path == "/v1/chat/completions" || req.path == "/chat/completions") {
            handle_chat_completions(req, writer, out_resp, handled_via_writer);
            return;
        }
        if (req.path == "/v1/completions" || req.path == "/completions") {
            handle_completions(req, writer, out_resp, handled_via_writer);
            return;
        }
        set_error(out_resp, 404, "not_found_error", "Unknown POST endpoint: " + req.path);
        return;
    }

    set_error(out_resp, 405, "invalid_request_error", "Method not allowed: " + req.method);
}

void OpenAiApiHandler::handle_health(HttpResponse* resp) {
    if (engine_.is_ready()) {
        resp->status = 200;
        resp->body = R"({"status":"ok"})";
    } else {
        resp->status = 503;
        resp->body = R"({"status":"loading"})";
    }
}

void OpenAiApiHandler::handle_models(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    std::string out;
    out.append("{\"object\":\"list\",\"data\":[{\"id\":");
    detail::append_json_string(info.model_id, &out);
    out.append(",\"object\":\"model\",\"created\":");
    out.append(std::to_string(created_epoch_));
    out.append(",\"owned_by\":");
    detail::append_json_string(info.owned_by.empty() ? std::string_view("stator") : std::string_view(info.owned_by), &out);
    out.append(",\"root\":");
    detail::append_json_string(info.model_root, &out);
    out.append(",\"max_model_len\":");
    out.append(std::to_string(info.max_model_len));
    out.append("}]}");

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_metrics(HttpResponse* resp) {
    PrometheusSnapshot snap = engine_.metrics_snapshot();
    const ServerInfo info = engine_.server_info();
    resp->status = 200;
    resp->content_type = "text/plain; version=0.0.4; charset=utf-8";
    resp->body = format_prometheus_metrics(snap, resolved_model_family(info),
                                           resolved_bundle_format_version(info));
}

void OpenAiApiHandler::handle_slots(HttpResponse* resp) {
    std::vector<SlotStatus> slots = engine_.slots_status();
    std::string out;
    out.push_back('[');
    for (size_t i = 0; i < slots.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& s = slots[i];
        fmt::format_to(
            std::back_inserter(out),
            "{{\"id\":{},\"is_processing\":{},\"n_ctx\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"decoded_tokens\":{}}}",
            s.id,
            s.is_processing ? "true" : "false",
            s.n_ctx,
            s.prompt_tokens,
            s.cached_tokens,
            s.decoded_tokens);
    }
    out.push_back(']');
    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_server_info(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    const char* env_dflash_mode = std::getenv("STATOR_DFLASH_MODE");
    const char* env_dflash_dir  = std::getenv("STATOR_DFLASH_DIR");
    const char* env_dflash_k    = std::getenv("STATOR_DFLASH_K");
    const char* env_dflash_prec = std::getenv("STATOR_DFLASH_PREC");
    const char* env_dflash_tree = std::getenv("STATOR_DFLASH_TREE");
    const bool info_has_dflash  = (info.spec_mode == "dflash" ||
                                   info.spec_mode == "dflash-tree" ||
                                   info.spec_mode == "dflash-chain" ||
                                   info.spec_mode == "dflash-tree-cascade" ||
                                   info.spec_mode == "dflash-cascade");
    const bool is_dflash = (env_dflash_mode && std::string_view(env_dflash_mode) == "dflash") ||
                           !launch_meta_.dflash_model.empty() ||
                           info_has_dflash;
    bool dflash_tree_on = false;
    if (is_dflash) {
        if (launch_meta_.dflash_tree >= 0) {
            dflash_tree_on = (launch_meta_.dflash_tree != 0);
        } else if (env_dflash_tree && env_dflash_tree[0] != '\0') {
            std::string_view tv(env_dflash_tree);
            dflash_tree_on = (tv != "0" && tv != "false" && tv != "off" && tv != "no");
        } else if (info.spec_mode == "dflash-chain") {
            dflash_tree_on = false;
        } else {
            dflash_tree_on = true;
        }
    }
    const std::string spec_method = is_dflash ? "dflash" : info.spec_mode;
    const std::string dflash_dir = !launch_meta_.dflash_model.empty()
                                       ? launch_meta_.dflash_model
                                       : (env_dflash_dir ? std::string(env_dflash_dir) : std::string());
    const std::string dflash_prec = !launch_meta_.dflash_prec.empty()
                                        ? launch_meta_.dflash_prec
                                        : (env_dflash_prec ? std::string(env_dflash_prec)
                                                           : std::string("int4_g32"));
    uint32_t eff_spec_k = info.spec_max_k;
    if (launch_meta_.dflash_k > 0) {
        eff_spec_k = launch_meta_.dflash_k;
    } else if (is_dflash && env_dflash_k && env_dflash_k[0] != '\0') {
        eff_spec_k = static_cast<uint32_t>(std::strtoul(env_dflash_k, nullptr, 10));
    }

    std::string out;
    out.append("{\"model\":");
    detail::append_json_string(info.model_id, &out);
    out.append(",\"model_root\":");
    detail::append_json_string(info.model_root, &out);
    out.append(",\"quant\":");
    detail::append_json_string(info.weight_tier.empty() ? launch_meta_.quant : info.weight_tier, &out);
    out.append(",\"draft_tier\":");
    detail::append_json_string(is_dflash ? std::string_view("dflash2") : std::string_view(info.draft_tier), &out);
    out.append(",\"spec_method\":");
    detail::append_json_string(spec_method, &out);
    out.append(",\"spec_k\":");
    out.append(std::to_string(eff_spec_k));
    out.append(",\"spec_cut\":");
    detail::append_json_string(launch_meta_.spec_cut, &out);
    if (!dflash_dir.empty()) {
        out.append(",\"dflash_model\":");
        detail::append_json_string(dflash_dir, &out);
    }
    if (is_dflash) {
        out.append(",\"dflash_prec\":");
        detail::append_json_string(dflash_prec, &out);
    }
    out.append(",\"dflash_tree\":");
    out.append(dflash_tree_on ? "true" : "false");
    out.append(",\"max_model_len\":");
    out.append(std::to_string(info.max_model_len));
    out.append(",\"max_num_seqs\":");
    out.append(std::to_string(info.max_num_seqs));
    out.append(",\"prefill_chunk\":");
    out.append(std::to_string(info.prefill_chunk));
    out.append(",\"busy_chunk\":");
    out.append(std::to_string(info.busy_chunk));
    out.append(",\"ssd_cache_dir\":");
    detail::append_json_string(launch_meta_.ssd_cache_dir, &out);
    out.append(",\"ssd_cache_on\":");
    out.append(info.ssd_cache_on ? "true" : "false");
    out.append(",\"kv_dtype\":");
    detail::append_json_string(info.kv_dtype, &out);
    out.append(",\"git_sha\":");
    detail::append_json_string(info.git_sha, &out);
    out.append(",\"system_fingerprint\":");
    detail::append_json_string(info.system_fingerprint, &out);
    out.append(",\"cuda_toolchain\":");
    detail::append_json_string(launch_meta_.cuda_toolchain, &out);
    out.append(",\"cuda_graphs_on\":");
    out.append(info.cuda_graphs_on ? "true" : "false");
    out.append(",\"tp_size\":");
    out.append(std::to_string(info.tp_size));
    out.append(",\"model_family\":");
    detail::append_json_string(resolved_model_family(info), &out);
    out.append(",\"bundle_format_version\":");
    out.append(std::to_string(resolved_bundle_format_version(info)));
    out.push_back('}');

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_props(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    std::string out;
    out.append("{\"default_generation_settings\":{\"n_ctx\":");
    out.append(std::to_string(info.max_model_len));
    out.append("},\"n_ctx\":");
    out.append(std::to_string(info.max_model_len));
    out.append(",\"total_slots\":");
    out.append(std::to_string(info.max_num_seqs));
    out.append(",\"model_path\":");
    detail::append_json_string(info.model_root, &out);
    out.append(",\"build_info\":");
    detail::append_json_string(launch_meta_.build_info, &out);
    out.append(",\"model_family\":");
    detail::append_json_string(resolved_model_family(info), &out);
    out.append(",\"bundle_format_version\":");
    out.append(std::to_string(resolved_bundle_format_version(info)));
    out.append(",\"modalities\":{\"vision\":false,\"audio\":false}}");

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_version(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    std::string out;
    out.append("{\"version\":\"0.1.0\",\"git_sha\":");
    detail::append_json_string(info.git_sha, &out);
    out.push_back('}');
    resp->status = 200;
    resp->body = std::move(out);
}

struct OpenAiApiHandler::CoalescedSubmitItem {
    GenerationRequest* req       = nullptr;
    TokenCallback*     cb        = nullptr;
    Status             status    = Status::Ok();
    bool               submitted = false;
};

struct OpenAiApiHandler::BurstScopeGuard {
    OpenAiApiHandler* self;
    bool still_tokenizing = true;
    explicit BurstScopeGuard(OpenAiApiHandler* s) noexcept : self(s) {
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                Clock::now().time_since_epoch())
                                .count();
        self->last_arrival_ns_.store(now_ns, std::memory_order_release);
        self->active_generations_.fetch_add(1, std::memory_order_acq_rel);
        self->tokenizing_requests_.fetch_add(1, std::memory_order_acq_rel);
    }
    void finish_tokenizing_and_coalesce() noexcept {
        if (!still_tokenizing) return;
        still_tokenizing = false;
        const uint32_t rem = self->tokenizing_requests_.fetch_sub(1, std::memory_order_acq_rel) - 1u;
        if (rem == 0) {
            std::lock_guard<std::mutex> lk(self->admit_mu_);
            self->admit_cv_.notify_all();
        } else if (self->active_generations_.load(std::memory_order_acquire) >= 2u) {
            std::unique_lock<std::mutex> lk(self->admit_mu_);
            self->admit_cv_.wait_for(lk, std::chrono::microseconds(1500), [this]() {
                return self->tokenizing_requests_.load(std::memory_order_acquire) == 0u;
            });
        }
    }
    Status submit_coalesced(GenerationRequest& req, TokenCallback& cb) {
        if (still_tokenizing) {
            still_tokenizing = false;
            self->tokenizing_requests_.fetch_sub(1, std::memory_order_acq_rel);
        }
        const auto entry_tp = Clock::now();
        const auto entry_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  entry_tp.time_since_epoch())
                                  .count();
        self->last_arrival_ns_.store(entry_ns, std::memory_order_release);

        const uint32_t open_conns = self->active_conns_fn_ ? self->active_conns_fn_() : 0u;
        const uint32_t act_now = self->active_generations_.load(std::memory_order_acquire);
        const uint32_t tok_now = self->tokenizing_requests_.load(std::memory_order_acquire);
        // v0.20 (rollback STATOR_NO_V20_HTTP_FAST=1 => v0.14 timings: 550 us quiet / 2.5 ms deadline, no reader
        // tracking). http_reading_requests() is maintained only on the fast path (0 otherwise).
        const bool     v20 = http_v20_fast_enabled();
        const uint32_t rd_now = v20 ? http_reading_requests() : 0u;

        // Zero-latency fast path for solo c=1 requests.
        if (open_conns <= 1u && act_now <= 1u && tok_now == 0u && rd_now == 0u) {
            std::unique_lock<std::mutex> lk(self->admit_mu_);
            if (self->coalesced_queue_.empty() &&
                self->active_generations_.load(std::memory_order_acquire) <= 1u &&
                self->tokenizing_requests_.load(std::memory_order_acquire) == 0u &&
                (!v20 || http_reading_requests() == 0u) &&
                (!self->active_conns_fn_ || self->active_conns_fn_() <= 1u)) {
                lk.unlock();
                return self->engine_.submit(std::move(req), std::move(cb));
            }
        }

        // Concurrent wave path (c >= 2): coalesce arriving requests on open sockets and submit
        // the entire wave back-to-back under admit_mu_ so Engine::admit_requests() sees all slots at Step 0.
        CoalescedSubmitItem item{&req, &cb, Status::Ok(), false};
        std::unique_lock<std::mutex> lk(self->admit_mu_);
        self->coalesced_queue_.push_back(&item);
        self->admit_cv_.notify_all();

        // v0.20 wave timing. localeval's single-threaded asyncio client needs ~0.4-1 ms per request to frame and send a
        // 16-request wave, and each request is then read / parsed / tokenized on its own connection thread, so the
        // v0.14 550 us quiet window / 2.5 ms unconditional deadline split one client wave into 2+ engine waves (partial
        // prefill, then a second prefill interrupting decode, then a half-concurrency tail). Fast path:
        //   * flush in 0 us as soon as the wave is complete (nobody tokenizing / mid-read and cur_act >= target);
        //   * otherwise wait for a 3.5 ms quiet window measured from the LATEST arrival signal (BurstScopeGuard entry /
        //     submit, or http_server accept() / first request bytes), never while a request is mid-read or
        //     mid-tokenization;
        //   * soft deadline 1.5 ms per expected wave member (<= 24 ms at c = 16), only honoured once nobody is
        //     mid-read / mid-tokenization; hard cap 30 ms regardless.
        // Idle keep-alive sockets (blocked waiting for their next request) are not "reading", so one request over 16
        // idle keep-alive sockets waits only the 3.5 ms quiet window, never the deadline.
        const int64_t quiet_need_us = v20 ? 3500 : 550;
        const auto    hard_cap      = entry_tp + std::chrono::microseconds(v20 ? 30000 : 2500);
        while (!item.submitted) {
            const uint32_t cur_open = self->active_conns_fn_ ? self->active_conns_fn_() : 0u;
            const uint32_t target_wave = std::min<uint32_t>(std::max<uint32_t>(cur_open, 2u), 16u);
            const uint32_t cur_tok = self->tokenizing_requests_.load(std::memory_order_acquire);
            const uint32_t cur_act = self->active_generations_.load(std::memory_order_acquire);
            const uint32_t cur_rd = v20 ? http_reading_requests() : 0u;
            const auto now = Clock::now();
            const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       now.time_since_epoch())
                                       .count();
            int64_t last_ns = self->last_arrival_ns_.load(std::memory_order_acquire);
            if (v20) last_ns = std::max<int64_t>(last_ns, http_last_activity_ns());
            const int64_t quiet_us = (now_ns > last_ns) ? ((now_ns - last_ns) / 1000) : 0;
            const bool    busy = (cur_tok != 0u) || (cur_rd != 0u);

            const bool wave_ready = !busy && (cur_act >= target_wave);
            const bool quiet_ready = !busy && (quiet_us >= quiet_need_us);
            const auto soft_deadline =
                entry_tp + std::chrono::microseconds(v20 ? std::min<int64_t>(1500 * int64_t(target_wave), 24000) : 2500);
            const bool timed_out = v20 ? ((now >= soft_deadline && !busy) || now >= hard_cap) : (now >= hard_cap);

            if (wave_ready || quiet_ready || timed_out) {
                std::vector<CoalescedSubmitItem*> batch;
                batch.swap(self->coalesced_queue_);
                for (CoalescedSubmitItem* it : batch) {
                    it->status = self->engine_.submit(std::move(*it->req), std::move(*it->cb));
                    it->submitted = true;
                }
                self->admit_cv_.notify_all();
                break;
            }
            self->admit_cv_.wait_for(lk, std::chrono::microseconds(200));
        }
        return item.status;
    }
    ~BurstScopeGuard() {
        if (still_tokenizing) {
            if (self->tokenizing_requests_.fetch_sub(1, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(self->admit_mu_);
                self->admit_cv_.notify_all();
            }
        }
        self->active_generations_.fetch_sub(1, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lk(self->admit_mu_);
        if (!self->coalesced_queue_.empty()) {
            self->admit_cv_.notify_all();
        }
    }
};

void OpenAiApiHandler::handle_chat_completions(const HttpRequest& req,
                                               SseWriter* writer,
                                               HttpResponse* resp,
                                               bool* handled_via_writer) {
    if (!engine_.is_ready()) {
        set_error(resp, 503, "server_error", "Engine is still loading");
        return;
    }

    BurstScopeGuard burst_guard(this);

    thread_local simdjson::dom::parser parser;
    simdjson::dom::element root_el;
    simdjson::error_code perr;
    const char* no_v014_http_env = std::getenv("STATOR_NO_HTTP_FAST");
    const bool v014_http_fast = !(no_v014_http_env != nullptr && no_v014_http_env[0] != '\0' &&
                                  std::strcmp(no_v014_http_env, "0") != 0);
    if (v014_http_fast && req.body.capacity() >= req.body.size() + simdjson::SIMDJSON_PADDING) {
        perr = parser.parse(simdjson::padded_string_view(req.body.data(), req.body.size(), req.body.capacity())).get(root_el);
    } else {
        simdjson::padded_string padded(req.body.data(), req.body.size());
        perr = parser.parse(padded).get(root_el);
    }
    if (perr) {
        set_error(resp, 400, "invalid_request_error",
                  "Invalid JSON body: " + std::string(simdjson::error_message(perr)));
        return;
    }
    simdjson::dom::object root;
    if (root_el.get_object().get(root) != simdjson::SUCCESS) {
        set_error(resp, 400, "invalid_request_error", "Request body must be a JSON object");
        return;
    }

    ServerInfo info = engine_.server_info();

    std::vector<ChatMessage> messages;
    Status st = parse_chat_messages(root, &messages);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    ChatRenderOptions render_opts;
    st = parse_thinking_options(root, &render_opts);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }
    st = parse_tool_declarations(root, &render_opts.tools);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    GenerationRequest gen_req;
    gen_req.request_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    gen_req.cancel_flag = writer->cancel_flag();

    std::vector<std::string> stop_strings;
    st = parse_sampling_params(root, info.max_model_len, tokenizer_.vocab_size_real(),
                               &gen_req.sampling, &stop_strings);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    st = parse_response_format(root, tokenizer_, &gen_req.json_schema);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    bool stream = false;
    bool include_usage = false;
    simdjson::dom::element el;
    if (root["stream"].get(el) == simdjson::SUCCESS &&
        el.type() == simdjson::dom::element_type::BOOL) {
        stream = el.get_bool().value();
    }
    simdjson::dom::object so;
    if (root["stream_options"].get_object().get(so) == simdjson::SUCCESS) {
        if (so["include_usage"].get(el) == simdjson::SUCCESS &&
            el.type() == simdjson::dom::element_type::BOOL) {
            include_usage = el.get_bool().value();
        }
    }
    gen_req.stream = stream;

    // Encode chat messages with the family template (segment-level, injection-safe; v0.18.0 Inkling framing
    // matches HF AutoTokenizer 100% on normal text).
    bool starts_in_reasoning = false;
    st = chat_template_.encode_chat(messages, render_opts, &gen_req.prompt_tokens, &starts_in_reasoning);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }
    if (gen_req.prompt_tokens.size() >= info.max_model_len) {
        set_error(resp, 400, "invalid_request_error",
                  fmt::format("Prompt length ({}) exceeds max_model_len ({})",
                              gen_req.prompt_tokens.size(), info.max_model_len));
        return;
    }

    const uint32_t prompt_len = static_cast<uint32_t>(gen_req.prompt_tokens.size());
    const std::string cmpl_id = fmt::format("chatcmpl-stator-{}", gen_req.request_id);
    const int64_t created_ts = current_unix_seconds();
    const std::string model_name = info.model_id;
    const std::string fingerprint = info.system_fingerprint;

    struct SharedState {
        std::mutex              mu;
        std::condition_variable cv;
        std::vector<int32_t>    pending_tokens;
        bool                    engine_finished = false;
        bool                    done = false;
        bool                    notify_always = true;     // v0.20 fast path: false => wake only a sleeping consumer
        bool                    consumer_waiting = false; // HTTP thread blocked in cv.wait (guarded by mu)
        bool                    role_emitted = false;
        bool                    first_token_seen = false;
        bool                    had_tool_calls = false;
        uint32_t                tool_call_index = 0;
        uint32_t                tokens_seen = 0;
        uint32_t                reasoning_tokens = 0;
        FinishReason            finish_reason = FinishReason::None;
        RequestMetrics          final_metrics;
        std::string             error_message;

        // Non-streaming accumulators
        std::string               acc_content;
        std::string               acc_reasoning;
        std::vector<ToolCallSpec> acc_tool_calls;

        Clock::time_point t_start;
        Clock::time_point t_first_tok;
        Clock::time_point t_end;

        std::unique_ptr<ReasoningStreamParser> stream_parser;
        StopSequenceFilter                     stop_filter;

        SharedState(std::unique_ptr<ReasoningStreamParser> parser, std::vector<std::string> stops)
            : t_start(Clock::now()),
              t_first_tok(t_start),
              t_end(t_start),
              stream_parser(std::move(parser)),
              stop_filter(std::move(stops)) {
            pending_tokens.reserve(64);
        }
    };

    auto state = std::make_shared<SharedState>(make_parser(starts_in_reasoning), std::move(stop_strings));
    const bool v20_fast = http_v20_fast_enabled(); // once per request
    state->notify_always = !v20_fast;

    // v0.15.0: Pre-format constant SSE chunk prefix once per request & reuse scratch payload/text buffers
    // to eliminate ~256+ per-chunk JSON escapes & heap allocations along the streaming hot path.
    std::string prebuilt_chunk_prefix;
    prebuilt_chunk_prefix.reserve(cmpl_id.size() + model_name.size() + fingerprint.size() + 128u);
    prebuilt_chunk_prefix.append("{\"id\":");
    detail::append_json_string(cmpl_id, &prebuilt_chunk_prefix);
    prebuilt_chunk_prefix.append(",\"object\":\"chat.completion.chunk\",\"created\":");
    prebuilt_chunk_prefix.append(std::to_string(created_ts));
    prebuilt_chunk_prefix.append(",\"model\":");
    detail::append_json_string(model_name, &prebuilt_chunk_prefix);
    prebuilt_chunk_prefix.append(",\"system_fingerprint\":");
    detail::append_json_string(fingerprint, &prebuilt_chunk_prefix);

    auto build_chunk_prefix = [&prebuilt_chunk_prefix](std::string* out) {
        out->append(prebuilt_chunk_prefix);
    };

    std::string sse_payload;
    if (stream) sse_payload.reserve(512u);

    // v0.20: full per-channel delta prefixes (taken once the role was emitted) + constant suffix, and a reusable
    // escape scratch, so a text delta is ONE escape + appends straight into the wire buffer (identical bytes).
    std::string v20_content_prefix;
    std::string v20_reasoning_prefix;
    std::string v20_esc;
    if (stream && v20_fast) {
        v20_content_prefix = prebuilt_chunk_prefix;
        v20_content_prefix.append(",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        v20_reasoning_prefix = prebuilt_chunk_prefix;
        v20_reasoning_prefix.append(",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        v20_esc.reserve(256u);
    }
    static constexpr std::string_view kV20DeltaSuffix = "},\"finish_reason\":null}]}";

    auto append_sse_text_delta = [&state, &build_chunk_prefix, &sse_payload, v20_fast, &v20_content_prefix,
                                  &v20_reasoning_prefix, &v20_esc](DeltaChannel ch, std::string_view text,
                                                                   std::string* out_wire) {
        if (text.empty()) return;
        if (v20_fast && state->role_emitted) {
            v20_esc.clear();
            detail::append_json_string(text, &v20_esc);
            SseWriter::append_sse_chunk3(ch == DeltaChannel::Reasoning ? v20_reasoning_prefix : v20_content_prefix,
                                         v20_esc, kV20DeltaSuffix, out_wire);
            return;
        }
        sse_payload.clear();
        build_chunk_prefix(&sse_payload);
        sse_payload.append(",\"choices\":[{\"index\":0,\"delta\":{");
        bool first_field = true;
        if (!state->role_emitted) {
            sse_payload.append("\"role\":\"assistant\"");
            state->role_emitted = true;
            first_field = false;
        }
        if (!first_field) sse_payload.push_back(',');
        if (ch == DeltaChannel::Reasoning) {
            sse_payload.append("\"reasoning_content\":");
        } else {
            sse_payload.append("\"content\":");
        }
        detail::append_json_string(text, &sse_payload);
        sse_payload.append("},\"finish_reason\":null}]}");
        SseWriter::append_sse_chunk(sse_payload, out_wire);
    };

    auto append_sse_tool_delta = [&state, &build_chunk_prefix, &sse_payload](const ToolCallSpec& tc,
                                                                             std::string* out_wire) {
        sse_payload.clear();
        build_chunk_prefix(&sse_payload);
        sse_payload.append(",\"choices\":[{\"index\":0,\"delta\":{");
        if (!state->role_emitted) {
            sse_payload.append("\"role\":\"assistant\",");
            state->role_emitted = true;
        }
        sse_payload.append("\"tool_calls\":[{\"index\":");
        sse_payload.append(std::to_string(state->tool_call_index++));
        sse_payload.append(",\"id\":");
        detail::append_json_string(tc.id, &sse_payload);
        sse_payload.append(",\"type\":\"function\",\"function\":{\"name\":");
        detail::append_json_string(tc.name, &sse_payload);
        sse_payload.append(",\"arguments\":");
        detail::append_json_string(tc.arguments_json, &sse_payload);
        sse_payload.append("}}]},\"finish_reason\":null}]}");
        SseWriter::append_sse_chunk(sse_payload, out_wire);
    };

    auto cancel_flag = gen_req.cancel_flag;

    // Ultra-lightweight (<300 ns) Engine callback: queues raw token IDs and wakes the dedicated
    // HTTP connection thread so JSON serialization and socket send() syscalls NEVER block the GPU!
    TokenCallback cb = [state](const TokenStreamEvent& ev) {
        bool wake = true;
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (state->engine_finished) return;
            auto now = Clock::now();
            if (!ev.token_ids.empty()) {
                if (!state->first_token_seen) {
                    state->first_token_seen = true;
                    state->t_first_tok = now;
                }
                state->pending_tokens.insert(state->pending_tokens.end(),
                                             ev.token_ids.begin(), ev.token_ids.end());
            }
            if (ev.finish_reason != FinishReason::None) {
                state->t_end = now;
                state->finish_reason = ev.finish_reason;
                state->final_metrics = ev.metrics;
                state->error_message = ev.error_message;
                state->engine_finished = true;
            }
            // v0.20: a consumer that is not blocked re-checks the queue under `mu` before it sleeps, so the engine
            // worker skips the wake-up (no futex / no scheduler kick on the GPU-feeding thread at c = 16).
            wake = state->notify_always || state->consumer_waiting;
        }
        if (wake) state->cv.notify_one();
    };

    Status submit_st = burst_guard.submit_coalesced(gen_req, cb);
    if (!submit_st.ok()) {
        set_error(resp, status_to_http(submit_st.code), "server_error", submit_st.message);
        return;
    }

    if (stream) {
        // Flush HTTP 200 SSE headers on the HTTP thread immediately after submit succeeds so token 1 has zero header tax.
        writer->begin_sse();
        *handled_via_writer = true;
    }

    // v0.20: chunks produced while more tokens were already queued are coalesced into the same send() (bounded, so a
    // fast producer can never starve the socket); when the queue is empty the batch is flushed immediately.
    constexpr uint32_t kV20MaxCoalesceRounds = 8u;
    constexpr size_t   kV20MaxCoalesceBytes  = 32u * 1024u;
    uint32_t           coalesce_rounds       = 0u;
    auto more_queued = [&state]() {
        std::lock_guard<std::mutex> lock(state->mu);
        return !state->pending_tokens.empty() || state->engine_finished;
    };

    // Dedicated HTTP thread loop: drains token batches, runs ReasoningStreamParser + StopSequenceFilter,
    // and flushes coalesced SSE chunks in a single send() syscall per wakeup overlapped with GPU execution.
    std::vector<int32_t> batch_tokens;
    batch_tokens.reserve(64);
    std::vector<ParsedStreamDelta> deltas;
    deltas.reserve(64);
    std::string wire_batch;
    if (stream) wire_batch.reserve(1024);
    std::string cur_buf;
    cur_buf.reserve(256);

    while (true) {
        bool is_finished = false;
        {
            std::unique_lock<std::mutex> lock(state->mu);
            if (v20_fast) {
                while (state->pending_tokens.empty() && !state->engine_finished) {
                    state->consumer_waiting = true;
                    state->cv.wait(lock);
                    state->consumer_waiting = false;
                }
            } else {
                state->cv.wait(lock, [&]() {
                    return !state->pending_tokens.empty() || state->engine_finished;
                });
            }
            batch_tokens.swap(state->pending_tokens);
            is_finished = state->engine_finished && state->pending_tokens.empty();
        }

        if (coalesce_rounds == 0u) wire_batch.clear(); // else: keep the not-yet-sent chunks of the previous round(s)
        deltas.clear();
        for (int32_t tid : batch_tokens) {
            state->tokens_seen++;
            state->stream_parser->feed(tid, &deltas);
        }
        batch_tokens.clear();
        if (is_finished) {
            state->stream_parser->flush(&deltas);
        }

        auto flush_coalesced = [&](DeltaChannel ch, std::string* buf) {
            if (buf->empty()) return;
            if (ch == DeltaChannel::Content && state->stop_filter.active()) {
                std::string filtered = state->stop_filter.push(*buf);
                buf->clear();
                if (!filtered.empty()) {
                    if (stream) append_sse_text_delta(DeltaChannel::Content, filtered, &wire_batch);
                    else state->acc_content.append(filtered);
                }
                if (state->stop_filter.hit && cancel_flag) {
                    cancel_flag->store(true, std::memory_order_release);
                }
                return;
            }
            if (stream) {
                append_sse_text_delta(ch, *buf, &wire_batch);
            } else {
                if (ch == DeltaChannel::Reasoning) state->acc_reasoning.append(*buf);
                else state->acc_content.append(*buf);
            }
            buf->clear();
        };

        DeltaChannel cur_ch = DeltaChannel::None;
        cur_buf.clear();
        for (const auto& d : deltas) {
            if (d.is_reasoning_token) {
                state->reasoning_tokens++;
            }
            if (d.channel == DeltaChannel::None) continue;
            if (d.channel == DeltaChannel::ToolCall) {
                flush_coalesced(cur_ch, &cur_buf);
                cur_ch = DeltaChannel::None;
                state->had_tool_calls = true;
                if (stream) {
                    append_sse_tool_delta(d.tool_call, &wire_batch);
                } else {
                    state->acc_tool_calls.push_back(d.tool_call);
                }
            } else {
                if (d.channel != cur_ch) {
                    flush_coalesced(cur_ch, &cur_buf);
                    cur_ch = d.channel;
                }
                cur_buf.append(d.text);
            }
        }
        flush_coalesced(cur_ch, &cur_buf);

        if (is_finished) {
            if (state->stop_filter.active() && !state->stop_filter.hit) {
                std::string rem = state->stop_filter.flush();
                if (!rem.empty()) {
                    if (stream) append_sse_text_delta(DeltaChannel::Content, rem, &wire_batch);
                    else state->acc_content.append(rem);
                }
            }
            if (state->stop_filter.hit) {
                state->finish_reason = FinishReason::Stop;
            }

            if (stream) {
                if (state->finish_reason == FinishReason::Error && !state->error_message.empty()) {
                    std::string err_ev;
                    err_ev.append("{\"error\":{\"message\":");
                    detail::append_json_string(state->error_message, &err_ev);
                    err_ev.append(",\"type\":\"server_error\"}}");
                    SseWriter::append_sse_chunk(err_ev, &wire_batch);
                } else {
                    std::string fin;
                    fin.reserve(200);
                    build_chunk_prefix(&fin);
                    fin.append(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
                    detail::append_json_string(
                        finish_reason_str(state->finish_reason, state->had_tool_calls), &fin);
                    fin.append("}]}");
                    SseWriter::append_sse_chunk(fin, &wire_batch);

                    if (include_usage) {
                        const uint32_t pt = state->final_metrics.prompt_tokens > 0
                                                ? state->final_metrics.prompt_tokens
                                                : prompt_len;
                        const uint32_t ct = state->final_metrics.completion_tokens > 0
                                                ? state->final_metrics.completion_tokens
                                                : state->tokens_seen;
                        const uint32_t rt = std::max(state->reasoning_tokens,
                                                     state->final_metrics.reasoning_tokens);
                        const double p_ms = state->final_metrics.prompt_ms > 0.0
                                                ? state->final_metrics.prompt_ms
                                                : (state->first_token_seen
                                                       ? elapsed_ms(state->t_start, state->t_first_tok)
                                                       : elapsed_ms(state->t_start, state->t_end));
                        const double d_ms = state->final_metrics.decode_ms > 0.0
                                                ? state->final_metrics.decode_ms
                                                : (state->first_token_seen
                                                       ? elapsed_ms(state->t_first_tok, state->t_end)
                                                       : 0.0);

                        std::string usage_chunk;
                        usage_chunk.reserve(512);
                        build_chunk_prefix(&usage_chunk);
                        usage_chunk.append(",\"choices\":[]");
                        append_usage_and_timings_fields(&usage_chunk, pt,
                                                        state->final_metrics.cached_tokens,
                                                        ct, rt, p_ms, d_ms);
                        usage_chunk.push_back('}');
                        SseWriter::append_sse_chunk(usage_chunk, &wire_batch);
                    }
                }
                SseWriter::append_done_chunk(&wire_batch);
                writer->write_raw_chunks(wire_batch, /*marks_finished=*/true);
            }
            state->done = true;
            break;
        } else if (stream && !wire_batch.empty()) {
            if (v20_fast && coalesce_rounds < kV20MaxCoalesceRounds && wire_batch.size() < kV20MaxCoalesceBytes &&
                more_queued()) {
                ++coalesce_rounds; // already-queued tokens join this send()
                continue;
            }
            writer->write_raw_chunks(wire_batch, /*marks_finished=*/false);
            coalesce_rounds = 0u;
        } else {
            coalesce_rounds = 0u;
        }
    }

    if (stream) {
        return;
    }

    if (state->finish_reason == FinishReason::Error && !state->error_message.empty()) {
        set_error(resp, 500, "server_error", state->error_message);
        return;
    }

    // Build non-streaming `chat.completion` JSON response.
    const uint32_t pt = state->final_metrics.prompt_tokens > 0
                            ? state->final_metrics.prompt_tokens
                            : prompt_len;
    const uint32_t ct = state->final_metrics.completion_tokens > 0
                            ? state->final_metrics.completion_tokens
                            : state->tokens_seen;
    const uint32_t rt = std::max(state->reasoning_tokens, state->final_metrics.reasoning_tokens);
    const double p_ms = state->final_metrics.prompt_ms > 0.0
                            ? state->final_metrics.prompt_ms
                            : (state->first_token_seen
                                   ? elapsed_ms(state->t_start, state->t_first_tok)
                                   : elapsed_ms(state->t_start, state->t_end));
    const double d_ms = state->final_metrics.decode_ms > 0.0
                            ? state->final_metrics.decode_ms
                            : (state->first_token_seen
                                   ? elapsed_ms(state->t_first_tok, state->t_end)
                                   : 0.0);

    std::string out;
    out.reserve(state->acc_content.size() + state->acc_reasoning.size() + 512);
    out.append("{\"id\":");
    detail::append_json_string(cmpl_id, &out);
    out.append(",\"object\":\"chat.completion\",\"created\":");
    out.append(std::to_string(created_ts));
    out.append(",\"model\":");
    detail::append_json_string(model_name, &out);
    out.append(",\"system_fingerprint\":");
    detail::append_json_string(fingerprint, &out);
    out.append(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (state->acc_content.empty() && !state->acc_tool_calls.empty()) {
        out.append("null");
    } else {
        detail::append_json_string(state->acc_content, &out);
    }
    if (!state->acc_reasoning.empty()) {
        out.append(",\"reasoning_content\":");
        detail::append_json_string(state->acc_reasoning, &out);
    }
    if (!state->acc_tool_calls.empty()) {
        out.append(",\"tool_calls\":[");
        for (size_t i = 0; i < state->acc_tool_calls.size(); ++i) {
            if (i > 0) out.push_back(',');
            const auto& tc = state->acc_tool_calls[i];
            out.append("{\"id\":");
            detail::append_json_string(tc.id, &out);
            out.append(",\"type\":\"function\",\"function\":{\"name\":");
            detail::append_json_string(tc.name, &out);
            out.append(",\"arguments\":");
            detail::append_json_string(tc.arguments_json, &out);
            out.append("}}");
        }
        out.push_back(']');
    }
    out.append("},\"finish_reason\":");
    detail::append_json_string(finish_reason_str(state->finish_reason, state->had_tool_calls), &out);
    out.append("}]");
    append_usage_and_timings_fields(&out, pt, state->final_metrics.cached_tokens, ct, rt, p_ms, d_ms);
    out.push_back('}');

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_completions(const HttpRequest& req,
                                          SseWriter* writer,
                                          HttpResponse* resp,
                                          bool* handled_via_writer) {
    if (!engine_.is_ready()) {
        set_error(resp, 503, "server_error", "Engine is still loading");
        return;
    }

    BurstScopeGuard burst_guard(this);

    thread_local simdjson::dom::parser parser;
    simdjson::dom::element root_el;
    simdjson::error_code perr;
    const char* no_v014_http_env = std::getenv("STATOR_NO_HTTP_FAST");
    const bool v014_http_fast = !(no_v014_http_env != nullptr && no_v014_http_env[0] != '\0' &&
                                  std::strcmp(no_v014_http_env, "0") != 0);
    if (v014_http_fast && req.body.capacity() >= req.body.size() + simdjson::SIMDJSON_PADDING) {
        perr = parser.parse(simdjson::padded_string_view(req.body.data(), req.body.size(), req.body.capacity())).get(root_el);
    } else {
        simdjson::padded_string padded(req.body.data(), req.body.size());
        perr = parser.parse(padded).get(root_el);
    }
    if (perr) {
        set_error(resp, 400, "invalid_request_error",
                  "Invalid JSON body: " + std::string(simdjson::error_message(perr)));
        return;
    }
    simdjson::dom::object root;
    if (root_el.get_object().get(root) != simdjson::SUCCESS) {
        set_error(resp, 400, "invalid_request_error", "Request body must be a JSON object");
        return;
    }

    ServerInfo info = engine_.server_info();

    // Parse `prompt`: supports raw token-id `list[int]` (mandatory for `localeval accuracy`),
    // `list[list[int]]`, `str`, or `list[str]`.
    simdjson::dom::element prompt_el;
    if (root["prompt"].get(prompt_el) != simdjson::SUCCESS) {
        set_error(resp, 400, "invalid_request_error", "prompt is required");
        return;
    }

    std::vector<int32_t> prompt_tokens;
    if (prompt_el.type() == simdjson::dom::element_type::STRING) {
        Status enc = tokenizer_.encode(prompt_el.get_string().value(),
                                       /*allow_special=*/true, &prompt_tokens);
        if (!enc.ok()) {
            set_error(resp, 400, "invalid_request_error", enc.message);
            return;
        }
    } else if (prompt_el.type() == simdjson::dom::element_type::ARRAY) {
        simdjson::dom::array arr = prompt_el.get_array().value();
        if (arr.size() == 0) {
            set_error(resp, 400, "invalid_request_error", "prompt array must not be empty");
            return;
        }
        simdjson::dom::element first = arr.at(0);
        if (first.type() == simdjson::dom::element_type::INT64 ||
            first.type() == simdjson::dom::element_type::UINT64) {
            prompt_tokens.reserve(arr.size());
            for (simdjson::dom::element item : arr) {
                int64_t tid = 0;
                if (item.get_int64().get(tid) != simdjson::SUCCESS || tid < 0 ||
                    static_cast<uint32_t>(tid) >= tokenizer_.vocab_size_real()) {
                    set_error(resp, 400, "invalid_request_error",
                              "prompt token ID out of valid vocabulary range");
                    return;
                }
                prompt_tokens.push_back(static_cast<int32_t>(tid));
            }
        } else if (first.type() == simdjson::dom::element_type::STRING) {
            Status enc = tokenizer_.encode(first.get_string().value(),
                                           /*allow_special=*/true, &prompt_tokens);
            if (!enc.ok()) {
                set_error(resp, 400, "invalid_request_error", enc.message);
                return;
            }
        } else if (first.type() == simdjson::dom::element_type::ARRAY) {
            simdjson::dom::array inner = first.get_array().value();
            prompt_tokens.reserve(inner.size());
            for (simdjson::dom::element item : inner) {
                int64_t tid = 0;
                if (item.get_int64().get(tid) != simdjson::SUCCESS || tid < 0 ||
                    static_cast<uint32_t>(tid) >= tokenizer_.vocab_size_real()) {
                    set_error(resp, 400, "invalid_request_error",
                              "prompt token ID out of valid vocabulary range");
                    return;
                }
                prompt_tokens.push_back(static_cast<int32_t>(tid));
            }
        } else {
            set_error(resp, 400, "invalid_request_error", "Unsupported prompt array element type");
            return;
        }
    } else {
        set_error(resp, 400, "invalid_request_error", "prompt must be a string or array");
        return;
    }

    if (prompt_tokens.empty()) {
        set_error(resp, 400, "invalid_request_error", "prompt tokenized to 0 tokens");
        return;
    }
    if (prompt_tokens.size() > info.max_model_len) {
        set_error(resp, 400, "invalid_request_error",
                  fmt::format("Prompt length ({}) exceeds max_model_len ({})",
                              prompt_tokens.size(), info.max_model_len));
        return;
    }

    SamplingParams sampling;
    std::vector<std::string> stop_strings;
    Status st = parse_sampling_params(root, info.max_model_len, tokenizer_.vocab_size_real(),
                                      &sampling, &stop_strings);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    // Check `prompt_logprobs` (integer K or boolean true -> 20).
    uint32_t prompt_logprobs_k = 0;
    simdjson::dom::element plp_el;
    if (root["prompt_logprobs"].get(plp_el) == simdjson::SUCCESS &&
        plp_el.type() != simdjson::dom::element_type::NULL_VALUE) {
        uint64_t kv = 0;
        bool bv = false;
        if (get_int_nonneg(plp_el, &kv)) {
            prompt_logprobs_k = static_cast<uint32_t>(std::min<uint64_t>(kv, 1000u));
        } else if (plp_el.get_bool().get(bv) == simdjson::SUCCESS && bv) {
            prompt_logprobs_k = 20u;
        } else {
            set_error(resp, 400, "invalid_request_error",
                      "prompt_logprobs must be a non-negative integer or boolean");
            return;
        }
    }

    const uint64_t req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    const std::string cmpl_id = fmt::format("cmpl-stator-{}", req_id);
    const int64_t created_ts = current_unix_seconds();

    // Teacher-forced prompt_logprobs path (`localeval accuracy` KL21 gate).
    if (prompt_logprobs_k > 0) {
        burst_guard.finish_tokenizing_and_coalesce();
        PromptLogprobsResult plp;
        auto t0 = Clock::now();
        Status eval_st = engine_.eval_prompt_logprobs(prompt_tokens, prompt_logprobs_k, &plp);
        auto t1 = Clock::now();
        if (!eval_st.ok()) {
            set_error(resp, status_to_http(eval_st.code), "server_error", eval_st.message);
            return;
        }
        if (plp.prompt_token_ids.empty()) {
            plp.prompt_token_ids = prompt_tokens;
        }

        const double eval_ms = plp.eval_ms > 0.0 ? plp.eval_ms : elapsed_ms(t0, t1);

        std::string out;
        out.reserve(plp.rows.size() * prompt_logprobs_k * 56u + 512u);
        out.append("{\"id\":");
        detail::append_json_string(cmpl_id, &out);
        out.append(",\"object\":\"text_completion\",\"created\":");
        out.append(std::to_string(created_ts));
        out.append(",\"model\":");
        detail::append_json_string(info.model_id, &out);
        out.append(",\"system_fingerprint\":");
        detail::append_json_string(info.system_fingerprint, &out);
        out.append(",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":");
        detail::append_json_string(sampling.max_tokens == 0 ? "stop" : "length", &out);

        // `prompt_token_ids` echoed verbatim for alignment verification.
        out.append(",\"prompt_token_ids\":[");
        for (size_t i = 0; i < plp.prompt_token_ids.size(); ++i) {
            if (i > 0) out.push_back(',');
            out.append(std::to_string(plp.prompt_token_ids[i]));
        }
        out.append("],\"prompt_logprobs\":[");

        // Index 0 is `null`; index j >= 1 maps stringified token_id -> {logprob, rank, decoded_token}.
        for (size_t j = 0; j < plp.rows.size(); ++j) {
            if (j > 0) out.push_back(',');
            const auto& row = plp.rows[j];
            if (j == 0 || row.empty()) {
                out.append("null");
                continue;
            }
            out.push_back('{');
            for (size_t k = 0; k < row.size(); ++k) {
                if (k > 0) out.push_back(',');
                const auto& entry = row[k];
                const double lp = std::isfinite(entry.logprob) ? static_cast<double>(entry.logprob) : -1e9;
                std::string piece = detail::sanitize_utf8(tokenizer_.token_piece(entry.token_id));
                fmt::format_to(std::back_inserter(out),
                               "\"{}\":{{\"logprob\":{:.7g},\"rank\":{},\"decoded_token\":",
                               entry.token_id, lp, entry.rank);
                detail::append_json_string(piece, &out);
                out.push_back('}');
            }
            out.push_back('}');
        }
        out.append("]}]");
        append_usage_and_timings_fields(&out,
                                        static_cast<uint32_t>(plp.prompt_token_ids.size()),
                                        0u, 0u, 0u, eval_ms, 0.0);
        out.push_back('}');

        resp->status = 200;
        resp->body = std::move(out);
        return;
    }

    // Standard `/v1/completions` generation path (streaming or non-streaming).
    bool stream = false;
    bool include_usage = false;
    simdjson::dom::element el;
    if (root["stream"].get(el) == simdjson::SUCCESS &&
        el.type() == simdjson::dom::element_type::BOOL) {
        stream = el.get_bool().value();
    }
    simdjson::dom::object so;
    if (root["stream_options"].get_object().get(so) == simdjson::SUCCESS) {
        if (so["include_usage"].get(el) == simdjson::SUCCESS &&
            el.type() == simdjson::dom::element_type::BOOL) {
            include_usage = el.get_bool().value();
        }
    }

    GenerationRequest gen_req;
    gen_req.request_id = req_id;
    gen_req.prompt_tokens = std::move(prompt_tokens);
    gen_req.sampling = std::move(sampling);
    gen_req.stream = stream;
    gen_req.cancel_flag = writer->cancel_flag();

    const uint32_t prompt_len = static_cast<uint32_t>(gen_req.prompt_tokens.size());

    struct CmplState {
        std::mutex              mu;
        std::condition_variable cv;
        std::vector<int32_t>    pending_tokens;
        bool                    engine_finished = false;
        bool                    done = false;
        bool                    notify_always = true;     // v0.20 fast path: false => wake only a sleeping consumer
        bool                    consumer_waiting = false; // HTTP thread blocked in cv.wait (guarded by mu)
        bool                    first_token_seen = false;
        uint32_t                tokens_seen = 0;
        FinishReason            finish_reason = FinishReason::None;
        RequestMetrics          final_metrics;
        std::string             error_message;
        std::string             acc_text;
        StopSequenceFilter      stop_filter;
        Clock::time_point       t_start;
        Clock::time_point       t_first_tok;
        Clock::time_point       t_end;

        explicit CmplState(std::vector<std::string> stops)
            : stop_filter(std::move(stops)),
              t_start(Clock::now()),
              t_first_tok(t_start),
              t_end(t_start) {
            pending_tokens.reserve(64);
        }
    };

    auto state = std::make_shared<CmplState>(std::move(stop_strings));
    auto cancel_flag = gen_req.cancel_flag;
    const bool v20_fast = http_v20_fast_enabled(); // once per request
    state->notify_always = !v20_fast;

    TokenCallback cb = [state](const TokenStreamEvent& ev) {
        bool wake = true;
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (state->engine_finished) return;
            auto now = Clock::now();
            if (!ev.token_ids.empty()) {
                if (!state->first_token_seen) {
                    state->first_token_seen = true;
                    state->t_first_tok = now;
                }
                state->pending_tokens.insert(state->pending_tokens.end(),
                                             ev.token_ids.begin(), ev.token_ids.end());
            }
            if (ev.finish_reason != FinishReason::None) {
                state->t_end = now;
                state->finish_reason = ev.finish_reason;
                state->final_metrics = ev.metrics;
                state->error_message = ev.error_message;
                state->engine_finished = true;
            }
            wake = state->notify_always || state->consumer_waiting; // v0.20: wake only a sleeping consumer
        }
        if (wake) state->cv.notify_one();
    };

    Status submit_st = burst_guard.submit_coalesced(gen_req, cb);
    if (!submit_st.ok()) {
        set_error(resp, status_to_http(submit_st.code), "server_error", submit_st.message);
        return;
    }

    if (stream) {
        writer->begin_sse();
        *handled_via_writer = true;
    }

    std::vector<int32_t> batch_tokens;
    batch_tokens.reserve(64);
    std::string wire_batch;
    if (stream) wire_batch.reserve(1024);

    // v0.20: prebuilt text-chunk prefix / constant suffix + reusable escape scratch (identical bytes), and bounded
    // coalescing of chunks whose tokens were already queued into one send() (decode granularity is unchanged: every
    // drained batch is still decoded on its own).
    std::string v20_text_prefix;
    std::string v20_esc;
    if (stream && v20_fast) {
        v20_text_prefix.append("{\"id\":");
        detail::append_json_string(cmpl_id, &v20_text_prefix);
        v20_text_prefix.append(",\"object\":\"text_completion\",\"created\":");
        v20_text_prefix.append(std::to_string(created_ts));
        v20_text_prefix.append(",\"model\":");
        detail::append_json_string(info.model_id, &v20_text_prefix);
        v20_text_prefix.append(",\"system_fingerprint\":");
        detail::append_json_string(info.system_fingerprint, &v20_text_prefix);
        v20_text_prefix.append(",\"choices\":[{\"index\":0,\"text\":");
        v20_esc.reserve(256u);
    }
    static constexpr std::string_view kV20TextSuffix = ",\"logprobs\":null,\"finish_reason\":null}]}";
    constexpr uint32_t kV20MaxCoalesceRounds = 8u;
    constexpr size_t   kV20MaxCoalesceBytes  = 32u * 1024u;
    uint32_t           coalesce_rounds       = 0u;
    auto more_queued = [&state]() {
        std::lock_guard<std::mutex> lock(state->mu);
        return !state->pending_tokens.empty() || state->engine_finished;
    };

    while (true) {
        bool is_finished = false;
        {
            std::unique_lock<std::mutex> lock(state->mu);
            if (v20_fast) {
                while (state->pending_tokens.empty() && !state->engine_finished) {
                    state->consumer_waiting = true;
                    state->cv.wait(lock);
                    state->consumer_waiting = false;
                }
            } else {
                state->cv.wait(lock, [&]() {
                    return !state->pending_tokens.empty() || state->engine_finished;
                });
            }
            batch_tokens.swap(state->pending_tokens);
            is_finished = state->engine_finished && state->pending_tokens.empty();
        }

        if (coalesce_rounds == 0u) wire_batch.clear(); // else: keep the not-yet-sent chunks of the previous round(s)
        std::string piece;
        if (!batch_tokens.empty()) {
            state->tokens_seen += static_cast<uint32_t>(batch_tokens.size());
            piece = detail::sanitize_utf8(
                tokenizer_.decode(batch_tokens.data(), batch_tokens.size(), /*skip_special=*/true));
            batch_tokens.clear();
        }

        if (!piece.empty()) {
            std::string emit = state->stop_filter.active() ? state->stop_filter.push(piece) : std::move(piece);
            if (state->stop_filter.hit && cancel_flag) {
                cancel_flag->store(true, std::memory_order_release);
            }
            if (!emit.empty()) {
                if (stream && v20_fast) {
                    v20_esc.clear();
                    detail::append_json_string(emit, &v20_esc);
                    SseWriter::append_sse_chunk3(v20_text_prefix, v20_esc, kV20TextSuffix, &wire_batch);
                } else if (stream) {
                    std::string chunk;
                    chunk.append("{\"id\":");
                    detail::append_json_string(cmpl_id, &chunk);
                    chunk.append(",\"object\":\"text_completion\",\"created\":");
                    chunk.append(std::to_string(created_ts));
                    chunk.append(",\"model\":");
                    detail::append_json_string(info.model_id, &chunk);
                    chunk.append(",\"system_fingerprint\":");
                    detail::append_json_string(info.system_fingerprint, &chunk);
                    chunk.append(",\"choices\":[{\"index\":0,\"text\":");
                    detail::append_json_string(emit, &chunk);
                    chunk.append(",\"logprobs\":null,\"finish_reason\":null}]}");
                    SseWriter::append_sse_chunk(chunk, &wire_batch);
                } else {
                    state->acc_text.append(emit);
                }
            }
        }

        if (is_finished) {
            if (state->stop_filter.active() && !state->stop_filter.hit) {
                std::string rem = state->stop_filter.flush();
                if (!rem.empty()) {
                    if (stream) {
                        std::string chunk;
                        chunk.append("{\"id\":");
                        detail::append_json_string(cmpl_id, &chunk);
                        chunk.append(",\"object\":\"text_completion\",\"created\":");
                        chunk.append(std::to_string(created_ts));
                        chunk.append(",\"model\":");
                        detail::append_json_string(info.model_id, &chunk);
                        chunk.append(",\"choices\":[{\"index\":0,\"text\":");
                        detail::append_json_string(rem, &chunk);
                        chunk.append(",\"logprobs\":null,\"finish_reason\":null}]}");
                        SseWriter::append_sse_chunk(chunk, &wire_batch);
                    } else {
                        state->acc_text.append(rem);
                    }
                }
            }
            if (state->stop_filter.hit) {
                state->finish_reason = FinishReason::Stop;
            }

            if (stream) {
                std::string fin;
                fin.append("{\"id\":");
                detail::append_json_string(cmpl_id, &fin);
                fin.append(",\"object\":\"text_completion\",\"created\":");
                fin.append(std::to_string(created_ts));
                fin.append(",\"model\":");
                detail::append_json_string(info.model_id, &fin);
                fin.append(",\"system_fingerprint\":");
                detail::append_json_string(info.system_fingerprint, &fin);
                fin.append(",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":");
                detail::append_json_string(finish_reason_str(state->finish_reason, false), &fin);
                fin.append("}]");
                if (include_usage) {
                    const uint32_t pt = state->final_metrics.prompt_tokens > 0
                                            ? state->final_metrics.prompt_tokens
                                            : prompt_len;
                    const uint32_t ct = state->final_metrics.completion_tokens > 0
                                            ? state->final_metrics.completion_tokens
                                            : state->tokens_seen;
                    const double p_ms = state->final_metrics.prompt_ms > 0.0
                                            ? state->final_metrics.prompt_ms
                                            : elapsed_ms(state->t_start, state->t_first_tok);
                    const double d_ms = state->final_metrics.decode_ms > 0.0
                                            ? state->final_metrics.decode_ms
                                            : elapsed_ms(state->t_first_tok, state->t_end);
                    append_usage_and_timings_fields(&fin, pt, state->final_metrics.cached_tokens,
                                                    ct, 0u, p_ms, d_ms);
                }
                fin.push_back('}');
                SseWriter::append_sse_chunk(fin, &wire_batch);
                SseWriter::append_done_chunk(&wire_batch);
                writer->write_raw_chunks(wire_batch, /*marks_finished=*/true);
            }
            state->done = true;
            break;
        } else if (stream && !wire_batch.empty()) {
            if (v20_fast && coalesce_rounds < kV20MaxCoalesceRounds && wire_batch.size() < kV20MaxCoalesceBytes &&
                more_queued()) {
                ++coalesce_rounds; // already-queued tokens join this send()
                continue;
            }
            writer->write_raw_chunks(wire_batch, /*marks_finished=*/false);
            coalesce_rounds = 0u;
        } else {
            coalesce_rounds = 0u;
        }
    }

    if (stream) return;

    const uint32_t pt = state->final_metrics.prompt_tokens > 0
                            ? state->final_metrics.prompt_tokens
                            : prompt_len;
    const uint32_t ct = state->final_metrics.completion_tokens > 0
                            ? state->final_metrics.completion_tokens
                            : state->tokens_seen;
    const double p_ms = state->final_metrics.prompt_ms > 0.0
                            ? state->final_metrics.prompt_ms
                            : elapsed_ms(state->t_start, state->t_first_tok);
    const double d_ms = state->final_metrics.decode_ms > 0.0
                            ? state->final_metrics.decode_ms
                            : elapsed_ms(state->t_first_tok, state->t_end);

    std::string out;
    out.append("{\"id\":");
    detail::append_json_string(cmpl_id, &out);
    out.append(",\"object\":\"text_completion\",\"created\":");
    out.append(std::to_string(created_ts));
    out.append(",\"model\":");
    detail::append_json_string(info.model_id, &out);
    out.append(",\"system_fingerprint\":");
    detail::append_json_string(info.system_fingerprint, &out);
    out.append(",\"choices\":[{\"index\":0,\"text\":");
    detail::append_json_string(state->acc_text, &out);
    out.append(",\"logprobs\":null,\"finish_reason\":");
    detail::append_json_string(finish_reason_str(state->finish_reason, false), &out);
    out.append("}]");
    append_usage_and_timings_fields(&out, pt, state->final_metrics.cached_tokens, ct, 0u, p_ms, d_ms);
    out.push_back('}');

    resp->status = 200;
    resp->body = std::move(out);
}

} // namespace stator::server
