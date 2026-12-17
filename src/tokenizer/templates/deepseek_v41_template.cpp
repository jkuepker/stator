// src/tokenizer/templates/deepseek_v41_template.cpp — DeepSeek-V4.1 chat renderer (`encoding/encoding.py`
// `encode_messages` + `chat_template.jinja`, byte-for-byte).
//
// The renderer builds the ordered segment list `[(text, is_control_token)]` that `encoding.py::_Prompt` tracks as
// `special_spans`; `render` concatenates the texts and `encode_chat` encodes every control segment with
// `allow_special = true` and every data segment with `encode_ordinary`, so user / tool / model text can never inject
// `<｜User｜>`, `<think>`, `｜DSML｜`, ... (same as `tokenize_prompt`). Adjacent data pieces are coalesced into ONE segment
// (the reference encodes the text between control spans in a single call).
//
//   <｜begin▁of▁sentence｜>
//   [idx 0]       <｜System｜> (if thinking, or the first message is a system message)
//                 "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
//                 (thinking only; budget: low/minimal=50, none/medium/high/xhigh=75, max=100, or an int in [1,100])
//   [system]      ({<｜System｜> if idx > 0}){content}[\n\n## Tools …schemas…\n]    (`developer` == `system`)
//   [user]        <｜User｜>{blocks joined by \n\n}    (text | <tool_result>{content}</tool_result>)
//                 consecutive user / tool messages merge into ONE user message; tool results are reordered to the
//                 `tool_calls` order of the preceding assistant message (stable)
//   [latest_reminder] <｜latest_reminder｜>{content}
//   [assistant]   [{reasoning}</think>]{content}[\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="…">\n<｜DSML｜ parameter name="k"
//                 string="true|false">v</｜DSML｜ parameter>…\n</｜DSML｜ invoke>\n</｜DSML｜ calls>]<｜end▁of▁sentence｜>
//                 `{reasoning}</think>` only in thinking mode and (tools present || after the last user turn)
//   [transition]  after a user / mid-conversation system message that is last (with `add_generation_prompt`) or is
//                 followed by an assistant / latest_reminder message: <｜Assistant｜> then `<think>` (thinking and
//                 (tools present || idx >= last user turn)) else `</think>`; `out_starts_in_reasoning` is true iff the
//                 prompt ends with that `<think>`.
//
// `tools` (ChatRenderOptions) attach to a leading system message, or to a new empty one (jinja). Tool declarations use
// Python `json.dumps(ensure_ascii=False)` separators; tool-call arguments are `json.loads`-ed (twice for double
// encoded strings) and every value is `string="true"` + raw text (str) or `string="false"` + Python `json.dumps`.

#include "../deepseek_v41_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stator {
namespace {

using dsv41_tok::PyJson;
using dsv41_tok::PyJsonParser;

// ============================================================================
// Segments
// ============================================================================
struct Segment {
    std::string text;
    bool        special = false;
};

class SegmentList {
public:
    void sp(std::string_view text) {
        if (!text.empty()) segs_.push_back({std::string(text), true});
    }
    void pl(std::string_view text) {
        if (text.empty()) return;
        if (!segs_.empty() && !segs_.back().special) {
            segs_.back().text.append(text);
        } else {
            segs_.push_back({std::string(text), false});
        }
    }
    // Template literal: the three protocol tokens the reference marks `_special(...)` inside its templates.
    void tpl(std::string_view text) {
        while (!text.empty()) {
            size_t best = std::string_view::npos;
            std::string_view lit;
            for (std::string_view cand : {dsv41_tok::kLitDsml, dsv41_tok::kLitThinkBegin, dsv41_tok::kLitThinkEnd}) {
                const size_t p = text.find(cand);
                if (p != std::string_view::npos && p < best) {
                    best = p;
                    lit = cand;
                }
            }
            if (best == std::string_view::npos) {
                pl(text);
                return;
            }
            pl(text.substr(0, best));
            sp(lit);
            text.remove_prefix(best + lit.size());
        }
    }
    // `encoding.py::_assistant_content`: the eight grounding markers stay control tokens.
    void assistant_text(std::string_view text) {
        while (!text.empty()) {
            size_t best = std::string_view::npos;
            std::string_view lit;
            for (std::string_view cand : dsv41_tok::kGroundingTokens) {
                const size_t p = text.find(cand);
                if (p != std::string_view::npos && p < best) {
                    best = p;
                    lit = cand;
                }
            }
            if (best == std::string_view::npos) {
                pl(text);
                return;
            }
            pl(text.substr(0, best));
            sp(lit);
            text.remove_prefix(best + lit.size());
        }
    }
    std::vector<Segment>& segments() { return segs_; }

private:
    std::vector<Segment> segs_;
};

// ============================================================================
// Message model after `merge_tool_messages` / `sort_tool_results_by_call_order`
// ============================================================================
struct Block {
    bool        tool_result = false;
    std::string text;         // text block text / tool_result content
    std::string tool_use_id;  // tool_result only
};

struct Msg {
    std::string               role;  // system | user | assistant | latest_reminder
    std::string               content;
    std::string               reasoning;
    std::vector<ToolCallSpec> tool_calls;
    std::vector<Block>        blocks;  // user only
    bool                      has_tools = false;  // system only
};

Status invalid(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, m); }

bool has_image_placeholder(std::string_view s) { return s.find(dsv41_tok::kLitImage) != std::string_view::npos; }

// `_split_tool_name` + `_tool_name_for_encoding` without an explicit namespace: "a::b" is valid, "a::b::c" is not.
Status check_tool_name(const std::string& name) {
    const size_t p = name.find("::");
    if (p != std::string::npos && name.find("::", p + 2) != std::string::npos) {
        return invalid("Tool name must not contain '::' more than once: " + name);
    }
    return Status::Ok();
}

// ============================================================================
// Thinking controls
// ============================================================================
Status resolve_thinking(const ChatRenderOptions& opts, bool* thinking, int* budget) {
    if (opts.reasoning_effort_str.has_value() && opts.reasoning_effort_num.has_value()) {
        return invalid("specify only one of reasoning_effort (string) and reasoning_effort (number)");
    }
    int b = 75;  // DEFAULT_REASONING_EFFORT = "high"
    bool is_none = false;
    if (opts.reasoning_effort_str.has_value()) {
        const std::string& e = *opts.reasoning_effort_str;
        if (e == "none") { b = 75; is_none = true; }
        else if (e == "minimal" || e == "low") b = 50;
        else if (e == "medium" || e == "high" || e == "xhigh") b = 75;
        else if (e == "max") b = 100;
        else return invalid("Invalid reasoning effort: " + e + ", should be int within [1,100] or one of \"low\", \"high\", \"max\"");
    } else if (opts.reasoning_effort_num.has_value()) {
        const double v = *opts.reasoning_effort_num;
        if (!(v >= 1.0 && v <= 100.0) || v != std::floor(v)) {
            return invalid("Invalid reasoning effort, should be int within [1,100] or one of \"low\", \"high\", \"max\"");
        }
        b = static_cast<int>(v);
    }
    *thinking = opts.enable_thinking.has_value() ? *opts.enable_thinking : !is_none;
    *budget = b;
    return Status::Ok();
}

// ============================================================================
// Tool declarations / tool calls
// ============================================================================
Status render_tool_schema(const ToolDeclaration& t, std::string* out) {
    if (Status st = check_tool_name(t.name); !st.ok()) return st;
    PyJson obj;
    obj.kind = PyJson::Kind::Object;
    PyJson name;
    name.kind = PyJson::Kind::Str;
    name.text = t.name;
    obj.keys.emplace_back("name");
    obj.arr.push_back(std::move(name));
    if (!t.description.empty()) {
        PyJson d;
        d.kind = PyJson::Kind::Str;
        d.text = t.description;
        obj.keys.emplace_back("description");
        obj.arr.push_back(std::move(d));
    }
    if (!t.parameters_json.empty()) {
        PyJson p;
        if (!PyJsonParser(t.parameters_json).parse(&p)) {
            return invalid("tool '" + t.name + "' parameters_json is not valid JSON");
        }
        obj.keys.emplace_back("parameters");
        obj.arr.push_back(std::move(p));
    }
    dsv41_tok::py_dumps(obj, /*compact=*/false, out);
    return Status::Ok();
}

Status render_tools(const std::vector<ToolDeclaration>& tools, SegmentList* sl) {
    std::string schemas;
    for (size_t i = 0; i < tools.size(); ++i) {
        if (i) schemas.push_back('\n');
        if (Status st = render_tool_schema(tools[i], &schemas); !st.ok()) return st;
    }
    sl->tpl(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a "
        "\"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
        "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n"
        "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
        "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
        "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
        "<think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    sl->pl(schemas);
    sl->pl("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    return Status::Ok();
}

// `encoding.py::encode_arguments_to_dsml` parameter extraction (tolerates JSON strings, also double-encoded ones).
void extract_arguments(const std::string& arguments, std::vector<std::pair<std::string, PyJson>>* params) {
    PyJson cur;
    cur.kind = PyJson::Kind::Str;
    cur.text = arguments;
    for (int i = 0; i < 2 && cur.kind == PyJson::Kind::Str; ++i) {
        PyJson parsed;
        if (!PyJsonParser(cur.text).parse(&parsed)) break;
        cur = std::move(parsed);
    }
    params->clear();
    if (cur.kind == PyJson::Kind::Object) {
        for (size_t i = 0; i < cur.keys.size(); ++i) params->emplace_back(std::move(cur.keys[i]), std::move(cur.arr[i]));
        return;
    }
    PyJson v;
    v.kind = PyJson::Kind::Str;
    v.text = arguments;
    params->emplace_back("arguments", std::move(v));
}

Status render_tool_calls(const std::vector<ToolCallSpec>& calls, SegmentList* sl) {
    sl->tpl("\n\n<｜DSML｜ calls>\n");
    for (size_t i = 0; i < calls.size(); ++i) {
        const ToolCallSpec& tc = calls[i];
        if (Status st = check_tool_name(tc.name); !st.ok()) return st;
        if (i) sl->pl("\n");
        sl->tpl("<｜DSML｜ invoke name=\"");
        sl->pl(tc.name);
        sl->tpl("\">\n");
        std::vector<std::pair<std::string, PyJson>> params;
        extract_arguments(tc.arguments_json, &params);
        for (size_t k = 0; k < params.size(); ++k) {
            if (k) sl->pl("\n");
            const PyJson& v = params[k].second;
            const bool is_str = v.kind == PyJson::Kind::Str;
            sl->tpl("<｜DSML｜ parameter name=\"");
            sl->assistant_text(params[k].first);
            sl->pl(is_str ? "\" string=\"true\">" : "\" string=\"false\">");
            if (is_str) {
                sl->assistant_text(v.text);
            } else {
                std::string j;
                dsv41_tok::py_dumps(v, /*compact=*/false, &j);
                sl->assistant_text(j);
            }
            sl->tpl("</｜DSML｜ parameter>");
        }
        sl->tpl("\n</｜DSML｜ invoke>");
    }
    sl->tpl("\n</｜DSML｜ calls>");
    return Status::Ok();
}

// ============================================================================
// Renderer
// ============================================================================
class DeepSeekV41ChatTemplate final : public ChatTemplateRenderer {
public:
    explicit DeepSeekV41ChatTemplate(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}

    Status render(const std::vector<ChatMessage>& messages,
                  const ChatRenderOptions& opts,
                  std::string* out_rendered) const override {
        if (!out_rendered) return invalid("out_rendered is null");
        std::vector<Segment> segs;
        bool starts = false;
        if (Status st = build_segments(messages, opts, &segs, &starts); !st.ok()) return st;
        out_rendered->clear();
        for (const Segment& s : segs) out_rendered->append(s.text);
        return Status::Ok();
    }

    Status encode_chat(const std::vector<ChatMessage>& messages,
                       const ChatRenderOptions& opts,
                       std::vector<int32_t>* out_ids,
                       bool* out_starts_in_reasoning) const override {
        if (!out_ids) return invalid("out_ids is null");
        std::vector<Segment> segs;
        bool starts = false;
        if (Status st = build_segments(messages, opts, &segs, &starts); !st.ok()) return st;
        out_ids->clear();
        std::vector<int32_t> piece;
        for (const Segment& s : segs) {
            if (Status st = tokenizer_.encode(s.text, s.special, &piece); !st.ok()) return st;
            out_ids->insert(out_ids->end(), piece.begin(), piece.end());
        }
        if (out_starts_in_reasoning) *out_starts_in_reasoning = starts;
        return Status::Ok();
    }

private:
    // `merge_tool_messages` + top-level tools + `sort_tool_results_by_call_order`.
    static Status normalize(const std::vector<ChatMessage>& in, const ChatRenderOptions& opts, std::vector<Msg>* out) {
        std::vector<Msg> merged;
        for (const ChatMessage& m : in) {
            if (has_image_placeholder(m.content) || has_image_placeholder(m.reasoning_content)) {
                return invalid("Message content contains image special token " + std::string(dsv41_tok::kLitImage) +
                               ". Images should be provided as image content blocks.");
            }
            std::string role = m.role;
            if (role == "developer") role = "system";
            if (role == "tool") {
                Block b;
                b.tool_result = true;
                b.text = m.content;
                b.tool_use_id = m.tool_call_id;
                if (!merged.empty() && merged.back().role == "user") {
                    merged.back().blocks.push_back(std::move(b));
                } else {
                    Msg u;
                    u.role = "user";
                    u.blocks.push_back(std::move(b));
                    merged.push_back(std::move(u));
                }
            } else if (role == "user") {
                Block b;
                b.text = m.content;
                if (!merged.empty() && merged.back().role == "user") {
                    merged.back().blocks.push_back(std::move(b));
                } else {
                    Msg u;
                    u.role = "user";
                    u.blocks.push_back(std::move(b));
                    merged.push_back(std::move(u));
                }
            } else if (role == "system" || role == "assistant" || role == "latest_reminder") {
                Msg x;
                x.role = std::move(role);
                x.content = m.content;
                x.reasoning = m.reasoning_content;
                x.tool_calls = m.tool_calls;
                merged.push_back(std::move(x));
            } else {
                return invalid("Unknown role: " + m.role);
            }
        }
        if (!opts.tools.empty()) {
            if (!merged.empty() && merged.front().role == "system") {
                merged.front().has_tools = true;
            } else {
                Msg s;
                s.role = "system";
                s.has_tools = true;
                merged.insert(merged.begin(), std::move(s));
            }
        }
        // Reorder tool_result blocks to the preceding assistant's tool_calls order (stable).
        std::unordered_map<std::string, size_t> order;
        for (Msg& m : merged) {
            if (m.role == "assistant" && !m.tool_calls.empty()) {
                order.clear();
                for (size_t i = 0; i < m.tool_calls.size(); ++i) {
                    if (!m.tool_calls[i].id.empty()) order[m.tool_calls[i].id] = i;
                }
            } else if (m.role == "user") {
                std::vector<Block*> results;
                for (Block& b : m.blocks) if (b.tool_result) results.push_back(&b);
                if (results.size() > 1 && !order.empty()) {
                    std::vector<Block> sorted;
                    sorted.reserve(results.size());
                    for (Block* b : results) sorted.push_back(*b);
                    std::stable_sort(sorted.begin(), sorted.end(), [&](const Block& a, const Block& b) {
                        const auto ia = order.find(a.tool_use_id);
                        const auto ib = order.find(b.tool_use_id);
                        return (ia == order.end() ? 0u : ia->second) < (ib == order.end() ? 0u : ib->second);
                    });
                    size_t k = 0;
                    for (Block& b : m.blocks) if (b.tool_result) b = sorted[k++];
                }
            }
        }
        *out = std::move(merged);
        return Status::Ok();
    }

    static bool starts_turn(const Msg& m, size_t idx) {
        if (m.role == "user") {
            if (m.blocks.empty()) return true;
            for (const Block& b : m.blocks) if (!b.tool_result) return true;
            return false;  // only tool results: not a new turn
        }
        return m.role == "system" && idx > 0;
    }

    Status build_segments(const std::vector<ChatMessage>& messages,
                          const ChatRenderOptions& opts,
                          std::vector<Segment>* out,
                          bool* starts_in_reasoning) const {
        bool thinking = true;
        int budget = 75;
        if (Status st = resolve_thinking(opts, &thinking, &budget); !st.ok()) return st;
        std::vector<Msg> msgs;
        if (Status st = normalize(messages, opts, &msgs); !st.ok()) return st;

        int64_t last_user = -1;
        for (size_t i = msgs.size(); i-- > 0;) {
            if (starts_turn(msgs[i], i)) {
                last_user = static_cast<int64_t>(i);
                break;
            }
        }
        bool has_tools = false;
        for (const Msg& m : msgs) has_tools = has_tools || m.has_tools;
        const bool drop = !has_tools;  // `drop_thinking` defaults to true; tools anywhere disable it

        SegmentList sl;
        sl.sp(dsv41_tok::kLitBos);
        bool open_think_state = false;  // the most recent generation header left the model inside <think>
        for (size_t idx = 0; idx < msgs.size(); ++idx) {
            const Msg& m = msgs[idx];
            const int64_t i64 = static_cast<int64_t>(idx);
            if (idx == 0) {
                if (thinking || m.role == "system") sl.sp(dsv41_tok::kLitSystem);
                if (thinking) {
                    sl.pl("Reasoning Effort: " + std::to_string(budget) +
                          " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
                }
            }
            if (m.role == "system") {
                if (idx > 0) sl.sp(dsv41_tok::kLitSystem);
                sl.pl(m.content);
                if (m.has_tools) {
                    sl.pl("\n\n");
                    if (Status st = render_tools(opts.tools, &sl); !st.ok()) return st;
                }
            } else if (m.role == "user") {
                sl.sp(dsv41_tok::kLitUser);
                bool first = true;
                for (const Block& b : m.blocks) {
                    if (!first) sl.pl("\n\n");
                    first = false;
                    if (b.tool_result) {
                        sl.pl("<tool_result>");
                        sl.pl(b.text);
                        sl.pl("</tool_result>");
                    } else {
                        sl.pl(b.text);
                    }
                }
            } else if (m.role == "latest_reminder") {
                sl.sp(dsv41_tok::kLitLatestReminder);
                sl.pl(m.content);
            } else {  // assistant
                open_think_state = false;
                if (thinking && (!drop || i64 > last_user)) {
                    sl.assistant_text(m.reasoning);
                    sl.sp(dsv41_tok::kLitThinkEnd);
                }
                sl.assistant_text(m.content);
                if (!m.tool_calls.empty()) {
                    if (Status st = render_tool_calls(m.tool_calls, &sl); !st.ok()) return st;
                }
                sl.sp(dsv41_tok::kLitEos);
            }

            // Transition tokens.
            const bool last = idx + 1 == msgs.size();
            if (!last && msgs[idx + 1].role != "assistant" && msgs[idx + 1].role != "latest_reminder") continue;
            if ((m.role == "user" || (m.role == "system" && idx > 0)) && (opts.add_generation_prompt || !last)) {
                sl.sp(dsv41_tok::kLitAssistant);
                const bool open_think = thinking && (!drop || i64 >= last_user);
                sl.sp(open_think ? dsv41_tok::kLitThinkBegin : dsv41_tok::kLitThinkEnd);
                open_think_state = open_think;
            }
        }
        *starts_in_reasoning = open_think_state;
        *out = std::move(sl.segments());
        return Status::Ok();
    }

    const Tokenizer& tokenizer_;
};

} // namespace

Status create_deepseek_v41_chat_template(const Tokenizer& tokenizer, std::unique_ptr<ChatTemplateRenderer>* out) {
    if (!out) return invalid("create_deepseek_v41_chat_template out pointer is null");
    dsv41_tok::ControlIds ids;
    if (Status st = dsv41_tok::resolve_control_ids(tokenizer, &ids, /*require_all=*/true); !st.ok()) return st;
    *out = std::make_unique<DeepSeekV41ChatTemplate>(tokenizer);
    return Status::Ok();
}

} // namespace stator
