// src/tokenizer/json_grammar.cpp — Fast JSON-Schema Constrained Token Mask for OpenAI `response_format`
//
// Supports full JSON Schema subset used by `localeval quality` (GSM8K, MMLU, IFEval, ARC, BoolQ, etc.):
//   - object (properties, required, additionalProperties), array (items, minItems, maxItems),
//     string (minLength, maxLength, full RFC 8259 escapes + UTF-8 validation), integer, number,
//     boolean, null, enum, const, anyOf / oneOf / type arrays, local $defs / definitions / $ref.
//   - Precomputes first-byte token buckets and plain-string / whitespace bitsets for sub-millisecond
//     mask generation across the whole vocab.
//   - Family-agnostic (AGENTS.md §2.3): mask size is `ceil(tokenizer.vocab_size_real() / 32)` words and the
//     "value complete" terminator ids come from the tokenizer (`VocabFastView::grammar_terminator_ids()`,
//     else EOS + `special_ids().stop_ids`). No family constant appears here.

#include "stator/tokenizer.hpp"
#include "tokenizer_internal.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stator {
namespace {

constexpr uint32_t kMaxActiveStates = 48;
constexpr uint32_t kNoMaxLimit      = std::numeric_limits<uint32_t>::max();

inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_hex_digit(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline void set_bit(uint32_t* bits, size_t num_words, uint32_t id) noexcept {
    size_t w = id >> 5;
    if (w < num_words) {
        bits[w] |= (1u << (id & 31u));
    }
}

// ============================================================================
// Compiled Schema IR
// ============================================================================
enum class NodeKind : uint8_t {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Enum,
    Array,
    Object,
    Union,
};

struct ObjectProp {
    std::string name;
    std::string quoted_key; // exact JSON string literal `"name"`
    uint32_t    schema_id = 0;
    bool        required  = false;
};

struct SchemaNode {
    NodeKind kind = NodeKind::Any;

    // String bounds
    uint32_t min_length = 0;
    uint32_t max_length = kNoMaxLimit;

    // Enum / const exact JSON literals (e.g. `"A"`, `1`, `true`, `null`)
    std::vector<std::string> enum_literals;

    // Array
    uint32_t items_schema = 0;
    uint32_t min_items    = 0;
    uint32_t max_items    = kNoMaxLimit;

    // Object
    std::vector<ObjectProp> props;
    uint64_t required_mask        = 0;
    bool     allow_additional     = false;
    uint32_t additional_schema    = 0;

    // Union (anyOf / oneOf / multi-type)
    std::vector<uint32_t> variants;
};

struct CompiledSchema {
    std::vector<SchemaNode> nodes;
    uint32_t root_id = 0;
    uint32_t any_id  = 0;
};

class SchemaCompiler {
public:
    Status compile(std::string_view raw_json, CompiledSchema* out) {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(raw_json.data(), raw_json.size());
        simdjson::dom::element root;
        auto err = parser.parse(padded).get(root);
        if (err) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "Invalid JSON schema: " + std::string(simdjson::error_message(err)));
        }
        root_el_ = root;

        // Node 0 is always the shared `Any` schema node.
        SchemaNode any_node;
        any_node.kind = NodeKind::Any;
        schema_.nodes.push_back(std::move(any_node));
        schema_.any_id = 0;

        // Collect $defs and definitions at root for $ref resolution.
        collect_defs(root, "$defs");
        collect_defs(root, "definitions");

        uint32_t root_id = 0;
        Status st = compile_node(root, &root_id);
        if (!st.ok()) return st;

        schema_.root_id = root_id;
        *out = std::move(schema_);
        return Status::Ok();
    }

private:
    void collect_defs(simdjson::dom::element root, const char* key) {
        simdjson::dom::object defs;
        if (root[key].get_object().get(defs) == simdjson::SUCCESS) {
            for (auto kv : defs) {
                std::string ref = std::string("#/") + key + "/" + std::string(kv.key);
                def_elements_[ref] = kv.value;
            }
        }
    }

    uint32_t alloc_node(SchemaNode n) {
        uint32_t id = static_cast<uint32_t>(schema_.nodes.size());
        schema_.nodes.push_back(std::move(n));
        return id;
    }

    Status compile_node(simdjson::dom::element el, uint32_t* out_id) {
        if (el.type() == simdjson::dom::element_type::BOOL) {
            // JSON Schema boolean schema: true -> Any, false -> empty Union (unsatisfiable)
            if (el.get_bool().value()) {
                *out_id = schema_.any_id;
            } else {
                SchemaNode n;
                n.kind = NodeKind::Union;
                *out_id = alloc_node(std::move(n));
            }
            return Status::Ok();
        }
        simdjson::dom::object obj;
        if (el.get_object().get(obj) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "JSON schema node must be an object or boolean");
        }

        // 1. Handle $ref
        std::string_view ref_sv;
        if (obj["$ref"].get_string().get(ref_sv) == simdjson::SUCCESS) {
            std::string ref_key(ref_sv);
            if (auto it = ref_ids_.find(ref_key); it != ref_ids_.end()) {
                *out_id = it->second;
                return Status::Ok();
            }
            auto def_it = def_elements_.find(ref_key);
            if (def_it == def_elements_.end()) {
                return Status::Err(ErrorCode::InvalidArgument, "Unresolved JSON schema $ref: " + ref_key);
            }
            // Reserve node slot first to support recursive $ref cycles cleanly!
            uint32_t placeholder = alloc_node(SchemaNode{});
            ref_ids_[ref_key] = placeholder;
            uint32_t compiled_id = 0;
            Status st = compile_node(def_it->second, &compiled_id);
            if (!st.ok()) return st;
            // Copy compiled definition into placeholder slot so cyclic refs resolve seamlessly.
            schema_.nodes[placeholder] = schema_.nodes[compiled_id];
            *out_id = placeholder;
            return Status::Ok();
        }

        // 2. Handle const
        simdjson::dom::element const_el;
        if (obj["const"].get(const_el) == simdjson::SUCCESS) {
            SchemaNode n;
            n.kind = NodeKind::Enum;
            std::string raw = simdjson::minify(const_el);
            std::string canon;
            if (detail::canonicalize_json(raw, /*sort_keys_recursive=*/false, &canon).ok()) {
                n.enum_literals.push_back(std::move(canon));
            } else {
                n.enum_literals.push_back(std::move(raw));
            }
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }

        // 3. Handle enum
        simdjson::dom::array enum_arr;
        if (obj["enum"].get_array().get(enum_arr) == simdjson::SUCCESS) {
            SchemaNode n;
            n.kind = NodeKind::Enum;
            for (simdjson::dom::element item : enum_arr) {
                std::string raw = simdjson::minify(item);
                std::string canon;
                if (detail::canonicalize_json(raw, /*sort_keys_recursive=*/false, &canon).ok()) {
                    n.enum_literals.push_back(std::move(canon));
                } else {
                    n.enum_literals.push_back(std::move(raw));
                }
            }
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }

        // 4. Handle anyOf / oneOf
        for (const char* uk : {"anyOf", "oneOf"}) {
            simdjson::dom::array arr;
            if (obj[uk].get_array().get(arr) == simdjson::SUCCESS) {
                SchemaNode n;
                n.kind = NodeKind::Union;
                for (simdjson::dom::element sub : arr) {
                    uint32_t sub_id = 0;
                    Status st = compile_node(sub, &sub_id);
                    if (!st.ok()) return st;
                    n.variants.push_back(sub_id);
                }
                *out_id = alloc_node(std::move(n));
                return Status::Ok();
            }
        }

        // 5. Handle `type` (string or array of strings)
        simdjson::dom::element type_el;
        if (obj["type"].get(type_el) == simdjson::SUCCESS) {
            if (type_el.type() == simdjson::dom::element_type::ARRAY) {
                SchemaNode n;
                n.kind = NodeKind::Union;
                simdjson::dom::array type_arr;
                if (type_el.get_array().get(type_arr) == simdjson::SUCCESS) {
                    for (simdjson::dom::element t : type_arr) {
                        std::string_view tsv;
                        if (t.get_string().get(tsv) != simdjson::SUCCESS) continue;
                        uint32_t sub_id = 0;
                        Status st = compile_typed_object(tsv, obj, &sub_id);
                        if (!st.ok()) return st;
                        n.variants.push_back(sub_id);
                    }
                }
                *out_id = alloc_node(std::move(n));
                return Status::Ok();
            }
            std::string_view tsv;
            if (type_el.get_string().get(tsv) == simdjson::SUCCESS) {
                return compile_typed_object(tsv, obj, out_id);
            }
        }

        // 6. Infer object/array if properties or items are present without explicit `type`
        simdjson::dom::element tmp;
        if (obj["properties"].get(tmp) == simdjson::SUCCESS) {
            return compile_typed_object("object", obj, out_id);
        }
        if (obj["items"].get(tmp) == simdjson::SUCCESS) {
            return compile_typed_object("array", obj, out_id);
        }

        *out_id = schema_.any_id;
        return Status::Ok();
    }

    Status compile_typed_object(std::string_view type_name,
                                simdjson::dom::object obj,
                                uint32_t* out_id) {
        if (type_name == "null") {
            SchemaNode n;
            n.kind = NodeKind::Null;
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }
        if (type_name == "boolean") {
            SchemaNode n;
            n.kind = NodeKind::Boolean;
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }
        if (type_name == "integer") {
            SchemaNode n;
            n.kind = NodeKind::Integer;
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }
        if (type_name == "number") {
            SchemaNode n;
            n.kind = NodeKind::Number;
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }
        if (type_name == "string") {
            SchemaNode n;
            n.kind = NodeKind::String;
            uint64_t v = 0;
            if (obj["minLength"].get_uint64().get(v) == simdjson::SUCCESS) {
                n.min_length = static_cast<uint32_t>(std::min<uint64_t>(v, kNoMaxLimit));
            }
            if (obj["maxLength"].get_uint64().get(v) == simdjson::SUCCESS) {
                n.max_length = static_cast<uint32_t>(std::min<uint64_t>(v, kNoMaxLimit));
            }
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }
        if (type_name == "array") {
            SchemaNode n;
            n.kind = NodeKind::Array;
            n.items_schema = schema_.any_id;
            simdjson::dom::element items_el;
            if (obj["items"].get(items_el) == simdjson::SUCCESS) {
                uint32_t items_id = 0;
                Status st = compile_node(items_el, &items_id);
                if (!st.ok()) return st;
                n.items_schema = items_id;
            }
            uint64_t v = 0;
            if (obj["minItems"].get_uint64().get(v) == simdjson::SUCCESS) {
                n.min_items = static_cast<uint32_t>(std::min<uint64_t>(v, kNoMaxLimit));
            }
            if (obj["maxItems"].get_uint64().get(v) == simdjson::SUCCESS) {
                n.max_items = static_cast<uint32_t>(std::min<uint64_t>(v, kNoMaxLimit));
            }
            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }
        if (type_name == "object") {
            SchemaNode n;
            n.kind = NodeKind::Object;

            std::vector<std::string> required_list;
            simdjson::dom::array req_arr;
            if (obj["required"].get_array().get(req_arr) == simdjson::SUCCESS) {
                for (simdjson::dom::element r : req_arr) {
                    std::string_view rsv;
                    if (r.get_string().get(rsv) == simdjson::SUCCESS) {
                        required_list.emplace_back(rsv);
                    }
                }
            }

            simdjson::dom::object props_obj;
            if (obj["properties"].get_object().get(props_obj) == simdjson::SUCCESS) {
                for (auto kv : props_obj) {
                    uint32_t prop_schema = 0;
                    Status st = compile_node(kv.value, &prop_schema);
                    if (!st.ok()) return st;
                    ObjectProp prop;
                    prop.name = std::string(kv.key);
                    detail::append_json_string(prop.name, &prop.quoted_key);
                    prop.schema_id = prop_schema;
                    prop.required =
                        std::find(required_list.begin(), required_list.end(), prop.name) !=
                        required_list.end();
                    if (prop.required && n.props.size() < 64) {
                        n.required_mask |= (1ULL << n.props.size());
                    }
                    n.props.push_back(std::move(prop));
                }
            }

            // additionalProperties:
            //   - explicit false -> false
            //   - explicit true -> true (Any)
            //   - explicit schema object -> true (compiled schema)
            //   - omitted -> true if props is empty (e.g. `{"type":"object"}`), else false
            //     (matches strict structured outputs / Pydantic BaseModel schemas in localeval!)
            simdjson::dom::element add_el;
            if (obj["additionalProperties"].get(add_el) == simdjson::SUCCESS) {
                if (add_el.type() == simdjson::dom::element_type::BOOL) {
                    n.allow_additional = add_el.get_bool().value();
                    n.additional_schema = schema_.any_id;
                } else if (add_el.type() == simdjson::dom::element_type::OBJECT) {
                    n.allow_additional = true;
                    Status st = compile_node(add_el, &n.additional_schema);
                    if (!st.ok()) return st;
                }
            } else {
                n.allow_additional = n.props.empty();
                n.additional_schema = schema_.any_id;
            }

            *out_id = alloc_node(std::move(n));
            return Status::Ok();
        }
        *out_id = schema_.any_id;
        return Status::Ok();
    }

    CompiledSchema schema_;
    simdjson::dom::element root_el_;
    std::unordered_map<std::string, simdjson::dom::element> def_elements_;
    std::unordered_map<std::string, uint32_t> ref_ids_;
};

// ============================================================================
// Byte-Level Pushdown Automaton State
// ============================================================================
enum class FrameKind : uint8_t {
    RootDone,
    Value,
    Literal,
    String,
    Number,
    Array,
    Object,
};

enum class StrPhase : uint8_t {
    ExpectQuote = 0,
    Body        = 1,
    Escape      = 2,
    HexEscape   = 3,
};

enum class NumPhase : uint8_t {
    Start      = 0,
    AfterMinus = 1,
    AfterZero  = 2,
    IntDigits  = 3,
    FracStart  = 4,
    FracDigits = 5,
    ExpSign    = 6,
    ExpStart   = 7,
    ExpDigits  = 8,
};

enum class ArrPhase : uint8_t {
    ExpectLBracket = 0,
    FirstOrClose   = 1,
    AfterItem      = 2,
    AfterComma     = 3,
};

enum class ObjPhase : uint8_t {
    ExpectLBrace = 0,
    FirstOrClose = 1,
    AfterKey     = 2,
    AfterItem    = 3,
    AfterComma   = 4,
};

struct Frame {
    FrameKind   kind      = FrameKind::RootDone;
    uint8_t     phase     = 0;
    uint8_t     aux_u8    = 0; // String: utf8_rem or hex_rem; Number: is_int
    uint8_t     aux_u8_b  = 0; // String: utf8_lead_byte for overlong/surrogate validation
    uint32_t    node_id   = 0;
    uint32_t    pos       = 0; // Literal pos / String char_len / Array count / Object cur_prop
    uint64_t    mask      = 0; // Object seen_mask
    const char* lit_ptr   = nullptr;
    uint32_t    lit_len   = 0;

    bool operator==(const Frame& o) const noexcept {
        return kind == o.kind && phase == o.phase && aux_u8 == o.aux_u8 &&
               aux_u8_b == o.aux_u8_b && node_id == o.node_id && pos == o.pos &&
               mask == o.mask && lit_ptr == o.lit_ptr && lit_len == o.lit_len;
    }
};

struct ParseState {
    std::vector<Frame> stack;

    bool operator==(const ParseState& o) const noexcept {
        return stack == o.stack;
    }
};

inline bool is_number_complete_phase(uint8_t phase) noexcept {
    return phase == static_cast<uint8_t>(NumPhase::AfterZero) ||
           phase == static_cast<uint8_t>(NumPhase::IntDigits) ||
           phase == static_cast<uint8_t>(NumPhase::FracDigits) ||
           phase == static_cast<uint8_t>(NumPhase::ExpDigits);
}

bool is_state_terminated(const ParseState& st) noexcept {
    if (st.stack.empty()) return false;
    const Frame& top = st.stack.back();
    if (top.kind == FrameKind::RootDone) return true;
    if (top.kind == FrameKind::Number && is_number_complete_phase(top.phase) &&
        st.stack.size() == 2 && st.stack[0].kind == FrameKind::RootDone) {
        return true;
    }
    return false;
}

void push_unique_state(std::vector<ParseState>* out, ParseState st) {
    if (out->size() >= kMaxActiveStates) return;
    for (const auto& existing : *out) {
        if (existing == st) return;
    }
    out->push_back(std::move(st));
}

// Forward declaration for mutual recursion on value dispatch.
void step_state_byte(const CompiledSchema& schema,
                     ParseState st,
                     uint8_t b,
                     std::vector<ParseState>* out,
                     int depth = 0);

void dispatch_value_frame(const CompiledSchema& schema,
                          const ParseState& base,
                          uint32_t node_id,
                          uint8_t b,
                          std::vector<ParseState>* out,
                          int depth) {
    if (depth > 24 || out->size() >= kMaxActiveStates) return;
    const SchemaNode& node = schema.nodes[node_id];

    auto spawn = [&](Frame f) {
        ParseState ns = base;
        ns.stack.back() = f;
        step_state_byte(schema, std::move(ns), b, out, depth + 1);
    };

    switch (node.kind) {
        case NodeKind::Any: {
            if (b == '{') {
                Frame f{};
                f.kind = FrameKind::Object;
                f.node_id = node_id;
                f.phase = static_cast<uint8_t>(ObjPhase::ExpectLBrace);
                spawn(f);
            } else if (b == '[') {
                Frame f{};
                f.kind = FrameKind::Array;
                f.node_id = node_id;
                f.phase = static_cast<uint8_t>(ArrPhase::ExpectLBracket);
                spawn(f);
            } else if (b == '"') {
                Frame f{};
                f.kind = FrameKind::String;
                f.node_id = node_id;
                f.phase = static_cast<uint8_t>(StrPhase::ExpectQuote);
                spawn(f);
            } else if (b == '-' || (b >= '0' && b <= '9')) {
                Frame f{};
                f.kind = FrameKind::Number;
                f.aux_u8 = 0; // float allowed
                f.phase = static_cast<uint8_t>(NumPhase::Start);
                spawn(f);
            } else if (b == 't') {
                Frame f{};
                f.kind = FrameKind::Literal;
                f.lit_ptr = "true";
                f.lit_len = 4;
                spawn(f);
            } else if (b == 'f') {
                Frame f{};
                f.kind = FrameKind::Literal;
                f.lit_ptr = "false";
                f.lit_len = 5;
                spawn(f);
            } else if (b == 'n') {
                Frame f{};
                f.kind = FrameKind::Literal;
                f.lit_ptr = "null";
                f.lit_len = 4;
                spawn(f);
            }
            return;
        }
        case NodeKind::Null: {
            if (b == 'n') {
                Frame f{};
                f.kind = FrameKind::Literal;
                f.lit_ptr = "null";
                f.lit_len = 4;
                spawn(f);
            }
            return;
        }
        case NodeKind::Boolean: {
            if (b == 't') {
                Frame f{};
                f.kind = FrameKind::Literal;
                f.lit_ptr = "true";
                f.lit_len = 4;
                spawn(f);
            } else if (b == 'f') {
                Frame f{};
                f.kind = FrameKind::Literal;
                f.lit_ptr = "false";
                f.lit_len = 5;
                spawn(f);
            }
            return;
        }
        case NodeKind::Integer:
        case NodeKind::Number: {
            if (b == '-' || (b >= '0' && b <= '9')) {
                Frame f{};
                f.kind = FrameKind::Number;
                f.aux_u8 = (node.kind == NodeKind::Integer) ? 1u : 0u;
                f.phase = static_cast<uint8_t>(NumPhase::Start);
                spawn(f);
            }
            return;
        }
        case NodeKind::String: {
            if (b == '"') {
                Frame f{};
                f.kind = FrameKind::String;
                f.node_id = node_id;
                f.phase = static_cast<uint8_t>(StrPhase::ExpectQuote);
                spawn(f);
            }
            return;
        }
        case NodeKind::Enum: {
            for (const auto& lit : node.enum_literals) {
                if (!lit.empty() && static_cast<uint8_t>(lit[0]) == b) {
                    Frame f{};
                    f.kind = FrameKind::Literal;
                    f.lit_ptr = lit.data();
                    f.lit_len = static_cast<uint32_t>(lit.size());
                    spawn(f);
                }
            }
            return;
        }
        case NodeKind::Array: {
            if (b == '[') {
                Frame f{};
                f.kind = FrameKind::Array;
                f.node_id = node_id;
                f.phase = static_cast<uint8_t>(ArrPhase::ExpectLBracket);
                spawn(f);
            }
            return;
        }
        case NodeKind::Object: {
            if (b == '{') {
                Frame f{};
                f.kind = FrameKind::Object;
                f.node_id = node_id;
                f.phase = static_cast<uint8_t>(ObjPhase::ExpectLBrace);
                spawn(f);
            }
            return;
        }
        case NodeKind::Union: {
            for (uint32_t var_id : node.variants) {
                dispatch_value_frame(schema, base, var_id, b, out, depth + 1);
            }
            return;
        }
    }
}

void spawn_object_key_matchers(const CompiledSchema& schema,
                               const ParseState& base,
                               uint8_t b,
                               std::vector<ParseState>* out,
                               int depth) {
    if (b != '"' || depth > 24 || out->size() >= kMaxActiveStates) return;
    const Frame& obj_f = base.stack.back();
    const SchemaNode& node = schema.nodes[obj_f.node_id];

    // If node is `Any` (object spawned from Any), allow any string key with Any value.
    const bool allow_add = (node.kind == NodeKind::Any) ? true : node.allow_additional;

    if (node.kind == NodeKind::Object) {
        for (size_t i = 0; i < node.props.size(); ++i) {
            if (i < 64 && ((obj_f.mask >> i) & 1ULL) != 0ULL) continue;
            ParseState ns = base;
            ns.stack.back().phase = static_cast<uint8_t>(ObjPhase::AfterKey);
            ns.stack.back().pos = static_cast<uint32_t>(i);
            if (i < 64) {
                ns.stack.back().mask |= (1ULL << i);
            }
            Frame lit{};
            lit.kind = FrameKind::Literal;
            lit.lit_ptr = node.props[i].quoted_key.data();
            lit.lit_len = static_cast<uint32_t>(node.props[i].quoted_key.size());
            ns.stack.push_back(lit);
            step_state_byte(schema, std::move(ns), b, out, depth + 1);
        }
    }

    if (allow_add) {
        ParseState ns = base;
        ns.stack.back().phase = static_cast<uint8_t>(ObjPhase::AfterKey);
        ns.stack.back().pos = kNoMaxLimit; // sentinel meaning additional_schema / Any
        Frame str{};
        str.kind = FrameKind::String;
        str.node_id = schema.any_id; // unrestricted key string
        str.phase = static_cast<uint8_t>(StrPhase::ExpectQuote);
        ns.stack.push_back(str);
        step_state_byte(schema, std::move(ns), b, out, depth + 1);
    }
}

void step_state_byte(const CompiledSchema& schema,
                     ParseState st,
                     uint8_t b,
                     std::vector<ParseState>* out,
                     int depth) {
    if (st.stack.empty() || depth > 24 || out->size() >= kMaxActiveStates) return;
    Frame& top = st.stack.back();

    switch (top.kind) {
        case FrameKind::RootDone: {
            if (is_json_ws(b)) {
                push_unique_state(out, std::move(st));
            }
            return;
        }
        case FrameKind::Value: {
            if (is_json_ws(b)) {
                push_unique_state(out, std::move(st));
                return;
            }
            uint32_t nid = top.node_id;
            dispatch_value_frame(schema, st, nid, b, out, depth + 1);
            return;
        }
        case FrameKind::Literal: {
            if (top.pos < top.lit_len && static_cast<uint8_t>(top.lit_ptr[top.pos]) == b) {
                ++top.pos;
                if (top.pos == top.lit_len) {
                    st.stack.pop_back();
                }
                push_unique_state(out, std::move(st));
            }
            return;
        }
        case FrameKind::String: {
            const SchemaNode& node = schema.nodes[top.node_id];
            const uint32_t min_len = (node.kind == NodeKind::String) ? node.min_length : 0u;
            const uint32_t max_len = (node.kind == NodeKind::String) ? node.max_length : kNoMaxLimit;
            auto phase = static_cast<StrPhase>(top.phase);

            if (phase == StrPhase::ExpectQuote) {
                if (b == '"') {
                    top.phase = static_cast<uint8_t>(StrPhase::Body);
                    top.pos = 0;
                    top.aux_u8 = 0;
                    top.aux_u8_b = 0;
                    push_unique_state(out, std::move(st));
                }
                return;
            }
            if (phase == StrPhase::Body) {
                if (top.aux_u8 > 0) {
                    // Expect UTF-8 continuation byte (0x80..0xBF)
                    if ((b & 0xC0u) != 0x80u) return;
                    if (top.aux_u8_b != 0) {
                        uint8_t lead = top.aux_u8_b;
                        if (lead == 0xE0u && b < 0xA0u) return;
                        if (lead == 0xEDu && b >= 0xA0u) return;
                        if (lead == 0xF0u && b < 0x90u) return;
                        if (lead == 0xF4u && b > 0x8Fu) return;
                        top.aux_u8_b = 0;
                    }
                    --top.aux_u8;
                    push_unique_state(out, std::move(st));
                    return;
                }
                if (b == '"') {
                    if (top.pos >= min_len) {
                        st.stack.pop_back();
                        push_unique_state(out, std::move(st));
                    }
                    return;
                }
                if (b == '\\') {
                    if (top.pos < max_len) {
                        top.phase = static_cast<uint8_t>(StrPhase::Escape);
                        push_unique_state(out, std::move(st));
                    }
                    return;
                }
                if (b < 0x20u) return; // Unescaped control chars forbidden by RFC 8259
                if (top.pos >= max_len) return;
                if (b < 0x80u) {
                    ++top.pos;
                    push_unique_state(out, std::move(st));
                } else if (b >= 0xC2u && b <= 0xDFu) {
                    ++top.pos;
                    top.aux_u8 = 1;
                    top.aux_u8_b = 0;
                    push_unique_state(out, std::move(st));
                } else if (b >= 0xE0u && b <= 0xEFu) {
                    ++top.pos;
                    top.aux_u8 = 2;
                    top.aux_u8_b = (b == 0xE0u || b == 0xEDu) ? b : 0;
                    push_unique_state(out, std::move(st));
                } else if (b >= 0xF0u && b <= 0xF4u) {
                    ++top.pos;
                    top.aux_u8 = 3;
                    top.aux_u8_b = (b == 0xF0u || b == 0xF4u) ? b : 0;
                    push_unique_state(out, std::move(st));
                }
                return;
            }
            if (phase == StrPhase::Escape) {
                if (b == '"' || b == '\\' || b == '/' || b == 'b' ||
                    b == 'f' || b == 'n' || b == 'r' || b == 't') {
                    ++top.pos;
                    top.phase = static_cast<uint8_t>(StrPhase::Body);
                    push_unique_state(out, std::move(st));
                } else if (b == 'u') {
                    top.phase = static_cast<uint8_t>(StrPhase::HexEscape);
                    top.aux_u8 = 4;
                    push_unique_state(out, std::move(st));
                }
                return;
            }
            if (phase == StrPhase::HexEscape) {
                if (is_hex_digit(b)) {
                    --top.aux_u8;
                    if (top.aux_u8 == 0) {
                        ++top.pos;
                        top.phase = static_cast<uint8_t>(StrPhase::Body);
                    }
                    push_unique_state(out, std::move(st));
                }
                return;
            }
            return;
        }
        case FrameKind::Number: {
            const bool is_int = (top.aux_u8 != 0);
            auto phase = static_cast<NumPhase>(top.phase);
            switch (phase) {
                case NumPhase::Start:
                    if (b == '-') {
                        top.phase = static_cast<uint8_t>(NumPhase::AfterMinus);
                        push_unique_state(out, std::move(st));
                    } else if (b == '0') {
                        top.phase = static_cast<uint8_t>(NumPhase::AfterZero);
                        push_unique_state(out, std::move(st));
                    } else if (b >= '1' && b <= '9') {
                        top.phase = static_cast<uint8_t>(NumPhase::IntDigits);
                        push_unique_state(out, std::move(st));
                    }
                    return;
                case NumPhase::AfterMinus:
                    if (b == '0') {
                        top.phase = static_cast<uint8_t>(NumPhase::AfterZero);
                        push_unique_state(out, std::move(st));
                    } else if (b >= '1' && b <= '9') {
                        top.phase = static_cast<uint8_t>(NumPhase::IntDigits);
                        push_unique_state(out, std::move(st));
                    }
                    return;
                case NumPhase::AfterZero:
                    if (!is_int && b == '.') {
                        top.phase = static_cast<uint8_t>(NumPhase::FracStart);
                        push_unique_state(out, std::move(st));
                    } else if (!is_int && (b == 'e' || b == 'E')) {
                        top.phase = static_cast<uint8_t>(NumPhase::ExpSign);
                        push_unique_state(out, std::move(st));
                    } else {
                        st.stack.pop_back();
                        step_state_byte(schema, std::move(st), b, out, depth + 1);
                    }
                    return;
                case NumPhase::IntDigits:
                    if (b >= '0' && b <= '9') {
                        push_unique_state(out, std::move(st));
                    } else if (!is_int && b == '.') {
                        top.phase = static_cast<uint8_t>(NumPhase::FracStart);
                        push_unique_state(out, std::move(st));
                    } else if (!is_int && (b == 'e' || b == 'E')) {
                        top.phase = static_cast<uint8_t>(NumPhase::ExpSign);
                        push_unique_state(out, std::move(st));
                    } else {
                        st.stack.pop_back();
                        step_state_byte(schema, std::move(st), b, out, depth + 1);
                    }
                    return;
                case NumPhase::FracStart:
                    if (b >= '0' && b <= '9') {
                        top.phase = static_cast<uint8_t>(NumPhase::FracDigits);
                        push_unique_state(out, std::move(st));
                    }
                    return;
                case NumPhase::FracDigits:
                    if (b >= '0' && b <= '9') {
                        push_unique_state(out, std::move(st));
                    } else if (b == 'e' || b == 'E') {
                        top.phase = static_cast<uint8_t>(NumPhase::ExpSign);
                        push_unique_state(out, std::move(st));
                    } else {
                        st.stack.pop_back();
                        step_state_byte(schema, std::move(st), b, out, depth + 1);
                    }
                    return;
                case NumPhase::ExpSign:
                    if (b == '+' || b == '-') {
                        top.phase = static_cast<uint8_t>(NumPhase::ExpStart);
                        push_unique_state(out, std::move(st));
                    } else if (b >= '0' && b <= '9') {
                        top.phase = static_cast<uint8_t>(NumPhase::ExpDigits);
                        push_unique_state(out, std::move(st));
                    }
                    return;
                case NumPhase::ExpStart:
                    if (b >= '0' && b <= '9') {
                        top.phase = static_cast<uint8_t>(NumPhase::ExpDigits);
                        push_unique_state(out, std::move(st));
                    }
                    return;
                case NumPhase::ExpDigits:
                    if (b >= '0' && b <= '9') {
                        push_unique_state(out, std::move(st));
                    } else {
                        st.stack.pop_back();
                        step_state_byte(schema, std::move(st), b, out, depth + 1);
                    }
                    return;
            }
            return;
        }
        case FrameKind::Array: {
            const SchemaNode& node = schema.nodes[top.node_id];
            const uint32_t items_id  = (node.kind == NodeKind::Array) ? node.items_schema : schema.any_id;
            const uint32_t min_items = (node.kind == NodeKind::Array) ? node.min_items : 0u;
            const uint32_t max_items = (node.kind == NodeKind::Array) ? node.max_items : kNoMaxLimit;
            auto phase = static_cast<ArrPhase>(top.phase);

            if (is_json_ws(b)) {
                push_unique_state(out, std::move(st));
                return;
            }
            if (phase == ArrPhase::ExpectLBracket) {
                if (b == '[') {
                    top.phase = static_cast<uint8_t>(ArrPhase::FirstOrClose);
                    top.pos = 0;
                    push_unique_state(out, std::move(st));
                }
                return;
            }
            if (phase == ArrPhase::FirstOrClose) {
                if (b == ']') {
                    if (top.pos >= min_items) {
                        st.stack.pop_back();
                        push_unique_state(out, std::move(st));
                    }
                    return;
                }
                if (top.pos < max_items) {
                    top.phase = static_cast<uint8_t>(ArrPhase::AfterItem);
                    ++top.pos;
                    Frame val{};
                    val.kind = FrameKind::Value;
                    val.node_id = items_id;
                    st.stack.push_back(val);
                    step_state_byte(schema, std::move(st), b, out, depth + 1);
                }
                return;
            }
            if (phase == ArrPhase::AfterItem) {
                if (b == ']') {
                    if (top.pos >= min_items) {
                        st.stack.pop_back();
                        push_unique_state(out, std::move(st));
                    }
                } else if (b == ',') {
                    if (top.pos < max_items) {
                        top.phase = static_cast<uint8_t>(ArrPhase::AfterComma);
                        push_unique_state(out, std::move(st));
                    }
                }
                return;
            }
            if (phase == ArrPhase::AfterComma) {
                top.phase = static_cast<uint8_t>(ArrPhase::AfterItem);
                ++top.pos;
                Frame val{};
                val.kind = FrameKind::Value;
                val.node_id = items_id;
                st.stack.push_back(val);
                step_state_byte(schema, std::move(st), b, out, depth + 1);
                return;
            }
            return;
        }
        case FrameKind::Object: {
            const SchemaNode& node = schema.nodes[top.node_id];
            const uint64_t req_mask = (node.kind == NodeKind::Object) ? node.required_mask : 0ULL;
            auto phase = static_cast<ObjPhase>(top.phase);

            if (is_json_ws(b)) {
                push_unique_state(out, std::move(st));
                return;
            }
            if (phase == ObjPhase::ExpectLBrace) {
                if (b == '{') {
                    top.phase = static_cast<uint8_t>(ObjPhase::FirstOrClose);
                    top.mask = 0;
                    top.pos = kNoMaxLimit;
                    push_unique_state(out, std::move(st));
                }
                return;
            }
            if (phase == ObjPhase::FirstOrClose) {
                if (b == '}') {
                    if ((top.mask & req_mask) == req_mask) {
                        st.stack.pop_back();
                        push_unique_state(out, std::move(st));
                    }
                    return;
                }
                spawn_object_key_matchers(schema, st, b, out, depth + 1);
                return;
            }
            if (phase == ObjPhase::AfterKey) {
                if (b == ':') {
                    uint32_t val_schema = schema.any_id;
                    if (node.kind == NodeKind::Object) {
                        if (top.pos < node.props.size()) {
                            val_schema = node.props[top.pos].schema_id;
                        } else {
                            val_schema = node.additional_schema;
                        }
                    }
                    top.phase = static_cast<uint8_t>(ObjPhase::AfterItem);
                    Frame val{};
                    val.kind = FrameKind::Value;
                    val.node_id = val_schema;
                    st.stack.push_back(val);
                    push_unique_state(out, std::move(st));
                }
                return;
            }
            if (phase == ObjPhase::AfterItem) {
                if (b == '}') {
                    if ((top.mask & req_mask) == req_mask) {
                        st.stack.pop_back();
                        push_unique_state(out, std::move(st));
                    }
                } else if (b == ',') {
                    bool can_more = (node.kind == NodeKind::Any) || node.allow_additional;
                    if (!can_more && node.kind == NodeKind::Object) {
                        for (size_t i = 0; i < node.props.size(); ++i) {
                            if (i >= 64 || ((top.mask >> i) & 1ULL) == 0ULL) {
                                can_more = true;
                                break;
                            }
                        }
                    }
                    if (can_more) {
                        top.phase = static_cast<uint8_t>(ObjPhase::AfterComma);
                        push_unique_state(out, std::move(st));
                    }
                }
                return;
            }
            if (phase == ObjPhase::AfterComma) {
                spawn_object_key_matchers(schema, st, b, out, depth + 1);
                return;
            }
            return;
        }
    }
}

void step_states_byte(const CompiledSchema& schema,
                      const std::vector<ParseState>& cur,
                      uint8_t b,
                      std::vector<ParseState>* next) {
    next->clear();
    for (const auto& st : cur) {
        step_state_byte(schema, st, b, next);
    }
}

bool accepts_bytes_from(const CompiledSchema& schema,
                        const std::vector<ParseState>& after_first,
                        std::string_view rest,
                        std::vector<ParseState>* scratch_a,
                        std::vector<ParseState>* scratch_b) {
    if (after_first.empty()) return false;
    if (rest.empty()) return true;
    *scratch_a = after_first;
    for (char ch : rest) {
        step_states_byte(schema, *scratch_a, static_cast<uint8_t>(ch), scratch_b);
        if (scratch_b->empty()) return false;
        scratch_a->swap(*scratch_b);
    }
    return !scratch_a->empty();
}

// ============================================================================
// Precomputed Per-Tokenizer Vocabulary Index for Fast Masking
// ============================================================================
struct VocabIndex {
    uint32_t vocab_size = 0;
    uint32_t num_bpe    = 0;   // id bound for grammar-visible (non-special) tokens: ids < num_bpe
    int32_t  eos_id     = -1;
    std::vector<int32_t> terminators; // allowed once the root JSON value is complete

    // Owned byte copies (used if Tokenizer does not implement VocabFastView).
    std::string byte_arena;
    std::vector<std::pair<uint32_t, uint32_t>> slices;

    std::array<std::vector<int32_t>, 256> first_byte_buckets;
    std::vector<uint32_t>                 plain_str_mask;   // ceil(vocab_size / 32) words
    std::vector<uint32_t>                 ws_only_mask;     // ceil(vocab_size / 32) words
    std::vector<int32_t>                  str_special_tokens;

    bool is_terminator(int32_t id) const noexcept {
        return std::find(terminators.begin(), terminators.end(), id) != terminators.end();
    }

    std::string_view token_bytes(int32_t id) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= slices.size()) return {};
        auto [off, len] = slices[static_cast<size_t>(id)];
        return std::string_view(byte_arena.data() + off, len);
    }
};

// Check whether `sv` consists solely of valid complete UTF-8 / printable ASCII bytes without `"` or `\` or `<0x20`.
bool is_plain_json_string_piece(std::string_view sv) noexcept {
    if (sv.empty()) return false;
    const size_t n = sv.size();
    size_t i = 0;
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(sv[i]);
        if (b0 < 0x80u) {
            if (b0 < 0x20u || b0 == '"' || b0 == '\\') return false;
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n || (static_cast<uint8_t>(sv[i + 1]) & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return false;
            uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false;
            if (b0 == 0xEDu && b1 >= 0xA0u) return false;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return false;
            uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            uint8_t b3 = static_cast<uint8_t>(sv[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false;
            if (b0 == 0xF4u && b1 > 0x8Fu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

bool is_ws_only_piece(std::string_view sv) noexcept {
    if (sv.empty()) return false;
    for (char c : sv) {
        if (!is_json_ws(static_cast<uint8_t>(c))) return false;
    }
    return true;
}

std::shared_ptr<const VocabIndex> build_vocab_index(const Tokenizer& tokenizer) {
    auto idx = std::make_shared<VocabIndex>();
    idx->vocab_size = tokenizer.vocab_size_real();
    idx->eos_id = tokenizer.eos_token_id();
    const size_t vocab_words = (static_cast<size_t>(idx->vocab_size) + 31u) / 32u;
    idx->plain_str_mask.assign(vocab_words, 0u);
    idx->ws_only_mask.assign(vocab_words, 0u);

    const auto* fast = dynamic_cast<const detail::VocabFastView*>(&tokenizer);

    // Terminators: family-provided (Inkling2: {<|end_message|>, EOS}) else EOS + stop ids.
    auto add_terminator = [&](int32_t id) {
        if (id >= 0 && static_cast<uint32_t>(id) < idx->vocab_size && !idx->is_terminator(id)) {
            idx->terminators.push_back(id);
        }
    };
    if (fast && !fast->grammar_terminator_ids().empty()) {
        for (int32_t id : fast->grammar_terminator_ids()) add_terminator(id);
    } else {
        add_terminator(tokenizer.eos_token_id());
        for (int32_t id : tokenizer.special_ids().stop_ids) add_terminator(id);
    }
    add_terminator(tokenizer.eos_token_id());

    // Grammar-visible tokens: every non-special, non-empty id (special / control ids never match JSON bytes).
    auto is_special_id = [&](int32_t id, std::string_view piece) -> bool {
        if (fast) return fast->is_special_token(id);
        std::optional<int32_t> sid = tokenizer.special_token_id(piece);
        return sid.has_value() && *sid == id;
    };
    idx->num_bpe = idx->vocab_size;
    idx->slices.assign(idx->num_bpe, {0u, 0u});
    idx->byte_arena.reserve(fast ? 2u * 1024u * 1024u : 64u * 1024u);

    std::string tmp;
    for (uint32_t id = 0; id < idx->num_bpe; ++id) {
        std::string_view sv;
        if (fast) {
            sv = fast->raw_token_bytes(static_cast<int32_t>(id));
        } else {
            tmp = tokenizer.token_piece(static_cast<int32_t>(id));
            sv = tmp;
        }
        if (sv.empty() || is_special_id(static_cast<int32_t>(id), sv)) continue;
        uint32_t off = static_cast<uint32_t>(idx->byte_arena.size());
        idx->byte_arena.append(sv);
        idx->slices[id] = {off, static_cast<uint32_t>(sv.size())};

        uint8_t first = static_cast<uint8_t>(sv[0]);
        idx->first_byte_buckets[first].push_back(static_cast<int32_t>(id));

        if (is_plain_json_string_piece(sv)) {
            set_bit(idx->plain_str_mask.data(), idx->plain_str_mask.size(), id);
        } else {
            idx->str_special_tokens.push_back(static_cast<int32_t>(id));
        }
        if (is_ws_only_piece(sv)) {
            set_bit(idx->ws_only_mask.data(), idx->ws_only_mask.size(), id);
        }
    }
    return idx;
}

// ============================================================================
// Concrete JsonSchemaGrammar
// ============================================================================
class JsonSchemaGrammarImpl final : public JsonSchemaGrammar {
public:
    JsonSchemaGrammarImpl(CompiledSchema schema, std::shared_ptr<const VocabIndex> vocab)
        : schema_(std::move(schema)), vocab_(std::move(vocab)) {
        ParseState init;
        Frame done{};
        done.kind = FrameKind::RootDone;
        Frame root{};
        root.kind = FrameKind::Value;
        root.node_id = schema_.root_id;
        init.stack.push_back(done);
        init.stack.push_back(root);
        states_.push_back(std::move(init));
    }

    void compute_allowed_mask(uint32_t* out_bitset, size_t num_words) const override {
        if (!out_bitset || num_words == 0) return;
        std::memset(out_bitset, 0, num_words * sizeof(uint32_t));

        const size_t copy_words = std::min(num_words, vocab_->plain_str_mask.size());

        // Check if any active state is in an unconstrained String::Body (utf8_rem == 0).
        bool fast_free_string = false;
        for (const auto& st : states_) {
            if (!st.stack.empty()) {
                const Frame& top = st.stack.back();
                if (top.kind == FrameKind::String &&
                    top.phase == static_cast<uint8_t>(StrPhase::Body) &&
                    top.aux_u8 == 0) {
                    const SchemaNode& nd = schema_.nodes[top.node_id];
                    if (nd.kind != NodeKind::String || nd.max_length == kNoMaxLimit) {
                        fast_free_string = true;
                        break;
                    }
                }
            }
        }

        // Precompute post-first-byte states and 2nd-byte acceptance filter once per valid first byte.
        // Eliminates >99% of state transitions on large buckets (e.g. 65K space-prefixed BPE tokens).
        std::array<std::vector<ParseState>, 256> after_first;
        std::array<bool, 256> valid_first{};
        for (int b = 0; b < 256; ++b) {
            step_states_byte(schema_, states_, static_cast<uint8_t>(b), &after_first[static_cast<size_t>(b)]);
            valid_first[static_cast<size_t>(b)] = !after_first[static_cast<size_t>(b)].empty();
        }

        std::vector<ParseState> scratch_a;
        std::vector<ParseState> scratch_b;
        scratch_a.reserve(16);
        scratch_b.reserve(16);

        // Lazy 2nd-byte filter for buckets with many tokens (>= 64 entries).
        std::array<bool, 256> has_second_filter{};
        std::array<std::array<bool, 256>, 256> valid_second{};
        auto ensure_second_filter = [&](uint8_t b0) {
            if (has_second_filter[b0]) return;
            has_second_filter[b0] = true;
            const auto& st1 = after_first[b0];
            for (int b1 = 0; b1 < 256; ++b1) {
                step_states_byte(schema_, st1, static_cast<uint8_t>(b1), &scratch_a);
                valid_second[b0][static_cast<size_t>(b1)] = !scratch_a.empty();
            }
        };

        auto test_token = [&](int32_t tid, std::string_view sv) {
            const uint8_t b0 = static_cast<uint8_t>(sv[0]);
            if (sv.size() == 1) {
                set_bit(out_bitset, num_words, static_cast<uint32_t>(tid));
                return;
            }
            if (has_second_filter[b0] && !valid_second[b0][static_cast<uint8_t>(sv[1])]) {
                return;
            }
            if (accepts_bytes_from(schema_, after_first[b0], sv.substr(1), &scratch_a, &scratch_b)) {
                set_bit(out_bitset, num_words, static_cast<uint32_t>(tid));
            }
        };

        if (fast_free_string) {
            // Fast bulk copy of all ~175K plain JSON string tokens!
            for (size_t w = 0; w < copy_words; ++w) {
                out_bitset[w] |= vocab_->plain_str_mask[w];
            }
            // Only inspect the remaining ~25K tokens containing `"`, `\`, control chars, or partial UTF-8.
            for (int32_t tid : vocab_->str_special_tokens) {
                std::string_view sv = vocab_->token_bytes(tid);
                if (!sv.empty() && valid_first[static_cast<uint8_t>(sv[0])]) {
                    test_token(tid, sv);
                }
            }
        } else {
            // Structural / constrained state: only visit buckets of valid first bytes!
            for (int b = 0; b < 256; ++b) {
                if (!valid_first[static_cast<size_t>(b)]) continue;
                const auto& bucket = vocab_->first_byte_buckets[static_cast<size_t>(b)];
                if (bucket.size() >= 64) {
                    ensure_second_filter(static_cast<uint8_t>(b));
                }
                for (int32_t tid : bucket) {
                    test_token(tid, vocab_->token_bytes(tid));
                }
            }
        }

        // When root JSON value is complete, allow the family terminators (Inkling2: message-end & EOS).
        if (is_terminated()) {
            for (int32_t tid : vocab_->terminators) {
                set_bit(out_bitset, num_words, static_cast<uint32_t>(tid));
            }
        }

        // Safety guard: never return an all-zero mask (avoids NaN logits if caller forced an out-of-grammar token).
        bool any_allowed = false;
        for (size_t w = 0; w < num_words; ++w) {
            if (out_bitset[w] != 0u) {
                any_allowed = true;
                break;
            }
        }
        if (!any_allowed) {
            for (int32_t tid : vocab_->terminators) {
                set_bit(out_bitset, num_words, static_cast<uint32_t>(tid));
            }
        }
    }

    void advance(int32_t token_id) override {
        if (token_id == vocab_->eos_id || vocab_->is_terminator(token_id)) {
            return;
        }
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_->num_bpe) {
            return;
        }
        std::string_view sv = vocab_->token_bytes(token_id);
        if (sv.empty()) return;

        std::vector<ParseState> next;
        for (char ch : sv) {
            step_states_byte(schema_, states_, static_cast<uint8_t>(ch), &next);
            states_.swap(next);
            if (states_.empty()) break;
        }
    }

    bool is_terminated() const noexcept override {
        for (const auto& st : states_) {
            if (is_state_terminated(st)) return true;
        }
        return false;
    }

private:
    CompiledSchema                    schema_;
    std::shared_ptr<const VocabIndex> vocab_;
    std::vector<ParseState>           states_;
};

// Lightweight cache keyed on (tokenizer pointer, vocab fingerprint) avoids re-indexing 200K tokens per request.
std::shared_ptr<const VocabIndex> get_or_build_vocab_index(const Tokenizer& tokenizer) {
    static std::mutex mu;
    static const Tokenizer* cached_tok = nullptr;
    static uint64_t cached_fp = 0;
    static std::shared_ptr<const VocabIndex> cached_idx;

    // Fast content fingerprint so recycled heap addresses with different mock vocabs never collide.
    uint64_t fp = static_cast<uint64_t>(tokenizer.vocab_size_real()) * 0x9e3779b97f4a7c15ULL ^
                  static_cast<uint64_t>(static_cast<uint32_t>(tokenizer.eos_token_id()));
    const uint32_t vreal = tokenizer.vocab_size_real();
    const uint32_t last = vreal > 0u ? vreal - 1u : 0u;
    for (uint32_t probe : {0u, 1u, 15u, 64u, 255u, 1024u, vreal / 4u, vreal / 2u, last}) {
        if (probe < vreal) {
            std::string p = tokenizer.token_piece(static_cast<int32_t>(probe));
            for (char c : p) {
                fp = (fp ^ static_cast<uint8_t>(c)) * 1099511628211ULL;
            }
            fp ^= 0xFFULL;
        }
    }

    std::lock_guard<std::mutex> lock(mu);
    if (cached_tok == &tokenizer && cached_fp == fp && cached_idx) {
        return cached_idx;
    }
    auto idx = build_vocab_index(tokenizer);
    cached_tok = &tokenizer;
    cached_fp = fp;
    cached_idx = idx;
    return idx;
}

} // namespace

Status JsonSchemaGrammar::compile(const Tokenizer& tokenizer,
                                  std::string_view json_schema,
                                  std::unique_ptr<JsonSchemaGrammar>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "JsonSchemaGrammar::compile out is null");
    }
    CompiledSchema compiled;
    SchemaCompiler compiler;
    Status st = compiler.compile(json_schema, &compiled);
    if (!st.ok()) return st;

    auto vocab_idx = get_or_build_vocab_index(tokenizer);
    *out = std::make_unique<JsonSchemaGrammarImpl>(std::move(compiled), std::move(vocab_idx));
    return Status::Ok();
}

} // namespace stator
