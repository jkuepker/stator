// src/server/stator_server_bridge.cpp — Thin adapter mounting `stator::Engine` onto `armature::server`.

#include "server_internal.hpp"

#include "armature/cache_handles.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>

namespace stator::server {
namespace {

std::string family_to_string(ModelFamily f) {
    switch (f) {
        case ModelFamily::Inkling2:    return std::string(armature::families::kInkling2);
        case ModelFamily::Qwen4:       return std::string(armature::families::kQwen4);
        case ModelFamily::DeepSeekV41: return std::string(armature::families::kDeepSeekV41);
        case ModelFamily::MuseGlimmer: return std::string(armature::families::kMuseGlimmer);
        case ModelFamily::NemoChonk:   return std::string(armature::families::kNemoChonk);
        case ModelFamily::Unknown:     return {};
    }
    return {};
}

armature::PrometheusSnapshot to_armature_metrics(const PrometheusSnapshot& s) {
    armature::PrometheusSnapshot out;
    out.metric_prefix            = "stator";
    out.requests_running         = s.requests_running;
    out.requests_waiting         = s.requests_waiting;
    out.prompt_tokens_total      = s.prompt_tokens_total;
    out.generation_tokens_total  = s.generation_tokens_total;
    out.prefix_cache_hits_total  = s.prefix_cache_hits_total;
    out.prefix_cache_queries_tot = s.prefix_cache_queries_tot;
    out.spec_enabled             = s.spec_enabled;
    out.spec_draft_tokens_total  = s.spec_draft_tokens_total;
    out.spec_accepted_total      = s.spec_accepted_total;
    out.spec_drafts_total        = s.spec_drafts_total;
    out.suffix_draft_tokens_tot  = s.suffix_draft_tokens_tot;
    out.suffix_accepted_tot      = s.suffix_accepted_tot;
    out.ssd_cache_hits_total     = s.ssd_cache_hits_total;
    out.ssd_cache_read_bytes_tot = s.ssd_cache_read_bytes_tot;
    out.ssd_cache_read_secs_tot  = s.ssd_cache_read_secs_tot;
    out.kv_pages_used            = s.kv_pages_used;
    out.kv_pages_total           = s.kv_pages_total;
    out.gpu_step_seconds_sum     = s.gpu_step_seconds_sum;
    out.gpu_step_count           = s.gpu_step_count;
    out.ple_gather_seconds       = s.ple_gather_seconds;
    return out;
}

class StatorEngineAdapter final : public armature::Engine {
public:
    StatorEngineAdapter(stator::Engine& eng, ServerLaunchMeta meta)
        : eng_(eng), meta_(std::move(meta)) {
        if (meta_.ssd_cache_dir.empty()) return;
        // On FormatError the registry is open and empty; on other errors it stays memory-only.
        if (const Status st = server_cache_handles_.open(meta_.ssd_cache_dir); !st.ok()) {
            std::fprintf(stderr, "stator: warning: cache handles: %s\n", st.message.c_str());
        }
    }

    std::string family() const override { return family_to_string(eng_.family()); }
    Status      start() override { return eng_.start(); }
    void        stop() override { eng_.stop(); }
    bool        is_ready() const noexcept override { return eng_.is_ready(); }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        return eng_.submit(std::move(req), std::move(on_event));
    }

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override {
        return eng_.eval_prompt_logprobs(prompt_tokens, top_k, out);
    }

    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override {
        return eng_.set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
    }

    armature::RuntimeAbFlags runtime_ab_flags() const override { return eng_.runtime_ab_flags(); }

    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override { return eng_.morph_corpus(); }

    armature::cache::CacheHandleRegistry* cache_handles() noexcept override {
        armature::cache::CacheHandleRegistry* own = eng_.cache_handles();
        return own ? own : &server_cache_handles_;
    }

    armature::PrometheusSnapshot metrics_snapshot() const override {
        return to_armature_metrics(eng_.metrics_snapshot());
    }

    std::vector<SlotStatus> slots_status() const override {
        return eng_.slots_status();
    }

    armature::ServerInfo server_info() const override {
        const ServerInfo src = eng_.server_info();
        const char* env_dflash_mode = std::getenv("STATOR_DFLASH_MODE");
        const char* env_dflash_dir  = std::getenv("STATOR_DFLASH_DIR");
        const char* env_dflash_k    = std::getenv("STATOR_DFLASH_K");
        const char* env_dflash_prec = std::getenv("STATOR_DFLASH_PREC");
        const char* env_dflash_tree = std::getenv("STATOR_DFLASH_TREE");

        const bool info_has_dflash = (src.spec_mode == "dflash" ||
                                      src.spec_mode == "dflash-tree" ||
                                      src.spec_mode == "dflash-chain" ||
                                      src.spec_mode == "dflash-tree-cascade" ||
                                      src.spec_mode == "dflash-cascade");
        const bool is_dflash = (env_dflash_mode && std::string_view(env_dflash_mode) == "dflash") ||
                               !meta_.dflash_model.empty() ||
                               info_has_dflash;

        bool dflash_tree_on = false;
        if (is_dflash) {
            if (meta_.dflash_tree >= 0) {
                dflash_tree_on = (meta_.dflash_tree != 0);
            } else if (env_dflash_tree && env_dflash_tree[0] != '\0') {
                const std::string_view tv(env_dflash_tree);
                dflash_tree_on = (tv != "0" && tv != "false" && tv != "off" && tv != "no");
            } else if (src.spec_mode == "dflash-chain") {
                dflash_tree_on = false;
            } else {
                dflash_tree_on = true;
            }
        }

        const std::string dflash_dir = !meta_.dflash_model.empty()
                                           ? meta_.dflash_model
                                           : (env_dflash_dir ? std::string(env_dflash_dir) : std::string());
        const std::string dflash_prec = !meta_.dflash_prec.empty()
                                            ? meta_.dflash_prec
                                            : (env_dflash_prec ? std::string(env_dflash_prec)
                                                               : std::string("int4_g32"));
        uint32_t eff_spec_k = src.spec_max_k;
        if (meta_.dflash_k > 0) {
            eff_spec_k = meta_.dflash_k;
        } else if (is_dflash && env_dflash_k && env_dflash_k[0] != '\0') {
            eff_spec_k = static_cast<uint32_t>(std::strtoul(env_dflash_k, nullptr, 10));
        }

        armature::ServerInfo out;
        out.model_id              = src.model_id;
        out.model_root            = src.model_root;
        out.system_fingerprint    = src.system_fingerprint;
        out.git_sha               = src.git_sha;
        out.weight_tier           = src.weight_tier;
        out.draft_tier            = is_dflash ? std::string("dflash2") : src.draft_tier;
        out.kv_dtype              = src.kv_dtype;
        out.spec_mode             = is_dflash ? std::string("dflash") : src.spec_mode;
        out.model_family          = src.model_family;
        out.owned_by              = src.owned_by.empty() ? std::string("stator") : src.owned_by;
        out.bundle_format_version = src.bundle_format_version;
        out.max_model_len         = src.max_model_len;
        out.max_num_seqs          = src.max_num_seqs;
        out.prefill_chunk         = src.prefill_chunk;
        out.busy_chunk            = src.busy_chunk;
        out.spec_max_k            = eff_spec_k;
        out.tp_size               = src.tp_size;
        out.dp_size               = 1;
        out.ep_size               = 1;
        out.ssd_cache_on          = src.ssd_cache_on;
        out.auto_tune_json        = src.auto_tune_json;

        // Stator-specific fields emitted verbatim on `/server_info`.
        if (!dflash_dir.empty()) {
            out.extra_fields.push_back({"dflash_model", dflash_dir, false});
        }
        if (is_dflash) {
            out.extra_fields.push_back({"dflash_prec", dflash_prec, false});
        }
        out.extra_fields.push_back({"dflash_tree", dflash_tree_on ? "true" : "false", true});
        out.extra_fields.push_back({"cuda_toolchain", meta_.cuda_toolchain, false});
        out.extra_fields.push_back({"cuda_graphs_on", src.cuda_graphs_on ? "true" : "false", true});
        return out;
    }

private:
    stator::Engine&  eng_;
    ServerLaunchMeta meta_;
    armature::cache::CacheHandleRegistry server_cache_handles_;  // used when the engine has none
};

armature::ServerLaunchMeta to_armature_meta(const ServerLaunchMeta& m) {
    armature::ServerLaunchMeta out;
    out.quant                 = m.quant;
    out.spec_cut              = m.spec_cut;
    out.ssd_cache_dir         = m.ssd_cache_dir;
    out.build_info            = m.build_info;
    out.model_family          = m.model_family;
    out.bundle_format_version = m.bundle_format_version;
    return out;
}

} // namespace

std::string format_prometheus_metrics(const PrometheusSnapshot& snap) {
    return armature::format_prometheus_metrics(to_armature_metrics(snap));
}

std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version) {
    return armature::format_prometheus_metrics(
        to_armature_metrics(snap), model_family, bundle_format_version);
}

OpenAiApiHandler::OpenAiApiHandler(Engine& engine,
                                   const Tokenizer& tokenizer,
                                   const ChatTemplateRenderer& chat_template,
                                   ParserFactory parser_factory,
                                   ServerLaunchMeta launch_meta)
    : adapter_(std::make_unique<StatorEngineAdapter>(engine, launch_meta)),
      impl_(std::make_unique<armature::server::OpenAiApiHandler>(
          *adapter_, tokenizer, chat_template, std::move(parser_factory), to_armature_meta(launch_meta))) {}

OpenAiApiHandler::~OpenAiApiHandler() = default;

void OpenAiApiHandler::set_active_connections_source(std::function<uint32_t()> fn) {
    impl_->set_active_connections_source(std::move(fn));
}

void OpenAiApiHandler::handle(const HttpRequest& req,
                              SseWriter* writer,
                              HttpResponse* out_resp,
                              bool* handled_via_writer) {
    impl_->handle(req, writer, out_resp, handled_via_writer);
}

} // namespace stator::server
