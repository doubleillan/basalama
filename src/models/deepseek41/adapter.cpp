#include "basalt/core/loader.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/progress.hpp"
#include "models/deepseek41/stage_device_reader.hpp"
#include "models/deepseek41/stage_metadata.hpp"
// DeepSeek-V4.1-Flash adapter: registers the architecture, validates and describes the file from its
// `deepseek41.*` metadata, and loads the pack into a DsModel.
#include "models/deepseek41/adapter.hpp"

#include "basalt/log.hpp"
#include "basalt/program/options.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/meta.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr float kRoutePriorBare = 0.1f;   // --route-prior alone: on the biased score, which runs about 0.5 to 3

class Adapter final : public model::ModelAdapter {
public:
    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        const double role = core::exp_flag("network-stage", 0);
        if (!role) return std::nullopt;
        const double cut = core::exp_flag("network-cut", 0);
        if ((role != 1 && role != 2) || (cut != stage_handoff::kStageCut && cut != stage_handoff::kCacheStageCut) || !o.serve ||
            cards.size() != 1 || o.gpus.cards.size() != 1 || o.spec > 1 || o.suffix_draft > 0 ||
            !o.spec_oracle.empty() || o.batch > 1 || o.vision || o.kv != "fp16" || o.ple_io != "direct") {
            basalt::log::error("basalt deepseek41 stage", "expected a supported cut, one GPU and session, FP16 KV, direct Engram, and no draft or vision");
            return 2;
        }
        std::string err;
        auto fail = [](const std::string& why) {
            basalt::log::error("basalt deepseek41 stage", "%s", why.c_str());
            return 1;
        };
        core::ModelFile manifest;
        if (!manifest.open(o.model, err) || !manifest.load_meta(err)) return fail(err);
        if (!stage_meta::private_manifest(manifest, role, cut)) return fail("invalid stage reference");
        const auto* src = manifest.meta().get("stage_source");
        std::vector<uint8_t> recipe, map;
        if (!manifest.read("stage.recipe", recipe, err) || (role == 1 && !manifest.read("stage.token_map", map, err)))
            return fail(err);
        std::optional<GgufModel> file;
        try {
            file.emplace(GgufModel::open(src->s));
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        core::OnDevice here(o.gpus.cards.front().device);
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess || device != o.gpus.cards.front().device)
            return fail("cannot select the stage CUDA device");
        DsModel engine;
        std::vector<std::unique_ptr<model::ModelSession>> sessions;
        const core::GpuLeftRunningExit left_running;
        {
            model::LoadRequest req;
            req.paths = {src->s};
            if (const auto* table = manifest.meta().get("stage_engram_source")) {
                if (role != 1 || !table->is_string() || table->s.empty()) return fail("invalid disk table reference");
                req.paths.push_back(table->s);
            }
            req.max_context = o.max_context;
            req.gpus = o.gpus;
            req.kv = o.kv;
            req.kv_pool = true;
            req.spec = 1;
            req.draft = false;
            req.resident_budget = o.resident_budget;
            req.expert_cache = o.expert_cache;
            req.expert_profile = o.expert_profile;
            req.pool_workers = o.pool_workers;
            req.pool_affinity = o.pool_affinity;
            req.pool_affinity_given = o.pool_affinity_given;
            req.route = o.route;
            req.vram_reserve_given = o.vram_reserve_given;
            req.vram_reserve_mib = o.vram_reserve_mib;
            core::Loader loader;
            core::LoadPlan reads;
            if (!loader.prepare({device}, err)) return fail(err);
            core::LoadProgress::planning();
            auto r = engine.plan_network(req, *file, role == 1 ? StageEnd::Front : StageEnd::Rear, (int) cut,
                                         std::string_view((const char*)recipe.data(), recipe.size()), map, reads, sessions);
            if (!r.ok()) return fail(r.message);
            if (sessions.size() != 1 || !core::place_start(loader, reads, err)) return fail(err);
            if (auto result = engine.attach_tiers(); !result.ok()) return fail(result.message);
            core::LoadProgress::complete();
        }
        file.reset();  // after loading, the stage owns only its own file descriptors and tensor/Engram plans
        basalt::platform::stop_memory_watchdog();
        return serve_network_session(*sessions.front());
    }

    const char* arch() const override { return "deepseek41"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    // the routing order of the experts, and the drafter's ranking of each stage's experts (one for every pack)
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key == "deepseek41-40x384") return {key + ".prof", dspark_ranking_file()};
        return {dspark_ranking_file()};
    }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<DsModel>(); }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        // the Engram table; its row geometry comes from the pack's meta.engram
        return {{model::SideTableSpec::Kind::Engram, "per_layer_token_embd.weight", 256, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "deepseek"}; }

    // <｜DSML｜ calls>, <｜DSML｜ invoke name="N">, <｜DSML｜ parameter name="P" string="true|false">
    program::grammar::ToolForm tool_form() const override {
        const std::string dsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
        program::grammar::ToolForm f;
        f.call_open = "<" + dsml + " calls>\n";
        f.call_close = "\n</" + dsml + " calls>";
        f.fn_open = "<" + dsml + " invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</" + dsml + " invoke>";
        f.param_open = "<" + dsml + " parameter name=\"";
        f.param_mid_text = "\" string=\"true\">";
        f.param_mid_value = "\" string=\"false\">";
        f.param_close = "</" + dsml + " parameter>\n";
        f.text_end = "</" + dsml + " parameter>";
        f.calls_share_block = true;
        f.trigger = "<" + dsml + " calls>";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"joyai-llm", pretok_joyai}; }

    /// Peer: the second cards hold experts, each a contiguous block of layers. Split: the layers divide between two cards.
    int max_slots() const override { return kMaxRows; }   // one row each of a batch window
    // the compressed caches always back from each card's pool (--kv-pool off is refused at the flags)
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // a prompt reads on the serving thread with the windows between its chunks (Session::prefill_beside_rows)
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 2, 0, true}; }   // peer/split; peer_ada: prefill_ffn.cu builds for sm_89


    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (model::parse_route_flag(a, args, o.route, code)) {}
        else if (a == "--no-prompt-skip") o.no_prompt_skip = true;
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--ple-io") o.ple_io = args.next("--ple-io");
        else if (a == "--draft-experts") o.draft_experts = std::atoi(args.next("--draft-experts"));
        else if (a == "--diag-drafter-gpu") o.drafter_device = std::atoi(args.next("--diag-drafter-gpu"));
        else if (a == "--diag-teacher") o.diag_teacher = true;
        else if (a == "--draft-log") basalt::core::diagnostics().draft_log = args.next("--draft-log");
        else return false;
        return true;
    }

    // A context the pack refuses is refused with the flags, before anything loads; the memory check needs the card.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        CacheFormat fmt = CacheFormat::Fp8;
        if (o.kv.empty()) o.kv = "fp8";
        if (!ctxp::cache_format(o.kv, fmt)) {
            basalt::log::error("basalt deepseek41", "--kv %s: DeepSeek's caches are fp8 (the default: FP8 window rows, FP4 "
                               "compressed rows and index keys) or fp16", o.kv.c_str());
            return 2;
        }
        if (o.ple_io != "direct" && o.ple_io != "ram") {
            basalt::log::error("basalt deepseek41", "--ple-io %s: direct (the default) or ram", o.ple_io.c_str());
            return 2;
        }
        if (!o.kv_pool) {
            basalt::log::error("basalt deepseek41", "--kv-pool off: DeepSeek's caches always back from each card's KV pool");
            return 2;
        }
        if (o.draft_experts < 0 || o.draft_experts > 128 || o.draft_experts % 32 != 0) {
            basalt::log::error("basalt deepseek41", "--draft-experts %d: 32, 64, 96 or 128, or 0 for all", o.draft_experts);
            return 2;
        }
        core::ModelFile file;
        std::string err;
        const bool opened = !o.model.empty() && file.open(o.model, err);
        const bool drafter = opened && file.find("dspark/gguf") != nullptr;
        // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it;
        // a token file drafts in its place
        if (!o.spec_given) {
            o.spec = drafter ? (o.suffix_draft > 0 ? kMaxT : kDsparkBlock + 1) : (o.suffix_draft > 0 ? kMaxT : 0);
            if (opened && !drafter)
                basalt::log::info("basalt deepseek41", "no dspark/gguf section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
        }
        if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
            basalt::log::warn("basalt deepseek41", "--spec %d off: the pack has no dspark/gguf section", o.spec);
            o.spec = 0;
        }
        const bool meta = opened && file.load_meta(err);
        const core::Json* kv = meta ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* geo = meta ? file.meta().get("geometry") : nullptr;
        const core::Json* used = geo ? geo->get("expert_used_count") : nullptr;
        if (const std::optional<int> c = model::finish_route_flags(o, used ? (int) used->num() : 0, kRoutePriorBare, "basalt deepseek41"))
            return c;
        if (!meta) return std::nullopt;
        const core::Json* native = kv ? kv->get("deepseek41.context_length") : nullptr;
        const ctxp::Plan p = ctxp::plan_context(o.max_context, native ? (int64_t) native->u64() : 0, UINT64_MAX, {}, fmt);
        if (p.error.empty()) return std::nullopt;
        basalt::log::error("basalt deepseek41", "%s", p.error.c_str());
        return 2;
    }

    // The disk tier's records count positional cells; this model's caches keep compressed rows.
    model::TokenNames token_names() const override {
        return {{"<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}, "<\xef\xbd\x9cUser\xef\xbd\x9c>",
                "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>", "", "", ""};   // its User token opens no reply
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::deepseek41
