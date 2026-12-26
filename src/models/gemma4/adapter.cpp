// Gemma 4 adapter: registers the architecture, validates and describes the file from its `gemma4.*` metadata, and loads
// the pack into a Gemma4Model.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/stage_io.hpp"
#include "basalt/model/stage_sampling.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/program/options.hpp"
#include "models/gemma4/meta.hpp"
#include "models/gemma4/model.hpp"
#include "models/gemma4/stage_protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>

namespace basalt::models::gemma4 {
namespace {

// The checkpoint's tokenizer has no pre-tokenizer (its split on spaces runs after the normalizer has replaced them): a
// span between special tokens is one piece.
void pretok_gemma4(const char*, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size > 0) ends.push_back(size);
}

int run_dense_stage(const program::CommonOptions& o, StageRole role, int cut) {
    constexpr const char* log = "basalt gemma4 stage";
    Gemma4Model engine(role, cut);
    std::unique_ptr<DenseStageSession> stage;
    const core::GpuLeftRunningExit left_running;
    {
        model::LoadRequest req;
        req.paths = {o.model};
        req.sessions = 1;
        req.max_context = o.max_context;
        req.kv = o.kv;
        req.kv_pool = false;
        req.spec = 1;
        req.gpus = o.gpus;
        req.vram_reserve_given = o.vram_reserve_given;
        req.vram_reserve_mib = o.vram_reserve_mib;
        core::Loader loader;
        core::LoadPlan reads;
        std::vector<std::unique_ptr<model::ModelSession>> unused;
        std::string err;
        if (!loader.prepare({-1}, err)) { basalt::log::error(log, "%s", err.c_str()); return 1; }
        core::LoadProgress::planning();
        if (const model::Result r = engine.plan(req, reads, unused); !r.ok()) {
            basalt::log::error(log, "%s", r.message.c_str());
            return 1;
        }
        const int width = engine.geo().n_embd;
        if (width <= 0 || (size_t) width > stage_protocol::kMaxResidualBytes / sizeof(float)) {
            basalt::log::error(log, "residual row is outside the native handoff limit");
            return 1;
        }
        if (!core::place_start(loader, reads, err)) { basalt::log::error(log, "%s", err.c_str()); return 1; }
        if (const model::Result r = engine.attach_stage(stage); !r.ok()) {
            basalt::log::error(log, "%s", r.message.c_str());
            return 1;
        }
        core::LoadProgress::complete();
    }
    const StageLayout& layout = engine.stage_layout();
    std::vector<float> residual((size_t) engine.geo().n_embd);
    const size_t bytes = residual.size() * sizeof(float);
    std::printf("STAGE_READY 1 %d %d %zu %lld caps=%d,1\n", layout.lo, layout.hi, bytes,
                (long long) engine.context(), (int) layout.head());
    std::fflush(stdout);
    auto reject = [](const char* why) { std::printf("STAGE_ERROR %s\n", why); std::fflush(stdout); };
    bool poisoned = false;
    int64_t next = 0;
    model::StageSampler sampler;
    std::string line, data;
    while (true) {
        const auto result = model::read_stage_line(std::cin, line, bytes * 2 + 100);
        if (result == model::StageLine::End) return 0;
        if (result == model::StageLine::TooLong) { reject("stage frame exceeds its limit"); return 1; }
        if (line == "EXIT") return 0;
        if (line == "RESET") {
            std::string err;
            if (poisoned || !stage->reset_stage(err)) {
                poisoned = true;
                reject("stage state is unavailable; restart the process");
            } else {
                next = 0;
                sampler.reset();
                std::printf("STAGE_RESET\n");
                std::fflush(stdout);
            }
            continue;
        }
        if (poisoned) { reject("stage state is unavailable; restart the process"); continue; }
        if (line.rfind("SAMPLE_RUN ", 0) == 0) {
            if (!layout.head() || !sampler.configure(line)) {
                reject("invalid or unsupported SAMPLE parameters");
            } else {
                std::printf("STAGE_SAMPLER %lld\n", (long long) next);
                std::fflush(stdout);
            }
            continue;
        }
        std::istringstream in(line);
        std::string op;
        int64_t pos = -1, token = -1;
        if (!(in >> op >> pos >> token) || op != "STEP" ||
            pos != next || pos >= engine.context() || token < 0 || token >= engine.geo().n_vocab) {
            reject("STEP expects the next position and an in-range token");
            continue;
        }
        const auto payload = model::stage_field(in);
        if (layout.embedding() ? payload != "-" : !stage_protocol::decode_residual(payload, residual)) {
            reject("invalid stage residual");
            continue;
        }
        std::string err;
        int32_t picked = -1;
        try {
            const auto tok = (int32_t) token;
            const auto request = layout.head() ? sampler.next(pos, tok) : model::DecodeRequest{};
            if (!stage->step_stage(pos, tok, residual, picked, request, err)) poisoned = true;
        } catch (const std::exception& e) {
            err = e.what();
            poisoned = true;
        }
        if (poisoned) {
            if (!err.empty()) basalt::log::error(log, "%s", err.c_str());
            reject("stage execution failed; restart the process");
            continue;
        }
        ++next;
        if (layout.embedding()) {
            stage_protocol::encode_residual(residual, data);
            if (!basalt::model::stage_payload("STAGE_HAND", pos, data)) return 1;
        } else {
            std::printf("STAGE_TOKEN %lld %d\n", (long long) pos, (int) picked);
        }
        std::fflush(stdout);
    }
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Gemma4Model>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "gemma4"}; }
    // the 26B A4B's routing order (the experts the card keeps first); a dense pack routes nothing
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "gemma4-30x128") return {};
        return {key + ".prof"};
    }
    // A call: <|tool_call>call:NAME{key:value,...}<tool_call|>, a string value between <|"|> marks.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<|tool_call>";
        f.call_close = "<tool_call|>";
        f.fn_open = "call:";
        f.fn_mid = "{";
        f.fn_close = "}";
        f.param_mid_text = ":<|\"|>";
        f.param_close_text = "<|\"|>";
        f.param_mid_value = ":";
        f.param_sep = ",";
        f.text_end = "<|\"|>";
        f.sorted_args = true;
        f.trigger = "<|tool_call>";
        return f;
    }
    // A reply's thinking: <|channel>thought\n ... <channel|>, then the answer.
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<|channel>";
        f.think_close = "<channel|>";
        return f;
    }
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "gemma4";
        p.split = pretok_gemma4;
        p.sentencepiece = true;
        return p;
    }
    // one card holds every weight; a second card has nothing to take yet
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    // the slots back their caches from the KV pool and pack into batch windows of kBatchRows rows
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_pool; }
    // one architecture for every size: the pack's experts and layer count name it
    // --kv: attention caches as fp16 (default) or fp8; --spec, --suffix-draft, --draft-log: the drafter's windows
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a == "--kv") {
            o.kv = args.next("--kv");
        } else if (a == "--spec") {
            o.spec = std::atoi(args.next("--spec"));
            o.spec_given = true;
        } else if (a == "--suffix-draft") {
            o.suffix_draft = std::atoi(args.next("--suffix-draft"));
        } else if (a == "--draft-log") {
            core::diagnostics().draft_log = args.next("--draft-log");
        } else {
            return false;
        }
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "fp8") {
            basalt::log::error("basalt gemma4", "--kv %s: the attention caches are fp16 (the default) or fp8", o.kv.c_str());
            return 2;
        }
        // the pack's assistant drafter offers its own draft count plus the anchor unless --spec caps it
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* n = kv ? kv->get("gemma4.assistant.draft_tokens") : nullptr;
        const bool moe = kv != nullptr && kv->get("gemma4.expert_count") != nullptr;
        // without the pool a pack with experts keeps at most kRows slots, each with caches of the whole context
        if (moe && !o.kv_pool) o.batch = std::min(o.batch, kRows);
        if (!o.spec_given) o.spec = n ? std::min(kRows, (int) n->num() + 1) : 0;
        if (o.spec >= 2 && !n) {
            basalt::log::warn("basalt gemma4", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        const double role = core::exp_flag("network-stage", 0);
        if (role == 0) return std::nullopt;
        const double cut = core::exp_flag("network-cut", 0);
        if ((role != 1 && role != 2) || !std::isfinite(cut) || cut < 1 || cut > std::numeric_limits<int>::max() ||
            std::trunc(cut) != cut || !o.serve || cards.size() != 1 || o.vision || o.spec > 1 || o.batch > 1) {
            basalt::log::error("basalt gemma4 stage", "expected a dense text serve, one card and slot, no drafter, and a valid layer cut");
            return 2;
        }
        return run_dense_stage(o, role == 1 ? StageRole::Front : StageRole::Rear, (int) cut);
    }

    // <turn|> ends a reply (<eos> the text, <|tool_response> a tool call's turn), <|turn> opens a turn, runs of <|image|>
    // hold a picture's rows.
    model::TokenNames token_names() const override {
        return {{"<turn|>", "<eos>", "<|tool_response>"}, "<|turn>", "<|image|>", "<|video|>", "model", ""};
    }

private:
    static constexpr int kMaxSlots = 64;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::gemma4
