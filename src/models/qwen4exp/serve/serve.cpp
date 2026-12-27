// src/models/qwen4exp/serve/serve.cpp - Flash-Next's engine handed to the shared server: the slots' sessions, the model they
// belong to, and the checks that run in place of serving.
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/expert_layer_range.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/model/stage_io.hpp"
#include "basalt/model/stage_sampling.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/console_stats.hpp"
#include "../../../program/serve/session_engine.hpp"
#include "prompt_read.hpp"
#include "session.hpp"

#include <array>
#include <chrono>

namespace basalt::models::qwen4exp::serve {

namespace {

// The engine's face as a loaded model: what the shared server asks of a model besides its sessions.  The start itself ran
// before (the engine's own placement of every byte), so plan and attach have nothing left to do.
class ServedModel final : public basalt::model::LoadedModel {
public:
    ServedModel(int64_t n_vocab, int64_t n_embd, int64_t n_layers) {
        desc_.arch = "qwen4exp";
        desc_.n_vocab = n_vocab;
        desc_.n_embd = n_embd;
        desc_.n_layers = n_layers;
    }
    const basalt::model::ModelDesc& desc() const override { return desc_; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {basalt::model::Status::Error, "qwen4exp starts through its own load"};
    }
    basalt::model::Result attach(const basalt::model::LoadRequest&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {basalt::model::Status::Error, "qwen4exp starts through its own load"};
    }

private:
    basalt::model::ModelDesc desc_;
};

}  // namespace

int Engine::init_slots() {
    rviews = std::vector<basalt::core::SessionState>((size_t) std::max(o.batch, 1));
    sviews.assign(stages.size(), std::vector<basalt::core::SessionState>((size_t) std::max(o.batch, 1)));
    // stage_evicted is sized in init_verify; kv_side() hands out pointers into it, so keep it here
    if (stage_evicted.size() != stages.size()) stage_evicted.assign(stages.size(), {});
    vis_slot.assign((size_t) std::max(o.batch, 1), SlotVision{});
    for (Chain& c : chains_) c.commit_open = false;
    // the real MTP drafts in the batch windows (a draft K/V per slot)
    batch_spec = ((mtp_on && mtp.main_store() > 0) || df_on) && o.batch > 0;
    S_all = S;
    bt_draft = 0;
    bt_slotwin = 0;
    bt_dr_off = 0;
    bt_dr_acc = 0;
    // concur9_logit_hash: a hash of the head logits of every accepted row, on stderr
    logit_hash = basalt::core::exp_flag("concur9_logit_hash", 0) != 0;
    solo_rule_on_ = basalt::core::exp_flag("mtp_rule", 0) != 0;
    solo_skip_on_ = solo_rule_on_ && basalt::core::exp_flag("mtp_skip", 0) != 0;
    solo_rule_.use_top1 = solo_rule_on_ && basalt::core::exp_flag("mtp_top1", 0) != 0;
    // adaptive tier rounds in the batch windows (routing counts from every row of every slot)
    batch_adapt = adapt_fast && !drive.d.usage.empty();
    ba_win = ba_swaps = ba_rounds = ba_swaps_l = ba_rounds_l = ba_h_l = ba_m_l = ba_noplace = ba_ahead = ba_ahead_l = 0;
    ahead_ready_ = false;
    ba_ms = 0;
    ba_job = false;
    bt_run = bt_commit = bt_wait0 = bt_pool0 = 0;
    bt_miss0 = bt_hits0 = bt_pcie0 = 0;
    bt_windows = bt_rows = bt_tokens = 0;
    bt_start = Clock::now();
    drive.d.plan = ver.plan_sink();
    drive.d.pcie_num = vh.stage_pcie ? 256 : pcie_num_of(o.pcie_frac);
    drive.d.fixed_costs = o.reproducible;
    // (the idle link; the windows measure what the copies reach beside the pool)
    drive.d.bus_gbps = main_link_gbps;   // the probe seeds it; the batch windows' own copies then set it (Engine::measure_link)
    return 0;
}

// A card that keeps experts out of VRAM plans them on the host, so its windows hold at most a slot's draft rows: the
// row counts one decoding slot's rounds take are captured at the start too, not by the first rounds after a prompt.
void Engine::warm_host_planned_graphs() {
    if (solo() || turns || ver.zero_doorbell() || !batch_spec || ver.max_t() < 2 || o.window_graph_bytes <= 0) return;
    const auto t0 = Clock::now();
    std::string err;
    if (!graph_room(kHostPlannedWarmBytes, err)) {
        basalt::log::warn("basalt serve", "batch window graphs: no room at the start (%s); they capture on first use", err.c_str());
        return;
    }
    int n = 0;
    for (int R = 1; R <= std::min(S + 1, ver.max_t()); ++R) {
        if (!ver.capture_batch_rows(R, err)) {
            basalt::log::warn("basalt serve", "batch window graphs: the %d-row window did not capture (%s); later row counts "
                                 "capture on first use", R, err.c_str());
            break;
        }
        ++n;
    }
    basalt::log::info("basalt serve", "batch window graphs: %d row counts of a decoding slot captured at the start in %.1f ms", n,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

void Engine::warm_pipe_graphs() {
    // chain B warms whenever chain A's batch graphs warm, on the same path and with the same row counts: host-planned (1..S+1)
    // or zero-doorbell (1..2*S, a job of two chats). ver_b.zero_doorbell() is not the test: it is false when every expert is
    // resident, and then chain B never warmed.
    const bool a_zero = ver.zero_doorbell();
    const bool pipe_ok = !solo() && !turns && ver.max_t() >= 2 && (a_zero || batch_spec);
    if (pipe_batch_on && pipe_ok && ver_b.max_t() >= 2) {
        // chain B: each row count captured on both cards
        const int dev1 = stages[0]->dev;
        auto free_mib = [&](int dev) {
            const basalt::core::OnDevice on(dev);
            size_t f = 0, t = 0;
            basalt::core::gpu_mem_info(&f, &t);
            return (double) f / 1048576.0;
        };
        cudaDeviceSynchronize();
        const double a0 = free_mib(0), b0 = free_mib(dev1);
        const int top = std::min(a_zero ? ver.max_t() : S + 1, ver_b.max_t());
        int n = 0;
        std::string err_b;
        for (int R = 1; R <= top; ++R) {
            if (a_zero && R != basalt::core::Verifier::batch_graph_bucket(R, ver.max_t())) continue;
            if (free_mib(0) < 256 || free_mib(dev1) < 256) {
                basalt::log::warn("basalt serve", "pipe batch: stopped warming at %d rows, under 256 MiB free", R);
                break;
            }
            bool ok = true;
            if (a_zero) {   // chain A's card-0 graphs too: the start's loop stops at window_graph_bytes, this one does not
                const basalt::core::OnDevice on(0);
                ok = ver.capture_batch_rows(R, err_b);
            }
            for (int k = 0; k < 2 && ok; ++k) {
                const basalt::core::OnDevice on(k == 0 ? 0 : dev1);
                ok = stage_verb(k).capture_batch_rows(R, err_b);
            }
            if (ok) {   // chain A's tail too (the start warms only chain A's card-0 half): no window captures on a worker thread
                const basalt::core::OnDevice on(dev1);
                ok = stage_ver(1).capture_batch_rows(R, err_b);
            }
            if (!ok) {
                basalt::log::warn("basalt serve", "pipe batch: a %d-row graph of the pipe's chains did not capture (%s)", R, err_b.c_str());
                break;
            }
            ++n;
        }
        cudaDeviceSynchronize();
        const double a1 = free_mib(0), b1 = free_mib(dev1);
        basalt::log::info("basalt serve", "pipe batch: chain B warmed %d row counts, %.0f MiB cuda0, %.0f MiB cuda1", n,
                          std::max(0.0, a0 - a1), std::max(0.0, b0 - b1));
        // the gate's own test (batch.cpp:158-166): the four verifiers hold every row count up to ver.max_t()
        basalt::core::Verifier* const vs[4] = {&ver, &stage_ver(1), &ver_b, &stage_verb(1)};
        int lack_v = -1, lack_r = 0;
        for (int k = 0; k < 4 && lack_v < 0; ++k)
            for (int R = 1; R <= ver.max_t() && lack_v < 0; ++R)
                if (!vs[k]->batch_rows_held(R)) { lack_v = k; lack_r = R; }
        if (lack_v < 0)
            basalt::log::info("basalt serve", "pipe batch: every row count up to %d is captured", ver.max_t());
        else
            basalt::log::warn("basalt serve", "pipe batch: verifier %d of A0 A1 B0 B1 lacks its %d-row graphs: the pipeline "
                              "waits for a window to capture them", lack_v, lack_r);
    }
}

void Engine::warm_batch_graphs() {
    warm_host_planned_graphs();
    if (solo() || turns || !ver.zero_doorbell() || ver.max_t() < 2 || o.window_graph_bytes <= 0) {
        warm_pipe_graphs();
        return;
    }
    const auto t0 = Clock::now();
    size_t f0 = 0, f1 = 0, total_b = 0;
    cudaDeviceSynchronize();
    basalt::core::gpu_mem_info(&f0, &total_b);
    // the graphs take at most the VRAM the start set aside for them (Options::window_graph_bytes), and leave the reserve
    // and the pool's graph headroom free
    const int64_t keep = ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kGraphHeadroom;
    int64_t step = 8ll << 20;   // the next count's graphs: the largest so far
    int n = 0, last = 0;
    std::string err;
    for (int R = 1; R <= ver.max_t(); ++R) {
        if (R != basalt::core::Verifier::batch_graph_bucket(R, ver.max_t())) continue;
        size_t fr = 0;
        basalt::core::gpu_mem_info(&fr, &total_b);
        if ((int64_t) fr < keep + step || (int64_t) f0 - (int64_t) fr + step > o.window_graph_bytes) break;
        if (!ver.capture_batch_rows(R, err)) {
            basalt::log::warn("basalt serve", "batch window graphs: the %d-row window did not capture (%s); later row counts "
                                 "capture on first use", R, err.c_str());
            break;
        }
        size_t fa = 0;
        basalt::core::gpu_mem_info(&fa, &total_b);
        step = std::max<int64_t>(step, (int64_t) fr - (int64_t) fa);
        ++n;
        last = R;
    }
    basalt::core::gpu_mem_info(&f1, &total_b);
    batch_graphs_warm = last == ver.max_t();
    basalt::log::info("basalt serve", "batch window graphs: %d row counts up to %d captured at the start in %.1f s, %.0f MiB%s", n,
                      last, std::chrono::duration<double>(Clock::now() - t0).count(),
                      f0 > f1 ? (double) (f0 - f1) / 1048576.0 : 0.0,
                      batch_graphs_warm ? "" : " (not every count: the rest capture on first use)");
    warm_pipe_graphs();
}

void Engine::warm_prompt_path(Session& s) {
    if (solo() || turns || !stages.empty() || o.prefill_chunk <= 0 || kv_floor <= 0) return;
    const auto t0 = Clock::now();
    const std::vector<float> usage = drive.d.usage;   // the warm prompts' routing must not seed the first request's adaptation
    // a pass of `n` tokens: only when its cells fit beside the cache as it is (no expert leaves the cache for them)
    const int64_t cells0 = basalt::core::session_kv_cells(slot_state(0));
    int64_t read_n[2] = {0, 0};
    int k = 0;
    const auto pass = [&](int64_t n) {
        while (n > 1024 && slot_room_wanted(0, n) > 0) n -= 256;
        read_n[k++ & 1] = n;
        if (slot_room_wanted(0, n) > 0) return false;
        std::vector<int32_t> ids((size_t) n);
        uint32_t x = 12345u;
        for (int32_t& t : ids) {   // a small band of ordinary ids: the PLE rows stay in a few pages
            x = x * 1664525u + 1013904223u;
            t = (int32_t) (1000 + (x >> 8) % 4000);
        }
        basalt::model::PrefillRequest r;
        r.tokens = ids.data();
        r.n_tokens = (int) (n - 1);
        r.pos = 0;
        r.total_tokens = (int) (n - 1);
        r.rows_after = 0;
        const basalt::model::Result kb = s.kv_back(n);
        bool ok = kb.ok() && s.prefill_chunk(r).ok();
        s.end_prompt();
        std::string ke;
        return kv_release(slot_state(0), cells0, ke) && ok;   // the slot's cells back to what the start gave it
    };
    const int64_t cap = o.max_context - 2;   // (the slot's cells end there)
    const int64_t n1 = std::min<int64_t>(o.prefill_chunk + 1, cap), n2 = std::min<int64_t>(o.prefill_chunk / 2 + 257, cap);
    const bool a = pass(n1);
    const bool b = pass(n2);
    drive.d.usage = usage;
    cudaDeviceSynchronize();
    (void) cudaGetLastError();
    basalt::log::info("basalt serve", "prompt path warmed by two internal prompts of %lld and %lld tokens (%s) in %.1f s",
                      (long long) read_n[0], (long long) read_n[1], a && b ? "both read" : "one or both skipped",
                      std::chrono::duration<double>(Clock::now() - t0).count());
}

// The elastic KV's ceiling with everything loaded, warmed and reserved: the start states it once, as the log line and as
// the word the INFO facts carry at READY (its cells, and the VRAM the sessions' state can still take on the card).  On a
// layer split there is one word per card: the same cells, and the bytes that card's sessions take to hold them.
void Engine::state_kv_ceiling() {
    const basalt::program::KvCeiling c = kv_ceiling_fit();
    if (c.cells < 0) return;
    const int n = std::max(o.batch, 1);
    int64_t floor = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) floor += cache_floor_slots_side(kv_side(k));
    basalt::core::log_elastic_kv_ceiling(c.cells, n, (int64_t) n * o.max_context, floor, !stages.empty());
    kv_room_info.clear();
    for (int k = 0; k <= (int) stages.size(); ++k) {
        if (k > 0) kv_room_info += " ";
        const int dev = k == 0 ? 0 : stages[(size_t) k - 1]->dev;
        kv_room_info += basalt::core::kv_room_word(basalt::core::LoadProgress::cuda(dev),
                                                   (uint64_t) kv_ceiling_side(kv_side(k), c.cells).grow_bytes, c.cells);
    }
}

// A layer split: each stage's card gets its own plan, sampled on that card as CUDA0's is below.
void Engine::init_repro_stage_budgets() {
    if (!o.reproducible || kv_floor <= 0 || stages.empty() || !stage_repro_kv_budget_.empty()) return;
    stage_repro_prompt_bytes_ = std::make_unique<std::atomic<uint64_t>[]>(stages.size());
    stage_repro_kv_budget_.assign(stages.size(), std::nullopt);
    for (size_t k = 0; k < stages.size(); ++k) {
        auto& st = *stages[k];
        if (!st.cache.segmented()) continue;
        const basalt::core::OnDevice on(st.dev);
        size_t free_b = 0, total_b = 0;
        if (const cudaError_t status = basalt::core::gpu_mem_info(&free_b, &total_b); status != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt serve", "reproducible elastic KV: CUDA%d: startup free VRAM query failed (%s), using live room",
                              st.dev, cudaGetErrorString(status));
            continue;
        }
        const int64_t tracked = tracked_kv_vram((int) k + 1);
        stage_repro_kv_budget_[k] = basalt::program::kv_startup_budget((int64_t) free_b, tracked);
        basalt::log::info("basalt serve", "reproducible elastic KV: CUDA%d: %lld MiB free in the startup budget", st.dev,
                          (long long) ((*stage_repro_kv_budget_[k] - tracked) >> 20));
    }
}

void Engine::init_repro_kv_budget() {
    init_repro_stage_budgets();
    if (!o.reproducible || kv_floor <= 0 || !xcache.segmented()) return;
    const basalt::core::OnDevice on_main(0);
    size_t free_b = 0, total_b = 0;
    if (const cudaError_t status = basalt::core::gpu_mem_info(&free_b, &total_b); status != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt serve", "reproducible elastic KV: startup free VRAM query failed (%s), using live room",
                          cudaGetErrorString(status));
        return;
    }
    const int64_t tracked = tracked_kv_vram();
    repro_kv_budget_ = basalt::program::kv_startup_budget((int64_t) free_b, tracked);
    basalt::log::info("basalt serve", "reproducible elastic KV: %lld MiB free in the startup budget",
                      (long long) ((*repro_kv_budget_ - tracked) >> 20));
}

basalt::model::Result Session::prepare() {
    // Take the shared snapshot once, after the server has reserved its checkpoint buffers; the ceiling is stated then too,
    // with nothing left to allocate.
    if (b_ == 0) {
        e_.init_repro_kv_budget();
        e_.state_kv_ceiling();
    }
    return {};
}

bool Engine::init_network_stage() {
    const double raw_role = basalt::core::exp_flag("network-stage", 0);
    const bool has_segments = !o.network_segments.empty();
    if (raw_role == 0 && !has_segments) return true;
    const double raw_cut = basalt::core::exp_flag("network-cut", 0);
    if (!o.serve || o.batch > 0 || !split_devs.empty() || multi_gpu ||
        peer.valid() || !xpeers.empty() || df_on || dm_on || o.vram_elastic) {
        basalt::log::error("basalt stage", "needs single GPU, no block-draft or elastic mode");
        return false;
    }
    network_segments_.clear();
    network_extra_vers_.clear();
    if (has_segments) {
        if (raw_role != 0 || !basalt::core::parse_network_segments(o.network_segments, g.n_layers, network_segments_)) {
            basalt::log::error("basalt stage", "invalid --network-segments specification");
            return false;
        }
        network_stage_ = 3;
        network_cut_ = (int) network_segments_.front().first;
    } else {
        if ((raw_role != 1 && raw_role != 2) || !std::isfinite(raw_cut) || raw_cut < 2 || raw_cut >= g.n_layers ||
            std::floor(raw_cut) != raw_cut) {
            basalt::log::error("basalt stage", "needs single GPU, a valid cut after layer 1, no draft or adaptive/elastic mode");
            return false;
        }
        network_stage_ = (int) raw_role;
        network_cut_ = (int) raw_cut;
        if (network_stage_ == 1) network_segments_.emplace_back(0, network_cut_);
        else network_segments_.emplace_back(network_cut_, g.n_layers);
    }
    bool owns_head = false;
    for (const auto& [lo, hi] : network_segments_) {
        if (hi == g.n_layers) owns_head = true;
    }
    if (mtp_on && !owns_head) {
        basalt::log::error("basalt stage", "MTP drafter is only supported on the final stage");
        return false;
    }
    // Allocate the verifier's capacity, not only the one row the first wire version sends.
    const int64_t nf = basalt::core::Verifier::handoff_floats(g);
    if (nf <= 0 || nf > 65536) return false;
    network_hand_bytes_ = (size_t) nf * sizeof(float);
    const size_t bytes = network_hand_bytes_ * (size_t) basalt::kernels::kVerifyMaxT;
    auto alloc_handoff = [&](float*& host_ptr, float*& dev_ptr) -> bool {
        if (cudaHostAlloc((void**) &host_ptr, bytes, cudaHostAllocMapped) != cudaSuccess) {
            basalt::log::error("basalt stage", "pinned handoff allocation failed");
            return false;
        }
        hand_hosts.push_back(host_ptr);
        if (cudaHostGetDevicePointer((void**) &dev_ptr, host_ptr, 0) != cudaSuccess) {
            basalt::log::error("basalt stage", "mapped handoff address failed");
            return false;
        }
        std::memset(host_ptr, 0, bytes);
        return true;
    };
    float* dev_in = nullptr;
    float* dev_out = nullptr;
    if (!alloc_handoff(network_hand_in_host_, dev_in) || !alloc_handoff(network_hand_out_host_, dev_out)) {
        return false;
    }
    for (size_t seg = 1; seg < network_segments_.size(); ++seg) {
        network_extra_vers_.push_back(std::make_unique<basalt::core::Verifier>());
    }
    for (size_t seg = 0; seg < network_segments_.size(); ++seg) {
        const auto [lo, hi] = network_segments_[seg];
        network_ver(seg).set_stage(lo, hi, lo == 0 ? nullptr : dev_in, hi == g.n_layers ? nullptr : dev_out);
    }
    return true;
}

int Engine::network_stage_loop() {
    // Private child-process stdin/stdout protocol. Only accept fixed-size frames; never rerun a committed position.
    // Keep CPU expert-pool workers awake across the peer PC's stage latency (~50-80 ms) so they do not enter OS kernel
    // sleep and park cores on every decode window. Workers still sleep 250 ms after a request finishes.
    if (!o.no_pool) pool.set_spin_before_sleep(std::chrono::milliseconds(250));
    const size_t n_seg = network_segments_.size();
    bool has_head_seg = false;
    size_t head_seg_idx = 0;
    for (size_t i = 0; i < n_seg; ++i) {
        if (network_segments_[i].second == g.n_layers) {
            has_head_seg = true;
            head_seg_idx = i;
        }
    }
    int max_prefill = basalt::kernels::kVerifySegMaxT;
    for (size_t seg = 0; seg < n_seg; ++seg)
        max_prefill = std::min(max_prefill, network_ver(seg).solo_max_t());
    const int max_batch_prefill = (o.prefill_chunk >= 32) ? (int) std::min<int64_t>(o.prefill_chunk, 1024) : 0;
    const size_t batch_D = (size_t) (g.hc * g.n_embd);
    bool net_mtp_ready = false;
    int mtp_max_drafts = 0;
    float* mtp_tail_R = nullptr;
    struct MtpTailGuard {
        float*& ptr;
        ~MtpTailGuard() { if (ptr != nullptr) { (void) cudaFree(ptr); ptr = nullptr; } }
    } mtp_tail_guard{mtp_tail_R};
    if (mtp_on && has_head_seg) {
        mtp_max_drafts = std::min(max_prefill - 1, std::min(o.spec - 1, basalt::core::kMtpChainMax - 1));
        if (mtp_max_drafts >= 1) {
            std::string me;
            if (!mtp.bind(wt, &native_head, network_ver(head_seg_idx).final_R_all(), me)) {
                basalt::log::error("basalt stage", "rear-stage MTP bind failed: %s", me.c_str());
                return 1;
            }
            mtp.set_max_drafts(mtp_max_drafts);
            if (!mtp.prewarm(me)) {
                basalt::log::error("basalt stage", "rear-stage MTP prewarm failed: %s", me.c_str());
                return 1;
            }
            if (cudaMalloc((void**) &mtp_tail_R, batch_D * sizeof(float)) != cudaSuccess) {
                basalt::log::error("basalt stage", "rear-stage MTP tail buffer allocation failed");
                return 1;
            }
            mtp.begin_request(nullptr, 0);
            net_mtp_ready = true;
            basalt::log::info("basalt stage", "rear-stage neural MTP drafter ready (max_drafts=%d)", mtp_max_drafts);
        }
    }
    if (placement_supported()) std::puts("INFO placement=1");
    if (n_seg == 1) {
        std::printf("STAGE_READY 1 %lld %lld %zu %lld caps=%d,%d,1,%d,%d,1,1\n",
                    (long long) network_segments_[0].first, (long long) network_segments_[0].second,
                    network_hand_bytes_, (long long) o.max_context, (int) has_head_seg, max_prefill, max_batch_prefill,
                    net_mtp_ready ? mtp_max_drafts : 0);
    } else {
        std::string spec;
        for (size_t i = 0; i < n_seg; ++i) {
            if (i > 0) spec += ",";
            spec += std::to_string(network_segments_[i].first) + ":" + std::to_string(network_segments_[i].second);
        }
        std::printf("STAGE_READY 2 %s %zu %lld caps=%d,%d,1,%d,%d,1,1\n",
                    spec.c_str(), network_hand_bytes_, (long long) o.max_context, (int) has_head_seg, max_prefill,
                    max_batch_prefill, net_mtp_ready ? mtp_max_drafts : 0);
    }
    if (g.n_expert > 0) std::puts("INFO expert_activity=1");
    {
        char pci_bus[32] = "0000:00:00.0";
        (void) cudaDeviceGetPCIBusId(pci_bus, (int) sizeof(pci_bus), 0);
        const int64_t x_slots = xcache.slots();
        const uint64_t x_mib = (uint64_t) std::max<int64_t>(0, xcache.bytes()) >> 20;
        const uint64_t kv_mib = basalt::core::session_kv_mapped_bytes(ss) >> 20;
        std::printf("INFO cards=%s/%lld/-/%llu/%llu\n",
                    pci_bus, (long long) x_slots, (unsigned long long) x_mib, (unsigned long long) kv_mib);
    }
    std::fflush(stdout);
    auto reject = [](const char* why) {
        std::printf("STAGE_ERROR %s\n", why);
        std::fflush(stdout);
    };
    std::vector<int64_t> next_pos(n_seg, 0);
    std::vector<int> pending_rows(n_seg, 0);
    std::vector<int64_t> pending_pos(n_seg, 0);
    std::vector<std::array<int32_t, basalt::kernels::kVerifySegMaxT>> pending_tokens(n_seg);
    std::vector<std::array<int32_t, basalt::kernels::kVerifySegMaxT>> pending_picks(n_seg);
    int64_t mtp_tail_pos = -1;
    int mtp_last_drafts = 0;
    basalt::core::DraftCumAdapt mtp_cum_adapt(basalt::core::DraftCumTable::Mtp);
    std::array<int32_t, basalt::core::kMtpChainMax> mtp_drafts{};
    std::array<float, basalt::core::kMtpChainMax> mtp_probs{};
    auto mtp_flush_tail = [&](int32_t next_tok, std::string& ce) -> bool {
        if (!net_mtp_ready || mtp_tail_pos < 0) return true;
        const int64_t tpos = mtp_tail_pos;
        mtp_tail_pos = -1;
        return mtp.prefill(mtp_tail_R, &next_tok, 1, tpos, ce);
    };
    auto mtp_save_tail = [&](const float* dev_row, int64_t row_pos, std::string& ce) -> bool {
        if (!net_mtp_ready || dev_row == nullptr) return true;
        if (cudaMemcpy(mtp_tail_R, dev_row, batch_D * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            ce = "rear-stage MTP tail D2D copy failed";
            return false;
        }
        mtp_tail_pos = row_pos;
        return true;
    };
    bool slot_zeroed = false;
    bool poisoned = false;
    constexpr int history_cap = basalt::program::serve::Runtime::kPenaltyWindowCap;
    std::vector<int32_t> history((size_t) history_cap);
    auto default_sampling = [] {
        basalt::kernels::SamplerParams p{};
        p.greedy = true;
        return p;
    };
    auto sampling = default_sampling();
    bool keep_sampling = false;
    std::string line;
    const size_t max_batch_line = max_batch_prefill > 0
                                      ? ((size_t) max_batch_prefill * batch_D * 2 * 4 / 3 + 4096)
                                      : 0;
    const size_t max_line = std::max(network_hand_bytes_ * 2 * max_prefill + 256, max_batch_line);
    std::array<int32_t, basalt::kernels::kVerifySegMaxT> tokens{}, picks{};
    std::optional<PromptRead> net_pf;
    bool net_pf_active = false;
    std::vector<float> pf_hand_in, pf_hand_out;
    std::vector<int64_t> pf_tok64;
    auto finish_net_pf = [&](std::string& e) -> bool {
        if (!net_pf_active) return true;
        if (!o.no_pool) sp.set_cpu_pool(nullptr);
        std::vector<uint32_t> rhist;
        int64_t rtoks = 0;
        const bool have_hist = !drive.d.usage.empty() && sp.route_hist_take(rhist, rtoks);
        bool ok = net_pf->finish(rhist, e, /*release_own=*/false);
        if (ok) ok = finish_loan_return(true, e);
        if (ok && have_hist && rtoks > 0) {
            seed_usage_from_prompt(drive.d.usage, rhist, rtoks, host_res,
                                   loan_return_.state.protected_experts, g.n_expert, peer);
        }
        net_pf.reset();
        net_pf_active = false;
        return ok;
    };
    bool activity_on = false;
    auto last_activity = std::chrono::steady_clock::time_point{};
    int64_t adapt_win = 0;
    auto drain_adapt = [&] {
        if (adapt_fast) (void) xq_drain();
        apply_pending(true);
    };
    // Promote any H2D swaps that were queued during the peer PC's idle window before the next VERIFY/STEP begins,
    // so no swapped-in hot expert stays marked kNotResident during the window.
    auto settle_adapt_before_run = [&] {
        if (o.adapt_every <= 0 || drive.d.usage.empty()) return;
        if (adapt_fast) {
            if (xq_stage == 2) (void) xq_advance(true);
            else if (xq_stage == 1) (void) xq_drain();
        } else {
            apply_pending(false);
        }
    };
    // Runs right after flushing stdout so D2H eviction + H2D promotion copies overlap the peer PC's stage (~15-60 ms).
    auto maybe_adapt = [&] {
        if (placement.policy_active) {
            // Send the result first. Drain this window's transfers while the next
            // PC runs, before reading another command (including RESET or SET).
            std::string error;
            if (!placement_flush(error, true)) {
                basalt::log::error("basalt stage", "%s", error.c_str());
                poisoned = true;
            }
            return;
        }
        if (o.adapt_every <= 0 || drive.d.usage.empty()) return;
        if (adapt_fast) {
            if (xq_stage == 2) (void) xq_advance(true);
            ++adapt_win;
            ba_win = adapt_win;
            if (adapt_win % o.adapt_every == 0 && xq_stage == 0) {
                if (xq_round() && xq_stage == 1) {
                    if (xq_advance(true) && xq_stage == 2) {
                        // Queue the H2D incoming copies immediately while the peer PC executes its stage.
                        ver.flush_post_launch();
                    }
                }
            } else if ((adapt_win + 1) % o.adapt_every == 0 && xq_stage == 0 && !xq_unsettled) {
                const SwapRankInput input = rank_input();
                const size_t base = (size_t) o.adapt_swaps;
                const size_t cap = xq_saturated ? base * (size_t) kSatBoost : base;
                ahead_across_ = xq_across;
                ahead_base_ = base;
                ahead_cap_ = cap;
                ahead_satn_ = base * (size_t) kSatRatio;
                ahead_in_.take(input);
                ahead_sat_ = rank_swaps(input, ahead_across_, base, ahead_cap_, ahead_satn_, ahead_swaps_);
                ahead_ready_ = true;
                if (!ahead_swaps_.empty()) {
                    init_vram_hints();
                    stage_vram_hints(ahead_swaps_, (uint64_t) (adapt_win + 1));
                }
            }
            return;
        }
        apply_pending(false);
        if (++adapt_win % o.adapt_every == 0 && pending.empty()) {
            if (adapt() && !pending.empty()) res_upload();
        }
    };
    auto b64_encode_bf16 = [](const float* src, size_t n_floats, std::string& out) {
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        const size_t n_bytes = n_floats * 2;
        out.clear();
        out.reserve(2 + ((n_bytes + 2) / 3) * 4);
        out.append("b:");
        auto byte_at = [&](size_t idx) -> uint8_t {
            uint32_t u = 0;
            std::memcpy(&u, src + (idx >> 1), 4);
            // Round-to-nearest-even FP32 -> BF16 (upper 16 bits)
            const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
            const uint16_t bf = (uint16_t) ((u + rounding) >> 16);
            return (idx & 1) == 0 ? (uint8_t) (bf & 0xFFu) : (uint8_t) (bf >> 8);
        };
        for (size_t i = 0; i < n_bytes; i += 3) {
            const uint32_t b0 = byte_at(i);
            const bool has1 = i + 1 < n_bytes;
            const bool has2 = i + 2 < n_bytes;
            const uint32_t b1 = has1 ? byte_at(i + 1) : 0;
            const uint32_t b2 = has2 ? byte_at(i + 2) : 0;
            const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
            out.push_back(kTab[(triple >> 18) & 63]);
            out.push_back(kTab[(triple >> 12) & 63]);
            out.push_back(has1 ? kTab[(triple >> 6) & 63] : '=');
            out.push_back(has2 ? kTab[triple & 63] : '=');
        }
    };
    auto b64_decode_bf16 = [](std::string_view in, float* dst, size_t n_floats) -> bool {
        if (in.size() < 2 || in[0] != 'b' || in[1] != ':') return false;
        const size_t slen = in.size() - 2;
        if (slen % 4 != 0) return false;
        const size_t expected_bytes = n_floats * 2;
        auto val = [](char c) -> int {
            if (c >= 'A' && c <= 'Z') return c - 'A';
            if (c >= 'a' && c <= 'z') return c - 'a' + 26;
            if (c >= '0' && c <= '9') return c - '0' + 52;
            if (c == '+') return 62;
            if (c == '/') return 63;
            return -1;
        };
        size_t pad = 0;
        if (slen >= 1 && in[in.size() - 1] == '=') ++pad;
        if (slen >= 2 && in[in.size() - 2] == '=') ++pad;
        if ((slen / 4) * 3 - pad != expected_bytes) return false;
        size_t out_i = 0;
        uint8_t lo_byte = 0;
        auto push_byte = [&](uint8_t b) {
            if ((out_i & 1) == 0) {
                lo_byte = b;
            } else {
                const uint32_t u = (uint32_t) ((uint16_t) lo_byte | ((uint16_t) b << 8)) << 16;
                std::memcpy(dst + (out_i >> 1), &u, 4);
            }
            ++out_i;
        };
        for (size_t p = 2; p < in.size(); p += 4) {
            const int v0 = val(in[p]), v1 = val(in[p + 1]);
            const bool p2 = in[p + 2] == '=', p3 = in[p + 3] == '=';
            const int v2 = p2 ? 0 : val(in[p + 2]);
            const int v3 = p3 ? 0 : val(in[p + 3]);
            if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return false;
            const uint32_t t = ((uint32_t) v0 << 18) | ((uint32_t) v1 << 12) | ((uint32_t) v2 << 6) | (uint32_t) v3;
            push_byte((uint8_t) ((t >> 16) & 0xFFu));
            if (!p2) push_byte((uint8_t) ((t >> 8) & 0xFFu));
            if (!p3) push_byte((uint8_t) (t & 0xFFu));
        }
        return out_i == expected_bytes;
    };
    auto report_activity = [&] {
        std::vector<uint8_t> homes;
        std::vector<uint32_t> counts;
        if (expert_activity(homes, counts)) {
            const auto report = basalt::program::serve::ConsoleStats::expert_activity_line((int) g.n_expert, homes, counts);
            std::fputs(report.c_str(), stdout);
        }
        last_activity = std::chrono::steady_clock::now();
    };
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "EXIT") {
            std::string e;
            drain_adapt();
            (void) finish_net_pf(e);
            return 0;
        }
        if (line.rfind("PLACEMENT ", 0) == 0) {
            std::string message;
            const auto split = line.find(' ', 10);
            if (split == std::string::npos || split > 40) { reject("invalid placement request"); continue; }
            if (poisoned || net_pf_active || std::any_of(pending_rows.begin(), pending_rows.end(), [](int n){return n != 0;}))
                message = "stage busy";
            else {
                drain_adapt();
                for (size_t i = 0; i < n_seg; ++i) if (!network_ver(i).wait_commit(message)) break;
                if (message.empty()) message = placement_control(line.substr(split + 1));
                report_activity();
            }
            std::printf("PLACEMENT_REPLY %s %s\n", line.substr(10, split - 10).c_str(), message.empty() ? "OK" : message.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "EXPERT_ACTIVITY" && g.n_expert > 0) {
            activity_on = true;
            report_activity();
            std::fflush(stdout);
            continue;
        }
        if (line == "RESET") {
            std::string e;
            drain_adapt();
            bool ok = !poisoned && finish_net_pf(e);
            for (size_t seg = 0; ok && seg < n_seg; ++seg) {
                ok = network_ver(seg).wait_commit(e);
            }
            if (ok && zero_slot(0, e)) {
                std::fill(next_pos.begin(), next_pos.end(), 0);
                std::fill(pending_rows.begin(), pending_rows.end(), 0);
                mtp_tail_pos = -1;
                mtp_last_drafts = 0;
                mtp_cum_adapt = basalt::core::DraftCumAdapt(basalt::core::DraftCumTable::Mtp);
                if (net_mtp_ready) mtp.begin_request(nullptr, 0);
                slot_zeroed = false;
                sampling = default_sampling();
                keep_sampling = false;
                if (activity_on) report_activity();
                std::printf("STAGE_RESET\n");
                std::fflush(stdout);
            } else {
                poisoned = true;
                reject("stage state is unavailable; restart the process");
            }
            continue;
        }
        if (poisoned || line.size() > max_line) {
            reject("invalid frame or poisoned stage");
            continue;
        }
        if (line.rfind("SAMPLE ", 0) == 0 || line.rfind("SAMPLE_RUN ", 0) == 0) {
            if (!has_head_seg || !basalt::model::parse_network_sampling(line, history_cap, sampling)) {
                reject("invalid or unsupported SAMPLE parameters");
            } else {
                keep_sampling = line.rfind("SAMPLE_RUN ", 0) == 0;
                const int64_t head_pos = next_pos.back();
                std::printf("STAGE_SAMPLER %lld\n", (long long) head_pos);
                std::fflush(stdout);
            }
            continue;
        }
        std::istringstream in(line);
        std::string op, data, extra;
        int64_t seg_idx = 0, pos = -1;
        int rows = 1;
        in >> op;
        if (op == "BATCH_PREFILL") {
            int64_t b_rows = 0;
            bool ok_parse = (max_batch_prefill > 0) && bool(in >> seg_idx >> pos >> b_rows) &&
                            seg_idx >= 0 && (size_t) seg_idx < n_seg &&
                            b_rows >= 1 && b_rows <= max_batch_prefill &&
                            pending_rows[(size_t) seg_idx] == 0 &&
                            pos == next_pos[(size_t) seg_idx] && pos <= o.max_context - b_rows;
            pf_tok64.resize(ok_parse ? (size_t) b_rows : 0);
            for (int64_t t = 0; ok_parse && t < b_rows; ++t) {
                int32_t tok = -1;
                ok_parse = bool(in >> tok) && tok >= 0 && tok < n_vocab;
                pf_tok64[(size_t) t] = tok;
            }
            const auto payload = basalt::model::stage_field(in);
            if (!ok_parse || payload.empty()) {
                reject("invalid BATCH_PREFILL arguments");
                continue;
            }
            const auto [seg_lo, seg_hi] = network_segments_[(size_t) seg_idx];
            const bool needs_in = seg_lo > 0;
            const bool emits_token = seg_hi == g.n_layers;
            const size_t n_floats = (size_t) b_rows * batch_D;
            if (!needs_in) {
                if (payload != "-") { reject("batch prefill handoff mismatch"); continue; }
            } else {
                pf_hand_in.resize(n_floats);
                if (!b64_decode_bf16(payload, pf_hand_in.data(), n_floats)) {
                    reject("invalid batch prefill handoff");
                    continue;
                }
                bool finite_ok = true;
                for (size_t i = 0; i < n_floats; ++i)
                    if (!std::isfinite(pf_hand_in[i])) { finite_ok = false; break; }
                if (!finite_ok) { reject("invalid batch prefill handoff values"); continue; }
            }
            std::string e;
            bool ok = true;
            if (!net_pf_active) {
                drain_adapt();
                for (size_t s = 0; ok && s < n_seg; ++s) ok = network_ver(s).wait_commit(e);
                if (ok && !slot_zeroed) { ok = zero_slot(0, e); slot_zeroed = ok; }
                if (ok) {
                    net_pf.emplace(*this, nullptr, nullptr, 0);
                    ok = net_pf->lend(o.prefill_chunk, e, o.prefill_chunk, 0);
                    if (ok && !o.no_pool) { sp.set_cpu_pool(&pool); sp.set_cpu_share(o.prefill_cpu_share); }
                    if (ok && !drive.d.usage.empty()) sp.route_hist_reset();
                    net_pf_active = ok;
                }
            }
            if (ok) {
                sp.set_stage(seg_lo, seg_hi, nullptr);
                sp.set_external_hand_in(needs_in ? pf_hand_in.data() : nullptr);
                if (!emits_token) {
                    pf_hand_out.resize(n_floats);
                    sp.on_chunk = [&](const float* dev_R, int64_t n_r, int64_t, std::string& ce) -> bool {
                        if (cudaMemcpy(pf_hand_out.data(), dev_R, (size_t) n_r * batch_D * sizeof(float),
                                       cudaMemcpyDeviceToHost) != cudaSuccess) {
                            ce = "batch prefill D2H copy failed";
                            return false;
                        }
                        return true;
                    };
                } else if (net_mtp_ready) {
                    sp.on_chunk = [&](const float* dev_R, int64_t n_r, int64_t p0, std::string& ce) -> bool {
                        const int64_t off = p0 - pos;
                        if (mtp_tail_pos == p0 - 1 && !mtp_flush_tail((int32_t) pf_tok64[(size_t) off], ce))
                            return false;
                        if (n_r > 1) {
                            std::vector<int32_t> nxt((size_t) (n_r - 1));
                            for (int64_t t = 0; t < n_r - 1; ++t) nxt[(size_t) t] = (int32_t) pf_tok64[(size_t) (off + t + 1)];
                            if (!mtp.prefill(dev_R, nxt.data(), n_r - 1, p0, ce)) return false;
                        }
                        return mtp_save_tail(dev_R + (size_t) (n_r - 1) * batch_D, p0 + n_r - 1, ce);
                    };
                } else {
                    sp.on_chunk = nullptr;
                }
                ok = sp.run(pf_tok64.data(), b_rows, pos, e);
                sp.on_chunk = nullptr;
                sp.set_external_hand_in(nullptr);
                if (ok && emits_token && net_mtp_ready) {
                    std::vector<int32_t> cand((size_t) b_rows);
                    for (int64_t t = 0; t < b_rows; ++t) cand[(size_t) t] = (int32_t) pf_tok64[(size_t) t];
                    mtp.note_candidates(cand.data(), (int) b_rows);
                }
            }
            if (!ok) {
                poisoned = true;
                if (!e.empty()) basalt::log::error("basalt stage", "batch prefill: %s", e.c_str());
                reject("stage batch prefill failed; restart the process");
                continue;
            }
            if (emits_token) {
                for (int64_t t = 0; t < b_rows; ++t) {
                    (void) basalt::model::network_sample_history(
                        history.data(), history_cap, pos + t, (int32_t) pf_tok64[(size_t) t], 0, hist_stage.data());
                }
            }
            next_pos[(size_t) seg_idx] += b_rows;
            if (!emits_token) {
                b64_encode_bf16(pf_hand_out.data(), n_floats, data);
            } else {
                data = "-";
            }
            if (!basalt::model::stage_payload("STAGE_BATCH_PREFILL", pos, data, b_rows)) return 1;
            std::fflush(stdout);
            continue;
        }
        if (net_pf_active) {
            std::string e;
            if (!finish_net_pf(e)) {
                poisoned = true;
                if (!e.empty()) basalt::log::error("basalt stage", "batch prefill finish: %s", e.c_str());
                reject("stage batch prefill finish failed; restart the process");
                continue;
            }
        }
        if (op == "COMMIT") {
            int keep = 0;
            if (!(in >> seg_idx >> keep) || (in >> extra) || seg_idx < 0 || (size_t) seg_idx >= n_seg ||
                pending_rows[(size_t) seg_idx] <= 0 || keep < 1 || keep > pending_rows[(size_t) seg_idx]) {
                reject("invalid COMMIT segment or keep count");
                continue;
            }
            std::string e;
            auto& active_ver = network_ver((size_t) seg_idx);
            if (!active_ver.commit_external(keep, e)) {
                poisoned = true;
                if (!e.empty()) basalt::log::error("basalt stage", "%s", e.c_str());
                reject("stage commit failed; restart the process");
                continue;
            }
            const bool emits_token = network_segments_[(size_t) seg_idx].second == g.n_layers;
            int n_mtp_drafts = 0;
            if (emits_token) {
                for (int t = 0; t < keep; ++t) {
                    (void) basalt::model::network_sample_history(
                        history.data(), history_cap, pending_pos[(size_t) seg_idx] + t,
                        pending_tokens[(size_t) seg_idx][(size_t) t], 0, hist_stage.data());
                }
                if (net_mtp_ready) {
                    const int v_rows = pending_rows[(size_t) seg_idx];
                    if (v_rows > 1 && mtp_last_drafts > 0 && v_rows - 1 <= mtp_last_drafts) {
                        mtp_cum_adapt.observe(mtp_probs.data(), v_rows - 1, keep - 1);
                    }
                    mtp.set_cum_th(mtp_cum_adapt.th());
                    if (!mtp.draft(v_rows, pending_picks[(size_t) seg_idx].data(), pending_pos[(size_t) seg_idx],
                                   keep - 1, mtp_drafts.data(), e, mtp_probs.data(), &n_mtp_drafts)) {
                        poisoned = true;
                        if (!e.empty()) basalt::log::error("basalt stage", "rear-stage MTP draft: %s", e.c_str());
                        reject("stage MTP draft failed; restart the process");
                        continue;
                    }
                    mtp_last_drafts = n_mtp_drafts;
                }
            }
            next_pos[(size_t) seg_idx] += keep;
            pending_rows[(size_t) seg_idx] = 0;
            std::printf("STAGE_COMMIT %lld", (long long) next_pos[(size_t) seg_idx]);
            if (n_mtp_drafts > 0) {
                std::printf(" DRAFT %d", n_mtp_drafts);
                for (int d = 0; d < n_mtp_drafts; ++d) std::printf(" %d", (int) mtp_drafts[(size_t) d]);
            }
            std::printf("\n");
            std::fflush(stdout);
            if (emits_token) maybe_adapt();
            continue;
        }
        const bool commit_verify = op == "COMMIT_VERIFY";
        const bool commit_step = op == "COMMIT_STEP";
        const bool prefill = op == "PREFILL";
        const bool verify_commit = op == "VERIFY_COMMIT";
        const bool verify = (op == "VERIFY") || verify_commit || commit_verify;
        bool parsed = (op == "STEP" || op == "STEP_SEG" || commit_step || prefill || verify);
        int piggy_keep = 0;
        if (parsed && op != "STEP") parsed = bool(in >> seg_idx);
        if (parsed && (commit_verify || commit_step)) parsed = bool(in >> piggy_keep);
        parsed = parsed && bool(in >> pos);
        if (parsed && (prefill || verify)) parsed = bool(in >> rows) && rows >= 1 && rows <= max_prefill;
        for (int t = 0; parsed && t < rows; ++t)
            parsed = bool(in >> tokens[t]) && tokens[t] >= 0 && tokens[t] < n_vocab;
        const auto payload = basalt::model::stage_field(in);
        if (!parsed || payload.empty() || seg_idx < 0 || (size_t) seg_idx >= n_seg) {
            reject("stage expects a valid segment, the next position and in-range tokens");
            continue;
        }
        const size_t hand_bytes = network_hand_bytes_ * rows;
        const auto [seg_lo, seg_hi] = network_segments_[(size_t) seg_idx];
        const bool needs_in = seg_lo > 0;
        const bool emits_token = seg_hi == g.n_layers;
        if (commit_verify || commit_step) {
            if (emits_token || pending_rows[(size_t) seg_idx] <= 0 ||
                piggy_keep < 1 || piggy_keep > pending_rows[(size_t) seg_idx]) {
                reject("invalid piggybacked COMMIT segment or keep count");
                continue;
            }
            std::string ce;
            if (!network_ver((size_t) seg_idx).commit_external(piggy_keep, ce)) {
                poisoned = true;
                if (!ce.empty()) basalt::log::error("basalt stage", "%s", ce.c_str());
                reject("stage commit failed; restart the process");
                continue;
            }
            next_pos[(size_t) seg_idx] += piggy_keep;
            pending_rows[(size_t) seg_idx] = 0;
        }
        if (pending_rows[(size_t) seg_idx] != 0 ||
            pos != next_pos[(size_t) seg_idx] || pos > o.max_context - rows) {
            reject("stage expects a valid segment, the next position and in-range tokens");
            continue;
        }
        if (verify_commit && !emits_token) {
            reject("VERIFY_COMMIT requires the final stage");
            continue;
        }
        auto* raw_in = reinterpret_cast<uint8_t*>(network_hand_in_host_);
        if (!needs_in) {
            if (payload != "-") {
                reject("handoff byte count mismatch");
                continue;
            }
        } else if (payload.rfind("b:", 0) == 0) {
            const size_t n_floats = hand_bytes / sizeof(float);
            bool valid = b64_decode_bf16(payload, network_hand_in_host_, n_floats);
            for (size_t i = 0; valid && i < n_floats; ++i)
                valid = std::isfinite(network_hand_in_host_[i]);
            if (!valid) { reject("invalid handoff values"); continue; }
        } else {
            if (payload.size() != hand_bytes * 2) {
                reject("handoff byte count mismatch");
                continue;
            }
            auto digit = [](char c) -> int { return c >= '0' && c <= '9' ? c - '0' :
                                                   c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
            bool valid = true;
            for (size_t i = 0; i < hand_bytes; ++i) {
                const int a = digit(payload[2*i]), b = digit(payload[2*i+1]);
                if (a < 0 || b < 0) { valid = false; break; }
                raw_in[i] = (uint8_t) ((a << 4) | b);
            }
            for (size_t i = 0; valid && i < hand_bytes / sizeof(float); ++i)
                valid = std::isfinite(network_hand_in_host_[i]);
            if (!valid) { reject("invalid handoff values"); continue; }
        }
        std::string e;
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        auto& active_ver = network_ver((size_t) seg_idx);
        active_ver.set_sampling(prefill ? default_sampling() : sampling);
        if (emits_token && !prefill && !sampling.greedy &&
            basalt::kernels::sampler_list_len(sampling.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
            !active_ver.reserve_wide_sampler(e)) {
            reject("wide sampler allocation failed");
            continue;
        }
        int hn = 0;
        if (emits_token && !verify) {
            for (int t = 0; t < rows; ++t)
                hn = basalt::model::network_sample_history(history.data(), history_cap, pos + t, tokens[t],
                                            prefill ? 0 : sampling.penalty_last_n, hist_stage.data());
        } else if (emits_token && verify && sampling.penalty_last_n > 0) {
            const int64_t avail = std::min<int64_t>(pos, std::min<int64_t>(sampling.penalty_last_n, history_cap));
            for (int64_t i = 0; i < avail; ++i)
                hist_stage[(size_t) i] = history[(size_t) ((pos - avail + i) % history_cap)];
            hn = (int) avail;
        }
        if (hn > 0) {
            const basalt::core::OnDevice on_h(hist_dev);
            if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) hn * sizeof(int32_t),
                                          cudaMemcpyHostToDevice) != cudaSuccess) {
                poisoned = true;
                reject("sampler penalty history staging failed; restart the process");
                continue;
            }
        }
        active_ver.set_history(hn > 0 ? d_hist : nullptr, hn);
        drive.d.plan = active_ver.plan_sink();
        if (!placement_flush(e)) { poisoned = true; reject("placement synchronization failed"); continue; }
        settle_adapt_before_run();
        bool run_ok = (!slot_zeroed && !zero_slot(0, e)) ? false : true;
        if (run_ok) {
            if (verify) {
                run_ok = active_ver.run_external_uncommitted(rows, tokens.data(), pos, win_pool_fn, win_pool_user,
                                                             emits_token ? picks.data() : nullptr, e);
            } else {
                run_ok = active_ver.run_external(rows, tokens.data(), pos, win_pool_fn, win_pool_user,
                                                 emits_token ? picks.data() : nullptr, e);
            }
        }
        bool picks_ok = true;
        if (emits_token && !prefill) {
            const int check_n = verify ? rows : 1;
            for (int t = 0; t < check_n; ++t) {
                if (picks[t] < 0 || picks[t] >= n_vocab) { picks_ok = false; break; }
            }
        }
        if (!run_ok || drive.d.failed || !picks_ok) {
            poisoned = true;
            if (!e.empty()) basalt::log::error("basalt stage", "%s", e.c_str());
            reject("stage execution failed; restart the process");
            continue;
        }
        slot_zeroed = true;
        int vc_keep = 0;
        int n_step_drafts = 0;
        bool run_adapt_after = false;
        if (verify_commit) {
            int acc = 0;
            while (acc < rows - 1 && tokens[acc + 1] == picks[acc]) ++acc;
            vc_keep = acc + 1;
            if (!active_ver.commit_external(vc_keep, e)) {
                poisoned = true;
                if (!e.empty()) basalt::log::error("basalt stage", "verify_commit: %s", e.c_str());
                reject("stage verify_commit failed; restart the process");
                continue;
            }
            for (int t = 0; t < vc_keep; ++t) {
                (void) basalt::model::network_sample_history(
                    history.data(), history_cap, pos + t, tokens[t], 0, hist_stage.data());
            }
            if (net_mtp_ready) {
                bool mtp_ok = true;
                if (mtp_tail_pos == pos - 1) mtp_ok = mtp_flush_tail(tokens[0], e);
                mtp_tail_pos = -1;
                if (mtp_ok) {
                    if (rows > 1 && mtp_last_drafts > 0 && rows - 1 <= mtp_last_drafts) {
                        mtp_cum_adapt.observe(mtp_probs.data(), rows - 1, acc);
                    }
                    mtp.set_cum_th(mtp_cum_adapt.th());
                    mtp_ok = mtp.draft(rows, picks.data(), pos, acc, mtp_drafts.data(), e, mtp_probs.data(), &n_step_drafts);
                    mtp_last_drafts = n_step_drafts;
                }
                if (!mtp_ok) {
                    poisoned = true;
                    if (!e.empty()) basalt::log::error("basalt stage", "rear-stage MTP draft: %s", e.c_str());
                    reject("stage MTP draft failed; restart the process");
                    continue;
                }
            }
            next_pos[(size_t) seg_idx] += vc_keep;
            run_adapt_after = true;
        } else if (verify) {
            pending_rows[(size_t) seg_idx] = rows;
            pending_pos[(size_t) seg_idx] = pos;
            for (int t = 0; t < rows; ++t) {
                pending_tokens[(size_t) seg_idx][(size_t) t] = tokens[t];
                if (emits_token) pending_picks[(size_t) seg_idx][(size_t) t] = picks[t];
            }
            if (emits_token && net_mtp_ready) {
                if (mtp_tail_pos == pos - 1 && !mtp_flush_tail(tokens[0], e)) {
                    poisoned = true;
                    basalt::log::error("basalt stage", "rear-stage MTP tail flush: %s", e.c_str());
                    reject("stage MTP tail flush failed; restart the process");
                    continue;
                }
                mtp_tail_pos = -1;
            }
            if (!emits_token) run_adapt_after = true;
        } else {
            next_pos[(size_t) seg_idx] += rows;
            if (!prefill) run_adapt_after = true;
        }
        if (emits_token && net_mtp_ready && !verify) {
            bool mtp_ok = true;
            if (mtp_tail_pos == pos - 1) mtp_ok = mtp_flush_tail(tokens[0], e);
            if (prefill) {
                if (mtp_ok && rows > 1) mtp_ok = mtp.prefill(active_ver.final_R_all(), tokens.data() + 1, rows - 1, pos, e);
                if (mtp_ok) mtp_ok = mtp_save_tail(active_ver.final_R_all() + (size_t) (rows - 1) * batch_D, pos + rows - 1, e);
                if (mtp_ok) mtp.note_candidates(tokens.data(), rows);
            } else {
                mtp_tail_pos = -1;
                if (mtp_ok) {
                    mtp.set_cum_th(mtp_cum_adapt.th());
                    mtp_ok = mtp.draft(1, picks.data(), pos, 0, mtp_drafts.data(), e, mtp_probs.data(), &n_step_drafts);
                    mtp_last_drafts = n_step_drafts;
                }
            }
            if (!mtp_ok) {
                poisoned = true;
                if (!e.empty()) basalt::log::error("basalt stage", "rear-stage MTP: %s", e.c_str());
                reject("stage MTP execution failed; restart the process");
                continue;
            }
        }
        if (emits_token && !prefill && !keep_sampling) sampling = default_sampling();
        if (!emits_token) {
            b64_encode_bf16(network_hand_out_host_, hand_bytes / sizeof(float), data);
        } else {
            data = "-";
        }
        if (verify_commit) {
            std::printf("STAGE_VERIFY_COMMIT %lld %d %d", (long long) pos, rows, vc_keep);
            for (int t = 0; t < rows; ++t) std::printf(" %d", (int) picks[t]);
            if (n_step_drafts > 0) {
                std::printf(" DRAFT %d", n_step_drafts);
                for (int d = 0; d < n_step_drafts; ++d) std::printf(" %d", (int) mtp_drafts[(size_t) d]);
            }
            std::printf("\n");
        } else if (verify) {
            if (!emits_token) {
                if (!basalt::model::stage_payload("STAGE_VERIFY", pos, data, rows)) return 1;
            } else {
                std::printf("STAGE_VERIFY_TOKENS %lld %d", (long long) pos, rows);
                for (int t = 0; t < rows; ++t) std::printf(" %d", (int) picks[t]);
                std::printf("\n");
            }
        } else if (prefill) {
            if (!basalt::model::stage_payload("STAGE_PREFILL", pos, data, rows)) return 1;
        } else if (!emits_token) {
            if (!basalt::model::stage_payload("STAGE_HAND", pos, data)) return 1;
        } else {
            std::printf("STAGE_TOKEN %lld %d", (long long) pos, (int) picks[0]);
            if (n_step_drafts > 0) {
                std::printf(" DRAFT %d", n_step_drafts);
                for (int d = 0; d < n_step_drafts; ++d) std::printf(" %d", (int) mtp_drafts[(size_t) d]);
            }
            std::printf("\n");
        }
        if (activity_on && std::chrono::steady_clock::now() - last_activity >= std::chrono::milliseconds(500))
            report_activity();
        std::fflush(stdout);
        if (run_adapt_after || (placement.policy_active && !placement.pending.empty())) maybe_adapt();
    }
    return 0;
}

int Engine::serve() {
    if (network_stage_ != 0) return network_stage_loop();
    const int n = std::max(o.batch, 1);
    slot_shared.set_slots(n);
    basalt::model::Started started;
    started.model = std::make_unique<ServedModel>(n_vocab, g.n_embd, g.n_layers);
    for (int b = 0; b < n; ++b) started.sessions.push_back(std::make_unique<Session>(*this, b));
    const basalt::model::ModelAdapter* adapter = basalt::model::find_adapter("qwen4exp");
    if (adapter == nullptr) {
        basalt::log::error("basalt serve", "the qwen4exp adapter is not registered");
        return 1;
    }
    if (o.diag_batch_check) {   // the diag drives batch windows over a post-window commit: it never wedges, and it
        warm_dflash2_commit();  // keeps its own memory layout - only the commit kernels' warm runs ahead of it
        return batch_check(started);
    }
    warm_solo_graphs();
    warm_batch_graphs();
    warm_dflash2_commit();
    warm_prompt_path(static_cast<Session&>(*started.sessions[0]));
    if (o.diag_batch_check) {   // after the warm-up serving runs, so the check meets the engine as a request does
        init_repro_kv_budget();
        const int rc = batch_check(started);
        at_exit();
        return rc;
    }
    loan_return_ready_ = true;
    const int code = basalt::program::serve::run_session(o, model_file, *adapter, started);
    at_exit();
    return code;
}

// --diag-batch-check: the shared batch check over the slots' sessions (model/batch_check.hpp) in place of serving (after the same warm-up)
int Engine::batch_check(basalt::model::Started& started) {
    if (started.sessions.size() < 2) {
        basalt::log::error("basalt batch", "the batch check needs --max-running 2 or more slots");
        return 1;
    }
    std::vector<basalt::model::ModelSession*> ss;
    for (const auto& s : started.sessions) ss.push_back(s.get());
    const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
    basalt::model::BatchCheck bc;
    basalt::model::Result r = basalt::model::check_batch(ss.data(), (int) ss.size(), prompt, (int) std::max<int64_t>(o.max_new, 4), n_vocab, bc);
    if (std::string ce; r.ok() && !commit_settle(ce)) r = {basalt::model::Status::Error, ce};
    std::printf("%s", bc.report.c_str());
    std::fflush(stdout);
    basalt::log::info("basalt batch", "%s", bc.report.c_str());
    if (!r.ok()) {
        basalt::log::error("basalt batch", "%s", r.message.c_str());
        return 1;
    }
    std::printf("%s", bc.summary().c_str());
    return bc.failed() ? 1 : 0;
}

}  // namespace basalt::models::qwen4exp::serve
