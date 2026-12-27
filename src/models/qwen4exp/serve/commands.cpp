// src/models/qwen4exp/serve/commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

namespace basalt::models::qwen4exp::serve {

int64_t Engine::gpu_slots() const {
    int64_t n = xcache.slots();
    for (const auto& st : stages) n += st->cache.slots();
    if (peer.valid()) n += peer.cache().slots();
    for (const auto& xpe : xpeers)
        if (xpe->valid()) n += xpe->cache().slots();
    return n;
}

// the experts each card holds: the main card's cache, each layer split stage's, each tier card's
std::vector<basalt::model::ModelSession::CardExperts> Engine::cards_experts() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<basalt::model::ModelSession::CardExperts> out{{dev, (int64_t) xcache.slots(), (uint64_t) xcache.mapped_bytes()}};
    for (const auto& st : stages) out.push_back({st->dev, (int64_t) st->cache.slots(), (uint64_t) st->cache.mapped_bytes()});
    if (peer.valid()) out.push_back({peer.device(), (int64_t) peer.cache().slots(), (uint64_t) peer.cache().mapped_bytes()});
    for (const auto& xpe : xpeers)
        if (xpe->valid()) out.push_back({xpe->device(), (int64_t) xpe->cache().slots(), (uint64_t) xpe->cache().mapped_bytes()});
    return out;
}

basalt::program::serve::LookupCounts Engine::lookup_counts() {
    const basalt::core::ExpertDispatch& d = drive.d;   // DONE's counts (done_counts)
    return {d.cache_hits, d.cache_hits + d.cache_admitted + d.cache_refused, d.offload_entries, src.file_reads()};
}

// an expert's home as the start's tier report (report_expert_tiers) counts it: a card's cache, the peer tier, RAM, the file
bool Engine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    if (!expert_activity(pair_home, lookups)) return false;
    total = (int64_t) pair_home.size();
    basalt::core::expert_map_build(pair_home, lookups, homes, routed);
    return true;
}

bool Engine::expert_activity(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups) {
    if (g.n_expert <= 0) return false;
    basalt::core::ExpertMapTally& m = drive.d.map;
    if (!m.is_open()) m.open((int) g.n_layers, (int) g.n_expert);
    const int64_t total = m.total();
    const bool ram_ok = srcp == &src && src.complement_ready(), arena = srcp != &src;
    pair_home.resize((size_t) total);
    for (int l = 0; l < (int) g.n_layers; ++l)
        for (int e = 0; e < (int) g.n_expert; ++e) {
            const int64_t p = (int64_t) l * g.n_expert + e;
            bool on_gpu = (size_t) p < host_res.size() && host_res[(size_t) p] >= 0;
            if (host_res.empty()) for (const auto& st : stages) on_gpu = on_gpu || st->cache.slot_of(l, e) >= 0;
            bool on_peer = peer.valid() && peer.has(l, e);
            for (const auto& xpe : xpeers) on_peer = on_peer || (xpe->valid() && xpe->has(l, e));
            pair_home[(size_t) p] = (uint8_t) (on_gpu ? basalt::core::ExpertHome::Vram : on_peer ? basalt::core::ExpertHome::Peer
                                               : arena || (ram_ok && src.has_resident(l, e)) ? basalt::core::ExpertHome::Ram
                                                                                             : basalt::core::ExpertHome::File);
        }
    m.take(lookups);
    // the zero-doorbell windows plan on the device and never show the host their routing: their counts come from the
    // plan kernels' tally, the lookups since the last map added to the host's own
    if (basalt::core::route_tally_read(total, tally_now_)) {
        if (tally_prev_.size() == tally_now_.size()) {
            for (size_t p = 0; p < tally_now_.size() && p < lookups.size(); ++p)
                lookups[p] += tally_now_[p] - tally_prev_[p];   // wraps as the counts do
        }
        tally_prev_.swap(tally_now_);
    }
    return true;
}


// The scheduler invokes placement_control only at command boundaries, after outstanding
// copies and prompt loans have landed. host_res is also held by captured graphs: never resize it.
bool Engine::placement_supported() const {
    return g.n_expert > 0 && srcp == &src && d_res && !host_res.empty() && xcache.valid() &&
           !o.diag_fixed_experts && !o.no_pool;
}

std::string Engine::placement_control(const std::string& command) {
    if (!placement_supported()) return "no mutable expert cache";
    Placement::Request r;
    std::string reason = r.parse(command, (int)g.n_layers, (int)g.n_expert);
    if (!reason.empty()) return reason;
    const int layer = r.layer;
    if (r.op == "SET" && network_stage_ && std::none_of(network_segments_.begin(), network_segments_.end(),
        [layer](const auto& s) { return layer >= s.first && layer < s.second; })) return "layer belongs to another stage";
    ba_join();
    if (!kv_drain(reason)) return reason;
    if (r.op == "SYNC") {
        if (placement.policy_active && !placement_flush(reason)) return reason;
        return {};
    }
    if (adapt_fast && !xq_drain()) return "an adaptive transfer failed";
    apply_pending(true);
    ahead_ready_ = false;
    if (!src.enable_homes()) return "expert backing store unavailable";
    if (!placement.active) placement.open((int)g.n_layers, (int)g.n_expert);
    if (placement.policy_active && !placement_flush(reason)) return reason;
    if (r.op == "POLICY") {
        if (r.policy_auto) {
            placement.reset_policy();
            drive.d.route_priority = nullptr;
            drive.d.route_observer = nullptr;
            drive.d.route_user = nullptr;
            batch_adapt = adapt_fast && !drive.d.usage.empty();
            ahead_ready_ = false;
            return {};
        }
        placement.configure(r);
        drive.d.route_priority = placement.priority.data();
        batch_adapt = false;
        drive.d.route_user = this;
        drive.d.route_observer = [](void* ctx, int l, const int32_t* ids, int rows, int k) {
            static_cast<Engine*>(ctx)->placement_routes(l, ids, rows, k);
        };
        return {};
    }
    r.caps.token = placement.layers[layer].token;
    const auto result = placement_apply(layer, r.pattern, r.caps, false);
    if (result.empty()) {
        for (int i = 0; i < g.n_expert; ++i)
            placement.pinned[(size_t)layer*g.n_expert+i] = r.mask[i] == '1';
    }
    return result;
}

std::string Engine::placement_apply(int layer, const std::string& pattern, Placement::Layer caps, bool automatic) {
    const int width = (int) g.n_expert;
    const size_t base = (size_t) layer * width;
    const int st = multi_gpu ? stage_of(layer) : 0;
    auto& cache = st ? stages[st-1]->cache : xcache;
    const basalt::core::OnDevice device(st ? stages[st-1]->dev : home_dev());
    const auto& layout = basalt::kernels::cpu::expert_layout();
    const auto bytes = [&](int e) { return layout.blob_size(layer, e); };
    std::vector<int> incoming, outgoing, cpu;
    std::vector<int32_t> slots(host_res.begin() + base, host_res.begin() + base + width);
    int counts[4] = {};
    for (int e = 0; e < width; ++e) {
        const int target = pattern[e] - '0';
        ++counts[target];
        bool other = peer.valid() && peer.has(layer, e);
        for (auto& pe : xpeers) other |= pe->valid() && pe->has(layer, e);
        if (other && slots[e] < 0 && target != 3) return "peer-owned expert is on another device";
        if (target == 3 && (!other || slots[e] >= 0)) return "invalid peer home";
        if (slots[e] < 0 && target == 0) incoming.push_back(e);
        if (slots[e] >= 0 && target != 0) outgoing.push_back(e);
        if (target == 1 && !src.has_resident(layer, e)) cpu.push_back(e);
    }
    if ((caps.gpu >= 0 && counts[0] + counts[3] > caps.gpu) || (caps.ram >= 0 && counts[1] > caps.ram) ||
        (caps.file >= 0 && counts[2] > caps.file)) return "layer slot limit exceeded";
    std::vector<int32_t> free;
    if (!incoming.empty()) {
        std::vector<bool> occupied((size_t) cache.slots());
        for (size_t i = 0; i < host_res.size(); ++i) {
            const int32_t slot = host_res[i];
            if (slot < 0 || (multi_gpu && stage_of(i / width) != st)) continue;
            if (slot >= cache.slots()) return "stale GPU slot";
            occupied[slot] = true;
        }
        for (int e : outgoing) occupied[slots[e]] = false;
        for (int32_t i = 0; i < cache.slots(); ++i) if (!occupied[i]) free.push_back(i);
        if (free.size() < incoming.size())
            return "VRAM_SHORT " + std::to_string(incoming.size() - free.size());
        std::sort(incoming.begin(), incoming.end(), [&](int a, int b){ return bytes(a) > bytes(b); });
        for (int e : incoming) {
            auto found = std::find_if(free.begin(), free.end(), [&](int32_t slot) {
                return (uint64_t)(cache.bytes_of(slot + 1) - cache.bytes_of(slot)) >= bytes(e);
            });
            if (found == free.end()) return "no compatible VRAM slot";
            slots[e] = *found;
            *found = free.back();
            free.pop_back();
        }
    }
    for (int e : outgoing) slots[e] = basalt::core::kNotResident;

    std::string error;
    std::vector<std::pair<int32_t,int32_t>> need;
    std::vector<std::pair<int,uint64_t>> reserved;
    std::vector<uint8_t*> dest;
    for (int e : cpu) {
        uint64_t off = 0;
        auto ptr = src.spare_take(layer, off, e);
        dest.push_back(ptr);
        if (ptr) reserved.emplace_back(e, off);
        else need.emplace_back(layer, e);
    }
    auto abort_homes = [&]() {
        for (auto [e, off] : reserved) src.spare_return(layer, off);
        src.homes_abort();
    };
    std::vector<uint8_t*> fresh;
    if (!need.empty() && !src.homes_take(need, error, fresh)) { abort_homes(); return error; }
    size_t j = 0;
    for (auto& p : dest) if (!p) p = fresh[j++];
    for (size_t i = 0; i < cpu.size(); ++i) {
        const int e = cpu[i], old = host_res[base+e];
        const bool ok = old >= 0 ? cudaMemcpy(dest[i], cache.device_slot(old), bytes(e), cudaMemcpyDeviceToHost) == cudaSuccess
                                 : src.copy_blob(layer, e, dest[i]);
        if (!ok) { abort_homes(); return "failed to materialize RAM expert"; }
    }
    // Every original is backed by the immutable model. Invalidate the owners first so a
    // failed copy can never leave a graph reading another expert's weights.
    for (int e : outgoing) host_res[base+e] = basalt::core::kNotResident;
    for (int e : incoming) {
        const uint8_t* b = src.blob(layer, e);
        if (!b || !cache.fill_slot_blocking(slots[e], b, error, (int64_t) bytes(e))) {
            abort_homes();
            res_upload();
            return error.empty() ? "failed to upload expert" : error;
        }
    }
    for (auto [e, off] : reserved) src.spare_land(layer, e, off);
    if (!need.empty()) src.homes_commit();
    std::copy(slots.begin(), slots.end(), host_res.begin() + base);
    for (int e = 0; e < width; ++e) {
        if (pattern[e] == '2' && src.has_resident(layer,e)) src.spare_release(layer,e);
        if (!automatic || pattern[e] == '0') placement.history[base+e].clear();
    }
    // Keep existing backup copies for the prompt path's loan slots.
    for (int e : incoming) if (src.has_resident(layer, e)) src.spare_release(layer, e);
    src.homes_reclaim();
    placement.layers[layer] = caps;
    if (!automatic) res_upload();
    return {};
}

void Engine::placement_routes(int layer, const int32_t* ids, int rows, int k) {
    std::fill(placement.priority.begin(), placement.priority.end(), 0);
    if (layer < 0 || layer >= g.n_layers) return;
    auto& state = placement.layers[layer];
    const size_t base = (size_t) layer * g.n_expert;
    for (int r = 0; r < rows; ++r) {
        const auto token = ++state.token;
        for (int j = 0; j < k; ++j) {
            const int e = ids[r*k+j];
            if (e < 0 || e >= g.n_expert) continue;
            placement.last[base+e] = token;
            if (host_res[base+e] >= 0 || state.limited() || !src.has_resident(layer, e) ||
                !placement.admit(base+e, token)) continue;
            placement.priority[e] = placement.cpu_first ? 1 : 2;
            placement.pending.emplace_back(layer, e);
        }
    }
}

bool Engine::placement_flush(std::string& error, bool after_stage) {
    if (placement.pending.empty()) return true;
    // run_external has retired all reads of the stage's experts. Commits touch
    // only the sequence state. The ordinary control path also has to drain KV,
    // prompt loans and other schedulers before it may change the cache.
    if (!after_stage && !kv_drain(error)) return false;
    const int width = (int) g.n_expert;
    if (network_stage_ && !multi_gpu && !peer.valid() && xpeers.empty() &&
        pending.empty() && xq_stage == 0 && src.complement_ready() &&
        std::count_if(host_res.begin(), host_res.end(), [](int32_t slot) { return slot >= 0; }) == xcache.slots() &&
        std::all_of(placement.pending.begin(), placement.pending.end(), [&](const auto& p) {
            return !placement.layers[p.first].limited() && src.has_resident(p.first, p.second);
        }) &&
        stage_exchanges(width, host_res, placement.last, placement.pinned, placement.pending, ranked_swaps_) &&
        (int64_t) ranked_swaps_.size() <= src.spares_free()) {
        const size_t planned = ranked_swaps_.size();
        if (planned) {
            if (!queue_swaps(ranked_swaps_)) { error = "stage expert transfer failed"; return false; }
            apply_pending(true);
            if (!pending.empty()) { error = "stage expert transfer incomplete"; return false; }
            // apply_pending releases only the RAM homes replaced by a new
            // eviction. A prompt loan slot needs its existing backup in RAM.
            for (const auto& swap : ranked_swaps_)
                placement.history[(size_t) swap.layer * width + swap.in].clear();
            src.homes_reclaim();
        }
        // A mismatched slot size or a shortage of spares can leave requests
        // unserved. Retry those through the normal allocation/placement logic.
        if (ranked_swaps_.size() == planned) {
            placement.pending.clear();
            return true;
        }
    }
    bool changed = false;
    for (auto [l,e] : placement.pending) {
        const size_t base = (size_t) l * width;
        if (host_res[base+e] >= 0 || !src.has_resident(l,e)) continue;
        const auto& caps = placement.layers[l];
        int victim = -1, n = 0;
        std::string next(width, '2');
        for (int i = 0; i < width; ++i) {
            if (host_res[base+i] >= 0) {
                next[i] = '0'; ++n;
                if (!placement.pinned[base+i] && placement.last[base+i] < placement.last[base+e] &&
                    (victim < 0 || placement.last[base+i] < placement.last[base+victim])) victim = i;
            } else if ((peer.valid() && peer.has(l,i)) || std::any_of(xpeers.begin(), xpeers.end(),
                       [l,i](const auto& pe) { return pe->valid() && pe->has(l,i); })) next[i] = '3';
            else if (src.has_resident(l,i)) next[i] = '1';
        }
        next[e] = '0';
        std::string failure = "layer full";
        if (caps.gpu < 0 || n < caps.gpu) failure = placement_apply(l, next, caps, true);
        if (!failure.empty() && victim >= 0) {
            next[victim] = '1';
            failure = placement_apply(l, next, caps, true);
        }
        if (failure.empty()) changed = true;
    }
    placement.pending.clear();
    if (changed) res_upload();
    return true;
}

basalt::model::Result Engine::probe_env(basalt::program::ProbeEnv& penv) {
    ba_join();
    penv.pool = &pool;
    penv.ram_blob = [this](int64_t l, int64_t e) { return srcp->resident_blob(l, e); };
    if (const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout(); lay.native) penv.fmt = lay.fmt;
    penv.peer_device = peer.valid() ? peer.device() : -1;
    penv.peer_path = basalt::models::qwen4exp::make_probe_peer_path();
    penv.n_layers = g.n_layers;
    penv.n_expert = g.n_expert;
    return {};
}

bool Engine::sleep_cache(bool down, int64_t& slots_now, std::string& verr) {
    // Every peer card's tier goes too.  SLEEP then drops the RAM copy's registration with the driver (a process
    // checkpoint would map the copy into every context again on restore), once every card is idle: nothing queued
    // may still read the copy, and an error a card holds fails the SLEEP here instead of the WAKE after it.  WAKE
    // registers the copy again while all caches refill from the ranges already back.  A tier or a registration
    // that cannot come back fails WAKE: the server then starts the engine again.
    if (!finish_loan_return(true, verr)) return false;
    std::string reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    std::vector<basalt::core::PeerExperts*> all_peers;
    if (peer.valid()) all_peers.push_back(&peer);
    for (auto& xpe : xpeers)
        if (xpe && xpe->valid()) all_peers.push_back(xpe.get());
    std::vector<uint8_t> peer_ok(all_peers.size(), 1);
    std::vector<std::string> perrs(all_peers.size());
    for (size_t i = 0; i < all_peers.size(); ++i)
        peer_ok[i] = (uint8_t) (down ? all_peers[i]->sleep(perrs[i]) : all_peers[i]->wake(perrs[i], ready));
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply);
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        basalt::log::info("basalt serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (down && verr.empty() && cards_idle("SLEEP", verr) && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            basalt::log::info("basalt serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            basalt::log::info("basalt serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    bool any_peer_fail = false;
    for (size_t i = 0; i < all_peers.size(); ++i) {
        if (!down && peer_ok[i] && !all_peers[i]->wake_wait(perrs[i])) peer_ok[i] = 0;
        if (!peer_ok[i]) {
            any_peer_fail = true;
            if (!down) {
                if (verr.empty()) verr = "WAKE: the peer card's tier could not come back (" + perrs[i] + ")";
            } else {
                basalt::log::warn("basalt serve", "SLEEP: the peer tier on CUDA%d stays as it is (%s)",
                                  all_peers[i]->device(), perrs[i].c_str());
            }
        }
    }
    if (!all_peers.empty() && !any_peer_fail) {
        basalt::log::info("basalt serve", "%s: the peer tier%s %s; %.0f ms with the main cache",
                          (down ? "SLEEP" : "WAKE"), all_peers.size() > 1 ? "s" : "",
                          down ? "gave VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    vram_line_ = reply;
    slots_now = gpu_slots();
    return verr.empty();
}

bool Engine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e) {
    const bool ok = vram_command(mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(mib), e, false, &vram_line_);
    slots_now = gpu_slots();
    return ok;
}

Engine::~Engine() {
    if (loan_return_.worker.joinable()) loan_return_.worker.join();
    ba_join();
    {
        const basalt::core::OnDevice on0(0);
        if (adapt_stream != nullptr) (void) cudaStreamSynchronize(adapt_stream);
        free_vram_hints();
        (void) cudaDeviceSynchronize();
        for (cudaEvent_t event : loan_return_.events) cudaEventDestroy(event);
        if (loan_return_.stream != nullptr) cudaStreamDestroy(loan_return_.stream);
        if (adapt_ev != nullptr) { cudaEventDestroy(adapt_ev); adapt_ev = nullptr; }
        if (p2p_ev != nullptr) { cudaEventDestroy(p2p_ev); p2p_ev = nullptr; }
        if (adapt_stream != nullptr) { cudaStreamDestroy(adapt_stream); adapt_stream = nullptr; }
        if (xq_pin != nullptr) { cudaFreeHost(xq_pin); xq_pin = nullptr; }
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        (void) cudaDeviceSynchronize();
    }
    if (rows_host_ != nullptr) cudaFreeHost(rows_host_);   // after the streams: the copy into it is synchronous, but no stream may still read it
    for (PfPart& p : pf_parts) {   // a read beside the decoding slots that ended with its own memory still held
        if (p.own == nullptr) continue;
        const basalt::core::OnDevice on(p.dev);
        (void) cudaDeviceSynchronize();
        cudaFree(p.own);
        p.own = nullptr;
        p.own_bytes = 0;
    }
    for (float* hh : hand_hosts)
        if (hh != nullptr) cudaFreeHost(hh);
    hand_hosts.clear();
    if (hb_host != nullptr) { cudaFreeHost(hb_host); hb_host = nullptr; }
    if (d_hist != nullptr) {
        const basalt::core::OnDevice on_h(hist_dev >= 0 ? hist_dev : 0);
        cudaFree(d_hist);
        d_hist = nullptr;
        if (d_hist_b != nullptr) cudaFree(d_hist_b);
        d_hist_b = nullptr;
    }
    for (auto& [d, p] : fixed_res_d) {
        if (p == nullptr) continue;
        const basalt::core::OnDevice on(d);
        cudaFree(p);
    }
    fixed_res_d.clear();
}

void Engine::at_exit() {
    std::string e;
    (void) finish_loan_return(true, e);
    ba_join();
    apply_pending(true);
    (void) xq_drain();
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) basalt::log::info("basalt serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
}

// what the server's Monitor tab shows (the server skips unknown lines until READY): the engine's own INFO words
std::string Engine::info_words() {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
    const int64_t slots_primary = (int64_t) xcache.slots();
    const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
    const int64_t slots_all = gpu_slots();
    int64_t mib_all = mib_primary;
    for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
    char line[1200];
    std::snprintf(line, sizeof line,
                  "kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                  "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                  "vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                  "conversation_cache_mib=%lld conversation_cache_slots=%d "
                  "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d tail_role_token=%lld vram_elastic=%d "
                  "ram_experts_mib=%lld ",
                  o.kv.c_str(),
                  (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                  (long long) slots_all, (long long) mib_all,
                  (long long) slots_primary, (long long) mib_primary,
                  o.spec,
                  (long long) (free_b >> 20), cvec_summary.c_str(),
                  (long long) ((o.mmap_experts ? src.resident_bytes() : basalt::kernels::cpu::expert_layout().total) >> 20),
                  pool.workers(), o.pcie_frac,
                  (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                  (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.tail_role_token,
                  o.vram_elastic && xcache.segmented() ? 1 : 0,
                  // the experts held in RAM: the pinned copy, or the arena of all of them; none when the file's pages are read
                  (long long) ((srcp == &src ? (src.complement_ready() ? src.resident_bytes() : 0)
                                             : basalt::kernels::cpu::expert_layout().total) >> 20));
    return line + kv_room_info;
}

// The engine's start: what loaded stays where it is; the verifier, the prompt path, the tiers and the slots' sessions are made
// here, and the shared server takes over (it says READY once the sessions are prepared).
int Engine::init() {
    (void) home_dev();   // capture CUDA0 here, on the engine's own thread, before a stage's OnDevice can make the first call
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_tiers()) return code;
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    return init_slots();   // (it reads what the tiers and the windows set: the adaptive tier, the window width)
}

int run(Context& context) {
    Engine engine(context);
    if (const int code = engine.init()) return code;
    return engine.serve();
}

}  // namespace basalt::models::qwen4exp::serve
