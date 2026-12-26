// src/program/serve/commands.cpp - scheduling and protocol command dispatch.
#include "state.hpp"
#include <sstream>
#include "basalt/core/expert_map.hpp"
#include "sleep_order.hpp"
#include "trace_reply.hpp"
#include "../cli/tokens.hpp"

namespace basalt::program::serve {

namespace {
// the busy clock runs while a request or a batch window does
struct BusyClock {
    double& total;
    bool& on;
    Clock::time_point t0;
    BusyClock(double& total_, bool& on_, Clock::time_point& from) : total(total_), on(on_), t0(Clock::now()) {
        from = t0;
        on = true;
    }
    ~BusyClock() {
        total += std::chrono::duration<double>(Clock::now() - t0).count();
        on = false;
    }
};

// arms the stall watchdog over a request, batch window, or heavy idle GPU/disk command
struct BusyScope {
    bool prev;
    explicit BusyScope(const char* where = "request") : prev(basalt::core::progress().busy.load()) {
        basalt::core::progress_beat();
        basalt::core::progress_at(where);
        basalt::core::progress().busy.store(true);
    }
    ~BusyScope() {
        basalt::core::progress().busy.store(prev);
        if (!prev) basalt::core::progress_at("idle");
    }
};

// if a rejected SGEN/BGEN line carried a GENT `@<seq>` token handle, drop it so gent_ids never leaks
void drop_gent_ref(Runtime& rt, const char* tail) {
    if (tail == nullptr) return;
    const char* at = std::strrchr(tail, '@');
    if (at == nullptr) return;
    char* end = nullptr;
    const unsigned long long seq = std::strtoull(at + 1, &end, 10);
    if (end == at + 1) return;
    std::lock_guard<std::mutex> lk(rt.gent_mu);
    rt.gent_ids.erase((uint64_t) seq);
}
}  // namespace

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L) {
    std::vector<ImgKey> v;
    for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
    return v;
}

bool Runtime::batch_on() { for (const BSlot& b : bs) if (b.active) return true; return false; }

void Runtime::gaps_flush() {
    trace_reply(false);   // a TRACE whose dump ended between the windows is answered here
    for (const std::string& l : gaps.take_lines()) basalt::log::raw_text(l);
    const Clock::time_point now = Clock::now();
    if (stats.on && gaps.xgap_due(now)) {
        std::fputs(gaps.xgap_line(now, gap_start, decode_busy_s, decode_tokens).c_str(), stdout);
        std::fflush(stdout);
    }
}

void Runtime::trace_reply(bool wait) {
    auto& rec = basalt::core::trace::Recorder::get();
    using basalt::core::trace::DumpState;
    if (const uint64_t g = trace_gap_ticket_.load()) {   // a finished gap dump is said in the log, never as a TRACE
        std::string gpath, gerr;
        const DumpState gs = rec.take_result(g, gpath, gerr);
        if (gs != DumpState::pending) {   // a result dropped from the recorder's kept ones cannot come either
            trace_gap_ticket_.store(0);
            if (gs == DumpState::done) {
                if (gerr.empty()) basalt::log::warn("basalt trace", "dump %s", gpath.c_str());
                else basalt::log::warn("basalt trace", "dump failed: %s", gerr.c_str());
            } else basalt::log::warn("basalt trace", "dump failed: the result is gone");
        }
    }
    const int st = trace_state_.load();
    std::string path, e;
    bool have = false, timed_out = false, gone = false;
    if (st == 1) {
        const uint64_t t = trace_ticket_.load();
        DumpState ds = rec.take_result(t, path, e);
        if (wait) {   // the command waits for its dump: 20 ms polls, 10 s at most
            for (int i = 0; ds == DumpState::pending && i < 500; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                ds = rec.take_result(t, path, e);
            }
        }
        have = ds == DumpState::done;
        gone = ds == DumpState::gone;
        timed_out = wait && ds == DumpState::pending;
    }
    const std::string out = trace_reply_line(st, have, path, e, timed_out, gone);
    if (out.empty()) return;   // nothing outstanding, or the dump is still being written: a later call answers
    // the ticket first, then the state, both before the print: the reader only asks while the state reads 0, and
    // it writes its ticket before state 1 - so once the state here is 0, a new TRACE's ticket and state are
    // written after it and no store on this path can clear them or drop the new request's answer
    trace_ticket_.store(0);   // this TRACE is over; a timed-out dump's late result ages out in the recorder's 8
    trace_state_.store(0);
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
}

void Runtime::trace_on_gap(const WindowRecord& rec) {
    const double bar = basalt::core::diagnostics().trace_gap_ms;
    if (rec.excluded || !(bar > 0) || !(rec.gap_ms >= bar)) return;   // cold windows (expert loads) never dump
    auto& r = basalt::core::trace::Recorder::get();
    if (!r.running() || trace_state_.load() != 0 || trace_gap_ticket_.load() != 0) return;
    // the once-a-minute limit: the loser of this race skips
    const int64_t now_ms = (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                               Clock::now().time_since_epoch()).count();
    int64_t last = trace_gap_ms_at_.load();
    if (last != INT64_MIN && now_ms - last < 60000) return;
    if (!trace_gap_ms_at_.compare_exchange_strong(last, now_ms)) return;
    if (const uint64_t t = r.request_dump("gap")) trace_gap_ticket_.store(t);   // trace_reply says it in the log
}

void Runtime::stats_tick(bool force) {
    gaps_flush();   // after every solo window and every batch round, never inside one
    if (!stats.due(Clock::now(), force)) return;
    std::string out = stats.slot_lines();
    int64_t total = 0;
    std::vector<uint8_t> homes;
    std::vector<uint32_t> routed;
    int width = 0;
    std::vector<uint8_t> pair_homes;
    std::vector<uint32_t> pair_routes;
    if (expert_activity_on_ && expert_activity(width, pair_homes, pair_routes)) {
        total = (int64_t) pair_homes.size();
        out += ConsoleStats::expert_activity_line(width, pair_homes, pair_routes);
        basalt::core::expert_map_build(pair_homes, pair_routes, homes, routed);
        out += ConsoleStats::map_line("experts", total, homes, routed);
    }
    else if (expert_map(total, homes, routed)) out += ConsoleStats::map_line("experts", total, homes, routed);
    else if (weight_map(total, homes, routed)) out += ConsoleStats::map_line("weights", total, homes, routed);
    std::string cards;
    for (const CardFacts& c : card_facts()) {
        char bus[32] = {}, gbps[32] = "-";
        if (cudaDeviceGetPCIBusId(bus, sizeof bus, c.device) != cudaSuccess) continue;
        if (c.h2d_gbps > 0) std::snprintf(gbps, sizeof gbps, "%.1f", c.h2d_gbps);
        cards += (cards.empty() ? "" : ";") + std::string(bus) + "/" + std::to_string(c.expert_slots) + "/" + gbps + "/" +
                 std::to_string(c.expert_bytes >> 20) + "/" + (c.kv_bytes >= 0 ? std::to_string(c.kv_bytes >> 20) : "-");
    }
    if (!cards.empty() && cards != cards_sent_) {
        cards_sent_ = cards;
        out += "INFO cards=" + cards + "\n";
    }
    if (out.empty()) return;
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

// The stdin thread only queues the request. Both idle and live changes run on
// the owner thread, between completed windows, including while decode is paused.
void Runtime::poll_placement() {
    if (!placement_waiting.load(std::memory_order_acquire)) return;
    std::string line;
    {
        std::lock_guard<std::mutex> lk(in_mu);
        if (in_lines.empty() || in_lines.front().rfind("PLACEMENT ", 0) != 0) {
            if (in_lines.empty()) placement_waiting.store(false);
            return;
        }
        line = std::move(in_lines.front());
        in_lines.pop_front();
        if (in_lines.empty()) placement_waiting.store(false);
    }
    placement_command(line);
}

void Runtime::placement_command(const std::string& line) {
    const auto split = line.find(' ', 10);
    if (split == std::string::npos || split > 40) return;
    const std::string result = asleep ? "engine asleep" : placement_control(line.substr(split + 1));
    if (expert_activity_on_) {
        int width = 0;
        std::vector<uint8_t> homes;
        std::vector<uint32_t> routed;
        if (expert_activity(width, homes, routed))
            std::fputs(ConsoleStats::expert_activity_line(width, homes, routed).c_str(), stdout);
    }
    std::printf("PLACEMENT_REPLY %s %s\n", line.substr(10, split - 10).c_str(), result.empty() ? "OK" : result.c_str());
    std::fflush(stdout);
}

Flow Runtime::dispatch() {
    if (batch_on()) {
        // another admission is on its way: its lines come before the next round (bounded, should the request go away)
        int hold_r = 0;
        if (admit_hold) hold_r = next_line_within(line, kAdmitHoldMs);
        if (hold_r < 0) {
            if (!drain_split_pipeline()) return Flow::error;
            basalt::log::info("basalt serve", "input pipe closed");
            return Flow::quit;
        }
        bool held = hold_r == 1;
        if (held && line == "TRACE") {   // a TRACE is not the awaited admission: it is answered here (no wait,
            trace_reply(false);          // the slots decode; gaps_flush answers the dump once it ends) and the
            held = false;                // hold ends as if no line had come
        }
        admit_hold = admit_hold && held;
        if (!held && !try_next_line(line)) {
            if (stdin_lost.load()) {
                if (!drain_split_pipeline()) return Flow::error;
                basalt::log::info("basalt serve", "input pipe closed");
                return Flow::quit;
            }
            const BusyScope busy_scope("batch window");
            const BusyClock busy(busy_s, busy_on, busy_from);
            const size_t active = (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; });
            if (bs.size() == 1) {
                const auto& sl = bs.front();
                if (!sl.swapped && sl.pend.empty() && !sl.stop) prefault_during_decode(sl.p);
                else finish_park_prefault(true);
            }
            if (!next_batch_window()) return Flow::error;
            if (park_pool_active()) shed_if_low();
            // a slot that ended its request has its last figures out with its BDONE
            stats_tick(active != (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; }));
            if (!batch_on()) stats_peer_slots();
            return Flow::next;
        }
        if (!drain_split_pipeline()) return Flow::error;
    } else {
        if (trace_state_.load() != 0) trace_reply(true);   // a TRACE taken while slots decoded, its dump not
                                                           // finished then: idle now, so wait for it here
        round_end_ = {};   // idle: the gap from here to a later first round is not command work
        // asleep, the GPU is not the engine's to call (sleep_order.hpp): the idle work below, all of which reads it,
        // waits for the WAKE
        if (!asleep) kv_ceiling_note();   // between requests too: the free VRAM also moves without the KV
        // idle: once no line has come for a second (a client's next turn usually comes sooner), what a crash would
        // lose goes to disk, then the idle conversations whose time is up leave VRAM, one at a time while no line
        // waits
        bool got = try_next_line(line), parking = true;
        if (!got && !asleep) prefault_during_idle();
        std::string pe;
        while (!asleep && !got && (disk.enabled() || parking)) {
            const int r = next_idle_line(1000);
            if (r < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
            got = r == 1;
            while (!got && !(got = try_next_line(line)) && disk.enabled()) {
                const BusyScope busy_scope("spill to disk");
                if (spill_to_disk(false, 1) == 0) break;
            }
            if (got) break;
            if (parking) {
                finish_park_prefault(true);
                const BusyScope busy_scope("park idle");
                parking = park_idle_engine(pe);
            }
            if (!pe.empty()) { std::printf("ERR %s\n", pe.c_str()); return Flow::error; }
            prefault_during_idle();
            if (!parking) break;
        }
        if (!got && next_idle_line(-1) < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
    }
    finish_park_prefault(true);
    if (line.rfind("NCACHE ", 0) == 0) {
        std::istringstream in(line.substr(7));
        std::string op, key, extra;
        in >> op;
        auto valid = [](const std::string& s) {
            return !s.empty() && s.size() <= 128 &&
                s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos;
        };
        bool ok = conversations && !batch_on() && !disk.enabled();
        if (ok && op == "SAVE") {
            uint64_t budget = 0;
            ok = (in >> key >> budget) && valid(key) && budget && budget <= (1ull << 63) - 1 &&
                 !(in >> extra) && live_ok && !live.empty();
            if (ok) {
                const BusyScope guard("named RAM checkpoint");
                conversations->enable_named((size_t) budget);
                ok = park_current(0, -1) && conversations->name_exact(key, live, live_imgs, cvec_cached, (size_t) budget);
            }
        } else if (ok && op == "LIST") {
            std::vector<std::string> drops;
            while (in >> key) {
                if (!valid(key) || drops.size() >= 256) { ok = false; break; }
                drops.push_back(key);
            }
            if (ok) for (const auto& name : drops) conversations->drop_named(name);
        } else ok = false;
        std::printf("NCACHE %d", ok ? 1 : 0);
        if (conversations) for (const auto& entry : conversations->parked())
            if (!entry.cache_name.empty())
                std::printf(" %s:%zu:%zu", entry.cache_name.c_str(), entry.bytes(), entry.live.ids.size());
        std::printf("\n");
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("PLACEMENT ", 0) == 0) {
        placement_command(line);
        return Flow::next;
    }
    const bool continuation = line.rfind("CCONT ", 0) == 0;
    if (!continuation) {
        exact_stop.clear();
        ++exact_epoch;
    }
    // the slots: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the
    // request's prompt and first token as a GEN 1, then continues it in that slot
    if (line.rfind("BSTOP ", 0) == 0) {
        const int b = std::atoi(line.c_str() + 6);
        if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
        return Flow::next;
    }
    if (line.rfind("BYIELD", 0) == 0) return Flow::next;   // for a prompt read that has ended meanwhile
    if (line.rfind("ENC ", 0) == 0 || line.rfind("ENCM ", 0) == 0 || line.rfind("ENCV ", 0) == 0) {   // the in-engine encoder, between requests and windows
        enc_command(line);
        return Flow::next;
    }
    if (line.rfind("PROBE", 0) == 0) {   // between requests, not a request (basalt-probe's commands)
        std::string perr;
        if (batch_on()) perr = "PROBE: not while batch slots are decoding";
        else probe_command(line, perr);
        if (!perr.empty()) std::printf("ERR %s\n", perr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("VRAM", 0) == 0) {   // between requests, not a request
        std::string verr;
        if (batch_on()) verr = "VRAM: not while batch slots are decoding";
        else {
            const BusyScope busy_scope("vram");
            shed_park_pool();
            vram_command(line, verr, false);
        }
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        stats_tick(true);   // the cards' expert slots moved
        return Flow::next;
    }
    if (line == "TRACE") {   // a flight-recorder dump on request, at any time (the reader thread set the state)
        // only an idle engine waits here: a wait while slots decode would make every active slot's gap as long
        // as the dump write, and its rounds run on this thread; gaps_flush after a later window answers instead.
        // No-op when a gaps_flush answered it already.
        trace_reply(!batch_on());
        return Flow::next;
    }
    // SLEEP / WAKE, between requests: the expert cache gives its VRAM back down to its smallest size (every
    // expert keeps a RAM copy and the slot it held is remembered), so the process can be suspended with little
    // VRAM left to save; WAKE maps the cache again and puts each expert back in its slot.  Reply: a VRAM line,
    // the last thing a SLEEP does (sleep_order.hpp).
    if (line == "SLEEP" || line == "WAKE") {
        struct Steps {
            Runtime& rt;
            bool decoding() { return rt.batch_on(); }
            // each conversation once: its capture reads the GPU, and its file is whole before the GPU state leaves.
            // Each is alone in the writer's queue (an earlier write is waited for), so none is lost to the ones ahead of it
            void write_conversations() {
                const BusyScope busy_scope("spill to disk");
                rt.ckd_finish();
                rt.disk.flush();
                for (size_t i = 0; rt.disk.enabled() && i <= rt.bs.size() && rt.spill_to_disk(false, 1) > 0; ++i)
                    rt.disk.flush();
            }
            void model(bool down, std::string& err, std::string& reply) {
                const BusyScope busy_scope(down ? "sleep" : "wake");
                if (down) rt.shed_park_pool();
                rt.sleep_command(down, err, reply);
            }
            // asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading
            // then (no shed, no admission wait from it), and judges a fresh one at the wake
            void pause_ram_guard(bool paused) { basalt::platform::ram_guard_pause(paused); }
            void send_facts() {
                rt.stats_tick(true);
                rt.kv_ceiling_note();
            }
            void answer(const std::string& text) {
                std::fputs(text.c_str(), stdout);
                std::fflush(stdout);
            }
        } steps{*this};
        asleep = sleep_or_wake(steps, line == "SLEEP");
        return Flow::next;
    }
    if (line == "STATS" || line == "EXPERT_ACTIVITY") {   // the server's console: XSLOT and XMAP lines from now on (console_stats.hpp)
        stats.on = true;
        if (line == "EXPERT_ACTIVITY") expert_activity_on_ = true;
        stats_tick(true);
        if (!batch_on()) stats_peer_slots();
        return Flow::next;
    }
    if (line.rfind("PMATCH ", 0) == 0 || line.rfind("PFREE ", 0) == 0) {   // a prompt held by handle, between requests and windows
        prompt_command(line);
        return Flow::next;
    }
    if (line.rfind("ERR_GENT ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("ERR_LIVE ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    const auto begin_request = [&] {
        basalt::platform::ram_guard_pause(false);   // a request without a WAKE first: the guard judges again,
        asleep = false;                             // and the idle work runs again
        park_prefault_idle_ = false;
        admit_slot = -1;
        solo_slot = -1;
    };
    if (!continuation) begin_request();
    if (line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0) {   // SGEN <slot> <max_new> ...: a GEN in that slot
        const bool simg = line.rfind("SGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (simg ? 6 : 5), &e1, 10);
        if (!slot0_solo() || bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || e1 == line.c_str() + (simg ? 6 : 5)) {
            drop_gent_ref(*this, e1);
            std::printf("ERR SGEN: no such free slot or slot 0 is not the solo session\n");
            std::fflush(stdout);
            return Flow::next;
        }
        solo_slot = (int) b;
        line = std::string(simg ? "GENI" : "GEN") + e1;
    }
    if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
        const bool bimg = line.rfind("BGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
        char* e2 = nullptr;
        const long long mn = std::strtoll(e1, &e2, 10);
        if (bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
            drop_gent_ref(*this, e2);
            std::printf("ERR BGEN: no such free slot (%d slots) or a bad max_new\n", o.batch);
            std::fflush(stdout);
            return Flow::next;
        }
        admit_slot = (int) b;
        admit_max_new = mn;
        std::string rest(e2);
        const size_t more = rest.find(" more=1");
        admit_hold = more != std::string::npos;
        if (admit_hold) rest.erase(more, 7);
        line = std::string(bimg ? "GENI 1" : "GEN 1") + rest;
    }
    struct LiveScope {
        Runtime& runtime;
        uint64_t id = 0;
        ~LiveScope() {
            runtime.exact_resume = false;
            if (id) runtime.live_control.finish(id);
        }
    } live_scope{*this};
    const bool controlled_image = line.rfind("CGENI ", 0) == 0;
    if (continuation || controlled_image || line.rfind("CGEN ", 0) == 0) {
        const auto job = live_line(std::string_view(line).substr(continuation || controlled_image ? 6 : 5));
        if (job) live_scope.id = job->id;
        if (!job || batch_on() || !live_control.begin(job->id)) {
            std::puts("ERR live generation requires a fresh id and no concurrent batch requests");
            std::fflush(stdout);
            return Flow::next;
        }
        if (!continuation) {
            line = std::string(controlled_image ? "GENI " : "GEN ") + std::string(job->body);
        } else {
            // CCONT <new id> <stopped id> <max_new> <original+emitted ids>.
            // Refuse *before* any model/request changes, not after prefill.
            const auto prior = live_line(job->body);
            const auto amount = prior ? live_line(prior->body) : std::nullopt;
            std::vector<int64_t> parsed;
            std::string unused;
            const auto context = o.max_context >= 8 ? (uint64_t) o.max_context - 8 : 0;
            bool valid = !asleep && o.batch == 0 && o.spec == 1 && amount &&
                         cli::parse_i64_list(amount->body.data(), parsed, unused) && parsed.size() <= context &&
                         amount->id <= context - parsed.size() &&
                         std::all_of(parsed.begin(), parsed.end(), [&](int64_t id) {
                             return id >= 0 && id < n_vocab && id <= INT32_MAX;
                         });
            if (valid) {
                const std::vector<int32_t> expected(parsed.begin(), parsed.end());
                valid = exact_stop.matches({prior->id, exact_epoch, -1, cvec_cached},
                                           live_ok && live_imgs.empty(), expected, live);
            }
            if (!valid) {
                std::puts("ERR exact continuation is stale, unsupported or does not match resident KV");
                std::fflush(stdout);
                return Flow::next;
            }
            const std::string tail(amount->body);
            line = "GEN " + std::to_string(amount->id) + " temperature=0 capture_exact=1 cvec=" +
                   std::to_string(cvec_cached ? 1 : 0) + " reply=" +
                   std::to_string(exact_stop.prompt_tokens()) + " " + tail;
            begin_request();
            exact_resume = true;
        }
    }
    between_requests(line);
    if (line == "QUIT") return Flow::quit;
    // the watchdog watches a request from here until this iteration ends, whichever way it ends
    const BusyScope busy_scope("request");
    const BusyClock busy(busy_s, busy_on, busy_from);
    return run_request();
}

}  // namespace basalt::program::serve
