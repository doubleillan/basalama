// Request-scoped controls for the serialized resident-engine protocol.
#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string_view>
#include "live_input.hpp"

namespace basalt::program::serve {

/// Pace the next verification window by the tokens emitted in the previous
/// window. Drafts still emerge in bursts; do not claim per-token spacing.
class DecodeRateClock {
    using Clock = std::chrono::steady_clock;
    Clock::time_point began_{};
    int64_t before_ = 0;
    bool begun_ = false;
public:
    Clock::duration remaining(double tps, int64_t produced, Clock::time_point now) const {
        if (!begun_ || tps == 0 || produced <= before_) return Clock::duration::zero();
        const auto budget = std::chrono::duration<double>(static_cast<double>(produced - before_) / tps);
        return std::max(Clock::duration::zero(),
                        began_ + std::chrono::duration_cast<Clock::duration>(budget) - now);
    }

    void start(int64_t produced, Clock::time_point now) {
        began_ = now;
        before_ = produced;
        begun_ = true;
    }
};

class LiveControl {
    struct Request {
        bool pause = false;
        bool stop = false;
        bool entered_decode = false;
        bool input_open = false;
        uint64_t last_edit = 0;
        uint64_t applying = 0;
        std::optional<LiveInput> input;
        double tps = 0;
        DecodeRateClock rate_clock;
    };
    std::atomic<uint64_t> active_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::map<uint64_t, Request> requests_;
    // An id is consumed even on rejection. A delayed STOP can never target a
    // new generation on this stdin connection by reusing the old id.
    uint64_t last_id_ = 0;
public:
    bool announce(uint64_t id) {
        std::lock_guard lock(mu_);
        if (id <= last_id_) return false;
        last_id_ = id;
        if (requests_.size() >= 8) return false;
        return requests_.try_emplace(id).second;
    }

    bool begin(uint64_t id) {
        std::lock_guard lock(mu_);
        if (active_.load() || !requests_.contains(id)) return false;
        active_.store(id);
        return true;
    }

    void finish(uint64_t id) {
        std::lock_guard lock(mu_);
        if (active_.load() == id) active_.store(0);
        requests_.erase(id);
        cv_.notify_all();
    }

    bool apply(uint64_t id, std::string_view action) {
        std::lock_guard lock(mu_);
        const auto it = requests_.find(id);
        if (it == requests_.end()) return false;
        if (action == "PAUSE") it->second.pause = true;
        else if (action == "RESUME") it->second.pause = false;
        else if (action == "STOP") it->second.stop = true;
        else if (action.starts_with("RATE ")) {
            const std::string_view text = action.substr(5);
            double rate = 0;
            const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), rate);
            if (ec != std::errc{} || ptr != text.data() + text.size() ||
                !(rate == 0 || (rate >= 0.01 && rate <= 10000))) return false;
            it->second.tps = rate;
        }
        else return false;
        cv_.notify_all();
        return true;
    }

    bool active() const { return active_.load() != 0; }
    uint64_t id() const { return active_.load(); }

    bool open_input(uint64_t id) {
        std::lock_guard lock(mu_);
        const auto it = requests_.find(id);
        if (id == 0 || active_.load() != id || it == requests_.end() ||
            !it->second.entered_decode || it->second.stop)
            return false;
        it->second.input_open = true;
        return true;
    }

    bool queue_input(uint64_t id, LiveInput edit) {
        std::lock_guard lock(mu_);
        const auto it = requests_.find(id);
        if (id == 0 || active_.load() != id || it == requests_.end()) return false;
        auto& q = it->second;
        if (!q.input_open || edit.edit <= q.last_edit || edit.ids.empty() ||
            edit.ids.size() > LiveInput::kMaxTokens) return false;
        q.last_edit = edit.edit;   // a rejected duplicate cannot succeed later
        if (q.stop || q.applying || q.input) return false;
        q.input = std::move(edit);
        return true;
    }

    std::optional<LiveInput> take_input(uint64_t id) {
        std::lock_guard lock(mu_);
        const auto it = requests_.find(id);
        if (id == 0 || active_.load() != id || it == requests_.end()) return std::nullopt;
        auto& q = it->second;
        if (!q.input_open || q.pause || q.stop || q.applying || !q.input) return std::nullopt;
        auto edit = std::exchange(q.input, std::nullopt);
        q.applying = edit->edit;
        return edit;
    }

    bool input_boundary(uint64_t id, uint64_t edit) const {
        std::lock_guard lock(mu_);
        const auto it = requests_.find(id);
        return id && active_.load() == id && it != requests_.end() && it->second.applying == edit &&
               !it->second.pause && !it->second.stop;
    }

    void finish_input(uint64_t id, uint64_t edit) {
        std::lock_guard lock(mu_);
        const auto it = requests_.find(id);
        if (it != requests_.end() && it->second.applying == edit) it->second.applying = 0;
    }

    std::optional<LiveInput> close_input(uint64_t id) {
        std::lock_guard lock(mu_);
        const auto it = requests_.find(id);
        if (it == requests_.end()) return std::nullopt;
        it->second.input_open = false;
        it->second.applying = 0;
        return std::exchange(it->second.input, std::nullopt);
    }

    bool cancelled() const {
        if (!active()) return false;
        std::lock_guard lock(mu_);
        const auto it = requests_.find(active_.load());
        return it != requests_.end() && it->second.stop;
    }

    // External stop predicates (EOF, legacy STOP, critical RAM) do not
    // acquire this object's lock. Recheck at least every 100 ms, both to
    // service the watchdog and to wake when external state changes.
    template<class ExternalStop, class State, class Beat>
    bool wait_decode(ExternalStop stop, State state, Beat beat, int64_t produced = 0) {
        if (!active()) return !stop();
        std::unique_lock lock(mu_);
        const uint64_t id = active_.load();
        bool noted = false;
        for (;;) {
            const auto it = requests_.find(id);
            if (!id || active_.load() != id || it == requests_.end() || it->second.stop || stop())
                return false;
            const bool pause = it->second.pause;
            if (!it->second.entered_decode || pause != noted) state(id, pause);
            it->second.entered_decode = true;
            noted = pause;
            using Clock = std::chrono::steady_clock;
            using namespace std::chrono_literals;
            const auto now = Clock::now();
            const auto wait_max = std::chrono::duration_cast<Clock::duration>(100ms);
            if (!pause) {
                const auto wait = it->second.rate_clock.remaining(it->second.tps, produced, now);
                if (wait == Clock::duration::zero()) {
                    it->second.rate_clock.start(produced, now);
                    return true;
                }
                beat();
                cv_.wait_for(lock, std::min(wait, wait_max));
                continue;
            }
            beat();
            cv_.wait_for(lock, wait_max);
        }
    }
};

} // namespace basalt::program::serve
