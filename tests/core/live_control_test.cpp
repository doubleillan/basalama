#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <chrono>
#include <future>
#include <thread>

#include "../../src/program/serve/live_control.hpp"

using basalt::program::serve::LiveControl;
using basalt::program::serve::DecodeRateClock;
using basalt::program::serve::LiveInputTape;
using basalt::program::serve::live_line;
using basalt::program::serve::parse_live_input;
using namespace std::chrono_literals;

int main() {
    assert(!live_line("0 PAUSE"));
    assert(!live_line("-1 PAUSE"));
    assert(!live_line("18446744073709551616 PAUSE"));
    assert(!live_line("7 "));
    assert(!live_line("7"));
    const auto parsed = live_line("7 PAUSE");
    assert(parsed && parsed->id == 7 && parsed->body == "PAUSE");

    LiveControl ctl;
    assert(!ctl.apply(1, "STOP"));
    assert(ctl.announce(1));
    assert(ctl.announce(2));
    assert(!ctl.announce(2));
    assert(ctl.apply(1, "PAUSE"));   // arrives after CGEN, before dispatch()
    assert(ctl.begin(1));
    assert(!ctl.begin(2));
    assert(ctl.apply(2, "STOP"));   // queued cancellation does not affect 1
    assert(!ctl.cancelled());

    std::promise<void> paused;
    auto seen_pause = paused.get_future();
    std::promise<void> resumed;
    auto seen_resume = resumed.get_future();
    auto boundary = std::async(std::launch::async, [&] {
        return ctl.wait_decode([] { return false; }, [&](uint64_t id, bool held) {
            assert(id == 1);
            if (held) paused.set_value();
            else resumed.set_value();
        }, [] {});
    });
    assert(seen_pause.wait_for(2s) == std::future_status::ready);
    assert(boundary.wait_for(20ms) == std::future_status::timeout);
    assert(ctl.apply(1, "RESUME"));
    assert(seen_resume.wait_for(2s) == std::future_status::ready);
    assert(boundary.get());
    ctl.finish(1);
    assert(!ctl.apply(1, "STOP"));
    assert(!ctl.announce(1));   // never reuse an older native request id
    assert(ctl.begin(2));
    assert(ctl.cancelled());
    assert(!ctl.wait_decode([] { return false; }, [](uint64_t, bool) { assert(false); }, [] {}));
    ctl.finish(2);

    assert(ctl.announce(3) && ctl.begin(3) && ctl.apply(3, "PAUSE"));
    std::promise<void> paused_again;
    auto held = paused_again.get_future();
    auto stop = std::async(std::launch::async, [&] {
        return ctl.wait_decode([] { return false; }, [&](uint64_t id, bool paused) {
            assert(id == 3 && paused);
            paused_again.set_value();
        }, [] {});
    });
    assert(held.wait_for(2s) == std::future_status::ready);
    assert(ctl.apply(3, "STOP"));
    assert(stop.wait_for(1s) == std::future_status::ready && !stop.get());
    ctl.finish(3);
    assert(!ctl.active() && !ctl.cancelled());

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::time_point{};
    DecodeRateClock rate;
    assert(rate.remaining(10, 0, t0) == 0ms);
    rate.start(0, t0);
    assert(rate.remaining(8, 2, t0 + 30ms) == 220ms);    // two accepted draft tokens in a window
    assert(rate.remaining(16, 2, t0 + 80ms) == 45ms);    // a live RATE update changes the next boundary
    assert(rate.remaining(8, 2, t0 + 800ms) == 0ms);
    assert(rate.remaining(0, 2, t0 + 80ms) == 0ms);
    assert(ctl.announce(4) && ctl.begin(4));
    assert(!ctl.apply(4, "RATE inf"));
    assert(!ctl.apply(4, "RATE nan"));
    assert(!ctl.apply(4, "RATE 10001"));
    assert(!ctl.apply(4, "RATE 1 junk"));
    assert(ctl.apply(4, "RATE 0.1"));
    auto noop = [](uint64_t, bool) {};
    assert(ctl.wait_decode([] { return false; }, noop, [] {}, 0));
    std::promise<void> pacing;
    auto pace_seen = pacing.get_future();
    bool noted = false;
    auto paced = std::async(std::launch::async, [&] {
        return ctl.wait_decode([] { return false; }, noop, [&] {
            if (!noted) { pacing.set_value(); noted = true; }
        }, 1);
    });
    assert(pace_seen.wait_for(2s) == std::future_status::ready);
    assert(paced.wait_for(20ms) == std::future_status::timeout);
    assert(ctl.apply(4, "RATE 0"));
    assert(paced.wait_for(1s) == std::future_status::ready && paced.get());
    ctl.finish(4);

    assert(!parse_live_input("", 100));
    assert(!parse_live_input("INPUT 7 12,33,", 100));
    assert(!parse_live_input("INPUT 7 12,,33", 100));
    assert(!parse_live_input("INPUT 7 12,100", 100));
    assert(!parse_live_input("FORCE 7 1\n2", 100));
    assert(!parse_live_input("FAKE 7 21", 100));
    auto raw = parse_live_input("FORCE 7 12,33", 100);
    assert(raw && raw->force && raw->ids.size() == 2 && raw->ids.front() == 12);
    LiveInputTape tape(*raw);
    assert(tape.committed_head(56));  // previous sampled token, not an injection
    assert(tape.next_head() == 12);
    tape.chose_next();
    assert(tape.tally() == 0);
    assert(!tape.committed_head(99));
    assert(tape.committed_head(12) && tape.tally() == 1);
    assert(tape.next_head() == 33);
    tape.chose_next();
    assert(!tape.next_head() && !tape.done()); // choosing the final head is not a commit
    assert(tape.committed_head(33) && tape.done());

    assert(ctl.announce(5) && ctl.announce(6) && ctl.begin(5));
    assert(!ctl.open_input(5));  // prefill/first uncommitted boundary isn't eligible
    assert(!ctl.queue_input(5, *raw));
    assert(ctl.wait_decode([] { return false; }, noop, [] {}));
    assert(ctl.open_input(5));
    assert(!ctl.queue_input(6, *raw));  // announced but not active
    assert(ctl.apply(5, "PAUSE"));
    assert(ctl.queue_input(5, *raw));
    assert(!ctl.take_input(5));  // a paused request can queue, never mutate until resumed
    assert(!ctl.queue_input(5, *parse_live_input("INPUT 8 1", 100)));
    assert(ctl.apply(5, "RESUME"));
    auto selected = ctl.take_input(5);
    assert(selected && selected->edit == 7);
    assert(ctl.input_boundary(5, 7));
    assert(!ctl.input_boundary(5, 8));
    assert(ctl.apply(5, "STOP"));
    assert(!ctl.input_boundary(5, 7));
    assert(!ctl.take_input(5));
    ctl.finish_input(5, 7);
    assert(!ctl.close_input(5));
    ctl.finish(5);
    assert(!ctl.queue_input(5, *raw));
    assert(ctl.begin(6));
    assert(ctl.wait_decode([] { return false; }, noop, [] {}));
    assert(ctl.open_input(6));
    assert(ctl.queue_input(6, *raw));
    assert(ctl.close_input(6)->edit == 7);   // the end discards an unconsumed edit
    assert(!ctl.take_input(6));
    ctl.finish(6);
}
