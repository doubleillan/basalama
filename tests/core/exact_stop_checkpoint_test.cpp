#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>

#include "../../src/program/serve/exact_stop_checkpoint.hpp"

using basalt::program::serve::ExactStopCheckpoint;

int main() {
    ExactStopCheckpoint checkpoint;
    const ExactStopCheckpoint::Binding binding{7, 19, -1, true};
    const std::array<int32_t, 2> prompt{11, 12};
    const std::array<int32_t, 3> emitted{21, 22, 23};
    const std::array<int32_t, 4> committed{11, 12, 21, 22};
    const std::array<int32_t, 5> expected{11, 12, 21, 22, 23};
    assert(!checkpoint.capture(binding, false, true, prompt, emitted, committed));
    assert(!checkpoint.capture(binding, true, false, prompt, emitted, committed));
    assert(!checkpoint.capture(binding, true, true, prompt, emitted, expected));
    assert(!checkpoint.capture(binding, true, true, prompt, {}, committed));
    assert(!checkpoint.capture({7, 19, 1, true}, true, true, prompt, emitted, committed));
    auto changed = committed;
    changed[2] = 99;
    assert(!checkpoint.capture(binding, true, true, prompt, emitted, changed));
    assert(checkpoint.capture(binding, true, true, prompt, emitted, committed));
    assert(checkpoint.next_input() == 23 && checkpoint.committed_tokens() == 4 && checkpoint.prompt_tokens() == 2);
    assert(checkpoint.matches(binding, true, expected, committed));
    assert(!checkpoint.matches({8, 19, -1, true}, true, expected, committed));
    assert(!checkpoint.matches({7, 20, -1, true}, true, expected, committed));
    assert(!checkpoint.matches({7, 19, -1, false}, true, expected, committed));
    assert(!checkpoint.matches(binding, false, expected, committed));
    assert(!checkpoint.matches(binding, true, expected, changed));
    auto wrong_next = expected;
    wrong_next.back()++;
    assert(!checkpoint.matches(binding, true, wrong_next, committed));
    assert(!checkpoint.matches(binding, true, expected, std::span(committed).first(3)));
    assert(checkpoint.matches(binding, true, expected, committed));
    checkpoint.clear();
    assert(!checkpoint.matches(binding, true, expected, committed));
    const std::array<int32_t, 1> one{21};
    assert(checkpoint.capture(binding, true, true, prompt, one, prompt));
    assert(checkpoint.next_input() == 21 && checkpoint.committed_tokens() == 2);
    const ExactStopCheckpoint::Binding resumed{8, 20, -1, true};
    const std::array<int32_t, 1> one_more{24};
    assert(!checkpoint.capture(resumed, true, true, expected, one_more, expected, 6));
    assert(checkpoint.capture(resumed, true, true, expected, one_more, expected, 2));
    const std::array<int32_t, 6> chained{11, 12, 21, 22, 23, 24};
    assert(checkpoint.prompt_tokens() == 2 && checkpoint.next_input() == 24 && checkpoint.committed_tokens() == 5);
    assert(checkpoint.matches(resumed, true, chained, expected));
    assert(!checkpoint.matches(binding, true, chained, expected));
}
