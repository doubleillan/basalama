// CPU-only test; compile with C++17 and the project's include/ directory.
#include "basalt/model/stage_sampling.hpp"

#include <cassert>
#include <limits>

using basalt::kernels::SamplerParams;
using basalt::model::network_sample_history;
using basalt::model::parse_network_sampling;

int main() {
    SamplerParams p;
    assert(parse_network_sampling("SAMPLE 0.5 0 0.95 0.05 1.25 4096 18446744073709551615 17", 4096, p));
    assert(!p.greedy && p.temperature == 0.5f && p.top_k == 0 && p.top_p == 0.95f && p.min_p == 0.05f);
    assert(p.penalty_repeat == 1.25f && p.penalty_last_n == 4096 &&
           p.seed == std::numeric_limits<uint64_t>::max() && p.counter == 17);
    assert(!p.draw_drafts && p.logit_bias == nullptr && p.allow_mask == nullptr);

    for (const auto* invalid : {
            "SAMPLE -1 20 1 0 1 0 0 0",
            "SAMPLE nan 20 1 0 1 0 0 0",
            "SAMPLE 1 -1 1 0 1 0 0 0",
            "SAMPLE 1 20 1.01 0 1 0 0 0",
            "SAMPLE 1 20 1 -0.01 1 0 0 0",
            "SAMPLE 1 20 1 0 0 0 0 0",
            "SAMPLE 1 20 1 0 1 4097 0 0",
            "SAMPLE 1 20 1 0 1 0 -1 0",
            "SAMPLE 1 20 1 0 1 0 18446744073709551616 0",
            "SAMPLE 1 20 1 0 1 0 0 2x",
            "SAMPLE 1 20 1 0 1 0 0 0 0",
    }) assert(!parse_network_sampling(invalid, 4096, p));
    assert(p.counter == 17 && p.penalty_last_n == 4096); // invalid frames do not alter state
    assert(parse_network_sampling("SAMPLE 0 64 1 0 1 0 0 0", 4096, p));
    assert(p.greedy && p.penalty_last_n == 0 && p.seed == 0 && p.counter == 0);
    assert(parse_network_sampling("SAMPLE_RUN 0.8 55 0.9 0.1 1.2 64 123 0 0.3 -0.4 0.5 1.75 3", 4096, p));
    assert(!p.greedy && p.top_k == 55 && p.seed == 123 && p.penalty_last_n == 64 &&
           p.penalty_present == 0.3f && p.penalty_freq == -0.4f && p.dry_multiplier == 0.5f &&
           p.dry_base == 1.75f && p.dry_allowed_length == 3);
    assert(!parse_network_sampling("SAMPLE_RUN 0.8 55 0.9 0.1 1.2 64 123 0 0.3", 4096, p));
    assert(!parse_network_sampling("SAMPLE_RUN 0.8 55 0.9 0.1 1.2 0 123 0 0.3 0.4 0.5 1.75 3", 4096, p));
    assert(!parse_network_sampling("SAMPLE_RUN 0.8 55 0.9 0.1 1.2 64 123 0 nan 0.4 0.5 1.75 3", 4096, p));

    int32_t ring[3]{-1, -1, -1};
    int32_t row[3]{-1, -1, -1};
    assert(network_sample_history(ring, 3, 0, 11, 0, row) == 0); // greedy prefill tracked
    assert(network_sample_history(ring, 3, 1, 22, 3, row) == 2);
    assert(row[0] == 11 && row[1] == 22);
    assert(network_sample_history(ring, 3, 2, 22, 0, row) == 0);
    assert(network_sample_history(ring, 3, 3, 44, 3, row) == 3); // wrapped
    assert(row[0] == 22 && row[1] == 22 && row[2] == 44);
    assert(network_sample_history(ring, 3, 0, 55, 3, row) == 1); // reset
    assert(row[0] == 55);
}
