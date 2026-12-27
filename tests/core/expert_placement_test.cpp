#include "basalt/core/expert_placement.hpp"
#include "models/qwen4exp/serve/tier_rank.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using basalt::core::ExpertPlacement;
using basalt::models::qwen4exp::serve::Swap;
using basalt::models::qwen4exp::serve::SwapRankInput;
using basalt::models::qwen4exp::serve::SwapRanker;

void fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (0)

void test_policy_parse() {
    {
        ExpertPlacement::Request req;
        CHECK(req.parse("POLICY AUTO", 4, 8).empty());
        CHECK(req.op == "POLICY");
        CHECK(req.policy_auto);
    }
    {
        ExpertPlacement::Request req;
        CHECK(!req.parse("POLICY AUTO extra", 4, 8).empty());
    }
    {
        ExpertPlacement::Request req;
        CHECK(!req.parse("POLICY", 4, 8).empty());
    }
    {
        ExpertPlacement::Request req;
        CHECK(req.parse("POLICY 10 3 0", 4, 8).empty());
        CHECK(req.op == "POLICY");
        CHECK(!req.policy_auto);
        CHECK(req.win == 10);
        CHECK(req.misses == 3);
        CHECK(req.order == 0);
    }
    {
        ExpertPlacement::Request req;
        CHECK(req.parse("POLICY 4 2 1", 4, 8).empty());
        CHECK(!req.policy_auto);
        CHECK(req.win == 4);
        CHECK(req.misses == 2);
        CHECK(req.order == 1);
    }
    {
        ExpertPlacement::Request req;
        CHECK(!req.parse("POLICY 0 2 1", 4, 8).empty());
    }
}

void test_reset_policy_preserves_pins_and_caps() {
    ExpertPlacement p;
    p.open(4, 8);
    CHECK(p.active);
    CHECK(!p.policy_active);

    // User manually pins expert (1, 3) in RAM and sets slot limits on layer 2.
    const size_t pin_idx = 1u * 8u + 3u;
    p.pinned[pin_idx] = 1;
    p.layers[2].gpu = 2;
    p.layers[2].ram = 4;

    ExpertPlacement::Request req;
    CHECK(req.parse("POLICY 12 4 0", 4, 8).empty());
    p.configure(req);
    CHECK(p.policy_active);
    CHECK(p.win == 12);
    CHECK(p.misses == 4);
    CHECK(!p.cpu_first);

    // Simulate runtime queues / history accumulated under explicit policy.
    p.history[0].push_back(1);
    p.priority[3] = 1;
    p.pending.emplace_back(1, 5);

    // Return to default automatic swap mode via POLICY AUTO -> reset_policy().
    p.reset_policy();
    CHECK(p.active);
    CHECK(!p.policy_active);
    CHECK(p.win == 4);
    CHECK(p.misses == 2);
    CHECK(p.cpu_first);
    CHECK(p.history[0].empty());
    CHECK(p.priority[3] == 0);
    CHECK(p.pending.empty());

    // Manual RAM pin and per-layer slot cap must remain intact.
    CHECK(p.pinned[pin_idx] == 1);
    CHECK(p.layers[2].limited());
    CHECK(p.layers[2].gpu == 2);
    CHECK(p.layers[2].ram == 4);
    CHECK(p.layers[2].file == -1);

    // Production guard helper shared by ExpertTier::{lookup,fetch_impl,promote}:
    CHECK(!p.auto_blocked(0, 0, 8));  // unlimited & unpinned -> eligible for default auto swap
    CHECK(p.auto_blocked(1, 3, 8));   // manually RAM-pinned -> must NOT be auto-promoted
    CHECK(!p.auto_blocked(1, 4, 8));  // unpinned sibling in unlimited layer -> eligible
    CHECK(p.auto_blocked(2, 0, 8));   // limited layer -> must NOT be auto-promoted
}

void test_ranker_respects_protected_pins_and_caps_in_auto_mode() {
    const int layers = 3, experts = 4;
    std::vector<float> usage((size_t)layers * experts, 0.0f);
    std::vector<int32_t> res((size_t)layers * experts, -1);
    std::vector<int32_t> profile((size_t)layers * experts, 0);
    std::vector<int32_t> peer;
    std::vector<uint8_t> prot((size_t)layers * experts, 0);

    // Layer 0: unlimited, unpinned -> expert 0 resident (low usage), expert 1 RAM (high usage) -> should swap.
    res[0 * experts + 0] = 0;
    usage[0 * experts + 0] = 0.0f;
    usage[0 * experts + 1] = 5.0f;

    // Layer 1: expert 1 manually pinned in RAM (high usage) -> protected, must NOT swap in.
    res[1 * experts + 0] = 1;
    usage[1 * experts + 0] = 0.0f;
    usage[1 * experts + 1] = 10.0f;
    prot[1 * experts + 1] = 1;

    // Layer 2: slot-limited layer -> all experts protected, must NOT swap.
    res[2 * experts + 0] = 2;
    usage[2 * experts + 0] = 0.0f;
    usage[2 * experts + 1] = 10.0f;
    for (int e = 0; e < experts; ++e) prot[2 * experts + e] = 1;

    SwapRanker ranker;
    std::vector<Swap> swaps;
    SwapRankInput in{layers, experts, usage, res, profile, peer, prot};
    ranker.across(in, 4, 8, 8, swaps);

    CHECK(swaps.size() == 1);
    CHECK(swaps[0].layer == 0 && swaps[0].in == 1);
    // Neither the pinned RAM expert (1, 1) nor any expert in limited layer 2 is touched.
    CHECK(swaps[0].lout != 2);
    CHECK(!(swaps[0].lout == 1 && swaps[0].out == 1));
}

}  // namespace

int main() {
    test_policy_parse();
    test_reset_policy_preserves_pins_and_caps();
    test_ranker_respects_protected_pins_and_caps_in_auto_mode();
    std::printf("expert_placement_test: all passed\n");
    return 0;
}
