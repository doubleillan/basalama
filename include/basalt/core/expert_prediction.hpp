#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::core {
// A wrong hint does not alter routing. Preserve one probe when the hit rate falls.
constexpr int expert_prediction_budget(int current, int hits, int tested, int capacity) {
    if (capacity <= 0) return 0;
    const int delta = tested <= 0 ? 0 : hits >= tested - hits ? 1 : -1;
    return std::clamp(current + delta, 1, capacity);
}
struct ExpertTransferKey {
    uint64_t round{};
    int layer{-1}, expert{-1};
    size_t bytes{};
    constexpr bool matches(uint64_t r, int l, int e, size_t n) const {
        return round == r && layer == l && expert == e && bytes != 0 && bytes == n;
    }
};
}  // namespace basalt::core
