#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core {

// Expert residency may cover fewer layers than the model. Keep global IDs for
// the residency tables and the file format; only the set of candidates changes.
struct ExpertLayerRange {
    int64_t begin = 0;
    int64_t end = -1;  // -1 is the whole model's upper bound

    constexpr int64_t upper(int64_t layers) const { return end == -1 ? layers : end; }
    constexpr bool valid(int64_t layers) const {
        return begin >= 0 && upper(layers) <= layers && begin < upper(layers);
    }
    constexpr bool contains(int64_t layer, int64_t layers) const {
        return layer >= begin && layer < upper(layers);
    }
    constexpr int64_t count(int64_t layers) const { return upper(layers) - begin; }
    constexpr bool restricted() const { return begin != 0 || end != -1; }

    void keep_ranked(std::vector<std::pair<int32_t, int32_t>>& rank, int64_t layers) const {
        if (!restricted()) return;
        rank.erase(std::remove_if(rank.begin(), rank.end(), [&](const auto& pair) {
            return !contains(pair.first, layers);
        }), rank.end());
    }
};

}  // namespace basalt::core
