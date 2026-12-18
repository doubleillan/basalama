#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

// Expert residency may cover fewer layers than the model, including multiple
// disjoint layer segments on the same PC (e.g. 1-2-3-1 or 1-2-1-3). Keep global
// IDs for the residency tables and file format; only the owned set changes.
struct ExpertLayerRange {
    int64_t begin = 0;
    int64_t end = -1;  // -1 is the whole model's upper bound
    std::vector<std::pair<int64_t, int64_t>> segments;

    int64_t upper(int64_t layers) const { return end == -1 ? layers : end; }

    bool valid(int64_t layers) const {
        if (segments.empty()) return begin >= 0 && upper(layers) <= layers && begin < upper(layers);
        int64_t prev = 0;
        for (const auto& [lo, hi] : segments) {
            if (lo < prev || hi <= lo || hi > layers) return false;
            prev = hi;
        }
        return true;
    }

    bool contains(int64_t layer, int64_t layers) const {
        if (segments.empty()) return layer >= begin && layer < upper(layers);
        for (const auto& [lo, hi] : segments) {
            if (layer >= lo && layer < hi) return true;
        }
        return false;
    }

    int64_t count(int64_t layers) const {
        if (segments.empty()) return upper(layers) - begin;
        int64_t total = 0;
        for (const auto& [lo, hi] : segments) total += hi - lo;
        return total;
    }

    bool restricted() const { return !segments.empty() || begin != 0 || end != -1; }

    std::string describe(int64_t layers) const {
        if (segments.empty()) {
            return "[" + std::to_string(begin) + "," + std::to_string(upper(layers)) + ")";
        }
        std::string out;
        for (size_t i = 0; i < segments.size(); ++i) {
            if (i > 0) out += ",";
            out += "[" + std::to_string(segments[i].first) + "," + std::to_string(segments[i].second) + ")";
        }
        return out;
    }

    void keep_ranked(std::vector<std::pair<int32_t, int32_t>>& rank, int64_t layers) const {
        if (!restricted()) return;
        rank.erase(std::remove_if(rank.begin(), rank.end(), [&](const auto& pair) {
            return !contains(pair.first, layers);
        }), rank.end());
    }
};

// Parse "lo0:hi0[,lo1:hi1,...]" into sorted, non-overlapping [lo, hi) segments.
// When n_layers > 0, also validates upper bounds against n_layers.
inline bool parse_network_segments(const std::string& spec, int64_t n_layers,
                                   std::vector<std::pair<int64_t, int64_t>>& out) {
    out.clear();
    if (spec.empty()) return false;
    size_t pos = 0;
    int64_t prev = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string item = comma == std::string::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
        const size_t colon = item.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= item.size() ||
            item.find(':', colon + 1) != std::string::npos) return false;
        auto parse_num = [](const std::string& s, int64_t& val) -> bool {
            if (s.empty()) return false;
            int64_t acc = 0;
            for (char c : s) {
                if (c < '0' || c > '9') return false;
                if (acc > 100000) return false;
                acc = acc * 10 + (c - '0');
            }
            val = acc;
            return true;
        };
        int64_t lo = -1, hi = -1;
        if (!parse_num(item.substr(0, colon), lo) || !parse_num(item.substr(colon + 1), hi)) return false;
        if (lo < prev || hi <= lo || (lo == 1) || (n_layers > 0 && hi > n_layers)) return false;
        out.emplace_back(lo, hi);
        prev = hi;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

}  // namespace basalt::core
