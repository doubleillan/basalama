// Commands exchanged on the private child pipe. All indices are absolute in the wire format.
#pragma once

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

struct ExpertPlacement {
    struct Layer {
        int gpu = -1, ram = -1, file = -1;
        uint64_t token = 0;

        // A per-layer override suspends automatic exchanges until all limits are cleared.
        bool limited() const { return gpu >= 0 || ram >= 0 || file >= 0; }
    };
    struct Request {
        std::string op, pattern, mask;
        int layer = -1, win = 0, misses = 0, order = -1;
        bool policy_auto = false;
        Layer caps;
        std::string parse(const std::string& command, int layers, int width) {
            std::istringstream in(command);
            std::string extra;
            in >> op;
            if (op == "POLICY") {
                std::string first;
                if (!(in >> first)) return "invalid swap policy";
                if (first == "AUTO") {
                    if (in >> extra) return "invalid swap policy";
                    policy_auto = true;
                    return {};
                }
                std::istringstream nums(first);
                if (!(nums >> win) || !(nums.eof()) || !(in >> misses >> order) ||
                    win < 1 || win > 4096 || misses < 1 || misses > 16 ||
                    (order != 0 && order != 1) || in >> extra) return "invalid swap policy";
            } else if (op == "SET") {
                if (!(in >> layer >> caps.gpu >> caps.ram >> caps.file >> pattern >> mask) || in >> extra ||
                    layer < 0 || layer >= layers || (int)pattern.size() != width || mask.size() != pattern.size() ||
                    pattern.find_first_not_of("0123") != std::string::npos ||
                    mask.find_first_not_of("01") != std::string::npos) return "invalid expert placement";
                for (int cap : {caps.gpu, caps.ram, caps.file})
                    if (cap < -1 || cap > width) return "invalid slot limit";
                int counts[4] = {};
                for (char c : pattern) ++counts[c - '0'];
                if ((caps.gpu >= 0 && counts[0] + counts[3] > caps.gpu) ||
                    (caps.ram >= 0 && counts[1] > caps.ram) ||
                    (caps.file >= 0 && counts[2] > caps.file)) return "layer slot limit exceeded";
            } else if (op != "SYNC" || in >> extra) return "unknown placement command";
            return {};
        }
    };

    int win = 4, misses = 2;
    bool cpu_first = true, active = false, policy_active = false;
    std::vector<Layer> layers;
    std::vector<std::vector<uint64_t>> history;
    std::vector<uint64_t> last;
    std::vector<uint8_t> pinned;
    std::vector<uint8_t> priority;
    std::vector<std::pair<int, int>> pending;

    void open(int n_layers, int width) {
        if (active) return;
        const size_t n = (size_t)n_layers * width;
        layers.resize(n_layers);
        last.resize(n);
        history.resize(n);
        pinned.resize(n);
        priority.resize(width);
        active = true;
    }

    void configure(const Request& r) {
        win = r.win;
        misses = r.misses;
        cpu_first = r.order != 0;
        policy_active = true;
        for (auto& h : history) h.clear();
    }

    // Return to the engine's default automatic swap mode while keeping manual pins and layer caps.
    void reset_policy() {
        policy_active = false;
        win = 4;
        misses = 2;
        cpu_first = true;
        for (auto& h : history) h.clear();
        std::fill(priority.begin(), priority.end(), (uint8_t) 0);
        pending.clear();
    }

    // True when automatic promotion/exchange must not touch (layer, expert)
    // because the layer has explicit slot caps or the expert is manually pinned.
    bool auto_blocked(int layer, int expert, int width) const {
        if (!active) return false;
        if (layer < 0 || (size_t)layer >= layers.size()) return false;
        if (layers[(size_t)layer].limited()) return true;
        if (expert < 0 || width <= 0) return false;
        const size_t idx = (size_t)layer * (size_t)width + (size_t)expert;
        return idx < pinned.size() && pinned[idx] != 0;
    }

    bool admit(size_t index, uint64_t token) {
        if (pinned[index]) return false;
        if (misses == 1) return true;
        auto& h = history[index];
        while (!h.empty() && h.front() + win <= token) h.erase(h.begin());
        if (h.empty() || h.back() != token) h.push_back(token);
        if ((int)h.size() < misses) return false;
        h.clear();
        return true;
    }
};

}  // namespace basalt::core
