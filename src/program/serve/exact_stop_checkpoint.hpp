// Exact, same-process continuation evidence. It never restores or recomputes KV.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::program::serve {

class ExactStopCheckpoint {
public:
    struct Binding {
        uint64_t request = 0;
        uint64_t epoch = 0;   // the unchanged resident native session's KV generation
        int slot = -1;       // initially only the dedicated solo session
        bool control_vector = true;

        bool operator==(const Binding&) const = default;
    };

    // The verifier commits each window's *inputs*, not the last output it
    // picked. The only resumable boundary is exactly prompt+emitted[:-1].
    bool capture(Binding binding, bool deliberately_stopped, bool live_resident,
                 std::span<const int32_t> prompt, std::span<const int32_t> emitted,
                 std::span<const int32_t> committed, std::size_t original_prompt_tokens = 0) {
        clear();
        if (binding.request == 0 || binding.epoch == 0 || binding.slot != -1 ||
            !deliberately_stopped || !live_resident || prompt.empty() || emitted.empty() ||
            original_prompt_tokens > prompt.size() ||
            committed.size() < prompt.size() || committed.size() - prompt.size() != emitted.size() - 1)
            return false;
        if (!std::equal(prompt.begin(), prompt.end(), committed.begin()) ||
            !std::equal(emitted.begin(), emitted.end() - 1, committed.begin() + prompt.size()))
            return false;
        all_ids_.assign(committed.begin(), committed.end());
        all_ids_.push_back(emitted.back());
        binding_ = binding;
        prompt_n_ = original_prompt_tokens ? original_prompt_tokens : prompt.size();
        return true;
    }

    bool matches(Binding binding, bool live_resident, std::span<const int32_t> expected,
                 std::span<const int32_t> committed) const {
        if (!live_resident || empty() || binding != binding_ ||
            expected.size() != all_ids_.size() || committed.size() != all_ids_.size() - 1)
            return false;
        return std::equal(expected.begin(), expected.end(), all_ids_.begin()) &&
               std::equal(committed.begin(), committed.end(), all_ids_.begin());
    }

    bool empty() const { return all_ids_.empty(); }
    Binding binding() const { return binding_; }
    std::size_t prompt_tokens() const { return prompt_n_; }
    std::size_t committed_tokens() const { return empty() ? 0 : all_ids_.size() - 1; }
    int32_t next_input() const { return empty() ? -1 : all_ids_.back(); }

    void clear() {
        all_ids_.clear();
        binding_ = {};
        prompt_n_ = 0;
    }

private:
    Binding binding_{};
    std::size_t prompt_n_ = 0;
    std::vector<int32_t> all_ids_;
};

} // namespace basalt::program::serve
