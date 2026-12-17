// Literal control token edits for single-row decode. No tokenizer or text
// templates belong here: the caller owns the exact user-token sequence.
#pragma once

#include <charconv>
#include <cstdio>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::program::serve {

struct LiveLine {
    uint64_t id{};
    std::string_view body;
};

inline std::optional<LiveLine> live_line(std::string_view tail) {
    const std::size_t gap = tail.find(' ');
    if (gap == std::string_view::npos || gap == 0 || gap + 1 == tail.size()) return std::nullopt;
    uint64_t id = 0;
    const auto [ptr, ec] = std::from_chars(tail.data(), tail.data() + gap, id);
    if (ec != std::errc{} || ptr != tail.data() + gap || id == 0) return std::nullopt;
    return LiveLine{id, tail.substr(gap + 1)};
}

struct LiveInput {
    static constexpr std::size_t kMaxTokens = 128;
    uint64_t edit = 0;
    bool force = false;
    std::vector<int32_t> ids;
};

inline void emit_live_input(uint64_t job, uint64_t edit, const char* state,
                            std::size_t committed, std::size_t total, const char* detail) {
    std::printf("CONTROL_INPUT %llu %llu %s %zu %zu %s\n", (unsigned long long) job,
                (unsigned long long) edit, state, committed, total, detail);
    std::fflush(stdout);
}

inline std::optional<LiveInput> parse_live_input(std::string_view action, int64_t vocab) {
    const bool force = action.starts_with("FORCE ");
    if (!force && !action.starts_with("INPUT ")) return std::nullopt;
    const auto req = live_line(action.substr(6));
    if (!req) return std::nullopt;
    LiveInput edit{req->id, force, {}};
    auto csv = req->body;
    while (!csv.empty() && edit.ids.size() < LiveInput::kMaxTokens) {
        const auto comma = csv.find(',');
        const auto field = csv.substr(0, comma);
        int32_t id = -1;
        const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), id);
        if (error != std::errc{} || end != field.data() + field.size() || id < 0 || id >= vocab)
            return std::nullopt;
        edit.ids.push_back(id);
        if (comma == std::string_view::npos) return edit;
        csv.remove_prefix(comma + 1);
    }
    return std::nullopt;
}

// At a decode boundary the current head isn't committed yet. Choosing a
// forced next head is not application success; only committing it is.
class LiveInputTape {
    LiveInput edit_;
    std::size_t chosen_ = 0, committed_ = 0;
public:
    explicit LiveInputTape(LiveInput edit) : edit_(std::move(edit)) {}

    std::optional<int32_t> next_head() const {
        return chosen_ < edit_.ids.size() ? std::optional<int32_t>{edit_.ids[chosen_]} : std::nullopt;
    }
    void chose_next() { ++chosen_; }
    bool committed_head(int32_t head) {
        if (committed_ == chosen_) return true;   // first head, from the preceding model decode
        if (edit_.ids[committed_] != head) return false;
        ++committed_;
        return true;
    }
    uint64_t id() const { return edit_.edit; }
    std::size_t tally() const { return committed_; }
    std::size_t size() const { return edit_.ids.size(); }
    bool done() const { return committed_ == edit_.ids.size(); }
};

} // namespace basalt::program::serve
