#pragma once

#include <optional>

namespace basalt::models::gemma4 {

enum class StageRole { Solo, Front, Rear };

/// Internal dense text layout. This does not advertise a live stage endpoint.
struct StageLayout {
    int lo = 0, hi = 0;
    StageRole role = StageRole::Solo;

    constexpr bool split() const noexcept { return role != StageRole::Solo; }
    constexpr bool embedding() const noexcept { return role != StageRole::Rear; }
    constexpr bool head() const noexcept { return role != StageRole::Front; }

    static constexpr std::optional<StageLayout> make(StageRole role, int layers, int cut) noexcept {
        if (layers <= 0) return std::nullopt;
        if (role == StageRole::Solo)
            return cut == 0 ? std::optional<StageLayout>{StageLayout{0, layers, role}} : std::nullopt;
        if (cut <= 0 || cut >= layers) return std::nullopt;
        if (role == StageRole::Front) return StageLayout{0, cut, role};
        if (role == StageRole::Rear) return StageLayout{cut, layers, role};
        return std::nullopt;
    }
};

}  // namespace basalt::models::gemma4
