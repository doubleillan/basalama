// Native byte geometry shared by the local mHC copy and the optional cut-20 payload.
#pragma once

#include "basalt/kernels/mhc.hpp"

namespace basalt::models::deepseek41 {

struct HcHandoffBytes {
    size_t residuals = 0, previous_mix = 0;
    constexpr size_t total() const noexcept { return residuals + previous_mix; }
};

// Local paths already sized these buffers before calling the hand-off. External callers validate shape first.
constexpr HcHandoffBytes hc_handoff_bytes(size_t rows, size_t width) noexcept {
    return {rows * kernels::kHcMult * width * sizeof(float), rows * kernels::kHcCoef * sizeof(float)};
}
constexpr int hc_handoff_mix_slot(int cut) noexcept { return (cut - 1) & 1; }

}  // namespace basalt::models::deepseek41
