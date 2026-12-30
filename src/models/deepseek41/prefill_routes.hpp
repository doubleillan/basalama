// src/models/deepseek41/prefill_routes.hpp - stable host grouping of a prompt chunk's (token, slot) pairs.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::kernels::cpu {
struct NativeFmt;
}

namespace basalt::models::deepseek41::prefillp {

// A shared projection may leave one complete input in the routed token buffer.
// If both projections use the same packing the gate already supplies the up input.
struct InputPlan {
    bool same, keep_gate, keep_up;
};
InputPlan plan_inputs(int rows, int gate_type, int up_type, int routed_type);

// CPU experts share one activation per distinct token. Jobs retain their insertion-order slots.
// A contiguous interval can arrive in token order directly, otherwise gather into slot order.
class CpuInputs {
public:
    void reset(int tokens) {
        slots_.assign((size_t) tokens, -1);
        tokens_.clear();
        first_ = tokens;
        last_ = -1;
    }
    int32_t add(int32_t t) {
        int32_t& slot = slots_[(size_t) t];
        if (slot < 0) {
            slot = (int32_t) tokens_.size();
            tokens_.push_back(t);
            first_ = std::min(first_, t);
            last_ = std::max(last_, t);
        }
        return slot;
    }
    size_t size() const { return tokens_.size(); }
    bool contiguous() const { return !tokens_.empty() && (size_t) (last_ - first_ + 1) == size(); }
    size_t source(size_t slot) const { return contiguous() ? (size_t) (tokens_[slot] - first_) : slot; }

    // Gather directly into disjoint pinned rows. Quantize them all before any CPU job writes its output.
    bool read(const float* x, size_t width, size_t room, float* host, void* stream);
    void quantize(const kernels::cpu::NativeFmt& fmt, const float* host, uint8_t* activations) const;

private:
    int32_t first_ = 0, last_ = -1;
    std::vector<int32_t> slots_, tokens_;
    std::vector<const void*> sources_;
    std::vector<void*> destinations_;
    std::vector<size_t> lengths_;
};

// One workspace per PrefillFfn. The spans are consumed on the host before grouping the next layer.
// Only the derived token and scatter maps are used by the asynchronous copies.
class ExpertRows {
public:
    bool group(std::span<const int32_t> ids, int experts) {
        if (experts <= 0 || ids.size() > INT32_MAX) return false;
        offsets_.assign((size_t) experts + 1, 0);
        for (int32_t e : ids) {
            if (e < 0 || e >= experts) return false;
            ++offsets_[(size_t) e];
        }
        // Inclusive counts are the ends of the buckets. Filling backwards leaves their starts in
        // the same array and preserves increasing pair order, including repeated ids in one token.
        for (size_t i = 1; i < offsets_.size(); ++i) offsets_[i] += offsets_[i - 1];
        pairs_.resize(ids.size());
        for (size_t p = ids.size(); p > 0; --p) {
            const size_t e = (size_t) ids[p - 1];
            pairs_[(size_t) --offsets_[e]] = (int32_t) (p - 1);
        }
        return true;
    }

    std::span<const int32_t> operator[](size_t e) const {
        return std::span<const int32_t>(pairs_).subspan((size_t) offsets_[e], (size_t) (offsets_[e + 1] - offsets_[e]));
    }

private:
    std::vector<int32_t> offsets_, pairs_;
};

}  // namespace basalt::models::deepseek41::prefillp
