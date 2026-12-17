// Architecture-local range ownership for a dense qwen35 network weight plan.
#pragma once

#include <charconv>
#include <optional>
#include <string_view>

namespace basalt::models::qwen35 {

enum class StageRole { Front = 1, Rear = 2 };

struct StageLayout {
    int begin;
    int end;
    StageRole role;

    static std::optional<StageLayout> split(StageRole role, int cut, int layers) {
        if (cut <= 0 || cut >= layers) return std::nullopt;
        if (role == StageRole::Front) return StageLayout{0, cut, role};
        if (role == StageRole::Rear) return StageLayout{cut, layers, role};
        return std::nullopt;
    }

    bool owns_layer(int id) const { return begin <= id && id < end; }
    bool owns_embedding() const { return role == StageRole::Front; }
    bool owns_head() const { return role == StageRole::Rear; }

    // Embeddings are allocated separately from this weight block (possibly mapped host RAM). Quant scales live with
    // their matrix; draft weights, vision tensors and tensors of another stage never enter its CUDA weight block.
    bool owns_block_tensor(std::string_view name) const {
        if (name.starts_with("blk.")) {
            name.remove_prefix(4);
            const auto dot = name.find('.');
            if (dot == std::string_view::npos || dot == 0 || dot + 1 == name.size() || name.front() < '0' || name.front() > '9' ||
                (dot > 1 && name.front() == '0') || name[dot + 1] == '.') return false;
            int id = -1;
            const auto last = name.data() + dot;
            const auto r = std::from_chars(name.data(), last, id);
            return r.ec == std::errc{} && r.ptr == last && owns_layer(id) &&
                   !name.substr(dot + 1).starts_with("nextn.");
        }
        return owns_head() && (name == "output_norm.weight" || name == "output.weight" ||
                               name == "output.scale" || name == "output.input_scale");
    }
};

}  // namespace basalt::models::qwen35
