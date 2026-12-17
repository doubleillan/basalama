// src/models/qwen35/adapter.hpp - the qwen35 (Qwen3.5-family dense hybrid) adapter.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/qwen35/stage_layout.hpp"

#include <memory>

namespace basalt::models::qwen35 {
std::unique_ptr<model::ModelAdapter> make_adapter();
/// The routed-expert variant (`qwen35moe`: the same hybrid layers with a routed-expert FFN), registered as `qwen35moe` from this library.
std::unique_ptr<model::ModelAdapter> make_moe_adapter();
/// Plans and owns the individual GPU weight allocations for one process. Does not attach a session or enable a worker
/// endpoint. Full-model make_adapter() continues using its existing load and draft behavior.
std::unique_ptr<model::LoadedModel> make_stage_weight_planner(StageRole role, int cut);
}  // namespace basalt::models::qwen35
