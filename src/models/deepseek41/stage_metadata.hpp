// A 1214 GGUF may carry three trailing zero entries for auxiliary layers.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "models/deepseek41/stage_handoff.hpp"

namespace basalt::models::deepseek41::stage_meta {

inline constexpr uint64_t kMaxRecipeBytes = 256 * 1024;
inline constexpr int kVocab = 129280;

inline bool private_manifest(const core::ModelFile& manifest, double role, double cut) {
    if ((role != 1 && role != 2) || (cut != stage_handoff::kStageCut && cut != stage_handoff::kCacheStageCut)) return false;
    const core::Json* source = manifest.meta().get("stage_source");
    const auto* recipe = manifest.find("stage.recipe");
    const auto* map = manifest.find("stage.token_map");
    return source && source->is_string() && !source->s.empty() && recipe &&
        recipe->bytes && recipe->bytes <= kMaxRecipeBytes &&
        (role == 2 || (map && map->bytes == kVocab * sizeof(int32_t)));
}

inline bool unsigned_integer(const MetaValue& v) {
    switch (v.type) {
        case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64: return true;
        case MetaType::I8: case MetaType::I16: case MetaType::I32: case MetaType::I64: return (int64_t) v.u >= 0;
        default: return false;
    }
}

inline std::optional<std::vector<int>> compression_ratios(const MetaValue* raw) {
    constexpr int layers = stage_handoff::kStageLayers, ratio_boundary = 20;
    if (!raw || raw->type != MetaType::ARRAY || (raw->count != layers && raw->count != layers + 3) ||
        raw->items.size() != raw->count) return std::nullopt;
    std::vector<int> ratios;
    ratios.reserve(layers);
    for (size_t il = 0; il < raw->items.size(); ++il) {
        const int want = il < 2 || il >= layers ? 0 : il < ratio_boundary ? 2 : 1;
        const MetaValue& v = raw->items[il];
        if (!unsigned_integer(v) || v.u != (uint64_t) want) return std::nullopt;
        if (il < layers) ratios.push_back(want);
    }
    return ratios;
}

}  // namespace basalt::models::deepseek41::stage_meta
