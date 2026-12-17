// Local-file binding for the DeepSeek 1214 device-tensor recipe and its staged load items.
// It is not a model pack, capability declaration, allocation, KV engine or worker.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "models/deepseek41/stage_handoff.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string_view>

namespace basalt::models::deepseek41 {

enum class StageEnd { Front, Rear };

class StageDeviceReader {
public:
    struct Tensor {
        // An absolute offset in a bound raw GGUF file, never the planned packed-section position.
        uint64_t file_offset = 0, bytes = 0, device_bytes = 0;
        uint32_t type = 0, device_type = 0;
        size_t shard = 0;
        std::vector<uint64_t> shape;
    };

    ~StageDeviceReader() {
        for (int fd : fds_) if (fd >= 0) platform::close_fd(fd);
    }
    StageDeviceReader(const StageDeviceReader&) = delete;
    StageDeviceReader& operator=(const StageDeviceReader&) = delete;

    /// Descriptor supplies no paths. The caller opens a trusted local raw model; file bytes and all
    /// offsets/type/shape are then validated against its directory. Its files must remain unmodified
    /// while bound. Successful binding is not proof of complete native model/kernel compatibility.
    static std::unique_ptr<StageDeviceReader> bind(const GgufModel& model, StageEnd role,
                                                  std::string_view descriptor, std::string& err,
                                                  int cut = stage_handoff::kStageCut) {
        using core::Json;
        err.clear();
        auto fail = [&](std::string why) -> std::unique_ptr<StageDeviceReader> {
            err = "deepseek41 stage device extents: " + std::move(why);
            return {};
        };
        const bool front = role == StageEnd::Front;
        if (cut != stage_handoff::kStageCut && cut != stage_handoff::kCacheStageCut) return fail("unsupported cut");
        const int lo = front ? 0 : cut, hi = front ? cut : stage_handoff::kStageLayers;
        constexpr size_t kMaxDescriptor = 256 * 1024;  // current recipe < 100 KiB
        Json root;
        std::string why;
        if (descriptor.empty() || descriptor.size() > kMaxDescriptor ||
            !core::parse_json(descriptor.data(), descriptor.size(), root, why) || !root.is_object())
            return fail("invalid descriptor" + (why.empty() ? "" : ": " + why));
        uint64_t begin = 0, end = 0;
        const Json* schema = root.get("format"), *endp = root.get("role"),
                  *files = root.get("shard_sizes"), *tensors = root.get("tensors");
        if (!schema || !schema->is_string() || schema->s != "deepseek1214-device-extents-v1" ||
            !endp || !endp->is_string() || endp->s != (front ? "front" : "rear") ||
            !get_u(root.get("begin"), begin) || begin != (uint64_t) lo ||
            !get_u(root.get("end"), end) || end != (uint64_t) hi ||
            !files || !files->is_array() || files->count != model.size() || files->items.size() != model.size() ||
            !tensors || !tensors->is_object() || tensors->members.empty() || tensors->members.size() > 800)
            return fail("invalid schema, role, shard count or tensor list");

        const MetaValue* arch = model.meta().get("general.architecture");
        uint64_t layers = 0, width = 0, first = 0, last = 0;
        if (!arch || arch->type != MetaType::STRING || arch->s != "deepseek41" ||
            !meta_u(model, "deepseek41.block_count", layers) || layers != 40 ||
            !meta_u(model, "deepseek41.embedding_length", width) || width != 5120 ||
            !meta_u(model, "basalama.stage.first_layer", first) || first > (uint64_t) lo ||
            !meta_u(model, "basalama.stage.last_layer", last) || last < (uint64_t) hi - 1 || last >= layers)
            return fail("raw GGUF geometry or physical stage is incompatible");

        size_t expected = 0;
        for (size_t i = 0; i < model.size(); ++i) {
            const auto& shard = model.shard(i);
            uint64_t size = 0;
            if (shard.is_virtual() || !get_u(&files->items[i], size) || size != shard.file_size())
                return fail("raw shard size mismatch or non-file view");
            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            for (const auto& t : shard.tensors()) {
                const uint64_t n = tensor_payload_bytes(t);
                if (!n || !model.in_bounds(t, i)) return fail("invalid source tensor bounds: " + t.name);
                ranges.emplace_back(t.offset, t.offset + n);
                if (owned_name(t.name, role, cut)) {
                    if (!tensors->get(t.name)) return fail("missing owned tensor: " + t.name);
                    ++expected;
                }
            }
            std::sort(ranges.begin(), ranges.end());
            for (size_t j = 1; j < ranges.size(); ++j)
                if (ranges[j].first < ranges[j - 1].second)
                    return fail("overlapping raw tensor extents");
        }
        if (!front && (!tensors->get("output.weight") || !tensors->get("output_norm.weight")))
            return fail("rear output tensors missing");
        if (expected != tensors->members.size()) return fail("unknown or unowned tensor in the plan");

        auto reader = std::unique_ptr<StageDeviceReader>(new StageDeviceReader);
        reader->fds_.assign(model.size(), -1);
        for (const auto& [name, record] : tensors->members) {
            if (!owned_name(name, role, cut) || !record.is_object()) return fail("unowned or malformed tensor: " + name);
            uint64_t id = 0, type = 0, off = 0, bytes = 0;
            if (!get_u(record.get("shard"), id) || id >= model.size() ||
                !get_u(record.get("type_id"), type) || !get_u(record.get("offset"), off) ||
                !get_u(record.get("bytes"), bytes) || !bytes)
                return fail("invalid tensor number: " + name);
            size_t original_id = 0;
            const auto* original = model.find(name, &original_id);
            const Json* shape = record.get("shape");
            if (!original || original_id != id || original->type != type || !shape || !shape->is_array() ||
                shape->items.size() != original->shape.size() || shape->count != shape->items.size() ||
                off != model.shard((size_t) id).data_start() + original->offset || bytes != tensor_payload_bytes(*original))
                return fail("descriptor differs from the raw directory: " + name);
            for (size_t i = 0; i < shape->items.size(); ++i) {
                uint64_t dim = 0;
                if (!get_u(&shape->items[i], dim) || dim != original->shape[i])
                    return fail("descriptor shape differs from the raw directory: " + name);
            }
            const bool widen = original->type == 30 && name.ends_with(".ffn_gate_inp.weight");
            if (widen && bytes > UINT64_MAX / 2) return fail("router size overflow: " + name);
            reader->tensors_.emplace(name, Tensor{off, bytes, widen ? bytes * 2 : bytes, original->type,
                                                 widen ? 0u : original->type, (size_t) id, original->shape});
        }
        // No handles opened for unrelated shards, no model byte read, no device/weight allocation here.
        for (const auto& [name, t] : reader->tensors_) {
            int& fd = reader->fds_[t.shard];
            if (fd < 0) fd = platform::open_fd_utf8(model.shard(t.shard).path());
            if (fd < 0) return fail("cannot bind local file for " + name);
        }
        return reader;
    }

    const Tensor* find(std::string_view name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    const auto& device_tensors() const { return tensors_; }

    /// Read original file bytes into caller-owned storage. No ownership, type conversion or larger
    /// output allocation is implicit. Errors before I/O do not touch the output, IO failures may.
    bool read(std::string_view name, std::span<uint8_t> out, std::string& err) const {
        const Tensor* t = find(name);
        if (!t || out.size() != t->bytes) {
            err = "deepseek41 stage device extents: unowned tensor or wrong output size";
            return false;
        }
        if (!platform::pread_all(fds_[t->shard], out.data(), t->bytes, t->file_offset)) {
            err = "deepseek41 stage device extents: local tensor read failed";
            return false;
        }
        return true;
    }

    /// Queue one raw GGUF range using the standard core::LoadPlan interface. The reader and the
    /// caller-owned device allocation must outlive placement. No allocation, copy or file I/O here.
    /// The plan concept also permits a CPU-only recorder in tests, without linking a CUDA loader.
    template <class Plan>
    bool enqueue_device(std::string_view name, void* device_ptr, uint64_t bytes, int device,
                        Plan& plan, std::string& err) const {
        err.clear();
        const Tensor* t = find(name);
        if (!t || !device_ptr || device < 0 || bytes != t->device_bytes) {
            err = "deepseek41 stage device extents: unowned tensor or wrong device allocation";
            return false;
        }
        core::LoadItem item;
        item.file = plan.file_fd(fds_[t->shard]);
        item.off = t->file_offset;
        item.bytes = t->bytes;
        item.dev = device_ptr;
        item.device = device;
        item.conv = t->device_type != t->type ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        plan.add(item);
        return true;
    }

private:
    StageDeviceReader() = default;

    static bool get_u(const core::Json* value, uint64_t& out) {
        if (!value || value->type != core::Json::Type::Int || value->neg) return false;
        out = value->u64();
        return true;
    }

    static bool meta_u(const GgufModel& model, const char* name, uint64_t& out) {
        const auto* value = model.meta().get(name);
        if (!value) return false;
        switch (value->type) {
            case MetaType::I8: case MetaType::I16: case MetaType::I32: case MetaType::I64:
                if ((int64_t) value->u < 0) return false;
                [[fallthrough]];
            case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64:
                out = value->u;
                return true;
            default: return false;
        }
    }

    static bool owned_name(std::string_view name, StageEnd role, int cut) {
        if (name == "output.weight" || name == "output_norm.weight") return role == StageEnd::Rear;
        if (!name.starts_with("blk.")) return false;
        name.remove_prefix(4);
        const size_t dot = name.find('.');
        if (dot == std::string_view::npos || dot == 0 || (dot > 1 && name[0] == '0')) return false;
        uint32_t layer = 0;
        const auto n = std::from_chars(name.data(), name.data() + dot, layer);
        if (n.ec != std::errc{} || n.ptr != name.data() + dot || layer >= 40 ||
            ((layer >= (uint32_t) cut) != (role == StageEnd::Rear)))
            return false;
        const auto suffix = name.substr(dot + 1);
        // Keep in step with the verified text-only _LAYOUT in deepseek_stage_weights.py.
        static constexpr std::string_view kNames[] = {
            "attn_norm.weight", "attn_kv.weight", "attn_kv_a_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
            "attn_q_b.weight", "attn_output_a.weight", "attn_output_b.weight", "attn_sinks.weight", "ffn_norm.weight",
            "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
            "ffn_down_shexp.weight", "hc_attn_fn.weight", "hc_ffn_fn.weight", "hc_attn_base.weight",
            "hc_ffn_base.weight", "hc_attn_scale.weight", "hc_ffn_scale.weight", "engram_gate.weight",
            "engram_kv.weight", "attn_compressor_kv.weight", "attn_compressor_gate.weight", "attn_compressor_norm.weight",
            "indexer.attn_k.weight", "indexer.k_norm.weight", "indexer.attn_q_b.weight", "indexer.proj.weight",
        };
        // Engram projections only exist in the front's layers 1 and 14 in this variant.
        if ((suffix == "engram_kv.weight" || suffix == "engram_gate.weight") && layer != 1 && layer != 14) return false;
        return std::find(std::begin(kNames), std::end(kNames), suffix) != std::end(kNames);
    }

    std::map<std::string, Tensor, std::less<>> tensors_;
    std::vector<int> fds_;
};

}   // namespace basalt::models::deepseek41
