// A read-only DeepSeek41 IQ expert source for an explicitly assigned global layer range.
// Non-expert tensors, Engram and the stage scheduler are not part of this stream.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "models/deepseek41/expert_blob_io.hpp"

#include <functional>
#include <tuple>

namespace basalt::models::deepseek41 {

class GgufExpertStream {
public:
    using Reader = std::function<bool(int, int, ExpertBlobRead&)>;

    ~GgufExpertStream() {
        for (int fd : fds_) if (fd >= 0) platform::close_fd(fd);
    }
    GgufExpertStream(const GgufExpertStream&) = delete;
    GgufExpertStream& operator=(const GgufExpertStream&) = delete;

    // `lo` and `hi` are global layer IDs, half-open. A source file may expose an overlapping range, but callers
    // must give each stage its own disjoint assignment. Only owned role tensors are inspected / read by this stream.
    static std::shared_ptr<const GgufExpertStream> open(const GgufModel& model, int lo, int hi, std::string& err) {
        const auto& meta = model.meta();
        const MetaValue* arch = meta.get("general.architecture");
        const auto integer = [&](const char* key, uint64_t& to) {
            const MetaValue* value = meta.get(key);
            if (!value) return false;
            switch (value->type) {
                case MetaType::I8: case MetaType::I16: case MetaType::I32: case MetaType::I64:
                    if ((int64_t) value->u < 0) return false;
                    [[fallthrough]];
                case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64:
                    to = value->u;
                    return true;
                default: return false;
            }
        };
        uint64_t layers = 0, embd = 0, ff = 0, experts = 0;
        if (!arch || arch->type != MetaType::STRING || arch->s != "deepseek41" ||
            !integer("deepseek41.block_count", layers) || !layers || layers > 65536 ||
            !integer("deepseek41.embedding_length", embd) || !integer("deepseek41.expert_feed_forward_length", ff) ||
            !integer("deepseek41.expert_count", experts) || !experts || experts > INT32_MAX ||
            !embd || embd % 256 || !ff || ff % 256 || lo < 0 || hi <= lo || (uint64_t) hi > layers) {
            err = "deepseek41: invalid raw expert geometry or assigned range";
            return {};
        }
        constexpr auto first_key = "basalama.stage.first_layer", last_key = "basalama.stage.last_layer";
        if (meta.get(first_key) || meta.get(last_key)) {
            uint64_t first = 0, last = 0;
            if (!integer(first_key, first) || !integer(last_key, last) || first > last || last >= layers ||
                (uint64_t) lo < first || (uint64_t) hi - 1 > last) {
                err = "deepseek41: assigned expert range is outside the GGUF stage";
                return {};
            }
        }

        auto stream = std::shared_ptr<GgufExpertStream>(new GgufExpertStream);
        stream->lo_ = lo;
        stream->hi_ = hi;
        stream->model_layers_ = layers;
        stream->embd_ = embd;
        stream->ff_ = ff;
        stream->experts_ = experts;
        stream->fds_.assign(model.size(), -1);
        static constexpr const char* roles[] = {"gate", "up", "down"};
        std::vector<std::tuple<int, uint64_t, uint64_t>> extents;
        for (int layer = lo; layer < hi; ++layer) {
            std::array<ExpertRoleTensor, 3> tensors;
            for (size_t i = 0; i < tensors.size(); ++i) {
                size_t which = 0;
                const std::string key = "blk." + std::to_string(layer) + ".ffn_" + roles[i] + "_exps.weight";
                const TensorInfo* t = model.find(key, &which);
                if (!t || t->shape.size() != 3 || t->type > INT32_MAX || !deepseek_iq_block_bytes((int) t->type) ||
                    model.shard(which).is_virtual() || !model.in_bounds(*t, which)) {
                    err = "deepseek41: missing, unsupported, or truncated expert tensor " + key;
                    return {};
                }
                const GgufFile& shard = model.shard(which);
                int& fd = stream->fds_[which];
                if (fd < 0) fd = platform::open_fd_utf8(shard.path());
                if (fd < 0) {
                    err = "deepseek41: cannot open the file for " + key;
                    return {};
                }
                const uint64_t offset = shard.data_start() + t->offset, bytes = tensor_payload_bytes(*t);
                tensors[i] = {fd, (int) t->type, offset, bytes, shard.file_size(), {t->shape[0], t->shape[1], t->shape[2]}};
                extents.emplace_back(fd, offset, offset + bytes);
            }
            ExpertBlobRead checked;
            if (!plan_gguf_expert_read(tensors, embd, ff, experts, experts - 1, checked)) {
                err = "deepseek41: invalid native role layout at layer " + std::to_string(layer);
                return {};
            }
            stream->roles_.push_back(tensors);
        }
        std::sort(extents.begin(), extents.end());
        for (size_t i = 1; i < extents.size(); ++i) {
            if (std::get<0>(extents[i - 1]) == std::get<0>(extents[i]) &&
                std::get<1>(extents[i]) < std::get<2>(extents[i - 1])) {
                err = "deepseek41: overlapping raw expert tensors";
                return {};
            }
        }
        return stream;
    }

    // A tier sees local IDs. The callback keeps the descriptor owner alive without holding the GGUF header mappings.
    static Reader tier_reader(std::shared_ptr<const GgufExpertStream> source, int lo, int hi) {
        if (!source || lo < source->lo_ || hi <= lo || hi > source->hi_) return {};
        return [source = std::move(source), lo, hi](int layer, int expert, ExpertBlobRead& out) {
            out = {};
            return layer >= 0 && layer < hi - lo && source->plan(lo + layer, expert, out);
        };
    }

    bool matches_model(uint64_t layers, uint64_t embd, uint64_t ff, uint64_t experts) const {
        return model_layers_ == layers && embd_ == embd && ff_ == ff && experts_ == experts;
    }

    bool plan(int global_layer, int expert, ExpertBlobRead& out) const {
        out = {};
        if (global_layer < lo_ || global_layer >= hi_ || expert < 0) return false;
        return plan_gguf_expert_read(roles_[(size_t) (global_layer - lo_)], embd_, ff_, experts_, (uint64_t) expert, out);
    }

    bool layer_format(int global_layer, int& gu, int& down, uint64_t& blob_bytes) const {
        ExpertBlobRead first;
        if (!plan(global_layer, 0, first)) return false;
        const auto& roles = roles_[(size_t) (global_layer - lo_)];
        gu = roles[0].type;
        down = roles[2].type;
        blob_bytes = first.bytes;
        return true;
    }

private:
    GgufExpertStream() = default;
    int lo_ = 0, hi_ = 0;
    uint64_t model_layers_ = 0, embd_ = 0, ff_ = 0, experts_ = 0;
    std::vector<std::array<ExpertRoleTensor, 3>> roles_;
    std::vector<int> fds_;
};

}  // namespace basalt::models::deepseek41
