// Exact per-token replica tail validation, before a byte is uploaded to CUDA.
#pragma once

#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/stage_handoff.hpp"

namespace basalt::models::deepseek41::stage_cache {
using Tail = stage_handoff::CacheDelta;
static_assert(Tail::kSelectedCount == kTopK && Tail::kCandidateCount == kMaxCandBlocks);
static_assert(Tail::kIndexKeyOffset - Tail::kLatentOffset == comp_row_bytes(CacheFormat::Fp16));
static_assert(Tail::kSelectedOffset - Tail::kIndexKeyOffset == idx_row_bytes(CacheFormat::Fp16));
static_assert(ctxp::replica_source(31) == 20 && ctxp::replica_source(11) == 8);

// After reset, no row from the old sequence is logically valid. stage_positions sets
// each reader's visible limit to pos + 1; each row 0..pos must have been replaced first.
class ReplicaCursor {
public:
    bool ready(int64_t pos, int rows = 1) const {
        return rows > 0 && pos == next_ && pos <= stage_handoff::kMaxContext - rows;
    }
    bool commit(int64_t pos, int rows = 1) {
        if (!ready(pos, rows)) return false;
        next_ += rows;
        return true;
    }
    void reset() { next_ = 0; }
private:
    int64_t next_ = 0;
};

inline int32_t word(std::span<const uint8_t> tail, size_t off) {
    int32_t v;
    std::memcpy(&v, tail.data() + off, sizeof(v));
    return v;
}

inline bool valid(std::span<const uint8_t> tail, int64_t pos, int ratio = 1) {
    if ((ratio != 1 && ratio != 2) || pos < 0 || pos >= stage_handoff::kMaxContext ||
        tail.size() != (ratio == 1 ? Tail::kBytes : Tail::kCandidateCountOffset)) return false;
    const int64_t visible = (pos + 1) / ratio;

    // sparse_mqa reads all selected slots (-1 is padding); the level-2 indexer
    // uses the candidate count as a limit. Both kernel outputs are ascending IDs.
    int32_t prev = -1;
    bool padded = false;
    for (int j = 0; j < Tail::kSelectedCount; ++j) {
        const auto id = word(tail, Tail::kSelectedOffset + size_t(j) * sizeof(int32_t));
        if (id == -1) padded = true;
        else if (padded || id <= prev || id >= visible) return false;
        else prev = id;
    }
    if (ratio == 2) return true;
    constexpr int block = IndexerArgs{}.block_size;
    const int64_t blocks = (visible + block - 1) / block;
    const int32_t count = word(tail, Tail::kCandidateCountOffset);
    if (count < 0 || count > Tail::kCandidateCount || count > blocks) return false;
    prev = -1;
    for (int j = 0; j < Tail::kCandidateCount; ++j) {
        const auto id = word(tail, Tail::kCandidateIdsOffset + size_t(j) * sizeof(int32_t));
        if (j >= count) {
            if (id != -1) return false;
        } else if (id <= prev || id >= blocks) return false;
        else prev = id;
    }
    return true;
}

// A ratio-two group that straddles frames is copied only in the frame that finishes it.
struct Rows {
    int64_t pos;
    int count;
    int ratio;

    constexpr size_t stride() const { return ratio == 1 ? Tail::kBytes : Tail::kCandidateCountOffset; }
    constexpr int64_t first_cache_row() const { return pos / ratio; }
    constexpr int first_complete() const { return ratio - 1 - (int) (pos % ratio); }
    constexpr int complete_count() const { return (int) ((pos + count) / ratio - first_cache_row()); }

    bool fits(size_t bytes) const {
        return (ratio == 1 || ratio == 2) && count > 0 && count <= stage_handoff::kBatchRows &&
               pos >= 0 && pos <= stage_handoff::kMaxContext - count && bytes == stride() * count;
    }
    bool validate(std::span<const uint8_t> bytes) const {
        if (!fits(bytes.size())) return false;
        for (int t = 0; t < count; ++t)
            if (!valid(bytes.subspan(t * stride(), stride()), pos + t, ratio)) return false;
        return true;
    }
};

}  // namespace basalt::models::deepseek41::stage_cache
