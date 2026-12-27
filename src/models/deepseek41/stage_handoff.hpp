// The DeepSeek41 1214 stage payload and cursor. Not a loader or an inference entry point.
#pragma once

#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/handoff_layout.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>

namespace basalt::models::deepseek41::stage_handoff {

inline constexpr int kStageCut = 20, kStageLayers = 40, kWidth = 5120;
inline constexpr int kBatchRows = prefillp::kShortChunk;  // endpoints may take smaller internal chunks
inline constexpr int kCacheStageCut = 31;  // original cache-enabled preset
// The CLI supplies doubles. Reject fractional boundaries before narrowing.
constexpr bool supported_cut(double cut) noexcept {
    return cut >= 1 && cut < kStageLayers && cut == static_cast<int>(cut);
}
constexpr bool needs_cache(int cut) noexcept { return ctxp::replica_source(cut) >= 0; }
inline constexpr size_t kEngramBytes = 24 * 144;  // 24 IQ4_NL rows of 256 values per Engram layer
constexpr size_t engram_bytes(int cut) { return ((cut <= 1) + (cut <= 14)) * kEngramBytes; }
inline constexpr int64_t kMinContext = 1024, kMaxContext = 1048576;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && std::endian::native == std::endian::little);

// Wire offsets relative to the end of the mHC row. Indices are signed LE i32.
struct CacheDelta {
    static constexpr int kSelectedCount = 512, kCandidateCount = 2048;
    static constexpr size_t kLatentOffset = 0;      // producer, 512 FP16 lanes
    static constexpr size_t kIndexKeyOffset = kLatentOffset + 512 * 2;  // producer, 128 FP16 lanes
    static constexpr size_t kSelectedOffset = kIndexKeyOffset + 128 * 2;  // last front indexer, padded with -1
    static constexpr size_t kCandidateCountOffset = kSelectedOffset + kSelectedCount * sizeof(int32_t);
    static constexpr size_t kCandidateIdsOffset = kCandidateCountOffset + sizeof(int32_t);
    static constexpr size_t kBytes = kCandidateIdsOffset + kCandidateCount * sizeof(int32_t);
};

using Cut31Cache = CacheDelta;
constexpr size_t delta_bytes(int cut) {
    // The ratio-two groups have no Level2 candidate blocks.
    return !needs_cache(cut) ? 0 : cut < kStageCut ? CacheDelta::kCandidateCountOffset : CacheDelta::kBytes;
}

struct Parts {
    std::span<const std::byte> residuals;     ///< FP32 [rows][4][5120] after the stage's last FFN hc_post
    std::span<const std::byte> previous_mix;  ///< FP32 [rows][24] from the stage's last layer
    std::span<const std::byte> cache{};       ///< cache delta, then requested Engram rows in layer order
};

// Both sides can slice the same transferred batch at different GPU workspace boundaries.
// The residual, mix, delta and per-layer Engram arrays have independent strides.
struct Window {
    std::span<uint8_t> residuals, previous_mix, deltas;
    std::array<std::span<uint8_t>, 2> engram{};
    size_t layers = 0;
};

class Layout {
public:
    static std::optional<Layout> make(int64_t first_pos, int rows, int64_t context, int cut = kStageCut) noexcept {
        if (!supported_cut(cut) ||
            context < kMinContext || context > kMaxContext || rows < 1 ||
            rows > prefillp::kMaxChunk || first_pos < 0 || first_pos > context - rows) return std::nullopt;
        return Layout(first_pos, rows, context, cut);
    }

    constexpr int64_t first_pos() const noexcept { return pos_; }
    constexpr int64_t next_pos() const noexcept { return pos_ + rows_; }
    constexpr int64_t context() const noexcept { return context_; }
    constexpr int rows() const noexcept { return rows_; }
    constexpr int cut() const noexcept { return cut_; }
    constexpr int mix_slot() const noexcept { return hc_handoff_mix_slot(cut_); }
    constexpr HcHandoffBytes bytes() const noexcept { return hc_handoff_bytes((size_t) rows_, kWidth); }
    // One delta per position, followed by all the requested IQ4_NL rows grouped by Engram layer.
    constexpr size_t deltas() const noexcept { return (size_t) rows_ * delta_bytes(cut_); }
    constexpr size_t cache_bytes() const noexcept { return deltas() + (size_t) rows_ * engram_bytes(cut_); }
    constexpr size_t wire_bytes() const noexcept { return bytes().total() + cache_bytes(); }

    std::optional<Window> window(std::span<uint8_t> payload, int off, int n) const noexcept {
        if (payload.size() != wire_bytes() || off < 0 || n < 1 || off > rows_ - n) return std::nullopt;
        const auto stride = hc_handoff_bytes(1, kWidth);
        auto slice = [&](size_t start, size_t pitch) {
            return payload.subspan(start + (size_t) off * pitch, (size_t) n * pitch);
        };
        Window w;
        w.residuals = slice(0, stride.residuals);
        w.previous_mix = slice(bytes().residuals, stride.previous_mix);
        w.deltas = slice(bytes().total(), delta_bytes(cut_));
        w.layers = engram_bytes(cut_) / kEngramBytes;
        const size_t tables = bytes().total() + deltas();
        for (size_t i = 0; i < w.layers; ++i)
            w.engram[i] = slice(tables + i * rows_ * kEngramBytes, kEngramBytes);
        return w;
    }

    std::optional<Parts> decode(std::span<const std::byte> payload) const noexcept {
        const auto size = bytes();
        if (payload.size() != wire_bytes()) return std::nullopt;
        return Parts{payload.first(size.residuals), payload.subspan(size.residuals, size.previous_mix),
                     payload.subspan(size.total())};
    }

    // All spans are validated before writing. Outside the explicit wire subspans, buffers must not overlap.
    bool encode(Parts from, std::span<std::byte> out) const noexcept {
        const auto size = bytes();
        if (from.residuals.size() != size.residuals || from.previous_mix.size() != size.previous_mix ||
            from.cache.size() != cache_bytes() || out.size() != wire_bytes()) return false;
        auto residuals = out.first(size.residuals), mix = out.subspan(size.residuals, size.previous_mix);
        auto cache = out.subspan(size.total());
        const bool copy_residuals = residuals.data() != from.residuals.data();
        const bool copy_mix = mix.data() != from.previous_mix.data();
        const bool copy_cache = !cache.empty() && cache.data() != from.cache.data();
        if ((copy_residuals && overlaps(from.residuals, out)) || (copy_mix && overlaps(from.previous_mix, out)) ||
            (copy_cache && overlaps(from.cache, out)))
            return false;
        if (copy_residuals) std::memcpy(residuals.data(), from.residuals.data(), residuals.size());
        if (copy_mix) std::memcpy(mix.data(), from.previous_mix.data(), mix.size());
        if (copy_cache) std::memcpy(cache.data(), from.cache.data(), cache.size());
        return true;
    }

private:
    constexpr Layout(int64_t p, int r, int64_t c, int cut) : pos_(p), context_(c), rows_(r), cut_(cut) {}
    static bool overlaps(std::span<const std::byte> a, std::span<const std::byte> b) noexcept {
        const auto pa = reinterpret_cast<std::uintptr_t>(a.data()), pb = reinterpret_cast<std::uintptr_t>(b.data());
        return pa < pb ? pb - pa < a.size() : pa - pb < b.size();
    }
    int64_t pos_, context_;
    int rows_, cut_;
};

struct Ticket {
    uint64_t epoch = 0, serial = 0;
    bool operator==(const Ticket&) const = default;
};

// A logical commit latch for one sequential conversation, not a KV rollback mechanism. The owner calls commit only
// after both endpoint operations succeed; abort poisons the cursor because either endpoint may have mutated KV.
// No retry after abort: reset only after both actual stage sessions have been reset/invalidated by the caller.
class Cursor {
public:
    Cursor(const Cursor&) = delete;
    Cursor& operator=(const Cursor&) = delete;
    Cursor(Cursor&&) = default;
    Cursor& operator=(Cursor&&) = default;

    static std::optional<Cursor> make(int64_t context, int cut = kStageCut) noexcept {
        if (!Layout::make(0, 1, context, cut)) return std::nullopt;
        return Cursor(context, cut);
    }

    std::optional<Ticket> begin(const Layout& shape) noexcept {
        if (pending_ || poisoned_ || shape.first_pos() != next_pos_ || shape.context() != context_ ||
            shape.cut() != cut_ ||
            last_serial_ == std::numeric_limits<uint64_t>::max()) return std::nullopt;
        const Ticket ticket{epoch_, ++last_serial_};
        pending_ = Pending{ticket, shape.next_pos()};
        return ticket;
    }

    bool commit(Ticket ticket) noexcept {
        if (!pending_ || pending_->ticket != ticket) return false;
        next_pos_ = pending_->end;
        pending_.reset();
        return true;
    }

    bool abort(Ticket ticket) noexcept {
        if (!pending_ || pending_->ticket != ticket) return false;
        pending_.reset();
        poisoned_ = true;
        return true;
    }

    bool reset_after_endpoints() noexcept {
        if (epoch_ == std::numeric_limits<uint64_t>::max()) return false;
        ++epoch_;
        last_serial_ = 0;
        next_pos_ = 0;
        pending_.reset();
        poisoned_ = false;
        return true;
    }

    int64_t next_pos() const noexcept { return next_pos_; }
    bool poisoned() const noexcept { return poisoned_; }

private:
    explicit Cursor(int64_t context, int cut) : context_(context), cut_(cut) {}
    struct Pending { Ticket ticket; int64_t end; };
    int64_t context_, next_pos_ = 0;
    int cut_;
    uint64_t epoch_ = 1, last_serial_ = 0;
    bool poisoned_ = false;
    std::optional<Pending> pending_;
};

}  // namespace basalt::models::deepseek41::stage_handoff
