// src/models/deepseek41/prefill_plan.hpp - how big a prompt chunk the free device memory can carry, and when the
// compressed caches give memory back. Free of CUDA so a CPU test can drive it.
#pragma once

#include "models/deepseek41/context_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

constexpr int kMaxChunk = 16384;
constexpr int kHomeChunk = 8192;                   // the chunk a prompt keeps at the full context beside a tier's homes
constexpr int kMinChunk = 256;
constexpr int kGridChunk = 4096;                   // the canonical grid of a slot's prompt reads: its chunks end at multiples of it
constexpr uint64_t kMargin = 1ull << 30;           // left free after a long prompt's workspaces
constexpr uint64_t kShortMargin = 1ull << 28;      // ... and after a short one's, whose memory the tier plans for
constexpr int64_t kKeepPositions = 32768;          // a new sequence keeps the caches of this many positions
constexpr uint64_t kTrimBytes = 256ull << 20;      // ... and gives back the rest only when it is at least this much
constexpr int64_t kStageRows = 16384;              // (token, slot) rows one expert launch handles
constexpr int kStageExperts = 32;                  // experts staged per launch, two launches in flight
constexpr int kRing = 5;                           // layers of file experts read ahead
constexpr int kRingPieces = kRing * 48;            // most experts the pinned ring of those reads holds
constexpr int kEngramRows = 2048;                  // tokens of Engram rows a chunk dequantizes in host RAM at a time
constexpr int kAheadSlots = 6;                     // staged groups of experts in flight in a long chunk
constexpr int kShareRows = 2048;                   // rows a layer of a short read may compute on the CPU
constexpr int kStepPrompt = 12;                    // a prompt this short reads one decode step at a time, faster than a chunk's bus copies
constexpr int kShortPrompt = 2048;                 // a prompt this short takes no staged groups and reads beside a tier's copies
constexpr int kShortChunk = 1024;                  // ... in chunks of this many tokens
constexpr int kEmbedRows = kShortChunk;            // one compact row per token for a complete network batch
constexpr double kPreRouteCycles = 4.3e6;           // main card SM-cycles a token takes in a layer before its routing (measured)
constexpr int64_t kAheadPairs = 50000;              // (token, slot) pairs from which a chunk stages its groups ahead: past a short chunk

// CPU work is bounded by the number of pinned experts and kShareRows. Each distinct
// input occupies at most one CPU output row. The read-ahead ring is used only by start_ahead().
struct HostPlan {
    int max_tokens, cpu_rows, ring_pieces;
};
constexpr HostPlan host_plan(bool network, int experts, int used) {
    const int tokens = network ? kShortChunk : kMaxChunk;
    return {tokens, std::min(kShareRows, experts), (int64_t) tokens * used >= kAheadPairs ? kRingPieces : 0};
}

// A front stage must transmit all its FFN results. At the end of the rear stage the
// prompt batch writes its last KV rows, then STEP computes the first prediction.
constexpr int stage_ffn_end(int first, int end, int layers, bool dump) {
    return first > 0 && first < end && end == layers && !dump ? end - 1 : end;
}

/// The first position that stops a read's rows short of the last layers. Each layer past `skip_layer` looks one window further
/// back through its own window rows, and every row reaches the compressed rows of `skip_layer` anyway.
inline int64_t far_below(int64_t stop, int n_layers, int skip_layer, int window) {
    return stop - (int64_t) (n_layers - skip_layer) * (window - 1) - window;
}
/// Rows from here on hold what a full read would at every layer's window, for any token from here on: the state is saved or
/// resumed only at a read's stop, and one window back from it at most.
inline int64_t whole_from(int64_t stop, int window) { return stop > window ? stop - window : 0; }
inline bool may_save(int64_t pos, int64_t whole) { return pos >= whole; }
/// `held`: the positions read. Forward and the start need nothing behind them.
inline bool may_resume(int64_t pos, int64_t held, int64_t whole) { return pos == 0 || pos >= held || pos >= whole; }

/// The model sizes the prompt workspaces depend on.
struct Dims {
    int64_t n_embd = 0, n_used = 0, n_expert = 0, n_ff_exp = 0;
    int64_t hc_coef = 24, hc_splits = 8, engram_cols = 0;
    uint64_t expert_blob_bytes = 0;   // the largest expert
    uint64_t engram_row_bytes = 0;    // one token's raw Engram rows, staged for the card to expand
    uint64_t attn_fixed_bytes = 0, attn_token_bytes = 0;   // the batched attention's workspaces
    uint64_t attn_dense_row_bytes = 0;   // Q and attention output for at most one dense sub-chunk
    uint64_t stq_dq_bytes = 0;        // double-buffered FP16 dequant weights + cuBLAS room for STQ/EXL3 packs (0 otherwise)
};

// Engram projects five vectors per token. Without it both hc_post calls can reuse x,
// so only one vector per token remains for attention and then the routed output.
constexpr int layer_scratch_vectors(bool has_engram) { return has_engram ? 5 : 1; }

/// Device bytes that grow with the chunk: streams and scratch rows, router outputs, the expert inputs, the experts' rows
/// with their row map, the chunk's q8 input buffer, and the attention's positions and selected rows.
inline uint64_t per_token_bytes(const Dims& d) {
    const uint64_t n = (uint64_t) d.n_embd;
    // x (4n), cur/sh (n), normed/sum (n) and the layer scratch allocated in prefill.cpp.
    const uint64_t vectors = 6 + layer_scratch_vectors(d.engram_cols != 0);
    return 4 * (vectors * n + (uint64_t) d.hc_coef * 3 + (uint64_t) d.n_expert + 16 + (uint64_t) d.engram_cols +
                (uint64_t) d.n_used * (n + 2) + (uint64_t) d.hc_splits * (uint64_t) (d.hc_coef + 1)) +
           n * 36 / 32 + d.attn_token_bytes + d.engram_row_bytes;
}

/// (token, slot) rows one expert launch of a chunk handles.
inline int64_t stage_rows(int64_t n_used, int chunk) {
    const int64_t rows = (int64_t) chunk * n_used, least = (int64_t) kShortChunk * n_used;
    return rows < least ? least : rows > kStageRows ? kStageRows : rows;
}

// The short MMQ path uses two banks. A reduced workspace stages fewer experts per launch in both banks.
// Full-size chunks and the long prompt's read-ahead path retain their normal group size.
constexpr int stage_experts(int chunk) {
    return std::clamp(chunk, kMinChunk, kShortChunk) * kStageExperts / kShortChunk;
}

/// Expert launch buffers, staged blobs and the attention sub-chunk buffers.
inline uint64_t fixed_bytes(const Dims& d, int chunk) {
    const uint64_t R = (uint64_t) stage_rows(d.n_used, chunk);
    const uint64_t q8 = (uint64_t) d.n_embd * R * 36 / 32 + (uint64_t) d.n_ff_exp * R * 36 / 32;
    // STQ/EXL3 prefill stages one expert per ring slot (not kStageExperts=32 for MMQ), freeing ~960 MiB/card.
    const uint64_t stage_exp = d.stq_dq_bytes > 0 ? 1ull : (uint64_t) stage_experts(chunk);
    return q8 + R * (uint64_t) d.n_ff_exp * 8 + 2 * (d.expert_blob_bytes * stage_exp + R * 4) + d.attn_fixed_bytes +
           d.attn_dense_row_bytes * (uint64_t) std::min(chunk, kShortChunk) + d.stq_dq_bytes;
}

inline uint64_t workspace_bytes(const Dims& d, int chunk) { return fixed_bytes(d, chunk) + per_token_bytes(d) * (uint64_t) chunk; }

/// Device bytes of the long chunks' staged groups of experts, ahead of their products.
inline uint64_t ahead_bytes(const Dims& d) { return kAheadSlots * d.expert_blob_bytes * kStageExperts; }

struct Fit {
    int chunk = 0;       ///< tokens per chunk; 0 when even the least does not fit
    std::string error;
};

/// What a chunk of `chunk` tokens takes on the device for a prompt of `tokens`: its workspaces and, in a long one, the staged groups.
inline uint64_t chunk_bytes(const Dims& d, int chunk, int tokens) {
    const int64_t pairs = (int64_t) (chunk < tokens ? chunk : tokens) * d.n_used;
    // STQ/EXL3 packs do not run the MMQ read-ahead ring, so they do not allocate ahead_bytes(d).
    return workspace_bytes(d, chunk) + (d.stq_dq_bytes == 0 && pairs >= kAheadPairs ? ahead_bytes(d) : 0);
}

// A network stage cannot start a larger prompt than one received batch, even for a full context.
// Its cache may grow to the context limit while that batch's workspace is still resident.
inline uint64_t prompt_room(const Dims& d, uint64_t cache_bytes, int context, int stage_limit) {
    if (stage_limit > 0) return cache_bytes + chunk_bytes(d, stage_limit, stage_limit);
    return std::max(cache_bytes + workspace_bytes(d, kHomeChunk), workspace_bytes(d, std::min(kMaxChunk, context))) +
           ahead_bytes(d);
}

/// The largest chunk a prompt of `tokens` can use (halving from `max_chunk`, never below `min_chunk`) that leaves `margin` free.
inline Fit plan_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk = kMaxChunk, int min_chunk = kMinChunk) {
    Fit f;
    for (int c = max_chunk; c >= min_chunk; c /= 2) {
        if (c / 2 >= tokens && c / 2 >= min_chunk) continue;   // half of it holds the prompt
        if (chunk_bytes(d, c, tokens) + margin <= free_bytes) {
            f.chunk = c;
            return f;
        }
    }
    f.error = "not enough free device memory to read this prompt: " + std::to_string(free_bytes >> 20) +
              " MiB free, the prompt workspaces need " + std::to_string((chunk_bytes(d, min_chunk, tokens) + margin) >> 20) +
              " MiB at the smallest chunk (a smaller --max-context or a smaller expert tier leaves more)";
    return f;
}

/// Positions the caches keep when a new sequence starts with `backed` positions mapped: all of them when giving the
/// rest back would free little, else `kKeepPositions`.
inline int64_t keep_positions(int64_t backed, const std::vector<int>& ratios, CacheFormat f) {
    if (backed <= kKeepPositions) return backed;
    return ctxp::cache_bytes(backed, ratios, f) - ctxp::cache_bytes(kKeepPositions, ratios, f) >= kTrimBytes ? kKeepPositions : backed;
}

/// Indices into `layers` of the Engram layers a chunk running layers 0..n_run-1 applies, in layer order.
/// Picture rows (`picture_rows == true`) skip Engram completely, so none are staged or timed.
inline std::vector<size_t> engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows) {
    std::vector<size_t> order;
    if (picture_rows) return order;
    for (size_t k = 0; k < layers.size(); ++k)
        if (layers[k] >= 0 && layers[k] < n_run) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return layers[a] < layers[b]; });
    return order;
}

/// Tokens to plan a chunk's workspaces and tier-loan policy for. When the caller supplies remaining `total_tokens`,
/// plan for `max(total_tokens, n_tokens)` so trailing remainders stay on the short-prompt path instead of lending
/// and reclaiming the VRAM tier again; fall back to `reopen_plan` only on intermediate chunks with no `total_tokens`.
inline int plan_chunk_tokens(int reopen_plan, int total_tokens, int n_tokens, bool more) {
    if (total_tokens > 0) return std::max(total_tokens, n_tokens);
    return (more && reopen_plan > 0) ? std::max(reopen_plan, n_tokens) : n_tokens;
}

}  // namespace basalt::models::deepseek41::prefillp
