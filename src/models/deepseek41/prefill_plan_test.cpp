// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/prefill_routes.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

// Compare every (token, slot) index with the original append-per-expert grouping.
// Reuse one workspace across layers, window sizes, a failed route and a new prompt.
static void check_expert_rows() {
    ExpertRows rows;
    auto compare = [&](const std::vector<int32_t>& ids, int experts) {
        std::vector<std::vector<int32_t>> reference((size_t) experts);
        for (size_t p = 0; p < ids.size(); ++p) reference[(size_t) ids[p]].push_back((int32_t) p);
        const bool ok = rows.group(ids, experts);
        CHECK(ok);
        if (!ok) return;
        for (size_t e = 0; e < reference.size(); ++e) {
            const auto actual = rows[e];
            const auto& want = reference[e];
            CHECK(std::equal(actual.begin(), actual.end(), want.begin(), want.end()));
        }
    };
    compare({}, 4);
    compare({3, 1, 3, 1, 3, 3}, 5);
    compare({0}, 1);
    uint32_t state = 12345;
    for (int tokens : {1024, 1024, 1023, 512, 256, 1, kMaxChunk, 32}) {
        std::vector<int32_t> ids((size_t) tokens * 6);
        for (auto& id : ids) {
            state = 1664525u * state + 1013904223u;
            id = (int32_t) ((state >> 8) % 384u);
        }
        compare(ids, 384);
        std::fill(ids.begin(), ids.end(), 383);
        compare(ids, 384);
    }
    const int32_t negative[] = {0, -1, 3}, past_end[] = {0, 3, 4};
    CHECK(!rows.group(negative, 4));
    CHECK(!rows.group(past_end, 4));
    CHECK(!rows.group({}, 0));
    compare({0, 2, 0, 2, 1, 0}, 4);
}

static void check_cpu_inputs() {
    CpuInputs inputs;
    inputs.reset(1024);
    CHECK(inputs.size() == 0 && !inputs.contiguous());
    CHECK(inputs.add(1023) == 0 && inputs.source(0) == 0);
    CHECK(inputs.add(1021) == 1 && inputs.add(1023) == 0);
    CHECK(inputs.size() == 2 && !inputs.contiguous());
    CHECK(inputs.source(0) == 0 && inputs.source(1) == 1);
    // Completing the interval switches to a direct read in original token order.
    CHECK(inputs.add(1022) == 2 && inputs.contiguous());
    CHECK(inputs.source(0) == 2 && inputs.source(1) == 0 && inputs.source(2) == 1);
    inputs.reset(256);
    for (int i = 255; i >= 0; --i) CHECK(inputs.add(i) == 255 - i);
    CHECK(inputs.size() == 256 && inputs.contiguous());
    for (int i = 0; i < 256; ++i) CHECK(inputs.source((size_t) i) == (size_t) (255 - i));
}

int main() {
    check_expert_rows();
    check_cpu_inputs();
    // The distributed 1214 stages read at most 1024 * 6 pairs, below the file read-ahead threshold.
    const auto network = host_plan(true, 384, 6);
    const auto local = host_plan(false, 384, 6);
    CHECK(network.max_tokens == 1024 && network.ring_pieces == 0 && network.cpu_rows == 384);
    CHECK(kEmbedRows == network.max_tokens);
    for (int split = 1; split < 40; ++split) {
        CHECK(stage_ffn_end(0, split, 40, false) == split);   // all front layers feed the handoff
        CHECK(stage_ffn_end(split, 40, 40, false) - split == 39 - split);
        CHECK(stage_ffn_end(split, 40, 40, true) == 40);     // a dump needs the last FFN too
    }
    CHECK(stage_ffn_end(39, 40, 40, false) == 39);           // one rear layer, attention only
    CHECK(stage_ffn_end(0, 40, 40, false) == 40);            // standalone route unchanged
    CHECK(stage_ffn_end(12, 24, 40, false) == 24);           // intermediate stages must hand off
    CHECK(local.max_tokens == kMaxChunk && local.ring_pieces == kRingPieces && local.cpu_rows == 384);
    CHECK(host_plan(false, kShareRows + 1, 6).cpu_rows == kShareRows);
    CHECK(host_plan(true, 384, 8).ring_pieces == 0);
    constexpr uint64_t GiB = 1ull << 30;
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    // 24+16 has both Engram layers on the front. The rear needs only attention / MoE scratch.
    {
        Dims front = d, rear = d;
        front.engram_cols = 24 * 256;
        front.engram_row_bytes = 24 * 144;
        rear.engram_cols = 0;
        rear.engram_row_bytes = 0;
        CHECK(layer_scratch_vectors(true) == 5 && layer_scratch_vectors(false) == 1);
        for (int rows : {256, 512, 1024}) {
            const uint64_t extra = 4 * 5120 * sizeof(float) + 24 * 256 * sizeof(float) + 24 * 144;
            CHECK(workspace_bytes(front, rows) - workspace_bytes(rear, rows) == (uint64_t) rows * extra);
        }
    }
    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    // Shrinking a workspace reduces the two staged banks and the Q/output buffers, independently of wire size.
    {
        Dims a = d;
        a.attn_dense_row_bytes = 2ull * 64 * 512 * 4;
        CHECK(stage_experts(256) == 8 && stage_experts(512) == 16);
        CHECK(stage_experts(1024) == kStageExperts && stage_experts(8192) == kStageExperts);
        CHECK(fixed_bytes(a, 1024) - fixed_bytes(a, 256) ==
              2 * 24 * d.expert_blob_bytes + 768 * a.attn_dense_row_bytes);
        CHECK(fixed_bytes(a, 8192) - fixed_bytes(d, 8192) == kShortChunk * a.attn_dense_row_bytes);
        const uint64_t min_room = workspace_bytes(a, kMinChunk) + kShortMargin;
        CHECK(plan_chunk(a, min_room, kShortMargin, kShortChunk).chunk == kMinChunk);
        CHECK(!plan_chunk(a, min_room - 1, kShortMargin, kShortChunk).chunk);
        CHECK(plan_chunk(a, workspace_bytes(a, 512) + kShortMargin, kShortMargin, kShortChunk).chunk == 512);
        const uint64_t full = prompt_room(a, 2 * GiB, 262144, 0);
        const uint64_t stage = prompt_room(a, 2 * GiB, 262144, kShortChunk);
        CHECK(stage == 2 * GiB + workspace_bytes(a, kShortChunk) && stage < full);
        CHECK(full == std::max(2 * GiB + workspace_bytes(a, kHomeChunk), workspace_bytes(a, kMaxChunk)) + ahead_bytes(a));
        a.stq_dq_bytes = 1ull << 28;
        CHECK(fixed_bytes(a, 1024) - fixed_bytes(a, 256) == 768 * a.attn_dense_row_bytes);
    }

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096);
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    // Engram layer ordering: picture rows skip Engram completely (nothing staged or timed); text rows sort & filter by n_run
    {
        const std::vector<int> layers = {15, 1, -1, 25};
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/true).empty());
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/false) == (std::vector<size_t>{1, 0, 3}));
        CHECK(engram_layer_order(layers, 21, /*picture_rows=*/false) == (std::vector<size_t>{1, 0}));
        CHECK(engram_layer_order(layers, 10, /*picture_rows=*/false) == (std::vector<size_t>{1}));
        CHECK(engram_layer_order(layers, 1, /*picture_rows=*/false).empty());
        CHECK(engram_layer_order({}, 40, /*picture_rows=*/false).empty());
    }

    // Reopened chunk planning: cap at remaining tokens so short trailing chunks stay beside the warm VRAM tier
    {
        CHECK(plan_chunk_tokens(0, 10000, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 5904, 4096, true) == 5904);
        CHECK(plan_chunk_tokens(10000, 1808, 1808, false) == 1808);
        CHECK(plan_chunk_tokens(4500, 404, 404, false) == 404);
        CHECK(plan_chunk_tokens(4500, 34, 34, false) == 34);
        CHECK(plan_chunk_tokens(10000, 0, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(596, 4904, 4096, true) == 4904);
        CHECK(plan_chunk_tokens(596, 4096, 4096, false) == 4096);
        CHECK(plan_chunk_tokens(4500, 100, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 4096, true) == 4096);
        CHECK(plan_chunk_tokens(1000, 0, 4096, true) == 4096);
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
