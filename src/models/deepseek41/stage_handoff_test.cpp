// The native DeepSeek41 1214 hand-off geometry, bit transport and commit/reset cursor. No GPU/engine is opened.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "models/deepseek41/stage_handoff.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace ds = basalt::models::deepseek41;
using ds::stage_handoff::Cursor;
using ds::stage_handoff::Cut31Cache;
using ds::stage_handoff::Layout;

static_assert(ds::hc_handoff_bytes(1, 5120).residuals == 81920);
static_assert(ds::hc_handoff_bytes(1, 5120).previous_mix == 96);
static_assert(ds::hc_handoff_bytes(1, 5120).total() == 82016);
static_assert(ds::hc_handoff_bytes(7, 3072).residuals == 7 * 4 * 3072 * sizeof(float));
static_assert(ds::hc_handoff_bytes(7, 3072).previous_mix == 7 * 24 * sizeof(float));
static_assert(ds::hc_handoff_mix_slot(20) == 1 && ds::hc_handoff_mix_slot(2) == 1 && ds::hc_handoff_mix_slot(9) == 0);
static_assert(!std::is_copy_constructible_v<Cursor>);
static_assert(Cut31Cache::kLatentOffset == 0 && Cut31Cache::kIndexKeyOffset == 1024);
static_assert(Cut31Cache::kSelectedOffset == 1280 && Cut31Cache::kCandidateCountOffset == 3328);
static_assert(Cut31Cache::kCandidateIdsOffset == 3332 && Cut31Cache::kBytes == 11524);

void test_wire() {
    const auto layout = Layout::make(65534, 2, 65536);
    assert(layout && layout->next_pos() == 65536 && layout->mix_slot() == 1);
    const auto size = layout->bytes();
    assert(size.residuals == 163840 && size.previous_mix == 192 && size.total() == 164032);
    // These words include a NaN payload, signed zero and a subnormal: bytes, not a numerical conversion.
    std::vector<uint32_t> residuals(size.residuals / sizeof(uint32_t));
    std::vector<uint32_t> mix(size.previous_mix / sizeof(uint32_t));
    constexpr uint32_t bits[] = {0x7fc01234u, 0x80000000u, 1u, 0x7f800000u};
    for (size_t i = 0; i < residuals.size(); ++i) residuals[i] = bits[i % 4];
    for (size_t i = 0; i < mix.size(); ++i) mix[i] = (uint32_t) i;
    const ds::stage_handoff::Parts original{std::as_bytes(std::span(residuals)), std::as_bytes(std::span(mix))};
    std::vector<std::byte> encoded(size.total(), std::byte{0xff});
    assert(!layout->encode({original.residuals.first(2 * 5120 * 4), original.previous_mix}, encoded));
    assert(!layout->encode({original.residuals, original.previous_mix.first(2 * 4 * 4)}, encoded));
    assert(std::all_of(encoded.begin(), encoded.end(), [](std::byte b) { return b == std::byte{0xff}; }));
    assert(layout->encode(original, encoded));
    assert(!layout->decode(std::span(encoded).first(encoded.size() - 1)));
    const auto decoded = layout->decode(encoded);
    assert(decoded);
    assert(std::equal(decoded->residuals.begin(), decoded->residuals.end(), original.residuals.begin()));
    assert(std::equal(decoded->previous_mix.begin(), decoded->previous_mix.end(), original.previous_mix.begin()));
    assert(layout->encode(*decoded, encoded));  // already laid out in place
    const auto before = encoded;
    assert(!layout->encode({std::span(encoded).subspan(1, size.residuals), original.previous_mix}, encoded));
    assert(encoded == before);
    assert(!Layout::make(65535, 2, 65536) && !Layout::make(0, 1, 65536, 0));
    assert(!Layout::make(0, 16385, 65536) && !Layout::make(INT64_MAX, 1, INT64_MAX));
    assert(!Layout::make(0, 1, 1023) && !Layout::make(-1, 1, 65536));
}

void test_commit_and_reset() {
    assert(!Cursor::make(0));
    auto state = Cursor::make(1024);
    assert(state);
    const auto batch0 = Layout::make(0, 3, 1024);
    const auto batch3 = Layout::make(3, 1, 1024);
    assert(batch0 && batch3);
    assert(!state->begin(*batch3));
    assert(!state->begin(*Layout::make(0, 1, 2048)));
    const auto ticket0 = state->begin(*batch0);
    assert(ticket0 && state->next_pos() == 0);
    assert(!state->begin(*batch0));
    assert(!state->commit({ticket0->epoch, ticket0->serial + 1}));
    assert(state->next_pos() == 0);
    assert(state->commit(*ticket0) && state->next_pos() == 3);
    assert(!state->commit(*ticket0) && !state->begin(*batch0));
    const auto failed = state->begin(*batch3);
    assert(failed && !state->abort(*ticket0));
    assert(state->abort(*failed) && state->poisoned());
    assert(state->next_pos() == 3 && !state->commit(*failed) && !state->begin(*batch3));
    assert(state->reset_after_endpoints() && !state->poisoned() && state->next_pos() == 0);
    const auto fresh = state->begin(*batch0);
    assert(fresh && fresh->epoch != ticket0->epoch);
    assert(!state->commit(*ticket0) && !state->abort(*failed));
    assert(state->commit(*fresh) && state->next_pos() == 3);
}

void test_cache_cut(int cut) {
    const auto original = Layout::make(0, 1, 1024);
    const auto candidate = Layout::make(0, 1, 1024, cut);
    assert(original && candidate && candidate->mix_slot() == ((cut - 1) & 1));
    const auto size = candidate->bytes();
    assert(size.total() == original->wire_bytes() && size.total() == 82016);
    assert(candidate->wire_bytes() == 93540 && candidate->cache_bytes() == 11524);
    std::vector<std::byte> residuals(size.residuals, std::byte{0xa1}), mix(size.previous_mix, std::byte{0xcf});
    std::vector<std::byte> cache(candidate->cache_bytes()), encoded(candidate->wire_bytes());
    for (size_t i = 0; i < cache.size(); ++i) cache[i] = std::byte(static_cast<unsigned char>((i * 17) & 0xff));
    assert(!candidate->encode({residuals, mix}, encoded));
    assert(candidate->encode({residuals, mix, cache}, encoded));
    assert(!original->decode(encoded));
    assert(!candidate->decode(std::span(encoded).first(size.total())));
    const auto parsed = candidate->decode(encoded);
    assert(parsed && candidate->encode(*parsed, encoded));
    assert(std::equal(cache.begin(), cache.end(), parsed->cache.begin(), parsed->cache.end()));
    const auto before = encoded;
    assert(!candidate->encode({residuals, mix, std::span(encoded).subspan(1, cache.size())}, encoded));
    assert(encoded == before);
    auto seq = Cursor::make(1024, cut);
    assert(seq && !seq->begin(*original));
    const auto ticket = seq->begin(*candidate);
    assert(ticket && seq->commit(*ticket) && seq->next_pos() == 1);
}

void test_stage_batches() {
    for (int cut = 1; cut < 40; ++cut) {
        const auto single = *Layout::make(0, 1, 262144, cut);
        auto cursor = *Cursor::make(262144, cut);
        for (const int n : {52, 1, 256, 31, 1, 1024}) {
            const int64_t start = cursor.next_pos();
            const auto batch = *Layout::make(start, n, 262144, cut);
            assert(batch.cache_bytes() == n * single.cache_bytes());
            assert(batch.wire_bytes() == n * single.wire_bytes());
            assert(batch.deltas() == n * ds::stage_handoff::delta_bytes(cut));
            assert(batch.wire_bytes() <= (96u << 20));
            const auto ticket = cursor.begin(batch);
            assert(ticket && cursor.commit(*ticket) && cursor.next_pos() == start + n);
        }
    }
    assert(!Layout::make(1024 - 51, 52, 1024, 24));
}

void test_workspace_slices() {
    namespace sh = ds::stage_handoff;
    // A producer and a consumer using different chunk sizes must agree on every column.
    for (int cut : {1, 11, 20, 24, 39}) {
        constexpr int rows = 513;
        const auto batch = *Layout::make(17, rows, 262144, cut);
        std::vector<uint8_t> payload(batch.wire_bytes(), 0);
        assert(!batch.window(payload, -1, 1) && !batch.window(payload, 0, 0) &&
               !batch.window(payload, rows - 1, 2) && !batch.window(std::span(payload).first(1), 0, 1));
        const auto one = *Layout::make(0, 1, 262144, cut);
        for (int step : {512, 256}) {
            for (int off = 0; off < rows; off += step) {
                const int n = std::min(rows - off, step);
                auto w = batch.window(payload, off, n);
                assert(w && w->layers == (size_t) ((cut <= 1) + (cut <= 14)));
                auto visit = [&](std::span<uint8_t> field, size_t pitch, int id) {
                    assert(field.size() == n * pitch);
                    if (!pitch) return;
                    for (int i = 0; i < n; ++i) {
                        const auto v = (uint8_t) ((off + i) * 7 + id);
                        if (step == 512) field[i * pitch] = v;
                        else assert(field[i * pitch] == v);
                    }
                };
                visit(w->residuals, one.bytes().residuals, 1);
                visit(w->previous_mix, one.bytes().previous_mix, 2);
                visit(w->deltas, one.deltas(), 3);
                for (size_t k = 0; k < w->layers; ++k) visit(w->engram[k], sh::kEngramBytes, (int) k + 4);
            }
        }
    }
}

int main() {
    test_wire();
    test_workspace_slices();
    test_stage_batches();
    test_commit_and_reset();
    assert(!ds::stage_handoff::supported_cut(21.5) && !Layout::make(0, 1, 1024, 40));
    for (int cut = 21; cut < 40; ++cut) test_cache_cut(cut);
    for (int cut = 1; cut <= 20; ++cut) {
        auto shape = Layout::make(0, 1, 1024, cut);
        const int delta = (cut <= 2 || cut == 8 || cut == 14 || cut == 20) ? 0 : 3328;
        const int rows = (cut <= 1) + (cut <= 14);
        assert(shape && shape->wire_bytes() == size_t(82016 + delta + rows * 3456));
        assert(shape->mix_slot() == ((cut - 1) & 1));
    }
    std::puts("ds41_stage_handoff_test: ok");
}
