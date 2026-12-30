#pragma once
#include "basalt/model/stage_io.hpp"
#include "basalt/model/stage_sampling.hpp"

#include <algorithm>
#include <chrono>
#include <utility>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::model {

// The last span previews the next front batch for I/O only. It owns no positions or wire bytes.
using StagePrefill = std::function<bool(int64_t, std::span<const int32_t>, std::span<uint8_t>, std::span<const int32_t>)>;

// Only the private child pipe. The parent owns authentication, retries and leases.
template<class Step, class Reset>
int stage_pipe(int lo, int hi, int64_t ctx, int vocab, size_t bytes, Step step, Reset reset,
               std::function<std::string(const std::string&)> placement = {},
               std::function<void()> activity = {}, StagePrefill prefill = {}, int batch_limit = 0) {
    if (!bytes || bytes > 512u * 1024u || ctx <= 0 || vocab <= 0 || lo < 0 || hi <= lo) return 2;
    // The binary body has exactly width * count bytes. Neither end scans it for a newline.
    size_t limit = bytes * 2 + 100;
    if (prefill) {
        if (batch_limit < 32 || batch_limit > 2048 || bytes * batch_limit > (96u << 20)) return 2;
        limit = 64 * bytes + 4096 + (lo ? 12u : 24u) * batch_limit;
        if (limit >= (32u << 20)) return 2;
    }
    std::vector<uint8_t> row(bytes);
    std::vector<int32_t> tokens, preview;
    if (prefill && !lo) std::puts("INFO prefill_next=1");
    if (placement) std::puts("INFO placement=1");
    if (activity) std::puts("INFO expert_activity=1");
    bool observe = false;
    auto last = std::chrono::steady_clock::now();
    std::printf("STAGE_READY 1 %d %d %zu %lld caps=%d,", lo, hi, bytes, (long long) ctx, (int) (lo > 0));
    if (prefill) std::printf("32,0,%d,0,0,0,1\n", batch_limit);
    else std::puts("1");
    std::fflush(stdout);
    auto reject = [] { std::puts("STAGE_ERROR invalid or failed stage request"); std::fflush(stdout); return 1; };
    int64_t next = 0;
    StageSampler sampler;
    std::string line, op, data;
    for (;;) {
        const auto frame = read_stage_line(std::cin, line, limit);
        if (frame == StageLine::End) return 0;
        if (frame != StageLine::Read) return reject();
        if (activity && line == "EXPERT_ACTIVITY") {
            observe = true;
            activity();
        } else if (placement && line.rfind("PLACEMENT ", 0) == 0) {
            const auto split = line.find(' ', 10);
            if (split == std::string::npos || split > 40) return reject();
            const auto result = placement(line.substr(split + 1));
            if (observe) activity();
            std::printf("PLACEMENT_REPLY %s %s\n", line.substr(10, split - 10).c_str(), result.empty() ? "OK" : result.c_str());
        } else if (line == "RESET") {
            if (!reset()) return reject();
            next = 0;
            sampler.reset();
            std::puts("STAGE_RESET");
        } else if (line.rfind("SAMPLE_RUN ", 0) == 0) {
            if (!lo || !sampler.configure(line)) return reject();
            std::printf("STAGE_SAMPLER %lld\n", (long long) next);
        } else {
            std::istringstream in(std::move(line));
            int64_t pos;
            if (!(in >> op)) return reject();
            const bool hinted = op == "BATCH_PREFILL_NEXT";
            if (hinted && lo) return reject();
            const bool batch = hinted || op == "BATCH_PREFILL";
            const bool prompt = batch || op == "PREFILL";
            int count = 1;
            if (prompt) {
                int seg;
                if (!prefill || !(in >> seg >> pos >> count) || seg != 0 ||
                    count < 1 || count > (batch ? batch_limit : 32)) return reject();
            } else if (op != "STEP" || !(in >> pos)) return reject();
            if (pos != next || pos > ctx - count) return reject();
            tokens.resize((size_t) count);
            for (auto& t : tokens) if (!(in >> t) || t < 0 || t >= vocab) return reject();
            preview.clear();
            if (hinted) {
                int n;
                if (!(in >> n) || n < 1 || n > batch_limit || n > ctx - pos - count) return reject();
                preview.resize((size_t) n);
                for (auto& t : preview) if (!(in >> t) || t < 0 || t >= vocab) return reject();
            }
            const auto payload = stage_field(in);
            row.resize(bytes * count);
            if (!lo) {
                if (payload != "-") return reject();
            } else if (batch) {
                if (payload != "raw" || !std::cin.read((char*) row.data(), (std::streamsize) row.size())) return reject();
            } else if (!stage_decode(payload, row)) return reject();
            if (prompt) {
                if (!prefill(pos, tokens, row, preview)) return reject();
                if (lo) {
                    for (int i = 0; i < count; ++i) sampler.next(pos + i, tokens[(size_t) i]);
                    if (!stage_payload(batch ? "STAGE_BATCH_PREFILL" : "STAGE_PREFILL", pos, "-", count)) return 1;
                } else if (batch) {
                    if (!stage_payload("STAGE_BATCH_PREFILL", pos, "raw", count) ||
                        std::fwrite(row.data(), 1, row.size(), stdout) != row.size()) return 1;
                } else {
                    stage_encode(row, data);
                    if (!stage_payload("STAGE_PREFILL", pos, data, count)) return 1;
                }
            } else {
                int32_t picked = -1;
                const auto draw = lo ? sampler.next(pos, tokens[0]) : DecodeRequest{};
                if (!step(pos, tokens[0], row.data(), picked, draw)) return reject();
                if (lo) {
                    if (picked < 0 || picked >= vocab) return reject();
                    std::printf("STAGE_TOKEN %lld %d\n", (long long) pos, picked);
                } else {
                    stage_encode(row, data);
                    if (!stage_payload("STAGE_HAND", pos, data)) return 1;
                }
            }
            if (observe && std::chrono::steady_clock::now() - last >= std::chrono::milliseconds(250)) {
                activity();
                last = std::chrono::steady_clock::now();
            }
            next += count;
        }
        std::fflush(stdout);
    }
}
} // namespace basalt::model
