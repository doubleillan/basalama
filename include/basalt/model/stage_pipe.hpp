#pragma once
#include "basalt/model/stage_sampling.hpp"

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::model {

// Only the private child pipe. The parent owns authentication, retries and leases.
template<class Step, class Reset>
int stage_pipe(int lo, int hi, int64_t ctx, int vocab, size_t bytes, Step step, Reset reset) {
    if (!bytes || bytes > 512u * 1024u || ctx <= 0 || vocab <= 0 || lo < 0 || hi <= lo) return 2;
    std::vector<unsigned char> row(bytes);
    std::printf("STAGE_READY 1 %d %d %zu %lld caps=%d,1\n", lo, hi, bytes, (long long) ctx, (int) (lo > 0));
    std::fflush(stdout);
    auto reject = [] { std::puts("STAGE_ERROR invalid or failed stage request"); std::fflush(stdout); return 1; };
    constexpr char hex[] = "0123456789abcdef";
    int64_t next = 0;
    StageSampler sampler;
    std::string line, op, data, extra;
    for (;;) {
        line.clear();
        for (char c; ; ) {
            if (!std::cin.get(c)) return line.empty() ? 0 : reject();
            if (c == '\n') break;
            if (line.size() >= bytes * 2 + 100) return reject();
            line += c;
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "RESET") {
            if (!reset()) return reject();
            next = 0;
            sampler.reset();
            std::puts("STAGE_RESET");
        } else if (line.rfind("SAMPLE_RUN ", 0) == 0) {
            if (!lo || !sampler.configure(line)) return reject();
            std::printf("STAGE_SAMPLER %lld\n", (long long) next);
        } else {
            std::istringstream in(line);
            int64_t pos, token;
            if (!(in >> op >> pos >> token >> data) || (in >> extra) || op != "STEP" ||
                pos != next || pos >= ctx || token < 0 || token >= vocab) return reject();
            if (!lo) {
                if (data != "-") return reject();
            } else {
                if (data.size() != 2 * bytes) return reject();
                auto digit = [](char c) {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                    return -1;
                };
                for (size_t i = 0; i < bytes; ++i) {
                    int a = digit(data[2*i]), b = digit(data[2*i+1]);
                    if (a < 0 || b < 0) return reject();
                    row[i] = (unsigned char)(16*a+b);
                }
            }
            int32_t picked = -1;
            const auto tok = (int32_t) token;
            const auto draw = lo ? sampler.next(pos, tok) : DecodeRequest{};
            if (!step(pos, tok, row.data(), picked, draw)) return reject();
            if (lo) {
                if (picked < 0 || picked >= vocab) return reject();
                std::printf("STAGE_TOKEN %lld %d\n", (long long)pos, picked);
            } else {
                data.resize(bytes*2);
                for (size_t i=0; i<bytes; ++i) {
                    data[2*i] = hex[row[i] >> 4];
                    data[2*i+1] = hex[row[i] & 15];
                }
                std::printf("STAGE_HAND %lld %s\n", (long long)pos, data.c_str());
            }
            ++next;
        }
        std::fflush(stdout);
    }
}
} // namespace basalt::model
