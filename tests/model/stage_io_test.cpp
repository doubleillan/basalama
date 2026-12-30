#include "basalt/model/stage_pipe.hpp"

#include <array>
#include <cstdio>
#include <sstream>
#include <string>

namespace {
using namespace basalt::model;

struct TiedOutput : std::stringbuf {
    int flushes = 0;
    int sync() override { ++flushes; return 0; }
};

bool frames() {
    const std::string big(512 * 1024, 'a');
    std::istringstream in("STEP 1 2 " + big + "\r\n\nabc\nRESET\nlast");
    TiedOutput buf;
    std::ostream out(&buf);
    in.tie(&out);
    std::string line;
    if (read_stage_line(in, line, big.size() + 10) != StageLine::Read || buf.flushes != 1) return false;
    std::istringstream cmd(line);
    std::string op;
    int pos, token;
    if (!(cmd >> op >> pos >> token) || op != "STEP" || pos != 1 || token != 2 || stage_field(cmd) != big)
        return false;
    if (read_stage_line(in, line, 0) != StageLine::Read || !line.empty()) return false;
    if (read_stage_line(in, line, 3) != StageLine::Read || line != "abc") return false;
    if (read_stage_line(in, line, 5) != StageLine::Read || line != "RESET") return false;
    if (read_stage_line(in, line, 4) != StageLine::Partial || line != "last") return false;
    if (read_stage_line(in, line, 4) != StageLine::End) return false;
    std::istringstream over("abcdef\n");
    return read_stage_line(over, line, 5) == StageLine::TooLong && line.size() == 5;
}

bool fields() {
    for (const char* text : {"0", "0  ", "0 - -", "0 b:AA== extra", "0 00\t00", "0 11\r22"}) {
        std::istringstream cmd(text);
        int pos;
        if (!(cmd >> pos) || !stage_field(cmd).empty()) return false;
    }
    for (const char* text : {"-", "b:AA==", "f00aB130"}) {
        std::istringstream cmd(std::string("7\t  ") + text + " \r");
        int pos;
        if (!(cmd >> pos) || stage_field(cmd) != text) return false;
    }
    return true;
}

bool codec() {
    for (size_t size : {1, 2, 3, 4, 17, 82016, 88928, 93540}) {
        std::vector<uint8_t> row(size), dest(size);
        for (size_t i = 0; i < size; ++i) row[i] = (uint8_t) (i * 41 + 13);
        std::string encoded;
        stage_encode(row, encoded);
        if (!stage_decode(encoded, dest) || row != dest) return false;
        if (stage_decode(encoded + "0", dest) || stage_decode(encoded.substr(1), dest)) return false;
        encoded[encoded.size() / 2] = '?';
        if (stage_decode(encoded, dest)) return false;
    }
    return true;
}

bool prompt_pipe() {
    int batches = 0, steps = 0, resets = 0;
    const auto run = [&](const std::string& commands, bool enabled = true) {
        std::istringstream input(commands);
        auto* stream = std::cin.rdbuf(input.rdbuf());
        auto step = [&](int64_t pos, int32_t t, uint8_t* p, int32_t& next, const DecodeRequest& draw) {
            ++steps;
            next = 7;
            if (pos == 0) return !draw.sampling && t == 3;
            return pos == 5 && t == 6 && p[0] == 6 && draw.sampling && draw.history_len == 6 &&
                   std::equal(draw.history, draw.history + 6, std::array<int32_t, 6>{1, 2, 3, 4, 5, 6}.begin());
        };
        StagePrefill prefill = [&](int64_t pos, std::span<const int32_t> tokens, std::span<uint8_t> payload,
                                  std::span<const int32_t> preview) {
            if (!preview.empty()) return false;
            ++batches;
            return (pos == 0 || pos == 3) && tokens.size() == payload.size() &&
                   std::equal(tokens.begin(), tokens.end(), payload.begin());
        };
        const int rc = stage_pipe(24, 40, 8, 10, 1, step, [&] { ++resets; return true; }, {}, {},
                                  enabled ? prefill : StagePrefill{}, enabled ? 256 : 0);
        std::cin.rdbuf(stream);
        return rc;
    };
    if (run("BATCH_PREFILL 0 0 3 1 2 3 raw\n\x01\x02\x03PREFILL 0 3 2 4 5 0405\n"
            "SAMPLE_RUN 0.7 8 0.9 0.0 1.1 8 42 0 0 0 0 1.75 2\nSTEP 5 6 06\nRESET\nSTEP 0 3 03\n") != 0)
        return false;
    for (auto bad : {"1 0 1 1 raw", "0 1 1 1 raw", "0 0 0 -", "0 0 257 1 raw",
                     "0 0 9 1 2 3 4 5 6 7 8 9 raw", "0 0 1 10 raw", "0 0 1 -1 raw",
                     "0 0 1 1 b:AQI=", "0 0 1 1 raw x", "0 0 1 1 -", "0 0 1 1 raw"})
        if (run(std::string("BATCH_PREFILL ") + bad + "\n") != 1) return false;
    return run("BATCH_PREFILL 0 0 1 1 raw\n\x01", false) == 1 && batches == 2 && steps == 2 && resets == 1;
}
bool preview_pipe() {
    int calls = 0;
    const auto run = [&](const std::string& commands, int lo = 0) {
        std::istringstream input(commands);
        auto* saved = std::cin.rdbuf(input.rdbuf());
        auto step = [](int64_t, int32_t, uint8_t*, int32_t&, const DecodeRequest&) { return false; };
        StagePrefill prompt = [&](int64_t pos, std::span<const int32_t> tokens, std::span<uint8_t> payload,
                                  std::span<const int32_t> preview) {
            ++calls;
            if (payload.size() != tokens.size()) return false;
            std::fill(payload.begin(), payload.end(), (uint8_t) 'x');
            if (pos == 0) return tokens.size() == 3 && tokens[2] == 3 && preview.size() == 2 &&
                                 preview[0] == 4 && preview[1] == 5;
            // The preview does not commit positions. A different next batch is still authoritative.
            return pos == 3 && tokens.size() == 2 && tokens[0] == 6 && tokens[1] == 7 && preview.empty();
        };
        const int rc = stage_pipe(lo, lo + 1, 8, 10, 1, step, [] { return true; }, {}, {}, prompt, 32);
        std::cin.rdbuf(saved);
        return rc;
    };
    if (run("BATCH_PREFILL_NEXT 0 0 3 1 2 3 2 4 5 -\nBATCH_PREFILL 0 3 2 6 7 -\n") != 0 || calls != 2)
        return false;
    for (const char* suffix : {"0 -", "-1 -", "33 -", "6 0 1 2 3 4 5 -", "1 -1 -", "1 10 -",
                               "2 4 -", "2 4 5 raw", "2 4 5 - extra"})
        if (run(std::string("BATCH_PREFILL_NEXT 0 0 3 1 2 3 ") + suffix + "\n") != 1) return false;
    return run("BATCH_PREFILL_NEXT 0 0 3 1 2 3 2 4 5 raw\nabc", 1) == 1 && calls == 2;
}
} // namespace

int main() {
    if (!frames() || !fields() || !codec() || !prompt_pipe() || !preview_pipe()) {
        std::fputs("stage pipe framing failed\n", stderr);
        return 1;
    }
    return 0;
}
