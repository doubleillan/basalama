#include "basalt/model/stage_io.hpp"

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
} // namespace

int main() {
    if (!frames() || !fields()) {
        std::fputs("stage pipe framing failed\n", stderr);
        return 1;
    }
    return 0;
}
