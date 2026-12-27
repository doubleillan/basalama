#pragma once

#include <cstdint>
#include <span>
#include <cstdio>
#include <istream>
#include <sstream>
#include <string>
#include <string_view>

namespace basalt::model {

// stdout is intentionally unbuffered. On Windows, formatting a multi-kilobyte
// %s with printf can issue a pipe write for each character. Keep payloads as
// block writes. The frame, including its terminating newline, is unchanged.
inline bool stage_payload(const char* kind, int64_t pos, std::string_view payload, int64_t rows = 0) {
    char head[96];
    const int n = rows ? std::snprintf(head, sizeof head, "%s %lld %lld ", kind, (long long) pos, (long long) rows)
                       : std::snprintf(head, sizeof head, "%s %lld ", kind, (long long) pos);
    return n > 0 && (size_t) n < sizeof head &&
           std::fwrite(head, 1, (size_t) n, stdout) == (size_t) n &&
           std::fwrite(payload.data(), 1, payload.size(), stdout) == payload.size() &&
           std::fputc('\n', stdout) != EOF;
}

enum class StageLine { End, Read, Partial, TooLong };

// Construct one sentry per frame. cin.get(c) would flush its tied output
// stream on every byte. Keep the bound even if the sender omits the newline.
inline StageLine read_stage_line(std::istream& in, std::string& line, size_t limit) {
    line.clear();
    std::istream::sentry ready(in, true);
    if (!ready) return StageLine::End;
    auto* input = in.rdbuf();
    for (;;) {
        const auto c = input->sbumpc();
        if (c == std::char_traits<char>::eof()) {
            if (line.empty()) return StageLine::End;
            if (line.back() == '\r') line.pop_back();
            return StageLine::Partial;
        }
        if (c == '\n') break;
        if (line.size() == limit) return StageLine::TooLong;
        line.push_back((char) c);
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return StageLine::Read;
}

// The last field is either "-" or an encoded payload. Reject extra fields
// before a piggybacked commit. Decoders check exact size and alphabet.
// Borrow it for the lifetime of the command instead of parsing it a byte at
// a time through the stream locale, then copying a full prefill batch again.
inline std::string_view stage_field(std::istringstream& command) {
    if (!command.good()) return {};
    const auto begin = command.tellg();
    if (begin == std::streampos(-1)) return {};
    auto text = command.view().substr((size_t) begin);
    constexpr std::string_view ws = " \t\r\n\v\f";
    const auto first = text.find_first_not_of(ws);
    if (first == text.npos) return {};
    text = text.substr(first, text.find_last_not_of(ws) - first + 1);
    for (unsigned char c : text) if (c <= ' ') return {};
    return text;
}

// STEP and the short PREFILL share the legacy hex format. Batches travel as raw
// bytes after a bounded command header so marker bytes cannot split the stream.
inline void stage_encode(std::span<const uint8_t> bytes, std::string& out) {
    constexpr char hex[] = "0123456789abcdef";
    out.resize(2 * bytes.size());
    for (size_t i = 0; i < bytes.size(); ++i) {
        out[2*i] = hex[bytes[i] >> 4];
        out[2*i+1] = hex[bytes[i] & 15];
    }
}

inline bool stage_decode(std::string_view in, std::span<uint8_t> bytes) {
    if (in.size() != 2 * bytes.size()) return false;
    auto digit = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < bytes.size(); ++i) {
        const int a = digit(in[2*i]), b = digit(in[2*i+1]);
        if (a < 0 || b < 0) return false;
        bytes[i] = (uint8_t) (16*a+b);
    }
    return true;
}

} // namespace basalt::model
