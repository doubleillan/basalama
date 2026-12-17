#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <span>
#include <string>
#include <string_view>

namespace basalt::models::gemma4::stage_protocol {

static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
inline constexpr size_t kMaxResidualBytes = 512u * 1024u;  // the parent NativeStage's MAX_ROW

enum class Line { End, Read, TooLong };

/// A local subprocess pipe, not a socket; the parent StageWorker authenticates peer traffic.
inline Line read_line(std::istream& in, std::string& line, size_t limit) {
    line.clear();
    for (char c; in.get(c);) {
        if (c == '\n') break;
        if (line.size() == limit) return Line::TooLong;
        line.push_back(c);
    }
    if (line.empty() && !in) return Line::End;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return Line::Read;
}

inline int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool decode_residual(std::string_view hex, std::span<float> residual) {
    if (hex.size() != residual.size_bytes() * 2) return false;
    auto* bytes = reinterpret_cast<unsigned char*>(residual.data());
    for (size_t i = 0; i < residual.size_bytes(); ++i) {
        const int a = hex_digit(hex[2 * i]), b = hex_digit(hex[2 * i + 1]);
        if (a < 0 || b < 0) return false;
        bytes[i] = (unsigned char) ((a << 4) | b);
    }
    for (float x : residual) if (!std::isfinite(x)) return false;
    return true;
}

inline void encode_residual(std::span<const float> residual, std::string& hex) {
    constexpr char alphabet[] = "0123456789abcdef";
    const auto* bytes = reinterpret_cast<const unsigned char*>(residual.data());
    hex.resize(residual.size_bytes() * 2);
    for (size_t i = 0; i < residual.size_bytes(); ++i) {
        hex[2 * i] = alphabet[bytes[i] >> 4];
        hex[2 * i + 1] = alphabet[bytes[i] & 15];
    }
}

}  // namespace basalt::models::gemma4::stage_protocol
