// Host-only decoder for the opt-in, one-step sampler command on the backend child pipe.
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <charconv>
#include <cmath>
#include <locale>
#include <sstream>
#include <string>

namespace basalt::models::qwen4exp::serve {

inline bool network_sample_u64(const std::string& s, uint64_t& out) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

// Anything outside this scalar subset is unsupported. No caller-supplied pointers,
// opaque buffers, phase state or speculative draws cross this private pipe.
inline bool parse_network_sampling(const std::string& line, int max_last_n,
                                   basalt::kernels::SamplerParams& out) {
    basalt::kernels::SamplerParams p;
    std::istringstream in(line);
    in.imbue(std::locale::classic());
    std::string op, seed, counter, extra;
    if (!(in >> op >> p.temperature >> p.top_k >> p.top_p >> p.min_p >>
          p.penalty_repeat >> p.penalty_last_n >> seed >> counter) ||
        (in >> extra) || op != "SAMPLE" ||
        !std::isfinite(p.temperature) || p.temperature < 0 ||
        !std::isfinite(p.top_p) || p.top_p <= 0 || p.top_p > 1 ||
        !std::isfinite(p.min_p) || p.min_p < 0 || p.min_p > 1 ||
        !std::isfinite(p.penalty_repeat) || p.penalty_repeat <= 0 ||
        p.top_k < 0 || p.penalty_last_n < 0 || p.penalty_last_n > max_last_n ||
        !network_sample_u64(seed, p.seed) || !network_sample_u64(counter, p.counter)) return false;
    p.greedy = p.temperature == 0.0f;
    out = p;
    return true;
}

// A returned token is not history until the caller feeds it back. Resetting
// pos also resets the visible history: old ring slots cannot be read.
inline int network_sample_history(int32_t* ring, int capacity, int64_t pos, int32_t input,
                                  int last_n, int32_t* row) {
    ring[(size_t) (pos % capacity)] = input;
    const int len = (int) std::min<int64_t>(pos + 1, last_n);
    for (int j = 0; j < len; ++j)
        row[j] = ring[(size_t) ((pos - len + 1 + j) % capacity)];
    return len;
}

} // namespace basalt::models::qwen4exp::serve
