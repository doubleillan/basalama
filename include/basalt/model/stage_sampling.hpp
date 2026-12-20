// Host-only decoder for sampler parameters on the backend child pipe.
#pragma once

#include "basalt/model/adapter.hpp"

#include <array>

#include <charconv>
#include <cmath>
#include <locale>
#include <sstream>
#include <string>

namespace basalt::model {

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
          p.penalty_repeat >> p.penalty_last_n >> seed >> counter)) return false;
    if (op == "SAMPLE_RUN") {
        if (!(in >> p.penalty_present >> p.penalty_freq >> p.dry_multiplier >> p.dry_base >> p.dry_allowed_length) ||
            !(p.dry_multiplier >= 0 && p.dry_multiplier <= 5 && p.dry_base >= 1 && p.dry_base <= 5 &&
              p.dry_allowed_length >= 0 && p.dry_allowed_length <= 64) ||
            (p.dry_multiplier > 0 && p.penalty_last_n == 0)) return false;
    } else if (op != "SAMPLE") {
        return false;
    }
    if ((in >> extra) || !std::isfinite(p.penalty_present) || !std::isfinite(p.penalty_freq) ||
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

// Tracks accepted input positions even before the sampler is configured.
class StageSampler {
public:
    void reset() { active_ = false; }

    bool configure(const std::string& line) {
        active_ = parse_network_sampling(line, kHistoryCap, config_);
        return active_;
    }

    DecodeRequest next(int64_t pos, const int32_t& token) {
        DecodeRequest r;
        r.pos = pos;
        r.tokens = &token;
        r.n_tokens = 1;
        const int len = network_sample_history(history_.data(), kHistoryCap, pos, token,
                                               active_ ? config_.penalty_last_n : 0, row_.data());
        if (active_) {
            config_.counter = (uint64_t) pos;
            r.sampling = &config_;
            r.history = len > 0 ? row_.data() : nullptr;
            r.history_len = len;
        }
        return r;
    }

private:
    static constexpr int kHistoryCap = 4096;
    std::array<int32_t, kHistoryCap> history_{}, row_{};
    kernels::SamplerParams config_{};
    bool active_ = false;
};

} // namespace basalt::model
