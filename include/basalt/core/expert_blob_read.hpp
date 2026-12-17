// A bounded [gate|up|down] payload assembled from one or more positional file extents.
#pragma once

#include "basalt/platform/file.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace basalt::core {

struct ExpertBlobSpan {
    int fd = -1;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct ExpertBlobRead {
    std::array<ExpertBlobSpan, 3> spans{};
    size_t count = 0;
    uint64_t bytes = 0;

    bool valid(uint64_t expected) const {
        if (!count || count > spans.size() || !expected || bytes != expected) return false;
        uint64_t remaining = bytes;
        for (size_t i = 0; i < count; ++i) {
            const auto& span = spans[i];
            if (span.fd < 0 || !span.bytes || span.bytes > remaining ||
                span.bytes > std::numeric_limits<uint64_t>::max() - span.offset) return false;
            remaining -= span.bytes;
        }
        return remaining == 0;
    }

    // Validate the whole plan before emitting even its first read or transfer.
    template<class Visit>
    bool for_each(uint64_t expected, Visit&& visit) const {
        if (!valid(expected)) return false;
        uint64_t at = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!visit(spans[i], at)) return false;
            at += spans[i].bytes;
        }
        return true;
    }

    template<class Read>
    bool into_with(void* dst, size_t size, Read&& read) const {
        if (!dst) return false;
        auto* out = static_cast<uint8_t*>(dst);
        return for_each(size, [&](const ExpertBlobSpan& span, uint64_t at) {
            return read(span.fd, out + (size_t) at, span.bytes, span.offset);
        });
    }

    bool into(void* dst, size_t size) const { return into_with(dst, size, platform::pread_all); }
};

}  // namespace basalt::core
