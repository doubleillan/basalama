// Startup path for an optional fragmented expert source. No model or GPU is needed to build a plan.
#pragma once

#include "basalt/core/expert_blob_read.hpp"
#include "basalt/core/loader.hpp"

namespace basalt::core {

// `target` names one host or device destination for the unconverted packed blob. Progress counts each segment once.
// A plan-like sink is used in the CPU fixture; production calls this with a LoadPlan.
template<class Plan>
bool queue_expert_blob_load(Plan& dst, const ExpertBlobRead& read, const LoadItem& target) {
    if ((target.host == nullptr) == (target.dev == nullptr) || target.from || target.conv != Conv::Copy ||
        (target.count != LoadItem::kOut && target.count != 0) || target.bytes > SIZE_MAX) return false;
    return read.for_each(target.bytes, [&](const ExpertBlobSpan& span, uint64_t at) {
        LoadItem item = target;
        item.file = dst.file_fd(span.fd);
        item.off = span.offset;
        item.bytes = span.bytes;
        if (target.host) item.host = target.host + (size_t) at;
        else item.dev = static_cast<uint8_t*>(target.dev) + (size_t) at;
        dst.add(item);
        return true;
    });
}

}  // namespace basalt::core
