// One bounded expert read behind DeepSeek's packed [gate|up|down] ABI. A .basalt
// pack uses one span; a raw IQ GGUF uses one span per role, possibly across files.
#pragma once

#include "basalt/core/expert_blob_read.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace basalt::models::deepseek41 {

using core::ExpertBlobRead;

inline bool plan_packed_expert_read(int fd, uint64_t section_at, uint64_t section_bytes,
                                   uint64_t offset_in_section, uint64_t blob_bytes, ExpertBlobRead& out) {
    out = {};
    if (fd < 0 || !blob_bytes || offset_in_section > section_bytes || blob_bytes > section_bytes - offset_in_section ||
        section_bytes > std::numeric_limits<uint64_t>::max() - section_at)
        return false;
    out.spans[0] = {fd, section_at + offset_in_section, blob_bytes};
    out.count = 1;
    out.bytes = blob_bytes;
    return true;
}

// Extent of a whole role tensor. Descriptors are opened and owned by the caller.
struct ExpertRoleTensor {
    int fd = -1;
    int type = -1;
    uint64_t offset = 0, bytes = 0, file_bytes = 0;
    std::array<uint64_t, 3> shape{};  // GGUF order [in, out, experts]
};

inline uint64_t deepseek_iq_block_bytes(int type) {
    // All of the AtomicChat 1214 IQ1_M slice's routed types are supported by
    // the grouped CUDA gate/up and down paths. NVFP4/other blobs may require
    // extra scales or padded rows; this reference reader deliberately rejects them.
    switch (type) {
    case 16: return 66;  // IQ2_XXS
    case 19: return 50;  // IQ1_S
    case 22: return 82;  // IQ2_S
    case 29: return 56;  // IQ1_M
    default: return 0;
    }
}

inline bool plan_gguf_expert_read(const std::array<ExpertRoleTensor, 3>& tensors,
                                 uint64_t n_embd, uint64_t n_ff, uint64_t n_expert, uint64_t expert,
                                 ExpertBlobRead& out) {
    out = {};
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
    if (!n_embd || !n_ff || n_embd % 256 || n_ff % 256 || !n_expert || expert >= n_expert ||
        tensors[0].type != tensors[1].type)
        return false;
    ExpertBlobRead planned;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t width = i == 2 ? n_ff : n_embd;
        const uint64_t height = i == 2 ? n_embd : n_ff;
        const uint64_t block = deepseek_iq_block_bytes(t.type);
        if (t.fd < 0 || !block || t.shape != std::array<uint64_t, 3>{width, height, n_expert} ||
            t.offset > t.file_bytes || t.bytes > t.file_bytes - t.offset || width / 256 > max / block)
            return false;
        const uint64_t row_bytes = (width / 256) * block;
        if (height > max / row_bytes) return false;
        const uint64_t stride = row_bytes * height;
        if (n_expert > max / stride || t.bytes != n_expert * stride || stride > max - planned.bytes)
            return false;
        planned.spans[i] = {t.fd, t.offset + expert * stride, stride};
        planned.bytes += stride;
    }
    planned.count = 3;
    out = planned;
    return true;
}

}  // namespace basalt::models::deepseek41
