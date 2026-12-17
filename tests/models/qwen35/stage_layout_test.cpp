#include "models/qwen35/stage_layout.hpp"

#include <cstdio>

using basalt::models::qwen35::StageLayout;
using basalt::models::qwen35::StageRole;

int main() {
    const auto front = StageLayout::split(StageRole::Front, 32, 64);
    const auto rear = StageLayout::split(StageRole::Rear, 32, 64);
    if (!front || !rear || front->begin != 0 || front->end != 32 || rear->begin != 32 || rear->end != 64 ||
        !front->owns_embedding() || front->owns_head() || rear->owns_embedding() || !rear->owns_head()) return 1;
    if (!front->owns_block_tensor("blk.31.attn_q.weight") || rear->owns_block_tensor("blk.31.attn_q.weight") ||
        front->owns_block_tensor("blk.32.ffn_gate.scale") || !rear->owns_block_tensor("blk.32.ffn_gate.scale") ||
        front->owns_block_tensor("output.weight") || !rear->owns_block_tensor("output.weight") ||
        !rear->owns_block_tensor("output_norm.weight") || rear->owns_block_tensor("token_embd.weight")) return 2;
    for (const char* name : {"dflash.fc.0.weight", "mtp.fc.weight", "blk.64.nextn.eh_proj.weight", "blk.31.nextn.bad",
                             "blk.abc.attn_norm.weight", "blk.-0.attn_norm.weight", "blk.031.attn_norm.weight",
                             "blk.32..ffn_gate.weight", "blk.999999999999.ffn_gate.weight", "output.unknown"})
        if (front->owns_block_tensor(name) || rear->owns_block_tensor(name)) return 3;
    if (StageLayout::split(StageRole::Front, 0, 64) || StageLayout::split(StageRole::Rear, 64, 64) ||
        StageLayout::split(static_cast<StageRole>(0), 32, 64)) return 4;
    if (!StageLayout::split(StageRole::Rear, 16, 32)->owns_layer(31)) return 5;
    std::puts("qwen35 stage ownership OK");
    return 0;
}
