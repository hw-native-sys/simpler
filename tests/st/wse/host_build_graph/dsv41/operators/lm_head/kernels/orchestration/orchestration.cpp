/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include "orchestration.h"

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41::lm_head;
struct Projection {
    Shards source, partial, weight;
    Cores cores;
};
Projection decode(const ChipTaskArgs &root);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    const auto plan = decode(root);
    project<true>(plan.source, plan.weight, plan.partial, plan.cores);
}

// ── Argument Decoding ─────────────────

namespace {
Projection decode(const ChipTaskArgs &root) {
    constexpr unsigned ranks = dsv41::vocab::Ranks;
    if (root.tensor_count() != 3 * ranks || root.scalar_count() != ranks / 8)
        throw std::invalid_argument("invalid LM root arguments");

    // Physical ids arrive in rank order. All three local operands must follow the same remapping.
    Projection plan{};
    std::array<bool, 144> seen{};
    for (unsigned rank = 0; rank < ranks; ++rank) {
        const unsigned core = (root.scalar<uint64_t>(rank / 8) >> (8 * (rank % 8))) & 255u;
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid LM projection core");
        seen[core] = true;
        plan.cores[rank] = core;
        plan.source[rank] = root.tensor(3 * rank).ref();
        plan.partial[rank] = root.tensor(3 * rank + 1).ref();
        plan.weight[rank] = root.tensor(3 * rank + 2).ref();

        // Full X precedes the score view. Weights have an independent allocation on this core.
        const auto window = rt_wse_local_sram(core);
        auto local = [&](const Tensor &view, unsigned bytes) {
            const auto address = view.buffer.addr + view.start_offset;
            if (view.dtype != DataType::UINT8 || !view.is_device_memory() || !view.is_contiguous || view.ndims != 1 ||
                view.nbytes() != bytes || view.manual_dep || address < view.buffer.addr || bytes > view.buffer.size ||
                view.start_offset > view.buffer.size - bytes || address % 2 || address < window.base ||
                bytes > window.bytes || address - window.base > window.bytes - bytes)
                throw std::invalid_argument("invalid LM projection shard");
            return address - window.base;
        };
        const unsigned scores = dsv41::vocab::score_bytes(rank);
        const unsigned weights = (scores / 16) * 10240;
        const auto x = local(plan.source[rank], 81920);
        const auto y = local(plan.partial[rank], scores);
        const auto w = local(plan.weight[rank], weights);
        if (y != x + 81920 || (w < y + scores && x < w + weights))
            throw std::invalid_argument("invalid LM projection layout");
    }
    return plan;
}
}  // namespace
