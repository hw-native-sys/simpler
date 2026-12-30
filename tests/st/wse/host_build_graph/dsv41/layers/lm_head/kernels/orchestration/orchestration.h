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
#pragma once
#include <stdexcept>
#include "orchestration_api.h"
#include "../../../../operators/hc_qa/kernels/orchestration/orchestration.h"
#include "../../../../operators/lm_head/kernels/orchestration/orchestration.h"

// ── Business Types ────────────────────

namespace dsv41::output_head {
using hc_head::HiddenShards;
using hc_head::VocabShards;
using Cores = std::array<unsigned, vocab::Ranks>;
inline constexpr unsigned ReplicaBytes = 8 * 5120 * sizeof(uint16_t);
inline constexpr unsigned ScratchBytes = 96 * 1024;

// ── Business Orchestration ────────────

inline void deploy(
    const HiddenShards &x, const HiddenShards &pre, const HiddenShards &gamma, const VocabShards &weight,
    const HiddenShards &h, const HiddenShards &z, const VocabShards &logits, const VocabShards &workspace,
    const Cores &cores, const VocabShards *replicas = nullptr, bool target = false
) {
    // The standalone head exposes all full Z replicas for validation. In Draft
    // keep the same intermediate views private to the graph's per-Core budget.
    VocabShards local{};
    if (!replicas) {
        for (unsigned rank = 0; rank < vocab::Ranks; ++rank)
            local[rank] = workspace[rank].slice(0, ScratchBytes, ScratchBytes + ReplicaBytes);
        replicas = &local;
    }
    hc_head::deploy(x, pre, gamma, h, z, *replicas, workspace, cores, target ? 8 : 7);
    lm_head::project(*replicas, weight, logits, cores);
}

// Check all local aliases before K253 or K255 writes a collective table.
inline void preflight(
    const HiddenShards &x, const HiddenShards &pre, const HiddenShards &gamma, const VocabShards &weight,
    const HiddenShards &h, const HiddenShards &z, const VocabShards &logits, const VocabShards &workspace,
    const Cores &cores, const VocabShards *replicas = nullptr
) {
    std::array<bool, 144> seen{};
    for (unsigned rank = 0; rank < vocab::Ranks; ++rank) {
        const auto core = cores[rank];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid output head placement");
        seen[core] = true;
        const auto window = rt_wse_local_sram(core);
        std::array<std::pair<unsigned, unsigned>, 9> ranges{};
        unsigned count = 0;
        auto admit = [&](const Tensor &view, unsigned bytes, unsigned alignment) {
            const auto address = view.buffer.addr + view.start_offset;
            if (view.dtype != DataType::UINT8 || !view.is_device_memory() || !view.is_contiguous || view.ndims != 1 ||
                view.nbytes() != bytes || view.manual_dep || address < view.buffer.addr || bytes > view.buffer.size ||
                view.start_offset > view.buffer.size - bytes)
                throw std::invalid_argument("invalid output head shard");
            const auto offset = address - window.base;
            if (address < window.base || bytes > window.bytes || offset > window.bytes - bytes || address % alignment ||
                offset % alignment)
                throw std::invalid_argument("misplaced output head shard");
            for (unsigned i = 0; i < count; ++i)
                if (offset < ranges[i].second && ranges[i].first < offset + bytes)
                    throw std::invalid_argument("overlapping output head shards");
            ranges[count++] = {static_cast<unsigned>(offset), static_cast<unsigned>(offset + bytes)};
        };
        if (rank < hc_head::HiddenRanks) {
            admit(x[rank], 8 * 4 * 64 * 2, 2);
            admit(pre[rank], 8 * 4 * 4, 4);
            admit(gamma[rank], 64 * 2, 2);
            admit(h[rank], hc_head::ShardBytes, 2);
            admit(z[rank], hc_head::ShardBytes, 2);
        }
        const auto width = vocab::boundary(rank + 1) - vocab::boundary(rank);
        admit(weight[rank], width * 5120 * 2, 2);
        admit(logits[rank], vocab::score_bytes(rank), alignof(uint16_t));
        if (replicas) admit((*replicas)[rank], ReplicaBytes, 2);
        admit(workspace[rank], replicas ? ScratchBytes : 2 * ScratchBytes, alignof(hc_head::Statistics));
    }
}

}  // namespace dsv41::output_head
