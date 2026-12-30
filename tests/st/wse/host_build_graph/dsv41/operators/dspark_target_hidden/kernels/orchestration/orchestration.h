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
#include <array>
#include <vector>
#include <stdexcept>
#include "orchestration_api.h"

// ── Business Types ────────────────────

namespace dsv41::target_hidden {
using Shards = std::array<Tensor, 80>;
using Cores = std::array<unsigned, 80>;

// ── Business Orchestration ────────────

inline void preflight(const Shards &x, const Shards &features, const Cores &cores) {
    std::array<bool, 144> seen{};
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = cores[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid target_hidden placement");
        seen[core] = true;
        const auto window = rt_wse_local_sram(core);
        auto checked = [&](const Tensor &view, unsigned bytes, unsigned alignment) {
            const auto address = view.buffer.addr + view.start_offset;
            if (view.dtype != DataType::UINT8 || !view.is_device_memory() || !view.is_contiguous ||
                address < view.buffer.addr || view.nbytes() != bytes || address < window.base || bytes > window.bytes ||
                address - window.base > window.bytes - bytes || address % alignment ||
                (address - window.base) % alignment)
                throw std::invalid_argument("invalid dspark_target_hidden SRAM shard");
            return address;
        };

        const auto residual = checked(x[r], 4096, 2);
        const auto output = checked(features[r], 1024, 2);
        if (output < residual + 4096 && residual < output + 1024)
            throw std::invalid_argument("feature overlaps Combine output");
    }
}

// ── Leaf Tasks ────────────────────────

inline void
deploy(const Shards &x, const Shards &features, const Cores &cores, const std::vector<TaskId> &producers = {}) {
    std::vector<CoreTaskArgs> blocks(80);
    WseLaunchSpec spec;
    spec.thread_num = 4;
    for (unsigned r = 0; r < 80; ++r) {
        blocks[r].add_input(x[r]);
        blocks[r].add_output(features[r]);
        spec.placement.emplace_back(cores[r]);
        spec.block_args.push_back(&blocks[r]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(80);
    if (!producers.empty()) invocation.set_dependencies(producers.data(), producers.size());
    rt_submit_wse_task(230, invocation, spec);
    if (rt_is_fatal()) throw std::runtime_error("target_hidden submission failed");
}
}  // namespace dsv41::target_hidden
