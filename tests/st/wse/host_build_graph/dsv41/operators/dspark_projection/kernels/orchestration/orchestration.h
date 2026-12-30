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
#include <cstring>
#include <vector>
#include <stdexcept>
#include "orchestration_api.h"
#include "layout.h"

// ── Business Types ────────────────────

namespace dsv41::projection {
using Shards = std::array<Tensor, 80>;
using Cores = std::array<unsigned, 80>;

// ── Business Orchestration ────────────

inline void preflight(
    const Shards &features, const Shards &weights, const Shards &gamma, const Shards &c, const Shards &workspace,
    const Cores &cores, unsigned n
) {
    if (!n || n > 8) throw std::invalid_argument("invalid valid row count");
    std::array<bool, 144> seen{};
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = cores[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid projection placement");
        seen[core] = true;
        const auto window = rt_wse_local_sram(core);
        auto checked = [&](const Tensor &view, unsigned bytes, unsigned alignment) {
            const auto address = view.buffer.addr + view.start_offset;
            if (view.dtype != DataType::UINT8 || !view.is_device_memory() || !view.is_contiguous ||
                address < view.buffer.addr || view.nbytes() != bytes || address < window.base || bytes > window.bytes ||
                address - window.base > window.bytes - bytes || address % alignment ||
                (address - window.base) % alignment)
                throw std::invalid_argument("invalid dspark_projection SRAM shard");
            return address;
        };

        const auto state = checked(workspace[r], workspace[r].nbytes(), alignof(Workspace));
        const auto output = checked(c[r], 1024, alignof(Workspace));
        if (workspace[r].nbytes() < sizeof(Workspace) ||
            (output < state + workspace[r].nbytes() && state < output + 1024))
            throw std::invalid_argument("invalid projection workspace");
        auto input = [&](const Tensor &operand, unsigned bytes) {
            const auto start = checked(operand, bytes, alignof(Workspace));
            if ((start < state + workspace[r].nbytes() && state < start + bytes) ||
                (start < output + 1024 && output < start + bytes))
                throw std::invalid_argument("projection input overlaps output or workspace");
        };
        input(features[r], 8 * Width * 2);
        input(weights[r], 64 * Width * 2);
        input(gamma[r], 128);
    }
}

// ── Leaf Tasks ────────────────────────

inline void deploy(
    const Shards &features, const Shards &weights, const Shards &gamma, const Shards &c, const Shards &workspace,
    const Cores &cores, unsigned n
) {
    std::vector<CoreTaskArgs> blocks(80);
    WseLaunchSpec spec;
    spec.thread_num = 4;
    wse::CollectiveGroup<Ranks> group{};
    std::array<wse::CollectiveBuffer, Ranks> buffers{};
    std::array<uint8_t *, Ranks> frames{};
    for (unsigned r = 0; r < 80; ++r) {
        auto address = workspace[r].buffer.addr + workspace[r].start_offset;
        frames[r] = reinterpret_cast<uint8_t *>(address);
        group.members[r] = {rt_wse_device_id(), cores[r]};
        const uint32_t offset = address - rt_wse_local_sram(cores[r]).base;
        buffers[r] = buffer(offset);
        blocks[r].add_input(features[r]);
        blocks[r].add_input(weights[r]);
        blocks[r].add_input(gamma[r]);
        blocks[r].add_output(c[r]);
        blocks[r].add_inout(workspace[r]);
        spec.placement.emplace_back(cores[r]);
        spec.block_args.push_back(&blocks[r]);
    }
    // A deployment initializes the collective once. Every request updates its valid prefix.
    for (unsigned r = 0; r < Ranks; ++r) {
        auto &frame = *reinterpret_cast<Workspace *>(frames[r]);
        if (!frames[r][offsetof(Workspace, ready)]) {
            std::memset(frames[r], 0, sizeof(Workspace));
            group.local_rank = r;
            frame.group = group;
            frame.buffers = buffers;
            frames[r][offsetof(Workspace, ready)] = 1;
        }
        frame.valid = n;
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(80);
    rt_submit_wse_task(236, invocation, spec);
    if (rt_is_fatal()) throw std::runtime_error("projection submission failed");
}
}  // namespace dsv41::projection
