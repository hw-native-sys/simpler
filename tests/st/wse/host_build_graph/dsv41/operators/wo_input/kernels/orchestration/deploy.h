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
#include <cstdint>
#include <wse/collective_requirements.h>
#include <stdexcept>
#include <vector>
#include <array>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/collective_plan.h"

namespace dsv41::wo_input {
#include "layout.h"
inline constexpr unsigned Scalars = 8 + 4 * CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    if (args.scalar_count() != Scalars) throw std::invalid_argument("WO input ABI");
    const auto child = args.scalar<unsigned>(0), collect = args.scalar<unsigned>(5);
    const unsigned attention_count = args.scalar<unsigned>(6);
    const uint64_t transfers = args.scalar<uint64_t>(7);
    const unsigned remote_rotation = transfers & 0xffffu;
    const bool local_packets = transfers & (1u << 16);
    if (child >= 4 || collect >= 8 || args.scalar<unsigned>(1 + child) != rt_wse_device_id() || transfers >> 17 ||
        (local_packets && (attention_count != 16 || remote_rotation)))
        throw std::invalid_argument("invalid WO input Device, Group or transfer plan");
    if (attention_count != 0 && attention_count != 1 && attention_count != 16)
        throw std::invalid_argument("WO input attention requires local heads, a complete source or 16 roots");
    if (args.tensor_count() != static_cast<int>(32 + attention_count)) throw std::invalid_argument("WO input ABI");
    const CoreList local(args, 8 + child * CoreListWords);
    std::vector<wse::GroupEndpoint> members;
    for (unsigned device = 0; device < 4; ++device) {
        if (local_packets && device != child) continue;
        const CoreList row(args, 8 + device * CoreListWords);
        for (unsigned block = 0; block < 16; ++block)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({args.scalar<unsigned>(1 + device), row.core_at(block), pe});
    }
    orchestration::define_group(collect, members, true);
    constexpr unsigned count = 16;
    std::array<CoreTaskArgs, count> blocks;
    std::array<std::array<Tensor, 10>, count> views;
    std::array<orchestration::Placement, count> placement{};
    std::array<uint8_t *, count> frames{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {collect};
    for (unsigned block = 0; block < count; ++block) {
        const unsigned rank = (block / 8) * 32 + child * 8 + block % 8;
        auto &v = views[block];
        v[0] = args.tensor(block).ref();
        const auto &frame = v[0];
        const auto core = local.core_at(block);
        const auto window = rt_wse_local_sram(core);
        const auto address = frame.buffer.addr + frame.start_offset;
        if (frame.dtype != DataType::UINT8 || !frame.is_contiguous || frame.address_space != AddressSpace::DEVICE ||
            address < frame.buffer.addr)
            throw std::invalid_argument("WO input frame");
        const auto offset = orchestration::frame_offset(
            window.base, window.bytes, address, frame.nbytes(), layout::REQUIRED, layout::ALIGNMENT, layout::WORKSPACE
        );
        placement[block] = {rt_wse_device_id(), core, offset};
        frames[block] = reinterpret_cast<uint8_t *>(address);
        v[1] = args.tensor(16 + block).ref();
        for (unsigned source = 0; source < 8; ++source) {
            const unsigned root = 2 * source + rank / 32;
            if (attention_count) {
                auto root_view = args.tensor(32 + (attention_count == 1 ? 0 : root)).ref();
                if (attention_count == 1) {
                    const uint32_t shape[] = {32, 512};
                    root_view = root_view.slice(0, root, root + 1).reshape(shape, 2, true);
                }
                v[2 + source] = root_view.slice(0, rank % 32, rank % 32 + 1, 1, true);
            } else {
                const uint32_t shape[] = {1, 512};
                const auto row = v[0].buffer.addr + v[0].start_offset + layout::HEADS + 1024 * source;
                v[2 + source] = simpler::hbg::make_tensor_external(
                    reinterpret_cast<void *>(row), shape, 2, DataType::BFLOAT16, true, v[0].version, v[0].address_space
                );
                v[2 + source].owner_task_id = v[0].owner_task_id;
            }
        }
        for (auto &view : v)
            view.manual_dep = true;
        blocks[block].add_inout(v[0]);
        for (unsigned field = 1; field < v.size(); ++field)
            blocks[block].add_input(v[field]);
        blocks[block].add_scalar(collect);
        blocks[block].add_scalar(((remote_rotation >> block) & 1) | (attention_count ? 2 : 0));
        launch.placement.emplace_back(local.core_at(block));
        launch.block_args.push_back(&blocks[block]);
    }
    orchestration::prepare_tables<layout::RANKS, 1>(
        placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
    );
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(26, invocation, launch);
}
}  // namespace dsv41::wo_input
