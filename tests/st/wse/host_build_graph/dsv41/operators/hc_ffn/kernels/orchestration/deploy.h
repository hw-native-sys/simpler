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
#include <wse/collective_requirements.h>
#include <stdexcept>
#include <vector>
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/collective_plan.h"
namespace dsv41::hc_ffn {
#include "layout.h"
inline constexpr unsigned Tensors = 20 + 60, Scalars = 6 + 80;

// Low bits encode the owner and three inbound transfers. High 32 bits
// carry the physical frame offset relative to the owner's SRAM window.
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != Scalars) throw std::invalid_argument("HC FFN ABI");
    const unsigned child = args.scalar<unsigned>(0), id = args.scalar<unsigned>(5);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(1 + i);
    if (child >= 4 || devices[child] != rt_wse_device_id() || id >= 8)
        throw std::invalid_argument("HC FFN placement/Group");

    std::array<CoreTaskArgs, 20> blocks;
    std::array<simpler::hbg::Tensor, Tensors> views;
    std::array<bool, 120> seen{};
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    std::array<orchestration::Placement, layout::RANKS> placement{};
    std::array<uint8_t *, layout::RANKS> frames{};
    unsigned slot = 0;
    for (unsigned rank = 0; rank < 80; ++rank) {
        const auto word = args.scalar<uint64_t>(6 + rank);
        const unsigned owner = word & 255, mask = uint32_t(word) >> 8;
        const auto offset = static_cast<uint32_t>(word >> 32);
        if (owner >= seen.size() || seen[owner] || mask >= 8) throw std::invalid_argument("HC owner");
        if (offset % layout::ALIGNMENT || offset > UINT32_MAX - layout::REQUIRED)
            throw std::invalid_argument("HC frame offset");
        seen[owner] = true;
        placement[rank] = {devices[owner / 30], owner % 30, offset};
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({devices[owner / 30], owner % 30, pe});
        if (owner / 30 != child) continue;
        if (slot >= blocks.size()) throw std::invalid_argument("HC Block count");
        auto &block = blocks[slot];
        auto &frame = views[slot];
        frame = args.tensor(slot).ref();
        frame.manual_dep = true;
        block.add_inout(frame);

        for (unsigned field = 0; field < 3; ++field) {
            const auto index = 20 + 3 * slot + field;
            auto &source = views[index];
            source = args.tensor(index).ref();
            if (!source.is_contiguous || source.nbytes() != layout::ACTIVATION_BYTES[field] ||
                source.dtype != (field == 2 ? DataType::FLOAT32 : DataType::BFLOAT16))
                throw std::invalid_argument("HC activation");
            source.manual_dep = true;
            block.add_input(source);
        }
        if (frame.dtype != DataType::UINT8 || !frame.is_contiguous || frame.address_space != AddressSpace::DEVICE)
            throw std::invalid_argument("HC frame");
        const auto window = rt_wse_local_sram(owner % 30);
        const auto address = frame.buffer.addr + frame.start_offset;
        if (address < frame.buffer.addr || orchestration::frame_offset(
                                               window.base, window.bytes, address, frame.nbytes(), layout::REQUIRED,
                                               layout::ALIGNMENT, layout::WORKSPACE
                                           ) != offset)
            throw std::invalid_argument("HC frame placement");
        frames[rank] = reinterpret_cast<uint8_t *>(address);
        block.add_scalar(rank, id, mask);
        launch.placement.emplace_back(owner % 30);
        launch.block_args.push_back(&block);
        ++slot;
    }
    if (slot != blocks.size()) throw std::invalid_argument("HC local Block count");
    orchestration::prepare_tables<layout::RANKS, layout::LANES>(
        placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
    );
    orchestration::define_group(id, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(234, invocation, launch);
}
}  // namespace dsv41::hc_ffn
