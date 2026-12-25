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
inline constexpr unsigned Owners = 80, Tensors = 5 * Owners;

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args,
    const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            if (args.tensor_count() != Tensors || args.scalar_count() != 1 + Owners)
                throw std::invalid_argument("invalid HC FFN stage views");
            const auto device = rt_wse_device_id(), id = args.scalar<unsigned>(0);
            if (id >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid HC FFN Group");
            std::vector<wse::GroupEndpoint> members;
            std::vector<CoreTaskArgs> blocks(Owners);
            std::vector<std::array<Tensor, 5>> views(Owners);
            std::array<bool, 144> seen{};
            std::array<orchestration::Placement, layout::RANKS> placement{};
            std::array<uint8_t *, layout::RANKS> frames{};
            WseLaunchSpec launch;
            launch.thread_num = 4;
            launch.group_ids = {id};
            for (unsigned rank = 0; rank < Owners; ++rank) {
                const auto word = args.scalar<uint64_t>(1 + rank);
                const unsigned core = static_cast<unsigned>(word & 255u);
                const unsigned mask = static_cast<unsigned>((word >> 8) & 0xFFFFFFu);
                const auto offset = static_cast<uint32_t>(word >> 32);
                if (core >= seen.size() || seen[core] || mask >= 8) throw std::invalid_argument("invalid HC FFN owner");
                if (offset % layout::ALIGNMENT || offset > UINT32_MAX - layout::REQUIRED)
                    throw std::invalid_argument("invalid HC FFN workspace offset");
                seen[core] = true;
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({device, core, pe});
                auto &v = views[rank];
                v[0] = args.tensor(rank).ref();
                v[1] = args.tensor(Owners + rank).ref();
                for (unsigned field = 0; field < 3; ++field) {
                    v[2 + field] = args.tensor(2 * Owners + 3 * rank + field).ref();
                    if (!v[2 + field].is_contiguous || v[2 + field].nbytes() != layout::ACTIVATION_BYTES[field] ||
                        v[2 + field].dtype != (field == 2 ? DataType::FLOAT32 : DataType::BFLOAT16))
                        throw std::invalid_argument("HC activation");
                }
                const auto window = rt_wse_local_sram(core);
                if (orchestration::workspace_offset(
                        window, v[0], v[1], layout::IO_BYTES, layout::REQUIRED, layout::ALIGNMENT
                    ) != offset)
                    throw std::invalid_argument("HC workspace placement");
                placement[rank] = {device, core, offset};
                frames[rank] = reinterpret_cast<uint8_t *>(window.base + offset);
                for (auto &field : v)
                    field.manual_dep = true;
                auto &block = blocks[rank];
                block.add_inout(v[0]);
                block.add_inout(v[1]);
                block.add_input(v[2], v[3], v[4]);
                block.add_scalar(rank, id, mask);
                launch.placement.emplace_back(core);
                launch.block_args.push_back(&block);
            }
            orchestration::prepare_tables<layout::RANKS, layout::LANES>(
                placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
            );
            orchestration::define_group(id, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(234, invocation, launch);
        },
        incoming
    );
}

}  // namespace dsv41::hc_ffn
