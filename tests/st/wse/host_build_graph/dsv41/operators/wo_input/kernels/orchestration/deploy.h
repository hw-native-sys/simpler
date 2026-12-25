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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/collective_plan.h"

namespace dsv41::wo_input {
#include "layout.h"

template <class Args>
inline orchestration::Tasks
deploy(orchestration::Composition &graph, const Args &root, const orchestration::Tasks &incoming = {}) {
    const auto device = rt_wse_device_id();
    if (unsigned(root.tensor_count()) < 192 ||
        (unsigned(root.scalar_count()) != 4 && unsigned(root.scalar_count()) != 12))
        throw std::invalid_argument("invalid WO input root arguments");
    const unsigned group = root.template scalar<unsigned>(0);
    const unsigned attention = root.template scalar<unsigned>(1);
    const unsigned local_flag = root.template scalar<unsigned>(2);
    const uint64_t remote_mask = root.template scalar<uint64_t>(3);
    if (unsigned(root.tensor_count()) != 192 + attention || (attention != 0 && attention != 1 && attention != 16) ||
        group >= WSE_GROUP_COUNT || local_flag > 1)
        throw std::invalid_argument("invalid WO input attention or flag arguments");
    const bool explicit_placement = unsigned(root.scalar_count()) == 12;
    const bool local_packets = local_flag != 0;
    if (local_packets && (attention != 16 || remote_mask != 0))
        throw std::invalid_argument("local WO packet groups require 16 attention roots and local rotation");
    std::array<std::vector<wse::GroupEndpoint>, 4> members;
    std::vector<CoreTaskArgs> blocks(64);
    std::vector<std::array<Tensor, 11>> views(64);
    std::array<orchestration::Placement, 64> placement{};
    std::array<uint8_t *, 64> frames{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (group + (local_packets ? 3 : 0) >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid WO packet Group IDs");
    for (unsigned i = 0; i < (local_packets ? 4u : 1u); ++i)
        launch.group_ids.push_back(group + i);
    const unsigned placement_word = explicit_placement ? 4 : unsigned(root.scalar_count());
    for (unsigned index = 0; index < 64; ++index) {
        const unsigned reticle = index / 16, block = index % 16;
        const unsigned rank = (block / 8) * 32 + reticle * 8 + block % 8;
        const unsigned cohort = local_packets ? reticle : 0;
        const auto core = physical_core_id(root, placement_word, index, region_owner(reticle, block));
        for (unsigned pe = 0; pe < 4; ++pe)
            members[cohort].push_back({device, core, pe});
        auto &v = views[index];
        v[0] = root.tensor(index).ref();
        v[1] = root.tensor(64 + index).ref();
        const auto window = rt_wse_local_sram(core);
        const auto offset =
            orchestration::workspace_offset(window, v[0], v[1], layout::IO_BYTES, layout::REQUIRED, layout::ALIGNMENT);
        placement[index] = {device, core, offset};
        frames[index] = reinterpret_cast<uint8_t *>(window.base + offset);
        v[2] = root.tensor(128 + index).ref();
        for (unsigned source = 0; source < 8; ++source) {
            const unsigned head_root = 2 * source + rank / 32;
            if (attention) {
                auto root_view = root.tensor(192 + (attention == 1 ? 0 : head_root)).ref();
                if (attention == 1) {
                    const uint32_t shape[] = {32, 512};
                    root_view = root_view.slice(0, head_root, head_root + 1).reshape(shape, 2, true);
                }
                v[3 + source] = root_view.slice(0, rank % 32, rank % 32 + 1, 1, true);
            } else {
                const uint32_t shape[] = {1, 512};
                const auto row = v[0].buffer.addr + v[0].start_offset + layout::HEADS + 1024 * source;
                v[3 + source] = simpler::hbg::make_tensor_external(
                    reinterpret_cast<void *>(row), shape, 2, DataType::BFLOAT16, true, v[0].version, v[0].address_space
                );
                v[3 + source].owner_task_id = v[0].owner_task_id;
            }
        }
        for (auto &view : v)
            view.manual_dep = true;
        blocks[index].add_inout(v[0]);
        blocks[index].add_inout(v[1]);
        for (unsigned field = 2; field < v.size(); ++field)
            blocks[index].add_input(v[field]);
        blocks[index].add_scalar(group + cohort);
        blocks[index].add_scalar(((remote_mask >> index) & 1u) | (attention ? 2u : 0u));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[index]);
    }
    if (local_packets) {
        for (unsigned reticle = 0; reticle < 4; ++reticle) {
            std::array<orchestration::Placement, 16> sub_placement{};
            std::array<uint8_t *, 16> sub_frames{};
            for (unsigned i = 0; i < 16; ++i) {
                sub_placement[i] = placement[16 * reticle + i];
                sub_frames[i] = frames[16 * reticle + i];
            }
            orchestration::prepare_tables<layout::RANKS, 1>(
                sub_placement, sub_frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
            );
        }
    } else {
        orchestration::prepare_tables<layout::RANKS, 1>(
            placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
        );
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            for (unsigned i = 0; i < launch.group_ids.size(); ++i)
                orchestration::define_group(launch.group_ids[i], members[i], true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(64);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(26, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::wo_input
