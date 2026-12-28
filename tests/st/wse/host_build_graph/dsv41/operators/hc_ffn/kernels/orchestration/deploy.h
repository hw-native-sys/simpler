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
#include "../../../../common/core_map.h"
#include <wse/collective_requirements.h>
#include <stdexcept>
#include <vector>
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/collective_plan.h"

namespace dsv41::hc_ffn {
#include "layout.h"
inline constexpr unsigned Owners = 80, Tensors = 5 * Owners;

using Shards = std::array<Tensor, Owners>;
inline void
deploy_results(const ChipTaskArgs &args, const Shards &post_z, const Shards &xffn, const Shards &ffn_coeff) {
    if (args.tensor_count() != Tensors || args.scalar_count() != 1 + Owners)
        throw std::invalid_argument("invalid HC FFN arguments");
    const auto device = rt_wse_device_id(), id = args.scalar<unsigned>(0);
    if (id >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid HC FFN Group");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(Owners);
    std::vector<std::array<Tensor, 8>> views(Owners);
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
        const auto io = v[0];
        v[0] = io.slice(0, 0, layout::Z);
        constexpr unsigned offsets[] = {layout::Z, layout::NORM, layout::FFN_COEFF};
        v[5] = post_z[rank];
        v[6] = xffn[rank];
        v[7] = ffn_coeff[rank];
        for (unsigned field = 0; field < 3; ++field) {
            const auto &output = v[5 + field];
            if (!output.is_contiguous || output.dtype != DataType::UINT8 ||
                output.nbytes() != layout::ACTIVATION_BYTES[field] ||
                output.buffer.addr + output.start_offset != io.buffer.addr + io.start_offset + offsets[field])
                throw std::invalid_argument("HC output differs from the activation view");
        }
        block.add_input(v[0]);
        block.add_inout(v[1]);
        block.add_input(v[2], v[3], v[4]);
        for (unsigned i = 5; i < 8; ++i)
            block.add_output(v[i]);
        block.add_scalar(rank, id, mask);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    orchestration::prepare_tables<layout::RANKS>(
        placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
    );
    orchestration::define_group(id, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(234, invocation, launch);
}

inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors) throw std::invalid_argument("invalid HC FFN tensors");
    Shards post_z, xffn, ffn_coeff;
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const auto &io = args.tensor(rank).ref();
        if (io.nbytes() != layout::IO_BYTES || io.dtype != DataType::UINT8 || !io.is_contiguous)
            throw std::invalid_argument("invalid HC FFN storage");
        post_z[rank] = io.slice(0, layout::Z, layout::FFN_COEFF);
        xffn[rank] = io.slice(0, layout::NORM, layout::IO_BYTES);
        ffn_coeff[rank] = io.slice(0, layout::FFN_COEFF, layout::NORM);
        post_z[rank].manual_dep = xffn[rank].manual_dep = ffn_coeff[rank].manual_dep = true;
    }
    deploy_results(args, post_z, xffn, ffn_coeff);
}
}  // namespace dsv41::hc_ffn
