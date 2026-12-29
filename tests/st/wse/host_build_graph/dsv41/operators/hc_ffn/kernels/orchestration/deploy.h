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
#include "../../../../common/core_map.h"
#include <stdexcept>
#include <vector>
#include <wse/collective_requirements.h>
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"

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

    struct ScalarSend {
        uint32_t src_off, dst_off, notify_off, dst_core, bytes;
    };
    constexpr unsigned MaxSends = 3;

    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(PhysicalCoreCount);
    unsigned next_block = Owners;
    std::vector<std::array<Tensor, 8>> views(Owners);
    std::array<std::array<Tensor, 4>, PhysicalCoreCount> ext_views{};
    std::array<bool, PhysicalCoreCount> owner_seen{};
    std::array<int, PhysicalCoreCount> core_to_block;
    core_to_block.fill(-1);
    std::array<orchestration::Placement, layout::RANKS> placement{};
    std::array<uint8_t *, layout::RANKS> frames{};
    std::array<std::vector<ScalarSend>, PhysicalCoreCount> outgoing;
    std::array<std::array<uint32_t, 3>, Owners> src_cores{};
    std::array<unsigned, Owners> masks{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};

    auto source_core = [&](const Tensor &source) {
        const auto address = source.buffer.addr + source.start_offset * get_element_size(source.dtype);
        for (unsigned candidate = 0; candidate < PhysicalCoreCount; ++candidate) {
            const auto source_window = rt_wse_local_sram(candidate);
            if (address >= source_window.base && address - source_window.base < source_window.bytes) return candidate;
        }
        throw std::invalid_argument("HC FFN source is outside local SRAM");
    };

    bool any_remote = false;
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const auto word = args.scalar<uint64_t>(1 + rank);
        const unsigned core = static_cast<unsigned>(word & 255u);
        const unsigned mask = static_cast<unsigned>((word >> 8) & 0xFFFFFFu);
        const auto offset = static_cast<uint32_t>(word >> 32);
        if (core >= owner_seen.size() || owner_seen[core] || mask >= 8)
            throw std::invalid_argument("invalid HC FFN owner");
        if (offset % layout::ALIGNMENT || offset > UINT32_MAX - layout::REQUIRED)
            throw std::invalid_argument("invalid HC FFN workspace offset");
        owner_seen[core] = true;
        core_to_block[core] = static_cast<int>(rank);
        masks[rank] = mask;
        if (mask) any_remote = true;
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
        std::memset(frames[rank] + layout::EXCHANGE, 0, layout::EXCHANGE_BYTES);
        for (unsigned field = 0; field < 3; ++field) {
            if (!(mask & (1u << field))) continue;
            const auto &source = v[2 + field];
            const auto address = source.buffer.addr + source.start_offset * get_element_size(source.dtype);
            const unsigned sc = source_core(source);
            if (sc == core) throw std::invalid_argument("HC FFN remote activation unexpectedly local");
            const auto src_win = rt_wse_local_sram(sc);
            const uint32_t bytes = layout::ACTIVATION_BYTES[field];
            const uint32_t src_off = orchestration::frame_offset(src_win.base, src_win.bytes, address, bytes, bytes, 1);
            const uint32_t dst_off = offset + layout::ACTIVATION_OFFSETS[field];
            const uint32_t notify_off = offset + layout::EXCHANGE + 8u * field;
            if (outgoing[sc].size() >= MaxSends)
                throw std::invalid_argument("HC FFN sender exceeds scalar send capacity");
            outgoing[sc].push_back({src_off, dst_off, notify_off, core, bytes});
            src_cores[rank][field] = sc;
        }
        for (auto &field : v)
            field.manual_dep = true;
    }

    orchestration::prepare_tables<layout::RANKS>(
        placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
    );

    auto pack_sends = [&](CoreTaskArgs &block, unsigned core) {
        const auto &sends = outgoing[core];
        for (unsigned i = 0; i < MaxSends; ++i) {
            if (i < sends.size()) {
                const auto &s = sends[i];
                block.add_scalar(
                    uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32),
                    uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.bytes) << 40)
                );
            } else {
                block.add_scalar(0ull, 0ull);
            }
        }
    };

    for (unsigned rank = 0; rank < Owners; ++rank) {
        const unsigned core = placement[rank].core;
        std::memcpy(frames[rank] + layout::EXCHANGE + 32, src_cores[rank].data(), sizeof(src_cores[rank]));
        const uint32_t notify_offs[3] = {
            placement[rank].offset + layout::EXCHANGE,
            placement[rank].offset + layout::EXCHANGE + 8u,
            placement[rank].offset + layout::EXCHANGE + 16u,
        };
        std::memcpy(frames[rank] + layout::EXCHANGE + 44, &core, sizeof(core));
        std::memcpy(frames[rank] + layout::EXCHANGE + 48, notify_offs, sizeof(notify_offs));
        auto &v = views[rank];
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
        const unsigned send_count = static_cast<unsigned>(outgoing[core].size());
        block.add_scalar(
            rank, id,
            uint64_t(masks[rank] | (any_remote ? 8u : 0u) | (send_count << 8)) | (uint64_t(core & 0xffu) << 16) |
                (uint64_t(device) << 32)
        );
        pack_sends(block, core);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    for (unsigned core = 0; core < PhysicalCoreCount; ++core) {
        if (owner_seen[core] || outgoing[core].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many HC FFN blocks");
        auto &sender = blocks[next_block++];
        auto &ev = ext_views[core];
        const auto src_win = rt_wse_local_sram(core);
        ev[0] = views[0][0];
        ev[0].buffer.addr = src_win.base + outgoing[core][0].src_off;
        ev[0].buffer.size = outgoing[core][0].bytes;
        ev[0].start_offset = 0;
        ev[0].ndims = 1;
        ev[0].shapes[0] = outgoing[core][0].bytes;
        ev[0].strides[0] = 1;
        ev[0].is_contiguous = true;
        ev[0].manual_dep = true;
        for (unsigned i = 0; i < 3; ++i) {
            ev[1 + i] = views[0][5 + i];
            ev[1 + i].manual_dep = true;
        }
        sender.add_input(ev[0]);
        sender.add_inout(views[0][1]);
        sender.add_input(views[0][2], views[0][3], views[0][4]);
        sender.add_output(ev[1], ev[2], ev[3]);
        const unsigned send_count = static_cast<unsigned>(outgoing[core].size());
        sender.add_scalar(
            Owners, id,
            uint64_t((any_remote ? 8u : 0u) | (send_count << 8)) | (uint64_t(core & 0xffu) << 16) |
                (uint64_t(device) << 32)
        );
        pack_sends(sender, core);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&sender);
    }

    orchestration::define_group(id, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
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
