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
#include <vector>
#include "layout.h"
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>

namespace dsv41::ffn {
namespace {
using Tensor = simpler::hbg::Tensor;
inline Tensor typed_view(Tensor value, DataType dtype, std::initializer_list<uint32_t> shape) {
    const uint64_t element = get_element_size(dtype);
    uint64_t count = 1;
    for (const auto size : shape)
        count *= size;
    if (!value.is_contiguous || value.dtype != DataType::UINT8 || value.start_offset % element ||
        value.nbytes() != count * element || shape.size() > MAX_TENSOR_DIMS)
        throw std::invalid_argument("typed operand exceeds its admitted byte view");
    value.start_offset /= element;
    value.dtype = dtype;
    value.ndims = shape.size();
    uint64_t stride = 1;
    auto end = shape.end();
    for (int i = int(value.ndims) - 1; i >= 0; --i) {
        value.shapes[i] = *--end;
        value.strides[i] = stride;
        stride *= value.shapes[i];
    }
    value.extent_elem_cache = count;
    return value;
}

struct Place {
    unsigned child, core;
};
struct Blob {
    uint64_t field[4][6]{}, bytes = 0;
    Blob() {
        for (unsigned slot = 0; slot < 4; ++slot) {
            const unsigned pack = slot == 3 ? 1 : 2;
            const uint64_t sizes[] = {5120 * 2304 / pack, 2304 * 160,         5120 * 2304 / pack,
                                      2304 * 160,         2304 * 5120 / pack, 5120 * 72};
            for (unsigned i = 0; i < 6; ++i) {
                field[slot][i] = bytes;
                bytes += sizes[i];
            }
        }
    }
};
}  // namespace
// Composition orders incoming tasks and Core reuse; declared Groups order remote reads.
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != 242 || args.scalar_count() != 12) throw std::invalid_argument("FFN ABI");
    const unsigned cap = args.scalar<unsigned>(0), child = args.scalar<unsigned>(1);
    if (!cap || cap % 8 || child >= 4) throw std::invalid_argument("FFN native capacity/child");
    const Layout layout(cap);
    const Blob blob;
    if (args.tensor(240).ref().numel() != blob.bytes) throw std::invalid_argument("FFN complete weight encoding");
    std::array<Place, 120> places{};
    const uint32_t count_index[] = {0};
    if (get_tensor_data(args.tensor(241).ref(), 1, count_index) != places.size())
        throw std::invalid_argument("FFN physical placement size");
    std::array<bool, 120> seen{};
    for (unsigned rank = 0; rank < 120; ++rank) {
        const uint32_t index[] = {rank + 1};
        const auto owner = get_tensor_data(args.tensor(241).ref(), 1, index);
        if (owner >= 120 || seen[owner]) throw std::invalid_argument("FFN placement requires a 120-Core bijection");
        seen[owner] = true;
        places[rank] = {unsigned(owner / 30), unsigned(owner % 30)};
    }
    auto frame = [&](unsigned rank) -> const Tensor & {
        const auto p = places[rank];
        return args.tensor(30 * p.child + p.core).ref();
    };
    auto gate = [&](unsigned rank) {
        auto value = args.tensor(120 + rank).ref();
        if (value.ndims == 2 && value.shapes[0] == 4) {
            unsigned slot = 0;
            for (unsigned expert = 0; expert < 4; ++expert)
                if (lane_of(up_members(expert), rank) != InvalidLane) slot = expert;
            const uint32_t flat[] = {uint32_t(value.numel())};
            value = value.reshape(flat, 1, true)
                        .slice(0, uint64_t(slot) * value.shapes[1], uint64_t(slot + 1) * value.shapes[1]);
        }
        return value;
    };
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(2 + i);
    const auto group = args.scalar<unsigned>(6);
    if (group >= 8) throw std::invalid_argument("FFN native Group ID");
    if (devices[child] != rt_wse_device_id()) throw std::invalid_argument("FFN native Device binding");
    for (unsigned rank = 0; rank < 120; ++rank)
        if (frame(rank).numel() < layout.bytes) throw std::invalid_argument("FFN frame extent");
    std::vector<wse::GroupMember> physical;
    for (const auto &place : places)
        for (unsigned pe = 0; pe < 4; ++pe)
            physical.push_back({devices[place.child], place.core, pe});
    orchestration::define_group(group, physical, true);
    const bool keep_down_shards = args.scalar<unsigned>(11);
    std::array<std::vector<unsigned>, 4> columns;
    uint64_t publication_roots = 0;
    for (unsigned slot = 0; slot < 4; ++slot) {
        const auto up = up_members(slot);
        auto &down = columns[slot];
        down = down_members(slot);
        // Resident shards follow ascending logical rank. The full result stays on the expert root.
        if (keep_down_shards) std::sort(down.begin(), down.end());
        publication_roots |= uint64_t(lane_of(down, up.front())) << (7 * slot);
    }
    auto directory = [&](unsigned index, const std::vector<unsigned> &members, bool publication, unsigned slot) {
        for (unsigned first = 0; first < members.size(); first += 20) {
            const unsigned count = std::min(20u, unsigned(members.size()) - first);
            std::array<Tensor, 20> sources;
            uint64_t children = 0, cores[2]{};
            for (unsigned i = 0; i < 20; ++i) {
                const auto rank = members[first + (i < count ? i : 0)];
                const auto p = places[rank];
                const auto offset = publication ? layout.down[slot].local : layout.hq;
                const auto bytes =
                    publication ? uint64_t(cap) * (slot == 3 ? 256 : 128) : layout.hs + 3 * cap - layout.hq;
                sources[i] = frame(rank).slice(0, offset, offset + bytes);
                if (i < count) {
                    children |= uint64_t(p.child) << (2 * i);
                    cores[i / 12] |= uint64_t(p.core) << (5 * (i % 12));
                }
            }
            std::array<CoreTaskArgs, 30> blocks;
            std::array<Tensor, 30> targets;
            WseLaunchSpec launch;
            launch.thread_num = 4;
            for (unsigned core = 0; core < 30; ++core) {
                targets[core] = args.tensor(30 * child + core)
                                    .ref()
                                    .slice(0, layout.tables[index], layout.tables[index] + 120 * 40);
                targets[core].manual_dep = true;
                blocks[core].add_inout(targets[core]);
                for (auto &source : sources) {
                    source.manual_dep = true;
                    blocks[core].add_input(source);
                }
                blocks[core].add_scalar(
                    first, count, children, devices[0], devices[1], devices[2], devices[3], cores[0], cores[1]
                );
                launch.placement.emplace_back(core);
                launch.block_args.push_back(&blocks[core]);
            }
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(30);
            orchestration::submit(Directory, invocation, launch);
        }
    };
    for (unsigned slot = 0; slot < 4; ++slot) {
        directory(slot, hidden_members(slot), false, slot);
        directory(4 + slot, columns[slot], true, slot);
    }
    std::array<CoreTaskArgs, 30> blocks;
    std::array<Tensor, 30> owned;
    std::array<std::array<Tensor, 22>, 30> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    const auto &weights = args.tensor(240).ref();
    auto matrix = [&](uint64_t start, unsigned rows, unsigned columns) {
        return typed_view(weights.slice(0, start, start + rows * columns, 1, true), DataType::UINT8, {rows, columns});
    };
    for (unsigned rank = 0; rank < 120; ++rank) {
        const auto p = places[rank];
        if (p.child != child) continue;
        auto &block = blocks[p.core];
        auto &view = views[p.core];
        owned[p.core] = frame(rank);
        owned[p.core].manual_dep = true;
        block.add_inout(owned[p.core]);
        const unsigned qoffset = args.scalar<unsigned>(7), soffset = args.scalar<unsigned>(8),
                       count_offset = args.scalar<unsigned>(9);
        view[0] = gate(rank).slice(0, qoffset, qoffset + cap * 5120);
        view[1] = gate(rank).slice(0, soffset, soffset + cap * 160);
        view[0] = typed_view(view[0], DataType::UINT8, {cap, 5120});
        view[1] = typed_view(view[1], DataType::UINT8, {cap, 160});
        view[0].manual_dep = true;
        view[1].manual_dep = true;
        block.add_input(view[0]);
        block.add_input(view[1]);
        for (unsigned slot = 0; slot < 4; ++slot) {
            view[2 + slot] = gate(up_members(slot)[0]).slice(0, count_offset, count_offset + 8);
            view[2 + slot] = typed_view(view[2 + slot], DataType::UINT64, {1});
            view[2 + slot].manual_dep = true;
            block.add_input(view[2 + slot]);
        }
        for (unsigned slot = 0; slot < 4; ++slot) {
            const unsigned offset = args.scalar<unsigned>(10);
            view[6 + slot] = gate(up_members(slot)[0]).slice(0, offset, offset + cap * 8);
            view[6 + slot] = typed_view(view[6 + slot], DataType::UINT32, {cap, 2});
            view[6 + slot].manual_dep = true;
            block.add_input(view[6 + slot]);
        }
        // Unused projection slots retain an admitted read-only descriptor. Only active lanes load weights.
        for (unsigned i = 10; i < view.size(); ++i)
            view[i] = weights;
        unsigned upslot = 0;
        uint64_t hidden = 0, down = 0, sizes = 0;
        for (unsigned slot = 0; slot < 4; ++slot) {
            const auto up = up_members(slot);
            const auto up_lane = lane_of(up, rank), down_lane = lane_of(columns[slot], rank);
            const auto *field = blob.field[slot];
            const unsigned pack = slot == 3 ? 1 : 2;
            if (up_lane != InvalidLane) {
                upslot = slot + 1;
                const unsigned width = 2304 / up.size(), first = up_lane * width;
                for (unsigned part : {0u, 2u}) {
                    view[10 + part] =
                        matrix(field[part], 5120, 2304 / pack).slice(1, first / pack, (first + width) / pack, 1, true);
                    view[11 + part] = matrix(field[part + 1], 2304, 160).slice(0, first, first + width, 1, true);
                }
            }
            if (down_lane != InvalidLane) {
                const unsigned width = slot == 3 ? 128 : 64, first = down_lane * width;
                view[14 + 2 * slot] =
                    matrix(field[4], 2304, 5120 / pack).slice(1, first / pack, (first + width) / pack, 1, true);
                view[15 + 2 * slot] = matrix(field[5], 5120, 72).slice(0, first, first + width, 1, true);
            }
            hidden |= uint64_t(lane_of(hidden_members(slot), rank)) << (7 * slot);
            down |= uint64_t(down_lane) << (7 * slot);
            sizes |= uint64_t(hidden_members(slot).size()) << (7 * slot);
        }
        for (unsigned i = 10; i < view.size(); ++i) {
            view[i].manual_dep = true;
            block.add_input(view[i]);
        }
        block.add_scalar(
            cap, devices[child], upslot, hidden, down | (publication_roots << 32), group, sizes,
            unsigned(keep_down_shards)
        );
        launch.placement.emplace_back(p.core);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Compute, invocation, launch);
    for (unsigned slot = 0; slot < 4; ++slot) {
        const auto p = places[up_members(slot)[0]];
        const uint64_t record[] = {p.child, p.core, layout.down[slot].output, uint64_t(cap) * 5120 * 2};
        for (unsigned field = 0; field < 4; ++field) {
            const uint32_t indices[] = {128 + 4 * slot + field};
            set_tensor_data(args.tensor(241).ref(), 1, indices, record[field]);
        }
    }
}
}  // namespace dsv41::ffn

namespace dsv41::ffn {
inline void deploy_combine(const ChipTaskArgs &args) {
    const unsigned count = args.scalar<unsigned>(0), entry = args.scalar<unsigned>(1), slot = args.scalar<unsigned>(2),
                   capacity = args.scalar<unsigned>(3), barriers = args.scalar<unsigned>(4);
    if (!count || count > 30) __builtin_trap();
    const auto device = rt_wse_device_id();
    const dsv41::CoreList cores(args, 5);
    if (entry != 136 || barriers) throw std::invalid_argument("combine invocation contract");
    CoreTaskArgs blocks[30];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (barriers) launch.group_ids = {0, 1, 2, 3};
    for (unsigned i = 0; i < count; ++i) {
        blocks[i].add_inout(args.tensor(3 * i).ref());
        blocks[i].add_input(args.tensor(3 * i + 1).ref());
        blocks[i].add_input(args.tensor(3 * i + 2).ref());
        blocks[i].add_input(args.tensor(3 * count).ref());
        blocks[i].add_scalar(entry, device, slot, capacity);
        launch.placement.emplace_back(cores.core_at(i));
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    if (barriers) invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(136, invocation, launch);
}

}  // namespace dsv41::ffn
