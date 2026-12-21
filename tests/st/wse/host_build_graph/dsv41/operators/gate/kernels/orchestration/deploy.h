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
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
namespace dsv41::gate {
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

std::vector<unsigned> up_members(unsigned slot) {
    std::vector<unsigned> result;
    if (slot < 3)
        for (unsigned rank = 30 * slot; rank < 30 * slot + 24; ++rank)
            result.push_back(rank);
    else {
        for (unsigned rank = 90; rank < 120; ++rank)
            result.push_back(rank);
        for (unsigned group = 0; group < 3; ++group)
            for (unsigned lane : {24u, 25u})
                result.push_back(30 * group + lane);
    }
    return result;
}
}  // namespace
// Composition orders incoming tasks and Core reuse; declared Groups order remote reads.
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != 202 || args.scalar_count() != 10) throw std::invalid_argument("Gate ABI");
    const unsigned cap = args.scalar<unsigned>(0), external = args.scalar<unsigned>(1),
                   child = args.scalar<unsigned>(2);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(3 + i);
    const auto ids = args.scalar<uint64_t>(7);
    const unsigned source_count = args.scalar<unsigned>(8), xoffset = args.scalar<unsigned>(9);
    if (source_count != 1 && source_count != 80) throw std::invalid_argument("Gate X source directory");
    if (!cap || cap % 8 || child >= 4 || devices[child] != rt_wse_device_id())
        throw std::invalid_argument("Gate capacity/placement");
    Layout layout(cap);
    Blob blob(cap, external);
    if (args.tensor(200).ref().numel() != blob.bytes) throw std::invalid_argument("Gate complete input encoding");
    for (unsigned i = 0; i < 120; ++i)
        if (args.tensor(i).ref().numel() < layout.bytes) throw std::invalid_argument("Gate frame extent");
    const auto &control = args.tensor(201).ref();
    std::array<unsigned, 120> owners{};
    std::array<bool, 120> seen{};
    for (unsigned rank = 0; rank < 120; ++rank) {
        const uint32_t index[] = {rank};
        owners[rank] = get_tensor_data<unsigned>(control, 1, index);
        auto owner = owners[rank];
        if (owner >= 120 || seen[owner]) throw std::invalid_argument("Gate 120-owner bijection");
        seen[owner] = true;
    }
    auto frame = [&](unsigned rank) -> const Tensor & {
        return args.tensor(owners[rank]).ref();
    };
    auto x = [&](unsigned rank) {
        return frame(rank).slice(0, layout.offset[X], layout.offset[X] + 1024);
    };
    auto declare = [&](unsigned id, unsigned count) {
        std::vector<wse::GroupMember> members;
        for (unsigned rank = 0; rank < count; ++rank)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({devices[owners[rank] / 30], owners[rank] % 30, pe});
        std::sort(members.begin(), members.end(), [](const auto &a, const auto &b) {
            if (a.device_id != b.device_id) return a.device_id < b.device_id;
            if (a.core_id != b.core_id) return a.core_id < b.core_id;
            return a.pe_id < b.pe_id;
        });
        orchestration::define_group(id, members);
    };
    declare(ids & 7, 80);
    declare((ids >> 3) & 7, 120);
    std::array<unsigned, 120> roles{};
    for (unsigned slot = 0; slot < 4; ++slot) {
        auto members = up_members(slot);
        const uint32_t index[] = {120 + slot};
        const unsigned requests = get_tensor_data<unsigned>(control, 1, index);
        if (requests > cap) throw std::invalid_argument("Gate route request capacity");
        for (unsigned lane = 0; lane < members.size(); ++lane)
            roles[members[lane]] = (slot + 1) | (lane << 3) | (requests << 10);
    }
    const unsigned counts[] = {80, 91, 91, 120};
    for (unsigned directory = 0; directory < 4; ++directory)
        for (unsigned first = 0; first < counts[directory]; first += 20) {
            const unsigned count = std::min(20u, counts[directory] - first);
            std::array<Tensor, 20> sources;
            uint64_t children = 0, cores[2]{};
            for (unsigned i = 0; i < 20; ++i) {
                unsigned rank = first + (i < count ? i : 0), owner = owners[rank];
                if (directory == 0)
                    sources[i] =
                        frame(rank).slice(0, layout.offset[Scores], layout.offset[Scores] + layout.size[Scores]);
                else if (directory == 1) sources[i] = x(rank);
                else if (directory == 2)
                    sources[i] =
                        frame(rank).slice(0, layout.offset[SelectionField], layout.offset[SelectionField] + 48);
                else sources[i] = frame(rank);
                if (i < count) {
                    children |= uint64_t(owner / 30) << (2 * i);
                    cores[i / 12] |= uint64_t(owner % 30) << (5 * (i % 12));
                }
            }
            std::array<Tensor, 30> targets;
            std::array<CoreTaskArgs, 30> blocks;
            WseLaunchSpec launch;
            launch.thread_num = 4;
            for (unsigned core = 0; core < 30; ++core) {
                targets[core] =
                    args.tensor(30 * child + core)
                        .ref()
                        .slice(
                            0, layout.directories[directory], layout.directories[directory] + counts[directory] * 40
                        );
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
            orchestration::submit(219, invocation, launch);
        }
    const auto &image = args.tensor(200).ref();
    std::array<std::array<Tensor, 10>, 30> views;
    std::array<CoreTaskArgs, 30> blocks;
    std::array<Tensor, 30> owned;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {unsigned(ids & 7), unsigned((ids >> 3) & 7)};
    for (unsigned rank = 0; rank < 120; ++rank) {
        auto owner = owners[rank];
        if (owner / 30 != child) continue;
        auto core = owner % 30;
        auto &view = views[core];
        auto &block = blocks[core];
        owned[core] = frame(rank);
        owned[core].manual_dep = true;
        block.add_inout(owned[core]);
        for (unsigned i = 0; i < 4; ++i) {
            view[i] = frame(rank).slice(0, layout.directories[i], layout.directories[i] + counts[i] * 40);
            view[i].manual_dep = true;
            block.add_input(view[i]);
        }
        const auto score_rank = rank < 80 ? rank : 0;
        if (source_count == 1) {
            view[4] = typed_view(image.slice(0, blob.x, blob.bytes), DataType::BFLOAT16, {8, 5120})
                          .slice(1, 64 * score_rank, 64 * (score_rank + 1));
        } else {
            const auto &input = args.tensor(120 + score_rank).ref();
            if (input.numel() < uint64_t(xoffset) + 1024) throw std::invalid_argument("Gate X shard extent");
            view[4] = typed_view(input.slice(0, xoffset, xoffset + 1024), DataType::BFLOAT16, {8, 64});
        }
        view[5] = typed_view(image.slice(0, blob.weight, blob.bias), DataType::BFLOAT16, {5120, 384})
                      .slice(0, 64 * score_rank, 64 * (score_rank + 1));
        view[6] = typed_view(image.slice(0, blob.bias, blob.external_q), DataType::FLOAT32, {384});
        const unsigned slot = roles[rank] ? (roles[rank] & 7) - 1 : 0;
        const auto first = blob.routes + uint64_t(slot) * cap * 8;
        view[7] = typed_view(image.slice(0, first, first + cap * 8), DataType::UINT32, {cap, 2});
        view[8] =
            external ?
                typed_view(image.slice(0, blob.external_q, blob.external_s), DataType::UINT8, {external * 8, 5120}) :
                image;
        view[9] = external ?
                      typed_view(image.slice(0, blob.external_s, blob.routes), DataType::UINT8, {external * 8, 160}) :
                      image;
        for (unsigned i = 4; i < view.size(); ++i) {
            view[i].manual_dep = true;
            block.add_input(view[i]);
        }
        block.add_scalar(cap, external, rank, devices[child], roles[rank], ids);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(238, invocation, launch);
    const unsigned fields[] = {InputQ, InputS, Count, Map, PairField, SelectionField};
    for (unsigned i = 0; i < 6; ++i) {
        const uint32_t index[] = {128 + i};
        set_tensor_data(control, 1, index, layout.offset[fields[i]]);
    }
}
}  // namespace dsv41::gate
