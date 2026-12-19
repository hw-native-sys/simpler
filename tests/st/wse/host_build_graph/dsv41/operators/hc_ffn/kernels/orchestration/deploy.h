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
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
namespace dsv41::hc_ffn {
#include "layout.h"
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

constexpr unsigned Compute = 234, Directory = 219, Table = layout::ARENA, Frame = Table + 80 * 40;
constexpr uint64_t Residual = 0, Attention = 8 * 4 * 5120 * 2, Coeff = Attention + 8 * 5120 * 2,
                   Fn = Coeff + 8 * 24 * 4, Scale = Fn + 4 * 5120 * 32 * 4, Bias = Scale + 12, Gamma = Bias + 96,
                   BlobBytes = Gamma + 5120 * 2;
}  // namespace
// Composition orders incoming tasks and Core reuse; declared Groups order remote reads.
inline constexpr unsigned Scalars = 10 + 4 * CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != 202 || args.scalar_count() != Scalars) throw std::invalid_argument("HC FFN ABI");
    const unsigned child = args.scalar<unsigned>(0), id = args.scalar<unsigned>(5);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(1 + i);
    if (child >= 4 || devices[child] != rt_wse_device_id() || id >= 8)
        throw std::invalid_argument("HC FFN placement/Group");
    if (args.tensor(200).ref().numel() != BlobBytes) throw std::invalid_argument("HC FFN complete operand encoding");
    for (unsigned i = 0; i < 80; ++i)
        if (args.tensor(120 + i).ref().numel() < Frame) throw std::invalid_argument("HC FFN private frame extent");
    const auto &control = args.tensor(201).ref();
    std::array<unsigned, 80> owners{};
    std::array<unsigned, 4> counts{};
    std::array<unsigned, 20> local{};
    std::array<bool, 120> seen{};
    for (unsigned rank = 0; rank < 80; ++rank) {
        const uint32_t index[] = {rank};
        const auto device = get_tensor_data<unsigned>(control, 1, index);
        if (device >= 4 || counts[device] >= 20) throw std::invalid_argument("HC FFN requires 20 Blocks per Device");
        const auto block = counts[device]++;
        const auto core = core_at(args, 10 + device * CoreListWords, block);
        const auto owner = 30 * device + core;
        if (core >= 30 || seen[owner]) throw std::invalid_argument("HC FFN physical placement");
        seen[owner] = true;
        owners[rank] = owner;
        if (device == child) local[block] = rank;
    }
    auto frame = [&](unsigned rank) -> const Tensor & {
        return args.tensor(120 + rank).ref();
    };
    std::vector<wse::GroupMember> members;
    for (unsigned rank = 0; rank < 80; ++rank)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({devices[owners[rank] / 30], owners[rank] % 30, pe});
    std::sort(members.begin(), members.end(), [](const auto &a, const auto &b) {
        if (a.device_id != b.device_id) return a.device_id < b.device_id;
        if (a.core_id != b.core_id) return a.core_id < b.core_id;
        return a.pe_id < b.pe_id;
    });
    orchestration::define_group(id, members);
    const unsigned mode = args.scalar<unsigned>(6), residual_offset = args.scalar<unsigned>(7),
                   coeff_offset = args.scalar<unsigned>(8), attention_offset = args.scalar<unsigned>(9);
    auto source = [&](unsigned directory, unsigned rank, unsigned offset, unsigned bytes) {
        const unsigned slot = 30 * (rank % 4) + rank / 4, first = (768 + 360 * directory) + 3 * slot;
        uint64_t record[3];
        for (unsigned i = 0; i < 3; ++i) {
            const uint32_t index[] = {first + i};
            record[i] = get_tensor_data(control, 1, index);
        }
        if (record[0] >= 120 || offset > record[2] || bytes > record[2] - offset)
            throw std::invalid_argument("HC source allocation extent");
        return args.tensor(record[0]).ref().slice(0, record[1] + offset, record[1] + offset + bytes);
    };
    for (unsigned first = 0; first < 80; first += 20) {
        std::array<Tensor, 20> sources;
        uint64_t children = 0, cores[2]{};
        for (unsigned i = 0; i < 20; ++i) {
            auto owner = owners[first + i];
            sources[i] = frame(first + i).slice(0, layout::STATISTICS, layout::STATISTICS + 1024);
            children |= uint64_t(owner / 30) << (2 * i);
            cores[i / 12] |= uint64_t(owner % 30) << (5 * (i % 12));
        }
        std::array<Tensor, 20> targets;
        std::array<CoreTaskArgs, 20> blocks;
        WseLaunchSpec launch;
        launch.thread_num = 4;
        for (unsigned block = 0; block < 20; ++block) {
            const unsigned rank = local[block];
            targets[block] = frame(rank).slice(0, Table, Frame);
            targets[block].manual_dep = true;
            blocks[block].add_inout(targets[block]);
            for (auto &source : sources) {
                source.manual_dep = true;
                blocks[block].add_input(source);
            }
            blocks[block].add_scalar(
                first, 20u, children, devices[0], devices[1], devices[2], devices[3], cores[0], cores[1]
            );
            launch.placement.emplace_back(owners[rank] % 30);
            launch.block_args.push_back(&blocks[block]);
        }
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(20);
        orchestration::submit(Directory, invocation, launch);
    }
    std::array<CoreTaskArgs, 20> blocks;
    std::array<Tensor, 20> owned;
    const auto &image = args.tensor(200).ref();
    const auto fn = typed_view(image.slice(0, Fn, Scale), DataType::FLOAT32, {4, 5120, 32});
    std::array<std::array<Tensor, 8>, 20> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    for (unsigned slot = 0; slot < 20; ++slot) {
        const auto rank = local[slot], owner = owners[rank], core = owner % 30;
        auto &view = views[slot];
        auto &block = blocks[slot];
        owned[slot] = frame(rank);
        owned[slot].manual_dep = true;
        block.add_inout(owned[slot]);
        view[0] = frame(rank).slice(0, Table, Frame);
        const unsigned col = 64 * rank;
        view[1] = (mode & 1) ? typed_view(source(0, rank, residual_offset, 4096), DataType::BFLOAT16, {8, 4, 64}) :
                               typed_view(image.slice(0, Residual, Attention), DataType::BFLOAT16, {8, 4, 5120})
                                   .slice(2, col, col + 64);
        view[2] =
            (mode & 2) ?
                typed_view(source(1, rank, attention_offset, 1024), DataType::BFLOAT16, {8, 64}) :
                typed_view(image.slice(0, Attention, Coeff), DataType::BFLOAT16, {8, 5120}).slice(1, col, col + 64);
        view[3] = (mode & 4) ? source(2, rank, coeff_offset, 768) : image.slice(0, Coeff, Fn);
        view[4] = image.slice(0, Scale, Bias);
        view[5] = image.slice(0, Bias, Gamma);
        view[6] = image.slice(0, Gamma, BlobBytes);
        view[7] = fn.slice(1, col, col + 64);
        view[3] = typed_view(view[3], DataType::FLOAT32, {8, 24});
        view[4] = typed_view(view[4], DataType::FLOAT32, {3});
        view[5] = typed_view(view[5], DataType::FLOAT32, {24});
        view[6] = typed_view(view[6], DataType::BFLOAT16, {5120});
        for (auto &value : view) {
            value.manual_dep = true;
            block.add_input(value);
        }
        block.add_scalar(rank, devices[child], id);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
        const uint64_t record[] = {owner / 30, core, layout::Z, 4096, layout::NORM, 1024, layout::FFN_COEFF, 768};
        for (unsigned i = 0; i < 8; ++i) {
            const uint32_t index[] = {128 + 8 * rank + i};
            set_tensor_data(control, 1, index, record[i]);
        }
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Compute, invocation, launch);
}
}  // namespace dsv41::hc_ffn
