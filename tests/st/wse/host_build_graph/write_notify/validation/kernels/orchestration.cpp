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
#include "orchestration_api.h"

namespace {
enum class Case : uint32_t {
    Ordered,
    Parallel,
    Gap,
    Overlap,
    Forward = 7,
    Unbound = 10,
    Cycle = 12,
    BadKernel,
    BadPool,
    ReadOnlyDestination,
    UnwrittenOutput,
    BlockHazard,
    DisjointBlocks,
    OutsideBoundary,
    PartialOutputRead,
    HiddenReader,
    EarlyProducer,
    GmUnwritten,
    GmPartial,
    GmReadOnly,
    GmForward,
    GmGranted,
    ThroughPeer,
    IndependentPeer,
    ManualWrite,
    ManualForward = 33,
    ManualPartial,
    ManualUnordered
};
using View = simpler::hbg::Tensor;

TaskId copy(const View &source, const View &dest, const TaskId *after = nullptr, uint32_t core = 0) {
    CoreTaskArgs transfer;
    transfer.add_input(source);
    transfer.add_output(dest);
    if (after) transfer.set_dependencies(after, 1);
    return rt_submit_wse_task(0, transfer, {.placement = {{core}}}).task_id();
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 4}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto mode = static_cast<Case>(args.scalar<uint32_t>(0));
    const auto &src = args.tensor(0).ref();
    const auto &dst = args.tensor(1).ref();
    if (mode == Case::BadPool) {
        rt_wse_bind_sram(0);
        return;
    }
    rt_wse_bind_sram(2);
    if (rt_is_fatal()) return;

    if (mode == Case::BadKernel) {
        CoreTaskArgs task;
        rt_submit_wse_task(-1, task, {.placement = {{0}}});
        return;
    }

    const uint32_t full[]{2048}, half[]{1024}, zero[]{0};
    const auto first = src.view(full, zero);
    const auto left = dst.view(full, zero);
    auto y = rt_wse_tensor(0, TensorCreateInfo(full, 1, DataType::UINT8));
    if (rt_is_fatal()) return;
    if ((mode >= Case::GmUnwritten && mode <= Case::GmGranted) || mode == Case::ManualWrite ||
        mode >= Case::ManualForward) {
        if (mode >= Case::ManualForward) {
            const auto &extent = mode == Case::ManualPartial ? half : full;
            const auto writer = copy(src.view(extent, zero), dst.view(extent, zero));
            copy(dst.view(full, zero, true), dst.view(full, full), mode == Case::ManualUnordered ? nullptr : &writer);
            return;
        }
        if (mode == Case::GmReadOnly || mode == Case::ManualWrite) {
            auto target = simpler::hbg::make_tensor_external(
                reinterpret_cast<void *>(src.buffer.addr + src.start_offset + 2048), full, 1, DataType::UINT8,
                mode == Case::ManualWrite
            );
            copy(first, target);
            return;
        }
        if (mode == Case::GmGranted) {
            auto other = rt_global_tensor(rt_wse_device_id(), 8192, full, 1, DataType::UINT8);
            if (!rt_is_fatal()) copy(other, left);
            return;
        }
        if (mode == Case::GmPartial) copy(src.view(half, zero), dst.view(half, zero));
        if (mode == Case::GmForward) copy(first, left);
        copy(left, y);
        copy(y, dst.view(full, full));
        return;
    }
    if (mode == Case::OutsideBoundary) {
        // The second half belongs to the same allocation but is not in the submitted output view.
        auto tail = simpler::hbg::make_tensor_external(
            reinterpret_cast<void *>(dst.buffer.addr + dst.start_offset + 2048), full, 1, DataType::UINT8
        );
        copy(first, tail);
        return;
    }
    if (mode == Case::ReadOnlyDestination) {
        copy(first, src.view(full, full));
        return;
    }
    if (mode == Case::PartialOutputRead || mode == Case::HiddenReader || mode == Case::EarlyProducer) {
        copy(first, left);
        auto partial = dst.view(full, half);
        CoreTaskArgs op;
        if (mode == Case::HiddenReader) op.add_no_dep(left);
        else if (mode == Case::PartialOutputRead) op.add_input(partial);
        else {
            op.add_input(first);
            op.set_allow_early_resolve(true);
        }
        op.add_output(y);
        rt_submit_wse_task(0, op, {.placement = {{0}}});
        return;
    }
    if (mode == Case::UnwrittenOutput) {
        copy(left, y);
        return;
    }
    if (mode == Case::BlockHazard || mode == Case::DisjointBlocks) {
        copy(first, y);
        auto read = y.view(half, zero);
        auto overwrite = y.view(half, mode == Case::BlockHazard ? zero : half);
        auto input = src.view(half, half);
        auto result = dst.view(half, zero);
        CoreTaskArgs first_block, second_block, invocation;
        first_block.add_input(read);
        first_block.add_output(result);
        second_block.add_input(input);
        second_block.add_output(overwrite);
        invocation.launch_spec.set_block_num(2);
        rt_submit_wse_task(0, invocation, {.placement = {{0}, {0}}, .block_args = {&first_block, &second_block}});
        return;
    }
    if (mode == Case::Gap || mode == Case::Overlap) {
        const auto head = y.view(half, zero);
        if (mode == Case::Overlap) {
            copy(first, y);
            copy(src.view(half, half), head);
        } else {
            copy(src.view(half, zero), head);
        }
        if (!rt_is_fatal()) copy(y, left);
        return;
    }
    if (mode == Case::Unbound) {
        copy(y, left);
        return;
    }
    if (mode == Case::Cycle) {
        const auto self = TaskId::make_global(0);
        copy(first, left, &self);
        return;
    }
    copy(first, y);
    auto consumed = copy(y, left);
    if (mode == Case::Forward) return;
    if (mode == Case::ThroughPeer || mode == Case::IndependentPeer) {
        const uint32_t byte[]{1};
        auto sample = rt_wse_tensor(36, TensorCreateInfo(byte, 1, DataType::UINT8));
        consumed = copy(left.view(byte, zero), sample, nullptr, 36);
    }
    auto z = rt_wse_tensor(0, TensorCreateInfo(full, 1, DataType::UINT8));
    if (rt_is_fatal()) return;
    copy(src.view(full, full), z, (mode == Case::Ordered || mode == Case::ThroughPeer) ? &consumed : nullptr);
    copy(z, dst.view(full, full));
}
