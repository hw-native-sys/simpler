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
    CounterOverflow,
    BadStride,
    Pitched,
    Alias,
    Rounds,
    StaleRound,
    Unbound,
    Overrun,
    Cycle,
    BadMethod,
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
    Interleaved,
    Intersecting,
    ManualForward,
    ManualPartial,
    ManualUnordered
};
using View = simpler::hbg::Tensor;

TaskId copy(const View &source, const View &dest, const WseCommSpec &spec = {}, const TaskId *after = nullptr) {
    CoreTaskArgs transfer;
    transfer.add_input(source);
    transfer.add_output(dest);
    if (after) transfer.set_dependencies(after, 1);
    return rt_submit_wse_comm_task(transfer, spec).task_id();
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

    if (mode == Case::CounterOverflow) {
        copy(src, dst, {.rows = UINT32_MAX, .row_bytes = 2});
        return;
    }
    if (mode == Case::BadStride) {
        copy(src, dst, {.rows = 4, .row_bytes = 128, .dst_pitch = 127});
        return;
    }
    if (mode == Case::Pitched) {
        copy(src, dst, {.rows = 4, .row_bytes = 128, .src_pitch = 144, .dst_pitch = 160, .pe = 2});
        return;
    }

    const uint32_t full[]{2048}, half[]{1024}, zero[]{0};
    const auto first = src.view(full, zero);
    const auto left = dst.view(full, zero);
    auto y = rt_wse_tensor(0, TensorCreateInfo(full, 1, DataType::UINT8));
    if (rt_is_fatal()) return;
    if ((mode >= Case::GmUnwritten && mode <= Case::GmGranted) || mode == Case::ManualWrite ||
        mode >= Case::ManualForward) {
        auto compute = [](const View &input, const View &output, const TaskId *after = nullptr) {
            CoreTaskArgs op;
            op.add_input(input);
            op.add_output(output);
            if (after) op.set_dependencies(after, 1);
            return rt_submit_wse_task(0, op, {.placement = {{0}}}).task_id();
        };
        if (mode >= Case::ManualForward) {
            const auto &extent = mode == Case::ManualPartial ? half : full;
            const auto writer = compute(src.view(extent, zero), dst.view(extent, zero));
            compute(
                dst.view(full, zero, true), dst.view(full, full), mode == Case::ManualUnordered ? nullptr : &writer
            );
            return;
        }
        if (mode == Case::GmReadOnly || mode == Case::ManualWrite) {
            auto target = simpler::hbg::make_tensor_external(
                reinterpret_cast<void *>(src.buffer.addr + src.start_offset + 2048), full, 1, DataType::UINT8,
                mode == Case::ManualWrite
            );
            compute(first, target);
            return;
        }
        if (mode == Case::GmGranted) {
            auto other = rt_global_tensor(rt_wse_device_id(), 8192, full, 1, DataType::UINT8);
            if (!rt_is_fatal()) compute(other, left);
            return;
        }
        if (mode == Case::GmPartial) compute(src.view(half, zero), dst.view(half, zero));
        if (mode == Case::GmForward) compute(first, left);
        compute(left, y);
        compute(y, dst.view(full, full));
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
        rt_submit_wse_task(0, invocation, {.placement = {{36}, {0}}, .block_args = {&first_block, &second_block}});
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
    if (mode == Case::Overrun) {
        copy(first, left, {.rows = 2, .row_bytes = 1024, .dst_pitch = 1025});
        return;
    }
    if (mode == Case::Cycle) {
        const auto self = TaskId::make_global(0);
        copy(first, left, {}, &self);
        return;
    }
    if (mode == Case::BadMethod) {
        copy(first, left, {.method = WseCommMethod::LOCAL_COPY});
        return;
    }
    if (mode == Case::Rounds || mode == Case::StaleRound) {
        const auto initial = copy(first, left);
        // A backward copy reads the old slot before the next write.
        copy(left, y);
        copy(src.view(full, full), left, {.previous_round = initial});
        if (mode == Case::StaleRound) copy(first, left, {.previous_round = initial});
        else copy(y, dst.view(full, full));
        return;
    }
    copy(first, y);
    if (mode == Case::Interleaved || mode == Case::Intersecting) {
        const uint32_t size[]{384}, offset[]{mode == Case::Interleaved ? 128u : 127u};
        copy(
            y.view(size, zero), y.view(size, offset), {.rows = 2, .row_bytes = 128, .src_pitch = 256, .dst_pitch = 256}
        );
        if (!rt_is_fatal()) copy(y, left);
        return;
    }
    if (mode == Case::Alias) {
        copy(y, y);
        copy(y, left);
        return;
    }
    auto consumed = copy(y, left);
    // This node on Core 36 touches neither of the Core 0 roots.
    if (mode == Case::ThroughPeer || mode == Case::IndependentPeer) consumed = copy(left, left);
    auto z = rt_wse_tensor(0, TensorCreateInfo(full, 1, DataType::UINT8));
    if (rt_is_fatal()) return;
    copy(src.view(full, full), z, {}, (mode == Case::Ordered || mode == Case::ThroughPeer) ? &consumed : nullptr);
    copy(z, dst.view(full, full));
}
