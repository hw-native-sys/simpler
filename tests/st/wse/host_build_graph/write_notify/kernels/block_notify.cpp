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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 11}; }

// The Group member on Core 2 has a ready local input but must leave its Core
// free for the writer feeding the member on Core 3.
static void group_readers(const ChipTaskArgs &args) {
    const uint32_t half[]{512};
    auto packet = rt_wse_tensor(3, TensorCreateInfo(half, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    CoreTaskArgs gate, writer;
    gate.add_scalar(args.scalar<int32_t>(4));
    const auto ready = rt_submit_wse_task(2, gate, {.placement = {{4}}}).task_id();
    writer.add_input(args.tensor(1).ref());
    writer.add_output(packet);
    writer.add_scalar(0, args.scalar<int32_t>(3));
    writer.set_dependencies(&ready, 1);
    rt_submit_wse_task(0, writer, {.placement = {{2}}});

    rt_define_wse_group(0, {{2, 0}, {3, 0}});
    CoreTaskArgs invocation, left, right;
    invocation.launch_spec.set_block_num(2);
    left.add_input(args.tensor(0).ref(), args.tensor(0).ref());
    right.add_input(packet, packet);
    left.add_output(args.tensor(2).ref());
    right.add_output(args.tensor(3).ref());
    left.add_scalar(0, 2);
    right.add_scalar(0, 2);
    rt_submit_wse_task(1, invocation, {.placement = {{2}, {3}}, .block_args = {&left, &right}, .group_ids = {0}});
}

// The Group case reads the first slice early. In the fanout case, 128
// readers on a single Core need the same 128 deliveries for separate outputs.
static void split_inputs(const ChipTaskArgs &args, bool group, bool permuted) {
    const uint32_t count = group ? 3 : 128, reads = group ? 1 : count;
    const uint32_t full[]{512 * count}, half[]{512};
    auto x = rt_wse_tensor(2, TensorCreateInfo(full, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    std::vector<simpler::hbg::Tensor> slices, outputs;
    std::vector<CoreTaskArgs> writers(count), readers(reads);
    CoreTaskArgs write, read;
    WseLaunchSpec send, receive;
    write.launch_spec.set_block_num(count);
    read.launch_spec.set_block_num(reads);
    slices.reserve(count);
    outputs.reserve(reads);
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t offset[]{512 * i};
        slices.push_back(x.view(half, offset));
        writers[i].add_input(args.tensor(0).ref());
        writers[i].add_output(slices.back());
        writers[i].add_scalar(0, 0);
        send.placement.emplace_back(6);
        send.block_args.push_back(&writers[i]);
    }
    const auto produced = rt_submit_wse_task(0, write, send).task_id();
    for (unsigned i = 0; i < reads; ++i) {
        const uint32_t offset[]{512 * i};
        outputs.push_back(args.tensor(2).ref().view(half, offset));
        readers[i].add_input(slices[permuted ? i : 0], group ? slices[0] : x);
        readers[i].add_output(outputs.back());
        readers[i].add_scalar(0, 0);
        receive.placement.emplace_back(2);
        receive.block_args.push_back(&readers[i]);
    }
    const auto early = rt_submit_wse_task(1, read, receive).task_id();
    if (!group) return;

    // The Core 3 member must leave its Core free for the peer's predecessor.
    CoreTaskArgs gate, left, right;
    gate.add_scalar(0);
    gate.set_dependencies(&produced, 1);
    const auto ready = rt_submit_wse_task(2, gate, {.placement = {{3}}}).task_id();
    rt_define_wse_group(0, {{3, 0}, {2, 0}});
    left.add_input(args.tensor(1).ref(), args.tensor(1).ref());
    left.add_output(args.tensor(3).ref());
    left.add_scalar(0, 2);
    left.set_dependencies(&early, 1);
    rt_submit_wse_task(1, left, {.placement = {{3}}, .group_ids = {0}});
    const auto second = args.tensor(2).ref().view(half, half);
    right.add_input(outputs[0], outputs[0]);
    right.add_output(second);
    right.add_scalar(0, 2);
    right.set_dependencies(&ready, 1);
    rt_submit_wse_task(1, right, {.placement = {{2}}, .group_ids = {0}});
}

// T4 waits for T2 to retire. If T4.0 gets Core 0 ahead of T3, T2 cannot leave the barrier.
static void group_successor(const ChipTaskArgs &args) {
    CoreTaskArgs first, write, read, writers[2], readers[2];
    first.add_scalar(0);
    rt_submit_wse_task(2, first, {.placement = {{0}}});

    const uint32_t full[]{1024}, half[]{512}, zero[]{0};
    const auto x = rt_wse_tensor(0, TensorCreateInfo(full, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    const auto low = x.view(half, zero), high = x.view(half, half);
    for (unsigned i = 0; i < 2; ++i) {
        const auto &slice = i ? high : low;
        writers[i].add_input(args.tensor(i).ref());
        writers[i].add_output(slice);
        writers[i].add_scalar(0, 0);
        readers[i].add_input(slice, slice);
        readers[i].add_output(args.tensor(2 + i).ref());
        readers[i].add_scalar(0, 0);
    }
    write.launch_spec.set_block_num(2);
    rt_submit_wse_task(0, write, {.placement = {{2}, {2}}, .block_args = {writers, writers + 1}});

    rt_define_wse_group(0, {{1, 0}, {0, 0}});
    CoreTaskArgs member;
    member.add_scalar(-1);
    const auto remote = rt_submit_wse_task(2, member, {.placement = {{1}}, .group_ids = {0}}).task_id();
    rt_submit_wse_task(2, member, {.placement = {{0}}, .group_ids = {0}});
    read.launch_spec.set_block_num(2);
    read.set_dependencies(&remote, 1);
    rt_submit_wse_task(1, read, {.placement = {{0}, {0}}, .block_args = {readers, readers + 1}});
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(4);
    enum class Mode : unsigned {
        DISTINCT,
        SAME_CORE,
        SYNC_START,
        SHARED,
        GROUP,
        GROUP_TASKS,
        FANOUT,
        FANOUT_PERMUTED,
        GROUP_SUCCESSOR,
        REVERSE_ROWS
    };
    const auto mode = static_cast<Mode>(args.scalar<unsigned>(0));
    if (mode == Mode::GROUP_TASKS || mode == Mode::FANOUT || mode == Mode::FANOUT_PERMUTED)
        return split_inputs(args, mode == Mode::GROUP_TASKS, mode == Mode::FANOUT_PERMUTED);
    if (mode == Mode::GROUP) return group_readers(args);
    if (mode == Mode::GROUP_SUCCESSOR) return group_successor(args);
    const bool shared = mode == Mode::SHARED, sync = mode == Mode::SYNC_START;
    const bool reverse = mode == Mode::REVERSE_ROWS;
    const bool split = mode == Mode::SAME_CORE || shared || reverse;
    const uint32_t full[]{1024}, half[]{512}, zero[]{0};
    const auto x = rt_wse_tensor(2, TensorCreateInfo(split ? full : half, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    // One Core can read a partial view and its whole root in consecutive Blocks.
    const auto first = x.view(half, zero);
    const auto second =
        split ? x.view(half, half) : rt_wse_tensor(3, TensorCreateInfo(half, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    // For reversed rows the writers serialize on Core 6. Only reader
    // Block 1 can release the second writer needed by reader Block 0.
    CoreTaskArgs writer, writers[2];
    writer.launch_spec.set_block_num(2);
    for (unsigned i = 0; i < 2; ++i) {
        writers[i].add_input(args.tensor(i).ref());
        writers[i].add_output(i ? second : first);
        writers[i].add_scalar(i && !sync && !shared ? args.scalar<int32_t>(1) : 0);
        writers[i].add_scalar(reverse && !i ? 0 : args.scalar<int32_t>(3));
    }
    rt_submit_wse_task(
        0, writer, {.placement = {{6, {0}}, {reverse ? 6u : 7u, {1}}}, .block_args = {writers, writers + 1}}
    );

    CoreTaskArgs reader, readers[2];
    reader.launch_spec.set_block_num(2);
    reader.launch_spec.set_require_sync_start(sync);
    WseLaunchSpec launch;
    launch.placement = {{2, {0}}, {split ? 2u : 3u, {1}}};
    if (shared) {
        reader.add_input(x, x);
        reader.add_output(args.tensor(2).ref());
        reader.add_scalar(0);
        reader.add_scalar(1);
    } else {
        const auto &other = split ? x : second;
        readers[reverse ? 1 : 0].add_input(first, first);
        readers[reverse ? 0 : 1].add_input(other, other);
        for (unsigned i = 0; i < 2; ++i) {
            readers[i].add_output(args.tensor(2 + i).ref());
            readers[i].add_scalar(i == unsigned(reverse) && !sync ? args.scalar<int32_t>(2) : 0);
            readers[i].add_scalar(0);
            launch.block_args.push_back(readers + i);
        }
    }
    const auto consumed = rt_submit_wse_task(1, reader, launch).task_id();
    CoreTaskArgs finish;
    finish.add_scalar(args.scalar<int32_t>(4));
    finish.set_dependencies(&consumed, 1);
    rt_submit_wse_task(2, finish, {.placement = {{4, {2, 3}}}});
}
