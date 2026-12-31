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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    enum class Mode : uint32_t {
        Whole = 0,
        Split = 1,
        FirstPartWait = 2,
        Gap = 3,
        Partial = 4,
        Missing = 5,
        Unread = 6,
        SameTask = 7,
        Overflow = 8,
        Closed = 9,
        Early = 10,
        Side = 11,
        Forward = 12,
        Joined = 13,
        WrongBlock = 14,
        ReaderBlock = 15,
        Prefetch = 16,
        LateForward = 17,
        Open = 18,
    };
    const auto mode = static_cast<Mode>(args.scalar<uint32_t>(0));
    rt_wse_bind_sram(4);
    const uint32_t half[]{512}, full[]{1024}, zero[]{0}, middle[]{256}, tail[]{3072};
    auto packet = [](uint32_t core, uint32_t size = 512) {
        return rt_wse_tensor(core, TensorCreateInfo(&size, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    };
    auto push = [](uint32_t core, const auto &src, const auto &dst, const std::vector<TaskId> &deps = {}) {
        CoreTaskArgs write;
        write.add_input(src);
        write.add_output(dst);
        write.add_scalar(0, 0);
        if (!deps.empty()) write.set_dependencies(deps.data(), deps.size());
        rt_submit_wse_task(0, write, {.placement = {{core}}});
    };
    auto read = [&](const auto &src, const auto &gate, const uint32_t *size, const uint32_t *offset) {
        const auto dst = args.tensor(2).ref().view(size, offset);
        CoreTaskArgs reader;
        reader.add_input(src);
        reader.add_output(dst);
        reader.add_input(gate);
        return rt_submit_wse_task(1, reader, {.placement = {{0}}}).task_id();
    };
    const auto &source = args.tensor(0).ref();
    if (mode <= Mode::Overflow || mode == Mode::Prefetch || mode == Mode::Open) {
        // Two 2 GiB rounds overflow the counter before SRAM allocation.
        const uint32_t part[]{mode == Mode::Overflow ? 1u << 30 : 512u};
        const auto shared = packet(0, 2 * part[0]);
        std::vector<TaskId> deps;
        for (uint32_t r = 0; r < 3; ++r) {
            const auto x = mode == Mode::Prefetch && r ? packet(0, full[0]) : shared;
            const auto left = x.view(part, zero), right = x.view(part, part);
            for (uint32_t p = 0; p < 2; ++p) {
                const auto side = p ^ (r & 1);  // Reverse the writer order in round two.
                const uint32_t start[]{r * 1024 + side * 512};
                const auto dst = r && mode == Mode::Partial ? x.view(part, middle) : (side ? right : left);
                if (mode == Mode::Open || (mode == Mode::FirstPartWait && p)) deps.clear();
                push(
                    mode == Mode::Prefetch ? 0 : 2, r && mode == Mode::SameTask ? dst : source.view(half, start), dst,
                    deps
                );
                if (rt_is_fatal() || (r && mode == Mode::Missing)) return;
                if (r && mode == Mode::Gap) break;
            }
            const uint32_t begin[]{r * 1024};
            const auto &input = mode == Mode::Unread ? right : x;
            deps = {read(input, input, full, begin)};
            if (mode == Mode::Split && r == 1) deps.push_back(read(left, left, half, tail));
            if (rt_is_fatal()) return;
        }
        return;
    }

    // The token from an unrelated sibling cannot establish reader completion.
    auto pair = [&](const auto &src, const auto &dst) {
        const auto spare = packet(2);
        CoreTaskArgs launch, left, right;
        left.add_input(src);
        left.add_output(mode == Mode::WrongBlock ? spare : dst);
        left.add_scalar(0, 0);
        right.add_input(args.tensor(1).ref());
        right.add_output(mode == Mode::WrongBlock ? dst : spare);
        right.add_scalar(0, 0);
        launch.launch_spec.set_block_num(2);
        rt_submit_wse_task(0, launch, {.placement = {{0}, {3}}, .block_args = {&left, &right}});
    };
    const auto x = packet(0), token = packet(2), back = packet(0), feedback = packet(2);
    const auto seed = source.view(half, zero);
    for (uint32_t r = 0; r < (mode == Mode::Closed ? 40u : 1u); ++r) {
        push(2, r ? feedback : seed, x);
        if (mode == Mode::ReaderBlock) pair(x, token);
        else push(0, x, token);
        std::vector<TaskId> deps;
        if (mode == Mode::Forward || mode == Mode::Joined) {
            CoreTaskArgs send;
            send.add_input(x);
            send.add_output(args.tensor(3).ref());
            const auto id = rt_submit_wse_task(2, send, {.placement = {{0}}}).task_id();
            if (mode == Mode::Joined) deps.push_back(id);
        }
        if (mode == Mode::Early) break;
        push(2, token, back);
        if (mode == Mode::WrongBlock) pair(back, feedback);
        else push(0, back, feedback, deps);
    }
    if (mode == Mode::Side || mode == Mode::LateForward) {
        const auto late = packet(0);
        push(2, feedback, late);
        if (mode == Mode::Side) read(x, late, half, half);
        else {
            CoreTaskArgs send;
            send.add_input(x);
            send.add_output(args.tensor(3).ref());
            send.add_input(late);
            rt_submit_wse_task(1, send, {.placement = {{0}}});
        }
    }
    if (mode != Mode::Closed) push(2, mode == Mode::Early ? token : feedback, x);
    read(x, x, half, zero);
}
