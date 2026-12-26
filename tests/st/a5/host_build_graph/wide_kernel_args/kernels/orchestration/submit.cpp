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

#include <array>
#include <cstdint>

#include "orchestration_api.h"  // NOLINT(build/include_subdir)

namespace {
constexpr uint32_t BLOCKS = 4;
constexpr std::array<uint32_t, 6> WIDTHS{33, 1, 41, 48, 65, 2};

simpler::hbg::Tensor
view(const simpler::hbg::Tensor &tensor, uint32_t row, uint32_t rows, uint32_t col, uint32_t cols) {
    const uint32_t shape[] = {rows, cols};
    const uint32_t offset[] = {row, col};
    return tensor.view(shape, offset);
}

template <typename Seed>
void submit_shapes(
    const simpler::hbg::Tensor &source, const simpler::hbg::Tensor &result, const simpler::hbg::Tensor &tail, Seed seed
) {
    std::array<simpler::hbg::Tensor, 63> inputs;
    for (uint32_t i = 0; i < inputs.size(); ++i)
        inputs[i] = view(source, 0, BLOCKS, i + 1, 1);
    for (uint32_t i = 0; i < WIDTHS.size(); ++i) {
        const auto tensors = WIDTHS[i];
        const uint32_t scalars = tensors == 1 || tensors == 48 ? 17 : 5;
        const auto out = view(result, i * BLOCKS, BLOCKS, 0, 32 + tensors);
        CoreTaskArgs task;
        task.add_inout(out);
        if (tensors == 2) {
            task.add_input(tail);
        } else {
            for (uint32_t j = 1; j < tensors && j < 64; ++j)
                task.add_input(inputs[j - 1]);
            if (tensors == 65) task.add_inout(tail);
        }
        task.add_scalar(seed);
        for (uint32_t j = 1; j + 1 < scalars; ++j)
            task.add_scalar(int64_t{100} * tensors + j);
        const int64_t last = int64_t{100} * tensors + scalars - 1;
        task.add_scalar(last);
        task.dump(last);
        if (tensors == 65) task.dump(tail);
        task.launch_spec.set_block_num(BLOCKS);
        rt_submit_aiv_task(0, task);
    }
}

void graph_body(const GraphTaskArgs &args) {
    submit_shapes(args.tensor(0).ref(), args.tensor(1).ref(), args.tensor(2).ref(), args.scalar(0));
}
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 3};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    constexpr uint32_t rows = BLOCKS * WIDTHS.size();
    for (uint32_t i = 0; i < 3; ++i) {
        const auto source = view(args.tensor(0).ref(), 1 + i * BLOCKS, BLOCKS, 0, 128);
        const auto result = view(args.tensor(1).ref(), 1 + i * rows, rows, 0, 128);
        const auto tail = view(args.tensor(2).ref(), 1 + i * BLOCKS, BLOCKS, 0, 1);
        const int64_t seed = (int64_t{1} << 40) + i;
        if (i == 0) {
            submit_shapes(source, result, tail, seed);
        } else {
            GraphTaskArgs graph;
            graph.add_input(source);
            graph.add_inout(result, tail);
            graph.add_scalar(seed);
            rt_submit_graph(&graph_body, graph, simpler::hbg::GraphSubmitOptions{0});
        }
    }
}
