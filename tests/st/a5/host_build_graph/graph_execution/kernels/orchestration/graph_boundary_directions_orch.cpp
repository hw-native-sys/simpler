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

#include <cstdint>

#include "orchestration_api.h"

namespace {

constexpr int32_t MATMUL = 0;
constexpr int32_t ADD = 1;
constexpr int32_t INVOCATIONS = 32;

template <bool CubeFirst>
void run_pair(const GraphTaskArgs &args) {
    const auto &input = args.tensor(0).ref();
    const auto &weight = args.tensor(1).ref();
    const auto &bias = args.tensor(2).ref();
    const auto &output = args.tensor(3).ref();
    const uint32_t size = input.shapes[0];
    TensorCreateInfo temporary(&size, 1, DataType::FLOAT32);
    CoreTaskArgs first;
    first.add_input(input, CubeFirst ? weight : bias);
    first.add_output(temporary);
    const auto intermediate = CubeFirst ? rt_submit_aic_task(MATMUL, first) : rt_submit_aiv_task(ADD, first);
    CoreTaskArgs last;
    last.add_input(intermediate.get_ref(0), CubeFirst ? bias : weight);
    last.add_output(output);
    if constexpr (CubeFirst) rt_submit_aiv_task(ADD, last);
    else rt_submit_aic_task(MATMUL, last);
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 6};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const bool cube_first = args.scalar<int64_t>(0) != 0;
    rt_set_outer_calendar_hash(cube_first);
    const auto &input = args.tensor(0).ref();
    const auto &weight = args.tensor(1).ref();
    const auto &bias = args.tensor(2).ref();
    const auto &output = args.tensor(3).ref();
    const auto &scratch = args.tensor(4).ref();
    for (int32_t index = 0; index < INVOCATIONS; ++index) {
        const bool writes_output = index % 2 != 0;
        const auto &source = index == 0 ? input : (writes_output ? scratch : output);
        GraphTaskArgs graph;
        graph.add_input(source, weight, bias);
        graph.add_output(writes_output ? output : scratch);
        if (cube_first) rt_submit_graph(&run_pair<true>, graph, simpler::hbg::GraphSubmitOptions{0});
        else rt_submit_graph(&run_pair<false>, graph, simpler::hbg::GraphSubmitOptions{0});
    }
}

}  // extern "C"
