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

#include "orchestration_api.h"  // NOLINT(build/include_subdir)

namespace {
constexpr int kAdd = 0;
constexpr int kAddScalar = 1;

void layer(const GraphTaskArgs &args) {
    const auto &input = args.tensor(0).ref();
    const std::array<uint32_t, 1> shape{input.shapes[0]};
    TensorCreateInfo intermediate(shape.data(), shape.size(), DataType::FLOAT32);
    CoreTaskArgs add;
    add.add_input(input, args.tensor(1).ref());
    add.add_output(intermediate);
    add.set_allow_early_resolve();
    const auto outputs = rt_submit_aiv_task(kAdd, add);
    const auto sum = outputs.get_ref(0);
    CoreTaskArgs finish;
    finish.add_input(sum);
    finish.add_output(args.tensor(2).ref());
    finish.add_scalar(args.scalar(0));
    rt_submit_aiv_task(kAddScalar, finish);
}
}  // namespace

extern "C" {
__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 6};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    auto current = args.tensor(0).ref();
    TaskId previous = TaskId::invalid();
    for (int index = 0; index < 3; ++index) {
        GraphTaskArgs invocation;
        invocation.add_input(current, args.tensor(1).ref());
        invocation.add_output(args.tensor(index + 2).ref());
        invocation.add_scalar(static_cast<float>(index + 1));
        invocation.set_prestage_roots(args.scalar<uint64_t>(0) != 0);
        const std::array<TaskId, 1> predecessors{previous};
        if (previous.is_valid()) invocation.set_dependencies(predecessors.data(), predecessors.size());
        previous = rt_submit_graph(&layer, invocation).task_id;
        current = args.tensor(index + 2).ref();
    }
}
}  // extern "C"
