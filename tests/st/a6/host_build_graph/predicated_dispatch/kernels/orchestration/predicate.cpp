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

#include "orchestration_api.h"  // NOLINT(build/include_subdir)

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 5};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    const auto &zero = args.tensor(0).ref();
    const auto &gate = args.tensor(1).ref();
    const auto &value = args.tensor(2).ref();
    const auto &out = args.tensor(3).ref();
    const auto write = [](const simpler::hbg::Tensor &src, const simpler::hbg::Tensor &dst, int64_t offset) {
        CoreTaskArgs task;
        task.add_input(src);
        task.add_inout(dst);
        task.add_scalar(offset);
        return rt_submit_aiv_task(0, task).task_id();
    };
    TaskId deps[] = {write(zero, gate, args.scalar<int64_t>(0))};
    write(zero, value, 42);

    CoreTaskPredicate predicate{};
    predicate.operand.tensor = &gate;
    predicate.operand.ndims = 1;
    predicate.operand.indices[0] = 0;
    predicate.op = PredicateOp::GT;
    predicate.target = 0;
    CoreTaskArgs overwrite;
    overwrite.add_input(zero);
    overwrite.add_inout(value);
    overwrite.add_scalar(int64_t{999});
    overwrite.set_dependencies(deps, 1);
    overwrite.set_predicate(predicate);
    rt_submit_aiv_task(0, overwrite);

    // The consumer must run even when the overwrite is skipped.
    write(value, out, 0);
}

}  // extern "C"
