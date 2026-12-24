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

namespace {
void body(const GraphTaskArgs &args) {
    CoreTaskArgs add;
    add.add_input(args.tensor(0).ref(), args.tensor(1).ref());
    add.add_output(args.tensor(2).ref());
    rt_submit_aiv_task(0, add);

    CoreTaskArgs increment;
    increment.add_inout(args.tensor(2).ref());
    const float delta = 1.0F;
    increment.add_scalar(delta);
    increment.dump(args.tensor(2).ref(), delta);
    rt_submit_aiv_task(1, increment);
}
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 3};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    GraphTaskArgs graph;
    graph.add_input(args.tensor(0).ref(), args.tensor(1).ref());
    graph.add_inout(args.tensor(2).ref());
    rt_submit_graph(&body, graph, simpler::hbg::GraphSubmitOptions{0});
}
