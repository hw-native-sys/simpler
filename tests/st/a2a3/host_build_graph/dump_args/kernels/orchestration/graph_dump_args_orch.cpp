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
    const auto &output = args.tensor(2).ref();
    CoreTaskArgs add;
    add.add_input(args.tensor(0).ref(), args.tensor(1).ref());
    add.add_output(output);
    rt_submit_aiv_task(0, add);

    CoreTaskArgs increment;
    const float delta = 1.0F;
    increment.add_inout(output);
    increment.add_scalar(delta);
    increment.dump(output, delta);
    rt_submit_aiv_task(1, increment);
}
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 5};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    for (int i = 0; i < 2; ++i) {
        GraphTaskArgs graph;
        graph.add_input(args.tensor(0).ref(), args.tensor(1 + i).ref());
        graph.add_inout(args.tensor(3 + i).ref());
        const auto result = rt_submit_graph(&body, graph);
        if (result.has_error) return;
        if (result.recording != (i == 0)) {
            rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "Expected one Graph recording followed by one replay");
            return;
        }
        // Finish the asynchronous recording before replaying the same template.
        if (i == 0) rt_graph_commit();
    }
}
