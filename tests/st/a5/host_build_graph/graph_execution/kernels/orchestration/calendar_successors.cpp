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
struct Cohort : simpler::hbg::ConfigBase {
    explicit Cohort(int32_t width) :
        blocks(width) {}
    int32_t blocks;
    uint64_t hash() const { return simpler::hbg::config_hash(blocks); }
    bool operator==(const Cohort &other) const { return blocks == other.blocks; }
};

void submit_waves(const simpler::hbg::Tensor &out, int32_t blocks) {
    const uint32_t shape[] = {1, out.shapes[1]};
    TaskId previous{};
    for (uint32_t row = 0; row < out.shapes[0]; ++row) {
        const uint32_t offset[] = {row, 0};
        auto view = out.view(shape, offset);
        CoreTaskArgs task;
        task.add_inout(view);
        task.add_scalar(int64_t{0});
        task.launch_spec.set_block_num(blocks);
        task.launch_spec.set_require_sync_start(true);
        if (row != 0) task.set_dependencies(&previous, 1);
        previous = rt_submit_aic_task(row % 2, task).task_id();
    }
}

void graph_body(const GraphTaskArgs &args, const Cohort &cohort) { submit_waves(args.tensor(0).ref(), cohort.blocks); }
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 2};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(simpler::hbg::config_hash(args.tensor(0).ref().shapes[0], args.scalar<int32_t>(0)));
    const auto &out = args.tensor(0).ref();
    const int32_t blocks = rt_available_cluster_count();
    if (blocks < 1 || out.shapes[1] < static_cast<uint32_t>(blocks) * 3 * 16) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "insufficient output space for calendar waves");
        return;
    }
    if (args.scalar<int32_t>(0) != 0) {
        GraphTaskArgs graph;
        graph.add_inout(out);
        rt_submit_graph(&graph_body, graph, Cohort{blocks}, simpler::hbg::GraphSubmitOptions{0});
    } else {
        submit_waves(out, blocks);
    }
}
