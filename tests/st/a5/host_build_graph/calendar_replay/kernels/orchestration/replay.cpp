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

struct BodyConfig : simpler::hbg::ConfigBase {
    explicit BodyConfig(uint32_t count) :
        pairs(count) {}
    uint32_t pairs;

    uint64_t hash() const { return pairs; }
    bool operator==(const BodyConfig &other) const { return pairs == other.pairs; }
};

void increment(const simpler::hbg::Tensor &state, int32_t role) {
    CoreTaskArgs args;
    args.add_inout(state);
    if (role == 0) {
        rt_submit_aic_task(0, args);
    } else {
        rt_submit_aiv_task(1, args);
    }
}

void graph_body(const GraphTaskArgs &args, const BodyConfig &config) {
    for (uint32_t pair = 0; pair < config.pairs; ++pair) {
        increment(args.tensor(0).ref(), 0);
        increment(args.tensor(0).ref(), 1);
    }
}

}  // namespace

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto &state = args.tensor(0).ref();
    const auto steps = static_cast<uint32_t>(args.scalar(0));
    const BodyConfig config{static_cast<uint32_t>(args.scalar(1))};
    const auto graph_invocations = static_cast<uint32_t>(args.scalar(2));
    if (steps != 1) rt_set_calendar_steps(steps);
    if (graph_invocations == 0) {
        increment(state, 0);
        increment(state, 1);
        return;
    }
    GraphTaskArgs graph;
    graph.add_inout(state);
    if (graph_invocations == 1) {
        rt_submit_graph(&graph_body, graph, config);
        return;
    }
    increment(state, 0);
    rt_submit_graph(&graph_body, graph, config);
    increment(state, 1);
    rt_submit_graph(&graph_body, graph, config);
}
