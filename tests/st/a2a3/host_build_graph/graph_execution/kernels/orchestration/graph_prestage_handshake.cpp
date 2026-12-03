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
#include "orchestration_api.h"
namespace {
struct Shape : simpler::hbg::ConfigBase {
    int blocks;
    bool wide_on_aic;
    Shape(int n, bool use_aic) :
        blocks(n),
        wide_on_aic(use_aic) {}
    uint64_t hash() const { return static_cast<uint64_t>(blocks) * 2 + wide_on_aic; }
    bool operator==(const Shape &other) const { return blocks == other.blocks && wide_on_aic == other.wide_on_aic; }
};
auto submit(const CoreTaskArgs &args, bool use_aic) {
    return use_aic ? rt_submit_aic_task(1, args) : rt_submit_aiv_task(0, args);
}
void put(CoreTaskArgs &a, const simpler::hbg::Tensor &out, uint64_t gate) {
    a.add_output(out);
    a.add_scalar(gate);
}
void producer(const GraphTaskArgs &a, const Shape &shape) {
    CoreTaskArgs wide;
    wide.add_output(a.tensor(0).ref());
    wide.add_scalar(a.scalar(0));
    wide.set_allow_early_resolve();
    wide.launch_spec.set_block_num(shape.blocks);
    auto wide_task = submit(wide, shape.wide_on_aic);
    CoreTaskArgs wide_tail;
    put(wide_tail, a.tensor(1).ref(), 0);
    std::array<TaskId, 1> wide_deps{wide_task.task_id()};
    wide_tail.set_dependencies(wide_deps.data(), wide_deps.size());
    submit(wide_tail, shape.wide_on_aic);
    CoreTaskArgs seed;
    put(seed, a.tensor(2).ref(), 0);
    seed.set_allow_early_resolve();
    auto first = submit(seed, !shape.wide_on_aic);
    CoreTaskArgs tail;
    put(tail, a.tensor(3).ref(), 0);
    std::array<TaskId, 1> deps{first.task_id()};
    tail.set_dependencies(deps.data(), deps.size());
    tail.set_allow_early_resolve();
    submit(tail, !shape.wide_on_aic);
}
void successor(const GraphTaskArgs &a) {
    CoreTaskArgs root;
    put(root, a.tensor(0).ref(), 0);
    rt_submit_aiv_task(0, root);
}
void witness(const GraphTaskArgs &a, const Shape &shape) {
    CoreTaskArgs seed;
    seed.add_output(a.tensor(0).ref());
    seed.add_scalar(a.scalar(0));
    auto first = submit(seed, !shape.wide_on_aic);
    CoreTaskArgs tail;
    put(tail, a.tensor(1).ref(), 0);
    std::array<TaskId, 1> deps{first.task_id()};
    tail.set_dependencies(deps.data(), deps.size());
    submit(tail, !shape.wide_on_aic);
}
}  // namespace
extern "C" {
__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 11};
}
__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &a) {
    GraphTaskArgs pa;
    pa.add_output(a.tensor(0).ref(), a.tensor(1).ref(), a.tensor(2).ref(), a.tensor(3).ref());
    pa.add_scalar(a.scalar<uint64_t>(0));
    const Shape shape{static_cast<int>(a.scalar<uint64_t>(1)), a.scalar<uint64_t>(2) != 0};
    const auto previous = rt_submit_graph(&producer, pa, shape).task_id;
    GraphTaskArgs next;
    next.add_output(a.tensor(4).ref());
    next.set_prestage_roots();
    std::array<TaskId, 1> deps{previous};
    next.set_dependencies(deps.data(), deps.size());
    rt_submit_graph(&successor, next);
    GraphTaskArgs mark;
    mark.add_output(a.tensor(5).ref(), a.tensor(6).ref());
    mark.add_scalar(a.scalar<uint64_t>(3));
    rt_submit_graph(&witness, mark, shape);
}
}
