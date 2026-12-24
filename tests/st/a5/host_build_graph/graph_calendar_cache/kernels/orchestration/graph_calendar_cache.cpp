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

#include "orchestration_api.h"  // NOLINT(build/include_subdir)

namespace {

struct BlockCount : simpler::hbg::ConfigBase {
    explicit BlockCount(int32_t value) :
        value(value) {}

    // Exercise value equality even when different Configs hash to the same bucket.
    uint64_t hash() const { return 0; }
    bool operator==(const BlockCount &other) const { return value == other.value; }

    int32_t value;
};

template <typename Mark>
void submit_stamp_and_mark(const simpler::hbg::Tensor &out, int32_t blocks, Mark value) {
    CoreTaskArgs stamp;
    stamp.add_inout(out);
    stamp.launch_spec.set_block_num(blocks);
    rt_submit_aic_task(0, stamp);

    CoreTaskArgs mark;
    mark.add_inout(out);
    mark.add_scalar(value);
    rt_submit_aiv_task(1, mark);
}

void set_hash_in_graph(const GraphTaskArgs &args, const BlockCount &blocks) {
    rt_set_outer_calendar_hash(0);
    submit_stamp_and_mark(args.tensor(0).ref(), blocks.value, uint64_t{1});
}

void graph_body(const GraphTaskArgs &args, const BlockCount &blocks) {
    const auto &out = args.tensor(0).ref();
    const int32_t block_count = blocks.value == 0 ? out.shapes[0] / 64 : blocks.value;
    submit_stamp_and_mark(out, block_count, args.scalar(0));
}

void heap_layout_body(const GraphTaskArgs &args, const BlockCount &blocks) {
    const uint32_t elements = args.tensor(0).ref().shapes[0];
    const bool swap = elements >= 384;
    const uint32_t first_shape[]{256};
    const uint32_t left_shape[]{swap ? 1280u : 512u};
    const uint32_t right_shape[]{swap ? elements * 2u : elements * 3u};
    const TensorCreateInfo first_info(first_shape, 1, DataType::FLOAT32);
    CoreTaskArgs first;
    first.add_output(first_info);
    const TaskId prerequisite = rt_submit_aic_task(2, first).task_id();

    const TensorCreateInfo left_info(left_shape, 1, DataType::FLOAT32);
    CoreTaskArgs left;
    left.add_output(left_info);
    left.set_dependencies(&prerequisite, 1);
    const TaskId left_id = rt_submit_aic_task(2, left).task_id();

    const TensorCreateInfo right_info(right_shape, 1, DataType::FLOAT32);
    CoreTaskArgs right;
    right.add_output(right_info);
    right.set_dependencies(&prerequisite, 1);
    MixedKernels kernels{};
    kernels.aic_kernel_id = 2;
    rt_submit_task_with_resource_deps(kernels, right, &left_id, 1);
    graph_body(args, blocks);
}

// Deliberately omit the shape from Config to exercise the DFX contract.
void resource_body(const GraphTaskArgs &args, const BlockCount &blocks) {
    const uint32_t shape[]{256};
    const TensorCreateInfo scratch(shape, 1, DataType::FLOAT32);
    TaskId producers[3];
    for (auto &id : producers) {
        CoreTaskArgs producer;
        producer.add_output(scratch);
        id = rt_submit_aic_task(2, producer).task_id();
    }
    const auto elements = args.tensor(0).ref().shapes[0];
    const auto [a, b, c] = producers;
    const TaskId deps[]{elements == 384 ? b : a, c};
    const TaskId reordered[]{c, a, a};
    CoreTaskArgs gather;
    gather.add_output(scratch);
    MixedKernels kernels{};
    kernels.aic_kernel_id = 2;
    if (elements == 512) rt_submit_task_with_resource_deps(kernels, gather, reordered, 3);
    else rt_submit_task_with_resource_deps(kernels, gather, deps, 2);
    graph_body(args, blocks);
}

void submit_graph(
    uint64_t graph_id, const simpler::hbg::Tensor &out, BlockCount blocks, int64_t mark, uint64_t bucket
) {
    GraphTaskArgs graph;
    graph.add_inout(out);
    graph.add_scalar(mark);
    rt_submit_graph(graph_id, &graph_body, graph, blocks, simpler::hbg::GraphSubmitOptions{bucket});
}

void submit_graphs(const ChipTaskArgs &args) {
    const BlockCount blocks(static_cast<int32_t>(args.scalar<int64_t>(0)));
    const auto graph_id = args.scalar<uint64_t>(1);
    const auto prefix_graph_id = args.scalar<uint64_t>(4);
    if (prefix_graph_id != 0) {
        submit_graph(prefix_graph_id, args.tensor(1).ref(), blocks, args.scalar<int64_t>(5), args.scalar<uint64_t>(6));
    }
    submit_graph(graph_id, args.tensor(0).ref(), blocks, args.scalar<int64_t>(2), args.scalar<uint64_t>(3));
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    (void)args;
    return OrchestrationConfig{.expected_arg_count = 9};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    submit_graphs(args);
    rt_set_outer_calendar_hash(args.scalar<uint64_t>(4) != 0);
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_dfx(const ChipTaskArgs &args) {
    // Deliberately alias layouts with and without a prefix to exercise DFX.
    rt_set_outer_calendar_hash(args.scalar<uint64_t>(1));
    submit_graphs(args);
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_heap_layout(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    GraphTaskArgs graph;
    graph.add_inout(args.tensor(0).ref());
    graph.add_scalar(args.scalar<int64_t>(2));
    rt_submit_graph(
        args.scalar<uint64_t>(1), &heap_layout_body, graph, BlockCount{2},
        simpler::hbg::GraphSubmitOptions{args.scalar<uint64_t>(3)}
    );
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_resource(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    GraphTaskArgs graph;
    graph.add_inout(args.tensor(0).ref());
    graph.add_scalar(args.scalar<int64_t>(2));
    rt_submit_graph(
        args.scalar<uint64_t>(1), &resource_body, graph, BlockCount{2},
        simpler::hbg::GraphSubmitOptions{args.scalar<uint64_t>(3)}
    );
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_boundary_resources(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    // Each shell writes a separate buffer. Only resource edges join the four submissions.
    const uint32_t shape[]{256};
    const TensorCreateInfo scratch(shape, 1, DataType::FLOAT32);
    CoreTaskArgs first;
    first.add_output(scratch);
    TaskId predecessor = rt_submit_aic_task(2, first).task_id();
    for (int i = 0; i < 2; ++i) {
        GraphTaskArgs graph;
        graph.add_inout(args.tensor(i).ref());
        graph.add_scalar(args.scalar<int64_t>(2 + i * 3));
        predecessor =
            rt_submit_graph(1, &graph_body, graph, BlockCount{2}, simpler::hbg::GraphSubmitOptions{0, &predecessor, 1})
                .task_id;
    }
    CoreTaskArgs last;
    last.add_output(scratch);
    MixedKernels kernels{};
    kernels.aic_kernel_id = 2;
    rt_submit_task_with_resource_deps(kernels, last, &predecessor, 1);
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_outer(const ChipTaskArgs &args) {
    // A null graph ID exercises the path that omits the declaration.
    if (args.scalar<uint64_t>(1) != 0) rt_set_outer_calendar_hash(args.scalar<uint64_t>(3));
    submit_stamp_and_mark(args.tensor(0).ref(), args.scalar<int32_t>(0), args.scalar<uint64_t>(2));
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_duplicate(const ChipTaskArgs &args) {
    aicpu_orchestration_entry_outer(args);
    rt_set_outer_calendar_hash(args.scalar<uint64_t>(3));
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_nested(const ChipTaskArgs &args) {
    GraphTaskArgs graph;
    graph.add_inout(args.tensor(0).ref());
    rt_submit_graph(1, &set_hash_in_graph, graph, BlockCount{2}, simpler::hbg::GraphSubmitOptions{0});
    rt_set_outer_calendar_hash(0);
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_alternate(const ChipTaskArgs &args) {
    aicpu_orchestration_entry(args);
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_prefill_mixed(const ChipTaskArgs &args) {
    const BlockCount blocks(static_cast<int32_t>(args.scalar<int64_t>(0)));
    const auto graph_id = args.scalar<uint64_t>(1);
    const auto mark = args.scalar<int64_t>(2);
    const auto bucket = args.scalar<uint64_t>(3);
    const auto outer_mark = args.scalar<int64_t>(5);
    submit_graph(graph_id, args.tensor(0).ref(), BlockCount{2}, mark, bucket);
    rt_set_outer_calendar_hash(blocks.value);

    CoreTaskArgs outer_stamp;
    outer_stamp.add_inout(args.tensor(1).ref());
    outer_stamp.launch_spec.set_block_num(blocks.value);
    rt_submit_aic_task(0, outer_stamp);

    CoreTaskArgs outer_mark_task;
    outer_mark_task.add_inout(args.tensor(1).ref());
    outer_mark_task.add_scalar(outer_mark);
    rt_submit_aiv_task(1, outer_mark_task);
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry_group(const ChipTaskArgs &args) {
    const BlockCount blocks(args.scalar<int32_t>(0));
    rt_set_outer_calendar_hash(blocks.value);
    CoreTaskArgs first;
    first.add_inout(args.tensor(1).ref());
    first.launch_spec.set_block_num(blocks.value);
    const auto before = rt_submit_aic_task(0, first).task_id();

    GraphTaskArgs body;
    body.add_inout(args.tensor(0).ref());
    body.add_scalar(args.scalar<int64_t>(2));
    body.set_dependencies(&before, 1);
    const auto after = rt_submit_graph(1, &graph_body, body, blocks, simpler::hbg::GraphSubmitOptions{0}).task_id;

    CoreTaskArgs last;
    last.add_inout(args.tensor(1).ref());
    last.add_scalar(args.scalar<int64_t>(2));
    last.set_dependencies(&after, 1);
    rt_submit_aiv_task(1, last);
}

}  // extern "C"
