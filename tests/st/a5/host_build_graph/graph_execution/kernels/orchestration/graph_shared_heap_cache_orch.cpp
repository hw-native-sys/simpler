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

struct Config : simpler::hbg::ConfigBase {
    explicit Config(int v) :
        variant(v) {}
    int variant;
    uint64_t hash() const { return static_cast<uint64_t>(variant) + 1u; }
    bool operator==(const Config &other) const { return variant == other.variant; }
};

void body(const GraphTaskArgs &args, const Config &config) {
    constexpr uint32_t kSmallElems = 128u * 128u;
    constexpr uint32_t kLargeElems = 2u * kSmallElems;
    const uint32_t small_shape[]{kSmallElems};
    const uint32_t large_shape[]{kLargeElems};
    const TensorCreateInfo small_info(small_shape, 1, DataType::FLOAT32);
    const TensorCreateInfo large_info(large_shape, 1, DataType::FLOAT32);

    if (config.variant == 0) {
        // Invocation 1: write one internal buffer at offset 0 via vector DMA, then
        // scalar-read offset 0 on AIV lane 0 so its scalar L1 D-cache retains the line.
        CoreTaskArgs write_args;
        write_args.add_input(args.tensor(0).ref());
        write_args.add_output(small_info);
        write_args.add_scalar(5.0f);
        const auto written = rt_submit_aiv_task(0, write_args);
        const auto buf0 = written.get_ref(0);

        CoreTaskArgs read_args;
        read_args.add_input(buf0);
        read_args.add_input(buf0);
        read_args.add_output(args.tensor(1).ref());
        rt_submit_aiv_task(1, read_args);
        return;
    }

    // Invocation 2: two unordered internal buffers (no internal overlap inside this
    // Definition). Size-descending compaction moves the larger buffer to offset 0
    // (reusing Invocation 1's shared packed-output address) and puts the smaller
    // buffer after it. Both are written via vector DMA, then the sole sink reads
    // them via scalar GM loads on the same AIV lane 0.
    CoreTaskArgs small_args;
    small_args.add_input(args.tensor(0).ref());
    small_args.add_output(small_info);
    small_args.add_scalar(1.0f);
    const auto small_task = rt_submit_aiv_task(0, small_args);

    CoreTaskArgs large_args;
    large_args.add_input(args.tensor(0).ref());
    large_args.add_output(large_info);
    large_args.add_scalar(20.0f);
    const auto large_task = rt_submit_aiv_task(0, large_args);

    CoreTaskArgs read_args;
    read_args.add_input(large_task.get_ref(0));
    read_args.add_input(small_task.get_ref(0));
    read_args.add_output(args.tensor(1).ref());
    rt_submit_aiv_task(1, read_args);
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 3};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    GraphTaskArgs g0;
    g0.add_input(args.tensor(0).ref());
    g0.add_output(args.tensor(1).ref());
    rt_submit_graph(&body, g0, Config{0});

    GraphTaskArgs g1;
    g1.add_input(args.tensor(0).ref());
    g1.add_output(args.tensor(2).ref());
    rt_submit_graph(&body, g1, Config{1});

    rt_graph_commit();
}

}  // extern "C"
