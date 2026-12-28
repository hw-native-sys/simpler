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

enum class Mode : uint64_t { Ordinary = 0, Graph = 1, Folded = 2 };

void add(const simpler::hbg::Tensor &x, const simpler::hbg::Tensor &y, const simpler::hbg::Tensor &out) {
    CoreTaskArgs args;
    args.add_input(x, y);
    args.add_output(out);
    rt_submit_aiv_task(0, args);
}

void pair(const GraphTaskArgs &args) {
    const auto &mid = args.tensor(3).ref();
    add(args.tensor(0).ref(), args.tensor(1).ref(), mid);
    add(mid, args.tensor(2).ref(), args.tensor(4).ref());
}

void folded(const GraphTaskArgs &args) {
    // Local task 0 folds away. The addition keeps local task ID 1.
    CoreTaskArgs dummy;
    rt_submit_dummy_task(dummy);
    add(args.tensor(0).ref(), args.tensor(1).ref(), args.tensor(2).ref());
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 4};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto &x = args.tensor(0).ref();
    const auto &y = args.tensor(1).ref();
    const auto mode = static_cast<Mode>(args.scalar<uint64_t>(0));
    rt_set_outer_calendar_hash(static_cast<uint64_t>(mode));
    SIMPLER_SCOPE() {
        const uint32_t shape[] = {16, 64};
        TensorCreateInfo info(shape, 2, DataType::FLOAT32);
        if (mode == Mode::Folded) {
            const auto buffer = alloc_tensors(info);
            const auto &sum = buffer.get_ref(0);
            GraphTaskArgs body;
            body.add_input(x, y);
            body.add_output(sum);
            rt_submit_graph(&folded, body, simpler::hbg::GraphSubmitOptions{0});
            // The phase boundary orders this read without an HSCB wait.
            add(sum, y, args.tensor(2).ref());
            return;
        }
        const auto buffers = alloc_tensors(info, info, info);
        const auto &seed = buffers.get_ref(0);
        const auto &mid = buffers.get_ref(1);
        const auto &result = buffers.get_ref(2);
        add(x, y, seed);
        if (mode == Mode::Graph) {
            GraphTaskArgs body;
            body.add_input(seed);
            body.add_input(y);
            body.add_input(x);
            body.add_inout(mid);
            body.add_output(result);
            rt_submit_graph(&pair, body, simpler::hbg::GraphSubmitOptions{0});
        } else {
            add(seed, y, mid);
            add(mid, x, result);
        }
        add(result, y, args.tensor(2).ref());
    }
}

}  // extern "C"
