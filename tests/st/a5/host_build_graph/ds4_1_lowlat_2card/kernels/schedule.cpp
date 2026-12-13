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
#include <stdexcept>
#include <vector>

#include "orchestration_api.h"

namespace {
constexpr int kMaxInputs = 8;
struct Row {
    int32_t kind, blocks, sync_start, early_dispatch;
    int32_t cube_ns, vector0_ns, vector1_ns;
    int32_t base, epoch, operation, count;
    int32_t predecessors[kMaxInputs];
};
static_assert(sizeof(Row) == 19 * sizeof(int32_t));
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 6};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto *rows = args.tensor(0).ref().data_as<Row>();
    const auto &stamps = args.tensor(1).ref();
    const auto &window = args.tensor(2).ref();
    const int32_t size = args.scalar<int32_t>(0);
    const auto context = args.scalar<int64_t>(1);
    const auto tag = args.scalar<int32_t>(2);
    if (rt_available_cluster_count() != 32 || rt_available_aiv_count() != 64 || size != 1159 || !context)
        throw std::runtime_error("Lowlat requires a full A5 and a two-rank communication domain");

    // Tensor creators in the capture are not executable. Submit only compute
    // rows, in source order, and let Calendar choose the workers and barriers.
    std::vector<TaskId> ids(size);
    SIMPLER_SCOPE() {
        for (int32_t i = 0; i < size; ++i) {
            const auto &row = rows[i];
            CoreTaskArgs task;
            task.add_no_dep(stamps);
            task.add_no_dep(window);
            task.add_scalar(row.base);
            task.add_scalar(tag);
            task.add_scalar(row.kind == 2);
            task.add_scalar(row.cube_ns);
            task.add_scalar(row.vector0_ns);
            task.add_scalar(row.vector1_ns);
            task.add_scalar(row.operation);
            task.add_scalar(row.epoch);
            task.add_scalar(context);
            task.launch_spec.set_block_num(row.blocks);
            task.launch_spec.set_require_sync_start(row.sync_start);
            task.launch_spec.set_may_defer(false);
            task.set_allow_early_resolve(row.early_dispatch);
            std::array<TaskId, kMaxInputs> inputs;
            if (row.count < 0 || row.count > kMaxInputs) throw std::runtime_error("invalid Lowlat fan-in");
            for (int j = 0; j < row.count; ++j) {
                const auto pred = row.predecessors[j];
                if (pred < 0 || pred >= i) throw std::runtime_error("invalid Lowlat predecessor");
                inputs[j] = ids[pred];
            }
            if (row.count) task.set_dependencies(inputs.data(), row.count);
            MixedKernels kernels;
            if (row.kind != 1) kernels.aic_kernel_id = 0;
            if (row.kind != 0) kernels.aiv0_kernel_id = 1;
            if (row.kind == 2) kernels.aiv1_kernel_id = 1;
            ids[i] = rt_submit_task(kernels, task).task_id();
        }
    }
}
