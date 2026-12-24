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

#include "operation.h"
#include "orchestration_api.h"

namespace {
constexpr int kMaxInputs = 8;
constexpr int kTensors = 20;
constexpr int kScalars = 8;
struct View {
    uint32_t bank, offset, dtype, dims, shape[5];
};
struct Row {
    int32_t kind, blocks, sync_start, early_dispatch;
    int32_t cube, vector, tensors;
    int32_t epoch;
    lowlat::Operation operation;
    int32_t count;
    int32_t predecessors[kMaxInputs];
    int32_t scalars, values[kScalars];
    View views[kTensors];
};
static_assert(sizeof(Row) == 207 * sizeof(int32_t));
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 7};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto *rows = args.tensor(0).ref().data_as<Row>();
    const auto &window = args.tensor(1).ref();
    const auto &storage = args.tensor(2).ref();
    const auto &state = args.tensor(3).ref();
    const std::array<const Tensor *, 3> banks = {&storage, &state, &window};
    const int32_t size = args.scalar<int32_t>(0);
    const auto context = args.scalar<int64_t>(1);
    const auto rank = args.scalar<int32_t>(2);
    if (rt_available_cluster_count() != 32 || rt_available_aiv_count() != 64 || size != 1159)
        throw std::runtime_error("Lowlat requires a full A5 and 1159 schedule rows");

    // Tensor creators in the capture are not executable. Submit only compute
    // rows, in source order, and let Calendar choose the workers and barriers.
    // The fixed schedule varies by phase anchors and the sync-start fault injection.
    uint64_t calendar_hash = context != 0;
    std::vector<TaskId> ids(size);
    SIMPLER_SCOPE() {
        for (int32_t i = 0; i < size; ++i) {
            const auto &row = rows[i];
            CoreTaskArgs task;
            if (row.tensors < 1 || row.tensors > kTensors || row.scalars < 0 || row.scalars > kScalars)
                throw std::runtime_error("invalid Lowlat argument count");
            std::array<Tensor, kTensors> tensors;
            for (int j = 0; j < row.tensors; ++j) {
                const auto &view = row.views[j];
                if (view.bank >= banks.size() || view.dims < 1 || view.dims > 5)
                    throw std::runtime_error("invalid Lowlat view");
                const auto &buffer = banks[view.bank]->buffer;
                const auto type = static_cast<DataType>(view.dtype);
                uint64_t bytes = get_element_size(type);
                for (uint32_t d = 0; d < view.dims; ++d)
                    bytes *= view.shape[d];
                if (view.offset + bytes > buffer.size) throw std::runtime_error("Lowlat view outside storage");
                tensors[j].init_external(
                    reinterpret_cast<void *>(buffer.addr + view.offset), bytes, view.shape, view.dims, type, 0, true
                );
                task.add_no_dep(tensors[j]);
            }
            for (int j = 0; j < row.scalars; ++j) {
                const int32_t value = row.values[j];
                // The Engram lookup sees eight identical bases in zero-filled
                // padding. The publication kernels address physical peers below.
                if (value == -3) task.add_scalar(window.buffer.addr + 2 * sizeof(int64_t));
                else if (value == -2) task.add_scalar(rank);
                else task.add_scalar(static_cast<int64_t>(value));
            }
            if (row.operation != lowlat::Operation::COMPUTE) {
                // The local DAG cannot express a dependency on the other rank.
                // Counter snapshots and resets have only local predecessors.
                task.launch_spec.set_phase_anchor(context != 0 && row.operation <= lowlat::Operation::HEAD_GATHER);
                task.add_scalar(context);
                task.add_scalar(window.buffer.addr);
                task.add_scalar(row.epoch);
            }
            task.launch_spec.set_block_num(row.blocks);
            task.launch_spec.set_require_sync_start(row.sync_start);
            if (row.sync_start) calendar_hash = simpler::hbg::config_hash_field(calendar_hash, i);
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
            if (row.kind != 1) kernels.aic_kernel_id = row.cube;
            if (row.kind != 0) kernels.aiv0_kernel_id = row.vector;
            if (row.kind == 2) kernels.aiv1_kernel_id = row.vector;
            ids[i] = rt_submit_task(kernels, task).task_id();
        }
    }
    rt_set_outer_calendar_hash(calendar_hash);
}
