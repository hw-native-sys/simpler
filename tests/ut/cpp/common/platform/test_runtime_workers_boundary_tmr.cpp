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
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include "host/runtime_launch_image.h"
#include "runtime.h"

TEST(RuntimeWorkersBoundary, TmrHostSnapshotIncludesOnlyOccupiedTensorAndScalarSlots) {
    Runtime runtime;
    RuntimeLaunchImage image;
    for (int32_t tensors : {0, 1, 4, CHIP_MAX_TENSOR_ARGS}) {
        for (int32_t scalars : {0, 1, CHIP_MAX_SCALAR_ARGS}) {
            ChipStorageTaskArgs args;
            for (int32_t i = 0; i < tensors; ++i)
                args.add_tensor(ChipTensor{});
            for (int32_t i = 0; i < scalars; ++i)
                args.add_scalar(i + 1);
            runtime.set_orch_args(args);
            const auto plan = runtime_launch_entry_args_plan(runtime);
            image.prepare(runtime, plan);
            const size_t prefix = runtime_device_launch_size(runtime);
            const size_t tensor_bytes = static_cast<size_t>(tensors) * sizeof(simpler::tmr::Tensor);
            const size_t scalar_bytes = static_cast<size_t>(scalars) * sizeof(uint64_t);
            EXPECT_EQ(plan.tensor_offset(), prefix);
            EXPECT_EQ(plan.scalar_offset(), prefix + tensor_bytes);
            ASSERT_EQ(image.size(), prefix + tensor_bytes + scalar_bytes);
            EXPECT_EQ(plan.snapshot_bytes(), image.size());
            if (scalars > 0) {
                uint64_t last = 0;
                ASSERT_TRUE(image.read(image.size() - sizeof(last), &last, sizeof(last)));
                EXPECT_EQ(last, static_cast<uint64_t>(scalars));
            }
            EXPECT_EQ(runtime_device_extent_size(runtime), sizeof(DeviceRuntimeLaunchDesc));
            EXPECT_EQ(runtime_device_initialized_prefix_size(runtime), sizeof(DeviceRuntimeLaunchDesc));
        }
    }
}

TEST(RuntimeWorkersBoundary, KernelLaunchDescriptorExcludesEntryCapacity) {
    Runtime runtime;
    for (int32_t count : {0, 1, 4, CHIP_MAX_TENSOR_ARGS}) {
        runtime.dev.orch_args_storage_.tensor_count_ = count;
        EXPECT_EQ(runtime_device_launch_size(runtime), offsetof(DeviceRuntimeLaunchDesc, orch_args_storage_));
    }
}
