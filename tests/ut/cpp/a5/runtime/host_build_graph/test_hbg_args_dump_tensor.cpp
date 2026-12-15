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

#include <cstdint>
#include <vector>

#include "tensor.h"
#include "scheduler/scheduler_args_dump.h"
#include "scheduler/scheduler_args_dump_tensor.h"

namespace {
static_assert(std::is_same_v<Tensor, simpler::hbg::Tensor>);
static_assert(sizeof(Tensor) == 64 && alignof(Tensor) == 64);

Tensor tensor_view(uint64_t address = 0x1000) {
    simpler::hbg::Tensor tensor{};
    tensor.buffer.addr = address;
    tensor.dtype = DataType::UINT32;
    tensor.ndims = 1;
    tensor.shapes[0] = 1;
    tensor.strides[0] = 1;
    tensor.is_contiguous = true;
    return tensor;
}

TEST(ArgsDumpTensorLines, ContiguousAndStridedViewsVisitOnlyTheirPhysicalLines) {
    std::vector<uint64_t> lines;
    const auto visit = [&](uint64_t address) {
        lines.push_back(address);
    };
    auto tensor = tensor_view(0x103c);
    tensor.shapes[0] = 2;
    ASSERT_TRUE(scheduler_args_dump_tensor_lines(&tensor, visit));
    EXPECT_EQ(lines, (std::vector<uint64_t>{0x1000, 0x1040}));

    lines.clear();
    tensor = tensor_view();
    tensor.ndims = 2;
    tensor.shapes[0] = 2;
    tensor.shapes[1] = 3;
    tensor.strides[0] = 16;
    tensor.strides[1] = 2;
    tensor.start_offset = 1;
    tensor.is_contiguous = false;
    ASSERT_TRUE(scheduler_args_dump_tensor_lines(&tensor, visit));
    EXPECT_EQ(lines, (std::vector<uint64_t>{0x1000, 0x1040}));

    lines.clear();
    tensor = tensor_view(0x1000);
    tensor.shapes[0] = 3;
    tensor.strides[0] = 17;
    tensor.is_contiguous = false;
    ASSERT_TRUE(scheduler_args_dump_tensor_lines(&tensor, visit));
    EXPECT_EQ(lines, (std::vector<uint64_t>{0x1000, 0x1040, 0x1080}));

    lines.clear();
    tensor = tensor_view(0x103f);
    tensor.dtype = DataType::UINT64;
    tensor.shapes[0] = 2;
    tensor.strides[0] = 9;
    tensor.is_contiguous = false;
    ASSERT_TRUE(scheduler_args_dump_tensor_lines(&tensor, visit));
    EXPECT_EQ(lines, (std::vector<uint64_t>{0x1000, 0x1040, 0x1080}));
}

TEST(ArgsDumpTensorLines, EmptyViewsPerformNoCacheOperation) {
    auto tensor = tensor_view(0);
    tensor.shapes[0] = 0;
    tensor.strides[0] = 0;
    bool visited = false;
    EXPECT_TRUE(scheduler_args_dump_tensor_lines(&tensor, [&](uint64_t) {
        visited = true;
    }));
    EXPECT_FALSE(visited);
}
}  // namespace
