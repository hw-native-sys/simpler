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

#include <stdexcept>

#include "host_build_graph/host/tensormap.h"
#include "host_build_graph/tensor.h"
#include "task_interface/tensor.h"

namespace {

TEST(HbgTensorContiguity, BoundarySingletonStridesAllowZeroCopyReshape) {
    const uint32_t shapes[] = {1, 64, 1};
    const uint32_t strides[] = {999, 1, 64};
    const auto arg = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 3);
    const auto tensor = simpler::hbg::Tensor::from_boundary(arg);
    ASSERT_TRUE(tensor.is_contiguous);
    EXPECT_EQ(tensor.extent_elem_cache, 64U);
    EXPECT_EQ(tensor.strides[0], 999U);
    EXPECT_EQ(tensor.strides[2], 64U);
    const uint32_t reshaped[] = {1, 64};
    const auto view = tensor.reshape(reshaped, 2);
    EXPECT_EQ(view.buffer.addr, arg.buffer.addr);
    EXPECT_EQ(view.start_offset, arg.start_offset);
    EXPECT_EQ(view.strides[0], 64U);
    EXPECT_EQ(view.strides[1], 1U);
    EXPECT_TRUE(view.to_boundary().is_contiguous());
}

TEST(HbgTensorContiguity, TransposedColumnAllowsZeroCopyReshape) {
    const uint32_t shapes[] = {1, 64};
    const auto arg = make_tensor_external(reinterpret_cast<void *>(0x1000), shapes, 2);
    const auto tensor = simpler::hbg::Tensor::from_boundary(arg).transpose(0, 1);
    ASSERT_EQ(tensor.shapes[0], 64U);
    ASSERT_EQ(tensor.shapes[1], 1U);
    ASSERT_EQ(tensor.strides[0], 1U);
    ASSERT_EQ(tensor.strides[1], 64U);
    ASSERT_TRUE(tensor.is_contiguous);
    const uint32_t reshaped[] = {64};
    const auto view = tensor.reshape(reshaped, 1);
    EXPECT_EQ(view.buffer.addr, arg.buffer.addr);
    EXPECT_EQ(view.numel(), 64U);
}

TEST(HbgTensorContiguity, SingletonDoesNotAllowReshapingGappedStorage) {
    const uint32_t shapes[] = {64, 1};
    const uint32_t strides[] = {2, 64};
    const auto arg = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 2);
    const auto tensor = simpler::hbg::Tensor::from_boundary(arg);
    EXPECT_FALSE(tensor.is_contiguous);
    EXPECT_EQ(tensor.extent_elem_cache, 127U);
    const uint32_t reshaped[] = {64};
    EXPECT_THROW(tensor.reshape(reshaped, 1), std::runtime_error);
}

TEST(HbgTensorContiguity, GraphImageCopyPreservesSingletonStrideAndExtent) {
    const uint32_t shapes[] = {64, 1};
    const uint32_t strides[] = {1, 64};
    const auto arg = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 2);
    const auto tensor = simpler::hbg::Tensor::from_boundary(arg);
    ASSERT_TRUE(tensor.is_contiguous);
    simpler::hbg::TensorData image{};
    image.init_from(tensor);
    EXPECT_TRUE(image.is_contiguous);
    EXPECT_EQ(image.extent_elem_cache, 64U);
    EXPECT_EQ(image.strides[1], 64U);
    simpler::hbg::Tensor restored;
    restored.init_from(image);
    EXPECT_EQ(restored.to_boundary().strides[1], 64U);
    const uint32_t reshaped[] = {64};
    const auto view = restored.reshape(reshaped, 1);
    EXPECT_EQ(view.buffer.addr, arg.buffer.addr);
    EXPECT_EQ(view.numel(), 64U);
}

TEST(HbgTensorContiguity, TensorMapRecognizesTheSameRowView) {
    const uint32_t shape[] = {2, 64};
    const uint32_t row_shape[] = {1, 16};
    const uint32_t origin[] = {0, 0};
    const auto tensor = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0x1000), shape, 2);
    const auto row = tensor.view(row_shape, origin);
    ASSERT_TRUE(row.is_contiguous);
    ChipTensorMapEntry entry{};
    entry.copy_from_tensor(row);
    EXPECT_EQ(entry.check_overlap(row), OverlapStatus::COVERED);
}

TEST(HbgTensorContiguity, ViewAndReshapePreserveParallelGroup) {
    const uint32_t shape[] = {2, 64};
    const uint32_t row_shape[] = {1, 64};
    const uint32_t offsets[] = {1, 0};
    const uint32_t flat_shape[] = {128};
    const auto base = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0x1000), shape, 2);
    for (uint32_t group : {0U, 7U}) {
        const auto tensor = base.with_parallel_group(group);
        EXPECT_EQ(tensor.view(row_shape, offsets).parallel_group, group);
        EXPECT_EQ(tensor.reshape(flat_shape, 1).parallel_group, group);
    }
}

TEST(HbgTensorContiguity, NestedViewsKeepTheirCreatorAndRecomputeTheActiveGeometry) {
    const uint32_t shape[] = {4, 6, 8};
    auto tensor = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0x1000), shape, 3);
    tensor.owner_task_id = TaskId::make_global(17);
    tensor.version = 3;
    const uint32_t sizes[] = {2, 3, 4};
    const uint32_t offsets[] = {1, 2, 1};
    const auto window = tensor.view(sizes, offsets, true);
    EXPECT_FALSE(window.is_contiguous);
    EXPECT_EQ(window.start_offset, 65U);
    EXPECT_EQ(window.extent_elem_cache, 68U);
    EXPECT_TRUE(window.manual_dep);
    EXPECT_EQ(window.owner_task_id, tensor.owner_task_id);
    EXPECT_EQ(window.version, tensor.version);
    const uint32_t row_shape[] = {1, 1, 3};
    const uint32_t row_offsets[] = {1, 2, 1};
    const auto row = window.view(row_shape, row_offsets);
    EXPECT_TRUE(row.is_contiguous);
    EXPECT_FALSE(row.manual_dep);
    EXPECT_EQ(row.start_offset, 130U);
    EXPECT_EQ(row.extent_elem_cache, 3U);
    const uint32_t reshaped[] = {3, 1};
    const auto flat = row.reshape(reshaped, 2, true);
    EXPECT_EQ(flat.buffer.addr, tensor.buffer.addr);
    EXPECT_EQ(flat.buffer.size, tensor.buffer.size);
    EXPECT_EQ(flat.owner_task_id, tensor.owner_task_id);
    EXPECT_EQ(flat.start_offset, row.start_offset);
    EXPECT_EQ(flat.address_space, row.address_space);
    EXPECT_EQ(flat.dtype, row.dtype);
    EXPECT_EQ(flat.version, row.version);
    EXPECT_TRUE(flat.manual_dep);
    EXPECT_EQ(flat.ndims, 2U);
    EXPECT_EQ(flat.shapes[0], 3U);
    EXPECT_EQ(flat.strides[0], 1U);
    EXPECT_EQ(flat.extent_elem_cache, 3U);
    const uint32_t empty_shape[] = {2, 0, 4};
    const uint32_t beyond[] = {90, 90, 90};
    const auto empty = window.view(empty_shape, beyond);
    EXPECT_EQ(empty.start_offset, window.start_offset);
    EXPECT_EQ(empty.extent_elem_cache, 0U);
    EXPECT_TRUE(empty.is_contiguous);
    EXPECT_EQ(empty.strides[0], 48U);
}

TEST(HbgTensorContiguity, GraphImageCopyPreservesGappedStorage) {
    const uint32_t shapes[] = {64, 1};
    const uint32_t strides[] = {2, 64};
    const auto arg = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 2);
    const auto tensor = simpler::hbg::Tensor::from_boundary(arg);
    simpler::hbg::TensorData image{};
    image.init_from(tensor);
    EXPECT_FALSE(image.is_contiguous);
    EXPECT_EQ(image.extent_elem_cache, 127U);
    EXPECT_EQ(image.strides[0], 2U);
    simpler::hbg::Tensor restored;
    restored.init_from(image);
    EXPECT_FALSE(restored.is_contiguous);
    EXPECT_EQ(restored.extent_elem_cache, 127U);
    const uint32_t reshaped[] = {64};
    EXPECT_THROW(restored.reshape(reshaped, 1), std::runtime_error);
}

}  // namespace
