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
#include "host_build_graph/tensor_span.h"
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
    simpler::hbg::KernelTensorData image{};
    simpler::hbg::pack_kernel_tensor(tensor, image);
    simpler::hbg::TensorSpan span;
    ASSERT_TRUE(simpler::hbg::tensor_view_span(image, span));
    EXPECT_TRUE(image.is_contiguous);
    EXPECT_EQ(span.bytes, 64U * get_element_size(image.dtype));
    EXPECT_EQ(image.strides[1], 64U);
    simpler::hbg::Tensor restored;
    restored.init_from(tensor);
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

TEST(HbgTensorContiguity, GraphImageCopyPreservesGappedStorage) {
    const uint32_t shapes[] = {64, 1};
    const uint32_t strides[] = {2, 64};
    const auto arg = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 2);
    const auto tensor = simpler::hbg::Tensor::from_boundary(arg);
    simpler::hbg::KernelTensorData image{};
    simpler::hbg::pack_kernel_tensor(tensor, image);
    simpler::hbg::TensorSpan span;
    ASSERT_TRUE(simpler::hbg::tensor_view_span(image, span));
    EXPECT_FALSE(image.is_contiguous);
    EXPECT_EQ(span.bytes, 127U * get_element_size(image.dtype));
    EXPECT_EQ(image.strides[0], 2U);
    simpler::hbg::Tensor restored;
    restored.init_from(tensor);
    EXPECT_FALSE(restored.is_contiguous);
    EXPECT_EQ(restored.extent_elem_cache, 127U);
    const uint32_t reshaped[] = {64};
    EXPECT_THROW(restored.reshape(reshaped, 1), std::runtime_error);
}

}  // namespace
