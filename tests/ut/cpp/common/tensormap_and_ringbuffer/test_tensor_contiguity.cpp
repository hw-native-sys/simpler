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

#include "task_interface/tensor.h"
#include "tensormap.h"
#include "tensormap_and_ringbuffer/tensor.h"

namespace {

TEST(TmrTensorContiguity, BoundarySingletonStridesAllowZeroCopyReshape) {
    const uint32_t shapes[] = {1, 64, 1};
    const uint64_t strides[] = {999, 1, 64};
    const auto arg = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 3);
    const auto tensor = simpler::tmr::Tensor::from_boundary(arg);
    ASSERT_TRUE(tensor.is_contiguous);
    EXPECT_EQ(tensor.extent_elem_cache, 64U);
    EXPECT_EQ(tensor.strides[0], 999U);
    EXPECT_EQ(tensor.strides[2], 64U);
    simpler::tmr::Tensor copy;
    copy.init_from(tensor);
    const auto boundary = copy.to_boundary();
    EXPECT_EQ(boundary.strides[0], 999U);
    EXPECT_EQ(boundary.strides[2], 64U);
    const uint32_t reshaped[] = {1, 64};
    const auto view = copy.reshape(reshaped, 2);
    EXPECT_EQ(view.buffer.addr, arg.buffer.addr);
    EXPECT_EQ(view.start_offset, arg.start_offset);
    EXPECT_EQ(view.strides[0], 64U);
    EXPECT_EQ(view.strides[1], 1U);
    EXPECT_TRUE(view.to_boundary().is_contiguous());
}

TEST(TmrTensorContiguity, TransposedColumnAllowsZeroCopyReshape) {
    const uint32_t shapes[] = {1, 64};
    const auto arg = make_tensor_external(reinterpret_cast<void *>(0x1000), shapes, 2);
    const auto tensor = simpler::tmr::Tensor::from_boundary(arg).transpose(0, 1);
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

TEST(TmrTensorContiguity, TensorMapRecognizesTheSameRowView) {
    const uint32_t shape[] = {2, 64};
    const uint32_t row_shape[] = {1, 16};
    const uint32_t origin[] = {0, 0};
    const auto tensor = simpler::tmr::make_tensor_external(reinterpret_cast<void *>(0x1000), shape, 2);
    const auto row = tensor.view(row_shape, origin);
    ASSERT_TRUE(row.is_contiguous);
    ChipTensorMapEntry entry{};
    entry.copy_from_tensor(row);
    EXPECT_EQ(entry.check_overlap(row), OverlapStatus::COVERED);
}

TEST(TmrTensorContiguity, SingletonDoesNotAllowReshapingGappedStorage) {
    const uint32_t shapes[] = {64, 1};
    const uint64_t strides[] = {2, 64};
    const auto arg = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 2);
    const auto tensor = simpler::tmr::Tensor::from_boundary(arg);
    EXPECT_FALSE(tensor.is_contiguous);
    EXPECT_EQ(tensor.extent_elem_cache, 127U);
    const uint32_t reshaped[] = {64};
    EXPECT_THROW(tensor.reshape(reshaped, 1), std::runtime_error);
}

TEST(TmrTensorContiguity, SixtyFourBitStridesSurviveBoundaryViewAndTensorMap) {
    constexpr uint64_t kPages = 300000ULL;
    constexpr uint64_t kSourceStride = kPages * 64ULL * 288ULL;  // 5,529,600,000 > UINT32_MAX
    const uint32_t shapes[] = {5, static_cast<uint32_t>(kPages), 64, 1, 288};
    const auto arg =
        make_tensor_external(reinterpret_cast<void *>(0x100000), shapes, 5, DataType::UINT8, AddressSpace::DEVICE);
    auto tensor = simpler::tmr::Tensor::from_boundary(arg);
    ASSERT_TRUE(tensor.is_contiguous);
    EXPECT_EQ(tensor.strides[0], kSourceStride);
    EXPECT_EQ(tensor.extent_elem_cache, 5ULL * kSourceStride);

    tensor.refresh_row_major_derived();
    EXPECT_EQ(tensor.strides[0], kSourceStride);
    EXPECT_EQ(tensor.extent_elem_cache, 5ULL * kSourceStride);

    const uint32_t view_shape[] = {1, static_cast<uint32_t>(kPages), 64, 1, 288};
    const uint32_t off0[] = {0, 0, 0, 0, 0};
    const uint32_t off3[] = {3, 0, 0, 0, 0};
    const auto slice0 = tensor.view(view_shape, off0);
    const auto slice3 = tensor.view(view_shape, off3);
    EXPECT_EQ(slice3.start_offset, 3ULL * kSourceStride);
    EXPECT_EQ(slice3.strides[0], kSourceStride);

    ChipTensorMapEntry entry0{};
    entry0.copy_from_tensor(slice0);
    EXPECT_EQ(entry0.strides[0], kSourceStride);
    EXPECT_EQ(entry0.check_overlap(slice3), OverlapStatus::NO_OVERLAP);
    EXPECT_EQ(entry0.check_overlap(slice0), OverlapStatus::COVERED);
    EXPECT_EQ(entry0.check_overlap(tensor), OverlapStatus::COVERED);

    const auto stepped = tensor.slice(0, 1, 5, 2);
    EXPECT_EQ(stepped.start_offset, kSourceStride);
    EXPECT_EQ(stepped.strides[0], 2ULL * kSourceStride);
}

TEST(TmrTensorContiguity, StridedFactoryRejectsOverflowingExtentAndByteSize) {
    const uint32_t mul_shapes[] = {3};
    const uint64_t mul_strides[] = {1ULL << 63};
    EXPECT_THROW(
        simpler::tmr::make_tensor_strided(
            reinterpret_cast<void *>(0x1000), mul_shapes, mul_strides, 1, DataType::UINT8
        ),
        std::runtime_error
    );

    const uint32_t sum_shapes[] = {2, 2};
    const uint64_t sum_strides[] = {1ULL << 63, 1ULL << 63};
    EXPECT_THROW(
        simpler::tmr::make_tensor_strided(
            reinterpret_cast<void *>(0x1000), sum_shapes, sum_strides, 2, DataType::UINT8
        ),
        std::runtime_error
    );

    const uint32_t byte_shapes[] = {2};
    const uint64_t byte_strides[] = {1ULL << 62};
    EXPECT_THROW(
        simpler::tmr::make_tensor_strided(
            reinterpret_cast<void *>(0x1000), byte_shapes, byte_strides, 1, DataType::FLOAT32
        ),
        std::runtime_error
    );
}

}  // namespace
