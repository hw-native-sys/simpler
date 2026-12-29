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

#include "tensor.h"

namespace {

TEST(ChipTensorContiguity, SingletonStridesDoNotChangeStorageExtent) {
    const uint32_t shapes[] = {1, 64, 1};
    const uint64_t strides[] = {999, 1, 64};
    const auto tensor = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 3);
    EXPECT_TRUE(tensor.is_contiguous());
    EXPECT_EQ(tensor.extent_elem(), 64U);
    EXPECT_EQ(tensor.buffer.size, 64U * sizeof(float));
    EXPECT_EQ(tensor.strides[0], 999U);
    EXPECT_EQ(tensor.strides[2], 64U);
}

TEST(ChipTensorContiguity, SingletonDoesNotHideGappedStorage) {
    const uint32_t shapes[] = {64, 1};
    const uint64_t strides[] = {2, 64};
    const auto tensor = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 2);
    EXPECT_FALSE(tensor.is_contiguous());
    EXPECT_EQ(tensor.extent_elem(), 127U);
    EXPECT_EQ(tensor.buffer.size, 127U * sizeof(float));
}

TEST(ChipTensorContiguity, ZeroSingletonStrideIsUnsupported) {
    const uint32_t shapes[] = {64, 1};
    const uint64_t strides[] = {1, 0};
    const auto tensor = make_tensor_strided(reinterpret_cast<void *>(0x1000), shapes, strides, 2);
    EXPECT_FALSE(tensor.is_contiguous());
}

TEST(ChipTensorContiguity, SixtyFourBitStridesExceeding4GiB) {
    constexpr uint64_t kPages = 300000ULL;
    constexpr uint64_t kSourceStride = kPages * 64ULL * 288ULL;  // 5,529,600,000 > UINT32_MAX
    const uint32_t shapes[] = {5, static_cast<uint32_t>(kPages), 64, 1, 288};
    const auto external =
        make_tensor_external(reinterpret_cast<void *>(0x10000), shapes, 5, DataType::UINT8, AddressSpace::DEVICE);
    EXPECT_TRUE(external.is_contiguous());
    EXPECT_EQ(external.strides[0], kSourceStride);
    EXPECT_EQ(external.extent_elem(), 5ULL * kSourceStride);
    EXPECT_EQ(external.nbytes(), 5ULL * kSourceStride);

    const uint64_t explicit_strides[] = {kSourceStride, 64ULL * 288ULL, 288ULL, 288ULL, 1ULL};
    const auto strided = make_tensor_strided(
        reinterpret_cast<void *>(0x10000), shapes, explicit_strides, 5, DataType::UINT8, AddressSpace::DEVICE
    );
    EXPECT_TRUE(strided.is_contiguous());
    EXPECT_EQ(strided.strides[0], kSourceStride);
    EXPECT_EQ(strided.buffer.size, 5ULL * kSourceStride);
}

TEST(ChipTensorContiguity, StridedFactoryRejectsOverflowingExtentAndByteSize) {
    const uint32_t mul_shapes[] = {3};
    const uint64_t mul_strides[] = {1ULL << 63};
    EXPECT_THROW(
        make_tensor_strided(reinterpret_cast<void *>(0x1000), mul_shapes, mul_strides, 1, DataType::UINT8),
        std::runtime_error
    );

    const uint32_t sum_shapes[] = {2, 2};
    const uint64_t sum_strides[] = {1ULL << 63, 1ULL << 63};
    EXPECT_THROW(
        make_tensor_strided(reinterpret_cast<void *>(0x1000), sum_shapes, sum_strides, 2, DataType::UINT8),
        std::runtime_error
    );

    const uint32_t byte_shapes[] = {2};
    const uint64_t byte_strides[] = {1ULL << 62};
    EXPECT_THROW(
        make_tensor_strided(reinterpret_cast<void *>(0x1000), byte_shapes, byte_strides, 1, DataType::FLOAT32),
        std::runtime_error
    );
}

}  // namespace
