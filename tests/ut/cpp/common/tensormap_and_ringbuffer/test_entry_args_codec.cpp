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

#include <cstring>
#include <limits>
#include <vector>

#include "tensormap_and_ringbuffer/entry_args.h"
#include "tensormap_and_ringbuffer/entry_args_codec.h"

namespace {
using namespace simpler::tmr;

class EntryArgsCodec : public ::testing::Test {
protected:
    void SetUp() override {
        ChipTensor tensor{};
        tensor.buffer = {0x10000, 256};
        tensor.dtype = DataType::FLOAT32;
        tensor.address_space = AddressSpace::DEVICE;
        tensor.ndims = 1;
        tensor.shapes[0] = 8;
        tensor.strides[0] = 2;
        tensor.start_offset = 3;
        args.add_tensor(Tensor::from_boundary(tensor));
        args.add_scalar(73);
        packet.resize(sizeof(ChipTensor) + sizeof(uint64_t));
        std::memcpy(packet.data(), &tensor, sizeof(tensor));
        const uint64_t scalar = 73;
        std::memcpy(packet.data() + sizeof(tensor), &scalar, sizeof(scalar));
    }

    bool consume(const EntryCallableIdentity &id) {
        return consume_entry_payload(packet.data(), packet.size(), id, &output);
    }

    EntryArgsStorage args{};
    EntryArgsStorage output{};
    EntryCallableIdentity identity{3, 7, 1, 1};
    std::vector<unsigned char> packet;
};

TEST_F(EntryArgsCodec, SnapshotRetainsAddressScalarAndStridedView) {
    args.tensors_[0].buffer.addr = 0x30000;
    args.scalars_[0] = 91;
    ASSERT_TRUE(consume(identity));
    EXPECT_EQ(output.tensor(0).buffer.addr, 0x10000U);
    EXPECT_EQ(output.tensor(0).start_offset, 3U);
    EXPECT_EQ(output.tensor(0).strides[0], 2U);
    EXPECT_EQ(output.scalar(0), 73U);
    EXPECT_EQ(packet.size(), sizeof(ChipTensor) + sizeof(uint64_t));
}

TEST_F(EntryArgsCodec, InvalidPayloadSizeOrCountsDoNotChangePreviouslyAdmittedStorage) {
    ASSERT_TRUE(consume(identity));
    EXPECT_FALSE(consume_entry_payload(packet.data(), packet.size() - 1, identity, &output));
    auto wrong = identity;
    ++wrong.scalar_count;
    EXPECT_FALSE(consume(wrong));
    wrong = identity;
    wrong.generation = 0;
    EXPECT_FALSE(consume(wrong));
    EXPECT_EQ(output.scalar(0), 73U);
    EXPECT_EQ(output.tensor(0).buffer.addr, 0x10000U);
}

TEST_F(EntryArgsCodec, InvalidTensorIsRejectedBeforeOutputChanges) {
    ASSERT_TRUE(consume(identity));
    ChipTensor tensor{};
    const size_t offset = 0;
    std::memcpy(&tensor, packet.data() + offset, sizeof(tensor));
    tensor.buffer.size = 4;
    std::memcpy(packet.data() + offset, &tensor, sizeof(tensor));
    EXPECT_FALSE(consume(identity));
    EXPECT_EQ(output.scalar(0), 73U);
    EXPECT_EQ(output.tensor(0).buffer.size, 256U);
}

TEST_F(EntryArgsCodec, NormalizerRejectsHostTensorWithoutChangingDestination) {
    auto tensor = args.tensor(0).to_boundary();
    ChipTensor normalized{};
    ASSERT_TRUE(normalize_entry_tensor(tensor, &normalized));
    const auto before = normalized;
    tensor.address_space = AddressSpace::HOST;
    EXPECT_FALSE(normalize_entry_tensor(tensor, &normalized));
    EXPECT_EQ(std::memcmp(&normalized, &before, sizeof(normalized)), 0);
}

TEST_F(EntryArgsCodec, EmptyTensorNeedsNoBackingAndCountlessInvocationIsValid) {
    args.tensors_[0].shapes[0] = 0;
    args.tensors_[0].strides[0] = 0;
    args.tensors_[0].buffer = {};
    const auto empty = args.tensor(0).to_boundary();
    std::memcpy(packet.data(), &empty, sizeof(empty));
    ASSERT_TRUE(consume(identity));
    EXPECT_EQ(output.tensor(0).shapes[0], 0U);
    args.clear();
    identity.tensor_count = identity.scalar_count = 0;
    packet.resize(entry_payload_bytes(0, 0));
    ASSERT_TRUE(consume(identity));
    EXPECT_EQ(output.tensor_count(), 0);
    EXPECT_EQ(output.scalar_count(), 0);
}

TEST_F(EntryArgsCodec, AddressAndGeometryOverflowAreRejected) {
    auto tensor = args.tensor(0).to_boundary();
    ChipTensor normalized{};
    tensor.buffer.addr = std::numeric_limits<uint64_t>::max() - 4;
    EXPECT_FALSE(normalize_entry_tensor(tensor, &normalized));
    tensor.buffer.addr = 0x10000;
    tensor.start_offset = std::numeric_limits<uint64_t>::max();
    EXPECT_FALSE(normalize_entry_tensor(tensor, &normalized));
    tensor.start_offset = 0;
    tensor.ndims = MAX_TENSOR_DIMS + 1;
    EXPECT_FALSE(normalize_entry_tensor(tensor, &normalized));
}

}  // namespace
