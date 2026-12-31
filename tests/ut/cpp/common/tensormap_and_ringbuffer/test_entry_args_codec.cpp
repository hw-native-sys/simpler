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
#include <stdexcept>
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

TEST_F(EntryArgsCodec, SinglePassRejectionLeavesEmptyOutputZeroed) {
    ChipTensor t0{};
    t0.buffer = {0x10000, 256};
    t0.dtype = DataType::FLOAT32;
    t0.address_space = AddressSpace::DEVICE;
    t0.ndims = 1;
    t0.shapes[0] = 8;
    t0.strides[0] = 2;
    t0.start_offset = 3;

    ChipTensor t1 = t0;
    t1.buffer.size = 4;

    const Tensor zero_tensor{};

    // Rejection on tensor 0 leaves fresh empty storage untouched.
    {
        std::vector<unsigned char> fail0_packet(entry_payload_bytes(2, 1));
        std::memcpy(fail0_packet.data(), &t1, sizeof(t1));
        std::memcpy(fail0_packet.data() + sizeof(t1), &t0, sizeof(t0));
        const uint64_t scalar = 73;
        std::memcpy(fail0_packet.data() + 2 * sizeof(ChipTensor), &scalar, sizeof(scalar));

        EntryArgsStorage fresh{};
        const EntryCallableIdentity two_id{3, 7, 2, 1};
        EXPECT_FALSE(consume_entry_payload(fail0_packet.data(), fail0_packet.size(), two_id, &fresh));
        EXPECT_EQ(fresh.tensor_count(), 0);
        EXPECT_EQ(fresh.scalar_count(), 0);
        EXPECT_EQ(std::memcmp(&fresh.tensors_[0], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(std::memcmp(&fresh.tensors_[1], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(fresh.scalars_[0], 0U);
    }

    // Rejection on tensor 1 after valid tensor 0 rolls back tensor 0 and leaves counts at zero.
    {
        std::vector<unsigned char> two_packet(entry_payload_bytes(2, 1));
        std::memcpy(two_packet.data(), &t0, sizeof(t0));
        std::memcpy(two_packet.data() + sizeof(t0), &t1, sizeof(t1));
        const uint64_t scalar = 73;
        std::memcpy(two_packet.data() + 2 * sizeof(ChipTensor), &scalar, sizeof(scalar));

        EntryArgsStorage fresh{};
        const EntryCallableIdentity two_id{3, 7, 2, 1};
        EXPECT_FALSE(consume_entry_payload(two_packet.data(), two_packet.size(), two_id, &fresh));
        EXPECT_EQ(fresh.tensor_count(), 0);
        EXPECT_EQ(fresh.scalar_count(), 0);
        EXPECT_EQ(std::memcmp(&fresh.tensors_[0], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(std::memcmp(&fresh.tensors_[1], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(fresh.scalars_[0], 0U);

        // Cleared-after-prior-admission storage also takes single-pass and rolls back tensor 0.
        ASSERT_TRUE(consume(identity));
        output.clear();
        const uint64_t prior_scalar = output.scalars_[0];
        EXPECT_FALSE(consume_entry_payload(two_packet.data(), two_packet.size(), two_id, &output));
        EXPECT_EQ(output.tensor_count(), 0);
        EXPECT_EQ(output.scalar_count(), 0);
        EXPECT_EQ(std::memcmp(&output.tensors_[0], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(output.scalars_[0], prior_scalar);
    }

    // Rejection on tensor 2 after two distinct valid tensors rolls back both slots 0 and 1.
    {
        ChipTensor t_distinct{};
        t_distinct.buffer = {0x40000, 1024};
        t_distinct.dtype = DataType::FLOAT16;
        t_distinct.address_space = AddressSpace::DEVICE;
        t_distinct.ndims = 2;
        t_distinct.shapes[0] = 2;
        t_distinct.shapes[1] = 4;
        t_distinct.strides[0] = 8;
        t_distinct.strides[1] = 2;

        std::vector<unsigned char> three_packet(entry_payload_bytes(3, 1));
        std::memcpy(three_packet.data(), &t0, sizeof(t0));
        std::memcpy(three_packet.data() + sizeof(ChipTensor), &t_distinct, sizeof(t_distinct));
        std::memcpy(three_packet.data() + 2 * sizeof(ChipTensor), &t1, sizeof(t1));
        const uint64_t scalar = 73;
        std::memcpy(three_packet.data() + 3 * sizeof(ChipTensor), &scalar, sizeof(scalar));

        EntryArgsStorage fresh3{};
        const EntryCallableIdentity three_id{3, 7, 3, 1};
        EXPECT_FALSE(consume_entry_payload(three_packet.data(), three_packet.size(), three_id, &fresh3));
        EXPECT_EQ(fresh3.tensor_count(), 0);
        EXPECT_EQ(fresh3.scalar_count(), 0);
        EXPECT_EQ(std::memcmp(&fresh3.tensors_[0], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(std::memcmp(&fresh3.tensors_[1], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(fresh3.scalars_[0], 0U);
    }
}

TEST_F(EntryArgsCodec, RejectionOnSecondTensorPreservesPreviouslyAdmittedStorage) {
    ChipTensor t0{};
    t0.buffer = {0x20000, 512};
    t0.dtype = DataType::FLOAT32;
    t0.address_space = AddressSpace::DEVICE;
    t0.ndims = 1;
    t0.shapes[0] = 4;
    t0.strides[0] = 1;

    ChipTensor t1 = t0;
    t1.address_space = AddressSpace::HOST;

    std::vector<unsigned char> two_packet(entry_payload_bytes(2, 1));
    std::memcpy(two_packet.data(), &t0, sizeof(t0));
    std::memcpy(two_packet.data() + sizeof(t0), &t1, sizeof(t1));
    const uint64_t scalar = 99;
    std::memcpy(two_packet.data() + 2 * sizeof(ChipTensor), &scalar, sizeof(scalar));
    const EntryCallableIdentity two_id{3, 7, 2, 1};

    // Previously admitted tensor + scalar storage stays byte-identical on failure.
    ASSERT_TRUE(consume(identity));
    std::vector<unsigned char> before(sizeof(output));
    std::memcpy(before.data(), &output, sizeof(output));
    EXPECT_FALSE(consume_entry_payload(two_packet.data(), two_packet.size(), two_id, &output));
    EXPECT_EQ(std::memcmp(&output, before.data(), sizeof(output)), 0);

    // Scalar-only storage (tensor_count_ == 0, scalar_count_ == 1) with stale slot 0 preserves all bytes.
    EntryArgsStorage scalar_only{};
    ASSERT_TRUE(consume_entry_payload(packet.data(), packet.size(), identity, &scalar_only));
    scalar_only.clear();
    const uint64_t initial_scalar = 42;
    const EntryCallableIdentity scalar_id{3, 7, 0, 1};
    ASSERT_TRUE(consume_entry_payload(&initial_scalar, sizeof(initial_scalar), scalar_id, &scalar_only));
    std::vector<unsigned char> scalar_before(sizeof(scalar_only));
    std::memcpy(scalar_before.data(), &scalar_only, sizeof(scalar_only));
    EXPECT_FALSE(consume_entry_payload(two_packet.data(), two_packet.size(), two_id, &scalar_only));
    EXPECT_EQ(std::memcmp(&scalar_only, scalar_before.data(), sizeof(scalar_only)), 0);
}

TEST_F(EntryArgsCodec, OverflowAndUnalignedBufferSizeBoundaries) {
    const EntryCallableIdentity one_id{3, 7, 1, 0};
    const Tensor zero_tensor{};
    ASSERT_TRUE(consume(identity));
    const EntryArgsStorage admitted = output;
    std::vector<unsigned char> admitted_bytes(sizeof(admitted));
    std::memcpy(admitted_bytes.data(), &admitted, sizeof(admitted));

    auto check_boundary = [&](const ChipTensor &raw, bool expected_valid) {
        ChipTensor normalized{};
        EXPECT_EQ(normalize_entry_tensor(raw, &normalized), expected_valid);

        EntryArgsStorage fresh{};
        EXPECT_EQ(consume_entry_payload(&raw, sizeof(raw), one_id, &fresh), expected_valid);
        if (!expected_valid) {
            EXPECT_EQ(fresh.tensor_count(), 0);
            EXPECT_EQ(fresh.scalar_count(), 0);
            EXPECT_EQ(std::memcmp(&fresh.tensors_[0], &zero_tensor, sizeof(Tensor)), 0);
        }

        EntryArgsStorage pre = admitted;
        EXPECT_EQ(consume_entry_payload(&raw, sizeof(raw), one_id, &pre), expected_valid);
        if (!expected_valid) EXPECT_EQ(std::memcmp(&pre, admitted_bytes.data(), sizeof(pre)), 0);
    };

    // elements uint64 overflow: 2^22 * 2^22 * 2^20 = 2^64.
    ChipTensor elems_overflow{};
    elems_overflow.buffer = {0x10000, 1ULL << 40};
    elems_overflow.dtype = DataType::INT8;
    elems_overflow.address_space = AddressSpace::DEVICE;
    elems_overflow.ndims = 3;
    elems_overflow.shapes[0] = 1U << 22;
    elems_overflow.shapes[1] = 1U << 22;
    elems_overflow.shapes[2] = 1U << 20;
    elems_overflow.strides[0] = 1;
    elems_overflow.strides[1] = 1;
    elems_overflow.strides[2] = 1;
    check_boundary(elems_overflow, false);

    // extent uint64 overflow while elements and each per-dim term fit in uint64.
    // buffer.size fits any wrapped 64-bit value so rejection depends on the overflow guard.
    ChipTensor extent_overflow{};
    extent_overflow.buffer = {1, std::numeric_limits<uint64_t>::max() - 1};
    extent_overflow.dtype = DataType::INT8;
    extent_overflow.address_space = AddressSpace::DEVICE;
    extent_overflow.ndims = 2;
    extent_overflow.shapes[0] = std::numeric_limits<uint32_t>::max();
    extent_overflow.shapes[1] = std::numeric_limits<uint32_t>::max();
    extent_overflow.strides[0] = std::numeric_limits<uint32_t>::max();
    extent_overflow.strides[1] = std::numeric_limits<uint32_t>::max();
    check_boundary(extent_overflow, false);

    // elements fits in uint64, but elements * element_bytes overflows uint64.
    ChipTensor total_bytes_overflow{};
    total_bytes_overflow.buffer = {0x10000, 1ULL << 40};
    total_bytes_overflow.dtype = DataType::FLOAT32;
    total_bytes_overflow.address_space = AddressSpace::DEVICE;
    total_bytes_overflow.ndims = 2;
    total_bytes_overflow.shapes[0] = std::numeric_limits<uint32_t>::max();
    total_bytes_overflow.shapes[1] = std::numeric_limits<uint32_t>::max();
    total_bytes_overflow.strides[0] = 1;
    total_bytes_overflow.strides[1] = 1;
    check_boundary(total_bytes_overflow, false);

    // start_offset + extent overflows uint64.
    ChipTensor start_extent_overflow{};
    start_extent_overflow.buffer = {0x10000, 1ULL << 40};
    start_extent_overflow.dtype = DataType::INT8;
    start_extent_overflow.address_space = AddressSpace::DEVICE;
    start_extent_overflow.ndims = 1;
    start_extent_overflow.shapes[0] = 4;
    start_extent_overflow.strides[0] = 1;
    start_extent_overflow.start_offset = std::numeric_limits<uint64_t>::max() - 3;
    check_boundary(start_extent_overflow, false);

    // (start_offset + extent) * element_bytes overflows uint64, and exact-fit boundary passes.
    ChipTensor req_bytes_overflow{};
    req_bytes_overflow.buffer = {1, std::numeric_limits<uint64_t>::max() - 3};
    req_bytes_overflow.dtype = DataType::FLOAT32;
    req_bytes_overflow.address_space = AddressSpace::DEVICE;
    req_bytes_overflow.ndims = 1;
    req_bytes_overflow.shapes[0] = 1;
    req_bytes_overflow.strides[0] = 1;
    req_bytes_overflow.start_offset = std::numeric_limits<uint64_t>::max() / 4;
    check_boundary(req_bytes_overflow, false);
    req_bytes_overflow.start_offset = std::numeric_limits<uint64_t>::max() / 4 - 1;
    check_boundary(req_bytes_overflow, true);
    req_bytes_overflow.buffer.size = std::numeric_limits<uint64_t>::max() - 4;
    check_boundary(req_bytes_overflow, false);

    // Non-multiple buffer.size (7 bytes for FLOAT32): 1 elem (4B) passes, 2 elems (8B) fails.
    ChipTensor unaligned_size{};
    unaligned_size.buffer = {0x10000, 7};
    unaligned_size.dtype = DataType::FLOAT32;
    unaligned_size.address_space = AddressSpace::DEVICE;
    unaligned_size.ndims = 1;
    unaligned_size.shapes[0] = 1;
    unaligned_size.strides[0] = 1;
    check_boundary(unaligned_size, true);
    unaligned_size.shapes[0] = 2;
    check_boundary(unaligned_size, false);

    // buffer.addr + buffer.size exact UINT64_MAX passes; +1 overflows and fails.
    ChipTensor addr_limit{};
    addr_limit.buffer = {std::numeric_limits<uint64_t>::max() - 15, 15};
    addr_limit.dtype = DataType::INT8;
    addr_limit.address_space = AddressSpace::DEVICE;
    addr_limit.ndims = 1;
    addr_limit.shapes[0] = 4;
    addr_limit.strides[0] = 1;
    check_boundary(addr_limit, true);
    addr_limit.buffer.size = 16;
    check_boundary(addr_limit, false);

    // buffer.size == UINT64_MAX with addr == 1 rejects non-empty tensor, but empty bypasses.
    ChipTensor max_size_buf{};
    max_size_buf.buffer = {1, std::numeric_limits<uint64_t>::max()};
    max_size_buf.dtype = DataType::INT8;
    max_size_buf.address_space = AddressSpace::DEVICE;
    max_size_buf.ndims = 1;
    max_size_buf.shapes[0] = 1;
    max_size_buf.strides[0] = 1;
    check_boundary(max_size_buf, false);
    max_size_buf.shapes[0] = 0;
    check_boundary(max_size_buf, true);

    // Invalid metadata & non-empty zero-backing / zero-stride rejections.
    ChipTensor invalid{};
    invalid.buffer = {0x10000, 256};
    invalid.dtype = DataType::FLOAT32;
    invalid.address_space = AddressSpace::DEVICE;
    invalid.ndims = 1;
    invalid.shapes[0] = 4;
    invalid.strides[0] = 1;

    ChipTensor zero_ndims = invalid;
    zero_ndims.ndims = 0;
    check_boundary(zero_ndims, false);

    ChipTensor bad_dtype = invalid;
    bad_dtype.dtype = DataType::DATA_TYPE_NUM;
    check_boundary(bad_dtype, false);

    ChipTensor zero_addr = invalid;
    zero_addr.buffer.addr = 0;
    check_boundary(zero_addr, false);

    ChipTensor zero_size = invalid;
    zero_size.buffer.size = 0;
    check_boundary(zero_size, false);

    ChipTensor zero_stride = invalid;
    zero_stride.strides[0] = 0;
    check_boundary(zero_stride, false);
}

TEST_F(EntryArgsCodec, TrailingDirtyShapesAndStridesAreZeroed) {
    ChipTensor dirty{};
    dirty.buffer = {0x10000, 256};
    dirty.dtype = DataType::FLOAT32;
    dirty.address_space = AddressSpace::DEVICE;
    dirty.ndims = 2;
    dirty.shapes[0] = 2;
    dirty.shapes[1] = 3;
    dirty.shapes[2] = 99;
    dirty.shapes[3] = 88;
    dirty.shapes[4] = 77;
    dirty.strides[0] = 3;
    dirty.strides[1] = 1;
    dirty.strides[2] = 55;
    dirty.strides[3] = 44;
    dirty.strides[4] = 33;

    ChipTensor normalized{};
    ASSERT_TRUE(normalize_entry_tensor(dirty, &normalized));
    for (uint32_t i = 2; i < MAX_TENSOR_DIMS; ++i) {
        EXPECT_EQ(normalized.shapes[i], 0U);
        EXPECT_EQ(normalized.strides[i], 0U);
    }

    const EntryCallableIdentity one_id{3, 7, 1, 0};
    std::vector<unsigned char> one_packet(entry_payload_bytes(1, 0));
    std::memcpy(one_packet.data(), &dirty, sizeof(dirty));
    EntryArgsStorage clean_out{};
    ASSERT_TRUE(consume_entry_payload(one_packet.data(), one_packet.size(), one_id, &clean_out));
    for (uint32_t i = 2; i < MAX_TENSOR_DIMS; ++i) {
        EXPECT_EQ(clean_out.tensor(0).shapes[i], 0U);
        EXPECT_EQ(clean_out.tensor(0).strides[i], 0U);
    }

    // Two-pass overwrite of pre-populated dirty slots also zeroes trailing shapes and strides.
    EntryArgsStorage pre_out{};
    pre_out.tensor_count_ = 1;
    std::memset(&pre_out.tensors_[0], 0x5A, sizeof(Tensor));
    ASSERT_TRUE(consume_entry_payload(one_packet.data(), one_packet.size(), one_id, &pre_out));
    for (uint32_t i = 2; i < MAX_TENSOR_DIMS; ++i) {
        EXPECT_EQ(pre_out.tensor(0).shapes[i], 0U);
        EXPECT_EQ(pre_out.tensor(0).strides[i], 0U);
    }
}

TEST_F(EntryArgsCodec, SingletonStridesPreserveReshapeEligibility) {
    ChipTensor input{};
    input.buffer = {0x10000, 64};
    input.dtype = DataType::UINT8;
    input.address_space = AddressSpace::DEVICE;
    input.ndims = 2;
    input.shapes[0] = 64;
    input.shapes[1] = 1;
    input.strides[0] = 1;
    input.strides[1] = 64;

    const EntryCallableIdentity one_id{3, 7, 1, 0};
    const uint32_t flat[] = {64};
    for (bool populated : {false, true}) {
        SCOPED_TRACE(populated);
        EntryArgsStorage storage{};
        if (populated) storage.add_tensor(args.tensor(0));
        ASSERT_TRUE(consume_entry_payload(&input, sizeof(input), one_id, &storage));
        const Tensor &dense = storage.tensor(0);
        EXPECT_EQ(dense.strides[1], 64U);
        EXPECT_EQ(dense.extent_elem_cache, 64U);
        EXPECT_TRUE(dense.is_contiguous);
        EXPECT_EQ(dense.reshape(flat, 1).buffer.addr, input.buffer.addr);

        ChipTensor gapped = input;
        gapped.buffer.size = 127;
        gapped.strides[0] = 2;
        if (!populated) storage.clear();
        ASSERT_TRUE(consume_entry_payload(&gapped, sizeof(gapped), one_id, &storage));
        EXPECT_EQ(storage.tensor(0).extent_elem_cache, 127U);
        EXPECT_FALSE(storage.tensor(0).is_contiguous);
        EXPECT_THROW(storage.tensor(0).reshape(flat, 1), std::runtime_error);

        ChipTensor zero_stride = input;
        zero_stride.strides[1] = 0;
        if (!populated) storage.clear();
        EXPECT_FALSE(consume_entry_payload(&zero_stride, sizeof(zero_stride), one_id, &storage));
        EXPECT_EQ(storage.tensor_count(), populated ? 1 : 0);
    }
}

TEST_F(EntryArgsCodec, DirectDecodeMatchesFromBoundarySemantics) {
    auto verify_parity = [](const ChipTensor &raw) {
        ChipTensor normalized{};
        ASSERT_TRUE(normalize_entry_tensor(raw, &normalized));
        const Tensor expected = Tensor::from_boundary(normalized);

        const EntryCallableIdentity one_id{3, 7, 1, 0};
        std::vector<unsigned char> one_packet(entry_payload_bytes(1, 0));
        std::memcpy(one_packet.data(), &raw, sizeof(raw));

        auto check_tensor = [&expected](const Tensor &actual) {
            EXPECT_EQ(actual.extent_elem_cache, expected.extent_elem_cache);
            EXPECT_EQ(actual.is_contiguous, expected.is_contiguous);
            EXPECT_EQ(actual.owner_task_id, expected.owner_task_id);
            EXPECT_EQ(actual.version, expected.version);
            EXPECT_EQ(actual.manual_dep, expected.manual_dep);
            EXPECT_EQ(std::memcmp(&actual, &expected, offsetof(Tensor, _pad_cl2)), 0);
        };

        // Single-pass path (clean initial storage).
        EntryArgsStorage single_out{};
        ASSERT_TRUE(consume_entry_payload(one_packet.data(), one_packet.size(), one_id, &single_out));
        check_tensor(single_out.tensor(0));

        // Two-pass path (pre-populated storage overwrite, with poisoned fields & reserved _pad_cl2).
        EntryArgsStorage pre_out{};
        pre_out.tensor_count_ = 1;
        pre_out.scalar_count_ = 1;
        std::memset(&pre_out.tensors_[0], 0xA5, sizeof(Tensor));
        ASSERT_TRUE(consume_entry_payload(one_packet.data(), one_packet.size(), one_id, &pre_out));
        check_tensor(pre_out.tensor(0));
    };

    // Contiguous 3D with dirty tail.
    ChipTensor contig_3d{};
    contig_3d.buffer = {0x10000, 1024};
    contig_3d.dtype = DataType::FLOAT32;
    contig_3d.address_space = AddressSpace::DEVICE;
    contig_3d.ndims = 3;
    contig_3d.shapes[0] = 2;
    contig_3d.shapes[1] = 3;
    contig_3d.shapes[2] = 4;
    contig_3d.shapes[3] = 77;
    contig_3d.strides[0] = 12;
    contig_3d.strides[1] = 4;
    contig_3d.strides[2] = 1;
    contig_3d.strides[3] = 66;
    verify_parity(contig_3d);

    // Strided non-contiguous 2D with non-zero start_offset.
    ChipTensor strided_2d{};
    strided_2d.buffer = {0x20000, 1024};
    strided_2d.dtype = DataType::FLOAT16;
    strided_2d.address_space = AddressSpace::DEVICE;
    strided_2d.start_offset = 5;
    strided_2d.ndims = 2;
    strided_2d.shapes[0] = 3;
    strided_2d.shapes[1] = 4;
    strided_2d.strides[0] = 10;
    strided_2d.strides[1] = 2;
    verify_parity(strided_2d);

    // 1-element tensor.
    ChipTensor one_elem{};
    one_elem.buffer = {0x30000, 4};
    one_elem.dtype = DataType::FLOAT32;
    one_elem.address_space = AddressSpace::DEVICE;
    one_elem.ndims = 1;
    one_elem.shapes[0] = 1;
    one_elem.strides[0] = 1;
    verify_parity(one_elem);

    // Empty 1D tensor with zero stride.
    ChipTensor empty_1d{};
    empty_1d.dtype = DataType::FLOAT32;
    empty_1d.address_space = AddressSpace::DEVICE;
    empty_1d.ndims = 1;
    empty_1d.shapes[0] = 0;
    empty_1d.strides[0] = 0;
    verify_parity(empty_1d);

    // Empty 1D contiguous tensor (stride == 1).
    ChipTensor empty_1d_contig{};
    empty_1d_contig.dtype = DataType::FLOAT32;
    empty_1d_contig.address_space = AddressSpace::DEVICE;
    empty_1d_contig.ndims = 1;
    empty_1d_contig.shapes[0] = 0;
    empty_1d_contig.strides[0] = 1;
    verify_parity(empty_1d_contig);

    // Empty 2D tensor with non-zero inner shape.
    ChipTensor empty_2d{};
    empty_2d.dtype = DataType::FLOAT32;
    empty_2d.address_space = AddressSpace::DEVICE;
    empty_2d.ndims = 2;
    empty_2d.shapes[0] = 0;
    empty_2d.shapes[1] = 4;
    empty_2d.strides[0] = 4;
    empty_2d.strides[1] = 1;
    verify_parity(empty_2d);

    // Empty 2D tensor with leading zero stride.
    ChipTensor empty_2d_zero_stride{};
    empty_2d_zero_stride.dtype = DataType::FLOAT32;
    empty_2d_zero_stride.address_space = AddressSpace::DEVICE;
    empty_2d_zero_stride.ndims = 2;
    empty_2d_zero_stride.shapes[0] = 4;
    empty_2d_zero_stride.shapes[1] = 0;
    empty_2d_zero_stride.strides[0] = 0;
    empty_2d_zero_stride.strides[1] = 1;
    verify_parity(empty_2d_zero_stride);

    // Empty 3D tensor with non-zero outer and inner shapes.
    ChipTensor empty_3d{};
    empty_3d.dtype = DataType::FLOAT32;
    empty_3d.address_space = AddressSpace::DEVICE;
    empty_3d.ndims = 3;
    empty_3d.shapes[0] = 5;
    empty_3d.shapes[1] = 0;
    empty_3d.shapes[2] = 3;
    empty_3d.strides[0] = 10;
    empty_3d.strides[1] = 3;
    empty_3d.strides[2] = 1;
    verify_parity(empty_3d);

    // Multi-tensor non-empty fallback preserves per-slot extent indexing across tensors.
    {
        ChipTensor norm0{};
        ChipTensor norm1{};
        ASSERT_TRUE(normalize_entry_tensor(contig_3d, &norm0));
        ASSERT_TRUE(normalize_entry_tensor(strided_2d, &norm1));
        const Tensor expected0 = Tensor::from_boundary(norm0);
        const Tensor expected1 = Tensor::from_boundary(norm1);
        ASSERT_NE(expected0.extent_elem_cache, expected1.extent_elem_cache);

        std::vector<unsigned char> two_packet(entry_payload_bytes(2, 1));
        std::memcpy(two_packet.data(), &contig_3d, sizeof(contig_3d));
        std::memcpy(two_packet.data() + sizeof(ChipTensor), &strided_2d, sizeof(strided_2d));
        const uint64_t scalar = 17;
        std::memcpy(two_packet.data() + 2 * sizeof(ChipTensor), &scalar, sizeof(scalar));

        EntryArgsStorage two_out{};
        two_out.tensor_count_ = 2;
        two_out.scalar_count_ = 1;
        std::memset(&two_out.tensors_[0], 0xA5, sizeof(Tensor));
        std::memset(&two_out.tensors_[1], 0xA5, sizeof(Tensor));
        const EntryCallableIdentity two_id{3, 7, 2, 1};
        ASSERT_TRUE(consume_entry_payload(two_packet.data(), two_packet.size(), two_id, &two_out));
        EXPECT_EQ(two_out.tensor(0).extent_elem_cache, expected0.extent_elem_cache);
        EXPECT_EQ(two_out.tensor(1).extent_elem_cache, expected1.extent_elem_cache);
        EXPECT_EQ(std::memcmp(&two_out.tensor(0), &expected0, offsetof(Tensor, _pad_cl2)), 0);
        EXPECT_EQ(std::memcmp(&two_out.tensor(1), &expected1, offsetof(Tensor, _pad_cl2)), 0);
        EXPECT_EQ(two_out.scalar(0), 17U);
    }
}

TEST_F(EntryArgsCodec, ElementSizeSwitchMatchesAllRawDataTypeBytes) {
    static_assert(static_cast<int>(DataType::DATA_TYPE_NUM) == 16);
    for (int raw = 0; raw < 256; ++raw) {
        const auto dtype = static_cast<DataType>(static_cast<uint8_t>(raw));
        uint64_t expected = 0;
        switch (dtype) {
        case DataType::FLOAT32:
        case DataType::INT32:
        case DataType::UINT32:
            expected = 4;
            break;
        case DataType::FLOAT16:
        case DataType::INT16:
        case DataType::BFLOAT16:
        case DataType::UINT16:
            expected = 2;
            break;
        case DataType::INT8:
        case DataType::UINT8:
        case DataType::BOOL:
        case DataType::FP8E4M3FN:
        case DataType::FP8E8M0:
        case DataType::FP4E2M1:
        case DataType::FP8E5M2:
            expected = 1;
            break;
        case DataType::INT64:
        case DataType::UINT64:
            expected = 8;
            break;
        default:
            expected = 0;
            break;
        }
        EXPECT_EQ(get_element_size(dtype), expected) << "raw=" << raw;
    }
}

TEST_F(EntryArgsCodec, EmptyOuterDimPrecedesInnerZeroStrideAndOverflow) {
    auto check_case = [&](const ChipTensor &raw) {
        ChipTensor norm{};
        ASSERT_TRUE(normalize_entry_tensor(raw, &norm));
        const Tensor expected = Tensor::from_boundary(norm);
        const EntryCallableIdentity one_id{3, 7, 1, 0};
        for (bool populated : {false, true}) {
            SCOPED_TRACE(populated);
            EntryArgsStorage storage{};
            if (populated) storage.add_tensor(args.tensor(0));
            ASSERT_TRUE(consume_entry_payload(&raw, sizeof(raw), one_id, &storage));
            EXPECT_EQ(std::memcmp(&storage.tensor(0), &expected, offsetof(Tensor, _pad_cl2)), 0);
        }
    };

    // Inner stride==0 would trigger before outer shape==0 during reverse validation.
    ChipTensor empty_with_inner_zero_stride{};
    empty_with_inner_zero_stride.dtype = DataType::FLOAT32;
    empty_with_inner_zero_stride.address_space = AddressSpace::DEVICE;
    empty_with_inner_zero_stride.ndims = 2;
    empty_with_inner_zero_stride.shapes[0] = 0;
    empty_with_inner_zero_stride.shapes[1] = 2;
    empty_with_inner_zero_stride.strides[0] = 1;
    empty_with_inner_zero_stride.strides[1] = 0;
    check_case(empty_with_inner_zero_stride);

    // Inner elements overflow would trigger before outer shape==0 during reverse validation.
    ChipTensor empty_with_elements_overflow{};
    empty_with_elements_overflow.dtype = DataType::INT8;
    empty_with_elements_overflow.address_space = AddressSpace::DEVICE;
    empty_with_elements_overflow.ndims = 4;
    empty_with_elements_overflow.shapes[0] = 0;
    empty_with_elements_overflow.shapes[1] = 1U << 22;
    empty_with_elements_overflow.shapes[2] = 1U << 22;
    empty_with_elements_overflow.shapes[3] = 1U << 20;
    empty_with_elements_overflow.strides[0] = 1;
    empty_with_elements_overflow.strides[1] = 1;
    empty_with_elements_overflow.strides[2] = 1;
    empty_with_elements_overflow.strides[3] = 1;
    check_case(empty_with_elements_overflow);

    // Inner extent overflow would trigger before outer shape==0 during reverse validation.
    ChipTensor empty_with_extent_overflow{};
    empty_with_extent_overflow.dtype = DataType::INT8;
    empty_with_extent_overflow.address_space = AddressSpace::DEVICE;
    empty_with_extent_overflow.ndims = 3;
    empty_with_extent_overflow.shapes[0] = 0;
    empty_with_extent_overflow.shapes[1] = std::numeric_limits<uint32_t>::max();
    empty_with_extent_overflow.shapes[2] = std::numeric_limits<uint32_t>::max();
    empty_with_extent_overflow.strides[0] = 1;
    empty_with_extent_overflow.strides[1] = std::numeric_limits<uint32_t>::max();
    empty_with_extent_overflow.strides[2] = std::numeric_limits<uint32_t>::max();
    check_case(empty_with_extent_overflow);

    // Non-empty counterparts must be rejected on the empty-output single-pass path as well.
    ChipTensor nonempty_zero_stride = empty_with_inner_zero_stride;
    nonempty_zero_stride.shapes[0] = 1;
    nonempty_zero_stride.buffer = {0x10000, 256};
    ChipTensor nonempty_elements_overflow = empty_with_elements_overflow;
    nonempty_elements_overflow.shapes[0] = 1;
    nonempty_elements_overflow.buffer = {0x10000, 1ULL << 40};
    ChipTensor nonempty_extent_overflow = empty_with_extent_overflow;
    nonempty_extent_overflow.shapes[0] = 1;
    nonempty_extent_overflow.buffer = {1, std::numeric_limits<uint64_t>::max() - 1};
    const EntryCallableIdentity one_id{3, 7, 1, 0};
    const Tensor zero_tensor{};
    for (const ChipTensor &bad : {nonempty_zero_stride, nonempty_elements_overflow, nonempty_extent_overflow}) {
        EntryArgsStorage fresh{};
        EXPECT_FALSE(consume_entry_payload(&bad, sizeof(bad), one_id, &fresh));
        EXPECT_EQ(fresh.tensor_count(), 0);
        EXPECT_EQ(std::memcmp(&fresh.tensors_[0], &zero_tensor, sizeof(Tensor)), 0);
    }
}

TEST_F(EntryArgsCodec, UnalignedPayloadMultiDimContiguityAndRollback) {
    ChipTensor t0{};
    t0.buffer = {0x10000, 1024};
    t0.dtype = DataType::FLOAT16;
    t0.address_space = AddressSpace::DEVICE;
    t0.ndims = 3;
    t0.shapes[0] = 2;
    t0.shapes[1] = 1;
    t0.shapes[2] = 4;
    t0.strides[0] = 4;
    t0.strides[1] = 99;
    t0.strides[2] = 1;

    ChipTensor t1{};
    t1.buffer = {0x20000, 4096};
    t1.dtype = DataType::FLOAT32;
    t1.address_space = AddressSpace::DEVICE;
    t1.start_offset = 2;
    t1.ndims = 4;
    t1.shapes[0] = 2;
    t1.shapes[1] = 3;
    t1.shapes[2] = 2;
    t1.shapes[3] = 2;
    t1.strides[0] = 40;
    t1.strides[1] = 10;
    t1.strides[2] = 4;
    t1.strides[3] = 1;

    ChipTensor norm0{};
    ChipTensor norm1{};
    ASSERT_TRUE(normalize_entry_tensor(t0, &norm0));
    ASSERT_TRUE(normalize_entry_tensor(t1, &norm1));
    const Tensor exp0 = Tensor::from_boundary(norm0);
    const Tensor exp1 = Tensor::from_boundary(norm1);
    ASSERT_TRUE(exp0.is_contiguous);
    ASSERT_FALSE(exp1.is_contiguous);

    const uint64_t scalars[2] = {0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL};
    const size_t payload_size = entry_payload_bytes(2, 2);
    std::vector<unsigned char> raw(payload_size + 3, 0xCC);
    unsigned char *unaligned_ptr = raw.data() + 3;
    std::memcpy(unaligned_ptr, &t0, sizeof(t0));
    std::memcpy(unaligned_ptr + sizeof(ChipTensor), &t1, sizeof(t1));
    std::memcpy(unaligned_ptr + 2 * sizeof(ChipTensor), scalars, sizeof(scalars));
    const EntryCallableIdentity two_id{3, 7, 2, 2};

    for (bool populated : {false, true}) {
        SCOPED_TRACE(populated);
        EntryArgsStorage storage{};
        if (populated) {
            storage.add_tensor(args.tensor(0));
            storage.add_scalar(55);
        }
        ASSERT_TRUE(consume_entry_payload(unaligned_ptr, payload_size, two_id, &storage));
        EXPECT_EQ(std::memcmp(&storage.tensor(0), &exp0, offsetof(Tensor, _pad_cl2)), 0);
        EXPECT_EQ(std::memcmp(&storage.tensor(1), &exp1, offsetof(Tensor, _pad_cl2)), 0);
        EXPECT_EQ(storage.scalar(0), scalars[0]);
        EXPECT_EQ(storage.scalar(1), scalars[1]);
    }

    // Corrupt slot 1 in an unaligned packet: empty rolls back slot 0, populated stays byte-identical.
    ChipTensor bad = t1;
    bad.buffer.size = 4;
    std::memcpy(unaligned_ptr + sizeof(ChipTensor), &bad, sizeof(bad));
    const Tensor zero_tensor{};
    {
        EntryArgsStorage fresh{};
        EXPECT_FALSE(consume_entry_payload(unaligned_ptr, payload_size, two_id, &fresh));
        EXPECT_EQ(fresh.tensor_count(), 0);
        EXPECT_EQ(fresh.scalar_count(), 0);
        EXPECT_EQ(std::memcmp(&fresh.tensors_[0], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(std::memcmp(&fresh.tensors_[1], &zero_tensor, sizeof(Tensor)), 0);
        EXPECT_EQ(fresh.scalars_[0], 0U);
        EXPECT_EQ(fresh.scalars_[1], 0U);
    }
    {
        EntryArgsStorage pre{};
        ASSERT_TRUE(consume(identity));
        pre = output;
        std::vector<unsigned char> before(sizeof(pre));
        std::memcpy(before.data(), &pre, sizeof(pre));
        EXPECT_FALSE(consume_entry_payload(unaligned_ptr, payload_size, two_id, &pre));
        EXPECT_EQ(std::memcmp(&pre, before.data(), sizeof(pre)), 0);
    }
}

}  // namespace
