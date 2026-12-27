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

#include "group_task_args.h"

namespace {

Tensor host_view(uint64_t id) {
    Tensor t{};
    t.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    t.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    t.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    t.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    t.buffer.nbytes = 64;
    t.buffer.identity.buffer_id = id;
    t.buffer.identity.generation = 1;
    t.buffer.body_len = 1;
    t.buffer.body[0] = 't';
    t.ndims = 1;
    t.shapes[0] = 2;
    t.strides[0] = 1;
    t.dtype = DataType::INT32;
    return t;
}

TEST(GroupWire, LogicalRankSelectsItsOwnSourcesAndContext) {
    GroupTaskArgs plan;
    plan.tensors.push_back({{host_view(4)}, false, TensorArgType::INPUT, std::nullopt, 32, -8, "in"});
    plan.tensors.push_back(
        {{host_view(9), host_view(7), host_view(8)},
         true,
         TensorArgType::INOUT,
         TensorTransfer::NONE,
         4,
         0,
         "out",
         true}
    );
    plan.scalars.emplace_back(uint64_t{123});
    plan.scalars.emplace_back(std::vector<uint64_t>{5, 2, 0});
    plan.scalars.emplace_back(GroupTaskArgs::DomainIndex{1});
    const size_t bytes = group_wire_size(plan, 3);
    std::vector<uint8_t> storage(bytes + 1);
    auto *wire = storage.data() + 1;
    write_group_wire(wire, bytes, plan, 3, {{1, 2, 3}, {50, 20, 10}}, 99);
    const auto args = read_group_member(wire, bytes, 1, 3, 99);
    ASSERT_EQ(args.tensor_count(), 2);
    EXPECT_EQ(args.tensor(0).buffer.identity.buffer_id, 4u);
    EXPECT_EQ(args.tensor(0).byte_offset, 24u);
    EXPECT_EQ(args.transfer(0), TensorTransfer::H2D);
    EXPECT_EQ(args.tensor(1).buffer.identity.buffer_id, 7u);
    EXPECT_EQ(args.tensor(1).byte_offset, 4u);
    EXPECT_EQ(args.transfer(1), TensorTransfer::NONE);
    EXPECT_EQ(args.tag(1), TensorArgType::INOUT);
    EXPECT_EQ(args.direction(1), ArgDirection::INOUT);
    EXPECT_FALSE(args.no_dep(1));
    const auto expanded = plan.resolve(1, {5, 2, 0}, {{1, 2, 3}, {50, 20, 10}});
    EXPECT_TRUE(expanded.no_dep(1));
    EXPECT_EQ(expanded.tag(1), args.tag(1));
    ASSERT_EQ(args.scalar_count(), 3);
    EXPECT_EQ(args.scalar(0), 123u);
    EXPECT_EQ(args.scalar(1), 2u);
    EXPECT_EQ(args.scalar(2), 20u);
    EXPECT_EQ(read_group_member(wire, bytes, 2, 3, 99).tensor(0).byte_offset, 16u);
}

TEST(GroupWire, ValidatesOnlyTheSelectedTensorInEachColumn) {
    GroupTaskArgs plan;
    plan.tensors.push_back({{host_view(0), host_view(1)}, true, TensorArgType::INPUT, std::nullopt, 0, 0, "in"});
    std::vector<uint8_t> wire(group_wire_size(plan, 2));
    write_group_wire(wire.data(), wire.size(), plan, 2, {}, 9);
    // The final source descriptor belongs to rank 1.
    wire[wire.size() - sizeof(Tensor)] ^= 0xFF;
    EXPECT_NO_THROW(read_group_member(wire.data(), wire.size(), 0, 2, 9));
    EXPECT_THROW(read_group_member(wire.data(), wire.size(), 1, 2, 9), std::invalid_argument);
}

TEST(GroupWire, ManualOrderingPreservesWriteGrantChecksOnEveryRank) {
    GroupTaskArgs plan;
    auto read_only = host_view(7);
    read_only.buffer.access = static_cast<uint8_t>(AccessMode::READ);
    plan.tensors.push_back(
        {{host_view(4), read_only}, true, TensorArgType::OUTPUT_EXISTING, std::nullopt, 0, 0, "out", true}
    );
    EXPECT_THROW(plan.resolve(1, {0, 1}, {}), std::invalid_argument);
    std::vector<uint8_t> wire(group_wire_size(plan, 2));
    write_group_wire(wire.data(), wire.size(), plan, 2, {}, 9);
    EXPECT_EQ(read_group_member(wire.data(), wire.size(), 0, 2, 9).tag(0), TensorArgType::OUTPUT_EXISTING);
    EXPECT_THROW(read_group_member(wire.data(), wire.size(), 1, 2, 9), std::invalid_argument);
}

TEST(GroupWire, RejectsInvalidEnvelopes) {
    GroupTaskArgs plan;
    plan.scalars.emplace_back(std::vector<uint64_t>{7, 8});
    std::vector<uint8_t> wire(group_wire_size(plan, 2));
    EXPECT_THROW(write_group_wire(wire.data(), wire.size() - 1, plan, 2, {}, 9), std::invalid_argument);
    write_group_wire(wire.data(), wire.size(), plan, 2, {}, 9);
    EXPECT_THROW(read_group_member(wire.data(), wire.size(), 2, 2, 9), std::invalid_argument);
    EXPECT_THROW(read_group_member(wire.data(), wire.size(), 0, 1, 9), std::invalid_argument);
    EXPECT_THROW(read_group_member(wire.data(), wire.size() - 1, 0, 2, 9), std::invalid_argument);
    EXPECT_THROW(read_group_member(wire.data(), wire.size(), 0, 2, 8), std::invalid_argument);
    wire[0] ^= 0xFF;
    EXPECT_THROW(read_group_member(wire.data(), wire.size(), 0, 2, 9), std::invalid_argument);
}

}  // namespace
