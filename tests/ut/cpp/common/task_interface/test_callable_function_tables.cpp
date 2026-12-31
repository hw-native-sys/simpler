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
// Registration resolves sparse object addresses at the current image base.
// HBG uses them on the Host, and TMR publishes a copy to its scheduler.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "callable.h"
#include "chip_callable_layout.h"

namespace {

// A device base far from any host address, so an entry that came from the host
// scratch instead of the patched device base is visible in the value.
constexpr uint64_t kDeviceBase = 0x7000'0000'0000ull;

std::vector<uint8_t> make_core_child(uint8_t fill, uint32_t binary_size) {
    std::vector<uint8_t> binary(binary_size, fill);
    return make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, binary.data(), binary_size);
}

// A ChipCallable whose children claim `func_ids`, with one distinctly filled
// kernel binary each.
std::vector<uint8_t> make_chip_with_children(const std::vector<int32_t> &func_ids) {
    std::vector<std::vector<uint8_t>> children;
    children.reserve(func_ids.size());
    for (size_t i = 0; i < func_ids.size(); ++i) {
        children.push_back(make_core_child(static_cast<uint8_t>(0xB0 + i), 128));
    }
    const uint8_t orch[64] = {0x5a};
    return make_chip_callable(
        nullptr, 0, "orch_entry", orch, sizeof(orch), func_ids.data(), children.data(),
        static_cast<int32_t>(func_ids.size()), "orch_config"
    );
}

const ChipCallable *as_chip(const std::vector<uint8_t> &buffer) {
    return reinterpret_cast<const ChipCallable *>(buffer.data());
}

TEST(CallableFunctionTables, TheLengthIsOnePastTheLargestFuncId) {
    struct Case {
        std::vector<int32_t> func_ids;
        uint32_t expected;
    };
    const Case cases[] = {
        {{0, 1}, 2},
        {{7}, 8},
        {{3, 0, 9}, 10},
        {{static_cast<int32_t>(CHIP_MAX_FUNC_ID) - 1}, CHIP_MAX_FUNC_ID},
    };
    for (const Case &c : cases) {
        const std::vector<uint8_t> buffer = make_chip_with_children(c.func_ids);
        uint32_t length = 0;
        int32_t bad_func_id = -1;
        ASSERT_TRUE(chip_callable_table_length(as_chip(buffer), CHIP_MAX_FUNC_ID, &length, &bad_func_id));
        EXPECT_EQ(length, c.expected) << "largest func_id decides the length, not the child count";
    }
}

// A callable with no children needs no table at all. Registration must not
// publish an empty one: the descriptor then names nothing and the device guard
// short-circuits instead of dereferencing an address no table lives at.
TEST(CallableFunctionTables, ACallableWithNoChildrenNeedsNoTable) {
    const std::vector<uint8_t> buffer = make_chip_with_children({});
    uint32_t length = 0xffffffffu;
    int32_t bad_func_id = -1;
    ASSERT_TRUE(chip_callable_table_length(as_chip(buffer), CHIP_MAX_FUNC_ID, &length, &bad_func_id));
    EXPECT_EQ(length, 0u);
}

// The bound is the runtime's, so a child naming a func_id at or past it is
// refused — and named, because the caller logs it and returns before it
// allocates or copies anything.
TEST(CallableFunctionTables, AFuncIdOutsideTheDomainIsRefusedAndNamed) {
    const std::vector<uint8_t> buffer = make_chip_with_children({0, static_cast<int32_t>(CHIP_MAX_FUNC_ID)});
    uint32_t length = 0;
    int32_t bad_func_id = -1;
    EXPECT_FALSE(chip_callable_table_length(as_chip(buffer), CHIP_MAX_FUNC_ID, &length, &bad_func_id));
    EXPECT_EQ(bad_func_id, static_cast<int32_t>(CHIP_MAX_FUNC_ID));
}

TEST(CallableFunctionTables, ANegativeFuncIdIsRefusedAndNamed) {
    const std::vector<uint8_t> buffer = make_chip_with_children({-1});
    uint32_t length = 0;
    int32_t bad_func_id = 0;
    EXPECT_FALSE(chip_callable_table_length(as_chip(buffer), CHIP_MAX_FUNC_ID, &length, &bad_func_id));
    EXPECT_EQ(bad_func_id, -1);
}

TEST(CallableFunctionTables, DeviceObjectsMatchPatchedBinaryAddresses) {
    const std::vector<int32_t> func_ids = {5, 0, 2};
    const std::vector<uint8_t> buffer = make_chip_with_children(func_ids);
    const ChipCallable *callable = as_chip(buffer);
    const ChipCallableLayout layout = compute_chip_callable_layout(callable);

    uint32_t length = 0;
    int32_t bad_func_id = -1;
    ASSERT_TRUE(chip_callable_table_length(callable, CHIP_MAX_FUNC_ID, &length, &bad_func_id));
    ASSERT_EQ(length, 6u);

    std::vector<uint8_t> scratch(layout.total_size);
    std::memcpy(scratch.data(), buffer.data(), layout.total_size);
    patch_chip_callable_scratch_for_device(callable, layout, kDeviceBase, scratch.data());

    std::vector<uint64_t> object(length, 0xdead);
    chip_callable_fill_object_table(callable, layout, kDeviceBase, length, object.data());

    for (int32_t i = 0; i < callable->child_count(); ++i) {
        const uint32_t func_id = static_cast<uint32_t>(callable->child_func_id(i));
        const uint64_t expected_object = kDeviceBase + layout.header_size + callable->child_offset(i);
        EXPECT_EQ(object[func_id], expected_object) << "func_id=" << func_id;
        const auto *child = reinterpret_cast<const CoreCallable *>(scratch.data() + (object[func_id] - kDeviceBase));
        EXPECT_EQ(child->resolved_addr(), expected_object + CoreCallable::binary_data_offset())
            << "func_id=" << func_id;
    }
    for (uint32_t func_id : {1u, 3u, 4u}) {
        EXPECT_EQ(object[func_id], 0u) << "hole func_id=" << func_id;
    }
}

TEST(CallableFunctionTables, SimObjectsContainResolvedHostEntries) {
    const std::vector<uint8_t> buffer = make_chip_with_children({1, 4});
    const ChipCallable *callable = as_chip(buffer);
    const ChipCallableLayout layout = compute_chip_callable_layout(callable);

    std::vector<uint8_t> scratch(layout.total_size);
    std::memcpy(scratch.data(), buffer.data(), layout.total_size);
    const uint64_t host_base = reinterpret_cast<uint64_t>(scratch.data());
    const uint64_t kHostEntries[] = {0x1111'2222ull, 0x3333'4444ull};
    for (int32_t i = 0; i < callable->child_count(); ++i) {
        auto *child = reinterpret_cast<CoreCallable *>(scratch.data() + layout.header_size + callable->child_offset(i));
        child->set_resolved_addr(kHostEntries[i]);
    }

    std::vector<uint64_t> object(5, 0);
    chip_callable_fill_object_table(callable, layout, host_base, 5, object.data());

    for (int32_t i = 0; i < callable->child_count(); ++i) {
        const uint32_t func_id = static_cast<uint32_t>(callable->child_func_id(i));
        EXPECT_EQ(object[func_id], host_base + layout.header_size + callable->child_offset(i));
        EXPECT_EQ(reinterpret_cast<const CoreCallable *>(object[func_id])->resolved_addr(), kHostEntries[i])
            << "func_id=" << func_id;
    }
}

TEST(CallableFunctionTables, ObjectTableRespectsItsExactExtent) {
    const auto buffer = make_chip_with_children({0});
    const auto *callable = as_chip(buffer);
    const auto layout = compute_chip_callable_layout(callable);
    uint64_t object[]{0, 0xdead};
    chip_callable_fill_object_table(callable, layout, kDeviceBase, 1, object);
    EXPECT_EQ(object[0], kDeviceBase + layout.header_size + callable->child_offset(0));
    EXPECT_EQ(object[1], 0xdeadU);
}

// What makes one pooled block a consistent owner for every callable_id that
// dedups onto it: the content hash covers the child func_ids and offsets the
// tables are derived from, so identical bytes at one base give identical
// tables. Differing bytes give a different hash, so they never share a block.
TEST(CallableFunctionTables, IdenticalBytesYieldIdenticalTables) {
    const std::vector<uint8_t> first = make_chip_with_children({2, 6});
    const std::vector<uint8_t> second = make_chip_with_children({2, 6});
    ASSERT_EQ(first, second);

    const ChipCallableLayout first_layout = compute_chip_callable_layout(as_chip(first));
    const ChipCallableLayout second_layout = compute_chip_callable_layout(as_chip(second));
    ASSERT_EQ(first_layout.content_hash, second_layout.content_hash);

    auto build = [](const std::vector<uint8_t> &buffer, const ChipCallableLayout &layout) {
        std::vector<uint64_t> object(7, 0);
        chip_callable_fill_object_table(as_chip(buffer), layout, kDeviceBase, 7, object.data());
        return object;
    };
    EXPECT_EQ(build(first, first_layout), build(second, second_layout));

    const std::vector<uint8_t> other = make_chip_with_children({2, 7});
    EXPECT_NE(compute_chip_callable_layout(as_chip(other)).content_hash, first_layout.content_hash)
        << "a different func_id domain must not dedup onto the same block";
}

}  // namespace

TEST(CoreInputCacheProof, PacksCompilerFooterWithoutChangingExecutableImage) {
    // Five text bytes followed by the little-endian compiler footer, intentionally unaligned.
    std::vector<uint8_t> artifact{0x2d, 0xaf, 0x13, 0x94, 0xd6, 'H',  'C', 'P', '1', 2, 1,  2, 2, 0x0e, 0xd2,
                                  0x44, 0x41, 0x60, 0xc5, 0x85, 0x75, 1,   4,   8,   0, 16, 0, 0, 0};
    artifact.resize(5 + 40, 0);
    auto pack = [&](size_t bytes) {
        const int id = 3;
        std::vector<ArgDirection> sig(65, ArgDirection::IN);
        sig.back() = ArgDirection::INOUT;
        auto child = make_core_callable(sig.data(), sig.size(), artifact.data(), bytes);
        return make_chip_callable(nullptr, 0, "orch", nullptr, 0, &id, &child, 1, "");
    };
    const auto original = pack(5);
    const auto annotated = pack(artifact.size());
    ASSERT_EQ(original.size(), annotated.size());
    const auto &child = as_chip(annotated)->child(0);
    ASSERT_EQ(child.binary_size(), 5u);
    ASSERT_EQ(CoreCallable::binary_data_offset(), 64u);
    EXPECT_EQ(std::memcmp(reinterpret_cast<const uint8_t *>(&child) + 24, artifact.data() + 5, 40), 0);
    EXPECT_EQ(std::memcmp(child.binary_data(), artifact.data(), 5), 0);
    EXPECT_EQ(child.sig(64), ArgDirection::INOUT);
    EXPECT_EQ(as_chip(original)->child_offset(0), as_chip(annotated)->child_offset(0));
    const auto raw_layout = compute_chip_callable_layout(as_chip(original));
    const auto proof_layout = compute_chip_callable_layout(as_chip(annotated));
    EXPECT_EQ(proof_layout.aicore_image_hash, raw_layout.aicore_image_hash);
    EXPECT_NE(proof_layout.content_hash, raw_layout.content_hash);
    const auto proofs = chip_callable_input_cache_proofs(as_chip(annotated), 4);
    ASSERT_EQ(proofs.size(), 4u);
    EXPECT_EQ(proofs[2].mode, CoreInputCacheMode::UNKNOWN);
    EXPECT_EQ(proofs[3].mode, CoreInputCacheMode::SCALAR_RANGES);
    EXPECT_EQ(proofs[3].min_tensor_count, 2u);
    EXPECT_EQ(proofs[3].core_mask, CORE_INPUT_CACHE_AIV);
    EXPECT_EQ(proofs[3].ranges[0].tensor_arg, 1u);
    EXPECT_EQ(proofs[3].ranges[0].byte_length, 8u);
    EXPECT_EQ(proofs[3].ranges[0].byte_offset, 16u);
    EXPECT_EQ(proofs[3].ranges[0].start_offset_scale, 4u);
    EXPECT_TRUE(chip_callable_input_cache_proofs(as_chip(original), 4).empty());

    // An accidental marker at the end of an ordinary binary must never trim raw code.
    artifact[0] ^= 1;
    const auto unrecognized = pack(artifact.size());
    const auto &raw = as_chip(unrecognized)->child(0);
    ASSERT_EQ(raw.binary_size(), artifact.size());
    EXPECT_EQ(std::memcmp(raw.binary_data(), artifact.data(), artifact.size()), 0);
    EXPECT_TRUE(chip_callable_input_cache_proofs(as_chip(unrecognized), 4).empty());
}

TEST(CoreInputCacheProof, RejectsMalformedFieldsEvenWithMatchingDigest) {
    const uint8_t code[] = {1, 2, 3};
    const auto valid = [&](CoreInputCacheProof proof) {
        proof.digest = core_input_cache_proof_digest(proof, code, sizeof(code));
        return core_input_cache_proof_matches_text(proof, code, sizeof(code));
    };
    CoreInputCacheProof proof{};
    proof.magic = CORE_INPUT_CACHE_PROOF_MAGIC;
    proof.mode = CoreInputCacheMode::NO_CACHED_READS;
    EXPECT_FALSE(valid(proof));
    proof.core_mask = 4;
    EXPECT_FALSE(valid(proof));
    proof.core_mask = CORE_INPUT_CACHE_BOTH;
    EXPECT_TRUE(valid(proof));
    proof.min_tensor_count = CORE_MAX_TENSOR_ARGS + 1;
    EXPECT_FALSE(valid(proof));
    proof.min_tensor_count = 1;
    proof.range_count = 1;
    proof.ranges[0] = {0, 4, 1, 3};
    EXPECT_FALSE(valid(proof));
    proof.mode = CoreInputCacheMode::SCALAR_RANGES;
    EXPECT_TRUE(valid(proof));
    proof.ranges[0].tensor_arg = 1;
    EXPECT_FALSE(valid(proof));
    proof.ranges[0] = {0, 3, 1, 3};
    EXPECT_FALSE(valid(proof));
    proof.ranges[0] = {0, 4, 0, 3};
    EXPECT_FALSE(valid(proof));
    proof.ranges[0] = {0, 4, 1, 3};
    proof.ranges[1].byte_length = 4;
    EXPECT_FALSE(valid(proof));
    proof.range_count = 4;
    EXPECT_FALSE(valid(proof));
}

TEST(CoreInputCacheProof, RegistrationChecksCurrentCodeAndLastChildForEachFunction) {
    auto buffer = make_chip_with_children({2, 4, 2});
    auto *chip = reinterpret_cast<ChipCallable *>(buffer.data());
    for (int i : {0, 1}) {
        auto &child = const_cast<CoreCallable &>(chip->child(i));
        CoreInputCacheProof proof{};
        proof.magic = CORE_INPUT_CACHE_PROOF_MAGIC;
        proof.mode = CoreInputCacheMode::NO_CACHED_READS;
        proof.core_mask = CORE_INPUT_CACHE_AIC;
        proof.digest = core_input_cache_proof_digest(proof, child.binary_data(), child.binary_size());
        child.input_cache_proof_ = proof;
    }
    auto proofs = chip_callable_input_cache_proofs(chip, 5);
    ASSERT_EQ(proofs.size(), 5u);
    EXPECT_EQ(proofs[4].mode, CoreInputCacheMode::NO_CACHED_READS);
    EXPECT_EQ(proofs[2].mode, CoreInputCacheMode::UNKNOWN);
    auto *text = static_cast<uint8_t *>(const_cast<void *>(chip->child(1).binary_data()));
    text[0] ^= 1;
    proofs = chip_callable_input_cache_proofs(chip, 5);
    EXPECT_EQ(proofs[4].mode, CoreInputCacheMode::UNKNOWN);
}
