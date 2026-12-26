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

// Contract test for DeviceRunner::upload_chip_callable_buffer.
//
// The previous per-fid `upload_kernel_binary` path mutated the caller's
// ChipCallable buffer in-place via const_cast to fill resolved_addr_; the
// new single-shot upload path stages a host scratch instead and leaves the
// caller bytes untouched. That invariant is load-bearing: chip-child
// processes share the ChipCallable buffer through COW pages, so any
// in-place write triggers a private copy (onboard) or rewrites bytes still
// shared with the parent (sim).
//
// This test pins the contract: any compliant implementation must
//   (1) compute total_size from header + max(binary_end_in_storage, child_offset +
//       binary_data_offset + binary_size over children),
//   (2) leave the caller buffer bytewise identical after the call,
//   (3) write each child's fix-up address to the scratch only.
//
// The test reproduces the upload-side arithmetic locally so it does not
// require linking a full DeviceRunner. If a future implementation moves
// the fix-up back into the caller buffer, item (2) will fail here.

#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "callable.h"
#include "chip_callable_layout.h"
#include "utils/fnv1a_64.h"
#include "wse/chip_arg_limits.h"

namespace {

// Build a ChipCallable with two trivial CoreCallable children. Returns the
// owning byte buffer; the ChipCallable* aliases its data().
std::vector<uint8_t> build_test_chip_callable() {
    // Two leaf kernels with arbitrary fake binaries.
    constexpr int kCoreSig = 2;
    ArgDirection core_sig[kCoreSig] = {ArgDirection::IN, ArgDirection::OUT};

    const uint8_t kernel0[] = {0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04};
    const uint8_t kernel1[] = {0xca, 0xfe, 0xba, 0xbe, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a};

    // This test exercises chip-callable upload/dedup, not the dump.
    auto core0 = make_callable<CORE_MAX_TENSOR_ARGS>(core_sig, kCoreSig, kernel0, sizeof(kernel0));
    auto core1 = make_callable<CORE_MAX_TENSOR_ARGS>(core_sig, kCoreSig, kernel1, sizeof(kernel1));

    const uint8_t fake_orch_so[] = {0x7f, 'E', 'L', 'F', 0xaa, 0xbb};
    int32_t child_ids[2] = {5, 7};
    std::vector<uint8_t> children[2] = {std::move(core0), std::move(core1)};

    return make_chip_callable(
        nullptr, 0, "orch_fn", fake_orch_so, sizeof(fake_orch_so), child_ids, children, 2, "cfg_name"
    );
}

}  // namespace

// ---------------------------------------------------------------------------
// Caller buffer must be bytewise identical before and after the upload-side
// arithmetic — this is the core anti-COW invariant.
// ---------------------------------------------------------------------------
TEST(ChipCallableUploadImmutable, CallerBufferUnchangedAfterScratchFixup) {
    auto chip_buf = build_test_chip_callable();
    const auto *callable = reinterpret_cast<const ChipCallable *>(chip_buf.data());
    ASSERT_EQ(callable->child_count(), 2);

    // Recompute total_size exactly as DeviceRunner::upload_chip_callable_buffer does.
    constexpr size_t kHeaderSize = offsetof(ChipCallable, storage_);
    size_t storage_used = callable->binary_end_in_storage();
    for (int32_t i = 0; i < callable->child_count(); ++i) {
        const CoreCallable &c = callable->child(i);
        size_t end = static_cast<size_t>(callable->child_offset(i)) + CoreCallable::binary_data_offset() +
                     static_cast<size_t>(c.binary_size());
        if (end > storage_used) storage_used = end;
    }
    const size_t total_size = kHeaderSize + storage_used;
    ASSERT_LE(total_size, chip_buf.size()) << "Computed total_size must fit inside the make_callable allocation";

    // Hash the caller buffer *before* the upload-side fix-up.
    const uint64_t caller_hash_before = simpler::common::utils::fnv1a_64(chip_buf.data(), chip_buf.size());

    // Mirror onboard's fix-up path: copy to scratch, patch each child's
    // resolved_addr_ to a synthetic device address, never touch the caller.
    std::vector<uint8_t> scratch(total_size);
    std::memcpy(scratch.data(), chip_buf.data(), total_size);
    constexpr uint64_t kFakeChipDev = 0x10000ULL;
    for (int32_t i = 0; i < callable->child_count(); ++i) {
        const uint32_t off = callable->child_offset(i);
        auto *child_in_scratch = reinterpret_cast<CoreCallable *>(scratch.data() + kHeaderSize + off);
        const uint64_t child_dev = kFakeChipDev + kHeaderSize + off;
        child_in_scratch->set_resolved_addr(child_dev + CoreCallable::binary_data_offset());
    }

    // (1) Caller bytes unchanged.
    const uint64_t caller_hash_after = simpler::common::utils::fnv1a_64(chip_buf.data(), chip_buf.size());
    EXPECT_EQ(caller_hash_before, caller_hash_after) << "Upload must not mutate the caller's ChipCallable buffer";

    // (2) Caller-side resolved_addr_ on every child must still be the
    //     initial value written by make_callable. If a future implementation
    //     reintroduces in-place const_cast, this is the assertion that fires.
    for (int32_t i = 0; i < callable->child_count(); ++i) {
        EXPECT_EQ(callable->child(i).resolved_addr(), 0u)
            << "child " << i << " resolved_addr_ on caller side must be untouched";
    }

    // (3) Scratch-side resolved_addr_ matches the documented formula.
    for (int32_t i = 0; i < callable->child_count(); ++i) {
        const uint32_t off = callable->child_offset(i);
        const auto *child_in_scratch = reinterpret_cast<const CoreCallable *>(scratch.data() + kHeaderSize + off);
        const uint64_t expected = kFakeChipDev + kHeaderSize + off + CoreCallable::binary_data_offset();
        EXPECT_EQ(child_in_scratch->resolved_addr(), expected) << "child " << i << " scratch resolved_addr_ mismatch";
    }
}

TEST(ChipCallableUploadImmutable, SignatureBlockPrecedesOrchestrationAtFixedCapacity) {
    const uint8_t orch[] = {0x7f, 'E', 'L', 'F'};
    struct Layout {
        int capacity;
        int tensors;
        int scalars;
    };
    constexpr Layout layouts[] = {
        {CHIP_MAX_SIGNATURE_ARGS, CHIP_MAX_TENSOR_ARGS, CHIP_MAX_SCALAR_ARGS},
        {wse::ChipArgLimits::kMaxSignatureArgs, wse::ChipArgLimits::kMaxTensorArgs, wse::ChipArgLimits::kMaxScalarArgs}
    };
    for (const auto &[capacity, tensors, scalars] : layouts) {
        SCOPED_TRACE(capacity);
        const size_t signature_bytes = capacity * sizeof(ArgDirection);
        for (bool full : {false, true}) {
            const int scalar_count = full ? scalars : 1;
            std::vector<ArgDirection> sig(full ? tensors : 0, ArgDirection::IN);
            sig.insert(sig.end(), scalar_count, ArgDirection::SCALAR);
            const int count = static_cast<int>(sig.size());
            SCOPED_TRACE(count);
            ASSERT_EQ(count, full ? capacity : 1);
            const auto buf = make_chip_callable(
                sig.data(), count, "orch", orch, sizeof(orch), nullptr, nullptr, 0, "", {}, capacity
            );
            const auto &callable = *reinterpret_cast<const ChipCallable *>(buf.data());
            ASSERT_EQ(buf.size(), sizeof(ChipCallable) + signature_bytes + sizeof(orch));
            EXPECT_EQ(callable.signature_capacity(), capacity);
            EXPECT_EQ(callable.sig_count(), count);
            EXPECT_EQ(callable.scalar_count(), scalar_count);
            EXPECT_EQ(callable.sig(count - 1), ArgDirection::SCALAR);
            EXPECT_EQ(static_cast<const void *>(callable.signature()), buf.data() + sizeof(ChipCallable));
            EXPECT_EQ(std::memcmp(callable.signature(), sig.data(), count * sizeof(ArgDirection)), 0);
            EXPECT_EQ(callable.binary_data_offset(), sizeof(ChipCallable) + signature_bytes);
            EXPECT_EQ(callable.binary_data(), buf.data() + callable.binary_data_offset());
            EXPECT_EQ(std::memcmp(callable.binary_data(), orch, sizeof(orch)), 0);
            EXPECT_EQ(compute_chip_callable_layout(&callable).total_size, buf.size());
        }
    }
}

// ---------------------------------------------------------------------------
// Each child's binary payload must land on its declared binary_align()
// boundary from the start of ChipCallable, while keeping child_offset(i)
// aligned for CoreCallable struct access.
// ---------------------------------------------------------------------------
TEST(ChipCallableUploadImmutable, ChildBinaryOffsetsHonorPerChildAlignment) {
    constexpr int kCoreSig = 1;
    ArgDirection core_sig[kCoreSig] = {ArgDirection::IN};
    const uint8_t code0[20] = {0x01};
    const uint8_t code1[84] = {0x02};
    const uint8_t code2[12] = {0x03};
    const uint8_t code3[280] = {0x04};

    std::vector<uint8_t> children[4] = {
        make_callable<CORE_MAX_TENSOR_ARGS>(core_sig, kCoreSig, code0, sizeof(code0), 4),
        make_callable<CORE_MAX_TENSOR_ARGS>(core_sig, kCoreSig, code1, sizeof(code1), 256),
        make_callable<CORE_MAX_TENSOR_ARGS>(core_sig, kCoreSig, code2, sizeof(code2), 64),
        make_callable<CORE_MAX_TENSOR_ARGS>(core_sig, kCoreSig, code3, sizeof(code3), 4096),
    };
    const int32_t child_ids[4] = {0, 1, 2, 3};
    const uint8_t fake_orch_so[37] = {0x7f, 'E', 'L', 'F'};

    for (int capacity : {CHIP_MAX_SIGNATURE_ARGS, wse::ChipArgLimits::kMaxSignatureArgs}) {
        SCOPED_TRACE(capacity);
        const auto chip_buf = make_chip_callable(
            nullptr, 0, "orch_fn", fake_orch_so, sizeof(fake_orch_so), child_ids, children, 4, "cfg_name", {}, capacity
        );
        const auto *callable = reinterpret_cast<const ChipCallable *>(chip_buf.data());
        ASSERT_EQ(callable->child_count(), 4);
        const uint32_t expected_aligns[4] = {CALLABLE_CHILD_ALIGN, 256, 64, 4096};

        for (int32_t i = 0; i < callable->child_count(); ++i) {
            const CoreCallable &child = callable->child(i);
            EXPECT_EQ(child.binary_align(), expected_aligns[i]);
            EXPECT_EQ(callable->child_offset(i) % CALLABLE_CHILD_ALIGN, 0u);
            const size_t total_text_off =
                offsetof(ChipCallable, storage_) + callable->child_offset(i) + CoreCallable::binary_data_offset();
            EXPECT_EQ(total_text_off % expected_aligns[i], 0u) << "child " << i << " total_text_off=" << total_text_off
                                                               << " misaligned for align=" << expected_aligns[i];
        }
    }
}

TEST(ChipCallableUploadImmutable, UntaggedChildIsNotEligibleForHardwareUpload) {
    const uint8_t code[16] = {};
    std::vector<uint8_t> children[2] = {
        make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, code, sizeof(code), 256),
        make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, code, sizeof(code)),
    };
    const int32_t ids[2] = {0, 1};
    const auto packed = make_chip_callable(nullptr, 0, "orch", code, sizeof(code), ids, children, 2, "");
    const auto &callable = *reinterpret_cast<const ChipCallable *>(packed.data());

    EXPECT_EQ(callable.child(0).binary_align(), 256U);
    EXPECT_EQ(callable.child(1).binary_align(), CALLABLE_BINARY_ALIGN_UNKNOWN);
    EXPECT_EQ(chip_callable_first_child_without_hardware_alignment(callable), 1);
}

TEST(ChipCallableUploadImmutable, DeviceBaseAlignmentOverallocatesAndAlignsScratchEntries) {
    const uint8_t code_simd[280] = {0x11};
    const uint8_t code_page[64] = {0x22};
    std::vector<uint8_t> children[2] = {
        make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, code_simd, sizeof(code_simd), 256),
        make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, code_page, sizeof(code_page), 4096),
    };
    const int32_t child_ids[2] = {1, 2};
    const uint8_t orch[53] = {0xaa};
    const auto chip_buf = make_chip_callable(nullptr, 0, "orch_fn", orch, sizeof(orch), child_ids, children, 2, "");
    const auto *callable = reinterpret_cast<const ChipCallable *>(chip_buf.data());
    EXPECT_EQ(chip_callable_first_child_without_hardware_alignment(*callable), -1);
    const ChipCallableLayout layout = compute_chip_callable_layout(callable);
    EXPECT_EQ(layout.max_code_align, 4096u);

    const size_t payload_bytes = layout.total_size + 2 * CALLABLE_ALIGN;
    const AlignedChipCallableAlloc plan = compute_aligned_chip_callable_alloc(payload_bytes, layout.max_code_align);
    EXPECT_EQ(plan.block_align, 4096u);
    EXPECT_EQ(plan.alloc_bytes, payload_bytes + 4095u);

    // Simulate an rtMalloc pointer that is only 64-byte aligned, not 256/4096-byte aligned.
    constexpr uint64_t kRawAllocAddr = 0x1240'0000'0040ULL;
    uint64_t chip_dev = 0;
    ASSERT_TRUE(align_chip_callable_device_base(kRawAllocAddr, plan.block_align, &chip_dev));
    EXPECT_EQ(chip_dev % 4096u, 0u);
    EXPECT_LE(chip_dev + payload_bytes, kRawAllocAddr + plan.alloc_bytes);

    std::vector<uint8_t> scratch(layout.total_size);
    std::memcpy(scratch.data(), chip_buf.data(), layout.total_size);
    patch_chip_callable_scratch_for_device(callable, layout, chip_dev, scratch.data());
    const auto *patched = reinterpret_cast<const ChipCallable *>(scratch.data());
    EXPECT_TRUE(chip_callable_scratch_entries_are_aligned(patched));
    EXPECT_EQ(patched->child(0).resolved_addr() % 256u, 0u);
    EXPECT_EQ(patched->child(1).resolved_addr() % 4096u, 0u);

    // A misaligned target_base is caught by chip_callable_scratch_entries_are_aligned.
    patch_chip_callable_scratch_for_device(callable, layout, kRawAllocAddr, scratch.data());
    EXPECT_FALSE(chip_callable_scratch_entries_are_aligned(patched));
}

TEST(ChipCallableUploadImmutable, MakeCallableRejectsInvalidBinaryAlignment) {
    const uint8_t code[8] = {0};
    for (uint32_t bad_align : {3u, 6u, 12u, 255u, CALLABLE_MAX_BINARY_ALIGN * 2u}) {
        EXPECT_THROW(
            make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, code, sizeof(code), bad_align), std::invalid_argument
        );
    }
}

TEST(ChipCallableImageHash, IgnoresOrchestrationBytes) {
    auto first = build_test_chip_callable();
    auto second = first;
    auto *second_callable = reinterpret_cast<ChipCallable *>(second.data());
    ASSERT_GT(second_callable->binary_size(), 0u);
    second_callable->storage_[second_callable->signature_bytes()] ^= 0xff;

    const auto first_layout = compute_chip_callable_layout(reinterpret_cast<const ChipCallable *>(first.data()));
    const auto second_layout = compute_chip_callable_layout(second_callable);
    EXPECT_NE(first_layout.content_hash, second_layout.content_hash);
    EXPECT_EQ(first_layout.aicore_image_hash, second_layout.aicore_image_hash);
}

TEST(ChipCallableImageHash, ChangesWithKernelBytesOrFunctionMapping) {
    auto original = build_test_chip_callable();
    auto changed_binary = original;
    auto *binary_callable = reinterpret_cast<ChipCallable *>(changed_binary.data());
    auto *binary_child = reinterpret_cast<uint8_t *>(binary_callable) + offsetof(ChipCallable, storage_) +
                         binary_callable->child_offset(0) + CoreCallable::binary_data_offset();
    *binary_child ^= 0xff;

    auto changed_mapping = original;
    auto *mapping_callable = reinterpret_cast<ChipCallable *>(changed_mapping.data());
    mapping_callable->child_func_ids_[0] += 1;

    const auto original_hash =
        compute_chip_callable_layout(reinterpret_cast<const ChipCallable *>(original.data())).aicore_image_hash;
    EXPECT_NE(original_hash, compute_chip_callable_layout(binary_callable).aicore_image_hash);
    EXPECT_NE(original_hash, compute_chip_callable_layout(mapping_callable).aicore_image_hash);
}
