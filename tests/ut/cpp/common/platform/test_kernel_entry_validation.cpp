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

#include <utility>

#include "host/kernel_entry_validation.h"

namespace {

int dummy_ctx_storage = 0;
void *const kCtx = &dummy_ctx_storage;
const uint8_t kBinary[4] = {1, 2, 3, 4};
const RuntimeEnv kEnv{};
alignas(ChipCallable) const unsigned char kCallableImage[sizeof(ChipCallable)] = {};

TEST(KernelEntryValidation, RunRejectsTransfersBeforeReadingAnyTensorBytes) {
    ChipStorageTaskArgs args{};
    const uint32_t shape[] = {1};
    args.add_tensor(make_tensor_external(
        reinterpret_cast<void *>(1), shape, 1, DataType::INT32, AddressSpace::DEVICE, TensorTransfer::NONE
    ));
    EXPECT_EQ(validate_kernel_run_args(&args), 0);
    args.tensor(0).address_space = AddressSpace::HOST;
    EXPECT_EQ(validate_kernel_run_args(&args), 0);
    for (auto space : {AddressSpace::HOST, AddressSpace::DEVICE}) {
        args.tensor(0).address_space = space;
        for (auto request : {TensorTransfer::H2D, TensorTransfer::D2H, static_cast<TensorTransfer>(255)}) {
            args.tensor(0).transfer = request;
            EXPECT_EQ(validate_kernel_run_args(&args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        }
    }
    args.tensor(0).transfer = TensorTransfer::NONE;
    args.tensor(0).tag = TensorArgType::NO_DEP;
    EXPECT_EQ(validate_kernel_run_args(&args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    args.tensor(0).tag = TensorArgType::INOUT;
    EXPECT_EQ(validate_kernel_run_args(&args), 0);
    args.tensor(0).address_space = static_cast<AddressSpace>(255);
    EXPECT_EQ(validate_kernel_run_args(&args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(validate_kernel_run_args(nullptr), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    args.tensor_count_ = CHIP_MAX_TENSOR_ARGS + 1;
    EXPECT_EQ(validate_kernel_run_args(&args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    args.tensor_count_ = 0;
    args.scalar_count_ = CHIP_MAX_SCALAR_ARGS + 1;
    EXPECT_EQ(validate_kernel_run_args(&args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(KernelEntryValidation, BinarySpanRequiresPointerAndSizeTogether) {
    EXPECT_TRUE(kernel_binary_span_is_consistent(nullptr, 0));
    EXPECT_TRUE(kernel_binary_span_is_consistent(kBinary, sizeof(kBinary)));
    EXPECT_FALSE(kernel_binary_span_is_consistent(nullptr, 4));
    EXPECT_FALSE(kernel_binary_span_is_consistent(kBinary, 0));
}

TEST(KernelEntryValidation, InitAcceptsConsistentArgs) {
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, sizeof(kBinary), kBinary, sizeof(kBinary), nullptr, 0, &kEnv, 1), 0
    );
}

TEST(KernelEntryValidation, InitRejectsEachStructuralViolation) {
    EXPECT_EQ(
        validate_kernel_init_args(nullptr, 0, kBinary, sizeof(kBinary), kBinary, sizeof(kBinary), nullptr, 0, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, sizeof(kBinary), kBinary, sizeof(kBinary), nullptr, 0, nullptr, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, -1, kBinary, sizeof(kBinary), kBinary, sizeof(kBinary), nullptr, 0, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, sizeof(kBinary), kBinary, sizeof(kBinary), nullptr, 0, &kEnv, 0),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    // One inconsistent span per position, in both directions.
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, nullptr, 4, kBinary, sizeof(kBinary), nullptr, 0, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, 0, kBinary, sizeof(kBinary), nullptr, 0, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, sizeof(kBinary), nullptr, 4, nullptr, 0, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, sizeof(kBinary), kBinary, 0, nullptr, 0, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, sizeof(kBinary), kBinary, sizeof(kBinary), kBinary, 0, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_init_args(kCtx, 0, kBinary, sizeof(kBinary), kBinary, sizeof(kBinary), nullptr, 4, &kEnv, 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
}

TEST(KernelEntryValidation, PrepareCallableChecksIdRangeAndImageSize) {
    EXPECT_EQ(validate_kernel_prepare_callable_args(kCtx, 0, kCallableImage, sizeof(ChipCallable)), 0);
    EXPECT_EQ(
        validate_kernel_prepare_callable_args(
            kCtx, MAX_REGISTERED_CALLABLE_IDS - 1, kCallableImage, sizeof(ChipCallable)
        ),
        0
    );
    EXPECT_EQ(
        validate_kernel_prepare_callable_args(nullptr, 0, kCallableImage, sizeof(ChipCallable)),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_prepare_callable_args(kCtx, 0, nullptr, sizeof(ChipCallable)), PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_prepare_callable_args(kCtx, -1, kCallableImage, sizeof(ChipCallable)),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_prepare_callable_args(kCtx, MAX_REGISTERED_CALLABLE_IDS, kCallableImage, sizeof(ChipCallable)),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        validate_kernel_prepare_callable_args(kCtx, 0, kCallableImage, sizeof(ChipCallable) - 1),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    // storage_ sits at a CALLABLE_CHILD_ALIGN offset from the header, so an
    // image the caller placed off-alignment puts every child off-alignment.
    static_assert(alignof(ChipCallable) > 1, "a misaligned image must be expressible");
    EXPECT_EQ(
        validate_kernel_prepare_callable_args(kCtx, 0, kCallableImage + 1, sizeof(ChipCallable)),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
}

TEST(KernelEntryValidation, CallableImageAcceptsExpandedChildCapacity) {
    const auto child = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, kBinary, sizeof(kBinary));
    for (int32_t count : {1024, 1025, 1427, ChipCallable::MAX_CHILDREN - 1, ChipCallable::MAX_CHILDREN}) {
        SCOPED_TRACE(count);
        std::vector<int32_t> ids(count);
        std::vector<std::vector<uint8_t>> children(count, child);
        for (int32_t i = 0; i < count; ++i)
            ids[i] = i;
        auto image =
            make_chip_callable(nullptr, 0, "orch", kBinary, sizeof(kBinary), ids.data(), children.data(), count, "");
        EXPECT_EQ(validate_kernel_prepare_callable_args(kCtx, 0, image.data(), image.size()), 0);
        EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), 0);
        auto *callable = reinterpret_cast<ChipCallable *>(image.data());
        callable->child_offsets_[count - 1] = static_cast<uint32_t>(image.size());
        EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }
}

TEST(KernelEntryValidation, CallableImageRejectsChildCountOverflow) {
    auto image = make_chip_callable(nullptr, 0, "orch", nullptr, 0, nullptr, nullptr, 0, "");
    auto *callable = reinterpret_cast<ChipCallable *>(image.data());
    for (int32_t count : {-1, ChipCallable::MAX_CHILDREN + 1}) {
        SCOPED_TRACE(count);
        callable->child_count_ = count;
        EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }
}

TEST(KernelEntryValidation, CallableImageValidatesReservedSignatureBlockBeforeReadingIt) {
    constexpr int kCapacity = 2 * CHIP_MAX_SIGNATURE_ARGS;
    auto image = make_chip_callable(nullptr, 0, "orch", nullptr, 0, nullptr, nullptr, 0, "", {}, kCapacity);
    auto *callable = reinterpret_cast<ChipCallable *>(image.data());
    EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size(), kCapacity), 0);
    EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(
        validate_kernel_callable_image(image.data(), image.size() - 1, kCapacity), PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    callable->signature_capacity_ = kCapacity - 1;
    EXPECT_EQ(
        validate_kernel_callable_image(image.data(), image.size() - sizeof(ArgDirection), kCapacity),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    for (int32_t invalid : {-1, 0, CHIP_MAX_TENSOR_ARGS, kCapacity + 1}) {
        SCOPED_TRACE(invalid);
        callable->signature_capacity_ = invalid;
        EXPECT_EQ(validate_kernel_callable_header(callable, kCapacity), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(
            validate_kernel_callable_image(image.data(), image.size(), kCapacity), PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    auto small = make_chip_callable(nullptr, 0, "orch", nullptr, 0, nullptr, nullptr, 0, "");
    EXPECT_EQ(validate_kernel_callable_image(small.data(), small.size(), kCapacity), 0);
    reinterpret_cast<ChipCallable *>(small.data())->sig_count_ = CHIP_MAX_SIGNATURE_ARGS + 1;
    EXPECT_EQ(validate_kernel_callable_image(small.data(), small.size(), kCapacity), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(KernelEntryValidation, CallableImageChecksBothArgumentLimitsWithinSignatureCapacity) {
    std::vector<ArgDirection> signature(CHIP_MAX_TENSOR_ARGS, ArgDirection::IN);
    signature.insert(signature.end(), CHIP_MAX_SCALAR_ARGS, ArgDirection::SCALAR);
    auto image = make_chip_callable(
        signature.data(), CHIP_MAX_SIGNATURE_ARGS, "orch", kBinary, sizeof(kBinary), nullptr, nullptr, 0, ""
    );
    ASSERT_EQ(validate_kernel_callable_image(image.data(), image.size()), 0);
    const auto *callable = reinterpret_cast<const ChipCallable *>(image.data());
    ASSERT_EQ(validate_kernel_callable_header(callable), 0);
    auto *directions = reinterpret_cast<ArgDirection *>(image.data() + offsetof(ChipCallable, storage_));
    directions[CHIP_MAX_TENSOR_ARGS] = ArgDirection::IN;
    EXPECT_EQ(validate_kernel_callable_header(callable), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    directions[CHIP_MAX_TENSOR_ARGS] = ArgDirection::SCALAR;
    directions[CHIP_MAX_TENSOR_ARGS - 1] = ArgDirection::SCALAR;
    EXPECT_EQ(validate_kernel_callable_header(callable), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(KernelEntryValidation, CallableImageRejectsTruncatedVariableTail) {
    const auto child = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, kBinary, sizeof(kBinary));
    const int32_t child_id = 7;
    const std::vector<uint8_t> children[] = {child};
    const auto image = make_chip_callable(nullptr, 0, "orch", kBinary, sizeof(kBinary), &child_id, children, 1, "");
    ASSERT_GT(image.size(), sizeof(ChipCallable));
    EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), 0);
    EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size() - 1), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(KernelEntryValidation, CoreImageUsesValidatedByteDirectionsAndPreservesExplicitFactoryBounds) {
    const ArgDirection bad = static_cast<ArgDirection>(257);
    EXPECT_THROW(make_core_callable(&bad, 1, kBinary, sizeof(kBinary)), std::invalid_argument);
    EXPECT_THROW(make_core_callable(&bad, -1, kBinary, sizeof(kBinary)), std::invalid_argument);
    EXPECT_THROW(make_core_callable(nullptr, 0, kBinary, UINT32_MAX), std::invalid_argument);
    const uint64_t too_many = uint64_t{1} << 32;
    EXPECT_THROW(make_core_callable(&bad, too_many, nullptr, 0), std::invalid_argument);
    EXPECT_THROW(make_core_callable(nullptr, 0, kBinary, too_many), std::invalid_argument);
    const ArgDirection directions[] = {ArgDirection::IN, ArgDirection::SCALAR};
    EXPECT_THROW(make_callable<1>(directions, 2, kBinary, sizeof(kBinary)), std::invalid_argument);
    auto child = make_callable<2>(directions, 2, kBinary, sizeof(kBinary));
    ASSERT_EQ(child.size(), 64 + sizeof(kBinary) + 2);
    child.pop_back();
    const int32_t id = 9;
    EXPECT_THROW(make_chip_callable(nullptr, 0, "orch", nullptr, 0, &id, &child, 1, ""), std::invalid_argument);
}

TEST(KernelEntryValidation, OnlyA5HostBuildGraphAcceptsWideCoreSignatures) {
    const int32_t ids[] = {5, 7};
    for (const auto &[tensors, scalars] : {std::pair{33, 5}, {1, 17}, {17, 16}, {41, 5}, {32, 0}, {16, 16}}) {
        SCOPED_TRACE(tensors);
        SCOPED_TRACE(scalars);
        std::vector<ArgDirection> sig(tensors, ArgDirection::IN);
        sig.insert(sig.end(), scalars, ArgDirection::SCALAR);
        const std::vector<uint8_t> children[] = {
            make_core_callable(nullptr, 0, kBinary, sizeof(kBinary)),
            make_core_callable(sig.data(), sig.size(), kBinary, sizeof(kBinary)),
        };
        const auto image = make_chip_callable(nullptr, 0, "orch", nullptr, 0, ids, children, 2, "");
        const auto *chip = reinterpret_cast<const ChipCallable *>(image.data());
        ASSERT_NO_THROW(validate_chip_callable_buffer(image.data(), image.size()));
        const int fixed = sig.size() > 32 || scalars > 16 ? PTO_RUNTIME_ERR_INVALID_ARGUMENT : 0;
        EXPECT_EQ(validate_kernel_callable_header(chip), fixed);
        EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), fixed);
        const auto check = [&](const char *platform, const char *runtime, int expected) {
            SCOPED_TRACE(platform);
            SCOPED_TRACE(runtime);
            const auto policy = core_signature_policy(platform, runtime);
            EXPECT_EQ(validate_kernel_callable_header(chip, CHIP_MAX_SIGNATURE_ARGS, policy), expected);
            EXPECT_EQ(validate_kernel_callable_image(chip, image.size(), CHIP_MAX_SIGNATURE_ARGS, policy), expected);
        };
        for (const char *platform : {"a5", "a5sim"}) {
            check(platform, "host_build_graph", 0);
            check(platform, "tensormap_and_ringbuffer", fixed);
        }
        for (const char *platform : {"a2a3", "a2a3sim", "a6", "wsesim"})
            check(platform, "host_build_graph", fixed);
    }
}

TEST(KernelEntryValidation, CoreDirectionTailMustFitBeforeSuccessorCcuOrImageEnd) {
    const int32_t ids[] = {0, 2};
    const std::vector<ArgDirection> sig(65, ArgDirection::INOUT);
    const auto child = make_core_callable(sig.data(), sig.size(), kBinary, sizeof(kBinary));
    const std::vector<uint8_t> children[] = {child, child};
    const auto validate = [](const void *raw, size_t size) {
        return validate_kernel_callable_image(raw, size, CHIP_MAX_SIGNATURE_ARGS, CoreSignaturePolicy::Variable);
    };
    auto image = make_chip_callable(nullptr, 0, "orch", nullptr, 0, ids, children, 2, "");
    ASSERT_EQ(validate(image.data(), image.size()), 0);
    for (size_t missing : {1u, 65u, 66u, 70u})
        EXPECT_EQ(validate(image.data(), image.size() - missing), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    image.back() = 4;
    EXPECT_EQ(validate(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    image.back() = static_cast<uint8_t>(ArgDirection::INOUT);
    auto *chip = reinterpret_cast<ChipCallable *>(image.data());
    auto &first = const_cast<CoreCallable &>(chip->child(0));
    for (int32_t count : {-1, INT32_MAX, 77}) {
        first.sig_count_ = count;
        EXPECT_EQ(validate(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }
    auto with_ccu = make_chip_callable(nullptr, 0, "orch", nullptr, 0, ids, children, 1, "", {{1, 2, 3}});
    ASSERT_EQ(validate(with_ccu.data(), with_ccu.size()), 0);
    chip = reinterpret_cast<ChipCallable *>(with_ccu.data());
    --chip->ccu_modules_offset_;
    ++chip->ccu_modules_size_;
    EXPECT_EQ(validate(with_ccu.data(), with_ccu.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(KernelEntryValidation, CallableImageRejectsOutOfRangeChildMetadata) {
    const auto child = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, kBinary, sizeof(kBinary));
    const int32_t child_id = 7;
    const std::vector<uint8_t> children[] = {child};
    auto image = make_chip_callable(nullptr, 0, "orch", nullptr, 0, &child_id, children, 1, "");
    auto *callable = reinterpret_cast<ChipCallable *>(image.data());
    callable->child_offsets_[0] = static_cast<uint32_t>(image.size());
    EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(KernelEntryValidation, CallableImageValidatesCcuPackageBeforeHashing) {
    auto valid = make_chip_callable(nullptr, 0, "orch", kBinary, sizeof(kBinary), nullptr, nullptr, 0, "", {{1, 2, 3}});
    ASSERT_EQ(validate_kernel_callable_image(valid.data(), valid.size()), 0);
    for (int variant = 0; variant < 6; ++variant) {
        SCOPED_TRACE(variant);
        auto image = valid;
        auto *callable = reinterpret_cast<ChipCallable *>(image.data());
        switch (variant) {
        case 0:
            ++callable->wire_version_and_flags_;
            break;
        case 1:
            callable->ccu_modules_offset_ = UINT32_MAX;
            break;
        case 2:
            callable->ccu_modules_size_ = UINT32_MAX;
            break;
        case 3:
            callable->ccu_modules_size_ = 0;
            break;
        case 4:
            image[offsetof(ChipCallable, storage_) + callable->ccu_modules_offset_] = 0;
            break;
        default:
            image.pop_back();
            break;
        }
        EXPECT_EQ(validate_kernel_callable_image(image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }
    auto forged = make_chip_callable(nullptr, 0, "orch", nullptr, 0, nullptr, nullptr, 0, "");
    auto *callable = reinterpret_cast<ChipCallable *>(forged.data());
    callable->ccu_modules_offset_ = UINT32_MAX;
    callable->ccu_modules_size_ = UINT32_MAX;
    EXPECT_EQ(validate_kernel_callable_image(forged.data(), forged.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(KernelEntryValidation, CallableImageValidatesPerChildBinaryAlignment) {
    std::vector<uint8_t> children[3] = {
        make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, kBinary, sizeof(kBinary), 16),
        make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, kBinary, sizeof(kBinary), 256),
        make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, kBinary, sizeof(kBinary), 4096),
    };
    const int32_t ids[3] = {0, 1, 2};
    const auto valid = make_chip_callable(nullptr, 0, "orch", kBinary, sizeof(kBinary), ids, children, 3, "");
    ASSERT_EQ(validate_kernel_callable_image(valid.data(), valid.size()), 0);

    for (uint32_t bad_align : {0u, 3u, 8u, 128u, CALLABLE_MAX_BINARY_ALIGN * 2u}) {
        auto mutated = valid;
        auto *callable = reinterpret_cast<ChipCallable *>(mutated.data());
        auto *child1 = reinterpret_cast<CoreCallable *>(callable->storage_ + callable->child_offsets_[1]);
        child1->binary_align_ = bad_align;
        EXPECT_EQ(validate_kernel_callable_image(mutated.data(), mutated.size()), PTO_RUNTIME_ERR_INVALID_ARGUMENT)
            << "bad_align=" << bad_align;
    }
}

}  // namespace
