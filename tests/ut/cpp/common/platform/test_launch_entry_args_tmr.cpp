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
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include "common/scheduler_profiling.h"
#include "launch_entry_args_fixture.h"

using namespace launch_entry_args_test;
// Everything below is about values only this runtime's descriptor carries.
#include "tensormap_and_ringbuffer/entry_args.h"
#include "tensormap_and_ringbuffer/launch_entry_admission.h"
#include "aicpu/runtime_launch_view.h"

namespace {
// A run's entry values, as a caller's ChipStorageTaskArgs would supply them.
ChipStorageTaskArgs entry_args(int32_t tensors, int32_t scalars, uint64_t scalar_seed) {
    ChipStorageTaskArgs args;
    for (int32_t i = 0; i < tensors; ++i) {
        ChipTensor t{};
        t.buffer.addr = 0x1000 + static_cast<uint64_t>(i);
        args.add_tensor(t);
    }
    for (int32_t i = 0; i < scalars; ++i)
        args.add_scalar(scalar_seed + static_cast<uint64_t>(i));
    return args;
}

PlatformEntryArgs entry_view(const KernelArgs &header) {
    RuntimeLaunchView owner;
    EXPECT_NE(owner.bind(header), nullptr);
    return owner.entry_args();
}
}  // namespace

TEST_F(LaunchEntryArgs, KernelPacketPreservesFirstInitializationAndUsesRunOwnedArguments) {
    auto args = entry_args(0, 1, 0x1111);
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(args);
    helper.args.run_result_epoch = 19;
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    const simpler::tmr::EntryCallableIdentity registered{3, 7, 0, 1};
    ASSERT_EQ(helper.prepare_entry_args(registered), 0);
    runtime.set_orch_args(entry_args(0, 1, 0x2222));
    ASSERT_EQ(publish(), 0);
    EXPECT_TRUE(slot.workers_initialized);
    EXPECT_EQ(rts.copies, 0);
    EXPECT_EQ(slot.runtime_upload_source, nullptr);
    auto copied = copy_launch();
    const auto &header = *static_cast<const KernelArgs *>(copied.data());
    EXPECT_EQ(header.run_result_data_base, 0u);
    EXPECT_EQ(header.run_result_epoch, 19u);
    EXPECT_EQ(header.runtime_descriptor_bytes, 192U);
    EXPECT_EQ(header.runtime_section.packet_bytes, copied.bytes);
    EXPECT_EQ(header.runtime_section.descriptor_offset, LAUNCH_ENVELOPE_HEADER_BYTES);
    EXPECT_EQ(copied.bytes, runtime_launch_payload_offset(header.runtime_descriptor_bytes) + sizeof(uint64_t));
    const auto view = entry_view(header);
    RuntimeLaunchView owner;
    const auto *resident = owner.bind(header);
    ASSERT_NE(resident, nullptr);
    simpler::tmr::EntryArgsStorage decoded{};
    ASSERT_TRUE(simpler::tmr::admit_launch_entry(*resident, view, registered, header.run_result_epoch, &decoded));
    EXPECT_EQ(decoded.scalar(0), 0x1111U);
    auto next_occupant = registered;
    ++next_occupant.generation;
    EXPECT_FALSE(simpler::tmr::admit_launch_entry(*resident, view, next_occupant, 19, &decoded));
    EXPECT_FALSE(simpler::tmr::admit_launch_entry(*resident, view, registered, 20, &decoded));
    EXPECT_FALSE(simpler::tmr::admit_launch_entry(*resident, view, registered, 0, &decoded));
    EXPECT_EQ(decoded.scalar(0), 0x1111U);
    Handshake report{};
    report.aicore_done = 1;
    report.report_epoch = header.run_result_epoch - 1;
    EXPECT_FALSE(aicore_report_accepted(&report, header.run_result_epoch));
    report.report_epoch = header.run_result_epoch;
    EXPECT_TRUE(aicore_report_accepted(&report, header.run_result_epoch));
}

TEST_F(LaunchEntryArgs, EmptyInvocationCarriesOnlyTheDescriptor) {
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(entry_args(0, 0, 0));
    helper.args.run_result_epoch = 19;
    const simpler::tmr::EntryCallableIdentity identity{3, 7, 0, 0};
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    ASSERT_EQ(helper.prepare_entry_args(identity), 0);
    ASSERT_EQ(publish(), 0);
    auto copied = copy_launch();
    const auto &header = *static_cast<const KernelArgs *>(copied.data());
    EXPECT_EQ(copied.bytes, runtime_launch_payload_offset(header.runtime_descriptor_bytes));
    RuntimeLaunchView owner;
    const auto *local = owner.bind(header);
    ASSERT_NE(local, nullptr);
    simpler::tmr::EntryArgsStorage decoded{};
    ASSERT_TRUE(simpler::tmr::admit_launch_entry(*local, owner.entry_args(), identity, 19, &decoded));
    EXPECT_EQ(decoded.tensor_count(), 0);
    EXPECT_EQ(decoded.scalar_count(), 0);
}

TEST_F(LaunchEntryArgs, KernelPacketRejectsUndeclaredScalarBeforePublication) {
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(entry_args(0, 1, 73));
    helper.args.run_result_epoch = 19;
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    EXPECT_EQ(helper.prepare_entry_args({3, 7, 0, 0}), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(rts.copies, 0);
    ASSERT_EQ(helper.prepare_entry_args({3, 7, 0, 1}), 0);
    EXPECT_EQ(publish(), 0);
}

TEST_F(LaunchEntryArgs, InvalidLaterTensorCannotAuthorizePublicationOfPartialTail) {
    std::array<float, 4> backing{};
    const uint32_t shape[]{4};
    ChipStorageTaskArgs arguments;
    auto tensor = make_tensor_external(backing.data(), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE);
    arguments.add_tensor(tensor);
    tensor.address_space = AddressSpace::HOST;
    arguments.add_tensor(tensor);
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(arguments);
    helper.args.run_result_epoch = 19;
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    EXPECT_EQ(helper.prepare_entry_args({3, 7, 2, 0}), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(publish(), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(helper.launch_payload(), nullptr);
    EXPECT_EQ(rts.copies, 0);
}

TEST_F(LaunchEntryArgs, KernelPacketBorrowsCallerTensorDataWithoutHostInputRelocations) {
    std::array<float, 4> caller_data{1, 2, 3, 4};
    const uint32_t shape[] = {4};
    ChipTensor tensor{};
    tensor.init_external(caller_data.data(), sizeof(caller_data), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE);
    ChipStorageTaskArgs incoming;
    incoming.add_tensor(tensor);
    incoming.add_scalar(73);
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(incoming);
    helper.args.run_result_epoch = 19;
    const simpler::tmr::EntryCallableIdentity identity{3, 7, 1, 1};
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    ASSERT_EQ(helper.prepare_entry_args(identity), 0);
    ASSERT_EQ(helper.publish_runtime_args(this, rts.sink), 0);
    auto copied = copy_launch();
    const auto &header = *static_cast<const KernelArgs *>(copied.data());
    const auto view = entry_view(header);
    RuntimeLaunchView owner;
    const auto *local = owner.bind(header);
    ASSERT_NE(local, nullptr);
    simpler::tmr::EntryArgsStorage decoded{};
    ASSERT_TRUE(simpler::tmr::admit_launch_entry(*local, view, identity, 19, &decoded));
    EXPECT_EQ(decoded.tensor(0).buffer.addr, reinterpret_cast<uint64_t>(caller_data.data()));
    EXPECT_EQ(decoded.scalar(0), 73U);
    EXPECT_EQ(caller_data, (std::array<float, 4>{1, 2, 3, 4}));
    EXPECT_EQ(slot.runtime_upload_source, nullptr);
    EXPECT_EQ(allocator.committed_bytes(), sizeof(RuntimeSharedState));
    EXPECT_EQ(rts.copies, 0);
}

TEST_F(LaunchEntryArgs, RuntimeSectionSurvivesPacketMoveAndRejectsInvalidFraming) {
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(entry_args(0, 1, 73));
    helper.args.run_result_epoch = 19;
    const simpler::tmr::EntryCallableIdentity identity{3, 7, 0, 1};
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    ASSERT_EQ(helper.prepare_entry_args(identity), 0);
    ASSERT_EQ(publish(), 0);
    const auto copied = copy_launch();
    std::vector<RtsLaunchCopy::Block> storage((copied.bytes + 8 + 63) / 64);
    auto *packet = reinterpret_cast<unsigned char *>(storage.data()) + 8;
    std::memcpy(packet, copied.data(), copied.bytes);
    auto &header = *reinterpret_cast<KernelArgs *>(packet);
    RuntimeLaunchView owner;
    Runtime *local = owner.bind(header);
    ASSERT_NE(local, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(local) % 64, 0U);
    const auto view = entry_view(header);
    simpler::tmr::EntryArgsStorage decoded{};
    ASSERT_TRUE(simpler::tmr::admit_launch_entry(*local, view, identity, 19, &decoded));
    EXPECT_EQ(decoded.scalar(0), 73U);

    const KernelArgs valid = header;
    for (uint32_t offset : {0u, view.offset, valid.runtime_section.descriptor_offset - 1, UINT32_MAX}) {
        header.runtime_section.descriptor_offset = offset;
        EXPECT_EQ(owner.bind(header), nullptr) << offset;
    }
    header = valid;
    --header.runtime_section.packet_bytes;
    EXPECT_EQ(owner.bind(header), nullptr);
    header = valid;
    --header.runtime_descriptor_bytes;
    EXPECT_EQ(owner.bind(header), nullptr);
    header = valid;
    const auto *descriptor =
        static_cast<const unsigned char *>(copied.data()) + valid.runtime_section.descriptor_offset;
    auto *moved_descriptor = packet + valid.runtime_section.descriptor_offset;
    uint32_t invalid = UINT32_MAX;
    std::memcpy(moved_descriptor + offsetof(DeviceRuntimeLaunchDesc, entry_tensor_count_), &invalid, sizeof(invalid));
    EXPECT_EQ(owner.bind(header), nullptr);
    std::memcpy(moved_descriptor, descriptor, valid.runtime_descriptor_bytes);
    invalid = static_cast<uint32_t>(EntryArgsSource::Descriptor);
    std::memcpy(moved_descriptor + offsetof(DeviceRuntimeLaunchDesc, entry_args_source_), &invalid, sizeof(invalid));
    EXPECT_EQ(owner.bind(header), nullptr);
    std::memcpy(moved_descriptor, descriptor, valid.runtime_descriptor_bytes);
    const size_t generation_offset =
        header.runtime_section.descriptor_offset + offsetof(DeviceRuntimeLaunchDesc, callable_generation_);
    const uint64_t wrong_generation = identity.generation + 1;
    std::memcpy(packet + generation_offset, &wrong_generation, sizeof(wrong_generation));
    local = owner.bind(header);
    ASSERT_NE(local, nullptr);
    EXPECT_FALSE(simpler::tmr::admit_launch_entry(*local, view, identity, 19, &decoded));
    EXPECT_EQ(decoded.scalar(0), 73U);
}

TEST_F(LaunchEntryArgs, KernelDescriptorCannotPublishWithoutItsValidatedInvocation) {
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(entry_args(0, 1, 73));
    helper.args.run_result_epoch = 19;
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    EXPECT_EQ(publish(), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(helper.runtime_args_published());
    EXPECT_EQ(helper.launch_payload(), nullptr);
    EXPECT_EQ(rts.copies, 0);
    ASSERT_EQ(helper.prepare_entry_args({3, 7, 0, 1}), 0);
    ASSERT_EQ(publish(), 0);
}

TEST_F(LaunchEntryArgs, TheDescriptorsWireOffsetsAreFixed) {
    // A5 carries the CCU workspace between the thread count and affinity list.
    const size_t ccu_bytes = std::strcmp(CHIP_SWIMLANE_ARCHITECTURE_NAME, "a5") == 0 ? sizeof(uint64_t) : 0;
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, entry_tensor_count_), 124U + ccu_bytes);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, entry_scalar_count_), 128U + ccu_bytes);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, entry_args_source_), 132U + ccu_bytes);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, chip_swimlane_level), 136U + ccu_bytes);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, pmu_event_type), 140U + ccu_bytes);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, dump_args_level), 144U + ccu_bytes);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, orch_args_storage_), 192U);
    EXPECT_LT(
        offsetof(DeviceRuntimeLaunchDesc, shared_state_addr), offsetof(DeviceRuntimeLaunchDesc, orch_args_storage_)
    );
    EXPECT_EQ(sizeof(simpler::tmr::EntryArgsStorage), 33856U);
    EXPECT_EQ(
        offsetof(DeviceRuntimeLaunchDesc, entry_tensor_count_), runtime_launch_entry_args_plan(runtime).control_offset
    );
}

TEST_F(LaunchEntryArgs, CountsPastCapacityFailPrepareWithoutAllocatingOrCopying) {
    // Reachable only by writing the descriptor past what both builders allow:
    // ChipStorageTaskArgs::add_tensor and EntryArgsStorage::add_tensor each
    // throw at capacity, so this stands in for a corrupted descriptor.
    runtime.dev.orch_args_storage_.tensor_count_ = CHIP_MAX_TENSOR_ARGS + 1;

    const auto plan = runtime_launch_entry_args_plan(runtime);
    EXPECT_TRUE(plan.supported) << "the runtime has a launch route; it is the counts that are wrong";
    EXPECT_FALSE(plan.counts_valid);

    EXPECT_EQ(prepare(), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(rts.copies, 0);
    EXPECT_EQ(slot.shared_state, nullptr);
    EXPECT_FALSE(helper.runtime_args_prepared());
    EXPECT_FALSE(helper.runtime_args_published());
    EXPECT_EQ(helper.launch_payload(), nullptr);

    runtime.dev.orch_args_storage_.tensor_count_ = 0;
    EXPECT_EQ(prepare(), 0) << "a valid descriptor still prepares on the same slot";
}

TEST_F(LaunchEntryArgs, CapturedKernelDescriptorDoesNotDependOnLaterEagerPreparation) {
    runtime.set_aicpu_thread_num(3);
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(publish_for_launch(helper, this, rts.sink), 0);
    EXPECT_EQ(rts.copies, 0);
    auto captured = copy_launch();
    RuntimeLaunchView view;
    const auto &captured_header = *static_cast<const KernelArgs *>(captured.data());
    auto *descriptor = view.bind(captured_header);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->get_aicpu_thread_num(), 3);
    helper.release_run_view();
    runtime.set_aicpu_thread_num(5);
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(publish(), 0);
    auto eager = copy_launch();
    descriptor = view.bind(*static_cast<const KernelArgs *>(eager.data()));
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->get_aicpu_thread_num(), 5);
    descriptor = view.bind(captured_header);
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->get_aicpu_thread_num(), 3);
    EXPECT_EQ(rts.copies, 0);
}

TEST_F(LaunchEntryArgs, ProgramRegistrationAcceptsActualScalarOnlyArgumentsButKernelRemainsExact) {
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(entry_args(0, 14, 73));
    helper.args.run_result_epoch = 19;
    const simpler::tmr::EntryCallableIdentity program{
        3, 7, TMR_UNCONSTRAINED_ENTRY_COUNT, TMR_UNCONSTRAINED_ENTRY_COUNT
    };
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    EXPECT_EQ(helper.prepare_entry_args({3, 7, 0, 0}), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    ASSERT_EQ(helper.prepare_entry_args(program), 0);
    ASSERT_EQ(publish(), 0);
    auto copied = copy_launch();
    const auto &header = *static_cast<const KernelArgs *>(copied.data());
    RuntimeLaunchView owner;
    const auto *resident = owner.bind(header);
    ASSERT_NE(resident, nullptr);
    const auto view = owner.entry_args();
    simpler::tmr::EntryArgsStorage output{};
    EXPECT_FALSE(simpler::tmr::admit_launch_entry(*resident, view, {3, 7, 0, 0}, 19, &output));
    EXPECT_FALSE(
        simpler::tmr::admit_launch_entry(*resident, view, {3, 7, TMR_UNCONSTRAINED_ENTRY_COUNT, 14}, 19, &output)
    );
    EXPECT_EQ(output.scalar_count(), 0);
    ASSERT_TRUE(simpler::tmr::admit_launch_entry(*resident, view, program, 19, &output));
    ASSERT_EQ(output.scalar_count(), 14);
    for (int i = 0; i < 14; ++i)
        EXPECT_EQ(output.scalar(i), 73u + i);
    EXPECT_FALSE(
        simpler::tmr::admit_launch_entry(
            *resident, view, {3, 8, TMR_UNCONSTRAINED_ENTRY_COUNT, TMR_UNCONSTRAINED_ENTRY_COUNT}, 19, &output
        )
    );
    EXPECT_FALSE(simpler::tmr::admit_launch_entry(*resident, view, program, 20, &output));
}

TEST_F(LaunchEntryArgs, ProgramPreservesSeparateTensorAndScalarCapacities) {
    ChipStorageTaskArgs args;
    const uint32_t shape[]{0};
    for (int i = 0; i < CHIP_MAX_TENSOR_ARGS; ++i) {
        ChipTensor t{};
        t.init_external(nullptr, 0, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE);
        args.add_tensor(t);
    }
    for (int i = 0; i < CHIP_MAX_SCALAR_ARGS; ++i)
        args.add_scalar(i);
    runtime.set_active_callable_id(3);
    runtime.set_orch_args(args);
    helper.args.run_result_epoch = 19;
    const simpler::tmr::EntryCallableIdentity program{
        3, 7, TMR_UNCONSTRAINED_ENTRY_COUNT, TMR_UNCONSTRAINED_ENTRY_COUNT
    };
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    ASSERT_EQ(helper.prepare_entry_args(program), 0);
    ASSERT_EQ(publish(), 0);
    auto copied = copy_launch();
    const auto &header = *static_cast<const KernelArgs *>(copied.data());
    RuntimeLaunchView owner;
    const auto *resident = owner.bind(header);
    ASSERT_NE(resident, nullptr);
    simpler::tmr::EntryArgsStorage output{};
    ASSERT_TRUE(simpler::tmr::admit_launch_entry(*resident, owner.entry_args(), program, 19, &output));
    EXPECT_EQ(output.tensor_count(), CHIP_MAX_TENSOR_ARGS);
    EXPECT_EQ(output.scalar_count(), CHIP_MAX_SCALAR_ARGS);
    EXPECT_EQ(output.scalar(CHIP_MAX_SCALAR_ARGS - 1), uint64_t(CHIP_MAX_SCALAR_ARGS - 1));
}

TEST_F(LaunchEntryArgs, PatchPrebuiltArenaUploadGenUpdatesOnlySupportedDescriptors) {
    EXPECT_EQ(helper.patch_prebuilt_arena_upload_gen(11), PTO_RUNTIME_ERR_INVALID_STATE);

    runtime.set_active_callable_id(3);
    runtime.set_orch_args(entry_args(0, 1, 73));
    helper.args.run_result_epoch = 19;
    const auto plan = runtime_launch_entry_args_plan(runtime);
    const bool expect_supported = std::strcmp(CHIP_SWIMLANE_ARCHITECTURE_NAME, "a2a3") == 0;
    EXPECT_EQ(plan.arena_upload_gen_offset, expect_supported ? 168U : 0U);

    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    ASSERT_EQ(helper.prepare_entry_args({3, 7, 0, 1}), 0);
    unsigned char before_patch[RUNTIME_LAUNCH_DESCRIPTOR_BYTES]{};
    ASSERT_TRUE(helper.read_aicore_descriptor(before_patch));
    ASSERT_EQ(helper.patch_prebuilt_arena_upload_gen(42), 0);
    unsigned char after_patch[RUNTIME_LAUNCH_DESCRIPTOR_BYTES]{};
    ASSERT_TRUE(helper.read_aicore_descriptor(after_patch));
    if (plan.arena_upload_gen_offset == 0) {
        EXPECT_EQ(std::memcmp(before_patch, after_patch, sizeof(before_patch)), 0);
    }
    ASSERT_EQ(publish(), 0);
    EXPECT_EQ(helper.patch_prebuilt_arena_upload_gen(99), PTO_RUNTIME_ERR_INVALID_STATE);

    if (plan.arena_upload_gen_offset != 0) {
        auto copied = copy_launch();
        const auto &header = *static_cast<const KernelArgs *>(copied.data());
        RuntimeLaunchView owner;
        const auto *resident = owner.bind(header);
        ASSERT_NE(resident, nullptr);
        uint64_t decoded_gen = 0;
        std::memcpy(
            &decoded_gen, reinterpret_cast<const char *>(resident) + plan.arena_upload_gen_offset, sizeof(decoded_gen)
        );
        EXPECT_EQ(decoded_gen, 42U);
    }
}
