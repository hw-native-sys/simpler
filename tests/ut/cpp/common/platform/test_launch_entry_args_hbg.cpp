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
#include <atomic>
#include <future>
#include <mutex>
#include <thread>
#include <vector>
#include <cstddef>
#include <cstring>
#include "aicpu/hbg_execution_image.h"
#include "aicpu/runtime_launch_view.h"
#include "common/aicore_runtime_packet.h"
#include "launch_entry_args_fixture.h"
#include "host/prepared_run_resources.h"
#include "utils/host_tensor_transfers.h"
#include "utils/program_tensor_args.h"

using namespace launch_entry_args_test;
TEST_F(LaunchEntryArgs, DescriptorLayoutKeepsSharedStateAsAnExternalAddress) {
    EXPECT_EQ(sizeof(DeviceRuntimeLaunchDesc), 256U);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, ccu_workspace_addr), 80U);
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, sm_image_bytes), 216U);
    EXPECT_LT(offsetof(DeviceRuntimeLaunchDesc, shared_state_addr), sizeof(DeviceRuntimeLaunchDesc));
}

TEST_F(LaunchEntryArgs, AnAbsentLaunchRouteIsNotAnInvalidCount) {
    const auto plan = runtime_launch_entry_args_plan(runtime);
    EXPECT_FALSE(plan.supported);
    EXPECT_TRUE(plan.counts_valid);
    EXPECT_EQ(prepare(), 0) << "nothing here fails a prepare";
}

TEST_F(LaunchEntryArgs, PublishedGenerationFollowsTheSharedStateAllocation) {
    // A snapshot of the host Runtime alone cannot identify the slot's device allocation.
    runtime.dev.scheduler_bootstrap.shared_state_generation = 0;
    uint64_t first_generation = 0;
    for (int run = 0; run < 3; ++run) {
        if (run == 2) {
            helper.release_run_view();
            ASSERT_EQ(release_slot_persistent_args(slot, allocator), 0);
            EXPECT_EQ(slot.shared_state_generation, 0U);
        }
        ASSERT_EQ(run_once(), 0);
        ASSERT_NE(slot.shared_state_generation, 0U);
        if (run == 0) first_generation = slot.shared_state_generation;
        if (run == 1) EXPECT_EQ(slot.shared_state_generation, first_generation);
        if (run == 2) EXPECT_NE(slot.shared_state_generation, first_generation);

        auto packet = copy_launch();
        RuntimeLaunchView view;
        const auto *device = view.bind(*static_cast<const KernelArgs *>(packet.data()));
        ASSERT_NE(device, nullptr);
        EXPECT_EQ(device->dev.shared_state_addr, reinterpret_cast<uint64_t>(slot.shared_state));
        EXPECT_EQ(device->dev.scheduler_bootstrap.shared_state_generation, slot.shared_state_generation);
        EXPECT_EQ(runtime.dev.scheduler_bootstrap.shared_state_generation, 0U);
    }
}

TEST_F(LaunchEntryArgs, PacketCalendarSharesRejectionSlotsWithBothKernelsAndStartupAbort) {
    alignas(64) std::array<unsigned char, 256> image{}, working{};
    const HostMetadataRegion region{working.data(), image.data(), image.size(), true};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1, true), 0);
    auto &bootstrap = runtime.dev.scheduler_bootstrap;
    EXPECT_EQ(bootstrap.packet_calendar_offset, 0U);
    EXPECT_EQ(bootstrap.packet_requires_mix_init, 0U);
    runtime.set_aicpu_launch_count(1);
    helper.args.regs = 1;
    bootstrap.packet_calendar_offset = HBG_SNAPSHOT_HEADER_BYTES;
    bootstrap.packet_requires_mix_init = 1;
    slot.scheduler_timeout_ms = 45000;
    ASSERT_EQ(prepare(), 0);
    constexpr uint64_t control_slots = 0x12340000;
    runtime.publish_scheduler_bootstrap(0, 0, 0, control_slots);
    EXPECT_EQ(bootstrap.packet_calendar_offset, 0U);
    EXPECT_EQ(bootstrap.packet_requires_mix_init, 0U);
    ASSERT_EQ(publish(), 0);

    auto packet = copy_launch();
    auto *args = static_cast<KernelArgs *>(packet.data());
    RuntimeLaunchView view;
    const auto *device = view.bind(*args);
    ASSERT_NE(device, nullptr);
    const auto *shared = reinterpret_cast<const unsigned char *>(slot.shared_state);
    const auto *slots = shared + offsetof(RuntimeSharedState, rejected_exit);
    const auto address = reinterpret_cast<uint64_t>(slots);
    EXPECT_EQ(device->dev.scheduler_bootstrap.packet_calendar_offset, HBG_SNAPSHOT_HEADER_BYTES);
    EXPECT_EQ(device->dev.scheduler_bootstrap.packet_requires_mix_init, 1U);
    EXPECT_EQ(device->dev.scheduler_bootstrap.packet_timeout_ms, 45000);
    EXPECT_EQ(device->dev.scheduler_bootstrap.rejected_exit_address, address);
    AicoreRuntimePacket core{};
    ASSERT_TRUE(helper.read_aicore_descriptor(core.descriptor));
    EXPECT_EQ(std::memcmp(core.descriptor, &device->dev, sizeof(core.descriptor)), 0);
    for (size_t i = 0; i < sizeof(RuntimeSharedState::rejected_exit); ++i)
        ASSERT_EQ(slots[i], 0U);
    EXPECT_EQ(shared[offsetof(RuntimeSharedState, teardown_gates)], kDeviceMark);

    --args->runtime_section.packet_bytes;
    EXPECT_EQ(view.bind(*args), nullptr);
    ASSERT_NE(view.control_for_rejection(), nullptr);
    EXPECT_EQ(view.control_for_rejection()->dev.scheduler_bootstrap.rejected_exit_address, address);

    ASSERT_EQ(run_once(), 0);
    auto ordinary = copy_launch();
    const auto *next = view.bind(*static_cast<const KernelArgs *>(ordinary.data()));
    ASSERT_NE(next, nullptr);
    EXPECT_EQ(next->dev.scheduler_bootstrap.rejected_exit_address, control_slots);
    EXPECT_EQ(next->dev.scheduler_bootstrap.packet_timeout_ms, 0);
    EXPECT_EQ(rts.shared_initializations, 1);
    EXPECT_EQ(rts.copies, 0);
}

TEST_F(LaunchEntryArgs, RuntimeDescriptorPrecedesGraphImageInTheSamePackage) {
    std::array<unsigned char, 128> graph_image{};
    graph_image.fill(0x3b);
    runtime.publish_graph_section(GraphSectionSource::LaunchEnvelope, 0, graph_image.size());
    ASSERT_EQ(stage_graph_section(slot, graph_image.data(), graph_image.size()), 0);
    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    ASSERT_EQ(helper.publish_runtime_args(this, rts.sink), 0);
    auto copied = copy_launch();
    const auto header = copied.header();
    const auto *bytes = static_cast<const unsigned char *>(copied.data());
    RuntimeLaunchView view;
    const auto *local = view.bind(*static_cast<const KernelArgs *>(copied.data()));
    ASSERT_NE(local, nullptr);
    EXPECT_EQ(view.execution_image(), nullptr);
    const auto *desc = &local->dev;
    EXPECT_EQ(desc->graph_section_base, 0U);
    EXPECT_EQ(desc->graph_section_bytes, graph_image.size());
    EXPECT_EQ(desc->graph_section_source, static_cast<uint32_t>(GraphSectionSource::LaunchEnvelope));
    EXPECT_EQ(std::memcmp(bytes + desc->graph_section_offset, graph_image.data(), graph_image.size()), 0);
    EXPECT_EQ(header.runtime_section.descriptor_offset, LAUNCH_ENVELOPE_HEADER_BYTES);
    EXPECT_EQ(desc->graph_section_offset, runtime_launch_payload_offset(header.runtime_descriptor_bytes));
    EXPECT_EQ(desc->shared_state_addr, reinterpret_cast<uint64_t>(slot.shared_state));
    EXPECT_EQ(rts.copies, 0);
    graph_image.fill(0);
    EXPECT_EQ(bytes[desc->graph_section_offset], 0x3b);
}

TEST_F(LaunchEntryArgs, DeviceSnapshotRestoresMetadataAndImageFromOnePrivateUpload) {
    constexpr size_t header = 128;
    std::array<unsigned char, 3 * header> image{};
    image.fill(0x37);
    image[header] = 0x64;
    const auto expected = image;
    alignas(header) decltype(image) working{};
    uint64_t metadata = 123;
    uint64_t target = 0;
    const HostMetadataRegion regions[] = {
        {&target, &metadata, sizeof(metadata)}, {working.data(), image.data(), image.size(), true}
    };
    ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2, true), 0);
    ASSERT_EQ(prepare(), 0);
    image.fill(0);
    metadata = 0;
    int uploads = 0;
    auto upload = [&](void *device, const void *host, size_t bytes, bool &pending) {
        EXPECT_FALSE(pending);
        EXPECT_EQ(bytes, expected.size());
        ++uploads;
        std::memcpy(device, host, bytes);
        return 0;
    };
    ASSERT_EQ(helper.prepare_device_snapshot(upload), 0);
    EXPECT_NE(helper.prepare_device_snapshot(upload), 0);
    EXPECT_EQ(uploads, 1);
    rts.recording = true;
    ASSERT_EQ(publish(), 0);
    ASSERT_EQ(rts.copies, 2);
    ASSERT_EQ(rts.device_copies.size(), 2U);
    EXPECT_EQ(rts.device_copies.front().target, &target);
    EXPECT_EQ(rts.device_copies.back().target, working.data() + header);
    EXPECT_EQ(rts.device_copies.back().bytes, image.size() - header);
    auto packet = copy_launch();
    RuntimeLaunchView view;
    ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(packet.data())), nullptr);
    ASSERT_NE(view.execution_image(), nullptr);
    EXPECT_EQ(static_cast<const HbgExecutionImage *>(view.execution_image())->bytes, header);
    EXPECT_EQ(static_cast<const HbgExecutionImage *>(view.execution_image())->mutable_prefix_bytes, header);
    std::memset(slot.runtime_upload_source, 0, slot.runtime_upload_bytes);
    auto noop = [](const void *, size_t) {};
    for (int replay = 0; replay < 3; ++replay) {
        working.fill(kDeviceMark);
        target = 0;
        for (const auto &copy : rts.device_copies)
            std::memcpy(copy.target, copy.source, copy.bytes);
        EXPECT_EQ(working[0], kDeviceMark);
        ASSERT_EQ(restore_hbg_execution_image(view.execution_image(), view.execution_image_bytes(), noop, noop), 0);
        EXPECT_EQ(working, expected);
        EXPECT_EQ(target, 123U);
    }
    // A later lane-managed bind can reuse the slot but must publish its own values.
    rts.recording = false;
    metadata = 456;
    ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2, true), 0);
    ASSERT_EQ(run_once(), 0);
    EXPECT_EQ(target, metadata);
    auto ordinary = copy_launch();
    ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(ordinary.data())), nullptr);
    ASSERT_NE(view.execution_image(), nullptr);
    EXPECT_EQ(static_cast<const HbgExecutionImage *>(view.execution_image())->bytes, image.size());
}

TEST_F(LaunchEntryArgs, ReferencedImageStaysInThePacketWhileOnlyPrerequisitesReplayFromDevice) {
    constexpr size_t prefix = HBG_SNAPSHOT_HEADER_BYTES;
    // The prerequisite starts just beyond the working prefix. The remaining
    // image bytes have no allocation here and must stay in the RTS packet.
    alignas(prefix) std::array<uint64_t, prefix / sizeof(uint64_t) + 1> working{};
    const uint64_t prerequisite = 42;
    const HbgImageReference ref{reinterpret_cast<uint64_t>(&working[1]), prefix};
    constexpr size_t image_bytes = 3 * prefix;
    std::array<uint64_t, image_bytes / sizeof(uint64_t)> image{};
    image.front() = 0x37;
    image.back() = 0x64;
    auto owner = std::make_shared<RuntimeImageStorage>();
    void *base = nullptr;
    RuntimeImagePacketLayout layout{};
    ASSERT_TRUE(RuntimeImagePacketLayout::make(RUNTIME_LAUNCH_DESCRIPTOR_BYTES, 0, image_bytes, 1, layout));
    ASSERT_EQ(owner->acquire(layout.packet_bytes, HBG_IMAGE_ALIGNMENT, &base), 0);
    owner->packet_base = static_cast<std::byte *>(base);
    owner->packet_layout = layout;
    owner->image_bytes = image_bytes;
    auto *data = owner->packet_base + layout.data_offset;
    std::memcpy(data, image.data(), image_bytes);
    HbgImageRelocation relocation{prefix, 2 * prefix};
    const HostMetadataRegion regions[] = {
        {&working.back(), &prerequisite, sizeof(prerequisite)},
        {working.data(), data, image_bytes, true, prefix, &ref, 1, &relocation, 1}
    };
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&regions[1], 1, true, nullptr, owner), 0);
    EXPECT_EQ(slot.staged_launch_metadata.snapshot_bytes(), 0U);
    ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2, true, nullptr, owner), 0);
    relocation = {};
    owner.reset();
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(
        helper.prepare_device_snapshot([](void *device, const void *host, size_t bytes, bool &) {
            EXPECT_EQ(bytes, HBG_SNAPSHOT_HEADER_BYTES);
            std::memcpy(device, host, bytes);
            return 0;
        }),
        0
    );
    rts.recording = true;
    ASSERT_EQ(publish(), 0);
    EXPECT_EQ(helper.launch_payload(), base);
    ASSERT_EQ(rts.copies, 1);
    ASSERT_EQ(rts.device_copies.size(), 1U);
    const auto &copy = rts.device_copies.front();
    ASSERT_EQ(copy.target, &working.back());
    ASSERT_EQ(copy.bytes, sizeof(prerequisite));
    auto packet = copy_launch();
    RuntimeLaunchView view;
    ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(packet.data())), nullptr);
    const auto *binding = static_cast<const HbgExecutionImage *>(view.execution_image());
    ASSERT_NE(binding, nullptr);
    ASSERT_EQ(binding->bytes, image_bytes);
    ASSERT_EQ(binding->mutable_prefix_bytes, prefix);
    ASSERT_EQ(binding->reference_count, 1U);
    const auto *source = reinterpret_cast<const unsigned char *>(binding + 1);
    image[prefix / sizeof(uint64_t)] = reinterpret_cast<uint64_t>(source + 2 * prefix);
    EXPECT_EQ(std::memcmp(source, image.data(), image_bytes), 0);
    std::memset(slot.runtime_upload_source, 0, slot.runtime_upload_bytes);
    auto noop = [](const void *, size_t) {};
    for (uint64_t poison : {7U, 13U}) {
        working.fill(poison);
        std::memcpy(copy.target, copy.source, copy.bytes);
        EXPECT_EQ(working.front(), poison);
        ASSERT_EQ(restore_calendar_execution_image(binding, view.execution_image_bytes(), noop, noop), 0);
        EXPECT_EQ(working.front(), image.front());
        EXPECT_EQ(working[1], reinterpret_cast<uint64_t>(source + prefix));
        EXPECT_EQ(working.back(), prerequisite);
        EXPECT_EQ(std::memcmp(source, image.data(), image_bytes), 0);
    }
}

TEST_F(LaunchEntryArgs, ImagePointersFollowEachRtsPacketAfterGraphAndHelperMove) {
    constexpr uint32_t prefix = HBG_SNAPSHOT_HEADER_BYTES;
    alignas(64) std::array<unsigned char, prefix> working{};
    std::array<unsigned char, 3 * prefix> image{};
    std::array<unsigned char, 2 * prefix> graph{};
    const HbgImageReference ref{reinterpret_cast<uint64_t>(working.data()), prefix};
    const HbgImageRelocation relocation{prefix + 8, 2 * prefix};
    const HostMetadataRegion region{working.data(), image.data(), image.size(), true, prefix, &ref, 1, &relocation, 1};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1, true), 0);
    runtime.publish_graph_section(GraphSectionSource::LaunchEnvelope, 0, graph.size());
    ASSERT_EQ(stage_graph_section(slot, graph.data(), graph.size()), 0);
    ASSERT_EQ(run_once(), 0);
    auto a = copy_launch();
    auto b = copy_launch();
    KernelArgsHelper moved(std::move(helper));
    ASSERT_EQ(moved.launch_relocations().size(), 1U);
    const auto &rel = moved.launch_relocations().front();
    for (const auto *packet : {&a, &b}) {
        RuntimeLaunchView view;
        ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(packet->data())), nullptr);
        const auto *data = static_cast<const unsigned char *>(view.execution_image()) + sizeof(HbgExecutionImage);
        const size_t offset = data - static_cast<const unsigned char *>(packet->data());
        EXPECT_EQ(rel.addrOffset, offset + relocation.addr_offset);
        EXPECT_EQ(rel.dataOffset, offset + relocation.data_offset);
        uint64_t pointer = 0;
        std::memcpy(&pointer, data + relocation.addr_offset, sizeof(pointer));
        EXPECT_EQ(pointer, reinterpret_cast<uint64_t>(data + relocation.data_offset));
    }
    moved.release_run_view();
    EXPECT_TRUE(moved.launch_relocations().empty());
}

TEST_F(LaunchEntryArgs, RejectsInvalidImageRelocationsBeforePublication) {
    uint64_t working = 0;
    unsigned char image[31]{};
    const HbgImageReference ref{reinterpret_cast<uint64_t>(&working), 8};
    HbgImageRelocation rel{8, 16};
    HostMetadataRegion region{&working, image, sizeof(image), true, 8, &ref, 1, &rel, 1};
    auto &metadata = slot.staged_launch_metadata;
    ASSERT_EQ(metadata.prepare(&region, 1, true), 0);
    constexpr HbgImageRelocation invalid[] = {{0, 16}, {9, 16}, {24, 16}, {8, 0}, {8, sizeof(image)}};
    for (auto entry : invalid) {
        rel = entry;
        EXPECT_EQ(metadata.prepare(&region, 1, true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }
    rel = {8, 16};
    region.relocation_count = UINT16_MAX + 1U;
    EXPECT_EQ(metadata.prepare(&region, 1, true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    region.relocation_count = 1;
    region.relocations = nullptr;
    EXPECT_EQ(metadata.prepare(&region, 1, true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    const auto retained = metadata.execution_image();
    ASSERT_EQ(retained.relocation_count, 1U);
    EXPECT_EQ(retained.relocations[0].addr_offset, 8U);
}

TEST_F(LaunchEntryArgs, DeviceSnapshotKeepsUnsupportedImagesInThePacket) {
    alignas(128) std::array<unsigned char, 512> working{};
    decltype(working) source{};
    uint64_t field = 0;
    const HbgImageReference ref{reinterpret_cast<uint64_t>(&field), 0};
    const HbgImageReference in_prefix{reinterpret_cast<uint64_t>(working.data() + 8), 448};
    const HbgImageReference past_prefix{reinterpret_cast<uint64_t>(working.data() + 128), 448};
    for (const HostMetadataRegion &image : std::vector<HostMetadataRegion>{
             {working.data(), source.data(), 128, true},
             {working.data(), source.data(), 257, true},
             {working.data() + 1, source.data(), 256, true},
             {working.data(), source.data(), 256, true, 128},
             {working.data(), source.data(), 256, true, 256, &ref, 1},
             {working.data(), source.data(), 512, true, 512, &in_prefix, 1},
             {working.data(), source.data(), 512, true, 64, &in_prefix, 1},
             {working.data(), source.data(), 512, true, 128, &past_prefix, 1},
             {working.data(), source.data(), 512, true, 448, &in_prefix, 1},
             {working.data(), source.data(), 512, true}
         }) {
        const HostMetadataRegion regions[] = {{working.data() + 384, &field, sizeof(field)}, image};
        ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2, true), 0);
        ASSERT_EQ(prepare(), 0);
        ASSERT_EQ(
            helper.prepare_device_snapshot([](void *, const void *, size_t, bool &) {
                ADD_FAILURE() << "ineligible image was uploaded";
                return -1;
            }),
            0
        );
        ASSERT_EQ(publish(), 0);
        auto packet = copy_launch();
        RuntimeLaunchView view;
        ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(packet.data())), nullptr);
        const auto *binding = static_cast<const HbgExecutionImage *>(view.execution_image());
        ASSERT_NE(binding, nullptr);
        EXPECT_EQ(binding->bytes, image.bytes);
        EXPECT_EQ(binding->reference_count, image.reference_count);
    }
    EXPECT_TRUE(rts.device_copies.empty());
}

TEST_F(LaunchEntryArgs, FailedRecordedCopyAfterMoveIsNotPublishedOrRetried) {
    alignas(128) std::array<unsigned char, 384> working{};
    uint64_t word = 0;
    const HostMetadataRegion regions[] = {
        {&word, &word, sizeof(word)}, {working.data(), working.data(), working.size(), true}
    };
    ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2, true), 0);
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(
        helper.prepare_device_snapshot([](void *device, const void *host, size_t bytes, bool &) {
            std::memcpy(device, host, bytes);
            return 0;
        }),
        0
    );
    KernelArgsHelper moved(std::move(helper));
    EXPECT_FALSE(helper.launchable());
    rts.recording = true;
    rts.copy_rc = -33;
    EXPECT_EQ(publish_for_launch(moved, this, rts.sink), -33);
    EXPECT_TRUE(rts.sink.submitted());
    EXPECT_FALSE(moved.launchable());
    EXPECT_EQ(publish_for_launch(moved, this, rts.sink), PTO_RUNTIME_ERR_INVALID_STATE);
    ASSERT_EQ(rts.device_copies.size(), 1U);
    EXPECT_EQ(rts.device_copies.front().target, &word);
    EXPECT_EQ(rts.copies, 1);
}

TEST_F(LaunchEntryArgs, KernelExecutionImageTravelsInRtsStorageAndRestoresTheWorkingArena) {
    const std::array<unsigned char, 128> expected{0x32, 0x08, 0xd5};
    auto staging = expected;
    alignas(64) std::array<unsigned char, expected.size()> working{};
    const HostMetadataRegion image{working.data(), staging.data(), staging.size(), true};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&image, 1, true), 0);
    staging.fill(0xff);

    ASSERT_EQ(helper.prepare_runtime_args(runtime, allocator, slot), 0);
    capture = {};
    capture.rc = -7;
    ASSERT_EQ(publish_for_launch(helper, this, rts.sink), 0);
    EXPECT_EQ(capture.queries, 0);
    EXPECT_EQ(rts.copies, 0);
    EXPECT_EQ(slot.runtime_upload_source, nullptr);

    auto captured = copy_launch();
    RuntimeLaunchView view;
    const auto *local = view.bind(*static_cast<const KernelArgs *>(captured.data()));
    ASSERT_NE(local, nullptr);
    ASSERT_NE(view.execution_image(), nullptr);
    const auto aicpu_shared_state = local->dev.shared_state_addr;
    AicoreRuntimePacket core{};
    fill_shared_launch_args(core.args, helper.args);
    ASSERT_TRUE(helper.read_aicore_descriptor(core.descriptor));
    DeviceRuntimeLaunchDesc delivered{};
    std::memcpy(&delivered, core.descriptor, sizeof(delivered));
    EXPECT_EQ(core.args.runtime_args, 0u);
    ASSERT_NE(slot.shared_state, nullptr);
    EXPECT_EQ(aicpu_shared_state, reinterpret_cast<uint64_t>(slot.shared_state));
    EXPECT_EQ(delivered.shared_state_addr, aicpu_shared_state);
    for (int replay = 0; replay < 3; ++replay) {
        working.fill(0xa5);
        ASSERT_EQ(
            restore_hbg_execution_image(
                view.execution_image(), view.execution_image_bytes(), [](const void *, size_t) {},
                [](const void *, size_t) {}
            ),
            0
        );
        EXPECT_EQ(working, expected);
    }
}

TEST_F(LaunchEntryArgs, ProgramDeliversDescriptorAndExecutionImageAlongsideGraphImage) {
    const std::array<unsigned char, 64> initial{0xfe, 0x11};
    alignas(64) std::array<unsigned char, initial.size()> working{};
    uint64_t tensor_address = 0;
    HbgImageReference ref{reinterpret_cast<uint64_t>(&tensor_address), 32};
    const HostMetadataRegion image{working.data(), initial.data(), initial.size(), true, 16, &ref, 1};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&image, 1, true), 0);
    ref.image_offset = 0;
    working.fill(0x55);
    const std::array<unsigned char, 32> graph_image{0x42};
    runtime.publish_graph_section(GraphSectionSource::LaunchEnvelope, 0, graph_image.size());
    ASSERT_EQ(stage_graph_section(slot, graph_image.data(), graph_image.size()), 0);
    ASSERT_EQ(run_once(), 0);
    EXPECT_EQ(slot.runtime_upload_source, nullptr);
    EXPECT_EQ(rts.copies, 0);
    auto package = copy_launch();
    const auto header = package.header();
    RuntimeLaunchView view;
    ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(package.data())), nullptr);
    ASSERT_NE(view.execution_image(), nullptr);
    ASSERT_EQ(header.runtime_descriptor_bytes, RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    ASSERT_EQ(view.entry_args().graph_bytes, graph_image.size());
    EXPECT_EQ(
        std::memcmp(
            static_cast<const unsigned char *>(package.data()) + view.entry_args().graph_offset, graph_image.data(),
            graph_image.size()
        ),
        0
    );
    ASSERT_EQ(
        restore_hbg_execution_image(
            view.execution_image(), view.execution_image_bytes(), [](const void *, size_t) {},
            [](const void *, size_t) {}
        ),
        0
    );
    EXPECT_EQ(std::memcmp(working.data(), initial.data(), 16), 0);
    EXPECT_EQ(working[16], 0x55);
    EXPECT_GT(package.bytes, 4096u);
    EXPECT_EQ(tensor_address, reinterpret_cast<uint64_t>(view.execution_image()) + sizeof(HbgExecutionImage) + 32);
}

TEST_F(LaunchEntryArgs, HbgPacketRejectsOverlappingAndTruncatedSectionsBeforeReplay) {
    alignas(64) std::array<unsigned char, 64> working{};
    std::array<unsigned char, 64> initial{};
    uint64_t field = 0;
    HbgImageReference ref{reinterpret_cast<uint64_t>(&field), 32};
    const HostMetadataRegion region{working.data(), initial.data(), initial.size(), true, 16, &ref, 1};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1, true), 0);
    ASSERT_EQ(run_once(), 0);
    const auto published = copy_launch();
    auto moved = published;
    auto &header = *static_cast<KernelArgs *>(moved.data());
    const auto valid = header;
    RuntimeLaunchView view;
    const auto *local = view.bind(header);
    ASSERT_NE(local, nullptr);
    const auto valid_image = local->dev.image_section;
    const auto *image = static_cast<const unsigned char *>(view.execution_image());
    ASSERT_EQ(image, static_cast<const unsigned char *>(moved.data()) + valid_image.offset);
    ASSERT_EQ(view.execution_image_bytes(), sizeof(HbgExecutionImage) + initial.size() + sizeof(ref));

    header.runtime_section.descriptor_offset = 0;
    EXPECT_EQ(view.bind(header), nullptr);
    header = valid;
    header.runtime_section.packet_bytes = valid_image.offset + valid_image.bytes - 1;
    EXPECT_EQ(view.bind(header), nullptr);
    header = valid;
    auto *image_field = static_cast<unsigned char *>(moved.data()) + valid.runtime_section.descriptor_offset +
                        offsetof(DeviceRuntimeLaunchDesc, image_section);
    LaunchImageSection invalid_image{valid.runtime_section.descriptor_offset, valid_image.bytes};
    std::memcpy(image_field, &invalid_image, sizeof(invalid_image));
    EXPECT_EQ(view.bind(header), nullptr);
    header = valid;
    invalid_image = {valid_image.offset, UINT32_MAX};
    std::memcpy(image_field, &invalid_image, sizeof(invalid_image));
    EXPECT_EQ(view.bind(header), nullptr);
    header = valid;
    std::memcpy(image_field, &valid_image, sizeof(valid_image));
    ASSERT_NE(view.bind(header), nullptr);
    const auto coherent = [](const void *, size_t) {};
    EXPECT_NE(restore_hbg_execution_image(image, sizeof(HbgExecutionImage) - 1, coherent, coherent), 0);
    EXPECT_NE(restore_hbg_execution_image(image, view.execution_image_bytes() - 1, coherent, coherent), 0);
    EXPECT_EQ(field, 0u);

    // Move the same well-framed packet to an eight-byte-aligned RTS slot.
    std::vector<RtsLaunchCopy::Block> small_pool((moved.bytes + 8 + 63) / 64);
    auto *packet = reinterpret_cast<unsigned char *>(small_pool.data()) + 8;
    std::memcpy(packet, moved.data(), moved.bytes);
    const auto *unaligned_image = packet + valid_image.offset;
    EXPECT_NE(restore_hbg_execution_image(unaligned_image, valid_image.bytes, coherent, coherent), 0);
    EXPECT_EQ(field, 0u);
}

TEST_F(LaunchEntryArgs, GraphLengthMismatchRefusesPublication) {
    std::array<unsigned char, 32> graph_image{};
    runtime.publish_graph_section(GraphSectionSource::LaunchEnvelope, 0, graph_image.size());
    ASSERT_EQ(stage_graph_section(slot, graph_image.data(), graph_image.size() / 2), 0);
    ASSERT_EQ(prepare(), 0);
    EXPECT_NE(publish(), 0);
    EXPECT_FALSE(helper.runtime_args_published());
    EXPECT_EQ(helper.launch_payload(), nullptr);
    EXPECT_EQ(rts.copies, 0);
}

TEST_F(LaunchEntryArgs, OwnedImageSnapshotSurvivesDetachMoveAndClear) {
    auto owner = std::make_shared<RuntimeImageStorage>();
    void *source = nullptr;
    ASSERT_EQ(PreparedRunResources::acquire_image(owner, 128, 64, &source), 0);
    std::memset(source, 0x39, 128);
    unsigned char target[128]{};
    const HostMetadataRegion image{target, source, 128, true};
    RuntimeLaunchMetadata metadata;
    ASSERT_EQ(metadata.prepare(&image, 1, true, nullptr, owner), 0);
    EXPECT_EQ(metadata.execution_image().host_source, source);
    std::weak_ptr<const RuntimeImageStorage> retained = owner;
    void *next = nullptr;
    ASSERT_EQ(PreparedRunResources::acquire_image(owner, 128, 64, &next), 0);
    EXPECT_NE(next, source);
    std::memset(next, 0x76, 128);
    RuntimeLaunchMetadata moved(std::move(metadata));
    EXPECT_FALSE(metadata.has_execution_image());
    ASSERT_TRUE(moved.has_execution_image());
    EXPECT_FALSE(retained.expired());
    const auto view = moved.execution_image();
    EXPECT_EQ(view.bytes, 128u);
    for (size_t i = 0; i < view.bytes; ++i)
        EXPECT_EQ(static_cast<const unsigned char *>(view.host_source)[i], 0x39);
    moved.clear();
    EXPECT_TRUE(retained.expired());
}

TEST_F(LaunchEntryArgs, PinnedPrerequisiteRegionsPublishDirectlyRetireAndAbandonSafely) {
    int alloc_calls = 0;
    int free_calls = 0;
    std::vector<void *> live_ptrs;
    auto alloc_pinned = [&](void **out, size_t bytes) -> int {
        ++alloc_calls;
        void *p = std::malloc(bytes);
        if (!p) return PTO_RUNTIME_ERR_INTERNAL;
        live_ptrs.push_back(p);
        *out = p;
        return 0;
    };
    auto free_pinned = [&](void *ptr) -> int {
        ++free_calls;
        auto it = std::find(live_ptrs.begin(), live_ptrs.end(), ptr);
        if (it != live_ptrs.end()) live_ptrs.erase(it);
        std::free(ptr);
        return 0;
    };

    std::shared_ptr<AlignedImageStorage> cache;
    std::vector<std::shared_ptr<AlignedImageStorage>> retired;
    void *host = nullptr;
    ASSERT_EQ(
        PreparedRunResources::acquire_pinned_image(cache, retired, 256, 128, alloc_pinned, free_pinned, &host), 0
    );
    ASSERT_EQ(alloc_calls, 1);
    ASSERT_TRUE(cache->is_pinned());
    ASSERT_EQ(reinterpret_cast<uintptr_t>(host) % 128U, 0U);
    auto *bytes = static_cast<unsigned char *>(host);
    std::memset(bytes, 0x3c, 256);

    // Same-size acquire when use_count == 1 reuses the pinned block with zero alloc/free.
    void *reused_host = nullptr;
    ASSERT_EQ(
        PreparedRunResources::acquire_pinned_image(cache, retired, 256, 128, alloc_pinned, free_pinned, &reused_host), 0
    );
    EXPECT_EQ(reused_host, host);
    EXPECT_EQ(alloc_calls, 1);
    EXPECT_EQ(free_calls, 0);

    // Prepare with borrowed pinned storage: non_pinned_size() is 0 and publish() reads directly.
    std::array<unsigned char, 128> target{};
    const HostMetadataRegion regions[] = {{target.data(), bytes + 64, 128}};
    RuntimeLaunchMetadata metadata;
    {
        const std::shared_ptr<const AlignedImageStorage> owners[] = {cache};
        ASSERT_EQ(metadata.prepare(regions, 1, true, nullptr, {}, owners, 1), 0);
    }
    EXPECT_EQ(metadata.non_pinned_size(), 0U);
    EXPECT_EQ(cache.use_count(), 2);

    // Acquiring while in-flight/prepared detaches to a new pinned generation and retires the old one.
    void *next_host = nullptr;
    ASSERT_EQ(
        PreparedRunResources::acquire_pinned_image(cache, retired, 256, 128, alloc_pinned, free_pinned, &next_host), 0
    );
    EXPECT_NE(next_host, host);
    EXPECT_EQ(alloc_calls, 2);
    EXPECT_EQ(free_calls, 0);
    ASSERT_EQ(retired.size(), 1U);
    std::memset(next_host, 0xee, 256);

    // Direct pinned publish needs zero staging buffer (pinned == nullptr, capacity == 0)
    // and passes the original pinned address directly to the DMA copy callback.
    std::vector<std::shared_ptr<const AlignedImageStorage>> published_owners;
    const void *observed_src = nullptr;
    auto copy = [&](void *dst, const void *src, size_t len) {
        observed_src = src;
        std::memcpy(dst, src, len);
        return 0;
    };
    ASSERT_EQ(metadata.publish(nullptr, 0, copy, &published_owners), 0);
    EXPECT_EQ(observed_src, static_cast<const void *>(bytes + 64));
    ASSERT_EQ(published_owners.size(), 1U);
    EXPECT_EQ(retired[0].use_count(), 2);
    for (unsigned char v : target)
        EXPECT_EQ(v, 0x3c);

    // After proven completion releases published_owners, retired generation can be freed on valid context.
    published_owners.clear();
    EXPECT_EQ(retired[0].use_count(), 1);
    ASSERT_EQ(retired[0]->release_pinned(free_pinned), 0);
    retired.clear();
    EXPECT_EQ(free_calls, 1);

    // Abandonment disarms pinned storage without calling free_pinned (proven-completion guard).
    void *abandoned_raw = cache->pinned_storage;
    cache->abandon_pinned();
    EXPECT_FALSE(cache->is_pinned());
    EXPECT_EQ(free_calls, 1);
    cache.reset();
    EXPECT_EQ(free_calls, 1);
    // Clean up test's malloc backing so ASan/LSan stays clean.
    free_pinned(abandoned_raw);
    EXPECT_TRUE(live_ptrs.empty());
}

TEST_F(LaunchEntryArgs, InvalidImageOwnerPreservesThePreviousSnapshot) {
    auto owner = std::make_shared<RuntimeImageStorage>();
    void *source = nullptr;
    ASSERT_EQ(owner->acquire(128, 64, &source), 0);
    unsigned char target[128]{};
    const HostMetadataRegion valid{target, source, 128, true};
    RuntimeLaunchMetadata metadata;
    ASSERT_EQ(metadata.prepare(&valid, 1, true, nullptr, owner), 0);
    auto other = std::make_shared<RuntimeImageStorage>();
    void *other_source = nullptr;
    ASSERT_EQ(other->acquire(128, 64, &other_source), 0);
    EXPECT_EQ(metadata.prepare(&valid, 1, true, nullptr, other), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    HostMetadataRegion invalid = valid;
    invalid.bytes = owner->capacity + 1;
    EXPECT_EQ(metadata.prepare(&invalid, 1, true, nullptr, owner), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(metadata.execution_image().host_source, source);
    EXPECT_EQ(metadata.execution_image().bytes, 128u);
}

TEST_F(LaunchEntryArgs, PacketOwnsImageBytesAfterStagingOwnerIsReleased) {
    auto owner = std::make_shared<RuntimeImageStorage>();
    void *source = nullptr;
    ASSERT_EQ(owner->acquire(128, 64, &source), 0);
    std::memset(source, 0x49, 128);
    unsigned char target[128]{};
    const HostMetadataRegion image{target, source, 128, true};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&image, 1, true, nullptr, owner), 0);
    std::weak_ptr<const RuntimeImageStorage> retained = owner;
    owner.reset();
    EXPECT_FALSE(retained.expired());
    ASSERT_EQ(run_once(), 0);
    EXPECT_TRUE(retained.expired());
    auto packet = copy_launch();
    RuntimeLaunchView view;
    ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(packet.data())), nullptr);
    const auto *bytes = static_cast<const unsigned char *>(view.execution_image()) + sizeof(HbgExecutionImage);
    for (size_t i = 0; i < 128; ++i)
        EXPECT_EQ(bytes[i], 0x49);
}

TEST_F(LaunchEntryArgs, OwnedImageKeepsOrdinaryMetadataCopiedAndSurvivesPublishCapacityFailure) {
    auto owner = std::make_shared<RuntimeImageStorage>();
    void *source = nullptr;
    ASSERT_EQ(owner->acquire(128, 64, &source), 0);
    unsigned char image_target[128]{};
    uint32_t value = 42, target = 0, pinned = 0;
    const HostMetadataRegion regions[] = {{image_target, source, 128, true}, {&target, &value, sizeof(value), false}};
    RuntimeLaunchMetadata metadata;
    ASSERT_EQ(metadata.prepare(regions, 2, true, nullptr, owner), 0);
    value = 99;
    RuntimeLaunchMetadata moved;
    moved = std::move(metadata);
    EXPECT_FALSE(metadata.has_execution_image());
    std::weak_ptr<const RuntimeImageStorage> retained = owner;
    owner.reset();
    const auto copy = [](void *dst, const void *src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        return 0;
    };
    EXPECT_EQ(moved.publish(nullptr, 0, copy), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_TRUE(moved.has_execution_image());
    EXPECT_FALSE(retained.expired());
    ASSERT_EQ(moved.publish(&pinned, sizeof(pinned), copy), 0);
    EXPECT_EQ(target, 42u);
    EXPECT_FALSE(moved.has_execution_image());
    EXPECT_TRUE(retained.expired());
}

TEST_F(LaunchEntryArgs, FinalPacketRetainsTheCompactedImageWithoutRelocation) {
    for (size_t graph_bytes : {0U, 32U}) {
        for (bool mismatch : {false, true}) {
            SCOPED_TRACE(graph_bytes);
            alignas(64) std::array<unsigned char, 64> working{};
            RuntimeImagePacketLayout layout{};
            ASSERT_TRUE(RuntimeImagePacketLayout::make(RUNTIME_LAUNCH_DESCRIPTOR_BYTES, graph_bytes, 64, 1, layout));
            auto owner = std::make_shared<RuntimeImageStorage>();
            void *base = nullptr;
            ASSERT_EQ(owner->acquire(layout.packet_bytes, HBG_IMAGE_ALIGNMENT, &base), 0);
            owner->packet_base = static_cast<std::byte *>(base);
            owner->packet_layout = layout;
            if (mismatch) ++owner->packet_layout.packet_bytes;
            owner->image_bytes = 64;
            auto *source = owner->packet_base + layout.data_offset;
            std::memset(source, 0x7e, 64);
            HbgImageReference ref{reinterpret_cast<uint64_t>(working.data() + 8), 32};
            const HostMetadataRegion region{working.data(), source, 64, true, 16, &ref, 1};
            ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1, true, nullptr, owner), 0);
            std::array<unsigned char, 32> graph_image{};
            graph_image.fill(0x3b);
            if (graph_bytes != 0) {
                runtime.publish_graph_section(GraphSectionSource::LaunchEnvelope, 0, graph_bytes);
                ASSERT_EQ(stage_graph_section(slot, graph_image.data(), graph_bytes), 0);
            } else runtime.publish_graph_section(GraphSectionSource::None, 0, 0);
            ASSERT_EQ(run_once(), 0);
            if (mismatch) EXPECT_NE(helper.launch_payload(), base);
            else EXPECT_EQ(helper.launch_payload(), base);
            EXPECT_EQ(helper.launch_payload_bytes(), layout.packet_bytes);
            const auto package = copy_launch();
            RuntimeLaunchView view;
            ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(package.data())), nullptr);
            const auto *header = static_cast<const KernelArgs *>(package.data());
            const auto *descriptor = reinterpret_cast<const DeviceRuntimeLaunchDesc *>(
                static_cast<const std::byte *>(package.data()) + header->runtime_section.descriptor_offset
            );
            EXPECT_EQ(header->runtime_section.descriptor_offset, LAUNCH_ENVELOPE_HEADER_BYTES);
            if (graph_bytes != 0) {
                EXPECT_EQ(
                    descriptor->graph_section_offset, runtime_launch_payload_offset(RUNTIME_LAUNCH_DESCRIPTOR_BYTES)
                );
                EXPECT_EQ(
                    std::memcmp(
                        static_cast<const std::byte *>(package.data()) + descriptor->graph_section_offset,
                        graph_image.data(), graph_bytes
                    ),
                    0
                );
            }
            EXPECT_EQ(
                std::memcmp(
                    static_cast<const std::byte *>(view.execution_image()) + sizeof(HbgExecutionImage), source, 64
                ),
                0
            );
            std::weak_ptr<const RuntimeImageStorage> retained = owner;
            if (!mismatch) {
                void *next_base = nullptr;
                ASSERT_EQ(
                    PreparedRunResources::acquire_image(owner, layout.packet_bytes, HBG_IMAGE_ALIGNMENT, &next_base), 0
                );
                EXPECT_NE(next_base, base);
                std::memset(next_base, 0xcc, layout.packet_bytes);
                EXPECT_EQ(static_cast<unsigned char>(source[0]), 0x7e);
                KernelArgsHelper moved(std::move(helper));
                EXPECT_EQ(moved.launch_payload(), base);
                EXPECT_FALSE(retained.expired());
                moved.release_run_view();
            }
            owner.reset();
            helper.release_run_view();
            EXPECT_TRUE(retained.expired());
        }
    }
}

TEST_F(LaunchEntryArgs, BorrowedPrerequisiteRegionsPublishAndDetachWithoutCopying) {
    auto owner = std::make_shared<AlignedImageStorage>();
    void *host = nullptr;
    ASSERT_EQ(PreparedRunResources::acquire_image(owner, 256, 128, &host), 0);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(host) % 128U, 0U);
    auto *bytes = static_cast<unsigned char *>(host);
    std::memset(bytes, 0x5a, 256);

    uint64_t external = 0x1122334455667788ULL;
    std::array<unsigned char, 128> target_a{};
    uint64_t target_b = 0;
    const HostMetadataRegion regions[] = {
        {target_a.data(), bytes + 64, 128},
        {&target_b, &external, sizeof(external)},
    };
    RuntimeLaunchMetadata metadata;
    {
        const std::shared_ptr<const AlignedImageStorage> owners[] = {owner};
        ASSERT_EQ(metadata.prepare(regions, 2, true, nullptr, {}, owners, 1), 0);
    }
    EXPECT_EQ(owner.use_count(), 2);

    // Mutating external source does not affect the copied external region.
    external = 0xdeadbeefULL;
    // Acquiring on the same cache detaches because metadata retains the previous generation.
    std::weak_ptr<const AlignedImageStorage> retained = owner;
    void *next_host = nullptr;
    ASSERT_EQ(PreparedRunResources::acquire_image(owner, 256, 128, &next_host), 0);
    EXPECT_NE(next_host, host);
    std::memset(next_host, 0xcc, 256);

    std::vector<std::byte> pinned(metadata.size());
    auto copy = [](void *dst, const void *src, size_t len) {
        std::memcpy(dst, src, len);
        return 0;
    };
    ASSERT_EQ(metadata.publish(pinned.data(), pinned.size(), copy), 0);
    for (unsigned char v : target_a)
        EXPECT_EQ(v, 0x5a);
    EXPECT_EQ(target_b, 0x1122334455667788ULL);
    EXPECT_TRUE(retained.expired());
}

TEST_F(LaunchEntryArgs, PacketLayoutRejectsOverflowWithoutReplacingThePreviousLayout) {
    RuntimeImagePacketLayout layout{};
    layout.packet_bytes = 7;
    EXPECT_FALSE(RuntimeImagePacketLayout::make(UINT32_MAX, 64, 64, 1, layout));
    EXPECT_FALSE(RuntimeImagePacketLayout::make(64, UINT32_MAX, 64, 1, layout));
    EXPECT_FALSE(RuntimeImagePacketLayout::make(64, 64, UINT32_MAX, 1, layout));
    EXPECT_FALSE(RuntimeImagePacketLayout::make(64, 64, 64, UINT32_MAX, layout));
    EXPECT_FALSE(RuntimeImagePacketLayout::make(64, 64, 0, 1, layout));
    EXPECT_EQ(layout.packet_bytes, 7U);
}

struct ImageFixture {
    alignas(64) std::array<unsigned char, 512> packet{};
    alignas(64) std::array<unsigned char, 192> working{};
    uint64_t field = 0;
    void *header() { return packet.data() + 32; }
    unsigned char *source() { return packet.data() + 64; }
    static constexpr size_t bytes = 129;
    static constexpr size_t packet_bytes = sizeof(HbgExecutionImage) + bytes + sizeof(HbgImageReference);
    void reset(unsigned char tag, bool invalid = false) {
        working.fill(0xa5);
        field = 0;
        std::memset(source(), tag, bytes);
        HbgExecutionImage h{reinterpret_cast<uint64_t>(working.data()), bytes, 16, 1};
        std::memcpy(header(), &h, sizeof(h));
        HbgImageReference ref{reinterpret_cast<uint64_t>(&field), invalid ? bytes : 64};
        std::memcpy(source() + bytes, &ref, sizeof(ref));
    }
};

TEST(CalendarImage, RestoreMaintainsOnlyThePrefixAndReferencesReadByTheInitializer) {
    ImageFixture image;
    image.reset(0x3d);
    using Range = std::pair<const void *, size_t>;
    std::vector<Range> invalidated;
    auto invalidate = [&](const void *addr, size_t bytes) {
        invalidated.emplace_back(addr, bytes);
    };
    const auto flush = [](const void *, size_t) {};
    ASSERT_EQ(restore_calendar_execution_image(image.header(), image.packet_bytes, invalidate, flush), 0);
    const std::vector<Range> expected{
        {image.header(), sizeof(HbgExecutionImage)},
        {image.source(), 16},
        {image.source() + image.bytes, sizeof(HbgImageReference)},
        {&image.field, sizeof(image.field)}
    };
    EXPECT_EQ(invalidated, expected);
    EXPECT_EQ(image.field, reinterpret_cast<uint64_t>(image.source() + 64));
    EXPECT_EQ(std::memcmp(image.working.data(), image.source(), 16), 0);
    EXPECT_EQ(image.working[16], 0xa5);

    HbgExecutionImage prefix_only{reinterpret_cast<uint64_t>(image.working.data()), image.bytes, image.bytes, 0};
    std::memcpy(image.header(), &prefix_only, sizeof(prefix_only));
    invalidated.clear();
    ASSERT_EQ(
        restore_calendar_execution_image(image.header(), sizeof(prefix_only) + image.bytes, invalidate, flush), 0
    );
    EXPECT_EQ(invalidated, (std::vector<Range>{{image.header(), sizeof(prefix_only)}, {image.source(), image.bytes}}));
    EXPECT_EQ(std::memcmp(image.working.data(), image.source(), image.bytes), 0);
}

TEST(ParallelImage, CoversWholeRangeExactlyOnceAndReusesInvocationState) {
    ImageFixture f;
    ParallelHbgExecutionImage image;
    const auto noop = [](const void *, size_t) {};
    for (int count : {1, 2, 4, 8})
        for (int replay = 0; replay < 20; ++replay) {
            f.reset(static_cast<unsigned char>(replay + 1));
            auto original = f.packet;
            ASSERT_EQ(image.prepare(f.header(), f.packet_bytes, noop), 0);
            std::array<int, 3> visits{};
            std::mutex lock;
            auto invalidate = [&](const void *addr, size_t bytes) {
                auto p = reinterpret_cast<uintptr_t>(addr), lo = reinterpret_cast<uintptr_t>(f.source());
                if (p >= lo && p < lo + 192) {
                    EXPECT_EQ(p % 64, 0u);
                    EXPECT_EQ(bytes % 64, 0u);
                    EXPECT_LE(p + bytes, lo + 192);
                    std::lock_guard<std::mutex> guard(lock);
                    for (size_t off = p - lo; off < p - lo + bytes; off += 64)
                        ++visits[off / 64];
                }
            };
            auto flush = [&](const void *, size_t) {
                std::lock_guard<std::mutex> guard(lock);
                EXPECT_EQ(visits, (std::array<int, 3>{1, 1, 1}));
            };
            std::vector<std::thread> threads;
            for (int i = 0; i < count; ++i)
                threads.emplace_back([&, i] {
                    EXPECT_EQ(image.restore(i, count, invalidate, flush), 0);
                    EXPECT_EQ(f.field, reinterpret_cast<uint64_t>(f.source() + 64));
                    for (int k = 0; k < 16; ++k)
                        EXPECT_EQ(f.working[k], replay + 1);
                });
            for (auto &t : threads)
                t.join();
            EXPECT_EQ(visits, (std::array<int, 3>{1, 1, 1}));
            for (size_t k = 16; k < f.working.size(); ++k)
                EXPECT_EQ(f.working[k], 0xa5);
            EXPECT_EQ(original, f.packet);
        }
}
TEST(ParallelImage, HoldsAllConsumersUntilSlowPartitionCompletes) {
    ImageFixture f;
    f.reset(0x42);
    ParallelHbgExecutionImage image;
    auto noop = [](const void *, size_t) {};
    ASSERT_EQ(image.prepare(f.header(), f.packet_bytes, noop), 0);
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    std::atomic<int> arrived{0}, maintained{0};
    auto invalidate = [&](const void *, size_t) {
        if (arrived.fetch_add(1) == 2) entered.set_value();
        released.wait();
        maintained.fetch_add(1, std::memory_order_release);
    };
    auto flush = [&](const void *, size_t) {
        EXPECT_EQ(maintained.load(std::memory_order_acquire), 3);
    };
    std::vector<std::future<int>> workers;
    for (int i = 0; i < 3; ++i)
        workers.push_back(std::async(std::launch::async, [&, i] {
            auto rc = image.restore(
                i, 3,
                [&](const void *addr, size_t bytes) {
                    const auto p = reinterpret_cast<uintptr_t>(addr);
                    const auto lo = reinterpret_cast<uintptr_t>(f.source());
                    if (p >= lo && p < lo + 192) invalidate(addr, bytes);
                },
                flush
            );
            EXPECT_EQ(maintained.load(std::memory_order_acquire), 3);
            EXPECT_EQ(f.field, reinterpret_cast<uint64_t>(f.source() + 64));
            return rc;
        }));
    entered.get_future().wait();
    release.set_value();
    for (auto &w : workers)
        EXPECT_EQ(w.get(), 0);
}
TEST(ParallelImage, ReportsRepairFailureToEverySurvivorAndRecovers) {
    ImageFixture f;
    ParallelHbgExecutionImage image;
    auto noop = [](const void *, size_t) {};
    for (bool invalid : {true, false, true, false}) {
        f.reset(0x52, invalid);
        ASSERT_EQ(image.prepare(f.header(), f.packet_bytes, noop), 0);
        std::vector<std::future<int>> workers;
        for (int i = 0; i < 4; ++i)
            workers.push_back(std::async(std::launch::async, [&, i] {
                return image.restore(i, 4, noop, noop);
            }));
        for (auto &w : workers)
            EXPECT_EQ(w.get(), invalid ? -1 : 0);
    }
    EXPECT_NE(image.prepare(f.header(), f.packet_bytes - 1, noop), 0);
    EXPECT_EQ(image.prepare(nullptr, 0, noop), 0);
    EXPECT_EQ(image.restore(0, 1, noop, noop), 0);
}

TEST_F(LaunchEntryArgs, AlignedImageStorageGuardsPinnedStateAndFreesFailedPinnedAlloc) {
    int free_calls = 0;
    void *last_freed = nullptr;
    auto free_pinned = [&](void *ptr) -> int {
        ++free_calls;
        last_freed = ptr;
        std::free(ptr);
        return 0;
    };

    // Failed alloc_pinned that still leaves a non-null pointer must be freed cleanly.
    AlignedImageStorage failed_storage;
    void *leaked_candidate = nullptr;
    void *out = nullptr;
    auto failing_alloc = [&](void **ptr, size_t bytes) -> int {
        leaked_candidate = std::malloc(bytes);
        *ptr = leaked_candidate;
        return -4321;
    };
    EXPECT_EQ(failed_storage.acquire_pinned(128, 64, failing_alloc, free_pinned, &out), -4321);
    EXPECT_EQ(out, nullptr);
    EXPECT_FALSE(failed_storage.is_pinned());
    EXPECT_EQ(free_calls, 1);
    EXPECT_EQ(last_freed, leaked_candidate);

    // Unpinned acquire() on a pinned AlignedImageStorage must fail without mutating pinned backing.
    AlignedImageStorage pinned_storage;
    auto ok_alloc = [](void **ptr, size_t bytes) -> int {
        *ptr = std::malloc(bytes);
        return *ptr != nullptr ? 0 : PTO_RUNTIME_ERR_INTERNAL;
    };
    ASSERT_EQ(pinned_storage.acquire_pinned(128, 64, ok_alloc, free_pinned, &out), 0);
    ASSERT_TRUE(pinned_storage.is_pinned());
    void *raw_before = pinned_storage.pinned_storage;
    size_t cap_before = pinned_storage.pinned_capacity;

    void *unpinned_out = nullptr;
    EXPECT_EQ(pinned_storage.acquire(64, 64, &unpinned_out), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(unpinned_out, nullptr);
    EXPECT_TRUE(pinned_storage.is_pinned());
    EXPECT_EQ(pinned_storage.pinned_storage, raw_before);
    EXPECT_EQ(pinned_storage.pinned_capacity, cap_before);
    EXPECT_EQ(pinned_storage.storage, nullptr);

    ASSERT_EQ(pinned_storage.release_pinned(free_pinned), 0);
    EXPECT_FALSE(pinned_storage.is_pinned());
    EXPECT_EQ(free_calls, 2);
}

TEST_F(LaunchEntryArgs, MixedPinnedAndNonPinnedPrerequisitesPublishPartiallyFromStaging) {
    auto alloc_pinned = [](void **ptr, size_t bytes) -> int {
        *ptr = std::malloc(bytes);
        return *ptr != nullptr ? 0 : PTO_RUNTIME_ERR_INTERNAL;
    };
    auto free_pinned = [](void *ptr) -> int {
        std::free(ptr);
        return 0;
    };

    std::shared_ptr<AlignedImageStorage> pinned_owner;
    std::vector<std::shared_ptr<AlignedImageStorage>> retired;
    void *pinned_host = nullptr;
    ASSERT_EQ(
        PreparedRunResources::acquire_pinned_image(
            pinned_owner, retired, 256, 128, alloc_pinned, free_pinned, &pinned_host
        ),
        0
    );
    auto *pinned_bytes = static_cast<unsigned char *>(pinned_host);
    std::memset(pinned_bytes, 0x11, 128);
    std::memset(pinned_bytes + 128, 0x22, 128);

    std::shared_ptr<AlignedImageStorage> unpinned_owner;
    void *unpinned_host = nullptr;
    ASSERT_EQ(PreparedRunResources::acquire_image(unpinned_owner, 64, 64, &unpinned_host), 0);
    std::memset(unpinned_host, 0x33, 64);

    std::array<unsigned char, 32> external_src{};
    external_src.fill(0x44);

    std::array<unsigned char, 64> dst_pinned_a{};
    std::array<unsigned char, 48> dst_pinned_b{};
    std::array<unsigned char, 64> dst_unpinned{};
    std::array<unsigned char, 32> dst_external{};

    const HostMetadataRegion regions[] = {
        {dst_pinned_a.data(), pinned_bytes, dst_pinned_a.size()},
        {dst_unpinned.data(), unpinned_host, dst_unpinned.size()},
        {dst_pinned_b.data(), pinned_bytes + 128, dst_pinned_b.size()},
        {dst_external.data(), external_src.data(), dst_external.size()},
    };
    RuntimeLaunchMetadata metadata;
    {
        const std::shared_ptr<const AlignedImageStorage> owners[] = {pinned_owner, unpinned_owner};
        ASSERT_EQ(metadata.prepare(regions, 4, true, nullptr, {}, owners, 2), 0);
    }
    EXPECT_EQ(metadata.size(), 64U + 64U + 48U + 32U);
    EXPECT_EQ(metadata.non_pinned_size(), 64U + 32U);
    external_src.fill(0xee);

    // Staging buffer only needs non_pinned_size(), strictly smaller than total metadata.size().
    std::vector<std::byte> staging(metadata.non_pinned_size());
    std::vector<std::shared_ptr<const AlignedImageStorage>> retained_pinned;
    std::vector<const void *> copy_sources;
    auto copy = [&](void *dst, const void *src, size_t len) {
        copy_sources.push_back(src);
        std::memcpy(dst, src, len);
        return 0;
    };
    ASSERT_EQ(metadata.publish(staging.data(), staging.size(), copy, &retained_pinned), 0);

    ASSERT_EQ(copy_sources.size(), 4U);
    EXPECT_EQ(copy_sources[0], static_cast<const void *>(pinned_bytes));
    EXPECT_EQ(copy_sources[1], static_cast<const void *>(staging.data()));
    EXPECT_EQ(copy_sources[2], static_cast<const void *>(pinned_bytes + 128));
    EXPECT_EQ(copy_sources[3], static_cast<const void *>(staging.data() + 64));
    // Two regions from the same pinned owner must be deduplicated in retained_pinned.
    ASSERT_EQ(retained_pinned.size(), 1U);
    EXPECT_EQ(retained_pinned[0].get(), pinned_owner.get());

    for (unsigned char v : dst_pinned_a)
        EXPECT_EQ(v, 0x11);
    for (unsigned char v : dst_pinned_b)
        EXPECT_EQ(v, 0x22);
    for (unsigned char v : dst_unpinned)
        EXPECT_EQ(v, 0x33);
    for (unsigned char v : dst_external)
        EXPECT_EQ(v, 0x44);

    retained_pinned.clear();
    ASSERT_EQ(pinned_owner->release_pinned(free_pinned), 0);
}

TEST_F(LaunchEntryArgs, PinnedAllocFailureAndCleanupFailureRetainOwnershipForRetry) {
    int live_allocations = 0;
    int free_calls = 0;
    int free_rc = -4322;
    void *leaked_candidate = nullptr;

    auto failing_alloc = [&](void **ptr, size_t bytes) -> int {
        leaked_candidate = std::malloc(bytes);
        if (leaked_candidate != nullptr) ++live_allocations;
        *ptr = leaked_candidate;
        return -4321;
    };
    auto ok_alloc = [&](void **ptr, size_t bytes) -> int {
        *ptr = std::malloc(bytes);
        if (*ptr == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        ++live_allocations;
        return 0;
    };
    auto free_pinned = [&](void *ptr) -> int {
        ++free_calls;
        if (free_rc != 0) return free_rc;
        std::free(ptr);
        --live_allocations;
        return 0;
    };

    // Case 1: Empty cache hits alloc failure + free failure; candidate is retained in retired without reallocating.
    {
        std::shared_ptr<AlignedImageStorage> cache;
        std::vector<std::shared_ptr<AlignedImageStorage>> retired;
        retired.reserve(4);
        const size_t cap_before = retired.capacity();
        void *out = nullptr;
        bool cleanup_failed = false;

        EXPECT_EQ(
            PreparedRunResources::acquire_pinned_image(
                cache, retired, 128, 64, failing_alloc, free_pinned, &out, &cleanup_failed
            ),
            -4322
        );
        EXPECT_TRUE(cleanup_failed);
        EXPECT_EQ(out, nullptr);
        EXPECT_EQ(cache, nullptr);
        ASSERT_EQ(retired.size(), 1U);
        EXPECT_EQ(retired.capacity(), cap_before);
        EXPECT_TRUE(retired[0]->is_pinned());
        EXPECT_EQ(retired[0]->pinned_storage, leaked_candidate);
        EXPECT_EQ(retired[0]->pinned_capacity, 0U);
        void *invalid_view = nullptr;
        EXPECT_EQ(retired[0]->view_pinned(128, 64, &invalid_view), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(invalid_view, nullptr);
        EXPECT_EQ(
            retired[0]->acquire_pinned(128, 64, ok_alloc, free_pinned, &invalid_view), PTO_RUNTIME_ERR_INVALID_STATE
        );
        EXPECT_EQ(invalid_view, nullptr);
        EXPECT_FALSE(retired[0]->holds_region(leaked_candidate, 1));
        EXPECT_EQ(live_allocations, 1);
        EXPECT_EQ(free_calls, 1);

        free_rc = 0;
        EXPECT_EQ(retired[0]->release_pinned(free_pinned), 0);
        EXPECT_FALSE(retired[0]->is_pinned());
        EXPECT_EQ(live_allocations, 0);
        EXPECT_EQ(free_calls, 2);
    }

    // Case 2: Existing healthy pinned cache is preserved when growth hits alloc + cleanup double fault.
    {
        std::shared_ptr<AlignedImageStorage> cache;
        std::vector<std::shared_ptr<AlignedImageStorage>> retired;
        void *initial_out = nullptr;
        bool cleanup_failed = true;
        ASSERT_EQ(
            PreparedRunResources::acquire_pinned_image(
                cache, retired, 128, 64, ok_alloc, free_pinned, &initial_out, &cleanup_failed
            ),
            0
        );
        EXPECT_FALSE(cleanup_failed);
        ASSERT_NE(cache, nullptr);
        ASSERT_TRUE(cache->is_pinned());
        void *healthy_raw = cache->pinned_storage;
        EXPECT_EQ(live_allocations, 1);

        free_rc = -4322;
        void *grown_out = nullptr;
        EXPECT_EQ(
            PreparedRunResources::acquire_pinned_image(
                cache, retired, 512, 64, failing_alloc, free_pinned, &grown_out, &cleanup_failed
            ),
            -4322
        );
        EXPECT_TRUE(cleanup_failed);
        EXPECT_EQ(grown_out, nullptr);
        ASSERT_TRUE(cache->is_pinned());
        EXPECT_EQ(cache->pinned_storage, healthy_raw);
        ASSERT_EQ(retired.size(), 1U);
        EXPECT_TRUE(retired[0]->is_pinned());
        EXPECT_EQ(retired[0]->pinned_storage, leaked_candidate);
        EXPECT_EQ(live_allocations, 2);

        free_rc = 0;
        EXPECT_EQ(retired[0]->release_pinned(free_pinned), 0);
        EXPECT_EQ(cache->release_pinned(free_pinned), 0);
        EXPECT_EQ(live_allocations, 0);
    }
}

TEST_F(LaunchEntryArgs, MixedPinnedAndNonPinnedPartialPublishFailureRetainsSubmittedPinnedOwner) {
    int live_allocations = 0;
    auto alloc_pinned = [&](void **ptr, size_t bytes) -> int {
        *ptr = std::malloc(bytes);
        if (*ptr == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        ++live_allocations;
        return 0;
    };
    auto free_pinned = [&](void *ptr) -> int {
        std::free(ptr);
        --live_allocations;
        return 0;
    };

    std::shared_ptr<AlignedImageStorage> slot_owner;
    std::vector<std::shared_ptr<AlignedImageStorage>> retired;
    void *pinned_host = nullptr;
    ASSERT_EQ(
        PreparedRunResources::acquire_pinned_image(
            slot_owner, retired, 256, 128, alloc_pinned, free_pinned, &pinned_host
        ),
        0
    );
    ASSERT_EQ(live_allocations, 1);
    std::memset(pinned_host, 0x5a, 256);

    std::array<unsigned char, 64> non_pinned_src{};
    non_pinned_src.fill(0xa5);
    std::array<unsigned char, 256> dst_pinned{};
    std::array<unsigned char, 64> dst_non_pinned{};

    const HostMetadataRegion regions[] = {
        {dst_pinned.data(), pinned_host, dst_pinned.size()},
        {dst_non_pinned.data(), non_pinned_src.data(), dst_non_pinned.size()},
    };
    RuntimeLaunchMetadata metadata;
    {
        const std::shared_ptr<const AlignedImageStorage> owners[] = {slot_owner};
        ASSERT_EQ(metadata.prepare(regions, 2, true, nullptr, {}, owners, 1), 0);
    }
    EXPECT_EQ(metadata.non_pinned_size(), dst_non_pinned.size());

    std::vector<std::byte> staging(metadata.non_pinned_size());
    std::vector<std::shared_ptr<const AlignedImageStorage>> retained_pinned;
    int copy_calls = 0;
    auto copy = [&](void *dst, const void *src, size_t len) -> int {
        ++copy_calls;
        if (copy_calls == 1) {
            EXPECT_EQ(src, pinned_host);
            std::memcpy(dst, src, len);
            return 0;
        }
        return -5555;
    };
    EXPECT_EQ(metadata.publish(staging.data(), staging.size(), copy, &retained_pinned), -5555);
    EXPECT_EQ(copy_calls, 2);
    ASSERT_EQ(retained_pinned.size(), 1U);
    EXPECT_EQ(retained_pinned[0].get(), slot_owner.get());
    EXPECT_GT(slot_owner.use_count(), 1);

    // Next run must detach a distinct pinned buffer rather than overwriting the in-flight DMA source.
    void *next_pinned_host = nullptr;
    ASSERT_EQ(
        PreparedRunResources::acquire_pinned_image(
            slot_owner, retired, 256, 128, alloc_pinned, free_pinned, &next_pinned_host
        ),
        0
    );
    EXPECT_NE(next_pinned_host, pinned_host);
    EXPECT_EQ(retired.size(), 1U);
    EXPECT_EQ(live_allocations, 2);
    std::memset(next_pinned_host, 0x99, 256);

    const auto *retained_bytes = static_cast<const unsigned char *>(pinned_host);
    for (size_t i = 0; i < 256; ++i)
        EXPECT_EQ(retained_bytes[i], 0x5a);

    retained_pinned.clear();
    EXPECT_EQ(retired[0].use_count(), 1);
    ASSERT_EQ(retired[0]->release_pinned(free_pinned), 0);
    retired.clear();
    ASSERT_EQ(slot_owner->release_pinned(free_pinned), 0);
    EXPECT_EQ(live_allocations, 0);
}

TEST(ProgramTensorArgs, EachSubmissionDeclaresItsOwnTransfersAndAliases) {
    uint8_t bytes[4]{};
    const uint32_t shape[] = {4};
    ChipStorageTaskArgs args;
    const auto view = make_tensor_external(bytes, shape, 1, DataType::UINT8, AddressSpace::HOST);
    args.add_tensor(view);
    args.add_tensor(view);
    HostTensorTransfers transfers;
    ASSERT_EQ(validate_program_tensor_transfers(&args), 0);
    transfers.bind(args);
    EXPECT_EQ(transfers.inputs.count(), 2u);
    EXPECT_TRUE(transfers.outputs.none());

    args.tensor(1).tag = TensorArgType::OUTPUT_EXISTING;
    EXPECT_EQ(validate_program_tensor_transfers(&args), PTO_RUNTIME_ERR_UNSUPPORTED);
    uint8_t destination[4]{};
    args.tensor(1).buffer.addr = reinterpret_cast<uintptr_t>(destination);
    ASSERT_EQ(validate_program_tensor_transfers(&args), 0);
    transfers.bind(args);
    EXPECT_TRUE(transfers.inputs[0]);
    EXPECT_FALSE(transfers.inputs[1]);
    EXPECT_FALSE(transfers.outputs[0]);
    EXPECT_TRUE(transfers.outputs[1]);

    args.tensor(0).tag = TensorArgType::OUTPUT;
    args.tensor(1).tag = TensorArgType::INOUT;
    transfers.bind(args);
    EXPECT_FALSE(transfers.inputs[0]);
    EXPECT_TRUE(transfers.inputs[1]);
    EXPECT_EQ(transfers.outputs.count(), 2u);
    args.tensor(0).tag = TensorArgType::NO_DEP;
    EXPECT_EQ(validate_program_tensor_transfers(&args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST(ProgramTensorArgs, ValidateProgramTensorTransfersHandlesOverlapSweepEdgeCases) {
    auto make_h2d = [](uint64_t addr, uint32_t bytes, uint64_t buf_size = 0) {
        ChipTensor t{};
        uint32_t shape[] = {bytes};
        t.init_external(
            reinterpret_cast<void *>(static_cast<uintptr_t>(addr)),
            buf_size == 0 ? static_cast<size_t>(bytes) : static_cast<size_t>(buf_size), shape, 1, DataType::UINT8,
            AddressSpace::HOST
        );
        t.transfer = TensorTransfer::H2D;
        return t;
    };

    // 1. Unsorted non-overlapping spans (high address first, low address second) -> allowed.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(4000, 64));
        args.add_tensor(make_h2d(1000, 64));
        args.add_tensor(make_h2d(2000, 64));
        args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;
        args.tensor(1).tag = TensorArgType::INOUT;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), 0);
    }

    // 2. Unsorted overlapping with writer -> rejected.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(2040, 64));
        args.add_tensor(make_h2d(2000, 64));
        args.tensor(1).tag = TensorArgType::OUTPUT_EXISTING;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), PTO_RUNTIME_ERR_UNSUPPORTED);
    }

    // 3. Identical start addresses: reader-before-writer and writer-before-reader -> both rejected.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(1000, 64));
        args.add_tensor(make_h2d(1000, 32));
        args.tensor(1).tag = TensorArgType::OUTPUT_EXISTING;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), PTO_RUNTIME_ERR_UNSUPPORTED);
        std::swap(args.tensor(0).tag, args.tensor(1).tag);
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), PTO_RUNTIME_ERR_UNSUPPORTED);
    }

    // 4. Nested spans: [100,200) reader + [110,150) reader + [160,180) writer -> rejected.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(100, 100));
        args.add_tensor(make_h2d(110, 40));
        args.add_tensor(make_h2d(160, 20));
        args.tensor(2).tag = TensorArgType::OUTPUT_EXISTING;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), PTO_RUNTIME_ERR_UNSUPPORTED);
    }

    // 5. Nested spans: [100,200) writer + [110,150) reader + [160,180) reader -> rejected.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(100, 100));
        args.add_tensor(make_h2d(110, 40));
        args.add_tensor(make_h2d(160, 20));
        args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), PTO_RUNTIME_ERR_UNSUPPORTED);
    }

    // 6. Adjacent non-overlapping spans -> allowed.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(100, 64));
        args.add_tensor(make_h2d(164, 64));
        args.add_tensor(make_h2d(228, 64));
        args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;
        args.tensor(2).tag = TensorArgType::INOUT;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), 0);
    }

    // 7. Reader-reader overlaps -> allowed.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(100, 100));
        args.add_tensor(make_h2d(150, 100));
        args.add_tensor(make_h2d(100, 50));
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), 0);
    }

    // 8. Zero-size and addr == 0 mixed in with active spans -> ignored for overlap check.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(make_h2d(100, 64));
        args.add_tensor(make_h2d(120, 0, 64));  // zero-size writer inside [100, 164)
        args.add_tensor(make_h2d(0, 64));       // addr == 0 writer
        args.add_tensor(make_h2d(200, 64));
        args.tensor(1).tag = TensorArgType::OUTPUT_EXISTING;
        args.tensor(2).tag = TensorArgType::OUTPUT_EXISTING;
        args.tensor(3).tag = TensorArgType::OUTPUT_EXISTING;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), 0);
    }

    // 9. Inline-buffer boundary (16 inline vs 17 spilled to dynamic vector): clean vs writer overlap.
    for (int count : {16, 17}) {
        ChipStorageTaskArgs args;
        for (int i = 0; i < count; ++i) {
            const uint64_t addr = 0x4000ULL + static_cast<uint64_t>(count - i) * 128ULL;
            args.add_tensor(make_h2d(addr, 64));
            if (i % 2) args.tensor(i).tag = TensorArgType::OUTPUT_EXISTING;
        }
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), 0);
        // Overlap with index 1 (OUT writer) so both even and odd counts exercise writer-overlap rejection.
        args.tensor(count - 1).buffer.addr = args.tensor(1).buffer.addr + 16;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), PTO_RUNTIME_ERR_UNSUPPORTED);
    }

    // 10. Full-capacity CHIP_MAX_TENSOR_ARGS (256) tensors in reverse order: clean vs single overlap.
    {
        ChipStorageTaskArgs args;
        for (int i = 0; i < CHIP_MAX_TENSOR_ARGS; ++i) {
            const uint64_t addr = 0x10000ULL + static_cast<uint64_t>(CHIP_MAX_TENSOR_ARGS - i) * 128ULL;
            args.add_tensor(make_h2d(addr, 64));
            if (i % 2) args.tensor(i).tag = TensorArgType::OUTPUT_EXISTING;
        }
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), 0);
        // Make last tensor overlap the previous one with a writer.
        args.tensor(CHIP_MAX_TENSOR_ARGS - 1).buffer.addr = args.tensor(0).buffer.addr + 16;
        EXPECT_EQ(validate_program_tensor_transfers(&args, true), PTO_RUNTIME_ERR_UNSUPPORTED);
    }

    // 11. Invalid args pointer or out-of-range tensor_count_ rejected cleanly.
    {
        EXPECT_EQ(validate_program_tensor_transfers(nullptr, true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        ChipStorageTaskArgs invalid;
        invalid.tensor_count_ = -1;
        EXPECT_EQ(validate_program_tensor_transfers(&invalid, true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        invalid.tensor_count_ = CHIP_MAX_TENSOR_ARGS + 1;
        EXPECT_EQ(validate_program_tensor_transfers(&invalid, true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }
}
