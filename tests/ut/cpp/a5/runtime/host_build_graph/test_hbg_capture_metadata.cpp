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
#include <array>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include "acl/acl.h"
#include "aicpu/hbg_execution_image.h"
#include "aicpu/runtime_launch_view.h"
#include "fixture.h"
#include "kernel_platform_ops.h"

namespace native_admission_test {
namespace {
class CaptureRunner : public Runner {
public:
    auto retain_storage() const { return submission_storage_[0]; }
    int prepare_upload(Runtime &runtime, KernelArgsHelper &helper) {
        return helper.prepare_runtime_args(runtime, mem_alloc_, slot_persistent_args(0));
    }
};

class CaptureMetadataTest : public NativeAdmissionTest {
protected:
    void SetUp() override {
        NativeAdmissionTest::SetUp();
        runner = std::make_unique<CaptureRunner>();
        ASSERT_EQ(runner->execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
        auto &state = runner->kernel_execution_state();
        ASSERT_EQ(state.initialize(0, make_onboard_kernel_context_ops()), 0);
        ASSERT_EQ(state.mark_ready_enqueued(), 0);
        stream = state.hidden_stream(KernelStreamKind::Aicpu);
        ASSERT_NE(stream, nullptr);
        ASSERT_EQ(runner->warm_capture_result_caches(), 0);
    }
    void TearDown() override {
        runner.reset();
        EXPECT_EQ(control().live_host_allocations, 0U);
        NativeAdmissionTest::TearDown();
    }

    static constexpr size_t header = HBG_SNAPSHOT_HEADER_BYTES;
    alignas(header) std::array<uint8_t, 3 * header> working{};
    decltype(working) source{};
    uint64_t word{123}, target{0};
    std::unique_ptr<Runtime> runtime{std::make_unique<Runtime>()};
    std::unique_ptr<CaptureRunner> runner;
    DeviceRunnerBase::PreparedExecution prepared{{1, 1, 0}, *runtime, CallConfig{}, 0};
    KernelArgsHelper &helper{prepared.kernel_args};
    void *stream{nullptr};

    int prepare(size_t bytes = 3 * header) {
        const HostMetadataRegion regions[] = {
            {&target, &word, sizeof(word)}, {working.data(), source.data(), bytes, true}
        };
        int rc = runner->prepare_run_storage(0, /*caller_owned=*/true);
        if (rc == 0) rc = runner->result_storage().args.staged_launch_metadata.prepare(regions, 2, true);
        return rc == 0 ? runner->prepare_upload(*runtime, helper) : rc;
    }
    int stage() { return runner->prepare_caller_resources(prepared); }
    void expect_packet(size_t bytes) {
        RuntimeLaunchView view;
        ASSERT_NE(helper.launch_payload(), nullptr);
        ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(helper.launch_payload())), nullptr);
        ASSERT_NE(view.execution_image(), nullptr);
        EXPECT_EQ(static_cast<const HbgExecutionImage *>(view.execution_image())->bytes, bytes);
    }
    void expect_fallback() {
        auto &c = control();
        c.observed_streams.clear();
        c.deferred_copies.clear();
        c.defer_async_copies = true;
        ASSERT_EQ(stage(), 0);
        LaunchProgressSink sink;
        ASSERT_EQ(publish_for_launch(helper, this, sink), 0);
        expect_packet(source.size());
        EXPECT_TRUE(c.observed_streams.empty());
        EXPECT_TRUE(c.private_upload_streams.empty());
        ASSERT_EQ(c.deferred_copies.size(), 1U);
        const auto &copy = c.deferred_copies.front();
        EXPECT_EQ(copy.stream, this);
        EXPECT_EQ(copy.kind, RT_MEMCPY_HOST_TO_DEVICE);
        EXPECT_EQ(copy.destination, &target);
        EXPECT_EQ(copy.bytes, sizeof(word));
        EXPECT_EQ(std::memcmp(copy.source, &word, sizeof(word)), 0);
    }
};

TEST_F(CaptureMetadataTest, RetainedGenerationsRestoreTheirOwnDeviceSnapshots) {
    auto &c = control();
    auto record = [&] {
        ASSERT_EQ(prepare(), 0);
        c.observed_streams.clear();
        c.defer_async_copies = false;
        ASSERT_EQ(stage(), 0);
        EXPECT_EQ(c.observed_streams, (std::vector<void *>{stream}));
        c.defer_async_copies = true;
        LaunchProgressSink sink;
        ASSERT_EQ(publish_for_launch(helper, this, sink), 0);
        EXPECT_TRUE(sink.submitted());
        expect_packet(header);
    };
    source.fill(11);
    ASSERT_NO_FATAL_FAILURE(record());
    auto first = runner->retain_storage();
    word = 456;
    source.fill(22);
    ASSERT_NO_FATAL_FAILURE(record());
    ASSERT_NE(first->args.device_snapshot, runner->result_storage().args.device_snapshot);
    ASSERT_EQ(c.private_upload_streams, (std::vector<void *>{stream, stream}));
    ASSERT_EQ(c.deferred_copies.size(), 4U);
    for (size_t i : {0U, 2U, 0U}) {
        const auto &metadata = c.deferred_copies[i];
        const auto &body = c.deferred_copies[i + 1];
        EXPECT_EQ(metadata.destination, &target);
        EXPECT_EQ(metadata.bytes, sizeof(target));
        EXPECT_EQ(body.destination, working.data() + header);
        EXPECT_EQ(body.bytes, working.size() - header);
        for (auto &copy : {metadata, body}) {
            EXPECT_EQ(copy.kind, RT_MEMCPY_DEVICE_TO_DEVICE);
            EXPECT_EQ(copy.stream, this);
            std::memcpy(copy.destination, copy.source, copy.bytes);
        }
        EXPECT_EQ(target, i == 0 ? 123U : 456U);
        EXPECT_EQ(working[header], i == 0 ? 11 : 22);
    }
}

TEST_F(CaptureMetadataTest, CallerPreparationPublishesTheSameImageBeforeOrDuringRecordingAndInEager) {
    auto &c = control();
    enum class Mode { Eager, PrepareBeforeRecording, PrepareWhileRecording };
    for (auto mode : {Mode::Eager, Mode::PrepareBeforeRecording, Mode::PrepareWhileRecording}) {
        SCOPED_TRACE(static_cast<int>(mode));
        c.recording_stream = mode == Mode::PrepareWhileRecording ? this : nullptr;
        c.private_upload_streams.clear();
        c.deferred_copies.clear();
        c.defer_async_copies = false;
        ++word;
        ASSERT_EQ(prepare(), 0);
        c.observed_streams.clear();
        c.stream_sync_hook = [preparing = std::this_thread::get_id()] {
            EXPECT_EQ(std::this_thread::get_id(), preparing);
        };
        const int rc = stage();
        c.stream_sync_hook = {};
        ASSERT_EQ(rc, 0);
        EXPECT_EQ(c.private_upload_streams, (std::vector<void *>{stream}));
        EXPECT_EQ(c.observed_streams, (std::vector<void *>{stream}));
        c.recording_stream = mode == Mode::Eager ? nullptr : this;
        c.observed_streams.clear();
        c.defer_async_copies = true;
        LaunchProgressSink sink;
        ASSERT_EQ(publish_for_launch(helper, this, sink), 0);
        EXPECT_TRUE(sink.submitted());
        EXPECT_EQ(c.capture_queries, 0U);
        EXPECT_EQ(c.capture_mode_exchanges, 0U);
        EXPECT_TRUE(c.observed_streams.empty());
        expect_packet(header);
        ASSERT_EQ(c.deferred_copies.size(), 2U);
        for (const auto &copy : c.deferred_copies) {
            EXPECT_EQ(copy.kind, RT_MEMCPY_DEVICE_TO_DEVICE);
            EXPECT_EQ(copy.stream, this);
        }
        EXPECT_EQ(c.deferred_copies.front().destination, &target);
        EXPECT_EQ(std::memcmp(c.deferred_copies.front().source, &word, sizeof(word)), 0);
        EXPECT_EQ(c.deferred_copies.back().destination, working.data() + header);
    }
}

TEST_F(CaptureMetadataTest, FailedPinnedGrowthKeepsThePrerequisiteSourceAndFullPacket) {
    ASSERT_EQ(prepare(), 0);
    auto &slot = runner->result_storage().args;
    auto &c = control();
    c.selected_host_free = slot.runtime_upload_source;
    ASSERT_NE(c.selected_host_free, nullptr);
    ASSERT_EQ(slot.runtime_upload_bytes, sizeof(word));
    const auto attempts = c.host_allocations;
    c.host_alloc_rc = -77;
    ASSERT_NO_FATAL_FAILURE(expect_fallback());
    EXPECT_EQ(c.host_allocations, attempts + 1);
    EXPECT_EQ(c.selected_host_free_attempts, 0U);
    EXPECT_EQ(slot.runtime_upload_source, c.selected_host_free);
    EXPECT_EQ(c.deferred_copies.front().source, c.selected_host_free);
    EXPECT_EQ(slot.device_snapshot, nullptr);
    EXPECT_EQ(slot.snapshot_capacity, 0U);
}

TEST_F(CaptureMetadataTest, FailedPinnedReleaseStopsStagingAndIsRetriedAtClose) {
    ASSERT_EQ(prepare(), 0);
    auto &c = control();
    c.selected_host_free = runner->result_storage().args.runtime_upload_source;
    c.selected_host_free_rc = -78;
    EXPECT_EQ(stage(), -78);
    c.selected_host_free_rc = 0;
    EXPECT_TRUE(c.private_upload_streams.empty());
    EXPECT_EQ(c.selected_host_free_attempts, 1U);
    ASSERT_EQ(runner->finalize(), 0);
    EXPECT_EQ(c.selected_host_free_attempts, 2U);
}

TEST_F(CaptureMetadataTest, FailedPrivateUploadDrainsBeforeReuseWithoutRepublishing) {
    ASSERT_EQ(prepare(), 0);
    auto &c = control();
    c.observed_streams.clear();
    c.defer_async_copies = true;
    c.private_upload_rc = -73;
    ASSERT_EQ(stage(), -73);
    ASSERT_EQ(c.deferred_copies.size(), 1U);
    const auto copy = c.deferred_copies.front();
    auto &slot = runner->result_storage().args;
    ASSERT_EQ(copy.source, slot.runtime_upload_source);
    ASSERT_EQ(copy.destination, slot.device_snapshot);
    c.selected_host_free = slot.runtime_upload_source;
    c.selected_free = slot.device_snapshot;
    LaunchProgressSink sink;
    EXPECT_EQ(publish_for_launch(helper, this, sink), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(sink.submitted());
    c.stream_sync_rc = -74;
    EXPECT_EQ(runner->prepare_run_storage(0, /*caller_owned=*/false), -74);
    c.stream_sync_rc = 0;
    KernelArgsHelper successor;
    EXPECT_EQ(runner->prepare_upload(*runtime, successor), PTO_RUNTIME_ERR_INVALID_STATE);
    ASSERT_EQ(c.selected_host_free_attempts, 0U);
    ASSERT_EQ(c.selected_free_attempts, 0U);
    EXPECT_EQ(std::memcmp(copy.source, &word, sizeof(word)), 0);
    std::memcpy(copy.destination, copy.source, copy.bytes);
    ASSERT_EQ(runner->prepare_run_storage(0, /*caller_owned=*/false), 0);
    EXPECT_EQ(c.observed_streams, (std::vector<void *>{stream, stream}));
    EXPECT_EQ(c.private_upload_streams, (std::vector<void *>{stream}));
    EXPECT_EQ(c.async_memset_calls, 1U);
    EXPECT_EQ(publish_for_launch(helper, this, sink), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(sink.submitted());
    EXPECT_EQ(runner->prepare_upload(*runtime, successor), 0);
}

TEST_F(CaptureMetadataTest, TimedOutPrivateUploadDrainsBeforeFreeOnCloseRetry) {
    ASSERT_EQ(prepare(), 0);
    auto &c = control();
    c.observed_streams.clear();
    c.stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
    EXPECT_EQ(stage(), ACL_ERROR_RT_STREAM_SYNC_TIMEOUT);
    c.selected_host_free = runner->result_storage().args.runtime_upload_source;
    c.selected_free = runner->result_storage().args.device_snapshot;
    EXPECT_EQ(runner->finalize(), ACL_ERROR_RT_STREAM_SYNC_TIMEOUT);
    c.stream_sync_rc = 0;
    EXPECT_EQ(c.selected_host_free_attempts, 0U);
    EXPECT_EQ(c.selected_free_attempts, 0U);
    ASSERT_EQ(runner->finalize(), 0);
    EXPECT_EQ(c.observed_streams, (std::vector<void *>{stream, stream, stream}));
    EXPECT_EQ(c.private_upload_streams, (std::vector<void *>{stream}));
    EXPECT_EQ(c.async_memset_calls, 1U);
    EXPECT_EQ(c.selected_host_free_attempts, 1U);
    EXPECT_EQ(c.selected_free_attempts, 1U);
}

TEST_F(CaptureMetadataTest, FailedWorkerClearRetriesTheClearButTimeoutOnlyRetriesTheWait) {
    auto &c = control();
    c.fail_async_memset = 1;
    ASSERT_EQ(runner->prepare_run_storage(0, /*caller_owned=*/true), -872);
    c.stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
    EXPECT_EQ(runner->prepare_run_storage(0, /*caller_owned=*/true), ACL_ERROR_RT_STREAM_SYNC_TIMEOUT);
    c.stream_sync_rc = 0;
    ASSERT_EQ(runner->prepare_run_storage(0, /*caller_owned=*/true), 0);
    EXPECT_EQ(c.async_memset_calls, 2U);
    EXPECT_TRUE(runner->result_storage().args.workers_initialized);
}

TEST_F(CaptureMetadataTest, SnapshotGrowthExceptionCannotFreeAReusedDeviceAddress) {
    ASSERT_EQ(prepare(2 * header), 0);
    ASSERT_EQ(stage(), 0);
    auto &slot = runner->result_storage().args;
    auto &allocator = *helper.allocator_;
    auto &c = control();
    c.selected_free = slot.device_snapshot;
    const auto bytes = slot.snapshot_capacity;
    ASSERT_NE(c.selected_free, nullptr);
    ASSERT_EQ(bytes, 2 * header);
    helper.release_run_view();
    ASSERT_EQ(prepare(), 0);
    c.reuse_once = {c.selected_free, bytes};
    refuse_next_host_allocation = true;
    EXPECT_THROW(stage(), std::bad_alloc);
    EXPECT_EQ(c.selected_free_attempts, 1U);
    EXPECT_EQ(slot.device_snapshot, nullptr);
    EXPECT_EQ(slot.snapshot_capacity, 0U);
    void *successor = allocator.alloc(bytes);
    ASSERT_EQ(successor, c.selected_free);
    EXPECT_EQ(release_slot_persistent_args(slot, allocator), 0);
    EXPECT_EQ(c.selected_free_attempts, 1U);
    EXPECT_TRUE(allocator.owning_allocation(successor, nullptr, nullptr));
    EXPECT_EQ(allocator.free(successor), 0);
}

TEST_F(CaptureMetadataTest, SnapshotGrowthPreservesFailedFreeAndFallsBackOnAllocationFailure) {
    ASSERT_EQ(prepare(2 * header), 0);
    ASSERT_EQ(stage(), 0);
    auto &slot = runner->result_storage().args;
    auto &c = control();
    c.selected_free = slot.device_snapshot;
    helper.release_run_view();
    ASSERT_EQ(prepare(), 0);
    c.selected_free_rc = -75;
    EXPECT_EQ(stage(), -75);
    c.selected_free_rc = 0;
    EXPECT_EQ(slot.device_snapshot, c.selected_free);
    EXPECT_EQ(slot.snapshot_capacity, 2 * header);
    helper.release_run_view();
    ASSERT_EQ(prepare(), 0);
    c.failed_allocation_bytes = source.size();
    ASSERT_EQ(stage(), 0);
    EXPECT_EQ(slot.device_snapshot, nullptr);
    EXPECT_EQ(slot.snapshot_capacity, 0U);
    EXPECT_EQ(c.selected_free_attempts, 2U);
    EXPECT_EQ(c.private_upload_streams.size(), 1U);
    LaunchProgressSink sink;
    ASSERT_EQ(publish_for_launch(helper, this, sink), 0);
    EXPECT_EQ(target, word);
}

TEST_F(CaptureMetadataTest, SnapshotGrowthRetainsUnusableAllocationOnlyForReleaseRetry) {
    ASSERT_EQ(prepare(), 0);
    auto &c = control();
    c.failed_allocation_bytes = source.size();
    c.allocation_failure_with_storage = true;
    c.free_rc = -76;
    EXPECT_EQ(stage(), -76);
    c.free_rc = 0;
    auto &slot = runner->result_storage().args;
    EXPECT_EQ(slot.device_snapshot, c.allocated_device_blocks.back().first);
    EXPECT_EQ(slot.snapshot_capacity, 0U);
    EXPECT_TRUE(c.private_upload_streams.empty());
    EXPECT_EQ(runner->finalize(), 0);
}

}  // namespace
}  // namespace native_admission_test
