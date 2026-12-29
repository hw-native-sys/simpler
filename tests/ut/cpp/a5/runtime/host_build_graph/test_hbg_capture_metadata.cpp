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
#include <vector>
#include "acl/acl.h"
#include "aicpu/hbg_execution_image.h"
#include "aicpu/runtime_launch_view.h"
#include "callable.h"
#include "chip_callable_layout.h"
#include "fixture.h"
#include "host_build_graph/host/orch_ops.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "kernel_platform_ops.h"

namespace native_admission_test {
namespace {
class CaptureRunner : public Runner {
public:
    const auto &select_uploaded_callable(uint64_t hash) {
        callables_.at(1).chip_buffer_hash = hash;
        return chip_callable_buffers_.at(hash);
    }
    void use_ordinary_task() {
        static OrchContext *current;
        static struct {
            void (*entry)(const ChipTaskArgs &);
            void (*bind)(OrchContext *);
            void (*finish)();
        } callbacks{
            [](const ChipTaskArgs &args) {
                auto *ctx = current;
                MixedKernels kernels{};
                kernels.aiv0_kernel_id = 0;
                CoreTaskArgs task;
                task.add_input(args.tensor(0).ref());
                task.add_scalar(args.scalar(0));
                ASSERT_TRUE(ctx->ops->submit_task(ctx, kernels, task).task_id().is_valid());
            },
            [](OrchContext *ctx) {
                current = ctx;
            },
            []() {
                current = nullptr;
            }
        };
        callables_[1].host_orch_func_ptr = &callbacks;
        static auto binary = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
        reinterpret_cast<CoreCallable *>(binary.data())->set_resolved_addr(0x1000);
        auto &table = chip_callable_buffers_[1];
        table.object_table = {reinterpret_cast<uint64_t>(binary.data())};
        table.table_len = 1;
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        int rc = Runner::prepare_execution(runtime, config, slot, identity, out);
        if (rc == 0) rc = ensure_device_run_result_region(identity, (*out)->kernel_args, (*out)->dfx);
        return rc == 0 ? init_runtime_args_with_metadata(runtime, (*out)->kernel_args, slot_persistent_args(slot)) : rc;
    }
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
        ASSERT_EQ(runner->latch_test_kernel(), 0);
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
    void record_image(Attempt &run, uint64_t value) {
        auto &c = control();
        run.caller_owned = true;
        run.args.tensor(0).address_space = AddressSpace::DEVICE;
        run.args.tensor(0).transfer = TensorTransfer::NONE;
        run.args.add_scalar(value);
        c.defer_async_copies = false;
        ASSERT_EQ(run.prepare(), 0);
        auto &args = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage)->prepared_execution->kernel_args;
        c.defer_async_copies = true;
        LaunchProgressSink sink;
        ASSERT_EQ(publish_for_launch(args, this, sink), 0);
        ASSERT_TRUE(c.deferred_copies.empty());
        EXPECT_FALSE(sink.submitted());
    }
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

TEST_F(CaptureMetadataTest, UploadKeepsSparseKernelMetadataOnHostAcrossBindings) {
    runner->use_ordinary_task();
    const uint8_t code[] = {1, 2, 3, 4};
    const int32_t ids[] = {0, 19};
    auto make_image = [&](ArgDirection direction) {
        const ArgDirection mixed[] = {ArgDirection::IN, direction};
        const std::vector<uint8_t> children[] = {
            make_callable<CORE_MAX_TENSOR_ARGS>(mixed, 1, code, sizeof(code), CALLABLE_ALIGN),
            make_callable<CORE_MAX_TENSOR_ARGS>(mixed, 2, code, sizeof(code), CALLABLE_ALIGN)
        };
        return make_chip_callable(nullptr, 0, "orch", code, sizeof(code), ids, children, 2, "");
    };
    const auto first = make_image(ArgDirection::OUT);
    const auto second = make_image(ArgDirection::INOUT);
    const auto *chip = reinterpret_cast<const ChipCallable *>(first.data());
    const auto *other = reinterpret_cast<const ChipCallable *>(second.data());
    const auto hash = compute_chip_callable_layout(chip).content_hash;
    auto &transport = control();
    // Fail exactly a code-only upload. An appended table would change the transfer size.
    transport.copy_error_bytes = first.size();
    transport.copy_rc = -17;
    EXPECT_EQ(runner->upload_chip_callable_buffer(chip), 0u);
    transport.copy_rc = 0;
    const size_t uploads = transport.uploads.size();
    const uint64_t address = runner->upload_chip_callable_buffer(chip);
    ASSERT_NE(address, 0u);
    ASSERT_EQ(runner->upload_chip_callable_buffer(chip), address);
    EXPECT_EQ(transport.uploads.size(), uploads + 1);
    ASSERT_NE(runner->upload_chip_callable_buffer(other), 0u);
    const auto &block = runner->select_uploaded_callable(hash);
    EXPECT_EQ(block.total_size, first.size());
    EXPECT_EQ(block.refcount, 2);
    EXPECT_EQ(block.object_table_dev, 0u);
    static_assert(!Runtime::USES_DEVICE_CALLABLE_TABLE);
    Attempt a(*runner, 0, 101), b(*runner, 1, 102);
    ASSERT_NO_FATAL_FAILURE(record_image(a, 17));
    runner->select_uploaded_callable(compute_chip_callable_layout(other).content_hash);
    ASSERT_NO_FATAL_FAILURE(record_image(b, 33));
    const auto &ra = *static_cast<NativeRunContext<DeviceRunnerBase> *>(a.storage)->runtime;
    const auto &rb = *static_cast<NativeRunContext<DeviceRunnerBase> *>(b.storage)->runtime;
    EXPECT_EQ(ra.callable_table_len(), 20u);
    EXPECT_EQ(ra.get_function_bin_addr(18), 0u);
    EXPECT_EQ(ra.get_function_bin_addr(19), address + offsetof(ChipCallable, storage_) + chip->child_offset(1));
    ASSERT_NE(ra.callable_signatures(), nullptr);
    ASSERT_NE(rb.callable_signatures(), nullptr);
    EXPECT_EQ(ra.callable_signatures()[19].sig(1), ArgDirection::OUT);
    EXPECT_EQ(rb.callable_signatures()[19].sig(1), ArgDirection::INOUT);
}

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

TEST_F(CaptureMetadataTest, RelocatesTensorArgumentsInEachDeliveredPacketAfterWorkingStorageIsOverwritten) {
    runner->use_ordinary_task();
    Attempt a(*runner, 0, 101), b(*runner, 1, 102);
    ASSERT_NO_FATAL_FAILURE(record_image(a, 17));
    ASSERT_NO_FATAL_FAILURE(record_image(b, 33));
    auto *arena = static_cast<uint8_t *>(runner->acquire_pooled_runtime_arena(0));
    ASSERT_NE(arena, nullptr);
    // Keep every delivery alive so a stale pointer cannot pass through allocator reuse.
    std::vector<std::vector<uint8_t>> deliveries;
    auto replay = [&](Attempt &run, uint64_t expected) {
        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
        auto &args = state->prepared_execution->kernel_args;
        RuntimeLaunchView view;
        const auto *launch = static_cast<const KernelArgs *>(args.launch_payload());
        ASSERT_NE(launch, nullptr);
        ASSERT_NE(view.bind(*launch), nullptr);
        ASSERT_NE(view.execution_image(), nullptr);
        const auto bytes = view.execution_image_bytes();
        auto &buffer = deliveries.emplace_back(bytes + HBG_IMAGE_ALIGNMENT);
        const auto offset = hbg_execution_image_offset(reinterpret_cast<uintptr_t>(buffer.data()));
        auto *packet = reinterpret_cast<uint8_t *>(offset);
        std::memcpy(packet, view.execution_image(), bytes);
        HbgExecutionImage image{};
        std::memcpy(&image, packet, sizeof(image));
        ASSERT_EQ(image.working_address, reinterpret_cast<uint64_t>(arena));
        ASSERT_EQ(image.reference_count, 1U);
        ASSERT_EQ(image.mutable_prefix_bytes, header);
        ASSERT_EQ(image.bytes, state->runtime->dev.sm_image_bytes);
        const auto calendar_offset = state->runtime->dev.scheduler_bootstrap.packet_calendar_offset;
        ASSERT_GT(calendar_offset, header);
        ASSERT_LT(calendar_offset, image.bytes);
        // RTS offsets name bytes in the whole launch. Only the image section lives in this copy.
        const size_t section =
            static_cast<const uint8_t *>(view.execution_image()) - reinterpret_cast<const uint8_t *>(launch);
        ASSERT_EQ(args.launch_relocations().size(), 1U);
        const auto &rel = args.launch_relocations().front();
        const auto begin = section + sizeof(image) + header;
        const auto end = section + sizeof(image) + image.bytes;
        ASSERT_LE(end, section + bytes);
        ASSERT_GE(rel.addrOffset, begin);
        ASSERT_LE(rel.addrOffset + 2 * sizeof(uint64_t), end);
        ASSERT_GE(rel.dataOffset, begin);
        ASSERT_LE(rel.dataOffset + sizeof(simpler::hbg::Tensor), end);
        auto *slot = packet + (rel.addrOffset - section);
        const auto address = reinterpret_cast<uint64_t>(packet + (rel.dataOffset - section));
        ASSERT_EQ(reinterpret_cast<uintptr_t>(slot) % HBG_IMAGE_ALIGNMENT, 0U);
        ASSERT_EQ(address % alignof(simpler::hbg::Tensor), 0U);
        std::memcpy(slot, &address, sizeof(address));
        const std::vector<uint8_t> delivered(packet, packet + bytes);
        std::memset(arena, 0xcc, header);
        const auto maintain = [](const void *, size_t) {};
        ASSERT_TRUE(valid_calendar_launch_image(packet, bytes, arena, image.bytes, maintain));
        EXPECT_FALSE(valid_calendar_launch_image(packet, bytes, arena + header, image.bytes, maintain));
        EXPECT_FALSE(valid_calendar_launch_image(packet, bytes, arena, image.bytes - header, maintain));
        auto *ref = reinterpret_cast<HbgImageReference *>(packet + sizeof(image) + image.bytes);
        ++ref->image_offset;
        EXPECT_FALSE(valid_calendar_launch_image(packet, bytes, arena, image.bytes, maintain));
        --ref->image_offset;
        ASSERT_EQ(restore_calendar_execution_image(packet, bytes, maintain, maintain), 0);
        const auto *initial = reinterpret_cast<SharedMemoryHeader *>(arena)->tasks.initial_storage;
        ASSERT_EQ(reinterpret_cast<const uint8_t *>(initial), packet + sizeof(image) + header);
        ASSERT_EQ(initial->payload.tensor_count, 1);
        ASSERT_EQ(initial->payload.scalar_count, 1);
        const auto *tensor = initial->payload.tensor_data();
        ASSERT_EQ(reinterpret_cast<uint64_t>(tensor), address);
        EXPECT_EQ(tensor->buffer.addr, reinterpret_cast<uint64_t>(run.bytes.data()));
        const auto *argv = reinterpret_cast<const uint64_t *>(slot);
        ASSERT_EQ(initial->payload.scalar_data(), argv + 1);
        EXPECT_EQ(argv[0], reinterpret_cast<uint64_t>(tensor));
        EXPECT_EQ(argv[1], expected);
        EXPECT_EQ(std::memcmp(packet, delivered.data(), bytes), 0);
    };
    ASSERT_NO_FATAL_FAILURE(replay(a, 17));
    ASSERT_NO_FATAL_FAILURE(replay(b, 33));
    ASSERT_NO_FATAL_FAILURE(replay(a, 17));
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
