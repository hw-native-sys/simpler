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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>

#include <gtest/gtest.h>

#include "chip_run_lane.h"
#include "chip_worker.h"

// The fake prepare leaves a live carrier with no proof that the device stopped using Host storage.
// The fixture is the only code allowed to seed and inspect this otherwise private ledger.
struct ChipWorkerQuiesceTestPeer : public ::testing::Test {
protected:
    static constexpr int kFailure = -5;
    static constexpr uint32_t kDepth = 2;
    static constexpr size_t kStorageBytes = 64;
    static constexpr uint64_t kRunId = 101;
    static_assert(kStorageBytes >= kNativeRunPrepareReleaseBytes);

    void SetUp() override {
        worker.initialized_ = true;
        worker.pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, kDepth, {}};
        worker.pipeline_generations_.resize(kDepth);
        worker.configure_runtime_storage(kDepth, kStorageBytes, alignof(std::max_align_t));
        worker.prepare_run_fn_ = [](void *, void *storage, int32_t, const void *, const CallConfig *,
                                    const NativeRunDescriptor *) {
            new (storage) uint64_t{kNativeRunContextMagic};
            return kFailure;
        };
        worker.launch_run_fn_ = unexpected_operation;
        worker.poll_run_fn_ = unexpected_operation;
        worker.wait_run_fn_ = unexpected_operation;
        worker.wait_run_completion_fn_ = unexpected_operation;
        worker.finalize_run_fn_ = [](void *ctx, void *storage, char *, size_t) {
            return unexpected_operation(ctx, storage);
        };
        worker.supports_concurrent_native_prepare_fn_ = [](void *) {
            return 1;
        };
        worker.supports_joined_native_launch_fn_ = [](void *) {
            return 0;
        };
        worker.credit_generation_fn_ = [](void *) {
            return uint64_t{1};
        };
        worker.credit_wait_fn_ = [](void *, uint64_t, int32_t) {
            return -1;
        };
        worker.credit_cancel_fn_ = [](void *) {};
        worker.validate_execution_context_fn_ = [](void *) {
            return 0;
        };
        worker.device_ctx_ = this;
        worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    }

    void TearDown() override {
        // The fake context has no device owner to reset. Drop just its unproven test record.
        worker.set_exported_device_regions_live(false);
        worker.comm_cleanup_unconfirmed_ = false;
        worker.comm_reclamation_unconfirmed_ = false;
        worker.native_runs_.clear();
        worker.device_ctx_ = nullptr;
        worker.finalize();
    }

    static int unexpected_operation(void *, void *) {
        ADD_FAILURE() << "an unproven failed prepare cannot be launched or finalized";
        return kFailure;
    }

    void retain_exports() {
        worker.set_exported_device_regions_live(true, true);
        ASSERT_TRUE(worker.holds_live_comm_resources());
        ASSERT_EQ(worker.joined_comm_generation(), 0u);
        ASSERT_EQ(worker.quiesce_host_uses_fn_, nullptr);
    }

    void fail_prepare() {
        ChipStorageTaskArgs args{};
        ChipTensor tensor{};
        const uint32_t shape = 1;
        tensor.init_external(&host_byte, 1, &shape, 1, DataType::UINT8, AddressSpace::HOST);
        args.add_tensor(tensor);
        const PipelineSlotLease lease{0, 0, kRunId};
        const ChipRun failed = worker.run_lane_->submit(1, args, CallConfig{}, lease, kRunId, kRunId, nullptr, 0, true);
        ASSERT_TRUE(failed.owner_recovery_required());
        ASSERT_EQ(worker.unproven_native_run_count(), 1u);
        original = *worker.native_runs_.begin();
        ASSERT_TRUE(original->idle_for_teardown());
    }

    void install_drain(int rc) {
        drain_result = rc;
        worker.quiesce_host_uses_fn_ = [](void *ctx) {
            auto &fixture = *static_cast<ChipWorkerQuiesceTestPeer *>(ctx);
            ++fixture.drain_calls;
            return fixture.drain_result;
        };
    }

    void expect_retained_run() const {
        EXPECT_FALSE(worker.host_uses_quiesced_);
        ASSERT_EQ(worker.unproven_native_run_count(), 1u);
        EXPECT_EQ(*worker.native_runs_.begin(), original);
    }

    void expect_unconfirmed_cleanup() {
        try {
            (void)worker.quiesce_host_uses();
            FAIL() << "an unretained exported region must keep cleanup unconfirmed";
        } catch (const std::runtime_error &error) {
            EXPECT_STREQ(
                error.what(),
                "communication cleanup is unconfirmed; keeping communication owners, streams, device context and host "
                "runtime"
            );
        }
        expect_retained_run();
        EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
        EXPECT_EQ(drain_calls, 0);
    }

    void expect_quiesced() const {
        EXPECT_TRUE(worker.host_uses_quiesced_);
        EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
        EXPECT_FALSE(worker.ccu_cleanup_unconfirmed_);
        EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    }

    uint8_t host_byte{};
    int drain_calls{};
    int drain_result{};
    ChipWorker worker;
    std::shared_ptr<ChipWorker::NativeRunEntry> original;
};

using ChipWorkerQuiesceTest = ChipWorkerQuiesceTestPeer;

TEST_F(ChipWorkerQuiesceTest, RetainedRegionsStillRequireProofOfLastDeviceUse) {
    ASSERT_NO_FATAL_FAILURE(retain_exports());
    ASSERT_NO_FATAL_FAILURE(fail_prepare());

    EXPECT_THROW((void)worker.quiesce_host_uses(), std::runtime_error);
    expect_retained_run();
    install_drain(kFailure);
    EXPECT_THROW((void)worker.quiesce_host_uses(), std::runtime_error);
    EXPECT_EQ(drain_calls, 1);
    expect_retained_run();

    install_drain(0);
    EXPECT_TRUE(worker.quiesce_host_uses());
    EXPECT_EQ(drain_calls, 2);
    expect_quiesced();
}

TEST_F(ChipWorkerQuiesceTest, UnretainedExportedRegionsThrowUnconfirmedCleanup) {
    worker.set_exported_device_regions_live(true);
    ASSERT_NO_FATAL_FAILURE(fail_prepare());
    expect_unconfirmed_cleanup();
}

TEST_F(ChipWorkerQuiesceTest, UnretainedExportedRegionsThrowBeforeDrainEntry) {
    worker.set_exported_device_regions_live(true);
    install_drain(0);
    ASSERT_NO_FATAL_FAILURE(fail_prepare());
    expect_unconfirmed_cleanup();
}

TEST_F(ChipWorkerQuiesceTest, MissingDrainWithoutRetainedRegionsIsAnError) {
    ASSERT_NO_FATAL_FAILURE(fail_prepare());
    EXPECT_THROW((void)worker.quiesce_host_uses(), std::runtime_error);
    expect_retained_run();
}
