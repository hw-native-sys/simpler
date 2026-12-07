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

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "common/l0_profiling.h"
#include "host/l0_capture_collector.h"
#include "runtime_status/error_codes.h"
#include "common/platform/support/profiling_copy_fault.h"

extern "C" int l0_test_hal_open_channels();
extern "C" void l0_test_hal_fail_stop(int rc);
extern "C" void l0_test_hal_reset();

extern "C" int rtMemset(void *destination, size_t capacity, int32_t value, size_t bytes) {
    if (bytes > capacity) return -1;
    std::memset(destination, value, bytes);
    return 0;
}

class L0CaptureSessionIo : public testing::TestWithParam<size_t> {
protected:
    L0CaptureSession session;
    std::vector<void *> allocations;

    void SetUp() override {
        copy_fault::reset();
        ASSERT_EQ(
            session.reserve(
                0, 1, L0RingSize{},
                [this](size_t bytes, void *&pointer) {
                    pointer = std::malloc(bytes);
                    allocations.push_back(pointer);
                    return pointer ? 0 : SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
                },
                [this](void *pointer) {
                    allocations.erase(std::find(allocations.begin(), allocations.end(), pointer));
                    std::free(pointer);
                    return 0;
                }
            ),
            0
        );
        ASSERT_EQ(session.reset_epoch(42, 1), 0);
    }

    void TearDown() override {
        session.reset(true);
        for (void *pointer : allocations)
            std::free(pointer);
        copy_fault::reset();
    }
};

TEST_P(L0CaptureSessionIo, SnapshotReadFailureRequiresDeviceReset) {
    copy_fault::arm({GetParam(), -7});

    EXPECT_EQ(session.read_terminal_snapshot(), -7);
    EXPECT_EQ(copy_fault::counts().from_device_failures, 1);
    EXPECT_TRUE(session.device_io_failed());
    EXPECT_NE(session.read_terminal_snapshot(), 0);
    EXPECT_EQ(copy_fault::counts().from_device_failures, 1);

    session.reset(true);
    EXPECT_TRUE(session.device_io_failed());
}

INSTANTIATE_TEST_SUITE_P(
    SnapshotStages, L0CaptureSessionIo, testing::Values(sizeof(L0CoreRegSnapshot), sizeof(L0CoreEndSnapshot))
);

class L0CollectorLifecycle : public testing::Test {
protected:
    L0CaptureChannels channels;
    L0CaptureCollector collector;
    NativeRunIdentity identity{42, 7, 19, 0};
    std::vector<void *> allocations;
    size_t frees{0};
    void *failing_free{nullptr};

    std::filesystem::path path;

    void SetUp() override {
        std::string pattern = (std::filesystem::temp_directory_path() / "simpler-l0-XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        path = pattern;
        // The HAL fixture exposes driver device 5.
        const char *previous = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
        const std::string saved = previous ? previous : "";
        const bool restore = previous != nullptr;
        ASSERT_EQ(setenv("ASCEND_RT_VISIBLE_DEVICES", "5", 1), 0);
        const int rc = channels.open(0);
        if (restore) {
            ASSERT_EQ(setenv("ASCEND_RT_VISIBLE_DEVICES", saved.c_str(), 1), 0);
        } else {
            ASSERT_EQ(unsetenv("ASCEND_RT_VISIBLE_DEVICES"), 0);
        }
        ASSERT_EQ(rc, 0);
    }

    int prepare_terminal(bool stopped, uint32_t produced, int core_count = 1, L0RingSize size = {}) {
        int rc = initialize(identity, core_count, size);
        if (rc != 0) return rc;
        rc = collector.start_slot(identity, path.string(), channels);
        if (rc != 0) return rc;
        return collector.configure_run(identity, [=](L0ConfigArgs &args) {
            const auto *buffers = reinterpret_cast<const uint64_t *>(args.gm_addr_table);
            auto *start = reinterpret_cast<L0CoreRegSnapshot *>(args.snapshots);
            auto *end = reinterpret_cast<L0CoreEndSnapshot *>(args.end_snapshots);
            for (int i = 0; i < core_count; ++i) {
                start[i].requested_base = buffers[i];
                start[i].observed_base = buffers[i];
                start[i].observed_len = args.buffer_len;
                start[i].observed_global_en = 1;
                start[i].initial_wptr = 0;
                start[i].initial_samp_wrt = 0;
                end[i].wptr = produced;
                end[i].samp_wrt = produced;
                end[i].reserved = L0_DFX_STATUS_STAGED;
                auto *state = l0_dfx_state(reinterpret_cast<void *>(args.dfx_shm), i);
                state->producer_stopped = stopped;
                state->core_type = L0_DFX_CORE_TYPE_AIC;
                const uint32_t words[]{0xE0000001u, 0xE0000000u, 0xE0000000u, 0xE0000000u,
                                       0xF0000001u, 0xF0010001u, 0xF0000001u, 0xEFFFFFFFu};
                std::memcpy(reinterpret_cast<void *>(buffers[i]), words, sizeof(words));
            }
            return 0;
        });
    }

    int initialize(const NativeRunIdentity &run, int core_count = 1, L0RingSize size = {}) {
        const int rc = collector.reserve_slot(
            0, core_count, size,
            [this](size_t bytes, void *&pointer) {
                pointer = std::malloc(bytes);
                if (pointer != nullptr) allocations.push_back(pointer);
                return pointer ? 0 : SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
            },
            [this](void *pointer) {
                ++frees;
                if (pointer == failing_free) return -23;
                allocations.erase(std::find(allocations.begin(), allocations.end(), pointer));
                std::free(pointer);
                return 0;
            }
        );
        return rc == 0 ? collector.prepare_slot(run, 1) : rc;
    }

    void TearDown() override {
        channels.close(true);
        collector.finalize_capture(true);
        l0_test_hal_reset();
        if (!path.empty()) std::filesystem::remove_all(path);
        for (void *pointer : allocations)
            std::free(pointer);
        copy_fault::reset();
    }
};

TEST(L0CaptureSizing, MultiGiBSetReachesAllocatorAndUnrepresentableCapacityDoesNot) {
    L0CaptureSession session;
    std::vector<size_t> attempts;
    auto fail_allocation = [&](size_t bytes, void *&) {
        attempts.push_back(bytes);
        return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    };
    auto free = [](void *) {
        return 0;
    };
    // Each requested set of 36 rings exceeds 4 GiB. No large allocation
    // takes place in this test; the allocator records only the first request.
    EXPECT_EQ(session.reserve(0, 36, {128}, fail_allocation, free), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(session.reserve(0, 36, {4095}, fail_allocation, free), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(session.reserve(0, 36, {4096}, fail_allocation, free), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(session.reserve(0, 36, {UINT32_MAX}, fail_allocation, free), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(
        attempts,
        (std::vector<size_t>{(128u << 20) + L0_DFX_TAIL_HEADROOM_BYTES, (4095u << 20) + L0_DFX_TAIL_HEADROOM_BYTES})
    );
    EXPECT_FALSE(session.device_io_failed());
}

TEST_F(L0CollectorLifecycle, TerminalRejectsAWriteBeyondTheConfiguredPayloadLength) {
    L0RingSize small{1};
    ASSERT_EQ(prepare_terminal(true, small.length() + 1, 1, small), 0);
    EXPECT_NE(collector.collect_slot(identity), 0);
    EXPECT_FALSE(collector.device_io_failed());
    EXPECT_EQ(std::filesystem::file_size(path / "l0_dfx_capture/l0_raw/run_42/core_0.bin"), 0u);
}

TEST_F(L0CollectorLifecycle, RemappedDeviceOwnsClockAndChannelsAcrossRuns) {
    const int count = l0_test_hal_open_channels();
    ASSERT_GT(count, 0);
    EXPECT_EQ(channels.aic_frequency_hz(), 1300000000u);
    EXPECT_EQ(channels.aiv_frequency_hz(), 1400000000u);
    EXPECT_EQ(channels.open(0), 0);
    EXPECT_EQ(l0_test_hal_open_channels(), count);
    EXPECT_EQ(channels.close(), 0);
    EXPECT_EQ(l0_test_hal_open_channels(), 0);
}

TEST_F(L0CollectorLifecycle, RingFreeFailureAtTeardownBlocksReuse) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    ASSERT_EQ(collector.collect_slot(identity), 0);
    failing_free = allocations.front();
    collector.finalize_capture(false);
    EXPECT_EQ(allocations.size(), 2u);  // Failed ring and remaining metadata stay owned until reset.
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_NE(initialize(identity), 0);
}

TEST_F(L0CollectorLifecycle, MetadataFreeFailureAtTeardownBlocksReuse) {
    ASSERT_EQ(initialize(identity), 0);
    failing_free = allocations.back();
    collector.finalize_capture(false);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(allocations.size(), 1u);
    EXPECT_NE(initialize(identity), 0);
}

TEST_F(L0CollectorLifecycle, IdleFinalizationDoesNotCreateDeviceFailure) {
    collector.finalize_capture(true);
    EXPECT_FALSE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
}

TEST_F(L0CollectorLifecycle, ForeignIdentityCannotReleaseOrReconfigureAnOwnedSlot) {
    ASSERT_EQ(initialize(identity), 0);
    auto foreign = identity;
    ++foreign.generation;
    EXPECT_NE(initialize(foreign), 0);
    EXPECT_EQ(collector.withdraw_slot(foreign), 0);
    EXPECT_NE(collector.collect_slot(foreign), 0);
    EXPECT_NE(
        collector.configure_run(
            foreign,
            [](L0ConfigArgs &) {
                ADD_FAILURE();
                return 0;
            }
        ),
        0
    );
    EXPECT_NE(initialize(foreign), 0);
    EXPECT_EQ(collector.withdraw_slot(identity), 0);
    EXPECT_EQ(initialize(foreign), 0);
    EXPECT_EQ(frees, 0u);
}

TEST_F(L0CollectorLifecycle, SlotReusesGMAndClearsOnlyPerEpochMetadata) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const auto backing = allocations;
    L0ConfigArgs previous{};
    ASSERT_EQ(
        collector.configure_run(
            identity,
            [&](L0ConfigArgs &args) {
                previous = args;
                return 0;
            }
        ),
        0
    );
    const int open_channels = l0_test_hal_open_channels();
    ASSERT_EQ(collector.collect_slot(identity), 0);
    ++identity.run_epoch;
    ASSERT_EQ(initialize(identity), 0);
    EXPECT_EQ(allocations, backing);
    EXPECT_EQ(l0_test_hal_open_channels(), open_channels);
    ASSERT_EQ(collector.start_slot(identity, path.string(), channels), 0);
    ASSERT_EQ(
        collector.configure_run(
            identity,
            [&](L0ConfigArgs &args) {
                EXPECT_EQ(args.run_epoch, identity.run_epoch);
                EXPECT_EQ(args.gm_addr_table, previous.gm_addr_table);
                EXPECT_EQ(args.snapshots, previous.snapshots);
                EXPECT_EQ(args.end_snapshots, previous.end_snapshots);
                EXPECT_EQ(args.dfx_shm, previous.dfx_shm);
                EXPECT_EQ(reinterpret_cast<const L0CoreRegSnapshot *>(args.snapshots)->requested_base, 0u);
                EXPECT_EQ(reinterpret_cast<const L0CoreEndSnapshot *>(args.end_snapshots)->samp_wrt, 0u);
                EXPECT_EQ(l0_dfx_state(reinterpret_cast<void *>(args.dfx_shm), 0)->producer_stopped, 0u);
                return 0;
            }
        ),
        0
    );
    EXPECT_NE(collector.collect_slot(identity), 0);  // Stale terminal proof cannot release this slot.
    EXPECT_TRUE(collector.device_io_failed());
}

TEST_F(L0CollectorLifecycle, OutputFailureIsReportedAndLeavesStoppedSlotReusable) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const auto occupied = path / "l0_dfx_capture";
    std::ofstream(occupied) << "occupied";
    EXPECT_NE(collector.collect_slot(identity), 0);
    EXPECT_FALSE(collector.device_io_failed());
    const auto backing = allocations;
    ++identity.run_epoch;
    EXPECT_EQ(initialize(identity), 0);
    EXPECT_EQ(allocations, backing);
}

TEST_F(L0CollectorLifecycle, EmptyCaptureReportsFailureAfterSuccessfulReadback) {
    ASSERT_EQ(prepare_terminal(true, 0), 0);
    EXPECT_NE(collector.collect_slot(identity), 0);
    EXPECT_FALSE(collector.device_io_failed());
    std::ifstream file(path / "l0_dfx_capture/l0_raw/run_42/manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{file}, {});
    EXPECT_NE(manifest.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(manifest.find("\n  \"raw_transport_complete\": true"), std::string::npos);
}

TEST_F(L0CollectorLifecycle, TerminalCopyPreservesIndependentOfflineArtifacts) {
    const auto dir = path / "l0_dfx_capture/l0_raw/run_42";
    std::filesystem::create_directories(dir);
    for (const char *suffix : {".events.json", ".csv", ".gm.bin"})
        std::ofstream(dir / (std::string("core_0") + suffix)) << "stale";
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    ASSERT_EQ(collector.collect_slot(identity), 0);
    EXPECT_EQ(std::filesystem::file_size(dir / "core_0.bin"), 32u);
    EXPECT_TRUE(std::filesystem::exists(dir / "core_0.events.json"));
    EXPECT_TRUE(std::filesystem::exists(dir / "core_0.csv"));
    EXPECT_TRUE(std::filesystem::exists(dir / "core_0.gm.bin"));
    std::ifstream file(dir / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{file}, {});
    EXPECT_NE(manifest.find("\"capture_complete\": true"), std::string::npos);
    EXPECT_EQ(frees, 0u);
}

TEST_F(L0CollectorLifecycle, OrdinaryCopyStartsAtTheMeasuredHandshakeCursor) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const std::string payload = "task-window-data";
    ASSERT_EQ(
        collector.configure_run(
            identity,
            [&](L0ConfigArgs &args) {
                const auto base = *reinterpret_cast<const uint64_t *>(args.gm_addr_table);
                auto &start = *reinterpret_cast<L0CoreRegSnapshot *>(args.snapshots);
                auto &end = *reinterpret_cast<L0CoreEndSnapshot *>(args.end_snapshots);
                start.preflight_status = L0_DFX_PREFLIGHT_LIVE_MEASURED;
                start.initial_wptr = 16;
                start.initial_samp_wrt = start.initial_samp_wrt_after = 2 * args.buffer_len + 16;
                end.samp_wrt_before = end.samp_wrt = start.initial_samp_wrt + payload.size();
                std::memcpy(reinterpret_cast<char *>(base) + 16, payload.data(), payload.size());
                return 0;
            }
        ),
        0
    );
    ASSERT_EQ(collector.collect_slot(identity), 0);
    std::ifstream file(path / "l0_dfx_capture/l0_raw/run_42/core_0.bin", std::ios::binary);
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>{file}, {}), payload);
}

TEST_F(L0CollectorLifecycle, MetadataAllocationDeviceFaultStopsAllocationAndQuarantinesTheRing) {
    int allocations_attempted = 0;
    const int rc = collector.reserve_slot(
        0, 1, {1},
        [&](size_t bytes, void *&ptr) -> int {
            if (++allocations_attempted == 2) return 507899;
            ptr = std::malloc(bytes);
            if (!ptr) return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
            allocations.push_back(ptr);
            return 0;
        },
        [&](void *) {
            ++frees;
            return 0;
        }
    );
    EXPECT_EQ(rc, 507899);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(allocations_attempted, 2);
    EXPECT_EQ(frees, 0u);
}

TEST_F(L0CollectorLifecycle, TerminalCopyPreservesOrderAcrossRingWrap) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const std::string expected = "0123456789abcdefABCDEFGHIJKLMNOP";
    ASSERT_EQ(
        collector.configure_run(
            identity,
            [&](L0ConfigArgs &args) {
                const auto *buffers = reinterpret_cast<const uint64_t *>(args.gm_addr_table);
                auto *start = reinterpret_cast<L0CoreRegSnapshot *>(args.snapshots);
                auto *end = reinterpret_cast<L0CoreEndSnapshot *>(args.end_snapshots);
                start[0].initial_wptr = L0RingSize{}.length() - 16;
                end[0].wptr = 16;
                auto *buffer = reinterpret_cast<char *>(buffers[0]);
                std::memcpy(buffer + start[0].initial_wptr, expected.data(), 16);
                std::memcpy(buffer, expected.data() + 16, 16);
                return 0;
            }
        ),
        0
    );
    ASSERT_EQ(collector.collect_slot(identity), 0);
    std::ifstream file(path / "l0_dfx_capture/l0_raw/run_42/core_0.bin", std::ios::binary);
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>{file}, {}), expected);
    EXPECT_EQ(frees, 0u);
}

TEST_F(L0CollectorLifecycle, RingCopyFailurePublishesPreviouslyCopiedCoresAndStopsDeviceIo) {
    ASSERT_EQ(prepare_terminal(true, 32, 3), 0);
    ASSERT_EQ(
        collector.configure_run(
            identity,
            [](L0ConfigArgs &args) {
                auto *ends = reinterpret_cast<L0CoreEndSnapshot *>(args.end_snapshots);
                ends[1].wptr = ends[1].samp_wrt = 16;
                return 0;
            }
        ),
        0
    );
    copy_fault::arm({16, -7});
    EXPECT_EQ(collector.collect_slot(identity), -7);
    EXPECT_EQ(copy_fault::counts().from_device_calls, 5);
    EXPECT_EQ(copy_fault::counts().from_device_failures, 1);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);

    const auto run = path / "l0_dfx_capture/l0_raw/run_42";
    EXPECT_EQ(std::filesystem::file_size(run / "core_0.bin"), 32u);
    EXPECT_EQ(std::filesystem::file_size(run / "core_1.bin"), 0u);
    EXPECT_EQ(std::filesystem::file_size(run / "core_2.bin"), 0u);
    std::ifstream file(run / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{file}, {});
    EXPECT_NE(manifest.find("\"physical_core_id\": 0, \"raw_bytes\": 32"), std::string::npos);
    EXPECT_NE(manifest.find("\"capture_complete\": true}"), std::string::npos);
    EXPECT_NE(manifest.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(manifest.find("\n  \"raw_transport_complete\": false"), std::string::npos);
}

TEST_F(L0CollectorLifecycle, CanceledWriterSkipsDeviceCopiesAndQuarantinesSlot) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const std::atomic<bool> abandon{true};
    EXPECT_NE(collector.collect_slot(identity, &abandon), 0);
    EXPECT_EQ(copy_fault::counts().from_device_calls, 0);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
}

TEST_F(L0CollectorLifecycle, FailedHalStopQuarantinesSharedChannels) {
    const int count = l0_test_hal_open_channels();
    l0_test_hal_fail_stop(-31);
    EXPECT_EQ(channels.close(), -31);
    EXPECT_TRUE(channels.unresolved());
    EXPECT_EQ(l0_test_hal_open_channels(), count);
    EXPECT_NE(channels.open(0), 0);
}

TEST_F(L0CollectorLifecycle, AbortedConfiguredRunNeedsStopProofBeforeFree) {
    ASSERT_EQ(prepare_terminal(false, 32), 0);
    EXPECT_NE(collector.withdraw_slot(identity), 0);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
}

TEST_F(L0CollectorLifecycle, TrustworthyExactlyFullRingIsCopied) {
    ASSERT_EQ(prepare_terminal(true, L0RingSize{}.length()), 0);
    ASSERT_EQ(collector.collect_slot(identity), 0);
    const auto run = path / "l0_dfx_capture/l0_raw/run_42";
    EXPECT_EQ(std::filesystem::file_size(run / "core_0.bin"), L0RingSize{}.length());
    std::ifstream file(run / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{file}, {});
    EXPECT_NE(manifest.find("\n  \"capture_complete\": true"), std::string::npos);
}

TEST_F(L0CollectorLifecycle, UnknownCoreWithDataLeavesOtherCoresUsable) {
    ASSERT_EQ(prepare_terminal(true, 32, 3), 0);
    ASSERT_EQ(
        collector.configure_run(
            identity,
            [](L0ConfigArgs &args) {
                auto *shm = reinterpret_cast<void *>(args.dfx_shm);
                l0_dfx_state(shm, 0)->core_type = L0_DFX_CORE_TYPE_UNKNOWN;
                l0_dfx_state(shm, 2)->core_type = 99;
                return 0;
            }
        ),
        0
    );
    ASSERT_NE(collector.collect_slot(identity), 0);
    const auto run = path / "l0_dfx_capture/l0_raw/run_42";
    EXPECT_EQ(std::filesystem::file_size(run / "core_0.bin"), 0u);
    EXPECT_EQ(std::filesystem::file_size(run / "core_1.bin"), 32u);
    EXPECT_EQ(std::filesystem::file_size(run / "core_2.bin"), 0u);
    std::ifstream file(run / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{file}, {});
    EXPECT_NE(manifest.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(manifest.find(R"("physical_core_id": 2, "raw_bytes": 0, "core_type": 0)"), std::string::npos);
    EXPECT_FALSE(collector.device_io_failed());
}

TEST_F(L0CollectorLifecycle, MissingProducerStopMarksTerminalCopyIncomplete) {
    ASSERT_EQ(prepare_terminal(false, 32), 0);
    EXPECT_NE(collector.collect_slot(identity), 0);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
    EXPECT_NE(initialize(identity), 0);
    const auto dir = path / "l0_dfx_capture/l0_raw/run_42";
    EXPECT_EQ(std::filesystem::file_size(dir / "core_0.bin"), 0u);
    std::ifstream file(dir / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{file}, {});
    EXPECT_NE(manifest.find("\"capture_complete\": false"), std::string::npos);
}

TEST_F(L0CollectorLifecycle, OverwrittenTerminalRangeCannotClaimCompleteCapture) {
    ASSERT_EQ(prepare_terminal(true, L0RingSize{}.length() + 1), 0);
    ASSERT_NE(collector.collect_slot(identity), 0);
    const auto dir = path / "l0_dfx_capture/l0_raw/run_42";
    EXPECT_EQ(std::filesystem::file_size(dir / "core_0.bin"), 0u);
    std::ifstream file(dir / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{file}, {});
    EXPECT_NE(manifest.find("\"capture_complete\": false"), std::string::npos);
}

TEST_F(L0CollectorLifecycle, OneInvalidCoreKeepsOtherCoresRawData) {
    ASSERT_EQ(initialize(identity, 2), 0);
    ASSERT_EQ(collector.start_slot(identity, path.string(), channels), 0);
    const std::string expected = "0123456789abcdefABCDEFGHIJKLMNOP";
    ASSERT_EQ(
        collector.configure_run(
            identity,
            [&](L0ConfigArgs &args) {
                const auto *buffers = reinterpret_cast<const uint64_t *>(args.gm_addr_table);
                auto *starts = reinterpret_cast<L0CoreRegSnapshot *>(args.snapshots);
                auto *ends = reinterpret_cast<L0CoreEndSnapshot *>(args.end_snapshots);
                for (uint32_t core = 0; core < 2; ++core) {
                    starts[core].requested_base = starts[core].observed_base = buffers[core];
                    starts[core].observed_len = L0RingSize{}.length();
                    starts[core].observed_global_en = 1;
                    ends[core].wptr = ends[core].samp_wrt = static_cast<uint32_t>(expected.size());
                    ends[core].reserved = core == 0 ? L0_DFX_STATUS_UNTRUSTWORTHY : L0_DFX_STATUS_STAGED;
                    auto *state = l0_dfx_state(reinterpret_cast<void *>(args.dfx_shm), core);
                    state->producer_stopped = 1;
                    state->capture_error = core == 0 ? L0_DFX_CAPTURE_RANGE_ERROR : L0_DFX_CAPTURE_OK;
                    state->core_type = L0_DFX_CORE_TYPE_AIC;
                    std::memcpy(reinterpret_cast<void *>(buffers[core]), expected.data(), expected.size());
                }
                return 0;
            }
        ),
        0
    );
    ASSERT_NE(collector.collect_slot(identity), 0);
    const auto run = path / "l0_dfx_capture/l0_raw/run_42";
    EXPECT_EQ(std::filesystem::file_size(run / "core_0.bin"), 0u);
    std::ifstream raw(run / "core_1.bin", std::ios::binary);
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>{raw}, {}), expected);
    std::ifstream manifest_file(run / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>{manifest_file}, {});
    EXPECT_NE(manifest.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(manifest.find("\n  \"raw_transport_complete\": false"), std::string::npos);
    EXPECT_FALSE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
}
