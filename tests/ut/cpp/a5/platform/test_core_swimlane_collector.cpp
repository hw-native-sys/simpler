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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <vector>

#include "capture_file.h"
#include "common/core_swimlane_profiling.h"
#include "host/core_swimlane_collector.h"
#include "reader_test_peer.h"
#include "runtime_status/error_codes.h"
#include "common/platform/support/profiling_copy_fault.h"

extern "C" int core_swimlane_test_hal_open_channels();
extern "C" void core_swimlane_test_hal_fail_stop(int rc);
extern "C" void core_swimlane_test_hal_reset();

extern "C" int rtMemset(void *destination, size_t capacity, int32_t value, size_t bytes) {
    if (bytes > capacity) return -1;
    std::memset(destination, value, bytes);
    return 0;
}

class CoreSwimlaneSessionIo : public testing::TestWithParam<size_t> {
protected:
    CoreSwimlaneSession session;
    std::vector<void *> allocations;

    void SetUp() override {
        copy_fault::reset();
        ASSERT_EQ(
            session.reserve(
                0, 1, CoreSwimlaneRingSize{},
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
        session.set_register_table(1);
    }

    void TearDown() override {
        session.reset(true);
        for (void *pointer : allocations)
            std::free(pointer);
        copy_fault::reset();
    }
};

TEST_P(CoreSwimlaneSessionIo, SnapshotReadFailureRequiresDeviceReset) {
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
    SnapshotStages, CoreSwimlaneSessionIo,
    testing::Values(sizeof(CoreSwimlaneStartSnapshot), sizeof(CoreSwimlaneEndSnapshot))
);

class CoreSwimlaneCollectorLifecycle : public testing::Test {
protected:
    CoreSwimlaneChannels channels;
    CoreSwimlaneCollector collector;
    uint64_t identity{42};
    CoreSwimlaneConfigArgs slot{};
    std::vector<void *> allocations;
    size_t frees{0};
    void *failing_free{nullptr};

    std::filesystem::path path;

    void SetUp() override {
        std::string pattern = (std::filesystem::temp_directory_path() / "simpler-core-swimlane-XXXXXX").string();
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

    int prepare_terminal(bool stopped, uint32_t produced, int core_count = 1, CoreSwimlaneRingSize size = {}) {
        int rc = initialize(identity, core_count, size);
        if (rc != 0) return rc;
        return write_device_slot(identity, [=](CoreSwimlaneConfigArgs &args) {
            const auto *buffers = reinterpret_cast<const uint64_t *>(args.gm_addr_table);
            auto *start = reinterpret_cast<CoreSwimlaneStartSnapshot *>(args.snapshots);
            auto *end = reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots);
            for (int i = 0; i < core_count; ++i) {
                start[i].requested_base = buffers[i];
                start[i].observed_base = buffers[i];
                start[i].observed_len = args.buffer_len;
                start[i].observed_global_en = 1;
                start[i].initial_wptr = 0;
                start[i].initial_samp_wrt = 0;
                end[i].wptr = produced;
                end[i].samp_wrt_before = end[i].samp_wrt = produced;
                end[i].reserved = CORE_SWIMLANE_STATUS_STAGED;
                auto *state = core_swimlane_buffer_state(reinterpret_cast<void *>(args.dfx_shm), i);
                state->producer_stopped = stopped;
                state->core_type = CORE_SWIMLANE_CORE_TYPE_AIC;
                const uint32_t words[]{0xE0000001u, 0xE0000000u, 0xE0000000u, 0xE0000000u,
                                       0xF0000001u, 0xF0010001u, 0xF0000001u, 0xEFFFFFFFu};
                std::memcpy(reinterpret_cast<void *>(buffers[i]), words, sizeof(words));
            }
            return 0;
        });
    }

    int initialize(uint64_t /*sequence*/, int core_count = 1, CoreSwimlaneRingSize size = {}) {
        const int rc = collector.reserve_slot(
            0, core_count, size,
            [this](size_t bytes, void *&pointer) -> int {
                // The fixture accesses device storage as an over-aligned CoreSwimlaneDataHeader and
                // CoreSwimlaneBufferState.
                if (posix_memalign(&pointer, alignof(CoreSwimlaneDataHeader), bytes) != 0)
                    return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
                allocations.push_back(pointer);
                return 0;
            },
            [this](void *pointer) {
                ++frees;
                if (pointer == failing_free) return -23;
                allocations.erase(std::find(allocations.begin(), allocations.end(), pointer));
                std::free(pointer);
                return 0;
            }
        );
        return rc == 0 ? collector.initialize_device_slot(1, slot) : rc;
    }

    int write_device_slot(uint64_t sequence, const std::function<int(CoreSwimlaneConfigArgs &)> &write) {
        auto config = slot;
        config.execution_sequence = sequence;
        auto &header = *reinterpret_cast<CoreSwimlaneDataHeader *>(config.dfx_shm);
        if (header.config.execution_sequence != sequence) {
            std::fill_n(
                reinterpret_cast<CoreSwimlaneStartSnapshot *>(config.snapshots), config.core_count,
                CoreSwimlaneStartSnapshot{}
            );
            std::fill_n(
                reinterpret_cast<CoreSwimlaneEndSnapshot *>(config.end_snapshots), config.core_count,
                CoreSwimlaneEndSnapshot{}
            );
        }
        header.config = config;
        return write(config);
    }

    int collect_slot(uint64_t sequence, const std::atomic<bool> *abandon = nullptr) {
        return collector.collect_device_slot(sequence, 1, path.string(), channels, false, abandon);
    }

    void TearDown() override {
        channels.close(true);
        collector.finalize_capture(true);
        core_swimlane_test_hal_reset();
        if (!path.empty()) std::filesystem::remove_all(path);
        for (void *pointer : allocations)
            std::free(pointer);
        copy_fault::reset();
    }
};

TEST(CoreSwimlaneCaptureSizing, MultiGiBSetReachesAllocatorAndUnrepresentableCapacityDoesNot) {
    CoreSwimlaneSession session;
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
        (std::vector<size_t>{
            (128u << 20) + CORE_SWIMLANE_TAIL_HEADROOM_BYTES, (4095u << 20) + CORE_SWIMLANE_TAIL_HEADROOM_BYTES
        })
    );
    EXPECT_FALSE(session.device_io_failed());
}

TEST_F(CoreSwimlaneCollectorLifecycle, TerminalRejectsAWriteBeyondTheConfiguredPayloadLength) {
    CoreSwimlaneRingSize small{1};
    ASSERT_EQ(prepare_terminal(true, small.length() + 1, 1, small), 0);
    EXPECT_NE(collect_slot(identity), 0);
    EXPECT_FALSE(collector.device_io_failed());
    EXPECT_EQ(read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin").payload_size, 0u);
}

TEST_F(CoreSwimlaneCollectorLifecycle, RemappedDeviceOwnsClockAndChannelsAcrossRuns) {
    const int count = core_swimlane_test_hal_open_channels();
    ASSERT_GT(count, 0);
    EXPECT_EQ(channels.aic_frequency_hz(), 1300000000u);
    EXPECT_EQ(channels.aiv_frequency_hz(), 1400000000u);
    EXPECT_EQ(channels.open(0), 0);
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), count);
    EXPECT_EQ(channels.close(), 0);
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), 0);
}

TEST_F(CoreSwimlaneCollectorLifecycle, RingFreeFailureAtTeardownBlocksReuse) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    ASSERT_EQ(collect_slot(identity), 0);
    failing_free = allocations.front();
    collector.finalize_capture(false);
    EXPECT_EQ(allocations.size(), 2u);  // Failed ring and remaining metadata stay owned until reset.
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_NE(initialize(identity), 0);
}

TEST_F(CoreSwimlaneCollectorLifecycle, MetadataFreeFailureAtTeardownBlocksReuse) {
    ASSERT_EQ(initialize(identity), 0);
    failing_free = allocations.back();
    collector.finalize_capture(false);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(allocations.size(), 1u);
    EXPECT_NE(initialize(identity), 0);
}

TEST_F(CoreSwimlaneCollectorLifecycle, IdleFinalizationDoesNotCreateDeviceFailure) {
    collector.finalize_capture(true);
    EXPECT_FALSE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
}

TEST_F(CoreSwimlaneCollectorLifecycle, MismatchedDeviceExecutionCannotReleaseRing) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    EXPECT_NE(collect_slot(identity + 1), 0);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
    EXPECT_FALSE(std::filesystem::exists(path / "execution_42/core_swimlane"));
}

TEST_F(CoreSwimlaneCollectorLifecycle, SlotReuseRejectsAStaleTerminal) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const auto backing = allocations;
    CoreSwimlaneConfigArgs previous{};
    ASSERT_EQ(
        write_device_slot(
            identity,
            [&](CoreSwimlaneConfigArgs &args) {
                previous = args;
                return 0;
            }
        ),
        0
    );
    const int open_channels = core_swimlane_test_hal_open_channels();
    ASSERT_EQ(collect_slot(identity), 0);
    ASSERT_EQ(initialize(++identity), 0);
    EXPECT_EQ(allocations, backing);
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), open_channels);
    EXPECT_EQ(slot.gm_addr_table, previous.gm_addr_table);
    EXPECT_EQ(slot.snapshots, previous.snapshots);
    EXPECT_EQ(slot.end_snapshots, previous.end_snapshots);
    EXPECT_EQ(slot.dfx_shm, previous.dfx_shm);
    EXPECT_NE(collect_slot(identity), 0);
    EXPECT_TRUE(collector.device_io_failed());
}

TEST_F(CoreSwimlaneCollectorLifecycle, OutputFailureIsReportedAndLeavesStoppedSlotReusable) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const auto occupied = path / "execution_42";
    std::ofstream(occupied) << "occupied";
    EXPECT_NE(collect_slot(identity), 0);
    EXPECT_FALSE(collector.device_io_failed());
    const auto backing = allocations;
    ++identity;
    EXPECT_EQ(initialize(identity), 0);
    EXPECT_EQ(allocations, backing);
}

TEST_F(CoreSwimlaneCollectorLifecycle, EmptyCaptureReportsFailureAfterSuccessfulReadback) {
    ASSERT_EQ(prepare_terminal(true, 0), 0);
    EXPECT_NE(collect_slot(identity), 0);
    EXPECT_FALSE(collector.device_io_failed());
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin");
    EXPECT_NE(capture.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\n  \"raw_transport_complete\": true"), std::string::npos);
}

TEST_F(CoreSwimlaneCollectorLifecycle, TerminalCopyPreservesIndependentOfflineArtifacts) {
    const auto dir = path / "execution_42/core_swimlane";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "core_swimlane.json") << "offline trace";
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    ASSERT_EQ(collect_slot(identity), 0);
    const auto capture = read_core_swimlane_capture(dir / "core_swimlane.bin");
    EXPECT_EQ(capture.payload_size, 32u);
    EXPECT_TRUE(std::filesystem::exists(dir / "core_swimlane.json"));
    EXPECT_FALSE(std::filesystem::exists(dir / "manifest.json"));
    EXPECT_FALSE(std::filesystem::exists(dir / "core_0.bin"));
    EXPECT_NE(capture.metadata.find("\"capture_complete\": true"), std::string::npos);
    EXPECT_EQ(frees, 0u);
}

TEST_F(CoreSwimlaneCollectorLifecycle, OccupiedCaptureDestinationIsPreserved) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const auto dir = path / "execution_42/core_swimlane";
    std::filesystem::create_directories(dir);
    const auto existing = dir / "core_swimlane.bin";
    std::ofstream(existing) << "existing capture";
    EXPECT_NE(collect_slot(identity), 0);
    EXPECT_FALSE(collector.device_io_failed());
    std::string result;
    std::getline(std::ifstream(existing), result);
    EXPECT_EQ(result, "existing capture");
}

// The device fixture publishes one immutable offer. It can either accept the
// Host acknowledgment before retirement or leave its final descriptor outstanding.
enum class LiveCopyOutcome { RetiredBeforeAck, Accepted, OverwrittenRetained, OverwrittenStopped, Canceled };
class CoreSwimlaneLiveCopy : public CoreSwimlaneCollectorLifecycle,
                             public testing::WithParamInterface<LiveCopyOutcome> {};

TEST_P(CoreSwimlaneLiveCopy, ReconcilesPrefixAndWrappedTailAtRetirement) {
    constexpr uint32_t len = 1u << 20;
    constexpr uint32_t batch = len / 2;
    constexpr uint32_t offset = len / 4;
    const bool accept_last = GetParam() == LiveCopyOutcome::Accepted;
    const bool retained = GetParam() == LiveCopyOutcome::OverwrittenRetained;
    const bool overwrite = retained || GetParam() == LiveCopyOutcome::OverwrittenStopped;
    const bool cancel = GetParam() == LiveCopyOutcome::Canceled;
    ASSERT_EQ(initialize(identity, 1, {1}), 0);
    CoreSwimlaneBufferState *state = nullptr;
    char *ring = nullptr;
    CoreSwimlaneEndSnapshot *terminal = nullptr;
    ASSERT_EQ(
        write_device_slot(
            identity,
            [&](CoreSwimlaneConfigArgs &args) {
                if (retained) args.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST;
                ring = reinterpret_cast<char *>(*reinterpret_cast<uint64_t *>(args.gm_addr_table));
                auto &start = *reinterpret_cast<CoreSwimlaneStartSnapshot *>(args.snapshots);
                start.preflight_status = CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED;
                start.initial_wptr = start.initial_samp_wrt = start.initial_samp_wrt_after = offset;
                terminal = reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots);
                state = core_swimlane_buffer_state(reinterpret_cast<void *>(args.dfx_shm), 0);
                state->core_type = CORE_SWIMLANE_CORE_TYPE_AIC;
                state->begin = {offset, offset, offset};
                state->end = {offset + batch, offset + batch, offset + batch};
                std::memset(ring + offset, 'A', batch);
                *reinterpret_cast<uint32_t *>(ring + offset - 4) = CORE_SWIMLANE_READBACK_GUARD;
                state->offered = 1;
                return 0;
            }
        ),
        0
    );
    std::promise<void> observed;
    bool signalled = false;
    std::atomic<bool> abandon{false};
    int reads_after_cancel = 0;
    copy_fault::Plan plan;
    plan.after_from_device = [&](const void *src, size_t) {
        if (abandon.load()) ++reads_after_cancel;
        if (cancel && src == ring + offset) {
            abandon.store(true);
            observed.set_value();
            signalled = true;
        }
        if (overwrite && src == ring + offset) {
            *reinterpret_cast<uint32_t *>(ring + offset - 4) = 0;
        }
        if (!signalled &&
            ((overwrite && src == ring + offset - 4) || (!overwrite && src == state && state->acknowledged == 1))) {
            signalled = true;
            observed.set_value();
        }
    };
    copy_fault::arm(plan);
    ASSERT_EQ(
        collector.initialize_live_drain(
            [] {
                return 0;
            },
            &abandon
        ),
        0
    );
    collector.resume_live_drain();
    EXPECT_EQ(observed.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    collector.stop_live_drain();
    if (cancel) {
        EXPECT_EQ(reads_after_cancel, 0);
        EXPECT_EQ(state->acknowledged, 0u);
        return;
    }
    ASSERT_EQ(state->acknowledged, overwrite ? 0u : 1u);
    const uint32_t tail_size = accept_last ? batch + 32 + 16 : 16;
    if (accept_last) state->accepted = 1;
    // The long tail overwrites the first 16 bytes of the accepted prefix.
    const uint32_t first = std::min(tail_size, len + 32 - offset - batch);
    std::memset(ring + offset + batch, 'T', first);
    std::memset(ring, 'T', tail_size - first);
    terminal->wptr = (offset + batch + tail_size) % (len + 32);
    terminal->samp_wrt_before = terminal->samp_wrt = offset + batch + tail_size;
    terminal->reserved = CORE_SWIMLANE_STATUS_STAGED;
    state->producer_stopped = !retained;
    state->run_retired = retained;
    const int rc = collector.collect_device_slot(identity, 1, path.string(), channels, retained, nullptr);
    EXPECT_EQ(rc == 0, !retained);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin", true);
    if (retained) {
        EXPECT_TRUE(capture.payload.empty());
        EXPECT_NE(capture.metadata.find("\"capture_error\": 3"), std::string::npos);
        EXPECT_NE(capture.metadata.find("\"capture_complete\": false"), std::string::npos);
        return;
    }
    ASSERT_EQ(capture.payload.size(), batch + tail_size);
    EXPECT_EQ(capture.payload, std::string(batch, 'A') + std::string(tail_size, 'T'));
    EXPECT_NE(
        capture.metadata.find(accept_last ? "\"live_batch_count\": 1" : "\"live_batch_count\": 0"), std::string::npos
    );
}
INSTANTIATE_TEST_SUITE_P(
    AcknowledgmentRace, CoreSwimlaneLiveCopy,
    testing::Values(
        LiveCopyOutcome::RetiredBeforeAck, LiveCopyOutcome::Accepted, LiveCopyOutcome::OverwrittenRetained,
        LiveCopyOutcome::OverwrittenStopped, LiveCopyOutcome::Canceled
    )
);

TEST_F(CoreSwimlaneCollectorLifecycle, OrdinaryCopyStartsAtTheMeasuredHandshakeCursor) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const std::string payload = "task-window-data";
    ASSERT_EQ(
        write_device_slot(
            identity,
            [&](CoreSwimlaneConfigArgs &args) {
                const auto base = *reinterpret_cast<const uint64_t *>(args.gm_addr_table);
                auto &start = *reinterpret_cast<CoreSwimlaneStartSnapshot *>(args.snapshots);
                auto &end = *reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots);
                start.preflight_status = CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED;
                start.initial_wptr = 16;
                start.initial_samp_wrt = start.initial_samp_wrt_after = 2 * args.buffer_len + 16;
                end.samp_wrt_before = end.samp_wrt = start.initial_samp_wrt + payload.size();
                std::memcpy(reinterpret_cast<char *>(base) + 16, payload.data(), payload.size());
                return 0;
            }
        ),
        0
    );
    ASSERT_EQ(collect_slot(identity), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin", true);
    EXPECT_EQ(capture.payload, payload);
}

TEST_F(CoreSwimlaneCollectorLifecycle, MetadataAllocationDeviceFaultStopsAllocationAndQuarantinesTheRing) {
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

TEST_F(CoreSwimlaneCollectorLifecycle, TerminalCopyPreservesOrderAcrossRingWrap) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const std::string expected = "0123456789abcdefABCDEFGHIJKLMNOP";
    ASSERT_EQ(
        write_device_slot(
            identity,
            [&](CoreSwimlaneConfigArgs &args) {
                const auto *buffers = reinterpret_cast<const uint64_t *>(args.gm_addr_table);
                auto *start = reinterpret_cast<CoreSwimlaneStartSnapshot *>(args.snapshots);
                auto *end = reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots);
                start[0].initial_wptr = CoreSwimlaneRingSize{}.length() - 16;
                end[0].wptr = 16;
                auto *buffer = reinterpret_cast<char *>(buffers[0]);
                std::memcpy(buffer + start[0].initial_wptr, expected.data(), 16);
                std::memcpy(buffer, expected.data() + 16, 16);
                return 0;
            }
        ),
        0
    );
    ASSERT_EQ(collect_slot(identity), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin", true);
    EXPECT_EQ(capture.payload, expected);
    EXPECT_EQ(frees, 0u);
}

TEST_F(CoreSwimlaneCollectorLifecycle, CancellationDuringWrappedTailStopsTheSecondTransfer) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    char *ring = nullptr;
    const uint32_t offset = CoreSwimlaneRingSize{}.length() - 16;
    ASSERT_EQ(
        write_device_slot(
            identity,
            [&](CoreSwimlaneConfigArgs &args) {
                ring = reinterpret_cast<char *>(*reinterpret_cast<const uint64_t *>(args.gm_addr_table));
                reinterpret_cast<CoreSwimlaneStartSnapshot *>(args.snapshots)->initial_wptr = offset;
                reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots)->wptr = 16;
                return 0;
            }
        ),
        0
    );
    std::atomic<bool> abandon{false};
    bool second_transfer = false;
    copy_fault::Plan copies{};
    copies.after_from_device = [&](const void *source, size_t) {
        if (source == ring + offset) abandon.store(true);
        if (source == ring) second_transfer = true;
    };
    copy_fault::arm(copies);
    EXPECT_NE(collect_slot(identity, &abandon), 0);
    EXPECT_TRUE(abandon.load());
    EXPECT_FALSE(second_transfer);
}

enum class StagingTail { VerifiedStopped, InvalidStopped, Retained };
class CoreSwimlaneStagingFailure : public CoreSwimlaneCollectorLifecycle,
                                   public testing::WithParamInterface<StagingTail> {};

TEST_P(CoreSwimlaneStagingFailure, RecoversOnlyVerifiedStoppedTailAfterSecondBatchWriteFails) {
    const bool retained = GetParam() == StagingTail::Retained;
    const bool recover = GetParam() == StagingTail::VerifiedStopped;
    constexpr uint32_t batch = (1u << 20) / 8;
    ASSERT_EQ(prepare_terminal(!retained, 2 * batch, 1, {1}), 0);
    auto &start = *reinterpret_cast<CoreSwimlaneStartSnapshot *>(slot.snapshots);
    start.preflight_status = CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED;
    auto &end = *reinterpret_cast<CoreSwimlaneEndSnapshot *>(slot.end_snapshots);
    if (GetParam() == StagingTail::InvalidStopped) end.reserved = CORE_SWIMLANE_STATUS_UNTRUSTWORTHY;
    auto *ring = reinterpret_cast<char *>(*reinterpret_cast<const uint64_t *>(slot.gm_addr_table));
    std::memset(ring, 'A', batch);
    std::memset(ring + batch, 'B', batch);
    *reinterpret_cast<uint32_t *>(ring + core_swimlane_readback_guard_offset(0, slot.buffer_len)) =
        CORE_SWIMLANE_READBACK_GUARD;
    auto *state = core_swimlane_buffer_state(reinterpret_cast<void *>(slot.dfx_shm), 0);
    state->begin = {0, 0, 0};
    state->end = {batch, batch, batch};
    state->offered = 1;

    ASSERT_EQ(
        collector.initialize_live_drain(
            [] {
                return 0;
            },
            nullptr
        ),
        0
    );
    // Only this reader's stream becomes read-only, after it has staged batch A.
    const auto staging = path / "prefix";
    auto &file = CoreSwimlaneReaderTestPeer::staging_file(collector);
    file.reset(std::fopen(staging.c_str(), "w+b"));
    ASSERT_NE(file, nullptr);
    std::promise<void> attempted;
    copy_fault::Plan copies{};
    copies.after_from_device = [&](const void *source, size_t) {
        if (source == state && state->acknowledged == 1 && state->offered == 1) {
            file.reset();
            file.reset(std::fopen(staging.c_str(), "rb"));
            EXPECT_NE(file, nullptr);
            state->begin = state->end;
            state->end = {2 * batch, 2 * batch, 2 * batch};
            *reinterpret_cast<uint32_t *>(ring + batch - 4) = CORE_SWIMLANE_READBACK_GUARD;
            state->accepted = 1;
            state->offered = 2;
        } else if (source == ring + batch - 4) {
            attempted.set_value();
        }
    };
    copy_fault::arm(copies);
    collector.resume_live_drain();
    EXPECT_EQ(attempted.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    collector.stop_live_drain();
    copy_fault::reset();
    ASSERT_NE(file, nullptr);
    ASSERT_NE(std::ferror(file.get()), 0);
    ASSERT_EQ(state->acknowledged, 1u);
    state->run_retired = retained;
    const int rc = collector.collect_device_slot(identity, 1, path.string(), channels, retained, nullptr);
    EXPECT_EQ(rc == 0, recover);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin", true);
    const std::string prefix(batch, 'A');
    ASSERT_EQ(capture.payload.size(), recover ? 2 * batch : batch);
    EXPECT_EQ(capture.payload, recover ? prefix + std::string(batch, 'B') : prefix);
    EXPECT_NE(
        capture.metadata.find(recover ? "\n  \"capture_complete\": true" : "\n  \"capture_complete\": false"),
        std::string::npos
    );
    EXPECT_NE(capture.metadata.find(recover ? "\"capture_error\": 0" : "\"capture_error\": 4"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\"host_staging_errno\": "), std::string::npos);
    EXPECT_EQ(capture.metadata.find("\"host_staging_errno\": 0"), std::string::npos);
    EXPECT_FALSE(collector.device_io_failed());
}

INSTANTIATE_TEST_SUITE_P(
    SecondBatch, CoreSwimlaneStagingFailure,
    testing::Values(StagingTail::VerifiedStopped, StagingTail::InvalidStopped, StagingTail::Retained)
);

TEST_F(CoreSwimlaneCollectorLifecycle, RingCopyFailurePublishesPreviouslyCopiedCoresAndStopsDeviceIo) {
    ASSERT_EQ(prepare_terminal(true, 32, 3), 0);
    ASSERT_EQ(
        write_device_slot(
            identity,
            [](CoreSwimlaneConfigArgs &args) {
                auto *ends = reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots);
                ends[1].wptr = ends[1].samp_wrt = 16;
                return 0;
            }
        ),
        0
    );
    copy_fault::arm({16, -7});
    EXPECT_EQ(collect_slot(identity), -7);
    EXPECT_EQ(copy_fault::counts().from_device_calls, 5);
    EXPECT_EQ(copy_fault::counts().from_device_failures, 1);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);

    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin");
    EXPECT_EQ(capture.payload_size, 32u);
    EXPECT_NE(capture.metadata.find("\"physical_core_id\": 0, \"raw_bytes\": 32"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\"physical_core_id\": 1, \"raw_bytes\": 0"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\"physical_core_id\": 2, \"raw_bytes\": 0"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\"capture_complete\": true}"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\n  \"raw_transport_complete\": false"), std::string::npos);
}

TEST_F(CoreSwimlaneCollectorLifecycle, CanceledWriterSkipsDeviceCopiesAndQuarantinesSlot) {
    ASSERT_EQ(prepare_terminal(true, 32), 0);
    const std::atomic<bool> abandon{true};
    EXPECT_NE(collect_slot(identity, &abandon), 0);
    EXPECT_EQ(copy_fault::counts().from_device_calls, 0);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
}

TEST_F(CoreSwimlaneCollectorLifecycle, FailedHalStopQuarantinesSharedChannels) {
    const int count = core_swimlane_test_hal_open_channels();
    core_swimlane_test_hal_fail_stop(-31);
    EXPECT_EQ(channels.close(), -31);
    EXPECT_TRUE(channels.unresolved());
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), count);
    EXPECT_NE(channels.open(0), 0);
}

TEST_F(CoreSwimlaneCollectorLifecycle, TrustworthyExactlyFullRingIsCopied) {
    ASSERT_EQ(prepare_terminal(true, CoreSwimlaneRingSize{}.length()), 0);
    ASSERT_EQ(collect_slot(identity), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin");
    EXPECT_EQ(capture.payload_size, CoreSwimlaneRingSize{}.length());
    EXPECT_NE(capture.metadata.find("\n  \"capture_complete\": true"), std::string::npos);
}

TEST_F(CoreSwimlaneCollectorLifecycle, UnknownCoreWithDataLeavesOtherCoresUsable) {
    ASSERT_EQ(prepare_terminal(true, 32, 3), 0);
    ASSERT_EQ(
        write_device_slot(
            identity,
            [](CoreSwimlaneConfigArgs &args) {
                auto *shm = reinterpret_cast<void *>(args.dfx_shm);
                core_swimlane_buffer_state(shm, 0)->core_type = CORE_SWIMLANE_CORE_TYPE_UNKNOWN;
                core_swimlane_buffer_state(shm, 1)->worker_id_plus_one = 1;
                core_swimlane_buffer_state(shm, 1)->task_marks = 1;
                core_swimlane_buffer_state(shm, 2)->core_type = 99;
                return 0;
            }
        ),
        0
    );
    ASSERT_NE(collect_slot(identity), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin");
    EXPECT_EQ(capture.payload_size, 32u);
    EXPECT_NE(capture.metadata.find("\"physical_core_id\": 0, \"raw_bytes\": 0"), std::string::npos);
    EXPECT_NE(
        capture.metadata.find(
            R"("physical_core_id": 1, "raw_bytes": 32, "core_type": 1, "worker_id": 0, "task_marks": true)"
        ),
        std::string::npos
    );
    EXPECT_NE(
        capture.metadata.find(R"("physical_core_id": 2, "raw_bytes": 0, "core_type": 0, "worker_id": null)"),
        std::string::npos
    );
    EXPECT_NE(capture.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_FALSE(collector.device_io_failed());
}

TEST_F(CoreSwimlaneCollectorLifecycle, UnconfirmedStopOnSecondParticipantPreventsCompleteCaptureAndReuse) {
    ASSERT_EQ(prepare_terminal(true, 32, 2), 0);
    auto *state = core_swimlane_buffer_state(reinterpret_cast<void *>(slot.dfx_shm), 1);
    state->producer_stopped = 0;
    state->capture_error = CORE_SWIMLANE_CAPTURE_RANGE_ERROR;
    ASSERT_NE(collect_slot(identity), 0);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_NE(initialize(++identity, 2), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin");
    EXPECT_EQ(capture.payload_size, 0u);
    EXPECT_NE(capture.metadata.find("\"capture_error\": 2, \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
}

TEST_F(CoreSwimlaneCollectorLifecycle, MissingProducerStopMarksTerminalCopyIncomplete) {
    ASSERT_EQ(prepare_terminal(false, 32), 0);
    EXPECT_NE(collect_slot(identity), 0);
    EXPECT_TRUE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
    EXPECT_NE(initialize(identity), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin");
    EXPECT_EQ(capture.payload_size, 0u);
    EXPECT_NE(capture.metadata.find("\"capture_complete\": false"), std::string::npos);
}

TEST_F(CoreSwimlaneCollectorLifecycle, OverwrittenTerminalRangeCannotClaimCompleteCapture) {
    ASSERT_EQ(prepare_terminal(true, CoreSwimlaneRingSize{}.length() + 1), 0);
    ASSERT_NE(collect_slot(identity), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin");
    EXPECT_EQ(capture.payload_size, 0u);
    EXPECT_NE(capture.metadata.find("\"capture_complete\": false"), std::string::npos);
}

TEST_F(CoreSwimlaneCollectorLifecycle, OneInvalidCoreKeepsOtherCoresRawData) {
    ASSERT_EQ(initialize(identity, 2), 0);
    const std::string expected = "0123456789abcdefABCDEFGHIJKLMNOP";
    ASSERT_EQ(
        write_device_slot(
            identity,
            [&](CoreSwimlaneConfigArgs &args) {
                const auto *buffers = reinterpret_cast<const uint64_t *>(args.gm_addr_table);
                auto *starts = reinterpret_cast<CoreSwimlaneStartSnapshot *>(args.snapshots);
                auto *ends = reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots);
                for (uint32_t core = 0; core < 2; ++core) {
                    starts[core].requested_base = starts[core].observed_base = buffers[core];
                    starts[core].observed_len = CoreSwimlaneRingSize{}.length();
                    starts[core].observed_global_en = 1;
                    ends[core].wptr = ends[core].samp_wrt = static_cast<uint32_t>(expected.size());
                    ends[core].reserved = core == 0 ? CORE_SWIMLANE_STATUS_UNTRUSTWORTHY : CORE_SWIMLANE_STATUS_STAGED;
                    auto *state = core_swimlane_buffer_state(reinterpret_cast<void *>(args.dfx_shm), core);
                    state->producer_stopped = 1;
                    state->capture_error = core == 0 ? CORE_SWIMLANE_CAPTURE_RANGE_ERROR : CORE_SWIMLANE_CAPTURE_OK;
                    state->core_type = CORE_SWIMLANE_CORE_TYPE_AIC;
                    std::memcpy(reinterpret_cast<void *>(buffers[core]), expected.data(), expected.size());
                }
                return 0;
            }
        ),
        0
    );
    ASSERT_NE(collect_slot(identity), 0);
    const auto capture = read_core_swimlane_capture(path / "execution_42/core_swimlane/core_swimlane.bin", true);
    EXPECT_EQ(capture.payload, expected);
    EXPECT_NE(capture.metadata.find("\"physical_core_id\": 0, \"raw_bytes\": 0"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(capture.metadata.find("\n  \"raw_transport_complete\": false"), std::string::npos);
    EXPECT_FALSE(collector.device_io_failed());
    EXPECT_EQ(frees, 0u);
}
