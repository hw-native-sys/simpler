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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <optional>

#include "capture_file.h"
#include "common/platform/support/profiling_copy_fault.h"
#include "host/profiling_copy.h"
#include "reader_test_peer.h"
#include "runtime_status/error_codes.h"

extern "C" void fail_chip_run_allocation_after(int count);
extern "C" int core_swimlane_test_hal_open_channels();
extern "C" void core_swimlane_test_hal_reset();

namespace {
// Workers announce arrival before waiting. Teardown releases the gate even
// when a fatal assertion ends the test before the normal release.
class WorkerGate {
public:
    void arrive() {
        std::unique_lock<std::mutex> lock(mutex_);
        ++arrivals_;
        changed_.notify_all();
        EXPECT_TRUE(changed_.wait_for(lock, std::chrono::seconds(10), [this] {
            return released_;
        }));
        ++departures_;
    }

    bool wait_for(unsigned count) {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return arrivals_ >= count;
        });
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        changed_.notify_all();
    }

    unsigned departures() const { return departures_.load(); }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    unsigned arrivals_{0};
    std::atomic<unsigned> departures_{0};
    bool released_{false};
};

class CoreSwimlaneRetainedOwner : public testing::Test {
protected:
    void SetUp() override {
        std::string pattern = (std::filesystem::temp_directory_path() / "simpler-core-swimlane-runs-XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        path = pattern;
        if (const char *visible = std::getenv("ASCEND_RT_VISIBLE_DEVICES")) original_visible = visible;
        ASSERT_EQ(setenv("ASCEND_RT_VISIBLE_DEVICES", "5", 1), 0);
    }

    void TearDown() override {
        gate.release();
        owner.stop_for_device_failure();
        owner.abandon_after_device_reset();
        copy_fault::reset();
        core_swimlane_test_hal_reset();
        if (original_visible) setenv("ASCEND_RT_VISIBLE_DEVICES", original_visible->c_str(), 1);
        else unsetenv("ASCEND_RT_VISIBLE_DEVICES");
        for (void *ptr : allocations)
            std::free(ptr);
        std::filesystem::remove_all(path);
    }

    int initialize(bool retained, std::function<int()> bind = {}) {
        continuous = retained;
        if (!bind)
            bind = [this] {
                ++binds;
                return 0;
            };
        return owner.initialize(
            retained, 0, 1, 1,
            [this](size_t bytes, void *&ptr) -> int {
                EXPECT_EQ(core_swimlane_test_hal_open_channels(), 0);
                ptr = nullptr;
                if (bytes >= expected_ring.capacity()) {
                    const size_t rings = continuous ? 2 : 1;
                    rings_allocated += rings;
                    if (fail_at_ring != 0 && rings_allocated == fail_at_ring) return allocation_error;
                    // Keep the ordinary and paired fixture rings naturally aligned.
                    size_t alignment = 1;
                    while (alignment < bytes)
                        alignment <<= 1;
                    if (posix_memalign(&ptr, alignment, bytes) != 0) return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
                } else if (posix_memalign(&ptr, 64, bytes) != 0) return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
                if (ptr) allocations.push_back(ptr);
                return ptr ? 0 : SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
            },
            [this](void *ptr) {
                const auto owned = std::find(allocations.begin(), allocations.end(), ptr);
                if (owned == allocations.end()) return -1;
                allocations.erase(owned);
                std::free(ptr);
                return 0;
            },
            std::move(bind),
            [this] {
                ++notifications;
            },
            [this](void *ack) {
                EXPECT_EQ(ack, expected_ack);
                ++stops;
                EXPECT_GT(core_swimlane_test_hal_open_channels(), 0);
                EXPECT_FALSE(allocations.empty());
                return stop_error;
            }
        );
    }

    int fail_reader_bind() {
        return initialize(false, [] {
            return -71;
        });
    }

    int hold_writer() {
        return initialize(true, [this] {
            // Both live readers bind during setup, before the first publication.
            if (++binds == 3) gate.arrive();
            return 0;
        });
    }

    void hold_readers() {
        copy_fault::Plan plan;
        plan.after_from_device = [this](const void *, size_t size) {
            if (size == sizeof(CoreSwimlaneBufferState)) gate.arrive();
        };
        copy_fault::arm(plan);
    }

    static uint64_t key(uint64_t identity) { return DFX_RECORDING_KEY_TAG | identity; }

    int run_begin(uint64_t identity, const std::string &directory, uint32_t requested = 0) {
        uint64_t address = 0;
        const int rc = owner.run_begin(key(identity), directory, requested, &address);
        if (rc == 0) {
            control = reinterpret_cast<CoreSwimlaneExecutionControl *>(address);
            expected_ack = &control->stop_ack;
        }
        return rc;
    }

    int begin_with_reader_allocation_failure(unsigned slot, uint32_t requested = 0) {
        // The slot's last setup copy initializes shared memory. Fail only the
        // next Host allocation, before the reader can bind.
        copy_fault::Plan plan;
        plan.after_to_device = [&slot](const void *, size_t size) {
            if (size == core_swimlane_data_size(1) && slot && --slot == 0) fail_chip_run_allocation_after(0);
        };
        copy_fault::arm(plan);
        const int rc = run_begin(a, path.string(), requested);
        fail_chip_run_allocation_after(-1);
        copy_fault::reset();
        EXPECT_EQ(slot, 0u);
        return rc;
    }

    int run_close(uint64_t identity, bool device_execution_complete) {
        auto terminal = ends.find(key(identity));
        return owner.run_close(
            key(identity), device_execution_complete, terminal != ends.end() ? &terminal->second : nullptr
        );
    }

    bool withdraw(uint64_t sequence) { return owner.withdraw(DFX_RECORDING_KEY_TAG | sequence); }

    // Emulate Device claim, retirement and END using host-backed fixture GM.
    int configure(uint64_t identity, uint64_t &ring, bool untrustworthy = false) {
        bool submitted;
        const int rc = owner.submit_warmup(
            [](uint64_t) {
                return 0;
            },
            submitted
        );
        if (rc != 0) return rc;
        const auto index = configurations % control->slot_count;
        auto &credit = control->credits[index];
        if (credit.host_release_sequence != credit.device_lease_sequence)
            return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        ++configurations;
        auto args = control->configs[index];
        args.execution_sequence = identity;
        reinterpret_cast<CoreSwimlaneDataHeader *>(args.dfx_shm)->config = args;
        credit.device_lease_sequence = args.execution_sequence;
        auto &terminal = ends[key(identity)];
        terminal.execution_sequence = args.execution_sequence;
        terminal.recording_key = key(identity);
        terminal.enabled_features = dfx_feature_bit(DfxExecutionFeature::CoreSwimlane);
        auto &feature = dfx_feature_end(terminal, DfxExecutionFeature::CoreSwimlane);
        feature.resource = index + 1;
        feature.published_buffers = 1;
        EXPECT_EQ(args.buffer_len, expected_ring.length());
        EXPECT_EQ(args.buffer_capacity, expected_ring.capacity());
        ring = *reinterpret_cast<const uint64_t *>(args.gm_addr_table);
        auto &start = *reinterpret_cast<CoreSwimlaneStartSnapshot *>(args.snapshots);
        start = {};
        start.requested_base = start.observed_base = ring;
        start.observed_len = args.buffer_len;
        if (continuous) {
            start.preflight_status = CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED;
            start.initial_samp_wrt = 100;
            start.initial_samp_wrt_after = 104;
            const auto guard = core_swimlane_readback_guard_offset(start.initial_wptr, args.buffer_len);
            *reinterpret_cast<uint32_t *>(ring + guard) = CORE_SWIMLANE_READBACK_GUARD;
        }
        start.observed_global_en = 1;
        auto &end = *reinterpret_cast<CoreSwimlaneEndSnapshot *>(args.end_snapshots);
        end = {};
        end.wptr = 16;
        end.samp_wrt_before = start.initial_samp_wrt + 16;
        end.samp_wrt = end.samp_wrt_before + (continuous ? 4 : 0);
        end.reserved = untrustworthy ? CORE_SWIMLANE_STATUS_UNTRUSTWORTHY : CORE_SWIMLANE_STATUS_STAGED;
        auto *state = core_swimlane_buffer_state(reinterpret_cast<void *>(args.dfx_shm), 0);
        CoreSwimlaneBufferState retired{};
        retired.producer_stopped = continuous ? 0 : 1;
        retired.run_retired = continuous ? 1 : 0;
        retired.core_type = CORE_SWIMLANE_CORE_TYPE_AIC;
        std::memset(reinterpret_cast<void *>(ring), static_cast<int>(identity), 16);
        return profiling_copy_to_device(state, &retired, sizeof(retired));
    }

    CoreSwimlaneCaptureFile capture(uint64_t identity, bool read_payload = false) const {
        return read_core_swimlane_capture(
            path / ("execution_" + std::to_string(identity)) / "core_swimlane" / "core_swimlane.bin", read_payload
        );
    }

    std::string raw(uint64_t identity) const { return capture(identity, true).payload; }

    void *expected_ack{nullptr};
    int allocation_error{SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE};
    WorkerGate gate;
    std::atomic<unsigned> binds{0};
    CoreSwimlaneRetainedRuns owner;
    CoreSwimlaneExecutionControl *control{nullptr};
    std::unordered_map<uint64_t, DfxExecutionEndRecord> ends;
    uint64_t a{41}, b{42}, c{43};
    std::vector<void *> allocations;
    std::atomic<int> notifications{0};
    size_t configurations{0};
    CoreSwimlaneRingSize expected_ring;
    bool continuous = false;
    int stop_error = 0;
    int stops = 0;
    size_t rings_allocated{0};
    size_t fail_at_ring{0};
    std::filesystem::path path;
    std::optional<std::string> original_visible;
};

TEST_F(CoreSwimlaneRetainedOwner, RetainedCloseAdmitsSuccessorWhileReadersAreInFlight) {
    ASSERT_EQ(initialize(true), 0);
    hold_readers();
    ASSERT_EQ(run_begin(a, path.string()), 0);
    uint64_t first, second;
    ASSERT_EQ(configure(a, first), 0);
    ASSERT_TRUE(gate.wait_for(2));
    ASSERT_EQ(run_close(a, true), 0);
    ASSERT_EQ(run_begin(b, path.string()), 0);
    ASSERT_EQ(configure(b, second), 0);
    EXPECT_NE(first, second);
    EXPECT_EQ(control->credits[0].host_release_sequence, 0u);
    const auto *successor = core_swimlane_buffer_state(reinterpret_cast<void *>(control->configs[1].dfx_shm), 0);
    auto resumed = std::make_shared<std::promise<void>>();
    auto ready = resumed->get_future();
    copy_fault::Plan plan;
    plan.after_from_device = [successor, resumed](const void *src, size_t) {
        if (src != successor) return;
        copy_fault::reset();
        resumed->set_value();
    };
    copy_fault::arm(plan);
    gate.release();
    ASSERT_EQ(ready.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    ASSERT_EQ(run_close(b, true), 0);
    ASSERT_TRUE(owner.flush(5000, nullptr));
    EXPECT_EQ(raw(a), std::string(16, static_cast<char>(a)));
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
    EXPECT_EQ(owner.finish(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, SuccessorConfiguresItsOwnRingWhilePredecessorPublicationIsHeld) {
    ASSERT_EQ(hold_writer(), 0);
    EXPECT_TRUE(allocations.empty());
    ASSERT_EQ(run_begin(a, path.string()), 0);
    const size_t both_slots = allocations.size();
    EXPECT_EQ(rings_allocated, 2u);
    const int channels = core_swimlane_test_hal_open_channels();
    ASSERT_GT(channels, 0);
    uint64_t first, second, reused;
    ASSERT_EQ(configure(a, first), 0);
    ASSERT_EQ(run_close(a, true), 0);
    ASSERT_TRUE(gate.wait_for(1));
    ASSERT_TRUE(owner.can_admit());
    ASSERT_EQ(run_begin(b, path.string()), 0);
    ASSERT_EQ(configure(b, second), 0);
    EXPECT_NE(first, second);
    EXPECT_TRUE((first >> 32) == (second >> 32) || static_cast<uint32_t>(first) == static_cast<uint32_t>(second));
    EXPECT_EQ(allocations.size(), both_slots);
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), channels);
    ASSERT_EQ(run_begin(c, path.string()), 0);
    EXPECT_EQ(configure(c, reused), SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
    EXPECT_FALSE(owner.flush(0, nullptr));
    ASSERT_EQ(run_close(b, true), 0);
    gate.release();
    ASSERT_TRUE(owner.flush(5000, nullptr));
    EXPECT_EQ(raw(a), std::string(16, static_cast<char>(a)));
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
    EXPECT_TRUE(owner.can_admit());
    EXPECT_EQ(run_close(a, true), 0);
    ASSERT_EQ(configure(c, reused), 0);
    EXPECT_EQ(reused, first);
    EXPECT_EQ(allocations.size(), both_slots);
    ASSERT_EQ(run_close(c, true), 0);
    EXPECT_EQ(owner.finish(), 0);
    EXPECT_EQ(raw(c), std::string(16, static_cast<char>(c)));
    EXPECT_EQ(notifications.load(), 3);
    EXPECT_EQ(stops, 1);
    EXPECT_TRUE(allocations.empty());
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, WarmupBeforeAnyExecutionStopsBeforeReleasingRings) {
    ASSERT_EQ(initialize(false), 0);
    ASSERT_EQ(run_begin(a, path.string()), 0);
    bool submitted;
    uint64_t warmed_pool = 0;
    ASSERT_EQ(
        owner.submit_warmup(
            [&](uint64_t pool) {
                warmed_pool = pool;
                return 0;
            },
            submitted
        ),
        0
    );
    ASSERT_TRUE(submitted);
    EXPECT_EQ(warmed_pool, reinterpret_cast<uint64_t>(control));
    EXPECT_EQ(control->credits[0].device_lease_sequence, 0u);
    ASSERT_EQ(
        owner.submit_warmup(
            [](uint64_t) {
                return -1;
            },
            submitted
        ),
        0
    );
    EXPECT_FALSE(submitted);
    ASSERT_TRUE(withdraw(a));
    EXPECT_EQ(owner.finish(), 0);
    EXPECT_EQ(stops, 1);
    EXPECT_TRUE(allocations.empty());
}

TEST_F(CoreSwimlaneRetainedOwner, OrdinaryModeUsesOneSlotAndClosePublishesBeforeReturning) {
    ASSERT_EQ(initialize(false), 0);
    ASSERT_EQ(run_begin(a, path.string()), 0);
    const auto one_slot = allocations.size();
    EXPECT_EQ(rings_allocated, 1u);
    EXPECT_FALSE(owner.can_admit());
    ASSERT_EQ(run_begin(b, path.string()), 0);
    ASSERT_TRUE(withdraw(a));
    EXPECT_EQ(control->credits[0].device_lease_sequence, 0u);
    EXPECT_EQ(allocations.size(), one_slot);
    uint64_t ring;
    ASSERT_EQ(configure(b, ring), 0);
    ASSERT_EQ(run_close(b, true), 0);
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
    EXPECT_EQ(owner.finish(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, DefaultRingAllocationFailureLeavesOrdinaryWorkerReadyToRetry) {
    ASSERT_EQ(initialize(false), 0);
    fail_at_ring = 1;
    EXPECT_EQ(run_begin(a, path.string()), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_TRUE(allocations.empty());
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), 0);
    EXPECT_FALSE(std::filesystem::exists(path / ("execution_" + std::to_string(a)) / "core_swimlane"));

    ASSERT_EQ(run_begin(b, path.string()), 0);
    uint64_t ring;
    ASSERT_EQ(configure(b, ring), 0);
    ASSERT_EQ(run_close(b, true), 0);
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
}

TEST_F(CoreSwimlaneRetainedOwner, FailureReservingTheRingPairRollsBackBeforeOpeningAnyChannel) {
    fail_at_ring = 2;
    ASSERT_EQ(initialize(true), 0);
    EXPECT_NE(run_begin(a, path.string()), 0);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_TRUE(allocations.empty());
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), 0);
    EXPECT_EQ(run_begin(b, path.string()), 0);
    EXPECT_TRUE(withdraw(b));
    EXPECT_EQ(owner.finish(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, SerialRetainedRunsAlternateAndWithdrawLeavesThePreviousBaseLive) {
    ASSERT_EQ(initialize(true), 0);
    uint64_t first, second;
    ASSERT_EQ(run_begin(a, path.string()), 0);
    ASSERT_EQ(configure(a, first), 0);
    ASSERT_EQ(run_close(a, true), 0);
    ASSERT_TRUE(owner.flush(5000, nullptr));
    ASSERT_EQ(run_begin(b, path.string()), 0);
    EXPECT_EQ(control->credits[1].device_lease_sequence, 0u);
    ASSERT_TRUE(withdraw(b));
    ASSERT_EQ(run_begin(c, path.string()), 0);
    ASSERT_EQ(configure(c, second), 0);
    EXPECT_NE(first, second);
    ASSERT_EQ(run_close(c, true), 0);
    ASSERT_EQ(owner.finish(), 0);
    EXPECT_EQ(stops, 1);
    const auto metadata = capture(c).metadata;
    EXPECT_NE(metadata.find("\"capture_mode\": \"continuous\""), std::string::npos);
    EXPECT_NE(metadata.find("\"producer_stopped\": 0"), std::string::npos);
    EXPECT_NE(metadata.find("\"run_retired\": 1"), std::string::npos);
    EXPECT_NE(
        metadata.find(
            "\"initial_wptr\": 0, \"initial_samp_wrt\": 100, \"initial_samp_wrt_after\": 104, \"end_wptr\": 16, "
            "\"end_samp_wrt_before\": 116, \"end_samp_wrt\": 120"
        ),
        std::string::npos
    );
    EXPECT_NE(metadata.find("\"raw_transport_complete\": true"), std::string::npos);
}

TEST_F(CoreSwimlaneRetainedOwner, LastRunOverwrittenDuringCopyCannotPublishCompleteData) {
    ASSERT_EQ(initialize(true), 0);
    expected_ring.mib = 1;
    ASSERT_EQ(run_begin(a, path.string(), expected_ring.mib), 0);
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    // Wrap after the data transfer but before publication. Checking the guard
    // before copying the payload would incorrectly report this run complete.
    copy_fault::Plan copies;
    copies.after_from_device = [ring, len = expected_ring.length()](const void *source, size_t) {
        if (source == reinterpret_cast<void *>(ring)) std::memset(reinterpret_cast<void *>(ring), 0, len);
    };
    copy_fault::arm(copies);
    ASSERT_EQ(run_close(a, true), 0);
    EXPECT_FALSE(owner.flush(5000, nullptr));
    EXPECT_FALSE(owner.poisoned());
    const auto saved = capture(a);
    EXPECT_EQ(saved.payload_size, 0u);
    EXPECT_NE(saved.metadata.find("\"capture_error\": 3"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"raw_transport_complete\": false"), std::string::npos);
    EXPECT_NE(owner.finish(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, RejectedLiveWindowKeepsObservedCursorsInCaptureMetadata) {
    ASSERT_EQ(initialize(true), 0);
    ASSERT_EQ(run_begin(a, path.string()), 0);
    uint64_t ring;
    ASSERT_EQ(configure(a, ring, true), 0);
    ASSERT_EQ(run_close(a, true), 0);
    EXPECT_NE(owner.finish(), 0);
    EXPECT_FALSE(owner.poisoned());
    const auto saved = capture(a);
    EXPECT_NE(
        saved.metadata.find("\"terminal_status\": " + std::to_string(CORE_SWIMLANE_STATUS_UNTRUSTWORTHY)),
        std::string::npos
    );
    EXPECT_NE(saved.metadata.find("\"initial_samp_wrt_after\": 104"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"end_samp_wrt_before\": 116"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"raw_transport_complete\": false"), std::string::npos);
    EXPECT_EQ(saved.payload_size, 0u);
}

TEST(CoreSwimlaneRingPairs, EveryPairCanSwitchOneRegisterWordAtAWindowBoundary) {
    constexpr uintptr_t window = UINT64_C(1) << 32;
    for (const int cores : {1, 2, 108}) {
        for (const uint32_t mib : {1u, 32u, 128u, 1024u, 2048u, 4095u}) {
            const CoreSwimlaneRingSize size{mib};
            const CoreSwimlaneRingPairLayout layout(size, cores);
            for (const uintptr_t base : {window - size.capacity(), window - 512, window + 512}) {
                CoreSwimlaneRingPairLayout::Banks rings;
                ASSERT_TRUE(layout.place(base, rings)) << cores << " cores, " << mib << " MiB";
                std::vector<uintptr_t> addresses;
                for (int i = 0; i < cores; ++i) {
                    const auto a = reinterpret_cast<uintptr_t>(rings[0][i]);
                    const auto b = reinterpret_cast<uintptr_t>(rings[1][i]);
                    EXPECT_TRUE((a >> 32) == (b >> 32) || static_cast<uint32_t>(a) == static_cast<uint32_t>(b));
                    addresses.push_back(a);
                    addresses.push_back(b);
                }
                std::sort(addresses.begin(), addresses.end());
                EXPECT_GE(addresses.front(), base);
                EXPECT_LE(addresses.back() + size.capacity(), base + layout.bytes());
                for (size_t i = 1; i < addresses.size(); ++i)
                    EXPECT_GE(addresses[i] - addresses[i - 1], size.capacity());
            }
        }
    }
}

TEST_F(CoreSwimlaneRetainedOwner, MissingEndQuarantinesRingsUntilReset) {
    ASSERT_EQ(initialize(true), 0);
    ASSERT_EQ(run_begin(a, path.string()), 0);
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    ends.erase(key(a));
    EXPECT_NE(run_close(a, false), 0);
    EXPECT_NE(owner.finish(), 0);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_NE(allocations.size(), 0u);
    EXPECT_EQ(control->credits[0].host_release_sequence, 0u);
}

TEST_F(CoreSwimlaneRetainedOwner, FailedSessionStopQuarantinesBothRingsAndChannelHandles) {
    ASSERT_EQ(initialize(true), 0);
    ASSERT_EQ(run_begin(a, path.string()), 0);
    const auto live = allocations;
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    ASSERT_EQ(run_close(a, true), 0);
    stop_error = -57;
    EXPECT_EQ(owner.finish(), stop_error);
    EXPECT_EQ(stops, 1);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_EQ(allocations, live);
    EXPECT_GT(core_swimlane_test_hal_open_channels(), 0);
}

class CoreSwimlaneSessionMode : public CoreSwimlaneRetainedOwner,
                                public testing::WithParamInterface<bool> {
protected:
    // Optionally stage a linear batch before the wrapping batch.
    void stage_wrap(
        uint64_t id, const CoreSwimlaneCursor &begin, const CoreSwimlaneCursor &checkpoint,
        const CoreSwimlaneCursor &end, std::optional<CoreSwimlaneCursor> initial = std::nullopt, bool accept_wrap = true
    ) {
        ASSERT_EQ(run_begin(id, path.string(), expected_ring.mib), 0);
        const auto &config = control->configs[configurations % control->slot_count];
        auto *state = core_swimlane_buffer_state(reinterpret_cast<void *>(config.dfx_shm), 0);
        CoreSwimlaneBufferState observed{};
        ASSERT_EQ(profiling_copy_from_device(&observed, state, sizeof(observed)), 0);
        ASSERT_EQ(observed.offered, 0u);
        ASSERT_EQ(observed.acknowledged, 0u);
        ASSERT_EQ(observed.accepted, 0u);

        uint64_t address = 0;
        ASSERT_EQ(configure(id, address), 0);
        auto *ring = reinterpret_cast<char *>(address);
        auto &start = *reinterpret_cast<CoreSwimlaneStartSnapshot *>(config.snapshots);
        start.preflight_status = CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED;
        const auto first = initial.value_or(begin);
        start.initial_wptr = first.wptr;
        start.initial_samp_wrt = first.before;
        start.initial_samp_wrt_after = first.after;
        observed.core_type = CORE_SWIMLANE_CORE_TYPE_AIC;
        const auto stage = [&](const CoreSwimlaneCursor &from, const CoreSwimlaneCursor &to) {
            const auto guard = core_swimlane_readback_guard_offset(from.wptr, config.buffer_len);
            *reinterpret_cast<uint32_t *>(ring + guard) = CORE_SWIMLANE_READBACK_GUARD;
            observed.begin = from;
            observed.end = to;
            const uint32_t sequence = observed.accepted + 1;
            observed.offered = sequence;
            ASSERT_EQ(profiling_copy_to_device(state, &observed, sizeof(observed)), 0);
            ASSERT_TRUE(copy_fault::wait_for_copy([state, sequence](const auto &) {
                return state->acknowledged == sequence;
            }));
            ASSERT_EQ(profiling_copy_from_device(&observed, state, sizeof(observed)), 0);
        };
        if (initial) {
            std::memset(ring + first.wptr, 'P', begin.wptr - first.wptr);
            ASSERT_NO_FATAL_FAILURE(stage(first, begin));
            observed.accepted = observed.offered;
        }
        std::memset(ring + begin.wptr, 'T', config.buffer_len - begin.wptr);
        std::memset(ring + config.buffer_len, 'X', 32);
        ASSERT_NO_FATAL_FAILURE(stage(begin, checkpoint));
        if (accept_wrap) {
            // Overwrite the old tail so publication needs the staged bytes.
            std::memset(ring + begin.wptr, 0, config.buffer_len + 32 - begin.wptr);
            *reinterpret_cast<uint32_t *>(ring + checkpoint.wptr - 4) = CORE_SWIMLANE_READBACK_GUARD;
            observed.accepted = observed.offered;
        }
        std::memset(ring + checkpoint.wptr, 'R', end.wptr - checkpoint.wptr);
        auto &terminal = *reinterpret_cast<CoreSwimlaneEndSnapshot *>(config.end_snapshots);
        terminal.wptr = end.wptr;
        terminal.samp_wrt_before = end.before;
        terminal.samp_wrt = end.after;
        observed.producer_stopped = !continuous;
        observed.run_retired = continuous;
        ASSERT_EQ(profiling_copy_to_device(state, &observed, sizeof(observed)), 0);
    }
};

TEST_F(CoreSwimlaneRetainedOwner, IdleReaderExceptionDoesNotFailTheNextRun) {
    ASSERT_EQ(initialize(true), 0);
    ASSERT_EQ(run_begin(a, path.string()), 0);
    const auto *unused = core_swimlane_buffer_state(reinterpret_cast<void *>(control->configs[1].dfx_shm), 0);
    auto injected = std::make_shared<std::atomic<bool>>(false);
    copy_fault::Plan plan;
    plan.after_from_device = [unused, injected](const void *source, size_t) {
        if (source == unused && !injected->exchange(true)) throw std::bad_alloc();
    };
    copy_fault::arm(plan);
    ASSERT_TRUE(copy_fault::wait_for_copy([&](const auto &) {
        return injected->load();
    }));
    copy_fault::reset();
    for (const auto id : {a, b}) {
        if (id == b) ASSERT_EQ(run_begin(b, path.string()), 0);
        uint64_t ring = 0;
        ASSERT_EQ(configure(id, ring), 0);
        ASSERT_EQ(run_close(id, true), 0);
        ASSERT_TRUE(owner.flush(5000, nullptr));
        const auto saved = capture(id, true);
        EXPECT_EQ(saved.payload, std::string(16, static_cast<char>(id)));
        EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": true"), std::string::npos);
    }
    EXPECT_EQ(owner.finish(), 0);
}

TEST_P(CoreSwimlaneSessionMode, UnknownCoreCannotPublishAnAcceptedPrefixWithAnEmptyTail) {
    ASSERT_EQ(initialize(GetParam()), 0);
    expected_ring = {1};
    const auto len = expected_ring.length();
    const CoreSwimlaneCursor checkpoint{16, len + 48, len + 48};
    ASSERT_NO_FATAL_FAILURE(stage_wrap(a, {len - 64, len - 64, len - 64}, checkpoint, checkpoint));
    auto *state = core_swimlane_buffer_state(reinterpret_cast<void *>(control->configs[0].dfx_shm), 0);
    const uint32_t unknown = CORE_SWIMLANE_CORE_TYPE_UNKNOWN;
    ASSERT_EQ(profiling_copy_to_device(&state->core_type, &unknown, sizeof(unknown)), 0);
    EXPECT_EQ(run_close(a, true) == 0, continuous);
    EXPECT_EQ(owner.flush(5000, nullptr), !continuous);
    const auto saved = capture(a, true);
    EXPECT_TRUE(saved.payload.empty());
    EXPECT_NE(saved.metadata.find("\"live_batch_count\": 1"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"raw_transport_complete\": false"), std::string::npos);
    EXPECT_EQ(owner.finish() != 0, continuous);
}

TEST_P(CoreSwimlaneSessionMode, ShortRunsPublishWithoutLiveBatches) {
    ASSERT_EQ(initialize(GetParam()), 0);
    for (const auto id : {a, b, c}) {
        ASSERT_EQ(run_begin(id, path.string()), 0);
        EXPECT_EQ(control->incremental_copy, 1u);
        if (id == a) EXPECT_EQ(binds.load(), GetParam() ? 2u : 1u);
        uint64_t ring = 0;
        ASSERT_EQ(configure(id, ring), 0);
        ASSERT_EQ(run_close(id, true), 0);
        ASSERT_TRUE(owner.flush(5000, nullptr));
        const auto saved = capture(id, true);
        EXPECT_EQ(saved.payload, std::string(16, static_cast<char>(id)));
        EXPECT_NE(saved.metadata.find("\"live_batch_count\": 0"), std::string::npos);
        EXPECT_EQ(binds.load(), GetParam() ? 3u : 1u);
    }
    EXPECT_EQ(owner.finish(), 0);
}

TEST_P(CoreSwimlaneSessionMode, RetirementWakesWaitingReaderBeforeReusingSlot) {
    ASSERT_EQ(initialize(GetParam()), 0);
    for (const auto id : {a, b, c}) {
        ASSERT_EQ(run_begin(id, path.string()), 0);
        const size_t index = configurations % control->slot_count;
        uint64_t ring = 0;
        ASSERT_EQ(configure(id, ring), 0);
        const auto *states = core_swimlane_buffer_state(reinterpret_cast<void *>(control->configs[index].dfx_shm), 0);
        auto waiting = std::make_shared<std::promise<void>>();
        auto ready = waiting->get_future();
        copy_fault::Plan plan;
        plan.after_from_device = [this, states, index, waiting](const void *source, size_t size) {
            if (source != states || size != sizeof(CoreSwimlaneBufferState)) return;
            copy_fault::reset();
            EXPECT_TRUE(CoreSwimlaneReaderTestPeer::wait_for_pause(owner, index, *waiting));
        };
        copy_fault::arm(plan);
        ASSERT_EQ(ready.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        ASSERT_EQ(run_close(id, true), 0);
        ASSERT_TRUE(owner.flush(5000, nullptr));
        ASSERT_TRUE(CoreSwimlaneReaderTestPeer::readers_idle(owner));
        EXPECT_EQ(raw(id), std::string(16, static_cast<char>(id)));
    }
    EXPECT_EQ(owner.finish(), 0);
}

TEST_P(CoreSwimlaneSessionMode, LiveReadersSleepAfterWithdrawalAndResumeWithoutRebinding) {
    ASSERT_EQ(initialize(GetParam()), 0);
    const unsigned readers = GetParam() ? 2u : 1u;
    for (const auto id : {a, b, c}) {
        copy_fault::reset();
        ASSERT_EQ(run_begin(id, path.string()), 0);
        EXPECT_EQ(control->incremental_copy, 1u);
        ASSERT_TRUE(copy_fault::wait_for_copy([](const auto &counts) {
            return counts.from_device_calls > 0;
        }));
        ASSERT_TRUE(withdraw(id));
        EXPECT_EQ(binds.load(), readers);
        ASSERT_TRUE(CoreSwimlaneReaderTestPeer::readers_idle(owner));
    }
    EXPECT_EQ(owner.finish(), 0);
    EXPECT_TRUE(allocations.empty());
}

TEST_P(CoreSwimlaneSessionMode, ShortMovingWrapStagesTailThenHeadAndClearsOffersBeforeReuse) {
    ASSERT_EQ(initialize(GetParam()), 0);
    expected_ring = {2};
    for (const auto id : {a, b, c}) {
        ASSERT_NO_FATAL_FAILURE(
            stage_wrap(id, {expected_ring.length() - 64, 1000, 1008}, {16, 1112, 1120}, {24, 1120, 1120})
        );
        ASSERT_EQ(run_close(id, true), 0);
        ASSERT_TRUE(owner.flush(5000, nullptr));
        // Retained sessions also bind one publication writer.
        EXPECT_EQ(binds.load(), GetParam() ? 3u : 1u);
        ASSERT_TRUE(CoreSwimlaneReaderTestPeer::readers_idle(owner));
        const auto saved = capture(id, true);
        EXPECT_EQ(
            saved.payload,
            std::string(64, 'T') + std::string(32, 'X') + std::string(16, static_cast<char>(id)) + std::string(8, 'R')
        );
        EXPECT_NE(saved.metadata.find("\"live_batch_count\": 1"), std::string::npos);
    }
    EXPECT_EQ(owner.finish(), 0);
}

TEST_P(CoreSwimlaneSessionMode, UnacceptedFirstBatchChecksOnlyTheTerminalWindow) {
    ASSERT_EQ(initialize(GetParam()), 0);
    expected_ring = {1};
    const auto len = expected_ring.length();
    for (const auto id : {a, b}) {
        // GM advances 152 bytes. The sampler can generate 32 extra bytes,
        // but a count of only 120 proves the terminal range is too long.
        const bool extra = id == a;
        const auto count = extra ? len + 120 : len + 56;
        ASSERT_NO_FATAL_FAILURE(stage_wrap(
            id, {len - 64, len - 64, len - 64}, {16, len + 16, len + 16}, {56, count, count}, std::nullopt, false
        ));
        EXPECT_EQ(run_close(id, true) == 0, extra || continuous);
        EXPECT_EQ(owner.flush(5000, nullptr), extra || !continuous);
        const auto saved = capture(id, true);
        EXPECT_NE(saved.metadata.find("\"live_batch_count\": 0"), std::string::npos);
        if (extra) {
            EXPECT_EQ(saved.payload.size(), 152u);
            EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": true"), std::string::npos);
        } else {
            EXPECT_TRUE(saved.payload.empty());
            EXPECT_NE(saved.metadata.find("\"capture_error\": 2"), std::string::npos);
            EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
        }
    }
    EXPECT_EQ(owner.finish() != 0, continuous);
}

TEST_P(CoreSwimlaneSessionMode, RolloverKeepsTheLowerBoundOfAMovingCounter) {
    ASSERT_EQ(initialize(GetParam()), 0);
    expected_ring = {1};
    const auto len = expected_ring.length();
    for (const auto id : {a, b}) {
        // The counter wraps during the initial read or before the checkpoint.
        // WPTR was sampled at the lower bound of each moving bracket.
        const uint32_t before = UINT32_MAX - 31;
        ASSERT_NO_FATAL_FAILURE(
            stage_wrap(id, {len - 64, before, id == a ? 32u : before}, {16, 80, id == a ? 80u : 112u}, {56, 120, 120})
        );
        ASSERT_EQ(run_close(id, true), 0);
        ASSERT_TRUE(owner.flush(5000, nullptr));
        const auto saved = capture(id, true);
        EXPECT_EQ(saved.payload.size(), 152u);
        EXPECT_NE(saved.metadata.find("\"live_batch_count\": 1"), std::string::npos);
    }
    EXPECT_EQ(owner.finish(), 0);
}

TEST_P(CoreSwimlaneSessionMode, CounterRolloverPreservesTheTotalByteBound) {
    ASSERT_EQ(initialize(GetParam()), 0);
    const auto len = expected_ring.length();
    // Both parts fit independently, but the counter only advances 120 bytes
    // across zero while the GM window spans 152 bytes.
    ASSERT_NO_FATAL_FAILURE(stage_wrap(a, {len - 64, UINT32_MAX - 31, UINT32_MAX - 31}, {16, 48, 80}, {56, 88, 88}));
    EXPECT_EQ(run_close(a, true) == 0, continuous);
    EXPECT_EQ(owner.flush(5000, nullptr), !continuous);
    const auto saved = capture(a, true);
    EXPECT_TRUE(saved.payload.empty());
    EXPECT_NE(saved.metadata.find("\"raw_bytes\": 0"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"capture_error\": 2"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_EQ(owner.finish() != 0, continuous);
}

TEST_P(CoreSwimlaneSessionMode, MovingWrapAndTailMustAgreeOnTheTotalByteCount) {
    ASSERT_EQ(initialize(GetParam()), 0);
    const auto len = expected_ring.length();
    ASSERT_NO_FATAL_FAILURE(
        stage_wrap(a, {len - 64, len - 64, len - 64}, {16, len + 16, len + 48}, {56, len + 56, len + 56})
    );
    // The two local ranges allow 112 + 40 bytes, but the endpoints prove only 120.
    EXPECT_EQ(run_close(a, true) == 0, continuous);
    EXPECT_EQ(owner.flush(5000, nullptr), !continuous);
    const auto saved = capture(a, true);
    EXPECT_TRUE(saved.payload.empty());
    EXPECT_NE(saved.metadata.find("\"capture_error\": 2"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_EQ(owner.finish() != 0, continuous);
}

TEST_P(CoreSwimlaneSessionMode, ExtraGeneratedBytesDoNotExtendOrDiscardGmSamples) {
    ASSERT_EQ(initialize(GetParam()), 0);
    expected_ring = {1};
    const auto len = expected_ring.length();
    const auto mid = len - 64;
    const auto first = mid - len / 8;
    for (const auto id : {a, b}) {
        // B to D advances 152 bytes in GM, but the sampler counts 184.
        // Try both a stable and a moving counter at the wrapping checkpoint.
        const auto before = id == a ? len + 80 : len + 48;
        ASSERT_NO_FATAL_FAILURE(stage_wrap(
            id, {mid, mid, mid}, {16, before, len + 80}, {56, len + 120, len + 120},
            CoreSwimlaneCursor{first, first, first + 32}
        ));
        ASSERT_EQ(run_close(id, true), 0);
        ASSERT_TRUE(owner.flush(5000, nullptr));
        const auto saved = capture(id, true);
        EXPECT_EQ(
            saved.payload, std::string(len / 8, 'P') + std::string(64, 'T') + std::string(32, 'X') +
                               std::string(16, static_cast<char>(id)) + std::string(40, 'R')
        );
        EXPECT_NE(saved.metadata.find("\"capture_error\": 0"), std::string::npos);
        EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": true"), std::string::npos);
    }
    EXPECT_EQ(owner.finish(), 0);
}

TEST_P(CoreSwimlaneSessionMode, TwoAcceptedBatchesMustMatchTheIntermediateCounter) {
    ASSERT_EQ(initialize(GetParam()), 0);
    expected_ring = {1};
    const auto len = expected_ring.length();
    const auto mid = len - 64;
    const auto first = mid - len / 8;
    // The start bracket allows 32 extra bytes, but the stable midpoint and
    // terminal counts prove that the last 112 + 40 bytes should total only 120.
    ASSERT_NO_FATAL_FAILURE(stage_wrap(
        a, {mid, mid, mid}, {16, len + 16, len + 48}, {56, len + 56, len + 56},
        CoreSwimlaneCursor{first, first - 32, first}
    ));
    EXPECT_EQ(run_close(a, true) == 0, continuous);
    EXPECT_EQ(owner.flush(5000, nullptr), !continuous);
    const auto saved = capture(a, true);
    EXPECT_TRUE(saved.payload.empty());
    EXPECT_NE(saved.metadata.find("\"live_batch_count\": 2"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"capture_error\": 2"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\n  \"capture_complete\": false"), std::string::npos);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_EQ(owner.finish() != 0, continuous);
}

TEST_P(CoreSwimlaneSessionMode, RetiredTailUsesOnlyAcceptedBatchCounters) {
    ASSERT_EQ(initialize(GetParam()), 0);
    expected_ring = {1};
    const auto len = expected_ring.length();
    const auto mid = len - 64;
    const auto first = mid - len / 8;
    for (const auto id : {a, b}) {
        // Only the unaccepted offer has a counter inconsistent with the initial cursor.
        const bool accepted = id == a;
        const auto count = accepted ? len + 48 : len + 16;
        ASSERT_NO_FATAL_FAILURE(stage_wrap(
            id, {mid, mid - 32, mid}, {16, count, count}, {56, len + 88, len + 88},
            CoreSwimlaneCursor{first, first, first}, accepted
        ));
        ASSERT_EQ(run_close(id, true), 0);
        ASSERT_TRUE(owner.flush(5000, nullptr));
        const auto saved = capture(id, true);
        EXPECT_EQ(
            saved.payload, std::string(len / 8, 'P') + std::string(64, 'T') + std::string(32, 'X') +
                               std::string(16, static_cast<char>(id)) + std::string(40, 'R')
        );
        EXPECT_NE(
            saved.metadata.find(accepted ? "\"live_batch_count\": 2" : "\"live_batch_count\": 1"), std::string::npos
        );
    }
    EXPECT_EQ(owner.finish(), 0);
}

TEST_P(CoreSwimlaneSessionMode, DeviceAllocationErrorReturnsOriginalStatusAndBlocksNewRuns) {
    ASSERT_EQ(initialize(GetParam()), 0);
    fail_at_ring = GetParam() ? 2 : 1;
    allocation_error = 507899;
    EXPECT_EQ(run_begin(a, path.string()), allocation_error);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_EQ(run_begin(b, path.string()), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), 0);
}

TEST_P(CoreSwimlaneSessionMode, StoppedProducerWithUnwritableOutputAllowsNextCapture) {
    const bool retained = GetParam();
    ASSERT_EQ(initialize(retained), 0);
    auto regular_file = path / "file";
    std::ofstream(regular_file).put('x');
    ASSERT_EQ(run_begin(a, regular_file.string()), 0);
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    EXPECT_EQ(run_close(a, true) == 0, retained);
    std::string error;
    EXPECT_EQ(owner.flush(5000, &error), !retained);
    if (retained) EXPECT_NE(error.find(std::to_string(a)), std::string::npos);
    EXPECT_FALSE(owner.poisoned());

    ASSERT_EQ(run_begin(b, path.string()), 0);
    ASSERT_EQ(configure(b, ring), 0);
    ASSERT_EQ(run_close(b, true), 0);
    EXPECT_EQ(owner.finish() != 0, retained);
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
    EXPECT_TRUE(allocations.empty());
}

TEST_P(CoreSwimlaneSessionMode, FirstCaptureLatchesLengthAndLaterZeroInheritsIt) {
    const bool retained = GetParam();
    ASSERT_EQ(initialize(retained), 0);
    expected_ring = {1};
    EXPECT_EQ(run_begin(a, path.string(), 4096), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_TRUE(allocations.empty());
    ASSERT_EQ(run_begin(a, path.string(), expected_ring.mib), 0);
    const size_t sets = retained ? 2 : 1;
    EXPECT_EQ(rings_allocated, sets);
    EXPECT_EQ(owner.validate_ring_size(0), 0);
    EXPECT_EQ(owner.validate_ring_size(1), 0);
    EXPECT_EQ(owner.validate_ring_size(2), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(run_begin(b, path.string(), 2), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_FALSE(owner.poisoned());
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    ASSERT_EQ(run_close(a, true), 0);
    ASSERT_TRUE(owner.flush(5000, nullptr));
    ASSERT_EQ(run_begin(b, path.string(), 0), 0);
    ASSERT_EQ(configure(b, ring), 0);
    ASSERT_EQ(run_close(b, true), 0);
    EXPECT_EQ(rings_allocated, sets);
    EXPECT_EQ(owner.finish(), 0);
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
    EXPECT_EQ(owner.validate_ring_size(2), 0);
}

INSTANTIATE_TEST_SUITE_P(OrdinaryAndRetained, CoreSwimlaneSessionMode, testing::Bool());

TEST_F(CoreSwimlaneRetainedOwner, FaultStopJoinsWriterAndPreservesSessionUntilReset) {
    ASSERT_EQ(hold_writer(), 0);
    expected_ring = {1};
    ASSERT_EQ(run_begin(a, path.string(), 1), 0);
    const auto live = allocations;
    const int channels = core_swimlane_test_hal_open_channels();
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    ASSERT_EQ(run_close(a, true), 0);
    ASSERT_TRUE(gate.wait_for(1));

    owner.request_stop_for_device_failure();
    auto stopped = std::async(std::launch::async, [this] {
        owner.stop_for_device_failure();
        return notifications.load();
    });
    EXPECT_TRUE(CoreSwimlaneReaderTestPeer::stopping_writer(owner));
    gate.release();
    EXPECT_EQ(stopped.get(), 1);
    owner.stop_for_device_failure();
    EXPECT_EQ(notifications.load(), 1);
    EXPECT_NE(owner.finish(), 0);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_FALSE(owner.can_admit());
    EXPECT_NE(owner.validate_ring_size(2), 0);
    EXPECT_EQ(allocations, live);
    EXPECT_EQ(core_swimlane_test_hal_open_channels(), channels);
    EXPECT_EQ(stops, 0);

    core_swimlane_test_hal_reset();
    owner.abandon_after_device_reset();
    EXPECT_EQ(allocations, live);  // No device frees on the stale generation.
    EXPECT_EQ(stops, 0);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_EQ(owner.validate_ring_size(2), 0);
    ASSERT_EQ(initialize(false), 0);
    ASSERT_EQ(run_begin(b, path.string(), 1), 0);
    ASSERT_TRUE(withdraw(b));
    EXPECT_EQ(owner.finish(), 0);
    EXPECT_EQ(allocations, live);
}

TEST_F(CoreSwimlaneRetainedOwner, FaultStopJoinsBothAdmittedLiveReadersBeforeReset) {
    ASSERT_EQ(initialize(true), 0);

    hold_readers();
    ASSERT_EQ(run_begin(a, path.string()), 0);
    const auto live = allocations;
    ASSERT_TRUE(gate.wait_for(2));

    owner.request_stop_for_device_failure();
    auto stopped = std::async(std::launch::async, [this] {
        owner.stop_for_device_failure();
        return gate.departures();
    });
    EXPECT_TRUE(CoreSwimlaneReaderTestPeer::stopping_reader(owner));
    gate.release();
    EXPECT_EQ(stopped.get(), 2u);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_EQ(allocations, live);
    owner.abandon_after_device_reset();
    EXPECT_EQ(allocations, live);
}

class OrdinaryReaderAllocationFailure : public CoreSwimlaneRetainedOwner,
                                        public testing::WithParamInterface<uint32_t> {};

TEST_P(OrdinaryReaderAllocationFailure, FallsBackToTerminalReadback) {
    if (GetParam()) expected_ring.mib = GetParam();
    ASSERT_EQ(initialize(false), 0);
    ASSERT_EQ(begin_with_reader_allocation_failure(1, GetParam()), 0);
    EXPECT_EQ(binds.load(), 0u);
    EXPECT_EQ(control->incremental_copy, 0u);
    uint64_t ring = 0;
    ASSERT_EQ(configure(a, ring), 0);
    ASSERT_EQ(run_close(a, true), 0);
    EXPECT_EQ(raw(a), std::string(16, static_cast<char>(a)));
    EXPECT_FALSE(owner.poisoned());
    EXPECT_EQ(owner.finish(), 0);
    EXPECT_TRUE(allocations.empty());
}

INSTANTIATE_TEST_SUITE_P(DefaultAndExplicitRing, OrdinaryReaderAllocationFailure, testing::Values(0u, 1u));

TEST_F(CoreSwimlaneRetainedOwner, RetainedReaderAllocationFailureReleasesBothSlotsAndAllowsRetry) {
    ASSERT_EQ(initialize(true), 0);
    EXPECT_EQ(begin_with_reader_allocation_failure(2), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(binds.load(), 1u);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_TRUE(allocations.empty());
    ASSERT_EQ(run_begin(b, path.string()), 0);
    EXPECT_EQ(control->incremental_copy, 1u);
    uint64_t ring = 0;
    ASSERT_EQ(configure(b, ring), 0);
    ASSERT_EQ(run_close(b, true), 0);
    ASSERT_TRUE(owner.flush(5000, nullptr));
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
    EXPECT_EQ(owner.finish(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, OrdinaryReaderBindFailureFallsBackToTerminalReadback) {
    ASSERT_EQ(fail_reader_bind(), 0);
    for (const auto id : {a, b}) {
        ASSERT_EQ(run_begin(id, path.string()), 0);
        EXPECT_EQ(control->incremental_copy, 0u);
        uint64_t ring = 0;
        ASSERT_EQ(configure(id, ring), 0);
        ASSERT_EQ(run_close(id, true), 0);
        EXPECT_EQ(raw(id), std::string(16, static_cast<char>(id)));
        EXPECT_FALSE(owner.poisoned());
    }
    EXPECT_EQ(owner.finish(), 0);
    EXPECT_TRUE(allocations.empty());
}

TEST_F(CoreSwimlaneRetainedOwner, TerminalReadbackRejectsOvercopyWithoutAReader) {
    ASSERT_EQ(fail_reader_bind(), 0);
    ASSERT_EQ(run_begin(a, path.string()), 0);
    ASSERT_EQ(control->incremental_copy, 0u);
    const auto &config = control->configs[0];
    uint64_t ring = 0;
    ASSERT_EQ(configure(a, ring), 0);
    auto &start = *reinterpret_cast<CoreSwimlaneStartSnapshot *>(config.snapshots);
    start.preflight_status = CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED;
    start.initial_samp_wrt = start.initial_samp_wrt_after = 1000;
    auto &end = *reinterpret_cast<CoreSwimlaneEndSnapshot *>(config.end_snapshots);
    end.wptr = 64;
    end.samp_wrt_before = end.samp_wrt = 1032;
    EXPECT_NE(run_close(a, true), 0);
    const auto saved = capture(a, true);
    EXPECT_TRUE(saved.payload.empty());
    EXPECT_NE(saved.metadata.find("\"capture_error\": 2"), std::string::npos);
    EXPECT_EQ(owner.finish(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, FailedControlCopyAfterReaderBindFailureQuarantinesDevice) {
    ASSERT_EQ(fail_reader_bind(), 0);
    copy_fault::Plan plan{};
    plan.fail_to_device_size = sizeof(CoreSwimlaneExecutionControl);
    plan.fail_rc = -72;
    copy_fault::arm(plan);
    EXPECT_EQ(run_begin(a, path.string()), -72);
    EXPECT_EQ(copy_fault::counts().to_device_failures, 1);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_NE(run_begin(b, path.string()), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, RetainedReaderBindFailureReleasesBothSlotsAndAllowsRetry) {
    ASSERT_EQ(
        initialize(
            true,
            [this] {
                return ++binds == 2 ? -71 : 0;
            }
        ),
        0
    );
    EXPECT_EQ(run_begin(a, path.string()), -71);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_TRUE(allocations.empty());
    EXPECT_EQ(configurations, 0u);
    ASSERT_EQ(run_begin(b, path.string()), 0);
    EXPECT_EQ(control->incremental_copy, 1u);
    uint64_t ring = 0;
    ASSERT_EQ(configure(b, ring), 0);
    ASSERT_EQ(run_close(b, true), 0);
    ASSERT_TRUE(owner.flush(5000, nullptr));
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
    EXPECT_EQ(owner.finish(), 0);
}

TEST_F(CoreSwimlaneRetainedOwner, FailedWriterBindQuarantinesAllGMAndWakesFlush) {
    ASSERT_EQ(
        initialize(
            true,
            [this] {
                return ++binds <= 2 ? 0 : -70;
            }
        ),
        0
    );
    ASSERT_EQ(run_begin(a, path.string()), 0);
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    ASSERT_EQ(run_close(a, true), 0);
    std::string error;
    EXPECT_FALSE(owner.flush(5000, &error));
    EXPECT_TRUE(owner.poisoned());
    EXPECT_FALSE(owner.can_admit());
    ASSERT_NE(owner.finish(), 0);
    EXPECT_GT(allocations.size(), 0u);
    EXPECT_GT(core_swimlane_test_hal_open_channels(), 0);
    EXPECT_EQ(notifications.load(), 1);
    owner.stop_for_device_failure();
    owner.abandon_after_device_reset();
    EXPECT_FALSE(owner.poisoned());
}
}  // namespace
