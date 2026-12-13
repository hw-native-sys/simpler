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
#include <future>

#include "capture_file.h"
#include "common/platform/support/profiling_copy_fault.h"
#include "host/l0_retained_runs.h"
#include "runtime_status/error_codes.h"

extern "C" int l0_test_hal_open_channels();
extern "C" void l0_test_hal_reset();

namespace {
class L0RetainedOwner : public testing::Test {
protected:
    void SetUp() override {
        std::string pattern = (std::filesystem::temp_directory_path() / "simpler-l0-runs-XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        path = pattern;
        if (const char *visible = std::getenv("ASCEND_RT_VISIBLE_DEVICES")) original_visible = visible;
        ASSERT_EQ(setenv("ASCEND_RT_VISIBLE_DEVICES", "5", 1), 0);
    }

    void TearDown() override {
        owner.stop_for_device_failure();
        owner.abandon_after_device_reset();
        copy_fault::reset();
        l0_test_hal_reset();
        if (original_visible) setenv("ASCEND_RT_VISIBLE_DEVICES", original_visible->c_str(), 1);
        else unsetenv("ASCEND_RT_VISIBLE_DEVICES");
        for (void *ptr : allocations)
            std::free(ptr);
        std::filesystem::remove_all(path);
    }

    int initialize(bool retained, std::function<int()> bind = {}) {
        continuous = retained;
        return owner.initialize(
            retained, 0, 1, 1,
            [this](size_t bytes, void *&ptr) -> int {
                EXPECT_EQ(l0_test_hal_open_channels(), 0);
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
                EXPECT_GT(l0_test_hal_open_channels(), 0);
                EXPECT_FALSE(allocations.empty());
                return stop_error;
            }
        );
    }

    static uint64_t key(uint64_t identity) { return DFX_RECORDING_KEY_TAG | identity; }

    int run_begin(uint64_t identity, const std::string &directory, uint32_t requested = 0) {
        uint64_t address = 0;
        const int rc = owner.run_begin(key(identity), directory, requested, &address);
        if (rc == 0) {
            control = reinterpret_cast<L0ExecutionControl *>(address);
            expected_ack = &control->stop_ack;
        }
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
        reinterpret_cast<L0DataHeader *>(args.dfx_shm)->config = args;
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
        auto &start = *reinterpret_cast<L0CoreRegSnapshot *>(args.snapshots);
        start = {};
        start.requested_base = start.observed_base = ring;
        start.observed_len = args.buffer_len;
        if (continuous) {
            start.preflight_status = L0_DFX_PREFLIGHT_LIVE_MEASURED;
            start.initial_samp_wrt = 100;
            start.initial_samp_wrt_after = 104;
            const auto guard = l0_readback_guard_offset(start.initial_wptr, args.buffer_len);
            *reinterpret_cast<uint32_t *>(ring + guard) = L0_DFX_READBACK_GUARD;
        }
        start.observed_global_en = 1;
        auto &end = *reinterpret_cast<L0CoreEndSnapshot *>(args.end_snapshots);
        end = {};
        end.wptr = 16;
        end.samp_wrt_before = start.initial_samp_wrt + 16;
        end.samp_wrt = end.samp_wrt_before + (continuous ? 4 : 0);
        end.reserved = untrustworthy ? L0_DFX_STATUS_UNTRUSTWORTHY : L0_DFX_STATUS_STAGED;
        auto *state = l0_dfx_state(reinterpret_cast<void *>(args.dfx_shm), 0);
        state->producer_stopped = continuous ? 0 : 1;
        state->run_retired = continuous ? 1 : 0;
        state->core_type = L0_DFX_CORE_TYPE_AIC;
        std::memset(reinterpret_cast<void *>(ring), static_cast<int>(identity), 16);
        return 0;
    }

    CoreSwimlaneCaptureFile capture(uint64_t identity, bool read_payload = false) const {
        return read_core_swimlane_capture(
            path / ("execution_" + std::to_string(identity)) / "core_swimlane" / "core_swimlane.bin", read_payload
        );
    }

    std::string raw(uint64_t identity) const { return capture(identity, true).payload; }

    void *expected_ack{nullptr};
    int allocation_error{SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE};
    L0RetainedRuns owner;
    L0ExecutionControl *control{nullptr};
    std::unordered_map<uint64_t, DfxExecutionEndRecord> ends;
    uint64_t a{41}, b{42}, c{43};
    std::vector<void *> allocations;
    std::atomic<int> notifications{0};
    size_t configurations{0};
    L0RingSize expected_ring;
    bool continuous = false;
    int stop_error = 0;
    int stops = 0;
    size_t rings_allocated{0};
    size_t fail_at_ring{0};
    std::filesystem::path path;
    std::optional<std::string> original_visible;
};

TEST_F(L0RetainedOwner, SuccessorConfiguresItsOwnRingWhilePredecessorPublicationIsHeld) {
    // The bind callback runs on the writer before its first D2H. A timeout
    // bounds cleanup if an earlier assertion fails before the gate is released.
    auto gate = std::make_shared<std::promise<void>>();
    auto release = gate->get_future().share();
    auto entered = std::make_shared<std::promise<void>>();
    auto writing = entered->get_future();
    ASSERT_EQ(
        initialize(
            true,
            [release, entered] {
                entered->set_value();
                return release.wait_for(std::chrono::seconds(5)) == std::future_status::ready ? 0 : -1;
            }
        ),
        0
    );
    EXPECT_TRUE(allocations.empty());
    ASSERT_EQ(run_begin(a, path.string()), 0);
    const size_t both_slots = allocations.size();
    EXPECT_EQ(rings_allocated, 2u);
    const int channels = l0_test_hal_open_channels();
    ASSERT_GT(channels, 0);
    uint64_t first, second, reused;
    ASSERT_EQ(configure(a, first), 0);
    ASSERT_EQ(run_close(a, true), 0);
    ASSERT_EQ(writing.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    ASSERT_TRUE(owner.can_admit());
    ASSERT_EQ(run_begin(b, path.string()), 0);
    ASSERT_EQ(configure(b, second), 0);
    EXPECT_NE(first, second);
    EXPECT_TRUE((first >> 32) == (second >> 32) || static_cast<uint32_t>(first) == static_cast<uint32_t>(second));
    EXPECT_EQ(allocations.size(), both_slots);
    EXPECT_EQ(l0_test_hal_open_channels(), channels);
    ASSERT_EQ(run_begin(c, path.string()), 0);
    EXPECT_EQ(configure(c, reused), SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
    EXPECT_FALSE(owner.flush(0, nullptr));
    ASSERT_EQ(run_close(b, true), 0);
    gate->set_value();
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
    EXPECT_EQ(l0_test_hal_open_channels(), 0);
}

TEST_F(L0RetainedOwner, WarmupBeforeAnyExecutionStopsBeforeReleasingRings) {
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

TEST_F(L0RetainedOwner, OrdinaryModeUsesOneSlotAndClosePublishesBeforeReturning) {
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

TEST_F(L0RetainedOwner, DefaultRingAllocationFailureLeavesOrdinaryWorkerReadyToRetry) {
    ASSERT_EQ(initialize(false), 0);
    fail_at_ring = 1;
    EXPECT_EQ(run_begin(a, path.string()), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_TRUE(allocations.empty());
    EXPECT_EQ(l0_test_hal_open_channels(), 0);
    EXPECT_FALSE(std::filesystem::exists(path / ("execution_" + std::to_string(a)) / "core_swimlane"));

    ASSERT_EQ(run_begin(b, path.string()), 0);
    uint64_t ring;
    ASSERT_EQ(configure(b, ring), 0);
    ASSERT_EQ(run_close(b, true), 0);
    EXPECT_EQ(raw(b), std::string(16, static_cast<char>(b)));
}

TEST_F(L0RetainedOwner, FailureReservingTheRingPairRollsBackBeforeOpeningAnyChannel) {
    fail_at_ring = 2;
    ASSERT_EQ(
        initialize(
            true,
            [] {
                return 0;
            }
        ),
        0
    );
    EXPECT_NE(run_begin(a, path.string()), 0);
    EXPECT_FALSE(owner.poisoned());
    EXPECT_TRUE(allocations.empty());
    EXPECT_EQ(l0_test_hal_open_channels(), 0);
    EXPECT_EQ(run_begin(b, path.string()), 0);
    EXPECT_TRUE(withdraw(b));
    EXPECT_EQ(owner.finish(), 0);
}

TEST_F(L0RetainedOwner, SerialRetainedRunsAlternateAndWithdrawLeavesThePreviousBaseLive) {
    ASSERT_EQ(
        initialize(
            true,
            [] {
                return 0;
            }
        ),
        0
    );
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

TEST_F(L0RetainedOwner, LastRunOverwrittenDuringCopyCannotPublishCompleteData) {
    ASSERT_EQ(
        initialize(
            true,
            [] {
                return 0;
            }
        ),
        0
    );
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

TEST_F(L0RetainedOwner, RejectedLiveWindowKeepsObservedCursorsInCaptureMetadata) {
    ASSERT_EQ(
        initialize(
            true,
            [] {
                return 0;
            }
        ),
        0
    );
    ASSERT_EQ(run_begin(a, path.string()), 0);
    uint64_t ring;
    ASSERT_EQ(configure(a, ring, true), 0);
    ASSERT_EQ(run_close(a, true), 0);
    EXPECT_NE(owner.finish(), 0);
    EXPECT_FALSE(owner.poisoned());
    const auto saved = capture(a);
    EXPECT_NE(
        saved.metadata.find("\"terminal_status\": " + std::to_string(L0_DFX_STATUS_UNTRUSTWORTHY)), std::string::npos
    );
    EXPECT_NE(saved.metadata.find("\"initial_samp_wrt_after\": 104"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"end_samp_wrt_before\": 116"), std::string::npos);
    EXPECT_NE(saved.metadata.find("\"raw_transport_complete\": false"), std::string::npos);
    EXPECT_EQ(saved.payload_size, 0u);
}

TEST(L0RingPairs, EveryPairCanSwitchOneRegisterWordAtAWindowBoundary) {
    constexpr uintptr_t window = UINT64_C(1) << 32;
    for (const int cores : {1, 2, 108}) {
        for (const uint32_t mib : {1u, 32u, 128u, 1024u, 2048u, 4095u}) {
            const L0RingSize size{mib};
            const L0RingPairLayout layout(size, cores);
            for (const uintptr_t base : {window - size.capacity(), window - 512, window + 512}) {
                L0RingPairLayout::Banks rings;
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

TEST_F(L0RetainedOwner, MissingEndQuarantinesRingsUntilReset) {
    ASSERT_EQ(
        initialize(
            true,
            [] {
                return 0;
            }
        ),
        0
    );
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

TEST_F(L0RetainedOwner, FailedSessionStopQuarantinesBothRingsAndChannelHandles) {
    ASSERT_EQ(
        initialize(
            true,
            [] {
                return 0;
            }
        ),
        0
    );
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
    EXPECT_GT(l0_test_hal_open_channels(), 0);
}

class L0SessionMode : public L0RetainedOwner,
                      public testing::WithParamInterface<bool> {};

TEST_P(L0SessionMode, DeviceAllocationErrorReturnsOriginalStatusAndBlocksNewRuns) {
    ASSERT_EQ(
        initialize(
            GetParam(),
            [] {
                return 0;
            }
        ),
        0
    );
    fail_at_ring = GetParam() ? 2 : 1;
    allocation_error = 507899;
    EXPECT_EQ(run_begin(a, path.string()), allocation_error);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_EQ(run_begin(b, path.string()), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(l0_test_hal_open_channels(), 0);
}

TEST_P(L0SessionMode, StoppedProducerWithUnwritableOutputAllowsNextCapture) {
    const bool retained = GetParam();
    ASSERT_EQ(
        initialize(
            retained,
            [] {
                return 0;
            }
        ),
        0
    );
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

TEST_P(L0SessionMode, FirstCaptureLatchesLengthAndLaterZeroInheritsIt) {
    const bool retained = GetParam();
    ASSERT_EQ(
        initialize(
            retained,
            [] {
                return 0;
            }
        ),
        0
    );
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

INSTANTIATE_TEST_SUITE_P(OrdinaryAndRetained, L0SessionMode, testing::Bool());

TEST_F(L0RetainedOwner, FaultStopJoinsWriterAndPreservesSessionUntilReset) {
    auto entered = std::make_shared<std::promise<void>>();
    auto writing = entered->get_future();
    std::promise<void> resume;
    auto gate = resume.get_future().share();
    ASSERT_EQ(
        initialize(
            true,
            [entered, gate] {
                entered->set_value();
                return gate.wait_for(std::chrono::seconds(5)) == std::future_status::ready ? 0 : -1;
            }
        ),
        0
    );
    expected_ring = {1};
    ASSERT_EQ(run_begin(a, path.string(), 1), 0);
    const auto live = allocations;
    const int channels = l0_test_hal_open_channels();
    uint64_t ring;
    ASSERT_EQ(configure(a, ring), 0);
    ASSERT_EQ(run_close(a, true), 0);
    ASSERT_EQ(writing.wait_for(std::chrono::seconds(1)), std::future_status::ready);

    owner.request_stop_for_device_failure();
    auto stopped = std::async(std::launch::async, [this] {
        owner.stop_for_device_failure();
    });
    EXPECT_EQ(stopped.wait_for(std::chrono::milliseconds(30)), std::future_status::timeout);
    resume.set_value();
    stopped.get();
    owner.stop_for_device_failure();
    EXPECT_EQ(notifications.load(), 1);
    EXPECT_NE(owner.finish(), 0);
    EXPECT_TRUE(owner.poisoned());
    EXPECT_FALSE(owner.can_admit());
    EXPECT_NE(owner.validate_ring_size(2), 0);
    EXPECT_EQ(allocations, live);
    EXPECT_EQ(l0_test_hal_open_channels(), channels);
    EXPECT_EQ(stops, 0);

    l0_test_hal_reset();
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

TEST_F(L0RetainedOwner, FailedWriterBindQuarantinesAllGMAndWakesFlush) {
    ASSERT_EQ(
        initialize(
            true,
            [] {
                return -70;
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
    EXPECT_GT(l0_test_hal_open_channels(), 0);
    EXPECT_EQ(notifications.load(), 1);
    owner.stop_for_device_failure();
    owner.abandon_after_device_reset();
    EXPECT_FALSE(owner.poisoned());
}
}  // namespace
