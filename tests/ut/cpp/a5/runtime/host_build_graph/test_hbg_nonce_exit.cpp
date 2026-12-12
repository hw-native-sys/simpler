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
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>

#include "aicore/aicore.h"
#include "aicore/aicore_profiling_state.h"
#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "common/memory_barrier.h"
#include "dispatch_payload.h"
#include "runtime.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/scheduler_types.h"
#include "scheduler/scheduler_graph.h"
#include "scheduler/wire_types.h"

void aicore_execute(Runtime *runtime, int block_idx, CoreType core_type);

namespace {
alignas(64) std::array<uint8_t, SIM_REG_TOTAL_SIZE> registers{};
alignas(64) std::array<uint8_t, PLATFORM_SSBUF_SIZE> ssbuf{};
unsigned ssbuf_lookups = 0;
uint64_t report_epoch = 0;

template <typename Predicate>
bool wait_until(Predicate predicate, std::chrono::milliseconds budget) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

// The subprocess bounds withheld EXIT/request/release without leaking a spinner.
enum class ControlBase { VALID, ABSENT, MISALIGNED };

void check_exit(uint64_t epoch, CoreType type, uint32_t old_cond, ControlBase base) {
    auto runtime = std::make_unique<Runtime>();
    simpler::percounter::PercounterControl control{};
    runtime->set_worker_count(1);
    report_epoch = epoch;
    registers.fill(0);
    const uint64_t address = reinterpret_cast<uint64_t>(registers.data());
    write_reg(address, RegId::COND, old_cond);
    auto &gate = runtime->get_teardown_gates()[0];
    gate.exit_request = AICORE_EXIT_NONCE_0;
    gate.post_close_release = AICORE_POST_CLOSE_RELEASE;
    uint64_t control_address = reinterpret_cast<uint64_t>(&control);
    if (base == ControlBase::ABSENT) control_address = 0;
    if (base == ControlBase::MISALIGNED) ++control_address;
    alignas(32) uint32_t lifecycle = UINT32_MAX;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_RUNTIME_MODE_CALENDAR, control_address, reinterpret_cast<uint64_t>(&lifecycle),
        reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    std::atomic<bool> returned{false};
    std::thread worker([&] {
        aicore_execute(runtime.get(), 0, type);
        returned.store(true, std::memory_order_release);
    });
    if (!wait_until(
            [&] {
                return aicore_report_accepted(&runtime->get_workers()[0], epoch);
            },
            std::chrono::seconds(2)
        ))
        std::_Exit(10);
    if (wait_until(
            [&] {
                return returned.load(std::memory_order_acquire);
            },
            std::chrono::milliseconds(20)
        ))
        std::_Exit(12);
    if (read_reg(address, RegId::COND) != old_cond) std::_Exit(13);

    // The production owners reset both words before READY or their first EXIT.
    std::memset(&gate, 0, sizeof(gate));
    wmb();
    const AicoreExitTarget target{address, &gate, false};
    std::atomic<int32_t> result{-2};
    std::thread caller([&] {
        result.store(
            platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline()), std::memory_order_release
        );
    });
    if (result.load(std::memory_order_acquire) != -2 || gate.post_close_release != 0) std::_Exit(15);
    publish_aicore_lifecycle_word(&lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    if (!wait_until(
            [&] {
                return returned.load(std::memory_order_acquire);
            },
            std::chrono::seconds(5)
        ))
        std::_Exit(16);
    caller.join();
    worker.join();
    if (result.load() != 0 || read_reg(address, RegId::DATA_MAIN_BASE) != 0U ||
        gate.post_close_release != AICORE_POST_CLOSE_RELEASE || read_reg(address, RegId::COND) != gate.exit_request)
        std::_Exit(17);
    std::_Exit(0);
}

void check_calendar_worker(int worker_id, CoreType type, bool assigned, bool exit_before_admission = false) {
    using namespace simpler::percounter;
    constexpr int clusters = 2;
    constexpr int workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarRangeHeader header;
        CalendarLane lanes[workers];
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    };
    struct Image {
        PercounterControl control;
        pto2::resident::AsyncGroupData groups[workers];
        Calendar calendar;
    } image{};
    auto &control = image.control;
    control.cluster_count = clusters;
    control.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    control.async_groups_offset = offsetof(Image, groups);
    control.calendar_offset = offsetof(Image, calendar);
    control.image_bytes = sizeof(image);
    auto &calendar = image.calendar;
    calendar.header.worker_count = workers;
    calendar.header.lanes_offset = offsetof(Calendar, lanes);
    calendar.header.source_bytes = sizeof(Calendar);
    calendar.header.execution_bytes = sizeof(Calendar);
    // Workers 0 (AIC) and 3 (AIV) each execute a single row.
    for (int lane : {0, 3}) {
        calendar.lanes[lane].rows_offset = offsetof(Calendar, row);
        calendar.lanes[lane].row_count = 1;
        calendar.lanes[lane].business_end = 1;
    }
    calendar.row.dispatch_and_barriers = offsetof(Calendar, dispatch);
    calendar.row.block_count = 1;
    DispatchPayload arguments{};
    auto kernel = +[](int64_t *args) {
        __atomic_fetch_add(args, INT64_C(1), __ATOMIC_RELEASE);
    };
    calendar.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    calendar.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    calendar.dispatch.extra_offset = offsetof(Calendar, extra);

    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(workers);
    alignas(32) uint32_t lifecycle = 1;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&control), reinterpret_cast<uint64_t>(&lifecycle),
        reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    // Exclusive global worker indices: AIC 0 and AIV 3 are the last assigned workers.
    runtime->dev.scheduler_bootstrap.calendar_worker_limits = (4U << 16) | 1U;
    const uint64_t address = reinterpret_cast<uint64_t>(registers.data());
    write_reg(address, RegId::COND, AICORE_EXIT_NONCE_0);
    report_epoch = 42;
    std::thread worker([&] {
        aicore_execute(runtime.get(), worker_id, type);
    });
    if (!wait_until(
            [&] {
                return aicore_report_accepted(&runtime->get_workers()[worker_id], report_epoch);
            },
            std::chrono::seconds(2)
        ))
        std::_Exit(20);
    if (!exit_before_admission) {
        publish_aicore_lifecycle_word(&lifecycle, 2);
        if (!wait_until(
                [&] {
                    return read_reg(address, RegId::COND) == AICORE_IDLE_VALUE;
                },
                std::chrono::seconds(2)
            ))
            std::_Exit(21);
        if (assigned && !wait_until(
                            [&] {
                                return __atomic_load_n(&arguments.args[0], __ATOMIC_ACQUIRE) == 1;
                            },
                            std::chrono::seconds(2)
                        ))
            std::_Exit(22);
    }
    publish_aicore_lifecycle_word(&lifecycle, 2 | AICORE_LIFECYCLE_EXIT_BIT);
    auto &gate = runtime->get_teardown_gates()[worker_id];
    const AicoreExitTarget target{address, &gate, false};
    if (platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline()) != 0) std::_Exit(23);
    worker.join();
    if (gate.post_close_release != AICORE_POST_CLOSE_RELEASE || read_reg(address, RegId::COND) != gate.exit_request)
        std::_Exit(24);
    const bool executed = assigned && !exit_before_admission;
    if (control.lane_error != 0 || arguments.args[0] != static_cast<uint64_t>(executed) ||
        (ssbuf_lookups > 0) != executed)
        std::_Exit(25);
    std::_Exit(0);
}
}  // namespace

Runtime::Runtime() :
    dev{} {
    dev.shared_state_addr = reinterpret_cast<uint64_t>(&host_shared_state_);
    std::memset(get_workers(), 0, sizeof(Handshake) * RUNTIME_MAX_WORKER);
    std::memset(get_teardown_gates(), 0, sizeof(AicoreTeardownControl) * RUNTIME_MAX_WORKER);
    dev.scheduler_bootstrap = {};
}

volatile uint8_t *sim_get_reg_base() { return registers.data(); }
uint32_t sim_get_physical_core_id() { return 0; }
uint64_t platform_ssbuf_hardware_base_address() {
    ++ssbuf_lookups;
    return reinterpret_cast<uint64_t>(ssbuf.data());
}
uint32_t get_aicore_profiling_flag() { return 0; }
ChipSwimlaneActiveHead *get_chip_swimlane_aicore_head() { return nullptr; }
PmuAicoreRing *get_aicore_pmu_ring() { return nullptr; }
uint64_t get_aicore_pmu_reg_base() { return 0; }
uint64_t get_aicore_report_epoch() { return report_epoch; }

TEST(HbgNonceExitDeathTest, CalendarBeforeReadyWaitsForCurrentExit) {
    for (auto epoch : {0ULL, 42ULL})
        for (auto type : {CoreType::AIC, CoreType::AIV})
            for (auto old : {AICORE_EXIT_NONCE_0, AICORE_EXIT_NONCE_1})
                EXPECT_EXIT(check_exit(epoch, type, old, ControlBase::VALID), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, MissingOrMisalignedControlStillAcknowledgesCurrentExit) {
    for (auto base : {ControlBase::ABSENT, ControlBase::MISALIGNED})
        EXPECT_EXIT(check_exit(42, CoreType::AIC, AICORE_EXIT_NONCE_0, base), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, AcceptedAivSeeingExitSkipsItsKernelAndAcknowledgesCond) {
    EXPECT_EXIT(check_calendar_worker(3, CoreType::AIV, true, true), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, CalendarWorkerLimitsPreserveExecutionAndRetirement) {
    EXPECT_EXIT(check_calendar_worker(0, CoreType::AIC, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_worker(1, CoreType::AIC, false), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_worker(3, CoreType::AIV, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_worker(4, CoreType::AIV, false), testing::ExitedWithCode(0), "");
}
