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
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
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

#include "calendar_test_arguments.h"

namespace {
alignas(64) std::array<uint8_t, SIM_REG_TOTAL_SIZE> registers{};
alignas(64) std::array<uint8_t, PLATFORM_SSBUF_SIZE> ssbuf{};
unsigned ssbuf_lookups = 0;

template <typename Predicate>
bool wait_until(Predicate predicate, std::chrono::milliseconds budget) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

struct PollProbe {
    const volatile uint32_t *required_ack{nullptr};
    uint32_t expected_ack{0};
    std::mutex mutex;
    std::condition_variable changed;
    bool pause{false};
    unsigned visits{0};
    unsigned resumed{0};
    bool returned{false};
};

thread_local PollProbe *wait_poll_probe = nullptr;

std::thread start_probed_worker(PollProbe &probe, Runtime *runtime, int worker_id, CoreType type) {
    return std::thread([&probe, runtime, worker_id, type] {
        wait_poll_probe = &probe;
        aicore_execute(runtime, worker_id, type);
        wait_poll_probe = nullptr;
        std::lock_guard<std::mutex> lock(probe.mutex);
        probe.returned = true;
        probe.changed.notify_all();
    });
}

}  // namespace

void hbg_nonce_exit_poll() {
    auto *probe = wait_poll_probe;
    if (probe == nullptr) return;
    if (probe->required_ack != nullptr && __atomic_load_n(probe->required_ack, __ATOMIC_ACQUIRE) != probe->expected_ack)
        return;
    std::unique_lock<std::mutex> lock(probe->mutex);
    if (!probe->pause) return;
    const unsigned visit = ++probe->visits;
    probe->changed.notify_all();
    probe->changed.wait(lock, [&] {
        return !probe->pause || probe->resumed >= visit;
    });
}

namespace {

// The subprocess bounds withheld EXIT/request/release without leaking a spinner.
enum class ControlBase { VALID, ABSENT, MISALIGNED };

void check_exit(CoreType type, uint32_t old_cond, ControlBase base) {
    auto runtime = std::make_unique<Runtime>();
    simpler::percounter::PercounterControl control{};
    runtime->set_worker_count(1);
    auto &report = runtime->get_workers()[0];
    report.aicpu_ready = 2;
    report.task = 0x1234;
    report.work_start_cycle = 5;
    report.work_end_cycle = 7;
    report.retired_lifecycle = 0x12345679U;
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
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, control_address, reinterpret_cast<uint64_t>(&lifecycle),
        reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    PollProbe probe;
    probe.pause = true;
    auto worker = start_probed_worker(probe, runtime.get(), 0, type);
    if (!wait_until(
            [&] {
                return aicore_report_accepted(&report);
            },
            std::chrono::seconds(2)
        ))
        std::_Exit(10);
    if (__atomic_load_n(&report.retired_lifecycle, __ATOMIC_ACQUIRE) != 0U) std::_Exit(11);
    {
        std::unique_lock<std::mutex> lock(probe.mutex);
        if (!probe.changed.wait_for(lock, std::chrono::seconds(2), [&] {
                return probe.visits >= 1 || probe.returned;
            }))
            std::_Exit(12);
        if (probe.returned) std::_Exit(12);
        probe.pause = false;
        probe.changed.notify_all();
    }
    if (report.aicpu_ready != 0 || report.task != SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL ||
        report.work_start_cycle != 0 || report.work_end_cycle != 0 || report.core_type != type)
        std::_Exit(12);
    if (read_reg(address, RegId::COND) != old_cond) std::_Exit(13);

    // The production owners reset both words before READY or their first EXIT.
    std::memset(&gate, 0, sizeof(gate));
    wmb();
    const AicoreHandshakeExitTarget target{&report.retired_lifecycle, &gate};
    std::atomic<int32_t> result{-2};
    std::thread caller([&] {
        result.store(
            platform_retire_calendar_handshake_group(
                &target, 1, AICORE_LIFECYCLE_EXIT_BIT, platform_aicore_exit_deadline()
            ),
            std::memory_order_release
        );
    });
    if (result.load(std::memory_order_acquire) != -2 ||
        __atomic_load_n(&gate.post_close_release, __ATOMIC_ACQUIRE) != 0)
        std::_Exit(15);
    publish_aicore_lifecycle_word(&lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    {
        std::unique_lock<std::mutex> lock(probe.mutex);
        if (!probe.changed.wait_for(lock, std::chrono::seconds(5), [&] {
                return probe.returned;
            }))
            std::_Exit(16);
    }
    caller.join();
    worker.join();
    if (result.load() != 0 || read_reg(address, RegId::DATA_MAIN_BASE) != 0U ||
        gate.post_close_release != AICORE_LIFECYCLE_EXIT_BIT || read_reg(address, RegId::COND) != old_cond ||
        report.retired_lifecycle != AICORE_LIFECYCLE_EXIT_BIT)
        std::_Exit(17);
    std::_Exit(0);
}

void check_calendar_worker(int worker_id, CoreType type, bool assigned, bool exit_before_admission = false) {
    using namespace simpler::percounter;
    constexpr int clusters = 2;
    constexpr int workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarHeader header;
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
    TestKernelArguments arguments{};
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
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    // Exclusive global worker indices: AIC 0 and AIV 3 are the last assigned workers.
    runtime->dev.scheduler_bootstrap.calendar_worker_limits = (4U << 16) | 1U;
    const uint64_t address = reinterpret_cast<uint64_t>(registers.data());
    write_reg(address, RegId::COND, AICORE_EXIT_NONCE_0);
    std::thread worker([&] {
        aicore_execute(runtime.get(), worker_id, type);
    });
    if (!wait_until(
            [&] {
                return aicore_report_accepted(&runtime->get_workers()[worker_id]);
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
    auto &worker_report = runtime->get_workers()[worker_id];
    const AicoreHandshakeExitTarget target{&worker_report.retired_lifecycle, &gate};
    if (platform_retire_calendar_handshake_group(
            &target, 1, 2U | AICORE_LIFECYCLE_EXIT_BIT, platform_aicore_exit_deadline()
        ) != 0)
        std::_Exit(23);
    worker.join();
    const uint32_t expected_cond = exit_before_admission ? AICORE_EXIT_NONCE_0 : AICORE_IDLE_VALUE;
    if (gate.post_close_release != (2U | AICORE_LIFECYCLE_EXIT_BIT) ||
        read_reg(address, RegId::COND) != expected_cond ||
        worker_report.retired_lifecycle != (2U | AICORE_LIFECYCLE_EXIT_BIT))
        std::_Exit(24);
    const bool executed = assigned && !exit_before_admission;
    if (control.lane_error != 0 || arguments.args[0] != static_cast<uint64_t>(executed) ||
        (ssbuf_lookups > 0) != executed)
        std::_Exit(25);
    std::_Exit(0);
}

void check_calendar_handshake_exit(
    int worker_id, CoreType type, bool assigned, bool pre_start_retire, bool rejected_retire = false
) {
    using namespace simpler::percounter;
    constexpr int clusters = 32;
    constexpr int workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarHeader header;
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
    if (assigned) {
        calendar.lanes[worker_id].rows_offset = offsetof(Calendar, row);
        calendar.lanes[worker_id].row_count = 1;
        calendar.lanes[worker_id].business_end = 1;
    }
    calendar.row.dispatch_and_barriers = offsetof(Calendar, dispatch);
    calendar.row.block_count = 1;
    TestKernelArguments arguments{};
    auto kernel = +[](int64_t *args) {
        __atomic_fetch_add(args, INT64_C(1), __ATOMIC_RELEASE);
    };
    calendar.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    calendar.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    calendar.dispatch.extra_offset = offsetof(Calendar, extra);

    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(workers);
    alignas(32) uint32_t lifecycle = 0;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    if (!assigned) {
        runtime->dev.scheduler_bootstrap.calendar_worker_limits = 0;
    }
    const uint64_t address = reinterpret_cast<uint64_t>(registers.data());
    write_reg(address, RegId::COND, AICORE_EXIT_NONCE_0);
    auto &worker_report = runtime->get_workers()[worker_id];
    worker_report.physical_core_id = UINT32_MAX;
    worker_report.retired_lifecycle = 0xBEEF0001U;
    std::thread worker([&] {
        aicore_execute(runtime.get(), worker_id, type);
    });
    if (!wait_until(
            [&] {
                return aicore_report_accepted(&worker_report);
            },
            std::chrono::seconds(2)
        ))
        std::_Exit(30);
    if (worker_report.aicore_done != static_cast<uint32_t>(worker_id + 1) || worker_report.physical_core_id != 0U ||
        worker_report.core_type != type || __atomic_load_n(&worker_report.retired_lifecycle, __ATOMIC_ACQUIRE) != 0U)
        std::_Exit(31);

    auto &gate = runtime->get_teardown_gates()[worker_id];
    constexpr uint32_t kExitSignal = 2U | AICORE_LIFECYCLE_EXIT_BIT;
    if (rejected_retire) {
        __atomic_store_n(&control.rejected_exit[worker_id], kExitSignal, __ATOMIC_RELEASE);
        publish_aicore_lifecycle_word(&lifecycle, kExitSignal);
        worker.join();
        if (__atomic_load_n(&control.rejected_exit[worker_id], __ATOMIC_ACQUIRE) != 0U) std::_Exit(32);
        if (worker_report.retired_lifecycle != 0U || aicore_report_accepted(&worker_report)) std::_Exit(33);
        std::_Exit(0);
    }
    if (pre_start_retire) {
        publish_aicore_lifecycle_word(&lifecycle, kExitSignal);
        const AicoreHandshakeExitTarget target{&worker_report.retired_lifecycle, &gate};
        if (platform_retire_calendar_handshake_group(&target, 1, kExitSignal, platform_aicore_exit_deadline()) != 0)
            std::_Exit(34);
        worker.join();
        if (gate.post_close_release != kExitSignal || read_reg(address, RegId::COND) != AICORE_EXIT_NONCE_0 ||
            worker_report.retired_lifecycle != kExitSignal || worker_report.aicore_done != 0U ||
            worker_report.aicpu_ready != 0U)
            std::_Exit(35);
        std::_Exit(0);
    }

    publish_aicore_lifecycle_word(&lifecycle, 2);
    if (!wait_until(
            [&] {
                return read_reg(address, RegId::COND) == AICORE_IDLE_VALUE;
            },
            std::chrono::seconds(2)
        ))
        std::_Exit(36);
    if (assigned && !wait_until(
                        [&] {
                            return __atomic_load_n(&arguments.args[0], __ATOMIC_ACQUIRE) == 1;
                        },
                        std::chrono::seconds(2)
                    ))
        std::_Exit(37);

    const AicoreHandshakeExitTarget target{&worker_report.retired_lifecycle, &gate};
    if (platform_retire_calendar_handshake_group(&target, 1, kExitSignal, platform_aicore_exit_deadline()) != 0)
        std::_Exit(38);
    worker.join();
    if (gate.post_close_release != kExitSignal || read_reg(address, RegId::COND) != AICORE_IDLE_VALUE ||
        worker_report.retired_lifecycle != kExitSignal || worker_report.aicore_done != 0U ||
        worker_report.aicpu_ready != 0U ||
        (__atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE) & AICORE_LIFECYCLE_EXIT_BIT) != 0U)
        std::_Exit(39);
    std::_Exit(0);
}

void check_replay_and_release_wait(int worker_id, CoreType type, bool pre_start_retire) {
    using namespace simpler::percounter;
    constexpr int clusters = 2;
    constexpr int workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarHeader header;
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
    calendar.lanes[worker_id].rows_offset = offsetof(Calendar, row);
    calendar.lanes[worker_id].row_count = 1;
    calendar.lanes[worker_id].business_end = 1;
    calendar.row.dispatch_and_barriers = offsetof(Calendar, dispatch);
    calendar.row.block_count = 1;
    TestKernelArguments arguments{};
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
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    const uint64_t address = reinterpret_cast<uint64_t>(registers.data());
    constexpr uint32_t kExitSignal = 2U | AICORE_LIFECYCLE_EXIT_BIT;
    auto &worker_report = runtime->get_workers()[worker_id];
    auto &gate = runtime->get_teardown_gates()[worker_id];
    worker_report.retired_lifecycle = kExitSignal;

    for (int round = 0; round < 2; ++round) {
        __atomic_store_n(&arguments.args[0], INT64_C(0), __ATOMIC_RELEASE);
        control.lane_error = 0;
        write_reg(address, RegId::COND, AICORE_EXIT_NONCE_0);
        std::memset(&gate, 0, sizeof(gate));
        __atomic_store_n(&lifecycle, 1U, __ATOMIC_RELEASE);
        if (round > 0 && aicore_retired_report_needs_invalidation(&worker_report))
            aicore_invalidate_retired_report(&worker_report);
        if (aicore_report_accepted(&worker_report)) std::_Exit(66 + round);

        PollProbe probe;
        probe.required_ack = &worker_report.retired_lifecycle;
        probe.expected_ack = kExitSignal;
        auto worker = start_probed_worker(probe, runtime.get(), worker_id, type);
        if (!wait_until(
                [&] {
                    return aicore_report_accepted(&worker_report);
                },
                std::chrono::seconds(2)
            ))
            std::_Exit(40 + round);
        if (__atomic_load_n(&worker_report.retired_lifecycle, __ATOMIC_ACQUIRE) != 0U) std::_Exit(42 + round);
        if (__atomic_load_n(&worker_report.work_start_cycle, __ATOMIC_ACQUIRE) != 0U ||
            __atomic_load_n(&worker_report.work_end_cycle, __ATOMIC_ACQUIRE) != 0U)
            std::_Exit(44 + round);

        {
            std::lock_guard<std::mutex> lock(probe.mutex);
            probe.pause = true;
        }
        if (!pre_start_retire) {
            publish_aicore_lifecycle_word(&lifecycle, 2);
            if (!wait_until(
                    [&] {
                        return read_reg(address, RegId::COND) == AICORE_IDLE_VALUE;
                    },
                    std::chrono::seconds(2)
                ))
                std::_Exit(46 + round);
            if (!wait_until(
                    [&] {
                        return __atomic_load_n(&arguments.args[0], __ATOMIC_ACQUIRE) == 1;
                    },
                    std::chrono::seconds(2)
                ))
                std::_Exit(48 + round);
        } else {
            publish_aicore_lifecycle_word(&lifecycle, kExitSignal);
        }

        std::unique_lock<std::mutex> lock(probe.mutex);
        auto await_release_poll = [&](unsigned visit) {
            if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                    return probe.visits >= visit || probe.returned;
                }))
                std::_Exit(50 + round);
            if (probe.returned || probe.visits != visit) std::_Exit(52 + round);
            if (__atomic_load_n(&worker_report.retired_lifecycle, __ATOMIC_ACQUIRE) != kExitSignal)
                std::_Exit(54 + round);
        };
        // Core published ACK and is actively waiting at post_close_release.
        await_release_poll(1);
        if (__atomic_load_n(&gate.post_close_release, __ATOMIC_ACQUIRE) != 0U) std::_Exit(56 + round);
        if (__atomic_load_n(&worker_report.aicore_done, __ATOMIC_ACQUIRE) != 0U ||
            __atomic_load_n(&worker_report.aicpu_ready, __ATOMIC_ACQUIRE) != 0U)
            std::_Exit(57 + round);
        if (!pre_start_retire && worker_report.work_end_cycle < worker_report.work_start_cycle) std::_Exit(58 + round);
        if (!pre_start_retire && worker_report.work_start_cycle == 0U) std::_Exit(58 + round);

        // Wrong release values (both stale prior generation and even values) must not release the core.
        __atomic_store_n(&gate.post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELEASE);
        probe.resumed = 1;
        probe.changed.notify_all();
        await_release_poll(2);

        __atomic_store_n(&gate.post_close_release, 2U, __ATOMIC_RELEASE);
        probe.resumed = 2;
        probe.changed.notify_all();
        await_release_poll(3);

        __atomic_store_n(&gate.post_close_release, 0U, __ATOMIC_RELEASE);
        const AicoreHandshakeExitTarget target{&worker_report.retired_lifecycle, &gate};
        if (platform_retire_calendar_handshake_group(&target, 1, kExitSignal, platform_aicore_exit_deadline()) != 0)
            std::_Exit(60 + round);
        if (__atomic_load_n(&gate.post_close_release, __ATOMIC_ACQUIRE) != kExitSignal || probe.returned)
            std::_Exit(62 + round);
        probe.pause = false;
        probe.changed.notify_all();
        if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                return probe.returned;
            }))
            std::_Exit(64 + round);
        lock.unlock();
        worker.join();
    }
    std::_Exit(0);
}

void check_calendar_oneshot_exit(int worker_id, CoreType type, bool assigned) {
    using namespace simpler::percounter;
    constexpr int clusters = 32;
    constexpr int workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarHeader header;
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
    if (assigned) {
        calendar.lanes[worker_id].rows_offset = offsetof(Calendar, row);
        calendar.lanes[worker_id].row_count = 1;
        calendar.lanes[worker_id].business_end = 1;
    }
    calendar.row.dispatch_and_barriers = offsetof(Calendar, dispatch);
    calendar.row.block_count = 1;
    TestKernelArguments arguments{};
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
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    if (!assigned) runtime->dev.scheduler_bootstrap.calendar_worker_limits = 0;

    const uint64_t address = reinterpret_cast<uint64_t>(registers.data());
    auto &worker_report = runtime->get_workers()[worker_id];
    auto &gate = runtime->get_teardown_gates()[worker_id];
    constexpr uint32_t kStartWord = 2U;
    for (int replay = 0; replay < 2; ++replay) {
        const uint32_t start = kStartWord + static_cast<uint32_t>(replay * 2);
        const uint32_t expected_exit = start | AICORE_LIFECYCLE_EXIT_BIT;
        std::memset(&gate, 0, sizeof(gate));
        // Pre-seed an older matching ACK on entry so stale clearance is exercised even on replay.
        worker_report.retired_lifecycle = expected_exit;
        write_reg(address, RegId::COND, AICORE_EXIT_NONCE_0);
        PollProbe probe;
        probe.required_ack = &worker_report.retired_lifecycle;
        probe.expected_ack = expected_exit;
        probe.pause = true;
        auto worker = start_probed_worker(probe, runtime.get(), worker_id, type);
        if (!wait_until(
                [&] {
                    return aicore_report_accepted(&worker_report);
                },
                std::chrono::seconds(2)
            ))
            std::_Exit(40);
        if (__atomic_load_n(&worker_report.retired_lifecycle, __ATOMIC_ACQUIRE) != 0U) std::_Exit(41);
        // Never write EXIT to `lifecycle` — verify core self-retires directly from START.
        publish_aicore_lifecycle_word(&lifecycle, start);
        if (!wait_until(
                [&] {
                    return __atomic_load_n(&worker_report.retired_lifecycle, __ATOMIC_ACQUIRE) == expected_exit;
                },
                std::chrono::seconds(2)
            ))
            std::_Exit(42);
        {
            std::unique_lock<std::mutex> lock(probe.mutex);
            if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                    return probe.visits >= 1 || probe.returned;
                }))
                std::_Exit(43);
            if (probe.returned || probe.visits < 1 || gate.post_close_release != 0U) std::_Exit(43);
            probe.pause = false;
            probe.changed.notify_all();
        }
        const AicoreHandshakeExitTarget target{&worker_report.retired_lifecycle, &gate};
        if (platform_retire_calendar_handshake_group(&target, 1, expected_exit, platform_aicore_exit_deadline()) != 0)
            std::_Exit(44);
        worker.join();
        if (gate.post_close_release != expected_exit || worker_report.retired_lifecycle != expected_exit ||
            worker_report.aicore_done != 0U || worker_report.aicpu_ready != 0U)
            std::_Exit(45);
        if ((__atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE) & AICORE_LIFECYCLE_EXIT_BIT) != 0U) std::_Exit(46);
        if (__atomic_load_n(&arguments.args[0], __ATOMIC_ACQUIRE) != static_cast<uint64_t>(assigned ? replay + 1 : 0))
            std::_Exit(47);
    }
    std::_Exit(0);
}

void check_monotonic_replay_without_gate_clear(int worker_id, CoreType type) {
    using namespace simpler::percounter;
    constexpr int clusters = 2;
    constexpr int workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarHeader header;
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
    calendar.lanes[worker_id].rows_offset = offsetof(Calendar, row);
    calendar.lanes[worker_id].row_count = 1;
    calendar.lanes[worker_id].business_end = 1;
    calendar.row.dispatch_and_barriers = offsetof(Calendar, dispatch);
    calendar.row.block_count = 1;
    TestKernelArguments arguments{};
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
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    const uint64_t address = reinterpret_cast<uint64_t>(registers.data());
    auto &worker_report = runtime->get_workers()[worker_id];
    auto &gate = runtime->get_teardown_gates()[worker_id];
    std::memset(&gate, 0, sizeof(gate));

    for (int round = 0; round < 2; ++round) {
        const uint32_t start_word = static_cast<uint32_t>(2 * (round + 1));
        const uint32_t exit_signal = start_word | AICORE_LIFECYCLE_EXIT_BIT;
        __atomic_store_n(&arguments.args[0], INT64_C(0), __ATOMIC_RELEASE);
        control.lane_error = 0;
        write_reg(address, RegId::COND, AICORE_EXIT_NONCE_0);

        PollProbe probe;
        probe.required_ack = &worker_report.retired_lifecycle;
        probe.expected_ack = exit_signal;
        probe.pause = true;
        auto worker = start_probed_worker(probe, runtime.get(), worker_id, type);
        if (!wait_until(
                [&] {
                    return aicore_report_accepted(&worker_report);
                },
                std::chrono::seconds(2)
            ))
            std::_Exit(70 + round);
        if (__atomic_load_n(&worker_report.retired_lifecycle, __ATOMIC_ACQUIRE) != 0U) std::_Exit(71 + round);

        // Exercise steady-state one-shot self-retire without writing EXIT or clearing `gate` on round 1.
        publish_aicore_lifecycle_word(&lifecycle, start_word);
        if (!wait_until(
                [&] {
                    return __atomic_load_n(&arguments.args[0], __ATOMIC_ACQUIRE) == 1;
                },
                std::chrono::seconds(2)
            ))
            std::_Exit(72 + round);

        std::unique_lock<std::mutex> lock(probe.mutex);
        if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                return probe.visits >= 1 || probe.returned;
            }))
            std::_Exit(74 + round);
        if (probe.returned) std::_Exit(76 + round);

        // Even with round 0's release generation still resident in post_close_release,
        // the worker must keep polling until the current round's exit_signal arrives.
        probe.resumed = 1;
        probe.changed.notify_all();
        if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                return probe.visits >= 2 || probe.returned;
            }))
            std::_Exit(78 + round);
        if (probe.returned) std::_Exit(80 + round);

        const AicoreHandshakeExitTarget target{&worker_report.retired_lifecycle, &gate};
        if (platform_retire_calendar_handshake_group(&target, 1, exit_signal, platform_aicore_exit_deadline()) != 0)
            std::_Exit(82 + round);
        if (__atomic_load_n(&gate.post_close_release, __ATOMIC_ACQUIRE) != exit_signal || probe.returned)
            std::_Exit(84 + round);
        probe.pause = false;
        probe.changed.notify_all();
        if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                return probe.returned;
            }))
            std::_Exit(86 + round);
        lock.unlock();
        worker.join();
        if (worker_report.aicore_done != 0U || worker_report.aicpu_ready != 0U ||
            (__atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE) & AICORE_LIFECYCLE_EXIT_BIT) != 0U)
            std::_Exit(88 + round);
    }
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

TEST(HbgNonceExitDeathTest, CalendarBeforeReadyWaitsForCurrentExit) {
    for (auto type : {CoreType::AIC, CoreType::AIV})
        for (auto old : {AICORE_EXIT_NONCE_0, AICORE_EXIT_NONCE_1})
            EXPECT_EXIT(check_exit(type, old, ControlBase::VALID), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, MissingOrMisalignedControlStillAcknowledgesCurrentExit) {
    for (auto base : {ControlBase::ABSENT, ControlBase::MISALIGNED})
        EXPECT_EXIT(check_exit(CoreType::AIC, AICORE_EXIT_NONCE_0, base), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, AcceptedAivSeeingExitSkipsItsKernelAndAcknowledgesHandshake) {
    EXPECT_EXIT(check_calendar_worker(3, CoreType::AIV, true, true), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, CalendarWorkerLimitsPreserveExecutionAndRetirement) {
    EXPECT_EXIT(check_calendar_worker(0, CoreType::AIC, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_worker(1, CoreType::AIC, false), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_worker(3, CoreType::AIV, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_worker(4, CoreType::AIV, false), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, CalendarHandshakeExitCoversStartPreStartRetireAndRejected) {
    EXPECT_EXIT(check_calendar_handshake_exit(0, CoreType::AIC, true, false), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_handshake_exit(35, CoreType::AIV, true, false), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_handshake_exit(1, CoreType::AIC, false, false), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_handshake_exit(0, CoreType::AIC, true, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_handshake_exit(75, CoreType::AIV, true, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_handshake_exit(0, CoreType::AIC, true, false, true), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, ReplayClearsMatchingAckAndWaitsForRelease) {
    EXPECT_EXIT(check_replay_and_release_wait(0, CoreType::AIC, false), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_replay_and_release_wait(3, CoreType::AIV, false), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_replay_and_release_wait(0, CoreType::AIC, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_replay_and_release_wait(3, CoreType::AIV, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_monotonic_replay_without_gate_clear(0, CoreType::AIC), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_monotonic_replay_without_gate_clear(3, CoreType::AIV), testing::ExitedWithCode(0), "");
}

TEST(HbgNonceExitDeathTest, OneShotSelfRetiresWithoutExitBroadcastAndClearsMarkers) {
    EXPECT_EXIT(check_calendar_oneshot_exit(0, CoreType::AIC, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_oneshot_exit(35, CoreType::AIV, true), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(check_calendar_oneshot_exit(1, CoreType::AIC, false), testing::ExitedWithCode(0), "");
}
