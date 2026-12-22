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

#include "support/scheduler_retirement_fixture.h"

#include <chrono>
#include <stdexcept>
#include <thread>

using namespace retirement_test;

// The Linux simulator calls sched_yield from SPIN_WAIT_HINT. Only the
// thread that arms a probe observes its next poll.
#ifdef __linux__
namespace {
thread_local std::promise<void> *poll_event = nullptr;
}  // namespace

void retirement_test::observe_next_poll(std::promise<void> &event) { poll_event = &event; }

extern "C" int __real_sched_yield();
extern "C" int __wrap_sched_yield() {
    if (poll_event) {
        auto *event = poll_event;
        poll_event = nullptr;
        event->set_value();
    }
    return __real_sched_yield();
}
#endif

uint32_t platform_get_physical_cores_count() { return static_cast<uint32_t>(probes.size()); }
uint64_t platform_aicore_exit_deadline() { return ++deadlines; }
uint64_t read_reg(uint64_t, RegId) { return AICORE_IDLE_VALUE; }
volatile uint32_t *get_reg_ptr(uint64_t address, RegId reg) {
    if (exit_probe && reg == RegId::DATA_MAIN_BASE && address == 2) {
        if (exit_probe->pause_doorbell) {
            exit_probe->doorbell_entered.set_value();
            EXPECT_EQ(
                exit_probe->resume_doorbell.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready
            );
        }
        return reinterpret_cast<volatile uint32_t *>(&exit_probe->data_main);
    }
    if (reg == RegId::DATA_MAIN_BASE) return reinterpret_cast<volatile uint32_t *>(&data_main);
    return &probes.at(address - 1).condition;
}

void platform_init_aicore_regs(uint64_t address) {
    ++probes.at(address - 1).opened;
    std::unique_lock<std::mutex> lock(init_mutex);
    if (pause_open && address == probes.size()) {
        open_paused = true;
        init_cv.notify_all();
        init_cv.wait(lock, [] {
            return resume_open;
        });
    }
}

int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t, bool *released, AicoreExitReadiness readiness
) {
    ++batches;
    if (peer_dispatch_exits.valid()) {
        EXPECT_EQ(peer_dispatch_exits.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    }
    // Mirror one platform sweep. The test controls when the ACK deadline expires.
    std::vector<uint8_t> sent(count);
    bool all_ready = true;

    for (size_t i = 0; i < count; ++i) {
        const auto core = targets[i].reg_addr - 1;
        EXPECT_LT(core, probes.size());
        if (core >= probes.size()) continue;
        EXPECT_EQ(probes.at(core).opened.load(), 1);
        EXPECT_NE(targets[i].teardown, nullptr);
        check_exit_target(targets[i], readiness, probes.at(core));
        sent[i] = !readiness.ready || readiness.ready(readiness.context, i);
        if (!sent[i]) {
            all_ready = false;
            continue;
        }
        if (core == 0) data_main = AICORE_EXIT_SIGNAL;
        ++probes.at(core).retired;
        if (exit_probe && core == 1) exit_probe->data_main = AICORE_EXIT_SIGNAL;
    }
    bool timed_out = false;
    for (size_t i = 0; i < count; ++i) {
        const auto core = targets[i].reg_addr - 1;
        if (core >= probes.size()) continue;
        bool success = sent[i] && !(silent_first_core && core == 0) && static_cast<int>(core) != silent_core_id;
        if (exit_probe && core == 1) {
            exit_probe->first_sweep.set_value();
            EXPECT_EQ(exit_probe->resume_ack.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready);
            exit_probe->ack = sent[i] && exit_probe->data_main == AICORE_EXIT_SIGNAL;
            success = exit_probe->ack;
        }
        if (released != nullptr) released[i] = success;
        if (success && targets[i].teardown != nullptr) {
            if (targets[i].exit_ack != nullptr)
                __atomic_store_n(targets[i].exit_ack, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
            __atomic_store_n(&targets[i].teardown->post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELEASE);
        }
        timed_out |= !success;
    }
    if (on_retire_batch) on_retire_batch(targets, count, released, readiness.wave_close && all_ready);
    return timed_out ? -1 : 0;
}

namespace retirement_test {
void expect_register_bounds(uint64_t cores) {
    EXPECT_EQ(platform_get_physical_cores_count(), cores);
    EXPECT_NE(get_reg_ptr(cores, RegId::COND), nullptr);
    EXPECT_NO_THROW(platform_init_aicore_regs(cores));
    EXPECT_THROW(get_reg_ptr(cores + 1, RegId::COND), std::out_of_range);
    EXPECT_THROW(platform_init_aicore_regs(cores + 1), std::out_of_range);
}
}  // namespace retirement_test

TEST_F(SchedulerRetirement, RegisterBoundsFollowActiveCores) { expect_register_bounds(kCores); }

TEST_F(SchedulerRetirement, RequestBeforeHandshakeIsServicedByPublisher) {
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    handshake();
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, RequestAfterHandshakeUsesOneBatchAndDeadline) {
    handshake();
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
}

TEST_F(SchedulerRetirement, RequestAfterHandshakeWaitsForInitialization) {
    SchedulerContextTestPeer::clear_ownership(*context);
    context->handshake_partition(runtime.get(), 0, 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(probes.at(i).opened.load(), 1);
        EXPECT_EQ(probes.at(i).retired.load(), 0);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    }
    EXPECT_EQ(context->post_handshake_init(runtime.get()), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, AssignmentFailurePublishesOpenedWindows) {
    SchedulerContextTestPeer::clear_ownership(*context);
    context->handshake_partition(runtime.get(), 0, 1);
    SchedulerContextTestPeer::force_assignment_failure(*context);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(context->post_handshake_init(runtime.get()), -1);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, EmergencyBeforeHandshakeIsServicedByPublisher) {
    emergency();
    EXPECT_EQ(batches.load(), 0);
    handshake();
    expect_once();
    emergency();
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, RequestWhileWindowsOpenBeforeStatePublicationIsRetained) {
    pause_open = true;
    std::thread publisher([&] {
        handshake();
    });
    bool reached;
    {
        std::unique_lock<std::mutex> lock(init_mutex);
        reached = init_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return open_paused;
        });
    }
    EXPECT_TRUE(reached);
    if (reached) {
        EXPECT_EQ(request_all(), 0);
        EXPECT_EQ(batches.load(), 0);
    }
    {
        std::scoped_lock lock(init_mutex);
        resume_open = true;
    }
    init_cv.notify_all();
    publisher.join();
    expect_once();
}

TEST_F(SchedulerRetirement, OverlappingSetsAndDuplicateIdsRetireOnlyOnce) {
    handshake();
    const int32_t subset[] = {-1, 0, 3, 0, kCores};
    EXPECT_EQ(SchedulerContextTestPeer::request(*context, runtime.get(), subset, 5), 0);
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 2);
}

TEST_F(SchedulerRetirement, NormalAndEmergencyRetireReadyCoresOnce) {
    handshake();
    std::thread normal([&] {
        context->shutdown(0, runtime.get());
    });
    std::thread fatal([&] {
        emergency();
    });
    context->shutdown(1, runtime.get());
    normal.join();
    fatal.join();
    expect_once();
}

TEST_F(SchedulerRetirement, PublicationAndEmergencyCanRace) {
    std::thread publisher([&] {
        handshake();
    });
    std::thread fatal([&] {
        emergency();
    });
    publisher.join();
    fatal.join();
    expect_once();
}

TEST_F(SchedulerRetirement, PartialTimeoutDoesNotReleaseSilentCoreOrRetryClaim) {
    handshake();
    silent_first_core = true;
    EXPECT_EQ(request_all(), -1);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, EarlyRequestPreservesPartialTimeout) {
    silent_first_core = true;
    EXPECT_EQ(request_all(), 0);
    handshake();
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, InvalidPhysicalCoreIsNotPublishedOrRetired) {
    runtime->get_workers()[0].physical_core_id = kCores;
    EXPECT_EQ(request_all(), 0);
    handshake();
    EXPECT_TRUE(SchedulerContextTestPeer::handshake_failed(*context));
    EXPECT_EQ(probes.at(0).retired.load(), 0);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0U);
    for (int i = 1; i < kCores; ++i)
        EXPECT_EQ(probes.at(i).retired.load(), 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(probes.at(0).retired.load(), 0);
}

TEST_F(SchedulerRetirement, UnmappedWindowIsNotOpenedOrPublished) {
    regs[0] = 0;
    EXPECT_EQ(request_all(), 0);
    handshake();
    EXPECT_TRUE(SchedulerContextTestPeer::handshake_failed(*context));
    EXPECT_EQ(probes.at(0).opened.load(), 0);
    EXPECT_EQ(probes.at(0).retired.load(), 0);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0U);
    for (int i = 1; i < kCores; ++i)
        EXPECT_EQ(probes.at(i).retired.load(), 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(probes.at(0).retired.load(), 0);
}

TEST_F(SchedulerRetirement, PublishedZeroAddressDoesNotRetireOrReleaseTarget) {
    handshake();
    // Fault injection after READY exercises the retirement boundary guard.
    SchedulerContextTestPeer::clear_register_address(*context, 3);
    silent_first_core = true;
    EXPECT_EQ(request_all(), -1);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(probes.at(i).retired.load(), i == 3 ? 0 : 1);
        EXPECT_EQ(
            runtime->get_teardown_gates()[i].post_close_release, i == 0 || i == 3 ? 0U : AICORE_POST_CLOSE_RELEASE
        );
    }
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, EmptyValidatedBatchDoesNotAllocateDeadline) {
    handshake();
    for (int i = 0; i < kCores; ++i)
        SchedulerContextTestPeer::clear_register_address(*context, i);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(deadlines.load(), 0);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(probes.at(i).retired.load(), 0);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    }
}

TEST_F(SchedulerRetirement, NewGenerationClearsPendingRequestsAndReturnGates) {
    EXPECT_EQ(request_all(), 0);
    for (int i = 0; i < kCores; ++i)
        runtime->get_teardown_gates()[i].post_close_release = AICORE_POST_CLOSE_RELEASE;
    ASSERT_EQ(initialize(), 0);
    handshake();
    EXPECT_EQ(batches.load(), 0);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, InitializationClearsRequestAndReleaseForEveryCore) {
    for (int i = 0; i < kCores; ++i) {
        auto &control = runtime->get_teardown_gates()[i];
        control.post_close_release = AICORE_POST_CLOSE_RELEASE;
        control.exit_request = 9;
    }
    ASSERT_EQ(initialize(), 0);
    for (int i = 0; i < kCores; ++i) {
        const auto &control = runtime->get_teardown_gates()[i];
        EXPECT_EQ(control.post_close_release, 0u);
        EXPECT_EQ(control.exit_request, 0u);
    }
}

TEST_F(SchedulerRetirement, OnlyReportedWorkersCanBeClaimed) {
    ASSERT_EQ(initialize(), 0);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(runtime->get_teardown_gates()[i].exit_request, 0U);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    }
    SchedulerContextTestPeer::assign(*context);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    handshake();
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(runtime->get_workers()[i].aicore_done, 0U);
    }
}
TEST_F(SchedulerRetirement, RetiresAfterOwnershipPublication) {
    handshake();
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, ReportsAreInvalidatedOnlyAfterTheirOwnExitAcknowledgement) {
    handshake();
    for (int i = 0; i < kCores; ++i) {
        runtime->get_workers()[i].aicpu_ready = 2;
    }
    silent_first_core = true;
    EXPECT_NE(request_all(), 0);
    for (int i = 0; i < kCores; ++i) {
        const auto &report = runtime->get_workers()[i];
        EXPECT_EQ(report.aicore_done, i == 0 ? 1u : 0u);
        EXPECT_EQ(report.aicpu_ready, i == 0 ? 2u : 0u);
        EXPECT_EQ(aicore_report_accepted(&report), i == 0);
    }
    const int previous_batches = batches.load();
    emergency();
    EXPECT_EQ(batches.load(), previous_batches);
    EXPECT_EQ(runtime->get_workers()[0].aicore_done, 1u);
}

TEST_F(SchedulerRetirement, MissingReportDoesNotTurnAcceptedRetirementIntoExitProof) {
#ifdef __linux__
    SchedulerContextTestPeer::clear_ownership(*context);
    auto &last = runtime->get_workers()[kCores - 1];
    last.aicore_done = 0;
    context->handshake_partition(runtime.get(), 0, 2);
    for (int i = 0; i < kCores / 2; ++i) {
        ASSERT_EQ(probes.at(i).opened.load(), 1);
    }

    std::promise<void> polling;
    auto entered = polling.get_future();
    std::thread publisher([&] {
        observe_next_poll(polling);
        context->handshake_partition(runtime.get(), 1, 2);
    });
    EXPECT_EQ(entered.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(request_all(), 0);
    // READY is published only after the handshake join. The request is
    // pending even for the already-open first slice.
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(deadlines.load(), 0);
    EXPECT_EQ(probes.back().opened.load(), 0);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(probes.at(i).retired.load(), 0);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    }

    __atomic_store_n(&last.aicore_done, 1u, __ATOMIC_RELEASE);
    publisher.join();
    ASSERT_EQ(context->post_handshake_init(runtime.get()), 0);
    expect_once();
#else
    GTEST_SKIP() << "Requires GNU ld sched_yield wrapping on Linux";
#endif
}
