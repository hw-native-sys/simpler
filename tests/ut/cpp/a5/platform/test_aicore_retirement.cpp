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

/**
 * Retirement behaves the same whether every core answers or none does, and the
 * cases that matter are the ones where a core does not. A run that ends cleanly
 * exercises none of them, and a host-side test cannot see them either: the
 * device is force-reset on the path that produces them, so the per-core report
 * does not reliably reach the host log. These drive the group directly against
 * simulated register blocks, where a core's acknowledgement is something the
 * test decides rather than something it waits for.
 *
 * a5 has no fast-path window control. The post-close return gates and the group
 * promises: every core signalled before any is waited on, no window closed until
 * the whole group has acknowledged, an unacknowledged core left alone and named,
 * and one shared deadline for the group rather than one per core.
 */

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include <thread>

#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "common/platform_config.h"
#include "../../support/aicore_exit_responder.h"

namespace {

// One sparse register block per core, laid out the way sparse_reg_ptr expects.
class CoreRegs {
public:
    CoreRegs() { block_.fill(0); }
    uint64_t addr() { return reinterpret_cast<uint64_t>(block_.data()); }
    uint32_t dispatch() { return static_cast<uint32_t>(read_reg(addr(), RegId::DATA_MAIN_BASE)); }
    bool signalled() { return dispatch() == AICORE_EXIT_SIGNAL; }
    bool closed() { return dispatch() == AICPU_IDLE_TASK_ID; }

private:
    alignas(64) std::array<uint8_t, SIM_REG_TOTAL_SIZE> block_{};
};

template <typename Predicate>
bool wait_until(Predicate predicate, std::chrono::milliseconds budget) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

template <size_t N>
std::array<AicoreExitTarget, N>
make_targets(const uint64_t (&addrs)[N], std::array<AicoreTeardownControl, N> &teardowns) {
    std::array<AicoreExitTarget, N> targets{};
    for (size_t i = 0; i < N; ++i)
        targets[i] = {addrs[i], &teardowns[i]};
    return targets;
}

// Short enough to keep the timeout cases quick, long enough that a sweep over a
// handful of cores cannot exhaust it on a loaded machine.
uint64_t short_deadline() { return get_sys_cnt_aicpu() + PLATFORM_PROF_SYS_CNT_FREQ / 10; }

struct CalendarClock {
    uint32_t pending_ack{};
    AicoreTeardownControl first_gate{};
    int reads{};
};
thread_local CalendarClock *calendar_clock = nullptr;

}  // namespace

uint64_t get_sys_cnt_aicpu() {
    if (calendar_clock == nullptr) return sys_cnt_now_ticks();
    ++calendar_clock->reads;
    if (calendar_clock->pending_ack == 0) return 140;
    return calendar_clock->first_gate.post_close_release == 0 ? 190 : 210;
}

TEST(AicoreRetirement, SimCoreIdsKeepBothVectorsWithTheirCube) {
    for (uint32_t clusters : {2U, 18U, 32U, 36U}) {
        for (uint32_t c = 0; c < clusters; ++c) {
            EXPECT_EQ(platform_cluster_from_core_id(c, clusters), c);
            EXPECT_EQ(platform_cluster_from_core_id(clusters + 2 * c, clusters), c);
            EXPECT_EQ(platform_cluster_from_core_id(clusters + 2 * c + 1, clusters), c);
        }
        EXPECT_EQ(platform_cluster_from_core_id(3 * clusters, clusters), UINT32_MAX);
    }
}

TEST(AicoreRetirement, BlockedWriterSkipsExitWithoutBlockingReadyPeer) {
    std::array<CoreRegs, 3> cores;
    std::array<AicoreTeardownControl, 3> gates{};
    const auto targets = make_targets({cores[0].addr(), cores[1].addr(), cores[2].addr()}, gates);
    // Hold the first and last writers past the deadline. Simulate the middle
    // core's ACK during the initial sweep, after observing its EXIT.
    AicoreExitReadiness readiness{
        targets.data(), [](const void *context, size_t i) {
            const auto *targets = static_cast<const AicoreExitTarget *>(context);
            if (i == 2) {
                EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
                write_reg(targets[1].reg_addr, RegId::COND, targets[1].teardown->exit_request);
            }
            return i == 1;
        }
    };
    bool released[3]{};
    EXPECT_EQ(platform_retire_aicore_group(targets.data(), targets.size(), 0, released, readiness), -1);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(released[i], i == 1);
        EXPECT_EQ(gates[i].post_close_release, i == 1 ? AICORE_POST_CLOSE_RELEASE : 0U);
        if (i != 1) EXPECT_EQ(cores[i].dispatch(), 0U);
    }
    EXPECT_TRUE(cores[1].closed());
}

TEST(AicoreRetirement, ReturnGatesReleaseOnlyAcknowledgedCoresAfterClose) {
    std::array<CoreRegs, 2> cores;
    std::array<AicoreTeardownControl, 2> gates{};
    AicoreExitTarget targets[] = {{cores[0].addr(), &gates[0]}, {cores[1].addr(), &gates[1]}};
    bool released[2];
    AicoreExitResponder responder_0(targets[0]);
    EXPECT_EQ(platform_retire_aicore_group(targets, 2, short_deadline(), released), -1);
    EXPECT_TRUE(cores[0].closed());
    EXPECT_EQ(gates[0].post_close_release, AICORE_POST_CLOSE_RELEASE);
    EXPECT_FALSE(cores[1].closed());
    EXPECT_EQ(gates[1].post_close_release, 0U);
    EXPECT_TRUE(released[0]);
    EXPECT_FALSE(released[1]);
}

TEST(AicoreRetirement, ReturnGateStaysClosedWhilePeerAckIsPending) {
    std::array<CoreRegs, 2> cores;
    std::array<AicoreTeardownControl, 2> gates{};
    AicoreExitTarget targets[] = {{cores[0].addr(), &gates[0]}, {cores[1].addr(), &gates[1]}};
    AicoreExitResponder responder_1(targets[0]);
    int rc = -1;
    std::thread caller([&] {
        rc = platform_retire_aicore_group(targets, 2, platform_aicore_exit_deadline());
    });
    EXPECT_TRUE(wait_until(
        [&] {
            return cores[1].signalled();
        },
        std::chrono::milliseconds(500)
    ));
    EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
    AicoreExitResponder responder_2(targets[1]);
    caller.join();
    EXPECT_EQ(rc, 0);
    for (size_t i = 0; i < cores.size(); ++i) {
        EXPECT_TRUE(cores[i].closed());
        EXPECT_EQ(gates[i].post_close_release, AICORE_POST_CLOSE_RELEASE);
    }
}

TEST(AicoreRetirement, NullTeardownRejectsWholeBatchBeforeSignalling) {
    std::array<CoreRegs, 2> cores;
    std::array<AicoreTeardownControl, 2> teardowns{};
    AicoreExitTarget targets[] = {{cores[0].addr(), &teardowns[0]}, {cores[1].addr(), nullptr}};
    bool released[] = {true, true};
    EXPECT_EQ(platform_retire_aicore_group(targets, 2, short_deadline(), released), -1);
    EXPECT_FALSE(cores[0].signalled());
    EXPECT_FALSE(cores[1].signalled());
    EXPECT_FALSE(released[0]);
    EXPECT_FALSE(released[1]);
}

// The broadcast is what lets the cores drain concurrently; if it were interleaved
// with the waiting, a core late to answer would hold up signalling the rest.
TEST(AicoreRetirement, SignalsEveryCoreBeforeWaitingOnAny) {
    std::array<CoreRegs, 4> cores;
    uint64_t addrs[4];
    for (size_t i = 0; i < cores.size(); ++i)
        addrs[i] = cores[i].addr();
    std::array<AicoreTeardownControl, 4> teardowns{};
    auto targets = make_targets(addrs, teardowns);

    // A budget far longer than the window this test watches is what makes the
    // assertion below discriminating: a retirement that signalled one core and
    // waited on it before signalling the next could not have reached the last
    // core within a fraction of a single budget.
    const uint64_t long_budget = PLATFORM_PROF_SYS_CNT_FREQ * 2;
    std::atomic<bool> done{false};
    std::thread caller([&] {
        platform_retire_aicore_group(targets.data(), targets.size(), get_sys_cnt_aicpu() + long_budget);
        done.store(true, std::memory_order_release);
    });
    // Nothing has acknowledged yet, so the call is still sweeping. Every core
    // must already carry the exit signal.
    EXPECT_TRUE(wait_until(
        [&] {
            return cores[cores.size() - 1].signalled();
        },
        std::chrono::milliseconds(200)
    ));
    for (auto &core : cores)
        EXPECT_TRUE(core.signalled());
    std::vector<std::unique_ptr<AicoreExitResponder>> responders;
    for (const auto &target : targets)
        responders.emplace_back(std::make_unique<AicoreExitResponder>(target));
    EXPECT_TRUE(wait_until(
        [&] {
            return done.load(std::memory_order_acquire);
        },
        std::chrono::seconds(2)
    ));
    caller.join();
}

// A core is never quiesced while a peer is still being waited on.
TEST(AicoreRetirement, ClosesNoWindowUntilTheGroupHasAcknowledged) {
    std::array<CoreRegs, 2> cores;
    uint64_t addrs[2] = {cores[0].addr(), cores[1].addr()};
    std::array<AicoreTeardownControl, 2> teardowns{};
    auto targets = make_targets(addrs, teardowns);

    std::atomic<int32_t> result{1};
    std::thread caller([&] {
        // This case tests ACK ordering, not timeout. The observation thread can
        // be descheduled arbitrarily without consuming the retirement budget.
        // CTest bounds a broken implementation that never returns.
        result.store(
            platform_retire_aicore_group(targets.data(), targets.size(), std::numeric_limits<uint64_t>::max()),
            std::memory_order_release
        );
    });
    // Nonfatal: both ACKs and join must run even when signal observation fails.
    EXPECT_TRUE(wait_until(
        [&] {
            return cores[0].signalled() && cores[1].signalled();
        },
        std::chrono::seconds(2)
    ));
    AicoreExitResponder responder_3(targets[0]);
    // The second core has not answered, so neither window may close yet.
    EXPECT_FALSE(wait_until(
        [&] {
            return cores[0].closed();
        },
        std::chrono::milliseconds(50)
    ));
    AicoreExitResponder responder_4(targets[1]);
    EXPECT_TRUE(wait_until(
        [&] {
            return result.load(std::memory_order_acquire) == 0;
        },
        std::chrono::seconds(2)
    ));
    caller.join();
    EXPECT_TRUE(cores[0].closed());
    EXPECT_TRUE(cores[1].closed());
}

// The core that never answers keeps its exit signal: closing its window would
// hand it back while it is still whatever state it is stuck in.
TEST(AicoreRetirement, LeavesAnUnacknowledgedCoreUnclosed) {
    std::array<CoreRegs, 2> cores;
    uint64_t addrs[2] = {cores[0].addr(), cores[1].addr()};
    std::array<AicoreTeardownControl, 2> teardowns{};
    auto targets = make_targets(addrs, teardowns);
    AicoreExitResponder responder_5(targets[1]);

    EXPECT_EQ(platform_retire_aicore_group(targets.data(), targets.size(), short_deadline()), -1);
    EXPECT_TRUE(cores[0].signalled());
    EXPECT_FALSE(cores[0].closed());
    EXPECT_TRUE(cores[1].closed());
}

TEST(AicoreRetirement, AckAfterDeadlineDoesNotCompleteRetirementWithoutAnOwner) {
    CoreRegs core;
    AicoreTeardownControl gate{};
    const AicoreExitTarget target{core.addr(), &gate};
    bool released = true;
    ASSERT_EQ(platform_retire_aicore_group(&target, 1, 0, &released), -1);
    ASSERT_FALSE(released);
    const uint32_t request = gate.exit_request;
    ASSERT_TRUE(request == AICORE_EXIT_NONCE_0 || request == AICORE_EXIT_NONCE_1);

    write_reg(target.reg_addr, RegId::COND, request);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::COND), request);
    EXPECT_TRUE(core.signalled());
    EXPECT_FALSE(core.closed());
    EXPECT_EQ(gate.post_close_release, 0U);
    EXPECT_FALSE(released);
}

// An unretired core leaves the host nothing but a stream timeout, so the caller
// needs the group to say which ones they were.
TEST(AicoreRetirement, ReportsWhichCoresWereReleased) {
    std::array<CoreRegs, 2> cores;
    uint64_t addrs[2] = {cores[0].addr(), cores[1].addr()};
    std::array<AicoreTeardownControl, 2> teardowns{};
    auto targets = make_targets(addrs, teardowns);
    AicoreExitResponder responder_6(targets[1]);

    bool released[2] = {true, false};
    EXPECT_EQ(platform_retire_aicore_group(targets.data(), targets.size(), short_deadline(), released), -1);
    EXPECT_FALSE(released[0]);
    EXPECT_TRUE(released[1]);

    std::array<CoreRegs, 2> answered;
    uint64_t answered_addrs[2] = {answered[0].addr(), answered[1].addr()};
    std::array<AicoreTeardownControl, 2> answered_teardowns{};
    auto answered_targets = make_targets(answered_addrs, answered_teardowns);
    std::vector<std::unique_ptr<AicoreExitResponder>> answered_responders;
    for (const auto &target : answered_targets)
        answered_responders.emplace_back(std::make_unique<AicoreExitResponder>(target));
    bool all_released[2] = {};
    EXPECT_EQ(
        platform_retire_aicore_group(answered_targets.data(), answered_targets.size(), short_deadline(), all_released),
        0
    );
    EXPECT_TRUE(all_released[0]);
    EXPECT_TRUE(all_released[1]);
}

// One budget for the group, not one per core: a wedged core must not cost every
// core behind it a timeout of its own.
TEST(AicoreRetirement, SpendsOneBudgetOnTheWholeGroup) {
    constexpr size_t kCores = 8;
    std::array<CoreRegs, kCores> cores;
    uint64_t addrs[kCores];
    for (size_t i = 0; i < kCores; ++i)
        addrs[i] = cores[i].addr();
    std::array<AicoreTeardownControl, kCores> teardowns{};
    auto targets = make_targets(addrs, teardowns);

    const uint64_t budget_ticks = PLATFORM_PROF_SYS_CNT_FREQ / 10;
    const auto started = std::chrono::steady_clock::now();
    EXPECT_EQ(platform_retire_aicore_group(targets.data(), targets.size(), get_sys_cnt_aicpu() + budget_ticks), -1);
    const auto elapsed = std::chrono::steady_clock::now() - started;

    // Two budgets of headroom absorbs scheduling noise; eight would be the cost
    // of spending one budget per core.
    const auto budget = std::chrono::milliseconds(100);
    EXPECT_LT(elapsed, 2 * budget);
    for (auto &core : cores)
        EXPECT_FALSE(core.closed());
}

// The caller may pass an uninitialized buffer and read it on any return, so a
// rejected group still has to fill it, and must not touch a register first.
TEST(AicoreRetirement, RejectsInvalidGroupsWithoutTouchingRegisters) {
    std::array<CoreRegs, 2> cores;
    std::array<AicoreTeardownControl, 2> teardowns{};
    AicoreExitTarget targets[2] = {{cores[0].addr(), &teardowns[0]}, {0, &teardowns[1]}};

    bool released[2] = {true, true};
    EXPECT_EQ(platform_retire_aicore_group(targets, 2, short_deadline(), released), -1);
    EXPECT_FALSE(released[0]);
    EXPECT_FALSE(released[1]);
    EXPECT_EQ(cores[0].dispatch(), 0U);

    EXPECT_EQ(platform_retire_aicore_group(nullptr, 1, short_deadline()), -1);
    EXPECT_EQ(platform_retire_aicore_group(nullptr, 0, short_deadline()), 0);
    EXPECT_EQ(platform_retire_aicore_group(targets, PLATFORM_MAX_CORES + 1, short_deadline()), -1);
}

// A one-target group follows the same deferred close path as a larger group.
TEST(AicoreRetirement, SingleCoreTargetUsesTheGroupPath) {
    CoreRegs acked;
    AicoreTeardownControl acked_teardown{};
    AicoreExitTarget acked_target{acked.addr(), &acked_teardown};
    AicoreExitResponder acked_responder(acked_target);
    EXPECT_EQ(platform_retire_aicore_group(&acked_target, 1, short_deadline()), 0);
    EXPECT_TRUE(acked.closed());

    // Signalling is not licence to quiesce a core that has not answered yet.
    // Watching the window stay open across a settle interval checks that defer.
    CoreRegs core;
    AicoreTeardownControl teardown{};
    AicoreExitTarget target{core.addr(), &teardown};
    std::atomic<bool> done{false};
    std::thread caller([&] {
        platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline());
        done.store(true, std::memory_order_release);
    });
    EXPECT_TRUE(wait_until(
        [&] {
            return core.signalled();
        },
        std::chrono::milliseconds(200)
    ));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(core.closed());
    EXPECT_FALSE(done.load(std::memory_order_acquire));

    AicoreExitResponder responder(target);
    EXPECT_TRUE(wait_until(
        [&] {
            return done.load(std::memory_order_acquire);
        },
        std::chrono::seconds(2)
    ));
    caller.join();
    EXPECT_TRUE(core.closed());
}

// A report can precede this run's first COND write. The retained EXITED is
// therefore not an acknowledgement when this run's core never answers EXIT.
TEST(ExitAckFreshnessRegression2520, PreviousExitedWithoutCurrentAckStaysUnreleased) {
    alignas(64) std::array<uint8_t, 65536> stale_registers{};
    AicoreTeardownControl stale_teardown{};
    const AicoreExitTarget stale_target{reinterpret_cast<uint64_t>(stale_registers.data()), &stale_teardown};
    platform_init_aicore_regs(stale_target.reg_addr);
    write_reg(stale_target.reg_addr, RegId::COND, AICORE_EXITED_VALUE);
    bool released = true;

    EXPECT_EQ(platform_retire_aicore_group(&stale_target, 1, 0, &released), -1);
    EXPECT_FALSE(released);
    EXPECT_EQ(__atomic_load_n(&stale_teardown.post_close_release, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(read_reg(stale_target.reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
}

TEST(ExitAckFreshnessRegression2520, RetainedNoncesCannotReleaseASilentCore) {
    for (uint32_t old_cond : {AICORE_EXIT_NONCE_0, AICORE_EXIT_NONCE_1}) {
        alignas(64) std::array<uint8_t, 65536> stale_registers{};
        AicoreTeardownControl control{};
        const AicoreExitTarget target{reinterpret_cast<uint64_t>(stale_registers.data()), &control};
        platform_init_aicore_regs(target.reg_addr);
        write_reg(target.reg_addr, RegId::COND, old_cond);
        bool released = true;

        EXPECT_EQ(platform_retire_aicore_group(&target, 1, 0, &released), -1);
        EXPECT_FALSE(released);
        const uint32_t request = __atomic_load_n(&control.exit_request, __ATOMIC_ACQUIRE);
        EXPECT_NE(request, 0U);
        EXPECT_NE(request, old_cond);
        EXPECT_EQ(read_reg(target.reg_addr, RegId::COND), old_cond);
        EXPECT_EQ(__atomic_load_n(&control.post_close_release, __ATOMIC_ACQUIRE), 0U);
        EXPECT_EQ(read_reg(target.reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    }
}

TEST(ExitAckFreshnessRegression2520, AnAnswerToThisRequestCanRetireWithoutObservingIdle) {
    alignas(64) std::array<uint8_t, 65536> stale_registers{};
    AicoreTeardownControl control{};
    const AicoreExitTarget target{reinterpret_cast<uint64_t>(stale_registers.data()), &control};
    platform_init_aicore_regs(target.reg_addr);
    write_reg(target.reg_addr, RegId::COND, AICORE_EXITED_VALUE);
    std::atomic<int32_t> rc{-2};
    std::thread retiring([&] {
        rc.store(platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline()), std::memory_order_release);
    });
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (__atomic_load_n(&control.exit_request, __ATOMIC_ACQUIRE) == 0 && std::chrono::steady_clock::now() < limit)
        std::this_thread::yield();
    EXPECT_NE(__atomic_load_n(&control.exit_request, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(rc.load(std::memory_order_acquire), -2);
    EXPECT_EQ(__atomic_load_n(&control.post_close_release, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::COND), AICORE_EXITED_VALUE);
    AicoreExitResponder responder(target);
    retiring.join();
    EXPECT_EQ(rc.load(std::memory_order_acquire), 0);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::COND), __atomic_load_n(&control.exit_request, __ATOMIC_ACQUIRE));
    EXPECT_EQ(__atomic_load_n(&control.post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
}

TEST(CalendarHandshakeRetirement, RetiresGroupWhenAllCoresMatchExpectedExitGeneration) {
    constexpr uint32_t kExpectedExit = 0x4U | AICORE_LIFECYCLE_EXIT_BIT;
    std::array<uint32_t, 5> acks{};
    std::array<AicoreTeardownControl, 5> controls{};
    std::array<AicoreHandshakeExitTarget, 5> targets{};
    for (size_t i = 0; i < targets.size(); ++i) {
        targets[i] = {&acks[i], &controls[i]};
    }
    bool released[5]{};

    std::atomic<int32_t> rc{-2};
    std::thread retiring([&] {
        rc.store(
            platform_retire_calendar_handshake_group(
                targets.data(), targets.size(), kExpectedExit, platform_aicore_exit_deadline(), released
            ),
            std::memory_order_release
        );
    });
    for (size_t i = 0; i < targets.size(); ++i) {
        __atomic_store_n(&acks[i], kExpectedExit, __ATOMIC_RELEASE);
    }
    retiring.join();

    EXPECT_EQ(rc.load(std::memory_order_acquire), 0);
    for (size_t i = 0; i < targets.size(); ++i) {
        EXPECT_TRUE(released[i]);
        EXPECT_EQ(__atomic_load_n(&controls[i].post_close_release, __ATOMIC_ACQUIRE), kExpectedExit);
    }
}

TEST(CalendarHandshakeRetirement, SamplesOnlyTheLastMatchingAckBeforeReleasingTheFirstCore) {
    constexpr uint32_t kExit = 0x4U | AICORE_LIFECYCLE_EXIT_BIT;
    uint32_t ready = kExit;
    CalendarClock clock{};
    AicoreTeardownControl second_gate{};
    const AicoreHandshakeExitTarget targets[] = {{&clock.pending_ack, &clock.first_gate}, {&ready, &second_gate}};
    auto acknowledge = [](void *ctx, size_t remaining, uint64_t deadline) {
        EXPECT_EQ(remaining, 1u);
        static_cast<CalendarClock *>(ctx)->pending_ack = kExit;
        return deadline;
    };

    uint64_t poll_end_cycle = 0;
    calendar_clock = &clock;
    const auto rc = platform_retire_calendar_handshake_group(
        targets, 2, kExit, UINT64_MAX, nullptr, acknowledge, &clock, &poll_end_cycle
    );
    calendar_clock = nullptr;
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(clock.reads, 1);
    EXPECT_EQ(poll_end_cycle, 190u);
    EXPECT_EQ(clock.first_gate.post_close_release, kExit);
    EXPECT_EQ(second_gate.post_close_release, kExit);
}

TEST(CalendarHandshakeRetirement, SkipsCounterReadWhenNoAckTimeRequested) {
    constexpr uint32_t kExit = 0x4U | AICORE_LIFECYCLE_EXIT_BIT;
    CalendarClock clock{};
    clock.pending_ack = kExit;
    const AicoreHandshakeExitTarget target{&clock.pending_ack, &clock.first_gate};
    calendar_clock = &clock;
    const auto rc = platform_retire_calendar_handshake_group(&target, 1, kExit, UINT64_MAX);
    calendar_clock = nullptr;
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(clock.reads, 0);
    EXPECT_EQ(clock.first_gate.post_close_release, kExit);
}

TEST(CalendarHandshakeRetirement, DeadlineRejectsStaleGenerationsAndIsolatesSilentCores) {
    constexpr uint32_t kPriorExit = 0x2U | AICORE_LIFECYCLE_EXIT_BIT;
    constexpr uint32_t kCurrentExit = 0x4U | AICORE_LIFECYCLE_EXIT_BIT;
    std::array<uint32_t, 3> acks{kCurrentExit, kPriorExit, 0U};
    std::array<AicoreTeardownControl, 3> controls{};
    const std::array<AicoreHandshakeExitTarget, 3> targets{
        {{&acks[0], &controls[0]}, {&acks[1], &controls[1]}, {&acks[2], &controls[2]}}
    };
    bool released[3]{true, true, true};

    CalendarClock clock{};
    uint64_t poll_end_cycle = 0;
    calendar_clock = &clock;
    const auto rc = platform_retire_calendar_handshake_group(
        targets.data(), targets.size(), kCurrentExit, 139, released, nullptr, nullptr, &poll_end_cycle
    );
    calendar_clock = nullptr;
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(clock.reads, 1);
    EXPECT_EQ(poll_end_cycle, 140u);
    EXPECT_TRUE(released[0]);
    EXPECT_FALSE(released[1]);
    EXPECT_FALSE(released[2]);
    EXPECT_EQ(__atomic_load_n(&controls[0].post_close_release, __ATOMIC_ACQUIRE), kCurrentExit);
    EXPECT_EQ(__atomic_load_n(&controls[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(__atomic_load_n(&controls[2].post_close_release, __ATOMIC_ACQUIRE), 0U);
}

TEST(CalendarHandshakeRetirement, OverwritesPriorGenerationOnlyForAcknowledgedCores) {
    constexpr uint32_t kPriorExit = 0x2U | AICORE_LIFECYCLE_EXIT_BIT;
    constexpr uint32_t kNextExit = 0x4U | AICORE_LIFECYCLE_EXIT_BIT;
    std::array<uint32_t, 3> acks{kNextExit, kPriorExit, 0U};
    std::array<AicoreTeardownControl, 3> controls{};
    for (auto &control : controls)
        control.post_close_release = kPriorExit;
    const std::array<AicoreHandshakeExitTarget, 3> targets{
        {{&acks[0], &controls[0]}, {&acks[1], &controls[1]}, {&acks[2], &controls[2]}}
    };
    bool released[3]{true, true, true};

    EXPECT_EQ(platform_retire_calendar_handshake_group(targets.data(), targets.size(), kNextExit, 0, released), -1);
    EXPECT_TRUE(released[0]);
    EXPECT_FALSE(released[1]);
    EXPECT_FALSE(released[2]);
    EXPECT_EQ(__atomic_load_n(&controls[0].post_close_release, __ATOMIC_ACQUIRE), kNextExit);
    EXPECT_EQ(__atomic_load_n(&controls[1].post_close_release, __ATOMIC_ACQUIRE), kPriorExit);
    EXPECT_EQ(__atomic_load_n(&controls[2].post_close_release, __ATOMIC_ACQUIRE), kPriorExit);
}

TEST(CalendarHandshakeRetirement, RejectsInvalidInputsAndInitializesReleasedBuffer) {
    uint32_t ack = 0x3U;
    AicoreTeardownControl control{};
    const AicoreHandshakeExitTarget valid_target{&ack, &control};

    uint64_t poll_end_cycle = 42;
    EXPECT_EQ(
        platform_retire_calendar_handshake_group(nullptr, 0, 0x3U, 0, nullptr, nullptr, nullptr, &poll_end_cycle), 0
    );
    EXPECT_EQ(poll_end_cycle, 0u);

    bool released_zero_signal = true;
    poll_end_cycle = 42;
    EXPECT_EQ(
        platform_retire_calendar_handshake_group(
            &valid_target, 1, 0U, 0, &released_zero_signal, nullptr, nullptr, &poll_end_cycle
        ),
        -1
    );
    EXPECT_EQ(poll_end_cycle, 0u);
    EXPECT_FALSE(released_zero_signal);
    EXPECT_EQ(__atomic_load_n(&control.post_close_release, __ATOMIC_ACQUIRE), 0U);

    bool released_null_ptr = true;
    EXPECT_EQ(platform_retire_calendar_handshake_group(nullptr, 1, 0x3U, 0, &released_null_ptr), -1);
    EXPECT_FALSE(released_null_ptr);

    const AicoreHandshakeExitTarget missing_ack{nullptr, &control};
    bool released_missing = true;
    EXPECT_EQ(platform_retire_calendar_handshake_group(&missing_ack, 1, 0x3U, 0, &released_missing), -1);
    EXPECT_FALSE(released_missing);

    std::array<bool, PLATFORM_MAX_CORES> released_oob;
    released_oob.fill(true);
    EXPECT_EQ(
        platform_retire_calendar_handshake_group(&valid_target, PLATFORM_MAX_CORES + 1, 0x3U, 0, released_oob.data()),
        -1
    );
    for (bool flag : released_oob)
        EXPECT_FALSE(flag);
}

TEST(CalendarHandshakeRetirement, PollCallbackSwitchesDeadlineOnAbortAndIsolatesSilentCore) {
    constexpr uint32_t kExpectedExit = 0x4U | AICORE_LIFECYCLE_EXIT_BIT;
    std::array<uint32_t, 2> acks{kExpectedExit, 0U};
    std::array<AicoreTeardownControl, 2> controls{};
    const std::array<AicoreHandshakeExitTarget, 2> targets{{{&acks[0], &controls[0]}, {&acks[1], &controls[1]}}};
    bool released[2]{true, true};
    struct PollState {
        size_t calls{0};
        size_t last_remaining{0};
    } state{};

    auto poll = [](void *ctx, size_t remaining, uint64_t current_deadline) -> uint64_t {
        auto *s = static_cast<PollState *>(ctx);
        ++s->calls;
        s->last_remaining = remaining;
        return s->calls >= 3 ? 0 : current_deadline;
    };

    EXPECT_EQ(
        platform_retire_calendar_handshake_group(
            targets.data(), targets.size(), kExpectedExit, UINT64_MAX, released, poll, &state
        ),
        -1
    );
    EXPECT_EQ(state.calls, 3u);
    EXPECT_EQ(state.last_remaining, 1u);
    EXPECT_TRUE(released[0]);
    EXPECT_FALSE(released[1]);
    EXPECT_EQ(__atomic_load_n(&controls[0].post_close_release, __ATOMIC_ACQUIRE), kExpectedExit);
    EXPECT_EQ(__atomic_load_n(&controls[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
}
