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
#include <functional>
#include <future>
#include <mutex>
#include <thread>

#include "aicore/aicore.h"
#include "aicore/aicore_profiling_state.h"
#include "aicpu/abort_aicore_startup.h"
#include "aicpu/platform_regs.h"
#include "aicpu/device_time.h"
#include "../../support/aicore_exit_responder.h"
#include "runtime.h"

void aicore_execute(Runtime *runtime, int block_idx, CoreType core_type);

#ifdef __linux__
namespace {
struct ReleasePollProbe {
    volatile uint32_t *ack;
    uint32_t expected;
    std::mutex mutex;
    std::condition_variable changed;
    unsigned visits = 0;
    unsigned resumed = 0;
    bool returned = false;
};
thread_local ReleasePollProbe *release_poll_probe = nullptr;
}  // namespace

struct CloseReadbackProbe {
    const volatile uint32_t *window;
    const volatile uint32_t *release;
    uint32_t previous;
    bool observed = false;
    const volatile uint32_t *second_window = nullptr;
    const volatile uint32_t *second_release = nullptr;
    uint32_t second_previous = 0;
    bool second_observed = false;
    std::function<void()> on_readback{};
};
static thread_local CloseReadbackProbe *close_readback_probe = nullptr;
struct SysCntProbe {
    std::function<uint64_t(uint64_t)> on_call{};
};
static thread_local SysCntProbe *sys_cnt_probe = nullptr;
extern "C" uint64_t __real__Z17get_sys_cnt_aicpuv();
extern "C" uint64_t __wrap__Z17get_sys_cnt_aicpuv() {
    const uint64_t real_now = __real__Z17get_sys_cnt_aicpuv();
    auto *probe = sys_cnt_probe;
    return (probe && probe->on_call) ? probe->on_call(real_now) : real_now;
}
extern "C" uint32_t __real__Z16reg_load_acquirePVKj(const volatile uint32_t *);
extern "C" uint32_t __wrap__Z16reg_load_acquirePVKj(const volatile uint32_t *p) {
    const auto value = __real__Z16reg_load_acquirePVKj(p);
    auto *probe = close_readback_probe;
    if (probe && probe->window == p) {
        if (value != REG_SPR_FAST_PATH_CLOSE || __atomic_load_n(probe->release, __ATOMIC_ACQUIRE) != probe->previous)
            std::_Exit(59);
        probe->observed = true;
        if (probe->on_readback) {
            auto callback = std::move(probe->on_readback);
            callback();
        }
    } else if (probe && probe->second_window == p) {
        if (value != REG_SPR_FAST_PATH_CLOSE ||
            __atomic_load_n(probe->second_release, __ATOMIC_ACQUIRE) != probe->second_previous)
            std::_Exit(59);
        probe->second_observed = true;
    }
    return value;
}

extern "C" int __real_sched_yield();
extern "C" int __wrap_sched_yield() {
    auto *probe = release_poll_probe;
    if (probe == nullptr || __atomic_load_n(probe->ack, __ATOMIC_ACQUIRE) != probe->expected)
        return __real_sched_yield();
    // Only the executor thread is intercepted, after ACK publication. Each
    // visit proves that the production loop rejected the release it read.
    std::unique_lock<std::mutex> lock(probe->mutex);
    const unsigned visit = ++probe->visits;
    probe->changed.notify_all();
    probe->changed.wait(lock, [&] {
        return probe->resumed >= visit;
    });
    return 0;
}
#endif

namespace {

std::atomic<bool> g_pause_first_register{false};
std::atomic<bool> g_first_register_paused{false};
std::atomic<bool> g_resume_first_register{false};
alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> registers{};

uint32_t load_register(RegId reg) {
    return __atomic_load_n(&registers[reg_offset(reg) / sizeof(uint32_t)], __ATOMIC_ACQUIRE);
}

void store_register(RegId reg, uint32_t value) {
    __atomic_store_n(&registers[reg_offset(reg) / sizeof(uint32_t)], value, __ATOMIC_RELEASE);
}

template <typename Predicate>
bool wait_until(Predicate predicate, std::chrono::milliseconds budget) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

void check_repeated_retirement(CoreType core_type) {
    Runtime runtime;
    auto &control = runtime.get_teardown_gates()[0];
    registers.fill(0);
    for (int generation = 0; generation < 32; ++generation) {
        __atomic_store_n(&control.post_close_release, 0U, __ATOMIC_RELEASE);
        __atomic_store_n(&control.exit_request, 0U, __ATOMIC_RELEASE);
        std::atomic<bool> returned{false};
        store_register(RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
        store_register(RegId::COND, 0);
        store_register(RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
        std::thread worker([&] {
            aicore_execute(&runtime, 0, core_type);
            returned.store(true, std::memory_order_release);
        });
        if (!wait_until(
                [] {
                    return load_register(RegId::COND) == AICORE_IDLE_VALUE;
                },
                std::chrono::seconds(5)
            ))
            std::_Exit(2);
        auto *report = &runtime.get_workers()[0];
        if (!aicore_report_accepted(report) || report->physical_core_id != 0 || report->core_type != core_type)
            std::_Exit(7);
        const auto target =
            startup_abort_target<AicoreExitTarget>(reinterpret_cast<uint64_t>(registers.data()), &control, report);
        if (platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline()) != 0) std::_Exit(3);
        if (!wait_until(
                [&] {
                    return returned.load(std::memory_order_acquire);
                },
                std::chrono::seconds(5)
            ))
            std::_Exit(4);
        worker.join();
        aicore_invalidate_retired_report(report);
        if (aicore_report_accepted(report)) std::_Exit(8);
        if (load_register(RegId::FAST_PATH_ENABLE) != REG_SPR_FAST_PATH_CLOSE) std::_Exit(5);
        if (__atomic_load_n(&control.post_close_release, __ATOMIC_ACQUIRE) != AICORE_POST_CLOSE_RELEASE) {
            std::_Exit(6);
        }
    }
    std::_Exit(0);
}

TEST(AicoreRetirementDeathTest, AivReturnsAfterCloseAcrossRepeatedLaunches) {
    EXPECT_EXIT(check_repeated_retirement(CoreType::AIV), testing::ExitedWithCode(0), "");
}

TEST(AicoreRetirementDeathTest, AicReturnsAfterCloseAcrossRepeatedLaunches) {
    EXPECT_EXIT(check_repeated_retirement(CoreType::AIC), testing::ExitedWithCode(0), "");
}

TEST(AicoreRetirement, GroupWaitsForEveryAckBeforeClosingAnyWindow) {
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> peer_registers{};
    AicoreTeardownControl controls[2]{};
    const AicoreExitTarget targets[] = {
        {reinterpret_cast<uint64_t>(registers.data()), &controls[0]},
        {reinterpret_cast<uint64_t>(peer_registers.data()), &controls[1]},
    };
    registers.fill(0);
    for (const auto &target : targets)
        platform_init_aicore_regs(target.reg_addr);
    std::atomic<int32_t> result{-2};
    std::thread retiring([&] {
        result.store(
            platform_retire_aicore_group(targets, 2, platform_aicore_exit_deadline()), std::memory_order_release
        );
    });
    EXPECT_TRUE(wait_until(
        [&] {
            return read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE) == AICORE_EXIT_SIGNAL &&
                   read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE) == AICORE_EXIT_SIGNAL;
        },
        std::chrono::seconds(5)
    ));
    AicoreExitResponder responder_0(targets[0]);
    EXPECT_FALSE(wait_until(
        [&] {
            return read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE) == REG_SPR_FAST_PATH_CLOSE;
        },
        std::chrono::milliseconds(100)
    ));
    EXPECT_EQ(__atomic_load_n(&controls[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(__atomic_load_n(&controls[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
    AicoreExitResponder responder_1(targets[1]);
    retiring.join();
    EXPECT_EQ(result.load(std::memory_order_acquire), 0);
    for (const auto &target : targets) {
        EXPECT_EQ(read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(__atomic_load_n(&target.teardown->post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
}

TEST(AicoreRetirement, DelayedRegisterWriterDoesNotDeferPeerExit) {
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> peer_registers{};
    AicoreTeardownControl controls[2]{};
    const AicoreExitTarget targets[] = {
        {reinterpret_cast<uint64_t>(registers.data()), &controls[0]},
        {reinterpret_cast<uint64_t>(peer_registers.data()), &controls[1]},
    };
    registers.fill(0);
    for (const auto &target : targets)
        platform_init_aicore_regs(target.reg_addr);
    std::atomic<bool> idle{false};
    AicoreExitReadiness readiness{&idle, [](const void *ctx, size_t i) {
                                      return i == 1 || static_cast<const std::atomic<bool> *>(ctx)->load();
                                  }};
    AicoreExitResponder first(targets[0]), peer(targets[1]);
    bool released[2]{};
    int rc = -1;
    std::thread retire([&] {
        rc = platform_retire_aicore_group(targets, 2, platform_aicore_exit_deadline(), released, readiness);
    });
    EXPECT_TRUE(wait_until(
        [&] {
            return read_reg(targets[1].reg_addr, RegId::COND) == AICORE_EXIT_NONCE_0;
        },
        std::chrono::seconds(2)
    ));
    EXPECT_EQ(load_register(RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
    EXPECT_EQ(__atomic_load_n(&controls[0].post_close_release, __ATOMIC_ACQUIRE), 0u);
    idle.store(true);
    retire.join();
    EXPECT_EQ(rc, 0);
    EXPECT_TRUE(released[0]);
    EXPECT_TRUE(released[1]);
}

TEST(AicoreRetirement, WriterPastDeadlineLeavesOnlyItsTargetOpen) {
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> peer_registers{};
    AicoreTeardownControl controls[2]{};
    const AicoreExitTarget targets[] = {
        {reinterpret_cast<uint64_t>(registers.data()), &controls[0]},
        {reinterpret_cast<uint64_t>(peer_registers.data()), &controls[1]},
    };
    registers.fill(0);
    for (const auto &target : targets)
        platform_init_aicore_regs(target.reg_addr);
    AicoreExitResponder responsive_target(targets[0]), responsive_peer(targets[1]);
    bool released[2]{};
    AicoreExitReadiness readiness{nullptr, [](const void *, size_t i) {
                                      return i == 1;
                                  }};
    EXPECT_EQ(
        platform_retire_aicore_group(
            targets, 2, get_sys_cnt_aicpu() + PLATFORM_PROF_SYS_CNT_FREQ / 10, released, readiness
        ),
        -1
    );
    EXPECT_EQ(load_register(RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
    EXPECT_EQ(load_register(RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(controls[0].post_close_release, 0u);
    EXPECT_FALSE(released[0]);
    EXPECT_EQ(controls[1].post_close_release, AICORE_POST_CLOSE_RELEASE);
    EXPECT_TRUE(released[1]);
}

TEST(AicoreRetirement, MissingAckDoesNotCloseOrReleaseThatCore) {
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> peer_registers{};
    AicoreTeardownControl controls[2]{};
    const AicoreExitTarget targets[] = {
        {reinterpret_cast<uint64_t>(registers.data()), &controls[0]},
        {reinterpret_cast<uint64_t>(peer_registers.data()), &controls[1]},
    };
    registers.fill(0);
    for (const auto &target : targets)
        platform_init_aicore_regs(target.reg_addr);
    AicoreExitResponder responder_2(targets[1]);
    EXPECT_EQ(platform_retire_aicore_group(targets, 2, get_sys_cnt_aicpu() + PLATFORM_PROF_SYS_CNT_FREQ / 10), -1);
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(__atomic_load_n(&controls[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
    EXPECT_EQ(__atomic_load_n(&controls[1].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
}

// An unreleased worker blocks on a gate it cannot log about, so the caller's
// only way to name it is this per-target report.
TEST(AicoreRetirement, ReportsWhichTargetsWereReleased) {
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> peer_registers{};
    AicoreTeardownControl controls[2]{};
    const AicoreExitTarget targets[] = {
        {reinterpret_cast<uint64_t>(registers.data()), &controls[0]},
        {reinterpret_cast<uint64_t>(peer_registers.data()), &controls[1]},
    };
    registers.fill(0);
    for (const auto &target : targets)
        platform_init_aicore_regs(target.reg_addr);
    AicoreExitResponder responder_3(targets[1]);

    bool released[2] = {true, false};
    EXPECT_EQ(
        platform_retire_aicore_group(targets, 2, get_sys_cnt_aicpu() + PLATFORM_PROF_SYS_CNT_FREQ / 10, released), -1
    );
    EXPECT_FALSE(released[0]);
    EXPECT_TRUE(released[1]);
}

TEST(AicoreRetirement, RejectsInvalidGroupBeforeTouchingRegisters) {
    AicoreTeardownControl control{};
    registers.fill(0);
    const AicoreExitTarget targets[] = {
        {reinterpret_cast<uint64_t>(registers.data()), &control},
        {0, &control},
    };
    EXPECT_EQ(platform_retire_aicore_group(targets, 2, get_sys_cnt_aicpu() + PLATFORM_PROF_SYS_CNT_FREQ / 10), -1);
    EXPECT_EQ(load_register(RegId::DATA_MAIN_BASE), 0U);
    EXPECT_EQ(platform_retire_aicore_group(nullptr, 1, 0), -1);
    EXPECT_EQ(platform_retire_aicore_group(nullptr, 0, 0), 0);
    EXPECT_EQ(platform_retire_aicore_group(targets, PLATFORM_MAX_CORES + 1, 0), -1);
}

// The caller reads `released` whenever the call returns non-zero and leaves the
// buffer uninitialized, so a rejection must still fill every entry.
TEST(AicoreRetirement, FillsReleasedOnRejectedGroups) {
    AicoreTeardownControl control{};
    registers.fill(0);
    const AicoreExitTarget targets[] = {
        {reinterpret_cast<uint64_t>(registers.data()), &control},
        {0, &control},
    };
    bool released[2] = {true, true};
    EXPECT_EQ(
        platform_retire_aicore_group(targets, 2, get_sys_cnt_aicpu() + PLATFORM_PROF_SYS_CNT_FREQ / 10, released), -1
    );
    EXPECT_FALSE(released[0]);
    EXPECT_FALSE(released[1]);

    bool null_targets[1] = {true};
    EXPECT_EQ(platform_retire_aicore_group(nullptr, 1, 0, null_targets), -1);
    EXPECT_FALSE(null_targets[0]);

    // Fixed batches exceeding PLATFORM_MAX_CORES must initialize only the first
    // PLATFORM_MAX_CORES entries and never overrun the caller's trailing guard slot.
    std::array<AicoreExitTarget, PLATFORM_MAX_CORES + 1> oversize_targets{};
    for (size_t i = 0; i < PLATFORM_MAX_CORES + 1; ++i) {
        oversize_targets[i] = {reinterpret_cast<uint64_t>(registers.data()), &control};
    }
    std::array<bool, PLATFORM_MAX_CORES + 1> oversize_released{};
    oversize_released.fill(true);
    EXPECT_EQ(
        platform_retire_aicore_group(oversize_targets.data(), oversize_targets.size(), 0, oversize_released.data()), -1
    );
    for (size_t i = 0; i < PLATFORM_MAX_CORES; ++i) {
        EXPECT_FALSE(oversize_released[i]);
    }
    EXPECT_TRUE(oversize_released[PLATFORM_MAX_CORES]);
}

void check_retirement_before_idle(CoreType core_type, uint32_t retained_cond = AICORE_EXITED_VALUE) {
    Runtime runtime;
    auto &control = runtime.get_teardown_gates()[0];
    registers.fill(0);
    store_register(RegId::COND, retained_cond);
    g_first_register_paused.store(false, std::memory_order_release);
    g_resume_first_register.store(false, std::memory_order_release);
    g_pause_first_register.store(true, std::memory_order_release);
    std::atomic<bool> returned{false};
    std::thread worker([&] {
        aicore_execute(&runtime, 0, core_type);
        returned.store(true, std::memory_order_release);
    });
    if (!wait_until(
            [&] {
                return g_first_register_paused.load(std::memory_order_acquire);
            },
            std::chrono::seconds(5)
        ))
        std::_Exit(10);
    if (!aicore_report_accepted(&runtime.get_workers()[0])) std::_Exit(11);
    const AicoreExitTarget target = startup_abort_target<AicoreExitTarget>(
        reinterpret_cast<uint64_t>(registers.data()), &control, &runtime.get_workers()[0]
    );
    std::atomic<int32_t> rc{-2};
    std::thread retiring([&] {
        rc.store(platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline()), std::memory_order_release);
    });
    if (!wait_until(
            [&] {
                return load_register(RegId::DATA_MAIN_BASE) == AICORE_EXIT_SIGNAL;
            },
            std::chrono::seconds(2)
        ))
        std::_Exit(13);
    if (rc.load(std::memory_order_acquire) != -2) std::_Exit(14);
    if (load_register(RegId::COND) != retained_cond || load_register(RegId::DATA_MAIN_BASE) != AICORE_EXIT_SIGNAL ||
        __atomic_load_n(&control.post_close_release, __ATOMIC_ACQUIRE) != 0)
        std::_Exit(15);
    // Independent resume: no release gate or artificial ACK lets the core out.
    g_resume_first_register.store(true, std::memory_order_release);
    if (!wait_until(
            [&] {
                return returned.load(std::memory_order_acquire);
            },
            std::chrono::seconds(5)
        ))
        std::_Exit(16);
    retiring.join();
    worker.join();
    if (rc.load(std::memory_order_acquire) != 0 || load_register(RegId::FAST_PATH_ENABLE) != REG_SPR_FAST_PATH_CLOSE ||
        (target.exit_ack != nullptr ?
             *target.exit_ack != AICORE_EXIT_ACKNOWLEDGED :
             load_register(RegId::COND) != __atomic_load_n(&control.exit_request, __ATOMIC_ACQUIRE)))
        std::_Exit(17);
    std::_Exit(0);
}

TEST(AicoreFreshnessDeathTest, AicRetiresAfterFailureBeforeIdle) {
    EXPECT_EXIT(check_retirement_before_idle(CoreType::AIC), testing::ExitedWithCode(0), "");
}

TEST(AicoreFreshnessDeathTest, AivRetiresAfterFailureBeforeIdle) {
    EXPECT_EXIT(check_retirement_before_idle(CoreType::AIV), testing::ExitedWithCode(0), "");
}

}  // namespace

// Only handshake storage is used by these idle-worker tests. Keep host-side
// orchestration and the profiling service out of this executor-level fixture.
Runtime::Runtime() :
    dev{} {
    dev.shared_state_addr = reinterpret_cast<uint64_t>(&host_shared_state_);
    std::memset(get_workers(), 0, sizeof(Handshake) * RUNTIME_MAX_WORKER);
    std::memset(get_teardown_gates(), 0, sizeof(AicoreTeardownControl) * RUNTIME_MAX_WORKER);
}

volatile uint8_t *sim_get_reg_base() {
    if (g_pause_first_register.exchange(false, std::memory_order_acq_rel)) {
        g_first_register_paused.store(true, std::memory_order_release);
        while (!g_resume_first_register.load(std::memory_order_acquire))
            std::this_thread::yield();
    }
    return reinterpret_cast<volatile uint8_t *>(registers.data());
}
uint32_t sim_get_physical_core_id() { return 0; }
uint32_t get_aicore_profiling_flag() { return 0; }
ChipSwimlaneActiveHead *get_chip_swimlane_aicore_head() { return nullptr; }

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

TEST(AicoreRetirement, AckAfterDeadlineDoesNotCompleteRetirementWithoutAnOwner) {
    alignas(64) std::array<uint8_t, 65536> regs{};
    AicoreTeardownControl gate{};
    const AicoreExitTarget target{reinterpret_cast<uint64_t>(regs.data()), &gate};
    platform_init_aicore_regs(target.reg_addr);
    bool released = true;
    ASSERT_EQ(platform_retire_aicore_group(&target, 1, 0, &released), -1);
    ASSERT_FALSE(released);
    const uint32_t request = gate.exit_request;
    ASSERT_TRUE(request == AICORE_EXIT_NONCE_0 || request == AICORE_EXIT_NONCE_1);

    write_reg(target.reg_addr, RegId::COND, request);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::COND), request);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(gate.post_close_release, 0U);
    EXPECT_FALSE(released);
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

TEST(AicoreFreshnessDeathTest, NativeAicBeforeIdleRejectsRetainedNonce0) {
    EXPECT_EXIT(check_retirement_before_idle(CoreType::AIC, AICORE_EXIT_NONCE_0), testing::ExitedWithCode(0), "");
}
TEST(AicoreFreshnessDeathTest, NativeAivBeforeIdleRejectsRetainedNonce1) {
    EXPECT_EXIT(check_retirement_before_idle(CoreType::AIV, AICORE_EXIT_NONCE_1), testing::ExitedWithCode(0), "");
}
TEST(ExitAckFreshnessRegression2520, CondNonceRejectsEveryOldExitEncodingWithoutAResponder) {
    for (uint32_t old : {AICORE_EXIT_NONCE_0, AICORE_EXIT_NONCE_1, uint32_t(AICORE_EXITED_VALUE)}) {
        alignas(64) std::array<uint8_t, 65536> regs{};
        AicoreTeardownControl control{};
        const AicoreExitTarget target{reinterpret_cast<uint64_t>(regs.data()), &control};
        platform_init_aicore_regs(target.reg_addr);
        write_reg(target.reg_addr, RegId::COND, old);
        bool released = true;
        EXPECT_EQ(platform_retire_aicore_group(&target, 1, 0, &released), -1);
        EXPECT_FALSE(released);
        EXPECT_NE(control.exit_request, old);
        EXPECT_EQ(control.post_close_release, 0U);
        EXPECT_EQ(read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    }
}

TEST(GmAckRetirement, InvalidAckAndLateAckDoNotClose) {
    alignas(64) std::array<uint8_t, 65536> regs{};
    AicoreTeardownControl gate{};
    alignas(64) uint32_t ack = UINT32_MAX;
    const AicoreExitTarget target{reinterpret_cast<uint64_t>(regs.data()), &gate, &ack};
    platform_init_aicore_regs(target.reg_addr);
    bool released = true;
    EXPECT_EQ(platform_retire_aicore_group(&target, 1, 0, &released), -1);
    EXPECT_FALSE(released);
    EXPECT_EQ(gate.exit_request, 0U);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    __atomic_store_n(&ack, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
    EXPECT_EQ(gate.post_close_release, 0U);
    EXPECT_EQ(read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
}

TEST(GmAckRetirement, PartialAckOnlyReleasesMatchingCore) {
    alignas(64) std::array<uint8_t, 65536> regs[2]{};
    AicoreTeardownControl gates[2]{};
    uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, 0};
    AicoreExitTarget targets[2] = {
        {reinterpret_cast<uint64_t>(regs[0].data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs[1].data()), &gates[1], &ack[1]}
    };
    for (auto &t : targets)
        platform_init_aicore_regs(t.reg_addr);
    bool released[2] = {};
    EXPECT_EQ(platform_retire_aicore_group(targets, 2, 0, released), -1);
    EXPECT_TRUE(released[0]);
    EXPECT_FALSE(released[1]);
    EXPECT_EQ(gates[0].post_close_release, AICORE_POST_CLOSE_RELEASE);
    EXPECT_EQ(gates[1].post_close_release, 0U);
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
}

#ifdef __linux__
void check_release_wait(CoreType type) {
    Runtime runtime;
    auto &gate = runtime.get_teardown_gates()[0];
    auto *report = &runtime.get_workers()[0];
    const auto target =
        startup_abort_target<AicoreExitTarget>(reinterpret_cast<uint64_t>(registers.data()), &gate, report);
    for (int iteration = 0; iteration < 3; ++iteration) {
        registers.fill(0);
        gate = {};
        aicore_invalidate_retired_report(report);
        store_register(RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
        store_register(RegId::DATA_MAIN_BASE, AICORE_EXIT_SIGNAL);
        if (!target.exit_ack) gate.exit_request = AICORE_EXIT_NONCE_0;
        auto *ack = target.exit_ack ? target.exit_ack : get_reg_ptr(target.reg_addr, RegId::COND);
        ReleasePollProbe probe{ack, target.exit_ack ? AICORE_EXIT_ACKNOWLEDGED : AICORE_EXIT_NONCE_0};
        std::thread worker([&] {
            release_poll_probe = &probe;
            aicore_execute(&runtime, 0, type);
            release_poll_probe = nullptr;
            std::lock_guard<std::mutex> lock(probe.mutex);
            probe.returned = true;
            probe.changed.notify_all();
        });
        std::unique_lock<std::mutex> lock(probe.mutex);
        auto await_poll = [&](unsigned visit) {
            if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                    return probe.visits >= visit || probe.returned;
                }))
                std::_Exit(51);
            if (probe.returned || probe.visits != visit) std::_Exit(52);
            if (__atomic_load_n(ack, __ATOMIC_ACQUIRE) != probe.expected ||
                load_register(RegId::FAST_PATH_ENABLE) != REG_SPR_FAST_PATH_OPEN)
                std::_Exit(53);
        };
        // No retirement owner has closed the window or published release.
        await_poll(1);
        if (__atomic_load_n(&gate.post_close_release, __ATOMIC_ACQUIRE) != 0) std::_Exit(54);
        constexpr uint32_t invalid_release = UINT32_MAX;
        __atomic_store_n(&gate.post_close_release, invalid_release, __ATOMIC_RELEASE);
        probe.resumed = 1;
        probe.changed.notify_all();
        await_poll(2);
        if (__atomic_load_n(&gate.post_close_release, __ATOMIC_ACQUIRE) != invalid_release) std::_Exit(55);

        CloseReadbackProbe readback{
            get_reg_ptr(target.reg_addr, RegId::FAST_PATH_ENABLE), &gate.post_close_release, invalid_release
        };
        close_readback_probe = &readback;
        if (target.exit_ack) {
            if (platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline()) != 0) std::_Exit(56);
        } else {
            write_reg(target.reg_addr, RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
            write_reg(target.reg_addr, RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
            (void)read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE);
            __atomic_store_n(&gate.post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELEASE);
        }
        close_readback_probe = nullptr;
        if (!readback.observed) std::_Exit(60);
        if (load_register(RegId::FAST_PATH_ENABLE) != REG_SPR_FAST_PATH_CLOSE ||
            load_register(RegId::DATA_MAIN_BASE) != AICPU_IDLE_TASK_ID ||
            __atomic_load_n(&gate.post_close_release, __ATOMIC_ACQUIRE) != AICORE_POST_CLOSE_RELEASE)
            std::_Exit(57);
        probe.resumed = 2;
        probe.changed.notify_all();
        if (!probe.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                return probe.returned;
            }))
            std::_Exit(58);
        lock.unlock();
        worker.join();
    }
    std::_Exit(0);
}
#endif

TEST(AicoreRetirementDeathTest, AicWaitsForMatchingReleaseAfterAck) {
#ifdef __linux__
    EXPECT_EXIT(check_release_wait(CoreType::AIC), testing::ExitedWithCode(0), "");
#else
    GTEST_SKIP() << "Requires GNU ld sched_yield wrapping on Linux";
#endif
}
TEST(AicoreRetirementDeathTest, AivWaitsForMatchingReleaseAfterAck) {
#ifdef __linux__
    EXPECT_EXIT(check_release_wait(CoreType::AIV), testing::ExitedWithCode(0), "");
#else
    GTEST_SKIP() << "Requires GNU ld sched_yield wrapping on Linux";
#endif
}

// Hold the executor after report publication but before it can observe EXIT.
void check_replay_before_idle(CoreType type) {
    Runtime runtime;
    auto &gate = runtime.get_teardown_gates()[0];
    auto &report = runtime.get_workers()[0];
    const auto target =
        startup_abort_target<AicoreExitTarget>(reinterpret_cast<uint64_t>(registers.data()), &gate, &report);
    registers.fill(0);
    if (target.exit_ack != nullptr) *target.exit_ack = AICORE_EXIT_ACKNOWLEDGED;
    else store_register(RegId::COND, AICORE_EXIT_NONCE_0);
    store_register(RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
    g_first_register_paused.store(false, std::memory_order_release);
    g_resume_first_register.store(false, std::memory_order_release);
    g_pause_first_register.store(true, std::memory_order_release);
    std::thread worker([&] {
        aicore_execute(&runtime, 0, type);
    });
    if (!wait_until(
            [&] {
                return g_first_register_paused.load(std::memory_order_acquire);
            },
            std::chrono::seconds(5)
        ))
        std::_Exit(41);
    if (!aicore_report_accepted(&report)) std::_Exit(42);
    if (target.exit_ack != nullptr && *target.exit_ack != 0) std::_Exit(44);
    bool released = true;
    const int rc = platform_retire_aicore_group(&target, 1, 0, &released);
    if (rc != -1 || released || gate.post_close_release != 0 ||
        load_register(RegId::FAST_PATH_ENABLE) != REG_SPR_FAST_PATH_OPEN)
        std::_Exit(43);
    std::_Exit(0);
}
TEST(AicoreFreshnessDeathTest, ReplayedAicRejectsRetainedAckBeforeIdle) {
    EXPECT_EXIT(check_replay_before_idle(CoreType::AIC), testing::ExitedWithCode(0), "");
}
TEST(AicoreFreshnessDeathTest, ReplayedAivRejectsRetainedAckBeforeIdle) {
    EXPECT_EXIT(check_replay_before_idle(CoreType::AIV), testing::ExitedWithCode(0), "");
}

TEST(AicoreRetirement, WavePipelinedClosesFastCoreBeforeSlowCoreAcksAndReleasesBothAfterDrain) {
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    AicoreTeardownControl gates[2]{};
    alignas(64) uint32_t ack[2] = {0, 0};
    const AicoreExitTarget targets[2] = {
        {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
    };
    for (const auto &t : targets)
        platform_init_aicore_regs(t.reg_addr);

    bool released[2]{};
    std::atomic<int32_t> rc{-2};
#ifdef __linux__
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), &gates[0].post_close_release, 0, false,
        get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), &gates[1].post_close_release, 0,
    };
#endif
    AicoreExitReadiness wave_readiness;
    wave_readiness.wave_close = true;
    std::thread retiring([&] {
#ifdef __linux__
        close_readback_probe = &readback;
#endif
        rc.store(
            platform_retire_aicore_group(targets, 2, platform_aicore_exit_deadline(), released, wave_readiness),
            std::memory_order_release
        );
#ifdef __linux__
        close_readback_probe = nullptr;
#endif
    });

    const bool both_signaled = wait_until(
        [&] {
            return read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE) == AICORE_EXIT_SIGNAL &&
                   read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE) == AICORE_EXIT_SIGNAL;
        },
        std::chrono::seconds(5)
    );
    EXPECT_TRUE(both_signaled);

    // Acknowledge only target 0: its window must close and be read back in wave 1
    // while target 1 stays open and neither post_close_release is written yet.
    __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
    EXPECT_TRUE(wait_until(
        [&] {
            return read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE) == REG_SPR_FAST_PATH_CLOSE &&
                   read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE) == AICPU_IDLE_TASK_ID;
        },
        std::chrono::seconds(5)
    ));
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);

    // Acknowledge target 1: trailing drain + both post_close_release stores complete.
    __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
    retiring.join();

    EXPECT_EQ(rc.load(std::memory_order_acquire), 0);
    EXPECT_TRUE(released[0]);
    EXPECT_TRUE(released[1]);
#ifdef __linux__
    EXPECT_TRUE(readback.observed);
    EXPECT_TRUE(readback.second_observed);
#endif
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
}

TEST(AicoreRetirement, WavePipelinedTimeoutLeavesUnackedWindowOpenAndReleasesAckedWave) {
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    AicoreTeardownControl gates[2]{};
    alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, 0};
    const AicoreExitTarget targets[2] = {
        {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
    };
    for (const auto &t : targets)
        platform_init_aicore_regs(t.reg_addr);

    bool released[2] = {false, true};
#ifdef __linux__
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), &gates[0].post_close_release, 0
    };
    close_readback_probe = &readback;
#endif
    AicoreExitReadiness wave_readiness;
    wave_readiness.wave_close = true;
    const int32_t rc = platform_retire_aicore_group(targets, 2, 0, released, wave_readiness);
#ifdef __linux__
    close_readback_probe = nullptr;
#endif

    EXPECT_EQ(rc, -1);
    EXPECT_TRUE(released[0]);
    EXPECT_FALSE(released[1]);
#ifdef __linux__
    EXPECT_TRUE(readback.observed);
#endif
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
    EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
}

TEST(AicoreRetirement, DefaultNonWaveCloseWaitsForAllAcksBeforeClosing) {
#ifdef __linux__
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    AicoreTeardownControl gates[2]{};
    // Pre-acknowledge core 0 before signaling so it is accepted on the first sweep,
    // while core 1 stays unacknowledged until two post-first-sweep polls complete.
    alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, 0};
    const AicoreExitTarget targets[2] = {
        {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
    };
    for (const auto &t : targets)
        platform_init_aicore_regs(t.reg_addr);

    bool released[2]{};
    std::atomic<int32_t> rc{-2};
    unsigned post_first_sweep_polls = 0;
    std::promise<void> observed_two_sweeps;
    std::promise<void> ack1_published;
    auto ack1_future = ack1_published.get_future().share();
    bool ack1_published_before_first_close = false;
    SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
        if (post_first_sweep_polls < 2) {
            EXPECT_EQ(__atomic_load_n(&ack[1], __ATOMIC_ACQUIRE), 0U);
        }
        if (++post_first_sweep_polls == 2) {
            observed_two_sweeps.set_value();
            EXPECT_EQ(ack1_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        }
        return 100;
    }};
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[0].post_close_release,
        0,
        false,
        get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[1].post_close_release,
        0,
        false,
        [&] {
            ack1_published_before_first_close =
                (__atomic_load_n(&ack[1], __ATOMIC_ACQUIRE) == AICORE_EXIT_ACKNOWLEDGED);
        },
    };
    std::thread retiring([&] {
        sys_cnt_probe = &clock_probe;
        close_readback_probe = &readback;
        rc.store(platform_retire_aicore_group(targets, 2, 1000, released), std::memory_order_release);
        close_readback_probe = nullptr;
        sys_cnt_probe = nullptr;
    });

    // With wave_close == false (default), acknowledging target 0 alone on first sweep
    // must NOT close its fast-path window before target 1 also acknowledges.
    EXPECT_EQ(observed_two_sweeps.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);

    __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
    ack1_published.set_value();
    retiring.join();

    EXPECT_EQ(rc.load(std::memory_order_acquire), 0);
    EXPECT_TRUE(ack1_published_before_first_close);
    EXPECT_TRUE(released[0]);
    EXPECT_TRUE(released[1]);
    EXPECT_TRUE(readback.observed);
    EXPECT_TRUE(readback.second_observed);
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, WavePipelinedTimesOutWhenCloseReadbackCrossesDeadline) {
#ifdef __linux__
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    AicoreTeardownControl gates[2]{};
    alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, 0};
    const AicoreExitTarget targets[2] = {
        {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
    };
    for (const auto &t : targets)
        platform_init_aicore_regs(t.reg_addr);

    constexpr uint64_t deadline = 200;
    uint64_t synthetic_now = 100;
    SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
        return synthetic_now;
    }};
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[0].post_close_release,
        0,
        false,
        get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[1].post_close_release,
        0,
        false,
        [&] {
            synthetic_now = deadline + 1;
            __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
        },
    };
    sys_cnt_probe = &clock_probe;
    close_readback_probe = &readback;
    bool released[2] = {false, true};
    AicoreExitReadiness wave_readiness;
    wave_readiness.wave_close = true;
    const int32_t rc = platform_retire_aicore_group(targets, 2, deadline, released, wave_readiness);
    close_readback_probe = nullptr;
    sys_cnt_probe = nullptr;

    EXPECT_EQ(rc, -1);
    EXPECT_TRUE(readback.observed);
    EXPECT_FALSE(readback.second_observed);
    EXPECT_TRUE(released[0]);
    EXPECT_FALSE(released[1]);
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
    EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
    EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, WavePipelinedSecondWaveSucceedsBeforeDeadline) {
#ifdef __linux__
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    AicoreTeardownControl gates[2]{};
    alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, 0};
    const AicoreExitTarget targets[2] = {
        {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
    };
    for (const auto &t : targets)
        platform_init_aicore_regs(t.reg_addr);

    constexpr uint64_t deadline = 200;
    uint64_t synthetic_now = 100;
    SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
        return synthetic_now;
    }};
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[0].post_close_release,
        0,
        false,
        get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[1].post_close_release,
        0,
        false,
        [&] {
            synthetic_now = deadline - 10;
            __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
        },
    };
    sys_cnt_probe = &clock_probe;
    close_readback_probe = &readback;
    bool released[2]{};
    AicoreExitReadiness wave_readiness;
    wave_readiness.wave_close = true;
    const int32_t rc = platform_retire_aicore_group(targets, 2, deadline, released, wave_readiness);
    close_readback_probe = nullptr;
    sys_cnt_probe = nullptr;

    EXPECT_EQ(rc, 0);
    EXPECT_TRUE(readback.observed);
    EXPECT_TRUE(readback.second_observed);
    EXPECT_TRUE(released[0]);
    EXPECT_TRUE(released[1]);
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, WavePipelinedFinalWaveSucceedsEvenIfCloseReadbackCrossesDeadline) {
#ifdef __linux__
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    AicoreTeardownControl gates[2]{};
    alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, AICORE_EXIT_ACKNOWLEDGED};
    const AicoreExitTarget targets[2] = {
        {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
    };
    for (const auto &t : targets)
        platform_init_aicore_regs(t.reg_addr);

    constexpr uint64_t deadline = 200;
    uint64_t synthetic_now = 100;
    SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
        return synthetic_now;
    }};
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[0].post_close_release,
        0,
        false,
        get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE),
        &gates[1].post_close_release,
        0,
        false,
        [&] {
            synthetic_now = deadline + 50;
        },
    };
    sys_cnt_probe = &clock_probe;
    close_readback_probe = &readback;
    bool released[2]{};
    AicoreExitReadiness wave_readiness;
    wave_readiness.wave_close = true;
    const int32_t rc = platform_retire_aicore_group(targets, 2, deadline, released, wave_readiness);
    close_readback_probe = nullptr;
    sys_cnt_probe = nullptr;

    EXPECT_EQ(rc, 0);
    EXPECT_TRUE(readback.observed);
    EXPECT_TRUE(readback.second_observed);
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_TRUE(released[i]);
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentSignalsLateTargetsUnderSharedDeadline) {
#ifdef __linux__
    for (bool wave_close : {true, false}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {0, AICORE_EXIT_ACKNOWLEDGED};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {0, nullptr, nullptr},
        };
        platform_init_aicore_regs(targets[0].reg_addr);
        platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

        constexpr uint64_t deadline = 200;
        unsigned sys_cnt_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            return (++sys_cnt_calls <= 3) ? 100 : (deadline + 50);
        }};
        struct EnrollState {
            uint64_t reg1;
            AicoreTeardownControl *gate1;
            volatile uint32_t *ack1;
            int polls = 0;
            bool first_closing = true;
            bool last_closing = false;
        } enroll_state{reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], 0, true, false};
        auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                          AicoreExitEnrollOut *) -> size_t {
            auto *st = static_cast<EnrollState *>(ctx);
            const int poll_idx = st->polls++;
            if (poll_idx == 0) st->first_closing = closing;
            st->last_closing = closing;
            if (poll_idx == 0 && cur_count == 1 && max_add >= 1) {
                buf[1] = {st->reg1, st->gate1, st->ack1};
                return 1;
            }
            return 0;
        };

        size_t final_count = 0;
        bool released[2] = {true, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = wave_close;
        readiness.enroll = {&enroll_state, poll_fn, targets, 2, &final_count};

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 1, deadline, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1);
        EXPECT_FALSE(enroll_state.first_closing);
        EXPECT_TRUE(enroll_state.last_closing);
        EXPECT_EQ(final_count, 2u);
        EXPECT_FALSE(released[0]);
        EXPECT_TRUE(released[1]);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentAbortDisablesWaveCloseForSubsequentWaves) {
#ifdef __linux__
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs2{};
    AicoreTeardownControl gates[3]{};
    alignas(64) uint32_t ack[3] = {AICORE_EXIT_ACKNOWLEDGED, 0, 0};
    AicoreExitTarget targets[3] = {
        {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
        {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
        {0, nullptr, nullptr},
    };
    platform_init_aicore_regs(targets[0].reg_addr);
    platform_init_aicore_regs(targets[1].reg_addr);
    platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs2.data()));

    SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
        return 100;
    }};
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), &gates[0].post_close_release, 0, false,
        get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), &gates[1].post_close_release, 0, false,
    };
    struct AbortEnrollState {
        uint64_t reg1;
        uint64_t reg2;
        AicoreTeardownControl *gate1;
        AicoreTeardownControl *gate2;
        volatile uint32_t *ack2;
        uint32_t *ack1;
        uint32_t *ack2_mut;
        int polls = 0;
        bool observed_deferred_close = false;
    } state{
        targets[1].reg_addr,
        reinterpret_cast<uint64_t>(regs2.data()),
        &gates[1],
        &gates[2],
        &ack[2],
        &ack[1],
        &ack[2],
        0,
        false,
    };
    auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool,
                      AicoreExitEnrollOut *out) -> size_t {
        auto *st = static_cast<AbortEnrollState *>(ctx);
        const int poll_idx = st->polls++;
        if (poll_idx == 0 && cur_count == 2 && max_add >= 1) {
            // Wave 1 closed target 0. Disable wave_close before acknowledging
            // target 1 while keeping target 2 un-ACKed so wave 2 finishes with
            // remaining == 1.
            out->stop_wave_close = true;
            buf[2] = {st->reg2, st->gate2, st->ack2};
            __atomic_store_n(st->ack1, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
            return 1;
        }
        if (poll_idx == 1) {
            // Wave 2 polled target 1's ACK while target 2 kept remaining == 1.
            // Target 1 must still have an open window and unreleased gate.
            EXPECT_EQ(
                __atomic_load_n(get_reg_ptr(st->reg1, RegId::FAST_PATH_ENABLE), __ATOMIC_ACQUIRE),
                REG_SPR_FAST_PATH_OPEN
            );
            EXPECT_EQ(
                __atomic_load_n(get_reg_ptr(st->reg1, RegId::DATA_MAIN_BASE), __ATOMIC_ACQUIRE), AICORE_EXIT_SIGNAL
            );
            EXPECT_EQ(__atomic_load_n(&st->gate1->post_close_release, __ATOMIC_ACQUIRE), 0U);
            st->observed_deferred_close = true;
            __atomic_store_n(st->ack2_mut, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
        }
        return 0;
    };

    size_t final_count = 0;
    bool released[3]{};
    AicoreExitReadiness readiness;
    readiness.wave_close = true;
    readiness.enroll = {&state, poll_fn, targets, 3, &final_count};

    sys_cnt_probe = &clock_probe;
    close_readback_probe = &readback;
    const int32_t rc = platform_retire_aicore_group(targets, 2, 500, released, readiness);
    close_readback_probe = nullptr;
    sys_cnt_probe = nullptr;

    EXPECT_EQ(rc, 0);
    EXPECT_EQ(final_count, 3u);
    EXPECT_TRUE(state.observed_deferred_close);
    EXPECT_TRUE(readback.observed);
    EXPECT_TRUE(readback.second_observed);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(released[i]);
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentLateBatchRetainsOwnDeadlineAfterEarlierBatchAcks) {
#ifdef __linux__
    for (bool wave_close : {true, false}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {0, 0};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {0, nullptr, nullptr},
        };
        platform_init_aicore_regs(targets[0].reg_addr);
        platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

        constexpr uint64_t initial_deadline = 1000;
        unsigned tick_step = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            switch (tick_step++) {
            case 0:
                return 400;
            case 1:
                __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 700;
            case 2:
                return 700;
            case 3:
                return 1001;
            default:
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 1100;
            }
        }};
        struct LateBatchState {
            uint64_t reg1;
            AicoreTeardownControl *gate1;
            uint32_t *ack1;
            int polls = 0;
            bool saw_closing = false;
        } enroll_state{reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], 0, false};
        auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                          AicoreExitEnrollOut *out) -> size_t {
            auto *st = static_cast<LateBatchState *>(ctx);
            if (closing) st->saw_closing = true;
            if (st->polls++ == 0 && cur_count == 1 && max_add >= 1) {
                buf[1] = {st->reg1, st->gate1, st->ack1};
                out->added_deadline = 1400;
                return 1;
            }
            return 0;
        };

        size_t final_count = 0;
        bool released[2] = {false, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = wave_close;
        readiness.enroll = {&enroll_state, poll_fn, targets, 2, &final_count};

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 1, initial_deadline, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, 0);
        EXPECT_FALSE(enroll_state.saw_closing);
        EXPECT_EQ(final_count, 2u);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_TRUE(released[i]);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentTimeoutExpiresOverdueTargetAndClosesWithFreshStragglerDeadline) {
#ifdef __linux__
    for (bool wave_close : {true, false}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs2{};
        AicoreTeardownControl gates[3]{};
        alignas(64) uint32_t ack[3] = {0, 0, 0};
        AicoreExitTarget targets[3] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {0, nullptr, nullptr},
            {0, nullptr, nullptr},
        };
        platform_init_aicore_regs(targets[0].reg_addr);
        platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));
        platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs2.data()));

        constexpr uint64_t initial_deadline = 1000;
        unsigned tick_step = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            if (tick_step == 0) {
                ++tick_step;
                return 400;
            }
            if (tick_step == 1) {
                ++tick_step;
                return 1001;
            }
            ++tick_step;
            return 1100;
        }};
        struct ExpiryState {
            uint64_t reg1;
            uint64_t reg2;
            AicoreTeardownControl *gate1;
            AicoreTeardownControl *gate2;
            uint32_t *ack0;
            uint32_t *ack1;
            uint32_t *ack2;
            int polls = 0;
            int closing_calls = 0;
        } state{
            reinterpret_cast<uint64_t>(regs1.data()),
            reinterpret_cast<uint64_t>(regs2.data()),
            &gates[1],
            &gates[2],
            &ack[0],
            &ack[1],
            &ack[2],
            0,
            0,
        };
        auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                          AicoreExitEnrollOut *out) -> size_t {
            auto *st = static_cast<ExpiryState *>(ctx);
            const int call = st->polls++;
            if (!closing && call == 0 && cur_count == 1 && max_add >= 1) {
                buf[1] = {st->reg1, st->gate1, st->ack1};
                out->added_deadline = 1400;
                return 1;
            }
            if (closing) {
                ++st->closing_calls;
                out->stop_wave_close = true;
                buf[2] = {st->reg2, st->gate2, st->ack2};
                out->added_deadline = 2001;
                // Simulate late ACK on already-expired target 0 together with ACKs on live targets 1 and 2.
                __atomic_store_n(st->ack0, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                __atomic_store_n(st->ack1, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                __atomic_store_n(st->ack2, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 1;
            }
            return 0;
        };

        size_t final_count = 0;
        bool released[3] = {true, false, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = wave_close;
        readiness.enroll = {&state, poll_fn, targets, 3, &final_count};

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 1, initial_deadline, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1);
        EXPECT_EQ(state.closing_calls, 1);
        EXPECT_EQ(final_count, 3u);
        EXPECT_FALSE(released[0]);
        EXPECT_TRUE(released[1]);
        EXPECT_TRUE(released[2]);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
        for (size_t i = 1; i < 3; ++i) {
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentRejectsInvalidConfigAndStopsOnInvalidAdd) {
#ifdef __linux__
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
    alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
    AicoreTeardownControl gates[2]{};
    alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, AICORE_EXIT_ACKNOWLEDGED};
    auto noop_poll = [](void *, AicoreExitTarget *, size_t, size_t, bool, AicoreExitEnrollOut *) -> size_t {
        return 0;
    };
    auto noop_ready = [](const void *, size_t) -> bool {
        return true;
    };

    // 1. Config rejections clear `released[]` and return -1 before touching hardware.
    {
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {0, nullptr, nullptr},
        };
        AicoreExitTarget other_buf[2] = {targets[0], targets[1]};
        platform_init_aicore_regs(targets[0].reg_addr);
        size_t final_count = 99;
        bool released[2] = {true, true};
        AicoreExitReadiness r;

        // Mismatched targets pointer
        r.enroll = {nullptr, noop_poll, other_buf, 2, &final_count};
        EXPECT_EQ(platform_retire_aicore_group(targets, 1, 500, released, r), -1);
        EXPECT_FALSE(released[0]);
        EXPECT_FALSE(released[1]);
        EXPECT_EQ(final_count, 1u);

        // capacity < count (zero capacity must not touch released[])
        released[0] = true;
        final_count = 99;
        r.enroll = {nullptr, noop_poll, targets, 0, &final_count};
        EXPECT_EQ(platform_retire_aicore_group(targets, 1, 500, released, r), -1);
        EXPECT_TRUE(released[0]);
        EXPECT_EQ(final_count, 0u);

        // count > capacity > 0: only `capacity` entries of released[] are cleared (canary stays untouched)
        released[0] = true;
        released[1] = true;
        final_count = 99;
        r.enroll = {nullptr, noop_poll, targets, 1, &final_count};
        EXPECT_EQ(platform_retire_aicore_group(targets, 2, 500, released, r), -1);
        EXPECT_FALSE(released[0]);
        EXPECT_TRUE(released[1]);
        EXPECT_EQ(final_count, 1u);

        // capacity > PLATFORM_MAX_CORES (bounded zero-fill of at most PLATFORM_MAX_CORES entries)
        std::array<bool, PLATFORM_MAX_CORES + 2> released_big;
        released_big.fill(true);
        r.enroll = {nullptr, noop_poll, targets, PLATFORM_MAX_CORES + 1, &final_count};
        EXPECT_EQ(platform_retire_aicore_group(targets, 1, 500, released_big.data(), r), -1);
        for (size_t i = 0; i < PLATFORM_MAX_CORES; ++i) {
            EXPECT_FALSE(released_big[i]);
        }
        EXPECT_TRUE(released_big[PLATFORM_MAX_CORES]);
        EXPECT_TRUE(released_big[PLATFORM_MAX_CORES + 1]);

        // final_count == nullptr
        released[0] = true;
        r.enroll = {nullptr, noop_poll, targets, 2, nullptr};
        EXPECT_EQ(platform_retire_aicore_group(targets, 1, 500, released, r), -1);
        EXPECT_FALSE(released[0]);

        // ready != nullptr paired with enroll.poll != nullptr
        released[0] = true;
        r.ready = noop_ready;
        r.enroll = {nullptr, noop_poll, targets, 2, &final_count};
        EXPECT_EQ(platform_retire_aicore_group(targets, 1, 500, released, r), -1);
        EXPECT_FALSE(released[0]);

        // Nonce target paired with enroll.poll != nullptr
        AicoreExitTarget nonce_target[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], nullptr},
            {0, nullptr, nullptr},
        };
        released[0] = true;
        r.ready = nullptr;
        r.enroll = {nullptr, noop_poll, nonce_target, 2, &final_count};
        EXPECT_EQ(platform_retire_aicore_group(nonce_target, 1, 500, released, r), -1);
        EXPECT_FALSE(released[0]);
    }

    // 2. Runtime invalid_add (`added > max_add` and invalid appended target) sets rc=-1 and halts re-polling.
    for (bool wave_close : {true, false}) {
        for (int bad_mode : {0, 1, 2, 3}) {
            gates[0] = {};
            gates[1] = {};
            ack[0] = 0;
            ack[1] = AICORE_EXIT_ACKNOWLEDGED;
            AicoreExitTarget targets[2] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {0, nullptr, nullptr},
            };
            platform_init_aicore_regs(targets[0].reg_addr);
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

            unsigned clock_calls = 0;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                if (clock_calls++ == 1) {
                    __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                }
                return 100;
            }};
            struct BadPollState {
                int bad_mode;
                uint64_t reg1;
                AicoreTeardownControl *gate1;
                uint32_t *ack1;
                int calls = 0;
            } state{bad_mode, reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], 0};

            auto bad_poll = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool,
                               AicoreExitEnrollOut *) -> size_t {
                auto *st = static_cast<BadPollState *>(ctx);
                ++st->calls;
                if (st->bad_mode == 0) return max_add + 1;
                buf[cur_count] = {
                    st->bad_mode == 1 ? 0 : st->reg1,
                    st->bad_mode == 3 ? nullptr : st->gate1,
                    st->bad_mode == 2 ? nullptr : st->ack1,
                };
                return 1;
            };

            size_t final_count = 99;
            bool released[2] = {false, true};
            AicoreExitReadiness r;
            r.wave_close = wave_close;
            r.enroll = {&state, bad_poll, targets, 2, &final_count};

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 500, released, r);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close << " bad_mode=" << bad_mode;
            EXPECT_EQ(state.calls, 1) << "wave_close=" << wave_close << " bad_mode=" << bad_mode;
            EXPECT_EQ(final_count, 1u);
            EXPECT_TRUE(released[0]);
            EXPECT_FALSE(released[1]);
            EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
            EXPECT_EQ(
                read_reg(reinterpret_cast<uint64_t>(regs1.data()), RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN
            );
            EXPECT_EQ(read_reg(reinterpret_cast<uint64_t>(regs1.data()), RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentPostEnrollExpiryRejectsLateAckFromPreExistingTarget) {
#ifdef __linux__
    for (bool wave_close : {true, false}) {
        // Sub-case A: pre-existing target crosses deadline during closing=false
        // enrollment before its next ACK poll and its late ACK is rejected.
        {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs2{};
            AicoreTeardownControl gates[3]{};
            alignas(64) uint32_t ack[3] = {0, 0, 0};
            AicoreExitTarget targets[3] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {0, nullptr, nullptr},
                {0, nullptr, nullptr},
            };
            platform_init_aicore_regs(targets[0].reg_addr);
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs2.data()));

            uint64_t synthetic_now = 999;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                return synthetic_now;
            }};
            struct PostEnrollAState {
                uint64_t reg1;
                uint64_t reg2;
                AicoreTeardownControl *gate1;
                AicoreTeardownControl *gate2;
                uint32_t *ack0;
                uint32_t *ack1;
                uint32_t *ack2;
                uint64_t *now;
                int closing_calls = 0;
            } state{
                reinterpret_cast<uint64_t>(regs1.data()),
                reinterpret_cast<uint64_t>(regs2.data()),
                &gates[1],
                &gates[2],
                &ack[0],
                &ack[1],
                &ack[2],
                &synthetic_now,
                0,
            };
            auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                              AicoreExitEnrollOut *out) -> size_t {
                auto *st = static_cast<PostEnrollAState *>(ctx);
                if (!closing && cur_count == 1 && max_add >= 1) {
                    buf[1] = {st->reg1, st->gate1, st->ack1};
                    out->added_deadline = 2001;
                    *st->now = 1001;
                    __atomic_store_n(st->ack0, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    __atomic_store_n(st->ack1, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 1;
                }
                if (closing && cur_count == 2 && max_add >= 1) {
                    ++st->closing_calls;
                    buf[2] = {st->reg2, st->gate2, st->ack2};
                    out->added_deadline = 2500;
                    __atomic_store_n(st->ack2, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 1;
                }
                return 0;
            };

            size_t final_count = 0;
            bool released[3] = {true, false, false};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            readiness.enroll = {&state, poll_fn, targets, 3, &final_count};

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
            EXPECT_EQ(state.closing_calls, 1);
            EXPECT_EQ(final_count, 3u);
            EXPECT_FALSE(released[0]);
            EXPECT_TRUE(released[1]);
            EXPECT_TRUE(released[2]);
            EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
            EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
            EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
            for (size_t i = 1; i < 3; ++i) {
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
                EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
            }
        }

        // Sub-case B: target 1 crosses deadline during closing=true enrollment
        // triggered by target 0 expiry and its late ACK is rejected.
        {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs2{};
            AicoreTeardownControl gates[3]{};
            alignas(64) uint32_t ack[3] = {0, 0, 0};
            AicoreExitTarget targets[3] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {0, nullptr, nullptr},
                {0, nullptr, nullptr},
            };
            platform_init_aicore_regs(targets[0].reg_addr);
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs2.data()));

            // Phase 1: pre-closing clock triggers expiry of target 0 (1000) while target 1
            // (deadline 1002 via initial closing=false step) stays live until closing=true advances
            // synthetic_now past 1002 and injects late ack[1].
            uint64_t synthetic_now = 999;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                return synthetic_now;
            }};
            struct PostEnrollBState {
                uint64_t reg1;
                uint64_t reg2;
                AicoreTeardownControl *gate1;
                AicoreTeardownControl *gate2;
                uint32_t *ack1;
                uint32_t *ack2;
                uint64_t *now;
                int non_closing_calls = 0;
                int closing_calls = 0;
            } state{
                reinterpret_cast<uint64_t>(regs1.data()),
                reinterpret_cast<uint64_t>(regs2.data()),
                &gates[1],
                &gates[2],
                &ack[1],
                &ack[2],
                &synthetic_now,
                0,
                0,
            };
            auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                              AicoreExitEnrollOut *out) -> size_t {
                auto *st = static_cast<PostEnrollBState *>(ctx);
                if (!closing) {
                    if (st->non_closing_calls++ == 0 && cur_count == 1 && max_add >= 1) {
                        buf[1] = {st->reg1, st->gate1, st->ack1};
                        out->added_deadline = 1002;
                        return 1;
                    }
                    *st->now = 1001;
                    return 0;
                }
                ++st->closing_calls;
                if (cur_count == 2 && max_add >= 1) {
                    buf[2] = {st->reg2, st->gate2, st->ack2};
                    out->added_deadline = 2005;
                    *st->now = 1003;
                    __atomic_store_n(st->ack1, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    __atomic_store_n(st->ack2, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 1;
                }
                return 0;
            };

            size_t final_count = 0;
            bool released[3] = {true, true, false};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            readiness.enroll = {&state, poll_fn, targets, 3, &final_count};

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
            EXPECT_EQ(state.closing_calls, 1);
            EXPECT_EQ(final_count, 3u);
            EXPECT_FALSE(released[0]);
            EXPECT_FALSE(released[1]);
            EXPECT_TRUE(released[2]);
            for (size_t i = 0; i < 2; ++i) {
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
                EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), 0U);
            }
            EXPECT_EQ(read_reg(targets[2].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[2].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[2].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }

        // Sub-case C: pre-existing target crosses deadline during closing=false
        // callback that returns 0 (added == 0); late ACK must still be rejected.
        {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            AicoreTeardownControl gates[1]{};
            alignas(64) uint32_t ack[1] = {0};
            AicoreExitTarget targets[1] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            };
            platform_init_aicore_regs(targets[0].reg_addr);

            uint64_t synthetic_now = 999;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                return synthetic_now;
            }};
            struct NoAddExpiryState {
                uint32_t *ack0;
                uint64_t *now;
                int closing_calls = 0;
            } state{&ack[0], &synthetic_now, 0};
            auto poll_fn = [](void *ctx, AicoreExitTarget *, size_t, size_t, bool closing,
                              AicoreExitEnrollOut *) -> size_t {
                auto *st = static_cast<NoAddExpiryState *>(ctx);
                if (!closing) {
                    *st->now = 1001;
                    __atomic_store_n(st->ack0, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 0;
                }
                ++st->closing_calls;
                return 0;
            };

            size_t final_count = 0;
            bool released[1] = {true};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            readiness.enroll = {&state, poll_fn, targets, 1, &final_count};

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
            EXPECT_EQ(state.closing_calls, 1);
            EXPECT_EQ(final_count, 1u);
            EXPECT_FALSE(released[0]);
            EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
            EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
            EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
        }

        // Sub-case D: same-iteration non-closing enrollment adds B (deadline 1002)
        // when A (deadline 1000) expires in post_now and immediately enters
        // closing=true enrollment for C; B crosses 1002 during C's closing=true
        // callback and its late ACK must be rejected while C releases cleanly.
        {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs2{};
            AicoreTeardownControl gates[3]{};
            alignas(64) uint32_t ack[3] = {0, 0, 0};
            AicoreExitTarget targets[3] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {0, nullptr, nullptr},
                {0, nullptr, nullptr},
            };
            platform_init_aicore_regs(targets[0].reg_addr);
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs2.data()));

            uint64_t synthetic_now = 999;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                return synthetic_now;
            }};
            struct SameIterClosingState {
                uint64_t reg1;
                uint64_t reg2;
                AicoreTeardownControl *gate1;
                AicoreTeardownControl *gate2;
                uint32_t *ack1;
                uint32_t *ack2;
                uint64_t *now;
                int non_closing_calls = 0;
                int closing_calls = 0;
            } state{
                reinterpret_cast<uint64_t>(regs1.data()),
                reinterpret_cast<uint64_t>(regs2.data()),
                &gates[1],
                &gates[2],
                &ack[1],
                &ack[2],
                &synthetic_now,
                0,
                0,
            };
            auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                              AicoreExitEnrollOut *out) -> size_t {
                auto *st = static_cast<SameIterClosingState *>(ctx);
                if (!closing) {
                    if (st->non_closing_calls++ == 0 && cur_count == 1 && max_add >= 1) {
                        buf[1] = {st->reg1, st->gate1, st->ack1};
                        out->added_deadline = 1002;
                        *st->now = 1001;
                        return 1;
                    }
                    return 0;
                }
                ++st->closing_calls;
                if (cur_count == 2 && max_add >= 1) {
                    buf[2] = {st->reg2, st->gate2, st->ack2};
                    out->added_deadline = 2005;
                    *st->now = 1003;
                    __atomic_store_n(st->ack1, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    __atomic_store_n(st->ack2, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 1;
                }
                return 0;
            };

            size_t final_count = 0;
            bool released[3] = {true, true, false};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            readiness.enroll = {&state, poll_fn, targets, 3, &final_count};

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
            EXPECT_EQ(state.closing_calls, 1);
            EXPECT_EQ(final_count, 3u);
            EXPECT_FALSE(released[0]);
            EXPECT_FALSE(released[1]);
            EXPECT_TRUE(released[2]);
            for (size_t i = 0; i < 2; ++i) {
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
                EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), 0U);
            }
            EXPECT_EQ(read_reg(targets[2].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[2].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[2].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }

        // Sub-case E: non-closing added target that is already past its own added_deadline
        // at post_now must expire rather than be released via unpolled exit_ack inspection.
        {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            AicoreTeardownControl gates[2]{};
            alignas(64) uint32_t ack[2] = {0, 0};
            AicoreExitTarget targets[2] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {0, nullptr, nullptr},
            };
            platform_init_aicore_regs(targets[0].reg_addr);
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

            uint64_t synthetic_now = 999;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                return synthetic_now;
            }};
            struct PostEnrollEState {
                uint64_t reg1;
                AicoreTeardownControl *gate1;
                uint32_t *ack1;
                uint64_t *now;
                int non_closing_calls = 0;
                int closing_calls = 0;
            } state{reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], &synthetic_now, 0, 0};
            auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                              AicoreExitEnrollOut *out) -> size_t {
                auto *st = static_cast<PostEnrollEState *>(ctx);
                if (!closing) {
                    if (st->non_closing_calls++ == 0 && cur_count == 1 && max_add >= 1) {
                        buf[1] = {st->reg1, st->gate1, st->ack1};
                        out->added_deadline = 1002;
                        *st->now = 1003;
                        __atomic_store_n(st->ack1, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                        return 1;
                    }
                    return 0;
                }
                ++st->closing_calls;
                return 0;
            };

            size_t final_count = 0;
            bool released[2] = {true, true};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            readiness.enroll = {&state, poll_fn, targets, 2, &final_count};

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
            EXPECT_EQ(state.closing_calls, 1);
            EXPECT_EQ(final_count, 2u);
            for (size_t i = 0; i < 2; ++i) {
                EXPECT_FALSE(released[i]);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
                EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), 0U);
            }
        }

        // Sub-case F: closing-enrolled target that is already past its own added_deadline
        // at closing post_now must expire instead of being polled or released on the next pass.
        {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            AicoreTeardownControl gates[2]{};
            alignas(64) uint32_t ack[2] = {0, 0};
            AicoreExitTarget targets[2] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {0, nullptr, nullptr},
            };
            platform_init_aicore_regs(targets[0].reg_addr);
            platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

            uint64_t synthetic_now = 1001;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                return synthetic_now;
            }};
            struct PostEnrollFState {
                uint64_t reg1;
                AicoreTeardownControl *gate1;
                uint32_t *ack1;
                uint64_t *now;
                int non_closing_calls = 0;
                int closing_calls = 0;
            } state{reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], &synthetic_now, 0, 0};
            auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                              AicoreExitEnrollOut *out) -> size_t {
                auto *st = static_cast<PostEnrollFState *>(ctx);
                if (!closing) {
                    ++st->non_closing_calls;
                    return 0;
                }
                ++st->closing_calls;
                if (cur_count == 1 && max_add >= 1) {
                    buf[1] = {st->reg1, st->gate1, st->ack1};
                    out->added_deadline = 1002;
                    *st->now = 1003;
                    __atomic_store_n(st->ack1, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 1;
                }
                return 0;
            };

            size_t final_count = 0;
            bool released[2] = {true, true};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            readiness.enroll = {&state, poll_fn, targets, 2, &final_count};

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
            EXPECT_EQ(state.non_closing_calls, 0);
            EXPECT_EQ(state.closing_calls, 1);
            EXPECT_EQ(final_count, 2u);
            for (size_t i = 0; i < 2; ++i) {
                EXPECT_FALSE(released[i]);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
                EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), 0U);
            }
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentStopEnrollHaltsFurtherPollsWhileKeepingPerTargetDeadlines) {
#ifdef __linux__
    for (bool wave_close : {true, false}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {0, 0};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {0, nullptr, nullptr},
        };
        platform_init_aicore_regs(targets[0].reg_addr);
        platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

        uint64_t synthetic_now = 999;
        unsigned clock_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            // Poll 0 post_now stays 999; subsequent loop iterations advance past target 0's deadline (1000)
            // then allow target 1 to acknowledge before 1500.
            ++clock_calls;
            if (clock_calls == 1) return 999;
            if (clock_calls == 2) return 999;
            if (clock_calls == 3) {
                synthetic_now = 1001;
                return synthetic_now;
            }
            if (clock_calls >= 4) {
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                synthetic_now = 1200;
            }
            return synthetic_now;
        }};
        struct StopEnrollState {
            uint64_t reg1;
            AicoreTeardownControl *gate1;
            uint32_t *ack1;
            int poll_calls = 0;
        } state{reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], 0};
        auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool,
                          AicoreExitEnrollOut *out) -> size_t {
            auto *st = static_cast<StopEnrollState *>(ctx);
            ++st->poll_calls;
            if (st->poll_calls == 1 && cur_count == 1 && max_add >= 1) {
                buf[1] = {st->reg1, st->gate1, st->ack1};
                out->added_deadline = 1500;
                out->stop_enroll = true;
                return 1;
            }
            return 0;
        };

        size_t final_count = 0;
        bool released[2] = {true, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = wave_close;
        readiness.enroll = {&state, poll_fn, targets, 2, &final_count};

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
        EXPECT_EQ(state.poll_calls, 1);
        EXPECT_EQ(final_count, 2u);
        EXPECT_FALSE(released[0]);
        EXPECT_TRUE(released[1]);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentRejectsLateAckArrivingAfterStopEnrollPastTargetDeadline) {
#ifdef __linux__
    // Sub-case 1: even when both targets write ACK before the next sweep, if the
    // read clock shows target 0's per-target deadline (1000) has passed while target 1
    // (1500) is still live after `stop_enroll`, target 0 must time out without closing
    // or releasing, while target 1 retires cleanly (wave and non-wave paths).
    for (bool wave_close : {true, false}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {0, 0};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {0, nullptr, nullptr},
        };
        platform_init_aicore_regs(targets[0].reg_addr);
        platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

        unsigned clock_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            ++clock_calls;
            if (clock_calls == 1) return 999;
            if (clock_calls == 2) {
                __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 999;
            }
            return 1003;
        }};
        struct LateAckState {
            uint64_t reg1;
            AicoreTeardownControl *gate1;
            uint32_t *ack1;
            int poll_calls = 0;
        } state{reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], 0};
        auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool,
                          AicoreExitEnrollOut *out) -> size_t {
            auto *st = static_cast<LateAckState *>(ctx);
            ++st->poll_calls;
            if (st->poll_calls == 1 && cur_count == 1 && max_add >= 1) {
                buf[1] = {st->reg1, st->gate1, st->ack1};
                out->added_deadline = 1500;
                out->stop_enroll = true;
                return 1;
            }
            return 0;
        };

        size_t final_count = 0;
        bool released[2] = {true, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = wave_close;
        readiness.enroll = {&state, poll_fn, targets, 2, &final_count};

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
        EXPECT_EQ(state.poll_calls, 1);
        EXPECT_EQ(final_count, 2u);
        EXPECT_FALSE(released[0]);
        EXPECT_TRUE(released[1]);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }

    // Sub-case 2: an ACK observed on time at t=999 remains accepted and closes cleanly
    // even if MMIO close readback advances the clock past deadline (t=1003) on wave_close=true.
    {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {0, 0};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {0, nullptr, nullptr},
        };
        platform_init_aicore_regs(targets[0].reg_addr);
        platform_init_aicore_regs(reinterpret_cast<uint64_t>(regs1.data()));

        uint64_t synthetic_now = 999;
        unsigned clock_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            if (++clock_calls == 2) {
                __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
            }
            return synthetic_now;
        }};
        CloseReadbackProbe readback{
            get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE),
            &gates[0].post_close_release,
            0,
            false,
            get_reg_ptr(reinterpret_cast<uint64_t>(regs1.data()), RegId::FAST_PATH_ENABLE),
            &gates[1].post_close_release,
            0,
            false,
            [&] {
                synthetic_now = 1003;
            },
        };
        struct TimelyEnrollState {
            uint64_t reg1;
            AicoreTeardownControl *gate1;
            uint32_t *ack1;
            int poll_calls = 0;
        } state{reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1], 0};
        auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool,
                          AicoreExitEnrollOut *out) -> size_t {
            auto *st = static_cast<TimelyEnrollState *>(ctx);
            ++st->poll_calls;
            if (st->poll_calls == 1 && cur_count == 1 && max_add >= 1) {
                buf[1] = {st->reg1, st->gate1, st->ack1};
                out->added_deadline = 1500;
                out->stop_enroll = true;
                return 1;
            }
            return 0;
        };

        size_t final_count = 0;
        bool released[2] = {false, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = true;
        readiness.enroll = {&state, poll_fn, targets, 2, &final_count};

        sys_cnt_probe = &clock_probe;
        close_readback_probe = &readback;
        const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
        close_readback_probe = nullptr;
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(readback.observed);
        EXPECT_EQ(state.poll_calls, 1);
        EXPECT_EQ(final_count, 2u);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_TRUE(released[i]);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, LateAckPastDeadlineRejectedConsistentlyAcrossFixedAndDynamicPaths) {
#ifdef __linux__
    // Sub-case A: sweep 0 observes t=999 with target un-ACKed; ACK writes before sweep 1,
    // which runs at t=1002 > deadline (1000). Both fixed-batch and dynamic-enrollment
    // paths (and both wave/non-wave modes) must reject the late ACK and keep window OPEN.
    for (bool wave_close : {true, false}) {
        for (bool use_enroll : {false, true}) {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            AicoreTeardownControl gate0{};
            alignas(64) uint32_t ack0 = 0;
            AicoreExitTarget target{reinterpret_cast<uint64_t>(regs0.data()), &gate0, &ack0};
            platform_init_aicore_regs(target.reg_addr);

            unsigned clock_calls = 0;
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                ++clock_calls;
                if (clock_calls == 1) {
                    if (!use_enroll) __atomic_store_n(&ack0, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 999;
                }
                if (use_enroll && clock_calls == 2) {
                    __atomic_store_n(&ack0, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    return 999;
                }
                return 1002;
            }};
            auto noop_poll = [](void *, AicoreExitTarget *, size_t, size_t, bool, AicoreExitEnrollOut *out) -> size_t {
                out->stop_enroll = true;
                return 0;
            };

            size_t final_count = 0;
            bool released = true;
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            if (use_enroll) {
                readiness.enroll = {nullptr, noop_poll, &target, 1, &final_count};
            }

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(&target, 1, 1000, &released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close << " use_enroll=" << use_enroll;
            EXPECT_FALSE(released);
            if (use_enroll) EXPECT_EQ(final_count, 1u);
            EXPECT_EQ(read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
            EXPECT_EQ(read_reg(target.reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
            EXPECT_EQ(__atomic_load_n(&gate0.post_close_release, __ATOMIC_ACQUIRE), 0U);
        }
    }

    // Sub-case B: an ACK observed on time on sweep 1 (t=190 <= 200) still completes
    // CLOSE, readback, and release even if the final MMIO close readback crosses deadline (250).
    for (bool use_enroll : {false, true}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, 0};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
        };
        for (const auto &t : targets)
            platform_init_aicore_regs(t.reg_addr);

        uint64_t synthetic_now = 190;
        unsigned clock_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            if (++clock_calls == 1) {
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
            }
            return synthetic_now;
        }};
        CloseReadbackProbe readback{
            get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE),
            &gates[1].post_close_release,
            0,
            false,
            nullptr,
            nullptr,
            0,
            false,
            [&] {
                synthetic_now = 250;
            },
        };
        auto noop_poll = [](void *, AicoreExitTarget *, size_t, size_t, bool, AicoreExitEnrollOut *out) -> size_t {
            out->stop_enroll = true;
            return 0;
        };

        size_t final_count = 0;
        bool released[2] = {false, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = true;
        if (use_enroll) {
            readiness.enroll = {nullptr, noop_poll, targets, 2, &final_count};
        }

        sys_cnt_probe = &clock_probe;
        close_readback_probe = &readback;
        const int32_t rc = platform_retire_aicore_group(targets, 2, 200, released, readiness);
        close_readback_probe = nullptr;
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, 0) << "use_enroll=" << use_enroll;
        EXPECT_TRUE(readback.observed);
        if (use_enroll) EXPECT_EQ(final_count, 2u);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_TRUE(released[i]);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }
    }

    // Sub-case C: immediate deadline=0 probe checks initial pre-set ACKs once on first sweep
    // consistently across fixed-batch and dynamic-enrollment paths while timing out silent peer.
    for (bool wave_close : {true, false}) {
        for (bool use_enroll : {false, true}) {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            AicoreTeardownControl gates[2]{};
            alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, 0};
            AicoreExitTarget targets[2] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
            };
            for (const auto &t : targets)
                platform_init_aicore_regs(t.reg_addr);

            auto noop_poll = [](void *, AicoreExitTarget *, size_t, size_t, bool, AicoreExitEnrollOut *) -> size_t {
                return 0;
            };
            size_t final_count = 0;
            bool released[2] = {false, true};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            if (use_enroll) {
                readiness.enroll = {nullptr, noop_poll, targets, 2, &final_count};
            }

            const int32_t rc = platform_retire_aicore_group(targets, 2, 0, released, readiness);
            EXPECT_EQ(rc, -1) << "wave_close=" << wave_close << " use_enroll=" << use_enroll;
            EXPECT_TRUE(released[0]);
            EXPECT_FALSE(released[1]);
            EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
            EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
            EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, TimelyAckPreservedWhenLaterPeerInSameSweepCrossesDeadline) {
#ifdef __linux__
    // Sub-case 1: readiness.ready() on a later target pushes the clock past deadline after an
    // earlier target already returned a matching ACK within deadline. Tested for both COND
    // nonce (HBG path) and GM exit_ack.
    for (bool use_gm_ack : {false, true}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {0, 0};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], use_gm_ack ? &ack[0] : nullptr},
            {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], use_gm_ack ? &ack[1] : nullptr},
        };
        for (const auto &t : targets)
            platform_init_aicore_regs(t.reg_addr);

        struct ReadyProbeState {
            uint64_t synthetic_now = 999;
            unsigned ready1_calls = 0;
        } ready_state{};
        auto ready_fn = [](const void *ctx, size_t idx) -> bool {
            if (idx == 0) return true;
            auto *st = const_cast<ReadyProbeState *>(static_cast<const ReadyProbeState *>(ctx));
            if (++st->ready1_calls >= 3) {
                st->synthetic_now = 1001;
            }
            return false;
        };

        unsigned clock_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            ++clock_calls;
            if (clock_calls == 1) {
                if (use_gm_ack) {
                    __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                } else {
                    const uint32_t req = __atomic_load_n(&gates[0].exit_request, __ATOMIC_ACQUIRE);
                    write_reg(targets[0].reg_addr, RegId::COND, req);
                }
                return 998;
            }
            if (clock_calls <= 3) return 998;
            return ready_state.synthetic_now;
        }};

        bool released[2] = {false, true};
        AicoreExitReadiness readiness;
        readiness.ready = ready_fn;
        readiness.context = &ready_state;

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 2, 1000, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1) << "use_gm_ack=" << use_gm_ack;
        EXPECT_TRUE(released[0]);
        EXPECT_FALSE(released[1]);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
    }

    // Sub-case 2: fixed-batch GM exit_ack path (wave_close=true/false) accepts Core 0 at t=998
    // before Core 1's later observation at t=1001 crosses deadline (1000).
    for (bool wave_close : {true, false}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {0, 0};
        AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
        };
        for (const auto &t : targets)
            platform_init_aicore_regs(t.reg_addr);

        unsigned clock_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            ++clock_calls;
            if (clock_calls == 1) {
                __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 995;
            }
            if (clock_calls == 2) return 998;
            return 1001;
        }};

        bool released[2] = {false, true};
        AicoreExitReadiness readiness;
        readiness.wave_close = wave_close;

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 2, 1000, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
        EXPECT_TRUE(released[0]);
        EXPECT_FALSE(released[1]);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
        EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
    }

    // Sub-case 3: dynamic-enrollment path accepts Target 0 at t=998 even when Target 1 expires
    // at t=1001 in the same sweep, then still enrolls and releases Target 2 under deadline 1500.
    for (bool wave_close : {true, false}) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs2{};
        AicoreTeardownControl gates[3]{};
        alignas(64) uint32_t ack[3] = {0, 0, 0};
        AicoreExitTarget targets[3] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
            {0, nullptr, nullptr},
        };
        for (size_t i = 0; i < 2; ++i)
            platform_init_aicore_regs(targets[i].reg_addr);
        const uint64_t reg2 = reinterpret_cast<uint64_t>(regs2.data());
        platform_init_aicore_regs(reg2);

        unsigned clock_calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            ++clock_calls;
            if (clock_calls == 1) return 995;
            if (clock_calls == 2) {
                __atomic_store_n(&ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 996;
            }
            if (clock_calls == 3) return 998;
            if (clock_calls == 4) return 1001;
            if (clock_calls == 5) {
                __atomic_store_n(&ack[2], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 1050;
            }
            return 1200;
        }};
        struct Enroll2State {
            uint64_t reg2;
            AicoreTeardownControl *gate2;
            uint32_t *ack2;
            bool enrolled = false;
        } enroll_state{reg2, &gates[2], &ack[2], false};
        auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool closing,
                          AicoreExitEnrollOut *out) -> size_t {
            auto *st = static_cast<Enroll2State *>(ctx);
            if (!closing || st->enrolled || cur_count != 2 || max_add < 1) return 0;
            buf[2] = {st->reg2, st->gate2, st->ack2};
            out->added_deadline = 1500;
            out->stop_wave_close = true;
            out->stop_enroll = true;
            st->enrolled = true;
            return 1;
        };

        size_t final_count = 0;
        bool released[3] = {false, true, false};
        AicoreExitReadiness readiness;
        readiness.wave_close = wave_close;
        readiness.enroll = {&enroll_state, poll_fn, targets, 3, &final_count};

        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 2, 1000, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1) << "wave_close=" << wave_close;
        EXPECT_TRUE(enroll_state.enrolled);
        EXPECT_EQ(final_count, 3u);
        EXPECT_TRUE(released[0]);
        EXPECT_FALSE(released[1]);
        EXPECT_TRUE(released[2]);
        for (size_t i : {size_t{0}, size_t{2}}) {
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
        EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DelayedWriterFirstSweepTimeoutDoesNotTruncateAlreadySignaledPeer) {
#ifdef __linux__
    // A delayed writer that finishes during the first sweep past deadline must time out itself
    // without cutting short an initially-signaled peer's first-sweep poll or signaling a later
    // overdue WaitingForWriter target. Covered for both index orders and both ACK paths.
    for (bool use_gm_ack : {false, true}) {
        for (bool writer_first : {true, false}) {
            const size_t writer_idx = writer_first ? 0 : 1;
            const size_t peer_idx = writer_first ? 1 : 0;
            constexpr size_t late_writer_idx = 2;

            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs2{};
            AicoreTeardownControl gates[3]{};
            alignas(64) uint32_t ack[3] = {0, 0, 0};
            AicoreExitTarget targets[3] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], use_gm_ack ? &ack[0] : nullptr},
                {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], use_gm_ack ? &ack[1] : nullptr},
                {reinterpret_cast<uint64_t>(regs2.data()), &gates[2], use_gm_ack ? &ack[2] : nullptr},
            };
            for (const auto &t : targets)
                platform_init_aicore_regs(t.reg_addr);

            struct DelayedWriterState {
                size_t writer_idx;
                size_t peer_idx;
                bool use_gm_ack;
                AicoreExitTarget *targets;
                AicoreTeardownControl *gates;
                uint32_t *ack;
                uint64_t synthetic_now = 999;
                unsigned writer_ready_calls = 0;
                unsigned late_writer_ready_calls = 0;
                void publish_ack(size_t idx) const {
                    if (use_gm_ack) {
                        __atomic_store_n(&ack[idx], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    } else {
                        const uint32_t req = __atomic_load_n(&gates[idx].exit_request, __ATOMIC_ACQUIRE);
                        write_reg(targets[idx].reg_addr, RegId::COND, req);
                    }
                }
            } state{writer_idx, peer_idx, use_gm_ack, targets, gates, ack, 999, 0, 0};

            auto ready_fn = [](const void *ctx, size_t idx) -> bool {
                auto *st = const_cast<DelayedWriterState *>(static_cast<const DelayedWriterState *>(ctx));
                if (idx == st->peer_idx) return true;
                if (idx == late_writer_idx) {
                    if (++st->late_writer_ready_calls == 1) {
                        // Broadcast setup completed for both peer_idx and writer_idx; peer responds
                        // cleanly before deadline while writer's register writer is still active.
                        st->publish_ack(st->peer_idx);
                        return false;
                    }
                    // Should not be polled after writer_idx already observed expiry in this sweep.
                    ADD_FAILURE() << "Unexpected readiness poll on late writer after first-sweep expiry";
                    return true;
                }
                if (++st->writer_ready_calls == 1) return false;
                st->synthetic_now = 1001;
                st->publish_ack(st->writer_idx);
                return true;
            };

            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                return state.synthetic_now;
            }};

            bool released[3] = {false, false, true};
            AicoreExitReadiness readiness;
            readiness.ready = ready_fn;
            readiness.context = &state;

            sys_cnt_probe = &clock_probe;
            const int32_t rc = platform_retire_aicore_group(targets, 3, 1000, released, readiness);
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, -1) << "use_gm_ack=" << use_gm_ack << " writer_first=" << writer_first;
            EXPECT_EQ(state.late_writer_ready_calls, 1u);
            EXPECT_TRUE(released[peer_idx]);
            EXPECT_FALSE(released[writer_idx]);
            EXPECT_FALSE(released[late_writer_idx]);
            EXPECT_EQ(read_reg(targets[peer_idx].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(targets[peer_idx].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(
                __atomic_load_n(&gates[peer_idx].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE
            );
            EXPECT_EQ(read_reg(targets[writer_idx].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
            EXPECT_EQ(read_reg(targets[writer_idx].reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
            EXPECT_EQ(__atomic_load_n(&gates[writer_idx].post_close_release, __ATOMIC_ACQUIRE), 0U);
            EXPECT_EQ(read_reg(targets[late_writer_idx].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
            EXPECT_EQ(read_reg(targets[late_writer_idx].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(__atomic_load_n(&gates[late_writer_idx].post_close_release, __ATOMIC_ACQUIRE), 0U);
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, DynamicEnrollmentSignalsExitBeforeAckAndClosesInOrder) {
#ifdef __linux__
    for (bool wave_close : {true, false}) {
        for (bool stop_enroll_after_add : {false, true}) {
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
            alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs1{};
            AicoreTeardownControl gates[2]{};
            // Neither target is pre-acknowledged before EXIT is signalled.
            alignas(64) uint32_t ack[2] = {0, 0};
            AicoreExitTarget targets[2] = {
                {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
                {0, nullptr, nullptr},
            };
            const uint64_t reg1 = reinterpret_cast<uint64_t>(regs1.data());
            platform_init_aicore_regs(targets[0].reg_addr);
            platform_init_aicore_regs(reg1);

            struct CausalState {
                uint64_t reg0;
                uint64_t reg1;
                AicoreTeardownControl *gates;
                uint32_t *ack;
                bool stop_after_add = false;
                bool enrolled = false;
                bool saw_exit_before_ack = false;
                int poll_calls = 0;
            } state{targets[0].reg_addr, reg1, gates, ack, stop_enroll_after_add, false, false, 0};

            // Clock probe runs post-enrollment (`post_now` inside `enroll_once_and_expire`),
            // asserting that EXIT has been written to target 1 before ACK is published.
            SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
                if (state.enrolled && !state.saw_exit_before_ack) {
                    EXPECT_EQ(read_reg(state.reg0, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
                    EXPECT_EQ(read_reg(state.reg1, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
                    EXPECT_EQ(__atomic_load_n(&state.gates[1].post_close_release, __ATOMIC_ACQUIRE), 0U);
                    state.saw_exit_before_ack = true;
                    __atomic_store_n(&state.ack[0], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                    __atomic_store_n(&state.ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                }
                return 500;
            }};
            CloseReadbackProbe readback{
                get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE),
                &gates[0].post_close_release,
                0,
                false,
                get_reg_ptr(reg1, RegId::FAST_PATH_ENABLE),
                &gates[1].post_close_release,
                0,
            };
            auto poll_fn = [](void *ctx, AicoreExitTarget *buf, size_t cur_count, size_t max_add, bool,
                              AicoreExitEnrollOut *out) -> size_t {
                auto *st = static_cast<CausalState *>(ctx);
                ++st->poll_calls;
                if (!st->enrolled && cur_count == 1 && max_add >= 1) {
                    // Target 1 must still be in IDLE state before enroll_additional_targets signals EXIT.
                    EXPECT_EQ(read_reg(st->reg1, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
                    buf[1] = {st->reg1, &st->gates[1], &st->ack[1]};
                    out->added_deadline = 1500;
                    out->stop_enroll = st->stop_after_add;
                    st->enrolled = true;
                    return 1;
                }
                return 0;
            };

            size_t final_count = 0;
            bool released[2] = {false, false};
            AicoreExitReadiness readiness;
            readiness.wave_close = wave_close;
            readiness.enroll = {&state, poll_fn, targets, 2, &final_count};

            sys_cnt_probe = &clock_probe;
            close_readback_probe = &readback;
            const int32_t rc = platform_retire_aicore_group(targets, 1, 1000, released, readiness);
            close_readback_probe = nullptr;
            sys_cnt_probe = nullptr;

            EXPECT_EQ(rc, 0) << "wave_close=" << wave_close << " stop_enroll=" << stop_enroll_after_add;
            EXPECT_TRUE(state.saw_exit_before_ack);
            EXPECT_EQ(state.poll_calls, 1);
            EXPECT_EQ(final_count, 2u);
            EXPECT_TRUE(readback.observed);
            EXPECT_TRUE(readback.second_observed);
            for (size_t i = 0; i < 2; ++i) {
                EXPECT_TRUE(released[i]);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
                EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
                EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
            }
        }
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}
