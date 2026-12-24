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
#include "scheduler/scheduler_context.h"

void aicore_execute(Runtime *runtime, int block_idx, CoreType core_type);

class SchedulerContextTestPeer {
public:
    static SlotTransition decide_slot_transition(
        int32_t reg_task_id, int32_t reg_state, int32_t running_id, int32_t pending_id, bool pending_gated = false
    ) {
        return SchedulerContext::decide_slot_transition(reg_task_id, reg_state, running_id, pending_id, pending_gated);
    }
};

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
        if (value != REG_SPR_FAST_PATH_CLOSE || __atomic_load_n(probe->release, __ATOMIC_ACQUIRE) != probe->previous ||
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

std::atomic<Handshake *> g_pause_after_report{nullptr};
std::atomic<bool> g_first_register_paused{false};
std::atomic<bool> g_resume_first_register{false};
std::atomic<bool> g_normal_startup_entered{false};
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
        g_normal_startup_entered.store(false, std::memory_order_release);
        std::atomic<bool> returned{false};
        store_register(RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
        store_register(RegId::COND, 0);
        store_register(RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
        auto *report = &runtime.get_workers()[0];
        std::thread worker([&] {
            aicore_execute(&runtime, 0, core_type);
            returned.store(true, std::memory_order_release);
        });
        if (!wait_until(
                [&] {
                    return aicore_report_accepted(report);
                },
                std::chrono::seconds(5)
            ))
            std::_Exit(2);
        if (load_register(RegId::COND) != AICORE_IDLE_VALUE) std::_Exit(9);
        if (report->physical_core_id != 0 || report->core_type != core_type) std::_Exit(7);
        // Wait until the worker passes the entry EXIT check so retirement covers the normal loop exit.
        if (!wait_until(
                [] {
                    return g_normal_startup_entered.load(std::memory_order_acquire);
                },
                std::chrono::seconds(5)
            ))
            std::_Exit(10);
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

// Hold the executor after report publication (COND is already IDLE) and before
// it observes DATA_MAIN_BASE != 0 (window-open IDLE or EXIT).
void check_retirement_before_idle(CoreType core_type, uint32_t retained_cond = AICORE_EXITED_VALUE) {
    Runtime runtime;
    auto &control = runtime.get_teardown_gates()[0];
    auto &report = runtime.get_workers()[0];
    registers.fill(0);
    store_register(RegId::COND, retained_cond);
    g_first_register_paused.store(false, std::memory_order_release);
    g_resume_first_register.store(false, std::memory_order_release);
    g_pause_after_report.store(&report, std::memory_order_release);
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
    if (!aicore_report_accepted(&report)) std::_Exit(11);
    const AicoreExitTarget target =
        startup_abort_target<AicoreExitTarget>(reinterpret_cast<uint64_t>(registers.data()), &control, &report);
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
    if (load_register(RegId::COND) != AICORE_IDLE_VALUE || load_register(RegId::DATA_MAIN_BASE) != AICORE_EXIT_SIGNAL ||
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

void check_stale_fin_cleared_before_window_open(CoreType core_type) {
    Runtime runtime;
    auto &control = runtime.get_teardown_gates()[0];
    auto &report = runtime.get_workers()[0];
    registers.fill(0);
    const uint32_t stale_fin = static_cast<uint32_t>(MAKE_FIN_VALUE(1));
    store_register(RegId::COND, stale_fin);
    store_register(RegId::DATA_MAIN_BASE, 0);
    const SlotTransition stale_transition = SchedulerContextTestPeer::decide_slot_transition(
        EXTRACT_TASK_ID(stale_fin), EXTRACT_TASK_STATE(stale_fin), /*running_id=*/1,
        /*pending_id=*/AICPU_TASK_INVALID, /*pending_gated=*/false
    );
    if (!stale_transition.matched || !stale_transition.running_done) std::_Exit(70);

    g_first_register_paused.store(false, std::memory_order_release);
    g_resume_first_register.store(false, std::memory_order_release);
    g_pause_after_report.store(&report, std::memory_order_release);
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
        std::_Exit(71);
    const uint32_t cond_before_open = load_register(RegId::COND);
    if (!aicore_report_accepted(&report) || load_register(RegId::DATA_MAIN_BASE) != 0) std::_Exit(72);
    if (cond_before_open != AICORE_IDLE_VALUE || cond_before_open == stale_fin) std::_Exit(73);
    const SlotTransition fresh_transition = SchedulerContextTestPeer::decide_slot_transition(
        EXTRACT_TASK_ID(cond_before_open), EXTRACT_TASK_STATE(cond_before_open), /*running_id=*/1,
        /*pending_id=*/AICPU_TASK_INVALID, /*pending_gated=*/false
    );
    if (fresh_transition.matched || fresh_transition.running_done) std::_Exit(74);

    g_normal_startup_entered.store(false, std::memory_order_release);
    store_register(RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
    store_register(RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
    g_resume_first_register.store(true, std::memory_order_release);
    if (!wait_until(
            [] {
                return g_normal_startup_entered.load(std::memory_order_acquire);
            },
            std::chrono::seconds(5)
        ))
        std::_Exit(77);
    const auto target =
        startup_abort_target<AicoreExitTarget>(reinterpret_cast<uint64_t>(registers.data()), &control, &report);
    if (platform_retire_aicore_group(&target, 1, platform_aicore_exit_deadline()) != 0) std::_Exit(75);
    if (!wait_until(
            [&] {
                return returned.load(std::memory_order_acquire);
            },
            std::chrono::seconds(5)
        ))
        std::_Exit(76);
    worker.join();
    std::_Exit(0);
}

TEST(AicoreFreshnessDeathTest, AicClearsStaleFinBeforeWindowOpen) {
    EXPECT_EXIT(check_stale_fin_cleared_before_window_open(CoreType::AIC), testing::ExitedWithCode(0), "");
}

TEST(AicoreFreshnessDeathTest, AivClearsStaleFinBeforeWindowOpen) {
    EXPECT_EXIT(check_stale_fin_cleared_before_window_open(CoreType::AIV), testing::ExitedWithCode(0), "");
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
    if (Handshake *report = g_pause_after_report.load(std::memory_order_acquire);
        report != nullptr && aicore_report_accepted(report) &&
        g_pause_after_report.exchange(nullptr, std::memory_order_acq_rel) == report) {
        g_first_register_paused.store(true, std::memory_order_release);
        while (!g_resume_first_register.load(std::memory_order_acquire))
            std::this_thread::yield();
    }
    return reinterpret_cast<volatile uint8_t *>(registers.data());
}
uint32_t sim_get_physical_core_id() { return 0; }
uint32_t get_aicore_profiling_flag() {
    g_normal_startup_entered.store(true, std::memory_order_release);
    return 0;
}
ChipSwimlaneActiveHead *get_chip_swimlane_aicore_head() { return nullptr; }

// Platform-level freshness contract: a retained EXITED (for example from a
// caller or A5 path whose report precedes the first COND write) is not an
// acknowledgement when this run's core never answers EXIT.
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
    g_pause_after_report.store(&report, std::memory_order_release);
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
    std::promise<void> first_readback;
    CloseReadbackProbe readback{
        get_reg_ptr(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), &gates[0].post_close_release, 0, false,
        get_reg_ptr(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), &gates[1].post_close_release, 0,
    };
    readback.on_readback = [&] {
        first_readback.set_value();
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
#ifdef __linux__
    EXPECT_EQ(first_readback.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
#endif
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

TEST(AicoreRetirement, WavePipelinedDeadlineSemanticsAcrossWaves) {
#ifdef __linux__
    // 1. Late ACK observed on a post-first sweep past deadline is rejected and leaves window open.
    {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{};
        AicoreTeardownControl gate0{};
        alignas(64) uint32_t ack0 = 0;
        AicoreExitTarget target{reinterpret_cast<uint64_t>(regs0.data()), &gate0, &ack0};
        platform_init_aicore_regs(target.reg_addr);
        unsigned calls = 0;
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            if (++calls == 1) {
                __atomic_store_n(&ack0, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                return 999;
            }
            return 1002;
        }};
        bool released = true;
        AicoreExitReadiness wave_readiness;
        wave_readiness.wave_close = true;
        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(&target, 1, 1000, &released, wave_readiness);
        sys_cnt_probe = nullptr;
        EXPECT_EQ(rc, -1);
        EXPECT_FALSE(released);
        EXPECT_EQ(read_reg(target.reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(read_reg(target.reg_addr, RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
        EXPECT_EQ(__atomic_load_n(&gate0.post_close_release, __ATOMIC_ACQUIRE), 0U);
    }

    // 2. Non-final wave readback crossing deadline rejects remaining slow target;
    //    timely second wave succeeds; final wave succeeds even if its readback crosses deadline.
    struct WaveCase {
        uint32_t init_ack1;
        uint64_t post_first_readback_now;
        bool ack1_on_readback;
        int32_t expected_rc;
        bool expected_released1;
    };
    constexpr uint64_t kDeadline = 200;
    const WaveCase cases[] = {
        {0, kDeadline + 1, true, -1, false},
        {0, kDeadline - 10, true, 0, true},
        {AICORE_EXIT_ACKNOWLEDGED, kDeadline + 50, false, 0, true},
    };
    for (const auto &c : cases) {
        alignas(64) std::array<uint32_t, 0x500 / sizeof(uint32_t)> regs0{}, regs1{};
        AicoreTeardownControl gates[2]{};
        alignas(64) uint32_t ack[2] = {AICORE_EXIT_ACKNOWLEDGED, c.init_ack1};
        const AicoreExitTarget targets[2] = {
            {reinterpret_cast<uint64_t>(regs0.data()), &gates[0], &ack[0]},
            {reinterpret_cast<uint64_t>(regs1.data()), &gates[1], &ack[1]},
        };
        for (const auto &t : targets)
            platform_init_aicore_regs(t.reg_addr);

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
                synthetic_now = c.post_first_readback_now;
                if (c.ack1_on_readback) __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
            },
        };
        bool released[2] = {false, true};
        AicoreExitReadiness wave_readiness;
        wave_readiness.wave_close = true;
        sys_cnt_probe = &clock_probe;
        close_readback_probe = &readback;
        const int32_t rc = platform_retire_aicore_group(targets, 2, kDeadline, released, wave_readiness);
        close_readback_probe = nullptr;
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, c.expected_rc);
        EXPECT_TRUE(readback.observed);
        EXPECT_EQ(readback.second_observed, c.expected_released1);
        EXPECT_TRUE(released[0]);
        EXPECT_EQ(released[1], c.expected_released1);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        EXPECT_EQ(
            read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE),
            c.expected_released1 ? REG_SPR_FAST_PATH_CLOSE : REG_SPR_FAST_PATH_OPEN
        );
        EXPECT_EQ(
            __atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE),
            c.expected_released1 ? AICORE_POST_CLOSE_RELEASE : 0U
        );
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}

TEST(AicoreRetirement, WaveCloseReadinessSingleCheckEnforcesWriterDeadline) {
#ifdef __linux__
    // 1. When all GM exit_ack targets pass the single initial readiness check, wave-close runs once per core.
    {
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

        struct ReadyState {
            size_t calls[2]{};
        } ready_state;
        AicoreExitReadiness readiness{
            &ready_state,
            [](const void *ctx, size_t i) -> bool {
                auto *state = const_cast<ReadyState *>(static_cast<const ReadyState *>(ctx));
                ++state->calls[i];
                return true;
            },
            true,
        };
        SysCntProbe clock_probe{[](uint64_t) -> uint64_t {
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
                __atomic_store_n(&ack[1], AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
            },
        };
        bool released[2]{};
        sys_cnt_probe = &clock_probe;
        close_readback_probe = &readback;
        const int32_t rc = platform_retire_aicore_group(targets, 2, 200, released, readiness);
        close_readback_probe = nullptr;
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, 0);
        EXPECT_EQ(ready_state.calls[0], 1u);
        EXPECT_EQ(ready_state.calls[1], 1u);
        EXPECT_TRUE(readback.observed);
        EXPECT_TRUE(readback.second_observed);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_TRUE(released[i]);
            EXPECT_EQ(read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(__atomic_load_n(&gates[i].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
        }
    }

    // 2. If a target fails its single initial check and deadline expires as its writer finishes,
    //    it must stay in WaitingForWriter and never receive EXIT while ready peers still retire.
    {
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

        struct WriterRaceState {
            size_t calls[2]{};
            uint64_t synthetic_now = 50;
            bool writer_finished = false;
        } race_state;
        AicoreExitReadiness readiness{
            &race_state,
            [](const void *ctx, size_t i) -> bool {
                auto *state = const_cast<WriterRaceState *>(static_cast<const WriterRaceState *>(ctx));
                const size_t call_idx = state->calls[i]++;
                if (i == 0) {
                    if (call_idx == 0) {
                        state->synthetic_now = 101;
                        state->writer_finished = true;
                        return false;
                    }
                    return state->writer_finished;
                }
                return true;
            },
            true,
        };
        SysCntProbe clock_probe{[&](uint64_t) -> uint64_t {
            return race_state.synthetic_now;
        }};
        bool released[2] = {true, false};
        sys_cnt_probe = &clock_probe;
        const int32_t rc = platform_retire_aicore_group(targets, 2, 100, released, readiness);
        sys_cnt_probe = nullptr;

        EXPECT_EQ(rc, -1);
        EXPECT_EQ(race_state.calls[0], 1u);
        EXPECT_EQ(race_state.calls[1], 1u);
        EXPECT_FALSE(released[0]);
        EXPECT_TRUE(released[1]);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(read_reg(targets[0].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(__atomic_load_n(&gates[0].post_close_release, __ATOMIC_ACQUIRE), 0U);
        EXPECT_EQ(read_reg(targets[1].reg_addr, RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(__atomic_load_n(&gates[1].post_close_release, __ATOMIC_ACQUIRE), AICORE_POST_CLOSE_RELEASE);
    }
#else
    GTEST_SKIP() << "Requires GNU ld --wrap on Linux";
#endif
}
