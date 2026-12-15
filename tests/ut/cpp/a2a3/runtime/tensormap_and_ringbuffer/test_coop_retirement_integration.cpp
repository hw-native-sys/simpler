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
#include <cstdint>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "runtime.h"
#include "runtime_core.h"
#include "scheduler/scheduler_context.h"

namespace {
std::atomic<uint64_t> g_synthetic_sys_cnt{1000};

template <typename Pred>
bool wait_until(Pred &&pred, std::chrono::milliseconds timeout = std::chrono::seconds(3)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::yield();
    }
    return true;
}
}  // namespace

// Strong definition so SchedulerContext and real platform_retire_aicore_group
// observe the same deterministic clock without sleep waits.
uint64_t get_sys_cnt_aicpu() { return g_synthetic_sys_cnt.load(std::memory_order_acquire); }

class SchedulerContextTestPeer {
public:
    static void bind_async(SchedulerContext &context, RuntimeContext &rt_ctx) {
        context.rt_ = &rt_ctx;
        context.sched_ = &rt_ctx.scheduler;
        context.runtime_bound_.store(true, std::memory_order_release);
    }
    static void set_clean_dispatch_completed(SchedulerContext &context, bool v) {
        context.clean_dispatch_completed_.store(v, std::memory_order_release);
    }
    static bool orch_retire_assist(const SchedulerContext &context) { return context.orch_retire_assist_; }
    static uint32_t sched_retire_ready_mask(const SchedulerContext &context) {
        return context.sched_retire_ready_mask_.load(std::memory_order_acquire);
    }
    static uint32_t aborted_bit() { return SchedulerContext::kOrchAssistAbortedBit; }
    static void set_aborted_bit(SchedulerContext &context) {
        context.sched_retire_ready_mask_.fetch_or(SchedulerContext::kOrchAssistAbortedBit, std::memory_order_acq_rel);
    }
    static int32_t released_clean_count(const SchedulerContext &context) {
        return context.released_clean_count_.load(std::memory_order_acquire);
    }
    static uint8_t retirement_state(const SchedulerContext &context, int32_t core_id) {
        return __atomic_load_n(&context.core_exec_states_[core_id].retirement_state, __ATOMIC_ACQUIRE);
    }
    static constexpr uint8_t kReleasedStateMask = SchedulerContext::RETIREMENT_READY |
                                                  SchedulerContext::RETIREMENT_REQUESTED |
                                                  SchedulerContext::RETIREMENT_RELEASED;
    static constexpr uint8_t kClaimedNotReleasedMask =
        SchedulerContext::RETIREMENT_READY | SchedulerContext::RETIREMENT_REQUESTED;
    static const int32_t *tracker_core_ids(const SchedulerContext &context, int thread) {
        return context.core_trackers_[thread].core_ids();
    }
    static int32_t tracker_core_num(const SchedulerContext &context, int thread) {
        return context.core_trackers_[thread].core_num();
    }
    static void
    handshake_owned_clusters_call(SchedulerContext &context, Runtime *runtime, int32_t tidx, int32_t active_threads) {
        context.handshake_owned_clusters(runtime, tidx, active_threads);
    }
    static void assign_own_clusters_call(SchedulerContext &context, Runtime *runtime, int32_t tidx) {
        context.assign_own_clusters(runtime, tidx);
    }
};

namespace {
class CoopRetirementIntegration : public testing::Test {
protected:
    static constexpr int kTotalCores = 72;
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
    std::unique_ptr<Runtime> runtime = std::make_unique<Runtime>();
    std::unique_ptr<RuntimeContext> rt_ctx = std::make_unique<RuntimeContext>();
    std::vector<std::array<uint32_t, 0x500 / sizeof(uint32_t)>> reg_banks;
    std::array<uint64_t, kTotalCores> regs{};

    void SetUp() override {
        g_synthetic_sys_cnt.store(1000, std::memory_order_release);
        reg_banks.assign(kTotalCores, {});
        for (int i = 0; i < kTotalCores; ++i) {
            regs[i] = reinterpret_cast<uint64_t>(reg_banks[i].data());
        }
        runtime->set_worker_count(kTotalCores);
        runtime->dev.serial_orch_sched = false;
        ASSERT_EQ(context->pre_handshake_init(runtime.get(), 4, 3, reinterpret_cast<uint64_t>(regs.data())), 0);
        SchedulerContextTestPeer::bind_async(*context, *rt_ctx);
        SchedulerContextTestPeer::set_clean_dispatch_completed(*context, true);
        const int32_t aic_n = kTotalCores / 3;
        for (int i = 0; i < kTotalCores; ++i) {
            auto &worker = runtime->get_workers()[i];
            worker.physical_core_id = i;
            worker.core_type = i < aic_n ? CoreType::AIC : CoreType::AIV;
            worker.aicore_done = 1;
        }
        for (int s = 0; s < 3; ++s) {
            SchedulerContextTestPeer::handshake_owned_clusters_call(*context, runtime.get(), s, 3);
            SchedulerContextTestPeer::assign_own_clusters_call(*context, runtime.get(), s);
        }
        ASSERT_TRUE(SchedulerContextTestPeer::orch_retire_assist(*context));
        for (int s = 0; s < 3; ++s) {
            ASSERT_EQ(SchedulerContextTestPeer::tracker_core_num(*context, s), 24);
        }
    }

    void acknowledge_core(int32_t core_id) {
        __atomic_store_n(&runtime->get_workers()[core_id].exit_ack, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
    }

    uint64_t reg_addr(int32_t core_id) const { return regs[static_cast<size_t>(core_id)]; }
};
}  // namespace

TEST_F(CoopRetirementIntegration, SilentFirstBatchLiveDynamicEnrollmentAndLateAbortFallback) {
    const uint64_t t0 = 1000;
    const uint64_t budget = inner_get_deinit_timeout_ticks();
    g_synthetic_sys_cnt.store(t0, std::memory_order_release);

    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    const int32_t *s1_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 1);
    const int32_t *s2_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 2);

    // Scheduler 0's first 18 cores and 5/6 donated cores acknowledge promptly; s0_cores[18] stays silent.
    for (int i = 0; i < 18; ++i)
        acknowledge_core(s0_cores[i]);
    const int32_t silent_core = s0_cores[18];
    for (int i = 19; i < 24; ++i)
        acknowledge_core(s0_cores[i]);

    std::promise<void> orch_started;
    std::atomic<int32_t> rc3{-2};
    std::thread orch([&] {
        orch_started.set_value();
        rc3.store(context->shutdown(3, runtime.get()), std::memory_order_release);
    });
    struct JoinGuard {
        SchedulerContext *ctx;
        Runtime *rt;
        uint64_t end_ts;
        std::thread *t;
        ~JoinGuard() {
            if (t && t->joinable()) {
                SchedulerContextTestPeer::set_aborted_bit(*ctx);
                for (int core = 0; core < kTotalCores; ++core)
                    __atomic_store_n(&rt->get_workers()[core].exit_ack, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
                g_synthetic_sys_cnt.store(end_ts, std::memory_order_release);
                t->join();
            }
        }
    } orch_guard{context.get(), runtime.get(), t0 + 3 * budget, &orch};
    orch_started.get_future().wait();

    // Scheduler 0 retires its 18 cores and donates [18..23] to the orchestrator assistant.
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);

    // Wait until the assistant's real wave-close loop closes s0_cores[19..23] while polling silent_core.
    ASSERT_TRUE(wait_until([&] {
        if (read_reg(reg_addr(silent_core), RegId::DATA_MAIN_BASE) != AICORE_EXIT_SIGNAL) return false;
        for (int i = 19; i < 24; ++i) {
            if (read_reg(reg_addr(s0_cores[i]), RegId::FAST_PATH_ENABLE) != REG_SPR_FAST_PATH_CLOSE) return false;
        }
        return true;
    }));
    // Batch 0 is still live because silent_core has not ACKed, so silent_core stays open & unreleased.
    EXPECT_EQ(read_reg(reg_addr(silent_core), RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
    EXPECT_EQ(__atomic_load_n(&runtime->get_teardown_gates()[silent_core].post_close_release, __ATOMIC_ACQUIRE), 0U);

    // Advance half a budget, then let scheduler 1 donate its 6 cores while they are still draining.
    g_synthetic_sys_cnt.store(t0 + budget / 2, std::memory_order_release);
    for (int i = 0; i < 18; ++i)
        acknowledge_core(s1_cores[i]);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);

    // Dynamic enrollment must pick up s1's 6 donated cores into the live wait and signal EXIT on them.
    ASSERT_TRUE(wait_until([&] {
        for (int i = 18; i < 24; ++i) {
            if (read_reg(reg_addr(s1_cores[i]), RegId::DATA_MAIN_BASE) != AICORE_EXIT_SIGNAL) return false;
        }
        return true;
    }));

    // Expire Batch 0 (deadline = t0 + budget) while leaving Batch 1 (deadline = t0 + budget/2 + budget) live.
    g_synthetic_sys_cnt.store(t0 + budget + 1, std::memory_order_release);
    ASSERT_TRUE(wait_until([&] {
        return (SchedulerContextTestPeer::sched_retire_ready_mask(*context) &
                SchedulerContextTestPeer::aborted_bit()) != 0;
    }));
    for (int i = 18; i < 24; ++i) {
        EXPECT_EQ(read_reg(reg_addr(s1_cores[i]), RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
        EXPECT_EQ(
            __atomic_load_n(&runtime->get_teardown_gates()[s1_cores[i]].post_close_release, __ATOMIC_ACQUIRE), 0U
        );
    }

    // Batch 1 acknowledges within its own extended deadline, completing before Orchestrator returns.
    for (int i = 18; i < 24; ++i)
        acknowledge_core(s1_cores[i]);
    orch.join();
    EXPECT_EQ(rc3.load(std::memory_order_acquire), -1);

    // Scheduler 2 arrives after kOrchAssistAbortedBit is latched and must retire all 24 cores itself.
    // shutdown(2) returns -1 because silent_core already latched shared retirement_error_, while all
    // 24 of Scheduler 2's responsive cores still close and release cleanly.
    for (int i = 0; i < 24; ++i)
        acknowledge_core(s2_cores[i]);
    EXPECT_EQ(context->shutdown(2, runtime.get()), -1);

    for (int core = 0; core < kTotalCores; ++core) {
        if (core == silent_core) {
            EXPECT_EQ(read_reg(reg_addr(core), RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_OPEN);
            EXPECT_EQ(read_reg(reg_addr(core), RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
            EXPECT_EQ(__atomic_load_n(&runtime->get_teardown_gates()[core].post_close_release, __ATOMIC_ACQUIRE), 0U);
            EXPECT_EQ(
                SchedulerContextTestPeer::retirement_state(*context, core),
                SchedulerContextTestPeer::kClaimedNotReleasedMask
            );
        } else {
            EXPECT_EQ(read_reg(reg_addr(core), RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
            EXPECT_EQ(read_reg(reg_addr(core), RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
            EXPECT_EQ(
                __atomic_load_n(&runtime->get_teardown_gates()[core].post_close_release, __ATOMIC_ACQUIRE),
                AICORE_POST_CLOSE_RELEASE
            );
            EXPECT_EQ(
                SchedulerContextTestPeer::retirement_state(*context, core), SchedulerContextTestPeer::kReleasedStateMask
            );
        }
    }
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(*context), 71);
    EXPECT_FALSE(context->active_workers_clean_invalidated());
}

TEST_F(CoopRetirementIntegration, CleanAll72CooperativeRetirementEndToEnd) {
    for (int core = 0; core < kTotalCores; ++core)
        acknowledge_core(core);

    std::atomic<int32_t> rc0{-1}, rc1{-1}, rc2{-1}, rc3{-1};
    std::thread orch([&] {
        rc3.store(context->shutdown(3, runtime.get()), std::memory_order_release);
    });
    rc0.store(context->shutdown(0, runtime.get()), std::memory_order_release);
    rc1.store(context->shutdown(1, runtime.get()), std::memory_order_release);
    rc2.store(context->shutdown(2, runtime.get()), std::memory_order_release);
    orch.join();

    EXPECT_EQ(rc0.load(std::memory_order_acquire), 0);
    EXPECT_EQ(rc1.load(std::memory_order_acquire), 0);
    EXPECT_EQ(rc2.load(std::memory_order_acquire), 0);
    EXPECT_EQ(rc3.load(std::memory_order_acquire), 0);
    for (int core = 0; core < kTotalCores; ++core) {
        EXPECT_EQ(read_reg(reg_addr(core), RegId::FAST_PATH_ENABLE), REG_SPR_FAST_PATH_CLOSE);
        EXPECT_EQ(read_reg(reg_addr(core), RegId::DATA_MAIN_BASE), AICPU_IDLE_TASK_ID);
        EXPECT_EQ(
            __atomic_load_n(&runtime->get_teardown_gates()[core].post_close_release, __ATOMIC_ACQUIRE),
            AICORE_POST_CLOSE_RELEASE
        );
        EXPECT_EQ(
            SchedulerContextTestPeer::retirement_state(*context, core), SchedulerContextTestPeer::kReleasedStateMask
        );
    }
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(*context), kTotalCores);
    EXPECT_TRUE(context->active_workers_clean_invalidated());
}
