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
#include "support/head_init_handshake_common.h"

namespace {

using namespace head_init_test_hooks;

TEST(HeadInitHandshakeDfx0, BarrierFreeHandshakeAndOrchOverlapWithoutDfx) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{false, 3, kWorkers, false, true, true, false, 0});
    PauseGate leader_gate;
    PauseGate config_gate;
    PauseGate t1_hs;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_config_pause(&config_gate, true);
    arm_handshake_enter(1, &t1_hs);
    std::future<int32_t> f1;
    std::future<int32_t> f0;
    std::future<int32_t> f2;
    RAIIScopeGuard release_all([&] {
        leader_gate.signal();
        config_gate.signal();
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    });

    f0 = fix.async_execute(0);
    ASSERT_EQ(leader_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    f2 = fix.async_execute(2);
    ASSERT_EQ(config_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_FALSE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));
    EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));

    leader_gate.signal();
    config_gate.signal();
    f1 = fix.async_execute(1);

    ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_TRUE(wait_until([&] {
        return g_hooks.func_calls.load(std::memory_order_acquire) > 0 &&
               (g_hooks.entered_run_mask.load(std::memory_order_acquire) & (1U << 0)) != 0;
    }));
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0));
    EXPECT_FALSE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1));
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 0);

    __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    EXPECT_EQ(f0.get(), 0);
    EXPECT_EQ(f1.get(), 0);
    EXPECT_EQ(f2.get(), 0);
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

}  // namespace
