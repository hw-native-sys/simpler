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
    fix.setup(SetupOpts{/*pending_core=*/5});
    PauseGate leader_gate;
    PauseGate config_gate;
    PauseGate t1_hs;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_config_pause(&config_gate, true);
    arm_handshake_enter(1, &t1_hs);
    PeerRun peers(fix, {&leader_gate, &config_gate});
    peers.execute({1, 2});
    ASSERT_TRUE(leader_gate.wait());
    peers.start(2);
    ASSERT_TRUE(config_gate.wait());
    EXPECT_FALSE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));
    EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));

    leader_gate.signal();
    config_gate.signal();
    peers.start(1);

    ASSERT_TRUE(t1_hs.wait());
    ASSERT_TRUE(wait_until([&] {
        return g_hooks.func_calls.load(std::memory_order_acquire) > 0 &&
               (g_hooks.entered_run_mask.load(std::memory_order_acquire) & (1U << 0)) != 0;
    }));
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0));
    EXPECT_FALSE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1));
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 0);

    fix.report_ready(5);
    peers.expect({0, 0, 0});
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

}  // namespace
