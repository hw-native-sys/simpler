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

void run_dfx_barrier_enabled_case(bool dump_args, bool pmu, bool chip_swimlane) {
    SwimlaneTestFixture swimlane;
    ExecutorRunFixture fix;
    SetupOpts opts{};
    opts.core5_ready = false;
    if (chip_swimlane) {
        swimlane.init(kWorkers);
        opts.chip_swimlane_level = static_cast<uint32_t>(ChipSwimlaneLevel::SCHED_PHASES);
    }
    fix.setup(opts);
    // Assign non-identity physical IDs to verify PMU receives the full table after the barrier.
    for (int32_t i = 0; i < kWorkers; ++i) {
        fix.shared->workers[i].physical_core_id = static_cast<uint32_t>(10 + i);
    }

    set_dump_args_enabled(dump_args);
    set_pmu_enabled(pmu);
    AlignedBuffer dump_buf;
    dump_buf.allocate(calc_dump_data_size(2));
    std::vector<DumpMetaBuffer> dump_meta_bufs(2);
    for (int32_t t = 0; t < 2; ++t) {
        dump_meta_bufs[t].count = 99;
        get_dump_buffer_state(dump_buf.data(), t)->current_buf_ptr = reinterpret_cast<uint64_t>(&dump_meta_bufs[t]);
    }
    set_platform_dump_base(reinterpret_cast<uint64_t>(dump_buf.data()));

    AlignedBuffer pmu_buf;
    pmu_buf.allocate(sizeof(PmuDataHeader) + static_cast<size_t>(kWorkers) * sizeof(PmuBufferState));
    std::vector<PmuBuffer> pmu_retained_bufs(static_cast<size_t>(kWorkers));
    std::vector<uint64_t> pmu_reg_addrs(PLATFORM_MAX_CORES, 0);
    for (int32_t i = 0; i < kWorkers; ++i) {
        const size_t phys = 10U + static_cast<size_t>(i);
        pmu_retained_bufs[static_cast<size_t>(i)].count = 77;
        get_pmu_buffer_state(pmu_buf.data(), i)->current_buf_ptr =
            reinterpret_cast<uint64_t>(&pmu_retained_bufs[static_cast<size_t>(i)]);
        pmu_reg_addrs[phys] = fix.regs.reg_addrs[phys];
    }
    set_platform_pmu_base(reinterpret_cast<uint64_t>(pmu_buf.data()));
    set_platform_pmu_reg_addrs(reinterpret_cast<uint64_t>(pmu_reg_addrs.data()));

    std::atomic<bool> t0_done{false};
    PauseGate t1_hs;
    std::future<int32_t> t1_future;
    std::future<int32_t> t0_future;
    arm_handshake_enter(1, &t1_hs);
    RAIIScopeGuard release_core5([&] {
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    });

    t1_future = fix.async_init(1);
    t0_future = std::async(std::launch::async, [&] {
        AffinityThreadGuard bind(0);
        const int32_t rc = g_aicpu_executor.init(&fix.runtime);
        t0_done.store(true, std::memory_order_release);
        return rc;
    });

    ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
    wait_until([&] {
        return g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire) >= 1;
    });
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 1);
    EXPECT_FALSE(g_aicpu_executor.init_done_.load(std::memory_order_acquire));
    EXPECT_FALSE(t0_done.load(std::memory_order_acquire));

    __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    ASSERT_EQ(t0_future.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(t1_future.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(t0_future.get(), 0);
    EXPECT_EQ(t1_future.get(), 0);
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 2);
    EXPECT_TRUE(g_aicpu_executor.init_done_.load(std::memory_order_acquire));
    if (dump_args) {
        for (const auto &buf : dump_meta_bufs)
            EXPECT_EQ(buf.count, 0u);
    }
    if (pmu) {
        for (int32_t i = 0; i < kWorkers; ++i) {
            EXPECT_EQ(SchedulerContextTestPeer::physical_core_id(g_aicpu_executor.sched_ctx_, i), 10U + i);
            EXPECT_EQ(pmu_retained_bufs[static_cast<size_t>(i)].count, 0u);
        }
    }
}

void run_late_handshake_failure_case(
    bool arm_publish_barrier, uint32_t cond_word, const std::function<void()> &on_func_body, PauseGate &orch_ready_gate,
    PauseGate *release_publish_gate, bool verify_same_fixture_reuse = false
) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{false, 3, kWorkers, false, true, true, true, 0});
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    if (cond_word != 0U) {
        *get_reg_ptr(fix.regs.reg_addrs[0], RegId::COND) = cond_word;
    }
    if (arm_publish_barrier) {
        arm_reg_write_pause(get_reg_ptr(fix.regs.reg_addrs[0], RegId::DATA_MAIN_BASE), 2U, release_publish_gate, true);
    }
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        g_hooks.on_func_body = on_func_body;
    }

    PauseGate t1_hs;
    PauseGate retire_blocked;
    std::future<int32_t> f1;
    std::future<int32_t> f0;
    std::future<int32_t> f2;
    arm_handshake_enter(1, &t1_hs);
    if (arm_publish_barrier) {
        arm_retire_watch(fix.regs.reg_addrs[0], &retire_blocked);
    }
    RAIIScopeGuard release_gates([&] {
        if (release_publish_gate != nullptr) release_publish_gate->signal();
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    });

    f1 = fix.async_execute(1);
    f0 = fix.async_execute(0);
    ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_TRUE(wait_until([&] {
        return SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0);
    }));
    f2 = fix.async_execute(2);

    ASSERT_EQ(orch_ready_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    if (arm_publish_barrier) {
        ASSERT_EQ(retire_blocked.entered.wait_for(kWaitLimit), std::future_status::ready);
        EXPECT_TRUE(g_hooks.retire_observed_blocked.load(std::memory_order_acquire));
        release_publish_gate->signal();
    }

    ASSERT_EQ(f0.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(f1.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(f2.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(f1.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f0.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f2.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    const auto *sm_hdr = static_cast<const SharedMemoryHeader *>(fix.prebuilt.sm);
    EXPECT_EQ(sm_hdr->sched_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    if (arm_publish_barrier) {
        EXPECT_EQ(retire_count_for(fix.regs.reg_addrs[0]), 1);
        EXPECT_EQ(*get_reg_ptr(fix.regs.reg_addrs[0], RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    } else {
        EXPECT_EQ(sm_hdr->orch_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    }
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
    if (verify_same_fixture_reuse) {
        // Second launch reuses the same fixture without external deinit().
        with_armed_hooks([](ArmedHooks &a) {
            a = ArmedHooks{};
        });
        g_hooks.func_calls.store(0, std::memory_order_release);
        g_hooks.unbind_calls.store(0, std::memory_order_release);
        fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, true, 0});
        auto r0 = fix.async_execute(0);
        auto r1 = fix.async_execute(1);
        auto r2 = fix.async_execute(2);
        EXPECT_EQ(r0.get(), 0);
        EXPECT_EQ(r1.get(), 0);
        EXPECT_EQ(r2.get(), 0);
        EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
        EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
    }
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, DfxDisabledRuntimeSwitchesSkipSchedulerBarrier) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{false, 3, kWorkers, false, false, false, false, 0});
    PauseGate t1_hs;
    std::future<int32_t> t1_future;
    std::future<int32_t> t0_future;
    arm_handshake_enter(1, &t1_hs);
    RAIIScopeGuard release_core5([&] {
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    });

    t1_future = fix.async_init(1);
    t0_future = fix.async_init(0);

    // With dump_args, PMU, and chip_swimlane all off, thread 0 skips hs_arrived_ while thread 1 waits on core 5.
    ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(t0_future.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(t0_future.get(), 0);
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 0);
    EXPECT_FALSE(g_aicpu_executor.init_done_.load(std::memory_order_acquire));
    EXPECT_TRUE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0));
    EXPECT_FALSE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1));
    EXPECT_EQ(t1_future.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    ASSERT_EQ(t1_future.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(t1_future.get(), 0);
    EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire), 0);
    EXPECT_TRUE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1));
}

TEST(HeadInitHandshake, DfxEnabledDumpArgsRetainsSchedulerBarrier) {
    run_dfx_barrier_enabled_case(/*dump_args=*/true, /*pmu=*/false, /*chip_swimlane=*/false);
}

TEST(HeadInitHandshake, DfxEnabledPmuRetainsSchedulerBarrier) {
    run_dfx_barrier_enabled_case(/*dump_args=*/false, /*pmu=*/true, /*chip_swimlane=*/false);
}

TEST(HeadInitHandshake, DfxEnabledChipSwimlaneRetainsSchedulerBarrier) {
    run_dfx_barrier_enabled_case(/*dump_args=*/false, /*pmu=*/false, /*chip_swimlane=*/true);
}

TEST(HeadInitHandshake, DfxEnabledPmuHandshakeFailureSkipsStaleFinalize) {
    ExecutorRunFixture fix;
    AlignedBuffer pmu_buf;
    pmu_buf.allocate(sizeof(PmuDataHeader) + static_cast<size_t>(kWorkers) * sizeof(PmuBufferState));
    std::vector<PmuBuffer> pmu_retained_bufs(static_cast<size_t>(kWorkers));
    std::vector<uint64_t> pmu_reg_addrs(PLATFORM_MAX_CORES, 0);
    auto arm_pmu = [&] {
        set_pmu_enabled(true);
        for (int32_t i = 0; i < kWorkers; ++i) {
            const size_t phys = 10U + static_cast<size_t>(i);
            fix.shared->workers[i].physical_core_id = static_cast<uint32_t>(phys);
            pmu_retained_bufs[static_cast<size_t>(i)].count = 0;
            get_pmu_buffer_state(pmu_buf.data(), i)->current_buf_ptr =
                reinterpret_cast<uint64_t>(&pmu_retained_bufs[static_cast<size_t>(i)]);
            pmu_reg_addrs[phys] = fix.regs.reg_addrs[phys];
        }
        set_platform_pmu_base(reinterpret_cast<uint64_t>(pmu_buf.data()));
        set_platform_pmu_reg_addrs(reinterpret_cast<uint64_t>(pmu_reg_addrs.data()));
    };

    // Run 1 populates static PMU register/saved-ctrl0 caches across all cores.
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
    arm_pmu();
    for (int32_t i = 0; i < kWorkers; ++i) {
        *get_reg_ptr(fix.regs.reg_addrs[10U + static_cast<size_t>(i)], RegId::PMU_CTRL_0) = 0x55aaU;
    }
    auto r0 = fix.async_execute(0);
    auto r1 = fix.async_execute(1);
    auto r2 = fix.async_execute(2);
    ASSERT_EQ(r0.get(), 0);
    ASSERT_EQ(r1.get(), 0);
    ASSERT_EQ(r2.get(), 0);
    fix.cleanup_callables();

    // Run 2 fails handshake on core 0 (leader); pause leader before abort_handshake()
    // so fatal_shutdown_started_ is still false, inject init_failed_ while follower is
    // parked inside init()'s wait loop, and prove follower stays waiting for init_done_
    // instead of exiting early and restoring stale ctrl0 onto PMU_CTRL_0.
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
    arm_pmu();
    constexpr uint32_t kSentinelCtrl0 = 0xDEADBEEFU;
    for (int32_t i = 0; i < kWorkers; ++i) {
        *get_reg_ptr(fix.regs.reg_addrs[10U + static_cast<size_t>(i)], RegId::PMU_CTRL_0) = kSentinelCtrl0;
    }
    fix.shared->workers[0].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate t0_fail_pause;
    PauseGate t1_spin_before;
    PauseGate t1_spin_after;
    PauseGate config_pause;
    arm_log_pause("Core 0 reported invalid physical_core_id", 0, &t0_fail_pause, true);
    arm_config_pause(&config_pause, true);

    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    RAIIScopeGuard release_pauses([&] {
        t1_spin_before.signal();
        t0_fail_pause.signal();
        config_pause.signal();
    });
    f0 = fix.async_execute(0);
    f1 = fix.async_execute(1);
    f2 = fix.async_execute(2);
    ASSERT_EQ(config_pause.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(t0_fail_pause.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire) == 1;
    }));
    arm_spin_wait(1, &t1_spin_before, true);
    ASSERT_EQ(t1_spin_before.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_FALSE(g_aicpu_executor.init_done_.load(std::memory_order_acquire));

    g_aicpu_executor.init_failed_.store(true, std::memory_order_release);
    arm_spin_wait(1, &t1_spin_after, false);
    t1_spin_before.signal();
    ASSERT_EQ(t1_spin_after.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_TRUE(g_aicpu_executor.init_failed_.load(std::memory_order_acquire));
    EXPECT_FALSE(g_aicpu_executor.init_done_.load(std::memory_order_acquire));
    EXPECT_EQ(f1.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    t0_fail_pause.signal();
    ASSERT_EQ(f0.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(f1.wait_for(kWaitLimit), std::future_status::ready);
    config_pause.signal();
    EXPECT_EQ(f0.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f1.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f2.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    for (int32_t i = 0; i < kWorkers; ++i) {
        EXPECT_EQ(*get_reg_ptr(fix.regs.reg_addrs[10U + static_cast<size_t>(i)], RegId::PMU_CTRL_0), kSentinelCtrl0);
    }
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, DecoupledOrchOverlapsConfigValidateWithLeaderPreHandshake) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, true, 0});
    std::future<int32_t> t0_future;
    std::future<int32_t> t1_future;
    std::future<int32_t> t2_future;
    PauseGate leader_gate;
    PauseGate config_gate;
    PauseGate orch_wait_gate;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_config_pause(&config_gate, true);

    auto run_peer = [&](int32_t tid) {
        return std::async(std::launch::async, [&fix, tid] {
            AffinityThreadGuard bind(tid);
            return (g_aicpu_executor.init(&fix.runtime) == 0) ? g_aicpu_executor.run(&fix.runtime) : -1;
        });
    };

    t0_future = run_peer(0);
    ASSERT_EQ(leader_gate.entered.wait_for(kWaitLimit), std::future_status::ready);

    // Orch skips hs_setup_done_ in init(), enters ConfigValidate while leader is paused, then waits on hs_setup_done_.
    t2_future = run_peer(2);
    ASSERT_EQ(config_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_FALSE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));

    arm_spin_wait(2, &orch_wait_gate);
    config_gate.signal();
    ASSERT_EQ(orch_wait_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);

    leader_gate.signal();
    t1_future = run_peer(1);

    EXPECT_EQ(t0_future.get(), 0);
    EXPECT_EQ(t1_future.get(), 0);
    EXPECT_EQ(t2_future.get(), 0);
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));
    EXPECT_EQ(rt, nullptr);
}

TEST(HeadInitHandshake, DecoupledOrchExitsCleanlyWhenLeaderInitFails) {
    ExecutorRunFixture fix;
    // worker_count = 4 fails pre_handshake_init() after setting hs_setup_done_ + init_failed_.
    fix.setup(SetupOpts{true, 3, 4, false, false, true, false, 0});
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    PauseGate leader_gate;
    PauseGate config_gate;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_config_pause(&config_gate, false);

    f0 = fix.async_execute(0);
    ASSERT_EQ(leader_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    f2 = fix.async_execute(2);
    ASSERT_EQ(config_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    f1 = fix.async_execute(1);
    leader_gate.signal();

    EXPECT_EQ(f0.get(), -1);
    EXPECT_EQ(f1.get(), -1);
    EXPECT_EQ(f2.get(), -1);
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, ConfigValidateFailureAndPreCallbackAbortReleaseSchedulers) {
    // Subcase A: ConfigValidate fails while leader is paused before hs_setup_done_;
    // orchestrator waits for hs_setup_done_ before handle_failure()/shutdown() and
    // releases schedulers cleanly with rt == nullptr.
    {
        ExecutorRunFixture fix;
        fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
        g_hooks.expected_arg_count.store(2, std::memory_order_release);
        PauseGate leader_gate;
        PauseGate orch_wait_gate;
        arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
        arm_spin_wait(2, &orch_wait_gate);
        std::future<int32_t> f0;
        std::future<int32_t> f1;
        std::future<int32_t> f2;
        RAIIScopeGuard release_leader([&] {
            leader_gate.signal();
        });

        f0 = fix.async_execute(0);
        ASSERT_EQ(leader_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
        f2 = fix.async_execute(2);
        ASSERT_EQ(orch_wait_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
        EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));
        EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));
        EXPECT_EQ(f2.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

        leader_gate.signal();
        f1 = fix.async_execute(1);
        EXPECT_EQ(f0.get(), 0);
        EXPECT_EQ(f1.get(), 0);
        EXPECT_EQ(f2.get(), -1);
        EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
        for (int32_t core = 0; core < kWorkers; ++core) {
            EXPECT_EQ(retire_count_for(fix.regs.reg_addrs[static_cast<size_t>(core)]), 1);
        }

        // Next launch on the same fixture must succeed cleanly.
        with_armed_hooks([](ArmedHooks &a) {
            a = ArmedHooks{};
        });
        g_hooks.expected_arg_count.store(0, std::memory_order_release);
        g_hooks.func_calls.store(0, std::memory_order_release);
        fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
        auto r0 = fix.async_execute(0);
        auto r1 = fix.async_execute(1);
        auto r2 = fix.async_execute(2);
        EXPECT_EQ(r0.get(), 0);
        EXPECT_EQ(r1.get(), 0);
        EXPECT_EQ(r2.get(), 0);
        EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
        fix.cleanup_callables();
    }

    // Subcase B: abort observed inside bind callback unbinds once and closes ORCH_PHASES terminal.
    {
        SwimlaneTestFixture swimlane;
        ExecutorRunFixture fix;
        swimlane.init(kWorkers);
        fix.setup(
            SetupOpts{true, 3, kWorkers, false, true, true, true, static_cast<uint32_t>(ChipSwimlaneLevel::ORCH_PHASES)}
        );
        {
            std::lock_guard<std::mutex> lock(g_hooks.mu);
            g_hooks.on_bind_body = [] {
                g_aicpu_executor.init_failed_.store(true, std::memory_order_release);
            };
        }
        // Wait for thread 1 to enter run() (past init_done_ and init_failed_ checks)
        // before launching the orchestrator so on_bind_body cannot abort init() early.
        PauseGate t1_in_run;
        std::future<int32_t> f0;
        std::future<int32_t> f1;
        std::future<int32_t> f2;
        arm_affinity_set(1, &t1_in_run);
        RAIIScopeGuard release_scheds([&] {
            if (!f2.valid()) {
                with_armed_hooks([&](ArmedHooks &a) {
                    if (a.affinity_set_gate == &t1_in_run) a.affinity_set_gate = nullptr;
                });
                g_aicpu_executor.init_failed_.store(true, std::memory_order_release);
                g_aicpu_executor.runtime_init_ready_.store(true, std::memory_order_release);
            }
        });
        f0 = fix.async_execute(0);
        f1 = fix.async_execute(1);
        ASSERT_EQ(t1_in_run.entered.wait_for(kWaitLimit), std::future_status::ready);
        f2 = fix.async_execute(2);
        EXPECT_EQ(f0.get(), 0);
        EXPECT_EQ(f1.get(), 0);
        EXPECT_EQ(f2.get(), -1);
        EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
        EXPECT_EQ(g_hooks.bind_calls.load(std::memory_order_acquire), 1);
        EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
        EXPECT_EQ(
            swimlane.term_bank[PLATFORM_RUN_TERMINAL_ORCH_PHASE_BASE + 0].recording_key,
            SwimlaneTestFixture::kRecordingKey
        );
        fix.cleanup_callables();
    }

    // Subcase C: late scheduler failing init() via aicpu_execute() completes completion_gate_ and cleans up rt.
    {
        ExecutorRunFixture fix;
        fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, true, 0});
        {
            std::lock_guard<std::mutex> lock(g_hooks.mu);
            g_hooks.on_bind_body = [] {
                g_aicpu_executor.init_failed_.store(true, std::memory_order_release);
            };
        }
        std::promise<void> t0_done;
        std::future<void> t0_ready = t0_done.get_future();
        auto f0 = std::async(std::launch::async, [&] {
            AffinityThreadGuard bind(0);
            const int32_t rc = g_aicpu_executor.init(&fix.runtime);
            t0_done.set_value();
            const int32_t rrc = (rc == 0) ? g_aicpu_executor.run(&fix.runtime) :
                                            g_aicpu_executor.finish_failed_init_participant(&fix.runtime);
            g_aicpu_executor.cleanup_if_last(&fix.runtime);
            return rrc;
        });
        ASSERT_EQ(t0_ready.wait_for(kWaitLimit), std::future_status::ready);
        auto f2 = fix.async_execute(2);
        EXPECT_EQ(f2.get(), -1);
        auto f1 = fix.async_execute(1);
        EXPECT_EQ(f0.get(), 0);
        EXPECT_EQ(f1.get(), -1);
        EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
        fix.cleanup_callables();
    }
}

TEST(HeadInitHandshake, SerialAndUnboundFallbackWaitForHsSetupDoneInInit) {
    for (const bool serial_mode : {true, false}) {
        SCOPED_TRACE(serial_mode);
        ExecutorRunFixture fix;
        fix.setup(SetupOpts{true, 3, kWorkers, serial_mode, false, false, false, 0});
        PauseGate leader_gate;
        PauseGate orch_spin;
        std::atomic<bool> orch_init_returned{false};
        std::atomic<bool> release_t2_gate{false};
        std::promise<std::thread::id> t2_id_promise;
        std::future<int32_t> t0_future;
        std::future<int32_t> t1_future;
        std::future<int32_t> t2_future;
        RAIIScopeGuard release_gates([&] {
            release_t2_gate.store(true, std::memory_order_release);
            leader_gate.signal();
        });
        arm_log_pause("AicpuExecutor: Initializing", serial_mode ? 0 : -1, &leader_gate, true);

        t0_future = fix.async_init(serial_mode ? 0 : -1);
        ASSERT_EQ(leader_gate.entered.wait_for(kWaitLimit), std::future_status::ready);

        if (!serial_mode) {
            t1_future = fix.async_init(-1);
            ASSERT_TRUE(wait_until([&] {
                return g_aicpu_executor.hs_thread_seq_.load(std::memory_order_acquire) >= 2;
            }));
            std::future<std::thread::id> t2_id_future = t2_id_promise.get_future();
            t2_future = std::async(std::launch::async, [&] {
                AffinityThreadGuard bind(-1);
                t2_id_promise.set_value(std::this_thread::get_id());
                while (!release_t2_gate.load(std::memory_order_acquire))
                    std::this_thread::yield();
                const int32_t rc = g_aicpu_executor.init(&fix.runtime);
                orch_init_returned.store(true, std::memory_order_release);
                return rc;
            });
            ASSERT_EQ(t2_id_future.wait_for(kWaitLimit), std::future_status::ready);
            arm_spin_wait_thread(t2_id_future.get(), &orch_spin);
            release_t2_gate.store(true, std::memory_order_release);
        } else {
            arm_spin_wait(2, &orch_spin);
            t2_future = std::async(std::launch::async, [&] {
                AffinityThreadGuard bind(2);
                const int32_t rc = g_aicpu_executor.init(&fix.runtime);
                orch_init_returned.store(true, std::memory_order_release);
                return rc;
            });
            t1_future = fix.async_init(1);
        }

        ASSERT_EQ(orch_spin.entered.wait_for(kWaitLimit), std::future_status::ready);
        EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));
        EXPECT_FALSE(orch_init_returned.load(std::memory_order_acquire));

        leader_gate.signal();
        EXPECT_EQ(t0_future.get(), 0);
        EXPECT_EQ(t1_future.get(), 0);
        EXPECT_EQ(t2_future.get(), 0);
        EXPECT_TRUE(orch_init_returned.load(std::memory_order_acquire));
    }
}

TEST(HeadInitHandshake, ZeroTaskPeerReacquiresRuntimeReadyAfterEarlyCompletion) {
    SwimlaneTestFixture swimlane;
    ExecutorRunFixture fix;
    AlignedBuffer phase_buf;
    phase_buf.allocate(device_phase_buffer_bytes(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH));
    auto *phase_records = reinterpret_cast<AicpuPhaseRecord *>(phase_buf.data() + aicpu_phase_buffer_offset());
    for (int i = 0; i < aicpu_phase_buffer_slots(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH); ++i) {
        phase_records[i] = {kPhaseUnset, 0};
    }
    swimlane.init(kWorkers);
    set_platform_phase_base(reinterpret_cast<uint64_t>(phase_buf.data()));
    fix.setup(
        SetupOpts{true, 3, kWorkers, false, true, true, false, static_cast<uint32_t>(ChipSwimlaneLevel::SCHED_PHASES)}
    );

    PauseGate t1_ready;
    PauseGate t1_release;
    t1_release.pause = true;
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    RAIIScopeGuard release_t1([&] {
        t1_release.signal();
    });
    auto run_peer = [&](int32_t tid) {
        AffinityThreadGuard bind(tid);
        EXPECT_EQ(g_aicpu_executor.init(&fix.runtime), 0);
        if (tid == 1) {
            t1_ready.mark_entered();
            t1_release.release.wait();
        }
        return g_aicpu_executor.run(&fix.runtime);
    };

    f0 = std::async(std::launch::async, run_peer, 0);
    f1 = std::async(std::launch::async, run_peer, 1);
    f2 = std::async(std::launch::async, run_peer, 2);

    ASSERT_EQ(t1_ready.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.sched_ctx_.is_completed();
    }));
    t1_release.signal();

    EXPECT_EQ(f0.get(), 0);
    EXPECT_EQ(f1.get(), 0);
    EXPECT_EQ(f2.get(), 0);
    EXPECT_EQ(g_aicpu_executor.normal_path_claims_.load(std::memory_order_acquire), 3);
    EXPECT_EQ(
        swimlane.term_bank[PLATFORM_RUN_TERMINAL_SCHED_PHASE_BASE + 1].recording_key, SwimlaneTestFixture::kRecordingKey
    );
    EXPECT_EQ(phase_records[1 * NUM_AICPU_PHASES + static_cast<int>(AicpuPhase::SchedWindow)].start_cycle, kPhaseUnset);
}

TEST(HeadInitHandshake, LateHandshakeFailureDuringPeerDispatchIsRaceFree) {
    PauseGate publish_pause;
    // Start COND at AICORE_IDLE_VALUE (matching #3932's pre-ready reset) and publish
    // FIN(1) only after observing DATA_MAIN_BASE == 1.
    run_late_handshake_failure_case(
        true, static_cast<uint32_t>(AICORE_IDLE_VALUE),
        [&] {
            MixedKernels mk{};
            mk.aic_kernel_id = 0;
            CoreTaskArgs args;
            const uint64_t core0_reg = reinterpret_cast<const uint64_t *>(get_platform_regs())[0];
            (void)rt->ops->submit_task(rt, mk, args);
            ASSERT_TRUE(wait_until([&] {
                return reg_load_acquire(get_reg_ptr(core0_reg, RegId::DATA_MAIN_BASE)) == 1U;
            }));
            reg_store_release(get_reg_ptr(core0_reg, RegId::COND), static_cast<uint32_t>(MAKE_FIN_VALUE(1)));
            ASSERT_TRUE(wait_until([&] {
                return g_aicpu_executor.sched_ctx_.completed_tasks_count() >= 1;
            }));
            (void)rt->ops->submit_task(rt, mk, args);
            publish_pause.release.wait();
        },
        publish_pause, &publish_pause, /*verify_same_fixture_reuse=*/true
    );
}

TEST(HeadInitHandshake, LateHandshakeFailureBeforeBindRuntimeIsRaceFree) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{false, 3, kWorkers, false, true, true, true, 0});
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate config_pause;
    PauseGate t0_in_run;
    PauseGate t1_hs;
    // Pause orchestrator inside ConfigValidate (before SmReset and bind_runtime(rt)),
    // and hold core 5 until thread 0 enters run() past init()'s handshake_failed_ check.
    arm_config_pause(&config_pause, true);
    arm_affinity_set(0, &t0_in_run);
    arm_handshake_enter(1, &t1_hs);
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    RAIIScopeGuard release_all([&] {
        with_armed_hooks([&](ArmedHooks &a) {
            if (a.affinity_set_gate == &t0_in_run) a.affinity_set_gate = nullptr;
        });
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
        config_pause.signal();
    });

    f0 = fix.async_execute(0);
    f1 = fix.async_execute(1);
    ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(t0_in_run.entered.wait_for(kWaitLimit), std::future_status::ready);
    f2 = fix.async_execute(2);
    ASSERT_EQ(config_pause.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));

    __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    ASSERT_EQ(f1.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(f1.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));

    config_pause.signal();
    EXPECT_EQ(f0.get(), 0);
    EXPECT_EQ(f2.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    EXPECT_EQ(g_hooks.bind_calls.load(std::memory_order_acquire), 0);
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, LateSchedulerAfterHandshakeAbortStillRetiresValidCores) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
    // Core 0 belongs to thread 0; thread 1's cores {1, 4, 5} remain valid.
    fix.shared->workers[0].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate abort_done;
    PauseGate config_pause;
    arm_log_pause("Aborting run during initialization", 0, &abort_done, false);
    arm_config_pause(&config_pause, true);
    std::future<int32_t> f0;
    std::future<int32_t> f2;
    std::future<int32_t> f1;
    RAIIScopeGuard release_config([&] {
        config_pause.signal();
    });

    f0 = fix.async_execute(0);
    f2 = fix.async_execute(2);
    ASSERT_EQ(config_pause.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(abort_done.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.init_failed_.load(std::memory_order_acquire) &&
               g_aicpu_executor.sched_ctx_.is_completed();
    }));

    // Launch thread 1 only after thread 0 has already aborted; thread 1 must
    // still handshake and retire its own valid cores {1, 4, 5} exactly once.
    f1 = fix.async_execute(1);
    config_pause.signal();
    EXPECT_EQ(f0.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f1.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f2.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    for (int32_t core : {1, 4, 5}) {
        EXPECT_EQ(retire_count_for(fix.regs.reg_addrs[static_cast<size_t>(core)]), 1);
        EXPECT_EQ(
            *get_reg_ptr(fix.regs.reg_addrs[static_cast<size_t>(core)], RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL
        );
    }
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, SerialHandshakeFailureReportsDedicatedErrorCode) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{true, 3, kWorkers, /*serial_orch_sched=*/true, true, true, false, 0});
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    auto f0 = fix.async_execute(0);
    auto f1 = fix.async_execute(1);
    auto f2 = fix.async_execute(2);
    EXPECT_EQ(f0.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f1.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(f2.get(), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, UnreadyPeerDuringTimeoutAndClassificationIsRaceFree) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{false, 3, kWorkers, false, true, true, false, 0});
    PauseGate t1_hs;
    PauseGate orch_done_check;
    arm_handshake_enter(1, &t1_hs);
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    RAIIScopeGuard release_core5([&] {
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    });
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        g_hooks.on_func_body = [&] {
            ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
            ASSERT_TRUE(wait_until([&] {
                return g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire) &&
                       SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0);
            }));
            // Publish an unqueued pending slot so owner-scoped classify_stall_reason()
            // runs while thread 1 is still handshaking and publishing cores {1, 4, 5}.
            SharedMemoryRingHeader &ring = *rt->scheduler.ring_sched_states[0].ring;
            const int32_t slot_idx = ring.fc.current_task_index.load(std::memory_order_relaxed);
            ChipTaskSlotState &slot = ring.get_slot_state_by_task_id(slot_idx);
            slot.task_state.store(CHIP_TASK_PENDING, std::memory_order_relaxed);
            slot.fanin_refcount.store(0, std::memory_order_relaxed);
            ring.fc.current_task_index.store(slot_idx + 1, std::memory_order_release);
            RAIIScopeGuard restore_ring([&] {
                slot.task_state.store(CHIP_TASK_COMPLETED, std::memory_order_relaxed);
                ring.fc.current_task_index.store(slot_idx, std::memory_order_release);
            });

            EXPECT_FALSE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1));
            EXPECT_EQ(
                SchedulerContextTestPeer::classify_stall_reason(g_aicpu_executor.sched_ctx_, 0, 1, 0).cnt_running, 0
            );
            SchedulerContextTestPeer::log_stall_diagnostics(
                g_aicpu_executor.sched_ctx_, 0, 1, StallDumpReport::Periodic
            );

            __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
            const auto deadline = std::chrono::steady_clock::now() + kWaitLimit;
            while (!SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1) &&
                   std::chrono::steady_clock::now() < deadline) {
                EXPECT_EQ(
                    SchedulerContextTestPeer::classify_stall_reason(g_aicpu_executor.sched_ctx_, 0, 1, 0).cnt_running, 0
                );
                std::this_thread::yield();
            }
            EXPECT_TRUE(wait_until([&] {
                for (int32_t cid : {1, 4, 5}) {
                    if (!SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, cid)) {
                        return false;
                    }
                }
                return true;
            }));
            EXPECT_EQ(
                SchedulerContextTestPeer::classify_stall_reason(g_aicpu_executor.sched_ctx_, 0, 1, 0).cnt_running, 0
            );
            SchedulerContextTestPeer::log_stall_diagnostics(
                g_aicpu_executor.sched_ctx_, 0, 1, StallDumpReport::Periodic
            );
            orch_done_check.mark_entered();
        };
    }

    f0 = fix.async_execute(0);
    f1 = fix.async_execute(1);
    ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire) &&
               SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0);
    }));
    f2 = fix.async_execute(2);
    ASSERT_EQ(orch_done_check.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(f0.get(), 0);
    EXPECT_EQ(f1.get(), 0);
    EXPECT_EQ(f2.get(), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, HandshakeFailureBetweenBindRuntimeAndInitReadyPreservesErrorCode) {
    ExecutorRunFixture fix;
    AlignedBuffer phase_buf;
    phase_buf.allocate(device_phase_buffer_bytes(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH));
    set_platform_phase_base(reinterpret_cast<uint64_t>(phase_buf.data()));
    NativeInvocationGuard native_guard;
    ASSERT_EQ(native_guard.begin(3), 0);

    fix.setup(SetupOpts{false, 3, kWorkers, false, true, true, true, 0});
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate t1_hs;
    PauseGate t0_in_run;
    PauseGate after_bind_pause;
    PauseGate t1_abort_pause;
    PauseGate t2_completed;
    arm_handshake_enter(1, &t1_hs);
    arm_affinity_set(0, &t0_in_run);
    // Thread 2 hits get_sys_cnt_aicpu() 6 times before ~AicpuPhaseScope(SmReset)
    // (Preamble s/e, GraphBuild s, ConfigValidate s/e, SmReset s), so call #6
    // pauses between sched_ctx_.bind_runtime(rt) and runtime_init_ready_ = true.
    arm_sys_cnt(2, 6, &after_bind_pause, true);
    arm_log_pause("Aborting run during initialization", 1, &t1_abort_pause, true);

    int32_t exec_rcs[3]{};
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    RAIIScopeGuard release_all([&] {
        with_armed_hooks([&](ArmedHooks &a) {
            if (a.affinity_set_gate == &t0_in_run) a.affinity_set_gate = nullptr;
        });
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
        after_bind_pause.signal();
        t1_abort_pause.signal();
    });

    auto run_peer = [&](int32_t tid) {
        AffinityThreadGuard bind(tid);
        const int32_t rc = aicpu_execute(&fix.runtime);
        exec_rcs[tid] = rc;
        return aicpu_finish_native_invocation(tid, rc);
    };
    f0 = std::async(std::launch::async, run_peer, 0);
    f1 = std::async(std::launch::async, run_peer, 1);
    ASSERT_EQ(t1_hs.entered.wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(t0_in_run.entered.wait_for(kWaitLimit), std::future_status::ready);
    f2 = std::async(std::launch::async, run_peer, 2);

    ASSERT_EQ(after_bind_pause.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));

    __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    ASSERT_EQ(t1_abort_pause.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));
    EXPECT_TRUE(g_aicpu_executor.init_failed_.load(std::memory_order_acquire));
    const auto *sm_hdr = static_cast<const SharedMemoryHeader *>(fix.prebuilt.sm);
    EXPECT_EQ(sm_hdr->sched_error_code.load(std::memory_order_acquire), 0);
    EXPECT_EQ(sm_hdr->orch_error_code.load(std::memory_order_acquire), 0);

    arm_log_pause("Thread 2: Completed", 2, &t2_completed, false);
    after_bind_pause.signal();
    ASSERT_EQ(t2_completed.entered.wait_for(kWaitLimit), std::future_status::ready);
    t1_abort_pause.signal();

    const int32_t fin_rcs[3] = {f0.get(), f1.get(), f2.get()};
    EXPECT_EQ(exec_rcs[1], -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(exec_rcs[2], -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    int32_t failed_fin = 0;
    for (int32_t fin : fin_rcs) {
        if (fin == -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED) {
            ++failed_fin;
        } else {
            EXPECT_EQ(fin, 0);
        }
    }
    EXPECT_EQ(failed_fin, 1);
    const auto terminal = device_run_result_terminal(native_guard.storage.result);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    // The idempotent post-handshake abort_handshake() call runs after thread 2
    // publishes runtime_init_ready_, so the header now carries 300206 too.
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
    EXPECT_EQ(sm_hdr->sched_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(sm_hdr->orch_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    EXPECT_EQ(g_hooks.bind_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);

    // Same fixture must recover cleanly on the following native invocation.
    with_armed_hooks([](ArmedHooks &a) {
        a = ArmedHooks{};
    });
    g_hooks.func_calls.store(0, std::memory_order_release);
    g_hooks.bind_calls.store(0, std::memory_order_release);
    g_hooks.unbind_calls.store(0, std::memory_order_release);
    ASSERT_EQ(native_guard.begin(3), 0);
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, true, 0});
    auto r0 = std::async(std::launch::async, run_peer, 0);
    auto r1 = std::async(std::launch::async, run_peer, 1);
    auto r2 = std::async(std::launch::async, run_peer, 2);
    EXPECT_EQ(r0.get(), 0);
    EXPECT_EQ(r1.get(), 0);
    EXPECT_EQ(r2.get(), 0);
    EXPECT_EQ(device_run_result_terminal(native_guard.storage.result).state, DeviceRunTerminalState::Succeeded);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, BarrierFreeEarlyFailureBroadcastsBeforePeerCoreReports) {
    ExecutorRunFixture fix;
    NativeInvocationGuard native_guard;
    ASSERT_EQ(native_guard.begin(3), 0);
    fix.setup(SetupOpts{false, 3, kWorkers, false, true, true, false, 0});
    fix.shared->workers[1].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate t2_completed;
    arm_log_pause("Thread 2: Completed", 2, &t2_completed, false);

    int32_t exec_rcs[3]{};
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    RAIIScopeGuard release_core5([&] {
        __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    });

    auto run_peer = [&](int32_t tid) {
        AffinityThreadGuard bind(tid);
        const int32_t rc = aicpu_execute(&fix.runtime);
        exec_rcs[tid] = rc;
        return aicpu_finish_native_invocation(tid, rc);
    };
    f0 = std::async(std::launch::async, run_peer, 0);
    f1 = std::async(std::launch::async, run_peer, 1);
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire) &&
               SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0) &&
               g_aicpu_executor.init_failed_.load(std::memory_order_acquire) &&
               g_aicpu_executor.sched_ctx_.is_completed() && retire_count_for(fix.regs.reg_addrs[0]) == 1;
    }));
    EXPECT_EQ(__atomic_load_n(&fix.shared->workers[5].aicore_done, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(
        g_aicpu_executor.init_error_code_.load(std::memory_order_acquire), -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED
    );

    f2 = std::async(std::launch::async, run_peer, 2);
    ASSERT_EQ(t2_completed.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(__atomic_load_n(&fix.shared->workers[5].aicore_done, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);

    __atomic_store_n(&fix.shared->workers[5].aicore_done, 1U, __ATOMIC_RELEASE);
    const int32_t fin_rcs[3] = {f0.get(), f1.get(), f2.get()};
    EXPECT_EQ(exec_rcs[1], -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(exec_rcs[2], -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    int32_t failed_fin = 0;
    for (int32_t fin : fin_rcs) {
        if (fin == -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED) {
            ++failed_fin;
        } else {
            EXPECT_EQ(fin, 0);
        }
    }
    EXPECT_EQ(failed_fin, 1);
    const auto terminal = device_run_result_terminal(native_guard.storage.result);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    for (int32_t core : {0, 2, 3, 4, 5}) {
        EXPECT_EQ(retire_count_for(fix.regs.reg_addrs[static_cast<size_t>(core)]), 1);
    }
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, ThreeSchedulerHandshakeFailureSkipsEmergencyStallSnapshot) {
    ExecutorRunFixture fix;
    NativeInvocationGuard native_guard;
    ASSERT_EQ(native_guard.begin(4), 0);
    fix.setup(SetupOpts{true, 4, 9, false, true, true, false, 0});
    fix.shared->workers[1].physical_core_id = PLATFORM_MAX_CORES + 7;
    __atomic_store_n(&fix.shared->workers[1].aicore_done, 0U, __ATOMIC_RELEASE);
    PauseGate race_checked;
    std::string shutdown_stderr;
    bool capturing_stderr = false;
    RAIIScopeGuard stop_capture([&] {
        if (capturing_stderr) {
            shutdown_stderr = testing::internal::GetCapturedStderr();
            capturing_stderr = false;
        }
    });
    int32_t exec_rcs[4]{};
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    std::future<int32_t> f3;
    RAIIScopeGuard release_core1([&] {
        __atomic_store_n(&fix.shared->workers[1].aicore_done, 1U, __ATOMIC_RELEASE);
    });
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        g_hooks.on_func_body = [&] {
            ASSERT_TRUE(wait_until([&] {
                return g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire);
            }));
            // Capture stderr before publishing the failure so whichever thread wins
            // emergency_shutdown() is observed deterministically.
            testing::internal::CaptureStderr();
            capturing_stderr = true;
            auto *sm_hdr = static_cast<SharedMemoryHeader *>(fix.prebuilt.sm);
            SchedulerContextTestPeer::set_handshake_failed(g_aicpu_executor.sched_ctx_, true);
            latch_scheduler_error(sm_hdr, 1, SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
            int32_t expected = SIMPLER_ERROR_NONE;
            sm_hdr->orch_error_code.compare_exchange_strong(
                expected, SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED, std::memory_order_acq_rel
            );
            SchedulerContextTestPeer::emergency_shutdown(g_aicpu_executor.sched_ctx_, &fix.runtime, 2);
            race_checked.mark_entered();
        };
    }

    auto run_peer = [&](int32_t tid) {
        AffinityThreadGuard bind(tid);
        const int32_t rc = aicpu_execute(&fix.runtime);
        exec_rcs[tid] = rc;
        return aicpu_finish_native_invocation(tid, rc);
    };
    f0 = std::async(std::launch::async, run_peer, 0);
    f1 = std::async(std::launch::async, run_peer, 1);
    f2 = std::async(std::launch::async, run_peer, 2);
    ASSERT_TRUE(wait_until([&] {
        // Wait until threads 0 and 2 have returned from init() and entered run(),
        // so neither can observe handshake_failed_ inside init() and win abort_handshake().
        constexpr uint32_t kSched02Mask = (1U << 0) | (1U << 2);
        return g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire) &&
               (g_hooks.entered_run_mask.load(std::memory_order_acquire) & kSched02Mask) == kSched02Mask;
    }));
    f3 = std::async(std::launch::async, run_peer, 3);
    ASSERT_EQ(race_checked.entered.wait_for(kWaitLimit), std::future_status::ready);
    __atomic_store_n(&fix.shared->workers[1].aicore_done, 1U, __ATOMIC_RELEASE);

    const int32_t fin_rcs[4] = {f0.get(), f1.get(), f2.get(), f3.get()};
    if (capturing_stderr) {
        shutdown_stderr = testing::internal::GetCapturedStderr();
        capturing_stderr = false;
    }
    EXPECT_NE(shutdown_stderr.find("Emergency shutdown:"), std::string::npos) << shutdown_stderr;
    EXPECT_EQ(shutdown_stderr.find("SHUTDOWN_SNAPSHOT"), std::string::npos) << shutdown_stderr;
    EXPECT_EQ(exec_rcs[1], -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    int32_t failed_fin = 0;
    for (int32_t fin : fin_rcs) {
        if (fin == -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED) {
            ++failed_fin;
        } else {
            EXPECT_EQ(fin, 0);
        }
    }
    EXPECT_EQ(failed_fin, 1);
    const auto terminal = device_run_result_terminal(native_guard.storage.result);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    for (int32_t core : {0, 2, 3, 4, 5, 6, 7, 8}) {
        EXPECT_EQ(retire_count_for(fix.regs.reg_addrs[static_cast<size_t>(core)]), 1);
    }
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, DfxEnabledScopeStatsWaitsForSetupDoneBeforeConfigValidate) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
    set_scope_stats_enabled(true);
    PauseGate leader_gate;
    PauseGate orch_wait_gate;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_spin_wait(2, &orch_wait_gate);
    std::future<int32_t> f0;
    std::future<int32_t> f1;
    std::future<int32_t> f2;
    RAIIScopeGuard release_leader([&] {
        leader_gate.signal();
    });

    f0 = fix.async_execute(0);
    f1 = fix.async_execute(1);
    ASSERT_EQ(leader_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    f2 = fix.async_execute(2);
    ASSERT_EQ(orch_wait_gate.entered.wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 0);
    EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));

    leader_gate.signal();
    EXPECT_EQ(f0.get(), 0);
    EXPECT_EQ(f1.get(), 0);
    EXPECT_EQ(f2.get(), 0);
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));

    // Config failure and subsequent recovery run must preserve the same ordering.
    with_armed_hooks([](ArmedHooks &a) {
        a = ArmedHooks{};
    });
    g_hooks.config_calls.store(0, std::memory_order_release);
    g_hooks.func_calls.store(0, std::memory_order_release);
    g_hooks.observed_hs_setup_done.store(false, std::memory_order_release);
    g_hooks.expected_arg_count.store(1, std::memory_order_release);
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
    auto c0 = fix.async_execute(0);
    auto c1 = fix.async_execute(1);
    auto c2 = fix.async_execute(2);
    EXPECT_EQ(c0.get(), 0);
    EXPECT_EQ(c1.get(), 0);
    EXPECT_EQ(c2.get(), -1);
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    EXPECT_TRUE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));

    g_hooks.config_calls.store(0, std::memory_order_release);
    g_hooks.observed_hs_setup_done.store(false, std::memory_order_release);
    g_hooks.expected_arg_count.store(0, std::memory_order_release);
    fix.setup(SetupOpts{true, 3, kWorkers, false, true, true, false, 0});
    auto r0 = fix.async_execute(0);
    auto r1 = fix.async_execute(1);
    auto r2 = fix.async_execute(2);
    EXPECT_EQ(r0.get(), 0);
    EXPECT_EQ(r1.get(), 0);
    EXPECT_EQ(r2.get(), 0);
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, LateHandshakeFailureWakesOrchestratorBlockedInTensorWait) {
    PauseGate orch_waiting;
    run_late_handshake_failure_case(
        false, 0U,
        [&] {
            uint32_t shape[1] = {1};
            TensorCreateInfo ci(shape, 1, DataType::UINT32);
            MixedKernels mk{};
            mk.aic_kernel_id = 0;
            CoreTaskArgs args;
            args.add_output(ci);
            const TaskOutputTensors out = rt->ops->submit_task(rt, mk, args);
            ASSERT_EQ(out.size(), 1u);
            arm_sys_cnt(2, 1, &orch_waiting);
            const uint32_t idx = 0;
            (void)rt->ops->get_tensor_data(rt, out.get_ref(0), 1, &idx, nullptr, 0);
        },
        orch_waiting, nullptr
    );
}

}  // namespace
