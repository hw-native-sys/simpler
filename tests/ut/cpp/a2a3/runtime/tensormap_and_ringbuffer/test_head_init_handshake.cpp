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
constexpr int32_t kHandshakeError = -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED;

struct NativeRun {
    NativeInvocationResultStorage storage{};
    std::vector<int32_t> exec_rcs;

    ~NativeRun() { aicpu_begin_native_invocation(1, 0); }
    int32_t begin(int32_t participants) {
        storage = {};
        exec_rcs.assign(participants, 0);
        return aicpu_begin_native_invocation(participants, reinterpret_cast<uint64_t>(&storage));
    }
    void launch(PeerRun &peers, ExecutorRunFixture &fix, std::initializer_list<int32_t> delayed = {}) {
        peers.launch(
            [&](int32_t tid) {
                AffinityThreadGuard bind(tid);
                exec_rcs[tid] = aicpu_execute(&fix.runtime);
                return aicpu_finish_native_invocation(tid, exec_rcs[tid]);
            },
            delayed
        );
    }
    void expect_failure(PeerRun &peers) {
        int failed = 0;
        for (size_t i = 0; i < peers.size(); ++i) {
            const int32_t rc = peers[i].get();
            if (rc == kHandshakeError) ++failed;
            else EXPECT_EQ(rc, 0);
        }
        EXPECT_EQ(failed, 1);
        const auto terminal = device_run_result_terminal(storage.result);
        EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
        EXPECT_EQ(terminal.code, kHandshakeError);
    }
};

struct PmuFixture {
    AlignedBuffer storage;
    std::vector<PmuBuffer> buffers;
    std::vector<uint64_t> registers;

    PmuFixture() :
        buffers(kWorkers),
        registers(PLATFORM_MAX_CORES) {
        storage.allocate(sizeof(PmuDataHeader) + kWorkers * sizeof(PmuBufferState));
    }

    void enable(ExecutorRunFixture &fix, uint32_t count = 0) {
        set_pmu_enabled(true);
        for (int32_t i = 0; i < kWorkers; ++i) {
            const uint32_t phys = 10U + i;
            fix.shared->workers[i].physical_core_id = phys;
            buffers[i].count = count;
            get_pmu_buffer_state(storage.data(), i)->current_buf_ptr = reinterpret_cast<uint64_t>(&buffers[i]);
            registers[phys] = fix.regs.reg_addrs[phys];
        }
        set_platform_pmu_base(reinterpret_cast<uint64_t>(storage.data()));
        set_platform_pmu_reg_addrs(reinterpret_cast<uint64_t>(registers.data()));
    }
};

void run_late_handshake_failure_case(
    PauseGate &orch_ready_gate, bool during_dispatch, const std::function<void()> &on_func_body
) {
    ExecutorRunFixture fix;
    fix.setup_with_bind(5);
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    if (during_dispatch) {
        *get_reg_ptr(fix.regs.reg_addrs[0], RegId::COND) = static_cast<uint32_t>(AICORE_IDLE_VALUE);
        arm_reg_write_pause(get_reg_ptr(fix.regs.reg_addrs[0], RegId::DATA_MAIN_BASE), 2U, &orch_ready_gate, true);
    }
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        g_hooks.on_func_body = on_func_body;
    }

    PauseGate t1_hs;
    PauseGate retire_blocked;
    arm_handshake_enter(1, &t1_hs);
    if (during_dispatch) {
        arm_retire_watch(fix.regs.reg_addrs[0], &retire_blocked);
    }
    PeerRun peers(fix, {&orch_ready_gate});
    peers.execute({2});
    ASSERT_TRUE(t1_hs.wait());
    ASSERT_TRUE(wait_until([&] {
        return SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0);
    }));
    peers.start(2);

    ASSERT_TRUE(orch_ready_gate.wait());
    fix.report_ready(5);
    if (during_dispatch) {
        ASSERT_TRUE(retire_blocked.wait());
        orch_ready_gate.signal();
    }

    peers.expect({kHandshakeError, kHandshakeError, kHandshakeError});
    const auto *sm_hdr = static_cast<const SharedMemoryHeader *>(fix.prebuilt.sm);
    EXPECT_EQ(sm_hdr->sched_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    if (during_dispatch) {
        EXPECT_EQ(retire_count_for(fix.regs.reg_addrs[0]), 1);
        EXPECT_EQ(*get_reg_ptr(fix.regs.reg_addrs[0], RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    } else {
        EXPECT_EQ(sm_hdr->orch_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    }
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
    if (during_dispatch) {
        // A second launch reuses the same fixture without external deinit().
        reset_observations();
        fix.setup_with_bind();
        PeerRun recovery(fix);
        recovery.execute();
        recovery.expect({0, 0, 0});
        EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
        EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
    }
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, SchedulerBarrierFollowsRuntimeCollectors) {
    enum class Collector { None, DumpArgs, Pmu, ChipSwimlane };
    for (const auto collector : {Collector::None, Collector::DumpArgs, Collector::Pmu, Collector::ChipSwimlane}) {
        SCOPED_TRACE(static_cast<int>(collector));
        SwimlaneTestFixture swimlane;
        PmuFixture pmu;
        AlignedBuffer dump;
        std::vector<DumpMetaBuffer> metadata(2);
        ExecutorRunFixture fix;
        SetupOpts options;
        options.pending_core = 5;
        options.use_prebuilt = false;
        options.register_orch = false;
        if (collector == Collector::ChipSwimlane) {
            swimlane.init(kWorkers);
            options.chip_swimlane_level = static_cast<uint32_t>(ChipSwimlaneLevel::SCHED_PHASES);
        }
        fix.setup(options);
        if (collector == Collector::Pmu) pmu.enable(fix, 77);
        if (collector == Collector::DumpArgs) {
            set_dump_args_enabled(true);
            dump.allocate(calc_dump_data_size(2));
            for (int32_t t = 0; t < 2; ++t) {
                metadata[t].count = 99;
                get_dump_buffer_state(dump.data(), t)->current_buf_ptr = reinterpret_cast<uint64_t>(&metadata[t]);
            }
            set_platform_dump_base(reinterpret_cast<uint64_t>(dump.data()));
        }

        PauseGate handshake;
        arm_handshake_enter(1, &handshake);
        PeerRun peers(fix);
        peers.init_schedulers();
        ASSERT_TRUE(handshake.wait());
        const bool barrier = collector != Collector::None;
        if (barrier) {
            ASSERT_TRUE(wait_until([] {
                return g_aicpu_executor.hs_arrived_.load() == 1;
            }));
            EXPECT_EQ(peers[0].wait_for(std::chrono::seconds(0)), std::future_status::timeout);
        } else {
            ASSERT_EQ(peers[0].wait_for(kWaitLimit), std::future_status::ready);
            EXPECT_TRUE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0));
            EXPECT_FALSE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1));
            EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(), 0);
        }
        EXPECT_FALSE(g_aicpu_executor.init_done_.load());
        EXPECT_EQ(peers[1].wait_for(std::chrono::seconds(0)), std::future_status::timeout);
        fix.report_ready(5);
        peers.expect({0, 0});
        EXPECT_EQ(g_aicpu_executor.hs_arrived_.load(), barrier ? 2 : 0);
        EXPECT_EQ(g_aicpu_executor.init_done_.load(), barrier);
        EXPECT_TRUE(SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 1));
        if (collector == Collector::DumpArgs) {
            for (const auto &buf : metadata)
                EXPECT_EQ(buf.count, 0u);
        }
        if (collector == Collector::Pmu) {
            for (int32_t i = 0; i < kWorkers; ++i) {
                EXPECT_EQ(SchedulerContextTestPeer::physical_core_id(g_aicpu_executor.sched_ctx_, i), 10U + i);
                EXPECT_EQ(pmu.buffers[i].count, 0u);
            }
        }
    }
}

TEST(HeadInitHandshake, DfxEnabledPmuHandshakeFailureSkipsStaleFinalize) {
    PmuFixture pmu;
    ExecutorRunFixture fix;
    // First populate the saved PMU control registers for every core.
    fix.setup();
    pmu.enable(fix);
    for (int32_t i = 0; i < kWorkers; ++i) {
        *get_reg_ptr(fix.regs.reg_addrs[10U + static_cast<size_t>(i)], RegId::PMU_CTRL_0) = 0x55aaU;
    }
    PeerRun warmup(fix);
    warmup.execute();
    warmup.expect({0, 0, 0});
    fix.cleanup_callables();

    // A follower must wait for init_done_ even after init_failed_, so stale PMU state stays untouched.
    fix.setup();
    pmu.enable(fix);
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

    PeerRun peers(fix, {&t1_spin_before, &t1_spin_after, &t0_fail_pause, &config_pause});
    peers.execute();
    ASSERT_TRUE(config_pause.wait());
    ASSERT_TRUE(t0_fail_pause.wait());
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.hs_arrived_.load(std::memory_order_acquire) == 1;
    }));
    arm_spin_wait(1, &t1_spin_before, true);
    ASSERT_TRUE(t1_spin_before.wait());
    EXPECT_FALSE(g_aicpu_executor.init_done_.load(std::memory_order_acquire));

    g_aicpu_executor.init_failed_.store(true, std::memory_order_release);
    arm_spin_wait(1, &t1_spin_after, false);
    t1_spin_before.signal();
    ASSERT_TRUE(t1_spin_after.wait());
    EXPECT_TRUE(g_aicpu_executor.init_failed_.load(std::memory_order_acquire));
    EXPECT_FALSE(g_aicpu_executor.init_done_.load(std::memory_order_acquire));
    EXPECT_EQ(peers[1].wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    t0_fail_pause.signal();
    ASSERT_EQ(peers[0].wait_for(kWaitLimit), std::future_status::ready);
    ASSERT_EQ(peers[1].wait_for(kWaitLimit), std::future_status::ready);
    config_pause.signal();
    peers.expect({kHandshakeError, kHandshakeError, kHandshakeError});
    for (int32_t i = 0; i < kWorkers; ++i) {
        EXPECT_EQ(*get_reg_ptr(fix.regs.reg_addrs[10U + static_cast<size_t>(i)], RegId::PMU_CTRL_0), kSentinelCtrl0);
    }
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, DecoupledOrchOverlapsConfigValidateWithLeaderPreHandshake) {
    ExecutorRunFixture fix;
    fix.setup_with_bind();
    PauseGate leader_gate;
    PauseGate config_gate;
    PauseGate orch_wait_gate;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_config_pause(&config_gate, true);
    auto run_peer = [&](int32_t tid) {
        AffinityThreadGuard bind(tid);
        return (g_aicpu_executor.init(&fix.runtime) == 0) ? g_aicpu_executor.run(&fix.runtime) : -1;
    };
    PeerRun peers(fix, {&leader_gate, &config_gate, &orch_wait_gate});
    peers.launch(run_peer, {1, 2});
    ASSERT_TRUE(leader_gate.wait());

    // Orch skips hs_setup_done_ in init(), enters ConfigValidate while leader is paused, then waits on hs_setup_done_.
    peers.start(2);
    ASSERT_TRUE(config_gate.wait());
    EXPECT_FALSE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));

    arm_spin_wait(2, &orch_wait_gate);
    config_gate.signal();
    ASSERT_TRUE(orch_wait_gate.wait());
    EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);

    leader_gate.signal();
    peers.start(1);

    peers.expect({0, 0, 0});
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));
    EXPECT_EQ(rt, nullptr);
}

TEST(HeadInitHandshake, DecoupledOrchExitsCleanlyWhenLeaderInitFails) {
    ExecutorRunFixture fix;
    // Four workers cannot form complete AIC/AIV clusters.
    SetupOpts options;
    options.workers = 4;
    options.use_prebuilt = false;
    fix.setup(options);
    PauseGate leader_gate;
    PauseGate config_gate;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_config_pause(&config_gate, false);
    PeerRun peers(fix, {&leader_gate, &config_gate});
    peers.execute({1, 2});
    ASSERT_TRUE(leader_gate.wait());
    peers.start(2);
    ASSERT_TRUE(config_gate.wait());
    peers.start(1);
    leader_gate.signal();

    peers.expect({-1, -1, -1});
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, ConfigFailureWaitsForSetupAndAllowsReuse) {
    ExecutorRunFixture fix;
    fix.setup();
    g_hooks.expected_arg_count.store(2, std::memory_order_release);
    PauseGate leader_gate;
    PauseGate orch_wait_gate;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_spin_wait(2, &orch_wait_gate);
    PeerRun peers(fix, {&leader_gate, &orch_wait_gate});
    peers.execute({1, 2});
    ASSERT_TRUE(leader_gate.wait());
    peers.start(2);
    ASSERT_TRUE(orch_wait_gate.wait());
    EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));
    EXPECT_EQ(peers[2].wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    leader_gate.signal();
    peers.start(1);
    peers.expect({0, 0, -1});
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    for (int32_t core = 0; core < kWorkers; ++core) {
        EXPECT_EQ(retire_count_for(fix.regs.reg_addrs[static_cast<size_t>(core)]), 1);
    }

    // Next launch on the same fixture must succeed cleanly.
    reset_observations();
    fix.setup();
    PeerRun recovery(fix);
    recovery.execute();
    recovery.expect({0, 0, 0});
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, AbortAtBindReleasesRunningAndLateSchedulers) {
    for (const bool late_peer : {false, true}) {
        SCOPED_TRACE(late_peer);
        SwimlaneTestFixture swimlane;
        ExecutorRunFixture fix;
        SetupOpts options;
        options.with_bind = true;
        if (!late_peer) {
            swimlane.init(kWorkers);
            options.chip_swimlane_level = static_cast<uint32_t>(ChipSwimlaneLevel::ORCH_PHASES);
        }
        fix.setup(options);
        with_armed_hooks([](ArmedHooks &hooks) {
            hooks.abort_on_bind = true;
        });
        PauseGate in_run;
        arm_affinity_set(late_peer ? 0 : 1, &in_run);
        PeerRun peers(fix);
        if (late_peer) peers.execute({1, 2});
        else peers.execute({2});

        ASSERT_TRUE(in_run.wait());
        peers.start(2);
        EXPECT_EQ(peers[2].get(), -1);
        if (late_peer) peers.start(1);
        EXPECT_EQ(peers[0].get(), 0);
        EXPECT_EQ(peers[1].get(), late_peer ? -1 : 0);
        EXPECT_EQ(g_hooks.func_calls.load(), 0);
        EXPECT_EQ(g_hooks.bind_calls.load(), 1);
        EXPECT_EQ(g_hooks.unbind_calls.load(), 1);
        if (!late_peer) {
            EXPECT_EQ(
                swimlane.term_bank[PLATFORM_RUN_TERMINAL_ORCH_PHASE_BASE].recording_key,
                SwimlaneTestFixture::kRecordingKey
            );
        }
        fix.cleanup_callables();
    }
}

TEST(HeadInitHandshake, SerialAndUnboundFallbackWaitForHsSetupDoneInInit) {
    for (const bool serial_mode : {true, false}) {
        SCOPED_TRACE(serial_mode);
        ExecutorRunFixture fix;
        SetupOpts options;
        options.serial_orch_sched = serial_mode;
        options.use_prebuilt = false;
        options.register_orch = false;
        fix.setup(options);
        PauseGate leader_gate;
        PauseGate orch_spin;
        arm_log_pause("AicpuExecutor: Initializing", serial_mode ? 0 : -1, &leader_gate);
        PeerRun peers(fix, {&leader_gate});
        peers.launch(
            [&](int32_t tid) {
                if (tid == 2) arm_spin_wait_thread(std::this_thread::get_id(), &orch_spin);
                return fix.init_peer(serial_mode ? tid : -1);
            },
            {1, 2}
        );
        ASSERT_TRUE(leader_gate.wait());
        peers.start(1);
        if (!serial_mode) {
            // The simulator assigns thread IDs in order of entry.
            ASSERT_TRUE(wait_until([&] {
                return g_aicpu_executor.hs_thread_seq_.load(std::memory_order_acquire) >= 2;
            }));
        }
        peers.start(2);
        ASSERT_TRUE(orch_spin.wait());
        EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));
        EXPECT_EQ(peers[2].wait_for(std::chrono::seconds(0)), std::future_status::timeout);

        leader_gate.signal();
        peers.expect({0, 0, 0});
    }
}

TEST(HeadInitHandshake, ZeroTaskPeerReacquiresRuntimeReadyAfterEarlyCompletion) {
    SwimlaneTestFixture swimlane;
    ExecutorRunFixture fix;
    AlignedBuffer phase_buf;
    phase_buf.allocate(device_phase_buffer_bytes(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH));
    reset_device_phase_buffer(phase_buf.data(), PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH);
    const auto *phase_records = device_phase_records(phase_buf.data());
    swimlane.init(kWorkers);
    set_platform_phase_base(reinterpret_cast<uint64_t>(phase_buf.data()));
    SetupOpts options;
    options.chip_swimlane_level = static_cast<uint32_t>(ChipSwimlaneLevel::SCHED_PHASES);
    fix.setup(options);

    PauseGate t1_ready;
    PauseGate t1_release;
    auto run_peer = [&](int32_t tid) {
        AffinityThreadGuard bind(tid);
        EXPECT_EQ(g_aicpu_executor.init(&fix.runtime), 0);
        if (tid == 1) {
            t1_ready.mark_entered();
            t1_release.release.wait();
        }
        return g_aicpu_executor.run(&fix.runtime);
    };
    PeerRun peers(fix, {&t1_release});
    peers.launch(run_peer);
    ASSERT_TRUE(t1_ready.wait());
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.sched_ctx_.is_completed();
    }));
    t1_release.signal();

    peers.expect({0, 0, 0});
    EXPECT_EQ(g_aicpu_executor.normal_path_claims_.load(std::memory_order_acquire), 3);
    EXPECT_EQ(
        swimlane.term_bank[PLATFORM_RUN_TERMINAL_SCHED_PHASE_BASE + 1].recording_key, SwimlaneTestFixture::kRecordingKey
    );
    const auto *peer = phase_records + NUM_AICPU_PHASES;
    EXPECT_NE(peer[static_cast<int>(device_phase::GraphBuild)].start_cycle, kPhaseUnset);
    EXPECT_EQ(peer[static_cast<int>(device_phase::Sched)].start_cycle, kPhaseUnset);
}

TEST(HeadInitHandshake, LateHandshakeFailureDuringPeerDispatchIsRaceFree) {
    PauseGate publish_pause;
    // Publish FIN(1) only after observing DATA_MAIN_BASE == 1.
    run_late_handshake_failure_case(publish_pause, /*during_dispatch=*/true, [&] {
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
    });
}

TEST(HeadInitHandshake, LateHandshakeFailureBeforeBindRuntimeIsRaceFree) {
    ExecutorRunFixture fix;
    fix.setup_with_bind(5);
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate config_pause;
    PauseGate t0_in_run;
    PauseGate t1_hs;
    // Pause orchestrator inside ConfigValidate (before SmReset and bind_runtime(rt)),
    // and hold core 5 until thread 0 enters run() past init()'s handshake_failed_ check.
    arm_config_pause(&config_pause, true);
    arm_affinity_set(0, &t0_in_run);
    arm_handshake_enter(1, &t1_hs);
    PeerRun peers(fix, {&config_pause});
    peers.execute({2});
    ASSERT_TRUE(t1_hs.wait());
    ASSERT_TRUE(t0_in_run.wait());
    peers.start(2);
    ASSERT_TRUE(config_pause.wait());
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));

    fix.report_ready(5);
    ASSERT_EQ(peers[1].wait_for(kWaitLimit), std::future_status::ready);
    EXPECT_EQ(peers[1].get(), kHandshakeError);
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));

    config_pause.signal();
    EXPECT_EQ(peers[0].get(), 0);
    EXPECT_EQ(peers[2].get(), kHandshakeError);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    EXPECT_EQ(g_hooks.bind_calls.load(std::memory_order_acquire), 0);
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, LateSchedulerAfterHandshakeAbortStillRetiresValidCores) {
    ExecutorRunFixture fix;
    fix.setup();
    // Core 0 belongs to thread 0; thread 1's cores {1, 4, 5} remain valid.
    fix.shared->workers[0].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate abort_done;
    PauseGate config_pause;
    arm_log_pause("Aborting run during initialization", 0, &abort_done, false);
    arm_config_pause(&config_pause, true);
    PeerRun peers(fix, {&config_pause});
    peers.execute({1});
    ASSERT_TRUE(config_pause.wait());
    ASSERT_TRUE(abort_done.wait());
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.init_failed_.load(std::memory_order_acquire) &&
               g_aicpu_executor.sched_ctx_.is_completed();
    }));

    // Thread 1 must retire its valid cores even after thread 0 aborts.
    peers.start(1);
    config_pause.signal();
    peers.expect({kHandshakeError, kHandshakeError, kHandshakeError});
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
    SetupOpts options;
    options.serial_orch_sched = true;
    fix.setup(options);
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    PeerRun peers(fix);
    peers.execute();
    peers.expect({kHandshakeError, kHandshakeError, kHandshakeError});
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, UnreadyPeerDuringTimeoutAndClassificationIsRaceFree) {
    ExecutorRunFixture fix;
    fix.setup(SetupOpts{/*pending_core=*/5});
    PauseGate t1_hs;
    PauseGate orch_done_check;
    arm_handshake_enter(1, &t1_hs);
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        g_hooks.on_func_body = [&] {
            ASSERT_TRUE(t1_hs.wait());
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

            fix.report_ready(5);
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

    PeerRun peers(fix);
    peers.execute({2});
    ASSERT_TRUE(t1_hs.wait());
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire) &&
               SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0);
    }));
    peers.start(2);
    ASSERT_TRUE(orch_done_check.wait());
    peers.expect({0, 0, 0});
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, HandshakeFailureBetweenBindRuntimeAndInitReadyPreservesErrorCode) {
    ExecutorRunFixture fix;
    AlignedBuffer phase_buf;
    phase_buf.allocate(device_phase_buffer_bytes(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH));
    set_platform_phase_base(reinterpret_cast<uint64_t>(phase_buf.data()));
    NativeRun native_guard;
    ASSERT_EQ(native_guard.begin(3), 0);

    fix.setup_with_bind(5);
    fix.shared->workers[5].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate t1_hs;
    PauseGate t0_in_run;
    PauseGate after_bind_pause;
    PauseGate t1_abort_pause;
    PauseGate t2_completed;
    arm_handshake_enter(1, &t1_hs);
    arm_affinity_set(0, &t0_in_run);
    // Skip Preamble start/end, GraphBuild start, ConfigValidate start/end and SmReset start.
    // SmReset ends after bind_runtime() and before runtime_init_ready_ is published.
    arm_sys_cnt(2, 6, &after_bind_pause, true);
    arm_log_pause("Aborting run during initialization", 1, &t1_abort_pause, true);

    PeerRun peers(fix, {&after_bind_pause, &t1_abort_pause});
    native_guard.launch(peers, fix, {2});
    ASSERT_TRUE(t1_hs.wait());
    ASSERT_TRUE(t0_in_run.wait());
    peers.start(2);

    ASSERT_TRUE(after_bind_pause.wait());
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));

    fix.report_ready(5);
    ASSERT_TRUE(t1_abort_pause.wait());
    EXPECT_FALSE(g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire));
    EXPECT_TRUE(g_aicpu_executor.init_failed_.load(std::memory_order_acquire));
    const auto *sm_hdr = static_cast<const SharedMemoryHeader *>(fix.prebuilt.sm);
    EXPECT_EQ(sm_hdr->sched_error_code.load(std::memory_order_acquire), 0);
    EXPECT_EQ(sm_hdr->orch_error_code.load(std::memory_order_acquire), 0);

    arm_log_pause("Thread 2: Completed", 2, &t2_completed, false);
    after_bind_pause.signal();
    ASSERT_TRUE(t2_completed.wait());
    t1_abort_pause.signal();

    native_guard.expect_failure(peers);
    EXPECT_EQ(native_guard.exec_rcs[1], kHandshakeError);
    EXPECT_EQ(native_guard.exec_rcs[2], kHandshakeError);
    // After runtime publication the header also carries the handshake error.
    EXPECT_EQ(device_run_result_terminal(native_guard.storage.result).source, DeviceRunCodeSource::Header);
    EXPECT_EQ(sm_hdr->sched_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(sm_hdr->orch_error_code.load(std::memory_order_acquire), SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    EXPECT_EQ(g_hooks.bind_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);

    // Same fixture must recover cleanly on the following native invocation.
    reset_observations();
    ASSERT_EQ(native_guard.begin(3), 0);
    fix.setup_with_bind();
    PeerRun recovery(fix);
    native_guard.launch(recovery, fix);
    recovery.expect({0, 0, 0});
    EXPECT_EQ(device_run_result_terminal(native_guard.storage.result).state, DeviceRunTerminalState::Succeeded);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(g_hooks.unbind_calls.load(std::memory_order_acquire), 1);
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, BarrierFreeEarlyFailureBroadcastsBeforePeerCoreReports) {
    ExecutorRunFixture fix;
    NativeRun native_guard;
    ASSERT_EQ(native_guard.begin(3), 0);
    fix.setup(SetupOpts{/*pending_core=*/5});
    fix.shared->workers[1].physical_core_id = PLATFORM_MAX_CORES + 7;
    PauseGate t2_completed;
    arm_log_pause("Thread 2: Completed", 2, &t2_completed, false);

    PeerRun peers(fix);
    native_guard.launch(peers, fix, {2});
    ASSERT_TRUE(wait_until([&] {
        return g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire) &&
               SchedulerContextTestPeer::is_core_retirement_ready(g_aicpu_executor.sched_ctx_, 0) &&
               g_aicpu_executor.init_failed_.load(std::memory_order_acquire) &&
               g_aicpu_executor.sched_ctx_.is_completed() && retire_count_for(fix.regs.reg_addrs[0]) == 1;
    }));
    EXPECT_EQ(__atomic_load_n(&fix.shared->workers[5].aicore_done, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(g_aicpu_executor.init_error_code_.load(std::memory_order_acquire), kHandshakeError);

    peers.start(2);
    ASSERT_TRUE(t2_completed.wait());
    EXPECT_EQ(__atomic_load_n(&fix.shared->workers[5].aicore_done, __ATOMIC_ACQUIRE), 0U);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);

    fix.report_ready(5);
    native_guard.expect_failure(peers);
    EXPECT_EQ(native_guard.exec_rcs[1], kHandshakeError);
    EXPECT_EQ(native_guard.exec_rcs[2], kHandshakeError);
    EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), 0);
    fix.expect_retired({0, 2, 3, 4, 5});
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, ThreeSchedulerHandshakeFailureSkipsEmergencyStallSnapshot) {
    ExecutorRunFixture fix;
    NativeRun native_guard;
    ASSERT_EQ(native_guard.begin(4), 0);
    SetupOpts options;
    options.nthreads = 4;
    options.workers = 9;
    options.pending_core = 1;
    fix.setup(options);
    fix.shared->workers[1].physical_core_id = PLATFORM_MAX_CORES + 7;

    PauseGate race_checked;
    std::string shutdown_stderr;
    bool capturing_stderr = false;
    RAIIScopeGuard stop_capture([&] {
        if (capturing_stderr) {
            shutdown_stderr = testing::internal::GetCapturedStderr();
            capturing_stderr = false;
        }
    });
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        g_hooks.on_func_body = [&] {
            ASSERT_TRUE(wait_until([&] {
                return g_aicpu_executor.runtime_init_ready_.load(std::memory_order_acquire);
            }));
            // Capture the emergency shutdown from whichever thread wins.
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

    PeerRun peers(fix);
    native_guard.launch(peers, fix, {3});
    ASSERT_TRUE(wait_until([&] {
        // Wait until threads 0 and 2 have returned from init() and entered run(),
        // so neither can observe handshake_failed_ inside init() and win abort_handshake().
        constexpr uint32_t kSched02Mask = (1U << 0) | (1U << 2);
        return g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire) &&
               (g_hooks.entered_run_mask.load(std::memory_order_acquire) & kSched02Mask) == kSched02Mask;
    }));
    peers.start(3);
    ASSERT_TRUE(race_checked.wait());
    fix.report_ready(1);

    native_guard.expect_failure(peers);
    if (capturing_stderr) {
        shutdown_stderr = testing::internal::GetCapturedStderr();
        capturing_stderr = false;
    }
    EXPECT_NE(shutdown_stderr.find("Emergency shutdown:"), std::string::npos) << shutdown_stderr;
    EXPECT_EQ(shutdown_stderr.find("SHUTDOWN_SNAPSHOT"), std::string::npos) << shutdown_stderr;
    EXPECT_EQ(native_guard.exec_rcs[1], kHandshakeError);
    fix.expect_retired({0, 2, 3, 4, 5, 6, 7, 8});
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, DfxEnabledScopeStatsWaitsForSetupDoneBeforeConfigValidate) {
    ExecutorRunFixture fix;
    fix.setup();
    set_scope_stats_enabled(true);
    PauseGate leader_gate;
    PauseGate orch_wait_gate;
    arm_log_pause("AicpuExecutor: Initializing", 0, &leader_gate, true);
    arm_spin_wait(2, &orch_wait_gate);
    PeerRun peers(fix, {&leader_gate, &orch_wait_gate});
    peers.execute({2});
    ASSERT_TRUE(leader_gate.wait());
    peers.start(2);
    ASSERT_TRUE(orch_wait_gate.wait());
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 0);
    EXPECT_FALSE(g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire));

    leader_gate.signal();
    peers.expect({0, 0, 0});
    EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
    EXPECT_TRUE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));

    // Both configuration failure and recovery observe the completed setup.
    for (const int expected_args : {1, 0}) {
        SCOPED_TRACE(expected_args);
        reset_observations();
        g_hooks.expected_arg_count.store(expected_args, std::memory_order_release);
        fix.setup();
        PeerRun retry(fix);
        retry.execute();
        retry.expect({0, 0, expected_args ? -1 : 0});
        EXPECT_EQ(g_hooks.config_calls.load(std::memory_order_acquire), 1);
        EXPECT_EQ(g_hooks.func_calls.load(std::memory_order_acquire), expected_args ? 0 : 1);
        EXPECT_TRUE(g_hooks.observed_hs_setup_done.load(std::memory_order_acquire));
    }
    fix.cleanup_callables();
}

TEST(HeadInitHandshake, LateHandshakeFailureWakesOrchestratorBlockedInTensorWait) {
    PauseGate orch_waiting;
    run_late_handshake_failure_case(orch_waiting, /*during_dispatch=*/false, [&] {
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
    });
}

}  // namespace
